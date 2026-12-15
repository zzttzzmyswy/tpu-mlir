#include "minicpmv47_kernel.h"

// MiniCPM-V-4.7 4-core BF16 lm_head (vocab 248144 padded to 248320 = 4x62080)
// with exact shard-3 vocab padding mask (-10000.0 on cols 61904..62079) and
// tie-breaking ArgMax (lowest index wins) for batch 1..8.
extern "C" bool local_gen_support_mc47_lm_chunk(void *, int) { return false; }
namespace {
constexpr int K = 2048, N = 62080, tile = 480, KiB = 1024;
static_assert(tile % 16 == 0 && tile > 0);
constexpr int X = 0, Y = 4 * KiB, W = 256 * KiB - tile * 512;
constexpr int y(int i) { return Y + (i % 2) * 1024; }
constexpr int w(int i) { return W + (i % 2) * tile * 256; }

void project(int core, int batch, const tensor_spec_t *in, tensor_spec_t *out) {
  using namespace minicpmv47;
  if (core < 0 || core >= 4 || batch < 1 || batch > 8)
    std::abort();
  check(in[0], kBf16, {batch, K});
  check(in[core + 1], kBf16, {N, K});
  check(in[5], kBf16, {1, N});
  check(out[core], kBf16, {batch, N});
  const dim4 xshape = {1, batch, 1, K};
  tpu_gdma_cpy_S2L(X, in[0].addr, &xshape, nullptr, nullptr, DT_BFP16);
  constexpr int tiles = (N + tile - 1) / tile;
  auto size = [](int i) { return std::min(tile, N - i * tile); };

  // During projection the double buffered weight tiles start at W = 16 KiB.
  // Reserve [14 KiB, 16 KiB) for shard-3 double-buffered pad mask (2 x 960 B).
  static_assert(tile <= 480);
  constexpr int Max = 6 * KiB, Idx = 8 * KiB, Val = 10 * KiB, Next = 12 * KiB;
  constexpr int Mask = 14 * KiB;
  static_assert(Next + 4 * tile <= Mask);
  static_assert(Mask + 2 * 1024 <= W);
  auto mask_buf = [](int i) { return Mask + (i % 2) * 1024; };

  auto load = [&](int i) {
    dim4 shape = {1, size(i), 1, K};
    tpu_gdma_cpy_S2L(w(i), in[core + 1].addr + 2 * i * tile * K, &shape,
                     nullptr, nullptr, DT_BFP16);
    if (core == 3) {
      dim4 mshape = {1, batch, 1, size(i)};
      tpu_gdma_channel_bcast_S2L(mask_buf(i), in[5].addr + 2 * i * tile,
                                 &mshape, nullptr, nullptr, DT_BFP16);
    }
  };
  auto save = [&](int i) {
    dim4 shape = {1, batch, 1, size(i)}, stride = {batch * N, N, N, 1};
    tpu_gdma_cpy_L2S(out[core].addr + 2 * i * tile, y(i), &shape, &stride,
                     nullptr, DT_BFP16);
  };
  check(out[4], 0, {batch, 4});
  check(out[5], kInt32, {batch, 4});
  auto reg = [](int addr) {
    variable_t v = {};
    v.type = TENSOR;
    v.context.addr = addr;
    return v;
  };
  auto scalar = [](float value) {
    variable_t v = {};
    v.type = SCALAR;
    v.context.scalar.f32 = value;
    return v;
  };
  const dim4 row = {1, batch, 1, tile};
  auto update = [&](int i) {
    dim4 cols = {1, batch, 1, size(i)};
    if (!i) {
      tpu_bdc_cast(Max, y(i), &cols, nullptr, nullptr, DT_FP32, DT_BFP16,
                   RM_HALF_TO_EVEN);
      scalar_t zero = {};
      tpu_bdc_set_C(Idx, zero, &cols, nullptr, DT_FP32);
      return;
    }
    tpu_bdc_cast(Val, y(i), &cols, nullptr, nullptr, DT_FP32, DT_BFP16,
                 RM_HALF_TO_EVEN);
    auto fresh = reg(Val), best = reg(Max), offset = scalar(float(i * tile)),
         old = reg(Idx);
    tpu_bdc_greater_select(Next, &fresh, &best, &offset, &old, &cols, DT_FP32,
                           DT_FP32);
    tpu_bdc_max(Max, Val, Max, &cols, nullptr, nullptr, nullptr, DT_FP32);
    tpu_bdc_cpy(Idx, Next, &cols, nullptr, nullptr, DT_FP32);
  };
  load(0);
  for (int i = 0; i < tiles; ++i) {
    tpu_parallel_start();
    if (i + 1 < tiles)
      load(i + 1);
    if (i > 0)
      save(i - 1);
    tpu_bdc_fp_mm_R_trans(y(i), X, w(i), batch, K, size(i), DT_BFP16, DT_BFP16);
    if (core == 3) {
      dim4 cols = {1, batch, 1, size(i)};
      tpu_bdc_fp_add(y(i), y(i), mask_buf(i), &cols, nullptr, nullptr, nullptr,
                     DT_BFP16);
    }
    update(i);
    tpu_parallel_end();
  }
  save(tiles - 1);
  constexpr int Top = 32 * KiB, Local = 33 * KiB, Seq = 36 * KiB,
                Ramp = 40 * KiB, Indices = 44 * KiB, Sink = 48 * KiB,
                Pos = 52 * KiB, T0 = 56 * KiB;
  const dim2 kernel = {1, tile}, step = {1, 1};
  padding_t pad = {};
  scalar_t lower = {}, higher = {};
  lower.u32 = FP_NEG_MAX(DT_FP32);
  higher.u32 = FP_MAX(DT_FP32);
  tpu_bdc_fp_max_pool2d(Top, Max, &row, &kernel, &pad, &step, &step, DT_FP32,
                        lower);
  dim4 bs = {16, 16, 0, 0};
  tpu_bdc_cpy(Local, Top, &row, nullptr, &bs, DT_FP32);
  tpu_bdc_arithmetic_sequence_bcast(Seq, batch, 0, 1, tile);
  tpu_bdc_cast(Ramp, Seq, &row, nullptr, nullptr, DT_FP32, DT_INT32,
               RM_HALF_TO_EVEN);
  tpu_bdc_fp_add(Indices, Idx, Ramp, &row, nullptr, nullptr, nullptr, DT_FP32);
  auto best = reg(Max), top = reg(Local), ids = reg(Indices),
       absent = scalar(float(N));
  tpu_bdc_equal_select(Sink, &best, &top, &ids, &absent, &row, DT_FP32,
                       DT_FP32);
  tpu_bdc_fp_min_pool2d(Pos, Sink, &row, &kernel, &pad, &step, &step, DT_FP32,
                        higher);
  dim4 cell = {1, batch, 1, 1}, gst = {batch * 4, 4, 1, 1};
  tpu_bdc_cast(T0, Pos, &cell, nullptr, nullptr, DT_INT32, DT_FP32,
               RM_HALF_TO_EVEN);
  tpu_gdma_cpy_L2S(out[4].addr + 4 * core, Top, &cell, &gst, nullptr, DT_FP32);
  tpu_gdma_cpy_L2S(out[5].addr + 4 * core, T0, &cell, &gst, nullptr, DT_INT32);
}
} // namespace

extern "C" int backend_api_mc47_lm_chunk_global(void *, int, tensor_spec_t *in,
                                                tensor_spec_t *out, void *node) {
  tpu_set_id_node(node);
  int core = tpu_workitem_index();
  project(core, in[0].shape[0], in, out);
  tpu_get_id_node(node);
  minicpmv47::record("mc47_lm_chunk.used", core);
  return 0;
}
