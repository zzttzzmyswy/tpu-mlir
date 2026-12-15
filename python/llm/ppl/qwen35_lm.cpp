// 4-core parallel BF16 lm_head + lowest-index FP32 ArgMax for Qwen3.5 Dense (4B K=2560, 9B K=4096).
#include "qwen35_kernel.h"

extern "C" bool local_gen_support_q35_lm_chunk(void *, int) { return false; }

namespace {
constexpr int N = 62080, KiB = 1024;

void project(int core, int batch, int K, const tensor_spec_t *in,
             tensor_spec_t *out) {
  using namespace qwen35;
  if (core < 0 || core >= 4 || batch < 1 || batch > 8 ||
      (K != 2560 && K != 4096))
    std::abort();
  check(in[0], kBf16, {batch, K});
  check(in[core + 1], kBf16, {N, K});
  check(out[core], kBf16, {batch, N});
  check(out[4], 0, {batch, 4});
  check(out[5], kInt32, {batch, 4});

  // Bytes per lane (16 lanes per core; batch <= 8 puts 1 row of K bf16 per lane):
  //   X: K * 2 B/lane (5 KiB for K=2560, 8 KiB for K=4096) -> reserve [0, 8 KiB)
  //   tile = 368 for K=2560 -> 2 * 368 * (2560/8) = 235,520 B = 230 KiB (W @ 26 KiB)
  //   tile = 224 for K=4096 -> 2 * 224 * (4096/8) = 229,376 B = 224 KiB (W @ 32 KiB)
  //   Y/Max/Idx/Val/Next occupy [8, 18 KiB) <= 26 KiB.
  const int tile = (K == 4096) ? 224 : 368;
  const int w_stride_lane = tile * (K / 8);
  const int X = 0;
  const int Y = 8 * KiB;
  const int Max = 10 * KiB, Idx = 12 * KiB, Val = 14 * KiB, Next = 16 * KiB;
  const int W = 256 * KiB - 2 * w_stride_lane;
  if (K * 2 > Y || Next + 4 * tile > W)
    std::abort();

  auto y = [&](int i) { return Y + (i % 2) * 1024; };
  auto w = [&](int i) { return W + (i % 2) * w_stride_lane; };

  const dim4 xshape = {1, batch, 1, K};
  tpu_gdma_cpy_S2L(X, in[0].addr, &xshape, nullptr, nullptr, DT_BFP16);

  const int tiles = (N + tile - 1) / tile;
  auto size = [&](int i) { return std::min(tile, N - i * tile); };
  auto load = [&](int i) {
    dim4 shape = {1, size(i), 1, K};
    tpu_gdma_cpy_S2L(w(i), in[core + 1].addr + uint64_t(2) * i * tile * K,
                     &shape, nullptr, nullptr, DT_BFP16);
  };
  auto save = [&](int i) {
    dim4 shape = {1, batch, 1, size(i)}, stride = {batch * N, N, N, 1};
    tpu_gdma_cpy_L2S(out[core].addr + uint64_t(2) * i * tile, y(i), &shape,
                     &stride, nullptr, DT_BFP16);
  };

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
    update(i);
    tpu_parallel_end();
  }
  save(tiles - 1);

  // Resolve ties between distinct columns by taking the lowest absolute index.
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

extern "C" int backend_api_q35_lm_chunk_global(void *, int, tensor_spec_t *in,
                                               tensor_spec_t *out, void *node) {
  tpu_set_id_node(node);
  int core = tpu_workitem_index();
  project(core, in[0].shape[0], in[0].shape[1], in, out);
  tpu_get_id_node(node);
  qwen35::record("q35_lm_chunk.used", core);
  return 0;
}
