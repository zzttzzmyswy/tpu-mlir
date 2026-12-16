// BF16 projection and stable FP32 ArgMax over a contiguous vocabulary slab.
// The K-specific tile size preserves the model's weight and reduction order.
#pragma once
#include "cv84x6_kernel.h"

namespace cv84x6 {

template <int K, int tile, bool Padded = false>
void project_lm(int core, int batch, const tensor_spec_t *in, tensor_spec_t *out) {
  constexpr int N = 248320 / kCores, KiB = 1024;
  // Independent per-lane X, two Y tiles, four ArgMax workspaces and, for
  // padded vocabularies only, two broadcast masks. Weights grow downwards.
  constexpr int X = 0, Y = (K == 2048 ? 4 : 8) * KiB;
  constexpr int Max = Y + 2 * KiB, Idx = Y + 4 * KiB;
  constexpr int Val = Y + 6 * KiB, Next = Y + 8 * KiB, Mask = Y + 10 * KiB;
  constexpr int weight_stride = tile * (K / 8);
  constexpr int W = 256 * KiB - 2 * weight_stride;
  static_assert(tile % 16 == 0 && tile > 0 && tile <= 480 && K % 16 == 0);
  static_assert(K * 2 <= Y && Next + 4 * tile <= Mask);
  static_assert(Mask + (Padded ? 2 * KiB : 0) <= W);
  auto y = [](int i) { return Y + (i % 2) * KiB; };
  auto w = [](int i) { return W + (i % 2) * weight_stride; };
  auto mask_buf = [](int i) { return Mask + (i % 2) * KiB; };
  if (core < 0 || core >= kCores || batch < 1 || batch > 8)
    std::abort();
  check(in[0], kBf16, {batch, K});
  check(in[core + 1], kBf16, {N, K});
  if constexpr (Padded) check(in[kCores + 1], kBf16, {1, N});
  check(out[core], kBf16, {batch, N});
  const dim4 xshape = {1, batch, 1, K};
  tpu_gdma_cpy_S2L(X, in[0].addr, &xshape, nullptr, nullptr, DT_BFP16);
  constexpr int tiles = (N + tile - 1) / tile;
  auto size = [](int i) { return std::min(tile, N - i * tile); };

  auto load = [&](int i) {
    dim4 shape = {1, size(i), 1, K};
    tpu_gdma_cpy_S2L(w(i), in[core + 1].addr + uint64_t(2) * i * tile * K, &shape,
                     nullptr, nullptr, DT_BFP16);
    if (Padded && core == kCores - 1) {
      dim4 mshape = {1, batch, 1, size(i)};
      tpu_gdma_channel_bcast_S2L(mask_buf(i), in[kCores + 1].addr + 2 * i * tile,
                                 &mshape, nullptr, nullptr, DT_BFP16);
    }
  };
  auto save = [&](int i) {
    dim4 shape = {1, batch, 1, size(i)}, stride = {batch * N, N, N, 1};
    tpu_gdma_cpy_L2S(out[core].addr + 2 * i * tile, y(i), &shape, &stride,
                     nullptr, DT_BFP16);
  };
  check(out[kCores], 0, {batch, kCores});
  check(out[kCores + 1], kInt32, {batch, kCores});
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
    if (Padded && core == kCores - 1) {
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
  dim4 cell = {1, batch, 1, 1}, gst = {batch * kCores, kCores, 1, 1};
  tpu_bdc_cast(T0, Pos, &cell, nullptr, nullptr, DT_INT32, DT_FP32,
               RM_HALF_TO_EVEN);
  tpu_gdma_cpy_L2S(out[kCores].addr + 4 * core, Top, &cell, &gst, nullptr, DT_FP32);
  tpu_gdma_cpy_L2S(out[kCores + 1].addr + 4 * core, T0, &cell, &gst, nullptr, DT_INT32);
}

} // namespace cv84x6
