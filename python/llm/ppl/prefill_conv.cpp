#include "cv84x6_kernel.h"

// Four independent 2048-column stripes (Q, K, V-low, V-high). Each
// core also processes 1024 columns of Z. Keep the four BF16 products,
// three ordered BF16 sums, and the reference BF16 SiLU sequence.
template <bool SeparateZ>
static int prefill_conv(tensor_spec_t *in, tensor_spec_t *out, void *node, const char *marker) {
  tpu_set_id_node(node);
  const int worker = tpu_workitem_index();
  cv84x6::for_tiles(worker, [&](int core) {
    using namespace cv84x6;
    const int L = in[0].shape[1];
    if (L < 4 || L > 2048)
      std::abort();
    constexpr int History = SeparateZ ? 2 : 1;
    constexpr int QkvStride = SeparateZ ? 8192 : 12288;
    constexpr int ZStride = SeparateZ ? 4096 : 12288;
    const auto zaddr = SeparateZ ? in[1].addr : in[0].addr + 2 * 8192;
    check(in[0], kBf16, {1, L, QkvStride});
    if (SeparateZ)
      check(in[1], kBf16, {1, L, ZStride});
    check(in[History], kBf16, {1, 4, 8192});
    for (int j = 0; j < 4; ++j)
      check(in[History + 1 + j], kBf16, {1, 1, 8192});
    check(out[0], kBf16, {1, L, 16, 128});
    check(out[1], kBf16, {1, L, 16, 128});
    check(out[2], kBf16, {1, L, 32, 128});
    check(out[3], kBf16, {1, L, 4096});
    check(out[4], kBf16, {1, 4, 8192});
    // Offsets in bytes per lane. X holds up to 131 rows including the
    // three-row halo. A, B, C and the two SiLU temporaries use 32 KiB each.
    constexpr int T = 128, N = 16, K = 1024;
    constexpr int X = 0, A = 36 * K, B = 68 * K, C = 100 * K, P = 132 * K,
                  Q = 164 * K, Table = 200 * K, W = 204 * K;
    dim4 weight = {1, N, 1, 128}, bias = {0, 128, 128, 1},
         stride = {QkvStride, 128, 128, 1}, cs = {8192, 128, 128, 1},
         zs = {ZStride, 64, 64, 1};
    int off = core * 2048;
    int ch = core < 2 ? core : 2;
    int col = core == 3 ? 2048 : 0;
    int width = core < 2 ? 2048 : 4096;
    dim4 ys = {width, 128, 128, 1}, zout = {4096, 64, 64, 1};
    for (int j = 0; j < 4; j++) {
      tpu_gdma_cpy_S2L(W + j * 256, in[History + 1 + j].addr + off * 2, &weight, nullptr,
                       nullptr, DT_BFP16);
    }
    tpu_bdc_load_fp_exp_coeff(Table, DT_BFP16);
    constexpr int Z = 208 * K, D = 224 * K;
    auto load_qkv = [&](int i) {
      int rows = std::min(L - i, T);
      dim4 xs = {rows, N, 1, 128};
      dim4 conv = {rows + 3, N, 1, 128};
      if (i == 0) {
        dim4 prev = {3, N, 1, 128};
        tpu_gdma_cpy_S2L(X, in[History].addr + 2 * (8192 + off), &prev, nullptr, &cs,
                         DT_BFP16);
        tpu_gdma_cpy_S2L(X + 768, in[0].addr + 2 * off, &xs, nullptr, &stride,
                         DT_BFP16);
      } else {
        tpu_gdma_cpy_S2L(X, in[0].addr + 2 * ((i - 3) * QkvStride + off), &conv,
                         nullptr, &stride, DT_BFP16);
      }
    };
    load_qkv(0);
    for (int i = 0; i < L; i += T) {
      int rows = std::min(L - i, T);
      dim4 xs = {rows, N, 1, 128}, z = {rows, N, 1, 64};
      tpu_parallel_start();
      // In parallel with QKV convolution: save the last four *raw* rows,
      // drain the preceding Z tile and prefetch the next activation input.
      if (i + rows == L) {
        dim4 tail = {4, N, 1, 128};
        tpu_gdma_cpy_L2S(out[4].addr + 2 * off, X + (rows - 1) * 256, &tail, &cs,
                         nullptr, DT_BFP16);
      }
      if (i > 0) {
        dim4 prev = {T, N, 1, 64};
        tpu_gdma_cpy_L2S(out[3].addr + 2 * ((i - T) * 4096 + core * 1024), D,
                         &prev, &zout, nullptr, DT_BFP16);
      }
      tpu_gdma_cpy_S2L(Z, zaddr + 2 * (i * ZStride + core * 1024), &z,
                       nullptr, &zs, DT_BFP16);
      for (int j = 0; j < 4; j++) {
        tpu_bdc_fp_mul(j ? B : A, X + j * 256, W + j * 256, &xs, nullptr, nullptr,
                       &bias, DT_BFP16);
        if (j)
          tpu_bdc_fp_add(A, A, B, &xs, nullptr, nullptr, nullptr, DT_BFP16);
      }
      dim4 el = {1, N, 1, rows * 128}, ez = {1, N, 1, rows * 64};
      tpu_bdc_fp_silu(C, A, P, Q, Table, 0, &el, DT_BFP16);
      tpu_parallel_end();
      // Only after the last convolution tap is consumed can X be reused.
      tpu_parallel_start();
      tpu_gdma_cpy_L2S(out[ch].addr + 2 * (i * width + col), C, &xs, &ys, nullptr,
                       DT_BFP16);
      if (i + rows < L)
        load_qkv(i + T);
      tpu_bdc_fp_silu(D, Z, P, Q, Table, 0, &ez, DT_BFP16);
      tpu_parallel_end();
      if (i + rows == L)
        tpu_gdma_cpy_L2S(out[3].addr + 2 * (i * 4096 + core * 1024), D, &z, &zout,
                         nullptr, DT_BFP16);
    }
  });
  tpu_get_id_node(node);
  cv84x6::record(marker, worker);
  return 0;
}

CV84X6_GLOBAL(conv_pf) {
  return prefill_conv<false>(in, out, node, "conv_pf.used");
}

CV84X6_GLOBAL(q35_conv_pf) {
  return prefill_conv<false>(in, out, node, "q35_conv_pf.used");
}

CV84X6_GLOBAL(mc47_conv_pf) {
  return prefill_conv<true>(in, out, node, "mc47_conv_pf.used");
}
