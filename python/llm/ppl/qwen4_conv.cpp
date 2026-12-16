#include "cv84x6_kernel.h"

// Qwen4 prefill stores the Z projection separately. Split Q, K and
// each half of V across cores and retain the last four raw rows.
// Keep four BF16 products, three ordered additions and native SiLU.
extern "C" bool local_gen_support_q4_conv(void *, int) { return false; }
extern "C" int backend_api_q4_conv_global(void *, int, tensor_spec_t *in,
                                          tensor_spec_t *out, void *node) {
  tpu_set_id_node(node);
  const int worker = tpu_workitem_index();
  cv84x6::for_tiles(worker, [&](int core) {
    using namespace cv84x6;
    const int L = in[0].shape[1];
    if (core < 0 || core >= 4 || L < 4 || L > 2048)
      std::abort();
    check(in[0], kBf16, {1, L, 8192});
    check(in[1], kBf16, {1, 4, 8192});
    for (int j = 0; j < 4; ++j)
      check(in[2 + j], kBf16, {1, 1, 8192});
    check(out[0], kBf16, {1, L, 16, 128});
    check(out[1], kBf16, {1, L, 16, 128});
    check(out[2], kBf16, {1, L, 32, 128});
    check(out[3], kBf16, {1, 4, 8192});
    // Offsets in bytes per lane. X holds up to 131 rows including the
    // three-row halo. A, B, C and the two SiLU temporaries use 32 KiB each.
    constexpr int T = 128, N = 16, K = 1024;
    constexpr int X = 0, A = 36 * K, B = 68 * K, C = 100 * K, P = 132 * K,
                  Q = 164 * K, Table = 200 * K, W = 204 * K;
    dim4 weight = {1, N, 1, 128}, bias = {0, 128, 128, 1},
         stride = {8192, 128, 128, 1};
    int off = core * 2048;
    int ch = core < 2 ? core : 2;
    int col = core == 3 ? 2048 : 0;
    int width = core < 2 ? 2048 : 4096;
    dim4 ys = {width, 128, 128, 1};
    for (int j = 0; j < 4; j++) {
      tpu_gdma_cpy_S2L(W + j * 256, in[2 + j].addr + off * 2, &weight, nullptr,
                       nullptr, DT_BFP16);
    }
    tpu_bdc_load_fp_exp_coeff(Table, DT_BFP16);
    auto load_qkv = [&](int i) {
      int rows = std::min(L - i, T);
      dim4 xs = {rows, N, 1, 128};
      dim4 conv = {rows + 3, N, 1, 128};
      if (i == 0) {
        dim4 prev = {3, N, 1, 128};
        tpu_gdma_cpy_S2L(X, in[1].addr + 2 * (8192 + off), &prev, nullptr,
                         &stride, DT_BFP16);
        tpu_gdma_cpy_S2L(X + 768, in[0].addr + 2 * off, &xs, nullptr, &stride,
                         DT_BFP16);
      } else {
        tpu_gdma_cpy_S2L(X, in[0].addr + 2 * ((i - 3) * 8192 + off), &conv,
                         nullptr, &stride, DT_BFP16);
      }
    };
    load_qkv(0);
    for (int i = 0; i < L; i += T) {
      int rows = std::min(L - i, T);
      dim4 xs = {rows, N, 1, 128};
      tpu_parallel_start();
      if (i + rows == L) {
        dim4 tail = {4, N, 1, 128};
        tpu_gdma_cpy_L2S(out[3].addr + 2 * off, X + (rows - 1) * 256, &tail,
                         &stride, nullptr, DT_BFP16);
      }
      for (int j = 0; j < 4; j++) {
        tpu_bdc_fp_mul(j ? B : A, X + j * 256, W + j * 256, &xs, nullptr, nullptr,
                       &bias, DT_BFP16);
        if (j)
          tpu_bdc_fp_add(A, A, B, &xs, nullptr, nullptr, nullptr, DT_BFP16);
      }
      dim4 el = {1, N, 1, rows * 128};
      tpu_bdc_fp_silu(C, A, P, Q, Table, 0, &el, DT_BFP16);
      tpu_parallel_end();
      // Only after the last convolution tap is consumed can X be reused.
      tpu_parallel_start();
      tpu_gdma_cpy_L2S(out[ch].addr + 2 * (i * width + col), C, &xs, &ys, nullptr,
                       DT_BFP16);
      if (i + rows < L)
        load_qkv(i + T);
      tpu_parallel_end();
    }
  });
  tpu_get_id_node(node);
  cv84x6::record("q4_conv.used", worker);
  return 0;
}
