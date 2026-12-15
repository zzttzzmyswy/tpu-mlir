#include "qwen36_kernel.h"

// PF only. Split M and N; never split K, change the quantization groups or
// round an intermediate reduction. All sizes below are bytes per lane.
namespace {
using namespace qwen36;
constexpr int KiB = 1024;

void loadWeights(const tensor_spec_t *weights, int w, int s, int column, int n,
                 int k) {
  dim4 raw = {1, n, 1, k / 2}, scale = {1, n, 1, k / 128};
  // Keep the compiler's 16-way interleave. One 32-bit word holds the two
  // BF16 parameters of each 128-element INT4 dequantization group.
  dim4 packed = {n * k / (128 * 16), k / 128, k / 128, 1};
  tpu_gdma_cpy_S2L(w, weights[0].addr + column * k / 2, &raw, nullptr, nullptr,
                   DT_UINT8);
  tpu_gdma_cpy_S2L(s, weights[1].addr + column * k / 32, &scale, &packed,
                   nullptr, DT_INT32);
}

void project(int y, int x, int w, int s, int dq, int m, int k, int n) {
  dim4 shape = {1, n, 1, k};
  tpu_bdc_f16_group_dequant(dq, w, s, &shape, DT_UINT4, DT_BFP16, 128);
  tpu_bdc_fp_mm_R_trans(y, x, dq, m, k, n, DT_BFP16, DT_BFP16);
}

void dense(int core, const tensor_spec_t *in, tensor_spec_t *out) {
  const int M = in[0].shape[1], K = in[0].shape[2], N = in[1].shape[0];
  bool output = K == 4096 && N == 2048;
  bool input = K == 2048 && (N == 8192 || N == 4096) && M >= 512;
  if (core < 0 || core >= 4 || (!output && !input) ||
      (M != 256 && M != 512 && M != 1024 && M != 2048))
    std::abort();
  check(in[0], kBf16, {1, M, K});
  check(in[1], kUint8, {N, K / 2});
  check(in[2], kBf16, {16, N / 16, K / 64});
  check(out[0], kBf16, {1, M, N});

  // At <=512 rows use two column groups, then switch to one. Reuse X
  // across every column tile. Double-buffer W, its scales and the output.
  const int across = M <= 512 ? 2 : 1;
  const int rows = M * across / 4, cols = N / across;
  const int rbase = (core / across) * rows, nbase = (core % across) * cols;
  const int m = std::min(rows, K == 2048 ? 512 : 256);
  const int n = K == 2048 ? 224 : (M == 256 ? 96 : 64);
  const int mt = rows / m, nt = (cols + n - 1) / n;
  auto width = [&](int i) { return std::min(n, cols - i % nt * n); };
  const int stepY = m * n / 8, stepW = K * n / 32, stepS = K * n / 512;
  const int X = 0, Y = m * K / 8, S = Y + 2 * stepY, W = S + 2 * stepS;
  const int DQ = W + 2 * stepW;
  if (rows % m || DQ + K * n / 8 > 256 * KiB)
    std::abort();
  auto load = [&](int i) {
    loadWeights(in + 1, W + i % 2 * stepW, S + i % 2 * stepS,
                nbase + i % nt * n, width(i), K);
  };
  auto store = [&](int i) {
    dim4 shape = {1, m, 1, width(i)}, stride = {M * N, N, N, 1};
    int offset = (rbase + i / nt * m) * N + nbase + i % nt * n;
    tpu_gdma_cpy_L2S(out[0].addr + 2 * offset, Y + i % 2 * stepY, &shape,
                     &stride, nullptr, DT_BFP16);
  };
  load(0);
  for (int i = 0; i < mt * nt; ++i) {
    if (i % nt == 0) {
      dim4 shape = {1, m, 1, K};
      tpu_gdma_cpy_S2L(X, in[0].addr + (rbase + i / nt * m) * K * 2, &shape,
                       nullptr, nullptr, DT_BFP16);
    }
    tpu_parallel_start();
    if (i + 1 < mt * nt)
      load(i + 1);
    if (i)
      store(i - 1);
    project(Y + i % 2 * stepY, X, W + i % 2 * stepW, S + i % 2 * stepS, DQ, m,
            K, width(i));
    tpu_parallel_end();
  }
  store(mt * nt - 1);
}

} // namespace

extern "C" bool local_gen_support_q4_dense(void *, int) { return false; }
extern "C" int backend_api_q4_dense_global(void *, int, tensor_spec_t *in,
                                           tensor_spec_t *out, void *node) {
  tpu_set_id_node(node);
  int core = tpu_workitem_index();
  dense(core, in, out);
  tpu_get_id_node(node);
  qwen36::record("q4_dense.used", core);
  return 0;
}
