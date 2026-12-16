#include "cv84x6_kernel.h"

// MiniCPM-V-4.7 full-K BF16 right_transpose=True Prefill MatMul.
// Replaces chunked _emit_bf16_rt_matmul_L (which had to split M at M*K<=1M and
// re-read BF16 weights 4x-8x). Keeps exact full-K BF16 MM2 reduction with zero
// intermediate K-tiling or quantization changes.
namespace {
using namespace cv84x6;
constexpr int KiB = 1024;

void bf16_mm(int core, const tensor_spec_t *in, tensor_spec_t *out) {
  const int M = in[0].shape[1], K = in[0].shape[2], N = in[1].shape[0];
  const bool valid_k2 = (K == 2048 && (N == 8192 || N == 4096));
  const bool valid_k4 = (K == 4096 && N == 2048);
  if (core < 0 || core >= 4 || (!valid_k2 && !valid_k4) ||
      (M != 256 && M != 512 && M != 1024 && M != 2048))
    std::abort();
  check(in[0], kBf16, {1, M, K});
  check(in[1], kBf16, {N, K});
  check(out[0], kBf16, {1, M, N});

  const int across = M == 256 ? 2 : 1;
  const int rows = M * across / 4;
  const int cols = N / across;
  const int rbase = (core / across) * rows;
  const int nbase = (core % across) * cols;

  // Choose tile (m, n) so X + 2*W + 2*Y <= 256 KiB/lane.
  // At M=2048, K=2048: m=512 (128 KiB), n=192 (2*48 KiB), Y (2*12 KiB) = 248 KiB (mt=1!).
  // At M<=1024, K=2048: m=rows (<=64 KiB), n=256 (2*64 KiB), Y (<=16 KiB) <= 208 KiB (mt=1!).
  // At M>=1024, K=4096: m=256 (128 KiB), n=96 (2*48 KiB), Y (2*3 KiB) = 230 KiB (mt=1 or 2!).
  // At M<=512, K=4096: m=128 (64 KiB), n=128 (2*64 KiB), Y (2*2 KiB) = 196 KiB (mt=1!).
  const int m = std::min(rows, K == 2048 ? 512 : 256);
  const int n = K == 2048 ? (m == 512 ? 192 : 256) : (m == 256 ? 96 : 128);
  const int mt = rows / m;
  const int nt = (cols + n - 1) / n;
  auto width = [&](int i) { return std::min(n, cols - (i % nt) * n); };

  const int stepX = m * K / 8;
  const int stepY = m * n / 8;
  const int stepW = n * K / 8;
  const int X = 0;
  const int Y = X + stepX;
  const int W = Y + 2 * stepY;
  if (rows % m || W + 2 * stepW > 256 * KiB)
    std::abort();

  auto load_w = [&](int i) {
    dim4 shape = {1, width(i), 1, K};
    const int col = nbase + (i % nt) * n;
    tpu_gdma_cpy_S2L(W + (i % 2) * stepW, in[1].addr + uint64_t(col) * K * 2,
                     &shape, nullptr, nullptr, DT_BFP16);
  };
  auto store_y = [&](int i) {
    dim4 shape = {1, m, 1, width(i)};
    dim4 stride = {M * N, N, N, 1};
    const int r = rbase + (i / nt) * m;
    const int col = nbase + (i % nt) * n;
    tpu_gdma_cpy_L2S(out[0].addr + uint64_t(r * N + col) * 2, Y + (i % 2) * stepY,
                     &shape, &stride, nullptr, DT_BFP16);
  };

  load_w(0);
  for (int i = 0; i < mt * nt; ++i) {
    if (i % nt == 0) {
      dim4 xshape = {1, m, 1, K};
      const int r = rbase + (i / nt) * m;
      tpu_gdma_cpy_S2L(X, in[0].addr + uint64_t(r) * K * 2, &xshape,
                       nullptr, nullptr, DT_BFP16);
    }
    tpu_parallel_start();
    if (i + 1 < mt * nt)
      load_w(i + 1);
    if (i > 0)
      store_y(i - 1);
    tpu_bdc_fp_mm_R_trans(Y + (i % 2) * stepY, X, W + (i % 2) * stepW,
                          m, K, width(i), DT_BFP16, DT_BFP16);
    tpu_parallel_end();
  }
  store_y(mt * nt - 1);
}
} // namespace

extern "C" bool local_gen_support_mc47_bf16_mm_pf(void *, int) { return false; }
extern "C" int backend_api_mc47_bf16_mm_pf_global(void *, int, tensor_spec_t *in,
                                                  tensor_spec_t *out, void *node) {
  tpu_set_id_node(node);
  const int worker = tpu_workitem_index();
  cv84x6::for_tiles(worker, [&](int core) {
    bf16_mm(core, in, out);
  });
  tpu_get_id_node(node);
  cv84x6::record("mc47_bf16_mm_pf.used", worker);
  return 0;
}
