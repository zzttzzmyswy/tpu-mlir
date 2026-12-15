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
  bool input = K == 2048 && (N == 12288 || N == 9216) && M >= 512;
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

// Fuse the shared expert (not the router). Work on 256 rows at a time.
// X and A are dead at the down projection and become its two output
// buffers [0,32) and [96,128) KiB. The exp table survives across rows.
void shared(int core, const tensor_spec_t *in, tensor_spec_t *out) {
  constexpr int X = 0, G = 64 * KiB, U = 72 * KiB, H = 80 * KiB, A = 96 * KiB;
  constexpr int T0 = 104 * KiB, T1 = 112 * KiB, W = 128 * KiB, S = 160 * KiB;
  constexpr int Table = 168 * KiB, DQ = 192 * KiB;
  int M = in[0].shape[1];
  if (core < 0 || core >= 4 || (M != 256 && M != 512 && M != 1024 && M != 2048))
    std::abort();
  check(in[0], kBf16, {1, M, 2048});
  check(in[1], kUint8, {1024, 1024});
  check(in[2], kBf16, {16, 64, 32});
  check(in[3], kUint8, {2048, 256});
  check(in[4], kBf16, {16, 128, 8});
  check(out[0], kBf16, {1, M, 2048});
  const int rows = M / 4, m = std::min(256, rows);
  const dim4 xs = {1, m, 1, 2048}, ms = {1, m, 1, 256};
  tpu_bdc_load_fp_exp_coeff(Table, DT_BFP16);
  auto input = [&](int r) {
    tpu_gdma_cpy_S2L(X, in[0].addr + r * 4096, &xs, nullptr, nullptr, DT_BFP16);
  };
  // G0,U0,G1,U1 each read 256x2048. D0,D1 each read 1024x512.
  auto load = [&](int j) {
    int tile = j >= 4 ? j - 4 : j / 2 + 2 * (j % 2);
    int n = j >= 4 ? 1024 : 256;
    loadWeights(in + (j >= 4 ? 3 : 1), W + (j % 2) * 16 * KiB,
                S + (j % 2) * KiB, tile * n, n, j >= 4 ? 512 : 2048);
  };
  auto dot = [&](int j) {
    int y = j >= 4 ? (j == 4 ? X : A) : (j % 2 ? U : G);
    project(y, j >= 4 ? H : X, W + (j % 2) * 16 * KiB, S + (j % 2) * KiB, DQ, m,
            j >= 4 ? 512 : 2048, j >= 4 ? 1024 : 256);
    if (j == 1 || j == 3) {
      tpu_bdc_fp_silu(A, G, T0, T1, Table, 0, &ms, DT_BFP16);
      tpu_bdc_fp_mul(A, A, U, &ms, nullptr, nullptr, nullptr, DT_BFP16);
      dim4 stride = {m / 16 * 512, 512, 512, 1};
      tpu_bdc_cpy(H + (j / 2) * 512, A, &ms, &stride, nullptr, DT_BFP16);
    }
  };
  auto store = [&](int r, int j) {
    dim4 shape = {1, m, 1, 1024}, stride = {m * 2048, 2048, 2048, 1};
    tpu_gdma_cpy_L2S(out[0].addr + 4096 * r + j * 2048, j ? A : X, &shape,
                     &stride, nullptr, DT_BFP16);
  };
  const int begin = core * rows, end = begin + rows;
  input(begin);
  load(0);
  for (int r = begin; r < end; r += m) {
    for (int j = 0; j < 6; ++j) {
      tpu_parallel_start();
      dot(j);
      if (j == 0 && r > begin)
        store(r - m, 1);
      if (j < 5)
        load(j + 1);
      else {
        store(r, 0);
        if (r + m < end) {
          load(0);
          input(r + m);
        }
      }
      tpu_parallel_end();
    }
  }
  store(end - m, 1);
}
} // namespace

extern "C" bool local_gen_support_dense_pf(void *, int) { return false; }
extern "C" bool local_gen_support_shared_pf(void *, int) { return false; }

extern "C" int backend_api_dense_pf_global(void *, int, tensor_spec_t *in,
                                           tensor_spec_t *out, void *node) {
  tpu_set_id_node(node);
  int core = tpu_workitem_index();
  dense(core, in, out);
  tpu_get_id_node(node);
  qwen36::record("dense_pf.used", core);
  return 0;
}
extern "C" int backend_api_shared_pf_global(void *, int, tensor_spec_t *in,
                                            tensor_spec_t *out, void *node) {
  tpu_set_id_node(node);
  int core = tpu_workitem_index();
  shared(core, in, out);
  tpu_get_id_node(node);
  qwen36::record("shared_pf.used", core);
  return 0;
}
