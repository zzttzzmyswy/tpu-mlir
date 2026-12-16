// Full-K W4A16 prefill Dense projections and fused SwiGLU gate*up for Qwen3.5 Dense (4B & 9B).
// Never splits K, never changes quantization groups, never rounds intermediate reductions.
#include "cv84x6_kernel.h"

namespace {
using namespace cv84x6;
constexpr int KiB = 1024;

void loadWeights(const tensor_spec_t *weights, int w, int s, int column, int n,
                 int k) {
  dim4 raw = {1, n, 1, k / 2}, scale = {1, n, 1, k / 128};
  dim4 packed = {n * k / (128 * 16), k / 128, k / 128, 1};
  tpu_gdma_cpy_S2L(w, weights[0].addr + uint64_t(column) * (k / 2), &raw,
                   nullptr, nullptr, DT_UINT8);
  tpu_gdma_cpy_S2L(s, weights[1].addr + uint64_t(column) * (k / 32), &scale,
                   &packed, nullptr, DT_INT32);
}

void project(int y, int x, int w, int s, int dq, int m, int k, int n) {
  dim4 shape = {1, n, 1, k};
  tpu_bdc_f16_group_dequant(dq, w, s, &shape, DT_UINT4, DT_BFP16, 128);
  tpu_bdc_fp_mm_R_trans(y, x, dq, m, k, n, DT_BFP16, DT_BFP16);
}

void dense(int core, const tensor_spec_t *in, tensor_spec_t *out) {
  const int M = in[0].shape[1], K = in[0].shape[2], N = in[1].shape[0];
  bool valid_4b = (K == 2560 && (N == 10240 || N == 12288 || N == 18432)) ||
                  (K == 4096 && N == 2560) || (K == 9216 && N == 2560);
  bool valid_9b = (K == 4096 && (N == 4096 || N == 10240 || N == 12288 || N == 24576)) ||
                  (K == 12288 && N == 4096);
  if (core < 0 || core >= 4 || (!valid_4b && !valid_9b) ||
      (M != 256 && M != 512 && M != 1024 && M != 2048))
    std::abort();
  check(in[0], kBf16, {1, M, K});
  check(in[1], kUint8, {N, K / 2});
  check(in[2], kBf16, {16, N / 16, K / 64});
  check(out[0], kBf16, {1, M, N});

  // Choose full-K LMEM tiles (bytes per lane = elems * elem_bytes / 16).
  // K=2560:  m<=256, n=128 -> X=80K, DQ=40K, 2W=20K, 2S=1.25K, 2Y=8K  (149.25K <= 256K)
  // K=4096:  m<=256, n=64  -> X=128K, DQ=32K, 2W=16K, 2S=1K, 2Y=4K    (181K <= 256K)
  // K=9216:  m<=64,  n=64  -> X=72K,  DQ=72K, 2W=36K, 2S=2.25K, 2Y=1K (183.25K <= 256K)
  // K=12288: m<=64,  n=64  -> X=96K,  DQ=96K, 2W=48K, 2S=3K, 2Y=1K    (244K <= 256K)
  const int across = (M == 256 && K <= 4096) ? 2 : 1;
  const int rows = M * across / 4, cols = N / across;
  const int rbase = (core / across) * rows, nbase = (core % across) * cols;
  int max_m = (K <= 4096) ? 256 : 64;
  int n = (K == 2560) ? 128 : 64;
  if (K == 4096 && rows <= 128) n = 128;
  const int m = std::min(rows, max_m);
  const int mt = rows / m, nt = (cols + n - 1) / n;
  auto width = [&](int i) { return std::min(n, cols - (i % nt) * n); };
  const int stepY = m * n / 8, stepW = K * n / 32, stepS = K * n / 512;
  const int X = 0, Y = m * K / 8, S = Y + 2 * stepY, W = S + 2 * stepS;
  const int DQ = W + 2 * stepW;
  if (rows % m || cols % 16 || DQ + K * n / 8 > 256 * KiB)
    std::abort();

  auto load = [&](int i) {
    loadWeights(in + 1, W + (i % 2) * stepW, S + (i % 2) * stepS,
                nbase + (i % nt) * n, width(i), K);
  };
  auto store = [&](int i) {
    dim4 shape = {1, m, 1, width(i)}, stride = {M * N, N, N, 1};
    uint64_t offset = uint64_t(rbase + (i / nt) * m) * N + nbase + (i % nt) * n;
    tpu_gdma_cpy_L2S(out[0].addr + 2 * offset, Y + (i % 2) * stepY, &shape,
                     &stride, nullptr, DT_BFP16);
  };
  load(0);
  for (int i = 0; i < mt * nt; ++i) {
    if (i % nt == 0) {
      dim4 shape = {1, m, 1, K};
      tpu_gdma_cpy_S2L(X, in[0].addr + uint64_t(rbase + (i / nt) * m) * K * 2,
                       &shape, nullptr, nullptr, DT_BFP16);
    }
    tpu_parallel_start();
    if (i + 1 < mt * nt)
      load(i + 1);
    if (i)
      store(i - 1);
    project(Y + (i % 2) * stepY, X, W + (i % 2) * stepW, S + (i % 2) * stepS, DQ,
            m, K, width(i));
    tpu_parallel_end();
  }
  store(mt * nt - 1);
}

// Fused mlp_gu + Slice(gate, up) + SiLU(gate) * up -> [1, M, inter].
// Eliminates writing and re-reading the [1, M, 2*inter] intermediate tensor in DDR.
void swiglu(int core, const tensor_spec_t *in, tensor_spec_t *out) {
  const int M = in[0].shape[1], K = in[0].shape[2];
  const int N2 = in[1].shape[0], inter = N2 / 2;
  bool ok = (K == 2560 && inter == 9216) || (K == 4096 && inter == 12288);
  if (core < 0 || core >= 4 || !ok ||
      (M != 256 && M != 512 && M != 1024 && M != 2048))
    std::abort();
  check(in[0], kBf16, {1, M, K});
  check(in[1], kUint8, {N2, K / 2});
  check(in[2], kBf16, {16, N2 / 16, K / 64});
  check(out[0], kBf16, {1, M, inter});

  const int rows = M / 4;
  const int rbase = core * rows;
  const int m = std::min(rows, 256);
  const int n = (K == 2560) ? 128 : 64;  // Both divide inter (9216/128=72, 12288/64=192)
  if (rows % m || inter % n)
    std::abort();
  const int mt = rows / m, nt = inter / n;
  const int stepO = m * n / 8;       // bytes/lane for [1, m, 1, n] bf16
  const int stepW = K * n / 32;      // bytes/lane for W4 tile
  const int stepS = K * n / 512;     // bytes/lane for scale/zp tile
  const int X = 0;
  const int G = X + m * K / 8;
  const int U = G + stepO;
  const int T0 = U + stepO;
  const int T1 = T0 + stepO;
  const int Out0 = T1 + stepO;
  const int Out1 = Out0 + stepO;
  const int Table = (Out1 + stepO + 4095) & ~4095;
  const int S = Table + 4 * KiB;
  const int W = S + 2 * stepS;
  const int DQ = W + 2 * stepW;
  if (DQ + K * n / 8 > 256 * KiB)
    std::abort();

  tpu_bdc_load_fp_exp_coeff(Table, DT_BFP16);
  // Sequence of 2*nt weight loads per row-tile: for tile c, j=2*c loads gate[c*n], j=2*c+1 loads up[inter+c*n].
  auto load = [&](int step) {
    int c = (step / 2) % nt;
    int is_up = step % 2;
    int col = (is_up ? inter : 0) + c * n;
    loadWeights(in + 1, W + (step % 2) * stepW, S + (step % 2) * stepS, col, n, K);
  };
  auto store = [&](int r_idx, int c_idx) {
    dim4 shape = {1, m, 1, n}, stride = {M * inter, inter, inter, 1};
    uint64_t offset = uint64_t(rbase + r_idx * m) * inter + c_idx * n;
    int buf = (c_idx % 2) ? Out1 : Out0;
    tpu_gdma_cpy_L2S(out[0].addr + 2 * offset, buf, &shape, &stride, nullptr,
                     DT_BFP16);
  };

  const int total_steps = mt * nt * 2;
  const dim4 os = {1, m, 1, n};
  load(0);
  for (int step = 0; step < total_steps; ++step) {
    int r_idx = step / (2 * nt);
    int c_idx = (step / 2) % nt;
    int is_up = step % 2;
    if (c_idx == 0 && !is_up) {
      dim4 shape = {1, m, 1, K};
      tpu_gdma_cpy_S2L(X, in[0].addr + uint64_t(rbase + r_idx * m) * K * 2,
                       &shape, nullptr, nullptr, DT_BFP16);
    }
    tpu_parallel_start();
    if (step + 1 < total_steps)
      load(step + 1);
    // Drain the previous completed (gate*up) tile while computing the current gate tile.
    if (!is_up && step > 0) {
      int prev_c = (c_idx == 0) ? (nt - 1) : (c_idx - 1);
      int prev_r = (c_idx == 0) ? (r_idx - 1) : r_idx;
      store(prev_r, prev_c);
    }
    if (!is_up) {
      project(G, X, W + (step % 2) * stepW, S + (step % 2) * stepS, DQ, m, K, n);
    } else {
      project(U, X, W + (step % 2) * stepW, S + (step % 2) * stepS, DQ, m, K, n);
      int dst = (c_idx % 2) ? Out1 : Out0;
      tpu_bdc_fp_silu(dst, G, T0, T1, Table, 0, &os, DT_BFP16);
      tpu_bdc_fp_mul(dst, dst, U, &os, nullptr, nullptr, nullptr, DT_BFP16);
    }
    tpu_parallel_end();
  }
  store(mt - 1, nt - 1);
}
} // namespace

extern "C" bool local_gen_support_q35_dense_pf(void *, int) { return false; }
extern "C" bool local_gen_support_q35_swiglu_pf(void *, int) { return false; }

extern "C" int backend_api_q35_dense_pf_global(void *, int, tensor_spec_t *in,
                                               tensor_spec_t *out, void *node) {
  tpu_set_id_node(node);
  const int worker = tpu_workitem_index();
  cv84x6::for_tiles(worker, [&](int core) {
    dense(core, in, out);
  });
  tpu_get_id_node(node);
  cv84x6::record("q35_dense_pf.used", worker);
  return 0;
}

extern "C" int backend_api_q35_swiglu_pf_global(void *, int, tensor_spec_t *in,
                                                tensor_spec_t *out, void *node) {
  tpu_set_id_node(node);
  const int worker = tpu_workitem_index();
  cv84x6::for_tiles(worker, [&](int core) {
    swiglu(core, in, out);
  });
  tpu_get_id_node(node);
  cv84x6::record("q35_swiglu_pf.used", worker);
  return 0;
}
