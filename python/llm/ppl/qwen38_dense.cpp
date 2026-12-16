#include "cv84x6_kernel.h"

// Qwen3.8-27B Prefill W4A16 Dense Projections + Fused Dense SwiGLU MLP.
// Strictly preserves original packed weights, group_size=128, full K reduction
// (never splits K!), and exact BF16 SiLU/Mul order. All offsets are bytes/lane.
namespace {
using namespace cv84x6;
constexpr int KiB = 1024;

inline int align64(int x) { return (x + 63) & ~63; }

void loadWeights(const tensor_spec_t *weights, int w, int s, int column, int n,
                 int k) {
  dim4 raw = {1, n, 1, k / 2}, scale = {1, n, 1, k / 128};
  dim4 packed = {n * k / (128 * 16), k / 128, k / 128, 1};
  tpu_gdma_cpy_S2L(w, weights[0].addr + int64_t(column) * (k / 2), &raw,
                   nullptr, nullptr, DT_UINT8);
  tpu_gdma_cpy_S2L(s, weights[1].addr + int64_t(column) * (k / 32), &scale,
                   &packed, nullptr, DT_INT32);
}

void project(int y, int x, int w, int s, int dq, int m, int k, int n) {
  dim4 shape = {1, n, 1, k};
  tpu_bdc_f16_group_dequant(dq, w, s, &shape, DT_UINT4, DT_BFP16, 128);
  tpu_bdc_fp_mm_R_trans(y, x, dq, m, k, n, DT_BFP16, DT_BFP16);
}

// Generic W4A16 Dense projection for Qwen3.8-27B:
//   - in_proj_qkvz: K=5120, N=16384
//   - qkv_proj:     K=5120, N=14336
//   - out_proj/o:   K=6144, N=5120
//   - mlp_down:     K=17408, N=5120
void dense(int core, const tensor_spec_t *in, tensor_spec_t *out) {
  const int M = in[0].shape[1], K = in[0].shape[2], N = in[1].shape[0];
  const bool ok_shape =
      (K == 5120 && (N == 16384 || N == 14336 || N == 34816)) ||
      (K == 6144 && N == 5120) || (K == 17408 && N == 5120);
  if (core < 0 || core >= 4 || !ok_shape ||
      (M != 256 && M != 512 && M != 1024 && M != 2048))
    std::abort();
  check(in[0], kBf16, {1, M, K});
  check(in[1], kUint8, {N, K / 2});
  check(in[2], kBf16, {16, N / 16, K / 64});
  check(out[0], kBf16, {1, M, N});

  // Partition strategy:
  //   K=5120:  m=256 (or rows if smaller), n=64  -> X=160K, DQ=40K, 2W=20K, 2S=2.5K, 2Y=4K = 227K <= 256K
  //   K=6144:  m=128, n=96  -> X=96K, DQ=72K, 2W=36K, 2S=2.25K, 2Y=3K = 210K <= 256K
  //   K=17408: m=64,  n=32  -> X=136K, DQ=68K, 2W=34K, 2S=2.5K, 2Y=0.5K = 241K <= 256K
  // For M=256 and K=5120/6144, use across=2 (2x2 grid: 128 rows/core, N/2 cols/core)
  // so every core has plenty of rows per tile (m=128) and halves weight reads!
  const int across = (M == 256 && K != 17408) ? 2 : 1;
  const int rows = M * across / 4;
  const int cols = N / across;
  const int rbase = (core / across) * rows;
  const int nbase = (core % across) * cols;
  int m = 0, n = 0;
  if (K == 5120) {
    m = std::min(rows, 256);
    n = (m == 256) ? 64 : 128;
  } else if (K == 6144) {
    m = std::min(rows, 128);
    n = 96;
  } else { // K == 17408
    m = std::min(rows, 64);
    n = 32;
  }
  const int mt = rows / m;
  const int nt = (cols + n - 1) / n;
  auto width = [&](int i) { return std::min(n, cols - (i % nt) * n); };
  const int stepY = align64(m * n / 8);
  const int stepW = align64(K * n / 32);
  const int stepS = align64(K * n / 512);
  const int X = 0;
  const int Y = align64(m * K / 8);
  const int S = Y + 2 * stepY;
  const int W = S + 2 * stepS;
  const int DQ = W + 2 * stepW;
  if (rows % m || DQ + align64(K * n / 8) > 256 * KiB) {
    std::fprintf(stderr, "q38_dense_pf LMEM overflow: K=%d m=%d n=%d end=%d\n",
                 K, m, n, DQ + align64(K * n / 8));
    std::abort();
  }
  auto load = [&](int i) {
    loadWeights(in + 1, W + (i % 2) * stepW, S + (i % 2) * stepS,
                nbase + (i % nt) * n, width(i), K);
  };
  auto store = [&](int i) {
    dim4 shape = {1, m, 1, width(i)}, stride = {M * N, N, N, 1};
    int64_t offset = int64_t(rbase + (i / nt) * m) * N + nbase + (i % nt) * n;
    tpu_gdma_cpy_L2S(out[0].addr + 2 * offset, Y + (i % 2) * stepY, &shape,
                     &stride, nullptr, DT_BFP16);
  };
  load(0);
  for (int i = 0; i < mt * nt; ++i) {
    if (i % nt == 0) {
      dim4 shape = {1, m, 1, K};
      tpu_gdma_cpy_S2L(X, in[0].addr + int64_t(rbase + (i / nt) * m) * K * 2,
                       &shape, nullptr, nullptr, DT_BFP16);
    }
    tpu_parallel_start();
    if (i + 1 < mt * nt)
      load(i + 1);
    if (i)
      store(i - 1);
    project(Y + (i % 2) * stepY, X, W + (i % 2) * stepW, S + (i % 2) * stepS,
            DQ, m, K, width(i));
    tpu_parallel_end();
  }
  store(mt * nt - 1);
}

// Fused gate_proj + up_proj + SiLU(gate) * up in LMEM!
// Eliminates the 142.6 MB [1, 2048, 34816] DDR write + readback per layer!
// Inputs: in[0]=X [1, M, 5120], in[1]=W_gu [34816, 2560], in[2]=S_gu [16, 2176, 80]
// Output: out[0]=prod [1, M, 17408]
void swiglu(int core, const tensor_spec_t *in, tensor_spec_t *out) {
  const int M = in[0].shape[1];
  constexpr int K = 5120, H = 17408;
  if (core < 0 || core >= 4 ||
      (M != 256 && M != 512 && M != 1024 && M != 2048))
    std::abort();
  check(in[0], kBf16, {1, M, K});
  check(in[1], kUint8, {2 * H, K / 2});
  check(in[2], kBf16, {16, 2 * H / 16, K / 64});
  check(out[0], kBf16, {1, M, H});

  // For M=256: across=2 (128 rows/core, 8704 cols/core), m=128, n=64
  // For M>=512: across=1 (M/4 rows/core, 17408 cols/core), m=256 (or 128), n=64
  // LMEM at m=256, n=64:
  //   X = 160K
  //   G = 2K, U = 2K, A0/A1 = 4K, T0 = 2K, T1 = 2K, Table = 4K
  //   2*W = 20K, 2*S = 2.5K, DQ = 40K
  //   Total = 238.5 KiB <= 256 KiB!
  //   Note: 17408 / 64 = 272 exact tiles (zero remainder!).
  const int across = (M == 256) ? 2 : 1;
  const int rows = M * across / 4;
  const int cols = H / across;
  const int rbase = (core / across) * rows;
  const int nbase = (core % across) * cols;
  const int m = std::min(rows, 256);
  constexpr int n = 64;
  const int mt = rows / m;
  const int nt = cols / n; // 272 (across=1) or 136 (across=2), exact!
  if (rows % m || cols % n)
    std::abort();

  const int stepT = align64(m * n / 8); // 2048 B at m=256, n=64
  const int stepW = align64(K * n / 32); // 10240 B
  const int stepS = align64(K * n / 512); // 640 B -> 640
  const int X = 0;
  const int G = align64(m * K / 8);
  const int U = G + stepT;
  const int A = U + stepT; // double buffered: 2 * stepT
  const int T0 = A + 2 * stepT;
  const int T1 = T0 + stepT;
  const int Table = T1 + stepT;
  const int S = Table + 4 * KiB;
  const int W = S + 2 * stepS;
  const int DQ = W + 2 * stepW;
  if (DQ + align64(K * n / 8) > 256 * KiB) {
    std::fprintf(stderr, "q38_swiglu_pf LMEM overflow: end=%d\n",
                 DQ + align64(K * n / 8));
    std::abort();
  }

  tpu_bdc_load_fp_exp_coeff(Table, DT_BFP16);

  // Each pair step p in [0, 2 * mt * nt):
  //   tile_idx = p / 2, is_up = p % 2
  //   r_idx = tile_idx / nt, c_idx = tile_idx % nt
  //   col = nbase + c_idx * n + (is_up ? H : 0)
  const int total_ops = 2 * mt * nt;
  auto load = [&](int p) {
    int ti = p / 2;
    int col = nbase + (ti % nt) * n + ((p % 2) ? H : 0);
    loadWeights(in + 1, W + (p % 2) * stepW, S + (p % 2) * stepS, col, n, K);
  };
  auto store = [&](int ti) {
    dim4 shape = {1, m, 1, n}, stride = {M * H, H, H, 1};
    int64_t offset = int64_t(rbase + (ti / nt) * m) * H + nbase + (ti % nt) * n;
    tpu_gdma_cpy_L2S(out[0].addr + 2 * offset, A + (ti % 2) * stepT, &shape,
                     &stride, nullptr, DT_BFP16);
  };
  const dim4 act_shape = {1, m, 1, n};

  load(0);
  for (int p = 0; p < total_ops; ++p) {
    const int ti = p / 2;
    const int is_up = p % 2;
    if (is_up == 0 && (ti % nt) == 0) {
      dim4 shape = {1, m, 1, K};
      tpu_gdma_cpy_S2L(X, in[0].addr + int64_t(rbase + (ti / nt) * m) * K * 2,
                       &shape, nullptr, nullptr, DT_BFP16);
    }
    tpu_parallel_start();
    if (p + 1 < total_ops)
      load(p + 1);
    // After finishing an up tile (p odd), A[ti%2] is ready; store it during next p (even)!
    if (is_up == 0 && ti > 0)
      store(ti - 1);
    project(is_up ? U : G, X, W + (p % 2) * stepW, S + (p % 2) * stepS, DQ, m,
            K, n);
    if (is_up) {
      int dst = A + (ti % 2) * stepT;
      tpu_bdc_fp_silu(dst, G, T0, T1, Table, 0, &act_shape, DT_BFP16);
      tpu_bdc_fp_mul(dst, dst, U, &act_shape, nullptr, nullptr, nullptr,
                     DT_BFP16);
    }
    tpu_parallel_end();
  }
  store(mt * nt - 1);
}
} // namespace

extern "C" bool local_gen_support_q38_dense_pf(void *, int) { return false; }
extern "C" bool local_gen_support_q38_swiglu_pf(void *, int) { return false; }

extern "C" int backend_api_q38_dense_pf_global(void *, int, tensor_spec_t *in,
                                               tensor_spec_t *out, void *node) {
  tpu_set_id_node(node);
  const int worker = tpu_workitem_index();
  cv84x6::for_tiles(worker, [&](int core) {
    dense(core, in, out);
  });
  tpu_get_id_node(node);
  cv84x6::record("q38_dense_pf.used", worker);
  return 0;
}

extern "C" int backend_api_q38_swiglu_pf_global(void *, int, tensor_spec_t *in,
                                                tensor_spec_t *out,
                                                void *node) {
  tpu_set_id_node(node);
  const int worker = tpu_workitem_index();
  cv84x6::for_tiles(worker, [&](int core) {
    swiglu(core, in, out);
  });
  tpu_get_id_node(node);
  cv84x6::record("q38_swiglu_pf.used", worker);
  return 0;
}
