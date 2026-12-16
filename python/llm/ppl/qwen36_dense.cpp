#include "cv84x6_dense.h"

namespace {
using namespace cv84x6;
using namespace cv84x6::dense_pf;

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
  const int worker = tpu_workitem_index();
  cv84x6::for_tiles(worker, [&](int core) {
    cv84x6::dense_pf::dense<12288, 9216>(core, in, out);
  });
  tpu_get_id_node(node);
  cv84x6::record("dense_pf.used", worker);
  return 0;
}
extern "C" int backend_api_shared_pf_global(void *, int, tensor_spec_t *in,
                                            tensor_spec_t *out, void *node) {
  tpu_set_id_node(node);
  const int worker = tpu_workitem_index();
  cv84x6::for_tiles(worker, [&](int core) {
    shared(core, in, out);
  });
  tpu_get_id_node(node);
  cv84x6::record("shared_pf.used", worker);
  return 0;
}
