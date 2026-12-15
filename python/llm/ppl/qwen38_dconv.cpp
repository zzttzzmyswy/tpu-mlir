#include "qwen38_kernel.h"

extern "C" bool local_gen_support_q38_conv_decode(void *, int) { return false; }

// Qwen3.8-27B Decode 4-tap causal conv1d + SiLU (conv_dim = 10240).
// Each of the 4 cores handles 2560 cols (16 lanes x 160 cols).
// Reads 3 history rows + 1 new row once, writes 4-row state + activated row once.
extern "C" int backend_api_q38_conv_decode_global(void *, int,
                                                  tensor_spec_t *in,
                                                  tensor_spec_t *out,
                                                  void *node) {
  tpu_set_id_node(node);
  using namespace qwen38;
  const int core = tpu_workitem_index();
  if (core < 0 || core >= 4)
    std::abort();
  check(in[0], kBf16, {1, 4, 10240});
  for (int i = 1; i < 6; ++i)
    check(in[i], kBf16, {1, 1, 10240});
  check(out[0], kBf16, {1, 4, 10240});
  check(out[1], kBf16, {1, 10240});
  constexpr int S = 320, X = 0, W = 2048, A = 4096, B = 6144, Y = 8192,
                P = 12288, Q = 16384, T = 20480;
  const dim4 v = {1, 16, 1, 160}, prev = {3, 16, 1, 160},
             state = {4, 16, 1, 160}, st = {10240, 160, 160, 1};
  const int offset = core * 5120; // 2560 bf16 elems = 5120 bytes
  tpu_gdma_cpy_S2L(X, in[0].addr + offset + 20480, &prev, nullptr, &st,
                   DT_BFP16);
  tpu_gdma_cpy_S2L(X + 3 * S, in[1].addr + offset, &v, nullptr, nullptr,
                   DT_BFP16);
  for (int i = 0; i < 4; ++i)
    tpu_gdma_cpy_S2L(W + i * S, in[2 + i].addr + offset, &v, nullptr, nullptr,
                     DT_BFP16);
  tpu_parallel_start();
  tpu_gdma_cpy_L2S(out[0].addr + offset, X, &state, &st, nullptr, DT_BFP16);
  tpu_bdc_load_fp_exp_coeff(T, DT_BFP16);
  for (int j = 0; j < 4; ++j) {
    tpu_bdc_fp_mul(j ? B : A, X + j * S, W + j * S, &v, nullptr, nullptr,
                   nullptr, DT_BFP16);
    if (j)
      tpu_bdc_fp_add(A, A, B, &v, nullptr, nullptr, nullptr, DT_BFP16);
  }
  tpu_bdc_fp_silu(Y, A, P, Q, T, 0, &v, DT_BFP16);
  tpu_parallel_end();
  tpu_gdma_cpy_L2S(out[1].addr + offset, Y, &v, nullptr, nullptr, DT_BFP16);
  tpu_get_id_node(node);
  record("q38_conv_decode.used", core);
  return 0;
}
