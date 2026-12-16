// Code generation adapter for CV84X6 auxiliary stateless GDN PPL kernels (BF16 & FP16).
#include "aux_gdn_recur.h"
#include "aux_gdn_recur_f16.h"
#include "tpu_mlir/Backend/BM168x/Param.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

constexpr int kFp16 = 1;
constexpr int kBf16 = 8;
extern "C" void ppl_set_node(void *);
extern "C" bool local_gen_support_aux_gdn_recur(void *, int) { return false; }

static void check(const tensor_spec_t &spec, int dtype,
                  std::initializer_list<int> dims) {
  if (spec.dtype != dtype || spec.dims != int(dims.size()) ||
      !std::equal(dims.begin(), dims.end(), spec.shape)) {
    std::fprintf(stderr, "Unexpected aux_gdn_recur layout (dtype=%d want=%d)\n",
                 spec.dtype, dtype);
    std::abort();
  }
}

extern "C" int backend_api_aux_gdn_recur_global(void *, int, tensor_spec_t *in,
                                                tensor_spec_t *out, void *node) {
  const int dt = in[0].dtype;
  const int n = in[0].shape[1];
  if ((dt != kBf16 && dt != kFp16) || n < 64 || n > 2048 || (n % 32) != 0)
    std::abort();
  check(in[0], dt, {1, n, 16, 128});
  check(in[1], dt, {1, n, 16, 128});
  check(in[2], dt, {1, n, 16, 128});
  check(in[3], dt, {1, n, 16});
  check(in[4], dt, {1, n, 16});
  check(in[5], dt, {1, 16, 128, 128});
  check(in[6], dt, {32, 32});
  check(in[7], dt, {1, 1, 32, 32});
  check(in[8], dt, {4, 1, 32, 32});
  check(in[9], dt, {1, 1, 32, 32});
  check(out[0], dt, {1, n, 16, 128});
  ppl_set_node(node);
  int rc = (dt == kBf16)
      ? aux_gdn_recur_bf16(in[0].addr, in[1].addr, in[2].addr, in[3].addr,
                           in[4].addr, in[5].addr, in[6].addr, in[7].addr,
                           in[8].addr, in[9].addr, out[0].addr, n, CV84X6_NUM_CORES)
      : aux_gdn_recur_f16(in[0].addr, in[1].addr, in[2].addr, in[3].addr,
                          in[4].addr, in[5].addr, in[6].addr, in[7].addr,
                          in[8].addr, in[9].addr, out[0].addr, n, CV84X6_NUM_CORES);
  if (rc) {
    std::fprintf(stderr, "aux_gdn_recur codegen failed with status %d\n", rc);
    std::abort();
  }
  return rc;
}
