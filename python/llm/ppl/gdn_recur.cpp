// Shared C=32 BF16 GDN adapter. Aliases preserve each model's custom-op ABI.
#include "gdn_recur.h"
#include "tpu_mlir/Backend/BM168x/Param.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

constexpr int kBf16 = 8; // tensor_spec_t::dtype in the BM168x ABI
extern "C" void ppl_set_node(void *);

static void check(const tensor_spec_t &spec, std::initializer_list<int> dims) {
  if (spec.dtype != kBf16 || spec.dims != int(dims.size()) ||
      !std::equal(dims.begin(), dims.end(), spec.shape)) {
    std::fprintf(stderr, "Unexpected C=32 GDN BF16 tensor layout\n");
    std::abort();
  }
}
static int emit(tensor_spec_t *in, tensor_spec_t *out, void *node, int heads) {
  int n = in[0].shape[1];
  if (n != 64 && n != 256 && n != 512 && n != 1024 && n != 2048)
    std::abort();
  check(in[0], {1, n, 16, 128});
  check(in[1], {1, n, 16, 128});
  check(in[2], {1, n, heads, 128});
  check(in[3], {1, n, heads});
  check(in[4], {1, n, heads});
  check(in[5], {1, heads, 128, 128});
  check(in[6], {32, 32});
  check(in[7], {1, 1, 32, 32});
  check(in[8], {4, 1, 32, 32});
  check(in[9], {1, 1, 32, 32});
  check(out[0], {1, n, heads, 128});
  check(out[1], {1, heads, 128, 128});
  // Route JIT commands to the CoreParallel stream selected by tpuc-opt.
  ppl_set_node(node);
  int rc = gdn_recur(in[0].addr, in[1].addr, in[2].addr, in[3].addr, in[4].addr,
                     in[5].addr, in[6].addr, in[7].addr, in[8].addr, in[9].addr,
                     out[0].addr, out[1].addr, n, CV84X6_NUM_CORES, heads / 16);
  if (rc) {
    std::fprintf(stderr, "C=32 GDN codegen failed with status %d\n", rc);
    std::abort();
  }
  return rc;
}

extern "C" bool local_gen_support_gdn_recur(void *, int) { return false; }
extern "C" int backend_api_gdn_recur_global(void *, int, tensor_spec_t *in,
                                         tensor_spec_t *out, void *node) {
  return emit(in, out, node, 32);
}

extern "C" bool local_gen_support_q35_gdn_recur(void *, int) { return false; }
extern "C" int backend_api_q35_gdn_recur_global(void *, int, tensor_spec_t *in,
                                         tensor_spec_t *out, void *node) {
  return emit(in, out, node, 32);
}

extern "C" bool local_gen_support_mc47_gdn_recur(void *, int) { return false; }
extern "C" int backend_api_mc47_gdn_recur_global(void *, int, tensor_spec_t *in,
                                         tensor_spec_t *out, void *node) {
  return emit(in, out, node, 32);
}

extern "C" bool local_gen_support_qwen38_gdn_recur(void *, int) { return false; }
extern "C" int backend_api_qwen38_gdn_recur_global(void *, int, tensor_spec_t *in,
                                         tensor_spec_t *out, void *node) {
  return emit(in, out, node, 48);
}
