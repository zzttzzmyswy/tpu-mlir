// Code generation adapter for the static GDN PPL kernel. Loaded only by
// tpuc-opt. The resulting BModel contains four ordinary command streams.
#include "qwen4_gdn.h"
#include "tpu_mlir/Backend/BM168x/Param.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

constexpr int kBf16 = 8; // tensor_spec_t::dtype in the BM168x ABI
extern "C" void ppl_set_node(void *);
extern "C" bool local_gen_support_qwen4_gdn(void *, int) { return false; }

static void check(const tensor_spec_t &spec, std::initializer_list<int> dims) {
  if (spec.dtype != kBf16 || spec.dims != int(dims.size()) ||
      !std::equal(dims.begin(), dims.end(), spec.shape)) {
    std::fprintf(stderr, "Unexpected Qwen4 GDN BF16 tensor layout\n");
    std::abort();
  }
}
extern "C" int backend_api_qwen4_gdn_global(void *, int, tensor_spec_t *in,
                                            tensor_spec_t *out, void *node) {
  int n = in[0].shape[1];
  if (n != 4 && n != 16 && n != 64 && n != 256 && n != 512 && n != 1024 &&
      n != 2048)
    std::abort();
  const int c = std::min(n, 64);
  const int steps = c == 4 ? 2 : c == 16 ? 4 : 6;
  check(in[0], {1, n, 16, 128});
  check(in[1], {1, n, 16, 128});
  check(in[2], {1, n, 32, 128});
  check(in[3], {1, n, 32});
  check(in[4], {1, n, 32});
  check(in[5], {1, 32, 128, 128});
  check(in[6], {c, c});
  check(in[7], {1, 1, c, c});
  check(in[8], {steps, 1, c, c});
  check(in[9], {1, 1, c, c});
  check(out[0], {1, n, 32, 128});
  check(out[1], {1, 32, 128, 128});
  // Route JIT commands to the CoreParallel stream selected by tpuc-opt.
  ppl_set_node(node);
  int rc = qwen4_gdn(in[0].addr, in[1].addr, in[2].addr, in[3].addr, in[4].addr,
                     in[5].addr, in[6].addr, in[7].addr, in[8].addr, in[9].addr,
                     out[0].addr, out[1].addr, n, CV84X6_NUM_CORES, c, steps);
  if (rc) {
    std::fprintf(stderr, "Qwen4 GDN codegen failed with status %d\n", rc);
    std::abort();
  }
  return rc;
}
