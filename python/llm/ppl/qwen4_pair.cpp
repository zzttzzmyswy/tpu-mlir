// Code generation adapter for the static pair PPL kernel. Loaded only by
// tpuc-opt. The resulting BModel contains four ordinary command streams.
#include "qwen4_pair.h"
#include "tpu_mlir/Backend/BM168x/Param.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

constexpr int kBf16 = 8; // tensor_spec_t::dtype in the BM168x ABI
extern "C" void ppl_set_node(void *);
extern "C" bool local_gen_support_qwen4_pair(void *, int) { return false; }

static void check(const tensor_spec_t &spec, std::initializer_list<int> dims) {
  if (spec.dtype != kBf16 || spec.dims != int(dims.size()) ||
      !std::equal(dims.begin(), dims.end(), spec.shape)) {
    std::fprintf(stderr, "Unexpected Qwen4 pair BF16 tensor layout\n");
    std::abort();
  }
}
extern "C" int backend_api_qwen4_pair_global(void *, int, tensor_spec_t *in,
                                             tensor_spec_t *out, void *node) {
  const int n = in[1].shape[1];
  if (n != 64 && n != 128 && n != 512 && n != 2304)
    std::abort();
  for (int i = 0; i < 2; i++) {
    check(in[4 * i], {1, 1, 16, 256});
    check(in[4 * i + 1], {1, n, 2, 256});
    check(in[4 * i + 2], {1, n, 2, 256});
    check(in[4 * i + 3], {1, 1, 1, n});
    check(out[i], {1, 1, 4096});
  }
  ppl_set_node(node);
  int rc =
      qwen4_pair(in[0].addr, in[1].addr, in[2].addr, in[3].addr, in[4].addr,
                 in[5].addr, in[6].addr, in[7].addr, out[0].addr, out[1].addr,
                 n, 16, 2, std::min(n / 2, 1024), CV84X6_NUM_CORES);
  if (rc)
    std::abort();
  return rc;
}
