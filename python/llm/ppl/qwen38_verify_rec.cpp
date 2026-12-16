// Codegen adapter for Qwen3.8-27B multi-row MTP verify GDN PPL kernel.
#include "qwen38_verify_rec.h"
#include "tpu_mlir/Backend/BM168x/Param.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

constexpr int kBf16 = 8;
extern "C" void ppl_set_node(void *);
extern "C" bool local_gen_support_qwen38_verify_rec(void *, int) { return false; }

static void check(const tensor_spec_t &spec, std::initializer_list<int> dims) {
  if (spec.dtype != kBf16 || spec.dims != int(dims.size()) ||
      !std::equal(dims.begin(), dims.end(), spec.shape)) {
    std::fprintf(stderr, "Unexpected Qwen3.8 verify_rec BF16 tensor layout\n");
    std::abort();
  }
}

extern "C" int backend_api_qwen38_verify_rec_global(void *, int,
                                                    tensor_spec_t *in,
                                                    tensor_spec_t *out,
                                                    void *node) {
  int live = in[0].shape[1];
  if (live < 2 || live > 4)
    std::abort();
  check(in[0], {1, live, 16, 128});
  check(in[1], {1, live, 16, 128});
  check(in[2], {1, live, 48, 128});
  check(in[3], {1, live, 48});
  check(in[4], {1, live, 48});
  check(in[5], {1, 48, 128, 128});
  check(out[0], {1, live, 48, 128});
  for (int r = 1; r < live; ++r) {
    check(out[r], {1, 48, 128, 128});
  }
  uint64_t ckpt1 = out[1].addr;
  uint64_t ckpt2 = live > 2 ? out[2].addr : ckpt1;
  uint64_t ckpt3 = live > 3 ? out[3].addr : ckpt2;
  ppl_set_node(node);
  int rc = qwen38_verify_rec(out[0].addr, in[5].addr, ckpt1, ckpt2, ckpt3,
                             in[0].addr, in[1].addr, in[2].addr, in[3].addr,
                             in[4].addr, live, CV84X6_NUM_CORES);
  if (rc) {
    std::fprintf(stderr, "Qwen3.8 verify_rec codegen failed: %d\n", rc);
    std::abort();
  }
  return rc;
}
