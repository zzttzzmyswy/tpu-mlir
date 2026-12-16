// Private compiler hook for Qwen3.8-27B causal Prefill FA.
#include "qwen38_causal.h"

#include <cstdio>
#include <cstdlib>

using Addr = unsigned long long;

extern "C" int fattention_prefill_bf16(Addr out, Addr q, Addr k, Addr v,
                                       Addr mask, int batch, int qm, int kvm,
                                       float scale, int /*keep_dim*/, int cores,
                                       int qh, int kvh, int dim, int block_m,
                                       int /*block_qh*/, int /*block_kh*/,
                                       int mask_size) {
  bool square = qm == kvm && (qm == 256 || qm == 512 || qm == 1024);
  bool full = qm == 2048 && kvm >= qm && kvm <= 16384 && kvm % qm == 0;
  if (batch != 1 || cores != CV84X6_NUM_CORES || qh != 24 || kvh != 4 || dim != 256 ||
      mask_size != 128 || block_m != 64 || scale != 0.0625f ||
      !(square || full)) {
    std::fprintf(stderr, "Unsupported Qwen3.8 causal attention shape %d x %d\n",
                 qm, kvm);
    std::abort();
  }
  return qwen38_causal(out, q, k, v, mask, qm, kvm, qh, kvh, scale, dim,
                       qm < 64 ? qm : 64, cores);
}
