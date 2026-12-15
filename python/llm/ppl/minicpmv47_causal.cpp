// Private compiler hook for MiniCPM-V-4.7 static causal prefill FA.
#include "minicpmv47_causal.h"

#include <cstdio>
#include <cstdlib>

using Addr = unsigned long long;

extern "C" int fattention_prefill_bf16(Addr out, Addr q, Addr k, Addr v, Addr mask,
                                       int batch, int qm, int kvm, float scale,
                                       int /*keep_dim*/, int cores, int qh, int kvh, int dim,
                                       int block_m, int /*block_qh*/, int /*block_kh*/, int mask_size) {
  bool square = qm == kvm && (qm == 4 || qm == 16 || qm == 64 || qm == 256 ||
                              qm == 512 || qm == 1024);
  bool full = qm == 2048 && kvm >= qm && kvm <= 16384 && kvm % qm == 0;
  if (batch != 1 || cores != 4 || qh != 16 || kvh != 2 || dim != 256 ||
      mask_size != 128 || block_m != 64 || scale != 0.0625f || !(square || full)) {
    std::fprintf(stderr, "Unsupported MiniCPM-V-4.7 causal attention shape %d x %d\n", qm, kvm);
    std::abort();
  }
  return minicpmv47_causal(out, q, k, v, mask, qm, kvm, qh, kvh, scale, dim,
                           qm < 64 ? qm : 64, qm <= 64 ? 4 : 8);
}
