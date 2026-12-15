// Private compiler hook for MiniCPM-V-4.7 static explicit-mask prefill FA.
#include "minicpmv47_prefill.h"

#include <cstdio>
#include <cstdlib>

using Addr = unsigned long long;

extern "C" int fattention_v1_bf16(Addr out, Addr q, Addr k, Addr v, Addr mask,
                                  int batch, int qm, int kvm, int qh, int kvh,
                                  float scale, int has_mask, int cores, int dim,
                                  int /*keep_dim*/, int /*block_m*/, int /*block_k*/,
                                  int /*block_qh*/, int /*block_kh*/) {
  const int step = qm == 256 ? 128 : qm;
  if (batch != 1 || cores != 4 || !has_mask || qh != 16 || kvh != 2 ||
      dim != 256 || scale != 0.0625f ||
      (qm != 4 && qm != 16 && qm != 64 && qm != 128 && qm != 256) ||
      kvm < qm || kvm > 131072 || kvm % step || (qm < 64 && kvm > qm * 4160)) {
    std::fprintf(stderr, "Unsupported MiniCPM-V-4.7 masked attention shape %d x %d\n", qm, kvm);
    std::abort();
  }
  return minicpmv47_prefill(out, q, k, v, mask, qm, kvm, qh, kvh, scale, dim, qm, step);
}
