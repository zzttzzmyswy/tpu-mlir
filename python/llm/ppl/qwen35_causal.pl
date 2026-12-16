#include "cv84x6_softmax.h"
#include "cv84x6_causal.h"

__KERNEL__ void qwen35_causal(
    bf16 *out, bf16 *q, bf16 *k, bf16 *v, fp32 *mask,
    int qm, int kvm, int q_head, int kv_head, float sqrt_d,
    const int d, const int m, const int cores) {
  assert(cores == 1 || cores == 2 || cores == 4);
  for (int tile = get_core_index(); tile < 4; tile += cores) {
    causal_tile(out, q, k, v, mask, qm, kvm, q_head, kv_head, sqrt_d,
                d, m, tile, 4, 128, 4, 0);
  }
}
