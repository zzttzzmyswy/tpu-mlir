#include "cv84x6_softmax.h"
#include "cv84x6_masked.h"

__KERNEL__ void qwen35_prefill(
    bf16 *out, bf16 *q, bf16 *k, bf16 *v, bf16 *mask,
    int qm, int kvm, int q_head, int kv_head, float sqrt_d,
    const int d, const int block_m, const int step, const int cores) {
  assert(cores == 1 || cores == 2 || cores == 4);
  // Four independent local-memory tiles, distributed over the selected workers.
  for (int core = get_core_index(); core < 4; core += cores) {
    if (block_m == 256) {
      masked_tile(out, q, k, v, mask, qm, kvm, q_head, kv_head, sqrt_d, d, 128, step, 0, core * 4, core, 4);
      masked_tile(out, q, k, v, mask, qm, kvm, q_head, kv_head, sqrt_d, d, 128, step, 128, core * 4, core, 4);
    } else {
      masked_tile(out, q, k, v, mask, qm, kvm, q_head, kv_head, sqrt_d, d, block_m, step, 0, core * 4, core, 4);
    }
  }
}
