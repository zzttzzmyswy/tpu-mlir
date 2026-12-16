#include "cv84x6_softmax.h"
#include "cv84x6_masked.h"

__KERNEL__ void qwen38_prefill(
    bf16 *out, bf16 *q, bf16 *k, bf16 *v, bf16 *mask,
    int qm, int kvm, int q_head, int kv_head, float sqrt_d,
    const int d, const int block_m, const int step, const int cores) {
  assert(cores == 1 || cores == 2 || cores == 4);
  // Four independent local-memory tiles, distributed over the selected workers.
  for (int core = get_core_index(); core < 4; core += cores) {
    const int m = block_m > 128 ? 128 : block_m;
    for (int row = 0; row < qm; row += m) {
      masked_tile(out, q, k, v, mask, qm, kvm, q_head, kv_head, sqrt_d,
                  d, m, step, row, core * 6, core, 6);
    }
  }
}
