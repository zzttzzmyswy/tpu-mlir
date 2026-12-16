//===----------------------------------------------------------------------===//
//
// Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
//
// TPU-MLIR is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

// CV84X6 static masked Qwen3.6-35B attention. Loaded by the offline
// exporter for this graph only. Use the same softmax as fattention_v1
// with the original K tile and the original BF16 rounding points.
#include "cv84x6_softmax.h"
#include "cv84x6_masked.h"

__KERNEL__ void qwen36_prefill(
    bf16 *out, bf16 *q, bf16 *k, bf16 *v, bf16 *mask,
    int qm, int kvm, int q_head, int kv_head, float sqrt_d,
    const int d, const int block_m, const int step, const int tile_base) {
  int core = tile_base + get_core_index();
  // Long tiles use both KV heads in parallel with half the query rows.
  // At 4 and 16 rows split each group of eight heads into two halves.
  const int m = block_m < 64 ? block_m : block_m / 2;
  const int h = block_m < 64 ? 4 : 8;
  int row = block_m < 64 ? 0 : (core / 2) * m;
  int head = block_m < 64 ? core * 4 : (core % 2) * 8;
  masked_tile(out, q, k, v, mask, qm, kvm, q_head, kv_head, sqrt_d,
              d, m, step, row, head, head / 8, h);
}
