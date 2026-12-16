//===----------------------------------------------------------------------===//
//
// Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
//
// TPU-MLIR is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

// CV84X6 Qwen3.6 causal Prefill. Keep the online FP32 softmax, BF16
// operands and K reduction order of fattention_prefill_bf16.
#include "cv84x6_softmax.h"
#include "cv84x6_causal.h"

__KERNEL__ void qwen36_causal(
    bf16 *out, bf16 *q, bf16 *k, bf16 *v, fp32 *mask,
    int qm, int kvm, int q_head, int kv_head, float sqrt_d,
    const int d, const int m, const int h, const int tile_base) {
  causal_tile(out, q, k, v, mask, qm, kvm, q_head, kv_head, sqrt_d,
              d, m, tile_base + get_core_index(), h, 64, 8, 1);
}
