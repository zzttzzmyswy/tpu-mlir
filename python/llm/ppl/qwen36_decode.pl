//===----------------------------------------------------------------------===//
//
// Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
//
// TPU-MLIR is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

#define CV84X6_DECODE_LSE 1
#include "cv84x6_decode.h"

__KERNEL__ void fattention_v2_bf16_lse(bf16 *ptr_out, bf16 *ptr_q, bf16 *ptr_k,
                                       bf16 *ptr_v, bf16 *ptr_mask,
                                       fp32 *ptr_lse, int b, int qm, int kvm,
                                       int q_head, int kv_head, float sqrt_d,
                                       int has_mask, const int g_core_num,
                                       const int d, const int keep_dim,
                                       const int block_m, const int block_k,
                                       const int block_qh, const int block_kh) {
  assert(b == 1 && qm == 1 && has_mask && d == 256);
  assert(q_head == 32 && kv_head == 4 && (g_core_num == 1 || g_core_num == 2 || g_core_num == 4));
  // The LSE ABI suggests all local heads (4, 2 or 1 KV heads).
  // Iterate one KV group at a time to bound SRAM and preserve reduction order.
  assert(block_m == 1 && block_kh > 0 && block_qh == 8 * block_kh);
  // No K tile may straddle the boundary of a 2048-pair page.
  assert(kvm < 4096 || block_k >= 512);
  // kvm counts even/odd pairs. Only pages guaranteed complete by
  // the previous stage can be reordered. The tail, including the
  // current token, stays in the original interleaved layout.
  int prefix = 0;
  // Keep the 8448-token window canonical. Packing its lone full
  // page did not improve the 8K single- or four-lane benchmark.
  if (kvm == 6272) prefix = 4096;
  if (kvm == 8320) prefix = 6144;
  if (kvm == 12416) prefix = 8192;
  if (kvm == 16512) prefix = 12288;
  if (kvm == 24704) prefix = 16384;
  if (kvm == 32896) prefix = 24576;
  if (kvm == 49280) prefix = 32768;
  if (kvm == 65536) prefix = 49152;
  decode_attention<bf16>(ptr_out, ptr_q, ptr_k, ptr_v, ptr_mask, b, qm, kvm,
                         q_head, kv_head, sqrt_d, has_mask, g_core_num, d,
                         keep_dim, block_m, min(block_k, 512), 8, 1,
                         ptr_lse, prefix);
}
