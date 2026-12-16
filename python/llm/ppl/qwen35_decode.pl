// CV84X6 Qwen3.5 Dense Decode FA (qh=16, kvh=4, d=256) overriding fattention_decode_bf16.
// Adds sequential dma::load on completed 2048-row packed KV pages, K-prefetch overlap
// across parallel zones, and 8-tile mask caching while preserving exact FP32 online softmax.
#define CV84X6_DECODE_LSE 0
#include "cv84x6_decode.h"

__KERNEL__ void fattention_decode_bf16(bf16 *ptr_out, bf16 *ptr_q, bf16 *ptr_k,
                                       bf16 *ptr_v, bf16 *ptr_mask, int b, int qm,
                                       int kvm, int q_head, int kv_head,
                                       float sqrt_d, int has_mask,
                                       const int g_core_num, const int d,
                                       const int keep_dim, const int block_m,
                                       const int block_k, const int block_qh,
                                       const int block_kh) {
  assert(b == 1 && qm == 1 && has_mask && d == 256);
  assert(q_head == 16 && kv_head == 4 && (g_core_num == 1 || g_core_num == 2 || g_core_num == 4));
  assert(block_m == 1 && block_qh == 4 && block_kh == 1);
  // Keep K tile <= 1024 so no tile ever straddles a 2048-row packed page boundary.
  assert(kvm < 8448 || block_k >= 512);
  int prefix = 0;
  if (kvm == 8448) prefix = 4096;
  if (kvm == 12544) prefix = 8192;
  if (kvm == 16640) prefix = 12288;
  if (kvm == 24832) prefix = 16384;
  if (kvm == 33024) prefix = 24576;
  if (kvm == 49408) prefix = 32768;
  if (kvm == 65792) prefix = 49152;
  if (kvm == 98560) prefix = 65536;
  if (kvm == 131072) prefix = 98304;
  decode_attention<bf16>(ptr_out, ptr_q, ptr_k, ptr_v, ptr_mask, b, qm, kvm,
                         q_head, kv_head, sqrt_d, has_mask, g_core_num, d,
                         keep_dim, block_m, min(block_k, 1024), block_qh, block_kh,
                         prefix);
}
