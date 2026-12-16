// CV84X6 Qwen3.8-27B Decode FA (qh=24, kvh=4, d=256) with 2048-row KV page
// contiguous reads and 8-tile mask caching. Bit-exact FP32 online softmax.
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
  assert(q_head == 24 && kv_head == 4 && (g_core_num == 1 || g_core_num == 2 || g_core_num == 4));
  assert(block_m == 1 && block_qh == 6 && block_kh == 1);
  assert(kvm < 12544 || (block_k <= 2048 && (2048 % block_k) == 0));
  int prefix = 0;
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
                         keep_dim, block_m, block_k, block_qh, block_kh,
                         prefix);
}
