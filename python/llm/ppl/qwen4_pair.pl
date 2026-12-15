// Appended to the unmodified BF16 arithmetic of the in-tree
// lib/PplBackend/src/fattention_decode.pl. Cores 0/1 serve the first
// lane and 2/3 the second, each with two independent KV heads.
// Pass QH and KVH as kernel arguments, like the stock decode kernel.
// Constant folding KVH=2 can turn the strided NC-transpose load into
// a contiguous load, mixing the two interleaved heads. The host
// adapter validates and supplies 16/2 for every static variant.
__KERNEL__ void qwen4_pair(bf16 *q0, bf16 *k0, bf16 *v0, bf16 *m0,
                           bf16 *q1, bf16 *k1, bf16 *v1, bf16 *m1,
                           bf16 *y0, bf16 *y1,
                           int win, int qh, int kvh, const int tile) {
  if (get_core_index() < 2) {
    flash_attention_decode<bf16>(y0, q0, k0, v0, m0, 1, 1, win, qh, kvh,
                                0.0625f, 1, 2, 256, 0, 1, tile, 8, 1, nullptr, 0);
  } else {
    flash_attention_decode<bf16>(y1, q1, k1, v1, m1, 1, 1, win, qh, kvh,
                                0.0625f, 1, 2, 256, 0, 1, tile, 8, 1, nullptr, 0);
  }
}
