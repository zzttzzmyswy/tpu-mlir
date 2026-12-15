#include "ppl.h"
#include "ppl_wrapper_func.h"
using namespace ppl;

// Qwen3.6 router, exclusively for nonnegative finite probabilities.
// Per rank choose the maximum value, then the smallest matching index.
// No epsilon, quantization, or approximate ordering. Preserve original bits.
__KERNEL__ void allsort_topk_fp32(fp32 *ptr_input, fp32 *value_output, int32_t *index_output,
                                 fp32 *value_buffer, int32_t *index_buffer,
                                 uint32_t *scatter_index_buffer, int32_t *seq_index_buffer,
                                 int batch, int select, const int tile_select, const int k,
                                 const int core_num) {
  assert(k == 8 && tile_select == 256 && select == 256);
  int core = get_core_index();
  int rows = div_up(batch, core_num);
  int count = min(rows, batch - core * rows);
  dim4 in_shape = {1, batch, 1, 256};
  dim4 out_shape = {1, batch, 1, 8};
  auto input = gtensor<fp32>(in_shape, GLOBAL, ptr_input);
  auto values = gtensor<fp32>(out_shape, GLOBAL, value_output);
  auto indices = gtensor<int32_t>(out_shape, GLOBAL, index_output);
  const int tile = 16;
  dim4 shape = {1, tile, 1, 256};
  dim4 scalar = {1, tile, 1, 1};
  dim4 result_shape = {1, tile, 1, 8};
  auto scores = tensor<fp32>(shape);
  auto arange = tensor<int32_t>(shape);
  auto seq = tensor<fp32>(shape);
  auto repeated = tensor<fp32>(shape);
  auto matched = tensor<fp32>(shape);
  auto best = tensor<fp32>(scalar);
  auto vids = tensor<fp32>(scalar);
  auto result = tensor<fp32>(result_shape);
  auto result_idx = tensor<int32_t>(result_shape);
  dim4 stride = get_stride<fp32>(scalar, TPU_ALIGN);
  dim4 bcast = {stride.n, stride.c, 0, 0};
  arange_broadcast(arange, tile, 0, 1, 256);
  tiu::cast(seq, arange);
  tiu::fmul(seq, seq, -1.0f);
  float neg = -10000.0f;
  for (int r = 0; r < count; r += tile) {
    int valid = min(tile, count-r);
    dim4 real = {1, valid, 1, 256};
    dim4 cell = {1, valid, 1, 1};
    dim4 save = {1, valid, 1, 8};
    dim4 offset = {0, core * rows + r, 0, 0};
    dma::load(scores.view(real), input.sub_view(real, offset));
    for (int t = 0; t < k; t++) {
      dim4 off = {0,0,0,t};
      quick_pooling(best.view(cell), scores.view(real), &shape, &real, neg, 0);
      tiu::move(repeated.view(real), best.view(real, bcast));
      tiu::eq_select(matched.view(real), scores.view(real), repeated.view(real), seq.view(real), neg);
      quick_pooling(vids.view(cell), matched.view(real), &shape, &real, neg, 0);
      tiu::move(repeated.view(real), vids.view(real, bcast));
      tiu::eq_select(scores.view(real), seq.view(real), repeated.view(real), neg, scores.view(real));
      tiu::move(result.sub_view(cell, off), best.view(cell));
      tiu::fmul(vids.view(cell), vids.view(cell), -1.0f);
      tiu::cast(result_idx.sub_view(cell, off), vids.view(cell));
    }
    dma::store(values.sub_view(save, offset), result.view(save));
    dma::store(indices.sub_view(save, offset), result_idx.view(save));
  }
}
