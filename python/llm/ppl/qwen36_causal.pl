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
#include "ppl.h"
#include "ppl_wrapper_func.h"
using namespace ppl;

// The input is a score minus the running maximum or a difference
// between consecutive maxima. The integer exponent u is non-positive.
// For -127 <= u <= 0 both u+127 and (u+127)*2^23 are exact FP32 integers.
// Below that interval the unsigned cast saturates to zero, just like
// clamping u to -127 before the shift. Do not clamp the residual.
void exp_nonpositive(tensor<fp32> &y, tensor<fp32> &x, dim4 *s) {
  auto z = make_tensor<fp32>(s, s);
  auto v = make_tensor<fp32>(s, s);
  auto u = make_tensor<fp32>(s, s);
  auto t = make_tensor<fp32>(s, s);
  auto b = make_tensor<uint32>(s, s);
  auto w = make_tensor<fp32>(s, s);
  auto p = make_tensor<fp32>(s, s);
  auto bias = make_tensor<fp32>(s, s);
  auto bits = make_tensor<fp32>(s, s);
  tiu::fmax(z, x, -3.40282e35f);
  tiu::fmul(v, z, 1.4426950f);
  tiu::floor(u, v);
  tiu::fadd(bias, u, 127.0f);
  tiu::fmul(bits, bias, 8388608.0f);
  tiu::cast(b, bits);
  tiu::fmul(t, u, 0.69314718f);
  tiu::fsub(w, z, t);
  tiu::fexp_base(p, w);
  auto scale = b.view<fp32>();
  tiu::fmul(y, p, scale);
}

__KERNEL__ void qwen36_causal(
    bf16 *out, bf16 *q, bf16 *k, bf16 *v, fp32 *mask,
    int qm, int kvm, int q_head, int kv_head, float sqrt_d,
    const int d, const int m, const int h) {
  int core = get_core_index();
  dim4 q_all = {qm, q_head, 1, d}, kv_all = {kvm, kv_head, 1, d};
  dim4 mask_all = {1, 128, 1, 128};
  auto Q = gtensor<bf16>(q_all, GLOBAL, q);
  auto K = gtensor<bf16>(kv_all, GLOBAL, k);
  auto V = gtensor<bf16>(kv_all, GLOBAL, v);
  auto M = gtensor<fp32>(mask_all, GLOBAL, mask);
  auto Y = gtensor<bf16>(q_all, GLOBAL, out);
  dim4 max_cells = {8, 64, 1, 1}, max_q = {8, 64, 1, d};
  dim4 max_mask = {1, 64, 1, 64}, max_scores = {8, 64, 1, 64};
  dim4 q_tile = {m, h, 1, d};
  dim4 kv_tile = {m, 1, 1, d}, kv_local = {1, m, 1, d};
  dim4 qs = {h, m, 1, d}, ms = {1, m, 1, m};
  dim4 cells = {h, m, 1, 1}, scores = {h, m, 1, m};
  dim4 qgroup = {1, m, 1, d}, pgroup = {1, m, 1, m};
  dim4 qflat = {1, h * m, 1, d}, pflat = {1, h * m, 1, m};
  // Every causal frontier falls exactly on a tile. Only the last K
  // block intersects it and each core needs the same FP32 template.
  dim4 zero = {0, 0, 0, 0};
  auto causal = make_tensor<fp32>(max_mask, ms);
  dma::load(causal, M.sub_view(ms, zero));
  // A single query tile splits the sixteen heads four ways. Otherwise
  // run the two KV groups in opposite row order on the four cores:
  // early and late rows pair up to the same number of K tiles.
  for (int group = 0; group < (h == 4 ? 1 : 2); ++group) {
    int head = h == 4 ? core * 4 : group * 8;
    int first = h == 4 ? 0 : (group == 0 ? core : 3 - core) * m;
    for (int row = first; row < qm; row += 4 * m) {
      dim4 q_off = {row, head, 0, 0};
      auto query = make_tensor<bf16>(max_q, qs);
      dma::load_transpose_nc(query, Q.sub_view(q_tile, q_off));
      auto acc = make_tensor<fp32>(max_q, qs);
      auto maximum = make_tensor<fp32>(max_cells, cells);
      auto norm = make_tensor<fp32>(max_cells, cells);
      tiu::zero(acc);
      tiu::zero(norm);
      tiu::fill(maximum, -1.0e9f);
      int end = kvm - qm + row + m;
      // V overlaps QK. Once QK has consumed K, prefetch the next
      // K block while the current softmax and PV run.
      dim4 first_offset = {0, head / 8, 0, 0};
      auto key = tensor<bf16>(kv_local);
      dma::load_transpose_nc(key, K.sub_view(kv_tile, first_offset));
      for (int pos = 0; pos < end; pos += m) {
        ppl::parallel_start();
        dim4 kv_off = {pos, head / 8, 0, 0};
        auto value = tensor<bf16>(kv_local);
        dma::load_transpose_nc(value, V.sub_view(kv_tile, kv_off));
        auto qk = make_tensor<fp32>(max_scores, scores);
        if (m == 4) {
          for (int j = 0; j < h; ++j) {
            dim4 off = {j, 0, 0, 0};
            auto lhs = query.sub_view(qgroup, off);
            auto dst = qk.sub_view(pgroup, off);
            tiu::fmm2(dst, lhs, key, false, true, false);
          }
        } else {
          auto lhs = query.view(qflat);
          auto dst = qk.view(pflat);
          tiu::fmm2(dst, lhs, key, false, true, false);
        }
        auto score = make_tensor<fp32>(max_scores, scores);
        tiu::fmul(score, qk, sqrt_d);
        ppl::parallel_end();
        ppl::parallel_start();
        if (pos + m < end) {
          dim4 next_offset = {pos + m, head / 8, 0, 0};
          dma::load_transpose_nc(key, K.sub_view(kv_tile, next_offset));
        } else {
          tiu::fadd(score, score, causal);
        }
        // Use the runtime width for quick_pooling. Specializing a
        // four-column FP32 fill would generate an unaligned command.
        dim4 pool_shape = {h, m, 1, min(m, end - pos)};
        auto peak = make_tensor<fp32>(max_cells, cells);
        auto next = make_tensor<fp32>(max_cells, cells);
        auto delta = make_tensor<fp32>(max_cells, cells);
        auto alpha = make_tensor<fp32>(max_cells, cells);
        auto previous = make_tensor<fp32>(max_cells, cells);
        quick_pooling(peak, score, &max_scores, &pool_shape, -1.0e9f, 0);
        tiu::fmax(next, maximum, peak);
        tiu::fsub(delta, maximum, next);
        tiu::move(maximum, next);
        exp_nonpositive(alpha, delta, &cells);
        tiu::fmul(acc, acc, alpha);
        tiu::fmul(previous, norm, alpha);
        auto diff = make_tensor<fp32>(max_scores, scores);
        auto p = make_tensor<fp32>(max_scores, scores);
        auto sum = make_tensor<fp32>(max_cells, cells);
        tiu::fsub(diff, score, next);
        exp_nonpositive(p, diff, &scores);
        quick_pooling(sum, p, &max_scores, &pool_shape, 0, 1);
        tiu::fadd(norm, previous, sum);
        auto p16 = make_tensor<bf16>(max_scores, scores);
        tiu::cast(p16, p);
        auto pv = make_tensor<fp32>(max_q, qs);
        if (m == 4) {
          for (int j = 0; j < h; ++j) {
            dim4 off = {j, 0, 0, 0};
            auto lhs = p16.sub_view(pgroup, off);
            auto dst = pv.sub_view(qgroup, off);
            tiu::fmm2(dst, lhs, value);
          }
        } else {
          auto lhs = p16.view(pflat);
          auto dst = pv.view(qflat);
          tiu::fmm2(dst, lhs, value);
        }
        tiu::fadd(acc, acc, pv);
        ppl::parallel_end();
      }
      auto result = make_tensor<bf16>(max_q, qs);
      tiu::fdiv(norm, 1.0f, norm, 3);
      tiu::fmul(acc, acc, norm);
      tiu::cast(result, acc);
      dma::store_transpose_nc(Y.sub_view(q_tile, q_off), result);
    }
  }
}
