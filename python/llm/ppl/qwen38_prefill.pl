// CV84X6 static explicit-mask Qwen3.8-27B prefill attention (qh=24, kvh=4, d=256).
// Preserves the exact BF16 online softmax, K tile width, and rounding points of
// stock fattention_v1_bf16. Each of the 4 cores owns 1 KV head (6 Q heads).
#include "ppl.h"
#include "ppl_wrapper_func.h"
using namespace ppl;

void exp_nonpositive(tensor<bf16> &y, tensor<bf16> &x, dim4 *s) {
  auto z = make_tensor<bf16>(s, s);
  auto v = make_tensor<bf16>(s, s);
  auto u = make_tensor<bf16>(s, s);
  auto t = make_tensor<bf16>(s, s);
  auto b = make_tensor<uint16>(s, s);
  auto w = make_tensor<bf16>(s, s);
  auto p = make_tensor<bf16>(s, s);
  auto bias = make_tensor<bf16>(s, s);
  auto bits = make_tensor<bf16>(s, s);
  tiu::fmax(z, x, -3.40282e35f);
  tiu::fmul(v, z, 1.4426950f);
  tiu::floor(u, v);
  tiu::fadd(bias, u, 127.0f);
  tiu::fmul(bits, bias, 128.0f);
  tiu::cast(b, bits);
  tiu::fmul(t, u, 0.69314718f);
  tiu::fsub(w, z, t);
  tiu::fexp_base(p, w);
  auto scale = b.view<bf16>();
  tiu::fmul(y, p, scale);
}

__KERNEL__ void qwen38_prefill(
    bf16 *out, bf16 *q, bf16 *k, bf16 *v, bf16 *mask,
    int qm, int kvm, int q_head, int kv_head, float sqrt_d,
    const int d, const int block_m, const int step) {
  int core = get_core_index();
  const int m = block_m > 128 ? 128 : block_m;
  const int h = 6;
  const int head = core * 6;

  dim4 q_all = {qm, q_head, 1, d}, kv_all = {kvm, kv_head, 1, d};
  dim4 mask_all = {1, qm, 1, kvm};
  auto Q = gtensor<bf16>(q_all, GLOBAL, q);
  auto K = gtensor<bf16>(kv_all, GLOBAL, k);
  auto V = gtensor<bf16>(kv_all, GLOBAL, v);
  auto M = gtensor<bf16>(mask_all, GLOBAL, mask);
  auto Y = gtensor<bf16>(q_all, GLOBAL, out);
  dim4 q_tile = {m, h, 1, d};
  dim4 kv_tile = {step, 1, 1, d}, kv_local = {1, step, 1, d};
  dim4 qs = {h, m, 1, d}, ms = {1, m, 1, step};
  dim4 cells = {h, m, 1, 1}, scores = {h, m, 1, step};
  dim4 qgroup = {1, m, 1, d}, pgroup = {1, m, 1, step};
  dim4 qflat = {1, h * m, 1, d}, pflat = {1, h * m, 1, step};

  for (int row = 0; row < qm; row += m) {
    dim4 q_off = {row, head, 0, 0};
    auto query = tensor<bf16>(qs);
    dma::load_transpose_nc(query, Q.sub_view(q_tile, q_off));
    auto acc = tensor<bf16>(qs);
    auto maximum = tensor<bf16>(cells);
    auto norm = tensor<bf16>(cells);
    tiu::zero(acc);
    tiu::zero(norm);
    tiu::fill(maximum, -1.5e10f);
    for (int pos = 0; pos < kvm; pos += step) {
      ppl::enable_pipeline();
      dim4 kv_off = {pos, core, 0, 0};
      dim4 mask_off = {0, row, 0, pos};
      auto key = tensor<bf16>(kv_local);
      auto value = tensor<bf16>(kv_local);
      auto causal = tensor<bf16>(ms);
      dma::load_transpose_nc(key, K.sub_view(kv_tile, kv_off));
      dma::load_transpose_nc(value, V.sub_view(kv_tile, kv_off));
      dma::load(causal, M.sub_view(ms, mask_off));
      auto qk = tensor<fp32>(scores);
      if (m == 4) {
        dim4 o0 = {0, 0, 0, 0}, o1 = {1, 0, 0, 0}, o2 = {2, 0, 0, 0};
        dim4 o3 = {3, 0, 0, 0}, o4 = {4, 0, 0, 0}, o5 = {5, 0, 0, 0};
        auto d0 = qk.sub_view(pgroup, o0); auto l0 = query.sub_view(qgroup, o0);
        auto d1 = qk.sub_view(pgroup, o1); auto l1 = query.sub_view(qgroup, o1);
        auto d2 = qk.sub_view(pgroup, o2); auto l2 = query.sub_view(qgroup, o2);
        auto d3 = qk.sub_view(pgroup, o3); auto l3 = query.sub_view(qgroup, o3);
        auto d4 = qk.sub_view(pgroup, o4); auto l4 = query.sub_view(qgroup, o4);
        auto d5 = qk.sub_view(pgroup, o5); auto l5 = query.sub_view(qgroup, o5);
        tiu::fmm2(d0, l0, key, false, true, false);
        tiu::fmm2(d1, l1, key, false, true, false);
        tiu::fmm2(d2, l2, key, false, true, false);
        tiu::fmm2(d3, l3, key, false, true, false);
        tiu::fmm2(d4, l4, key, false, true, false);
        tiu::fmm2(d5, l5, key, false, true, false);
      } else {
        auto lhs = query.view(qflat);
        auto dst = qk.view(pflat);
        tiu::fmm2(dst, lhs, key, false, true, false);
      }
      auto scaled = tensor<fp32>(scores);
      auto bias = tensor<fp32>(ms);
      auto score = tensor<bf16>(scores);
      tiu::fmul(scaled, qk, sqrt_d);
      tiu::cast(bias, causal);
      tiu::fadd(scaled, scaled, bias);
      tiu::cast(score, scaled);
      auto peak = tensor<bf16>(cells);
      auto next = tensor<bf16>(cells);
      auto delta = tensor<bf16>(cells);
      auto alpha = tensor<bf16>(cells);
      auto previous = tensor<bf16>(cells);
      quick_pooling(peak, score, &scores, &scores, -1.5e10f, 0);
      tiu::fmax(next, maximum, peak);
      tiu::fsub(delta, maximum, next);
      tiu::move(maximum, next);
      exp_nonpositive(alpha, delta, &cells);
      tiu::fmul(acc, acc, alpha);
      tiu::fmul(previous, norm, alpha);
      auto diff = tensor<bf16>(scores);
      auto p = tensor<bf16>(scores);
      auto sum = tensor<bf16>(cells);
      tiu::fsub(diff, score, next);
      exp_nonpositive(p, diff, &scores);
      quick_pooling(sum, p, &scores, &scores, 0, 1);
      tiu::fadd(norm, previous, sum);
      auto pv = tensor<bf16>(qs);
      if (m == 4) {
        dim4 o0 = {0, 0, 0, 0}, o1 = {1, 0, 0, 0}, o2 = {2, 0, 0, 0};
        dim4 o3 = {3, 0, 0, 0}, o4 = {4, 0, 0, 0}, o5 = {5, 0, 0, 0};
        auto d0 = pv.sub_view(qgroup, o0), l0 = p.sub_view(pgroup, o0);
        auto d1 = pv.sub_view(qgroup, o1), l1 = p.sub_view(pgroup, o1);
        auto d2 = pv.sub_view(qgroup, o2), l2 = p.sub_view(pgroup, o2);
        auto d3 = pv.sub_view(qgroup, o3), l3 = p.sub_view(pgroup, o3);
        auto d4 = pv.sub_view(qgroup, o4), l4 = p.sub_view(pgroup, o4);
        auto d5 = pv.sub_view(qgroup, o5), l5 = p.sub_view(pgroup, o5);
        tiu::fmm2(d0, l0, value);
        tiu::fmm2(d1, l1, value);
        tiu::fmm2(d2, l2, value);
        tiu::fmm2(d3, l3, value);
        tiu::fmm2(d4, l4, value);
        tiu::fmm2(d5, l5, value);
      } else {
        auto lhs = p.view(pflat);
        auto dst = pv.view(qflat);
        tiu::fmm2(dst, lhs, value);
      }
      tiu::fadd(acc, acc, pv);
    }
    auto denominator = tensor<fp32>(cells);
    auto inverse = tensor<fp32>(cells);
    auto factor = tensor<bf16>(cells);
    auto result = tensor<bf16>(qs);
    tiu::cast(denominator, norm);
    tiu::fdiv(inverse, 1.0f, denominator, 3);
    tiu::cast(factor, inverse);
    tiu::fmul(result, acc, factor);
    dma::store_transpose_nc(Y.sub_view(q_tile, q_off), result);
  }
}
