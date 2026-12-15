// CV84X6 static masked Qwen3.5 Dense attention (qh=16, kvh=4, d=256).
// Each core owns 1 KV head and 4 Q heads. Keeps the exact softmax and K tile
// reduction order of fattention_v1_bf16 while flattening the 4 Q heads into one fmm2.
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

static void q35_prefill_tile(
    bf16 *out, bf16 *q, bf16 *k, bf16 *v, bf16 *mask,
    int qm, int kvm, int q_head, int kv_head, float sqrt_d,
    const int d, const int m, const int step, int row) {
  int core = get_core_index();
  const int h = 4;
  const int head = core * 4;

  dim4 q_all = {qm, q_head, 1, d}, kv_all = {kvm, kv_head, 1, d};
  dim4 mask_all = {1, qm, 1, kvm};
  auto Q = gtensor<bf16>(q_all, GLOBAL, q);
  auto K = gtensor<bf16>(kv_all, GLOBAL, k);
  auto V = gtensor<bf16>(kv_all, GLOBAL, v);
  auto M = gtensor<bf16>(mask_all, GLOBAL, mask);
  auto Y = gtensor<bf16>(q_all, GLOBAL, out);

  dim4 q_tile = {m, h, 1, d}, q_off = {row, head, 0, 0};
  dim4 kv_tile = {step, 1, 1, d}, kv_local = {1, step, 1, d};
  dim4 qs = {h, m, 1, d}, ms = {1, m, 1, step};
  dim4 cells = {h, m, 1, 1}, scores = {h, m, 1, step};
  dim4 qgroup = {1, m, 1, d}, pgroup = {1, m, 1, step};
  dim4 qflat = {1, h * m, 1, d}, pflat = {1, h * m, 1, step};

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
      for (int j = 0; j < h; ++j) {
        dim4 off = {j, 0, 0, 0};
        auto lhs = p.sub_view(pgroup, off);
        auto dst = pv.sub_view(qgroup, off);
        tiu::fmm2(dst, lhs, value);
      }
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

__KERNEL__ void qwen35_prefill(
    bf16 *out, bf16 *q, bf16 *k, bf16 *v, bf16 *mask,
    int qm, int kvm, int q_head, int kv_head, float sqrt_d,
    const int d, const int block_m, const int step) {
  if (block_m == 256) {
    q35_prefill_tile(out, q, k, v, mask, qm, kvm, q_head, kv_head, sqrt_d, d, 128, step, 0);
    q35_prefill_tile(out, q, k, v, mask, qm, kvm, q_head, kv_head, sqrt_d, d, 128, step, 128);
  } else {
    q35_prefill_tile(out, q, k, v, mask, qm, kvm, q_head, kv_head, sqrt_d, d, block_m, step, 0);
  }
}
