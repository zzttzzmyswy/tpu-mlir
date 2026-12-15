// CV84X6 Auxiliary Models (WeMM-Omni-0.9B) stateless FP16 chunked GDN
// (C=32, kh=16, vh=16, d=128). Identical geometry to aux_gdn_recur_bf16
// with FP32 normalization epsilon to avoid FP16 subnormal flush on padded rows.
#include "ppl.h"
#include "ppl_wrapper_func.h"
using namespace ppl;

template <typename T>
static void normalize_f32(tensor<T> &out, tensor<T> &in, const int query) {
  dim4 x = {1, 32, 1, 128};
  dim4 d = {1, 32, 1, 1};
  auto in_f = tensor<fp32>(x);
  auto sq = tensor<fp32>(x);
  auto fp = tensor<fp32>(d);
  tiu::cast(in_f, in);
  tiu::fmul(sq, in_f, in_f);
  quick_pooling(fp, sq, &x, &x, 0, 1);
  tiu::fadd(fp, fp, 1e-6f);
  tiu::frsqrt(fp, fp, 3);
  if (query)
    tiu::fmul(fp, fp, 0.08838834764831843f);
  tiu::fmul(sq, in_f, fp);
  tiu::cast(out, sq);
}

__KERNEL__ void aux_gdn_recur_f16(fp16 *pq, fp16 *pk, fp16 *pv, fp16 *pg,
                                  fp16 *pb, fp16 *ps, fp16 *pt, fp16 *pinc,
                                  fp16 *pm, fp16 *peye, fp16 *po,
                                  const int length, const int cores) {
  int core = get_core_index();
  assert(cores == 4 && length % 32 == 0);
  dim4 q_shape = {1, length, 1, 2048};
  dim4 gb_shape = {1, length, 1, 16};
  dim4 s_shape = {16, 128, 1, 128};
  dim4 masks_shape = {4, 32, 1, 32};
  dim4 s = {1, 128, 1, 128};
  dim4 x = {1, 32, 1, 128};
  dim4 at = {1, 32, 1, 32};
  dim4 k = {1, 128, 1, 32};
  dim4 d = {1, 32, 1, 1};
  dim4 one = {1, 1, 1, 1};
  dim4 lane = {1, 16, 1, 1};
  dim4 broadcast = {0, 0, 0, 0};
  dim4 half = {1, 16, 1, 16};
  dim4 hvec = {1, 16, 1, 128};
  dim4 zero = {0, 0, 0, 0};
  dim4 lower = {0, 16, 0, 0};
  dim4 corner = {0, 16, 0, 16};
  auto q = gtensor<fp16>(q_shape, GLOBAL, pq);
  auto key = gtensor<fp16>(q_shape, GLOBAL, pk);
  auto val = gtensor<fp16>(q_shape, GLOBAL, pv);
  auto beta = gtensor<fp16>(gb_shape, GLOBAL, pb);
  auto gates = gtensor<fp16>(gb_shape, GLOBAL, pg);
  auto inc_g = gtensor<fp16>(at, GLOBAL, pinc);
  auto t_g = gtensor<fp16>(at, GLOBAL, pt);
  auto tril = tensor<fp16>(at, TPU_ROW_ALIGN);
  auto tril_t = tensor<fp16>(at);
  auto inc = tensor<fp16>(at);
  dma::load(tril_t, t_g);
  dma::load(inc, inc_g);
  tiu::transpose_cw(tril, tril_t);
  auto st = gtensor<fp16>(s_shape, GLOBAL, ps);
  auto out = gtensor<fp16>(q_shape, GLOBAL, po);
  auto masks = tensor<fp16>(masks_shape);
  auto eye = tensor<fp16>(at);
  auto gm = gtensor<fp16>(masks_shape, GLOBAL, pm);
  dma::load(masks, gm);
  auto ge = gtensor<fp16>(at, GLOBAL, peye);
  dma::load(eye, ge);
  dim4 bank = {4, 128, 1, 128};
  dim4 so = {core * 4, 0, 0, 0};
  auto states = tensor<fp16>(bank);
  dma::load(states, st.sub_view(bank, so));
  for (int j = 0; j < length; j += 32) {
    ppl::enable_pipeline();
    dim4 tile = {1, 32, 1, 512};
    dim4 gtile = {1, 32, 1, 4};
    dim4 qo = {0, j, 0, core * 512};
    dim4 go = {0, j, 0, core * 4};
    auto qs = tensor<fp16>(tile);
    auto ks = tensor<fp16>(tile);
    auto vs = tensor<fp16>(tile);
    auto ys = tensor<fp16>(tile);
    auto gs = tensor<fp16>(gtile);
    auto bs = tensor<fp16>(gtile);
    dma::load(qs, q.sub_view(tile, qo));
    dma::load(ks, key.sub_view(tile, qo));
    dma::load(vs, val.sub_view(tile, qo));
    dma::load(gs, gates.sub_view(gtile, go));
    dma::load(bs, beta.sub_view(gtile, go));
    for (int head = 0; head < 4; head++) {
      dim4 qh = {0, 0, 0, head * 128};
      dim4 gh = {0, 0, 0, head};
      dim4 sh = {head, 0, 0, 0};
      auto state = states.sub_view(s, sh);
      auto qraw = tensor<fp16>(x);
      auto kraw = tensor<fp16>(x);
      auto V0 = tensor<fp16>(x);
      tiu::move(qraw, qs.sub_view(x, qh));
      tiu::move(kraw, ks.sub_view(x, qh));
      tiu::move(V0, vs.sub_view(x, qh));
      auto Q0 = tensor<fp16>(x);
      auto K0 = tensor<fp16>(x);
      normalize_f32<fp16>(Q0, qraw, 1);
      normalize_f32<fp16>(K0, kraw, 0);
      auto B = tensor<fp16>(d);
      auto E = tensor<fp16>(at);
      auto D = tensor<fp16>(at);
      auto EG = tensor<fp16>(d);
      auto KD = tensor<fp16>(d);
      auto decay = tensor<fp16>(one);
      auto G = tensor<fp16>(d);
      auto Gcum = tensor<fp16>(d);
      dim4 row = {1, 1, 1, 32};
      dim4 step_last = {0, 31, 0, 0};
      auto Gt = tensor<fp16>(row, TPU_ROW_ALIGN);
      auto Gdiff = tensor<fp16>(at);
      auto Ginc = tensor<fp16>(at);
      auto last = tensor<fp16>(one);
      auto last_rep = tensor<fp16>(lane);
      auto sub = tensor<fp16>(d);
      tiu::move(B, bs.sub_view(d, gh));
      tiu::move(G, gs.sub_view(d, gh));
      tiu::fmm2(Gcum, tril.view(TPU_ALIGN), G);
      tiu::transpose_cw(Gt, Gcum);
      tiu::fsub(Gdiff, Gcum, Gt.view(TPU_ALIGN));
      tiu::fmul(Ginc, Gdiff, inc);
      exp_no_overflow(E, Ginc, &at, &at);
      tiu::fmul(D, E, inc);
      exp_no_overflow(EG, Gcum, &d, &d);
      tiu::move_cross_lane(decay, EG.sub_view(one, step_last));
      tiu::move_cross_lane(last, Gcum.sub_view(one, step_last));
      tiu::broadcast(last_rep, last);
      tiu::fsub(sub, last_rep.view(d, broadcast), Gcum);
      exp_no_overflow(KD, sub, &d, &d);
      auto KB = tensor<fp16>(x);
      auto VB = tensor<fp16>(x);
      auto KBG = tensor<fp16>(x);
      auto KK = tensor<fp16>(at);
      auto KKD = tensor<fp16>(at);
      auto QK = tensor<fp16>(at);
      auto A = tensor<fp16>(at);
      auto Q = tensor<fp16>(x);
      auto Kdec = tensor<fp16>(x);
      auto Kt = tensor<fp16>(k, TPU_ROW_ALIGN);
      tiu::fmul(KB, K0, B);
      tiu::fmul(VB, V0, B);
      tiu::fmul(KBG, KB, EG);
      tiu::fmm2_nt(KK, KB, K0);
      tiu::fmul(KKD, KK, E);
      tiu::fmm2_nt(QK, Q0, K0);
      tiu::fmul(A, QK, D);
      tiu::fmul(Q, Q0, EG);
      tiu::fmul(Kdec, K0, KD);
      tiu::transpose_cw(Kt, Kdec);
      auto L0 = tensor<fp16>(at);
      auto R = tensor<fp16>(at);
      tiu::fmul(L0, KKD, masks.sub_view(at, zero));
      tiu::fsub(R, eye, L0);
      for (int t = 1; t < 4; t++) {
        dim4 mo = {t, 0, 0, 0};
        auto L = tensor<fp16>(at);
        auto AL = tensor<fp16>(at);
        auto ALA = tensor<fp16>(at);
        tiu::fmul(L, KKD, masks.sub_view(at, mo));
        tiu::fmm2(AL, R, L);
        tiu::fmm2(ALA, AL, R);
        tiu::fsub(R, R, ALA);
      }
      auto B0 = tensor<fp16>(half);
      auto B1 = tensor<fp16>(half);
      auto Cb = tensor<fp16>(half);
      tiu::move(B0, R.sub_view(half, zero));
      tiu::move(B1, R.sub_view(half, corner));
      tiu::move(Cb, KKD.sub_view(half, lower));
      auto U = tensor<fp16>(x);
      auto W = tensor<fp16>(x);
      auto CU = tensor<fp16>(hvec);
      auto CW = tensor<fp16>(hvec);
      auto V1 = tensor<fp16>(hvec);
      auto K1 = tensor<fp16>(hvec);
      tiu::fmm2(U.sub_view(hvec, zero), B0, VB.sub_view(hvec, zero));
      tiu::fmm2(W.sub_view(hvec, zero), B0, KBG.sub_view(hvec, zero));
      tiu::fmm2(CU, Cb, U.sub_view(hvec, zero));
      tiu::fmm2(CW, Cb, W.sub_view(hvec, zero));
      tiu::fsub(V1, VB.sub_view(hvec, lower), CU);
      tiu::fsub(K1, KBG.sub_view(hvec, lower), CW);
      tiu::fmm2(U.sub_view(hvec, lower), B1, V1);
      tiu::fmm2(W.sub_view(hvec, lower), B1, K1);
      auto rep = tensor<fp16>(lane);
      auto WS = tensor<fp16>(x);
      auto QS = tensor<fp16>(x);
      auto V = tensor<fp16>(x);
      auto intra = tensor<fp16>(x);
      auto Y = tensor<fp16>(x);
      auto KV = tensor<fp16>(s);
      auto SD = tensor<fp16>(s);
      tiu::broadcast(rep, decay);
      tiu::fmm2(WS, W, state);
      tiu::fmm2(QS, Q, state);
      tiu::fsub(V, U, WS);
      tiu::fmm2(intra, A, V);
      tiu::fadd(Y, QS, intra);
      tiu::move(ys.sub_view(x, qh), Y);
      tiu::fmm2(KV, Kt.view(TPU_ALIGN), V);
      tiu::fmul(SD, state, rep.view(s, broadcast));
      tiu::fadd(state, SD, KV);
    }
    dma::store(out.sub_view(tile, qo), ys);
  }
}
