// CV84X6 Qwen4-35B-A3B BF16 chunked gated delta rule. See
// Qwen4BatchedPrefill.emit_static_chunk_gdn for the unfused C=64 graph.
// All heads use the same masks. Each core owns 8 value heads (4 Q/K
// pairs) and keeps their 8 x 128 x 128 state in local memory. Process
// blocks in order and round each delta and state update back to BF16.
#include "ppl.h"
#include "ppl_wrapper_func.h"
using namespace ppl;

template <typename T>
void normalize(tensor<T> &out, tensor<T> &in, const int query, const int chunk) {
  dim4 x = {1, chunk, 1, 128};
  dim4 d = {1, chunk, 1, 1};
  auto sq = tensor<T>(x);
  auto sum = tensor<T>(d);
  auto inv = tensor<T>(d);
  auto fp = tensor<fp32>(d);
  tiu::fmul(sq, in, in);
  quick_pooling(sum, sq, &x, &x, 0, 1);
  tiu::fadd(inv, sum, 1e-6);
  // Only rsqrt uses FP32. Scale inverse length before applying it to Q.
  tiu::cast(fp, inv);
  tiu::frsqrt(fp, fp, 3);
  tiu::cast(inv, fp);
  if (query)
    tiu::fmul(inv, inv, 0.08838834764831843);
  tiu::fmul(out, in, inv);
}

__KERNEL__ void qwen4_gdn(bf16 *pq, bf16 *pk, bf16 *pv, bf16 *pg, bf16 *pb,
                          bf16 *ps, bf16 *pt, bf16 *pinc, bf16 *pm, bf16 *peye,
                          bf16 *po, bf16 *psn, const int length,
                          const int cores, const int chunk, const int steps) {
  assert(cores == 1 || cores == 2 || cores == 4);
  // Four independent local-memory tiles, distributed over the selected workers.
  for (int core = get_core_index(); core < 4; core += cores) {
    const int stop = chunk == 64 ? 5 : steps;
    assert(chunk <= 64 && length % chunk == 0);
    dim4 q_shape = {1, length, 1, 2048};
    dim4 o_shape = {1, length, 1, 4096};
    dim4 gb_shape = {1, length, 1, 32};
    dim4 s_shape = {32, 128, 1, 128};
    dim4 masks_shape = {steps, chunk, 1, chunk};
    dim4 s = {1, 128, 1, 128};
    dim4 x = {1, chunk, 1, 128};
    dim4 at = {1, chunk, 1, chunk};
    dim4 k = {1, 128, 1, chunk};
    dim4 d = {1, chunk, 1, 1};
    dim4 one = {1, 1, 1, 1};
    dim4 lane = {1, 16, 1, 1};
    dim4 broadcast = {0, 0, 0, 0};
    dim4 half = {1, 32, 1, 32};
    dim4 hvec = {1, 32, 1, 128};
    dim4 zero = {0, 0, 0, 0};
    dim4 lower = {0, 32, 0, 0};
    dim4 corner = {0, 32, 0, 32};
    auto q = gtensor<bf16>(q_shape, GLOBAL, pq);
    auto key = gtensor<bf16>(q_shape, GLOBAL, pk);
    auto val = gtensor<bf16>(o_shape, GLOBAL, pv);
    auto beta = gtensor<bf16>(gb_shape, GLOBAL, pb);
    auto gates = gtensor<bf16>(gb_shape, GLOBAL, pg);
    auto inc_g = gtensor<bf16>(at, GLOBAL, pinc);
    auto t_g = gtensor<bf16>(at, GLOBAL, pt);
    auto tril = tensor<bf16>(at, TPU_ROW_ALIGN);
    auto tril_t = tensor<bf16>(at);
    auto inc = tensor<bf16>(at);
    dma::load(tril_t, t_g);
    dma::load(inc, inc_g);
    tiu::transpose_cw(tril, tril_t);
    auto st = gtensor<bf16>(s_shape, GLOBAL, ps);
    auto out = gtensor<bf16>(o_shape, GLOBAL, po);
    auto next = gtensor<bf16>(s_shape, GLOBAL, psn);
    auto masks = tensor<bf16>(masks_shape);
    auto eye = tensor<bf16>(at);
    auto gm = gtensor<bf16>(masks_shape, GLOBAL, pm);
    dma::load(masks, gm);
    auto ge = gtensor<bf16>(at, GLOBAL, peye);
    dma::load(eye, ge);
    dim4 bank = {8, 128, 1, 128};
    dim4 so = {core * 8, 0, 0, 0};
    auto states = tensor<bf16>(bank);
    dma::load(states, st.sub_view(bank, so));
    // One tile loads every Q/K pair once and stores all eight outputs.
    for (int j = 0; j < length; j += chunk) {
      ppl::enable_pipeline();
      dim4 qtile = {1, chunk, 1, 512};
      dim4 vtile = {1, chunk, 1, 1024};
      dim4 gtile = {1, chunk, 1, 8};
      dim4 qo = {0, j, 0, core * 512};
      dim4 oo = {0, j, 0, core * 1024};
      dim4 go = {0, j, 0, core * 8};
      auto qs = tensor<bf16>(qtile);
      auto ks = tensor<bf16>(qtile);
      auto vs = tensor<bf16>(vtile);
      auto ys = tensor<bf16>(vtile);
      auto gs = tensor<bf16>(gtile);
      auto bs = tensor<bf16>(gtile);
      dma::load(qs, q.sub_view(qtile, qo));
      dma::load(ks, key.sub_view(qtile, qo));
      dma::load(vs, val.sub_view(vtile, oo));
      dma::load(gs, gates.sub_view(gtile, go));
      dma::load(bs, beta.sub_view(gtile, go));
      for (int pair = 0; pair < 4; pair++) {
        dim4 qh = {0, 0, 0, pair * 128};
        auto qraw = tensor<bf16>(x);
        auto kraw = tensor<bf16>(x);
        tiu::move(qraw, qs.sub_view(x, qh));
        tiu::move(kraw, ks.sub_view(x, qh));
        auto Q0 = tensor<bf16>(x);
        auto K0 = tensor<bf16>(x);
        normalize<bf16>(Q0, qraw, 1, chunk);
        normalize<bf16>(K0, kraw, 0, chunk);
        for (int i = 0; i < 2; i++) {
          int head = 2 * pair + i;
          dim4 vh = {0, 0, 0, head * 128};
          dim4 gh = {0, 0, 0, head};
          dim4 sh = {head, 0, 0, 0};
          auto state = states.sub_view(s, sh);
          auto V0 = tensor<bf16>(x);
          auto B = tensor<bf16>(d);
          auto E = tensor<bf16>(at);
          auto D = tensor<bf16>(at);
          auto EG = tensor<bf16>(d);
          auto KD = tensor<bf16>(d);
          auto decay = tensor<bf16>(one);
          tiu::move(V0, vs.sub_view(x, vh));
          auto G = tensor<bf16>(d);
          auto Gcum = tensor<bf16>(d);
          dim4 row = {1, 1, 1, chunk};
          dim4 step_last = {0, chunk - 1, 0, 0};
          auto Gt = tensor<bf16>(row, TPU_ROW_ALIGN);
          auto Gdiff = tensor<bf16>(at);
          auto Ginc = tensor<bf16>(at);
          auto last = tensor<bf16>(one);
          auto last_rep = tensor<bf16>(lane);
          auto sub = tensor<bf16>(d);
          tiu::move(B, bs.sub_view(d, gh));
          tiu::move(G, gs.sub_view(d, gh));
          // Cumulative gate sum, causal and terminal decay. Only the lower
          // triangle of E contributes to the Schur solve below.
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
          auto KB = tensor<bf16>(x);
          auto VB = tensor<bf16>(x);
          auto KBG = tensor<bf16>(x);
          auto KK = tensor<bf16>(at);
          auto KKD = tensor<bf16>(at);
          auto QK = tensor<bf16>(at);
          auto A = tensor<bf16>(at);
          auto Q = tensor<bf16>(x);
          auto Kdec = tensor<bf16>(x);
          auto Kt = tensor<bf16>(k, TPU_ROW_ALIGN);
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
          // For C=64 only, stop before D6 for the Schur apply below.
          // Smaller stages finish all log2(C) doubling steps.
          auto L0 = tensor<bf16>(at);
          auto R = tensor<bf16>(at);
          tiu::fmul(L0, KKD, masks.sub_view(at, zero));
          tiu::fsub(R, eye, L0);
          for (int t = 1; t < stop; t++) {
            dim4 mo = {t, 0, 0, 0};
            auto L = tensor<bf16>(at);
            auto AL = tensor<bf16>(at);
            auto ALA = tensor<bf16>(at);
            tiu::fmul(L, KKD, masks.sub_view(at, mo));
            tiu::fmm2(AL, R, L);
            tiu::fmm2(ALA, AL, R);
            tiu::fsub(R, R, ALA);
          }
          auto U = tensor<bf16>(x);
          auto W = tensor<bf16>(x);
          if (chunk < 64) {
            tiu::fmm2(U, R, VB);
            tiu::fmm2(W, R, KBG);
          } else {
            auto B0 = tensor<bf16>(half);
            auto B1 = tensor<bf16>(half);
            auto Cb = tensor<bf16>(half);
            tiu::move(B0, R.sub_view(half, zero));
            tiu::move(B1, R.sub_view(half, corner));
            tiu::move(Cb, KKD.sub_view(half, lower));
            // Apply to the V and K columns independently. Both use the same
            // 32-wide dot products and intermediate rounding as the concatenation.
            auto CU = tensor<bf16>(hvec);
            auto CW = tensor<bf16>(hvec);
            auto V1 = tensor<bf16>(hvec);
            auto K1 = tensor<bf16>(hvec);
            tiu::fmm2(U.sub_view(hvec, zero), B0, VB.sub_view(hvec, zero));
            tiu::fmm2(W.sub_view(hvec, zero), B0, KBG.sub_view(hvec, zero));
            tiu::fmm2(CU, Cb, U.sub_view(hvec, zero));
            tiu::fmm2(CW, Cb, W.sub_view(hvec, zero));
            tiu::fsub(V1, VB.sub_view(hvec, lower), CU);
            tiu::fsub(K1, KBG.sub_view(hvec, lower), CW);
            tiu::fmm2(U.sub_view(hvec, lower), B1, V1);
            tiu::fmm2(W.sub_view(hvec, lower), B1, K1);
          }
          // Both projections read the old state before the recurrence writes it.
          auto rep = tensor<bf16>(lane);
          auto WS = tensor<bf16>(x);
          auto QS = tensor<bf16>(x);
          auto V = tensor<bf16>(x);
          auto intra = tensor<bf16>(x);
          auto Y = tensor<bf16>(x);
          auto KV = tensor<bf16>(s);
          auto SD = tensor<bf16>(s);
          tiu::broadcast(rep, decay);
          tiu::fmm2(WS, W, state);
          tiu::fmm2(QS, Q, state);
          tiu::fsub(V, U, WS);
          tiu::fmm2(intra, A, V);
          tiu::fadd(Y, QS, intra);
          // One tile has no next iteration to drain the pipelined local
          // output. Store each head as it becomes available in that case.
          if (length <= 64) {
            dim4 oh = {0, j, 0, core * 1024 + head * 128};
            dma::store(out.sub_view(x, oh), Y);
          } else {
            tiu::move(ys.sub_view(x, vh), Y);
          }
          tiu::fmm2(KV, Kt.view(TPU_ALIGN), V);
          tiu::fmul(SD, state, rep.view(s, broadcast));
          tiu::fadd(state, SD, KV);
        }
      }
      if (length > 64)
        dma::store(out.sub_view(vtile, oo), ys);
    }
    dma::store(next.sub_view(bank, so), states);
  }
}
