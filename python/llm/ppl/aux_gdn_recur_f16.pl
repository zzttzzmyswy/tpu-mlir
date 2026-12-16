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

#include "cv84x6_aux_gdn.h"

__KERNEL__ void aux_gdn_recur_f16(fp16 *pq, fp16 *pk, fp16 *pv, fp16 *pg,
                                  fp16 *pb, fp16 *ps, fp16 *pt, fp16 *pinc,
                                  fp16 *pm, fp16 *peye, fp16 *po,
                                  const int length, const int cores) {
  aux_recurrence<fp16>(pq, pk, pv, pg, pb, ps, pt, pinc, pm, peye, po,
                       length, cores);
}
