// WeMM-Omni-3B / Valen-0.8B. Preserve BF16 pooling and cast the
// reciprocal to BF16 before multiplying. FP16 has a different contract.
#include "ppl.h"
#include "ppl_wrapper_func.h"
using namespace ppl;

template <typename T>
static void normalize_f32(tensor<T> &out, tensor<T> &in, const int query) {
  dim4 x = {1, 32, 1, 128};
  dim4 d = {1, 32, 1, 1};
  auto sq = tensor<T>(x);
  auto sum = tensor<T>(d);
  auto inv = tensor<T>(d);
  auto fp = tensor<fp32>(d);
  tiu::fmul(sq, in, in);
  quick_pooling(sum, sq, &x, &x, 0, 1);
  tiu::cast(fp, sum);
  tiu::fadd(fp, fp, 1e-6f);
  tiu::frsqrt(fp, fp, 3);
  if (query)
    tiu::fmul(fp, fp, 0.08838834764831843f);
  tiu::cast(inv, fp);
  tiu::fmul(out, in, inv);
}

#include "cv84x6_aux_gdn.h"

__KERNEL__ void aux_gdn_recur_bf16(bf16 *pq, bf16 *pk, bf16 *pv, bf16 *pg,
                                   bf16 *pb, bf16 *ps, bf16 *pt, bf16 *pinc,
                                   bf16 *pm, bf16 *peye, bf16 *po,
                                   const int length, const int cores) {
  aux_recurrence<bf16>(pq, pk, pv, pg, pb, ps, pt, pinc, pm, peye, po,
                       length, cores);
}
