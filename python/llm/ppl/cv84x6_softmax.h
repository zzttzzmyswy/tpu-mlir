//===----------------------------------------------------------------------===//
//
// Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
//
// TPU-MLIR is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

// Shared causal and explicit-mask attention. Preserve accumulator types,
// BF16 operands and the K reduction order for each ABI.
#include "ppl.h"
#include "ppl_wrapper_func.h"
using namespace ppl;

// Input is a score minus the running maximum or the difference of two
// consecutive maxima. Do not clamp the residual. Underflow is handled
// by the saturating cast to the unsigned exponent bit pattern. Keep the
// original operation sequence and accumulator precision for each ABI.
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
