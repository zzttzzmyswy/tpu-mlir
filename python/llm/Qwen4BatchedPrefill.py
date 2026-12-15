"""Batched 4-core static Prefill emitters and zero-duplication weight sharing for Qwen4-35B-A3B.

Key architectural properties:
1. Pure static 4-core MLIR block-recursive ChunkGatedDeltaRule (C=min(L,64)) avoids dynamic
   ChunkGatedDeltaRuleOp, stays O(1)-conditioned in BF16 (cos=0.99998 on CV84X6), and
   runs >3x faster on CV84X6.
2. Weight-free 4-core static IO_TAG `qwen4_pf_expert_mlp` (1x & 2x paired) replaces dynamic
   FW_BMNET_MLP (`cap=16`) during Prefill, reading unsplit `mi=512` expert weights zero-copy
   from `qwen4_stage_s` `coeff_mem` via `bmrt_get_coeff_info` (0 extra weight bytes,
   cos=0.999982 at M=256, ~28-33 ms/layer for 256 cold experts), while keeping L=1 Decode
   `qwen4_stage_s` unsplit `mi=512` at full >=39.4 tok/s speed.
3. Explicit mul/add RoPE avoids the tpu.Rope layer-group local-memory overlap bug at L=2048.
4. Per-layer Prefill graphs (`_pre`/`_mid`) stay 100% TPU_STATIC across L in (4, 16, 64, 256,
   512, 1024, 2048) (eliminating 4K/8K/16K 60-token `step_one_qsa` tails), while
   `remap_final_mlir_to_stage` remaps every top.Weight address to `qwen4_stage_s` coeff_mem
   so `model_tool --combine` achieves 100% zero-extra-byte weight sharing (~17.8 GiB total).
5. Gate 2 QSA batched helpers (`qsa_group_{layer}` 2-stage N=4/256 + weight-free `qwen4_qsa_score`)
   accelerate sparse block indexing and scoring for 4K/8K/16K+ Prefill.
"""
import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np

from llm.Qwen4AuxGraphs import resolve_chip

DEFAULT_PREFILL_LENS = (4, 16, 64, 256, 512, 1024, 2048)
DEFAULT_EXPERT_MLP_LENS = (16, 32, 64, 128, 256, 512, 1024)
DEFAULT_EXPERT_MLP_2X_LENS = (16, 32, 64, 128, 256)
DEFAULT_EXPERT_MLP_4X_LENS = (16, 32, 64, 128, 256)
DEFAULT_PF_ROW_GATHER_LENS = (512, 1024, 2048, 4096)
DEFAULT_QSA_KV_GATHER_ARCH_GROUPS = (2048, 4096, 8192, 16384, 32768)
DEFAULT_QSA_KV_GATHER_COUNTS = (4, 8, 16, 32, 64, 513, 576)
DEFAULT_MOE_LENS = (16, 64, 256)
DEFAULT_GDN_LENS = (4, 16, 64, 256, 512, 1024)
DEFAULT_FA_CONFIGS = ((4, 2112), (16, 2112), (64, 2112), (256, 2304), (512, 2560))
DEFAULT_QSA_SCORE_CONFIGS = (
    (1, 1024), (1, 1536), (1, 2048), (1, 3072), (1, 4096), (1, 4608), (1, 6144),
    (1, 8192), (1, 8704), (1, 10752), (1, 12288), (1, 16384), (1, 16896),
    (1, 20480), (1, 24576), (1, 32768),
    (4, 1024), (4, 4096), (4, 12288), (4, 32768),
    (16, 1024), (16, 4096), (16, 12288), (16, 32768),
    (64, 1024), (64, 4096), (64, 12288), (64, 32768),
    (256, 1024), (256, 2048), (256, 4096), (256, 8192), (256, 12288), (256, 16384), (256, 20480), (256, 32768),
)


def _mlir_env():
    import tpu_mlir  # noqa: F401 - initializes libppl_host.so
    from mlir.ir import Location, StringAttr
    import mlir.dialects.top as top
    from transform.MLIRImporter import MLIRImporter, Platform
    return Location.name, StringAttr, top, MLIRImporter, Platform


def _sl(m, top, loc, shape, x, offset, ends, name, steps=None):
    st = steps or [1] * len(offset)
    return top.SliceOp(m.get_tensor_type(shape), x, m.none_op, m.none_op, m.none_op,
                       offset=offset, steps=st, ends=ends, loc=loc(name), ip=m.insert_point).output


def emit_group_norm_L(m, tag, x, ones_name, scale_name, hc, hidden, eps, L):
    loc, _, top, _, _ = _mlir_env()
    T, ip, tot = m.get_tensor_type, m.insert_point, hc * hidden
    r4 = top.ReshapeOp(T([1, L, hc, hidden]), x, shape=[1, L, hc, hidden], loc=loc(f"{tag}.r4"), ip=ip).output
    n4 = top.RMSNormOp(T([1, L, hc, hidden]), r4, m.create_weight_op(ones_name, [hidden]), eps=eps, loc=loc(f"{tag}.rmsnorm"), ip=ip).output
    nf = top.ReshapeOp(T([1, L, tot]), n4, shape=[1, L, tot], loc=loc(f"{tag}.nf"), ip=ip).output
    return top.MulOp(T([1, L, tot]), [nf, m.create_weight_op(scale_name, [1, 1, tot])], loc=loc(f"{tag}.nmul"), ip=ip).output


def emit_hc_L(m, tag, res_op, hc, hidden, hc_lr, eps, L):
    loc, StringAttr, top, _, _ = _mlir_env()
    T, ip, tot = m.get_tensor_type, m.insert_point, hc * hidden
    x = emit_group_norm_L(m, tag, res_op, f"{tag}.ones", f"{tag}.hc_norm_scale", hc, hidden, eps, L)
    d = top.SiLUOp(T([1, L, hc_lr]), top.MatMulOp(T([1, L, hc_lr]), x, m.create_weight_op(f"{tag}.down.weight", [tot, hc_lr]), m.none_op, loc=loc(f"{tag}.down"), ip=ip).output, loc=loc(f"{tag}.silu"), ip=ip).output
    up = top.MatMulOp(T([1, L, tot]), d, m.create_weight_op(f"{tag}.up.weight", [hc_lr, tot]), m.none_op, loc=loc(f"{tag}.up"), ip=ip).output
    if L == 1:
        up4 = top.ReshapeOp(T([1, hc, hidden]), up, shape=[1, hc, hidden], loc=loc(f"{tag}.up4"), ip=ip).output
        g4s = top.SigmoidOp(T([1, hc, hidden]), up4, loc=loc(f"{tag}.gsig"), ip=ip).output
        x4 = top.ReshapeOp(T([1, hc, hidden]), x, shape=[1, hc, hidden], loc=loc(f"{tag}.x4"), ip=ip).output
        gated4 = top.MulOp(T([1, hc, hidden]), [x4, g4s], loc=loc(f"{tag}.gated"), ip=ip).output
        mixed = top.ReduceOp(T([1, 1, hidden]), gated4, axes=[1], keepdims=True, mode=StringAttr.get("ReduceMean"), loc=loc(f"{tag}.mixed"), ip=ip).output
    else:
        up4 = top.ReshapeOp(T([1, L, hc, hidden]), up, shape=[1, L, hc, hidden], loc=loc(f"{tag}.up4"), ip=ip).output
        g4s = top.SigmoidOp(T([1, L, hc, hidden]), up4, loc=loc(f"{tag}.gsig"), ip=ip).output
        x4 = top.ReshapeOp(T([1, L, hc, hidden]), x, shape=[1, L, hc, hidden], loc=loc(f"{tag}.x4"), ip=ip).output
        gated4 = top.MulOp(T([1, L, hc, hidden]), [x4, g4s], loc=loc(f"{tag}.gated"), ip=ip).output
        mixed = top.ReduceOp(T([1, L, hidden]), gated4, axes=[2], keepdims=False, mode=StringAttr.get("ReduceMean"), loc=loc(f"{tag}.mixed"), ip=ip).output
    inj_mm = top.MatMulOp(T([1, L, hc]), x, m.create_weight_op(f"{tag}.inject_t.weight", [hc, tot]), m.none_op, right_transpose=True, loc=loc(f"{tag}.inject_mm"), ip=ip).output
    inj = top.MulConstOp(T([1, L, hc]), top.SigmoidOp(T([1, L, hc]), inj_mm, loc=loc(f"{tag}.inject_sig"), ip=ip).output, const_val=2.0, loc=loc(f"{tag}.inject"), ip=ip).output
    return mixed, inj


def emit_hc_add_L(m, tag, res_op, out_op, inj_op, hidden, hc, L):
    loc, _, top, _, _ = _mlir_env()
    T, ip, tot = m.get_tensor_type, m.insert_point, hc * hidden
    i4 = top.ReshapeOp(T([1, L, hc, 1]), inj_op, shape=[1, L, hc, 1], loc=loc(f"{tag}.i4"), ip=ip).output
    o4 = top.ReshapeOp(T([1, L, 1, hidden]), out_op, shape=[1, L, 1, hidden], loc=loc(f"{tag}.o4"), ip=ip).output
    u = top.ReshapeOp(T([1, L, tot]), top.MulOp(T([1, L, hc, hidden]), [i4, o4], loc=loc(f"{tag}.u4"), ip=ip).output, shape=[1, L, tot], loc=loc(f"{tag}.u"), ip=ip).output
    return top.AddOp(T([1, L, tot]), [res_op, u], loc=loc(f"{tag}.res_add"), ip=ip).output


def emit_ple_shared(m, p, res_op, ple_emb, ple_hist, cfg, L):
    """Unified causal dilated PLE emitter (k=4, d=3, receptive field 10) for both L=1 and L>=64.

    Uses 4 separate [1, 1, tot] conv1d_k{0..3} weights so L=1 and L>=64 produce identical coeff_mem.
    """
    loc, StringAttr, top, _, _ = _mlir_env()
    tc = cfg["text_config"]
    hidden, hc, eps, ple_dim = tc["hidden_size"], tc["hc_count"], tc["rms_norm_eps"], tc["ple_embed_dim"]
    T, ip, tot, tag = m.get_tensor_type, m.insert_point, hc * hidden, f"{p}ple"
    keys_raw = top.MatMulOp(T([1, L, tot]), ple_emb, m.create_weight_op(f"{tag}.key_proj.weight", [ple_dim, tot]), m.none_op, loc=loc(f"{tag}.key_proj"), ip=ip).output
    keys = emit_group_norm_L(m, f"{tag}.nk", keys_raw, f"{tag}.ones", f"{tag}.norm_key_scale", hc, hidden, eps, L)
    q = emit_group_norm_L(m, f"{tag}.nq", res_op, f"{tag}.ones", f"{tag}.norm_query_scale", hc, hidden, eps, L)
    kq4 = top.ReshapeOp(T([1, L, hc, hidden]), top.MulOp(T([1, L, tot]), [keys, q], loc=loc(f"{tag}.kq"), ip=ip).output, shape=[1, L, hc, hidden], loc=loc(f"{tag}.kq4"), ip=ip).output
    scores = top.MulConstOp(T([1, L, hc]), top.ReduceOp(T([1, L, hc]), kq4, axes=[3], keepdims=False, mode=StringAttr.get("ReduceSum"), loc=loc(f"{tag}.ssum"), ip=ip).output, const_val=1.0 / math.sqrt(hidden), loc=loc(f"{tag}.sscale"), ip=ip).output
    sq = top.SqrtOp(T([1, L, hc]), top.ClipOp(T([1, L, hc]), top.AbsOp(T([1, L, hc]), scores, loc=loc(f"{tag}.abs"), ip=ip).output, min=1e-6, max=1e6, loc=loc(f"{tag}.clip"), ip=ip).output, loc=loc(f"{tag}.sqrt"), ip=ip).output
    gate = top.SigmoidOp(T([1, L, hc]), top.DivOp(T([1, L, hc]), [scores, sq], loc=loc(f"{tag}.ssqrt"), ip=ip).output, loc=loc(f"{tag}.gate"), ip=ip).output
    vp = top.MatMulOp(T([1, L, hidden]), ple_emb, m.create_weight_op(f"{tag}.value_proj.weight", [ple_dim, hidden]), m.none_op, loc=loc(f"{tag}.value_proj"), ip=ip).output
    g4 = top.ReshapeOp(T([1, L, hc, 1]), gate, shape=[1, L, hc, 1], loc=loc(f"{tag}.g4"), ip=ip).output
    v4 = top.ReshapeOp(T([1, L, 1, hidden]), vp, shape=[1, L, 1, hidden], loc=loc(f"{tag}.v4"), ip=ip).output
    values = top.ReshapeOp(T([1, L, tot]), top.MulOp(T([1, L, hc, hidden]), [g4, v4], loc=loc(f"{tag}.gv"), ip=ip).output, shape=[1, L, tot], loc=loc(f"{tag}.values"), ip=ip).output
    nc = emit_group_norm_L(m, f"{tag}.nc", values, f"{tag}.ones", f"{tag}.norm_conv_scale", hc, hidden, eps, L)
    # Materialize ple_hist into neuron memory before Concat so AddressAssign does not lower
    # Concat(ple_hist_in, nc) to only_merge=true and write L rows past the input buffer end.
    ple_hist_in = top.MulConstOp(T([1, 9, tot]), ple_hist, const_val=1.0, loc=loc(f"{tag}.hist_in"), ip=ip).output
    seq = top.ConcatOp(T([1, L + 9, tot]), [ple_hist_in, nc], axis=1, loc=loc(f"{tag}.seq"), ip=ip).output
    hist_out = _sl(m, top, loc, [1, 9, tot], seq, [0, L, 0], [1, L + 9, tot], f"{tag}.hist_out")
    acc = None
    for k in range(4):
        tap = _sl(m, top, loc, [1, L, tot], seq, [0, 3 * k, 0], [1, 3 * k + L, tot], f"{tag}.ct{k}")
        wk = m.create_weight_op(f"{tag}.conv1d_k{k}.weight", [1, 1, tot])
        prod = top.MulOp(T([1, L, tot]), [tap, wk], loc=loc(f"{tag}.cm{k}"), ip=ip).output
        acc = prod if acc is None else top.AddOp(T([1, L, tot]), [acc, prod], loc=loc(f"{tag}.ca{k}"), ip=ip).output
    if L == 1:
        cs4 = top.ReshapeOp(T([1, hc, hidden]), acc, shape=[1, hc, hidden], loc=loc(f"{tag}.cs4"), ip=ip).output
        local = top.ReshapeOp(T([1, 1, tot]), top.SiLUOp(T([1, hc, hidden]), cs4, loc=loc(f"{tag}.csilu"), ip=ip).output, shape=[1, 1, tot], loc=loc(f"{tag}.local"), ip=ip).output
    else:
        local = top.SiLUOp(T([1, L, tot]), acc, loc=loc(f"{tag}.csilu"), ip=ip).output
    upd = top.AddOp(T([1, L, tot]), [values, local], loc=loc(f"{tag}.upd"), ip=ip).output
    return top.AddOp(T([1, L, tot]), [res_op, upd], loc=loc(f"{tag}.res_out"), ip=ip).output, hist_out


def emit_iter_topk_L(m, p, probs, ne, top_k, L):
    loc, StringAttr, top, _, _ = _mlir_env()
    T, ip = m.get_tensor_type, m.insert_point
    idx_grid = m.create_weight_op(f"{p}topk_idx256", [1, 1, ne])
    ninf = m.create_weight_op(f"{p}topk_neginf", [1, 1, 1])
    cur, vs, is_ = probs, [], []
    for k in range(top_k):
        am = top.ArgOp(T([1, L, 1]), T([1, L, 1]), cur, axis=2, keepdims=True,
                       mode=StringAttr.get("ArgMax"), select_last_index=False, loc=loc(f"{p}am{k}"), ip=ip)
        vs.append(am.values)
        is_.append(am.indices)
        if k + 1 < top_k:
            eq = top.CompareOp(T([1, L, ne]), idx_grid, am.indices, mode=StringAttr.get("Equal"), loc=loc(f"{p}eq{k}"), ip=ip).output
            cur = top.WhereOp(T([1, L, ne]), eq, ninf, cur, loc=loc(f"{p}wh{k}"), ip=ip).output
    vcat = top.ConcatOp(T([1, L, top_k]), vs, axis=2, loc=loc(f"{p}tk_vals"), ip=ip).output
    icat = top.ConcatOp(T([1, L, top_k]), is_, axis=2, loc=loc(f"{p}tk_idxs"), ip=ip).output
    return vcat, icat


def emit_fused_moe_unsplit(m, p, mixed_op, hidden, si, mi, ne, top_k, lanes, *, router_topk=emit_iter_topk_L):
    """Unsplit mi=512 single-MlpOp Decode MoE emitter for L=1 (preserves >=39.4 tok/s Decode speed
    and exposes contiguous [256, 512, 1024] / [256, 2048, 256] weights in stage coeff_mem for
    zero-copy Prefill `qwen4_pf_expert_mlp`)."""
    loc, StringAttr, top, _, _ = _mlir_env()
    T, ip = m.get_tensor_type, m.insert_point
    sg = top.SigmoidOp(T([1, 1, 1]), top.MatMulOp(T([1, 1, 1]), mixed_op, m.create_weight_op(f"{p}shared_gate_t.weight", [1, hidden]), m.none_op, right_transpose=True, loc=loc(f"{p}shared_gate"), ip=ip).output, loc=loc(f"{p}sg_sig"), ip=ip).output
    se_gu = top.MatMulOp(T([1, 1, 2 * si]), mixed_op, m.create_weight_op(f"{p}se_gu.weight", [hidden, 2 * si]), m.none_op, loc=loc(f"{p}se_gu"), ip=ip).output
    se_g = top.SiLUOp(T([1, 1, si]), _sl(m, top, loc, [1, 1, si], se_gu, [0, 0, 0], [1, 1, si], f"{p}se_gs"), loc=loc(f"{p}se_silu"), ip=ip).output
    se_u = _sl(m, top, loc, [1, 1, si], se_gu, [0, 0, si], [1, 1, 2 * si], f"{p}se_us")
    se_d = top.MatMulOp(T([1, 1, hidden]), top.MulOp(T([1, 1, si]), [se_g, se_u], loc=loc(f"{p}se_mul"), ip=ip).output, m.create_weight_op(f"{p}se_down.weight", [si, hidden]), m.none_op, loc=loc(f"{p}se_down"), ip=ip).output
    shared_out = top.MulOp(T([1, 1, hidden]), [se_d, sg], loc=loc(f"{p}shared_out"), ip=ip).output
    logits = top.MatMulOp(T([1, 1, ne]), mixed_op, m.create_weight_op(f"{p}router.weight", [hidden, ne]), m.none_op, loc=loc(f"{p}router"), ip=ip).output
    probs = top.SoftmaxOp(T([1, 1, ne]), logits, axis=2, loc=loc(f"{p}router_sm"), ip=ip).output
    tk_vals, tk_idxs = router_topk(m, p, probs, ne, top_k, 1)
    ssum = top.ReduceOp(T([1, 1, 1]), tk_vals, axes=[2], keepdims=True, mode=StringAttr.get("ReduceSum"), loc=loc(f"{p}rsum"), ip=ip).output
    s_norm = top.DivOp(T([1, 1, top_k]), [tk_vals, ssum], loc=loc(f"{p}rdiv"), ip=ip).output
    b = f"{p}exp_s0"
    eout = top.MlpOp(
        T([1, top_k, hidden]), mixed_op,
        m.create_weight_op(f"{b}_gate.qweight", [ne, mi, hidden // 2], "UINT8"),
        m.create_weight_op(f"{b}_up.qweight", [ne, mi, hidden // 2], "UINT8"),
        m.create_weight_op(f"{b}_down.qweight", [ne, hidden, mi // 2], "UINT8"),
        m.none_op, m.none_op, m.none_op, tk_idxs,
        scale_gate=m.create_weight_op(f"{b}_gate.scales", [ne, lanes, (mi // lanes) * (hidden // 128)]),
        scale_up=m.create_weight_op(f"{b}_up.scales", [ne, lanes, (mi // lanes) * (hidden // 128)]),
        scale_down=m.create_weight_op(f"{b}_down.scales", [ne, mi // 128, hidden]),
        zp_gate=m.create_weight_op(f"{b}_gate.qzeros", [ne, lanes, (mi // lanes) * (hidden // 256)], "UINT8"),
        zp_up=m.create_weight_op(f"{b}_up.qzeros", [ne, lanes, (mi // lanes) * (hidden // 256)], "UINT8"),
        zp_down=m.create_weight_op(f"{b}_down.qzeros", [ne, mi // 256, hidden], "UINT8"),
        right_transpose_gate=True, right_transpose_up=True, right_transpose_down=False,
        is_expert=True, quantized=True, q_group_size=128, weight_bits=4,
        num_expert=ne, num_expert_per_tok=top_k, loc=loc(f"{b}_mlp"), ip=ip,
    ).output
    s_col = top.ReshapeOp(T([1, top_k, 1]), s_norm, shape=[1, top_k, 1], loc=loc(f"{p}rs3_c"), ip=ip).output
    wexp = top.MulOp(T([1, top_k, hidden]), [eout, s_col], loc=loc(f"{p}wexp"), ip=ip).output
    part = top.ReshapeOp(T([1, 1, hidden]), top.ReduceOp(T([1, hidden]), wexp, axes=[1], keepdims=False, mode=StringAttr.get("ReduceSum"), loc=loc(f"{p}ereduce"), ip=ip).output, shape=[1, 1, hidden], loc=loc(f"{p}eout"), ip=ip).output
    return top.AddOp(T([1, 1, hidden]), [shared_out, part], loc=loc(f"{p}moe_out"), ip=ip).output


def emit_fused_moe_split2(m, p, mixed_op, hidden, si, mi, ne, top_k, lanes, L):
    """Unified Split-2 MoE emitter (2 x MlpOp with intermediate=mi//2=256) for L=1 and L>=64.

    Avoids the FW_BMNET_MLP firmware half-channel bug at L>1 when mi > 2 * q_group_size (128),
    and uses 4-core batched MatMul [L, 1, top_k] @ [L, top_k, hidden] per split to avoid
    materializing two 67MB [L, 8, 2048] intermediate tensors.
    """
    loc, StringAttr, top, _, _ = _mlir_env()
    T, ip = m.get_tensor_type, m.insert_point
    assert mi % 2 == 0 and (mi // 2) <= 256, f"split2 expects mi//2 <= 256, got {mi}"
    smi = mi // 2
    sg = top.SigmoidOp(T([1, L, 1]), top.MatMulOp(T([1, L, 1]), mixed_op, m.create_weight_op(f"{p}shared_gate_t.weight", [1, hidden]), m.none_op, right_transpose=True, loc=loc(f"{p}shared_gate"), ip=ip).output, loc=loc(f"{p}sg_sig"), ip=ip).output
    se_gu = top.MatMulOp(T([1, L, 2 * si]), mixed_op, m.create_weight_op(f"{p}se_gu.weight", [hidden, 2 * si]), m.none_op, loc=loc(f"{p}se_gu"), ip=ip).output
    se_g = top.SiLUOp(T([1, L, si]), _sl(m, top, loc, [1, L, si], se_gu, [0, 0, 0], [1, L, si], f"{p}se_gs"), loc=loc(f"{p}se_silu"), ip=ip).output
    se_u = _sl(m, top, loc, [1, L, si], se_gu, [0, 0, si], [1, L, 2 * si], f"{p}se_us")
    se_d = top.MatMulOp(T([1, L, hidden]), top.MulOp(T([1, L, si]), [se_g, se_u], loc=loc(f"{p}se_mul"), ip=ip).output, m.create_weight_op(f"{p}se_down.weight", [si, hidden]), m.none_op, loc=loc(f"{p}se_down"), ip=ip).output
    shared_out = top.MulOp(T([1, L, hidden]), [se_d, sg], loc=loc(f"{p}shared_out"), ip=ip).output
    logits = top.MatMulOp(T([1, L, ne]), mixed_op, m.create_weight_op(f"{p}router.weight", [hidden, ne]), m.none_op, loc=loc(f"{p}router"), ip=ip).output
    probs = top.SoftmaxOp(T([1, L, ne]), logits, axis=2, loc=loc(f"{p}router_sm"), ip=ip).output
    tk_vals, tk_idxs = emit_iter_topk_L(m, p, probs, ne, top_k, L)
    ssum = top.ReduceOp(T([1, L, 1]), tk_vals, axes=[2], keepdims=True, mode=StringAttr.get("ReduceSum"), loc=loc(f"{p}rsum"), ip=ip).output
    s_norm = top.DivOp(T([1, L, top_k]), [tk_vals, ssum], loc=loc(f"{p}rdiv"), ip=ip).output
    s3 = top.ReshapeOp(T([L, 1, top_k]), s_norm, shape=[L, 1, top_k], loc=loc(f"{p}rs3"), ip=ip).output

    if L == 1:
        eouts = []
        for sp in range(2):
            b = f"{p}exp_s{sp}"
            eouts.append(top.MlpOp(
                T([1, top_k, hidden]), mixed_op,
                m.create_weight_op(f"{b}_gate.qweight", [ne, smi, hidden // 2], "UINT8"),
                m.create_weight_op(f"{b}_up.qweight", [ne, smi, hidden // 2], "UINT8"),
                m.create_weight_op(f"{b}_down.qweight", [ne, hidden, smi // 2], "UINT8"),
                m.none_op, m.none_op, m.none_op, tk_idxs,
                scale_gate=m.create_weight_op(f"{b}_gate.scales", [ne, lanes, (smi // lanes) * (hidden // 128)]),
                scale_up=m.create_weight_op(f"{b}_up.scales", [ne, lanes, (smi // lanes) * (hidden // 128)]),
                scale_down=m.create_weight_op(f"{b}_down.scales", [ne, smi // 128, hidden]),
                zp_gate=m.create_weight_op(f"{b}_gate.qzeros", [ne, lanes, (smi // lanes) * (hidden // 256)], "UINT8"),
                zp_up=m.create_weight_op(f"{b}_up.qzeros", [ne, lanes, (smi // lanes) * (hidden // 256)], "UINT8"),
                zp_down=m.create_weight_op(f"{b}_down.qzeros", [ne, smi // 256, hidden], "UINT8"),
                right_transpose_gate=True, right_transpose_up=True, right_transpose_down=False,
                is_expert=True, quantized=True, q_group_size=128, weight_bits=4,
                num_expert=ne, num_expert_per_tok=top_k, loc=loc(f"{b}_mlp"), ip=ip,
            ).output)
        eout = top.AddOp(T([1, top_k, hidden]), eouts, loc=loc(f"{p}esum"), ip=ip).output
        s_col = top.ReshapeOp(T([1, top_k, 1]), s_norm, shape=[1, top_k, 1], loc=loc(f"{p}rs3_c"), ip=ip).output
        wexp = top.MulOp(T([1, top_k, hidden]), [eout, s_col], loc=loc(f"{p}wexp"), ip=ip).output
        part = top.ReshapeOp(T([1, 1, hidden]), top.ReduceOp(T([1, hidden]), wexp, axes=[1], keepdims=False, mode=StringAttr.get("ReduceSum"), loc=loc(f"{p}ereduce"), ip=ip).output, shape=[1, 1, hidden], loc=loc(f"{p}eout"), ip=ip).output
        return top.AddOp(T([1, 1, hidden]), [shared_out, part], loc=loc(f"{p}moe_out"), ip=ip).output

    acc = shared_out
    for sp in range(2):
        b = f"{p}exp_s{sp}"
        eout = top.MlpOp(
            T([L, top_k, hidden]), mixed_op,
            m.create_weight_op(f"{b}_gate.qweight", [ne, smi, hidden // 2], "UINT8"),
            m.create_weight_op(f"{b}_up.qweight", [ne, smi, hidden // 2], "UINT8"),
            m.create_weight_op(f"{b}_down.qweight", [ne, hidden, smi // 2], "UINT8"),
            m.none_op, m.none_op, m.none_op, tk_idxs,
            scale_gate=m.create_weight_op(f"{b}_gate.scales", [ne, lanes, (smi // lanes) * (hidden // 128)]),
            scale_up=m.create_weight_op(f"{b}_up.scales", [ne, lanes, (smi // lanes) * (hidden // 128)]),
            scale_down=m.create_weight_op(f"{b}_down.scales", [ne, smi // 128, hidden]),
            zp_gate=m.create_weight_op(f"{b}_gate.qzeros", [ne, lanes, (smi // lanes) * (hidden // 256)], "UINT8"),
            zp_up=m.create_weight_op(f"{b}_up.qzeros", [ne, lanes, (smi // lanes) * (hidden // 256)], "UINT8"),
            zp_down=m.create_weight_op(f"{b}_down.qzeros", [ne, smi // 256, hidden], "UINT8"),
            right_transpose_gate=True, right_transpose_up=True, right_transpose_down=False,
            is_expert=True, quantized=True, q_group_size=128, weight_bits=4,
            num_expert=ne, num_expert_per_tok=top_k, loc=loc(f"{b}_mlp"), ip=ip,
        ).output
        wsum = top.MatMulOp(T([L, 1, hidden]), s3, eout, m.none_op, loc=loc(f"{p}wsum{sp}"), ip=ip).output
        part = top.ReshapeOp(T([1, L, hidden]), wsum, shape=[1, L, hidden], loc=loc(f"{p}eout{sp}"), ip=ip).output
        acc = top.AddOp(T([1, L, hidden]), [acc, part], loc=loc(f"{p}moe_out{sp}"), ip=ip).output
    return acc


def emit_shared_router_L(m, p, mixed_op, hidden, si, ne, top_k, L, *, router_topk=emit_iter_topk_L):
    """Shared expert + router TopK(8) only (100% TPU_STATIC, separated from dynamic MlpOp)."""
    loc, StringAttr, top, _, _ = _mlir_env()
    T, ip = m.get_tensor_type, m.insert_point
    sg = top.SigmoidOp(T([1, L, 1]), top.MatMulOp(T([1, L, 1]), mixed_op, m.create_weight_op(f"{p}shared_gate_t.weight", [1, hidden]), m.none_op, right_transpose=True, loc=loc(f"{p}shared_gate"), ip=ip).output, loc=loc(f"{p}sg_sig"), ip=ip).output
    se_gu = top.MatMulOp(T([1, L, 2 * si]), mixed_op, m.create_weight_op(f"{p}se_gu.weight", [hidden, 2 * si]), m.none_op, loc=loc(f"{p}se_gu"), ip=ip).output
    se_g = top.SiLUOp(T([1, L, si]), _sl(m, top, loc, [1, L, si], se_gu, [0, 0, 0], [1, L, si], f"{p}se_gs"), loc=loc(f"{p}se_silu"), ip=ip).output
    se_u = _sl(m, top, loc, [1, L, si], se_gu, [0, 0, si], [1, L, 2 * si], f"{p}se_us")
    se_d = top.MatMulOp(T([1, L, hidden]), top.MulOp(T([1, L, si]), [se_g, se_u], loc=loc(f"{p}se_mul"), ip=ip).output, m.create_weight_op(f"{p}se_down.weight", [si, hidden]), m.none_op, loc=loc(f"{p}se_down"), ip=ip).output
    shared_out = top.MulOp(T([1, L, hidden]), [se_d, sg], loc=loc(f"{p}shared_out"), ip=ip).output
    logits = top.MatMulOp(T([1, L, ne]), mixed_op, m.create_weight_op(f"{p}router.weight", [hidden, ne]), m.none_op, loc=loc(f"{p}router"), ip=ip).output
    probs = top.SoftmaxOp(T([1, L, ne]), logits, axis=2, loc=loc(f"{p}router_sm"), ip=ip).output
    tk_vals, tk_idxs = router_topk(m, p, probs, ne, top_k, L)
    ssum = top.ReduceOp(T([1, L, 1]), tk_vals, axes=[2], keepdims=True, mode=StringAttr.get("ReduceSum"), loc=loc(f"{p}rsum"), ip=ip).output
    s_norm = top.DivOp(T([1, L, top_k]), [tk_vals, ssum], loc=loc(f"{p}rdiv"), ip=ip).output
    return shared_out, tk_idxs, s_norm


def emit_moe_only_split2(m, p, mixed_op, tk_idxs, s_norm, hidden, mi, ne, top_k, lanes, B):
    """Standalone Split-2 MoE routed-experts-only subgraph for cap-16 bucketed dispatch."""
    loc, _, top, _, _ = _mlir_env()
    T, ip = m.get_tensor_type, m.insert_point
    assert mi % 2 == 0 and (mi // 2) <= 256, f"split2 expects mi//2 <= 256, got {mi}"
    smi = mi // 2
    s3 = top.ReshapeOp(T([B, 1, top_k]), s_norm, shape=[B, 1, top_k], loc=loc(f"{p}rs3"), ip=ip).output
    parts = []
    for sp in range(2):
        b = f"{p}exp_s{sp}"
        eout = top.MlpOp(
            T([B, top_k, hidden]), mixed_op,
            m.create_weight_op(f"{b}_gate.qweight", [ne, smi, hidden // 2], "UINT8"),
            m.create_weight_op(f"{b}_up.qweight", [ne, smi, hidden // 2], "UINT8"),
            m.create_weight_op(f"{b}_down.qweight", [ne, hidden, smi // 2], "UINT8"),
            m.none_op, m.none_op, m.none_op, tk_idxs,
            scale_gate=m.create_weight_op(f"{b}_gate.scales", [ne, lanes, (smi // lanes) * (hidden // 128)]),
            scale_up=m.create_weight_op(f"{b}_up.scales", [ne, lanes, (smi // lanes) * (hidden // 128)]),
            scale_down=m.create_weight_op(f"{b}_down.scales", [ne, smi // 128, hidden]),
            zp_gate=m.create_weight_op(f"{b}_gate.qzeros", [ne, lanes, (smi // lanes) * (hidden // 256)], "UINT8"),
            zp_up=m.create_weight_op(f"{b}_up.qzeros", [ne, lanes, (smi // lanes) * (hidden // 256)], "UINT8"),
            zp_down=m.create_weight_op(f"{b}_down.qzeros", [ne, smi // 256, hidden], "UINT8"),
            right_transpose_gate=True, right_transpose_up=True, right_transpose_down=False,
            is_expert=True, quantized=True, q_group_size=128, weight_bits=4,
            num_expert=ne, num_expert_per_tok=top_k, loc=loc(f"{b}_mlp"), ip=ip,
        ).output
        wsum = top.MatMulOp(T([B, 1, hidden]), s3, eout, m.none_op, loc=loc(f"{p}wsum{sp}"), ip=ip).output
        parts.append(top.ReshapeOp(T([1, B, hidden]), wsum, shape=[1, B, hidden], loc=loc(f"{p}eout{sp}"), ip=ip).output)
    return top.AddOp(T([1, B, hidden]), parts, loc=loc(f"{p}moe_sum"), ip=ip).output


def emit_static_chunk_gdn(m, q, k, v, g, beta, rec0, gdn_consts, L, kh=16, vh=32, d=128, C=64, prefix="gdn."):
    """Pure static 4-core MLIR ChunkGatedDeltaRule with 3D [N*vh, C, ...] batching,
    Schur-apply last step (for C>=64), fused A@[v_beta, kbg], and fused [w_c; q_exp_c]@S.

    Uses exact block-recursive inversion D_{s+1} = D_s - (D_s @ L_s) @ D_s for s=0..log2(C)-2
    plus direct Schur-complement apply on X=[v_beta, kbg] (avoiding the final CxC doubling pair),
    and 3D [vh, ...] recurrence loop with materialized S0 so CoreSplit splits cleanly across 4 cores.
    Silicon-verified on CV84X6: out_cos=0.999743, S_cos=0.999767, 388.5 ms/2K (2.02x vs P0).
    """
    loc, StringAttr, top, _, _ = _mlir_env()
    T, ip = m.get_tensor_type, m.insert_point
    assert L % C == 0, f"L={L} must be divisible by C={C}"
    N = L // C
    B = N * vh
    scale = 1.0 / math.sqrt(d)
    p = prefix
    w_tril_t, w_tril_inc, w_bm, w_eye = gdn_consts
    schur_apply_last = (C >= 64)

    def l2norm(x, heads, tag, mult=1.0):
        sq = top.MulOp(T([1, L, heads, d]), [x, x], loc=loc(f"{p}{tag}_sq"), ip=ip).output
        sm = top.ReduceOp(T([1, L, heads, 1]), sq, axes=[3], keepdims=True, mode=StringAttr.get("ReduceSum"), loc=loc(f"{p}{tag}_sm"), ip=ip).output
        sm_e = top.AddConstOp(T([1, L, heads, 1]), sm, const_val=1e-6, loc=loc(f"{p}{tag}_eps"), ip=ip).output
        inv = top.RsqrtOp(T([1, L, heads, 1]), sm_e, loc=loc(f"{p}{tag}_rsq"), ip=ip).output
        if mult != 1.0:
            inv = top.MulConstOp(T([1, L, heads, 1]), inv, const_val=mult, loc=loc(f"{p}{tag}_sc"), ip=ip).output
        return top.MulOp(T([1, L, heads, d]), [x, inv], loc=loc(f"{p}{tag}_n"), ip=ip).output

    qn = l2norm(q, kh, "q", scale)
    kn = l2norm(k, kh, "k", 1.0)

    def perm_then_rep2(x, tag):
        xr = top.ReshapeOp(T([N, C, kh, d]), x, shape=[N, C, kh, d], loc=loc(f"{p}{tag}_r"), ip=ip).output
        xp = top.PermuteOp(T([N, kh, C, d]), xr, order=[0, 2, 1, 3], loc=loc(f"{p}{tag}_p"), ip=ip).output
        x5 = top.ReshapeOp(T([N, kh, 1, C * d]), xp, shape=[N, kh, 1, C * d], loc=loc(f"{p}{tag}_5"), ip=ip).output
        xc = top.ConcatOp(T([N, kh, 2, C * d]), [x5, x5], axis=2, loc=loc(f"{p}{tag}_c"), ip=ip).output
        return top.ReshapeOp(T([B, C, d]), xc, shape=[B, C, d], loc=loc(f"{p}{tag}c"), ip=ip).output

    qc = perm_then_rep2(qn, "q")
    kc = perm_then_rep2(kn, "k")
    vc4 = top.PermuteOp(T([N, vh, C, d]), top.ReshapeOp(T([N, C, vh, d]), v, shape=[N, C, vh, d], loc=loc(f"{p}vr"), ip=ip).output, order=[0, 2, 1, 3], loc=loc(f"{p}vc4"), ip=ip).output
    vc = top.ReshapeOp(T([B, C, d]), vc4, shape=[B, C, d], loc=loc(f"{p}vc"), ip=ip).output
    gc = top.PermuteOp(T([N, vh, C]), top.ReshapeOp(T([N, C, vh]), g, shape=[N, C, vh], loc=loc(f"{p}gr"), ip=ip).output, order=[0, 2, 1], loc=loc(f"{p}gc"), ip=ip).output
    bc = top.PermuteOp(T([N, vh, C]), top.ReshapeOp(T([N, C, vh]), beta, shape=[N, C, vh], loc=loc(f"{p}br"), ip=ip).output, order=[0, 2, 1], loc=loc(f"{p}bc"), ip=ip).output

    gc_2d = top.ReshapeOp(T([B, C]), gc, shape=[B, C], loc=loc(f"{p}gc2"), ip=ip).output
    gcum_2d = top.MatMulOp(T([B, C]), gc_2d, w_tril_t, m.none_op, loc=loc(f"{p}gcum_mm"), ip=ip).output

    bc_e = top.ReshapeOp(T([B, C, 1]), bc, shape=[B, C, 1], loc=loc(f"{p}bc4"), ip=ip).output
    k_beta = top.MulOp(T([B, C, d]), [kc, bc_e], loc=loc(f"{p}kb"), ip=ip).output
    v_beta = top.MulOp(T([B, C, d]), [vc, bc_e], loc=loc(f"{p}vb"), ip=ip).output

    gi = top.ReshapeOp(T([B, C, 1]), gcum_2d, shape=[B, C, 1], loc=loc(f"{p}gi"), ip=ip).output
    gj = top.ReshapeOp(T([B, 1, C]), gcum_2d, shape=[B, 1, C], loc=loc(f"{p}gj"), ip=ip).output
    w_tril_inc_s = top.ReshapeOp(T([1, C, C]), w_tril_inc, shape=[1, C, C], loc=loc(f"{p}wtis"), ip=ip).output
    w_eye_s = top.ReshapeOp(T([1, C, C]), w_eye, shape=[1, C, C], loc=loc(f"{p}weys"), ip=ip).output

    gdiff = top.SubOp(T([B, C, C]), [gi, gj], loc=loc(f"{p}gdiff"), ip=ip).output
    gdiff_inc = top.MulOp(T([B, C, C]), [gdiff, w_tril_inc_s], loc=loc(f"{p}gd_inc"), ip=ip).output
    exp_inc = top.ExpOp(T([B, C, C]), gdiff_inc, loc=loc(f"{p}exp_inc"), ip=ip).output
    dec_inc = top.MulOp(T([B, C, C]), [exp_inc, w_tril_inc_s], loc=loc(f"{p}dec_inc"), ip=ip).output

    kk = top.MatMulOp(T([B, C, C]), k_beta, kc, m.none_op, right_transpose=True, loc=loc(f"{p}kk"), ip=ip).output
    kk_exp = top.MulOp(T([B, C, C]), [kk, exp_inc], loc=loc(f"{p}kkd"), ip=ip).output
    qk = top.MatMulOp(T([B, C, C]), qc, kc, m.none_op, right_transpose=True, loc=loc(f"{p}qk"), ip=ip).output
    attn_intra = top.MulOp(T([B, C, C]), [qk, dec_inc], loc=loc(f"{p}aint"), ip=ip).output

    n_steps = int(math.log2(C))
    m0 = top.ReshapeOp(T([1, C, C]), _sl(m, top, loc, [1, 1, C, C], w_bm, [0, 0, 0, 0], [1, 1, C, C], f"{p}bm0"), shape=[1, C, C], loc=loc(f"{p}bm0r"), ip=ip).output
    l0 = top.MulOp(T([B, C, C]), [kk_exp, m0], loc=loc(f"{p}L0"), ip=ip).output
    A = top.SubOp(T([B, C, C]), [w_eye_s, l0], loc=loc(f"{p}D1"), ip=ip).output
    stop_step = (n_steps - 1) if schur_apply_last else n_steps
    for s in range(1, stop_step):
        ms = top.ReshapeOp(T([1, C, C]), _sl(m, top, loc, [1, 1, C, C], w_bm, [s, 0, 0, 0], [s + 1, 1, C, C], f"{p}bm{s}"), shape=[1, C, C], loc=loc(f"{p}bm{s}r"), ip=ip).output
        ls = top.MulOp(T([B, C, C]), [kk_exp, ms], loc=loc(f"{p}L{s}"), ip=ip).output
        al = top.MatMulOp(T([B, C, C]), A, ls, m.none_op, loc=loc(f"{p}AL{s}"), ip=ip).output
        ala = top.MatMulOp(T([B, C, C]), al, A, m.none_op, loc=loc(f"{p}ALA{s}"), ip=ip).output
        A = top.SubOp(T([B, C, C]), [A, ala], loc=loc(f"{p}D{s+1}"), ip=ip).output

    exp_g = top.ExpOp(T([B, C, 1]), gi, loc=loc(f"{p}expg"), ip=ip).output
    kbg = top.MulOp(T([B, C, d]), [k_beta, exp_g], loc=loc(f"{p}kbg"), ip=ip).output
    X = top.ConcatOp(T([B, C, 2 * d]), [v_beta, kbg], axis=2, loc=loc(f"{p}X"), ip=ip).output
    if schur_apply_last:
        H = C // 2
        B0 = _sl(m, top, loc, [B, H, H], A, [0, 0, 0], [B, H, H], f"{p}B0")
        B1 = _sl(m, top, loc, [B, H, H], A, [0, H, H], [B, C, C], f"{p}B1")
        Cb = _sl(m, top, loc, [B, H, H], kk_exp, [0, H, 0], [B, C, H], f"{p}Cb")
        X0 = _sl(m, top, loc, [B, H, 2 * d], X, [0, 0, 0], [B, H, 2 * d], f"{p}X0")
        X1 = _sl(m, top, loc, [B, H, 2 * d], X, [0, H, 0], [B, C, 2 * d], f"{p}X1")
        Y0 = top.MatMulOp(T([B, H, 2 * d]), B0, X0, m.none_op, loc=loc(f"{p}Y0"), ip=ip).output
        CY0 = top.MatMulOp(T([B, H, 2 * d]), Cb, Y0, m.none_op, loc=loc(f"{p}CY0"), ip=ip).output
        X1m = top.SubOp(T([B, H, 2 * d]), [X1, CY0], loc=loc(f"{p}X1m"), ip=ip).output
        Y1 = top.MatMulOp(T([B, H, 2 * d]), B1, X1m, m.none_op, loc=loc(f"{p}Y1"), ip=ip).output
        uw = top.ConcatOp(T([B, C, 2 * d]), [Y0, Y1], axis=1, loc=loc(f"{p}uw"), ip=ip).output
    else:
        uw = top.MatMulOp(T([B, C, 2 * d]), A, X, m.none_op, loc=loc(f"{p}uw"), ip=ip).output
    u = _sl(m, top, loc, [B, C, d], uw, [0, 0, 0], [B, C, d], f"{p}u")
    w = _sl(m, top, loc, [B, C, d], uw, [0, 0, d], [B, C, 2 * d], f"{p}w")

    q_exp = top.MulOp(T([B, C, d]), [qc, exp_g], loc=loc(f"{p}qexp"), ip=ip).output
    g_last = _sl(m, top, loc, [B, 1, 1], gi, [0, C - 1, 0], [B, C, 1], f"{p}glast")
    g_last_exp = top.ExpOp(T([B, 1, 1]), g_last, loc=loc(f"{p}glexp"), ip=ip).output
    k_dec_s = top.ExpOp(T([B, C, 1]), top.SubOp(T([B, C, 1]), [g_last, gi], loc=loc(f"{p}glsub"), ip=ip).output, loc=loc(f"{p}kds"), ip=ip).output
    k_dec = top.MulOp(T([B, C, d]), [kc, k_dec_s], loc=loc(f"{p}kdec"), ip=ip).output
    k_dec_t = top.PermuteOp(T([B, d, C]), k_dec, order=[0, 2, 1], loc=loc(f"{p}kdect"), ip=ip).output

    u4 = top.ReshapeOp(T([N, vh, C, d]), u, shape=[N, vh, C, d], loc=loc(f"{p}u4"), ip=ip).output
    w4 = top.ReshapeOp(T([N, vh, C, d]), w, shape=[N, vh, C, d], loc=loc(f"{p}w4"), ip=ip).output
    qe4 = top.ReshapeOp(T([N, vh, C, d]), q_exp, shape=[N, vh, C, d], loc=loc(f"{p}qe4"), ip=ip).output
    ai4 = top.ReshapeOp(T([N, vh, C, C]), attn_intra, shape=[N, vh, C, C], loc=loc(f"{p}ai4"), ip=ip).output
    kdt4 = top.ReshapeOp(T([N, vh, d, C]), k_dec_t, shape=[N, vh, d, C], loc=loc(f"{p}kdect4"), ip=ip).output
    gl4 = top.ReshapeOp(T([N, vh, 1, 1]), g_last_exp, shape=[N, vh, 1, 1], loc=loc(f"{p}gl4"), ip=ip).output

    # Materialize 3D S so canonicalizer cannot fold rec0 back to 4D [1, vh, d, d]
    S = top.MulConstOp(T([vh, d, d]), top.ReshapeOp(T([vh, d, d]), rec0, shape=[vh, d, d], loc=loc(f"{p}S0"), ip=ip).output, const_val=1.0, loc=loc(f"{p}S0m"), ip=ip).output
    out_chunks = []
    for c in range(N):
        u_c = top.ReshapeOp(T([vh, C, d]), _sl(m, top, loc, [1, vh, C, d], u4, [c, 0, 0, 0], [c + 1, vh, C, d], f"{p}us{c}"), shape=[vh, C, d], loc=loc(f"{p}ur{c}"), ip=ip).output
        w_c = top.ReshapeOp(T([vh, C, d]), _sl(m, top, loc, [1, vh, C, d], w4, [c, 0, 0, 0], [c + 1, vh, C, d], f"{p}ws{c}"), shape=[vh, C, d], loc=loc(f"{p}wr{c}"), ip=ip).output
        qe_c = top.ReshapeOp(T([vh, C, d]), _sl(m, top, loc, [1, vh, C, d], qe4, [c, 0, 0, 0], [c + 1, vh, C, d], f"{p}qs{c}"), shape=[vh, C, d], loc=loc(f"{p}qr{c}"), ip=ip).output
        ai_c = top.ReshapeOp(T([vh, C, C]), _sl(m, top, loc, [1, vh, C, C], ai4, [c, 0, 0, 0], [c + 1, vh, C, C], f"{p}as{c}"), shape=[vh, C, C], loc=loc(f"{p}ar{c}"), ip=ip).output
        kdt_c = top.ReshapeOp(T([vh, d, C]), _sl(m, top, loc, [1, vh, d, C], kdt4, [c, 0, 0, 0], [c + 1, vh, d, C], f"{p}ks{c}"), shape=[vh, d, C], loc=loc(f"{p}kr{c}"), ip=ip).output
        gl_c = top.ReshapeOp(T([vh, 1, 1]), _sl(m, top, loc, [1, vh, 1, 1], gl4, [c, 0, 0, 0], [c + 1, vh, 1, 1], f"{p}gs{c}"), shape=[vh, 1, 1], loc=loc(f"{p}gr{c}"), ip=ip).output

        wq_c = top.ConcatOp(T([vh, 2 * C, d]), [w_c, qe_c], axis=1, loc=loc(f"{p}wqc{c}"), ip=ip).output
        wqS = top.MatMulOp(T([vh, 2 * C, d]), wq_c, S, m.none_op, loc=loc(f"{p}wqS{c}"), ip=ip).output
        ws = _sl(m, top, loc, [vh, C, d], wqS, [0, 0, 0], [vh, C, d], f"{p}wS{c}")
        o_inter = _sl(m, top, loc, [vh, C, d], wqS, [0, C, 0], [vh, 2 * C, d], f"{p}oi{c}")
        v_new = top.SubOp(T([vh, C, d]), [u_c, ws], loc=loc(f"{p}vn{c}"), ip=ip).output
        o_intra = top.MatMulOp(T([vh, C, d]), ai_c, v_new, m.none_op, loc=loc(f"{p}oa{c}"), ip=ip).output
        o_c = top.AddOp(T([vh, C, d]), [o_inter, o_intra], loc=loc(f"{p}oc{c}"), ip=ip).output
        out_chunks.append(top.ReshapeOp(T([1, vh, C, d]), o_c, shape=[1, vh, C, d], loc=loc(f"{p}or{c}"), ip=ip).output)

        kv_upd = top.MatMulOp(T([vh, d, d]), kdt_c, v_new, m.none_op, loc=loc(f"{p}kvu{c}"), ip=ip).output
        S_dec = top.MulOp(T([vh, d, d]), [S, gl_c], loc=loc(f"{p}Sd{c}"), ip=ip).output
        sn_name = f"{p}Sn_last" if c == N - 1 else f"{p}Sn{c}"
        S = top.AddOp(T([vh, d, d]), [S_dec, kv_upd], loc=loc(sn_name), ip=ip).output

    if N == 1:
        out_r = top.PermuteOp(T([1, L, vh, d]), out_chunks[0], order=[0, 2, 1, 3], loc=loc(f"{p}or_out"), ip=ip).output
    else:
        out_4d = top.ConcatOp(T([N, vh, C, d]), out_chunks, axis=0, loc=loc(f"{p}ocat"), ip=ip).output
        out_p = top.PermuteOp(T([N, C, vh, d]), out_4d, order=[0, 2, 1, 3], loc=loc(f"{p}op"), ip=ip).output
        out_r = top.ReshapeOp(T([1, L, vh, d]), out_p, shape=[1, L, vh, d], loc=loc(f"{p}or_out"), ip=ip).output
    S_out = top.ReshapeOp(T([1, vh, d, d]), S, shape=[1, vh, d, d], loc=loc(f"{p}Sout"), ip=ip).output
    return out_r, S_out


def emit_rope_explicit_L(m, tag, x, cos, sin, L, heads, rot_dim):
    """Exact contiguous_halves RoPE without tpu.Rope LMEM overlap at L=2048."""
    loc, _, top, _, _ = _mlir_env()
    T, ip, half = m.get_tensor_type, m.insert_point, rot_dim // 2
    x1 = _sl(m, top, loc, [1, L, heads, half], x, [0, 0, 0, 0], [1, L, heads, half], f"{tag}_x1")
    x2 = _sl(m, top, loc, [1, L, heads, half], x, [0, 0, 0, half], [1, L, heads, rot_dim], f"{tag}_x2")
    nx2 = top.MulConstOp(T([1, L, heads, half]), x2, const_val=-1.0, loc=loc(f"{tag}_nx2"), ip=ip).output
    x_rot = top.ConcatOp(T([1, L, heads, rot_dim]), [nx2, x1], axis=3, loc=loc(f"{tag}_swap"), ip=ip).output
    p1 = top.MulOp(T([1, L, heads, rot_dim]), [x, cos], loc=loc(f"{tag}_xc"), ip=ip).output
    p2 = top.MulOp(T([1, L, heads, rot_dim]), [x_rot, sin], loc=loc(f"{tag}_xs"), ip=ip).output
    return top.AddOp(T([1, L, heads, rot_dim]), [p1, p2], loc=loc(f"{tag}_out"), ip=ip).output


def emit_lin_layer_unified(m, lid, in0, in_conv, in_rec, cfg, lanes, L,
                           ple_emb=None, ple_hist=None, gdn_consts=None, C=64, *,
                           router_topk=emit_iter_topk_L, decode_conv=None):
    """Unified linear-attention layer for Decode (L=1) and Prefill (L>=64) with identical coeff_mem."""
    loc, StringAttr, top, _, _ = _mlir_env()
    tc = cfg["text_config"]
    hidden, hc, hc_lr, eps = tc["hidden_size"], tc["hc_count"], tc["hc_lowrank"], tc["rms_norm_eps"]
    kh, vh, hd = tc["linear_num_key_heads"], tc["linear_num_value_heads"], tc["linear_key_head_dim"]
    kdim, vdim, ck = kh * hd, vh * hd, tc["linear_conv_kernel_dim"]
    cdim = 2 * kdim + vdim
    ne, top_k, si, mi = tc["num_experts"], tc["num_experts_per_tok"], tc["shared_expert_intermediate_size"], tc["moe_intermediate_size"]
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point

    ple_hist_out = None
    if ple_emb is not None:
        in0, ple_hist_out = emit_ple_shared(m, p, in0, ple_emb, ple_hist, cfg, L)

    mixed, a_inj = emit_hc_L(m, f"{p}attn_hc", in0, hc, hidden, hc_lr, eps, L)
    qkv = top.MatMulOp(T([1, L, cdim]), mixed, m.create_weight_op(f"{p}in_proj_qkv.weight", [hidden, cdim]), m.none_op, loc=loc(f"{p}in_proj_qkv"), ip=ip).output
    z = top.MatMulOp(T([1, L, vdim]), mixed, m.create_weight_op(f"{p}in_proj_z.weight", [hidden, vdim]), m.none_op, loc=loc(f"{p}in_proj_z"), ip=ip).output
    a = top.MatMulOp(T([1, L, vh]), mixed, m.create_weight_op(f"{p}in_proj_a_t.weight", [vh, hidden]), m.create_weight_op(f"{p}in_proj_a.bias", [1, 1, vh]), right_transpose=True, loc=loc(f"{p}in_proj_a"), ip=ip).output
    b = top.MatMulOp(T([1, L, vh]), mixed, m.create_weight_op(f"{p}in_proj_b_t.weight", [vh, hidden]), m.none_op, right_transpose=True, loc=loc(f"{p}in_proj_b"), ip=ip).output

    if L == 1 and decode_conv is not None:
        conv_out, cr = decode_conv(m, p, p, in_conv, qkv)
    else:
        prev3 = _sl(m, top, loc, [1, ck - 1, cdim], in_conv, [0, 1, 0], [1, ck, cdim], f"{p}prev3")
        cseq = top.ConcatOp(T([1, L + ck - 1, cdim]), [prev3, qkv], axis=1, loc=loc(f"{p}cseq"), ip=ip).output
        conv_out = cseq if L == 1 else _sl(m, top, loc, [1, ck, cdim], cseq, [0, L - 1, 0], [1, L + ck - 1, cdim], f"{p}conv_out")
        acc = None
        for k in range(ck):
            tap = _sl(m, top, loc, [1, L, cdim], cseq, [0, k, 0], [1, k + L, cdim], f"{p}ct{k}")
            wk = m.create_weight_op(f"{p}conv1d_k{k}.weight", [1, 1, cdim])
            prod = top.MulOp(T([1, L, cdim]), [tap, wk], loc=loc(f"{p}cm{k}"), ip=ip).output
            acc = prod if acc is None else top.AddOp(T([1, L, cdim]), [acc, prod], loc=loc(f"{p}ca{k}"), ip=ip).output

    if L == 1:
        if decode_conv is None:
            cr = top.SiLUOp(T([1, cdim]), top.ReshapeOp(T([1, cdim]), acc, shape=[1, cdim], loc=loc(f"{p}cr_r"), ip=ip).output, loc=loc(f"{p}csilu"), ip=ip).output
        q = _sl(m, top, loc, [1, kdim], cr, [0, 0], [1, kdim], f"{p}qs")
        k_t = _sl(m, top, loc, [1, kdim], cr, [0, kdim], [1, 2 * kdim], f"{p}ks")
        v = _sl(m, top, loc, [1, vdim], cr, [0, 2 * kdim], [1, cdim], f"{p}vs")
        beta = top.SigmoidOp(T([1, 1, vh]), b, loc=loc(f"{p}bsig"), ip=ip).output
        g = top.MulOp(T([1, 1, vh]), [top.SoftplusOp(T([1, 1, vh]), a, loc=loc(f"{p}asp"), ip=ip).output, m.create_weight_op(f"{p}A_log.weight", [1, 1, vh])], loc=loc(f"{p}gmul"), ip=ip).output
        core = top.RecurrentGatedDeltaRuleOp(T([1, 1, vh, hd]), q, k_t, v, g, beta, in_rec, num_k_heads=kh, num_v_heads=vh, d=hd, use_qk_l2norm=True, scale=1.0 / math.sqrt(hd), loc=loc(f"{p}gdn_rec"), ip=ip).attn_out
        rec_out = None
    else:
        cr = top.SiLUOp(T([1, L, cdim]), acc, loc=loc(f"{p}csilu"), ip=ip).output
        q = top.ReshapeOp(T([1, L, kh, hd]), _sl(m, top, loc, [1, L, kdim], cr, [0, 0, 0], [1, L, kdim], f"{p}qs"), shape=[1, L, kh, hd], loc=loc(f"{p}qr"), ip=ip).output
        k_t = top.ReshapeOp(T([1, L, kh, hd]), _sl(m, top, loc, [1, L, kdim], cr, [0, 0, kdim], [1, L, 2 * kdim], f"{p}ks"), shape=[1, L, kh, hd], loc=loc(f"{p}kr"), ip=ip).output
        v = top.ReshapeOp(T([1, L, vh, hd]), _sl(m, top, loc, [1, L, vdim], cr, [0, 0, 2 * kdim], [1, L, cdim], f"{p}vs"), shape=[1, L, vh, hd], loc=loc(f"{p}vr"), ip=ip).output
        beta = top.SigmoidOp(T([1, L, vh]), b, loc=loc(f"{p}bsig"), ip=ip).output
        g = top.MulOp(T([1, L, vh]), [top.SoftplusOp(T([1, L, vh]), a, loc=loc(f"{p}asp"), ip=ip).output, m.create_weight_op(f"{p}A_log.weight", [1, 1, vh])], loc=loc(f"{p}gmul"), ip=ip).output
        core, rec_out = emit_static_chunk_gdn(m, q, k_t, v, g, beta, in_rec, gdn_consts, L, kh, vh, hd, C=C, prefix=f"{p}gdn.")

    core = top.RMSNormOp(T([1, L, vh, hd]), core, m.create_weight_op(f"{p}linear_norm.weight", [hd]), eps=eps, loc=loc(f"{p}gdn_norm"), ip=ip).output
    core = top.MulOp(T([1, L, vdim]), [top.ReshapeOp(T([1, L, vdim]), core, shape=[1, L, vdim], loc=loc(f"{p}gdn_flat"), ip=ip).output, top.SigmoidOp(T([1, L, vdim]), z, loc=loc(f"{p}zsig"), ip=ip).output], loc=loc(f"{p}ggate"), ip=ip).output
    o = top.MatMulOp(T([1, L, hidden]), core, m.create_weight_op(f"{p}out_proj.weight", [vdim, hidden]), m.none_op, loc=loc(f"{p}out_proj"), ip=ip).output
    res = emit_hc_add_L(m, f"{p}attn_add", in0, o, a_inj, hidden, hc, L)
    mm, minj = emit_hc_L(m, f"{p}mlp_hc", res, hc, hidden, hc_lr, eps, L)
    if L == 1:
        moe = emit_fused_moe_unsplit(m, p, mm, hidden, si, mi, ne, top_k, lanes, router_topk=router_topk)
    else:
        moe = emit_fused_moe_split2(m, p, mm, hidden, si, mi, ne, top_k, lanes, L)
    return emit_hc_add_L(m, f"{p}mlp_add", res, moe, minj, hidden, hc, L), conv_out, rec_out, ple_hist_out


def emit_attn_pre_L(m, lid, in0, cos, sin, cfg, L):
    """Full-attention pre-FA subgraph: attn_hc + qkv + norms + RoPE."""
    loc, StringAttr, top, _, _ = _mlir_env()
    tc = cfg["text_config"]
    hidden, hc, hc_lr, eps = tc["hidden_size"], tc["hc_count"], tc["hc_lowrank"], tc["rms_norm_eps"]
    qh, kvh, hd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
    qdim, kvdim, rot_dim = qh * hd, kvh * hd, int(hd * tc["rope_parameters"]["partial_rotary_factor"])
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point

    mixed, a_inj = emit_hc_L(m, f"{p}attn_hc", in0, hc, hidden, hc_lr, eps, L)
    qg = top.ReshapeOp(T([1, L, qh, 2 * hd]), top.MatMulOp(T([1, L, 2 * qdim]), mixed, m.create_weight_op(f"{p}q_proj.weight", [hidden, 2 * qdim]), m.none_op, loc=loc(f"{p}q_proj"), ip=ip).output, shape=[1, L, qh, 2 * hd], loc=loc(f"{p}qg_r"), ip=ip).output
    q = _sl(m, top, loc, [1, L, qh, hd], qg, [0, 0, 0, 0], [1, L, qh, hd], f"{p}q_s")
    gate_raw = top.ReshapeOp(T([1, L, qdim]), _sl(m, top, loc, [1, L, qh, hd], qg, [0, 0, 0, hd], [1, L, qh, 2 * hd], f"{p}g_s"), shape=[1, L, qdim], loc=loc(f"{p}gf"), ip=ip).output
    kv = top.MatMulOp(T([1, L, 2 * kvdim]), mixed, m.create_weight_op(f"{p}kv_proj.weight", [hidden, 2 * kvdim]), m.none_op, loc=loc(f"{p}kv_proj"), ip=ip).output
    k = top.ReshapeOp(T([1, L, kvh, hd]), _sl(m, top, loc, [1, L, kvdim], kv, [0, 0, 0], [1, L, kvdim], f"{p}k_s"), shape=[1, L, kvh, hd], loc=loc(f"{p}k_r"), ip=ip).output
    v = top.ReshapeOp(T([1, L, kvh, hd]), _sl(m, top, loc, [1, L, kvdim], kv, [0, 0, kvdim], [1, L, 2 * kvdim], f"{p}v_s"), shape=[1, L, kvh, hd], loc=loc(f"{p}v_cache"), ip=ip).output
    q = top.RMSNormOp(T([1, L, qh, hd]), q, m.create_weight_op(f"{p}q_norm.weight", [hd]), eps=eps, loc=loc(f"{p}q_norm"), ip=ip).output
    k = top.RMSNormOp(T([1, L, kvh, hd]), k, m.create_weight_op(f"{p}k_norm.weight", [hd]), eps=eps, loc=loc(f"{p}k_norm"), ip=ip).output
    if L == 1:
        q_rot = top.RopeOp(T([1, 1, qh, rot_dim]), _sl(m, top, loc, [1, 1, qh, rot_dim], q, [0, 0, 0, 0], [1, 1, qh, rot_dim], f"{p}qr"), sin, cos, rope_mode=StringAttr.get("contiguous_halves"), loc=loc(f"{p}q_rope"), ip=ip).output
        k_rot = top.RopeOp(T([1, 1, kvh, rot_dim]), _sl(m, top, loc, [1, 1, kvh, rot_dim], k, [0, 0, 0, 0], [1, 1, kvh, rot_dim], f"{p}kr"), sin, cos, rope_mode=StringAttr.get("contiguous_halves"), loc=loc(f"{p}k_rope"), ip=ip).output
    else:
        q_rot = emit_rope_explicit_L(m, f"{p}q_rope", _sl(m, top, loc, [1, L, qh, rot_dim], q, [0, 0, 0, 0], [1, L, qh, rot_dim], f"{p}qr"), cos, sin, L, qh, rot_dim)
        k_rot = emit_rope_explicit_L(m, f"{p}k_rope", _sl(m, top, loc, [1, L, kvh, rot_dim], k, [0, 0, 0, 0], [1, L, kvh, rot_dim], f"{p}kr"), cos, sin, L, kvh, rot_dim)
    q = top.ConcatOp(T([1, L, qh, hd]), [q_rot, _sl(m, top, loc, [1, L, qh, hd - rot_dim], q, [0, 0, 0, rot_dim], [1, L, qh, hd], f"{p}qp")], axis=3, loc=loc(f"{p}q_cat"), ip=ip).output
    k_cat = top.ConcatOp(T([1, L, kvh, hd]), [k_rot, _sl(m, top, loc, [1, L, kvh, hd - rot_dim], k, [0, 0, 0, rot_dim], [1, L, kvh, hd], f"{p}kp")], axis=3, loc=loc(f"{p}k_cache"), ip=ip).output
    return q, k_cat, v, gate_raw, a_inj, mixed


def emit_lin_pre_L(m, lid, in0, in_conv, cfg, L, ple_emb=None, ple_hist=None, *, prefill_conv=None):
    """Linear-attention pre-GDN subgraph (100% TPU_STATIC): optional PLE + attn_hc + qkvz/ab + conv1d."""
    loc, _, top, _, _ = _mlir_env()
    tc = cfg["text_config"]
    hidden, hc, hc_lr, eps = tc["hidden_size"], tc["hc_count"], tc["hc_lowrank"], tc["rms_norm_eps"]
    kh, vh, hd = tc["linear_num_key_heads"], tc["linear_num_value_heads"], tc["linear_key_head_dim"]
    kdim, vdim, ck = kh * hd, vh * hd, tc["linear_conv_kernel_dim"]
    cdim = 2 * kdim + vdim
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point

    ple_hist_out = None
    x_ple = in0
    if ple_emb is not None:
        x_ple, ple_hist_out = emit_ple_shared(m, p, in0, ple_emb, ple_hist, cfg, L)

    mixed, a_inj = emit_hc_L(m, f"{p}attn_hc", x_ple, hc, hidden, hc_lr, eps, L)
    qkv = top.MatMulOp(T([1, L, cdim]), mixed, m.create_weight_op(f"{p}in_proj_qkv.weight", [hidden, cdim]), m.none_op, loc=loc(f"{p}in_proj_qkv"), ip=ip).output
    z = top.MatMulOp(T([1, L, vdim]), mixed, m.create_weight_op(f"{p}in_proj_z.weight", [hidden, vdim]), m.none_op, loc=loc(f"{p}in_proj_z"), ip=ip).output
    a = top.MatMulOp(T([1, L, vh]), mixed, m.create_weight_op(f"{p}in_proj_a_t.weight", [vh, hidden]), m.create_weight_op(f"{p}in_proj_a.bias", [1, 1, vh]), right_transpose=True, loc=loc(f"{p}in_proj_a"), ip=ip).output
    b = top.MatMulOp(T([1, L, vh]), mixed, m.create_weight_op(f"{p}in_proj_b_t.weight", [vh, hidden]), m.none_op, right_transpose=True, loc=loc(f"{p}in_proj_b"), ip=ip).output

    if prefill_conv is not None:
        q, k_t, v, conv_out = prefill_conv(m, p, qkv, in_conv, L)
    else:
        # Materialize prev3 (48 KB) into neuron memory so Concat(prev3, qkv) lowers to zero-copy only_merge=true
        # (eliminates 33.6 MB S2S copy at L=2048; -0.785 ms/layer = -23.6 ms/2K verified on 10160).
        prev3 = top.MulConstOp(T([1, ck - 1, cdim]), _sl(m, top, loc, [1, ck - 1, cdim], in_conv, [0, 1, 0], [1, ck, cdim], f"{p}prev3"), const_val=1.0, loc=loc(f"{p}prev3_m"), ip=ip).output
        cseq = top.ConcatOp(T([1, L + ck - 1, cdim]), [prev3, qkv], axis=1, loc=loc(f"{p}cseq"), ip=ip).output
        conv_out = _sl(m, top, loc, [1, ck, cdim], cseq, [0, L - 1, 0], [1, L + ck - 1, cdim], f"{p}conv_out")
        acc = None
        for k in range(ck):
            tap = _sl(m, top, loc, [1, L, cdim], cseq, [0, k, 0], [1, k + L, cdim], f"{p}ct{k}")
            wk = m.create_weight_op(f"{p}conv1d_k{k}.weight", [1, 1, cdim])
            prod = top.MulOp(T([1, L, cdim]), [tap, wk], loc=loc(f"{p}cm{k}"), ip=ip).output
            acc = prod if acc is None else top.AddOp(T([1, L, cdim]), [acc, prod], loc=loc(f"{p}ca{k}"), ip=ip).output

        cr = top.SiLUOp(T([1, L, cdim]), acc, loc=loc(f"{p}csilu"), ip=ip).output
        q = top.ReshapeOp(T([1, L, kh, hd]), _sl(m, top, loc, [1, L, kdim], cr, [0, 0, 0], [1, L, kdim], f"{p}qs"), shape=[1, L, kh, hd], loc=loc(f"{p}qr"), ip=ip).output
        k_t = top.ReshapeOp(T([1, L, kh, hd]), _sl(m, top, loc, [1, L, kdim], cr, [0, 0, kdim], [1, L, 2 * kdim], f"{p}ks"), shape=[1, L, kh, hd], loc=loc(f"{p}kr"), ip=ip).output
        v = top.ReshapeOp(T([1, L, vh, hd]), _sl(m, top, loc, [1, L, vdim], cr, [0, 0, 2 * kdim], [1, L, cdim], f"{p}vs"), shape=[1, L, vh, hd], loc=loc(f"{p}vr"), ip=ip).output
    beta = top.MulConstOp(T([1, L, vh]), top.SigmoidOp(T([1, L, vh]), b, loc=loc(f"{p}bsig"), ip=ip).output, const_val=1.0, loc=loc(f"{p}beta_bf16"), ip=ip).output
    z_sig = top.MulConstOp(T([1, L, vdim]), top.SigmoidOp(T([1, L, vdim]), z, loc=loc(f"{p}zsig"), ip=ip).output, const_val=1.0, loc=loc(f"{p}zsig_bf16"), ip=ip).output
    g = top.MulOp(T([1, L, vh]), [top.SoftplusOp(T([1, L, vh]), a, loc=loc(f"{p}asp"), ip=ip).output, m.create_weight_op(f"{p}A_log.weight", [1, 1, vh])], loc=loc(f"{p}gmul"), ip=ip).output
    return q, k_t, v, g, beta, z_sig, a_inj, conv_out, ple_hist_out, x_ple


def emit_lin_mid_L(m, lid, res_in, core_in, z_in, a_inj, cfg, L, *, router_topk=emit_iter_topk_L):
    """Linear-attention post-GDN pre-MoE subgraph (100% TPU_STATIC): norm+gate+o_proj+hc+shared+router."""
    loc, _, top, _, _ = _mlir_env()
    tc = cfg["text_config"]
    hidden, hc, hc_lr, eps = tc["hidden_size"], tc["hc_count"], tc["hc_lowrank"], tc["rms_norm_eps"]
    vh, hd = tc["linear_num_value_heads"], tc["linear_key_head_dim"]
    vdim = vh * hd
    ne, top_k, si = tc["num_experts"], tc["num_experts_per_tok"], tc["shared_expert_intermediate_size"]
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point

    core = top.RMSNormOp(T([1, L, vh, hd]), core_in, m.create_weight_op(f"{p}linear_norm.weight", [hd]), eps=eps, loc=loc(f"{p}gdn_norm"), ip=ip).output
    core = top.MulOp(T([1, L, vdim]), [top.ReshapeOp(T([1, L, vdim]), core, shape=[1, L, vdim], loc=loc(f"{p}gdn_flat"), ip=ip).output, z_in], loc=loc(f"{p}ggate"), ip=ip).output
    o = top.MatMulOp(T([1, L, hidden]), core, m.create_weight_op(f"{p}out_proj.weight", [vdim, hidden]), m.none_op, loc=loc(f"{p}out_proj"), ip=ip).output
    res = emit_hc_add_L(m, f"{p}attn_add", res_in, o, a_inj, hidden, hc, L)
    mm, minj = emit_hc_L(m, f"{p}mlp_hc", res, hc, hidden, hc_lr, eps, L)
    shared_out, tk_idxs, s_norm = emit_shared_router_L(m, p, mm, hidden, si, ne, top_k, L, router_topk=router_topk)
    res_shared = emit_hc_add_L(m, f"{p}mlp_add", res, shared_out, minj, hidden, hc, L)
    return res_shared, mm, minj, tk_idxs, s_norm


def emit_attn_mid_L(m, lid, res_in, fa_out, gate_raw, a_inj, cfg, L, *, router_topk=emit_iter_topk_L):
    """Full-attention post-FA pre-MoE subgraph (100% TPU_STATIC): gate+o_proj+hc+shared+router."""
    loc, _, top, _, _ = _mlir_env()
    tc = cfg["text_config"]
    hidden, hc, hc_lr, eps = tc["hidden_size"], tc["hc_count"], tc["hc_lowrank"], tc["rms_norm_eps"]
    qh, hd = tc["num_attention_heads"], tc["head_dim"]
    qdim = qh * hd
    ne, top_k, si = tc["num_experts"], tc["num_experts_per_tok"], tc["shared_expert_intermediate_size"]
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point

    gate = top.SigmoidOp(T([1, L, qdim]), gate_raw, loc=loc(f"{p}g_sig"), ip=ip).output
    fa_g = top.MulOp(T([1, L, qdim]), [fa_out, gate], loc=loc(f"{p}fag"), ip=ip).output
    o = top.MatMulOp(T([1, L, hidden]), fa_g, m.create_weight_op(f"{p}o_proj.weight", [qdim, hidden]), m.none_op, loc=loc(f"{p}o_proj"), ip=ip).output
    res = emit_hc_add_L(m, f"{p}attn_add", res_in, o, a_inj, hidden, hc, L)
    mm, minj = emit_hc_L(m, f"{p}mlp_hc", res, hc, hidden, hc_lr, eps, L)
    shared_out, tk_idxs, s_norm = emit_shared_router_L(m, p, mm, hidden, si, ne, top_k, L, router_topk=router_topk)
    res_shared = emit_hc_add_L(m, f"{p}mlp_add", res, shared_out, minj, hidden, hc, L)
    return res_shared, mm, minj, tk_idxs, s_norm


def emit_attn_post_L(m, lid, res_in, fa_out, gate_raw, a_inj, cfg, lanes, L, *, router_topk=emit_iter_topk_L):
    """Full-attention post-FA subgraph: sigmoid(gate) + gate_mul + o_proj + attn_add + mlp_hc + Split-2 MoE + mlp_add."""
    loc, _, top, _, _ = _mlir_env()
    tc = cfg["text_config"]
    hidden, hc, hc_lr, eps = tc["hidden_size"], tc["hc_count"], tc["hc_lowrank"], tc["rms_norm_eps"]
    qh, hd = tc["num_attention_heads"], tc["head_dim"]
    qdim = qh * hd
    ne, top_k, si, mi = tc["num_experts"], tc["num_experts_per_tok"], tc["shared_expert_intermediate_size"], tc["moe_intermediate_size"]
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point

    gate = top.SigmoidOp(T([1, L, qdim]), gate_raw, loc=loc(f"{p}g_sig"), ip=ip).output
    fa_g = top.MulOp(T([1, L, qdim]), [fa_out, gate], loc=loc(f"{p}fag"), ip=ip).output
    o = top.MatMulOp(T([1, L, hidden]), fa_g, m.create_weight_op(f"{p}o_proj.weight", [qdim, hidden]), m.none_op, loc=loc(f"{p}o_proj"), ip=ip).output
    res = emit_hc_add_L(m, f"{p}attn_add", res_in, o, a_inj, hidden, hc, L)
    mm, minj = emit_hc_L(m, f"{p}mlp_hc", res, hc, hidden, hc_lr, eps, L)
    if L == 1:
        moe = emit_fused_moe_unsplit(m, p, mm, hidden, si, mi, ne, top_k, lanes, router_topk=router_topk)
    else:
        moe = emit_fused_moe_split2(m, p, mm, hidden, si, mi, ne, top_k, lanes, L)
    return emit_hc_add_L(m, f"{p}mlp_add", res, moe, minj, hidden, hc, L)


def emit_attn_layer_unified(m, lid, in0, cos, sin, mask_op, cfg, lanes, L,
                            kv_len=0, hk=None, hv=None, mask_size=128):
    loc, _, top, _, _ = _mlir_env()
    tc = cfg["text_config"]
    qh, kvh, hd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
    qdim, kvdim = qh * hd, kvh * hd
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point

    q, k_cat, v, gate, a_inj, mixed = emit_attn_pre_L(m, lid, in0, cos, sin, cfg, L)
    if kv_len > 0:
        k_all = top.ReshapeOp(T([1, kv_len + L, kvh, hd]), top.ConcatOp(T([1, kv_len + L, kvdim]), [
            top.ReshapeOp(T([1, kv_len, kvdim]), hk, shape=[1, kv_len, kvdim], loc=loc(f"{p}hkf"), ip=ip).output,
            top.ReshapeOp(T([1, L, kvdim]), k_cat, shape=[1, L, kvdim], loc=loc(f"{p}knf"), ip=ip).output,
        ], axis=1, loc=loc(f"{p}kallf"), ip=ip).output, shape=[1, kv_len + L, kvh, hd], loc=loc(f"{p}kall"), ip=ip).output
        v_all = top.ReshapeOp(T([1, kv_len + L, kvh, hd]), top.ConcatOp(T([1, kv_len + L, kvdim]), [
            top.ReshapeOp(T([1, kv_len, kvdim]), hv, shape=[1, kv_len, kvdim], loc=loc(f"{p}hvf"), ip=ip).output,
            top.ReshapeOp(T([1, L, kvdim]), v, shape=[1, L, kvdim], loc=loc(f"{p}vnf"), ip=ip).output,
        ], axis=1, loc=loc(f"{p}vallf"), ip=ip).output, shape=[1, kv_len + L, kvh, hd], loc=loc(f"{p}vall"), ip=ip).output
        fa = top.FAttentionOp(T([1, L, qdim]), q, k_all, v_all, mask_op, m.none_op, scale=hd**-0.5, batch=1, q_head=qh, kv_head=kvh, dim=hd, mq=L, mk=kv_len + L, keep_dims=False, mask_size=mask_size, loc=loc(f"{p}fa"), ip=ip).output
    else:
        fa = top.FAttentionOp(T([1, L, qdim]), q, k_cat, v, mask_op, m.none_op, scale=hd**-0.5, batch=1, q_head=qh, kv_head=kvh, dim=hd, mq=L, mk=L, keep_dims=False, mask_size=mask_size, loc=loc(f"{p}fa"), ip=ip).output
    res_out = emit_attn_post_L(m, lid, in0, fa, gate, a_inj, cfg, lanes, L)
    return res_out, k_cat, v, mixed


def parse_final_mlir_weights(mlir_text: str):
    """Extract (coeff_addr, coeff_size, weight_file, loc_map, weights_by_name, raw_lines_by_name)."""
    m_ca = re.search(r"module\.coeff_addr\s*=\s*(\d+)\s*:\s*i64", mlir_text)
    m_cs = re.search(r"module\.coeff_size\s*=\s*(\d+)\s*:\s*i64", mlir_text)
    m_wf = re.search(r'module\.weight_file\s*=\s*"([^"]+)"', mlir_text)
    if not (m_ca and m_cs and m_wf):
        raise ValueError("Missing coeff_addr / coeff_size / weight_file in final.mlir")
    locs = dict(re.findall(r"(#loc\d+)\s*=\s*loc\(\"([^\"]+)\"\)", mlir_text))
    by_name, lines_by_name = {}, {}
    for ln in mlir_text.splitlines():
        if '"top.Weight"()' not in ln:
            continue
        m = re.search(r'->\s*tensor<([^,]+),\s*(\d+)\s*:\s*i64>\s*loc\((#loc\d+)\)', ln)
        if not m:
            continue
        tshape, addr, lid = m.group(1), int(m.group(2)), m.group(3)
        name = locs[lid]
        by_name[name] = (tshape, addr)
        lines_by_name[name] = (ln, tshape, addr, lid)
    return int(m_ca.group(1)), int(m_cs.group(1)), m_wf.group(1), locs, by_name, lines_by_name


def remap_final_mlir_to_stage(pf_mlir_path: Path, stage_mlir_path: Path, stage_npz_abs: str, out_mlir_path: Path):
    """Remap all top.Weight addresses in pf_mlir to stage_mlir's coeff_mem and inject unused
    stage weights into subfunc_0 so CreateCoeffMem writes a byte-identical coeff_mem blob."""
    st_txt = stage_mlir_path.read_text()
    pf_txt = pf_mlir_path.read_text()
    st_ca, st_cs, _, _, st_w, st_lines = parse_final_mlir_weights(st_txt)
    pf_ca, _, _, _, pf_w, _ = parse_final_mlir_weights(pf_txt)
    if st_ca != pf_ca:
        raise ValueError(f"coeff_addr mismatch: {st_ca} vs {pf_ca}")

    missing, mismatch, addr_map = [], [], {}
    for name, (tshape, old_addr) in pf_w.items():
        if name not in st_w:
            missing.append(name)
        elif st_w[name][0] != tshape:
            mismatch.append((name, tshape, st_w[name][0]))
        else:
            addr_map[old_addr] = st_w[name][1]
    if missing:
        raise ValueError(f"Weights in {pf_mlir_path.name} missing from stage: {missing[:10]}")
    if mismatch:
        raise ValueError(f"Weight shape/dtype mismatch in {pf_mlir_path.name}: {mismatch[:10]}")

    max_loc = max(int(x) for x in re.findall(r"#loc(\d+)", pf_txt))
    max_ssa = max(int(x) for x in re.findall(r"%(\d+)\s*=", pf_txt))

    out_txt = re.sub(r"module\.coeff_size\s*=\s*\d+\s*:\s*i64", f"module.coeff_size = {st_cs} : i64", pf_txt)
    out_txt = re.sub(r'module\.weight_file\s*=\s*"[^"]+"', f'module.weight_file = "{stage_npz_abs}"', out_txt)

    addr_re = re.compile(r"(,\s*)(\d+)(\s*:\s*i64>)")
    out_txt = addr_re.sub(lambda m: f"{m.group(1)}{addr_map[int(m.group(2))]}{m.group(3)}" if int(m.group(2)) in addr_map else m.group(0), out_txt)

    extra_ops, extra_locs = [], []
    for name, (raw_ln, tshape, addr, _) in st_lines.items():
        if name in pf_w:
            continue
        max_loc += 1
        max_ssa += 1
        attr_m = re.search(r'"top\.Weight"\(\)(\s*\{[^}]*\})?', raw_ln)
        attrs = attr_m.group(1) or ""
        extra_ops.append(f'      %{max_ssa} = "top.Weight"(){attrs} : () -> tensor<{tshape}, {addr} : i64> loc(#loc{max_loc})')
        extra_locs.append(f'#loc{max_loc} = loc("{name}")')

    m_sf0 = re.search(r"(func\.func @subfunc_0[^\n]+\{\n)", out_txt)
    if not m_sf0:
        raise ValueError(f"subfunc_0 not found in {pf_mlir_path}")
    ins_pos = m_sf0.end()
    out_txt = out_txt[:ins_pos] + "\n".join(extra_ops) + "\n" + out_txt[ins_pos:]
    out_txt = out_txt.rstrip() + "\n" + "\n".join(extra_locs) + "\n"
    out_mlir_path.write_text(out_txt)
    return len(pf_w), len(extra_ops), st_cs


def _deploy_and_remap(sub: Path, mlir_text: str, net_name: str, qfile: Path,
                      stage_final: Path, stage_npz_abs: str, out_bm: Path, target: str):
    """Run model_deploy up to final.mlir, remap weights to stage coeff_mem, and run codegen."""
    sub.mkdir(parents=True, exist_ok=True)
    (sub / f"{net_name}.mlir").write_text(mlir_text)
    tmp_bm = sub / f"{net_name}_raw.bmodel"
    subprocess.run(["model_deploy.py", "--mlir", f"{net_name}.mlir", "--chip", target, "--num_core", "4",
                    "--quantize", "W4BF16", "--q_group_size", "128", "--q_symmetric",
                    "--quantize_table", str(qfile.resolve()), "--quant_input", "--quant_output",
                    "--model", str(tmp_bm.resolve())], cwd=sub, check=True)
    tmp_bm.unlink(missing_ok=True)
    pf_final = sub / f"{net_name}_{target}_w4bf16_final.mlir"
    rm_mlir = sub / f"{net_name}_remapped.mlir"
    remap_final_mlir_to_stage(pf_final, stage_final, stage_npz_abs, rm_mlir)
    subprocess.run([
        "tpuc-opt", str(rm_mlir.resolve()),
        f"--codegen=model_file={out_bm.resolve()} embed_debug_info=False model_version=latest bmodel_only=False gdma_check=False rvti=False",
        "-o", "/dev/null",
    ], cwd=sub, check=True)
    # Remove intermediate addressed npz copies to keep disk lean
    for npz in sub.glob("*.npz"):
        npz.unlink(missing_ok=True)
    return out_bm


def build_pf_gdn(ckpt: Path, out_dir: Path, lens=DEFAULT_GDN_LENS, chip="cv84x6", only_mlir=False):
    """Build 1 shared weight-free 4-core static block-recursive GDN net (`qwen4_pf_gdn.bmodel`).

    Supports small-L tail chunks (L=4 with C=4, L=16 with C=16) and large chunks (L=64/256 with C=64),
    avoiding both 160MB DDR spills of unrolled L=2048 GDN and per-token step_one_qsa tail penalties.
    """
    final_bm = out_dir / "qwen4_pf_gdn.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm
    loc, _, top, MLIRImporter, Platform = _mlir_env()
    tc = json.loads((ckpt / "config.json").read_text())["text_config"]
    kh, vh, hd = tc["linear_num_key_heads"], tc["linear_num_value_heads"], tc["linear_key_head_dim"]
    target = resolve_chip(chip)
    gdir = out_dir / "pf_gdn"
    gdir.mkdir(parents=True, exist_ok=True)
    bmodels, mlirs = [], []
    for L in lens:
        C = min(int(L), 64)
        n_steps = int(math.log2(C))
        sub = gdir / f"n{L}"
        sub.mkdir(exist_ok=True)
        in_sh = [[1, L, kh, hd], [1, L, kh, hd], [1, L, vh, hd], [1, L, vh], [1, L, vh], [1, vh, hd, hd],
                 [C, C], [1, 1, C, C], [n_steps, 1, C, C], [1, 1, C, C]]
        out_sh = [[1, L, vh, hd], [1, vh, hd, hd]]
        with MLIRImporter(in_sh, out_sh, "qwen4_pf_gdn", Platform.LLM, ["F32"] * 10, weight_file="") as m:
            q, k, v, g, beta, rec0 = [m.create_input_op(loc(n), i) for i, n in enumerate(["q", "k", "v", "g", "beta", "r0"])]
            gc = tuple(m.create_input_op(loc(n), 6 + i) for i, n in enumerate(["tril_t", "tril_inc", "block_masks", "eye"]))
            out, sout = emit_static_chunk_gdn(m, q, k, v, g, beta, rec0, gc, L, kh=kh, vh=vh, d=hd, C=C, prefix="gdn.")
            m.create_return_op([out, sout])
            mp = sub / "qwen4_pf_gdn.mlir"
            mp.write_text(m.print_module())
            mlirs.append(mp)
        if not only_mlir:
            bm = sub / "qwen4_pf_gdn.bmodel"
            subprocess.run(["model_deploy.py", "--mlir", "qwen4_pf_gdn.mlir", "--chip", target, "--num_core", "4",
                            "--quantize", "W4BF16", "--q_group_size", "128", "--q_symmetric",
                            "--quant_input", "--quant_output", "--model", str(bm.resolve())], cwd=sub, check=True)
            bmodels.append(str(bm))
    if only_mlir:
        return mlirs
    subprocess.run(["model_tool", "--combine", *bmodels, "-o", str(final_bm)], check=True)
    return final_bm


def _render_pf_expert_mlp_mlir(M: int, hidden: int, inter: int, lanes: int, target: str,
                               net_name: str, count: int = 1) -> str:
    """Render 4-core static IO_TAG Scheme-A `tpu.A16MatMul` expert MLP MLIR (1x or 2x paired).

    Directly consumes native `qwen4_stage_s` `coeff_mem` layouts (`gw/uw` [inter, hidden/2] ui8,
    `gs_raw/us_raw` [lanes, inter/lanes, hidden/128] bf16, `dw` [hidden, inter/2] ui8,
    `ds_raw` [inter/128, hidden] bf16) and synthesizes CV84X6 noTrans `s_zp` (zp=8.0) on TPU
    with zero extra ION/RAM buffers.
    """
    gh = hidden // 128
    gi = inter // 128
    il = inter // lanes
    hl = hidden // lanes
    assert hidden % 128 == 0 and inter % 128 == 0 and inter % lanes == 0 and hidden % lanes == 0

    in_names, out_names, sig_args, ret_types, body = [], [], [], [], []
    body.append('    %none = "top.None"() : () -> none')
    body.append(f'    %zp_gu = "top.Weight"() : () -> tensor<{lanes}x{il}x{gh}x1xbf16> loc("zp_gu")')
    body.append(f'    %zp_dn = "top.Weight"() : () -> tensor<{lanes}x{hl}x{gi}x1xbf16> loc("zp_dn")')

    for k in range(count):
        sfx = "" if count == 1 else str(k)
        b = k * 7
        names = [f"x{sfx}", f"gw{sfx}", f"gs{sfx}_raw", f"uw{sfx}", f"us{sfx}_raw", f"dw{sfx}", f"ds{sfx}_raw"]
        types = [
            f"tensor<1x{M}x{hidden}xbf16>",
            f"tensor<{inter}x{hidden // 2}xui8>",
            f"tensor<{lanes}x{il}x{gh}xbf16>",
            f"tensor<{inter}x{hidden // 2}xui8>",
            f"tensor<{lanes}x{il}x{gh}xbf16>",
            f"tensor<{hidden}x{inter // 2}xui8>",
            f"tensor<{gi}x{hidden}xbf16>",
        ]
        in_names.extend(names)
        out_names.append(f"down{sfx}")
        ret_types.append(f"tensor<1x{M}x{hidden}xbf16>")
        for i, (nm, tp) in enumerate(zip(names, types)):
            sig_args.append(f"%arg{b + i}: {tp}")
            body.append(f'    %{nm} = "top.Input"(%arg{b + i}) : ({tp}) -> {tp} loc("{nm}")')

        for tag, raw in ((f"gs{sfx}", f"gs{sfx}_raw"), (f"us{sfx}", f"us{sfx}_raw")):
            body.append(f'    %{tag}_0 = "tpu.Reshape"(%{raw}) {{shape = [1, {lanes}, {il}, {gh}]}} : (tensor<{lanes}x{il}x{gh}xbf16>) -> tensor<1x{lanes}x{il}x{gh}xbf16> loc("{tag}_0")')
            body.append(f'    %{tag}_p = "tpu.Permute"(%{tag}_0, %none) {{order = [0, 2, 1, 3]}} : (tensor<1x{lanes}x{il}x{gh}xbf16>, none) -> tensor<1x{il}x{lanes}x{gh}xbf16> loc("{tag}_p")')
            body.append(f'    %{tag}_r = "tpu.Reshape"(%{tag}_p) {{shape = [{lanes}, {il}, {gh}, 1]}} : (tensor<1x{il}x{lanes}x{gh}xbf16>) -> tensor<{lanes}x{il}x{gh}x1xbf16> loc("{tag}_r")')
            body.append(f'    %{tag}_c = "tpu.Concat"(%zp_gu, %{tag}_r) {{axis = 3 : si32, do_relu = false, only_merge = false, relu_limit = -1.000000e+00 : f64}} : (tensor<{lanes}x{il}x{gh}x1xbf16>, tensor<{lanes}x{il}x{gh}x1xbf16>) -> tensor<{lanes}x{il}x{gh}x2xbf16> loc("{tag}_c")')
            body.append(f'    %{tag} = "tpu.Reshape"(%{tag}_c) {{shape = [{lanes}, {il}, {2 * gh}]}} : (tensor<{lanes}x{il}x{gh}x2xbf16>) -> tensor<{lanes}x{il}x{2 * gh}xbf16> loc("{tag}")')

        ds = f"ds{sfx}"
        body.append(f'    %{ds}_3 = "tpu.Reshape"(%{ds}_raw) {{shape = [1, {gi}, {hidden}]}} : (tensor<{gi}x{hidden}xbf16>) -> tensor<1x{gi}x{hidden}xbf16> loc("{ds}_3")')
        body.append(f'    %{ds}_p = "tpu.Permute"(%{ds}_3, %none) {{order = [0, 2, 1]}} : (tensor<1x{gi}x{hidden}xbf16>, none) -> tensor<1x{hidden}x{gi}xbf16> loc("{ds}_p")')
        body.append(f'    %{ds}_r = "tpu.Reshape"(%{ds}_p) {{shape = [{lanes}, {hl}, {gi}, 1]}} : (tensor<1x{hidden}x{gi}xbf16>) -> tensor<{lanes}x{hl}x{gi}x1xbf16> loc("{ds}_r")')
        body.append(f'    %{ds}_c = "tpu.Concat"(%zp_dn, %{ds}_r) {{axis = 3 : si32, do_relu = false, only_merge = false, relu_limit = -1.000000e+00 : f64}} : (tensor<{lanes}x{hl}x{gi}x1xbf16>, tensor<{lanes}x{hl}x{gi}x1xbf16>) -> tensor<{lanes}x{hl}x{gi}x2xbf16> loc("{ds}_c")')
        body.append(f'    %{ds} = "tpu.Reshape"(%{ds}_c) {{shape = [{lanes}, {hl}, {2 * gi}]}} : (tensor<{lanes}x{hl}x{gi}x2xbf16>) -> tensor<{lanes}x{hl}x{2 * gi}xbf16> loc("{ds}")')

        body.append(f'    %g{sfx} = "tpu.A16MatMul"(%x{sfx}, %gw{sfx}, %gs{sfx}, %none, %none) {{dq_type = "NONE", multicore = true, q_group_size = 128 : i64, sign = true, w_transpose = true, weight_bits = 4 : i64}} : (tensor<1x{M}x{hidden}xbf16>, tensor<{inter}x{hidden // 2}xui8>, tensor<{lanes}x{il}x{2 * gh}xbf16>, none, none) -> tensor<1x{M}x{inter}xbf16> loc("gate{sfx}")')
        body.append(f'    %u{sfx} = "tpu.A16MatMul"(%x{sfx}, %uw{sfx}, %us{sfx}, %none, %none) {{dq_type = "NONE", multicore = true, q_group_size = 128 : i64, sign = true, w_transpose = true, weight_bits = 4 : i64}} : (tensor<1x{M}x{hidden}xbf16>, tensor<{inter}x{hidden // 2}xui8>, tensor<{lanes}x{il}x{2 * gh}xbf16>, none, none) -> tensor<1x{M}x{inter}xbf16> loc("up{sfx}")')
        body.append(f'    %s{sfx} = "tpu.Active"(%g{sfx}) {{mode = #tpu<active_mode SILU>}} : (tensor<1x{M}x{inter}xbf16>) -> tensor<1x{M}x{inter}xbf16> loc("silu{sfx}")')
        body.append(f'    %h{sfx} = "tpu.Mul"(%s{sfx}, %u{sfx}) {{do_relu = false, is_scalar = false, multiplier = 1 : si32, quant_mode = #tpu<rq_mode MultiplierShift>, relu_limit = -1.000000e+00 : f64, rshift = 0 : si32}} : (tensor<1x{M}x{inter}xbf16>, tensor<1x{M}x{inter}xbf16>) -> tensor<1x{M}x{inter}xbf16> loc("mul{sfx}")')
        body.append(f'    %y{sfx} = "tpu.A16MatMul"(%h{sfx}, %dw{sfx}, %ds{sfx}, %none, %none) {{dq_type = "NONE", multicore = true, q_group_size = 128 : i64, sign = true, w_transpose = true, weight_bits = 4 : i64}} : (tensor<1x{M}x{inter}xbf16>, tensor<{hidden}x{inter // 2}xui8>, tensor<{lanes}x{hl}x{2 * gi}xbf16>, none, none) -> tensor<1x{M}x{hidden}xbf16> loc("down{sfx}")')

    rets = ", ".join(f"%y{'' if count == 1 else k}" for k in range(count))
    ret_sig = ret_types[0] if count == 1 else f"({', '.join(ret_types)})"
    in_attr = ", ".join(f'"{n}"' for n in in_names)
    out_attr = ", ".join(f'"{n}"' for n in out_names)
    body_str = "\n".join(body)
    return (
        f'#loc = loc(unknown)\n'
        f'module @{net_name} attributes {{module.FLOPs = 0 : i64, module.addr_mode = "io_tag", '
        f'module.asymmetric = false, module.chip = "{target}", module.cores = 4 : i64, '
        f'module.devices = 1 : i64, module.high_precision = false, '
        f'module.inputs = [{in_attr}], module.mode = "W4BF16", '
        f'module.outputs = [{out_attr}], module.platform = "LLM", '
        f'module.q_group_size = 128 : i64, module.q_symmetric = true, '
        f'module.state = "TPU_REORDERED", module.weight_file = "zp.npz"}} {{\n'
        f'  func.func @main({", ".join(sig_args)}) -> {ret_sig} {{\n'
        f'{body_str}\n'
        f'    return {rets} : {", ".join(ret_types)}\n'
        f'  }}\n'
        f'}}\n'
    )


def _render_pf_expert_mlp_packed_mlir(M: int, hidden: int, inter: int, lanes: int, target: str,
                                      net_name: str, count: int = 1) -> str:
    """Render 4-core static IO_TAG pre-interleaved packed `tpu.A16MatMul` expert MLP MLIR (1x, 2x, or 4x).

    Uses 18 IOs for count=4 (<= 26 CV84X6 IO_TAG limit):
      inputs: x_all [count, M, hidden] bf16, plus for k=0..count-1:
              gw_k [inter, hidden/2] ui8, uw_k [inter, hidden/2] ui8,
              dw_k [hidden, inter/2] ui8, s_gud_k [3, 16384] bf16 (pre-interleaved (zp=8.0, scale))
      output: y_all [count, M, hidden] bf16 (or down [1, M, hidden] bf16 for count=1)
    Zero BModel weights (`weight_file = ""`), zero on-TPU scale permute/concat overhead.
    """
    gh = hidden // 128
    gi = inter // 128
    il = inter // lanes
    hl = hidden // lanes
    assert hidden % 128 == 0 and inter % 128 == 0 and inter % lanes == 0 and hidden % lanes == 0
    s_gu_elems = lanes * il * (2 * gh)
    s_dn_elems = lanes * hl * (2 * gi)
    assert s_gu_elems == s_dn_elems, f"packed s_gud expects s_gu_elems ({s_gu_elems}) == s_dn_elems ({s_dn_elems})"

    in_names = ["x_all"]
    sig_args = [f"%arg0: tensor<{count}x{M}x{hidden}xbf16>"]
    body = [
        '    %none = "top.None"() : () -> none',
        f'    %x_all = "top.Input"(%arg0) : (tensor<{count}x{M}x{hidden}xbf16>) -> tensor<{count}x{M}x{hidden}xbf16> loc("x_all")',
    ]
    y_vals = []
    arg_i = 1
    for k in range(count):
        sfx = "" if count == 1 else str(k)
        names = [f"gw{sfx}", f"uw{sfx}", f"dw{sfx}", f"s_gud{sfx}"]
        types = [
            f"tensor<{inter}x{hidden // 2}xui8>",
            f"tensor<{inter}x{hidden // 2}xui8>",
            f"tensor<{hidden}x{inter // 2}xui8>",
            f"tensor<3x{s_gu_elems}xbf16>",
        ]
        in_names.extend(names)
        for nm, tp in zip(names, types):
            sig_args.append(f"%arg{arg_i}: {tp}")
            body.append(f'    %{nm} = "top.Input"(%arg{arg_i}) : ({tp}) -> {tp} loc("{nm}")')
            arg_i += 1
        if count == 1:
            x_k = "%x_all"
        else:
            body.append(f'    %x{k} = "tpu.Slice"(%x_all, %none, %none, %none, %none) {{axes = [], ends = [{k + 1}, {M}, {hidden}], hasparamConvert_axes = [], offset = [{k}, 0, 0], steps = [1, 1, 1]}} : (tensor<{count}x{M}x{hidden}xbf16>, none, none, none, none) -> tensor<1x{M}x{hidden}xbf16> loc("x{k}_sl")')
            x_k = f"%x{k}"
        body.append(f'    %gs_sl{k} = "tpu.Slice"(%s_gud{sfx}, %none, %none, %none, %none) {{axes = [], ends = [1, {s_gu_elems}], hasparamConvert_axes = [], offset = [0, 0], steps = [1, 1]}} : (tensor<3x{s_gu_elems}xbf16>, none, none, none, none) -> tensor<1x{s_gu_elems}xbf16> loc("gs_sl{k}")')
        body.append(f'    %gs{k} = "tpu.Reshape"(%gs_sl{k}) {{shape = [{lanes}, {il}, {2 * gh}]}} : (tensor<1x{s_gu_elems}xbf16>) -> tensor<{lanes}x{il}x{2 * gh}xbf16> loc("gs{k}")')
        body.append(f'    %us_sl{k} = "tpu.Slice"(%s_gud{sfx}, %none, %none, %none, %none) {{axes = [], ends = [2, {s_gu_elems}], hasparamConvert_axes = [], offset = [1, 0], steps = [1, 1]}} : (tensor<3x{s_gu_elems}xbf16>, none, none, none, none) -> tensor<1x{s_gu_elems}xbf16> loc("us_sl{k}")')
        body.append(f'    %us{k} = "tpu.Reshape"(%us_sl{k}) {{shape = [{lanes}, {il}, {2 * gh}]}} : (tensor<1x{s_gu_elems}xbf16>) -> tensor<{lanes}x{il}x{2 * gh}xbf16> loc("us{k}")')
        body.append(f'    %ds_sl{k} = "tpu.Slice"(%s_gud{sfx}, %none, %none, %none, %none) {{axes = [], ends = [3, {s_gu_elems}], hasparamConvert_axes = [], offset = [2, 0], steps = [1, 1]}} : (tensor<3x{s_gu_elems}xbf16>, none, none, none, none) -> tensor<1x{s_gu_elems}xbf16> loc("ds_sl{k}")')
        body.append(f'    %ds{k} = "tpu.Reshape"(%ds_sl{k}) {{shape = [{lanes}, {hl}, {2 * gi}]}} : (tensor<1x{s_gu_elems}xbf16>) -> tensor<{lanes}x{hl}x{2 * gi}xbf16> loc("ds{k}")')
        body.append(f'    %g{k} = "tpu.A16MatMul"({x_k}, %gw{sfx}, %gs{k}, %none, %none) {{dq_type = "NONE", multicore = true, q_group_size = 128 : i64, sign = true, w_transpose = true, weight_bits = 4 : i64}} : (tensor<1x{M}x{hidden}xbf16>, tensor<{inter}x{hidden // 2}xui8>, tensor<{lanes}x{il}x{2 * gh}xbf16>, none, none) -> tensor<1x{M}x{inter}xbf16> loc("gate{k}")')
        body.append(f'    %u{k} = "tpu.A16MatMul"({x_k}, %uw{sfx}, %us{k}, %none, %none) {{dq_type = "NONE", multicore = true, q_group_size = 128 : i64, sign = true, w_transpose = true, weight_bits = 4 : i64}} : (tensor<1x{M}x{hidden}xbf16>, tensor<{inter}x{hidden // 2}xui8>, tensor<{lanes}x{il}x{2 * gh}xbf16>, none, none) -> tensor<1x{M}x{inter}xbf16> loc("up{k}")')
        body.append(f'    %s{k} = "tpu.Active"(%g{k}) {{mode = #tpu<active_mode SILU>}} : (tensor<1x{M}x{inter}xbf16>) -> tensor<1x{M}x{inter}xbf16> loc("silu{k}")')
        body.append(f'    %h{k} = "tpu.Mul"(%s{k}, %u{k}) {{do_relu = false, is_scalar = false, multiplier = 1 : si32, quant_mode = #tpu<rq_mode MultiplierShift>, relu_limit = -1.000000e+00 : f64, rshift = 0 : si32}} : (tensor<1x{M}x{inter}xbf16>, tensor<1x{M}x{inter}xbf16>) -> tensor<1x{M}x{inter}xbf16> loc("mul{k}")')
        body.append(f'    %y{k} = "tpu.A16MatMul"(%h{k}, %dw{sfx}, %ds{k}, %none, %none) {{dq_type = "NONE", multicore = true, q_group_size = 128 : i64, sign = true, w_transpose = true, weight_bits = 4 : i64}} : (tensor<1x{M}x{inter}xbf16>, tensor<{hidden}x{inter // 2}xui8>, tensor<{lanes}x{hl}x{2 * gi}xbf16>, none, none) -> tensor<1x{M}x{hidden}xbf16> loc("down{k}")')
        y_vals.append(f"%y{k}")

    if count == 1:
        ret_val, ret_ty, out_attr = "%y0", f"tensor<1x{M}x{hidden}xbf16>", '"down"'
    else:
        y_types = ", ".join([f"tensor<1x{M}x{hidden}xbf16>"] * count)
        body.append(f'    %y_all = "tpu.Concat"({", ".join(y_vals)}) {{axis = 0 : si32, do_relu = false, only_merge = false, relu_limit = -1.000000e+00 : f64}} : ({y_types}) -> tensor<{count}x{M}x{hidden}xbf16> loc("y_all")')
        ret_val, ret_ty, out_attr = "%y_all", f"tensor<{count}x{M}x{hidden}xbf16>", '"y_all"'
    in_attr = ", ".join(f'"{n}"' for n in in_names)
    body_str = "\n".join(body)
    return (
        f'#loc = loc(unknown)\n'
        f'module @{net_name} attributes {{module.FLOPs = 0 : i64, module.addr_mode = "io_tag", '
        f'module.asymmetric = false, module.chip = "{target}", module.cores = 4 : i64, '
        f'module.devices = 1 : i64, module.high_precision = false, '
        f'module.inputs = [{in_attr}], module.mode = "W4BF16", '
        f'module.outputs = [{out_attr}], module.platform = "LLM", '
        f'module.q_group_size = 128 : i64, module.q_symmetric = true, '
        f'module.state = "TPU_REORDERED", module.weight_file = ""}} {{\n'
        f'  func.func @main({", ".join(sig_args)}) -> {ret_ty} {{\n'
        f'{body_str}\n'
        f'    return {ret_val} : {ret_ty}\n'
        f'  }}\n'
        f'}}\n'
    )


def build_pf_expert_mlp(ckpt: Path, out_dir: Path, *, count: int = 1, lens=None,
                        packed_scales: bool = False, chip="cv84x6", only_mlir=False):
    """Build weight-free 4-core static IO_TAG `qwen4_pf_expert_mlp` (count=1, 2, or 4)."""
    if count == 4:
        packed_scales = True
    net_name = "qwen4_pf_expert_mlp" if count == 1 else f"qwen4_pf_expert_mlp_{count}x"
    if lens is None:
        if count == 1:
            lens = DEFAULT_EXPERT_MLP_LENS
        elif count == 2:
            lens = DEFAULT_EXPERT_MLP_2X_LENS
        else:
            lens = DEFAULT_EXPERT_MLP_4X_LENS
    final_bm = out_dir / f"{net_name}.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm
    from utils.tpu_info import get_tpu_info
    tc = json.loads((ckpt / "config.json").read_text())["text_config"]
    hidden, inter = tc["hidden_size"], tc["moe_intermediate_size"]
    target = resolve_chip(chip)
    lanes = get_tpu_info(target).npu_num
    edir = out_dir / net_name
    edir.mkdir(parents=True, exist_ok=True)
    bmodels, mlirs = [], []
    zp_gu = np.full((lanes, inter // lanes, hidden // 128, 1), 0x4100, dtype=np.uint16)
    zp_dn = np.full((lanes, hidden // lanes, inter // 128, 1), 0x4100, dtype=np.uint16)
    for M in lens:
        sub = edir / f"m{M}"
        sub.mkdir(exist_ok=True)
        mp = sub / f"{net_name}.mlir"
        if packed_scales:
            mp.write_text(_render_pf_expert_mlp_packed_mlir(M, hidden, inter, lanes, target, net_name, count=count))
        else:
            np.savez(sub / "zp.npz", zp_gu=zp_gu, zp_dn=zp_dn)
            mp.write_text(_render_pf_expert_mlp_mlir(M, hidden, inter, lanes, target, net_name, count=count))
        mlirs.append(mp)
        if not only_mlir:
            tpu_final = sub / f"{net_name}_final.mlir"
            bm = sub / f"{net_name}.bmodel"
            subprocess.run([
                "tpuc-opt", str(mp.resolve()),
                "--mlir-disable-threading", "--dev-parallel", "--subnet-divide=dynamic=False",
                "--op-reorder", "--topo-sort",
                "--layer-group=opt=2 group_by_cores=auto compress_mode=none debugger=0",
                "--affine-opt", "--core-parallel", "--address-assign",
                "-o", str(tpu_final.resolve()),
            ], cwd=sub, check=True)
            subprocess.run([
                "tpuc-opt", str(tpu_final.resolve()),
                f"--codegen=model_file={bm.resolve()} embed_debug_info=False model_version=latest bmodel_only=False gdma_check=False rvti=False",
                "-o", "/dev/null",
            ], cwd=sub, check=True)
            bmodels.append(str(bm))
            for npz in sub.glob("*.npz"):
                npz.unlink(missing_ok=True)
    if only_mlir:
        return mlirs
    subprocess.run(["model_tool", "--combine", *bmodels, "-o", str(final_bm)], check=True)
    return final_bm


def _compile_tpu_io_tag_bmodel(mlir_path: Path, bm_path: Path, cwd: Path, use_lg: bool = False):
    final_mlir = cwd / f"{mlir_path.stem}_final.mlir"
    cmd = [
        "tpuc-opt", str(mlir_path.resolve()),
        "--mlir-disable-threading", "--dev-parallel", "--subnet-divide=dynamic=False",
        "--op-reorder", "--topo-sort",
    ]
    if use_lg:
        cmd.append("--layer-group=opt=2 group_by_cores=auto compress_mode=none debugger=0")
    cmd += ["--affine-opt", "--core-parallel", "--address-assign", "-o", str(final_mlir.resolve())]
    subprocess.run(cmd, cwd=cwd, check=True)
    subprocess.run([
        "tpuc-opt", str(final_mlir.resolve()),
        f"--codegen=model_file={bm_path.resolve()} embed_debug_info=False model_version=latest bmodel_only=False gdma_check=False rvti=False",
        "-o", "/dev/null",
    ], cwd=cwd, check=True)


def build_pf_row_gather(ckpt: Path, out_dir: Path, lens=DEFAULT_PF_ROW_GATHER_LENS,
                        src_rows: int = 2048, chip="cv84x6", only_mlir=False):
    """Build weight-free 4-core static IO_TAG `qwen4_pf_row_gather.bmodel` for MoE token gather.

    Gathers `R` rows (R in lens) from `src [src_rows, hidden] bf16` by `idx [R] si32` directly on TPU.
    """
    final_bm = out_dir / "qwen4_pf_row_gather.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm
    tc = json.loads((ckpt / "config.json").read_text())["text_config"]
    hidden = tc["hidden_size"]
    target = resolve_chip(chip)
    gdir = out_dir / "pf_row_gather"
    gdir.mkdir(parents=True, exist_ok=True)
    bmodels, mlirs = [], []
    for R in lens:
        sub = gdir / f"r{R}"
        sub.mkdir(exist_ok=True)
        mp = sub / "qwen4_pf_row_gather.mlir"
        mp.write_text(
            f'#loc = loc(unknown)\n'
            f'module @qwen4_pf_row_gather attributes {{module.FLOPs = 0 : i64, module.addr_mode = "io_tag", '
            f'module.asymmetric = false, module.chip = "{target}", module.cores = 4 : i64, '
            f'module.devices = 1 : i64, module.high_precision = false, '
            f'module.inputs = ["src", "idx"], module.mode = "BF16", '
            f'module.outputs = ["dst"], module.platform = "LLM", '
            f'module.q_group_size = 0 : i64, module.q_symmetric = false, '
            f'module.state = "TPU_REORDERED", module.weight_file = ""}} {{\n'
            f'  func.func @main(%arg0: tensor<{src_rows}x{hidden}xbf16>, %arg1: tensor<{R}xsi32>) -> tensor<{R}x{hidden}xbf16> {{\n'
            f'    %none = "top.None"() : () -> none\n'
            f'    %src = "top.Input"(%arg0) : (tensor<{src_rows}x{hidden}xbf16>) -> tensor<{src_rows}x{hidden}xbf16> loc("src")\n'
            f'    %idx = "top.Input"(%arg1) : (tensor<{R}xsi32>) -> tensor<{R}xsi32> loc("idx")\n'
            f'    %dst = "tpu.Gather"(%src, %idx, %none) {{axis = 0 : si32, if_neg_index = false}} : '
            f'(tensor<{src_rows}x{hidden}xbf16>, tensor<{R}xsi32>, none) -> tensor<{R}x{hidden}xbf16> loc("dst")\n'
            f'    return %dst : tensor<{R}x{hidden}xbf16>\n'
            f'  }}\n'
            f'}}\n'
        )
        mlirs.append(mp)
        if not only_mlir:
            bm = sub / "qwen4_pf_row_gather.bmodel"
            _compile_tpu_io_tag_bmodel(mp, bm, sub, use_lg=False)
            bmodels.append(str(bm))
    if only_mlir:
        return mlirs
    subprocess.run(["model_tool", "--combine", *bmodels, "-o", str(final_bm)], check=True)
    return final_bm


def build_qsa_kv_gather(ckpt: Path, out_dir: Path,
                        arch_groups=DEFAULT_QSA_KV_GATHER_ARCH_GROUPS,
                        counts=DEFAULT_QSA_KV_GATHER_COUNTS,
                        chip="cv84x6", only_mlir=False):
    """Build weight-free 4-core static IO_TAG `qwen4_qsa_kv_gather.bmodel` for QSA KV block gather.

    Each 4-token KV block is `[4, 2, 256] bf16 = 2048 bf16` (4 KiB).
    Multi-stage over `(G_arch, N)` (`G_arch in (2048..32768)`, `N in (513, 576)`) so lazily-grown
    ION KV archives pass BMRuntime exact buffer-size checks at 8K/16K/32K/64K/128K without allocating
    full 2.50 GiB upfront.
    """
    final_bm = out_dir / "qwen4_qsa_kv_gather.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm
    tc = json.loads((ckpt / "config.json").read_text())["text_config"]
    blk_elems = tc["indexer_compress_ratio"] * tc["num_key_value_heads"] * tc["head_dim"]
    target = resolve_chip(chip)
    gdir = out_dir / "qsa_kv_gather"
    gdir.mkdir(parents=True, exist_ok=True)
    bmodels, mlirs = [], []
    for G in arch_groups:
        for N in counts:
            sub = gdir / f"g{G}_n{N}"
            sub.mkdir(exist_ok=True)
            mp = sub / "qwen4_qsa_kv_gather.mlir"
            mp.write_text(
                f'#loc = loc(unknown)\n'
                f'module @qwen4_qsa_kv_gather attributes {{module.FLOPs = 0 : i64, module.addr_mode = "io_tag", '
                f'module.asymmetric = false, module.chip = "{target}", module.cores = 4 : i64, '
                f'module.devices = 1 : i64, module.high_precision = false, '
                f'module.inputs = ["k_arch", "v_arch", "idx"], module.mode = "BF16", '
                f'module.outputs = ["k_sel", "v_sel"], module.platform = "LLM", '
                f'module.q_group_size = 0 : i64, module.q_symmetric = false, '
                f'module.state = "TPU_REORDERED", module.weight_file = ""}} {{\n'
                f'  func.func @main(%arg0: tensor<{G}x{blk_elems}xbf16>, %arg1: tensor<{G}x{blk_elems}xbf16>, '
                f'%arg2: tensor<{N}xsi32>) -> (tensor<{N}x{blk_elems}xbf16>, tensor<{N}x{blk_elems}xbf16>) {{\n'
                f'    %none = "top.None"() : () -> none\n'
                f'    %ka = "top.Input"(%arg0) : (tensor<{G}x{blk_elems}xbf16>) -> tensor<{G}x{blk_elems}xbf16> loc("k_arch")\n'
                f'    %va = "top.Input"(%arg1) : (tensor<{G}x{blk_elems}xbf16>) -> tensor<{G}x{blk_elems}xbf16> loc("v_arch")\n'
                f'    %idx = "top.Input"(%arg2) : (tensor<{N}xsi32>) -> tensor<{N}xsi32> loc("idx")\n'
                f'    %ks = "tpu.Gather"(%ka, %idx, %none) {{axis = 0 : si32, if_neg_index = false}} : '
                f'(tensor<{G}x{blk_elems}xbf16>, tensor<{N}xsi32>, none) -> tensor<{N}x{blk_elems}xbf16> loc("k_sel")\n'
                f'    %vs = "tpu.Gather"(%va, %idx, %none) {{axis = 0 : si32, if_neg_index = false}} : '
                f'(tensor<{G}x{blk_elems}xbf16>, tensor<{N}xsi32>, none) -> tensor<{N}x{blk_elems}xbf16> loc("v_sel")\n'
                f'    return %ks, %vs : tensor<{N}x{blk_elems}xbf16>, tensor<{N}x{blk_elems}xbf16>\n'
                f'  }}\n'
                f'}}\n'
            )
            mlirs.append(mp)
            if not only_mlir:
                bm = sub / "qwen4_qsa_kv_gather.bmodel"
                _compile_tpu_io_tag_bmodel(mp, bm, sub, use_lg=False)
                bmodels.append(str(bm))
    if only_mlir:
        return mlirs
    subprocess.run(["model_tool", "--combine", *bmodels, "-o", str(final_bm)], check=True)
    return final_bm


def build_pf_hc_add(ckpt: Path, out_dir: Path, lens=DEFAULT_PREFILL_LENS, chip="cv84x6", only_mlir=False):
    """Build 1 shared weight-free 4-core static HC residual add net (`qwen4_pf_hc_add.bmodel`).

    Computes `res_out = res_in + minj * moe_out` entirely on TPU (~0.2ms for L=2048),
    avoiding any 32MB CPU<->TPU round-trip for the 4-lane hidden state.
    """
    final_bm = out_dir / "qwen4_pf_hc_add.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm
    loc, _, top, MLIRImporter, Platform = _mlir_env()
    tc = json.loads((ckpt / "config.json").read_text())["text_config"]
    hidden, hc = tc["hidden_size"], tc["hc_count"]
    tot = hc * hidden
    target = resolve_chip(chip)
    hdir = out_dir / "pf_hc_add"
    hdir.mkdir(parents=True, exist_ok=True)
    bmodels, mlirs = [], []
    for L in lens:
        sub = hdir / f"n{L}"
        sub.mkdir(exist_ok=True)
        in_sh = [[1, L, tot], [1, L, hidden], [1, L, hc]]
        out_sh = [[1, L, tot]]
        with MLIRImporter(in_sh, out_sh, "qwen4_pf_hc_add", Platform.LLM, ["F32"] * 3, weight_file="") as m:
            res_in = m.create_input_op(loc("res_in"), 0)
            moe_in = m.create_input_op(loc("moe_in"), 1)
            inj_in = m.create_input_op(loc("inj_in"), 2)
            out = emit_hc_add_L(m, "hc_add", res_in, moe_in, inj_in, hidden, hc, L)
            m.create_return_op([out])
            mp = sub / "qwen4_pf_hc_add.mlir"
            mp.write_text(m.print_module())
            mlirs.append(mp)
        if not only_mlir:
            bm = sub / "qwen4_pf_hc_add.bmodel"
            subprocess.run(["model_deploy.py", "--mlir", "qwen4_pf_hc_add.mlir", "--chip", target, "--num_core", "4",
                            "--quantize", "BF16", "--quant_input", "--quant_output",
                            "--model", str(bm.resolve())], cwd=sub, check=True)
            bmodels.append(str(bm))
    if only_mlir:
        return mlirs
    subprocess.run(["model_tool", "--combine", *bmodels, "-o", str(final_bm)], check=True)
    return final_bm


def build_pf_fa(ckpt: Path, out_dir: Path, configs=DEFAULT_FA_CONFIGS, chip="cv84x6", only_mlir=False):
    """Build 1 shared weight-free 4-core FAttentionOp net for multi-chunk causal & QSA sparse prefill."""
    final_bm = out_dir / "qwen4_pf_fa.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm
    loc, _, top, MLIRImporter, Platform = _mlir_env()
    tc = json.loads((ckpt / "config.json").read_text())["text_config"]
    qh, kvh, hd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
    qdim = qh * hd
    target = resolve_chip(chip)
    fdir = out_dir / "pf_fa"
    fdir.mkdir(parents=True, exist_ok=True)
    bmodels, mlirs = [], []
    for mq, mk in configs:
        sub = fdir / f"q{mq}_k{mk}"
        sub.mkdir(exist_ok=True)
        in_sh = [[1, mq, qh, hd], [1, mk, kvh, hd], [1, mk, kvh, hd], [1, 1, mq, mk]]
        out_sh = [[1, mq, qdim]]
        with MLIRImporter(in_sh, out_sh, "qwen4_pf_fa", Platform.LLM, ["F32"] * 4, weight_file="") as m:
            T, ip = m.get_tensor_type, m.insert_point
            q = m.create_input_op(loc("q"), 0)
            k = m.create_input_op(loc("k"), 1)
            v = m.create_input_op(loc("v"), 2)
            mask = m.create_input_op(loc("mask"), 3)
            fa = top.FAttentionOp(T([1, mq, qdim]), q, k, v, mask, m.none_op, scale=hd**-0.5,
                                  batch=1, q_head=qh, kv_head=kvh, dim=hd, mq=mq, mk=mk,
                                  keep_dims=False, mask_size=0, loc=loc("fa"), ip=ip).output
            m.create_return_op([fa])
            mp = sub / "qwen4_pf_fa.mlir"
            mp.write_text(m.print_module())
            mlirs.append(mp)
        if not only_mlir:
            bm = sub / "qwen4_pf_fa.bmodel"
            subprocess.run(["model_deploy.py", "--mlir", "qwen4_pf_fa.mlir", "--chip", target, "--num_core", "4",
                            "--quantize", "BF16", "--quant_input", "--quant_output",
                            "--model", str(bm.resolve())], cwd=sub, check=True)
            bmodels.append(str(bm))
    if only_mlir:
        return mlirs
    subprocess.run(["model_tool", "--combine", *bmodels, "-o", str(final_bm)], check=True)
    return final_bm


def _render_qsa_score_bf16_mlir(mq: int, gpad: int, ih: int, idim: int, target: str,
                                bf16_output: bool = True) -> str:
    """Render weight-free 4-core static IO_TAG MLIR for `qwen4_qsa_score` with 4-batch G_pad split.

    Splits keys `[G_pad, idim]` along the G_pad axis as `[4, G_pad/4, idim]` so each core reads
    only its 1/4 slice of keys (`sum_S2L / keys ~= 1.04x` vs 4.05x broadcast):
    - `mq < 64` (Decode `mq=1` & small prefill tails): `q4 [4, mq*ih, idim] @ k4 [4, G/4, idim]^T`
      keeps output rows contiguous along `G/4` (eliminates strided L2S and single-core ReduceSum,
      ~3.7-3.9x faster at 64K-128K).
    - `mq >= 64` (batched prefill `mq=64, 256`): `k4 [4, G/4, idim] @ q4 [4, mq*ih, idim]^T`
      maximizes TIU utilization (~5.9x faster at `mq=256, G=20480`).
    """
    assert gpad % 4 == 0, f"gpad {gpad} must be divisible by 4 for 4-core split"
    g4 = gpad // 4
    scale = idim ** -0.5
    out_ty = "bf16" if bf16_output else "f32"
    out_name = "gmax" if bf16_output else "gmax_f32"
    lines = [
        "#loc = loc(unknown)",
        f'module @qwen4_qsa_score attributes {{module.FLOPs = 0 : i64, module.addr_mode = "io_tag", '
        f'module.asymmetric = false, module.chip = "{target}", module.cores = 4 : i64, '
        f'module.devices = 1 : i64, module.high_precision = false, '
        f'module.inputs = ["queries", "keys"], module.mode = "BF16", '
        f'module.outputs = ["{out_name}"], module.platform = "LLM", '
        f'module.q_group_size = 0 : i64, module.q_symmetric = false, '
        f'module.state = "TPU_REORDERED", module.weight_file = ""}} {{',
        f'  func.func @main(%arg0: tensor<{mq}x{ih}x{idim}xbf16>, %arg1: tensor<{gpad}x{idim}xbf16>) -> tensor<{gpad}x{out_ty}> {{',
        '    %none = "top.None"() : () -> none',
        f'    %q = "top.Input"(%arg0) : (tensor<{mq}x{ih}x{idim}xbf16>) -> tensor<{mq}x{ih}x{idim}xbf16> loc("queries")',
        f'    %k = "top.Input"(%arg1) : (tensor<{gpad}x{idim}xbf16>) -> tensor<{gpad}x{idim}xbf16> loc("keys")',
        f'    %k4 = "tpu.Reshape"(%k) {{flatten_start_dim = -1 : i64, shape = [4, {g4}, {idim}]}} : '
        f'(tensor<{gpad}x{idim}xbf16>) -> tensor<4x{g4}x{idim}xbf16> loc("k4")',
    ]
    mm_attrs = (
        '{do_relu = true, dq_type = "NONE", fuse_rq = false, hdim_is_batch = false, '
        'input_zp = 0 : i64, is_lora = false, keep_dims = true, left_reuse = 0 : i64, '
        'left_transpose = false, multipliers = [1], output_transpose = false, '
        'q_group_size = 0 : i64, quant_mode = #tpu<rq_mode MultiplierShift>, '
        'relu_limit = -1.000000e+00 : f64, right_transpose = true, right_zp = 0 : i64, '
        'round_mode = #tpu<round_mode HalfAwayFromZero>, rshifts = [0]}'
    )
    if mq == 1:
        lines += [
            f'    %q4 = "tpu.Tile"(%q, %none) {{tile = [4, 1, 1]}} : (tensor<1x{ih}x{idim}xbf16>, none) -> tensor<4x{ih}x{idim}xbf16> loc("q4")',
            f'    %mm = "tpu.MatMul"(%q4, %k4, %none, %none, %none) {mm_attrs} : '
            f'(tensor<4x{ih}x{idim}xbf16>, tensor<4x{g4}x{idim}xbf16>, none, none, none) -> tensor<4x{ih}x{g4}xbf16> loc("qk_relu")',
            f'    %hsum = "tpu.Reduce"(%mm, %none, %none) {{axes = [1], is_scalar = false, keepdims = false, mode = "ReduceSum"}} : '
            f'(tensor<4x{ih}x{g4}xbf16>, none, none) -> tensor<4x{g4}xbf16> loc("hsum")',
            f'    %sc = "tpu.MulConst"(%hsum) {{const_val = {scale!r} : f64, do_relu = false, is_scalar = false, '
            f'multiplier = 1 : si32, relu_limit = -1.000000e+00 : f64, rshift = 0 : si32}} : '
            f'(tensor<4x{g4}xbf16>) -> tensor<4x{g4}xbf16> loc("scaled")',
            f'    %out_bf16 = "tpu.Reshape"(%sc) {{flatten_start_dim = -1 : i64, shape = [{gpad}]}} : '
            f'(tensor<4x{g4}xbf16>) -> tensor<{gpad}xbf16> loc("gmax")',
        ]
    elif mq < 64:
        mq_ih = mq * ih
        lines += [
            f'    %q3 = "tpu.Reshape"(%q) {{flatten_start_dim = -1 : i64, shape = [1, {mq_ih}, {idim}]}} : '
            f'(tensor<{mq}x{ih}x{idim}xbf16>) -> tensor<1x{mq_ih}x{idim}xbf16> loc("q3")',
            f'    %q4 = "tpu.Tile"(%q3, %none) {{tile = [4, 1, 1]}} : (tensor<1x{mq_ih}x{idim}xbf16>, none) -> tensor<4x{mq_ih}x{idim}xbf16> loc("q4")',
            f'    %mm = "tpu.MatMul"(%q4, %k4, %none, %none, %none) {mm_attrs} : '
            f'(tensor<4x{mq_ih}x{idim}xbf16>, tensor<4x{g4}x{idim}xbf16>, none, none, none) -> tensor<4x{mq_ih}x{g4}xbf16> loc("qk_relu")',
            f'    %r4 = "tpu.Reshape"(%mm) {{flatten_start_dim = -1 : i64, shape = [4, {mq}, {ih}, {g4}]}} : '
            f'(tensor<4x{mq_ih}x{g4}xbf16>) -> tensor<4x{mq}x{ih}x{g4}xbf16> loc("r4")',
            f'    %hsum = "tpu.Reduce"(%r4, %none, %none) {{axes = [2], is_scalar = false, keepdims = false, mode = "ReduceSum"}} : '
            f'(tensor<4x{mq}x{ih}x{g4}xbf16>, none, none) -> tensor<4x{mq}x{g4}xbf16> loc("hsum")',
            f'    %sc = "tpu.MulConst"(%hsum) {{const_val = {scale!r} : f64, do_relu = false, is_scalar = false, '
            f'multiplier = 1 : si32, relu_limit = -1.000000e+00 : f64, rshift = 0 : si32}} : '
            f'(tensor<4x{mq}x{g4}xbf16>) -> tensor<4x{mq}x{g4}xbf16> loc("scaled")',
            f'    %gm = "tpu.Reduce"(%sc, %none, %none) {{axes = [1], is_scalar = false, keepdims = false, mode = "ReduceMax"}} : '
            f'(tensor<4x{mq}x{g4}xbf16>, none, none) -> tensor<4x{g4}xbf16> loc("gmax4")',
            f'    %out_bf16 = "tpu.Reshape"(%gm) {{flatten_start_dim = -1 : i64, shape = [{gpad}]}} : '
            f'(tensor<4x{g4}xbf16>) -> tensor<{gpad}xbf16> loc("gmax")',
        ]
    else:
        mq_ih = mq * ih
        lines += [
            f'    %q3 = "tpu.Reshape"(%q) {{flatten_start_dim = -1 : i64, shape = [1, {mq_ih}, {idim}]}} : '
            f'(tensor<{mq}x{ih}x{idim}xbf16>) -> tensor<1x{mq_ih}x{idim}xbf16> loc("q3")',
            f'    %q4 = "tpu.Tile"(%q3, %none) {{tile = [4, 1, 1]}} : (tensor<1x{mq_ih}x{idim}xbf16>, none) -> tensor<4x{mq_ih}x{idim}xbf16> loc("q4")',
            f'    %mm = "tpu.MatMul"(%k4, %q4, %none, %none, %none) {mm_attrs} : '
            f'(tensor<4x{g4}x{idim}xbf16>, tensor<4x{mq_ih}x{idim}xbf16>, none, none, none) -> tensor<4x{g4}x{mq_ih}xbf16> loc("qk_relu")',
            f'    %r4 = "tpu.Reshape"(%mm) {{flatten_start_dim = -1 : i64, shape = [4, {g4}, {mq}, {ih}]}} : '
            f'(tensor<4x{g4}x{mq_ih}xbf16>) -> tensor<4x{g4}x{mq}x{ih}xbf16> loc("r4")',
            f'    %hsum = "tpu.Reduce"(%r4, %none, %none) {{axes = [3], is_scalar = false, keepdims = false, mode = "ReduceSum"}} : '
            f'(tensor<4x{g4}x{mq}x{ih}xbf16>, none, none) -> tensor<4x{g4}x{mq}xbf16> loc("hsum")',
            f'    %sc = "tpu.MulConst"(%hsum) {{const_val = {scale!r} : f64, do_relu = false, is_scalar = false, '
            f'multiplier = 1 : si32, relu_limit = -1.000000e+00 : f64, rshift = 0 : si32}} : '
            f'(tensor<4x{g4}x{mq}xbf16>) -> tensor<4x{g4}x{mq}xbf16> loc("scaled")',
            f'    %gm = "tpu.Reduce"(%sc, %none, %none) {{axes = [2], is_scalar = false, keepdims = false, mode = "ReduceMax"}} : '
            f'(tensor<4x{g4}x{mq}xbf16>, none, none) -> tensor<4x{g4}xbf16> loc("gmax4")',
            f'    %out_bf16 = "tpu.Reshape"(%gm) {{flatten_start_dim = -1 : i64, shape = [{gpad}]}} : '
            f'(tensor<4x{g4}xbf16>) -> tensor<{gpad}xbf16> loc("gmax")',
        ]
    if not bf16_output:
        lines.append(
            f'    %out_f32 = "tpu.Cast"(%out_bf16) {{round_mode = #tpu<round_mode HalfAwayFromZero>, '
            f'with_scale = false}} : (tensor<{gpad}xbf16>) -> tensor<{gpad}xf32> loc("gmax_f32")'
        )
        lines.append(f'    return %out_f32 : tensor<{gpad}xf32>')
    else:
        lines.append(f'    return %out_bf16 : tensor<{gpad}xbf16>')
    lines += ['  }', '}']
    return "\n".join(lines) + "\n"


def build_qsa_score(ckpt: Path, out_dir: Path, configs=DEFAULT_QSA_SCORE_CONFIGS,
                    bf16_input: bool = False, bf16_output: bool = False,
                    chip="cv84x6", only_mlir=False):
    """Build weight-free 4-core static `qwen4_qsa_score.bmodel` for QSA Decode (mq=1) and Prefill block scoring.

    For each `(mq, G_pad)`:
      queries [mq, 4, 128] (bf16 if bf16_input else f32), keys [G_pad, 128] (bf16 if bf16_input else f32)
      -> max_t sum_h relu(queries[t, h] @ keys[g]^T) * (128^-0.5) -> [G_pad] (bf16 if bf16_output else f32)
    """
    final_bm = out_dir / "qwen4_qsa_score.bmodel"
    if not only_mlir and final_bm.is_file():
        return final_bm
    tc = json.loads((ckpt / "config.json").read_text())["text_config"]
    ih, idim = tc["indexer_n_heads"], tc["indexer_head_dim"]
    target = resolve_chip(chip)
    sdir = out_dir / "qsa_score"
    sdir.mkdir(parents=True, exist_ok=True)
    bmodels, mlirs = [], []
    if bf16_input:
        for mq, gpad in configs:
            sub = sdir / f"q{mq}_g{gpad}"
            sub.mkdir(exist_ok=True)
            mp = sub / "qwen4_qsa_score.mlir"
            mp.write_text(_render_qsa_score_bf16_mlir(mq, gpad, ih, idim, target, bf16_output=bf16_output))
            mlirs.append(mp)
            if not only_mlir:
                bm = sub / "qwen4_qsa_score.bmodel"
                _compile_tpu_io_tag_bmodel(mp, bm, sub, use_lg=True)
                bmodels.append(str(bm))
        if only_mlir:
            return mlirs
        subprocess.run(["model_tool", "--combine", *bmodels, "-o", str(final_bm)], check=True)
        return final_bm

    loc, StringAttr, top, MLIRImporter, Platform = _mlir_env()
    for mq, gpad in configs:
        sub = sdir / f"q{mq}_g{gpad}"
        sub.mkdir(exist_ok=True)
        in_sh = [[mq, ih, idim], [gpad, idim]]
        out_sh = [[gpad]]
        with MLIRImporter(in_sh, out_sh, "qwen4_qsa_score", Platform.LLM, ["F32", "F32"], weight_file="") as m:
            T, ip = m.get_tensor_type, m.insert_point
            q = m.create_input_op(loc("queries"), 0)
            k = m.create_input_op(loc("keys"), 1)
            q2 = top.ReshapeOp(T([mq * ih, idim]), q, shape=[mq * ih, idim], loc=loc("q2"), ip=ip).output
            mm = top.MatMulOp(T([mq * ih, gpad]), q2, k, m.none_op, right_transpose=True,
                              do_relu=True, loc=loc("qk_relu"), ip=ip).output
            if mq == 1:
                hsum = top.ReduceOp(T([gpad]), mm, axes=[0], keepdims=False,
                                    mode=StringAttr.get("ReduceSum"), loc=loc("hsum"), ip=ip).output
                out_scores = top.MulConstOp(T([gpad]), hsum, const_val=idim**-0.5, loc=loc("gmax"), ip=ip).output
            else:
                r3 = top.ReshapeOp(T([mq, ih, gpad]), mm, shape=[mq, ih, gpad], loc=loc("r3"), ip=ip).output
                hsum = top.ReduceOp(T([mq, gpad]), r3, axes=[1], keepdims=False,
                                    mode=StringAttr.get("ReduceSum"), loc=loc("hsum"), ip=ip).output
                scaled = top.MulConstOp(T([mq, gpad]), hsum, const_val=idim**-0.5, loc=loc("scaled"), ip=ip).output
                out_scores = top.ReduceOp(T([gpad]), scaled, axes=[0], keepdims=False,
                                          mode=StringAttr.get("ReduceMax"), loc=loc("gmax"), ip=ip).output
            m.create_return_op([out_scores])
            mp = sub / "qwen4_qsa_score.mlir"
            mp.write_text(m.print_module())
            mlirs.append(mp)
        if not only_mlir:
            bm = sub / "qwen4_qsa_score.bmodel"
            cmd = ["model_deploy.py", "--mlir", "qwen4_qsa_score.mlir", "--chip", target, "--num_core", "4",
                   "--quantize", "BF16"]
            if bf16_output:
                cmd.append("--quant_output")
            cmd += ["--model", str(bm.resolve())]
            subprocess.run(cmd, cwd=sub, check=True)
            bmodels.append(str(bm))
    if only_mlir:
        return mlirs
    subprocess.run(["model_tool", "--combine", *bmodels, "-o", str(final_bm)], check=True)
    return final_bm


def build_qsa_group_batched(ckpt: Path, layer: int, out_dir: Path, batch_lens=(4, 256),
                            bf16_io: bool = False, emit_q1: bool = False,
                            chip="cv84x6", only_mlir=False):
    """Build multi-stage 4-core `qsa_group_{layer}.bmodel` (Stage 0: N=4 exact ABI, Stage 1: N=256 batched,
    optional Stage 2: N=1 lightweight Q-only decode stage for grp_row in {0,1,2}) with zero-duplication
    BF16 weight sharing across all stages."""
    net_name = f"qsa_group_{layer}"
    final_bm = out_dir / f"{net_name}.bmodel"
    if not only_mlir and final_bm.is_file():
        return final_bm
    loc, _, top, MLIRImporter, Platform = _mlir_env()
    from llm.Qwen4AuxGraphs import SafetensorsReader
    tc = json.loads((ckpt / "config.json").read_text())["text_config"]
    hidden, ih, idim = tc["hidden_size"], tc["indexer_n_heads"], tc["indexer_head_dim"]
    grp, eps = tc["indexer_compress_ratio"], tc["rms_norm_eps"]
    rotary = int(tc["head_dim"] * tc["rope_parameters"]["partial_rotary_factor"])
    half = rotary // 2
    target = resolve_chip(chip)
    gdir = out_dir / net_name
    gdir.mkdir(parents=True, exist_ok=True)

    r = SafetensorsReader(ckpt)
    prefix = f"model.language_model.layers.{layer}.self_attn.indexer."
    qk_w = r.f32(prefix + "index_qk_proj.weight")  # [(ih+1)*idim, hidden]
    q_w = np.ascontiguousarray(qk_w[:ih * idim, :].T)          # [hidden, ih*idim]
    k_w = np.ascontiguousarray(qk_w[ih * idim:, :].T)          # [hidden, idim]
    q_scale = (1.0 + r.f32(prefix + "q_layernorm.weight")).astype(np.float32)
    k_scale = (1.0 + r.f32(prefix + "k_layernorm.weight")).astype(np.float32)
    np.savez(gdir / "w.npz", q_weight=q_w, k_weight=k_w, q_scale=q_scale, k_scale=k_scale)

    bmodels, mlirs = [], []
    anchor_final, anchor_npz = None, None
    for n_tok in batch_lens:
        assert n_tok % grp == 0, f"batch_len {n_tok} must be divisible by group={grp}"
        g_cnt = n_tok // grp
        sub = gdir / f"n{n_tok}"
        sub.mkdir(exist_ok=True)
        in_sh = [[n_tok, hidden], [n_tok, rotary], [n_tok, rotary]]
        out_sh = [[n_tok, ih, idim], [g_cnt, idim]]
        with MLIRImporter(in_sh, out_sh, net_name, Platform.LLM, ["F32", "F32", "F32"], weight_file="../w.npz") as m:
            T, ip = m.get_tensor_type, m.insert_point
            h = m.create_input_op(loc("hidden"), 0)
            cos = m.create_input_op(loc("cos"), 1)
            sin = m.create_input_op(loc("sin"), 2)
            # Q branch: [n_tok, ih, idim] -> RMSNorm -> partial RoPE(rotary)
            q_sl = top.MatMulOp(T([n_tok, ih * idim]), h,
                                m.create_weight_op("q_weight", [hidden, ih * idim]),
                                m.none_op, loc=loc("q_proj"), ip=ip).output
            q3 = top.ReshapeOp(T([n_tok, ih, idim]), q_sl, shape=[n_tok, ih, idim], loc=loc("q3"), ip=ip).output
            qn = top.RMSNormOp(T([n_tok, ih, idim]), q3, m.create_weight_op("q_scale", [idim]),
                               eps=eps, loc=loc("q_norm"), ip=ip).output
            qr = _sl(m, top, loc, [n_tok, ih, rotary], qn, [0, 0, 0], [n_tok, ih, rotary], "q_rot")
            qp = _sl(m, top, loc, [n_tok, ih, idim - rotary], qn, [0, 0, rotary], [n_tok, ih, idim], "q_pass")
            qa = _sl(m, top, loc, [n_tok, ih, half], qr, [0, 0, 0], [n_tok, ih, half], "q_a")
            qb = _sl(m, top, loc, [n_tok, ih, half], qr, [0, 0, half], [n_tok, ih, rotary], "q_b")
            qnb = top.MulConstOp(T([n_tok, ih, half]), qb, const_val=-1.0, loc=loc("q_nb"), ip=ip).output
            qrh = top.ConcatOp(T([n_tok, ih, rotary]), [qnb, qa], axis=2, loc=loc("q_rh"), ip=ip).output
            c3 = top.ReshapeOp(T([n_tok, 1, rotary]), cos, shape=[n_tok, 1, rotary], loc=loc("c3"), ip=ip).output
            s3 = top.ReshapeOp(T([n_tok, 1, rotary]), sin, shape=[n_tok, 1, rotary], loc=loc("s3"), ip=ip).output
            q_rope = top.AddOp(T([n_tok, ih, rotary]), [
                top.MulOp(T([n_tok, ih, rotary]), [qr, c3], loc=loc("q_mc"), ip=ip).output,
                top.MulOp(T([n_tok, ih, rotary]), [qrh, s3], loc=loc("q_ms"), ip=ip).output,
            ], loc=loc("q_rope"), ip=ip).output
            q_out = top.ConcatOp(T([n_tok, ih, idim]), [q_rope, qp], axis=2, loc=loc("queries_Concat"), ip=ip).output

            # K branch: [g_cnt, grp, idim] -> mean(axis=1) -> RMSNorm -> partial RoPE(rotary) using cos[0::grp]
            k_sl = top.MatMulOp(T([n_tok, idim]), h,
                                m.create_weight_op("k_weight", [hidden, idim]),
                                m.none_op, loc=loc("k_proj"), ip=ip).output
            k3 = top.ReshapeOp(T([g_cnt, grp, idim]), k_sl, shape=[g_cnt, grp, idim], loc=loc("k3"), ip=ip).output
            ksum = top.ReduceOp(T([g_cnt, idim]), k3, axes=[1], keepdims=False,
                                mode=m.StringAttr.get("ReduceSum") if hasattr(m, "StringAttr") else _mlir_env()[1].get("ReduceSum"),
                                loc=loc("k_sum"), ip=ip).output
            kmean = top.MulConstOp(T([g_cnt, idim]), ksum, const_val=1.0 / grp, loc=loc("k_mean"), ip=ip).output
            kn = top.RMSNormOp(T([g_cnt, idim]), kmean, m.create_weight_op("k_scale", [idim]),
                               eps=eps, loc=loc("k_norm"), ip=ip).output
            kr = _sl(m, top, loc, [g_cnt, rotary], kn, [0, 0], [g_cnt, rotary], "k_rot")
            kp = _sl(m, top, loc, [g_cnt, idim - rotary], kn, [0, rotary], [g_cnt, idim], "k_pass")
            ka = _sl(m, top, loc, [g_cnt, half], kr, [0, 0], [g_cnt, half], "k_a")
            kb = _sl(m, top, loc, [g_cnt, half], kr, [0, half], [g_cnt, rotary], "k_b")
            knb = top.MulConstOp(T([g_cnt, half]), kb, const_val=-1.0, loc=loc("k_nb"), ip=ip).output
            krh = top.ConcatOp(T([g_cnt, rotary]), [knb, ka], axis=1, loc=loc("k_rh"), ip=ip).output
            cg = _sl(m, top, loc, [g_cnt, rotary], cos, [0, 0], [n_tok, rotary], "c_g", steps=[grp, 1])
            sg = _sl(m, top, loc, [g_cnt, rotary], sin, [0, 0], [n_tok, rotary], "s_g", steps=[grp, 1])
            k_rope = top.AddOp(T([g_cnt, rotary]), [
                top.MulOp(T([g_cnt, rotary]), [kr, cg], loc=loc("k_mc"), ip=ip).output,
                top.MulOp(T([g_cnt, rotary]), [krh, sg], loc=loc("k_ms"), ip=ip).output,
            ], loc=loc("k_rope"), ip=ip).output
            k_out = top.ConcatOp(T([g_cnt, idim]), [k_rope, kp], axis=1, loc=loc("compressed_key_Concat"), ip=ip).output

            m.create_return_op([q_out, k_out])
            mp = sub / f"{net_name}.mlir"
            mp.write_text(m.print_module())
            mlirs.append(mp)
        if not only_mlir:
            bm = sub / f"{net_name}.bmodel"
            cmd = ["model_deploy.py", "--mlir", f"{net_name}.mlir", "--chip", target, "--num_core", "4",
                   "--quantize", "BF16"]
            if bf16_io:
                cmd += ["--quant_input", "--quant_output"]
            cmd += ["--model", f"{net_name}.bmodel"]
            subprocess.run(cmd, cwd=sub, check=True)
            bmodels.append(str(bm))
            if anchor_final is None:
                anchor_final = sub / f"{net_name}_{target}_bf16_final.mlir"
                anchor_npz = str((sub / f"{net_name}_tpu_addressed_{target}_bf16_weight.npz").resolve())

    if emit_q1:
        sub1 = gdir / "n1_q"
        sub1.mkdir(exist_ok=True)
        in_sh = [[1, hidden], [1, rotary], [1, rotary]]
        out_sh = [[1, ih, idim], [1, idim]]
        with MLIRImporter(in_sh, out_sh, net_name, Platform.LLM, ["F32", "F32", "F32"], weight_file="../w.npz") as m:
            T, ip = m.get_tensor_type, m.insert_point
            h = m.create_input_op(loc("hidden"), 0)
            cos = m.create_input_op(loc("cos"), 1)
            sin = m.create_input_op(loc("sin"), 2)
            # Lightweight Q-only branch for grp_row in {0, 1, 2}: skips 3 extra rows and k_proj/k_norm/k_rope
            q_sl = top.MatMulOp(T([1, ih * idim]), h,
                                m.create_weight_op("q_weight", [hidden, ih * idim]),
                                m.none_op, loc=loc("q_proj"), ip=ip).output
            q3 = top.ReshapeOp(T([1, ih, idim]), q_sl, shape=[1, ih, idim], loc=loc("q3"), ip=ip).output
            qn = top.RMSNormOp(T([1, ih, idim]), q3, m.create_weight_op("q_scale", [idim]),
                               eps=eps, loc=loc("q_norm"), ip=ip).output
            qr = _sl(m, top, loc, [1, ih, rotary], qn, [0, 0, 0], [1, ih, rotary], "q_rot")
            qp = _sl(m, top, loc, [1, ih, idim - rotary], qn, [0, 0, rotary], [1, ih, idim], "q_pass")
            qa = _sl(m, top, loc, [1, ih, half], qr, [0, 0, 0], [1, ih, half], "q_a")
            qb = _sl(m, top, loc, [1, ih, half], qr, [0, 0, half], [1, ih, rotary], "q_b")
            qnb = top.MulConstOp(T([1, ih, half]), qb, const_val=-1.0, loc=loc("q_nb"), ip=ip).output
            qrh = top.ConcatOp(T([1, ih, rotary]), [qnb, qa], axis=2, loc=loc("q_rh"), ip=ip).output
            c3 = top.ReshapeOp(T([1, 1, rotary]), cos, shape=[1, 1, rotary], loc=loc("c3"), ip=ip).output
            s3 = top.ReshapeOp(T([1, 1, rotary]), sin, shape=[1, 1, rotary], loc=loc("s3"), ip=ip).output
            q_rope = top.AddOp(T([1, ih, rotary]), [
                top.MulOp(T([1, ih, rotary]), [qr, c3], loc=loc("q_mc"), ip=ip).output,
                top.MulOp(T([1, ih, rotary]), [qrh, s3], loc=loc("q_ms"), ip=ip).output,
            ], loc=loc("q_rope"), ip=ip).output
            q_out = top.ConcatOp(T([1, ih, idim]), [q_rope, qp], axis=2, loc=loc("queries_Concat"), ip=ip).output
            # Zero-cost placeholder 2nd output preserves exact 2-output ABI with Stage 0/1 (runtime ignores it)
            kd = _sl(m, top, loc, [1, 1, idim], q_out, [0, 0, 0], [1, 1, idim], "k_dummy_sl")
            k_out = top.ReshapeOp(T([1, idim]), kd, shape=[1, idim], loc=loc("compressed_key_Concat"), ip=ip).output
            m.create_return_op([q_out, k_out])
            mp1 = sub1 / f"{net_name}.mlir"
            mp1.write_text(m.print_module())
            mlirs.append(mp1)
        if not only_mlir:
            bm1_raw = sub1 / f"{net_name}_raw.bmodel"
            cmd = ["model_deploy.py", "--mlir", f"{net_name}.mlir", "--chip", target, "--num_core", "4",
                   "--quantize", "BF16"]
            if bf16_io:
                # Match Stage 0/1 exact input ABI: hidden=bf16, cos/sin=f32
                cmd += ["--quant_input", "--quant_input_list", "1", "--quant_output"]
            cmd += ["--model", str(bm1_raw.name)]
            subprocess.run(cmd, cwd=sub1, check=True)
            f1 = sub1 / f"{net_name}_{target}_bf16_final.mlir"
            f1_remap = sub1 / f"{net_name}_remapped_final.mlir"
            remap_final_mlir_to_stage(f1, anchor_final, anchor_npz, f1_remap)
            bm1 = sub1 / f"{net_name}.bmodel"
            subprocess.run([
                "tpuc-opt", str(f1_remap.resolve()),
                f"--codegen=model_file={bm1.resolve()} embed_debug_info=False model_version=latest "
                "bmodel_only=False gdma_check=False rvti=False",
                "-o", "/dev/null",
            ], cwd=sub1, check=True)
            bmodels.append(str(bm1))

    if only_mlir:
        return mlirs
    subprocess.run(["model_tool", "--combine", *bmodels, "-o", str(final_bm)], check=True)
    for p in gdir.rglob("*.npz"):
        p.unlink(missing_ok=True)
    return final_bm


def add_expert_weights_split2(wd: dict, r, prefix: str, p: str, ne: int,
                              hidden: int, inter: int, lanes: int, pack_fn):
    """Pack MoE experts into 2 splits of intermediate=inter//2 (256) each for bit-exact L=1 & L>=64."""
    assert inter % 2 == 0 and (inter // 2) <= 256, f"split2 expects inter//2 <= 256, got {inter}"
    smi = inter // 2
    gu, dn = r.pt(prefix + "mlp.experts.gate_up_proj"), r.pt(prefix + "mlp.experts.down_proj")
    for sp in range(2):
        lo, hi = sp * smi, (sp + 1) * smi
        for proj, od, idim in [("gate", smi, hidden), ("up", smi, hidden), ("down", hidden, smi)]:
            packed = np.empty((ne, od, idim // 2), dtype=np.uint8)
            scales = np.empty((ne, od, idim // 128), dtype=np.float32)
            for e in range(ne):
                if proj == "gate":
                    mat = gu[e, lo:hi, :]
                elif proj == "up":
                    mat = gu[e, inter + lo:inter + hi, :]
                else:
                    mat = dn[e, :, lo:hi]
                packed[e], scales[e] = pack_fn(mat)
            zeros = np.full((ne, od, idim // 256), 0x88, dtype=np.uint8)
            if proj == "down":
                scales = np.ascontiguousarray(scales.transpose(0, 2, 1))
                zeros = np.ascontiguousarray(zeros.transpose(0, 2, 1))
            else:
                reorder = lambda x: np.ascontiguousarray(
                    x.reshape(ne, -1, lanes, x.shape[-1]).transpose(0, 2, 1, 3).reshape(ne, lanes, -1))
                scales, zeros = reorder(scales), reorder(zeros)
            b = f"{p}exp_s{sp}_{proj}"
            wd[b + ".qweight"], wd[b + ".scales"], wd[b + ".qzeros"] = packed, scales, zeros


def verify_stage_expert_coeff_order(stage_final_path: Path, base_layer: int):
    """Assert all 4 layers' unsplit exp_s0 `tpu.Mlp.{1,2,5,6,9,10}` weights appear in strict
    ascending numerical layer order [base+0..base+3] so `bmrt_get_coeff_info` maps cleanly."""
    txt = stage_final_path.read_text()
    locs = dict(re.findall(r'^(#loc\d+)\s*=\s*loc\("([^"]+)"\)', txt, re.M))
    seen = {p: [] for p in ("tpu.Mlp.1", "tpu.Mlp.2", "tpu.Mlp.5", "tpu.Mlp.6", "tpu.Mlp.9", "tpu.Mlp.10")}
    for ln in txt.splitlines():
        if '"top.Weight"()' not in ln:
            continue
        mp = re.search(r'path = "(tpu\.Mlp\.\d+)"', ln)
        if not mp or mp.group(1) not in seen:
            continue
        ml = re.search(r'loc\((#loc\d+)\)', ln)
        lname = locs.get(ml.group(1), "") if ml else ""
        m_lid = re.match(r"L(\d+)\.exp_s0_", lname)
        if not m_lid:
            raise ValueError(f"Unexpected expert weight loc {lname!r} for {mp.group(1)} in {stage_final_path}")
        seen[mp.group(1)].append(int(m_lid.group(1)))
    expected = [base_layer + i for i in range(4)]
    for path, lids in seen.items():
        if lids != expected:
            raise ValueError(f"{stage_final_path.name}: {path} order {lids} != expected {expected}")


def build_stage_batched(stage_idx: int, ckpt: Path, out_dir: Path, windows=(64, 128, 512, 2304),
                        prefill_lens=DEFAULT_PREFILL_LENS, moe_lens=DEFAULT_MOE_LENS,
                        w8hc_stages=(0, 9), chip="cv84x6", only_mlir=False):
    """Build 4-layer unsplit-mi=512 Decode `qwen4_stage_s` + 8 static per-layer `_pre`/`_mid`
    Prefill nets sharing 100% of `qwen4_stage_s` coeff_mem (0 extra weight bytes)."""
    from llm.Qwen4AuxGraphs import SafetensorsReader
    from llm.Qwen4Fused4Core import (
        add_expert_weights, add_hc_weights,
    )
    from utils.tpu_info import get_tpu_info

    loc, _, top, MLIRImporter, Platform = _mlir_env()
    target = resolve_chip(chip)
    cfg = json.loads((ckpt / "config.json").read_text())
    tc = cfg["text_config"]
    hidden, hc, ne, mi = tc["hidden_size"], tc["hc_count"], tc["num_experts"], tc["moe_intermediate_size"]
    lanes = get_tpu_info(target).npu_num
    r = SafetensorsReader(ckpt)
    sdir, net_name = out_dir / f"stage_{stage_idx}", f"qwen4_stage_{stage_idx}"
    sdir.mkdir(parents=True, exist_ok=True)
    final_bm = out_dir / f"{net_name}.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm

    base, w8hc = stage_idx * 4, stage_idx in w8hc_stages
    wd, q_lines = {}, []
    hc_w8 = [("attn_hc.down", "W8BF16"), ("attn_hc.up", "W8BF16"), ("mlp_hc.down", "W8BF16"), ("mlp_hc.up", "W8BF16")]

    def _add_shared_moe(prefix, p):
        wd[f"{p}shared_gate_t.weight"] = np.ascontiguousarray(r.f32(prefix + "mlp.shared_expert_gate.weight"))
        se_g, se_u = r.f32(prefix + "mlp.shared_expert.gate_proj.weight"), r.f32(prefix + "mlp.shared_expert.up_proj.weight")
        wd[f"{p}se_gu.weight"] = np.ascontiguousarray(np.concatenate([se_g, se_u], axis=0).T)
        wd[f"{p}se_down.weight"] = np.ascontiguousarray(r.f32(prefix + "mlp.shared_expert.down_proj.weight").T)
        wd[f"{p}router.weight"] = np.ascontiguousarray(r.f32(prefix + "mlp.gate.weight").T)
        wd[f"{p}topk_idx256"] = np.arange(ne, dtype=np.float32).reshape(1, 1, ne)
        wd[f"{p}topk_neginf"] = np.array([-1e4], dtype=np.float32).reshape(1, 1, 1)
        add_expert_weights(wd, r, prefix, p, ne, hidden, mi, lanes)

    for offset in range(3):
        lid = base + offset
        prefix, p = f"model.language_model.layers.{lid}.", f"L{lid:02d}."
        has_ple = (lid == 1)
        if has_ple:
            wd[f"{p}ple.ones"] = np.ones((hidden,), dtype=np.float32)
            wd[f"{p}ple.key_proj.weight"] = np.ascontiguousarray(r.f32(prefix + "ple.key_proj.weight").T)
            wd[f"{p}ple.value_proj.weight"] = np.ascontiguousarray(r.f32(prefix + "ple.value_proj.weight").T)
            for k in ("norm_key", "norm_query", "norm_conv"):
                wd[f"{p}ple.{k}_scale"] = (1.0 + r.f32(f"{prefix}ple.{k}.weight")).reshape(1, 1, -1)
            pcw = r.f32(prefix + "ple.conv1d.weight").reshape(1, -1, 4)
            for k in range(4):
                wd[f"{p}ple.conv1d_k{k}.weight"] = np.ascontiguousarray(pcw[:, :, k].reshape(1, 1, -1))
        add_hc_weights(wd, r, prefix + "attn_hyper_connection.", f"{p}attn_hc", hc, hidden)
        wd[f"{p}in_proj_qkv.weight"] = np.ascontiguousarray(r.f32(prefix + "linear_attn.in_proj_qkv.weight").T)
        wd[f"{p}in_proj_z.weight"] = np.ascontiguousarray(r.f32(prefix + "linear_attn.in_proj_z.weight").T)
        wd[f"{p}in_proj_a_t.weight"] = np.ascontiguousarray(r.f32(prefix + "linear_attn.in_proj_a.weight"))
        wd[f"{p}in_proj_a.bias"] = r.f32(prefix + "linear_attn.dt_bias").reshape(1, 1, -1)
        wd[f"{p}in_proj_b_t.weight"] = np.ascontiguousarray(r.f32(prefix + "linear_attn.in_proj_b.weight"))
        cw = r.f32(prefix + "linear_attn.conv1d.weight").reshape(1, -1, tc["linear_conv_kernel_dim"])
        for k in range(tc["linear_conv_kernel_dim"]):
            wd[f"{p}conv1d_k{k}.weight"] = np.ascontiguousarray(cw[:, :, k].reshape(1, 1, -1))
        wd[f"{p}A_log.weight"] = (-np.exp(r.f32(prefix + "linear_attn.A_log"))).reshape(1, 1, -1).astype(np.float32)
        wd[f"{p}linear_norm.weight"] = r.f32(prefix + "linear_attn.norm.weight")
        wd[f"{p}out_proj.weight"] = np.ascontiguousarray(r.f32(prefix + "linear_attn.out_proj.weight").T)
        add_hc_weights(wd, r, prefix + "mlp_hyper_connection.", f"{p}mlp_hc", hc, hidden)
        _add_shared_moe(prefix, p)
        ops = [("attn_hc.inject_mm", "BF16"), ("in_proj_a", "BF16"), ("in_proj_b", "BF16"),
               ("mlp_hc.inject_mm", "BF16"), ("shared_gate", "BF16"), ("router", "BF16")]
        ops += (hc_w8 if w8hc else []) + ([("ple.key_proj", "W8BF16"), ("ple.value_proj", "BF16")] if has_ple else [])
        q_lines.extend(f"L{lid:02d}.{op} {tp}\n" for op, tp in ops)

    alid = base + 3
    aprefix, ap = f"model.language_model.layers.{alid}.", f"L{alid:02d}."
    add_hc_weights(wd, r, aprefix + "attn_hyper_connection.", f"{ap}attn_hc", hc, hidden)
    wd[f"{ap}q_proj.weight"] = np.ascontiguousarray(r.f32(aprefix + "self_attn.q_proj.weight").T)
    w_k, w_v = r.f32(aprefix + "self_attn.k_proj.weight"), r.f32(aprefix + "self_attn.v_proj.weight")
    wd[f"{ap}kv_proj.weight"] = np.ascontiguousarray(np.concatenate([w_k, w_v], axis=0).T)
    wd[f"{ap}q_norm.weight"] = (1.0 + r.f32(aprefix + "self_attn.q_norm.weight")).astype(np.float32)
    wd[f"{ap}k_norm.weight"] = (1.0 + r.f32(aprefix + "self_attn.k_norm.weight")).astype(np.float32)
    wd[f"{ap}o_proj.weight"] = np.ascontiguousarray(r.f32(aprefix + "self_attn.o_proj.weight").T)
    add_hc_weights(wd, r, aprefix + "mlp_hyper_connection.", f"{ap}mlp_hc", hc, hidden)
    _add_shared_moe(aprefix, ap)
    aops = [("attn_hc.inject_mm", "BF16"), ("kv_proj", "W8BF16"), ("mlp_hc.inject_mm", "BF16"),
            ("shared_gate", "BF16"), ("router", "BF16")] + (hc_w8 if w8hc else [])
    q_lines.extend(f"L{alid:02d}.{op} {tp}\n" for op, tp in aops)

    w_npz = sdir / "w.npz"
    q_txt = sdir / "q.txt"
    np.savez(w_npz, **wd)
    q_txt.write_text("".join(q_lines))

    has_ple_stage, mlirs = (stage_idx == 0), []
    stage_final_anchor, stage_npz_anchor = None, None
    acc_bm = sdir / "_acc.bmodel"
    acc_bm.unlink(missing_ok=True)

    def fold_bmodel(bm_path: Path):
        if not acc_bm.exists():
            bm_path.replace(acc_bm)
        else:
            tmp_acc = sdir / "_acc_tmp.bmodel"
            subprocess.run(["model_tool", "--combine", str(acc_bm), str(bm_path), "-o", str(tmp_acc)], check=True)
            bm_path.unlink(missing_ok=True)
            tmp_acc.replace(acc_bm)

    # 1. Build 4-layer fused Decode `qwen4_stage_{s}` across KV windows (64, 128, 512, 2304).
    # Pack c0,c1,c2 into a single [3, 4, 8192] tensor so even stage_0 (with PLE) has 18 <= 20 IOs
    # and stays in IO_TAG (addr_mode=2), keeping RecurrentGatedDeltaRule r0..r2 in-place with zero copies!
    for kv_len in windows:
        sub = sdir / f"w{kv_len}"
        sub.mkdir(exist_ok=True)
        in_sh = [[1, 1, 8192], [3, 4, 8192], [1, 32, 128, 128], [1, 32, 128, 128], [1, 32, 128, 128],
                 [1, 1, 1, 64], [1, 1, 1, 64], [1, 1, 1, kv_len + 1],
                 [1, kv_len, 2, 256], [1, kv_len, 2, 256]] + ([[1, 1, 2048], [1, 9, 8192]] if has_ple_stage else [])
        # Place ple_hist_out BEFORE attn_mixed so the final return value is NOT an inplace Slice->Concat->ple_hist
        # chain (which triggers BMAddressAssign's subnet_is_total_inpalced fallback from IO_TAG to BASIC).
        out_sh = ([[1, 1, 8192], [3, 4, 8192], [1, 1, 2, 256], [1, 1, 2, 256]]
                  + ([[1, 9, 8192]] if has_ple_stage else []) + [[1, 1, 2048]])
        with MLIRImporter(in_sh, out_sh, net_name, Platform.LLM, ["F32"] * len(in_sh), weight_file="../w.npz") as m:
            T, ip = m.get_tensor_type, m.insert_point
            x = top.MulConstOp(T([1, 1, 8192]), m.create_input_op(loc("input_states"), 0), const_val=1.0, loc=loc("in0_bf16"), ip=ip).output
            c_all = m.create_input_op(loc("c012"), 1)
            r0, r1, r2 = m.create_input_op(loc("r0"), 2), m.create_input_op(loc("r1"), 3), m.create_input_op(loc("r2"), 4)
            cos, sin, mask = m.create_input_op(loc("cos"), 5), m.create_input_op(loc("sin"), 6), m.create_input_op(loc("mask"), 7)
            hk, hv = m.create_input_op(loc("hk"), 8), m.create_input_op(loc("hv"), 9)
            ple_emb = m.create_input_op(loc("ple_embed"), 10) if has_ple_stage else None
            ple_hist = m.create_input_op(loc("ple_hist"), 11) if has_ple_stage else None
            c0 = _sl(m, top, loc, [1, 4, 8192], c_all, [0, 0, 0], [1, 4, 8192], "c0_sl")
            c1 = _sl(m, top, loc, [1, 4, 8192], c_all, [1, 0, 0], [2, 4, 8192], "c1_sl")
            c2 = _sl(m, top, loc, [1, 4, 8192], c_all, [2, 0, 0], [3, 4, 8192], "c2_sl")
            x, c0_o, _, _ = emit_lin_layer_unified(m, base + 0, x, c0, r0, cfg, lanes, 1)
            x, c1_o, _, ple_ho = emit_lin_layer_unified(m, base + 1, x, c1, r1, cfg, lanes, 1, ple_emb=ple_emb, ple_hist=ple_hist)
            x, c2_o, _, _ = emit_lin_layer_unified(m, base + 2, x, c2, r2, cfg, lanes, 1)
            c_out = top.ConcatOp(T([3, 4, 8192]), [c0_o, c1_o, c2_o], axis=0, loc=loc("c012_out"), ip=ip).output
            x, ko, vo, mx = emit_attn_layer_unified(m, base + 3, x, cos, sin, mask, cfg, lanes, 1, kv_len=kv_len, hk=hk, hv=hv, mask_size=0)
            m.create_return_op([x, c_out, ko, vo] + ([ple_ho] if has_ple_stage else []) + [mx])
            mp = sub / f"{net_name}.mlir"
            mp.write_text(m.print_module())
            mlirs.append(mp)
        if not only_mlir:
            bm = sub / f"{net_name}.bmodel"
            subprocess.run(["model_deploy.py", "--mlir", f"{net_name}.mlir", "--chip", target, "--num_core", "4",
                            "--quantize", "W4BF16", "--q_group_size", "128", "--q_symmetric", "--quantize_table",
                            "../q.txt", "--quant_input", "--quant_output", "--model", f"{net_name}.bmodel"], cwd=sub, check=True)
            fold_bmodel(bm)
            if stage_final_anchor is None:
                stage_final_anchor = sub / f"{net_name}_{target}_w4bf16_final.mlir"
                stage_npz_anchor = str((sub / f"{net_name}_tpu_addressed_{target}_w4bf16_weight.npz").resolve())
                verify_stage_expert_coeff_order(stage_final_anchor, base)
            else:
                for npz in sub.glob("*.npz"):
                    npz.unlink(missing_ok=True)

    # 2. Build 2 per-layer linear Prefill nets (`_pre`, `_mid`) with 100% shared weights.
    # Routed MoE experts are executed via shared weight-free IO_TAG `qwen4_pf_expert_mlp` (_2x)
    # reading `qwen4_stage_s` coeff_mem zero-copy via `bmrt_get_coeff_info`.
    for offset in range(3):
        lid = base + offset
        has_ple = (lid == 1)
        pf_pre = f"qwen4_pf_L{lid}_pre"
        pf_mid = f"qwen4_pf_L{lid}_mid"
        for L in prefill_lens:
            # 2a. Linear pre-GDN (100% TPU_STATIC)
            sub_pre = sdir / f"pf_L{lid}_pre_n{L}"
            sub_pre.mkdir(exist_ok=True)
            in_sh = [[1, L, 8192], [1, 4, 8192]] + ([[1, L, 2048], [1, 9, 8192]] if has_ple else [])
            # Keep ple_hist_out BEFORE x_ple (not last) to preserve IO_TAG
            out_sh = ([[1, L, 16, 128], [1, L, 16, 128], [1, L, 32, 128], [1, L, 32], [1, L, 32],
                       [1, L, 4096], [1, L, 4], [1, 4, 8192]]
                      + ([[1, 9, 8192], [1, L, 8192]] if has_ple else []))
            with MLIRImporter(in_sh, out_sh, pf_pre, Platform.LLM, ["F32"] * len(in_sh), weight_file="../w.npz") as m:
                x = top.MulConstOp(m.get_tensor_type([1, L, 8192]), m.create_input_op(loc("x"), 0), const_val=1.0, loc=loc("in0_bf16"), ip=m.insert_point).output
                c_in = m.create_input_op(loc("c"), 1)
                ple_emb = m.create_input_op(loc("ple_embed"), 2) if has_ple else None
                ple_hist = m.create_input_op(loc("ple_hist"), 3) if has_ple else None
                q_o, k_o, v_o, g_o, b_o, z_o, a_o, co, pho, x_ple = emit_lin_pre_L(
                    m, lid, x, c_in, cfg, L, ple_emb=ple_emb, ple_hist=ple_hist)
                m.create_return_op([q_o, k_o, v_o, g_o, b_o, z_o, a_o, co] + ([pho, x_ple] if has_ple else []))
                mlir_txt = m.print_module()
                mp = sub_pre / f"{pf_pre}.mlir"
                mp.write_text(mlir_txt)
                mlirs.append(mp)
            if not only_mlir:
                bm = _deploy_and_remap(sub_pre, mlir_txt, pf_pre, q_txt, stage_final_anchor, stage_npz_anchor,
                                       sub_pre / f"{pf_pre}.bmodel", target)
                fold_bmodel(bm)

            # 2b. Linear post-GDN pre-MoE (100% TPU_STATIC: norm+gate+o_proj+hc+shared+router)
            sub_mid = sdir / f"pf_L{lid}_mid_n{L}"
            sub_mid.mkdir(exist_ok=True)
            in_sh = [[1, L, 8192], [1, L, 32, 128], [1, L, 4096], [1, L, 4]]
            out_sh = [[1, L, 8192], [1, L, 2048], [1, L, 4], [1, L, 8], [1, L, 8]]
            with MLIRImporter(in_sh, out_sh, pf_mid, Platform.LLM, ["F32"] * 4, weight_file="../w.npz") as m:
                res_in = top.MulConstOp(m.get_tensor_type([1, L, 8192]), m.create_input_op(loc("res_in"), 0), const_val=1.0, loc=loc("in0_bf16"), ip=m.insert_point).output
                core_in = m.create_input_op(loc("core"), 1)
                z_in = m.create_input_op(loc("z"), 2)
                a_in = m.create_input_op(loc("a_inj"), 3)
                rs, mm, minj, tidx, sw = emit_lin_mid_L(m, lid, res_in, core_in, z_in, a_in, cfg, L)
                m.create_return_op([rs, mm, minj, tidx, sw])
                mlir_txt = m.print_module()
                mp = sub_mid / f"{pf_mid}.mlir"
                mp.write_text(mlir_txt)
                mlirs.append(mp)
            if not only_mlir:
                bm = _deploy_and_remap(sub_mid, mlir_txt, pf_mid, q_txt, stage_final_anchor, stage_npz_anchor,
                                       sub_mid / f"{pf_mid}.bmodel", target)
                fold_bmodel(bm)

    # 3. Build Full-Attention Prefill nets: `_pre`, `_mid` (unified for cold/warm causal & Gate 2 QSA)
    pf_pre = f"qwen4_pf_L{alid}_pre"
    pf_mid = f"qwen4_pf_L{alid}_mid"
    for L in prefill_lens:
        # 3a. Split pre-FA (100% TPU_STATIC)
        sub_pre = sdir / f"pf_L{alid}_pre_n{L}"
        sub_pre.mkdir(exist_ok=True)
        in_sh = [[1, L, 8192], [1, L, 1, 64], [1, L, 1, 64]]
        out_sh = [[1, L, 16, 256], [1, L, 2, 256], [1, L, 2, 256], [1, L, 4096], [1, L, 4], [1, L, 2048]]
        with MLIRImporter(in_sh, out_sh, pf_pre, Platform.LLM, ["F32"] * 3, weight_file="../w.npz") as m:
            x = top.MulConstOp(m.get_tensor_type([1, L, 8192]), m.create_input_op(loc("x"), 0), const_val=1.0, loc=loc("in0_bf16"), ip=m.insert_point).output
            cos, sin = m.create_input_op(loc("cos"), 1), m.create_input_op(loc("sin"), 2)
            q_o, k_o, v_o, g_o, a_o, mx_o = emit_attn_pre_L(m, alid, x, cos, sin, cfg, L)
            m.create_return_op([q_o, k_o, v_o, g_o, a_o, mx_o])
            mlir_txt = m.print_module()
            mp = sub_pre / f"{pf_pre}.mlir"
            mp.write_text(mlir_txt)
            mlirs.append(mp)
        if not only_mlir:
            bm = _deploy_and_remap(sub_pre, mlir_txt, pf_pre, q_txt, stage_final_anchor, stage_npz_anchor,
                                   sub_pre / f"{pf_pre}.bmodel", target)
            fold_bmodel(bm)

        # 3b. Split post-FA pre-MoE (100% TPU_STATIC: gate+o_proj+hc+shared+router)
        sub_mid = sdir / f"pf_L{alid}_mid_n{L}"
        sub_mid.mkdir(exist_ok=True)
        in_sh = [[1, L, 8192], [1, L, 4096], [1, L, 4096], [1, L, 4]]
        out_sh = [[1, L, 8192], [1, L, 2048], [1, L, 4], [1, L, 8], [1, L, 8]]
        with MLIRImporter(in_sh, out_sh, pf_mid, Platform.LLM, ["F32"] * 4, weight_file="../w.npz") as m:
            res_in = top.MulConstOp(m.get_tensor_type([1, L, 8192]), m.create_input_op(loc("res_in"), 0), const_val=1.0, loc=loc("in0_bf16"), ip=m.insert_point).output
            fa_in = m.create_input_op(loc("fa"), 1)
            g_in = top.MulConstOp(m.get_tensor_type([1, L, 4096]), m.create_input_op(loc("gate"), 2), const_val=1.0, loc=loc("g_bf16"), ip=m.insert_point).output
            a_in = m.create_input_op(loc("a_inj"), 3)
            rs, mm, minj, tidx, sw = emit_attn_mid_L(m, alid, res_in, fa_in, g_in, a_in, cfg, L)
            m.create_return_op([rs, mm, minj, tidx, sw])
            mlir_txt = m.print_module()
            mp = sub_mid / f"{pf_mid}.mlir"
            mp.write_text(mlir_txt)
            mlirs.append(mp)
        if not only_mlir:
            bm = _deploy_and_remap(sub_mid, mlir_txt, pf_mid, q_txt, stage_final_anchor, stage_npz_anchor,
                                   sub_mid / f"{pf_mid}.bmodel", target)
            fold_bmodel(bm)

    if only_mlir:
        return mlirs
    acc_bm.replace(final_bm)
    for p in sdir.rglob("*.npz"):
        p.unlink(missing_ok=True)
    return final_bm


def verify_shift_stage_expert_coeff_order(stage_final_path: Path, expected_layers: list):
    """Assert unsplit exp_s0 `tpu.Mlp.{1,2,5,6,9,10}` weights appear in exact expected layer order."""
    txt = stage_final_path.read_text()
    locs = dict(re.findall(r'^(#loc\d+)\s*=\s*loc\("([^"]+)"\)', txt, re.M))
    seen = {p: [] for p in ("tpu.Mlp.1", "tpu.Mlp.2", "tpu.Mlp.5", "tpu.Mlp.6", "tpu.Mlp.9", "tpu.Mlp.10")}
    for ln in txt.splitlines():
        if '"top.Weight"()' not in ln:
            continue
        mp = re.search(r'path = "(tpu\.Mlp\.\d+)"', ln)
        if not mp or mp.group(1) not in seen:
            continue
        ml = re.search(r'loc\((#loc\d+)\)', ln)
        lname = locs.get(ml.group(1), "") if ml else ""
        m_lid = re.match(r"L(\d+)\.exp_s0_", lname)
        if not m_lid:
            raise ValueError(f"Unexpected expert weight loc {lname!r} for {mp.group(1)} in {stage_final_path}")
        seen[mp.group(1)].append(int(m_lid.group(1)))
    exp = list(expected_layers)
    for path, lids in seen.items():
        if lids != exp:
            raise ValueError(f"{stage_final_path.name}: {path} order {lids} != expected {exp}")


def _add_shared_moe_weights(wd, r, prefix, p, ne, hidden, mi, lanes):
    from llm.Qwen4Fused4Core import add_expert_weights
    wd[f"{p}shared_gate_t.weight"] = np.ascontiguousarray(r.f32(prefix + "mlp.shared_expert_gate.weight"))
    se_g, se_u = r.f32(prefix + "mlp.shared_expert.gate_proj.weight"), r.f32(prefix + "mlp.shared_expert.up_proj.weight")
    wd[f"{p}se_gu.weight"] = np.ascontiguousarray(np.concatenate([se_g, se_u], axis=0).T)
    wd[f"{p}se_down.weight"] = np.ascontiguousarray(r.f32(prefix + "mlp.shared_expert.down_proj.weight").T)
    wd[f"{p}router.weight"] = np.ascontiguousarray(r.f32(prefix + "mlp.gate.weight").T)
    wd[f"{p}topk_idx256"] = np.arange(ne, dtype=np.float32).reshape(1, 1, ne)
    wd[f"{p}topk_neginf"] = np.array([-1e4], dtype=np.float32).reshape(1, 1, 1)
    add_expert_weights(wd, r, prefix, p, ne, hidden, mi, lanes)


def _add_lin_layer_batched_weights(wd, q_lines, r, lid, cfg, lanes, w8hc):
    from llm.Qwen4Fused4Core import add_hc_weights
    tc = cfg["text_config"]
    hidden, hc, ne, mi = tc["hidden_size"], tc["hc_count"], tc["num_experts"], tc["moe_intermediate_size"]
    prefix, p = f"model.language_model.layers.{lid}.", f"L{lid:02d}."
    has_ple = (lid == 1)
    if has_ple:
        wd[f"{p}ple.ones"] = np.ones((hidden,), dtype=np.float32)
        wd[f"{p}ple.key_proj.weight"] = np.ascontiguousarray(r.f32(prefix + "ple.key_proj.weight").T)
        wd[f"{p}ple.value_proj.weight"] = np.ascontiguousarray(r.f32(prefix + "ple.value_proj.weight").T)
        for k in ("norm_key", "norm_query", "norm_conv"):
            wd[f"{p}ple.{k}_scale"] = (1.0 + r.f32(f"{prefix}ple.{k}.weight")).reshape(1, 1, -1)
        pcw = r.f32(prefix + "ple.conv1d.weight").reshape(1, -1, 4)
        for k in range(4):
            wd[f"{p}ple.conv1d_k{k}.weight"] = np.ascontiguousarray(pcw[:, :, k].reshape(1, 1, -1))
    add_hc_weights(wd, r, prefix + "attn_hyper_connection.", f"{p}attn_hc", hc, hidden)
    wd[f"{p}in_proj_qkv.weight"] = np.ascontiguousarray(r.f32(prefix + "linear_attn.in_proj_qkv.weight").T)
    wd[f"{p}in_proj_z.weight"] = np.ascontiguousarray(r.f32(prefix + "linear_attn.in_proj_z.weight").T)
    wd[f"{p}in_proj_a_t.weight"] = np.ascontiguousarray(r.f32(prefix + "linear_attn.in_proj_a.weight"))
    wd[f"{p}in_proj_a.bias"] = r.f32(prefix + "linear_attn.dt_bias").reshape(1, 1, -1)
    wd[f"{p}in_proj_b_t.weight"] = np.ascontiguousarray(r.f32(prefix + "linear_attn.in_proj_b.weight"))
    cw = r.f32(prefix + "linear_attn.conv1d.weight").reshape(1, -1, tc["linear_conv_kernel_dim"])
    for k in range(tc["linear_conv_kernel_dim"]):
        wd[f"{p}conv1d_k{k}.weight"] = np.ascontiguousarray(cw[:, :, k].reshape(1, 1, -1))
    wd[f"{p}A_log.weight"] = (-np.exp(r.f32(prefix + "linear_attn.A_log"))).reshape(1, 1, -1).astype(np.float32)
    wd[f"{p}linear_norm.weight"] = r.f32(prefix + "linear_attn.norm.weight")
    wd[f"{p}out_proj.weight"] = np.ascontiguousarray(r.f32(prefix + "linear_attn.out_proj.weight").T)
    add_hc_weights(wd, r, prefix + "mlp_hyper_connection.", f"{p}mlp_hc", hc, hidden)
    _add_shared_moe_weights(wd, r, prefix, p, ne, hidden, mi, lanes)
    hc_w8 = [("attn_hc.down", "W8BF16"), ("attn_hc.up", "W8BF16"), ("mlp_hc.down", "W8BF16"), ("mlp_hc.up", "W8BF16")]
    ops = [("attn_hc.inject_mm", "BF16"), ("in_proj_a", "BF16"), ("in_proj_b", "BF16"),
           ("mlp_hc.inject_mm", "BF16"), ("shared_gate", "BF16"), ("router", "BF16")]
    ops += (hc_w8 if w8hc else []) + ([("ple.key_proj", "W8BF16"), ("ple.value_proj", "BF16")] if has_ple else [])
    q_lines.extend(f"L{lid:02d}.{op} {tp}\n" for op, tp in ops)


def _add_attn_pre_weights(wd, q_lines, r, alid, cfg, w8hc):
    from llm.Qwen4Fused4Core import add_hc_weights
    tc = cfg["text_config"]
    hidden, hc = tc["hidden_size"], tc["hc_count"]
    aprefix, ap = f"model.language_model.layers.{alid}.", f"L{alid:02d}."
    add_hc_weights(wd, r, aprefix + "attn_hyper_connection.", f"{ap}attn_hc", hc, hidden)
    wd[f"{ap}q_proj.weight"] = np.ascontiguousarray(r.f32(aprefix + "self_attn.q_proj.weight").T)
    w_k, w_v = r.f32(aprefix + "self_attn.k_proj.weight"), r.f32(aprefix + "self_attn.v_proj.weight")
    wd[f"{ap}kv_proj.weight"] = np.ascontiguousarray(np.concatenate([w_k, w_v], axis=0).T)
    wd[f"{ap}q_norm.weight"] = (1.0 + r.f32(aprefix + "self_attn.q_norm.weight")).astype(np.float32)
    wd[f"{ap}k_norm.weight"] = (1.0 + r.f32(aprefix + "self_attn.k_norm.weight")).astype(np.float32)
    ops = [("attn_hc.inject_mm", "BF16"), ("kv_proj", "W8BF16")]
    if w8hc:
        ops += [("attn_hc.down", "W8BF16"), ("attn_hc.up", "W8BF16")]
    q_lines.extend(f"L{alid:02d}.{op} {tp}\n" for op, tp in ops)


def _add_attn_post_weights(wd, q_lines, r, alid, cfg, lanes, w8hc):
    from llm.Qwen4Fused4Core import add_hc_weights
    tc = cfg["text_config"]
    hidden, hc, ne, mi = tc["hidden_size"], tc["hc_count"], tc["num_experts"], tc["moe_intermediate_size"]
    aprefix, ap = f"model.language_model.layers.{alid}.", f"L{alid:02d}."
    wd[f"{ap}o_proj.weight"] = np.ascontiguousarray(r.f32(aprefix + "self_attn.o_proj.weight").T)
    add_hc_weights(wd, r, aprefix + "mlp_hyper_connection.", f"{ap}mlp_hc", hc, hidden)
    _add_shared_moe_weights(wd, r, aprefix, ap, ne, hidden, mi, lanes)
    ops = [("mlp_hc.inject_mm", "BF16"), ("shared_gate", "BF16"), ("router", "BF16")]
    if w8hc:
        ops += [("mlp_hc.down", "W8BF16"), ("mlp_hc.up", "W8BF16")]
    q_lines.extend(f"L{alid:02d}.{op} {tp}\n" for op, tp in ops)


def _fold_bmodel(acc_bm: Path, bm_path: Path, work_dir: Path):
    if not acc_bm.exists():
        bm_path.replace(acc_bm)
    else:
        tmp_acc = work_dir / "_acc_tmp.bmodel"
        subprocess.run(["model_tool", "--combine", str(acc_bm), str(bm_path), "-o", str(tmp_acc)], check=True)
        bm_path.unlink(missing_ok=True)
        tmp_acc.replace(acc_bm)


def _build_and_fold_lin_prefill(lid: int, sdir: Path, q_txt: Path, stage_final: Path, stage_npz: str,
                                acc_bm: Path, cfg: dict, prefill_lens, target: str, only_mlir: bool, mlirs: list, *,
                                router_topk=emit_iter_topk_L, prefill_conv=None):
    loc, _, top, MLIRImporter, Platform = _mlir_env()
    has_ple = (lid == 1)
    pf_pre, pf_mid = f"qwen4_pf_L{lid}_pre", f"qwen4_pf_L{lid}_mid"
    for L in prefill_lens:
        sub_pre = sdir / f"pf_L{lid}_pre_n{L}"
        sub_pre.mkdir(exist_ok=True)
        in_sh = [[1, L, 8192], [1, 4, 8192]] + ([[1, L, 2048], [1, 9, 8192]] if has_ple else [])
        out_sh = ([[1, L, 16, 128], [1, L, 16, 128], [1, L, 32, 128], [1, L, 32], [1, L, 32],
                   [1, L, 4096], [1, L, 4], [1, 4, 8192]]
                  + ([[1, 9, 8192], [1, L, 8192]] if has_ple else []))
        with MLIRImporter(in_sh, out_sh, pf_pre, Platform.LLM, ["F32"] * len(in_sh), weight_file="../w.npz") as m:
            x = top.MulConstOp(m.get_tensor_type([1, L, 8192]), m.create_input_op(loc("x"), 0), const_val=1.0, loc=loc("in0_bf16"), ip=m.insert_point).output
            c_in = m.create_input_op(loc("c"), 1)
            ple_emb = m.create_input_op(loc("ple_embed"), 2) if has_ple else None
            ple_hist = m.create_input_op(loc("ple_hist"), 3) if has_ple else None
            q_o, k_o, v_o, g_o, b_o, z_o, a_o, co, pho, x_ple = emit_lin_pre_L(
                m, lid, x, c_in, cfg, L, ple_emb=ple_emb, ple_hist=ple_hist, prefill_conv=prefill_conv)
            m.create_return_op([q_o, k_o, v_o, g_o, b_o, z_o, a_o, co] + ([pho, x_ple] if has_ple else []))
            mlir_txt = m.print_module()
            mp = sub_pre / f"{pf_pre}.mlir"
            mp.write_text(mlir_txt)
            mlirs.append(mp)
        if not only_mlir:
            bm = _deploy_and_remap(sub_pre, mlir_txt, pf_pre, q_txt, stage_final, stage_npz,
                                   sub_pre / f"{pf_pre}.bmodel", target)
            _fold_bmodel(acc_bm, bm, sdir)

        sub_mid = sdir / f"pf_L{lid}_mid_n{L}"
        sub_mid.mkdir(exist_ok=True)
        in_sh = [[1, L, 8192], [1, L, 32, 128], [1, L, 4096], [1, L, 4]]
        out_sh = [[1, L, 8192], [1, L, 2048], [1, L, 4], [1, L, 8], [1, L, 8]]
        with MLIRImporter(in_sh, out_sh, pf_mid, Platform.LLM, ["F32"] * 4, weight_file="../w.npz") as m:
            res_in = top.MulConstOp(m.get_tensor_type([1, L, 8192]), m.create_input_op(loc("res_in"), 0), const_val=1.0, loc=loc("in0_bf16"), ip=m.insert_point).output
            core_in = m.create_input_op(loc("core"), 1)
            z_in = m.create_input_op(loc("z"), 2)
            a_in = m.create_input_op(loc("a_inj"), 3)
            rs, mm, minj, tidx, sw = emit_lin_mid_L(m, lid, res_in, core_in, z_in, a_in, cfg, L, router_topk=router_topk)
            m.create_return_op([rs, mm, minj, tidx, sw])
            mlir_txt = m.print_module()
            mp = sub_mid / f"{pf_mid}.mlir"
            mp.write_text(mlir_txt)
            mlirs.append(mp)
        if not only_mlir:
            bm = _deploy_and_remap(sub_mid, mlir_txt, pf_mid, q_txt, stage_final, stage_npz,
                                   sub_mid / f"{pf_mid}.bmodel", target)
            _fold_bmodel(acc_bm, bm, sdir)


def _build_and_fold_attn_pre_prefill(alid: int, sdir: Path, q_txt: Path, stage_final: Path, stage_npz: str,
                                     acc_bm: Path, cfg: dict, prefill_lens, target: str, only_mlir: bool, mlirs: list):
    loc, _, top, MLIRImporter, Platform = _mlir_env()
    pf_pre = f"qwen4_pf_L{alid}_pre"
    for L in prefill_lens:
        sub_pre = sdir / f"pf_L{alid}_pre_n{L}"
        sub_pre.mkdir(exist_ok=True)
        in_sh = [[1, L, 8192], [1, L, 1, 64], [1, L, 1, 64]]
        out_sh = [[1, L, 16, 256], [1, L, 2, 256], [1, L, 2, 256], [1, L, 4096], [1, L, 4], [1, L, 2048]]
        with MLIRImporter(in_sh, out_sh, pf_pre, Platform.LLM, ["F32"] * 3, weight_file="../w.npz") as m:
            x = top.MulConstOp(m.get_tensor_type([1, L, 8192]), m.create_input_op(loc("x"), 0), const_val=1.0, loc=loc("in0_bf16"), ip=m.insert_point).output
            cos, sin = m.create_input_op(loc("cos"), 1), m.create_input_op(loc("sin"), 2)
            q_o, k_o, v_o, g_o, a_o, mx_o = emit_attn_pre_L(m, alid, x, cos, sin, cfg, L)
            m.create_return_op([q_o, k_o, v_o, g_o, a_o, mx_o])
            mlir_txt = m.print_module()
            mp = sub_pre / f"{pf_pre}.mlir"
            mp.write_text(mlir_txt)
            mlirs.append(mp)
        if not only_mlir:
            bm = _deploy_and_remap(sub_pre, mlir_txt, pf_pre, q_txt, stage_final, stage_npz,
                                   sub_pre / f"{pf_pre}.bmodel", target)
            _fold_bmodel(acc_bm, bm, sdir)


def _build_and_fold_attn_mid_prefill(alid: int, sdir: Path, q_txt: Path, stage_final: Path, stage_npz: str,
                                     acc_bm: Path, cfg: dict, prefill_lens, target: str, only_mlir: bool, mlirs: list, *,
                                     router_topk=emit_iter_topk_L):
    loc, _, top, MLIRImporter, Platform = _mlir_env()
    pf_mid = f"qwen4_pf_L{alid}_mid"
    for L in prefill_lens:
        sub_mid = sdir / f"pf_L{alid}_mid_n{L}"
        sub_mid.mkdir(exist_ok=True)
        in_sh = [[1, L, 8192], [1, L, 4096], [1, L, 4096], [1, L, 4]]
        out_sh = [[1, L, 8192], [1, L, 2048], [1, L, 4], [1, L, 8], [1, L, 8]]
        with MLIRImporter(in_sh, out_sh, pf_mid, Platform.LLM, ["F32"] * 4, weight_file="../w.npz") as m:
            res_in = top.MulConstOp(m.get_tensor_type([1, L, 8192]), m.create_input_op(loc("res_in"), 0), const_val=1.0, loc=loc("in0_bf16"), ip=m.insert_point).output
            fa_in = m.create_input_op(loc("fa"), 1)
            g_in = top.MulConstOp(m.get_tensor_type([1, L, 4096]), m.create_input_op(loc("gate"), 2), const_val=1.0, loc=loc("g_bf16"), ip=m.insert_point).output
            a_in = m.create_input_op(loc("a_inj"), 3)
            rs, mm, minj, tidx, sw = emit_attn_mid_L(m, alid, res_in, fa_in, g_in, a_in, cfg, L, router_topk=router_topk)
            m.create_return_op([rs, mm, minj, tidx, sw])
            mlir_txt = m.print_module()
            mp = sub_mid / f"{pf_mid}.mlir"
            mp.write_text(mlir_txt)
            mlirs.append(mp)
        if not only_mlir:
            bm = _deploy_and_remap(sub_mid, mlir_txt, pf_mid, q_txt, stage_final, stage_npz,
                                   sub_mid / f"{pf_mid}.bmodel", target)
            _fold_bmodel(acc_bm, bm, sdir)


def build_shift_head(ckpt: Path, out_dir: Path, prefill_lens=DEFAULT_PREFILL_LENS,
                     w8hc_stages=(0, 9), chip="cv84x6", only_mlir=False, *,
                     router_topk=emit_iter_topk_L, decode_conv=None):
    """Build O6 half-layer shifted Head (`qwen4_shift_head.bmodel`): L0..L2 linear + L3_PreFA.

    Single Decode stage (no KV window, 17 IOs <= 26 IO_TAG), plus 7 zero-copy bundled Prefill nets
    (`qwen4_pf_L{0,1,2}_{pre,mid}` + `qwen4_pf_L3_pre`). Expert coeff order: [0, 1, 2].
    """
    from llm.Qwen4AuxGraphs import SafetensorsReader
    from utils.tpu_info import get_tpu_info
    loc, _, top, MLIRImporter, Platform = _mlir_env()
    target = resolve_chip(chip)
    cfg = json.loads((ckpt / "config.json").read_text())
    tc = cfg["text_config"]
    qh, ahd = tc["num_attention_heads"], tc["head_dim"]
    qdim = qh * ahd
    lanes = get_tpu_info(target).npu_num
    r = SafetensorsReader(ckpt)
    net_name = "qwen4_shift_head"
    sdir = out_dir / "shift_head"
    sdir.mkdir(parents=True, exist_ok=True)
    final_bm = out_dir / f"{net_name}.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm

    wd, q_lines = {}, []
    w8 = 0 in w8hc_stages
    for lid in (0, 1, 2):
        _add_lin_layer_batched_weights(wd, q_lines, r, lid, cfg, lanes, w8hc=w8)
    _add_attn_pre_weights(wd, q_lines, r, 3, cfg, w8hc=w8)
    np.savez(sdir / "w.npz", **wd)
    q_txt = sdir / "q.txt"
    q_txt.write_text("".join(q_lines))

    mlirs = []
    acc_bm = sdir / "_acc.bmodel"
    acc_bm.unlink(missing_ok=True)
    sub = sdir / "dec"
    sub.mkdir(exist_ok=True)
    in_sh = [[1, 1, 8192], [3, 4, 8192], [1, 32, 128, 128], [1, 32, 128, 128], [1, 32, 128, 128],
             [1, 1, 1, 64], [1, 1, 1, 64], [1, 1, 2048], [1, 9, 8192]]
    out_sh = [[1, 1, 8192], [3, 4, 8192], [1, 1, 2 * qdim], [1, 1, 2, 256], [1, 1, 2, 256],
              [1, 1, 4], [1, 9, 8192], [1, 1, 2048]]
    with MLIRImporter(in_sh, out_sh, net_name, Platform.LLM, ["F32"] * len(in_sh), weight_file="../w.npz") as m:
        T, ip = m.get_tensor_type, m.insert_point
        x = top.MulConstOp(T([1, 1, 8192]), m.create_input_op(loc("input_states"), 0), const_val=1.0, loc=loc("in0_bf16"), ip=ip).output
        c_all = m.create_input_op(loc("c012"), 1)
        r0, r1, r2 = m.create_input_op(loc("r0"), 2), m.create_input_op(loc("r1"), 3), m.create_input_op(loc("r2"), 4)
        cos, sin = m.create_input_op(loc("cos"), 5), m.create_input_op(loc("sin"), 6)
        ple_emb, ple_hist = m.create_input_op(loc("ple_embed"), 7), m.create_input_op(loc("ple_hist"), 8)
        c0 = _sl(m, top, loc, [1, 4, 8192], c_all, [0, 0, 0], [1, 4, 8192], "c0_sl")
        c1 = _sl(m, top, loc, [1, 4, 8192], c_all, [1, 0, 0], [2, 4, 8192], "c1_sl")
        c2 = _sl(m, top, loc, [1, 4, 8192], c_all, [2, 0, 0], [3, 4, 8192], "c2_sl")
        x, c0_o, _, _ = emit_lin_layer_unified(m, 0, x, c0, r0, cfg, lanes, 1, router_topk=router_topk, decode_conv=decode_conv)
        x, c1_o, _, ple_ho = emit_lin_layer_unified(m, 1, x, c1, r1, cfg, lanes, 1, ple_emb=ple_emb, ple_hist=ple_hist, router_topk=router_topk, decode_conv=decode_conv)
        x, c2_o, _, _ = emit_lin_layer_unified(m, 2, x, c2, r2, cfg, lanes, 1, router_topk=router_topk, decode_conv=decode_conv)
        c_out = top.ConcatOp(T([3, 4, 8192]), [c0_o, c1_o, c2_o], axis=0, loc=loc("c012_out"), ip=ip).output
        q3, k3, v3, g3, a3, mx3 = emit_attn_pre_L(m, 3, x, cos, sin, cfg, 1)
        q3f = top.ReshapeOp(T([1, 1, qdim]), q3, shape=[1, 1, qdim], loc=loc("q3f"), ip=ip).output
        qg3 = top.ConcatOp(T([1, 1, 2 * qdim]), [q3f, g3], axis=2, loc=loc("qg3"), ip=ip).output
        m.create_return_op([x, c_out, qg3, k3, v3, a3, ple_ho, mx3])
        mp = sub / f"{net_name}.mlir"
        mp.write_text(m.print_module())
        mlirs.append(mp)
    stage_final, stage_npz = None, None
    if not only_mlir:
        bm = sub / f"{net_name}.bmodel"
        subprocess.run(["model_deploy.py", "--mlir", f"{net_name}.mlir", "--chip", target, "--num_core", "4",
                        "--quantize", "W4BF16", "--q_group_size", "128", "--q_symmetric", "--quantize_table",
                        "../q.txt", "--quant_input", "--quant_output", "--model", f"{net_name}.bmodel"], cwd=sub, check=True)
        _fold_bmodel(acc_bm, bm, sdir)
        stage_final = sub / f"{net_name}_{target}_w4bf16_final.mlir"
        stage_npz = str((sub / f"{net_name}_tpu_addressed_{target}_w4bf16_weight.npz").resolve())
        verify_shift_stage_expert_coeff_order(stage_final, [0, 1, 2])

    for lid in (0, 1, 2):
        _build_and_fold_lin_prefill(lid, sdir, q_txt, stage_final, stage_npz, acc_bm, cfg, prefill_lens, target, only_mlir, mlirs)
    _build_and_fold_attn_pre_prefill(3, sdir, q_txt, stage_final, stage_npz, acc_bm, cfg, prefill_lens, target, only_mlir, mlirs)
    if only_mlir:
        return mlirs
    acc_bm.replace(final_bm)
    for p in sdir.rglob("*.npz"):
        p.unlink(missing_ok=True)
    return final_bm


def build_shift_stage(stage_idx: int, ckpt: Path, out_dir: Path, windows=(64, 128, 512, 2304),
                      prefill_lens=DEFAULT_PREFILL_LENS, w8hc_stages=(0, 9), chip="cv84x6", only_mlir=False, *,
                      router_topk=emit_iter_topk_L, decode_conv=None):
    """Build O6+O9 half-layer shifted stage `qwen4_shift_stage_{s}.bmodel` (s=0..8).

    Fuses L(4s+3)_FA_Post (zero-Concat mk=win) + L(4s+4..4s+6) linear + L(4s+7)_PreFA in 19 IOs
    (<= 26 IO_TAG), plus 8 zero-copy bundled Prefill nets (`L(4s+3)_mid`, `L(4s+4..4s+6)_{pre,mid}`,
    `L(4s+7)_pre`). Expert coeff order: [4s+3, 4s+4, 4s+5, 4s+6].
    """
    from llm.Qwen4AuxGraphs import SafetensorsReader
    from utils.tpu_info import get_tpu_info
    loc, _, top, MLIRImporter, Platform = _mlir_env()
    target = resolve_chip(chip)
    cfg = json.loads((ckpt / "config.json").read_text())
    tc = cfg["text_config"]
    qh, kvh, ahd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
    qdim = qh * ahd
    lanes = get_tpu_info(target).npu_num
    r = SafetensorsReader(ckpt)
    net_name = f"qwen4_shift_stage_{stage_idx}"
    sdir = out_dir / f"shift_stage_{stage_idx}"
    sdir.mkdir(parents=True, exist_ok=True)
    final_bm = out_dir / f"{net_name}.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm

    alid = 4 * stage_idx + 3
    next_alid = 4 * (stage_idx + 1) + 3
    lin_lids = [alid + 1, alid + 2, alid + 3]

    wd, q_lines = {}, []
    _add_attn_post_weights(wd, q_lines, r, alid, cfg, lanes, w8hc=((alid // 4) in w8hc_stages))
    for lid in lin_lids:
        _add_lin_layer_batched_weights(wd, q_lines, r, lid, cfg, lanes, w8hc=((lid // 4) in w8hc_stages))
    _add_attn_pre_weights(wd, q_lines, r, next_alid, cfg, w8hc=((next_alid // 4) in w8hc_stages))
    np.savez(sdir / "w.npz", **wd)
    q_txt = sdir / "q.txt"
    q_txt.write_text("".join(q_lines))

    mlirs = []
    stage_final, stage_npz = None, None
    acc_bm = sdir / "_acc.bmodel"
    acc_bm.unlink(missing_ok=True)
    for win in windows:
        sub = sdir / f"w{win}"
        sub.mkdir(exist_ok=True)
        in_sh = [
            [1, 1, 8192], [1, 1, 2 * qdim], [1, 1, 4],
            [1, win, kvh, ahd], [1, win, kvh, ahd], [1, 1, 1, win],
            [3, 4, 8192], [1, 32, 128, 128], [1, 32, 128, 128], [1, 32, 128, 128],
            [1, 1, 1, 64], [1, 1, 1, 64],
        ]
        out_sh = [[1, 1, 8192], [3, 4, 8192], [1, 1, 2 * qdim], [1, 1, kvh, ahd], [1, 1, kvh, ahd], [1, 1, 4], [1, 1, 2048]]
        with MLIRImporter(in_sh, out_sh, net_name, Platform.LLM, ["F32"] * len(in_sh), weight_file="../w.npz") as m:
            T, ip = m.get_tensor_type, m.insert_point
            res_in = top.MulConstOp(T([1, 1, 8192]), m.create_input_op(loc("res_in"), 0), const_val=1.0, loc=loc("in0_bf16"), ip=ip).output
            qg_in = m.create_input_op(loc("qg_in"), 1)
            ainj_in = m.create_input_op(loc("ainj_in"), 2)
            hk, hv, mask = m.create_input_op(loc("hk"), 3), m.create_input_op(loc("hv"), 4), m.create_input_op(loc("mask"), 5)
            c_all = m.create_input_op(loc("c012"), 6)
            r0, r1, r2 = m.create_input_op(loc("r0"), 7), m.create_input_op(loc("r1"), 8), m.create_input_op(loc("r2"), 9)
            cos, sin = m.create_input_op(loc("cos"), 10), m.create_input_op(loc("sin"), 11)

            q_in = top.ReshapeOp(T([1, 1, qh, ahd]), _sl(m, top, loc, [1, 1, qdim], qg_in, [0, 0, 0], [1, 1, qdim], "q_in_sl"), shape=[1, 1, qh, ahd], loc=loc("q_in_r"), ip=ip).output
            gate_in = _sl(m, top, loc, [1, 1, qdim], qg_in, [0, 0, qdim], [1, 1, 2 * qdim], "g_in_sl")
            fa = top.FAttentionOp(T([1, 1, qdim]), q_in, hk, hv, mask, m.none_op, scale=ahd**-0.5,
                                  batch=1, q_head=qh, kv_head=kvh, dim=ahd, mq=1, mk=win,
                                  keep_dims=False, mask_size=0, loc=loc(f"L{alid:02d}.fa"), ip=ip).output
            x = emit_attn_post_L(m, alid, res_in, fa, gate_in, ainj_in, cfg, lanes, 1, router_topk=router_topk)

            c0 = _sl(m, top, loc, [1, 4, 8192], c_all, [0, 0, 0], [1, 4, 8192], "c0_sl")
            c1 = _sl(m, top, loc, [1, 4, 8192], c_all, [1, 0, 0], [2, 4, 8192], "c1_sl")
            c2 = _sl(m, top, loc, [1, 4, 8192], c_all, [2, 0, 0], [3, 4, 8192], "c2_sl")
            x, c0_o, _, _ = emit_lin_layer_unified(m, lin_lids[0], x, c0, r0, cfg, lanes, 1, router_topk=router_topk, decode_conv=decode_conv)
            x, c1_o, _, _ = emit_lin_layer_unified(m, lin_lids[1], x, c1, r1, cfg, lanes, 1, router_topk=router_topk, decode_conv=decode_conv)
            x, c2_o, _, _ = emit_lin_layer_unified(m, lin_lids[2], x, c2, r2, cfg, lanes, 1, router_topk=router_topk, decode_conv=decode_conv)
            c_out = top.ConcatOp(T([3, 4, 8192]), [c0_o, c1_o, c2_o], axis=0, loc=loc("c012_out"), ip=ip).output

            qn, kn, vn, gn, an, mxn = emit_attn_pre_L(m, next_alid, x, cos, sin, cfg, 1)
            qnf = top.ReshapeOp(T([1, 1, qdim]), qn, shape=[1, 1, qdim], loc=loc(f"q{next_alid}f"), ip=ip).output
            qgn = top.ConcatOp(T([1, 1, 2 * qdim]), [qnf, gn], axis=2, loc=loc(f"qg{next_alid}"), ip=ip).output
            m.create_return_op([x, c_out, qgn, kn, vn, an, mxn])
            mp = sub / f"{net_name}.mlir"
            mp.write_text(m.print_module())
            mlirs.append(mp)
        if not only_mlir:
            bm = sub / f"{net_name}.bmodel"
            subprocess.run(["model_deploy.py", "--mlir", f"{net_name}.mlir", "--chip", target, "--num_core", "4",
                            "--quantize", "W4BF16", "--q_group_size", "128", "--q_symmetric", "--quantize_table",
                            "../q.txt", "--quant_input", "--quant_output", "--model", f"{net_name}.bmodel"], cwd=sub, check=True)
            _fold_bmodel(acc_bm, bm, sdir)
            if stage_final is None:
                stage_final = sub / f"{net_name}_{target}_w4bf16_final.mlir"
                stage_npz = str((sub / f"{net_name}_tpu_addressed_{target}_w4bf16_weight.npz").resolve())
                verify_shift_stage_expert_coeff_order(stage_final, [alid, *lin_lids])
            else:
                for npz in sub.glob("*.npz"):
                    npz.unlink(missing_ok=True)

    _build_and_fold_attn_mid_prefill(alid, sdir, q_txt, stage_final, stage_npz, acc_bm, cfg, prefill_lens, target, only_mlir, mlirs)
    for lid in lin_lids:
        _build_and_fold_lin_prefill(lid, sdir, q_txt, stage_final, stage_npz, acc_bm, cfg, prefill_lens, target, only_mlir, mlirs)
    _build_and_fold_attn_pre_prefill(next_alid, sdir, q_txt, stage_final, stage_npz, acc_bm, cfg, prefill_lens, target, only_mlir, mlirs)
    if only_mlir:
        return mlirs
    acc_bm.replace(final_bm)
    for p in sdir.rglob("*.npz"):
        p.unlink(missing_ok=True)
    return final_bm


def build_shift_tail(ckpt: Path, out_dir: Path, windows=(64, 128, 512, 2304),
                     prefill_lens=DEFAULT_PREFILL_LENS, w8hc_stages=(0, 9), chip="cv84x6", only_mlir=False, *,
                     router_topk=emit_iter_topk_L):
    """Build O6+O9 half-layer shifted Tail (`qwen4_shift_tail.bmodel`): L39_FA_Post (zero-Concat mk=win).

    7 IOs (<= 26 IO_TAG), plus 1 zero-copy bundled Prefill net (`qwen4_pf_L39_mid`). Expert coeff order: [39].
    """
    from llm.Qwen4AuxGraphs import SafetensorsReader
    from utils.tpu_info import get_tpu_info
    loc, _, top, MLIRImporter, Platform = _mlir_env()
    target = resolve_chip(chip)
    cfg = json.loads((ckpt / "config.json").read_text())
    tc = cfg["text_config"]
    alid = len(tc["layer_types"]) - 1
    qh, kvh, ahd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
    qdim = qh * ahd
    lanes = get_tpu_info(target).npu_num
    r = SafetensorsReader(ckpt)
    net_name = "qwen4_shift_tail"
    sdir = out_dir / "shift_tail"
    sdir.mkdir(parents=True, exist_ok=True)
    final_bm = out_dir / f"{net_name}.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm

    wd, q_lines = {}, []
    _add_attn_post_weights(wd, q_lines, r, alid, cfg, lanes, w8hc=((alid // 4) in w8hc_stages))
    np.savez(sdir / "w.npz", **wd)
    q_txt = sdir / "q.txt"
    q_txt.write_text("".join(q_lines))

    mlirs = []
    stage_final, stage_npz = None, None
    acc_bm = sdir / "_acc.bmodel"
    acc_bm.unlink(missing_ok=True)
    for win in windows:
        sub = sdir / f"w{win}"
        sub.mkdir(exist_ok=True)
        in_sh = [[1, 1, 8192], [1, 1, 2 * qdim], [1, 1, 4], [1, win, kvh, ahd], [1, win, kvh, ahd], [1, 1, 1, win]]
        out_sh = [[1, 1, 8192]]
        with MLIRImporter(in_sh, out_sh, net_name, Platform.LLM, ["F32"] * len(in_sh), weight_file="../w.npz") as m:
            T, ip = m.get_tensor_type, m.insert_point
            res_in = top.MulConstOp(T([1, 1, 8192]), m.create_input_op(loc("res_in"), 0), const_val=1.0, loc=loc("in0_bf16"), ip=ip).output
            qg_in = m.create_input_op(loc("qg_in"), 1)
            ainj_in = m.create_input_op(loc("ainj_in"), 2)
            hk, hv, mask = m.create_input_op(loc("hk"), 3), m.create_input_op(loc("hv"), 4), m.create_input_op(loc("mask"), 5)
            q_in = top.ReshapeOp(T([1, 1, qh, ahd]), _sl(m, top, loc, [1, 1, qdim], qg_in, [0, 0, 0], [1, 1, qdim], "q_in_sl"), shape=[1, 1, qh, ahd], loc=loc("q_in_r"), ip=ip).output
            gate_in = _sl(m, top, loc, [1, 1, qdim], qg_in, [0, 0, qdim], [1, 1, 2 * qdim], "g_in_sl")
            fa = top.FAttentionOp(T([1, 1, qdim]), q_in, hk, hv, mask, m.none_op, scale=ahd**-0.5,
                                  batch=1, q_head=qh, kv_head=kvh, dim=ahd, mq=1, mk=win,
                                  keep_dims=False, mask_size=0, loc=loc(f"L{alid:02d}.fa"), ip=ip).output
            x = emit_attn_post_L(m, alid, res_in, fa, gate_in, ainj_in, cfg, lanes, 1, router_topk=router_topk)
            m.create_return_op([x])
            mp = sub / f"{net_name}.mlir"
            mp.write_text(m.print_module())
            mlirs.append(mp)
        if not only_mlir:
            bm = sub / f"{net_name}.bmodel"
            subprocess.run(["model_deploy.py", "--mlir", f"{net_name}.mlir", "--chip", target, "--num_core", "4",
                            "--quantize", "W4BF16", "--q_group_size", "128", "--q_symmetric", "--quantize_table",
                            "../q.txt", "--quant_input", "--quant_output", "--model", f"{net_name}.bmodel"], cwd=sub, check=True)
            _fold_bmodel(acc_bm, bm, sdir)
            if stage_final is None:
                stage_final = sub / f"{net_name}_{target}_w4bf16_final.mlir"
                stage_npz = str((sub / f"{net_name}_tpu_addressed_{target}_w4bf16_weight.npz").resolve())
                verify_shift_stage_expert_coeff_order(stage_final, [alid])
            else:
                for npz in sub.glob("*.npz"):
                    npz.unlink(missing_ok=True)

    _build_and_fold_attn_mid_prefill(alid, sdir, q_txt, stage_final, stage_npz, acc_bm, cfg, prefill_lens, target, only_mlir, mlirs)
    if only_mlir:
        return mlirs
    acc_bm.replace(final_bm)
    for p in sdir.rglob("*.npz"):
        p.unlink(missing_ok=True)
    return final_bm


def render_shift_batch(src: str, batch: int) -> str:
    """Lift a TPU_ADDRESSED single-token shift graph without rerunning quantization.

    The original lane owns a disjoint neuron arena. IO tags index lane-major
    buffers, including the in-place recurrent inputs. Weights stay at their
    original offsets. Keep expert kernels, reductions and FA single-row.
    """
    if batch not in range(2, 9) or 'module.addr_mode = "io_tag"' not in src or 'TPU_STATIC' not in src:
        raise ValueError("expected an addressed static shift graph and a batch from 2 through 8")
    net = re.search(r'module @(qwen4_shift_(?:head|stage_\d+|tail)) ', src)[1]
    src = src.replace('@' + net, '@qwen4_cb_' + net[6:] + f'_b{batch}')
    base = int(re.search(r'module.neuron_addr = (\d+)', src)[1])
    stride = int(re.search(r'module.neuron_size = (\d+)', src)[1])
    scratch = base + stride * batch
    projection_bytes = max(65536, batch * 8192 * 2)
    src = re.sub(r'module.neuron_size = \d+', f'module.neuron_size = {stride*batch + 2*projection_bytes}', src)
    prefix, rest = src.split('    func.func @subfunc_0(', 1)
    sig, rest = rest.split('\n', 1)
    body, end = rest.split('      return ', 1)
    ret, suffix = end.split('\n', 1)
    arg_sig, ret_sig = sig.split(') -> ', 1)
    tensor = r'tensor<([0-9x]+)xbf16, (\d+) : i64>'
    inputs = re.findall(tensor, arg_sig)
    outputs = re.findall(tensor, ret_sig)
    sizes = {int(a) >> 40: 2 * math.prod(map(int, shape.split('x'))) for shape, a in inputs + outputs}
    if len(sizes) != len(inputs) + len(outputs) or min(sizes) < 4 or max(sizes) > 29:
        raise ValueError("unexpected IO tag layout")

    def widen(m):
        return f'tensor<{batch*int(m[1])}x'

    def lane_addr(m, i):
        addr = int(m[1])
        tag = addr >> 40
        return str(addr + offsets.get((tag, i), i * (stride if tag == 2 else sizes.get(tag, 0))))

    def lane(s, i):
        s = re.sub(r'\b(\d{13,})(?= : i64>)', lambda m: lane_addr(m, i), s)
        s = re.sub(r'#loc(\d+)', rf'#lane{i}_\1', s)
        return re.sub(r'%(\w+)', lambda m: f'%l{i}_{m[1]}' if m[1] not in shared else m[0], s)

    def view(name, x, a, b, label):
        # Reshape is a zero-command view in the addressed backend.
        return f'      {name} = "tpu.Reshape"({x}) {{flatten_start_dim = -1 : i64}} : ({a}) -> {b} loc("{label}")'

    def ty(shape, addr):
        return f'tensor<{shape}xbf16, {addr} : i64>'

    def packed(s):
        return re.sub(r'tensor<(\d+)x', widen, s)

    head = prefix.split('    func.func @main(', 1)[0]
    inames = json.loads(re.search(r'module.inputs = (\[.*?\])', head)[1])
    names = json.loads(re.search(r'module.outputs = (\[.*?\])', head)[1])
    keep = list(range(len(inputs)))
    if 'hk' in inames:
        # FA reduction order depends on mk, even for masked padding. Run
        # each slot's original window in a separate weight-free graph.
        if inames[3:6] != ['hk', 'hv', 'mask']:
            raise ValueError("unexpected attention inputs")
        keep.remove(4)
        keep.remove(5)
        inames[3] = 'fa_out'
        inputs[3] = ('1x1x4096', inputs[3][1])
        sizes[int(inputs[3][1]) >> 40] = 8192

        def fa_copy(m):
            return (
                f'      %{m[1]} = "tpu.MulConst"(%arg3) {{const_val = 1.0 : f64, do_relu = false, '
                f'is_scalar = false, multiplier = 1 : si32, relu_limit = -1.0 : f64, rshift = 0 : si32}}'
                f' : ({ty(*inputs[3])}) -> {m[2]}'
            )

        body, count = re.subn(
            r'      %(\d+) = "tpu.FAttention".*? -> (tensor<.*? : i64> loc\(.*?\))', fa_copy, body
        )
        if count != 1:
            raise ValueError("expected a single FA")
    # KV and mixed rows are bound directly to per-slot write positions.
    # B>4 would exceed 26 IO tags. Return three packed tensors and
    # scatter their rows to the slot archives before running attention.
    split = {3, 4, len(outputs) - 1} if len(outputs) > 1 and batch <= 4 else set()
    used = {int(inputs[j][1]) >> 40 for j in keep} | {int(a) >> 40 for _, a in outputs}
    free = iter(sorted(set(range(4, 30)) - used))
    offsets = {}
    for j in sorted(split):
        tag = int(outputs[j][1]) >> 40
        for i in range(1, batch):
            offsets[tag, i] = (next(free) - tag) << 40
    input_types = [packed(ty(*inputs[j])) for j in keep]
    output_types, onames = [], []
    for j, name in enumerate(names):
        typ = ty(*outputs[j])
        if j in split:
            for i in range(batch):
                output_types.append(lane(typ, i))
                onames.append(f'row{i}.{name}')
        else:
            output_types.append(packed(typ))
            onames.append(name)
    head = re.sub(
        r'module.inputs = \[.*?\]', 'module.inputs = ' + json.dumps([inames[j] for j in keep]), head
    )
    head = re.sub(r'module.outputs = \[.*?\]', 'module.outputs = ' + json.dumps(onames), head)

    def results(types):
        return types[0] if len(types) == 1 else '(' + ', '.join(types) + ')'

    rt = results(output_types)
    main_types = [t.split(',')[0].replace('bf16', 'f32>') for t in input_types]
    main_args = ', '.join(f'%arg{j}: {t} loc(unknown)' for j, t in zip(keep, main_types))
    sub_args = ', '.join(f'%arg{j}: {t} loc("{inames[j]}")' for j, t in zip(keep, input_types))
    out = [head + f'    func.func @main({main_args}) -> {rt} {{']
    for j, t, a in zip(keep, main_types, input_types):
        out.append(
            f'      %i{j} = "top.Input"(%arg{j}) {{do_preprocess = false}} : ({t}) -> {a} loc("{inames[j]}")'
        )
    args = ', '.join(f'%i{j}' for j in keep)
    cnt = len(output_types)
    result = '%r' if cnt == 1 else f'%r:{cnt}'
    vals = '%r' if cnt == 1 else ', '.join(f'%r#{i}' for i in range(cnt))
    out.append(f'      {result} = call @subfunc_0({args}) : ({", ".join(input_types)}) -> {rt} loc(#loc)')
    out.append(f'      return {vals} : {", ".join(output_types)} loc(#loc)\n    }} loc(#loc)')
    out.append(f'    func.func @subfunc_0({sub_args}) -> {rt} attributes ' + sig.split(' attributes ')[1])
    shared = set()
    for j in keep:
        shape, addr = inputs[j]
        typ = ty(shape, addr)
        for i in range(batch):
            out.append(view(f'%l{i}_arg{j}', f'%arg{j}', packed(typ), lane(typ, i), f'in{j}_{i}'))
    for op in re.split(r'\n(?=      %)', body.rstrip()):
        dst = re.match(r'      %(\w+)', op)[1]
        if '"top.Weight"' in op or '"top.None"' in op:
            shared.add(dst)
            out.append(op)
            continue
        mm = re.match(r'      %\d+ = "tpu.(?:A16MatMul|MatMul)"\((%\w+),', op)
        if not mm:
            out.extend(lane(op, i) for i in range(batch))
            continue
        a, z = re.findall(tensor, op)[0], re.findall(tensor, op)[-1]
        k, n = int(a[0].split('x')[-1]), int(z[0].split('x')[-1])
        if a[0] != f'1x1x{k}' or z[0] != f'1x1x{n}' or max(k, n) > 8192:
            raise ValueError(f"unsupported projection {dst}")
        x, y = ty(f'1x{batch}x{k}', scratch), ty(f'1x{batch}x{n}', scratch + projection_bytes)
        args = ', '.join(lane(mm[1], i) for i in range(batch))
        types = ', '.join(lane(ty(*a), i) for i in range(batch))
        out.append(
            f'      %x{dst} = "tpu.Concat"({args}) {{axis = 1 : si32, do_relu = false, only_merge = false, relu_limit = -1.0 : f64}} : ({types}) -> {x} loc("pack{dst}")'
        )
        out.append(
            op.replace(f'%{dst} =', f'%y{dst} =')
            .replace('(' + mm[1] + ',', f'(%x{dst},')
            .replace(ty(*a), x, 1)
            .replace('-> ' + ty(*z), '-> ' + y)
        )
        for i in range(batch):
            out.append(
                f'      %l{i}_{dst} = "tpu.Slice"(%y{dst}, %0, %0, %0, %0) {{axes = [], ends = [1, {i+1}, {n}], hasparamConvert_axes = [], offset = [0, {i}, 0], steps = [1, 1, 1]}} : ({y}, none, none, none, none) -> {lane(ty(*z),i)} loc("row{dst}_{i}")'
            )
    vals, types = ret.split(' : ', 1)
    returned = []
    for j, (v, (shape, addr)) in enumerate(zip(vals.split(', '), outputs)):
        typ = ty(shape, addr)
        if j in split:
            for i in range(batch):
                arg = f'%out{j}_{i}'
                out.append(view(arg, lane(v, i), lane(typ, i), lane(typ, i), f'row{i}.{names[j]}'))
                returned.append(arg)
            continue
        returned.append(f'%out{j}')
        args = ', '.join(lane(v, i) for i in range(batch))
        ts = ', '.join(lane(typ, i) for i in range(batch))
        out.append(
            f'      %out{j} = "tpu.Concat"({args}) {{axis = 0 : si32, do_relu = false, only_merge = true, relu_limit = -1.0 : f64}} : ({ts}) -> {packed(typ)} loc("{names[j]}")'
        )
    out.append('      return ' + ', '.join(returned) + ' : ' + ', '.join(output_types) + ' loc(#loc)')
    defs = '\n'.join(re.findall(r'^#loc\d+ = .*', src, re.M))
    for i in range(batch):
        suffix += '\n' + re.sub(r'#loc(\d+)', rf'#lane{i}_\1', defs.replace('loc("', f'loc("lane{i}.')) + '\n'
    return '\n'.join(out) + '\n' + suffix


def render_decode_fa(win: int, chip: str) -> str:
    """Single-query FA with exactly the reduction tiling of the B=1 graph."""
    if win not in (64, 128, 512, 2304):
        raise ValueError(f"unsupported decode window {win}")
    name = f"qwen4_cb_fa_{win}"
    shapes = ["1x1x16x256", f"1x{win}x2x256", f"1x{win}x2x256", f"1x1x1x{win}"]
    inputs = [f"tensor<{shape}xbf16>" for shape in shapes]
    args = ", ".join(f"%arg{i}: {t}" for i, t in enumerate(inputs))
    output = "tensor<1x1x4096xbf16>"
    lines = [
        "#loc = loc(unknown)",
        f'module @{name} attributes {{module.FLOPs = 0 : i64, module.addr_mode = "io_tag", '
        f'module.asymmetric = false, module.chip = "{chip}", module.cores = 4 : i64, '
        'module.devices = 1 : i64, module.high_precision = false, module.inputs = ["q","k","v","mask"], '
        'module.mode = "W4BF16", module.outputs = ["y_all"], module.platform = "LLM", '
        'module.q_group_size = 128 : i64, module.q_symmetric = true, module.state = "TPU_REORDERED", '
        'module.weight_file = ""} {',
        f'  func.func @main({args}) -> {output} {{',
        '    %none = "top.None"() : () -> none',
    ]
    for i, arg in enumerate(("q", "k", "v", "mask")):
        lines.append(f'    %{arg} = "top.Input"(%arg{i}) : ({inputs[i]}) -> {inputs[i]} loc("{arg}")')
    lines += [
        '    %y = "tpu.FAttention"(%q, %k, %v, %mask, %none) {batch = 1 : i64, dim = 256 : i64, '
        f'keep_dims = false, kv_head = 2 : i64, mask_size = 0 : si32, mk = {win} : i64, mq = 1 : i64, '
        f'multicore = true, q_head = 16 : i64, scale = 6.250000e-02 : f64}} : ({", ".join(inputs)}, '
        f'none) -> {output} loc("y_all")',
        f'    return %y : {output}',
        '  }',
        '}',
        '',
    ]
    return "\n".join(lines)


def decode_coefficients(model: Path):
    """Read only the BModel FlatBuffer header, never materialize a full volume."""
    import struct
    from flatbuffers.table import Table

    with model.open("rb") as fd:
        _, header_size, size = struct.unpack("<III", fd.read(12))
        fd.seek(header_size)
        buf = fd.read(size)
    root = Table(buf, struct.unpack_from("<I", buf)[0])

    def children(t, field):
        offset = t.Offset(4 + 2 * field)
        if offset:
            for i in range(t.VectorLen(offset)):
                yield Table(buf, t.Indirect(t.Vector(offset) + 4 * i))

    result = {}
    for net in children(root, 4):
        name = net.String(net.Pos + net.Offset(4)).decode()
        if not name.startswith(("qwen4_shift_", "qwen4_cb_", "qwen4_lm_head")):
            continue
        for param in children(net, 3):
            if not param.Offset(12):
                continue
            coeff = Table(buf, param.Indirect(param.Pos + param.Offset(12)))
            addr = struct.unpack_from("<Q", buf, coeff.Pos + coeff.Offset(4))[0]
            pos, length = struct.unpack_from("<QQ", buf, coeff.Pos + coeff.Offset(8))
            key = (addr, header_size + size + pos, length)
            if result.setdefault(name, key) != key:
                raise ValueError(f"multiple coefficient regions for {name}")
    return result


def build_batch_stage(base: Path, region, final_mlir: Path, out: Path):
    """Generate two directly combinable graphs from one retained *final.mlir."""
    src = final_mlir.read_text()
    addr, start, size = region
    ca, cs, npz_name, _, weights, _ = parse_final_mlir_weights(src)
    if (addr, size) != (ca, cs) or not weights:
        raise ValueError(f"mismatched single-token graph {final_mlir}")
    out.mkdir(parents=True, exist_ok=True)
    arrays = {}
    with base.open("rb") as fd:
        for name, (typ, address) in weights.items():
            shape, dt = typ.rsplit("x", 1)
            dims = tuple(map(int, shape.split("x")))
            dtype = np.dtype({"bf16": np.uint16, "ui8": np.uint8}[dt])
            if address < addr or address + math.prod(dims) * dtype.itemsize > addr + size:
                raise ValueError(f"invalid coefficient range for {name}")
            fd.seek(start + address - addr)
            arrays[name] = np.fromfile(fd, dtype=dtype, count=math.prod(dims)).reshape(dims)
    weight = out / "batch_weights.npz"
    np.savez(weight, **arrays)
    del arrays
    paths = []
    try:
        for b in (2, 4):
            text = render_shift_batch(src, b).replace(npz_name, str(weight.resolve()))
            name = re.search(r"module @(\w+)", text)[1]
            sub = out / name
            sub.mkdir(exist_ok=True)
            mlir = sub / "decode.mlir"
            mlir.write_text(text)
            path = sub / f"{name}.bmodel"
            try:
                subprocess.run(
                    [
                        "tpuc-opt",
                        mlir.name,
                        "--mlir-disable-threading",
                        f"--codegen=model_file={path.name} embed_debug_info=False model_version=latest "
                        "bmodel_only=False gdma_check=False rvti=False",
                        "-o",
                        "/dev/null",
                    ],
                    cwd=sub,
                    check=True,
                )
            finally:
                mlir.unlink(missing_ok=True)
                for extra in sub.glob(f"{name}_*_weight.npz"):
                    extra.unlink()
            a, off, length = decode_coefficients(path)[name]
            if (a, length) != (addr, size):
                raise ValueError(f"coefficient layout changed for {name}")
            with base.open("rb") as old, path.open("rb") as new:
                old.seek(start)
                new.seek(off)
                for i in range(0, length, 4 << 20):
                    n = min(4 << 20, length - i)
                    if old.read(n) != new.read(n):
                        raise ValueError(f"coefficient bytes changed for {name}")
                # Reflink identical extents where supported to limit scratch use.
            import fcntl
            import struct

            try:
                with base.open("rb") as old, path.open("r+b") as new:
                    fcntl.ioctl(new, 0x4020940D, struct.pack("qQQQ", old.fileno(), start, length, off))
            except OSError:
                pass
            paths.append(path)
    finally:
        weight.unlink(missing_ok=True)
    return paths
