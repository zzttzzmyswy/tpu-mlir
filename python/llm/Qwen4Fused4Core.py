"""Compile Qwen4-35B-A3B into a self-contained 61-net static fused CV84X6 BModel."""
from llm import cv84x6 as cv
from llm.cv84x6_bmodel import combine_extension
from llm.cv84x6_graph import (
    mlir_env as _mlir_env,
    slice_tensor as _sl,
)
from llm import cv84x6_ops as ops
import argparse
import json
import math
import shutil
import struct
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from llm.Qwen4AuxGraphs import (
    SafetensorsReader, export_decode_rope_prep, export_embed_w8_bin, export_ple_ids, export_ple_quad, export_ple_w4_bin, export_qsa_group, export_qsa_select,
    export_text_positions, export_token_embedding, export_vision_normalize,
    export_vision_positions, resolve_chip,
)
from llm.Qwen4BatchedPrefill import (
    DEFAULT_EXPERT_MLP_2X_LENS, DEFAULT_EXPERT_MLP_4X_LENS, DEFAULT_EXPERT_MLP_LENS,
    DEFAULT_FA_CONFIGS, DEFAULT_GDN_LENS, DEFAULT_PF_ROW_GATHER_LENS, DEFAULT_PREFILL_LENS,
    DEFAULT_QSA_KV_GATHER_ARCH_GROUPS, DEFAULT_QSA_KV_GATHER_COUNTS, DEFAULT_QSA_SCORE_CONFIGS,
    build_pf_expert_mlp, build_pf_fa, build_pf_gdn, build_pf_hc_add, build_pf_row_gather,
    build_qsa_group_batched, build_qsa_kv_gather, build_qsa_score, build_shift_head,
    build_shift_stage, build_shift_tail, build_stage_batched, emit_group_norm_L, shifted_network_count,
)
from llm.Qwen4Vision import export_vision_stage

DEFAULT_WINDOWS = (64, 128, 512, 2304)
DEFAULT_GRID = (16, 16)
CONFIG_FILES = ("config.json", "preprocessor_config.json", "tokenizer_config.json",
                "generation_config.json", "tiktoken.model")
EMBED_BF16_MAGIC = 0x46424D45  # "EMBF" little-endian
EMBED_BF16_HEADER_BYTES = 64


def export_embed_bf16_bin(ckpt: Path, out_path: Path, *, reader: SafetensorsReader = None) -> Path:
    """Export raw HF BF16 token embeddings with EMBF v1 64-byte little-endian header."""
    tc = json.loads((ckpt / "config.json").read_text())["text_config"]
    vocab, hidden = int(tc["vocab_size"]), int(tc["hidden_size"])
    reader = reader or SafetensorsReader(ckpt)
    t = reader.pt("model.language_model.embed_tokens.weight")
    if tuple(t.shape) != (vocab, hidden):
        raise ValueError(f"Unexpected embed_tokens shape {tuple(t.shape)}, expected ({vocab}, {hidden})")
    raw_u16 = t.to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy()
    if raw_u16.dtype != np.uint16 or raw_u16.shape != (vocab, hidden):
        raise ValueError("Failed to materialize contiguous uint16 BF16 view")
    row_stride = hidden * 2
    header = struct.pack("<7I36x", EMBED_BF16_MAGIC, 1, vocab, hidden, 0, row_stride, EMBED_BF16_HEADER_BYTES)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("wb") as f:
        f.write(header)
        f.write(raw_u16.tobytes())
    expected_bytes = EMBED_BF16_HEADER_BYTES + vocab * row_stride
    if tmp_path.stat().st_size != expected_bytes:
        tmp_path.unlink(missing_ok=True)
        raise ValueError(f"Expected {expected_bytes} bytes for {out_path.name}")
    tmp_path.replace(out_path)
    return out_path


def stage_windows(capacity: int, base=DEFAULT_WINDOWS):
    """Derive static stage KV windows capped at base[-1] (2304) for QSA sparse attention."""
    cap = min(int(capacity), base[-1])
    return tuple(w for w in base if w < cap) + (cap,)


def pack_expert_w4(w: torch.Tensor):
    grouped = w.float().reshape(w.shape[0], -1, 128)
    scales = (grouped.abs().amax(-1) / 7.0).half().float()
    codes = (grouped / scales.clamp_min(1e-20).unsqueeze(-1)).round().clamp(-7, 7)
    codes = (codes.reshape_as(w).to(torch.int16) + 8).byte()
    return (codes[:, ::2] | (codes[:, 1::2] << 4)).numpy(), scales.numpy()


def add_expert_weights(wd: dict, r: SafetensorsReader, prefix: str, p: str, ne: int,
                       hidden: int, inter: int, lanes: int):
    gu, dn = r.pt(prefix + "mlp.experts.gate_up_proj"), r.pt(prefix + "mlp.experts.down_proj")
    ops.pack_stacked(wd, p, ne, hidden, inter, lanes, gu, dn, pack_expert_w4)


def add_hc_weights(wd: dict, r: SafetensorsReader, prefix: str, tag: str, hc: int, hidden: int):
    wd[f"{tag}.ones"] = np.ones((hidden,), dtype=np.float32)
    wd[f"{tag}.hc_norm_scale"] = (1.0 + r.f32(prefix + "hc_norm.weight")).reshape(1, 1, -1)
    wd[f"{tag}.down.weight"] = np.ascontiguousarray((r.f32(prefix + "input_mix_weight_down.weight") / hc).T)
    wd[f"{tag}.up.weight"] = np.ascontiguousarray(r.f32(prefix + "input_mix_weight_up.weight").T)
    wd[f"{tag}.inject_t.weight"] = np.ascontiguousarray(r.f32(prefix + "block_inject_weight.weight") / hc)


def add_ple_weights(wd: dict, r: SafetensorsReader, prefix: str, p: str, hidden: int):
    wd[f"{p}ple.ones"] = np.ones((hidden,), dtype=np.float32)
    wd[f"{p}ple.key_proj.weight"] = np.ascontiguousarray(r.f32(prefix + "ple.key_proj.weight").T)
    wd[f"{p}ple.value_proj.weight"] = np.ascontiguousarray(r.f32(prefix + "ple.value_proj.weight").T)
    for k in ("norm_key", "norm_query", "norm_conv"):
        wd[f"{p}ple.{k}_scale"] = (1.0 + r.f32(f"{prefix}ple.{k}.weight")).reshape(1, 1, -1)
    conv_w = r.f32(prefix + "ple.conv1d.weight").reshape(1, -1, 4)
    wd[f"{p}ple.conv1d_t.weight"] = np.ascontiguousarray(conv_w.transpose(0, 2, 1))


def add_fused_moe_weights(wd: dict, r: SafetensorsReader, prefix: str, p: str, ne: int, hidden: int, inter: int, lanes: int):
    wd[f"{p}shared_gate_t.weight"] = np.ascontiguousarray(r.f32(prefix + "mlp.shared_expert_gate.weight"))
    se_g, se_u = r.f32(prefix + "mlp.shared_expert.gate_proj.weight"), r.f32(prefix + "mlp.shared_expert.up_proj.weight")
    wd[f"{p}se_gu.weight"] = np.ascontiguousarray(np.concatenate([se_g, se_u], axis=0).T)
    wd[f"{p}se_down.weight"] = np.ascontiguousarray(r.f32(prefix + "mlp.shared_expert.down_proj.weight").T)
    wd[f"{p}router.weight"] = np.ascontiguousarray(r.f32(prefix + "mlp.gate.weight").T)
    add_expert_weights(wd, r, prefix, p, ne, hidden, inter, lanes)


def add_lin_layer_weights(wd: dict, r: SafetensorsReader, lid: int, cfg: dict, lanes: int, has_ple: bool):
    tc = cfg["text_config"]
    hidden, hc, ne, mi = tc["hidden_size"], tc["hc_count"], tc["num_experts"], tc["moe_intermediate_size"]
    prefix, p = f"model.language_model.layers.{lid}.", f"L{lid}."
    if has_ple:
        add_ple_weights(wd, r, prefix, p, hidden)
    add_hc_weights(wd, r, prefix + "attn_hyper_connection.", f"{p}attn_hc", hc, hidden)
    w_qkv, w_z = r.f32(prefix + "linear_attn.in_proj_qkv.weight"), r.f32(prefix + "linear_attn.in_proj_z.weight")
    wd[f"{p}in_proj_qkvz.weight"] = np.ascontiguousarray(np.concatenate([w_qkv, w_z], axis=0).T)
    wd[f"{p}in_proj_a_t.weight"] = np.ascontiguousarray(r.f32(prefix + "linear_attn.in_proj_a.weight"))
    wd[f"{p}in_proj_a.bias"] = r.f32(prefix + "linear_attn.dt_bias").reshape(1, 1, -1)
    wd[f"{p}in_proj_b_t.weight"] = np.ascontiguousarray(r.f32(prefix + "linear_attn.in_proj_b.weight"))
    wd[f"{p}conv1d.weight"] = np.ascontiguousarray(r.f32(prefix + "linear_attn.conv1d.weight").reshape(1, -1, tc["linear_conv_kernel_dim"]))
    wd[f"{p}A_log.weight"] = (-np.exp(r.f32(prefix + "linear_attn.A_log"))).reshape(1, 1, -1).astype(np.float32)
    wd[f"{p}linear_norm.weight"] = r.f32(prefix + "linear_attn.norm.weight")
    wd[f"{p}out_proj.weight"] = np.ascontiguousarray(r.f32(prefix + "linear_attn.out_proj.weight").T)
    add_hc_weights(wd, r, prefix + "mlp_hyper_connection.", f"{p}mlp_hc", hc, hidden)
    add_fused_moe_weights(wd, r, prefix, p, ne, hidden, mi, lanes)


def add_attn_layer_weights(wd: dict, r: SafetensorsReader, lid: int, cfg: dict, lanes: int):
    tc = cfg["text_config"]
    hidden, hc, ne, mi = tc["hidden_size"], tc["hc_count"], tc["num_experts"], tc["moe_intermediate_size"]
    prefix, p = f"model.language_model.layers.{lid}.", f"L{lid}."
    add_hc_weights(wd, r, prefix + "attn_hyper_connection.", f"{p}attn_hc", hc, hidden)
    wd[f"{p}q_proj.weight"] = np.ascontiguousarray(r.f32(prefix + "self_attn.q_proj.weight").T)
    w_k, w_v = r.f32(prefix + "self_attn.k_proj.weight"), r.f32(prefix + "self_attn.v_proj.weight")
    wd[f"{p}kv_proj.weight"] = np.ascontiguousarray(np.concatenate([w_k, w_v], axis=0).T)
    wd[f"{p}q_norm.weight"] = (1.0 + r.f32(prefix + "self_attn.q_norm.weight")).astype(np.float32)
    wd[f"{p}k_norm.weight"] = (1.0 + r.f32(prefix + "self_attn.k_norm.weight")).astype(np.float32)
    wd[f"{p}o_proj.weight"] = np.ascontiguousarray(r.f32(prefix + "self_attn.o_proj.weight").T)
    add_hc_weights(wd, r, prefix + "mlp_hyper_connection.", f"{p}mlp_hc", hc, hidden)
    add_fused_moe_weights(wd, r, prefix, p, ne, hidden, mi, lanes)


def emit_group_norm(m, tag, x, ones_name, scale_name, hc, hidden, eps):
    loc, _, top, _, _ = _mlir_env()
    T, ip, tot = m.get_tensor_type, m.insert_point, hc * hidden
    r4 = top.ReshapeOp(T([1, 1, hc, hidden]), x, shape=[1, -1, hc, hidden], loc=loc(f"{tag}.r4"), ip=ip).output
    n4 = top.RMSNormOp(T([1, 1, hc, hidden]), r4, m.create_weight_op(ones_name, [hidden]), eps=eps, loc=loc(f"{tag}.rmsnorm"), ip=ip).output
    nf = top.ReshapeOp(T([1, 1, tot]), n4, shape=[1, -1, tot], loc=loc(f"{tag}.nf"), ip=ip).output
    return top.MulOp(T([1, 1, tot]), [nf, m.create_weight_op(scale_name, [1, 1, tot])], loc=loc(f"{tag}.nmul"), ip=ip).output


def emit_hc(m, tag, res_op, hc, hidden, hc_lr, eps):
    loc, StringAttr, top, _, _ = _mlir_env()
    T, ip, tot = m.get_tensor_type, m.insert_point, hc * hidden
    x = emit_group_norm(m, tag, res_op, f"{tag}.ones", f"{tag}.hc_norm_scale", hc, hidden, eps)
    d = top.SiLUOp(T([1, 1, hc_lr]), top.MatMulOp(T([1, 1, hc_lr]), x, m.create_weight_op(f"{tag}.down.weight", [tot, hc_lr]), m.none_op, loc=loc(f"{tag}.down"), ip=ip).output, loc=loc(f"{tag}.silu"), ip=ip).output
    up = top.MatMulOp(T([1, 1, tot]), d, m.create_weight_op(f"{tag}.up.weight", [hc_lr, tot]), m.none_op, loc=loc(f"{tag}.up"), ip=ip).output
    up4 = top.ReshapeOp(T([1, hc, hidden]), up, shape=[1, hc, hidden], loc=loc(f"{tag}.up4"), ip=ip).output
    g4s = top.SigmoidOp(T([1, hc, hidden]), up4, loc=loc(f"{tag}.gsig"), ip=ip).output
    x4 = top.ReshapeOp(T([1, hc, hidden]), x, shape=[1, hc, hidden], loc=loc(f"{tag}.x4"), ip=ip).output
    gated4 = top.MulOp(T([1, hc, hidden]), [x4, g4s], loc=loc(f"{tag}.gated"), ip=ip).output
    mixed = top.ReduceOp(T([1, 1, hidden]), gated4, axes=[1], keepdims=True, mode=StringAttr.get("ReduceMean"), loc=loc(f"{tag}.mixed"), ip=ip).output
    inj_mm = top.MatMulOp(T([1, 1, hc]), x, m.create_weight_op(f"{tag}.inject_t.weight", [hc, tot]), m.none_op, right_transpose=True, loc=loc(f"{tag}.inject_mm"), ip=ip).output
    inj = top.MulConstOp(T([1, 1, hc]), top.SigmoidOp(T([1, 1, hc]), inj_mm, loc=loc(f"{tag}.inject_sig"), ip=ip).output, const_val=2.0, loc=loc(f"{tag}.inject"), ip=ip).output
    return mixed, inj


def emit_hc_add(m, tag, res_op, out_op, inj_op, hidden, hc):
    loc, _, top, _, _ = _mlir_env()
    T, ip, tot = m.get_tensor_type, m.insert_point, hc * hidden
    i4 = top.ReshapeOp(T([1, 1, hc, 1]), inj_op, shape=[1, -1, hc, 1], loc=loc(f"{tag}.i4"), ip=ip).output
    o4 = top.ReshapeOp(T([1, 1, 1, hidden]), out_op, shape=[1, -1, 1, hidden], loc=loc(f"{tag}.o4"), ip=ip).output
    u = top.ReshapeOp(T([1, 1, tot]), top.MulOp(T([1, 1, hc, hidden]), [i4, o4], loc=loc(f"{tag}.u4"), ip=ip).output, shape=[1, -1, tot], loc=loc(f"{tag}.u"), ip=ip).output
    return top.AddOp(T([1, 1, tot]), [res_op, u], loc=loc(f"{tag}.res_add"), ip=ip).output


def emit_ple(m, p, res_op, ple_emb, ple_hist, cfg):
    loc, StringAttr, top, _, _ = _mlir_env()
    tc = cfg["text_config"]
    hidden, hc, eps, ple_dim = tc["hidden_size"], tc["hc_count"], tc["rms_norm_eps"], tc["ple_embed_dim"]
    T, ip, tot, tag = m.get_tensor_type, m.insert_point, hc * hidden, f"{p}ple"
    keys_raw = top.MatMulOp(T([1, 1, tot]), ple_emb, m.create_weight_op(f"{tag}.key_proj.weight", [ple_dim, tot]), m.none_op, loc=loc(f"{tag}.key_proj"), ip=ip).output
    keys = emit_group_norm(m, f"{tag}.nk", keys_raw, f"{tag}.ones", f"{tag}.norm_key_scale", hc, hidden, eps)
    q = emit_group_norm(m, f"{tag}.nq", res_op, f"{tag}.ones", f"{tag}.norm_query_scale", hc, hidden, eps)
    kq4 = top.ReshapeOp(T([1, 1, hc, hidden]), top.MulOp(T([1, 1, tot]), [keys, q], loc=loc(f"{tag}.kq"), ip=ip).output, shape=[1, 1, hc, hidden], loc=loc(f"{tag}.kq4"), ip=ip).output
    scores = top.MulConstOp(T([1, 1, hc]), top.ReduceOp(T([1, 1, hc]), kq4, axes=[3], keepdims=False, mode=StringAttr.get("ReduceSum"), loc=loc(f"{tag}.ssum"), ip=ip).output, const_val=1.0 / math.sqrt(hidden), loc=loc(f"{tag}.sscale"), ip=ip).output
    sq = top.SqrtOp(T([1, 1, hc]), top.ClipOp(T([1, 1, hc]), top.AbsOp(T([1, 1, hc]), scores, loc=loc(f"{tag}.abs"), ip=ip).output, min=1e-6, max=1e6, loc=loc(f"{tag}.clip"), ip=ip).output, loc=loc(f"{tag}.sqrt"), ip=ip).output
    gate = top.SigmoidOp(T([1, 1, hc]), top.DivOp(T([1, 1, hc]), [scores, sq], loc=loc(f"{tag}.ssqrt"), ip=ip).output, loc=loc(f"{tag}.gate"), ip=ip).output
    vp = top.MatMulOp(T([1, 1, hidden]), ple_emb, m.create_weight_op(f"{tag}.value_proj.weight", [ple_dim, hidden]), m.none_op, loc=loc(f"{tag}.value_proj"), ip=ip).output
    g4 = top.ReshapeOp(T([1, 1, hc, 1]), gate, shape=[1, 1, hc, 1], loc=loc(f"{tag}.g4"), ip=ip).output
    v4 = top.ReshapeOp(T([1, 1, 1, hidden]), vp, shape=[1, 1, 1, hidden], loc=loc(f"{tag}.v4"), ip=ip).output
    values = top.ReshapeOp(T([1, 1, tot]), top.MulOp(T([1, 1, hc, hidden]), [g4, v4], loc=loc(f"{tag}.gv"), ip=ip).output, shape=[1, 1, tot], loc=loc(f"{tag}.values"), ip=ip).output
    nc = emit_group_norm(m, f"{tag}.nc", values, f"{tag}.ones", f"{tag}.norm_conv_scale", hc, hidden, eps)
    seq10 = top.ConcatOp(T([1, 10, tot]), [ple_hist, nc], axis=1, loc=loc(f"{tag}.seq10"), ip=ip).output
    hist_out = _sl(m, top, loc, [1, 9, tot], seq10, [0, 1, 0], [1, 10, tot], f"{tag}.hist_out")
    taps = _sl(m, top, loc, [1, 4, tot], seq10, [0, 0, 0], [1, 10, tot], f"{tag}.taps", steps=[1, 3, 1])
    cm = top.MulOp(T([1, 4, tot]), [taps, m.create_weight_op(f"{tag}.conv1d_t.weight", [1, 4, tot])], loc=loc(f"{tag}.cm"), ip=ip).output
    csum = top.ReduceOp(T([1, 1, tot]), cm, axes=[1], keepdims=True, mode=StringAttr.get("ReduceSum"), loc=loc(f"{tag}.csum"), ip=ip).output
    cs4 = top.ReshapeOp(T([1, hc, hidden]), csum, shape=[1, hc, hidden], loc=loc(f"{tag}.cs4"), ip=ip).output
    local = top.ReshapeOp(T([1, 1, tot]), top.SiLUOp(T([1, hc, hidden]), cs4, loc=loc(f"{tag}.csilu"), ip=ip).output, shape=[1, 1, tot], loc=loc(f"{tag}.local"), ip=ip).output
    upd = top.AddOp(T([1, 1, tot]), [values, local], loc=loc(f"{tag}.upd"), ip=ip).output
    return top.AddOp(T([1, 1, tot]), [res_op, upd], loc=loc(f"{tag}.res_out"), ip=ip).output, hist_out


def emit_iter_topk(m, p, probs, ne, top_k):
    """Exact iterative ArgMax Top-K without HAU, avoiding BM1684X2 HAU mailbox stalls."""
    loc, StringAttr, top, _, _ = _mlir_env()
    T, ip = m.get_tensor_type, m.insert_point
    idx_grid = m.create_weight_op("topk_idx256", [1, 1, ne])
    ninf = m.create_weight_op("topk_neginf", [1, 1, 1])
    cur, vs, is_ = probs, [], []
    for k in range(top_k):
        am = top.ArgOp(T([1, 1, 1]), T([1, 1, 1]), cur, axis=2, keepdims=True,
                       mode=StringAttr.get("ArgMax"), select_last_index=False, loc=loc(f"{p}am{k}"), ip=ip)
        vs.append(am.values)
        is_.append(am.indices)
        if k + 1 < top_k:
            eq = top.CompareOp(T([1, 1, ne]), idx_grid, am.indices, mode=StringAttr.get("Equal"), loc=loc(f"{p}eq{k}"), ip=ip).output
            cur = top.WhereOp(T([1, 1, ne]), eq, ninf, cur, loc=loc(f"{p}wh{k}"), ip=ip).output
    vcat = top.ConcatOp(T([1, 1, top_k]), vs, axis=2, loc=loc(f"{p}tk_vals"), ip=ip).output
    icat = top.ConcatOp(T([1, 1, top_k]), is_, axis=2, loc=loc(f"{p}tk_idxs"), ip=ip).output
    return vcat, icat


def emit_fused_moe(m, p, mixed_op, hidden, si, mi, ne, top_k, lanes):
    loc, StringAttr, top, _, _ = _mlir_env()
    T, ip, b = m.get_tensor_type, m.insert_point, f"{p}exp_s0"
    sg = top.SigmoidOp(T([1, 1, 1]), top.MatMulOp(T([1, 1, 1]), mixed_op, m.create_weight_op(f"{p}shared_gate_t.weight", [1, hidden]), m.none_op, right_transpose=True, loc=loc(f"{p}shared_gate"), ip=ip).output, loc=loc(f"{p}sg_sig"), ip=ip).output
    se_gu = top.MatMulOp(T([1, 1, 2 * si]), mixed_op, m.create_weight_op(f"{p}se_gu.weight", [hidden, 2 * si]), m.none_op, loc=loc(f"{p}se_gu"), ip=ip).output
    se_g = top.SiLUOp(T([1, 1, si]), _sl(m, top, loc, [1, 1, si], se_gu, [0, 0, 0], [1, 1, si], f"{p}se_gs"), loc=loc(f"{p}se_silu"), ip=ip).output
    se_u = _sl(m, top, loc, [1, 1, si], se_gu, [0, 0, si], [1, 1, 2 * si], f"{p}se_us")
    se_d = top.MatMulOp(T([1, 1, hidden]), top.MulOp(T([1, 1, si]), [se_g, se_u], loc=loc(f"{p}se_mul"), ip=ip).output, m.create_weight_op(f"{p}se_down.weight", [si, hidden]), m.none_op, loc=loc(f"{p}se_down"), ip=ip).output
    shared_out = top.MulOp(T([1, 1, hidden]), [se_d, sg], loc=loc(f"{p}shared_out"), ip=ip).output
    logits = top.MatMulOp(T([1, 1, ne]), mixed_op, m.create_weight_op(f"{p}router.weight", [hidden, ne]), m.none_op, loc=loc(f"{p}router"), ip=ip).output
    probs = top.SoftmaxOp(T([1, 1, ne]), logits, axis=2, loc=loc(f"{p}router_sm"), ip=ip).output
    tk_vals, tk_idxs = emit_iter_topk(m, p, probs, ne, top_k)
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
    ssum = top.ReduceOp(T([1, 1, 1]), tk_vals, axes=[2], keepdims=True, mode=StringAttr.get("ReduceSum"), loc=loc(f"{p}rsum"), ip=ip).output
    s3 = top.ReshapeOp(T([1, top_k, 1]), top.DivOp(T([1, 1, top_k]), [tk_vals, ssum], loc=loc(f"{p}rdiv"), ip=ip).output, shape=[-1, top_k, 1], loc=loc(f"{p}rs3"), ip=ip).output
    wexp = top.MulOp(T([1, top_k, hidden]), [eout, s3], loc=loc(f"{p}wexp"), ip=ip).output
    rsum = top.ReshapeOp(T([1, 1, hidden]), top.ReduceOp(T([1, hidden]), wexp, axes=[1], keepdims=False, mode=StringAttr.get("ReduceSum"), loc=loc(f"{p}ereduce"), ip=ip).output, shape=[1, -1, hidden], loc=loc(f"{p}eout"), ip=ip).output
    return top.AddOp(T([1, 1, hidden]), [shared_out, rsum], loc=loc(f"{p}moe_out"), ip=ip).output


def emit_lin_layer(m, lid, in0, in1, in2, cfg, lanes, ple_emb=None, ple_hist=None):
    loc, StringAttr, top, _, _ = _mlir_env()
    tc = cfg["text_config"]
    hidden, hc, hc_lr, eps = tc["hidden_size"], tc["hc_count"], tc["hc_lowrank"], tc["rms_norm_eps"]
    kh, vh, hd = tc["linear_num_key_heads"], tc["linear_num_value_heads"], tc["linear_key_head_dim"]
    kdim, vdim, ck = kh * hd, vh * hd, tc["linear_conv_kernel_dim"]
    cdim = 2 * kdim + vdim
    ne, top_k, si, mi = tc["num_experts"], tc["num_experts_per_tok"], tc["shared_expert_intermediate_size"], tc["moe_intermediate_size"]
    p, T, ip = f"L{lid}.", m.get_tensor_type, m.insert_point

    ple_hist_out = None
    if ple_emb is not None:
        in0, ple_hist_out = emit_ple(m, p, in0, ple_emb, ple_hist, cfg)

    mixed, a_inj = emit_hc(m, f"{p}attn_hc", in0, hc, hidden, hc_lr, eps)
    qkvz = top.MatMulOp(T([1, 1, cdim + vdim]), mixed, m.create_weight_op(f"{p}in_proj_qkvz.weight", [hidden, cdim + vdim]), m.none_op, loc=loc(f"{p}in_proj_qkvz"), ip=ip).output
    qkv = _sl(m, top, loc, [1, 1, cdim], qkvz, [0, 0, 0], [1, 1, cdim], f"{p}qkv_s")
    z = _sl(m, top, loc, [1, 1, vdim], qkvz, [0, 0, cdim], [1, 1, cdim + vdim], f"{p}z_s")
    a = top.MatMulOp(T([1, 1, vh]), mixed, m.create_weight_op(f"{p}in_proj_a_t.weight", [vh, hidden]), m.create_weight_op(f"{p}in_proj_a.bias", [1, 1, vh]), right_transpose=True, loc=loc(f"{p}in_proj_a"), ip=ip).output
    b = top.MatMulOp(T([1, 1, vh]), mixed, m.create_weight_op(f"{p}in_proj_b_t.weight", [vh, hidden]), m.none_op, right_transpose=True, loc=loc(f"{p}in_proj_b"), ip=ip).output
    conv_new = top.ConcatSliceOp(T([1, cdim, ck]), in1, top.ReshapeOp(T([1, cdim, 1]), qkv, loc=loc(f"{p}qkv_r"), ip=ip).output, axis=2, loc=loc(f"{p}conv_concat"), ip=ip).output
    cr = top.SiLUOp(T([1, cdim]), top.ReduceOp(T([1, cdim]), top.MulOp(T([1, cdim, ck]), [conv_new, m.create_weight_op(f"{p}conv1d.weight", [1, cdim, ck])], loc=loc(f"{p}cm"), ip=ip).output, axes=[2], keepdims=False, mode=StringAttr.get("ReduceSum"), loc=loc(f"{p}csum"), ip=ip).output, loc=loc(f"{p}csilu"), ip=ip).output
    q = _sl(m, top, loc, [1, kdim], cr, [0, 0], [1, kdim], f"{p}qs")
    k = _sl(m, top, loc, [1, kdim], cr, [0, kdim], [1, 2 * kdim], f"{p}ks")
    v = _sl(m, top, loc, [1, vdim], cr, [0, 2 * kdim], [1, cdim], f"{p}vs")
    beta = top.SigmoidOp(T([1, 1, vh]), b, loc=loc(f"{p}bsig"), ip=ip).output
    g = top.MulOp(T([1, 1, vh]), [top.SoftplusOp(T([1, 1, vh]), a, loc=loc(f"{p}asp"), ip=ip).output, m.create_weight_op(f"{p}A_log.weight", [1, 1, vh])], loc=loc(f"{p}gmul"), ip=ip).output
    core = top.RecurrentGatedDeltaRuleOp(T([1, 1, vh, hd]), q, k, v, g, beta, in2, num_k_heads=kh, num_v_heads=vh, d=hd, use_qk_l2norm=True, scale=1.0 / math.sqrt(hd), loc=loc(f"{p}gdn_rec"), ip=ip).attn_out
    core = top.RMSNormOp(T([1, 1, vh, hd]), core, m.create_weight_op(f"{p}linear_norm.weight", [hd]), eps=eps, loc=loc(f"{p}gdn_norm"), ip=ip).output
    core = top.MulOp(T([1, 1, vdim]), [top.ReshapeOp(T([1, 1, vdim]), core, loc=loc(f"{p}gdn_flat"), ip=ip).output, top.SigmoidOp(T([1, 1, vdim]), z, loc=loc(f"{p}zsig"), ip=ip).output], loc=loc(f"{p}ggate"), ip=ip).output
    o = top.MatMulOp(T([1, 1, hidden]), core, m.create_weight_op(f"{p}out_proj.weight", [vdim, hidden]), m.none_op, loc=loc(f"{p}out_proj"), ip=ip).output
    res = emit_hc_add(m, f"{p}attn_add", in0, o, a_inj, hidden, hc)
    mm, minj = emit_hc(m, f"{p}mlp_hc", res, hc, hidden, hc_lr, eps)
    moe = emit_fused_moe(m, p, mm, hidden, si, mi, ne, top_k, lanes)
    return emit_hc_add(m, f"{p}mlp_add", res, moe, minj, hidden, hc), conv_new, ple_hist_out


def emit_attn_layer(m, lid, in0, cos, sin, mask, hk, hv, kv_len, cfg, lanes):
    loc, StringAttr, top, _, _ = _mlir_env()
    tc = cfg["text_config"]
    hidden, hc, hc_lr, eps = tc["hidden_size"], tc["hc_count"], tc["hc_lowrank"], tc["rms_norm_eps"]
    qh, kvh, hd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
    qdim, kvdim, rot_dim = qh * hd, kvh * hd, int(hd * tc["rope_parameters"]["partial_rotary_factor"])
    ne, top_k, si, mi = tc["num_experts"], tc["num_experts_per_tok"], tc["shared_expert_intermediate_size"], tc["moe_intermediate_size"]
    p, T, ip = f"L{lid}.", m.get_tensor_type, m.insert_point

    mixed, a_inj = emit_hc(m, f"{p}attn_hc", in0, hc, hidden, hc_lr, eps)
    qg = top.ReshapeOp(T([1, 1, qh, 2 * hd]), top.MatMulOp(T([1, 1, 2 * qdim]), mixed, m.create_weight_op(f"{p}q_proj.weight", [hidden, 2 * qdim]), m.none_op, loc=loc(f"{p}q_proj"), ip=ip).output, shape=[1, -1, qh, 2 * hd], loc=loc(f"{p}qg_r"), ip=ip).output
    q = _sl(m, top, loc, [1, 1, qh, hd], qg, [0, 0, 0, 0], [1, 1, qh, hd], f"{p}q_s")
    gate = top.SigmoidOp(T([1, 1, qh, hd]), _sl(m, top, loc, [1, 1, qh, hd], qg, [0, 0, 0, hd], [1, 1, qh, 2 * hd], f"{p}g_s"), loc=loc(f"{p}g_sig"), ip=ip).output
    kv = top.MatMulOp(T([1, 1, 2 * kvdim]), mixed, m.create_weight_op(f"{p}kv_proj.weight", [hidden, 2 * kvdim]), m.none_op, loc=loc(f"{p}kv_proj"), ip=ip).output
    k = top.ReshapeOp(T([1, 1, kvh, hd]), _sl(m, top, loc, [1, 1, kvdim], kv, [0, 0, 0], [1, 1, kvdim], f"{p}k_s"), loc=loc(f"{p}k_r"), ip=ip).output
    v = top.ReshapeOp(T([1, 1, kvh, hd]), _sl(m, top, loc, [1, 1, kvdim], kv, [0, 0, kvdim], [1, 1, 2 * kvdim], f"{p}v_s"), loc=loc(f"{p}v_cache"), ip=ip).output
    q = top.RMSNormOp(T([1, 1, qh, hd]), q, m.create_weight_op(f"{p}q_norm.weight", [hd]), eps=eps, loc=loc(f"{p}q_norm"), ip=ip).output
    k = top.RMSNormOp(T([1, 1, kvh, hd]), k, m.create_weight_op(f"{p}k_norm.weight", [hd]), eps=eps, loc=loc(f"{p}k_norm"), ip=ip).output
    q_rot = top.RopeOp(T([1, 1, qh, rot_dim]), _sl(m, top, loc, [1, 1, qh, rot_dim], q, [0, 0, 0, 0], [1, 1, qh, rot_dim], f"{p}qr"), sin, cos, rope_mode=StringAttr.get("contiguous_halves"), loc=loc(f"{p}q_rope"), ip=ip).output
    q = top.ConcatOp(T([1, 1, qh, hd]), [q_rot, _sl(m, top, loc, [1, 1, qh, hd - rot_dim], q, [0, 0, 0, rot_dim], [1, 1, qh, hd], f"{p}qp")], axis=3, loc=loc(f"{p}q_cat"), ip=ip).output
    k_rot = top.RopeOp(T([1, 1, kvh, rot_dim]), _sl(m, top, loc, [1, 1, kvh, rot_dim], k, [0, 0, 0, 0], [1, 1, kvh, rot_dim], f"{p}kr"), sin, cos, rope_mode=StringAttr.get("contiguous_halves"), loc=loc(f"{p}k_rope"), ip=ip).output
    k_cat = top.ConcatOp(T([1, 1, kvh, hd]), [k_rot, _sl(m, top, loc, [1, 1, kvh, hd - rot_dim], k, [0, 0, 0, rot_dim], [1, 1, kvh, hd], f"{p}kp")], axis=3, loc=loc(f"{p}k_cache"), ip=ip).output
    k_all = top.ReshapeOp(T([1, kv_len + 1, kvh, hd]), top.ConcatOp(T([1, kv_len + 1, kvdim]), [
        top.ReshapeOp(T([1, kv_len, kvdim]), hk, shape=[1, kv_len, kvdim], loc=loc(f"{p}hkf"), ip=ip).output,
        top.ReshapeOp(T([1, 1, kvdim]), k_cat, shape=[1, 1, kvdim], loc=loc(f"{p}knf"), ip=ip).output,
    ], axis=1, loc=loc(f"{p}kallf"), ip=ip).output, shape=[1, kv_len + 1, kvh, hd], loc=loc(f"{p}kall"), ip=ip).output
    v_all = top.ReshapeOp(T([1, kv_len + 1, kvh, hd]), top.ConcatOp(T([1, kv_len + 1, kvdim]), [
        top.ReshapeOp(T([1, kv_len, kvdim]), hv, shape=[1, kv_len, kvdim], loc=loc(f"{p}hvf"), ip=ip).output,
        top.ReshapeOp(T([1, 1, kvdim]), v, shape=[1, 1, kvdim], loc=loc(f"{p}vnf"), ip=ip).output,
    ], axis=1, loc=loc(f"{p}vallf"), ip=ip).output, shape=[1, kv_len + 1, kvh, hd], loc=loc(f"{p}vall"), ip=ip).output
    fa = top.FAttentionOp(T([1, 1, qdim]), q, k_all, v_all, mask, m.none_op, scale=hd**-0.5, batch=1, q_head=qh, kv_head=kvh, dim=hd, mq=1, mk=kv_len + 1, keep_dims=False, loc=loc(f"{p}fa"), ip=ip).output
    fa = top.MulOp(T([1, 1, qdim]), [fa, top.ReshapeOp(T([1, 1, qdim]), gate, shape=[1, -1, qdim], loc=loc(f"{p}gf"), ip=ip).output], loc=loc(f"{p}fag"), ip=ip).output
    o = top.MatMulOp(T([1, 1, hidden]), fa, m.create_weight_op(f"{p}o_proj.weight", [qdim, hidden]), m.none_op, loc=loc(f"{p}o_proj"), ip=ip).output
    res = emit_hc_add(m, f"{p}attn_add", in0, o, a_inj, hidden, hc)
    mm, minj = emit_hc(m, f"{p}mlp_hc", res, hc, hidden, hc_lr, eps)
    moe = emit_fused_moe(m, p, mm, hidden, si, mi, ne, top_k, lanes)
    return emit_hc_add(m, f"{p}mlp_add", res, moe, minj, hidden, hc), k_cat, v, mixed


def build_stage(stage_idx: int, ckpt: Path, out_dir: Path, windows=DEFAULT_WINDOWS,
                w8hc_stages=(0, 9), chip="cv84x6", only_mlir=False):
    loc, _, top, MLIRImporter, Platform = _mlir_env()
    from utils.tpu_info import get_tpu_info
    target = resolve_chip(chip)
    cfg, lanes, r = json.loads((ckpt / "config.json").read_text()), get_tpu_info(target).npu_num, SafetensorsReader(ckpt)
    sdir, net_name = out_dir / f"stage_{stage_idx}", f"qwen4_stage_{stage_idx}"
    sdir.mkdir(parents=True, exist_ok=True)
    final_bm = out_dir / f"{net_name}.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm

    base, w8hc, ne = stage_idx * 4, stage_idx in w8hc_stages, cfg["text_config"]["num_experts"]
    wd = {
        "topk_idx256": np.arange(ne, dtype=np.float32).reshape(1, 1, ne),
        "topk_neginf": np.array([-1e4], dtype=np.float32).reshape(1, 1, 1),
    }
    q_lines = []
    hc_w8 = [("attn_hc.down", "W8BF16"), ("attn_hc.up", "W8BF16"), ("mlp_hc.down", "W8BF16"), ("mlp_hc.up", "W8BF16")]
    for offset in range(3):
        lid = base + offset
        has_ple = (lid == 1)
        add_lin_layer_weights(wd, r, lid, cfg, lanes, has_ple=has_ple)
        ops = [("attn_hc.inject_mm", "BF16"), ("in_proj_a", "BF16"), ("in_proj_b", "BF16"),
               ("mlp_hc.inject_mm", "BF16"), ("shared_gate", "BF16"), ("router", "BF16")]
        ops += (hc_w8 if w8hc else []) + ([("ple.key_proj", "W8BF16"), ("ple.value_proj", "BF16")] if has_ple else [])
        q_lines.extend(f"L{lid}.{op} {tp}\n" for op, tp in ops)
    alid = base + 3
    add_attn_layer_weights(wd, r, alid, cfg, lanes)
    aops = [("attn_hc.inject_mm", "BF16"), ("kv_proj", "W8BF16"), ("mlp_hc.inject_mm", "BF16"),
            ("shared_gate", "BF16"), ("router", "BF16")] + (hc_w8 if w8hc else [])
    q_lines.extend(f"L{alid}.{op} {tp}\n" for op, tp in aops)
    np.savez(sdir / "w.npz", **wd)
    (sdir / "q.txt").write_text("".join(q_lines))

    has_ple_stage, bmodels, mlirs = (stage_idx == 0), [], []
    for kv_len in windows:
        sub = sdir / f"w{kv_len}"
        sub.mkdir(exist_ok=True)
        in_sh = [[1, 1, 8192], [1, 8192, 4], [1, 32, 128, 128], [1, 8192, 4], [1, 32, 128, 128],
                 [1, 8192, 4], [1, 32, 128, 128], [1, 1, 1, 64], [1, 1, 1, 64], [1, 1, 1, kv_len + 1],
                 [1, kv_len, 2, 256], [1, kv_len, 2, 256]] + ([[1, 1, 2048], [1, 9, 8192]] if has_ple_stage else [])
        out_sh = [[1, 1, 8192], [1, 8192, 4], [1, 8192, 4], [1, 8192, 4],
                  [1, 1, 2, 256], [1, 1, 2, 256], [1, 1, 2048]] + ([[1, 9, 8192]] if has_ple_stage else [])
        with MLIRImporter(in_sh, out_sh, net_name, Platform.LLM, ["F32"] * len(in_sh), weight_file="../w.npz") as m:
            x = top.MulConstOp(m.get_tensor_type([1, 1, 8192]), m.create_input_op(loc("input_states"), 0), const_val=1.0, loc=loc("in0_bf16"), ip=m.insert_point).output
            c0, r0 = m.create_input_op(loc("c0"), 1), m.create_input_op(loc("r0"), 2)
            c1, r1 = m.create_input_op(loc("c1"), 3), m.create_input_op(loc("r1"), 4)
            c2, r2 = m.create_input_op(loc("c2"), 5), m.create_input_op(loc("r2"), 6)
            cos, sin, mask = m.create_input_op(loc("cos"), 7), m.create_input_op(loc("sin"), 8), m.create_input_op(loc("mask"), 9)
            hk, hv = m.create_input_op(loc("hk"), 10), m.create_input_op(loc("hv"), 11)
            ple_emb = m.create_input_op(loc("ple_embed"), 12) if has_ple_stage else None
            ple_hist = m.create_input_op(loc("ple_hist"), 13) if has_ple_stage else None
            x, c0_o, _ = emit_lin_layer(m, base + 0, x, c0, r0, cfg, lanes)
            x, c1_o, ple_ho = emit_lin_layer(m, base + 1, x, c1, r1, cfg, lanes, ple_emb=ple_emb, ple_hist=ple_hist)
            x, c2_o, _ = emit_lin_layer(m, base + 2, x, c2, r2, cfg, lanes)
            x, ko, vo, mx = emit_attn_layer(m, base + 3, x, cos, sin, mask, hk, hv, kv_len, cfg, lanes)
            m.create_return_op([x, c0_o, c1_o, c2_o, ko, vo, mx] + ([ple_ho] if has_ple_stage else []))
            mlir_path = sub / f"{net_name}.mlir"
            mlir_path.write_text(m.print_module())
            mlirs.append(mlir_path)
        if not only_mlir:
            subprocess.run(["model_deploy.py", "--mlir", f"{net_name}.mlir", "--chip", target, "--num_core", str(cv.num_core()),
                            "--quantize", "W4BF16", "--q_group_size", "128", "--q_symmetric", "--quantize_table",
                            "../q.txt", "--quant_input", "--quant_output", "--model", f"{net_name}.bmodel"], cwd=sub, check=True)
            bmodels.append(str(sub / f"{net_name}.bmodel"))
    if only_mlir:
        return mlirs
    subprocess.run(["model_tool", "--combine", *bmodels, "-o", str(final_bm)], check=True)
    for p in sdir.rglob("*.npz"):
        p.unlink(missing_ok=True)
    for b in bmodels:
        Path(b).unlink(missing_ok=True)
    return final_bm


def _lm_precision(quantize: str) -> str:
    if not isinstance(quantize, str) or quantize.upper() not in ("BF16", "W8BF16", "W4BF16"):
        raise ValueError(f"Unsupported lm_head_quantize mode: {quantize}")
    return quantize.upper()


def build_lm_head(ckpt: Path, out_dir: Path, chip="cv84x6", only_mlir=False, *, batch=1, quantize="BF16"):
    """Share vocab slabs while keeping one ArgMax per lane and slab."""
    if batch not in range(1, 9):
        raise ValueError("Qwen4 static decode widths must be in [1, 8]")
    q_up = _lm_precision(quantize)
    name = "qwen4_lm_head" if batch == 1 else f"qwen4_cb_lm_head_b{batch}"
    loc, StringAttr, top, MLIRImporter, Platform = _mlir_env()
    final_bm = out_dir / f"{name}.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm
    tc = json.loads((ckpt / "config.json").read_text())["text_config"]
    hidden, hc, hc_lr, eps, vocab = (
        tc["hidden_size"],
        tc["hc_count"],
        tc["hc_lowrank"],
        tc["rms_norm_eps"],
        tc["vocab_size"],
    )
    layout = cv.HeadLayout(vocab, cv.num_core())
    chunk = layout.columns
    use_rt = (q_up == "BF16")
    r, ldir, p_mix = (
        SafetensorsReader(ckpt),
        out_dir / name.removeprefix("qwen4_"),
        "model.language_model.hyper_connection_mixer.",
    )
    ldir.mkdir(parents=True, exist_ok=True)
    wd = {
        "out_hc.ones": np.ones((hidden,), dtype=np.float32),
        "out_hc.hc_norm_scale": (1.0 + r.f32(p_mix + "hc_norm.weight")).reshape(1, 1, -1),
        "out_hc.down.weight": np.ascontiguousarray((r.f32(p_mix + "input_mix_weight_down.weight") / hc).T),
        "out_hc.up.weight": np.ascontiguousarray(r.f32(p_mix + "input_mix_weight_up.weight").T),
    }
    if use_rt:
        lm_w = r.f32("lm_head.weight")  # [vocab, hidden] native contiguous for right_transpose=True
        for i in range(layout.shards):
            wd[f"lm_w_{i}"] = np.ascontiguousarray(lm_w[i * chunk : (i + 1) * chunk, :])
        del lm_w
    else:
        lm_w = r.f32("lm_head.weight").T
        for i in range(layout.shards):
            wd[f"lm_w_{i}"] = np.ascontiguousarray(lm_w[:, i * chunk : (i + 1) * chunk])
        del lm_w
    np.savez(ldir / "w.npz", **wd)
    if not use_rt:
        (ldir / "q.txt").write_text("out_hc.down BF16\nout_hc.up BF16\n")
    with MLIRImporter(
        [[1, batch, hc * hidden]],
        layout.shapes(batch),
        name,
        Platform.LLM,
        ["F32"],
        weight_file="w.npz",
    ) as m:
        T, ip = m.get_tensor_type, m.insert_point
        args = (
            m,
            "out_hc",
            m.create_input_op(loc("residual"), 0),
            "out_hc.ones",
            "out_hc.hc_norm_scale",
            hc,
            hidden,
            eps,
        )
        if batch == 1:
            x = emit_group_norm(*args)
        else:
            x = emit_group_norm_L(*args, batch)
        d = top.SiLUOp(
            T([1, batch, hc_lr]),
            top.MatMulOp(
                T([1, batch, hc_lr]),
                x,
                m.create_weight_op("out_hc.down.weight", [hc * hidden, hc_lr]),
                m.none_op,
                loc=loc("out_hc.down"),
                ip=ip,
            ).output,
            loc=loc("out_hc.silu"),
            ip=ip,
        ).output
        up4 = top.ReshapeOp(
            T([batch, hc, hidden]),
            top.MatMulOp(
                T([1, batch, hc * hidden]),
                d,
                m.create_weight_op("out_hc.up.weight", [hc_lr, hc * hidden]),
                m.none_op,
                loc=loc("out_hc.up"),
                ip=ip,
            ).output,
            shape=[batch, hc, hidden],
            loc=loc("out_hc.up4"),
            ip=ip,
        ).output
        g4 = top.SigmoidOp(T([batch, hc, hidden]), up4, loc=loc("out_hc.sig"), ip=ip).output
        x4 = top.ReshapeOp(
            T([batch, hc, hidden]), x, shape=[batch, hc, hidden], loc=loc("out_hc.x4"), ip=ip
        ).output
        mixed = top.ReduceOp(
            T([batch, hidden]),
            top.MulOp(T([batch, hc, hidden]), [x4, g4], loc=loc("out_hc.gated"), ip=ip).output,
            axes=[1],
            keepdims=False,
            mode=StringAttr.get("ReduceMean"),
            loc=loc("out_hc.mixed"),
            ip=ip,
        ).output
        w_shape = [chunk, hidden] if use_rt else [hidden, chunk]
        outs = [
            top.MatMulOp(
                T([batch, chunk]),
                mixed,
                m.create_weight_op(f"lm_w_{i}", w_shape),
                m.none_op,
                right_transpose=use_rt,
                loc=loc(f"lm_p{i}"),
                ip=ip,
            ).output
            for i in range(layout.shards)
        ]
        cv.emit_candidates(m, top, loc, StringAttr, layout, batch, outs)
        mlir_path = ldir / "lm_head.mlir"
        mlir_path.write_text(m.print_module())
    if only_mlir:
        return mlir_path
    cmd = [
        "model_deploy.py",
        "--mlir",
        "lm_head.mlir",
        "--chip",
        resolve_chip(chip),
        "--num_core",
        str(cv.num_core()),
        "--addr_mode",
        "io_tag",
        "--quantize",
        q_up,
        "--quant_input",
        "--quant_output",
        "--model",
        str(final_bm.resolve()),
    ]
    if not use_rt:
        cmd.extend(["--q_group_size", "64" if q_up.startswith("W4") else "128", "--q_symmetric",
                    "--quantize_table", "q.txt"])
    subprocess.run(cmd, cwd=ldir, check=True)
    for p in ldir.rglob("*.npz"):
        p.unlink(missing_ok=True)
    return final_bm


def build_decode_prep(ckpt: Path, out_dir: Path, *, capacity=2304, chip="cv84x6", only_mlir=False):
    """Single-token RoPE Gather table outputting BF16 stage inputs + FP32 QSA history."""
    final_bm = out_dir / "qwen4_decode_prep.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm
    return export_decode_rope_prep(ckpt, out_dir, capacity=capacity, chip=chip, cores=cv.num_core(), only_mlir=only_mlir)


def _group_index(shift_stage, cpu_ple):
    # The engine already selects groups on CPU. Only the original four-core
    # format needs to keep its optional multi-subnet HAU fallback.
    return shift_stage and cpu_ple and cv.num_core() != 4


def expected_network_names(cfg: dict, ple_layout="quad4", *, embed_layout="tpu", rope_layout="tpu",
                           vision_prep="tpu", batched_prefill=False, shift_stage=False, group_index=None):
    """Exact ordered 61-graph (quad4), 73-graph (head16), 51-graph (cpu_ple), or P1 shifted-stage
    inventory for cv84x6-llm-server.

    When batched_prefill=True, each stage bmodel bundles its zero-copy shared-weight per-layer prefill
    nets (`qwen4_pf_L{0..39}_{pre,mid}`) plus weight-free prefill/QSA helper nets.
    When shift_stage=True (implies batched_prefill=True), replaces `qwen4_stage_0..9` with half-layer
    shifted `qwen4_shift_head`, `qwen4_shift_stage_0..8`, `qwen4_shift_tail` and adds
    `qwen4_qsa_kv_gather`, `qwen4_pf_expert_mlp_4x`, and `qwen4_pf_row_gather`.
    """
    if shift_stage:
        batched_prefill = True
    tc, vc = cfg["text_config"], cfg["vision_config"]
    full_layers = [i for i, k in enumerate(tc["layer_types"]) if k == "full_attention"]
    ple_heads = tc.get("heads_per_ngram", 8) * (tc.get("ngram_size", 3) - 1)
    num_stages = len(tc["layer_types"]) // 4
    if shift_stage:
        names = ["qwen4_shift_head", *(f"qwen4_shift_stage_{s}" for s in range(num_stages - 1)), "qwen4_shift_tail", "qwen4_lm_head"]
    else:
        names = [*(f"qwen4_stage_{s}" for s in range(num_stages)), "qwen4_lm_head"]
    if batched_prefill:
        names.extend([
            "qwen4_pf_gdn", "qwen4_pf_hc_add", "qwen4_pf_fa", "qwen4_qsa_score",
            "qwen4_pf_expert_mlp", "qwen4_pf_expert_mlp_2x",
        ])
    if shift_stage:
        names.extend([
            "qwen4_qsa_kv_gather", "qwen4_pf_expert_mlp_4x", "qwen4_pf_row_gather",
        ])
    if rope_layout == "tpu":
        names.append("qwen4_decode_prep")
    elif rope_layout != "cpu":
        raise ValueError(f"Unsupported rope_layout: {rope_layout}")
    if embed_layout == "tpu":
        names.append("token_embedding")
    elif embed_layout not in ("cpu_bf16", "cpu_w8"):
        raise ValueError(f"Unsupported embed_layout: {embed_layout}")
    if rope_layout == "tpu":
        names.append("text_positions")
    if ple_layout == "quad4":
        names.extend(["ple_ids", *(f"ple_quad_{i}" for i in range(ple_heads // 4))])
    elif ple_layout == "head16":
        names.extend(["ple_ids", *(f"ple_head_{i:02d}" for i in range(ple_heads))])
    elif ple_layout != "cpu_w4":
        raise ValueError(f"Unsupported ple_layout: {ple_layout}")
    names.extend(f"qsa_group_{lid}" for lid in full_layers)
    if group_index is None:
        group_index = _group_index(shift_stage, ple_layout == "cpu_w4")
    if not group_index:
        names.append("qsa_select")
    if vision_prep == "tpu":
        names.extend(["vision_normalize", "vision_positions"])
    elif vision_prep != "cpu":
        raise ValueError(f"Unsupported vision_prep: {vision_prep}")
    names.extend(["qwen4_vision_stem", *(f"qwen4_vision_{i}" for i in range(vc["depth"])), "qwen4_vision_merger"])
    return names


def _resolve_prebuilt(name: str, out_dir: Path, prebuilt_dir):
    dirs = []
    if prebuilt_dir is not None:
        dirs = [Path(prebuilt_dir)] if isinstance(prebuilt_dir, (str, Path)) else [Path(p) for p in prebuilt_dir]
    cands = [out_dir / f"{name}.bmodel"]
    for d in dirs:
        cands.extend([d / f"{name}.bmodel", d / "parts" / f"{name}.bmodel"])
    for cand in cands:
        if cand.is_file():
            return cand
    return None


def build_auxiliary_parts(ckpt: Path, out_dir: Path, *, capacity=2304, grid=DEFAULT_GRID, chip="cv84x6",
                        prebuilt_dir: Path = None, ple_bits=4, fit_ple_scale=True, embedding_bits=8,
                        only_mlir=False, cpu_ple=False, embed_layout="cpu_bf16",
                        batched_prefill=False, shift_stage=False):
    if shift_stage:
        batched_prefill = True
    cfg = json.loads((ckpt / "config.json").read_text())
    tc, vc = cfg["text_config"], cfg["vision_config"]
    full_layers = [i for i, k in enumerate(tc["layer_types"]) if k == "full_attention"]
    ple_heads = tc.get("heads_per_ngram", 8) * (tc.get("ngram_size", 3) - 1)
    vision_cfg, reader, outputs = SimpleNamespace(**vc), None, {}

    def run_or_reuse(name, fn):
        cached = None if only_mlir else _resolve_prebuilt(name, out_dir, prebuilt_dir)
        outputs[name] = cached if cached is not None else fn()

    if cpu_ple:
        if not only_mlir:
            ple_bin = Path(out_dir) / "ple_w4.bin"
            outputs["ple_w4.bin"] = ple_bin if ple_bin.is_file() else export_ple_w4_bin(ckpt, ple_bin, fit_scale=fit_ple_scale)
            if embed_layout == "cpu_bf16":
                emb_bin = Path(out_dir) / "embed_bf16.bin"
                outputs["embed_bf16.bin"] = emb_bin if emb_bin.is_file() else export_embed_bf16_bin(ckpt, emb_bin)
            elif embed_layout == "cpu_w8":
                emb_bin = Path(out_dir) / "embed_w8.bin"
                outputs["embed_w8.bin"] = emb_bin if emb_bin.is_file() else export_embed_w8_bin(ckpt, emb_bin)
            else:
                raise ValueError(f"Unsupported cpu_ple embed_layout: {embed_layout}")
    else:
        run_or_reuse("token_embedding", lambda: export_token_embedding(ckpt, out_dir, bits=embedding_bits, chip=chip, only_mlir=only_mlir))
        run_or_reuse("text_positions", lambda: export_text_positions(ckpt, out_dir, capacity=capacity, grid=grid, chip=chip, only_mlir=only_mlir))
        run_or_reuse("ple_ids", lambda: export_ple_ids(ckpt, out_dir, chip=chip, only_mlir=only_mlir))
        for q in range(ple_heads // 4):
            run_or_reuse(f"ple_quad_{q}", lambda idx=q: export_ple_quad(ckpt, idx, out_dir, bits=ple_bits, fit_scale=fit_ple_scale, chip=chip, only_mlir=only_mlir))
    for lid in full_layers:
        if batched_prefill:
            run_or_reuse(f"qsa_group_{lid}", lambda layer=lid: build_qsa_group_batched(ckpt, layer, out_dir, bf16_io=shift_stage, emit_q1=shift_stage, chip=chip, only_mlir=only_mlir))
        else:
            run_or_reuse(f"qsa_group_{lid}", lambda layer=lid: export_qsa_group(ckpt, layer, out_dir, chip=chip, only_mlir=only_mlir))
    if not _group_index(shift_stage, cpu_ple):
        run_or_reuse("qsa_select", lambda: export_qsa_select(
            ckpt, out_dir, capacity=capacity, chip=chip, only_mlir=only_mlir))
    if not cpu_ple:
        run_or_reuse("vision_normalize", lambda: export_vision_normalize(ckpt, out_dir, grid=grid, chip=chip, only_mlir=only_mlir))
        run_or_reuse("vision_positions", lambda: export_vision_positions(ckpt, out_dir, grid=grid, chip=chip, only_mlir=only_mlir))
    for stage in ["stem", *[str(i) for i in range(vc["depth"])], "merger"]:
        name = f"qwen4_vision_{stage}"
        def _vis(st=stage):
            nonlocal reader
            reader = reader or SafetensorsReader(ckpt)
            return export_vision_stage(vision_cfg, reader, st, grid, out_dir, cores=cv.num_core(), only_mlir=only_mlir, chip=chip)
        run_or_reuse(name, _vis)
    return outputs


def combine_all(out_dir: Path, ckpt: Path, *, capacity=2304, grid=DEFAULT_GRID,
                windows=DEFAULT_WINDOWS, prebuilt_dir=None, model_name="model.bmodel",
                cpu_ple=False, embed_layout=None, batched_prefill=False, shift_stage=False,
                prefill_lens=DEFAULT_PREFILL_LENS, lm_quantize="BF16"):
    lm_quantize = _lm_precision(lm_quantize)
    if shift_stage:
        batched_prefill = True
    cfg = json.loads((ckpt / "config.json").read_text())
    ple_layout = "cpu_w4" if cpu_ple else "quad4"
    embed_layout = (embed_layout or "cpu_bf16") if cpu_ple else "tpu"
    rope_layout = "cpu" if cpu_ple else "tpu"
    vision_prep = "cpu" if cpu_ple else "tpu"
    parts, missing = [], []
    for name in expected_network_names(cfg, ple_layout=ple_layout, embed_layout=embed_layout,
                                       rope_layout=rope_layout, vision_prep=vision_prep,
                                       batched_prefill=batched_prefill, shift_stage=shift_stage):
        p = _resolve_prebuilt(name, out_dir, prebuilt_dir)
        (missing.append(name) if p is None else parts.append(p))
    if missing:
        raise FileNotFoundError(f"Missing bmodel parts: {missing[:5]} (total {len(missing)})")
    final_model = out_dir / Path(model_name).name
    subprocess.run(["model_tool", "--combine", *[str(p) for p in parts], "-o", str(final_model)], check=True)
    info_txt = subprocess.check_output(["model_tool", "--info", str(final_model)], text=True)
    cv.verify_core_counts(info_txt, legacy_vision=True)
    (out_dir / "model.info").write_text(info_txt)
    num_stages = len(cfg["text_config"]["layer_types"]) // 4
    net_count = len(parts) + (num_stages * 8 if batched_prefill else 0)
    manifest = {
        "num_core": cv.num_core(),
        "model": final_model.name, "capacity": capacity, "tile": 1, "grid": list(grid),
        "logits_slab": cfg["text_config"]["vocab_size"] // cv.num_core(), "indexer": "tpu-qsa-fused4",
        "stages": num_stages, "windows": list(windows), "lm_head_quantize": lm_quantize,
        "network_count": net_count, "ple_layout": ple_layout, "lm_head_argmax": True,
    }
    if batched_prefill:
        manifest.update({
            "batched_prefill": True,
            "prefill_lens": list(prefill_lens),
            "gdn_lens": list(DEFAULT_GDN_LENS),
            "moe_mode": "a16_expert_mlp",
            "expert_mlp_lens": list(DEFAULT_EXPERT_MLP_LENS),
            "expert_mlp_2x_lens": list(DEFAULT_EXPERT_MLP_2X_LENS),
            "fa_configs": [list(c) for c in DEFAULT_FA_CONFIGS],
            "qsa_score_configs": [list(c) for c in DEFAULT_QSA_SCORE_CONFIGS],
            "conv_layout": "1x4x8192",
            "moe_split": 1,
        })
    if shift_stage:
        manifest.update({
            "shift_stage": True,
            "expert_mlp_4x_lens": list(DEFAULT_EXPERT_MLP_4X_LENS),
            "expert_mlp_packed_scales": True,
            "qsa_bf16_io": True,
            "qsa_score_bf16_out": True,
            "qsa_group_q1_stage": True,
            "qsa_kv_gather": True,
            "qsa_kv_gather_arch_groups": list(DEFAULT_QSA_KV_GATHER_ARCH_GROUPS),
            "qsa_kv_gather_counts": list(DEFAULT_QSA_KV_GATHER_COUNTS),
            "pf_row_gather_lens": list(DEFAULT_PF_ROW_GATHER_LENS),
        })
    if _group_index(shift_stage, cpu_ple):
        manifest["qsa_select_layout"] = "group_index_v1"
    if cpu_ple:
        manifest.update({
            "ple_file": "ple_w4.bin",
            "embed_layout": embed_layout,
            "embed_file": "embed_bf16.bin" if embed_layout == "cpu_bf16" else "embed_w8.bin",
            "rope_layout": rope_layout,
        })
    (out_dir / "model-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    cv.copy_config(ckpt, out_dir, CONFIG_FILES)
    return final_model


def build_all(ckpt: Path, out_dir: Path, *, chip="cv84x6", capacity=2304, windows=None,
              grid=DEFAULT_GRID, prebuilt_dir=None, ple_bits=4, fit_ple_scale=True,
              embedding_bits=8, lm_quantize="BF16", embed_layout="cpu_bf16",
              only_mlir=False, model_name="model.bmodel",
              cpu_ple=False, batched_prefill=False, shift_stage=False, prefill_lens=DEFAULT_PREFILL_LENS):
    if shift_stage:
        batched_prefill = True
    out_dir.mkdir(parents=True, exist_ok=True)
    windows = stage_windows(capacity) if windows is None else windows
    cfg = json.loads((ckpt / "config.json").read_text())
    num_stages = len(cfg["text_config"]["layer_types"]) // 4
    if shift_stage:
        build_shift_head(ckpt, out_dir, prefill_lens=prefill_lens, chip=chip, only_mlir=only_mlir)
        for s in range(num_stages - 1):
            build_shift_stage(s, ckpt, out_dir, windows=windows, prefill_lens=prefill_lens,
                              chip=chip, only_mlir=only_mlir)
        build_shift_tail(ckpt, out_dir, windows=windows, prefill_lens=prefill_lens,
                         chip=chip, only_mlir=only_mlir)
    else:
        for s in range(num_stages):
            if batched_prefill:
                build_stage_batched(s, ckpt, out_dir, windows=windows, prefill_lens=prefill_lens,
                                    chip=chip, only_mlir=only_mlir)
            else:
                build_stage(s, ckpt, out_dir, windows=windows, chip=chip, only_mlir=only_mlir)
    if batched_prefill:
        build_pf_gdn(ckpt, out_dir, chip=chip, only_mlir=only_mlir)
        build_pf_hc_add(ckpt, out_dir, lens=prefill_lens, chip=chip, only_mlir=only_mlir)
        build_pf_fa(ckpt, out_dir, chip=chip, only_mlir=only_mlir)
        build_qsa_score(ckpt, out_dir, bf16_input=shift_stage, bf16_output=shift_stage, chip=chip, only_mlir=only_mlir)
        build_pf_expert_mlp(ckpt, out_dir, count=1, packed_scales=shift_stage, chip=chip, only_mlir=only_mlir)
        build_pf_expert_mlp(ckpt, out_dir, count=2, packed_scales=shift_stage, chip=chip, only_mlir=only_mlir)
    if shift_stage:
        build_qsa_kv_gather(ckpt, out_dir, chip=chip, only_mlir=only_mlir)
        build_pf_expert_mlp(ckpt, out_dir, count=4, packed_scales=True, chip=chip, only_mlir=only_mlir)
        build_pf_row_gather(ckpt, out_dir, chip=chip, only_mlir=only_mlir)
    build_lm_head(ckpt, out_dir, chip=chip, only_mlir=only_mlir, quantize=lm_quantize)
    if not cpu_ple:
        build_decode_prep(ckpt, out_dir, capacity=capacity, chip=chip, only_mlir=only_mlir)
    build_auxiliary_parts(ckpt, out_dir, capacity=capacity, grid=grid, chip=chip, prebuilt_dir=prebuilt_dir,
                          ple_bits=ple_bits, fit_ple_scale=fit_ple_scale, embedding_bits=embedding_bits,
                          only_mlir=only_mlir, cpu_ple=cpu_ple, embed_layout=embed_layout,
                          batched_prefill=batched_prefill, shift_stage=shift_stage)
    return out_dir if only_mlir else combine_all(out_dir, ckpt, capacity=capacity, grid=grid, windows=windows,
                                                 prebuilt_dir=prebuilt_dir, model_name=model_name, cpu_ple=cpu_ple,
                                                 embed_layout=embed_layout, batched_prefill=batched_prefill,
                                                 shift_stage=shift_stage, prefill_lens=prefill_lens,
                                                 lm_quantize=lm_quantize)


class Qwen4Fused4CoreConverter:
    """Standard llm_convert.py entry point for unified self-contained Qwen4 compilation."""

    def __init__(self, args, config, loader=None):
        self.args, self.config, self.loader = args, config, loader

    def validate(self):
        args = self.args
        if args.chip not in ("cv84x6", "bm1684x2"):
            raise ValueError(f"Qwen4 fused compilation requires cv84x6/bm1684x2, got {args.chip}")
        if args.num_device != 1 or args.batch != 1 or args.dynamic:
            raise ValueError("Qwen4 fused compilation requires single device and static batch=1")
        vc = getattr(self.config, "vision_config", None)
        if vc is not None and any(n <= 0 or n % (vc.patch_size * vc.spatial_merge_size) for n in args.max_shape):
            raise ValueError("max_shape must align to Qwen4 vision patch_size * spatial_merge_size")
        capacity = args.seq_length or DEFAULT_WINDOWS[-1]
        if capacity < self.config.text_config.indexer_budget:
            raise ValueError(f"seq_length ({capacity}) must be >= indexer_budget ({self.config.text_config.indexer_budget})")

    def run(self):
        with cv.target(cv.converter_cores(self.args)):
            return self._run()

    def _run(self):
        self.validate()
        args, vc = self.args, getattr(self.config, "vision_config", None)
        grid = tuple(n // vc.patch_size for n in reversed(args.max_shape)) if vc is not None else DEFAULT_GRID
        capacity = args.seq_length or DEFAULT_WINDOWS[-1]
        windows = stage_windows(capacity)
        return build_all(Path(args.model_path), Path(args.out_dir), chip=args.chip, capacity=capacity,
                         windows=windows, grid=grid, only_mlir=bool(getattr(args, "only_mlir", False)),
                         cpu_ple=bool(getattr(args, "cpu_ple", False)),
                         batched_prefill=bool(getattr(args, "batched_prefill", False)))


def validate_decode_inventory(info: str, names, *, manifest=None):
    """Reject changes in the static IO contract even with matching weight bytes."""
    import re

    nets = re.findall(r"^net \d+: \[([^\]]+)\] +([a-z]+)(.*?)(?=^net |\Z)", info, re.M | re.S)
    manifest = manifest or {}
    expected = shifted_network_count(manifest, batch=True)
    actual = {name for name, _, _ in nets}
    if (
        "host mem size: 0 " not in info
        or len(nets) != expected
        or len(actual) != expected
        or any(mode != "static" for _, mode, _ in nets)
    ):
        raise ValueError("unexpected batch model inventory or host memory")
    if manifest.get("qsa_select_layout") and (
        "qsa_select" in actual or "qwen4_qsa_kv_gather" not in actual
        or any("\naddr mode: 2\n" not in body for _, _, body in nets)
    ):
        raise ValueError("expected static IO_TAG group-index graphs")
    additions = {name: body for name, _, body in nets if name.startswith("qwen4_cb_")}
    if set(additions) != set(names) or len(additions) != 28:
        raise ValueError("incomplete Qwen4 batch graphs")
    for name, body in additions.items():
        if "\naddr mode: 2\n" not in body or re.findall(r"^stage \d+, core num: (\d+)", body, re.M) != [str(cv.num_core())]:
            raise ValueError(f"expected one {cv.num_core()}-core IO_TAG stage for {name}")


def build_decode_batches(
    ckpt: Path, out_dir: Path, volume: Path, addressed_dir: Path, model_name: str, chip: str,
    *, lm_quantize: str = "BF16", embed_layout: str = "cpu_bf16"
):
    """Incrementally extend a matching Tier-2 CPU-PLE volume using retained P1 graphs."""
    from llm.Qwen4BatchedPrefill import (
        _compile_tpu_io_tag_bmodel,
        build_batch_stage,
        decode_coefficients,
        render_decode_fa,
    )

    manifest = json.loads((volume.parent / "model-manifest.json").read_text())
    cv.check_base(manifest)
    # The original 141-network manifest did not record the LM precision.
    # The coefficient checks below still protect extensions of those volumes.
    lm_quantize = _lm_precision(lm_quantize)
    if _lm_precision(manifest.get("lm_head_quantize", lm_quantize)) != lm_quantize:
        raise ValueError("lm_head_quantize must match the base volume")
    manifest.update(num_core=cv.num_core(), lm_head_quantize=lm_quantize)
    if (
        manifest.get("model") != volume.name
        or manifest.get("network_count") != shifted_network_count(manifest)
        or manifest.get("windows") != list(DEFAULT_WINDOWS)
        or not manifest.get("shift_stage")
        or manifest.get("ple_layout") != "cpu_w4"
    ):
        raise ValueError("expected a shifted CPU-PLE model with a matching QSA layout")
    if out_dir.resolve() == volume.parent.resolve() or Path(model_name).name != model_name:
        raise ValueError("use a separate output directory and a model filename")
    coeffs = decode_coefficients(volume)
    work = out_dir / "decode_batches"
    work.mkdir(parents=True, exist_ok=True)
    parts = []
    for stage in ["shift_head", *(f"shift_stage_{i}" for i in range(9)), "shift_tail"]:
        sub = addressed_dir / stage / ("dec" if stage == "shift_head" else "w64")
        (final,) = sub.glob("*final.mlir")
        parts.extend(build_batch_stage(volume, coeffs["qwen4_" + stage], final, work / stage))
    for b in (2, 4):
        parts.append(build_lm_head(ckpt, work, batch=b, chip=chip, quantize=lm_quantize))
    for win in DEFAULT_WINDOWS:
        name = f"qwen4_cb_fa_{win}"
        sub = work / name
        sub.mkdir(exist_ok=True)
        mlir, bm = sub / (name + ".mlir"), sub / (name + ".bmodel")
        mlir.write_text(render_decode_fa(win, resolve_chip(chip)))
        _compile_tpu_io_tag_bmodel(mlir, bm, sub, True)
        parts.append(bm)
    combined = out_dir / model_name
    combine_extension(volume, parts, combined)
    actual = decode_coefficients(combined)
    for path in parts[:24]:
        alias = path.stem.replace("qwen4_cb_", "qwen4_").rsplit("_b", 1)[0]
        if actual[path.stem] != actual[alias]:
            raise ValueError(f"coefficient duplication in {path.stem}")
    info = subprocess.check_output(["model_tool", "--info", str(combined)], text=True)
    cv.verify_core_counts(info, legacy_vision=True)
    validate_decode_inventory(info, [part.stem for part in parts], manifest=manifest)
    (out_dir / "model.info").write_text(info)
    shutil.copytree(volume.parent / "config", out_dir / "config", dirs_exist_ok=True)
    shutil.copyfile(volume.parent / "ple_w4.bin", out_dir / "ple_w4.bin")
    emb_file = "embed_bf16.bin" if embed_layout == "cpu_bf16" else "embed_w8.bin"
    if (volume.parent / emb_file).is_file():
        shutil.copyfile(volume.parent / emb_file, out_dir / emb_file)
    elif embed_layout == "cpu_bf16":
        export_embed_bf16_bin(ckpt, out_dir / emb_file)
    else:
        export_embed_w8_bin(ckpt, out_dir / emb_file)
    if (volume.parent / "ple_trans_v1.bin").is_file():
        shutil.copyfile(volume.parent / "ple_trans_v1.bin", out_dir / "ple_trans_v1.bin")
    manifest.update(model=model_name, network_count=shifted_network_count(manifest, batch=True),
                    decode_batches=[1, 2, 4],
                    embed_layout=embed_layout, embed_file=emb_file)
    (out_dir / "model-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return combined


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model_path", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--batch-base", type=Path, help="Extend this Tier-2 Qwen4 BModel for B=2,4")
    ap.add_argument("--addressed-dir", type=Path, help="Matching retained shift_head and shift_stage directories")
    ap.add_argument("--chip", default="cv84x6")
    ap.add_argument("--capacity", type=int, default=DEFAULT_WINDOWS[-1])
    ap.add_argument("--model_name", default="model.bmodel", help="Output combined .bmodel filename")
    ap.add_argument("--prebuilt_dir", type=Path, action="append", default=None, help="Optional cache directory of prebuilt .bmodel parts (repeatable)")
    ap.add_argument("--only_mlir", action="store_true")
    ap.add_argument("--cpu-ple", "--cpu_ple", "--hybrid-cpu", "--hybrid_cpu", dest="cpu_ple", action="store_true",
                    help="Export 51-net slim BModel + standalone CPU ple_w4.bin and embed_bf16.bin")
    ap.add_argument("--lm-quantize", "--lm_quantize", dest="lm_quantize", choices=("BF16", "W8BF16", "W4BF16"),
                    default="BF16", help="Quantization mode for lm_head (default: native BF16)")
    ap.add_argument("--embed-layout", "--embed_layout", dest="embed_layout", choices=("cpu_bf16", "cpu_w8"),
                    default="cpu_bf16", help="External CPU embedding table layout (default: cpu_bf16)")
    ap.add_argument("--batched-prefill", "--batched_prefill", dest="batched_prefill", action="store_true",
                    help="Bundle zero-duplication per-layer batched prefill graphs (L=4/16/64/256/512/1024/2048) with fused Decode")
    ap.add_argument("--shift-stage", "--shift_stage", dest="shift_stage", action="store_true",
                    help="Build P1 half-layer shifted 1-Pass QSA Decode stages + BF16 QSA + TPU Gather + 4x packed MoE")
    ap.add_argument("--prefill_lens", default=",".join(str(x) for x in DEFAULT_PREFILL_LENS),
                    help="Comma-separated batched prefill chunk lengths (multiples of 4)")
    ap.add_argument("--stage", type=int, default=None)
    ap.add_argument("--shift_stage_idx", type=int, default=None)
    ap.add_argument("--ple_quad", type=int, default=None)
    for flag in ("shift_head", "shift_tail", "lm_head", "decode_prep", "token_embedding", "controls", "text_positions",
                 "ple", "ple_w4_bin", "embed_bf16_bin", "embed_w8_bin", "qsa", "qsa_select", "qsa_score", "qsa_kv_gather", "vision",
                 "pf_gdn", "pf_hc_add", "pf_fa", "pf_expert_mlp", "pf_row_gather", "combine"):
        ap.add_argument(f"--{flag}", action="store_true")
    cv.add_core_argument(ap)
    args = ap.parse_args()
    with cv.target(args.num_core):

        args.out_dir.mkdir(parents=True, exist_ok=True)
        if args.batch_base:
            if not args.addressed_dir:
                ap.error("--batch-base requires --addressed-dir")
            return build_decode_batches(args.model_path, args.out_dir, args.batch_base,
                                        args.addressed_dir, args.model_name, args.chip,
                                        lm_quantize=args.lm_quantize, embed_layout=args.embed_layout)
        windows = stage_windows(args.capacity)
        prefill_lens = tuple(int(x) for x in args.prefill_lens.split(",") if x.strip())
        if args.shift_head:
            build_shift_head(args.model_path, args.out_dir, prefill_lens=prefill_lens, chip=args.chip, only_mlir=args.only_mlir)
        elif args.shift_stage_idx is not None:
            build_shift_stage(args.shift_stage_idx, args.model_path, args.out_dir, windows=windows,
                              prefill_lens=prefill_lens, chip=args.chip, only_mlir=args.only_mlir)
        elif args.shift_tail:
            build_shift_tail(args.model_path, args.out_dir, windows=windows, prefill_lens=prefill_lens,
                             chip=args.chip, only_mlir=args.only_mlir)
        elif args.stage is not None:
            if args.batched_prefill:
                build_stage_batched(args.stage, args.model_path, args.out_dir, windows=windows,
                                    prefill_lens=prefill_lens, chip=args.chip, only_mlir=args.only_mlir)
            else:
                build_stage(args.stage, args.model_path, args.out_dir, windows=windows, chip=args.chip, only_mlir=args.only_mlir)
        elif args.pf_gdn:
            build_pf_gdn(args.model_path, args.out_dir, chip=args.chip, only_mlir=args.only_mlir)
        elif args.pf_hc_add:
            build_pf_hc_add(args.model_path, args.out_dir, lens=prefill_lens, chip=args.chip, only_mlir=args.only_mlir)
        elif args.pf_fa:
            build_pf_fa(args.model_path, args.out_dir, chip=args.chip, only_mlir=args.only_mlir)
        elif args.pf_expert_mlp:
            build_pf_expert_mlp(args.model_path, args.out_dir, count=1, packed_scales=args.shift_stage, chip=args.chip, only_mlir=args.only_mlir)
            build_pf_expert_mlp(args.model_path, args.out_dir, count=2, packed_scales=args.shift_stage, chip=args.chip, only_mlir=args.only_mlir)
            if args.shift_stage:
                build_pf_expert_mlp(args.model_path, args.out_dir, count=4, packed_scales=True, chip=args.chip, only_mlir=args.only_mlir)
        elif args.pf_row_gather:
            build_pf_row_gather(args.model_path, args.out_dir, chip=args.chip, only_mlir=args.only_mlir)
        elif args.qsa_kv_gather:
            build_qsa_kv_gather(args.model_path, args.out_dir, chip=args.chip, only_mlir=args.only_mlir)
        elif args.qsa_score:
            build_qsa_score(args.model_path, args.out_dir, bf16_input=args.shift_stage, bf16_output=args.shift_stage, chip=args.chip, only_mlir=args.only_mlir)
        elif args.ple_quad is not None:
            export_ple_quad(args.model_path, args.ple_quad, args.out_dir, chip=args.chip, only_mlir=args.only_mlir)
        elif args.ple_w4_bin:
            export_ple_w4_bin(args.model_path, args.out_dir / "ple_w4.bin")
        elif args.embed_bf16_bin:
            export_embed_bf16_bin(args.model_path, args.out_dir / "embed_bf16.bin")
        elif args.embed_w8_bin:
            export_embed_w8_bin(args.model_path, args.out_dir / "embed_w8.bin")
        elif args.lm_head:
            build_lm_head(args.model_path, args.out_dir, chip=args.chip, only_mlir=args.only_mlir,
                          quantize=args.lm_quantize)
        elif args.decode_prep:
            build_decode_prep(args.model_path, args.out_dir, capacity=args.capacity, chip=args.chip, only_mlir=args.only_mlir)
        elif args.token_embedding:
            export_token_embedding(args.model_path, args.out_dir, chip=args.chip, only_mlir=args.only_mlir)
        elif args.text_positions:
            export_text_positions(args.model_path, args.out_dir, capacity=args.capacity, chip=args.chip, only_mlir=args.only_mlir)
        elif args.controls:
            export_text_positions(args.model_path, args.out_dir, capacity=args.capacity, chip=args.chip, only_mlir=args.only_mlir)
            export_vision_normalize(args.model_path, args.out_dir, chip=args.chip, only_mlir=args.only_mlir)
            export_vision_positions(args.model_path, args.out_dir, chip=args.chip, only_mlir=args.only_mlir)
        elif args.ple:
            export_ple_ids(args.model_path, args.out_dir, chip=args.chip, only_mlir=args.only_mlir)
            for q in range(4):
                export_ple_quad(args.model_path, q, args.out_dir, chip=args.chip, only_mlir=args.only_mlir)
        elif args.qsa_select:
            export_qsa_select(args.model_path, args.out_dir, capacity=args.capacity, chip=args.chip, only_mlir=args.only_mlir)
        elif args.qsa:
            cfg = json.loads((args.model_path / "config.json").read_text())
            for lid, kind in enumerate(cfg["text_config"]["layer_types"]):
                if kind == "full_attention":
                    if args.batched_prefill or args.shift_stage:
                        build_qsa_group_batched(args.model_path, lid, args.out_dir, bf16_io=args.shift_stage, emit_q1=args.shift_stage, chip=args.chip, only_mlir=args.only_mlir)
                    else:
                        export_qsa_group(args.model_path, lid, args.out_dir, chip=args.chip, only_mlir=args.only_mlir)
            if args.batched_prefill or args.shift_stage:
                build_qsa_score(args.model_path, args.out_dir, bf16_input=args.shift_stage, bf16_output=args.shift_stage, chip=args.chip, only_mlir=args.only_mlir)
            if args.shift_stage:
                build_qsa_kv_gather(args.model_path, args.out_dir, chip=args.chip, only_mlir=args.only_mlir)
            if not _group_index(args.shift_stage, args.cpu_ple):
                export_qsa_select(args.model_path, args.out_dir, capacity=args.capacity,
                                  chip=args.chip, only_mlir=args.only_mlir)
        elif args.vision:
            vc = SimpleNamespace(**json.loads((args.model_path / "config.json").read_text())["vision_config"])
            reader = SafetensorsReader(args.model_path)
            for st in ["stem", *[str(i) for i in range(vc.depth)], "merger"]:
                export_vision_stage(vc, reader, st, DEFAULT_GRID, args.out_dir, cores=cv.num_core(), only_mlir=args.only_mlir, chip=args.chip)
        elif args.combine:
            combine_all(args.out_dir, args.model_path, capacity=args.capacity, windows=windows,
                        prebuilt_dir=args.prebuilt_dir, model_name=args.model_name, cpu_ple=args.cpu_ple,
                        embed_layout=args.embed_layout, batched_prefill=args.batched_prefill,
                        shift_stage=args.shift_stage, prefill_lens=prefill_lens, lm_quantize=args.lm_quantize)
        else:
            build_all(args.model_path, args.out_dir, chip=args.chip, capacity=args.capacity,
                      windows=windows, prebuilt_dir=args.prebuilt_dir, lm_quantize=args.lm_quantize,
                      embed_layout=args.embed_layout, only_mlir=args.only_mlir,
                      model_name=args.model_name, cpu_ple=args.cpu_ple,
                      batched_prefill=args.batched_prefill, shift_stage=args.shift_stage, prefill_lens=prefill_lens)


if __name__ == "__main__":
    main()
