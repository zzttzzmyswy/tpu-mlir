"""Compile Qwen4-35B-A3B into 4-core static 4-layer fused stages + W8 lm_head + single BModel."""
import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

import tpu_mlir  # noqa: F401 - initializes libppl_host.so
from mlir.ir import Location, StringAttr
import mlir.dialects.top as top
from transform.MLIRImporter import MLIRImporter, Platform
from utils.tpu_info import get_tpu_info

loc = Location.name
DEFAULT_WINDOWS = (64, 128, 512, 2304)


class SafetensorsReader:
    def __init__(self, ckpt: Path):
        self.ckpt = Path(ckpt)
        self.wmap = json.loads((self.ckpt / "model.safetensors.index.json").read_text())["weight_map"]
        self._handles = {}

    def pt(self, key: str) -> torch.Tensor:
        fn = self.wmap[key]
        if fn not in self._handles:
            self._handles[fn] = safe_open(str(self.ckpt / fn), framework="pt", device="cpu")
        return self._handles[fn].get_tensor(key)

    def f32(self, key: str) -> np.ndarray:
        return self.pt(key).float().numpy()


def pack_expert_w4(w: torch.Tensor):
    grouped = w.float().reshape(w.shape[0], -1, 128)
    scales = (grouped.abs().amax(-1) / 7.0).half().float()
    codes = (grouped / scales.clamp_min(1e-20).unsqueeze(-1)).round().clamp(-7, 7)
    codes = (codes.reshape_as(w).to(torch.int16) + 8).byte()
    packed = codes[:, ::2] | (codes[:, 1::2] << 4)
    return packed.numpy(), scales.numpy()


def add_expert_weights(wd: dict, r: SafetensorsReader, prefix: str, p: str, ne: int, hidden: int, inter: int, lanes: int):
    gu = r.pt(prefix + "mlp.experts.gate_up_proj")
    dn = r.pt(prefix + "mlp.experts.down_proj")
    for proj, od, idim in [("gate", inter, hidden), ("up", inter, hidden), ("down", hidden, inter)]:
        packed = np.empty((ne, od, idim // 2), dtype=np.uint8)
        scales = np.empty((ne, od, idim // 128), dtype=np.float32)
        for e in range(ne):
            if proj == "gate":
                mat = gu[e, :inter, :]
            elif proj == "up":
                mat = gu[e, inter:2 * inter, :]
            else:
                mat = dn[e, :, :inter]
            packed[e], scales[e] = pack_expert_w4(mat)
        zeros = np.full((ne, od, idim // 256), 0x88, dtype=np.uint8)
        if proj == "down":
            scales = np.ascontiguousarray(scales.transpose(0, 2, 1))
            zeros = np.ascontiguousarray(zeros.transpose(0, 2, 1))
        else:
            def reorder(x):
                return np.ascontiguousarray(
                    x.reshape(ne, -1, lanes, x.shape[-1]).transpose(0, 2, 1, 3).reshape(ne, lanes, -1)
                )
            scales, zeros = reorder(scales), reorder(zeros)
        b = f"{p}exp_s0_{proj}"
        wd[b + ".qweight"], wd[b + ".scales"], wd[b + ".qzeros"] = packed, scales, zeros


def add_hc_weights(wd: dict, r: SafetensorsReader, prefix: str, tag: str, hc: int, hidden: int):
    wd[f"{tag}.ones"] = np.ones((hidden,), dtype=np.float32)
    wd[f"{tag}.hc_norm_scale"] = (1.0 + r.f32(prefix + "hc_norm.weight")).reshape(1, 1, -1)
    wd[f"{tag}.down.weight"] = np.ascontiguousarray((r.f32(prefix + "input_mix_weight_down.weight") / hc).T)
    wd[f"{tag}.up.weight"] = np.ascontiguousarray(r.f32(prefix + "input_mix_weight_up.weight").T)
    wd[f"{tag}.inject.weight"] = np.ascontiguousarray((r.f32(prefix + "block_inject_weight.weight") / hc).T)


def add_ple_weights(wd: dict, r: SafetensorsReader, prefix: str, p: str, hidden: int):
    wd[f"{p}ple.ones"] = np.ones((hidden,), dtype=np.float32)
    wd[f"{p}ple.key_proj.weight"] = np.ascontiguousarray(r.f32(prefix + "ple.key_proj.weight").T)
    wd[f"{p}ple.value_proj.weight"] = np.ascontiguousarray(r.f32(prefix + "ple.value_proj.weight").T)
    wd[f"{p}ple.norm_key_scale"] = (1.0 + r.f32(prefix + "ple.norm_key.weight")).reshape(1, 1, -1)
    wd[f"{p}ple.norm_query_scale"] = (1.0 + r.f32(prefix + "ple.norm_query.weight")).reshape(1, 1, -1)
    wd[f"{p}ple.norm_conv_scale"] = (1.0 + r.f32(prefix + "ple.norm_conv.weight")).reshape(1, 1, -1)
    wd[f"{p}ple.conv1d.weight"] = np.ascontiguousarray(r.f32(prefix + "ple.conv1d.weight").reshape(1, -1, 4))


def add_fused_moe_weights(wd: dict, r: SafetensorsReader, prefix: str, p: str, ne: int, hidden: int, inter: int, lanes: int):
    wd[f"{p}shared_gate.weight"] = np.ascontiguousarray(r.f32(prefix + "mlp.shared_expert_gate.weight").T)
    se_g = r.f32(prefix + "mlp.shared_expert.gate_proj.weight")
    se_u = r.f32(prefix + "mlp.shared_expert.up_proj.weight")
    wd[f"{p}se_gu.weight"] = np.ascontiguousarray(np.concatenate([se_g, se_u], axis=0).T)
    wd[f"{p}se_down.weight"] = np.ascontiguousarray(r.f32(prefix + "mlp.shared_expert.down_proj.weight").T)
    wd[f"{p}router.weight"] = np.ascontiguousarray(r.f32(prefix + "mlp.gate.weight").T)
    add_expert_weights(wd, r, prefix, p, ne, hidden, inter, lanes)


def add_lin_layer_weights(wd: dict, r: SafetensorsReader, lid: int, cfg: dict, lanes: int, has_ple: bool):
    tc = cfg["text_config"]
    hidden, hc = tc["hidden_size"], tc["hc_count"]
    ne, mi = tc["num_experts"], tc["moe_intermediate_size"]
    prefix = f"model.language_model.layers.{lid}."
    p = f"L{lid}."
    if has_ple:
        add_ple_weights(wd, r, prefix, p, hidden)
    add_hc_weights(wd, r, prefix + "attn_hyper_connection.", f"{p}attn_hc", hc, hidden)
    w_qkv = r.f32(prefix + "linear_attn.in_proj_qkv.weight")
    w_z = r.f32(prefix + "linear_attn.in_proj_z.weight")
    wd[f"{p}in_proj_qkvz.weight"] = np.ascontiguousarray(np.concatenate([w_qkv, w_z], axis=0).T)
    wd[f"{p}in_proj_a.weight"] = np.ascontiguousarray(r.f32(prefix + "linear_attn.in_proj_a.weight").T)
    wd[f"{p}in_proj_a.bias"] = r.f32(prefix + "linear_attn.dt_bias").reshape(1, 1, -1)
    wd[f"{p}in_proj_b.weight"] = np.ascontiguousarray(r.f32(prefix + "linear_attn.in_proj_b.weight").T)
    wd[f"{p}conv1d.weight"] = np.ascontiguousarray(
        r.f32(prefix + "linear_attn.conv1d.weight").reshape(1, -1, tc["linear_conv_kernel_dim"])
    )
    wd[f"{p}A_log.weight"] = (-np.exp(r.f32(prefix + "linear_attn.A_log"))).reshape(1, 1, -1).astype(np.float32)
    wd[f"{p}linear_norm.weight"] = r.f32(prefix + "linear_attn.norm.weight")
    wd[f"{p}out_proj.weight"] = np.ascontiguousarray(r.f32(prefix + "linear_attn.out_proj.weight").T)
    add_hc_weights(wd, r, prefix + "mlp_hyper_connection.", f"{p}mlp_hc", hc, hidden)
    add_fused_moe_weights(wd, r, prefix, p, ne, hidden, mi, lanes)


def add_attn_layer_weights(wd: dict, r: SafetensorsReader, lid: int, cfg: dict, lanes: int):
    tc = cfg["text_config"]
    hidden, hc = tc["hidden_size"], tc["hc_count"]
    ne, mi = tc["num_experts"], tc["moe_intermediate_size"]
    prefix = f"model.language_model.layers.{lid}."
    p = f"L{lid}."
    add_hc_weights(wd, r, prefix + "attn_hyper_connection.", f"{p}attn_hc", hc, hidden)
    wd[f"{p}q_proj.weight"] = np.ascontiguousarray(r.f32(prefix + "self_attn.q_proj.weight").T)
    w_k = r.f32(prefix + "self_attn.k_proj.weight")
    w_v = r.f32(prefix + "self_attn.v_proj.weight")
    wd[f"{p}kv_proj.weight"] = np.ascontiguousarray(np.concatenate([w_k, w_v], axis=0).T)
    wd[f"{p}q_norm.weight"] = (1.0 + r.f32(prefix + "self_attn.q_norm.weight")).astype(np.float32)
    wd[f"{p}k_norm.weight"] = (1.0 + r.f32(prefix + "self_attn.k_norm.weight")).astype(np.float32)
    wd[f"{p}o_proj.weight"] = np.ascontiguousarray(r.f32(prefix + "self_attn.o_proj.weight").T)
    add_hc_weights(wd, r, prefix + "mlp_hyper_connection.", f"{p}mlp_hc", hc, hidden)
    add_fused_moe_weights(wd, r, prefix, p, ne, hidden, mi, lanes)


def emit_group_norm(m, tag, x, ones_name, scale_name, hc, hidden, eps):
    T, ip = m.get_tensor_type, m.insert_point
    tot = hc * hidden
    r4 = top.ReshapeOp(T([1, 1, hc, hidden]), x, shape=[1, -1, hc, hidden], loc=loc(f"{tag}.r4"), ip=ip).output
    n4 = top.RMSNormOp(T([1, 1, hc, hidden]), r4, m.create_weight_op(ones_name, [hidden]), eps=eps, loc=loc(f"{tag}.rmsnorm"), ip=ip).output
    nf = top.ReshapeOp(T([1, 1, tot]), n4, shape=[1, -1, tot], loc=loc(f"{tag}.nf"), ip=ip).output
    return top.MulOp(T([1, 1, tot]), [nf, m.create_weight_op(scale_name, [1, 1, tot])], loc=loc(f"{tag}.nmul"), ip=ip).output


def emit_hc(m, tag, res_op, hc, hidden, hc_lr, eps):
    T, ip = m.get_tensor_type, m.insert_point
    tot = hc * hidden
    x = emit_group_norm(m, tag, res_op, f"{tag}.ones", f"{tag}.hc_norm_scale", hc, hidden, eps)
    d = top.SiLUOp(
        T([1, 1, hc_lr]),
        top.MatMulOp(T([1, 1, hc_lr]), x, m.create_weight_op(f"{tag}.down.weight", [tot, hc_lr]), m.none_op, loc=loc(f"{tag}.down"), ip=ip).output,
        loc=loc(f"{tag}.silu"), ip=ip,
    ).output
    g = top.SigmoidOp(
        T([1, 1, tot]),
        top.MatMulOp(T([1, 1, tot]), d, m.create_weight_op(f"{tag}.up.weight", [hc_lr, tot]), m.none_op, loc=loc(f"{tag}.up"), ip=ip).output,
        loc=loc(f"{tag}.gsig"), ip=ip,
    ).output
    g4 = top.ReshapeOp(
        T([1, 1, hc, hidden]),
        top.MulOp(T([1, 1, tot]), [x, g], loc=loc(f"{tag}.gated"), ip=ip).output,
        shape=[1, -1, hc, hidden], loc=loc(f"{tag}.g4"), ip=ip,
    ).output
    mixed = top.ReduceOp(T([1, 1, hidden]), g4, axes=[2], keepdims=False, mode=StringAttr.get("ReduceMean"), loc=loc(f"{tag}.mixed"), ip=ip).output
    inj = top.MulConstOp(
        T([1, 1, hc]),
        top.SigmoidOp(
            T([1, 1, hc]),
            top.MatMulOp(T([1, 1, hc]), x, m.create_weight_op(f"{tag}.inject.weight", [tot, hc]), m.none_op, loc=loc(f"{tag}.inject_mm"), ip=ip).output,
            loc=loc(f"{tag}.inject_sig"), ip=ip,
        ).output,
        const_val=2.0, loc=loc(f"{tag}.inject"), ip=ip,
    ).output
    return mixed, inj


def emit_hc_add(m, tag, res_op, out_op, inj_op, hidden, hc):
    T, ip = m.get_tensor_type, m.insert_point
    tot = hc * hidden
    i4 = top.ReshapeOp(T([1, 1, hc, 1]), inj_op, shape=[1, -1, hc, 1], loc=loc(f"{tag}.i4"), ip=ip).output
    o4 = top.ReshapeOp(T([1, 1, 1, hidden]), out_op, shape=[1, -1, 1, hidden], loc=loc(f"{tag}.o4"), ip=ip).output
    u = top.ReshapeOp(
        T([1, 1, tot]),
        top.MulOp(T([1, 1, hc, hidden]), [i4, o4], loc=loc(f"{tag}.u4"), ip=ip).output,
        shape=[1, -1, tot], loc=loc(f"{tag}.u"), ip=ip,
    ).output
    return top.AddOp(T([1, 1, tot]), [res_op, u], loc=loc(f"{tag}.res_add"), ip=ip).output


def emit_ple(m, p, res_op, ple_emb, ple_hist, cfg):
    tc = cfg["text_config"]
    hidden, hc, eps = tc["hidden_size"], tc["hc_count"], tc["rms_norm_eps"]
    ple_dim, tot = tc["ple_embed_dim"], hc * hidden
    T, ip = m.get_tensor_type, m.insert_point
    tag = f"{p}ple"
    keys_raw = top.MatMulOp(T([1, 1, tot]), ple_emb, m.create_weight_op(f"{tag}.key_proj.weight", [ple_dim, tot]), m.none_op, loc=loc(f"{tag}.key_proj"), ip=ip).output
    keys = emit_group_norm(m, f"{tag}.nk", keys_raw, f"{tag}.ones", f"{tag}.norm_key_scale", hc, hidden, eps)
    q = emit_group_norm(m, f"{tag}.nq", res_op, f"{tag}.ones", f"{tag}.norm_query_scale", hc, hidden, eps)
    kq4 = top.ReshapeOp(T([1, 1, hc, hidden]), top.MulOp(T([1, 1, tot]), [keys, q], loc=loc(f"{tag}.kq"), ip=ip).output, shape=[1, 1, hc, hidden], loc=loc(f"{tag}.kq4"), ip=ip).output
    scores = top.MulConstOp(
        T([1, 1, hc]),
        top.ReduceOp(T([1, 1, hc]), kq4, axes=[3], keepdims=False, mode=StringAttr.get("ReduceSum"), loc=loc(f"{tag}.ssum"), ip=ip).output,
        const_val=1.0 / math.sqrt(hidden), loc=loc(f"{tag}.sscale"), ip=ip,
    ).output
    abs_s = top.AbsOp(T([1, 1, hc]), scores, loc=loc(f"{tag}.abs"), ip=ip).output
    clamped = top.ClipOp(T([1, 1, hc]), abs_s, min=1e-6, max=1e6, loc=loc(f"{tag}.clip"), ip=ip).output
    sq = top.SqrtOp(T([1, 1, hc]), clamped, loc=loc(f"{tag}.sqrt"), ip=ip).output
    ssqrt = top.DivOp(T([1, 1, hc]), [scores, sq], loc=loc(f"{tag}.ssqrt"), ip=ip).output
    gate = top.SigmoidOp(T([1, 1, hc]), ssqrt, loc=loc(f"{tag}.gate"), ip=ip).output
    vp = top.MatMulOp(T([1, 1, hidden]), ple_emb, m.create_weight_op(f"{tag}.value_proj.weight", [ple_dim, hidden]), m.none_op, loc=loc(f"{tag}.value_proj"), ip=ip).output
    g4 = top.ReshapeOp(T([1, 1, hc, 1]), gate, shape=[1, 1, hc, 1], loc=loc(f"{tag}.g4"), ip=ip).output
    v4 = top.ReshapeOp(T([1, 1, 1, hidden]), vp, shape=[1, 1, 1, hidden], loc=loc(f"{tag}.v4"), ip=ip).output
    values = top.ReshapeOp(
        T([1, 1, tot]),
        top.MulOp(T([1, 1, hc, hidden]), [g4, v4], loc=loc(f"{tag}.gv"), ip=ip).output,
        shape=[1, 1, tot], loc=loc(f"{tag}.values"), ip=ip,
    ).output
    nc = emit_group_norm(m, f"{tag}.nc", values, f"{tag}.ones", f"{tag}.norm_conv_scale", hc, hidden, eps)
    nc_col = top.ReshapeOp(T([1, tot, 1]), nc, shape=[1, tot, 1], loc=loc(f"{tag}.nc_col"), ip=ip).output
    seq10 = top.ConcatOp(T([1, tot, 10]), [ple_hist, nc_col], axis=2, loc=loc(f"{tag}.seq10"), ip=ip).output
    hist_out = top.SliceOp(T([1, tot, 9]), seq10, m.none_op, m.none_op, m.none_op, offset=[0, 0, 1], steps=[1, 1, 1], ends=[1, tot, 10], loc=loc(f"{tag}.hist_out"), ip=ip).output
    taps = top.SliceOp(T([1, tot, 4]), seq10, m.none_op, m.none_op, m.none_op, offset=[0, 0, 0], steps=[1, 1, 3], ends=[1, tot, 10], loc=loc(f"{tag}.taps"), ip=ip).output
    cm = top.MulOp(T([1, tot, 4]), [taps, m.create_weight_op(f"{tag}.conv1d.weight", [1, tot, 4])], loc=loc(f"{tag}.cm"), ip=ip).output
    local = top.ReshapeOp(
        T([1, 1, tot]),
        top.SiLUOp(T([1, tot]), top.ReduceOp(T([1, tot]), cm, axes=[2], keepdims=False, mode=StringAttr.get("ReduceSum"), loc=loc(f"{tag}.csum"), ip=ip).output, loc=loc(f"{tag}.csilu"), ip=ip).output,
        shape=[1, 1, tot], loc=loc(f"{tag}.local"), ip=ip,
    ).output
    upd = top.AddOp(T([1, 1, tot]), [values, local], loc=loc(f"{tag}.upd"), ip=ip).output
    res_out = top.AddOp(T([1, 1, tot]), [res_op, upd], loc=loc(f"{tag}.res_out"), ip=ip).output
    return res_out, hist_out


def emit_fused_moe(m, p, mixed_op, hidden, si, mi, ne, top_k, lanes):
    T, ip = m.get_tensor_type, m.insert_point
    sg = top.SigmoidOp(T([1, 1, 1]), top.MatMulOp(T([1, 1, 1]), mixed_op, m.create_weight_op(f"{p}shared_gate.weight", [hidden, 1]), m.none_op, loc=loc(f"{p}shared_gate"), ip=ip).output, loc=loc(f"{p}sg_sig"), ip=ip).output
    se_gu = top.MatMulOp(T([1, 1, 2 * si]), mixed_op, m.create_weight_op(f"{p}se_gu.weight", [hidden, 2 * si]), m.none_op, loc=loc(f"{p}se_gu"), ip=ip).output
    se_g = top.SiLUOp(T([1, 1, si]), top.SliceOp(T([1, 1, si]), se_gu, m.none_op, m.none_op, m.none_op, offset=[0, 0, 0], steps=[1, 1, 1], ends=[1, 1, si], loc=loc(f"{p}se_gs"), ip=ip).output, loc=loc(f"{p}se_silu"), ip=ip).output
    se_u = top.SliceOp(T([1, 1, si]), se_gu, m.none_op, m.none_op, m.none_op, offset=[0, 0, si], steps=[1, 1, 1], ends=[1, 1, 2 * si], loc=loc(f"{p}se_us"), ip=ip).output
    se_d = top.MatMulOp(T([1, 1, hidden]), top.MulOp(T([1, 1, si]), [se_g, se_u], loc=loc(f"{p}se_mul"), ip=ip).output, m.create_weight_op(f"{p}se_down.weight", [si, hidden]), m.none_op, loc=loc(f"{p}se_down"), ip=ip).output
    shared_out = top.MulOp(T([1, 1, hidden]), [se_d, sg], loc=loc(f"{p}shared_out"), ip=ip).output
    logits = top.MatMulOp(T([1, 1, ne]), mixed_op, m.create_weight_op(f"{p}router.weight", [hidden, ne]), m.none_op, loc=loc(f"{p}router"), ip=ip).output
    probs = top.SoftmaxOp(T([1, 1, ne]), logits, axis=2, loc=loc(f"{p}router_sm"), ip=ip).output
    tk = top.TopKOp(T([1, 1, top_k]), T([1, 1, top_k]), probs, axis=2, K=top_k, use_hau=False, loc=loc(f"{p}router_topk"), ip=ip)
    scores, eids = tk.values, tk.indices
    b = f"{p}exp_s0"
    eout = top.MlpOp(
        T([1, top_k, hidden]), mixed_op,
        m.create_weight_op(f"{b}_gate.qweight", [ne, mi, hidden // 2], "UINT8"),
        m.create_weight_op(f"{b}_up.qweight", [ne, mi, hidden // 2], "UINT8"),
        m.create_weight_op(f"{b}_down.qweight", [ne, hidden, mi // 2], "UINT8"),
        m.none_op, m.none_op, m.none_op, eids,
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
    ssum = top.ReduceOp(T([1, 1, 1]), scores, axes=[2], keepdims=True, mode=StringAttr.get("ReduceSum"), loc=loc(f"{p}rsum"), ip=ip).output
    snorm = top.DivOp(T([1, 1, top_k]), [scores, ssum], loc=loc(f"{p}rdiv"), ip=ip).output
    s3 = top.ReshapeOp(T([1, top_k, 1]), snorm, shape=[-1, top_k, 1], loc=loc(f"{p}rs3"), ip=ip).output
    wexp = top.MulOp(T([1, top_k, hidden]), [eout, s3], loc=loc(f"{p}wexp"), ip=ip).output
    rsum = top.ReshapeOp(
        T([1, 1, hidden]),
        top.ReduceOp(T([1, hidden]), wexp, axes=[1], keepdims=False, mode=StringAttr.get("ReduceSum"), loc=loc(f"{p}ereduce"), ip=ip).output,
        shape=[1, -1, hidden], loc=loc(f"{p}eout"), ip=ip,
    ).output
    return top.AddOp(T([1, 1, hidden]), [shared_out, rsum], loc=loc(f"{p}moe_out"), ip=ip).output


def emit_lin_layer(m, lid, in0, in1, in2, cfg, lanes, ple_emb=None, ple_hist=None):
    tc = cfg["text_config"]
    hidden, hc, hc_lr, eps = tc["hidden_size"], tc["hc_count"], tc["hc_lowrank"], tc["rms_norm_eps"]
    kh, vh, hd = tc["linear_num_key_heads"], tc["linear_num_value_heads"], tc["linear_key_head_dim"]
    kdim, vdim = kh * hd, vh * hd
    cdim, ck = 2 * kdim + vdim, tc["linear_conv_kernel_dim"]
    scale = 1.0 / math.sqrt(hd)
    ne, top_k, si, mi = tc["num_experts"], tc["num_experts_per_tok"], tc["shared_expert_intermediate_size"], tc["moe_intermediate_size"]
    p = f"L{lid}."
    T, ip = m.get_tensor_type, m.insert_point

    ple_hist_out = None
    if ple_emb is not None:
        in0, ple_hist_out = emit_ple(m, p, in0, ple_emb, ple_hist, cfg)

    mixed, a_inj = emit_hc(m, f"{p}attn_hc", in0, hc, hidden, hc_lr, eps)
    qkvz = top.MatMulOp(T([1, 1, cdim + vdim]), mixed, m.create_weight_op(f"{p}in_proj_qkvz.weight", [hidden, cdim + vdim]), m.none_op, loc=loc(f"{p}in_proj_qkvz"), ip=ip).output
    qkv = top.SliceOp(T([1, 1, cdim]), qkvz, m.none_op, m.none_op, m.none_op, offset=[0, 0, 0], steps=[1, 1, 1], ends=[1, 1, cdim], loc=loc(f"{p}qkv_s"), ip=ip).output
    z = top.SliceOp(T([1, 1, vdim]), qkvz, m.none_op, m.none_op, m.none_op, offset=[0, 0, cdim], steps=[1, 1, 1], ends=[1, 1, cdim + vdim], loc=loc(f"{p}z_s"), ip=ip).output
    a = top.MatMulOp(T([1, 1, vh]), mixed, m.create_weight_op(f"{p}in_proj_a.weight", [hidden, vh]), m.create_weight_op(f"{p}in_proj_a.bias", [1, 1, vh]), loc=loc(f"{p}in_proj_a"), ip=ip).output
    b = top.MatMulOp(T([1, 1, vh]), mixed, m.create_weight_op(f"{p}in_proj_b.weight", [hidden, vh]), m.none_op, loc=loc(f"{p}in_proj_b"), ip=ip).output
    conv_new = top.ConcatSliceOp(T([1, cdim, ck]), in1, top.ReshapeOp(T([1, cdim, 1]), qkv, loc=loc(f"{p}qkv_r"), ip=ip).output, axis=2, loc=loc(f"{p}conv_concat"), ip=ip).output
    cr = top.SiLUOp(
        T([1, cdim]),
        top.ReduceOp(T([1, cdim]), top.MulOp(T([1, cdim, ck]), [conv_new, m.create_weight_op(f"{p}conv1d.weight", [1, cdim, ck])], loc=loc(f"{p}cm"), ip=ip).output, axes=[2], keepdims=False, mode=StringAttr.get("ReduceSum"), loc=loc(f"{p}csum"), ip=ip).output,
        loc=loc(f"{p}csilu"), ip=ip,
    ).output
    q = top.SliceOp(T([1, kdim]), cr, m.none_op, m.none_op, m.none_op, offset=[0, 0], steps=[1, 1], ends=[1, kdim], loc=loc(f"{p}qs"), ip=ip).output
    k = top.SliceOp(T([1, kdim]), cr, m.none_op, m.none_op, m.none_op, offset=[0, kdim], steps=[1, 1], ends=[1, 2 * kdim], loc=loc(f"{p}ks"), ip=ip).output
    v = top.SliceOp(T([1, vdim]), cr, m.none_op, m.none_op, m.none_op, offset=[0, 2 * kdim], steps=[1, 1], ends=[1, cdim], loc=loc(f"{p}vs"), ip=ip).output
    beta = top.SigmoidOp(T([1, 1, vh]), b, loc=loc(f"{p}bsig"), ip=ip).output
    g = top.MulOp(T([1, 1, vh]), [top.SoftplusOp(T([1, 1, vh]), a, loc=loc(f"{p}asp"), ip=ip).output, m.create_weight_op(f"{p}A_log.weight", [1, 1, vh])], loc=loc(f"{p}gmul"), ip=ip).output
    core = top.RecurrentGatedDeltaRuleOp(T([1, 1, vh, hd]), q, k, v, g, beta, in2, num_k_heads=kh, num_v_heads=vh, d=hd, use_qk_l2norm=True, scale=scale, loc=loc(f"{p}gdn_rec"), ip=ip).attn_out
    core = top.RMSNormOp(T([1, 1, vh, hd]), core, m.create_weight_op(f"{p}linear_norm.weight", [hd]), eps=eps, loc=loc(f"{p}gdn_norm"), ip=ip).output
    core = top.ReshapeOp(T([1, 1, vdim]), core, loc=loc(f"{p}gdn_flat"), ip=ip).output
    core = top.MulOp(T([1, 1, vdim]), [core, top.SigmoidOp(T([1, 1, vdim]), z, loc=loc(f"{p}zsig"), ip=ip).output], loc=loc(f"{p}ggate"), ip=ip).output
    o = top.MatMulOp(T([1, 1, hidden]), core, m.create_weight_op(f"{p}out_proj.weight", [vdim, hidden]), m.none_op, loc=loc(f"{p}out_proj"), ip=ip).output
    res = emit_hc_add(m, f"{p}attn_add", in0, o, a_inj, hidden, hc)
    mm, minj = emit_hc(m, f"{p}mlp_hc", res, hc, hidden, hc_lr, eps)
    moe = emit_fused_moe(m, p, mm, hidden, si, mi, ne, top_k, lanes)
    out_res = emit_hc_add(m, f"{p}mlp_add", res, moe, minj, hidden, hc)
    return out_res, conv_new, ple_hist_out


def emit_attn_layer(m, lid, in0, cos, sin, mask, hk, hv, kv_len, cfg, lanes):
    tc = cfg["text_config"]
    hidden, hc, hc_lr, eps = tc["hidden_size"], tc["hc_count"], tc["hc_lowrank"], tc["rms_norm_eps"]
    qh, kvh, hd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
    qdim, kvdim = qh * hd, kvh * hd
    rot_dim = int(hd * tc["rope_parameters"]["partial_rotary_factor"])
    ne, top_k, si, mi = tc["num_experts"], tc["num_experts_per_tok"], tc["shared_expert_intermediate_size"], tc["moe_intermediate_size"]
    p = f"L{lid}."
    T, ip = m.get_tensor_type, m.insert_point

    mixed, a_inj = emit_hc(m, f"{p}attn_hc", in0, hc, hidden, hc_lr, eps)
    qg = top.ReshapeOp(T([1, 1, qh, 2 * hd]), top.MatMulOp(T([1, 1, 2 * qdim]), mixed, m.create_weight_op(f"{p}q_proj.weight", [hidden, 2 * qdim]), m.none_op, loc=loc(f"{p}q_proj"), ip=ip).output, shape=[1, -1, qh, 2 * hd], loc=loc(f"{p}qg_r"), ip=ip).output
    q = top.SliceOp(T([1, 1, qh, hd]), qg, m.none_op, m.none_op, m.none_op, offset=[0, 0, 0, 0], steps=[1, 1, 1, 1], ends=[1, 1, qh, hd], loc=loc(f"{p}q_s"), ip=ip).output
    gate = top.SigmoidOp(T([1, 1, qh, hd]), top.SliceOp(T([1, 1, qh, hd]), qg, m.none_op, m.none_op, m.none_op, offset=[0, 0, 0, hd], steps=[1, 1, 1, 1], ends=[1, 1, qh, 2 * hd], loc=loc(f"{p}g_s"), ip=ip).output, loc=loc(f"{p}g_sig"), ip=ip).output
    kv = top.MatMulOp(T([1, 1, 2 * kvdim]), mixed, m.create_weight_op(f"{p}kv_proj.weight", [hidden, 2 * kvdim]), m.none_op, loc=loc(f"{p}kv_proj"), ip=ip).output
    k = top.ReshapeOp(T([1, 1, kvh, hd]), top.SliceOp(T([1, 1, kvdim]), kv, m.none_op, m.none_op, m.none_op, offset=[0, 0, 0], steps=[1, 1, 1], ends=[1, 1, kvdim], loc=loc(f"{p}k_s"), ip=ip).output, loc=loc(f"{p}k_r"), ip=ip).output
    v = top.ReshapeOp(T([1, 1, kvh, hd]), top.SliceOp(T([1, 1, kvdim]), kv, m.none_op, m.none_op, m.none_op, offset=[0, 0, kvdim], steps=[1, 1, 1], ends=[1, 1, 2 * kvdim], loc=loc(f"{p}v_s"), ip=ip).output, loc=loc(f"{p}v_cache"), ip=ip).output
    q = top.RMSNormOp(T([1, 1, qh, hd]), q, m.create_weight_op(f"{p}q_norm.weight", [hd]), eps=eps, loc=loc(f"{p}q_norm"), ip=ip).output
    k = top.RMSNormOp(T([1, 1, kvh, hd]), k, m.create_weight_op(f"{p}k_norm.weight", [hd]), eps=eps, loc=loc(f"{p}k_norm"), ip=ip).output
    q_rot = top.RopeOp(T([1, 1, qh, rot_dim]), top.SliceOp(T([1, 1, qh, rot_dim]), q, m.none_op, m.none_op, m.none_op, offset=[0, 0, 0, 0], steps=[1, 1, 1, 1], ends=[1, 1, qh, rot_dim], loc=loc(f"{p}qr"), ip=ip).output, sin, cos, rope_mode=StringAttr.get("contiguous_halves"), loc=loc(f"{p}q_rope"), ip=ip).output
    q_pass = top.SliceOp(T([1, 1, qh, hd - rot_dim]), q, m.none_op, m.none_op, m.none_op, offset=[0, 0, 0, rot_dim], steps=[1, 1, 1, 1], ends=[1, 1, qh, hd], loc=loc(f"{p}qp"), ip=ip).output
    q = top.ConcatOp(T([1, 1, qh, hd]), [q_rot, q_pass], axis=3, loc=loc(f"{p}q_cat"), ip=ip).output
    k_rot = top.RopeOp(T([1, 1, kvh, rot_dim]), top.SliceOp(T([1, 1, kvh, rot_dim]), k, m.none_op, m.none_op, m.none_op, offset=[0, 0, 0, 0], steps=[1, 1, 1, 1], ends=[1, 1, kvh, rot_dim], loc=loc(f"{p}kr"), ip=ip).output, sin, cos, rope_mode=StringAttr.get("contiguous_halves"), loc=loc(f"{p}k_rope"), ip=ip).output
    k_pass = top.SliceOp(T([1, 1, kvh, hd - rot_dim]), k, m.none_op, m.none_op, m.none_op, offset=[0, 0, 0, rot_dim], steps=[1, 1, 1, 1], ends=[1, 1, kvh, hd], loc=loc(f"{p}kp"), ip=ip).output
    k_cat = top.ConcatOp(T([1, 1, kvh, hd]), [k_rot, k_pass], axis=3, loc=loc(f"{p}k_cache"), ip=ip).output
    k_all = top.ReshapeOp(
        T([1, kv_len + 1, kvh, hd]),
        top.ConcatOp(T([1, kv_len + 1, kvdim]), [
            top.ReshapeOp(T([1, kv_len, kvdim]), hk, shape=[1, kv_len, kvdim], loc=loc(f"{p}hkf"), ip=ip).output,
            top.ReshapeOp(T([1, 1, kvdim]), k_cat, shape=[1, 1, kvdim], loc=loc(f"{p}knf"), ip=ip).output,
        ], axis=1, loc=loc(f"{p}kallf"), ip=ip).output,
        shape=[1, kv_len + 1, kvh, hd], loc=loc(f"{p}kall"), ip=ip,
    ).output
    v_all = top.ReshapeOp(
        T([1, kv_len + 1, kvh, hd]),
        top.ConcatOp(T([1, kv_len + 1, kvdim]), [
            top.ReshapeOp(T([1, kv_len, kvdim]), hv, shape=[1, kv_len, kvdim], loc=loc(f"{p}hvf"), ip=ip).output,
            top.ReshapeOp(T([1, 1, kvdim]), v, shape=[1, 1, kvdim], loc=loc(f"{p}vnf"), ip=ip).output,
        ], axis=1, loc=loc(f"{p}vallf"), ip=ip).output,
        shape=[1, kv_len + 1, kvh, hd], loc=loc(f"{p}vall"), ip=ip,
    ).output
    fa = top.FAttentionOp(T([1, 1, qdim]), q, k_all, v_all, mask, m.none_op, scale=hd**-0.5, batch=1, q_head=qh, kv_head=kvh, dim=hd, mq=1, mk=kv_len + 1, keep_dims=False, loc=loc(f"{p}fa"), ip=ip).output
    fa = top.MulOp(T([1, 1, qdim]), [fa, top.ReshapeOp(T([1, 1, qdim]), gate, shape=[1, -1, qdim], loc=loc(f"{p}gf"), ip=ip).output], loc=loc(f"{p}fag"), ip=ip).output
    o = top.MatMulOp(T([1, 1, hidden]), fa, m.create_weight_op(f"{p}o_proj.weight", [qdim, hidden]), m.none_op, loc=loc(f"{p}o_proj"), ip=ip).output
    res = emit_hc_add(m, f"{p}attn_add", in0, o, a_inj, hidden, hc)
    mm, minj = emit_hc(m, f"{p}mlp_hc", res, hc, hidden, hc_lr, eps)
    moe = emit_fused_moe(m, p, mm, hidden, si, mi, ne, top_k, lanes)
    out_res = emit_hc_add(m, f"{p}mlp_add", res, moe, minj, hidden, hc)
    return out_res, k_cat, v, mixed


def build_stage(stage_idx: int, ckpt: Path, out_dir: Path, windows=DEFAULT_WINDOWS, w8hc_stages=(0, 9), chip="bm1684x2"):
    cfg = json.loads((ckpt / "config.json").read_text())
    lanes = get_tpu_info(chip).npu_num
    r = SafetensorsReader(ckpt)
    sdir = out_dir / f"stage_{stage_idx}"
    sdir.mkdir(parents=True, exist_ok=True)
    net_name = f"qwen4_stage_{stage_idx}"
    final_bm = out_dir / f"{net_name}.bmodel"
    if final_bm.exists():
        print(f"[SKIP] {final_bm} already exists")
        return final_bm

    base = stage_idx * 4
    w8hc = stage_idx in w8hc_stages
    wd, q_lines = {}, []
    for offset in range(3):
        lid = base + offset
        has_ple = (lid == 1)
        add_lin_layer_weights(wd, r, lid, cfg, lanes, has_ple=has_ple)
        ops = [("attn_hc.inject_mm", "BF16"), ("in_proj_a", "BF16"), ("in_proj_b", "BF16"),
               ("mlp_hc.inject_mm", "BF16"), ("shared_gate", "BF16"), ("router", "BF16")]
        if w8hc:
            ops += [("attn_hc.down", "W8BF16"), ("attn_hc.up", "W8BF16"),
                    ("mlp_hc.down", "W8BF16"), ("mlp_hc.up", "W8BF16")]
        if has_ple:
            ops += [("ple.key_proj", "W8BF16"), ("ple.value_proj", "BF16")]
        for op, tp in ops:
            q_lines.append(f"L{lid}.{op} {tp}\n")

    alid = base + 3
    add_attn_layer_weights(wd, r, alid, cfg, lanes)
    aops = [("attn_hc.inject_mm", "BF16"), ("kv_proj", "W8BF16"),
            ("mlp_hc.inject_mm", "BF16"), ("shared_gate", "BF16"), ("router", "BF16")]
    if w8hc:
        aops += [("attn_hc.down", "W8BF16"), ("attn_hc.up", "W8BF16"),
                 ("mlp_hc.down", "W8BF16"), ("mlp_hc.up", "W8BF16")]
    for op, tp in aops:
        q_lines.append(f"L{alid}.{op} {tp}\n")

    np.savez(sdir / "w.npz", **wd)
    (sdir / "q.txt").write_text("".join(q_lines))

    has_ple_stage = (stage_idx == 0)
    bmodels = []
    for kv_len in windows:
        sub = sdir / f"w{kv_len}"
        sub.mkdir(exist_ok=True)
        in_sh = [
            [1, 1, 8192],
            [1, 8192, 4], [1, 32, 128, 128],
            [1, 8192, 4], [1, 32, 128, 128],
            [1, 8192, 4], [1, 32, 128, 128],
            [1, 1, 1, 64], [1, 1, 1, 64], [1, 1, 1, kv_len + 1],
            [1, kv_len, 2, 256], [1, kv_len, 2, 256],
        ]
        out_sh = [
            [1, 1, 8192],
            [1, 8192, 4], [1, 8192, 4], [1, 8192, 4],
            [1, 1, 2, 256], [1, 1, 2, 256], [1, 1, 2048],
        ]
        if has_ple_stage:
            in_sh += [[1, 1, 2048], [1, 8192, 9]]
            out_sh += [[1, 8192, 9]]

        with MLIRImporter(in_sh, out_sh, net_name, Platform.LLM, ["F32"] * len(in_sh), weight_file="../w.npz") as m:
            T, ip = m.get_tensor_type, m.insert_point
            x = top.MulConstOp(T([1, 1, 8192]), m.create_input_op(loc("input_states"), 0), const_val=1.0, loc=loc("in0_bf16"), ip=ip).output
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
            outs = [x, c0_o, c1_o, c2_o, ko, vo, mx]
            if has_ple_stage:
                outs.append(ple_ho)
            m.create_return_op(outs)
            (sub / f"{net_name}.mlir").write_text(m.print_module())

        subprocess.run([
            "model_deploy.py", "--mlir", f"{net_name}.mlir", "--chip", chip, "--num_core", "4",
            "--quantize", "W4BF16", "--q_group_size", "128", "--q_symmetric", "--quantize_table", "../q.txt",
            "--quant_input", "--quant_output", "--model", f"{net_name}.bmodel",
        ], cwd=sub, check=True)
        bmodels.append(str(sub / f"{net_name}.bmodel"))

    subprocess.run(["model_tool", "--combine", *bmodels, "-o", str(final_bm)], check=True)
    # Clean large intermediate npz/mlir to save disk while keeping final bmodel
    for p in sdir.rglob("*.npz"):
        p.unlink(missing_ok=True)
    return final_bm


def build_lm_head(ckpt: Path, out_dir: Path, chip="bm1684x2"):
    final_bm = out_dir / "qwen4_lm_head.bmodel"
    if final_bm.exists():
        print(f"[SKIP] {final_bm} already exists")
        return final_bm
    cfg = json.loads((ckpt / "config.json").read_text())
    tc = cfg["text_config"]
    hidden, hc, hc_lr, eps = tc["hidden_size"], tc["hc_count"], tc["hc_lowrank"], tc["rms_norm_eps"]
    vocab = tc["vocab_size"]
    chunk = vocab // 4
    assert chunk * 4 == vocab, f"vocab {vocab} must be divisible by 4"

    r = SafetensorsReader(ckpt)
    ldir = out_dir / "lm_head"
    ldir.mkdir(parents=True, exist_ok=True)
    wd = {}
    p_mix = "model.language_model.hyper_connection_mixer."
    wd["out_hc.ones"] = np.ones((hidden,), dtype=np.float32)
    wd["out_hc.hc_norm_scale"] = (1.0 + r.f32(p_mix + "hc_norm.weight")).reshape(1, 1, -1)
    wd["out_hc.down.weight"] = np.ascontiguousarray((r.f32(p_mix + "input_mix_weight_down.weight") / hc).T)
    wd["out_hc.up.weight"] = np.ascontiguousarray(r.f32(p_mix + "input_mix_weight_up.weight").T)
    lm_w = r.f32("lm_head.weight").T  # [2048, 248320]
    for i in range(4):
        wd[f"lm_w_{i}"] = np.ascontiguousarray(lm_w[:, i * chunk:(i + 1) * chunk])
    np.savez(ldir / "w.npz", **wd)
    (ldir / "q.txt").write_text("out_hc.down BF16\nout_hc.up BF16\n")

    with MLIRImporter([[1, 1, hc * hidden]], [[1, chunk]] * 4, "qwen4_lm_head", Platform.LLM, ["F32"], weight_file="w.npz") as m:
        T, ip = m.get_tensor_type, m.insert_point
        in0 = m.create_input_op(loc("residual"), 0)
        x = emit_group_norm(m, "out_hc", in0, "out_hc.ones", "out_hc.hc_norm_scale", hc, hidden, eps)
        d = top.SiLUOp(
            T([1, 1, hc_lr]),
            top.MatMulOp(T([1, 1, hc_lr]), x, m.create_weight_op("out_hc.down.weight", [hc * hidden, hc_lr]), m.none_op, loc=loc("out_hc.down"), ip=ip).output,
            loc=loc("out_hc.silu"), ip=ip,
        ).output
        g = top.SigmoidOp(
            T([1, 1, hc * hidden]),
            top.MatMulOp(T([1, 1, hc * hidden]), d, m.create_weight_op("out_hc.up.weight", [hc_lr, hc * hidden]), m.none_op, loc=loc("out_hc.up"), ip=ip).output,
            loc=loc("out_hc.sig"), ip=ip,
        ).output
        m4 = top.ReshapeOp(T([1, 1, hc, hidden]), top.MulOp(T([1, 1, hc * hidden]), [x, g], loc=loc("out_hc.gated"), ip=ip).output, shape=[1, -1, hc, hidden], loc=loc("out_hc.m4"), ip=ip).output
        mixed = top.ReduceOp(T([1, hidden]), m4, axes=[1, 2], keepdims=False, mode=StringAttr.get("ReduceMean"), loc=loc("out_hc.mixed"), ip=ip).output
        outs = [
            top.MatMulOp(T([1, chunk]), mixed, m.create_weight_op(f"lm_w_{i}", [hidden, chunk]), m.none_op, loc=loc(f"lm_p{i}"), ip=ip).output
            for i in range(4)
        ]
        m.create_return_op(outs)
        (ldir / "lm_head.mlir").write_text(m.print_module())

    subprocess.run([
        "model_deploy.py", "--mlir", "lm_head.mlir", "--chip", chip, "--num_core", "4",
        "--quantize", "W8BF16", "--q_group_size", "128", "--q_symmetric", "--quantize_table", "q.txt",
        "--quant_input", "--quant_output", "--model", str(final_bm),
    ], cwd=ldir, check=True)
    for p in ldir.rglob("*.npz"):
        p.unlink(missing_ok=True)
    return final_bm


def build_decode_prep(out_dir: Path, chip="bm1684x2"):
    """Tiny 1-core net: converts row 0 of f32 embed/lexical/cos/sin into bf16 stage inputs (zero mid-token sync)."""
    final_bm = out_dir / "qwen4_decode_prep.bmodel"
    if final_bm.exists():
        return final_bm
    pdir = out_dir / "decode_prep"
    pdir.mkdir(parents=True, exist_ok=True)
    in_sh = [[8, 2048], [8, 2048], [1, 64], [1, 64]]
    out_sh = [[1, 1, 8192], [1, 1, 2048], [1, 1, 1, 64], [1, 1, 1, 64]]
    with MLIRImporter(in_sh, out_sh, "qwen4_decode_prep", Platform.LLM, ["F32"] * 4) as m:
        T, ip = m.get_tensor_type, m.insert_point
        emb = m.create_input_op(loc("embed"), 0)
        lex = m.create_input_op(loc("lexical"), 1)
        cos = m.create_input_op(loc("cos"), 2)
        sin = m.create_input_op(loc("sin"), 3)
        e0 = top.SliceOp(T([1, 2048]), emb, m.none_op, m.none_op, m.none_op, offset=[0, 0], steps=[1, 1], ends=[1, 2048], loc=loc("e0"), ip=ip).output
        e0_3 = top.ReshapeOp(T([1, 1, 2048]), e0, shape=[1, 1, 2048], loc=loc("e0_3"), ip=ip).output
        res = top.MulConstOp(
            T([1, 1, 8192]),
            top.ConcatOp(T([1, 1, 8192]), [e0_3, e0_3, e0_3, e0_3], axis=2, loc=loc("res_cat"), ip=ip).output,
            const_val=1.0, loc=loc("res_out"), ip=ip,
        ).output
        l0 = top.MulConstOp(
            T([1, 1, 2048]),
            top.ReshapeOp(
                T([1, 1, 2048]),
                top.SliceOp(T([1, 2048]), lex, m.none_op, m.none_op, m.none_op, offset=[0, 0], steps=[1, 1], ends=[1, 2048], loc=loc("l0"), ip=ip).output,
                shape=[1, 1, 2048], loc=loc("l0_3"), ip=ip,
            ).output,
            const_val=1.0, loc=loc("ple_out"), ip=ip,
        ).output
        c4 = top.MulConstOp(T([1, 1, 1, 64]), top.ReshapeOp(T([1, 1, 1, 64]), cos, shape=[1, 1, 1, 64], loc=loc("c4"), ip=ip).output, const_val=1.0, loc=loc("cos_out"), ip=ip).output
        s4 = top.MulConstOp(T([1, 1, 1, 64]), top.ReshapeOp(T([1, 1, 1, 64]), sin, shape=[1, 1, 1, 64], loc=loc("s4"), ip=ip).output, const_val=1.0, loc=loc("sin_out"), ip=ip).output
        m.create_return_op([res, l0, c4, s4])
        (pdir / "decode_prep.mlir").write_text(m.print_module())
    subprocess.run([
        "model_deploy.py", "--mlir", "decode_prep.mlir", "--chip", chip, "--num_core", "1",
        "--quantize", "BF16", "--quant_output", "--model", str(final_bm),
    ], cwd=pdir, check=True)
    return final_bm


def combine_all(out_dir: Path, m3244_root: Path, int_root: Path):
    parts = [out_dir / f"qwen4_stage_{s}.bmodel" for s in range(10)]
    parts.append(out_dir / "qwen4_lm_head.bmodel")
    parts.append(out_dir / "qwen4_decode_prep.bmodel")
    parts.append(m3244_root / "all-tpu/variants/compact/token_embedding.bmodel")
    parts.append(m3244_root / "all-tpu/variants/mrope-control/text_positions.bmodel")
    parts.append(m3244_root / "all-tpu/results/resume10116/ids-from-source/ple_ids.bmodel")
    for i in range(16):
        parts.append(m3244_root / f"all-tpu/variants/ple4/ple_head_{i:02d}.bmodel")
    for lid in range(3, 40, 4):
        parts.append(int_root / f"parts/qsa_group_{lid}.bmodel")
    parts.append(int_root / "work/precise-io/qsa_select.bmodel")
    parts.append(int_root / "parts/vision_normalize.bmodel")
    parts.append(int_root / "parts/vision_positions.bmodel")
    parts.append(int_root / "parts/qwen4_vision_stem.bmodel")
    for i in range(27):
        parts.append(int_root / f"parts/qwen4_vision_{i}.bmodel")
    parts.append(int_root / "parts/qwen4_vision_merger.bmodel")

    missing = [str(p) for p in parts if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing bmodel parts: {missing[:5]} (total {len(missing)})")

    final_model = out_dir / "model.bmodel"
    subprocess.run(["model_tool", "--combine", *[str(p) for p in parts], "-o", str(final_model)], check=True)
    info = subprocess.check_output(["model_tool", "--info", str(final_model)], text=True)
    (out_dir / "model.info").write_text(info)
    manifest = {
        "model": "model.bmodel",
        "capacity": 2304,
        "tile": 1,
        "grid": [16, 16],
        "logits_slab": 62080,
        "indexer": "tpu-qsa-fused4",
        "stages": 10,
        "windows": list(DEFAULT_WINDOWS),
        "network_count": len(parts),
    }
    (out_dir / "model-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Combined {len(parts)} nets into {final_model}")
    for line in info.splitlines():
        if any(k in line for k in ("device mem size", "host mem size", "chip:", "bmodel version")):
            print(" ", line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--chip", default="bm1684x2")
    ap.add_argument("--stage", type=int, default=None, help="Build only a single stage 0..9")
    ap.add_argument("--lm_head", action="store_true")
    ap.add_argument("--decode_prep", action="store_true")
    ap.add_argument("--combine", action="store_true")
    ap.add_argument("--m3244_root", type=Path, default=Path("/m3244"))
    ap.add_argument("--int_root", type=Path, default=Path("/int"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage is not None:
        build_stage(args.stage, args.model_path, args.out_dir, chip=args.chip)
    elif args.lm_head:
        build_lm_head(args.model_path, args.out_dir, chip=args.chip)
    elif args.decode_prep:
        build_decode_prep(args.out_dir, chip=args.chip)
    elif args.combine:
        combine_all(args.out_dir, args.m3244_root, args.int_root)
    else:
        for s in range(10):
            build_stage(s, args.model_path, args.out_dir, chip=args.chip)
        build_lm_head(args.model_path, args.out_dir, chip=args.chip)
        build_decode_prep(args.out_dir, chip=args.chip)
        combine_all(args.out_dir, args.m3244_root, args.int_root)


if __name__ == "__main__":
    main()
