"""Compile Qwen3.6-35B-A3B (128K MoE + Vision) into a 4-core static fused CV84X6 BModel.

Architecture highlights (zero double-quantization, 4/4 cores balanced, host_mem=0):
1. Half-layer shifted 4-core static Decode (`qwen36_shift_head`, `qwen36_shift_stage_{0..8}`,
   `qwen36_shift_tail`):
   - **Even/Odd 4-core Split-K FlashDecoding** via `top.FAttentionLseOp`: zero-copy reshapes
     `[1, W, 2, 256]` KV cache into `[1, W/2, 4, 256]` (`kv_head=4, q_head=32`) so all 4
     CV84X6 cores read K/V in parallel (~92.6 GB/s effective silicon BW vs 2-core ~46 GB/s),
     paired with a zero-Tile 1-token current-position (`pos=2m`) FP32 online-softmax merge.
     All 14 windows up to 128K include `+256` headroom at 1K/2K/4K/8K/12K/16K/24K/32K/48K/
     64K/96K for zero Step-0 reallocation spikes, keeping every stage <= 19 IOs (`addr_mode=2`).
   - **Lossless AutoRound INT4 unpacking**: non-expert linears (`in_proj_qkvz`, `in_proj_ab`,
     `out_proj`, `qkv_proj`, `o_proj`, `se_gu`, `se_down`) emit `top.A16MatMulOp` under
     `Platform.LLM_QUANTIZED`; routed experts (256 experts, top-8, unsplit `mi=512`) unpack
     bit-exact into `top.MlpOp(quantized=True, weight_bits=4, qzeros=0x88)`; `router` and
     `shared_gate` stay BF16 via `q.txt`.
   - Zero-centered RMSNorm (`1+w`) for `input_layernorm`, `post_attention_layernorm`, `q_norm`,
     `k_norm`, and `model.language_model.norm`; standard RMSNorm + `SiLU(z)` gating for GDN
     `linear_attn.norm`.
2. Zero-copy weight-shared 4-core static Batched Prefill (`qwen36_pf_L{0..39}_{pre,mid}`
   remapped onto their owning shift stage's `coeff_mem` for 0 extra weight bytes), paired with
   shared weight-free 3D Schur-Apply `qwen36_pf_gdn` (`L=4..512`, `C=min(L,32)`), 4-core
   M-tiled causal `qwen36_pf_fa_causal` (`mask_size=128`, up to 64K with zero runtime mask
   upload), explicit-mask `qwen36_pf_fa` (up to 128K), 18-IO 4x/2x/1x pre-interleaved packed
   `tpu.A16MatMul` MoE (`qwen36_pf_expert_mlp{,_2x,_4x}`), TPU `qwen36_pf_row_gather`, and
   `qwen36_pf_res_add`.
3. 4-core `qwen36_lm_head` (`W8BF16` or `W4BF16`, configurable for accuracy/speed A/B) with
   final zero-centered RMSNorm and 4x62080 chunked TPU ArgMax.
4. Dynamic 4-core BF16 Qwen3.5 Vision Tower (`vit`, `max_pixels=(768, 768)`, compatible with
   `native/src/vision.cpp`, `host_mem=0`).
5. Standalone CPU W8 token embedding (`embed_w8.bin`, ~493 MiB, 0 NPU ION).
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
import hashlib
import struct
import sys
import concurrent.futures
import inspect
import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch

from llm.Qwen3_5Fused4Core import (
    CONFIG_FILES as QWEN35_CONFIG_FILES,
    DEFAULT_GDN_CHUNK_SIZE,
    DEFAULT_GDN_LENS,
    DEFAULT_MAX_PIXELS,
    EMBED_W8_HEADER_BYTES,
    EMBED_W8_MAGIC,
    SafetensorsReader,
    _emit_gdn_row,
    _rotary_dim,
    _text_cfg,
    _vision_rotary_cos_sin,
    emit_linear,
    emit_static_chunk_gdn,
    export_embed_w8_bin,
    fuse_linear_specs,
    load_linear_spec,
    resolve_chip,
    store_linear_spec,
    unpack_gptq_int4,
)
from llm.Qwen4BatchedPrefill import (
    DEFAULT_EXPERT_MLP_2X_LENS,
    DEFAULT_EXPERT_MLP_4X_LENS,
    DEFAULT_EXPERT_MLP_LENS,
    DEFAULT_PF_ROW_GATHER_LENS,
    DEFAULT_PREFILL_LENS,
    _compile_tpu_io_tag_bmodel,
    _render_pf_expert_mlp_packed_mlir,
    emit_iter_topk_L,
    emit_rope_explicit_L,
    parse_final_mlir_weights,
    remap_final_mlir_to_stage,
    verify_shift_stage_expert_coeff_order,
)
from llm.Qwen4Fused4Core import pack_expert_w4

DEFAULT_CAPACITY = 131072
# All windows are multiples of 64 (so W/2 is a multiple of 32 for Even/Odd 4-core Split-K FA)
# and include +256 headroom at 1K/2K/4K/8K/12K/16K/24K/32K/48K/64K/96K (zero Step-0 spikes).
DEFAULT_WINDOWS = (
    64, 256, 1280, 2304, 4352, 8448, 12544, 16640, 24832, 33024, 49408, 65792, 98560, 131072,
)
# 4-core M-tiled causal FA (`mask_size=128`): covers all cold/2K-aligned chunks up to 16K
# with zero runtime mask transfer (~200 MiB instruction footprint; >16K tiles seamlessly via
# `qwen36_pf_fa` to keep static NPU ION well under 20.2 GiB).
DEFAULT_FA_CAUSAL_CONFIGS = (
    (4, 4), (16, 16), (64, 64), (256, 256), (512, 512), (1024, 1024),
    *tuple((2048, mk) for mk in range(2048, 16384 + 1, 2048)),
)
CONFIG_FILES = tuple(dict.fromkeys(QWEN35_CONFIG_FILES + ("processor_config.json",)))


def stage_windows(capacity: int, base=DEFAULT_WINDOWS) -> tuple[int, ...]:
    """Derive Even/Odd Split-K static stage KV windows capped at `capacity`."""
    cap = int(capacity)
    if cap <= 0 or cap % 64 != 0:
        raise ValueError(f"capacity must be a positive multiple of 64, got {capacity}")
    wins = tuple(int(w) for w in base if int(w) < cap)
    return wins + (cap,)


def default_fa_causal_configs(capacity: int = DEFAULT_CAPACITY, base=DEFAULT_FA_CAUSAL_CONFIGS):
    cap = int(capacity)
    return tuple((int(mq), int(mk)) for (mq, mk) in base if int(mk) <= cap)


def default_fa_mask_configs(windows=DEFAULT_WINDOWS) -> tuple[tuple[int, int], ...]:
    """Build (mq, mk) pairs for explicit-mask Prefill FA covering every window up to 128K.

    Keeps the shared BF16 mask buffer <= 16.9 MiB across all buckets up to mk=131072.
    """
    configs = []
    for mk in windows:
        mk = int(mk)
        if mk <= 33024:
            mqs = (4, 16, 64, 256)
        elif mk <= 65792:
            mqs = (4, 16, 64, 128)
        else:
            mqs = (4, 16, 64)
        for mq in mqs:
            if mq <= mk:
                configs.append((mq, mk))
    return tuple(configs)


def _quant_cfg(cfg: dict) -> dict | None:
    return cfg.get("quantization_config") or cfg.get("text_config", {}).get("quantization_config")


def _is_prequantized(reader: SafetensorsReader) -> bool:
    return (
        reader.exists("model.language_model.layers.0.linear_attn.out_proj.qweight")
        or reader.exists("model.language_model.layers.0.mlp.shared_expert.gate_proj.qweight")
    )


def _mlir_env():
    import tpu_mlir  # noqa: F401 - initializes libppl_host.so
    from mlir.ir import Location, StringAttr
    import mlir.dialects.top as top
    from transform.MLIRImporter import MLIRImporter, Platform
    return Location, Location.name, StringAttr, top, MLIRImporter, Platform


def _sl(m, top, loc, shape, x, offset, ends, name, steps=None):
    st = steps or [1] * len(offset)
    return top.SliceOp(
        m.get_tensor_type(shape),
        x,
        m.none_op,
        m.none_op,
        m.none_op,
        offset=offset,
        steps=st,
        ends=ends,
        loc=loc(name),
        ip=m.insert_point,
    ).output


def _emit_recurrent_gdn(m, q, k, v, g, beta, in_rec, kh, vh, hd, scale, loc_name):
    """Emit `top.RecurrentGatedDeltaRuleOp` compatible with both 1-result and 2-result bindings."""
    _, loc, _, top, _, _ = _mlir_env()
    T, ip = m.get_tensor_type, m.insert_point
    params = inspect.signature(top.RecurrentGatedDeltaRuleOp.__init__).parameters
    if "new_state" in params:
        return top.RecurrentGatedDeltaRuleOp(
            T([1, 1, vh, hd]), T(None), q, k, v, g, beta, in_rec,
            num_k_heads=kh, num_v_heads=vh, d=hd, use_qk_l2norm=True, scale=scale,
            loc=loc(loc_name), ip=ip,
        ).attn_out
    return top.RecurrentGatedDeltaRuleOp(
        T([1, 1, vh, hd]), q, k, v, g, beta, in_rec,
        num_k_heads=kh, num_v_heads=vh, d=hd, use_qk_l2norm=True, scale=scale,
        loc=loc(loc_name), ip=ip,
    ).attn_out


# ---------------------------------------------------------------------------
# Lossless AutoRound INT4 Routed Expert Unpacking (`top.MlpOp` layout)
# ---------------------------------------------------------------------------

def unpack_autoround_expert_w4(qweight: torch.Tensor, qzeros: torch.Tensor,
                               scales: torch.Tensor, zero_offset: int | None = None):
    """Losslessly unpack one AutoRound/GPTQ symmetric W4 routed expert weight for `top.MlpOp`.

    Verifies that every group zero-point resolves to `8` (symmetric int4, `0x88` byte fill in
    `top.MlpOp`), raising `ValueError` if an asymmetric expert checkpoint is supplied.
    Returns `(packed_u8 [N, K//2], scales_f32 [N, K//128])`.
    """
    qw, sc, qz = unpack_gptq_int4(qweight, qzeros, scales, zero_offset=zero_offset)
    if not np.all(qz == 8):
        uniq = np.unique(qz).tolist()
        raise ValueError(
            f"Qwen3_6MoeFused4Core routed expert expects symmetric zp=8, got unique qzeros={uniq}"
        )
    return qw, sc


def _store_expert_proj(wd: dict, p: str, proj: str, packed: np.ndarray, scales: np.ndarray,
                       ne: int, od: int, idim: int, lanes: int):
    zeros = np.full((ne, od, idim // 256), 0x88, dtype=np.uint8)
    if proj == "down":
        scales = np.ascontiguousarray(scales.transpose(0, 2, 1))
        zeros = np.ascontiguousarray(zeros.transpose(0, 2, 1))
    else:
        def _reorder(x):
            return np.ascontiguousarray(
                x.reshape(ne, -1, lanes, x.shape[-1]).transpose(0, 2, 1, 3).reshape(ne, lanes, -1)
            )
        scales, zeros = _reorder(scales), _reorder(zeros)
    b = f"{p}exp_s0_{proj}"
    wd[b + ".qweight"], wd[b + ".scales"], wd[b + ".qzeros"] = packed, scales, zeros


def add_autoround_expert_weights(wd: dict, r: SafetensorsReader, prefix: str, p: str,
                                 ne: int, hidden: int, inter: int, lanes: int,
                                 quant_cfg: dict | None = None):
    """Load routed expert weights (lossless AutoRound INT4, or BF16/FP32 fallback)."""
    ar_key = f"{prefix}mlp.experts.0.gate_proj.qweight"
    bf16_key = f"{prefix}mlp.experts.0.gate_proj.weight"
    if r.exists(ar_key):
        qcfg = quant_cfg or {}
        packing = str(qcfg.get("packing_format", "auto_round:auto_gptq"))
        qmethod = str(qcfg.get("quant_method", "auto-round"))
        zero_off = 1 if ("gptq" in packing or qmethod in ("gptq", "auto-round")) else 0
        for proj, od, idim in [("gate", inter, hidden), ("up", inter, hidden), ("down", hidden, inter)]:
            packed = np.empty((ne, od, idim // 2), dtype=np.uint8)
            scales = np.empty((ne, od, idim // 128), dtype=np.float32)
            for e in range(ne):
                kp = f"{prefix}mlp.experts.{e}.{proj}_proj"
                packed[e], scales[e] = unpack_autoround_expert_w4(
                    r.pt(kp + ".qweight"), r.pt(kp + ".qzeros"), r.pt(kp + ".scales"),
                    zero_offset=zero_off,
                )
            _store_expert_proj(wd, p, proj, packed, scales, ne, od, idim, lanes)
    elif r.exists(bf16_key):
        for proj, od, idim in [("gate", inter, hidden), ("up", inter, hidden), ("down", hidden, inter)]:
            packed = np.empty((ne, od, idim // 2), dtype=np.uint8)
            scales = np.empty((ne, od, idim // 128), dtype=np.float32)
            for e in range(ne):
                mat = r.pt(f"{prefix}mlp.experts.{e}.{proj}_proj.weight")
                packed[e], scales[e] = pack_expert_w4(mat)
            _store_expert_proj(wd, p, proj, packed, scales, ne, od, idim, lanes)
    else:
        raise KeyError(f"Cannot locate routed expert weights under prefix {prefix!r}")


# ---------------------------------------------------------------------------
# Layer Weight Loaders (Zero Double-Quantization + Fused Input Projections)
# ---------------------------------------------------------------------------

def _add_shared_moe_weights(wd: dict, meta: dict, q_lines: list, r: SafetensorsReader,
                            prefix: str, p: str, cfg: dict, lanes: int):
    tc = _text_cfg(cfg)
    qcfg = _quant_cfg(cfg)
    hidden, ne, mi = int(tc["hidden_size"]), int(tc["num_experts"]), int(tc["moe_intermediate_size"])
    wd[f"{p}post_attn_ln.weight"] = (1.0 + r.f32(prefix + "post_attention_layernorm.weight")).astype(np.float32)
    wd[f"{p}shared_gate_t.weight"] = np.ascontiguousarray(r.f32(prefix + "mlp.shared_expert_gate.weight"))
    spec_g = load_linear_spec(r, prefix + "mlp.shared_expert.gate_proj", qcfg)
    spec_u = load_linear_spec(r, prefix + "mlp.shared_expert.up_proj", qcfg)
    store_linear_spec(wd, f"{p}se_gu", fuse_linear_specs([spec_g, spec_u]), meta)
    store_linear_spec(wd, f"{p}se_down", load_linear_spec(r, prefix + "mlp.shared_expert.down_proj", qcfg), meta)
    wd[f"{p}router.weight"] = np.ascontiguousarray(r.f32(prefix + "mlp.gate.weight").T)
    wd[f"{p}topk_idx256"] = np.arange(ne, dtype=np.float32).reshape(1, 1, ne)
    wd[f"{p}topk_neginf"] = np.array([-1e4], dtype=np.float32).reshape(1, 1, 1)
    add_autoround_expert_weights(wd, r, prefix, p, ne, hidden, mi, lanes, quant_cfg=qcfg)
    q_lines.append(f"{p}shared_gate BF16\n")
    q_lines.append(f"{p}router BF16\n")


def _add_lin_layer_weights(wd: dict, meta: dict, q_lines: list, r: SafetensorsReader,
                           lid: int, cfg: dict, lanes: int):
    tc = _text_cfg(cfg)
    qcfg = _quant_cfg(cfg)
    ck = int(tc["linear_conv_kernel_dim"])
    vh = int(tc["linear_num_value_heads"])
    prefix, p = f"model.language_model.layers.{lid}.", f"L{lid:02d}."

    wd[f"{p}input_ln.weight"] = (1.0 + r.f32(prefix + "input_layernorm.weight")).astype(np.float32)
    spec_qkv = load_linear_spec(r, prefix + "linear_attn.in_proj_qkv", qcfg)
    spec_z = load_linear_spec(r, prefix + "linear_attn.in_proj_z", qcfg)
    store_linear_spec(wd, f"{p}in_proj_qkvz", fuse_linear_specs([spec_qkv, spec_z]), meta)

    spec_a = load_linear_spec(r, prefix + "linear_attn.in_proj_a", qcfg)
    spec_b = load_linear_spec(r, prefix + "linear_attn.in_proj_b", qcfg)
    store_linear_spec(wd, f"{p}in_proj_ab", fuse_linear_specs([spec_a, spec_b]), meta)
    dt_bias = r.f32(prefix + "linear_attn.dt_bias").reshape(vh)
    wd[f"{p}in_proj_ab.bias"] = np.concatenate(
        [dt_bias, np.zeros(vh, dtype=np.float32)]
    ).reshape(1, 1, 2 * vh).astype(np.float32)

    cw = r.f32(prefix + "linear_attn.conv1d.weight").reshape(1, -1, ck)
    for k in range(ck):
        wd[f"{p}conv1d_k{k}.weight"] = np.ascontiguousarray(cw[:, :, k].reshape(1, 1, -1))
    wd[f"{p}A_log.weight"] = (-np.exp(r.f32(prefix + "linear_attn.A_log"))).reshape(1, 1, -1).astype(np.float32)
    # Qwen3.5/3.6 GDN linear_attn.norm is STANDARD RMSNorm (NOT zero-centered).
    wd[f"{p}linear_norm.weight"] = r.f32(prefix + "linear_attn.norm.weight").astype(np.float32)
    store_linear_spec(wd, f"{p}out_proj", load_linear_spec(r, prefix + "linear_attn.out_proj", qcfg), meta)

    _add_shared_moe_weights(wd, meta, q_lines, r, prefix, p, cfg, lanes)


def _add_attn_pre_weights(wd: dict, meta: dict, q_lines: list, r: SafetensorsReader,
                          alid: int, cfg: dict):
    qcfg = _quant_cfg(cfg)
    prefix, p = f"model.language_model.layers.{alid}.", f"L{alid:02d}."
    wd[f"{p}input_ln.weight"] = (1.0 + r.f32(prefix + "input_layernorm.weight")).astype(np.float32)
    spec_q = load_linear_spec(r, prefix + "self_attn.q_proj", qcfg)
    spec_k = load_linear_spec(r, prefix + "self_attn.k_proj", qcfg)
    spec_v = load_linear_spec(r, prefix + "self_attn.v_proj", qcfg)
    store_linear_spec(wd, f"{p}qkv_proj", fuse_linear_specs([spec_q, spec_k, spec_v]), meta)
    wd[f"{p}q_norm.weight"] = (1.0 + r.f32(prefix + "self_attn.q_norm.weight")).astype(np.float32)
    wd[f"{p}k_norm.weight"] = (1.0 + r.f32(prefix + "self_attn.k_norm.weight")).astype(np.float32)


def _add_attn_post_weights(wd: dict, meta: dict, q_lines: list, r: SafetensorsReader,
                           alid: int, cfg: dict, lanes: int):
    qcfg = _quant_cfg(cfg)
    prefix, p = f"model.language_model.layers.{alid}.", f"L{alid:02d}."
    store_linear_spec(wd, f"{p}o_proj", load_linear_spec(r, prefix + "self_attn.o_proj", qcfg), meta)
    _add_shared_moe_weights(wd, meta, q_lines, r, prefix, p, cfg, lanes)
    for op in ("cur_qk_mul", "cur_qk_sum", "cur_qk_sc", "cur_lse", "lse_cat", "lse_sm"):
        q_lines.append(f"{p}{op} F32\n")


# ---------------------------------------------------------------------------
# Even/Odd 4-Core Split-K FlashDecoding (`top.FAttentionLseOp`) + FP32 Merge
# ---------------------------------------------------------------------------

def emit_evenodd_splitk_fa(m, p: str, q_in, hk, hv, mask_half, k_cur, v_cur, cur_mask,
                           win: int, qh: int, kvh: int, ahd: int):
    """Emit Even/Odd 4-core Split-K Decode FA (`kv_head=2 -> 4`, `q_head=16 -> 32`) +
    zero-Tile 3-way FP32 online-softmax merge for exact coverage of both even and odd `pos`.
    """
    Location, loc, StringAttr, top, _, _ = _mlir_env()
    T, ip = m.get_tensor_type, m.insert_point
    if win % 2 != 0:
        raise ValueError(f"Split-K window must be even, got {win}")
    h2 = win // 2
    rep = qh // kvh

    q_dup = top.ConcatOp(T([1, 1, 2 * qh, ahd]), [q_in, q_in], axis=2, loc=loc(f"{p}q_dup"), ip=ip).output
    hk_eo = top.ReshapeOp(T([1, h2, 2 * kvh, ahd]), hk, shape=[1, h2, 2 * kvh, ahd], loc=loc(f"{p}hk_eo"), ip=ip).output
    hv_eo = top.ReshapeOp(T([1, h2, 2 * kvh, ahd]), hv, shape=[1, h2, 2 * kvh, ahd], loc=loc(f"{p}hv_eo"), ip=ip).output
    fa_lse = top.FAttentionLseOp(
        T([1, 1, 2 * qh, ahd]),
        T([1, 1, 2 * qh, 1]),
        q_dup, hk_eo, hv_eo, mask_half, m.none_op,
        scale=ahd**-0.5, batch=1, q_head=2 * qh, kv_head=2 * kvh, dim=ahd, mq=1, mk=h2,
        keep_dims=True, mask_size=0,
        loc=Location.fused([loc(f"{p}fa_out"), loc(f"{p}fa_lse")]), ip=ip,
    )
    o_eo = top.ReshapeOp(T([2, qh, ahd]), fa_lse.output, shape=[2, qh, ahd], loc=loc(f"{p}o_eo"), ip=ip).output
    l_eo = top.ReshapeOp(T([2, qh, 1]), fa_lse.lse, shape=[2, qh, 1], loc=loc(f"{p}l_eo"), ip=ip).output

    # Current-token branch (broadcast Mul + ReduceSum in F32; active when pos is even)
    q_g = top.ReshapeOp(T([kvh, rep, ahd]), q_in, shape=[kvh, rep, ahd], loc=loc(f"{p}q_g"), ip=ip).output
    kc_g = top.ReshapeOp(T([kvh, 1, ahd]), k_cur, shape=[kvh, 1, ahd], loc=loc(f"{p}kc_g"), ip=ip).output
    vc_g = top.ReshapeOp(T([kvh, 1, ahd]), v_cur, shape=[kvh, 1, ahd], loc=loc(f"{p}vc_g"), ip=ip).output
    qk_mul = top.MulOp(T([kvh, rep, ahd]), [q_g, kc_g], loc=loc(f"{p}cur_qk_mul"), ip=ip).output
    qk_sum = top.ReduceOp(
        T([kvh, rep, 1]), qk_mul, axes=[2], keepdims=True,
        mode=StringAttr.get("ReduceSum"), loc=loc(f"{p}cur_qk_sum"), ip=ip,
    ).output
    qk_sc = top.MulConstOp(T([kvh, rep, 1]), qk_sum, const_val=ahd**-0.5, loc=loc(f"{p}cur_qk_sc"), ip=ip).output
    qk_r = top.ReshapeOp(T([1, qh, 1]), qk_sc, shape=[1, qh, 1], loc=loc(f"{p}cur_qk_r"), ip=ip).output
    l_cur = top.AddOp(T([1, qh, 1]), [qk_r, cur_mask], loc=loc(f"{p}cur_lse"), ip=ip).output

    # 3-way FP32 online-softmax merge across (even_branch, odd_branch, cur_token)
    l_all = top.ConcatOp(T([3, qh, 1]), [l_eo, l_cur], axis=0, loc=loc(f"{p}lse_cat"), ip=ip).output
    w_all = top.SoftmaxOp(T([3, qh, 1]), l_all, axis=0, loc=loc(f"{p}lse_sm"), ip=ip).output
    w_eo = _sl(m, top, loc, [2, qh, 1], w_all, [0, 0, 0], [2, qh, 1], f"{p}w_eo")
    w_cur = top.ReshapeOp(
        T([kvh, rep, 1]),
        _sl(m, top, loc, [1, qh, 1], w_all, [2, 0, 0], [3, qh, 1], f"{p}w_cur_s"),
        shape=[kvh, rep, 1], loc=loc(f"{p}w_cur"), ip=ip,
    ).output
    eo_w = top.MulOp(T([2, qh, ahd]), [o_eo, w_eo], loc=loc(f"{p}eo_w"), ip=ip).output
    eo_sum = top.ReduceOp(
        T([1, qh, ahd]), eo_w, axes=[0], keepdims=True,
        mode=StringAttr.get("ReduceSum"), loc=loc(f"{p}eo_sum"), ip=ip,
    ).output
    cur_w = top.ReshapeOp(
        T([1, qh, ahd]),
        top.MulOp(T([kvh, rep, ahd]), [vc_g, w_cur], loc=loc(f"{p}cur_w"), ip=ip).output,
        shape=[1, qh, ahd], loc=loc(f"{p}cur_wr"), ip=ip,
    ).output
    fa_out = top.AddOp(T([1, qh, ahd]), [eo_sum, cur_w], loc=loc(f"{p}fa_merge"), ip=ip).output
    return top.ReshapeOp(T([1, 1, qh * ahd]), fa_out, shape=[1, 1, qh * ahd], loc=loc(f"{p}fa_flat"), ip=ip).output


# ---------------------------------------------------------------------------
# Layer MLIR Emitters (Decode L=1 & Prefill L>=4 sharing identical coeff_mem)
# ---------------------------------------------------------------------------

def emit_shared_router_L(m, p: str, mm_op, hidden: int, si: int, ne: int, top_k: int,
                         meta: dict, L: int):
    _, loc, StringAttr, top, _, _ = _mlir_env()
    T, ip = m.get_tensor_type, m.insert_point
    sg = top.SigmoidOp(
        T([1, L, 1]),
        top.MatMulOp(
            T([1, L, 1]), mm_op, m.create_weight_op(f"{p}shared_gate_t.weight", [1, hidden]),
            m.none_op, right_transpose=True, loc=loc(f"{p}shared_gate"), ip=ip,
        ).output,
        loc=loc(f"{p}sg_sig"), ip=ip,
    ).output
    se_gu = emit_linear(m, f"{p}se_gu", mm_op, [1, L, 2 * si], meta)
    se_g = top.SiLUOp(
        T([1, L, si]), _sl(m, top, loc, [1, L, si], se_gu, [0, 0, 0], [1, L, si], f"{p}se_gs"),
        loc=loc(f"{p}se_silu"), ip=ip,
    ).output
    se_u = _sl(m, top, loc, [1, L, si], se_gu, [0, 0, si], [1, L, 2 * si], f"{p}se_us")
    se_d = emit_linear(
        m, f"{p}se_down",
        top.MulOp(T([1, L, si]), [se_g, se_u], loc=loc(f"{p}se_mul"), ip=ip).output,
        [1, L, hidden], meta,
    )
    shared_out = top.MulOp(T([1, L, hidden]), [se_d, sg], loc=loc(f"{p}shared_out"), ip=ip).output

    logits = top.MatMulOp(
        T([1, L, ne]), mm_op, m.create_weight_op(f"{p}router.weight", [hidden, ne]),
        m.none_op, loc=loc(f"{p}router"), ip=ip,
    ).output
    probs = top.SoftmaxOp(T([1, L, ne]), logits, axis=2, loc=loc(f"{p}router_sm"), ip=ip).output
    tk_vals, tk_idxs = emit_iter_topk_L(m, p, probs, ne, top_k, L)
    ssum = top.ReduceOp(
        T([1, L, 1]), tk_vals, axes=[2], keepdims=True,
        mode=StringAttr.get("ReduceSum"), loc=loc(f"{p}rsum"), ip=ip,
    ).output
    s_norm = top.DivOp(T([1, L, top_k]), [tk_vals, ssum], loc=loc(f"{p}rdiv"), ip=ip).output
    return shared_out, tk_idxs, s_norm


def emit_fused_moe_unsplit(m, p: str, mm_op, hidden: int, si: int, mi: int, ne: int,
                           top_k: int, lanes: int, meta: dict):
    shared_out, tk_idxs, s_norm = emit_shared_router_L(m, p, mm_op, hidden, si, ne, top_k, meta, 1)
    return _expert_row(m, p, p, mm_op, tk_idxs, s_norm, shared_out, hidden, mi, ne, top_k, lanes)


def _expert_row(m, p, tag, mm_op, tk_idxs, s_norm, shared_out, hidden, mi, ne, top_k, lanes):
    _, loc, StringAttr, top, _, _ = _mlir_env()
    T, ip = m.get_tensor_type, m.insert_point
    b = f"{p}exp_s0"
    eout = top.MlpOp(
        T([1, top_k, hidden]), mm_op,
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
        num_expert=ne, num_expert_per_tok=top_k, loc=loc(f"{tag}exp_s0_mlp"), ip=ip,
    ).output
    s_col = top.ReshapeOp(T([1, top_k, 1]), s_norm, shape=[1, top_k, 1], loc=loc(f"{tag}rs3_c"), ip=ip).output
    wexp = top.MulOp(T([1, top_k, hidden]), [eout, s_col], loc=loc(f"{tag}wexp"), ip=ip).output
    part = top.ReshapeOp(
        T([1, 1, hidden]),
        top.ReduceOp(
            T([1, hidden]), wexp, axes=[1], keepdims=False,
            mode=StringAttr.get("ReduceSum"), loc=loc(f"{tag}ereduce"), ip=ip,
        ).output,
        shape=[1, 1, hidden], loc=loc(f"{tag}eout"), ip=ip,
    ).output
    return top.AddOp(T([1, 1, hidden]), [shared_out, part], loc=loc(f"{tag}moe_out"), ip=ip).output


def emit_lin_layer_decode(m, lid: int, in0, in_conv, in_rec, meta: dict, cfg: dict, lanes: int):
    """Single-token (L=1) GDN + MoE layer (fused qkvz/ab, SiLU(z) gating, unsplit MlpOp)."""
    _, loc, _, top, _, _ = _mlir_env()
    tc = _text_cfg(cfg)
    hidden, eps = int(tc["hidden_size"]), float(tc["rms_norm_eps"])
    kh, vh, hd = int(tc["linear_num_key_heads"]), int(tc["linear_num_value_heads"]), int(tc["linear_key_head_dim"])
    kdim, vdim, ck = kh * hd, vh * hd, int(tc["linear_conv_kernel_dim"])
    cdim = 2 * kdim + vdim
    ne, top_k = int(tc["num_experts"]), int(tc["num_experts_per_tok"])
    si, mi = int(tc["shared_expert_intermediate_size"]), int(tc["moe_intermediate_size"])
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point

    xn = top.RMSNormOp(
        T([1, 1, hidden]), in0, m.create_weight_op(f"{p}input_ln.weight", [hidden]),
        eps=eps, loc=loc(f"{p}input_ln"), ip=ip,
    ).output
    qkvz = emit_linear(m, f"{p}in_proj_qkvz", xn, [1, 1, cdim + vdim], meta)
    qkv = _sl(m, top, loc, [1, 1, cdim], qkvz, [0, 0, 0], [1, 1, cdim], f"{p}qkv_sl")
    z = _sl(m, top, loc, [1, 1, vdim], qkvz, [0, 0, cdim], [1, 1, cdim + vdim], f"{p}z_sl")
    ab = emit_linear(m, f"{p}in_proj_ab", xn, [1, 1, 2 * vh], meta, bias_name=f"{p}in_proj_ab.bias")
    a = _sl(m, top, loc, [1, 1, vh], ab, [0, 0, 0], [1, 1, vh], f"{p}a_sl")
    b = _sl(m, top, loc, [1, 1, vh], ab, [0, 0, vh], [1, 1, 2 * vh], f"{p}b_sl")

    prev3 = _sl(m, top, loc, [1, ck - 1, cdim], in_conv, [0, 1, 0], [1, ck, cdim], f"{p}prev3")
    conv_out = top.ConcatOp(T([1, ck, cdim]), [prev3, qkv], axis=1, loc=loc(f"{p}cseq"), ip=ip).output
    acc = None
    for k in range(ck):
        tap = _sl(m, top, loc, [1, 1, cdim], conv_out, [0, k, 0], [1, k + 1, cdim], f"{p}ct{k}")
        wk = m.create_weight_op(f"{p}conv1d_k{k}.weight", [1, 1, cdim])
        prod = top.MulOp(T([1, 1, cdim]), [tap, wk], loc=loc(f"{p}cm{k}"), ip=ip).output
        acc = prod if acc is None else top.AddOp(T([1, 1, cdim]), [acc, prod], loc=loc(f"{p}ca{k}"), ip=ip).output

    cr = top.SiLUOp(
        T([1, cdim]),
        top.ReshapeOp(T([1, cdim]), acc, shape=[1, cdim], loc=loc(f"{p}cr_r"), ip=ip).output,
        loc=loc(f"{p}csilu"), ip=ip,
    ).output
    q = _sl(m, top, loc, [1, kdim], cr, [0, 0], [1, kdim], f"{p}qs")
    k_t = _sl(m, top, loc, [1, kdim], cr, [0, kdim], [1, 2 * kdim], f"{p}ks")
    v = _sl(m, top, loc, [1, vdim], cr, [0, 2 * kdim], [1, cdim], f"{p}vs")
    beta = top.SigmoidOp(T([1, 1, vh]), b, loc=loc(f"{p}bsig"), ip=ip).output
    g = top.MulOp(
        T([1, 1, vh]),
        [top.SoftplusOp(T([1, 1, vh]), a, loc=loc(f"{p}asp"), ip=ip).output,
         m.create_weight_op(f"{p}A_log.weight", [1, 1, vh])],
        loc=loc(f"{p}gmul"), ip=ip,
    ).output
    core = _emit_recurrent_gdn(m, q, k_t, v, g, beta, in_rec, kh, vh, hd, 1.0 / math.sqrt(hd), f"{p}gdn_rec")
    core = top.RMSNormOp(
        T([1, 1, vh, hd]), core, m.create_weight_op(f"{p}linear_norm.weight", [hd]),
        eps=eps, loc=loc(f"{p}gdn_norm"), ip=ip,
    ).output
    z_act = top.SiLUOp(T([1, 1, vdim]), z, loc=loc(f"{p}zsilu"), ip=ip).output
    core = top.MulOp(
        T([1, 1, vdim]),
        [top.ReshapeOp(T([1, 1, vdim]), core, shape=[1, 1, vdim], loc=loc(f"{p}gdn_flat"), ip=ip).output, z_act],
        loc=loc(f"{p}ggate"), ip=ip,
    ).output
    o = emit_linear(m, f"{p}out_proj", core, [1, 1, hidden], meta)
    res = top.AddOp(T([1, 1, hidden]), [in0, o], loc=loc(f"{p}attn_add"), ip=ip).output
    mm = top.RMSNormOp(
        T([1, 1, hidden]), res, m.create_weight_op(f"{p}post_attn_ln.weight", [hidden]),
        eps=eps, loc=loc(f"{p}post_attn_ln"), ip=ip,
    ).output
    moe = emit_fused_moe_unsplit(m, p, mm, hidden, si, mi, ne, top_k, lanes, meta)
    out = top.AddOp(T([1, 1, hidden]), [res, moe], loc=loc(f"{p}mlp_add"), ip=ip).output
    return out, conv_out


def emit_lin_pre_L(m, lid: int, in0, in_conv, meta: dict, cfg: dict, L: int):
    """Prefill GDN pre-chunk subgraph (100% static, shares weights with Decode)."""
    _, loc, _, top, _, _ = _mlir_env()
    tc = _text_cfg(cfg)
    hidden, eps = int(tc["hidden_size"]), float(tc["rms_norm_eps"])
    kh, vh, hd = int(tc["linear_num_key_heads"]), int(tc["linear_num_value_heads"]), int(tc["linear_key_head_dim"])
    kdim, vdim, ck = kh * hd, vh * hd, int(tc["linear_conv_kernel_dim"])
    cdim = 2 * kdim + vdim
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point

    xn = top.RMSNormOp(
        T([1, L, hidden]), in0, m.create_weight_op(f"{p}input_ln.weight", [hidden]),
        eps=eps, loc=loc(f"{p}input_ln"), ip=ip,
    ).output
    qkvz = emit_linear(m, f"{p}in_proj_qkvz", xn, [1, L, cdim + vdim], meta)
    qkv = _sl(m, top, loc, [1, L, cdim], qkvz, [0, 0, 0], [1, L, cdim], f"{p}qkv_sl")
    z = _sl(m, top, loc, [1, L, vdim], qkvz, [0, 0, cdim], [1, L, cdim + vdim], f"{p}z_sl")
    ab = emit_linear(m, f"{p}in_proj_ab", xn, [1, L, 2 * vh], meta, bias_name=f"{p}in_proj_ab.bias")
    a = _sl(m, top, loc, [1, L, vh], ab, [0, 0, 0], [1, L, vh], f"{p}a_sl")
    b = _sl(m, top, loc, [1, L, vh], ab, [0, 0, vh], [1, L, 2 * vh], f"{p}b_sl")

    prev3 = top.MulConstOp(
        T([1, ck - 1, cdim]),
        _sl(m, top, loc, [1, ck - 1, cdim], in_conv, [0, 1, 0], [1, ck, cdim], f"{p}prev3"),
        const_val=1.0, loc=loc(f"{p}prev3_m"), ip=ip,
    ).output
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
    z_act = top.MulConstOp(T([1, L, vdim]), top.SiLUOp(T([1, L, vdim]), z, loc=loc(f"{p}zsilu"), ip=ip).output, const_val=1.0, loc=loc(f"{p}zact_bf16"), ip=ip).output
    g = top.MulOp(
        T([1, L, vh]),
        [top.SoftplusOp(T([1, L, vh]), a, loc=loc(f"{p}asp"), ip=ip).output,
         m.create_weight_op(f"{p}A_log.weight", [1, 1, vh])],
        loc=loc(f"{p}gmul"), ip=ip,
    ).output
    return q, k_t, v, g, beta, z_act, conv_out


def emit_lin_mid_L(m, lid: int, res_in, core_in, z_act, meta: dict, cfg: dict, L: int, *, decode=False):
    """Prefill GDN post-chunk pre-MoE subgraph (100% static)."""
    _, loc, _, top, _, _ = _mlir_env()
    tc = _text_cfg(cfg)
    hidden, eps = int(tc["hidden_size"]), float(tc["rms_norm_eps"])
    vh, hd = int(tc["linear_num_value_heads"]), int(tc["linear_key_head_dim"])
    vdim = vh * hd
    ne, top_k, si = int(tc["num_experts"]), int(tc["num_experts_per_tok"]), int(tc["shared_expert_intermediate_size"])
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point

    core = top.RMSNormOp(
        T([1, L, vh, hd]), core_in, m.create_weight_op(f"{p}linear_norm.weight", [hd]),
        eps=eps, loc=loc(f"{p}gdn_norm"), ip=ip,
    ).output
    core = top.MulOp(
        T([1, L, vdim]),
        [top.ReshapeOp(T([1, L, vdim]), core, shape=[1, L, vdim], loc=loc(f"{p}gdn_flat"), ip=ip).output, z_act],
        loc=loc(f"{p}ggate"), ip=ip,
    ).output
    o = emit_linear(m, f"{p}out_proj", core, [1, L, hidden], meta)
    res = top.AddOp(T([1, L, hidden]), [res_in, o], loc=loc(f"{p}attn_add"), ip=ip).output
    mm = top.RMSNormOp(
        T([1, L, hidden]), res, m.create_weight_op(f"{p}post_attn_ln.weight", [hidden]),
        eps=eps, loc=loc(f"{p}post_attn_ln"), ip=ip,
    ).output
    shared_out, tk_idxs, s_norm = emit_shared_router_L(m, p, mm, hidden, si, ne, top_k, meta, L)
    if decode:
        return _batch_moe(m, p, res, mm, shared_out, tk_idxs, s_norm, tc, L)
    res_shared = top.AddOp(T([1, L, hidden]), [res, shared_out], loc=loc(f"{p}mlp_add"), ip=ip).output
    return res_shared, mm, tk_idxs, s_norm


def emit_attn_pre_L(m, lid: int, in0, cos, sin, meta: dict, cfg: dict, L: int):
    """Full-attention pre-FA subgraph: fused qkv_proj + Q/K norm + partial RoPE."""
    _, loc, StringAttr, top, _, _ = _mlir_env()
    tc = _text_cfg(cfg)
    hidden, eps = int(tc["hidden_size"]), float(tc["rms_norm_eps"])
    qh, kvh, hd, rot_dim = int(tc["num_attention_heads"]), int(tc["num_key_value_heads"]), int(tc["head_dim"]), _rotary_dim(tc)
    qdim, kvdim = qh * hd, kvh * hd
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point

    xn = top.RMSNormOp(
        T([1, L, hidden]), in0, m.create_weight_op(f"{p}input_ln.weight", [hidden]),
        eps=eps, loc=loc(f"{p}input_ln"), ip=ip,
    ).output
    qkv = emit_linear(m, f"{p}qkv_proj", xn, [1, L, 2 * qdim + 2 * kvdim], meta)
    qg = top.ReshapeOp(
        T([1, L, qh, 2 * hd]),
        _sl(m, top, loc, [1, L, 2 * qdim], qkv, [0, 0, 0], [1, L, 2 * qdim], f"{p}qg_s"),
        shape=[1, L, qh, 2 * hd], loc=loc(f"{p}qg_r"), ip=ip,
    ).output
    q = _sl(m, top, loc, [1, L, qh, hd], qg, [0, 0, 0, 0], [1, L, qh, hd], f"{p}q_s")
    gate_raw = top.ReshapeOp(
        T([1, L, qdim]),
        _sl(m, top, loc, [1, L, qh, hd], qg, [0, 0, 0, hd], [1, L, qh, 2 * hd], f"{p}g_s"),
        shape=[1, L, qdim], loc=loc(f"{p}gf"), ip=ip,
    ).output
    k = top.ReshapeOp(
        T([1, L, kvh, hd]),
        _sl(m, top, loc, [1, L, kvdim], qkv, [0, 0, 2 * qdim], [1, L, 2 * qdim + kvdim], f"{p}k_s"),
        shape=[1, L, kvh, hd], loc=loc(f"{p}k_r"), ip=ip,
    ).output
    v = top.ReshapeOp(
        T([1, L, kvh, hd]),
        _sl(m, top, loc, [1, L, kvdim], qkv, [0, 0, 2 * qdim + kvdim], [1, L, 2 * qdim + 2 * kvdim], f"{p}v_s"),
        shape=[1, L, kvh, hd], loc=loc(f"{p}v_cache"), ip=ip,
    ).output
    q = top.RMSNormOp(T([1, L, qh, hd]), q, m.create_weight_op(f"{p}q_norm.weight", [hd]), eps=eps, loc=loc(f"{p}q_norm"), ip=ip).output
    k = top.RMSNormOp(T([1, L, kvh, hd]), k, m.create_weight_op(f"{p}k_norm.weight", [hd]), eps=eps, loc=loc(f"{p}k_norm"), ip=ip).output

    if L == 1:
        q_rot = top.RopeOp(
            T([1, 1, qh, rot_dim]),
            _sl(m, top, loc, [1, 1, qh, rot_dim], q, [0, 0, 0, 0], [1, 1, qh, rot_dim], f"{p}qr"),
            sin, cos, rope_mode=StringAttr.get("contiguous_halves"), loc=loc(f"{p}q_rope"), ip=ip,
        ).output
        k_rot = top.RopeOp(
            T([1, 1, kvh, rot_dim]),
            _sl(m, top, loc, [1, 1, kvh, rot_dim], k, [0, 0, 0, 0], [1, 1, kvh, rot_dim], f"{p}kr"),
            sin, cos, rope_mode=StringAttr.get("contiguous_halves"), loc=loc(f"{p}k_rope"), ip=ip,
        ).output
    else:
        q_rot = emit_rope_explicit_L(m, f"{p}q_rope", _sl(m, top, loc, [1, L, qh, rot_dim], q, [0, 0, 0, 0], [1, L, qh, rot_dim], f"{p}qr"), cos, sin, L, qh, rot_dim)
        k_rot = emit_rope_explicit_L(m, f"{p}k_rope", _sl(m, top, loc, [1, L, kvh, rot_dim], k, [0, 0, 0, 0], [1, L, kvh, rot_dim], f"{p}kr"), cos, sin, L, kvh, rot_dim)

    q_out = top.ConcatOp(T([1, L, qh, hd]), [q_rot, _sl(m, top, loc, [1, L, qh, hd - rot_dim], q, [0, 0, 0, rot_dim], [1, L, qh, hd], f"{p}qp")], axis=3, loc=loc(f"{p}q_cat"), ip=ip).output
    k_out = top.ConcatOp(T([1, L, kvh, hd]), [k_rot, _sl(m, top, loc, [1, L, kvh, hd - rot_dim], k, [0, 0, 0, rot_dim], [1, L, kvh, hd], f"{p}kp")], axis=3, loc=loc(f"{p}k_cache"), ip=ip).output
    return q_out, k_out, v, gate_raw


def emit_attn_post_decode(m, lid: int, res_in, fa_out, gate_raw, meta: dict, cfg: dict, lanes: int):
    _, loc, _, top, _, _ = _mlir_env()
    tc = _text_cfg(cfg)
    hidden, eps = int(tc["hidden_size"]), float(tc["rms_norm_eps"])
    qdim = int(tc["num_attention_heads"]) * int(tc["head_dim"])
    ne, top_k = int(tc["num_experts"]), int(tc["num_experts_per_tok"])
    si, mi = int(tc["shared_expert_intermediate_size"]), int(tc["moe_intermediate_size"])
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point

    gate = top.SigmoidOp(T([1, 1, qdim]), gate_raw, loc=loc(f"{p}g_sig"), ip=ip).output
    fa_g = top.MulOp(T([1, 1, qdim]), [fa_out, gate], loc=loc(f"{p}fag"), ip=ip).output
    o = emit_linear(m, f"{p}o_proj", fa_g, [1, 1, hidden], meta)
    res = top.AddOp(T([1, 1, hidden]), [res_in, o], loc=loc(f"{p}attn_add"), ip=ip).output
    mm = top.RMSNormOp(
        T([1, 1, hidden]), res, m.create_weight_op(f"{p}post_attn_ln.weight", [hidden]),
        eps=eps, loc=loc(f"{p}post_attn_ln"), ip=ip,
    ).output
    moe = emit_fused_moe_unsplit(m, p, mm, hidden, si, mi, ne, top_k, lanes, meta)
    return top.AddOp(T([1, 1, hidden]), [res, moe], loc=loc(f"{p}mlp_add"), ip=ip).output


def emit_attn_mid_L(m, lid: int, res_in, fa_out, gate_raw, meta: dict, cfg: dict, L: int, *, decode=False):
    _, loc, _, top, _, _ = _mlir_env()
    tc = _text_cfg(cfg)
    hidden, eps = int(tc["hidden_size"]), float(tc["rms_norm_eps"])
    qdim = int(tc["num_attention_heads"]) * int(tc["head_dim"])
    ne, top_k, si = int(tc["num_experts"]), int(tc["num_experts_per_tok"]), int(tc["shared_expert_intermediate_size"])
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point

    gate = top.SigmoidOp(T([1, L, qdim]), gate_raw, loc=loc(f"{p}g_sig"), ip=ip).output
    fa_g = top.MulOp(T([1, L, qdim]), [fa_out, gate], loc=loc(f"{p}fag"), ip=ip).output
    o = emit_linear(m, f"{p}o_proj", fa_g, [1, L, hidden], meta)
    res = top.AddOp(T([1, L, hidden]), [res_in, o], loc=loc(f"{p}attn_add"), ip=ip).output
    mm = top.RMSNormOp(
        T([1, L, hidden]), res, m.create_weight_op(f"{p}post_attn_ln.weight", [hidden]),
        eps=eps, loc=loc(f"{p}post_attn_ln"), ip=ip,
    ).output
    shared_out, tk_idxs, s_norm = emit_shared_router_L(m, p, mm, hidden, si, ne, top_k, meta, L)
    if decode:
        return _batch_moe(m, p, res, mm, shared_out, tk_idxs, s_norm, tc, L)
    res_shared = top.AddOp(T([1, L, hidden]), [res, shared_out], loc=loc(f"{p}mlp_add"), ip=ip).output
    return res_shared, mm, tk_idxs, s_norm


# ---------------------------------------------------------------------------
# Zero-Copy Deploy & Weight Remap onto Owning Shift Stage
# ---------------------------------------------------------------------------

def _run_tpuc_w4bf16(sub: Path, net_name: str, q_txt: Path, target: str,
                     out_bm: Path | None = None, *, bmodel_only: bool = True, lg_opt: int = 2) -> Path:
    """Run exact `model_deploy.py --quantize W4BF16` `tpuc-opt` passes without slow bmodel.json/extract post-processing."""
    tpu_mlir = sub / f"{net_name}_{target}_w4bf16_tpu.mlir"
    final_mlir = sub / f"{net_name}_{target}_w4bf16_final.mlir"
    qt_npz = f"{net_name}_{target}_w4bf16_tpu_qtable_weights.npz"
    subprocess.run([
        "tpuc-opt", f"{net_name}.mlir",
        f"--processor-assign=chip={target} mode=W4BF16 num_device=1 num_core=4 addr_mode=auto high_precision=False",
        "--processor-top-optimize",
        f"--convert-top-to-tpu=qtable={q_txt.resolve()} weightFileName={qt_npz} "
        f"asymmetric=False doWinograd=False q_group_size=128 q_symmetric=True matmul_perchannel=False gelu_mode=normal",
        "--canonicalize", "--weight-fold", "-o", str(tpu_mlir.name),
    ], cwd=sub, check=True)
    subprocess.run([
        "tpuc-opt", str(tpu_mlir.name),
        "--mlir-disable-threading",
        "--strip-io-quant=quant_input=True quant_output=True quant_input_list= quant_output_list= "
        "quant_output_bf16=False quant_input_int8=False quant_output_int8=False ",
        "--processor-tpu-optimize", "--dev-parallel", "--weight-reorder",
        "--subnet-divide=dynamic=False", "--op-reorder", "--topo-sort",
        f"--layer-group=opt={lg_opt} group_by_cores=auto compress_mode=none debugger=0 "
        "disable_group_overlap=false lgcache=true config_filename= enable_lghash=False lghash_dir=",
        "--affine-opt", "--core-parallel", "--after-layergroup-weight-reorder", "--address-assign",
        "-o", str(final_mlir.name),
    ], cwd=sub, check=True)
    if out_bm is not None:
        bo = "True" if bmodel_only else "False"
        subprocess.run([
            "tpuc-opt", str(final_mlir.name),
            f"--codegen=model_file={out_bm.resolve()} embed_debug_info=False model_version=latest "
            f"bmodel_only={bo} gdma_check=False rvti=False",
            "-o", "/dev/null",
        ], cwd=sub, check=True)
    return final_mlir


def _deploy_and_remap(sub: Path, mlir_text: str, net_name: str, q_txt: Path,
                      stage_final: Path, stage_npz_abs: str, out_bm: Path, target: str) -> Path:
    sub.mkdir(parents=True, exist_ok=True)
    (sub / f"{net_name}.mlir").write_text(mlir_text)
    pf_final = _run_tpuc_w4bf16(sub, net_name, q_txt, target, out_bm=None)
    rm_mlir = sub / f"{net_name}_remapped.mlir"
    remap_final_mlir_to_stage(pf_final, stage_final, stage_npz_abs, rm_mlir)
    subprocess.run([
        "tpuc-opt", str(rm_mlir.resolve()),
        f"--codegen=model_file={out_bm.resolve()} embed_debug_info=False model_version=latest "
        f"bmodel_only=True gdma_check=False rvti=False",
        "-o", "/dev/null",
    ], cwd=sub, check=True)
    for npz in sub.glob("*.npz"):
        npz.unlink(missing_ok=True)
    return out_bm


def _stage_scratch(out_dir: Path, name: str, only_mlir: bool) -> tuple[Path, bool]:
    """Use fast tmpfs scratch (`QWEN36_SCRATCH_DIR`) for large stage temps when configured."""
    base = os.environ.get("QWEN36_SCRATCH_DIR", "").strip()
    if base and not only_mlir:
        d = Path(base) / name
        d.mkdir(parents=True, exist_ok=True)
        return d, True
    d = Path(out_dir) / name
    d.mkdir(parents=True, exist_ok=True)
    return d, False


def _combine_tree(bms: list[Path], out_bm: Path, work_dir: Path, batch: int = 7) -> Path:
    """Balanced batch `model_tool --combine` (avoids O(N^2) repeated hashing/copying of 1.7 GB stages)."""
    cur = list(bms)
    if not cur:
        raise ValueError("No bmodels to combine")
    rnd = 0
    while len(cur) > 1:
        nxt = []
        for idx in range(0, len(cur), batch):
            grp = cur[idx:idx + batch]
            if len(grp) == 1:
                nxt.append(grp[0])
                continue
            target_out = out_bm if (len(cur) <= batch and idx == 0) else (work_dir / f"_cmb_r{rnd}_{idx}.bmodel")
            subprocess.run(["model_tool", "--combine", *[str(p) for p in grp], "-o", str(target_out)], check=True)
            for p in grp:
                if p != target_out:
                    p.unlink(missing_ok=True)
            nxt.append(target_out)
        cur = nxt
        rnd += 1
    if cur[0] != out_bm:
        shutil.move(str(cur[0]), str(out_bm))
    return out_bm


class _StageAccumulator:
    """Bounded-scratch incremental `model_tool --combine` for coeff-shared stage parts.

    Because every decode window and remapped prefill sub-network shares a byte-identical
    `coeff_mem` blob (~1.7 GB), folding whenever `len(pending) >= batch` deduplicates
    weights immediately and caps per-worker scratch below ~11 GB even on tmpfs.
    """

    def __init__(self, work_dir: Path, batch: int = 3):
        self.work_dir = Path(work_dir)
        self.batch = max(2, int(batch))
        self.pending: list[Path] = []
        self._seq = 0

    def add(self, bm: Path) -> None:
        self.pending.append(Path(bm))
        if len(self.pending) >= self.batch:
            self._fold()

    def _fold(self) -> None:
        if len(self.pending) <= 1:
            return
        self._seq += 1
        out = self.work_dir / f"_acc_{self._seq}.bmodel"
        subprocess.run(["model_tool", "--combine", *[str(p) for p in self.pending], "-o", str(out)], check=True)
        for p in self.pending:
            if p != out:
                p.unlink(missing_ok=True)
        self.pending = [out]

    def finish(self, final_bm: Path) -> Path:
        if not self.pending:
            raise ValueError("No bmodels accumulated for stage")
        final_bm = Path(final_bm)
        if len(self.pending) == 1:
            shutil.move(str(self.pending[0]), str(final_bm))
            self.pending.clear()
            return final_bm
        subprocess.run(["model_tool", "--combine", *[str(p) for p in self.pending], "-o", str(final_bm)], check=True)
        for p in self.pending:
            if p != final_bm:
                p.unlink(missing_ok=True)
        self.pending.clear()
        return final_bm


def _build_and_fold_lin_prefill(lid: int, sdir: Path, q_txt: Path, stage_final: Path | None,
                                stage_npz: str | None, acc: _StageAccumulator | None, meta: dict, cfg: dict,
                                prefill_lens, target: str, platform, only_mlir: bool, mlirs: list):
    _, loc, _, top, MLIRImporter, _ = _mlir_env()
    tc = _text_cfg(cfg)
    hidden = int(tc["hidden_size"])
    kh, vh, hd = int(tc["linear_num_key_heads"]), int(tc["linear_num_value_heads"]), int(tc["linear_key_head_dim"])
    ck, cdim, vdim = int(tc["linear_conv_kernel_dim"]), 2 * kh * hd + vh * hd, vh * hd
    top_k = int(tc["num_experts_per_tok"])
    pf_pre, pf_mid = f"qwen36_pf_L{lid}_pre", f"qwen36_pf_L{lid}_mid"

    for L in prefill_lens:
        L = int(L)
        sub_pre = sdir / f"pf_L{lid}_pre_n{L}"
        sub_pre.mkdir(exist_ok=True)
        in_sh = [[1, L, hidden], [1, ck, cdim]]
        out_sh = [[1, L, kh, hd], [1, L, kh, hd], [1, L, vh, hd], [1, L, vh], [1, L, vh], [1, L, vdim], [1, ck, cdim]]
        with MLIRImporter(in_sh, out_sh, pf_pre, platform, ["F32"] * 2, weight_file="../w.npz") as m:
            x = top.MulConstOp(m.get_tensor_type([1, L, hidden]), m.create_input_op(loc("x"), 0),
                               const_val=1.0, loc=loc("in0_bf16"), ip=m.insert_point).output
            c_in = m.create_input_op(loc("c"), 1)
            outs = emit_lin_pre_L(m, lid, x, c_in, meta, cfg, L)
            m.create_return_op(list(outs))
            mlir_txt = m.print_module()
            mp = sub_pre / f"{pf_pre}.mlir"
            mp.write_text(mlir_txt)
            mlirs.append(mp)
        if not only_mlir:
            acc.add(_deploy_and_remap(sub_pre, mlir_txt, pf_pre, q_txt, stage_final, stage_npz,
                                      sub_pre / f"{pf_pre}.bmodel", target))

        sub_mid = sdir / f"pf_L{lid}_mid_n{L}"
        sub_mid.mkdir(exist_ok=True)
        in_sh = [[1, L, hidden], [1, L, vh, hd], [1, L, vdim]]
        out_sh = [[1, L, hidden], [1, L, hidden], [1, L, top_k], [1, L, top_k]]
        with MLIRImporter(in_sh, out_sh, pf_mid, platform, ["F32"] * 3, weight_file="../w.npz") as m:
            res_in = top.MulConstOp(m.get_tensor_type([1, L, hidden]), m.create_input_op(loc("res_in"), 0),
                                    const_val=1.0, loc=loc("in0_bf16"), ip=m.insert_point).output
            core_in = m.create_input_op(loc("core"), 1)
            z_in = m.create_input_op(loc("z"), 2)
            rs, mm, tidx, sw = emit_lin_mid_L(m, lid, res_in, core_in, z_in, meta, cfg, L)
            m.create_return_op([rs, mm, tidx, sw])
            mlir_txt = m.print_module()
            mp = sub_mid / f"{pf_mid}.mlir"
            mp.write_text(mlir_txt)
            mlirs.append(mp)
        if not only_mlir:
            acc.add(_deploy_and_remap(sub_mid, mlir_txt, pf_mid, q_txt, stage_final, stage_npz,
                                      sub_mid / f"{pf_mid}.bmodel", target))


def _build_and_fold_attn_pre_prefill(alid: int, sdir: Path, q_txt: Path, stage_final: Path | None,
                                     stage_npz: str | None, acc: _StageAccumulator | None, meta: dict, cfg: dict,
                                     prefill_lens, target: str, platform, only_mlir: bool, mlirs: list):
    _, loc, _, top, MLIRImporter, _ = _mlir_env()
    tc = _text_cfg(cfg)
    hidden = int(tc["hidden_size"])
    qh, kvh, hd, rot_dim = int(tc["num_attention_heads"]), int(tc["num_key_value_heads"]), int(tc["head_dim"]), _rotary_dim(tc)
    qdim = qh * hd
    pf_pre = f"qwen36_pf_L{alid}_pre"

    for L in prefill_lens:
        L = int(L)
        sub_pre = sdir / f"pf_L{alid}_pre_n{L}"
        sub_pre.mkdir(exist_ok=True)
        in_sh = [[1, L, hidden], [1, L, 1, rot_dim], [1, L, 1, rot_dim]]
        out_sh = [[1, L, qh, hd], [1, L, kvh, hd], [1, L, kvh, hd], [1, L, qdim]]
        with MLIRImporter(in_sh, out_sh, pf_pre, platform, ["F32"] * 3, weight_file="../w.npz") as m:
            x = top.MulConstOp(m.get_tensor_type([1, L, hidden]), m.create_input_op(loc("x"), 0),
                               const_val=1.0, loc=loc("in0_bf16"), ip=m.insert_point).output
            cos, sin = m.create_input_op(loc("cos"), 1), m.create_input_op(loc("sin"), 2)
            q_o, k_o, v_o, g_o = emit_attn_pre_L(m, alid, x, cos, sin, meta, cfg, L)
            m.create_return_op([q_o, k_o, v_o, g_o])
            mlir_txt = m.print_module()
            mp = sub_pre / f"{pf_pre}.mlir"
            mp.write_text(mlir_txt)
            mlirs.append(mp)
        if not only_mlir:
            acc.add(_deploy_and_remap(sub_pre, mlir_txt, pf_pre, q_txt, stage_final, stage_npz,
                                      sub_pre / f"{pf_pre}.bmodel", target))


def _build_and_fold_attn_mid_prefill(alid: int, sdir: Path, q_txt: Path, stage_final: Path | None,
                                     stage_npz: str | None, acc: _StageAccumulator | None, meta: dict, cfg: dict,
                                     prefill_lens, target: str, platform, only_mlir: bool, mlirs: list):
    _, loc, _, top, MLIRImporter, _ = _mlir_env()
    tc = _text_cfg(cfg)
    hidden = int(tc["hidden_size"])
    qdim = int(tc["num_attention_heads"]) * int(tc["head_dim"])
    top_k = int(tc["num_experts_per_tok"])
    pf_mid = f"qwen36_pf_L{alid}_mid"

    for L in prefill_lens:
        L = int(L)
        sub_mid = sdir / f"pf_L{alid}_mid_n{L}"
        sub_mid.mkdir(exist_ok=True)
        in_sh = [[1, L, hidden], [1, L, qdim], [1, L, qdim]]
        out_sh = [[1, L, hidden], [1, L, hidden], [1, L, top_k], [1, L, top_k]]
        with MLIRImporter(in_sh, out_sh, pf_mid, platform, ["F32"] * 3, weight_file="../w.npz") as m:
            res_in = top.MulConstOp(m.get_tensor_type([1, L, hidden]), m.create_input_op(loc("res_in"), 0),
                                    const_val=1.0, loc=loc("in0_bf16"), ip=m.insert_point).output
            fa_in = m.create_input_op(loc("fa"), 1)
            g_in = top.MulConstOp(m.get_tensor_type([1, L, qdim]), m.create_input_op(loc("gate"), 2),
                                  const_val=1.0, loc=loc("g_bf16"), ip=m.insert_point).output
            rs, mm, tidx, sw = emit_attn_mid_L(m, alid, res_in, fa_in, g_in, meta, cfg, L)
            m.create_return_op([rs, mm, tidx, sw])
            mlir_txt = m.print_module()
            mp = sub_mid / f"{pf_mid}.mlir"
            mp.write_text(mlir_txt)
            mlirs.append(mp)
        if not only_mlir:
            acc.add(_deploy_and_remap(sub_mid, mlir_txt, pf_mid, q_txt, stage_final, stage_npz,
                                      sub_mid / f"{pf_mid}.bmodel", target))


# ---------------------------------------------------------------------------
# Shifted-Stage Builders (Decode + Zero-Copy Bundled Prefill)
# ---------------------------------------------------------------------------

def build_shift_head(ckpt: Path, out_dir: Path, prefill_lens=DEFAULT_PREFILL_LENS,
                     chip: str = "cv84x6", only_mlir: bool = False):
    """Build `qwen36_shift_head.bmodel`: L0..L2 GDN+MoE + L3_PreFA + 7 zero-copy Prefill nets."""
    from utils.tpu_info import get_tpu_info
    _, loc, _, top, MLIRImporter, Platform = _mlir_env()
    target = resolve_chip(chip)
    cfg = json.loads((Path(ckpt) / "config.json").read_text())
    tc = _text_cfg(cfg)
    hidden = int(tc["hidden_size"])
    kh, vh, hd = int(tc["linear_num_key_heads"]), int(tc["linear_num_value_heads"]), int(tc["linear_key_head_dim"])
    ck, cdim = int(tc["linear_conv_kernel_dim"]), 2 * kh * hd + vh * hd
    qh, kvh, ahd, rot_dim = int(tc["num_attention_heads"]), int(tc["num_key_value_heads"]), int(tc["head_dim"]), _rotary_dim(tc)
    qdim = qh * ahd
    lanes = get_tpu_info(target).npu_num

    r = SafetensorsReader(ckpt)
    platform = Platform.LLM_QUANTIZED if _is_prequantized(r) else Platform.LLM
    net_name = "qwen36_shift_head"
    final_bm = Path(out_dir) / f"{net_name}.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm
    sdir, scratch_owned = _stage_scratch(out_dir, "shift_head", only_mlir)

    wd, meta, q_lines = {}, {}, []
    for lid in (0, 1, 2):
        _add_lin_layer_weights(wd, meta, q_lines, r, lid, cfg, lanes)
    _add_attn_pre_weights(wd, meta, q_lines, r, 3, cfg)
    np.savez(sdir / "w.npz", **wd)
    del wd
    q_txt = sdir / "q.txt"
    q_txt.write_text("".join(q_lines))

    mlirs = []
    acc = _StageAccumulator(sdir, batch=3) if not only_mlir else None
    sub = sdir / "dec"
    sub.mkdir(exist_ok=True)

    in_sh = [
        [1, 1, hidden], [3, ck, cdim],
        [1, vh, hd, hd], [1, vh, hd, hd], [1, vh, hd, hd],
        [1, 1, 1, rot_dim], [1, 1, 1, rot_dim],
    ]
    out_sh = [[1, 1, hidden], [3, ck, cdim], [1, 1, 2 * qdim], [1, 1, kvh, ahd], [1, 1, kvh, ahd]]
    with MLIRImporter(in_sh, out_sh, net_name, platform, ["F32"] * len(in_sh), weight_file="../w.npz") as m:
        T, ip = m.get_tensor_type, m.insert_point
        x = top.MulConstOp(T([1, 1, hidden]), m.create_input_op(loc("input_states"), 0),
                           const_val=1.0, loc=loc("in0_bf16"), ip=ip).output
        c_all = m.create_input_op(loc("c012"), 1)
        r0, r1, r2 = m.create_input_op(loc("r0"), 2), m.create_input_op(loc("r1"), 3), m.create_input_op(loc("r2"), 4)
        cos, sin = m.create_input_op(loc("cos"), 5), m.create_input_op(loc("sin"), 6)
        c0 = _sl(m, top, loc, [1, ck, cdim], c_all, [0, 0, 0], [1, ck, cdim], "c0_sl")
        c1 = _sl(m, top, loc, [1, ck, cdim], c_all, [1, 0, 0], [2, ck, cdim], "c1_sl")
        c2 = _sl(m, top, loc, [1, ck, cdim], c_all, [2, 0, 0], [3, ck, cdim], "c2_sl")
        x, c0_o = emit_lin_layer_decode(m, 0, x, c0, r0, meta, cfg, lanes)
        x, c1_o = emit_lin_layer_decode(m, 1, x, c1, r1, meta, cfg, lanes)
        x, c2_o = emit_lin_layer_decode(m, 2, x, c2, r2, meta, cfg, lanes)
        c_out = top.ConcatOp(T([3, ck, cdim]), [c0_o, c1_o, c2_o], axis=0, loc=loc("c012_out"), ip=ip).output
        q3, k3, v3, g3 = emit_attn_pre_L(m, 3, x, cos, sin, meta, cfg, 1)
        q3f = top.ReshapeOp(T([1, 1, qdim]), q3, shape=[1, 1, qdim], loc=loc("q3f"), ip=ip).output
        qg3 = top.ConcatOp(T([1, 1, 2 * qdim]), [q3f, g3], axis=2, loc=loc("qg3"), ip=ip).output
        m.create_return_op([x, c_out, qg3, k3, v3])
        mp = sub / f"{net_name}.mlir"
        mp.write_text(m.print_module())
        mlirs.append(mp)

    stage_final, stage_npz = None, None
    if not only_mlir:
        bm = sub / f"{net_name}.bmodel"
        stage_final = _run_tpuc_w4bf16(sub, net_name, q_txt, target, out_bm=bm)
        acc.add(bm)
        stage_npz_path = (sub / f"{net_name}_tpu_addressed_{target}_w4bf16_weight.npz").resolve()
        stage_npz = str(stage_npz_path)
        for npz in sub.glob("*.npz"):
            if npz.resolve() != stage_npz_path:
                npz.unlink(missing_ok=True)
        verify_shift_stage_expert_coeff_order(stage_final, [0, 1, 2])

    for lid in (0, 1, 2):
        _build_and_fold_lin_prefill(lid, sdir, q_txt, stage_final, stage_npz, acc, meta, cfg,
                                    prefill_lens, target, platform, only_mlir, mlirs)
    _build_and_fold_attn_pre_prefill(3, sdir, q_txt, stage_final, stage_npz, acc, meta, cfg,
                                     prefill_lens, target, platform, only_mlir, mlirs)
    if only_mlir:
        return mlirs
    (sdir / "w.npz").unlink(missing_ok=True)
    Path(stage_npz).unlink(missing_ok=True)
    acc.finish(final_bm)
    if scratch_owned:
        shutil.rmtree(sdir, ignore_errors=True)
    else:
        for p in sdir.rglob("*.npz"):
            p.unlink(missing_ok=True)
    return final_bm


def build_shift_stage(stage_idx: int, ckpt: Path, out_dir: Path, windows=DEFAULT_WINDOWS,
                      prefill_lens=DEFAULT_PREFILL_LENS, chip: str = "cv84x6", only_mlir: bool = False):
    """Build Even/Odd 4-core Split-K shifted stage `qwen36_shift_stage_{s}.bmodel` (s=0..8, 19 IOs)."""
    from utils.tpu_info import get_tpu_info
    _, loc, _, top, MLIRImporter, Platform = _mlir_env()
    target = resolve_chip(chip)
    cfg = json.loads((Path(ckpt) / "config.json").read_text())
    tc = _text_cfg(cfg)
    hidden = int(tc["hidden_size"])
    kh, vh, hd = int(tc["linear_num_key_heads"]), int(tc["linear_num_value_heads"]), int(tc["linear_key_head_dim"])
    ck, cdim = int(tc["linear_conv_kernel_dim"]), 2 * kh * hd + vh * hd
    qh, kvh, ahd, rot_dim = int(tc["num_attention_heads"]), int(tc["num_key_value_heads"]), int(tc["head_dim"]), _rotary_dim(tc)
    qdim = qh * ahd
    lanes = get_tpu_info(target).npu_num

    r = SafetensorsReader(ckpt)
    platform = Platform.LLM_QUANTIZED if _is_prequantized(r) else Platform.LLM
    net_name = f"qwen36_shift_stage_{stage_idx}"
    final_bm = Path(out_dir) / f"{net_name}.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm
    sdir, scratch_owned = _stage_scratch(out_dir, f"shift_stage_{stage_idx}", only_mlir)

    alid = 4 * stage_idx + 3
    next_alid = 4 * (stage_idx + 1) + 3
    lin_lids = [alid + 1, alid + 2, alid + 3]

    wd, meta, q_lines = {}, {}, []
    _add_attn_post_weights(wd, meta, q_lines, r, alid, cfg, lanes)
    for lid in lin_lids:
        _add_lin_layer_weights(wd, meta, q_lines, r, lid, cfg, lanes)
    _add_attn_pre_weights(wd, meta, q_lines, r, next_alid, cfg)
    np.savez(sdir / "w.npz", **wd)
    del wd
    q_txt = sdir / "q.txt"
    q_txt.write_text("".join(q_lines))

    mlirs = []
    stage_final, stage_npz = None, None
    acc = _StageAccumulator(sdir, batch=3) if not only_mlir else None
    for win in windows:
        win = int(win)
        sub = sdir / f"w{win}"
        sub.mkdir(exist_ok=True)
        # 14 inputs + 5 outputs = 19 IOs (<= 26 IO_TAG limit, addr_mode=2)
        in_sh = [
            [1, 1, hidden], [1, 1, 2 * qdim],
            [1, win, kvh, ahd], [1, win, kvh, ahd], [1, 1, 1, win // 2],
            [1, 1, kvh, ahd], [1, 1, kvh, ahd], [1, 1, 1],
            [3, ck, cdim], [1, vh, hd, hd], [1, vh, hd, hd], [1, vh, hd, hd],
            [1, 1, 1, rot_dim], [1, 1, 1, rot_dim],
        ]
        out_sh = [[1, 1, hidden], [3, ck, cdim], [1, 1, 2 * qdim], [1, 1, kvh, ahd], [1, 1, kvh, ahd]]
        with MLIRImporter(in_sh, out_sh, net_name, platform, ["F32"] * len(in_sh), weight_file="../w.npz") as m:
            T, ip = m.get_tensor_type, m.insert_point
            res_in = top.MulConstOp(T([1, 1, hidden]), m.create_input_op(loc("res_in"), 0),
                                    const_val=1.0, loc=loc("in0_bf16"), ip=ip).output
            qg_in = m.create_input_op(loc("qg_in"), 1)
            hk = m.create_input_op(loc("hk"), 2)
            hv = m.create_input_op(loc("hv"), 3)
            mask_half = m.create_input_op(loc("mask_half"), 4)
            k_cur = top.MulConstOp(T([1, 1, kvh, ahd]), m.create_input_op(loc("k_cur"), 5),
                                   const_val=1.0, loc=loc("kc_bf16"), ip=ip).output
            v_cur = top.MulConstOp(T([1, 1, kvh, ahd]), m.create_input_op(loc("v_cur"), 6),
                                   const_val=1.0, loc=loc("vc_bf16"), ip=ip).output
            cur_mask = top.MulConstOp(T([1, 1, 1]), m.create_input_op(loc("cur_mask"), 7),
                                      const_val=1.0, loc=loc("cm_bf16"), ip=ip).output
            c_all = m.create_input_op(loc("c012"), 8)
            r0, r1, r2 = m.create_input_op(loc("r0"), 9), m.create_input_op(loc("r1"), 10), m.create_input_op(loc("r2"), 11)
            cos, sin = m.create_input_op(loc("cos"), 12), m.create_input_op(loc("sin"), 13)

            q_in = top.ReshapeOp(
                T([1, 1, qh, ahd]),
                _sl(m, top, loc, [1, 1, qdim], qg_in, [0, 0, 0], [1, 1, qdim], "q_in_sl"),
                shape=[1, 1, qh, ahd], loc=loc("q_in_r"), ip=ip,
            ).output
            gate_in = _sl(m, top, loc, [1, 1, qdim], qg_in, [0, 0, qdim], [1, 1, 2 * qdim], "g_in_sl")
            fa = emit_evenodd_splitk_fa(m, f"L{alid:02d}.", q_in, hk, hv, mask_half,
                                        k_cur, v_cur, cur_mask, win, qh, kvh, ahd)
            x = emit_attn_post_decode(m, alid, res_in, fa, gate_in, meta, cfg, lanes)

            c0 = _sl(m, top, loc, [1, ck, cdim], c_all, [0, 0, 0], [1, ck, cdim], "c0_sl")
            c1 = _sl(m, top, loc, [1, ck, cdim], c_all, [1, 0, 0], [2, ck, cdim], "c1_sl")
            c2 = _sl(m, top, loc, [1, ck, cdim], c_all, [2, 0, 0], [3, ck, cdim], "c2_sl")
            x, c0_o = emit_lin_layer_decode(m, lin_lids[0], x, c0, r0, meta, cfg, lanes)
            x, c1_o = emit_lin_layer_decode(m, lin_lids[1], x, c1, r1, meta, cfg, lanes)
            x, c2_o = emit_lin_layer_decode(m, lin_lids[2], x, c2, r2, meta, cfg, lanes)
            c_out = top.ConcatOp(T([3, ck, cdim]), [c0_o, c1_o, c2_o], axis=0, loc=loc("c012_out"), ip=ip).output

            qn, kn, vn, gn = emit_attn_pre_L(m, next_alid, x, cos, sin, meta, cfg, 1)
            qnf = top.ReshapeOp(T([1, 1, qdim]), qn, shape=[1, 1, qdim], loc=loc(f"q{next_alid}f"), ip=ip).output
            qgn = top.ConcatOp(T([1, 1, 2 * qdim]), [qnf, gn], axis=2, loc=loc(f"qg{next_alid}"), ip=ip).output
            m.create_return_op([x, c_out, qgn, kn, vn])
            mlir_txt = m.print_module()
            mp = sub / f"{net_name}.mlir"
            mp.write_text(mlir_txt)
            mlirs.append(mp)
        if not only_mlir:
            bm = sub / f"{net_name}.bmodel"
            if stage_final is None:
                stage_final = _run_tpuc_w4bf16(sub, net_name, q_txt, target, out_bm=bm)
                stage_npz_path = (sub / f"{net_name}_tpu_addressed_{target}_w4bf16_weight.npz").resolve()
                stage_npz = str(stage_npz_path)
                for npz in sub.glob("*.npz"):
                    if npz.resolve() != stage_npz_path:
                        npz.unlink(missing_ok=True)
                verify_shift_stage_expert_coeff_order(stage_final, [alid, *lin_lids])
            else:
                _deploy_and_remap(sub, mlir_txt, net_name, q_txt, stage_final, stage_npz, bm, target)
            acc.add(bm)

    _build_and_fold_attn_mid_prefill(alid, sdir, q_txt, stage_final, stage_npz, acc, meta, cfg,
                                     prefill_lens, target, platform, only_mlir, mlirs)
    for lid in lin_lids:
        _build_and_fold_lin_prefill(lid, sdir, q_txt, stage_final, stage_npz, acc, meta, cfg,
                                    prefill_lens, target, platform, only_mlir, mlirs)
    _build_and_fold_attn_pre_prefill(next_alid, sdir, q_txt, stage_final, stage_npz, acc, meta, cfg,
                                     prefill_lens, target, platform, only_mlir, mlirs)
    if only_mlir:
        return mlirs
    (sdir / "w.npz").unlink(missing_ok=True)
    Path(stage_npz).unlink(missing_ok=True)
    acc.finish(final_bm)
    if scratch_owned:
        shutil.rmtree(sdir, ignore_errors=True)
    else:
        for p in sdir.rglob("*.npz"):
            p.unlink(missing_ok=True)
    return final_bm


def build_shift_tail(ckpt: Path, out_dir: Path, windows=DEFAULT_WINDOWS,
                     prefill_lens=DEFAULT_PREFILL_LENS, chip: str = "cv84x6", only_mlir: bool = False):
    """Build Even/Odd 4-core Split-K shifted Tail `qwen36_shift_tail.bmodel` (L39_FA_Post + L39_mid)."""
    from utils.tpu_info import get_tpu_info
    _, loc, _, top, MLIRImporter, Platform = _mlir_env()
    target = resolve_chip(chip)
    cfg = json.loads((Path(ckpt) / "config.json").read_text())
    tc = _text_cfg(cfg)
    hidden = int(tc["hidden_size"])
    alid = len(tc["layer_types"]) - 1
    qh, kvh, ahd = int(tc["num_attention_heads"]), int(tc["num_key_value_heads"]), int(tc["head_dim"])
    qdim = qh * ahd
    lanes = get_tpu_info(target).npu_num

    r = SafetensorsReader(ckpt)
    platform = Platform.LLM_QUANTIZED if _is_prequantized(r) else Platform.LLM
    net_name = "qwen36_shift_tail"
    final_bm = Path(out_dir) / f"{net_name}.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm
    sdir, scratch_owned = _stage_scratch(out_dir, "shift_tail", only_mlir)

    wd, meta, q_lines = {}, {}, []
    _add_attn_post_weights(wd, meta, q_lines, r, alid, cfg, lanes)
    np.savez(sdir / "w.npz", **wd)
    del wd
    q_txt = sdir / "q.txt"
    q_txt.write_text("".join(q_lines))

    mlirs = []
    stage_final, stage_npz = None, None
    acc = _StageAccumulator(sdir, batch=3) if not only_mlir else None
    for win in windows:
        win = int(win)
        sub = sdir / f"w{win}"
        sub.mkdir(exist_ok=True)
        in_sh = [
            [1, 1, hidden], [1, 1, 2 * qdim],
            [1, win, kvh, ahd], [1, win, kvh, ahd], [1, 1, 1, win // 2],
            [1, 1, kvh, ahd], [1, 1, kvh, ahd], [1, 1, 1],
        ]
        out_sh = [[1, 1, hidden]]
        with MLIRImporter(in_sh, out_sh, net_name, platform, ["F32"] * len(in_sh), weight_file="../w.npz") as m:
            T, ip = m.get_tensor_type, m.insert_point
            res_in = top.MulConstOp(T([1, 1, hidden]), m.create_input_op(loc("res_in"), 0),
                                    const_val=1.0, loc=loc("in0_bf16"), ip=ip).output
            qg_in = m.create_input_op(loc("qg_in"), 1)
            hk = m.create_input_op(loc("hk"), 2)
            hv = m.create_input_op(loc("hv"), 3)
            mask_half = m.create_input_op(loc("mask_half"), 4)
            k_cur = top.MulConstOp(T([1, 1, kvh, ahd]), m.create_input_op(loc("k_cur"), 5),
                                   const_val=1.0, loc=loc("kc_bf16"), ip=ip).output
            v_cur = top.MulConstOp(T([1, 1, kvh, ahd]), m.create_input_op(loc("v_cur"), 6),
                                   const_val=1.0, loc=loc("vc_bf16"), ip=ip).output
            cur_mask = top.MulConstOp(T([1, 1, 1]), m.create_input_op(loc("cur_mask"), 7),
                                      const_val=1.0, loc=loc("cm_bf16"), ip=ip).output
            q_in = top.ReshapeOp(
                T([1, 1, qh, ahd]),
                _sl(m, top, loc, [1, 1, qdim], qg_in, [0, 0, 0], [1, 1, qdim], "q_in_sl"),
                shape=[1, 1, qh, ahd], loc=loc("q_in_r"), ip=ip,
            ).output
            gate_in = _sl(m, top, loc, [1, 1, qdim], qg_in, [0, 0, qdim], [1, 1, 2 * qdim], "g_in_sl")
            fa = emit_evenodd_splitk_fa(m, f"L{alid:02d}.", q_in, hk, hv, mask_half,
                                        k_cur, v_cur, cur_mask, win, qh, kvh, ahd)
            x = emit_attn_post_decode(m, alid, res_in, fa, gate_in, meta, cfg, lanes)
            m.create_return_op([x])
            mlir_txt = m.print_module()
            mp = sub / f"{net_name}.mlir"
            mp.write_text(mlir_txt)
            mlirs.append(mp)
        if not only_mlir:
            bm = sub / f"{net_name}.bmodel"
            if stage_final is None:
                stage_final = _run_tpuc_w4bf16(sub, net_name, q_txt, target, out_bm=bm)
                stage_npz_path = (sub / f"{net_name}_tpu_addressed_{target}_w4bf16_weight.npz").resolve()
                stage_npz = str(stage_npz_path)
                for npz in sub.glob("*.npz"):
                    if npz.resolve() != stage_npz_path:
                        npz.unlink(missing_ok=True)
                verify_shift_stage_expert_coeff_order(stage_final, [alid])
            else:
                _deploy_and_remap(sub, mlir_txt, net_name, q_txt, stage_final, stage_npz, bm, target)
            acc.add(bm)

    _build_and_fold_attn_mid_prefill(alid, sdir, q_txt, stage_final, stage_npz, acc, meta, cfg,
                                     prefill_lens, target, platform, only_mlir, mlirs)
    if only_mlir:
        return mlirs
    (sdir / "w.npz").unlink(missing_ok=True)
    Path(stage_npz).unlink(missing_ok=True)
    acc.finish(final_bm)
    if scratch_owned:
        shutil.rmtree(sdir, ignore_errors=True)
    else:
        for p in sdir.rglob("*.npz"):
            p.unlink(missing_ok=True)
    return final_bm


# ---------------------------------------------------------------------------
# Cross-session static decode
# ---------------------------------------------------------------------------

def _batch_moe(m, p, res, mm, shared, ids, scores, tc, batch):
    """Preserve B=1 BF16 order: residual + (shared + reduce(routed))."""
    _, loc, _, top, _, _ = _mlir_env()
    hidden, k = tc["hidden_size"], tc["num_experts_per_tok"]
    rows = []
    for i in range(batch):
        tag = f"{p}row{i}."

        def row(t, dim, name):
            return _sl(m, top, loc, [1, 1, dim], t, [0, i, 0], [1, i + 1, dim], tag + name)

        rows.append(_expert_row(m, p, tag, row(mm, hidden, "x"), row(ids, k, "ids"),
                                row(scores, k, "scores"), row(shared, hidden, "shared"),
                                hidden, tc["moe_intermediate_size"], tc["num_experts"], k, 16))
    shape = m.get_tensor_type([1, batch, hidden])
    moe = top.ConcatOp(shape, rows, axis=1, loc=loc(p + "moe"), ip=m.insert_point).output
    out = top.AddOp(shape, [res, moe], loc=loc(p + "add"), ip=m.insert_point).output
    return out, ids


def _batch_gdn(m, x, conv, rec, meta, cfg):
    tc = _text_cfg(cfg)
    _, loc, _, top, _, _ = _mlir_env()
    kh, vh = tc["linear_num_key_heads"], tc["linear_num_value_heads"]
    hd, ck = tc["linear_key_head_dim"], tc["linear_conv_kernel_dim"]
    cdim, vdim = (2 * kh + vh) * hd, vh * hd
    p, batch = "L00.", len(conv)
    T, ip = m.get_tensor_type, m.insert_point
    h = tc["hidden_size"]
    ln = top.RMSNormOp(T([1, batch, h]), x, m.create_weight_op(p + "input_ln.weight", [h]),
                       eps=tc["rms_norm_eps"], loc=loc(p + "input_ln"), ip=ip).output
    qkvz = emit_linear(m, p + "in_proj_qkvz", ln, [1, batch, cdim + vdim], meta)
    ab = emit_linear(m, p + "in_proj_ab", ln, [1, batch, 2 * vh], meta, bias_name=p + "in_proj_ab.bias")
    cores, histories = [], []
    for i in range(batch):
        tag = f"{p}row{i}."

        def row(t, offset, dim, name):
            return _sl(m, top, loc, [1, 1, dim], t, [0, i, offset],
                       [1, i + 1, offset + dim], tag + name)

        core, hist = _emit_gdn_row(m, p, tag, row(qkvz, 0, cdim, "qkv"), row(ab, 0, vh, "a"),
                                   row(ab, vh, vh, "b"), conv[i], rec[i], ck, kh, vh, hd)
        cores.append(core)
        histories.append(hist)
    core = top.ConcatOp(T([1, batch, vh, hd]), cores, axis=1, loc=loc(p + "cores"), ip=ip).output
    z = _sl(m, top, loc, [1, batch, vdim], qkvz, [0, 0, cdim], [1, batch, cdim + vdim], p + "z")
    z = top.SiLUOp(T([1, batch, vdim]), z, loc=loc(p + "zsilu"), ip=ip).output
    out, ids = emit_lin_mid_L(m, 0, x, core, z, meta, cfg, batch, decode=True)
    return [out, *histories, ids]


def _batch_mlir(ckpt, sub, kind, batch, win=64):
    """Compile one representative per layout. Split-K stays per slot/window."""
    if batch not in (2, 4):
        raise ValueError("expected 2 or 4 independent decode lanes")
    _, loc, _, top, MI, Platform = _mlir_env()
    cfg = json.loads((ckpt / "config.json").read_text())
    tc = _text_cfg(cfg)
    r = SafetensorsReader(ckpt)
    h, k, hd = tc["hidden_size"], tc["num_key_value_heads"], tc["head_dim"]
    q, rot = tc["num_attention_heads"], _rotary_dim(tc)
    x, att, kv = [1, batch, h], [1, batch, q * hd], [1, 1, k, hd]
    ids = [1, batch, tc["num_experts_per_tok"]]
    wd, meta, lines = {}, {}, []
    name = f"qwen36_cb_{kind}_00_b{batch}"
    if kind == "gdn":
        _add_lin_layer_weights(wd, meta, lines, r, 0, cfg, 16)
        vh, kh, d = tc["linear_num_value_heads"], tc["linear_num_key_heads"], tc["linear_key_head_dim"]
        c = [1, tc["linear_conv_kernel_dim"], (2 * kh + vh) * d]
        ins = [x] + [c, [1, vh, d, d]] * batch
        outs = [x] + [c] * batch + [ids]
    elif kind == "pre":
        _add_attn_pre_weights(wd, meta, lines, r, 3, cfg)
        ins = [x, [1, batch, 1, rot], [1, batch, 1, rot]]
        outs = [[1, batch, q, hd], att] + [kv, kv] * batch
    elif kind == "post":
        _add_attn_post_weights(wd, meta, lines, r, 3, cfg, 16)
        ins, outs = [x, att, att], [x, ids]
    elif kind == "fa":
        name = "qwen36_cb_fa"
        ins = [[1, 1, q, hd], [1, win, k, hd], [1, win, k, hd], [1, 1, 1, win // 2], kv, kv, [1, 1, 1]]
        outs = [[1, 1, q * hd]]
        lines = [f"L03.{op} F32\n" for op in ("cur_qk_mul", "cur_qk_sum", "cur_qk_sc",
                                               "cur_lse", "lse_cat", "lse_sm")]
    else:
        raise ValueError(kind)
    np.savez(sub / "w.npz", **wd)
    (sub / "q.txt").write_text("".join(lines))
    with MI(ins, outs, name, Platform.LLM_QUANTIZED, ["F32"] * len(ins), weight_file="w.npz") as m:
        args = [m.create_input_op(loc(f"in{i}"), i) for i in range(len(ins))]
        if kind == "gdn":
            ret = _batch_gdn(m, args[0], args[1::2], args[2::2], meta, cfg)
        elif kind == "pre":
            query, key, val, gate = emit_attn_pre_L(m, 3, *args, meta, cfg, batch)
            ret = [query, gate]
            for i in range(batch):
                for t, suffix in ((key, "k"), (val, "v")):
                    ret.append(_sl(m, top, loc, kv, t, [0, i, 0, 0], [1, i + 1, k, hd], f"{suffix}{i}"))
        elif kind == "post":
            args[2] = top.MulConstOp(m.get_tensor_type(att), args[2], const_val=1.0,
                                     loc=loc("gate_bf16"), ip=m.insert_point).output
            ret = list(emit_attn_mid_L(m, 3, *args, meta, cfg, batch, decode=True))
        else:
            for i in (0, 4, 5, 6):
                args[i] = top.MulConstOp(m.get_tensor_type(ins[i]), args[i], const_val=1.0,
                                          loc=loc(f"bf16_{i}"), ip=m.insert_point).output
            ret = [emit_evenodd_splitk_fa(m, "L03.", *args, win, q, k, hd)]
        m.create_return_op(ret)
        return m.print_module()


def _check_batch_qk_norm(text):
    norms = [ln for ln in text.splitlines() if '"tpu.RMSNorm"' in ln]
    if len(norms) != 3 or not all("ginfo =" in ln for ln in norms[1:]):
        raise ValueError("Expected local Q/K RMSNorm kernels as in shift_head")


def _lower_cb(ckpt, sub, kind, batch, win=64):
    sub.mkdir(parents=True, exist_ok=True)
    name = "qwen36_cb_fa" if kind == "fa" else f"qwen36_cb_{kind}_00_b{batch}"
    (sub / f"{name}.mlir").write_text(_batch_mlir(ckpt, sub, kind, batch, win))
    out = sub / f"{name}.bmodel" if kind == "fa" else None
    # opt=2 lowers the B=2 Q/K norms globally, changing BF16 reductions
    # before RoPE. Only this layout needs the alternate grouping search.
    final = _run_tpuc_w4bf16(sub, name, sub / "q.txt", "bm1684x2", out_bm=out,
                             bmodel_only=False, lg_opt=1 if kind == "pre" and batch == 2 else 2)
    if kind == "pre":
        _check_batch_qk_norm(final.read_text())
    keep = parse_final_mlir_weights(final.read_text())[2] if kind != "fa" else None
    for path in sub.glob("*.npz"):
        if path.name != keep:
            path.unlink()
    return final


def _cb_header(path):
    from debugger import bmodel_fbs as fb
    with path.open("rb") as f:
        header = bytearray(f.read(64))
        magic, size, length, binary = struct.unpack_from("<IIIQ", header)
        if (magic, size) != (0xff55aaee, 64) or size + length + binary != path.stat().st_size:
            raise ValueError(f"Invalid BModel: {path}")
        data = bytearray(f.read(length))
    root = fb.Model.GetRootAsModel(data, 0)
    return header, data, [root.Net(i) for i in range(root.NetLength())]


def _cb_owner(path):
    _, buf, nets = _cb_header(path)
    c = nets[0].Parameter(0).CoeffMem()
    block = c.BinaryCoeff()
    raw = np.memmap(path, dtype=np.uint8, mode="r", offset=64 + len(buf) + block.Start(),
                    shape=(block.Size(),))
    layout = [(c.Location(i).Name(), c.Location(i).Offset(), c.Location(i).Size())
              for i in range(c.LocationLength())]
    return raw, layout


def _weight_signatures(path):
    # cnpy writes uncompressed NPY members, sometimes without a usable ZIP64
    # central directory. Stream them once so cloned expert banks never pile up.
    result = {}
    with path.open("rb") as f:
        while f.read(4) == b"PK\x03\x04":
            header = f.read(26)
            name_len, extra = struct.unpack_from("<HH", header, 22)
            key = f.read(name_len).decode().removesuffix(".npy")
            f.seek(extra, 1)
            arr = np.load(f, allow_pickle=False)
            digest = hashlib.sha256(arr)
            digest.update(bytes(-arr.nbytes % 4096))
            result[key] = (digest.digest(), arr.nbytes)
    return result


def _cb_template(final, source, start, count):
    """Match physical lowered tensors to one B=1 layer by full padded SHA-256."""
    text = final.read_text()
    base, size, filename, _, _, weights = parse_final_mlir_weights(text)
    raw, layout = _cb_owner(source)
    refs = layout[start:start + count]
    indices = {}
    for i, (_, off, n) in enumerate(refs):
        indices.setdefault(hashlib.sha256(raw[off:off+n]).digest(), []).append(i)
    signatures = _weight_signatures(final.parent / filename)
    keep, alias, slots, clones = {}, {}, {}, {}
    for key, (line, shape, addr, _) in weights.items():
        digest, length = signatures[key]
        if digest not in indices:
            raise ValueError(f"{key} missing in B=1 owner")
        if (digest, shape) in keep:
            alias[line.split()[0]], clones[addr] = keep[digest, shape]
            text = text.replace(line + "\n", "")
        else:
            keep[digest, shape] = line.split()[0], addr
            slots[key] = (indices[digest].pop(0), addr, shape, length)
    head, body = text.split("func.func @subfunc_0", 1)
    body = re.sub(r"%\d+\b", lambda m: alias.get(m[0], m[0]), body)
    return head + "func.func @subfunc_0" + body, base, size, filename, slots, clones, refs


def _cb_codegen(template, owner, start, name, sub):
    """Rebase an independent static graph onto the complete original coefficient block."""
    text, base, size, filename, slots, clones, refs = template
    raw, layout = _cb_owner(owner)
    targets = layout[start:start + len(refs)]
    if [(a, n) for a, _, n in refs] != [(a, n) for a, _, n in targets]:
        raise ValueError(f"Unexpected coefficient layout for {name}")
    wd, mapping, used = {}, {}, set()
    for key, (index, addr, shape, length) in slots.items():
        _, offset, capacity = targets[index]
        if length > capacity or offset in used:
            raise ValueError(f"Invalid or overlapping weight {key}")
        used.add(offset)
        mapping[addr] = base + offset
        *dims, dtype = shape.split("x")
        dtype = {"bf16": "u2", "ui8": "u1"}[dtype]
        wd[key] = raw[offset:offset+length].view(dtype).reshape(list(map(int, dims)))
    # CoreSplit views carry offsets inside a weight, including lane clones.
    mapping.update({addr: mapping[src] for addr, src in clones.items()})
    starts = sorted(mapping)

    def rebase(match):
        addr = int(match[2])
        if not base <= addr < base + size:
            return match[0]
        src = starts[bisect_right(starts, addr) - 1]
        return match[1] + str(mapping[src] + addr - src) + match[3]

    text = re.sub(r"(,\s*)(\d+)(\s*:\s*i64>)", rebase, text)
    text = text.replace(f" = {size} : i64", f" = {len(raw)} : i64").replace(filename, "owner.npz")
    text = re.sub(r"@qwen36_cb_\w+_00_b[24]\b", "@" + name, text)
    pos = re.search(r"func.func @subfunc_0[^\n]+\{\n", text).end()
    extra = []
    for i, (path, off, n) in enumerate(layout):
        if off in used:
            continue
        key = f"owner_{i}"
        wd[key] = raw[off:off+n]
        extra.append(f'      %extra_{i} = "top.Weight"() {{path = "{path.decode()}"}} : () -> '
                     f'tensor<{n}xui8, {base+off} : i64> loc(#loc{9000+i})')
        text += f'#loc{9000+i} = loc("{key}")\n'
    sub.mkdir(exist_ok=True, parents=True)
    (sub / "owner.mlir").write_text(text[:pos] + "\n".join(extra) + "\n" + text[pos:])
    np.savez(sub / "owner.npz", **wd)
    out = sub / (name + ".bmodel")
    subprocess.run(["tpuc-opt", "owner.mlir", f"--codegen=model_file={out.name} embed_debug_info=False "
                    "model_version=latest bmodel_only=False gdma_check=False rvti=False", "-o", "/dev/null"],
                   cwd=sub, check=True)
    for path in sub.glob("*.npz"):
        path.unlink()
    if not np.array_equal(_cb_owner(out)[0], raw):
        raise ValueError(f"Coefficient mismatch: {name}")
    return out


def _cb_stages(work, base):
    """B=1 layout for 35B-A3B: 25 post-FA, 37 per GDN and 5 pre-FA locations."""
    head = base / "qwen36_shift_head.bmodel"
    middle = base / "qwen36_shift_stage_0.bmodel"
    specs = {"pre": (head, 111, 5), "gdn": (head, 0, 37), "post": (middle, 0, 25)}
    templates = {}
    for kind, spec in specs.items():
        for batch in (2, 4):
            sub = work / f"{kind}{batch}"
            templates[kind, batch] = _cb_template(next(sub.glob("*final.mlir")), *spec)
            for path in sub.glob("*.npz"):
                path.unlink()

    for path, layers in [
        (head, [("gdn", i, 37*i) for i in range(3)] + [("pre", 3, 111)]),
        (middle, [("post", 3, 0)] + [("gdn", 4+i, 25+37*i) for i in range(3)] + [("pre", 7, 136)]),
        (base / "qwen36_shift_tail.bmodel", [("post", 39, 0)]),
    ]:
        output = work / path.name
        original = work / "original.bmodel"
        shutil.copyfile(path, original)
        inputs = [original]
        for kind, layer, start in layers:
            for batch in ((4, 2) if kind == "pre" else (2, 4)):
                name = f"qwen36_cb_{kind}_{layer:02d}_b{batch}"
                print("Compiling", name, flush=True)
                inputs.append(_cb_codegen(templates[kind, batch], path, start, name, work / name))
        subprocess.run(["model_tool", "--combine", *inputs, "-o", output], check=True)
        for f in inputs:
            f.unlink()


def _bind_cb_stage(template, source, output, delta):
    """Reuse the four-core instruction stream only for identical B=1 layouts.

    The source is an entire shift stage including all prefill graphs. Compare
    every byte after its coefficients with the corresponding prefix in the
    extended stage. Net names can change length (L7 -> L11).
    """
    header, buf, nets = _cb_header(template)
    _, src_buf, src = _cb_header(source)
    weights, layout = _cb_owner(source)
    ref, ref_layout = _cb_owner(template)
    if layout != ref_layout or len(weights) != len(ref):
        raise ValueError(f"Incompatible B=1 stage: {source}")
    start = ref.offset - 64 - len(buf)
    size = len(ref)
    check = src[0].Parameter(0).CoeffMem().CheckCodeAsNumpy()
    with template.open("rb") as t, source.open("rb") as f:
        t.seek(ref.offset + size)
        f.seek(weights.offset + size)
        old = f.read()
        if not old or old != t.read(len(old)):
            raise ValueError(f"B=1 instruction mismatch: {source}")
    # Validate each BinaryCoeff reference before binding. The command stream
    # and offsets remain untouched. Only payload, check codes and names change.
    names = []
    for net in nets:
        for j in range(net.ParameterLength()):
            coeff = net.Parameter(j).CoeffMem()
            block = coeff.BinaryCoeff()
            if (block.Start(), block.Size()) != (start, size):
                raise ValueError(f"Unshared coefficients in {template}")
            coeff.CheckCodeAsNumpy()[:] = check
        name = net.Name().decode()
        name = re.sub(r"_stage_0$", f"_stage_{delta // 4}", name)
        name = re.sub(r"_L(\d+)_", lambda m: f"_L{int(m[1])+delta}_", name)
        name = re.sub(r"_(\d\d)_b", lambda m: f"_{int(m[1])+delta:02d}_b", name)
        names.append(name)
        if name.encode() != net.Name():
            ptr = net._tab.Pos + net._tab.Offset(4)
            struct.pack_into("<I", buf, ptr, len(buf) - ptr)
            buf.extend(struct.pack("<I", len(name)) + name.encode() + b"\0")
            buf.extend(bytes(-len(buf) % 4))
    if names[:len(src)] != [n.Name().decode() for n in src]:
        raise ValueError(f"Unexpected network order: {source}")
    buf.extend(bytes(-(len(buf) + 64) % 4096))
    struct.pack_into("<I", header, 8, len(buf))
    with template.open("rb") as t, output.open("wb") as out:
        out.write(header)
        out.write(buf)
        t.seek(ref.offset - start)
        out.write(t.read(start))
        t.seek(size, 1)
        out.write(weights)
        shutil.copyfileobj(t, out, 8 << 20)


def _cb_references(path, *, restore):
    """Let model_tool copy each shift stage's payload once.

    Some model_tool versions re-read the entire 1.7 GB block for every
    parameter alias (~1.3 TB per model). In temporary stage copies only,
    leave the first reference intact and omit the repeated Binary structs.
    Restore their relocated offsets from the combined file by CheckCode.
    """
    _, data, nets = _cb_header(path)
    blocks = {}
    for net in nets:
        for j in range(net.ParameterLength()):
            coeff = net.Parameter(j).CoeffMem()
            if not coeff:
                continue
            key = coeff.CheckCodeAsNumpy().tobytes()
            block = coeff.BinaryCoeff()
            pos = block.Start(), block.Size()
            if not key:
                raise ValueError(f"No coefficient check code in {path}")
            if key not in blocks:
                if not pos[1]:
                    raise ValueError(f"No owner before alias in {path}")
                blocks[key] = pos
            elif restore and not pos[1]:
                # model_tool relocates the start of empty entries as well.
                struct.pack_into("<QQ", data, block._tab.Pos, *blocks[key])
            elif pos != blocks[key]:
                raise ValueError(f"Coefficient reference mismatch in {path}")
            elif not restore:
                struct.pack_into("<QQ", data, block._tab.Pos, 0, 0)
    with path.open("r+b") as f:
        f.seek(64)
        f.write(data)


def _combine_cb(work, base, lm_name, out, cfg):
    # model_tool opens inputs read/write. Never touch the original stages.
    import tempfile
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        paths = []
        for stem in stage_bmodel_names(cfg, lm_head_stem=lm_name):
            source = base / (stem + ".bmodel")
            dest = Path(tmp) / source.name
            if stem.startswith("qwen36_shift_stage_"):
                _bind_cb_stage(work / "qwen36_shift_stage_0.bmodel", source, dest, 4 * int(stem.split("_")[-1]))
            elif stem.startswith("qwen36_shift_"):
                _bind_cb_stage(work / source.name, source, dest, 0)
            else:
                shutil.copyfile(source, dest)
            if stem.startswith("qwen36_shift_"):
                _cb_references(dest, restore=False)
            paths.append(dest)
        for batch in (2, 4):
            lm = work / f"lm{batch}" / "qwen36_lm_head.bmodel"
            if not np.array_equal(_cb_owner(lm)[0], _cb_owner(base / (lm_name + ".bmodel"))[0]):
                raise ValueError("Use the same W4BF16 group-64 LM checkpoint as the base")
            paths.append(lm)
        paths.extend(work / f"fa{w}" / "qwen36_cb_fa.bmodel" for w in DEFAULT_WINDOWS)
        subprocess.run(["model_tool", "--combine", *paths, "-o", out], check=True)
        _cb_references(out, restore=True)


def _verify_cb_model(path):
    nets = {n.Name().decode(): n for n in _cb_header(path)[2]}
    if len(nets) != 204:
        raise ValueError(f"Expected 204 networks, got {len(nets)}")

    def block(p):
        c = p.CoeffMem().BinaryCoeff()
        return c.Start(), c.Size()

    def check(name, owner=None):
        net = nets[name]
        if net.AddrMode() != 2 or net.ParameterLength() != (1 if owner else len(DEFAULT_WINDOWS)):
            raise ValueError(f"Invalid IO_TAG stage inventory for {name}")
        for j in range(net.ParameterLength()):
            p = net.Parameter(j)
            if p.IsDynamic() or p.CpuMemSize() or p.CoreNum() != 4:
                raise ValueError(f"Expected static four-core TPU graph {name}")
            if owner and block(p) != block(nets[owner].Parameter(0)):
                raise ValueError(f"Unshared coefficient block in {name}")
            if not owner and p.CoeffMem():
                raise ValueError(f"Unexpected FA weights in {name}")

    check("qwen36_cb_fa")
    for batch in (2, 4):
        check(f"qwen36_lm_head_b{batch}", "qwen36_lm_head")
        for lid in range(40):
            for kind in (("pre", "post") if lid % 4 == 3 else ("gdn",)):
                stage = lid // 4 + int(kind == "post")
                owner = {0: "head", 10: "tail"}.get(stage, f"stage_{stage-1}")
                check(f"qwen36_cb_{kind}_{lid:02d}_b{batch}", f"qwen36_shift_{owner}")


def extend_decode(ckpt, out_dir, base, lm_name, model_name):
    """Extend a complete 128K W4 stage directory, leaving all B=1 graphs intact."""
    import tempfile
    cfg = json.loads((ckpt / "config.json").read_text())
    if base is None or len(_text_cfg(cfg)["layer_types"]) != 40:
        raise ValueError("Batch decode requires --base_dir and 40 layers")
    manifest = json.loads((base / "model-manifest.json").read_text())
    if (manifest.get("network_count") != 101 or manifest.get("windows") != list(DEFAULT_WINDOWS)
            or manifest.get("capacity") != DEFAULT_CAPACITY or not manifest.get("has_vit")
            or manifest.get("lm_head_quantize") != "w4bf16"):
        raise ValueError("Expected a 101-network 128K W4BF16 base with ViT")
    if base.resolve() == out_dir.resolve():
        raise ValueError("Use a new output directory for batch decode")
    out_dir = out_dir.resolve()
    out = out_dir / (model_name or "qwen36_cb.bmodel")
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        work = Path(tmp)
        for batch in (2, 4):
            for kind in ("pre", "gdn", "post"):
                _lower_cb(ckpt, work / f"{kind}{batch}", kind, batch)
            build_lm_head(ckpt, work / f"lm{batch}", "W4BF16", batch=batch)
        for win in DEFAULT_WINDOWS:
            _lower_cb(ckpt, work / f"fa{win}", "fa", 2, win)
        _cb_stages(work, base)
        _combine_cb(work, base, lm_name, out, cfg)
        for profile in work.glob("**/compiler_profile_*.txt"):
            dst = out_dir / "profiles" / profile.relative_to(work)
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(profile, dst)
    info = subprocess.check_output(["model_tool", "--info", out], text=True)
    (out_dir / f"{out.stem}.log").write_text(info)
    verify_zero_host_mem(info)
    _verify_cb_model(out)
    copy_config_files(ckpt, out_dir)
    embed = base / "embed_w8.bin"
    if embed.is_file():
        shutil.copyfile(embed, out_dir / embed.name)
    else:
        export_embed_w8_bin(ckpt, out_dir / "embed_w8.bin")
    manifest.update(model=out.name, decode_batches=[2, 4], network_count=204)
    (out_dir / "model-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return out


def build_lm_head(ckpt: Path, out_dir: Path, quantize: str = "W8BF16",
                  q_group_size: int | None = None, chip: str = "cv84x6",
                  out_name: str = "qwen36_lm_head.bmodel", only_mlir: bool = False, *, batch: int = 1):
    """Build `qwen36_lm_head` (final zero-centered RMSNorm + 4-way split + TPU ArgMax)."""
    _, loc, StringAttr, top, MLIRImporter, Platform = _mlir_env()
    name = "qwen36_lm_head" + (f"_b{batch}" if batch != 1 else "")
    final_bm = Path(out_dir) / out_name
    if not only_mlir and final_bm.exists():
        return final_bm
    cfg = json.loads((Path(ckpt) / "config.json").read_text())
    tc = _text_cfg(cfg)
    hidden, eps, vocab = int(tc["hidden_size"]), float(tc["rms_norm_eps"]), int(tc["vocab_size"])
    if vocab % 256 != 0:
        raise ValueError(f"Expected vocab_size divisible by 256, got {vocab}")
    chunk = vocab // 4
    q_up = quantize.upper()
    if q_group_size is None:
        q_group_size = 64 if q_up.startswith("W4") else 128

    r = SafetensorsReader(ckpt)
    ldir = Path(out_dir) / f"lm_head_{q_up.lower()}"
    ldir.mkdir(parents=True, exist_ok=True)
    lm_key = "lm_head.weight" if r.exists("lm_head.weight") else "model.language_model.embed_tokens.weight"
    lm_wt = np.ascontiguousarray(r.f32(lm_key).T)  # [hidden, vocab]
    wd = {"final_norm.weight": (1.0 + r.f32("model.language_model.norm.weight")).astype(np.float32)}
    for i in range(4):
        wd[f"lm_w_{i}"] = np.ascontiguousarray(lm_wt[:, i * chunk : (i + 1) * chunk])
    del lm_wt
    np.savez(ldir / "w.npz", **wd)
    del wd

    with MLIRImporter(
        [[1, batch, hidden]], [[batch, chunk]] * 4 + [[batch, 4], [batch, 4]],
        name, Platform.LLM, ["F32"], weight_file="w.npz",
    ) as m:
        T, ip = m.get_tensor_type, m.insert_point
        x_in = m.create_input_op(loc("hidden_states"), 0)
        x_norm = top.RMSNormOp(
            T([1, batch, hidden]), x_in, m.create_weight_op("final_norm.weight", [hidden]),
            eps=eps, loc=loc("final_norm"), ip=ip,
        ).output
        x2d = top.ReshapeOp(T([batch, hidden]), x_norm, shape=[batch, hidden], loc=loc("x2d"), ip=ip).output
        outs = [
            top.MatMulOp(
                T([batch, chunk]), x2d, m.create_weight_op(f"lm_w_{i}", [hidden, chunk]), m.none_op,
                loc=loc(f"lm_p{i}"), ip=ip,
            ).output
            for i in range(4)
        ]
        cat = top.ConcatOp(
            T([batch, 4, chunk]),
            [top.ReshapeOp(T([batch, 1, chunk]), o, shape=[batch, 1, chunk], loc=loc(f"lm_r{i}"), ip=ip).output
             for i, o in enumerate(outs)],
            axis=1, loc=loc("lm_cat"), ip=ip,
        ).output
        am = top.ArgOp(
            T([batch, 4]), T([batch, 4]), cat, axis=2, keepdims=False,
            mode=StringAttr.get("ArgMax"), select_last_index=False, loc=loc("lm_am"), ip=ip,
        )
        m.create_return_op(outs + [am.values, am.indices])
        mlir_path = ldir / f"{name}.mlir"
        mlir_path.write_text(m.print_module())

    if only_mlir:
        return mlir_path
    target = resolve_chip(chip)
    cmd = [
        "model_deploy.py", "--mlir", mlir_path.name, "--chip", target, "--num_core", "4",
        "--quantize", q_up, "--quant_input", "--quant_output",
        "--model", str(final_bm.resolve()),
    ]
    if q_up.startswith(("W4", "W8")):
        cmd += ["--q_group_size", str(int(q_group_size)), "--q_symmetric"]
    subprocess.run(cmd, cwd=ldir, check=True)
    for p in ldir.glob("*.npz"):
        p.unlink(missing_ok=True)
    return final_bm


# ---------------------------------------------------------------------------
# Shared Weight-Free 4-Core Static Prefill Helper Networks
# ---------------------------------------------------------------------------

def build_pf_gdn(ckpt: Path, out_dir: Path, lens=DEFAULT_GDN_LENS,
                 chunk_size: int = DEFAULT_GDN_CHUNK_SIZE, chip: str = "cv84x6", only_mlir: bool = False):
    """Build weight-free 4-core static `qwen36_pf_gdn.bmodel` (3D Schur-Apply C=min(L,32))."""
    final_bm = Path(out_dir) / "qwen36_pf_gdn.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm
    _, loc, _, _, MLIRImporter, Platform = _mlir_env()
    tc = _text_cfg(json.loads((Path(ckpt) / "config.json").read_text()))
    kh, vh, hd = int(tc["linear_num_key_heads"]), int(tc["linear_num_value_heads"]), int(tc["linear_key_head_dim"])
    target = resolve_chip(chip)
    gdir = Path(out_dir) / "pf_gdn"
    gdir.mkdir(parents=True, exist_ok=True)
    bmodels, mlirs = [], []
    for L in lens:
        L = int(L)
        C = min(L, int(chunk_size))
        n_steps = int(math.log2(C))
        stop_step = (n_steps - 1) if C >= 32 else n_steps
        sub = gdir / f"n{L}"
        sub.mkdir(exist_ok=True)
        in_sh = [[1, L, kh, hd], [1, L, kh, hd], [1, L, vh, hd], [1, L, vh], [1, L, vh], [1, vh, hd, hd],
                 [C, C], [1, 1, C, C], [stop_step, 1, C, C], [1, 1, C, C]]
        out_sh = [[1, L, vh, hd], [1, vh, hd, hd]]
        with MLIRImporter(in_sh, out_sh, "qwen36_pf_gdn", Platform.LLM, ["F32"] * 10, weight_file="") as m:
            q, k, v, g, beta, rec0 = [m.create_input_op(loc(n), i) for i, n in enumerate(["q", "k", "v", "g", "beta", "r0"])]
            gc = tuple(m.create_input_op(loc(n), 6 + i) for i, n in enumerate(["tril_t", "tril_inc", "block_masks", "eye"]))
            out, sout = emit_static_chunk_gdn(m, q, k, v, g, beta, rec0, gc, L, kh=kh, vh=vh, d=hd, C=C, prefix="gdn.")
            m.create_return_op([out, sout])
            mp = sub / "qwen36_pf_gdn.mlir"
            mp.write_text(m.print_module())
            mlirs.append(mp)
        if not only_mlir:
            bm = sub / "qwen36_pf_gdn.bmodel"
            subprocess.run([
                "model_deploy.py", "--mlir", "qwen36_pf_gdn.mlir", "--chip", target, "--num_core", "4",
                "--quantize", "BF16", "--quant_input", "--quant_output", "--model", str(bm.resolve()),
            ], cwd=sub, check=True)
            bmodels.append(str(bm))
    if only_mlir:
        return mlirs
    subprocess.run(["model_tool", "--combine", *bmodels, "-o", str(final_bm)], check=True)
    for b in bmodels:
        Path(b).unlink(missing_ok=True)
    return final_bm


def build_pf_res_add(ckpt: Path, out_dir: Path, lens=DEFAULT_PREFILL_LENS,
                     chip: str = "cv84x6", only_mlir: bool = False):
    """Build weight-free 4-core static BF16 residual add `qwen36_pf_res_add.bmodel`."""
    final_bm = Path(out_dir) / "qwen36_pf_res_add.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm
    _, loc, _, top, MLIRImporter, Platform = _mlir_env()
    hidden = int(_text_cfg(json.loads((Path(ckpt) / "config.json").read_text()))["hidden_size"])
    target = resolve_chip(chip)
    adir = Path(out_dir) / "pf_res_add"
    adir.mkdir(parents=True, exist_ok=True)
    bmodels, mlirs = [], []
    for L in lens:
        L = int(L)
        sub = adir / f"n{L}"
        sub.mkdir(exist_ok=True)
        in_sh = [[1, L, hidden], [1, L, hidden]]
        with MLIRImporter(in_sh, [[1, L, hidden]], "qwen36_pf_res_add", Platform.LLM, ["F32", "F32"], weight_file="") as m:
            res_in = m.create_input_op(loc("res_in"), 0)
            moe_in = m.create_input_op(loc("moe_in"), 1)
            out = top.AddOp(m.get_tensor_type([1, L, hidden]), [res_in, moe_in], loc=loc("res_add"), ip=m.insert_point).output
            m.create_return_op([out])
            mp = sub / "qwen36_pf_res_add.mlir"
            mp.write_text(m.print_module())
            mlirs.append(mp)
        if not only_mlir:
            bm = sub / "qwen36_pf_res_add.bmodel"
            subprocess.run([
                "model_deploy.py", "--mlir", "qwen36_pf_res_add.mlir", "--chip", target, "--num_core", "4",
                "--quantize", "BF16", "--quant_input", "--quant_output", "--model", str(bm.resolve()),
            ], cwd=sub, check=True)
            bmodels.append(str(bm))
    if only_mlir:
        return mlirs
    subprocess.run(["model_tool", "--combine", *bmodels, "-o", str(final_bm)], check=True)
    for b in bmodels:
        Path(b).unlink(missing_ok=True)
    return final_bm


def build_pf_fa_causal(ckpt: Path, out_dir: Path, configs=DEFAULT_FA_CAUSAL_CONFIGS,
                       mask_size: int = 128, chip: str = "cv84x6", only_mlir: bool = False):
    """Build 4-core M-tiled causal `qwen36_pf_fa_causal.bmodel` (`mask_size=128`)."""
    final_bm = Path(out_dir) / "qwen36_pf_fa_causal.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm
    _, loc, _, top, MLIRImporter, Platform = _mlir_env()
    tc = _text_cfg(json.loads((Path(ckpt) / "config.json").read_text()))
    qh, kvh, hd = int(tc["num_attention_heads"]), int(tc["num_key_value_heads"]), int(tc["head_dim"])
    qdim = qh * hd
    target = resolve_chip(chip)
    fdir = Path(out_dir) / "pf_fa_causal"
    fdir.mkdir(parents=True, exist_ok=True)
    mask_small = np.triu(np.ones((mask_size, mask_size), dtype=np.float32) * (-1.0e4), k=1)
    np.savez(fdir / "mask.npz", mask_w=mask_small)

    bmodels, mlirs = [], []
    for mq, mk in configs:
        mq, mk = int(mq), int(mk)
        sub = fdir / f"q{mq}_k{mk}"
        sub.mkdir(exist_ok=True)
        in_sh = [[1, mq, qh, hd], [1, mk, kvh, hd], [1, mk, kvh, hd]]
        out_sh = [[1, mq, qdim]]
        with MLIRImporter(in_sh, out_sh, "qwen36_pf_fa_causal", Platform.LLM, ["F32"] * 3, weight_file="../mask.npz") as m:
            T, ip = m.get_tensor_type, m.insert_point
            q, k, v = m.create_input_op(loc("q"), 0), m.create_input_op(loc("k"), 1), m.create_input_op(loc("v"), 2)
            mask_op = m.create_weight_op("mask_w", [mask_size, mask_size])
            fa = top.FAttentionOp(
                T([1, mq, qdim]), q, k, v, mask_op, m.none_op, scale=hd**-0.5,
                batch=1, q_head=qh, kv_head=kvh, dim=hd, mq=mq, mk=mk,
                keep_dims=False, mask_size=mask_size, loc=loc("fa"), ip=ip,
            ).output
            m.create_return_op([fa])
            mp = sub / "qwen36_pf_fa_causal.mlir"
            mp.write_text(m.print_module())
            mlirs.append(mp)
        if not only_mlir:
            bm = sub / "qwen36_pf_fa_causal.bmodel"
            if not (bm.exists() and bm.stat().st_size > 0):
                subprocess.run([
                    "model_deploy.py", "--mlir", "qwen36_pf_fa_causal.mlir", "--chip", target, "--num_core", "4",
                    "--quantize", "BF16", "--quant_input", "--quant_output", "--model", str(bm.resolve()),
                ], cwd=sub, check=True)
            bmodels.append(str(bm))
    if only_mlir:
        return mlirs
    subprocess.run(["model_tool", "--combine", *bmodels, "-o", str(final_bm)], check=True)
    for p in fdir.rglob("*.npz"):
        p.unlink(missing_ok=True)
    for b in bmodels:
        Path(b).unlink(missing_ok=True)
    return final_bm


def build_pf_fa(ckpt: Path, out_dir: Path, configs=None, windows=DEFAULT_WINDOWS,
                chip: str = "cv84x6", only_mlir: bool = False):
    """Build weight-free 4-core static `qwen36_pf_fa.bmodel` with explicit BF16 mask up to 128K."""
    final_bm = Path(out_dir) / "qwen36_pf_fa.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm
    if configs is None:
        configs = default_fa_mask_configs(windows)
    _, loc, _, top, MLIRImporter, Platform = _mlir_env()
    tc = _text_cfg(json.loads((Path(ckpt) / "config.json").read_text()))
    qh, kvh, hd = int(tc["num_attention_heads"]), int(tc["num_key_value_heads"]), int(tc["head_dim"])
    qdim = qh * hd
    target = resolve_chip(chip)
    fdir = Path(out_dir) / "pf_fa"
    fdir.mkdir(parents=True, exist_ok=True)
    bmodels, mlirs = [], []
    for mq, mk in configs:
        mq, mk = int(mq), int(mk)
        sub = fdir / f"q{mq}_k{mk}"
        sub.mkdir(exist_ok=True)
        in_sh = [[1, mq, qh, hd], [1, mk, kvh, hd], [1, mk, kvh, hd], [1, 1, mq, mk]]
        out_sh = [[1, mq, qdim]]
        with MLIRImporter(in_sh, out_sh, "qwen36_pf_fa", Platform.LLM, ["F32"] * 4, weight_file="") as m:
            T, ip = m.get_tensor_type, m.insert_point
            q, k, v, mask = [m.create_input_op(loc(n), i) for i, n in enumerate(["q", "k", "v", "mask"])]
            fa = top.FAttentionOp(
                T([1, mq, qdim]), q, k, v, mask, m.none_op, scale=hd**-0.5,
                batch=1, q_head=qh, kv_head=kvh, dim=hd, mq=mq, mk=mk,
                keep_dims=False, mask_size=0, loc=loc("fa"), ip=ip,
            ).output
            m.create_return_op([fa])
            mp = sub / "qwen36_pf_fa.mlir"
            mp.write_text(m.print_module())
            mlirs.append(mp)
        if not only_mlir:
            bm = sub / "qwen36_pf_fa.bmodel"
            subprocess.run([
                "model_deploy.py", "--mlir", "qwen36_pf_fa.mlir", "--chip", target, "--num_core", "4",
                "--quantize", "BF16", "--quant_input", "--quant_output", "--model", str(bm.resolve()),
            ], cwd=sub, check=True)
            bmodels.append(str(bm))
    if only_mlir:
        return mlirs
    subprocess.run(["model_tool", "--combine", *bmodels, "-o", str(final_bm)], check=True)
    for b in bmodels:
        Path(b).unlink(missing_ok=True)
    return final_bm


def build_pf_expert_mlp(ckpt: Path, out_dir: Path, *, count: int = 1, lens=None,
                        chip: str = "cv84x6", only_mlir: bool = False):
    """Weight-free 4-core static IO_TAG pre-interleaved packed `tpu.A16MatMul` MoE (1x, 2x, 4x)."""
    net_name = "qwen36_pf_expert_mlp" if count == 1 else f"qwen36_pf_expert_mlp_{count}x"
    if lens is None:
        lens = DEFAULT_EXPERT_MLP_LENS if count == 1 else (
            DEFAULT_EXPERT_MLP_2X_LENS if count == 2 else DEFAULT_EXPERT_MLP_4X_LENS
        )
    final_bm = Path(out_dir) / f"{net_name}.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm
    from utils.tpu_info import get_tpu_info
    tc = _text_cfg(json.loads((Path(ckpt) / "config.json").read_text()))
    hidden, inter = int(tc["hidden_size"]), int(tc["moe_intermediate_size"])
    target = resolve_chip(chip)
    lanes = get_tpu_info(target).npu_num
    edir = Path(out_dir) / net_name
    edir.mkdir(parents=True, exist_ok=True)
    bmodels, mlirs = [], []
    for M in lens:
        M = int(M)
        sub = edir / f"m{M}"
        sub.mkdir(exist_ok=True)
        mp = sub / f"{net_name}.mlir"
        mp.write_text(_render_pf_expert_mlp_packed_mlir(M, hidden, inter, lanes, target, net_name, count=count))
        mlirs.append(mp)
        if not only_mlir:
            bm = sub / f"{net_name}.bmodel"
            _compile_tpu_io_tag_bmodel(mp, bm, sub, use_lg=True)
            bmodels.append(str(bm))
    if only_mlir:
        return mlirs
    subprocess.run(["model_tool", "--combine", *bmodels, "-o", str(final_bm)], check=True)
    for b in bmodels:
        Path(b).unlink(missing_ok=True)
    return final_bm


def build_pf_row_gather(ckpt: Path, out_dir: Path, lens=DEFAULT_PF_ROW_GATHER_LENS,
                        src_rows: int = 2048, chip: str = "cv84x6", only_mlir: bool = False):
    final_bm = Path(out_dir) / "qwen36_pf_row_gather.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm
    hidden = int(_text_cfg(json.loads((Path(ckpt) / "config.json").read_text()))["hidden_size"])
    target = resolve_chip(chip)
    gdir = Path(out_dir) / "pf_row_gather"
    gdir.mkdir(parents=True, exist_ok=True)
    bmodels, mlirs = [], []
    for R in lens:
        R = int(R)
        sub = gdir / f"r{R}"
        sub.mkdir(exist_ok=True)
        mp = sub / "qwen36_pf_row_gather.mlir"
        mp.write_text(
            f'#loc = loc(unknown)\n'
            f'module @qwen36_pf_row_gather attributes {{module.FLOPs = 0 : i64, module.addr_mode = "io_tag", '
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
            bm = sub / "qwen36_pf_row_gather.bmodel"
            _compile_tpu_io_tag_bmodel(mp, bm, sub, use_lg=False)
            bmodels.append(str(bm))
    if only_mlir:
        return mlirs
    subprocess.run(["model_tool", "--combine", *bmodels, "-o", str(final_bm)], check=True)
    for b in bmodels:
        Path(b).unlink(missing_ok=True)
    return final_bm


# ---------------------------------------------------------------------------
# Dynamic 4-Core BF16 Vision Tower (`vit`, compatible with native/src/vision.cpp)
# ---------------------------------------------------------------------------

def build_vit(ckpt: Path, out_dir: Path, max_pixels=DEFAULT_MAX_PIXELS,
              chip: str = "cv84x6", only_mlir: bool = False):
    """Build dynamic 4-core BF16 `vit.bmodel` matching `Qwen3_5Converter` & `native/src/vision.cpp`."""
    _, loc, StringAttr, top, MLIRImporter, Platform = _mlir_env()
    final_bm = Path(out_dir) / "vit.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm

    cfg = json.loads((Path(ckpt) / "config.json").read_text())
    tc, vc = _text_cfg(cfg), cfg["vision_config"]
    hidden_size = int(tc["hidden_size"])
    patch_size = int(vc["patch_size"])
    temporal_patch_size = int(vc["temporal_patch_size"])
    spatial_merge_size = int(vc["spatial_merge_size"])
    in_channels = int(vc["in_channels"])
    depth = int(vc["depth"])
    embed_dim = int(vc["hidden_size"])
    vnum_heads = int(vc["num_heads"])
    vhead_dim = embed_dim // vnum_heads
    vinter = int(vc["intermediate_size"])
    num_pos_emb = int(vc["num_position_embeddings"])
    hidden_act = str(vc.get("hidden_act", "gelu_pytorch_tanh"))

    max_pix_area = int(max_pixels[0]) * int(max_pixels[1]) if isinstance(max_pixels, (tuple, list)) else int(max_pixels)
    pm = patch_size * spatial_merge_size
    if max_pix_area <= 0 or max_pix_area % (pm * pm) != 0:
        raise ValueError(f"max_pixels={max_pixels} must be a non-zero multiple of {pm}*{pm}")
    patches = max_pix_area // (patch_size * patch_size)
    patch_dim = in_channels * patch_size * patch_size * temporal_patch_size
    out_tokens = patches // (spatial_merge_size ** 2)

    r = SafetensorsReader(ckpt)
    vdir = Path(out_dir) / "vit"
    vdir.mkdir(parents=True, exist_ok=True)
    vp = "model.visual"

    cos_w, sin_w = _vision_rotary_cos_sin(vhead_dim // 2, patches)
    wd = {
        f"{vp}.rotary.cos.weight": cos_w,
        f"{vp}.rotary.sin.weight": sin_w,
        f"{vp}.patch_embed.proj.weight": np.ascontiguousarray(r.f32(f"{vp}.patch_embed.proj.weight").reshape(embed_dim, patch_dim).T),
        f"{vp}.patch_embed.proj.bias": r.f32(f"{vp}.patch_embed.proj.bias"),
        f"{vp}.pos_embed.weight": r.f32(f"{vp}.pos_embed.weight"),
        f"{vp}.merger.norm.weight": r.f32(f"{vp}.merger.norm.weight"),
        f"{vp}.merger.norm.bias": r.f32(f"{vp}.merger.norm.bias"),
        f"{vp}.merger.linear_fc1.weight": np.ascontiguousarray(r.f32(f"{vp}.merger.linear_fc1.weight").T),
        f"{vp}.merger.linear_fc1.bias": r.f32(f"{vp}.merger.linear_fc1.bias"),
        f"{vp}.merger.linear_fc2.weight": np.ascontiguousarray(r.f32(f"{vp}.merger.linear_fc2.weight").T),
        f"{vp}.merger.linear_fc2.bias": r.f32(f"{vp}.merger.linear_fc2.bias"),
    }
    for i in range(depth):
        bp = f"{vp}.blocks.{i}"
        for ln in ("norm1", "norm2"):
            wd[f"{bp}.{ln}.weight"] = r.f32(f"{bp}.{ln}.weight")
            wd[f"{bp}.{ln}.bias"] = r.f32(f"{bp}.{ln}.bias")
        for lin in ("attn.proj", "mlp.linear_fc1", "mlp.linear_fc2"):
            wd[f"{bp}.{lin}.weight"] = np.ascontiguousarray(r.f32(f"{bp}.{lin}.weight").T)
            wd[f"{bp}.{lin}.bias"] = r.f32(f"{bp}.{lin}.bias")
        qkv_w = r.f32(f"{bp}.attn.qkv.weight").reshape(3 * embed_dim, embed_dim)
        qkv_b = r.f32(f"{bp}.attn.qkv.bias").reshape(3 * embed_dim)
        for idx_s, nm in enumerate(("q", "k", "v")):
            wd[f"{bp}.attn.{nm}.weight"] = np.ascontiguousarray(qkv_w[idx_s * embed_dim:(idx_s + 1) * embed_dim, :].T)
            wd[f"{bp}.attn.{nm}.bias"] = np.ascontiguousarray(qkv_b[idx_s * embed_dim:(idx_s + 1) * embed_dim])
    np.savez(vdir / "vit_top_weights.npz", **wd)
    del wd

    input_shapes = [[patches, patch_dim], [patches, 2], [patches, 4], [patches, 4, 1]]
    input_types = ["F32", "INT32", "INT32", "F32"]
    with MLIRImporter(input_shapes, [[out_tokens, hidden_size]], "vit", Platform.LLM, input_types, weight_file="vit_top_weights.npz") as m:
        T, ip = m.get_tensor_type, m.insert_point

        def ln_op(x, path):
            sh = list(x.type.shape)
            nsh = [1] * (len(sh) - 1) + [sh[-1]]
            return top.LayerNormOp(
                T(sh), x, m.create_weight_op(path + ".weight", nsh), m.create_weight_op(path + ".bias", nsh),
                normalized_shape=[sh[-1]], axis=len(sh) - 1, eps=1e-6, loc=loc(path), ip=ip,
            ).output

        def mm_op(x, path, w_sh, o_sh):
            b_sh = [1] * (len(o_sh) - 1) + [o_sh[-1]]
            return top.MatMulOp(
                T(o_sh), x, m.create_weight_op(path + ".weight", w_sh), m.create_weight_op(path + ".bias", b_sh),
                do_relu=False, loc=loc(path), ip=ip,
            ).output

        in0 = m.create_input_op(loc("input_states"), 0)
        in1 = m.create_input_op(loc("position_ids"), 1)
        in2 = m.create_input_op(loc("pos_idx"), 2)
        in3 = m.create_input_op(loc("pos_weight"), 3)

        x = mm_op(in0, f"{vp}.patch_embed.proj", [patch_dim, embed_dim], [patches, embed_dim])
        pos_w = m.create_weight_op(f"{vp}.pos_embed.weight", [num_pos_emb, embed_dim])
        pos_g = top.GatherOp(T([patches, 4, embed_dim]), pos_w, in2, axis=0, loc=loc(f"{vp}.pos_embed"), ip=ip).output
        pos_m = top.MulOp(T([patches, 4, embed_dim]), [pos_g, in3], loc=loc(f"{vp}.pos_embed.mul"), ip=ip).output
        pos_s = top.ReduceOp(T([patches, embed_dim]), pos_m, axes=[1], keepdims=False, mode=StringAttr.get("ReduceSum"), loc=loc(f"{vp}.pos_embed.sum"), ip=ip).output
        x = top.AddOp(T([patches, embed_dim]), [x, pos_s], loc=loc(f"{vp}.pos_embed.add"), ip=ip).output

        def make_rot(tag):
            rw = m.create_weight_op(f"{vp}.rotary.{tag}.weight", [patches, vhead_dim // 4])
            g = top.GatherOp(T([patches, 2, vhead_dim // 4]), rw, in1, axis=0, loc=loc(f"{vp}.rotary.{tag}"), ip=ip).output
            rs = top.ReshapeOp(T([1, patches, 1, vhead_dim // 2]), g, shape=[1, -1, 1, vhead_dim // 2], loc=loc(f"{vp}.rotary.{tag}.reshape"), ip=ip).output
            return top.TileOp(T([1, patches, 1, vhead_dim]), rs, tile=[1, 1, 1, 2], loc=loc(f"{vp}.rotary.{tag}.tile"), ip=ip).output

        cos_op, sin_op = make_rot("cos"), make_rot("sin")
        qk_sh, qk_rs = [1, patches, vnum_heads, vhead_dim], [1, -1, vnum_heads, vhead_dim]

        for i in range(depth):
            bp = f"{vp}.blocks.{i}"
            n1 = ln_op(x, f"{bp}.norm1")
            qo = top.ReshapeOp(T(qk_sh), mm_op(n1, f"{bp}.attn.q", [embed_dim, embed_dim], [patches, embed_dim]), shape=qk_rs, loc=loc(f"{bp}.attn.q.reshape"), ip=ip).output
            ko = top.ReshapeOp(T(qk_sh), mm_op(n1, f"{bp}.attn.k", [embed_dim, embed_dim], [patches, embed_dim]), shape=qk_rs, loc=loc(f"{bp}.attn.k.reshape"), ip=ip).output
            vo = top.ReshapeOp(T(qk_sh), mm_op(n1, f"{bp}.attn.v", [embed_dim, embed_dim], [patches, embed_dim]), shape=qk_rs, loc=loc(f"{bp}.attn.v.reshape"), ip=ip).output
            qo = top.RopeOp(T(qk_sh), qo, sin_op, cos_op, force_f32=True, rope_mode=StringAttr.get("contiguous_halves"), loc=loc(f"{bp}.attn.q.rotary"), ip=ip).output
            ko = top.RopeOp(T(qk_sh), ko, sin_op, cos_op, force_f32=True, rope_mode=StringAttr.get("contiguous_halves"), loc=loc(f"{bp}.attn.k.rotary"), ip=ip).output
            fa = top.FAttentionOp(
                T(qk_sh), qo, ko, vo, m.none_op, m.none_op, scale=vhead_dim**-0.5,
                batch=1, q_head=vnum_heads, kv_head=vnum_heads, dim=vhead_dim,
                mq=patches, mk=patches, keep_dims=True, loc=loc(f"{bp}.fattention"), ip=ip,
            ).output
            fa = top.ReshapeOp(T([patches, embed_dim]), fa, shape=[-1, embed_dim], loc=loc(f"{bp}.fattention.reshape"), ip=ip).output
            ao = mm_op(fa, f"{bp}.attn.proj", [embed_dim, embed_dim], [patches, embed_dim])
            x = top.AddOp(T([patches, embed_dim]), [x, ao], loc=loc(f"{bp}.attn.proj.add"), ip=ip).output

            n2 = ln_op(x, f"{bp}.norm2")
            fc1 = mm_op(n2, f"{bp}.mlp.linear_fc1", [embed_dim, vinter], [patches, vinter])
            if hidden_act == "gelu_pytorch_tanh":
                act = top.GELUOp(T([patches, vinter]), fc1, approx_mode=StringAttr.get("tanh"), loc=loc(f"{bp}.mlp.linear_fc1.gelu"), ip=ip).output
            else:
                act = top.GELUOp(T([patches, vinter]), fc1, loc=loc(f"{bp}.mlp.linear_fc1.gelu"), ip=ip).output
            fc2 = mm_op(act, f"{bp}.mlp.linear_fc2", [vinter, embed_dim], [patches, embed_dim])
            x = top.AddOp(T([patches, embed_dim]), [x, fc2], loc=loc(f"{bp}.mlp.linear_fc2.add"), ip=ip).output

        out_dim = embed_dim * (spatial_merge_size ** 2)
        m_n = ln_op(x, f"{vp}.merger.norm")
        m_r = top.ReshapeOp(T([out_tokens, out_dim]), m_n, shape=[-1, out_dim], loc=loc(f"{vp}.merger.linear_fc1.preshape"), ip=ip).output
        m_1 = mm_op(m_r, f"{vp}.merger.linear_fc1", [out_dim, out_dim], [out_tokens, out_dim])
        m_a = top.GELUOp(T([out_tokens, out_dim]), m_1, loc=loc(f"{vp}.merger.linear_fc1.gelu"), ip=ip).output
        m_2 = mm_op(m_a, f"{vp}.merger.linear_fc2", [out_dim, hidden_size], [out_tokens, hidden_size])
        m.create_return_op([m_2])
        mlir_path = vdir / "vit.mlir"
        mlir_path.write_text(m.print_module())

    if only_mlir:
        return mlir_path
    target = resolve_chip(chip)
    subprocess.run([
        "model_deploy.py", "--mlir", "vit.mlir", "--chip", target, "--num_core", "4",
        "--quantize", "BF16", "--quant_output", "--dynamic", "--model", str(final_bm.resolve()),
    ], cwd=vdir, check=True)
    for p in vdir.glob("*.npz"):
        p.unlink(missing_ok=True)
    return final_bm


# ---------------------------------------------------------------------------
# Inventory, Combine, Manifest & CLI Converter
# ---------------------------------------------------------------------------

def expected_network_names(cfg: dict, include_vit: bool = True) -> list[str]:
    tc = _text_cfg(cfg)
    num_layers = len(tc["layer_types"])
    stages = num_layers // 4
    names = ["qwen36_shift_head"]
    names += [f"qwen36_shift_stage_{s}" for s in range(stages - 1)]
    names += [
        "qwen36_shift_tail",
        "qwen36_lm_head",
        "qwen36_pf_gdn",
        "qwen36_pf_res_add",
        "qwen36_pf_fa_causal",
        "qwen36_pf_fa",
        "qwen36_pf_expert_mlp",
        "qwen36_pf_expert_mlp_2x",
        "qwen36_pf_expert_mlp_4x",
        "qwen36_pf_row_gather",
    ]
    for lid in range(num_layers):
        names.append(f"qwen36_pf_L{lid}_pre")
        names.append(f"qwen36_pf_L{lid}_mid")
    if include_vit and "vision_config" in cfg:
        names.append("vit")
    return names


def stage_bmodel_names(cfg: dict, include_vit: bool = True, lm_head_stem: str = "qwen36_lm_head") -> list[str]:
    tc = _text_cfg(cfg)
    stages = len(tc["layer_types"]) // 4
    parts = ["qwen36_shift_head"]
    parts += [f"qwen36_shift_stage_{s}" for s in range(stages - 1)]
    parts += [
        "qwen36_shift_tail",
        lm_head_stem,
        "qwen36_pf_gdn",
        "qwen36_pf_res_add",
        "qwen36_pf_fa_causal",
        "qwen36_pf_fa",
        "qwen36_pf_expert_mlp",
        "qwen36_pf_expert_mlp_2x",
        "qwen36_pf_expert_mlp_4x",
        "qwen36_pf_row_gather",
    ]
    if include_vit and "vision_config" in cfg:
        parts.append("vit")
    return parts


def copy_config_files(ckpt: Path, out_dir: Path) -> Path:
    cfg_dst = Path(out_dir) / "config"
    cfg_dst.mkdir(parents=True, exist_ok=True)
    for fn in CONFIG_FILES:
        src = Path(ckpt) / fn
        if src.is_file():
            shutil.copy2(src, cfg_dst / fn)
    return cfg_dst


def build_manifest(cfg: dict, model_name: str, capacity: int, windows,
                   prefill_lens=DEFAULT_PREFILL_LENS, gdn_lens=DEFAULT_GDN_LENS,
                   gdn_chunk_size: int = DEFAULT_GDN_CHUNK_SIZE,
                   fa_causal_configs=None, fa_configs=None,
                   include_vit: bool = True, max_pixels=DEFAULT_MAX_PIXELS,
                   lm_head_quantize: str = "w8bf16") -> dict:
    tc = _text_cfg(cfg)
    if fa_causal_configs is None:
        fa_causal_configs = default_fa_causal_configs(capacity)
    if fa_configs is None:
        fa_configs = default_fa_mask_configs(windows)
    has_vit = bool(include_vit and "vision_config" in cfg)
    names = expected_network_names(cfg, include_vit=has_vit)
    return {
        "schema": "qwen36-moe-fused4-v1",
        "indexer": "qwen36-moe-fused4",
        "model_type": str(cfg.get("model_type", "qwen3_5_moe")),
        "model": model_name,
        "capacity": int(capacity),
        "hidden_size": int(tc["hidden_size"]),
        "num_layers": int(len(tc["layer_types"])),
        "num_experts": int(tc["num_experts"]),
        "num_experts_per_tok": int(tc["num_experts_per_tok"]),
        "moe_intermediate_size": int(tc["moe_intermediate_size"]),
        "shared_expert_intermediate_size": int(tc["shared_expert_intermediate_size"]),
        "vocab_size": int(tc["vocab_size"]),
        "windows": [int(w) for w in windows],
        "shift_stage": True,
        "split_k_fa": True,
        "split_k_mode": "even_odd_lse",
        "batched_prefill": True,
        "prefill_lens": [int(x) for x in prefill_lens],
        "gdn_lens": [int(x) for x in gdn_lens],
        "gdn_chunk_size": int(gdn_chunk_size),
        "fa_causal_configs": [[int(q), int(k)] for q, k in fa_causal_configs],
        "fa_configs": [[int(q), int(k)] for q, k in fa_configs],
        "expert_mlp_lens": [int(x) for x in DEFAULT_EXPERT_MLP_LENS],
        "expert_mlp_2x_lens": [int(x) for x in DEFAULT_EXPERT_MLP_2X_LENS],
        "expert_mlp_4x_lens": [int(x) for x in DEFAULT_EXPERT_MLP_4X_LENS],
        "pf_row_gather_lens": [int(x) for x in DEFAULT_PF_ROW_GATHER_LENS],
        "embed_layout": "cpu_w8",
        "embed_file": "embed_w8.bin",
        "rope_layout": "cpu",
        "lm_head_argmax": True,
        "lm_head_quantize": lm_head_quantize.lower(),
        "has_vit": has_vit,
        "max_pixels": [int(max_pixels[0]), int(max_pixels[1])] if has_vit else None,
        "network_count": len(names),
    }


def verify_zero_host_mem(model_info_text: str):
    """Fail compilation if the combined BModel requires any host memory (CPU fallback)."""
    m = re.search(r"host mem size:\s*(\d+)", model_info_text)
    if not m:
        raise RuntimeError("Could not find 'host mem size:' in model_tool --info output")
    if int(m.group(1)) != 0:
        raise RuntimeError(f"Non-zero host mem size in combined BModel: {m.group(0)}")


def combine_all(out_dir: Path, ckpt: Path, capacity: int = DEFAULT_CAPACITY, windows=None,
                prefill_lens=DEFAULT_PREFILL_LENS, gdn_lens=DEFAULT_GDN_LENS,
                gdn_chunk_size: int = DEFAULT_GDN_CHUNK_SIZE,
                fa_causal_configs=None, fa_configs=None,
                include_vit: bool = True, max_pixels=DEFAULT_MAX_PIXELS,
                lm_head_quantize: str = "w8bf16", lm_head_stem: str = "qwen36_lm_head",
                model_name: str | None = None, manifest_name: str = "model-manifest.json") -> Path:
    out_dir, ckpt = Path(out_dir), Path(ckpt)
    cfg = json.loads((ckpt / "config.json").read_text())
    windows = stage_windows(capacity) if windows is None else tuple(int(w) for w in windows)
    if fa_causal_configs is None:
        fa_causal_configs = default_fa_causal_configs(capacity)
    if fa_configs is None:
        fa_configs = default_fa_mask_configs(windows)
    has_vit = bool(include_vit and "vision_config" in cfg)

    parts = stage_bmodel_names(cfg, include_vit=has_vit, lm_head_stem=lm_head_stem)
    bmodels = []
    for name in parts:
        bm = out_dir / f"{name}.bmodel"
        if not bm.is_file():
            raise FileNotFoundError(f"Missing component bmodel: {bm}")
        bmodels.append(str(bm))

    if not model_name:
        tag = ckpt.name.lower().replace("_", "-")
        model_name = f"{tag}_w4bf16_seq{capacity}_cv84x6_4core_fused4.bmodel"
    final_bm = out_dir / model_name
    subprocess.run(["model_tool", "--combine", *bmodels, "-o", str(final_bm)], check=True)
    info = subprocess.check_output(["model_tool", "--info", str(final_bm)], text=True)
    (out_dir / f"{final_bm.stem}.log").write_text(info)
    verify_zero_host_mem(info)
    copy_config_files(ckpt, out_dir)
    manifest = build_manifest(
        cfg, model_name, capacity, windows,
        prefill_lens=prefill_lens, gdn_lens=gdn_lens, gdn_chunk_size=gdn_chunk_size,
        fa_causal_configs=fa_causal_configs, fa_configs=fa_configs,
        include_vit=has_vit, max_pixels=max_pixels, lm_head_quantize=lm_head_quantize,
    )
    (out_dir / manifest_name).write_text(json.dumps(manifest, indent=2) + "\n")
    return final_bm


def build_all(ckpt: Path, out_dir: Path, capacity: int = DEFAULT_CAPACITY, windows=None,
              prefill_lens=DEFAULT_PREFILL_LENS, gdn_lens=DEFAULT_GDN_LENS,
              gdn_chunk_size: int = DEFAULT_GDN_CHUNK_SIZE,
              fa_causal_configs=None, fa_configs=None,
              include_vit: bool = True, max_pixels=DEFAULT_MAX_PIXELS,
              lm_head_quantize: str = "W8BF16", chip: str = "cv84x6",
              workers: int = 4, model_name: str | None = None, only_mlir: bool = False) -> Path:
    """Build all components (up to `workers` parallel threads), export embed_w8.bin, and combine."""
    ckpt, out_dir = Path(ckpt), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ckpt / "config.json").read_text())
    tc = _text_cfg(cfg)
    num_layers = len(tc["layer_types"])
    if num_layers % 4 != 0:
        raise ValueError(f"Expected num_layers divisible by 4, got {num_layers}")
    stages = num_layers // 4
    windows = stage_windows(capacity) if windows is None else tuple(int(w) for w in windows)
    if fa_causal_configs is None:
        fa_causal_configs = default_fa_causal_configs(capacity)
    if fa_configs is None:
        fa_configs = default_fa_mask_configs(windows)
    has_vit = bool(include_vit and "vision_config" in cfg)

    tasks = []
    for s in range(stages - 1):
        tasks.append((
            f"shift_stage_{s}",
            lambda s=s: build_shift_stage(s, ckpt, out_dir, windows=windows, prefill_lens=prefill_lens, chip=chip, only_mlir=only_mlir),
        ))
    tasks.append(("shift_head", lambda: build_shift_head(ckpt, out_dir, prefill_lens=prefill_lens, chip=chip, only_mlir=only_mlir)))
    if has_vit:
        tasks.append(("vit", lambda: build_vit(ckpt, out_dir, max_pixels=max_pixels, chip=chip, only_mlir=only_mlir)))
    tasks.extend([
        ("shift_tail", lambda: build_shift_tail(ckpt, out_dir, windows=windows, prefill_lens=prefill_lens, chip=chip, only_mlir=only_mlir)),
        ("pf_fa", lambda: build_pf_fa(ckpt, out_dir, configs=fa_configs, windows=windows, chip=chip, only_mlir=only_mlir)),
        ("pf_fa_causal", lambda: build_pf_fa_causal(ckpt, out_dir, configs=fa_causal_configs, chip=chip, only_mlir=only_mlir)),
        ("pf_gdn", lambda: build_pf_gdn(ckpt, out_dir, lens=gdn_lens, chunk_size=gdn_chunk_size, chip=chip, only_mlir=only_mlir)),
        ("lm_head", lambda: build_lm_head(ckpt, out_dir, quantize=lm_head_quantize, chip=chip, only_mlir=only_mlir)),
        ("pf_expert_mlp_4x", lambda: build_pf_expert_mlp(ckpt, out_dir, count=4, chip=chip, only_mlir=only_mlir)),
        ("pf_expert_mlp_2x", lambda: build_pf_expert_mlp(ckpt, out_dir, count=2, chip=chip, only_mlir=only_mlir)),
        ("pf_expert_mlp", lambda: build_pf_expert_mlp(ckpt, out_dir, count=1, chip=chip, only_mlir=only_mlir)),
        ("pf_res_add", lambda: build_pf_res_add(ckpt, out_dir, lens=prefill_lens, chip=chip, only_mlir=only_mlir)),
        ("pf_row_gather", lambda: build_pf_row_gather(ckpt, out_dir, chip=chip, only_mlir=only_mlir)),
        ("embed_w8", lambda: export_embed_w8_bin(ckpt, out_dir / "embed_w8.bin")),
    ])

    if only_mlir or workers <= 1:
        for label, fn in tasks:
            print(f"[qwen36_moe_fused4] building {label} ...", flush=True)
            fn()
    else:
        max_pix_arg = f"{int(max_pixels[0])},{int(max_pixels[1])}"
        this_file = str(Path(__file__).resolve())
        py_root = str(Path(__file__).resolve().parents[1])
        # Spawn isolated subprocess per component so C++ MLIR Context / Python bindings never race across threads.
        def _run_part_subproc(part_label: str) -> str:
            cmd = [
                sys.executable, "-c",
                f"import tpu_mlir, runpy, sys; sys.path.insert(0, {py_root!r}); "
                f"sys.argv = sys.argv[1:]; runpy.run_path({this_file!r}, run_name='__main__')",
                this_file,
                "-m", str(ckpt), "-o", str(out_dir), "-s", str(capacity), "-c", str(chip),
                "--part", part_label, "--lm_head_quantize", str(lm_head_quantize),
                "--max_pixels", max_pix_arg,
            ]
            if not has_vit:
                cmd.append("--llm_only")
            subprocess.run(cmd, check=True)
            return part_label

        with concurrent.futures.ThreadPoolExecutor(max_workers=int(workers)) as pool:
            futs = {pool.submit(_run_part_subproc, label): label for label, _ in tasks}
            for fut in concurrent.futures.as_completed(futs):
                label = futs[fut]
                res = fut.result()
                print(f"[qwen36_moe_fused4] finished {label}: {res}", flush=True)

    if only_mlir:
        return out_dir
    return combine_all(
        out_dir, ckpt, capacity=capacity, windows=windows,
        prefill_lens=prefill_lens, gdn_lens=gdn_lens, gdn_chunk_size=gdn_chunk_size,
        fa_causal_configs=fa_causal_configs, fa_configs=fa_configs,
        include_vit=has_vit, max_pixels=max_pixels,
        lm_head_quantize=lm_head_quantize, model_name=model_name,
    )


class Qwen3_6MoeFused4CoreConverter:
    """`llm_convert.py` adapter for Qwen3.6-35B-A3B MoE 4-core static fusion (`--fused4`)."""

    def __init__(self, args, config, loader=None):
        self.args = args
        self.config = config
        self.loader = loader

    def validate(self):
        chip = str(getattr(self.args, "chip", "")).lower()
        if chip not in ("cv84x6", "cv84x2", "bm1684x2"):
            raise ValueError(f"Qwen3_6MoeFused4Core only supports cv84x6/bm1684x2, got {chip!r}")
        if getattr(self.args, "dynamic", False):
            raise ValueError("Qwen3_6MoeFused4Core requires static compilation (--dynamic is not supported)")
        if int(getattr(self.args, "batch", 1)) != 1:
            raise ValueError(f"Qwen3_6MoeFused4Core only supports batch=1, got {self.args.batch}")
        if int(getattr(self.args, "num_device", 1)) != 1:
            raise ValueError(f"Qwen3_6MoeFused4Core only supports num_device=1, got {self.args.num_device}")
        seq = int(getattr(self.args, "seq_length", 0))
        if seq < 256 or seq > 131072 or seq % 64 != 0:
            raise ValueError(f"Qwen3_6MoeFused4Core requires seq_length in [256, 131072] multiple of 64, got {seq}")
        tc = getattr(self.config, "text_config", self.config)
        layer_types = getattr(tc, "layer_types", None)
        if layer_types is not None:
            if len(layer_types) % 4 != 0:
                raise ValueError(f"Expected layer_types multiple of 4, got {len(layer_types)}")
            for i, lt in enumerate(layer_types):
                want = "full_attention" if (i % 4 == 3) else "linear_attention"
                if lt != want:
                    raise ValueError(f"Layer {i} expected {want}, got {lt}")
        if not getattr(self.args, "llm_only", False):
            vc = getattr(self.config, "vision_config", None)
            if vc is not None:
                pm = int(vc.patch_size) * int(vc.spatial_merge_size)
                ms = getattr(self.args, "max_shape", list(DEFAULT_MAX_PIXELS))
                if len(ms) != 2 or (int(ms[0]) * int(ms[1])) % (pm * pm) != 0:
                    raise ValueError(f"max_shape {ms} must be divisible by {pm}*{pm}")

    def run(self):
        self.validate()
        seq = int(self.args.seq_length)
        max_shape = tuple(getattr(self.args, "max_shape", DEFAULT_MAX_PIXELS))
        workers = int(os.environ.get("QWEN36_FUSED4_WORKERS", "4"))
        lm_q = os.environ.get("QWEN36_LM_HEAD_QUANTIZE", "W8BF16")
        return build_all(
            Path(self.args.model_path),
            Path(self.args.out_dir),
            capacity=seq,
            include_vit=not getattr(self.args, "llm_only", False),
            max_pixels=max_shape,
            lm_head_quantize=lm_q,
            chip=self.args.chip,
            workers=workers,
            only_mlir=getattr(self.args, "only_mlir", False),
        )


def _main():
    ap = argparse.ArgumentParser(description="Compile Qwen3.6-35B-A3B 128K 4-core static fused BModel")
    ap.add_argument("-m", "--model_path", required=True, type=Path)
    ap.add_argument("-o", "--out_dir", required=True, type=Path)
    ap.add_argument("-s", "--seq_length", type=int, default=DEFAULT_CAPACITY)
    ap.add_argument("-c", "--chip", default="cv84x6")
    ap.add_argument("--part", default="all",
                    help="all|embed_w8|lm_head|pf_gdn|pf_res_add|pf_fa_causal|pf_fa|pf_expert_mlp|"
                         "pf_expert_mlp_2x|pf_expert_mlp_4x|pf_row_gather|vit|shift_head|shift_tail|"
                         "shift_stage_0..8|combine|batch")
    ap.add_argument("--lm_head_quantize", default="W8BF16", choices=["W8BF16", "W4BF16", "BF16"])
    ap.add_argument("--lm_head_name", default="qwen36_lm_head.bmodel")
    ap.add_argument("--base_dir", type=Path, help="Existing 128K W4 shift/PF/ViT stages")
    ap.add_argument("--max_pixels", default="768,768")
    ap.add_argument("--llm_only", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--model_name", default=None)
    ap.add_argument("--only_mlir", action="store_true")
    args = ap.parse_args()

    max_pix = tuple(int(x) for x in args.max_pixels.split(","))
    wins = stage_windows(args.seq_length)
    fa_c = default_fa_causal_configs(args.seq_length)
    fa_m = default_fa_mask_configs(wins)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.part == "all":
        res = build_all(
            args.model_path, args.out_dir, capacity=args.seq_length, windows=wins,
            fa_causal_configs=fa_c, fa_configs=fa_m, include_vit=not args.llm_only,
            max_pixels=max_pix, lm_head_quantize=args.lm_head_quantize,
            chip=args.chip, workers=args.workers, model_name=args.model_name, only_mlir=args.only_mlir,
        )
    elif args.part == "batch":
        res = extend_decode(args.model_path, args.out_dir, args.base_dir, Path(args.lm_head_name).stem, args.model_name)
    elif args.part == "embed_w8":
        res = export_embed_w8_bin(args.model_path, args.out_dir / "embed_w8.bin")
    elif args.part == "lm_head":
        res = build_lm_head(args.model_path, args.out_dir, quantize=args.lm_head_quantize,
                            chip=args.chip, out_name=args.lm_head_name, only_mlir=args.only_mlir)
    elif args.part == "pf_gdn":
        res = build_pf_gdn(args.model_path, args.out_dir, chip=args.chip, only_mlir=args.only_mlir)
    elif args.part == "pf_res_add":
        res = build_pf_res_add(args.model_path, args.out_dir, chip=args.chip, only_mlir=args.only_mlir)
    elif args.part == "pf_fa_causal":
        res = build_pf_fa_causal(args.model_path, args.out_dir, configs=fa_c, chip=args.chip, only_mlir=args.only_mlir)
    elif args.part == "pf_fa":
        res = build_pf_fa(args.model_path, args.out_dir, configs=fa_m, windows=wins, chip=args.chip, only_mlir=args.only_mlir)
    elif args.part == "pf_expert_mlp":
        res = build_pf_expert_mlp(args.model_path, args.out_dir, count=1, chip=args.chip, only_mlir=args.only_mlir)
    elif args.part == "pf_expert_mlp_2x":
        res = build_pf_expert_mlp(args.model_path, args.out_dir, count=2, chip=args.chip, only_mlir=args.only_mlir)
    elif args.part == "pf_expert_mlp_4x":
        res = build_pf_expert_mlp(args.model_path, args.out_dir, count=4, chip=args.chip, only_mlir=args.only_mlir)
    elif args.part == "pf_row_gather":
        res = build_pf_row_gather(args.model_path, args.out_dir, chip=args.chip, only_mlir=args.only_mlir)
    elif args.part == "vit":
        res = build_vit(args.model_path, args.out_dir, max_pixels=max_pix, chip=args.chip, only_mlir=args.only_mlir)
    elif args.part == "shift_head":
        res = build_shift_head(args.model_path, args.out_dir, chip=args.chip, only_mlir=args.only_mlir)
    elif args.part == "shift_tail":
        res = build_shift_tail(args.model_path, args.out_dir, windows=wins, chip=args.chip, only_mlir=args.only_mlir)
    elif args.part.startswith("shift_stage_"):
        sidx = int(args.part.split("_")[-1])
        res = build_shift_stage(sidx, args.model_path, args.out_dir, windows=wins, chip=args.chip, only_mlir=args.only_mlir)
    elif args.part == "combine":
        res = combine_all(
            args.out_dir, args.model_path, capacity=args.seq_length, windows=wins,
            fa_causal_configs=fa_c, fa_configs=fa_m, include_vit=not args.llm_only,
            max_pixels=max_pix, lm_head_quantize=args.lm_head_quantize,
            lm_head_stem=Path(args.lm_head_name).stem, model_name=args.model_name,
        )
    else:
        raise ValueError(f"Unknown --part: {args.part}")
    print(f"[qwen36_moe_fused4] OK: {res}", flush=True)


if __name__ == "__main__":
    _main()
