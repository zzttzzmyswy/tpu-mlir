"""Compile MiniCPM-V-4.7-35B-A3B-AWQ into a self-contained 4-core static fused CV84X6 BModel.

Architecture highlights (zero PLE, zero HyperConnections, zero QSA, 100% host_mem=0):
1. Half-layer shifted 4-core static Decode (`minicpmv47_shift_head`, `minicpmv47_shift_stage_0..8`,
   `minicpmv47_shift_tail`): Zero-Concat multi-window static FAttention up to 128K (`seq=131072`),
   lossless compressed-tensors W4 expert unpacking (`top.MlpOp`, unsplit `mi=512`), iterative
   HAU-free exact Top-8 routing, Qwen3.5 zero-centered RMSNorm (`1+w`), and GDN `SiLU(z)` gating.
   All 12 Decode launches can be submitted in one async burst with zero mid-token syncs.
2. Zero-copy batched 4-core static Prefill (`minicpmv47_pf_L{0..39}_{pre,mid}` remapped onto the
   owning shift stage's `coeff_mem` for 0 extra weight bytes), shared weight-free 3D Schur-Apply
   GDN (`L=4..1024`), 18-IO 4x/2x/1x pre-interleaved packed `tpu.A16MatMul` MoE, TPU row gather,
   static causal FA up to 128K, and weight-free residual add.
3. 4-core native BF16 `minicpmv47_lm_head` (`right_transpose=True` by default) with TPU ArgMax
   (vocab padded 248144 -> 248320, 4x62080 chunks aligned to 128 with -1e4 pad mask so TPU ArgMax
   never selects a padded token).
4. Static 4-core BF16 multi-bucket Vision Encoders (`minicpmv47_vit_16x` & `minicpmv47_vit_4x`,
   `N in (256, 512, 768, 1024, 1280)`), fixing upstream's v4.7 window-merger double-gather bug
   to match HuggingFace `MiniCPMV4_7ViTWindowAttentionMerger` bit-exact while sharing weights.
5. Standalone lossless CPU native BF16 token embedding (`embed_bf16.bin`, `EMBF` v1 64B header,
   ~969 MiB Host RAM, 0 ION).
"""
import argparse
import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from llm.Qwen3_5Fused4Core import (
    build_fused4_lm_head,
    export_embed_bf16_bin,
    export_embed_w8_bin,
    resolve_chip,
    verify_zero_host_mem,
)
from llm.Qwen4AuxGraphs import SafetensorsReader
from llm.Qwen4BatchedPrefill import (
    DEFAULT_EXPERT_MLP_2X_LENS,
    DEFAULT_EXPERT_MLP_4X_LENS,
    DEFAULT_EXPERT_MLP_LENS,
    DEFAULT_GDN_LENS,
    DEFAULT_PF_ROW_GATHER_LENS,
    DEFAULT_PREFILL_LENS,
    _compile_tpu_io_tag_bmodel,
    _deploy_and_remap,
    _fold_bmodel,
    _render_pf_expert_mlp_packed_mlir,
    emit_iter_topk_L,
    emit_rope_explicit_L,
    emit_static_chunk_gdn,
    remap_final_mlir_to_stage,
    verify_shift_stage_expert_coeff_order,
)
from llm.Qwen4Fused4Core import pack_expert_w4

DEFAULT_CAPACITY = 131072
DEFAULT_WINDOWS = (
    64, 256, 1024, 2304, 4352, 8448, 12544, 16640,
    24832, 33024, 49408, 65792, 98560, 131072,
)
SPLITK_FA_MIN_WINDOW = 2304
SPLITK_FA_MAX_CHUNK_K = 2112
DEFAULT_VIT_BUCKETS = (256, 512, 768, 1024, 1280)
DEFAULT_FA_CONFIGS = (
    (4, 256), (4, 1024), (4, 4096), (4, 16384),
    (16, 256), (16, 1024), (16, 4096), (16, 16384),
    (64, 256), (64, 1024), (64, 4096), (64, 16384), (64, 32768), (64, 65536), (64, 131072),
    (256, 256), (256, 1024), (256, 2048), (256, 4096), (256, 8192), (256, 16384), (256, 32768), (256, 65536),
    (128, 131072),
    (512, 512), (512, 1024), (512, 2048), (512, 4096), (512, 8192), (512, 16384), (512, 32768),
)
CONFIG_FILES = (
    "config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "tokenizer_config.json",
    "generation_config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
)


def stage_windows(capacity: int, base=DEFAULT_WINDOWS):
    cap = min(int(capacity), base[-1])
    return tuple(w for w in base if w < cap) + (cap,)


def splitk_fa_chunks(
    win: int,
    *,
    min_window: int = SPLITK_FA_MIN_WINDOW,
    max_chunk_k: int = SPLITK_FA_MAX_CHUNK_K,
) -> int:
    """Return 4-core Split-K chunk count S (power of 2 >= 4) for Decode FA, or 0 for native FAttentionOp."""
    w = int(win)
    if w < min_window:
        return 0
    for s in (4, 8, 16, 32, 64, 128, 256):
        if w % s == 0 and (w // s) <= max_chunk_k:
            return s
    return 0


def splitk_fa_qtable_lines(alid: int) -> list[str]:
    """Return FP32 quantize-table overrides for Split-K Decode FA softmax & cross-chunk reduction."""
    return [
        f"L{alid:02d}.fa_{op} F32\n"
        for op in ("sm_exp", "sm_lc", "sm_lg", "pv_sum", "pv_div")
    ]


def emit_decode_fa(m, alid: int, q_in, hk, hv, mask, qh: int, kvh: int, ahd: int, win: int):
    """Emit static Decode FA for window `win`.

    For short windows (`win < SPLITK_FA_MIN_WINDOW`) or non-2-KV-head configs, emits native
    `top.FAttentionOp`. For `win >= SPLITK_FA_MIN_WINDOW` with `kvh == 2`, emits a weight-free
    2-pass 4-core Split-K block-diagonal MatMul + FP32 softmax reduction so all 4 TPU cores read
    KV in parallel (`S` chunks along sequence axis, zero KV layout or mask changes).
    """
    loc, StringAttr, top, _, _ = _mlir_env()
    T, ip = m.get_tensor_type, m.insert_point
    qdim = qh * ahd
    s = splitk_fa_chunks(win)
    if s <= 0 or kvh != 2 or qh % kvh != 0:
        return top.FAttentionOp(
            T([1, 1, qdim]), q_in, hk, hv, mask, m.none_op, scale=ahd**-0.5,
            batch=1, q_head=qh, kv_head=kvh, dim=ahd, mq=1, mk=win,
            keep_dims=False, mask_size=0, loc=loc(f"L{alid:02d}.fa"), ip=ip,
        ).output

    p = f"L{alid:02d}.fa_"
    gqa = qh // kvh
    kvdim = kvh * ahd
    ws = win // s

    q_sc = top.MulConstOp(T([1, 1, qh, ahd]), q_in, const_val=float(ahd**-0.5), loc=loc(f"{p}q_sc"), ip=ip).output
    q2d = top.ReshapeOp(T([qh, ahd]), q_sc, shape=[qh, ahd], loc=loc(f"{p}q2d"), ip=ip).output
    q0 = _sl(m, top, loc, [gqa, ahd], q2d, [0, 0], [gqa, ahd], f"{p}q0")
    q1 = _sl(m, top, loc, [gqa, ahd], q2d, [gqa, 0], [qh, ahd], f"{p}q1")
    z0 = top.MulConstOp(T([gqa, ahd]), q0, const_val=0.0, loc=loc(f"{p}z0"), ip=ip).output
    r0 = top.ConcatOp(T([gqa, kvdim]), [q0, z0], axis=1, loc=loc(f"{p}qr0"), ip=ip).output
    r1 = top.ConcatOp(T([gqa, kvdim]), [z0, q1], axis=1, loc=loc(f"{p}qr1"), ip=ip).output
    qb = top.ConcatOp(T([qh, kvdim]), [r0, r1], axis=0, loc=loc(f"{p}qb"), ip=ip).output
    qb3 = top.ReshapeOp(T([1, qh, kvdim]), qb, shape=[1, qh, kvdim], loc=loc(f"{p}qb3"), ip=ip).output

    kS = top.ReshapeOp(T([s, ws, kvdim]), hk, shape=[s, ws, kvdim], loc=loc(f"{p}kS"), ip=ip).output
    vS = top.ReshapeOp(T([s, ws, kvdim]), hv, shape=[s, ws, kvdim], loc=loc(f"{p}vS"), ip=ip).output
    mS = top.ReshapeOp(T([s, 1, ws]), mask, shape=[s, 1, ws], loc=loc(f"{p}mS"), ip=ip).output

    scores = top.MatMulOp(
        T([s, qh, ws]), qb3, kS, m.none_op, right_transpose=True, loc=loc(f"{p}qk_mm"), ip=ip,
    ).output
    scores_m = top.AddOp(T([s, qh, ws]), [scores, mS], loc=loc(f"{p}sm_add"), ip=ip).output
    mc = top.ReduceOp(
        T([s, qh, 1]), scores_m, axes=[2], keepdims=True,
        mode=StringAttr.get("ReduceMax"), loc=loc(f"{p}sm_mc"), ip=ip,
    ).output
    mg = top.ReduceOp(
        T([1, qh, 1]), mc, axes=[0], keepdims=True,
        mode=StringAttr.get("ReduceMax"), loc=loc(f"{p}sm_mg"), ip=ip,
    ).output
    diff = top.SubOp(T([s, qh, ws]), [scores_m, mg], loc=loc(f"{p}sm_diff"), ip=ip).output
    ex = top.ExpOp(T([s, qh, ws]), diff, loc=loc(f"{p}sm_exp"), ip=ip).output
    lc = top.ReduceOp(
        T([s, qh, 1]), ex, axes=[2], keepdims=True,
        mode=StringAttr.get("ReduceSum"), loc=loc(f"{p}sm_lc"), ip=ip,
    ).output
    lg = top.ReduceOp(
        T([qh, 1]), lc, axes=[0], keepdims=False,
        mode=StringAttr.get("ReduceSum"), loc=loc(f"{p}sm_lg"), ip=ip,
    ).output
    oc = top.MatMulOp(T([s, qh, kvdim]), ex, vS, m.none_op, loc=loc(f"{p}pv_mm"), ip=ip).output
    og = top.ReduceOp(
        T([qh, kvdim]), oc, axes=[0], keepdims=False,
        mode=StringAttr.get("ReduceSum"), loc=loc(f"{p}pv_sum"), ip=ip,
    ).output
    onorm = top.DivOp(T([qh, kvdim]), [og, lg], loc=loc(f"{p}pv_div"), ip=ip).output

    o0 = _sl(m, top, loc, [gqa, ahd], onorm, [0, 0], [gqa, ahd], f"{p}o0")
    o1 = _sl(m, top, loc, [gqa, ahd], onorm, [gqa, ahd], [qh, kvdim], f"{p}o1")
    o_cat = top.ConcatOp(T([qh, ahd]), [o0, o1], axis=0, loc=loc(f"{p}o_cat"), ip=ip).output
    o_bf16 = top.MulConstOp(T([qh, ahd]), o_cat, const_val=1.0, loc=loc(f"{p}o_bf16"), ip=ip).output
    return top.ReshapeOp(T([1, 1, qdim]), o_bf16, shape=[1, 1, qdim], loc=loc(f"L{alid:02d}.fa"), ip=ip).output


def fa_configs_for_capacity(capacity: int, base=DEFAULT_FA_CONFIGS):
    cap = int(capacity)
    return tuple((mq, mk) for (mq, mk) in base if mk <= cap or mk <= 1024)


def padded_vocab_and_chunk(vocab_size: int) -> tuple[int, int]:
    """Pad vocab to multiple of 256 so each of 4 lm_head chunks is divisible by 64."""
    padded = ((int(vocab_size) + 255) // 256) * 256
    return padded, padded // 4


def _mlir_env():
    import tpu_mlir  # noqa: F401 - initializes libppl_host.so
    from mlir.ir import Location, StringAttr
    import mlir.dialects.top as top
    from transform.MLIRImporter import MLIRImporter, Platform
    return Location.name, StringAttr, top, MLIRImporter, Platform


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


# ---------------------------------------------------------------------------
# Weight loading & lossless compressed-tensors W4 expert unpacking
# ---------------------------------------------------------------------------

def unpack_compressed_tensors_w4(weight_packed: np.ndarray, weight_scale: np.ndarray):
    """Convert compressed-tensors symmetric int4 (`int32 [N, K//8]`, `bf16/f32 [N, K//128]`)
    directly into TPU-MLIR `top.MlpOp` (`uint8 [N, K//2]`, `float32 [N, K//128]`) losslessly.

    In compressed-tensors pack-quantized format, each int32 packs 8 unsigned 4-bit nibbles
    (low nibble first, bits 4*i..4*i+3) with symmetric zero-point = 8 (`(q - 8) * scale`).
    On little-endian hosts, `int32 -> view(uint8)` maps nibbles `(2j, 2j+1)` directly to
    byte `j` as `lo | (hi << 4)`, matching `top.MlpOp` (`qzeros = 0x88`) bit-for-bit.
    """
    wp = np.ascontiguousarray(weight_packed, dtype="<i4")
    if wp.ndim != 2:
        raise ValueError(f"Expected 2D weight_packed, got {wp.shape}")
    n_out, k_packed = wp.shape
    packed_u8 = np.ascontiguousarray(wp.view(np.uint8).reshape(n_out, k_packed * 4))
    scales_f32 = np.ascontiguousarray(weight_scale, dtype=np.float32)
    expected_groups = (k_packed * 8) // 128
    if scales_f32.shape != (n_out, expected_groups):
        raise ValueError(
            f"weight_scale shape {scales_f32.shape} != expected {(n_out, expected_groups)}"
        )
    return packed_u8, scales_f32


def add_minicpm_expert_weights(
    wd: dict,
    r: SafetensorsReader,
    prefix: str,
    p: str,
    ne: int,
    hidden: int,
    inter: int,
    lanes: int,
):
    """Load routed expert weights (compressed-tensors W4 lossless, or BF16/FP32 fallback)."""
    ct_key = f"{prefix}mlp.experts.0.gate_proj.weight_packed"
    bf16_per_exp_key = f"{prefix}mlp.experts.0.gate_proj.weight"
    stacked_key = f"{prefix}mlp.experts.gate_up_proj"

    if ct_key in r.wmap:
        for proj, od, idim in [("gate", inter, hidden), ("up", inter, hidden), ("down", hidden, inter)]:
            packed = np.empty((ne, od, idim // 2), dtype=np.uint8)
            scales = np.empty((ne, od, idim // 128), dtype=np.float32)
            for e in range(ne):
                kp = f"{prefix}mlp.experts.{e}.{proj}_proj.weight_packed"
                ks = f"{prefix}mlp.experts.{e}.{proj}_proj.weight_scale"
                packed[e], scales[e] = unpack_compressed_tensors_w4(
                    r.pt(kp).numpy(), r.pt(ks).float().numpy()
                )
            _store_expert_proj(wd, p, proj, packed, scales, ne, od, idim, lanes)
    elif bf16_per_exp_key in r.wmap:
        for proj, od, idim in [("gate", inter, hidden), ("up", inter, hidden), ("down", hidden, inter)]:
            packed = np.empty((ne, od, idim // 2), dtype=np.uint8)
            scales = np.empty((ne, od, idim // 128), dtype=np.float32)
            for e in range(ne):
                mat = r.pt(f"{prefix}mlp.experts.{e}.{proj}_proj.weight")
                packed[e], scales[e] = pack_expert_w4(mat)
            _store_expert_proj(wd, p, proj, packed, scales, ne, od, idim, lanes)
    elif stacked_key in r.wmap:
        gu, dn = r.pt(stacked_key), r.pt(f"{prefix}mlp.experts.down_proj")
        for proj, od, idim in [("gate", inter, hidden), ("up", inter, hidden), ("down", hidden, inter)]:
            packed = np.empty((ne, od, idim // 2), dtype=np.uint8)
            scales = np.empty((ne, od, idim // 128), dtype=np.float32)
            for e in range(ne):
                mat = (
                    gu[e, :inter, :]
                    if proj == "gate"
                    else gu[e, inter : 2 * inter, :]
                    if proj == "up"
                    else dn[e, :, :inter]
                )
                packed[e], scales[e] = pack_expert_w4(mat)
            _store_expert_proj(wd, p, proj, packed, scales, ne, od, idim, lanes)
    else:
        raise KeyError(f"Cannot locate routed expert weights under prefix {prefix!r}")


def _store_expert_proj(wd, p, proj, packed, scales, ne, od, idim, lanes):
    zeros = np.full((ne, od, idim // 256), 0x88, dtype=np.uint8)
    if proj == "down":
        scales = np.ascontiguousarray(scales.transpose(0, 2, 1))
        zeros = np.ascontiguousarray(zeros.transpose(0, 2, 1))
    else:
        reorder = lambda x: np.ascontiguousarray(
            x.reshape(ne, -1, lanes, x.shape[-1]).transpose(0, 2, 1, 3).reshape(ne, lanes, -1)
        )
        scales, zeros = reorder(scales), reorder(zeros)
    b = f"{p}exp_s0_{proj}"
    wd[b + ".qweight"], wd[b + ".scales"], wd[b + ".qzeros"] = packed, scales, zeros


def _add_shared_moe_weights(wd, r: SafetensorsReader, prefix: str, p: str, ne: int, hidden: int, mi: int, lanes: int):
    wd[f"{p}post_attn_ln.weight"] = (1.0 + r.f32(prefix + "post_attention_layernorm.weight")).astype(np.float32)
    wd[f"{p}shared_gate_t.weight"] = np.ascontiguousarray(r.f32(prefix + "mlp.shared_expert_gate.weight"))
    se_g = r.f32(prefix + "mlp.shared_expert.gate_proj.weight")
    se_u = r.f32(prefix + "mlp.shared_expert.up_proj.weight")
    wd[f"{p}se_gu.weight"] = np.ascontiguousarray(np.concatenate([se_g, se_u], axis=0).T)
    wd[f"{p}se_down.weight"] = np.ascontiguousarray(r.f32(prefix + "mlp.shared_expert.down_proj.weight"))
    wd[f"{p}router.weight"] = np.ascontiguousarray(r.f32(prefix + "mlp.gate.weight"))
    wd[f"{p}topk_idx256"] = np.arange(ne, dtype=np.float32).reshape(1, 1, ne)
    wd[f"{p}topk_neginf"] = np.array([-1e4], dtype=np.float32).reshape(1, 1, 1)
    add_minicpm_expert_weights(wd, r, prefix, p, ne, hidden, mi, lanes)


LIN_BF16_QTABLE_OPS = (
    "in_proj_qkv",
    *(f"in_proj_qkv_c{i}" for i in range(1, 4)),
    "in_proj_z",
    *(f"in_proj_z_c{i}" for i in range(1, 4)),
    "in_proj_a",
    *(f"in_proj_a_c{i}" for i in range(1, 4)),
    "in_proj_b",
    *(f"in_proj_b_c{i}" for i in range(1, 4)),
    "out_proj",
    *(f"out_proj_c{i}" for i in range(1, 8)),
    "shared_gate",
    "se_gu",
    "se_down",
    "router",
)
ATTN_PRE_BF16_QTABLE_OPS = ("q_proj", *(f"q_proj_c{i}" for i in range(1, 4)), "kv_proj")
ATTN_POST_BF16_QTABLE_OPS = (
    "o_proj",
    *(f"o_proj_c{i}" for i in range(1, 8)),
    "shared_gate",
    "se_gu",
    "se_down",
    "router",
)


def _emit_bf16_rt_matmul_L(m, x, wname: str, n_out: int, k_in: int, L: int, op_name: str,
                           bias_op=None, chunk_l: int | None = None):
    """Emit BF16 right_transpose=True MatMul along sequence axis L.

    In tpu-mlir 1.30.2-38, multi-core global BF16 MatMul with right_transpose=True
    hits `nodechip_batch_matmul_float_local_v2: Assertion "!add_result"` when
    M * K > 1,048,576 (e.g. M=512,K=4096 or M=1024,K=2048) due to K-tiling.
    Chunking M along L so M_chunk * K <= 1,048,576 reuses the exact same top.Weight
    op (deduplicated before stage remapping for zero extra coeff_mem).
    """
    loc, _, top, _, _ = _mlir_env()
    T, ip = m.get_tensor_type, m.insert_point
    w = m.create_weight_op(wname, [n_out, k_in])
    b = m.none_op if bias_op is None else bias_op
    if chunk_l is None:
        chunk_l = max(1, (1024 * 1024) // k_in)
    if L <= chunk_l:
        return top.MatMulOp(T([1, L, n_out]), x, w, b, right_transpose=True, loc=loc(op_name), ip=ip).output
    parts = []
    for idx, start in enumerate(range(0, L, chunk_l)):
        end = min(L, start + chunk_l)
        cl = end - start
        xs = _sl(m, top, loc, [1, cl, k_in], x, [0, start, 0], [1, end, k_in], f"{op_name}_s{idx}")
        sub_name = op_name if idx == 0 else f"{op_name}_c{idx}"
        parts.append(
            top.MatMulOp(T([1, cl, n_out]), xs, w, b, right_transpose=True, loc=loc(sub_name), ip=ip).output
        )
    return top.ConcatOp(T([1, L, n_out]), parts, axis=1, loc=loc(f"{op_name}_cat"), ip=ip).output


def _dedup_chunked_bf16_weights(pf_final: Path) -> None:
    """Merge cloned weight/bias copies emitted for chunked `_c{i}` MatMuls back into the primary weight SSA."""
    txt = pf_final.read_text()
    locs = dict(re.findall(r'(#loc\d+)\s*=\s*loc\("([^"]+)"\)', txt))
    weights = {}
    for ln in txt.splitlines():
        if '"top.Weight"()' not in ln:
            continue
        m = re.search(r'^\s*(%\d+)\s*=\s*"top\.Weight"\(\).*->\s*tensor<([^,]+),\s*(\d+)\s*:\s*i64>\s*loc\((#loc\d+)\)', ln)
        if m:
            weights[locs[m.group(4)]] = (m.group(1), m.group(2), m.group(3), ln)
    drop_lines = set()
    replacements = []
    for name, (ssa, shape, addr, ln) in weights.items():
        m = re.match(r'^(.+)_c\d+(.+\.(?:weight|bias)(?:_bf16)?)$', name)
        if not m:
            continue
        base_name = m.group(2)
        if base_name not in weights:
            alt = m.group(1) + base_name
            base_name = alt if alt in weights else base_name
        if base_name not in weights:
            continue
        b_ssa, b_shape, b_addr, _ = weights[base_name]
        if b_shape != shape:
            raise ValueError(f"Chunked weight shape mismatch: {name} ({shape}) vs {base_name} ({b_shape})")
        drop_lines.add(ln)
        replacements.append((ssa, b_ssa, addr, b_addr))
    if not replacements:
        return
    new_lines = [ln for ln in txt.splitlines() if ln not in drop_lines]
    out = "\n".join(new_lines) + "\n"
    for old_ssa, new_ssa, old_addr, new_addr in replacements:
        out = re.sub(rf'(?<![%\d]){re.escape(old_ssa)}(?!\d)', new_ssa, out)
        out = re.sub(rf'(,\s*){re.escape(old_addr)}(\s*:\s*i64>)', rf'\g<1>{new_addr}\2', out)
    pf_final.write_text(out)


def _deploy_and_remap_mc47(sub: Path, mlir_text: str, net_name: str, qfile: Path,
                           stage_final: Path, stage_npz_abs: str, out_bm: Path, target: str) -> Path:
    """Deploy, deduplicate any chunked BF16 weight clones, remap to stage coeff_mem, and codegen."""
    from Qwen4BatchedPrefill import remap_final_mlir_to_stage

    sub.mkdir(parents=True, exist_ok=True)
    (sub / f"{net_name}.mlir").write_text(mlir_text)
    tmp_bm = sub / f"{net_name}_raw.bmodel"
    subprocess.run(["model_deploy.py", "--mlir", f"{net_name}.mlir", "--chip", target, "--num_core", "4",
                    "--quantize", "W4BF16", "--q_group_size", "128", "--q_symmetric",
                    "--quantize_table", str(qfile.resolve()), "--quant_input", "--quant_output",
                    "--model", str(tmp_bm.resolve())], cwd=sub, check=True)
    tmp_bm.unlink(missing_ok=True)
    pf_final = sub / f"{net_name}_{target}_w4bf16_final.mlir"
    _dedup_chunked_bf16_weights(pf_final)
    rm_mlir = sub / f"{net_name}_remapped.mlir"
    remap_final_mlir_to_stage(pf_final, stage_final, stage_npz_abs, rm_mlir)
    subprocess.run([
        "tpuc-opt", str(rm_mlir.resolve()),
        f"--codegen=model_file={out_bm.resolve()} embed_debug_info=False model_version=latest bmodel_only=False gdma_check=False rvti=False",
        "-o", "/dev/null",
    ], cwd=sub, check=True)
    for npz in sub.glob("*.npz"):
        npz.unlink(missing_ok=True)
    return out_bm


def _add_lin_layer_weights(wd: dict, q_lines: list, r: SafetensorsReader, lid: int, cfg: dict, lanes: int):
    tc = cfg["text_config"]
    hidden, ne, mi = tc["hidden_size"], tc["num_experts"], tc["moe_intermediate_size"]
    ck = tc["linear_conv_kernel_dim"]
    prefix, p = f"model.language_model.layers.{lid}.", f"L{lid:02d}."
    wd[f"{p}input_ln.weight"] = (1.0 + r.f32(prefix + "input_layernorm.weight")).astype(np.float32)
    wd[f"{p}in_proj_qkv.weight"] = np.ascontiguousarray(r.f32(prefix + "linear_attn.in_proj_qkv.weight"))
    wd[f"{p}in_proj_z.weight"] = np.ascontiguousarray(r.f32(prefix + "linear_attn.in_proj_z.weight"))
    wd[f"{p}in_proj_a_t.weight"] = np.ascontiguousarray(r.f32(prefix + "linear_attn.in_proj_a.weight"))
    wd[f"{p}in_proj_a.bias"] = r.f32(prefix + "linear_attn.dt_bias").reshape(1, 1, -1)
    wd[f"{p}in_proj_b_t.weight"] = np.ascontiguousarray(r.f32(prefix + "linear_attn.in_proj_b.weight"))
    cw = r.f32(prefix + "linear_attn.conv1d.weight").reshape(1, -1, ck)
    for k in range(ck):
        wd[f"{p}conv1d_k{k}.weight"] = np.ascontiguousarray(cw[:, :, k].reshape(1, 1, -1))
    wd[f"{p}A_log.weight"] = (-np.exp(r.f32(prefix + "linear_attn.A_log"))).reshape(1, 1, -1).astype(np.float32)
    # Qwen3.5 GDN linear_attn.norm is standard (NOT zero-centered) RMSNormGated.
    wd[f"{p}linear_norm.weight"] = r.f32(prefix + "linear_attn.norm.weight").astype(np.float32)
    wd[f"{p}out_proj.weight"] = np.ascontiguousarray(r.f32(prefix + "linear_attn.out_proj.weight"))
    _add_shared_moe_weights(wd, r, prefix, p, ne, hidden, mi, lanes)
    for op in LIN_BF16_QTABLE_OPS:
        q_lines.append(f"L{lid:02d}.{op} BF16\n")


def _add_attn_pre_weights(wd: dict, q_lines: list, r: SafetensorsReader, alid: int, cfg: dict):
    aprefix, ap = f"model.language_model.layers.{alid}.", f"L{alid:02d}."
    wd[f"{ap}input_ln.weight"] = (1.0 + r.f32(aprefix + "input_layernorm.weight")).astype(np.float32)
    wd[f"{ap}q_proj.weight"] = np.ascontiguousarray(r.f32(aprefix + "self_attn.q_proj.weight"))
    w_k, w_v = r.f32(aprefix + "self_attn.k_proj.weight"), r.f32(aprefix + "self_attn.v_proj.weight")
    wd[f"{ap}kv_proj.weight"] = np.ascontiguousarray(np.concatenate([w_k, w_v], axis=0).T)
    wd[f"{ap}q_norm.weight"] = (1.0 + r.f32(aprefix + "self_attn.q_norm.weight")).astype(np.float32)
    wd[f"{ap}k_norm.weight"] = (1.0 + r.f32(aprefix + "self_attn.k_norm.weight")).astype(np.float32)
    for op in ATTN_PRE_BF16_QTABLE_OPS:
        q_lines.append(f"L{alid:02d}.{op} BF16\n")


def _add_attn_post_weights(wd: dict, q_lines: list, r: SafetensorsReader, alid: int, cfg: dict, lanes: int):
    tc = cfg["text_config"]
    hidden, ne, mi = tc["hidden_size"], tc["num_experts"], tc["moe_intermediate_size"]
    aprefix, ap = f"model.language_model.layers.{alid}.", f"L{alid:02d}."
    wd[f"{ap}o_proj.weight"] = np.ascontiguousarray(r.f32(aprefix + "self_attn.o_proj.weight"))
    _add_shared_moe_weights(wd, r, aprefix, ap, ne, hidden, mi, lanes)
    for op in ATTN_POST_BF16_QTABLE_OPS:
        q_lines.append(f"L{alid:02d}.{op} BF16\n")
    q_lines.extend(splitk_fa_qtable_lines(alid))


# ---------------------------------------------------------------------------
# Layer MLIR emitters (L=1 Decode & L>=4 Prefill, sharing identical coeff_mem)
# ---------------------------------------------------------------------------

def emit_fused_moe_unsplit(m, p, mm_op, hidden, si, mi, ne, top_k, lanes, *, router_topk=emit_iter_topk_L):
    """Unsplit mi=512 single-MlpOp Decode MoE (L=1) exposing contiguous coeff_mem for Prefill."""
    loc, StringAttr, top, _, _ = _mlir_env()
    T, ip = m.get_tensor_type, m.insert_point
    sg = top.SigmoidOp(
        T([1, 1, 1]),
        top.MatMulOp(
            T([1, 1, 1]), mm_op, m.create_weight_op(f"{p}shared_gate_t.weight", [1, hidden]),
            m.none_op, right_transpose=True, loc=loc(f"{p}shared_gate"), ip=ip,
        ).output,
        loc=loc(f"{p}sg_sig"), ip=ip,
    ).output
    se_gu = top.MatMulOp(
        T([1, 1, 2 * si]), mm_op, m.create_weight_op(f"{p}se_gu.weight", [hidden, 2 * si]),
        m.none_op, loc=loc(f"{p}se_gu"), ip=ip,
    ).output
    se_g = top.SiLUOp(
        T([1, 1, si]), _sl(m, top, loc, [1, 1, si], se_gu, [0, 0, 0], [1, 1, si], f"{p}se_gs"),
        loc=loc(f"{p}se_silu"), ip=ip,
    ).output
    se_u = _sl(m, top, loc, [1, 1, si], se_gu, [0, 0, si], [1, 1, 2 * si], f"{p}se_us")
    se_d = top.MatMulOp(
        T([1, 1, hidden]),
        top.MulOp(T([1, 1, si]), [se_g, se_u], loc=loc(f"{p}se_mul"), ip=ip).output,
        m.create_weight_op(f"{p}se_down.weight", [hidden, si]),
        m.none_op, right_transpose=True, loc=loc(f"{p}se_down"), ip=ip,
    ).output
    shared_out = top.MulOp(T([1, 1, hidden]), [se_d, sg], loc=loc(f"{p}shared_out"), ip=ip).output

    logits = top.MatMulOp(
        T([1, 1, ne]), mm_op, m.create_weight_op(f"{p}router.weight", [ne, hidden]),
        m.none_op, right_transpose=True, loc=loc(f"{p}router"), ip=ip,
    ).output
    probs = top.SoftmaxOp(T([1, 1, ne]), logits, axis=2, loc=loc(f"{p}router_sm"), ip=ip).output
    tk_vals, tk_idxs = router_topk(m, p, probs, ne, top_k, 1)
    ssum = top.ReduceOp(
        T([1, 1, 1]), tk_vals, axes=[2], keepdims=True,
        mode=StringAttr.get("ReduceSum"), loc=loc(f"{p}rsum"), ip=ip,
    ).output
    s_norm = top.DivOp(T([1, 1, top_k]), [tk_vals, ssum], loc=loc(f"{p}rdiv"), ip=ip).output

    part = _expert_row(m, p, p, mm_op, tk_idxs, s_norm, hidden, mi, ne, top_k, lanes)
    return top.AddOp(T([1, 1, hidden]), [shared_out, part], loc=loc(f"{p}moe_out"), ip=ip).output


def _expert_row(m, p, tag, mm_op, tk_idxs, s_norm, hidden, mi, ne, top_k, lanes):
    """Keep the original static, single-token Mlp and reduction order for each session."""
    loc, StringAttr, top, _, _ = _mlir_env()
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
    return part


def emit_shared_router_L(m, p, mm_op, hidden, si, ne, top_k, L, *, router_topk=emit_iter_topk_L):
    """Shared expert + router Top-K(8) (100% TPU_STATIC for Prefill)."""
    loc, StringAttr, top, _, _ = _mlir_env()
    T, ip = m.get_tensor_type, m.insert_point
    sg = top.SigmoidOp(
        T([1, L, 1]),
        top.MatMulOp(
            T([1, L, 1]), mm_op, m.create_weight_op(f"{p}shared_gate_t.weight", [1, hidden]),
            m.none_op, right_transpose=True, loc=loc(f"{p}shared_gate"), ip=ip,
        ).output,
        loc=loc(f"{p}sg_sig"), ip=ip,
    ).output
    se_gu = top.MatMulOp(
        T([1, L, 2 * si]), mm_op, m.create_weight_op(f"{p}se_gu.weight", [hidden, 2 * si]),
        m.none_op, loc=loc(f"{p}se_gu"), ip=ip,
    ).output
    se_g = top.SiLUOp(
        T([1, L, si]), _sl(m, top, loc, [1, L, si], se_gu, [0, 0, 0], [1, L, si], f"{p}se_gs"),
        loc=loc(f"{p}se_silu"), ip=ip,
    ).output
    se_u = _sl(m, top, loc, [1, L, si], se_gu, [0, 0, si], [1, L, 2 * si], f"{p}se_us")
    se_d = top.MatMulOp(
        T([1, L, hidden]),
        top.MulOp(T([1, L, si]), [se_g, se_u], loc=loc(f"{p}se_mul"), ip=ip).output,
        m.create_weight_op(f"{p}se_down.weight", [hidden, si]),
        m.none_op, right_transpose=True, loc=loc(f"{p}se_down"), ip=ip,
    ).output
    shared_out = top.MulOp(T([1, L, hidden]), [se_d, sg], loc=loc(f"{p}shared_out"), ip=ip).output

    logits = top.MatMulOp(
        T([1, L, ne]), mm_op, m.create_weight_op(f"{p}router.weight", [ne, hidden]),
        m.none_op, right_transpose=True, loc=loc(f"{p}router"), ip=ip,
    ).output
    probs = top.SoftmaxOp(T([1, L, ne]), logits, axis=2, loc=loc(f"{p}router_sm"), ip=ip).output
    tk_vals, tk_idxs = router_topk(m, p, probs, ne, top_k, L)
    ssum = top.ReduceOp(
        T([1, L, 1]), tk_vals, axes=[2], keepdims=True,
        mode=StringAttr.get("ReduceSum"), loc=loc(f"{p}rsum"), ip=ip,
    ).output
    s_norm = top.DivOp(T([1, L, top_k]), [tk_vals, ssum], loc=loc(f"{p}rdiv"), ip=ip).output
    return shared_out, tk_idxs, s_norm


def emit_lin_layer_decode(m, lid, in0, in_conv, in_rec, cfg, lanes, *,
                          router_topk=emit_iter_topk_L, decode_conv=None):
    """Single-token (L=1) GDN + MoE layer (zero HC, Qwen3.5 SiLU(z) gating)."""
    loc, _, top, _, _ = _mlir_env()
    tc = cfg["text_config"]
    hidden, eps = tc["hidden_size"], tc["rms_norm_eps"]
    kh, vh, hd = tc["linear_num_key_heads"], tc["linear_num_value_heads"], tc["linear_key_head_dim"]
    kdim, vdim, ck = kh * hd, vh * hd, tc["linear_conv_kernel_dim"]
    cdim = 2 * kdim + vdim
    ne, top_k, si, mi = (
        tc["num_experts"], tc["num_experts_per_tok"],
        tc["shared_expert_intermediate_size"], tc["moe_intermediate_size"],
    )
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point

    B = len(in_conv) if isinstance(in_conv, list) else 1
    xn = top.RMSNormOp(
        T([1, B, hidden]), in0, m.create_weight_op(f"{p}input_ln.weight", [hidden]),
        eps=eps, loc=loc(f"{p}input_ln"), ip=ip,
    ).output
    qkv = top.MatMulOp(T([1, B, cdim]), xn, m.create_weight_op(f"{p}in_proj_qkv.weight", [cdim, hidden]), m.none_op, right_transpose=True, loc=loc(f"{p}in_proj_qkv"), ip=ip).output
    z = top.MatMulOp(T([1, B, vdim]), xn, m.create_weight_op(f"{p}in_proj_z.weight", [vdim, hidden]), m.none_op, right_transpose=True, loc=loc(f"{p}in_proj_z"), ip=ip).output
    a = top.MatMulOp(T([1, B, vh]), xn, m.create_weight_op(f"{p}in_proj_a_t.weight", [vh, hidden]), m.create_weight_op(f"{p}in_proj_a.bias", [1, 1, vh]), right_transpose=True, loc=loc(f"{p}in_proj_a"), ip=ip).output
    b = top.MatMulOp(T([1, B, vh]), xn, m.create_weight_op(f"{p}in_proj_b_t.weight", [vh, hidden]), m.none_op, right_transpose=True, loc=loc(f"{p}in_proj_b"), ip=ip).output

    if isinstance(in_conv, list):
        cores, histories = [], []
        for row, (conv, rec) in enumerate(zip(in_conv, in_rec)):
            tag = f"{p}lane{row}."

            def take(x, dim, name):
                return _sl(m, top, loc, [1, 1, dim], x, [0, row, 0], [1, row + 1, dim], tag + name)

            core, history = _gdn_row(m, p, tag, take(qkv, cdim, "qkv"), take(a, vh, "a"),
                                     take(b, vh, "b"), conv, rec, kh, vh, hd, ck,
                                     decode_conv=decode_conv)
            cores.append(core)
            histories.append(history)
        core = top.ConcatOp(T([1, B, vh, hd]), cores, axis=1, loc=loc(p + "cores"), ip=ip).output
        z_act = top.SiLUOp(T([1, B, vdim]), z, loc=loc(p + "zsilu"), ip=ip).output
        return [*emit_lin_mid_L(m, lid, in0, core, z_act, cfg, B, separate=True, router_topk=router_topk), *histories]

    core, conv_out = _gdn_row(m, p, p, qkv, a, b, in_conv, in_rec, kh, vh, hd, ck, decode_conv=decode_conv)
    core = top.RMSNormOp(
        T([1, 1, vh, hd]), core, m.create_weight_op(f"{p}linear_norm.weight", [hd]),
        eps=eps, loc=loc(f"{p}gdn_norm"), ip=ip,
    ).output
    # Qwen3.5 RMSNormGated uses SiLU(z) (verified in Qwen3_5Converter.py:1354,1687).
    z_act = top.SiLUOp(T([1, 1, vdim]), z, loc=loc(f"{p}zsilu"), ip=ip).output
    core = top.MulOp(
        T([1, 1, vdim]),
        [top.ReshapeOp(T([1, 1, vdim]), core, shape=[1, 1, vdim], loc=loc(f"{p}gdn_flat"), ip=ip).output, z_act],
        loc=loc(f"{p}ggate"), ip=ip,
    ).output
    o = top.MatMulOp(T([1, 1, hidden]), core, m.create_weight_op(f"{p}out_proj.weight", [hidden, vdim]), m.none_op, right_transpose=True, loc=loc(f"{p}out_proj"), ip=ip).output
    res = top.AddOp(T([1, 1, hidden]), [in0, o], loc=loc(f"{p}attn_add"), ip=ip).output
    mm = top.RMSNormOp(
        T([1, 1, hidden]), res, m.create_weight_op(f"{p}post_attn_ln.weight", [hidden]),
        eps=eps, loc=loc(f"{p}post_attn_ln"), ip=ip,
    ).output
    moe = emit_fused_moe_unsplit(m, p, mm, hidden, si, mi, ne, top_k, lanes, router_topk=router_topk)
    out = top.AddOp(T([1, 1, hidden]), [res, moe], loc=loc(f"{p}mlp_add"), ip=ip).output
    return out, conv_out


def _gdn_row(m, p, tag, qkv, a, b, in_conv, in_rec, kh, vh, hd, ck, *, decode_conv=None):
    loc, _, top, _, _ = _mlir_env()
    T, ip = m.get_tensor_type, m.insert_point
    kdim, vdim, cdim = kh * hd, vh * hd, (2 * kh + vh) * hd
    if decode_conv is not None:
        if (ck, cdim) != (4, 8192):
            raise ValueError("MiniCPM-V-4.7 decode conv kernel requires 4 x 8192 history")
        conv_out, cr = decode_conv(m, p, tag, in_conv, qkv)
    else:
        prev3 = _sl(m, top, loc, [1, ck - 1, cdim], in_conv, [0, 1, 0], [1, ck, cdim], f"{tag}prev3")
        conv_out = top.ConcatOp(T([1, ck, cdim]), [prev3, qkv], axis=1, loc=loc(f"{tag}cseq"), ip=ip).output
        acc = None
        for k in range(ck):
            tap = _sl(m, top, loc, [1, 1, cdim], conv_out, [0, k, 0], [1, k + 1, cdim], f"{tag}ct{k}")
            wk = m.create_weight_op(f"{p}conv1d_k{k}.weight", [1, 1, cdim])
            prod = top.MulOp(T([1, 1, cdim]), [tap, wk], loc=loc(f"{tag}cm{k}"), ip=ip).output
            acc = prod if acc is None else top.AddOp(T([1, 1, cdim]), [acc, prod], loc=loc(f"{tag}ca{k}"), ip=ip).output

        cr = top.SiLUOp(
            T([1, cdim]),
            top.ReshapeOp(T([1, cdim]), acc, shape=[1, cdim], loc=loc(f"{tag}cr_r"), ip=ip).output,
            loc=loc(f"{tag}csilu"), ip=ip,
        ).output
    q = _sl(m, top, loc, [1, kdim], cr, [0, 0], [1, kdim], f"{tag}qs")
    k_t = _sl(m, top, loc, [1, kdim], cr, [0, kdim], [1, 2 * kdim], f"{tag}ks")
    v = _sl(m, top, loc, [1, vdim], cr, [0, 2 * kdim], [1, cdim], f"{tag}vs")
    beta = top.SigmoidOp(T([1, 1, vh]), b, loc=loc(f"{tag}bsig"), ip=ip).output
    g = top.MulOp(
        T([1, 1, vh]),
        [top.SoftplusOp(T([1, 1, vh]), a, loc=loc(f"{tag}asp"), ip=ip).output,
         m.create_weight_op(f"{p}A_log.weight", [1, 1, vh])],
        loc=loc(f"{tag}gmul"), ip=ip,
    ).output
    core = top.RecurrentGatedDeltaRuleOp(
        T([1, 1, vh, hd]), q, k_t, v, g, beta, in_rec,
        num_k_heads=kh, num_v_heads=vh, d=hd, use_qk_l2norm=True,
        scale=1.0 / math.sqrt(hd), loc=loc(f"{tag}gdn_rec"), ip=ip,
    ).attn_out
    return core, conv_out


def emit_lin_pre_L(m, lid, in0, in_conv, cfg, L, *, prefill_conv=None, bf16_mm=None):
    """Prefill GDN pre-chunk subgraph (100% TPU_STATIC): input_ln + qkvz/ab + conv1d + SiLU(z)."""
    loc, _, top, _, _ = _mlir_env()
    tc = cfg["text_config"]
    hidden, eps = tc["hidden_size"], tc["rms_norm_eps"]
    kh, vh, hd = tc["linear_num_key_heads"], tc["linear_num_value_heads"], tc["linear_key_head_dim"]
    kdim, vdim, ck = kh * hd, vh * hd, tc["linear_conv_kernel_dim"]
    cdim = 2 * kdim + vdim
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point

    xn = top.RMSNormOp(
        T([1, L, hidden]), in0, m.create_weight_op(f"{p}input_ln.weight", [hidden]),
        eps=eps, loc=loc(f"{p}input_ln"), ip=ip,
    ).output
    if bf16_mm is not None and L >= 256:
        qkv = bf16_mm(m, xn, f"{p}in_proj_qkv.weight", cdim, hidden, L, f"{p}in_proj_qkv")
        z = bf16_mm(m, xn, f"{p}in_proj_z.weight", vdim, hidden, L, f"{p}in_proj_z")
    else:
        qkv = _emit_bf16_rt_matmul_L(m, xn, f"{p}in_proj_qkv.weight", cdim, hidden, L, f"{p}in_proj_qkv")
        z = _emit_bf16_rt_matmul_L(m, xn, f"{p}in_proj_z.weight", vdim, hidden, L, f"{p}in_proj_z")
    a = _emit_bf16_rt_matmul_L(
        m, xn, f"{p}in_proj_a_t.weight", vh, hidden, L, f"{p}in_proj_a",
        bias_op=m.create_weight_op(f"{p}in_proj_a.bias", [1, 1, vh]),
    )
    b = _emit_bf16_rt_matmul_L(m, xn, f"{p}in_proj_b_t.weight", vh, hidden, L, f"{p}in_proj_b")

    if prefill_conv is not None:
        q, k_t, v, z_act, conv_out = prefill_conv(m, p, qkv, z, in_conv, L)
    else:
        # Materialize prev3 into neuron memory so Concat(prev3, qkv) lowers to zero-copy only_merge=true.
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
        z_act = top.MulConstOp(T([1, L, vdim]), top.SiLUOp(T([1, L, vdim]), z, loc=loc(f"{p}zsilu"), ip=ip).output, const_val=1.0, loc=loc(f"{p}zact_bf16"), ip=ip).output
    beta = top.MulConstOp(T([1, L, vh]), top.SigmoidOp(T([1, L, vh]), b, loc=loc(f"{p}bsig"), ip=ip).output, const_val=1.0, loc=loc(f"{p}beta_bf16"), ip=ip).output
    g = top.MulOp(
        T([1, L, vh]),
        [top.SoftplusOp(T([1, L, vh]), a, loc=loc(f"{p}asp"), ip=ip).output,
         m.create_weight_op(f"{p}A_log.weight", [1, 1, vh])],
        loc=loc(f"{p}gmul"), ip=ip,
    ).output
    return q, k_t, v, g, beta, z_act, conv_out


def emit_lin_mid_L(m, lid, res_in, core_in, z_act, cfg, L, *, separate=False,
                   router_topk=emit_iter_topk_L, bf16_mm=None):
    """Prefill GDN post-chunk pre-MoE subgraph (100% TPU_STATIC)."""
    loc, _, top, _, _ = _mlir_env()
    tc = cfg["text_config"]
    hidden, eps = tc["hidden_size"], tc["rms_norm_eps"]
    vh, hd = tc["linear_num_value_heads"], tc["linear_key_head_dim"]
    vdim = vh * hd
    ne, top_k, si = tc["num_experts"], tc["num_experts_per_tok"], tc["shared_expert_intermediate_size"]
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
    if bf16_mm is not None and L >= 256:
        o = bf16_mm(m, core, f"{p}out_proj.weight", hidden, vdim, L, f"{p}out_proj")
    else:
        o = _emit_bf16_rt_matmul_L(m, core, f"{p}out_proj.weight", hidden, vdim, L, f"{p}out_proj")
    res = top.AddOp(T([1, L, hidden]), [res_in, o], loc=loc(f"{p}attn_add"), ip=ip).output
    mm = top.RMSNormOp(
        T([1, L, hidden]), res, m.create_weight_op(f"{p}post_attn_ln.weight", [hidden]),
        eps=eps, loc=loc(f"{p}post_attn_ln"), ip=ip,
    ).output
    shared_out, tk_idxs, s_norm = emit_shared_router_L(m, p, mm, hidden, si, ne, top_k, L, router_topk=router_topk)
    if separate:
        return res, shared_out, mm, tk_idxs, s_norm
    res_shared = top.AddOp(T([1, L, hidden]), [res, shared_out], loc=loc(f"{p}mlp_add"), ip=ip).output
    return res_shared, mm, tk_idxs, s_norm


def emit_attn_pre_L(m, lid, in0, cos, sin, cfg, L, *, decode_batch=False, bf16_mm=None):
    """Full-attention pre-FA subgraph: input_ln + gated Q + KV + Q/K norm + partial RoPE."""
    loc, StringAttr, top, _, _ = _mlir_env()
    tc = cfg["text_config"]
    hidden, eps = tc["hidden_size"], tc["rms_norm_eps"]
    qh, kvh, hd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
    qdim, kvdim = qh * hd, kvh * hd
    rot_dim = int(hd * tc["rope_parameters"]["partial_rotary_factor"])
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point

    xn = top.RMSNormOp(
        T([1, L, hidden]), in0, m.create_weight_op(f"{p}input_ln.weight", [hidden]),
        eps=eps, loc=loc(f"{p}input_ln"), ip=ip,
    ).output
    if bf16_mm is not None and L >= 256:
        q_raw = bf16_mm(m, xn, f"{p}q_proj.weight", 2 * qdim, hidden, L, f"{p}q_proj")
    else:
        q_raw = _emit_bf16_rt_matmul_L(m, xn, f"{p}q_proj.weight", 2 * qdim, hidden, L, f"{p}q_proj")
    qg = top.ReshapeOp(
        T([1, L, qh, 2 * hd]),
        q_raw,
        shape=[1, L, qh, 2 * hd], loc=loc(f"{p}qg_r"), ip=ip,
    ).output
    q = _sl(m, top, loc, [1, L, qh, hd], qg, [0, 0, 0, 0], [1, L, qh, hd], f"{p}q_s")
    gate_raw = top.ReshapeOp(
        T([1, L, qdim]),
        _sl(m, top, loc, [1, L, qh, hd], qg, [0, 0, 0, hd], [1, L, qh, 2 * hd], f"{p}g_s"),
        shape=[1, L, qdim], loc=loc(f"{p}gf"), ip=ip,
    ).output
    kv = top.MatMulOp(T([1, L, 2 * kvdim]), xn, m.create_weight_op(f"{p}kv_proj.weight", [hidden, 2 * kvdim]), m.none_op, loc=loc(f"{p}kv_proj"), ip=ip).output
    k = top.ReshapeOp(T([1, L, kvh, hd]), _sl(m, top, loc, [1, L, kvdim], kv, [0, 0, 0], [1, L, kvdim], f"{p}k_s"), shape=[1, L, kvh, hd], loc=loc(f"{p}k_r"), ip=ip).output
    v = top.ReshapeOp(T([1, L, kvh, hd]), _sl(m, top, loc, [1, L, kvdim], kv, [0, 0, kvdim], [1, L, 2 * kvdim], f"{p}v_s"), shape=[1, L, kvh, hd], loc=loc(f"{p}v_cache"), ip=ip).output
    # Slice both projections first. Adjacent Q/K normalizations then lower
    # to the same local layer group as the retained single-row graph.
    if decode_batch:
        rows = []
        for i in range(L):
            qr = _sl(m, top, loc, [1, 1, qh, hd], q, [0, i, 0, 0], [1, i+1, qh, hd], f"{p}q{i}")
            kr = _sl(m, top, loc, [1, 1, kvh, hd], k, [0, i, 0, 0], [1, i+1, kvh, hd], f"{p}k{i}")
            rows.append((qr, kr))
        q_rows, k_rows = [], []
        qw, kw = (m.create_weight_op(f"{p}{kind}_norm.weight", [hd]) for kind in ("q", "k"))
        for i, (qr, kr) in enumerate(rows):
            tag = f"{p}lane{i}."
            q_rows.append(top.RMSNormOp(T([1, 1, qh, hd]), qr, qw, eps=eps, loc=loc(tag + "q_norm"), ip=ip).output)
            k_rows.append(top.RMSNormOp(T([1, 1, kvh, hd]), kr, kw, eps=eps, loc=loc(tag + "k_norm"), ip=ip).output)
        q = top.ConcatOp(T([1, L, qh, hd]), q_rows, axis=1, loc=loc(p + "q_norm"), ip=ip).output
        k = top.ConcatOp(T([1, L, kvh, hd]), k_rows, axis=1, loc=loc(p + "k_norm"), ip=ip).output
    else:
        q = top.RMSNormOp(T([1, L, qh, hd]), q, m.create_weight_op(f"{p}q_norm.weight", [hd]), eps=eps, loc=loc(f"{p}q_norm"), ip=ip).output
        k = top.RMSNormOp(T([1, L, kvh, hd]), k, m.create_weight_op(f"{p}k_norm.weight", [hd]), eps=eps, loc=loc(f"{p}k_norm"), ip=ip).output

    if L == 1 or decode_batch:
        q_rot = top.RopeOp(
            T([1, L, qh, rot_dim]),
            _sl(m, top, loc, [1, L, qh, rot_dim], q, [0, 0, 0, 0], [1, L, qh, rot_dim], f"{p}qr"),
            sin, cos, rope_mode=StringAttr.get("contiguous_halves"), loc=loc(f"{p}q_rope"), ip=ip,
        ).output
        k_rot = top.RopeOp(
            T([1, L, kvh, rot_dim]),
            _sl(m, top, loc, [1, L, kvh, rot_dim], k, [0, 0, 0, 0], [1, L, kvh, rot_dim], f"{p}kr"),
            sin, cos, rope_mode=StringAttr.get("contiguous_halves"), loc=loc(f"{p}k_rope"), ip=ip,
        ).output
    else:
        q_rot = emit_rope_explicit_L(m, f"{p}q_rope", _sl(m, top, loc, [1, L, qh, rot_dim], q, [0, 0, 0, 0], [1, L, qh, rot_dim], f"{p}qr"), cos, sin, L, qh, rot_dim)
        k_rot = emit_rope_explicit_L(m, f"{p}k_rope", _sl(m, top, loc, [1, L, kvh, rot_dim], k, [0, 0, 0, 0], [1, L, kvh, rot_dim], f"{p}kr"), cos, sin, L, kvh, rot_dim)

    q = top.ConcatOp(T([1, L, qh, hd]), [q_rot, _sl(m, top, loc, [1, L, qh, hd - rot_dim], q, [0, 0, 0, rot_dim], [1, L, qh, hd], f"{p}qp")], axis=3, loc=loc(f"{p}q_cat"), ip=ip).output
    k_cat = top.ConcatOp(T([1, L, kvh, hd]), [k_rot, _sl(m, top, loc, [1, L, kvh, hd - rot_dim], k, [0, 0, 0, rot_dim], [1, L, kvh, hd], f"{p}kp")], axis=3, loc=loc(f"{p}k_cache"), ip=ip).output
    return q, k_cat, v, gate_raw


def emit_attn_post_decode(m, lid, res_in, fa_out, gate_raw, cfg, lanes, *, router_topk=emit_iter_topk_L):
    """Single-token (L=1) post-FA subgraph: sigmoid(gate)*fa + o_proj + add + post_ln + unsplit MoE + add."""
    loc, _, top, _, _ = _mlir_env()
    tc = cfg["text_config"]
    hidden, eps = tc["hidden_size"], tc["rms_norm_eps"]
    qh, hd = tc["num_attention_heads"], tc["head_dim"]
    qdim = qh * hd
    ne, top_k, si, mi = (
        tc["num_experts"], tc["num_experts_per_tok"],
        tc["shared_expert_intermediate_size"], tc["moe_intermediate_size"],
    )
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point

    gate = top.SigmoidOp(T([1, 1, qdim]), gate_raw, loc=loc(f"{p}g_sig"), ip=ip).output
    fa_g = top.MulOp(T([1, 1, qdim]), [fa_out, gate], loc=loc(f"{p}fag"), ip=ip).output
    o = top.MatMulOp(T([1, 1, hidden]), fa_g, m.create_weight_op(f"{p}o_proj.weight", [hidden, qdim]), m.none_op, right_transpose=True, loc=loc(f"{p}o_proj"), ip=ip).output
    res = top.AddOp(T([1, 1, hidden]), [res_in, o], loc=loc(f"{p}attn_add"), ip=ip).output
    mm = top.RMSNormOp(
        T([1, 1, hidden]), res, m.create_weight_op(f"{p}post_attn_ln.weight", [hidden]),
        eps=eps, loc=loc(f"{p}post_attn_ln"), ip=ip,
    ).output
    moe = emit_fused_moe_unsplit(m, p, mm, hidden, si, mi, ne, top_k, lanes, router_topk=router_topk)
    return top.AddOp(T([1, 1, hidden]), [res, moe], loc=loc(f"{p}mlp_add"), ip=ip).output


def emit_attn_mid_L(m, lid, res_in, fa_out, gate_raw, cfg, L, *, separate=False,
                    router_topk=emit_iter_topk_L, bf16_mm=None):
    """Prefill post-FA pre-MoE subgraph (100% TPU_STATIC)."""
    loc, _, top, _, _ = _mlir_env()
    tc = cfg["text_config"]
    hidden, eps = tc["hidden_size"], tc["rms_norm_eps"]
    qh, hd = tc["num_attention_heads"], tc["head_dim"]
    qdim = qh * hd
    ne, top_k, si = tc["num_experts"], tc["num_experts_per_tok"], tc["shared_expert_intermediate_size"]
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point

    gate = top.SigmoidOp(T([1, L, qdim]), gate_raw, loc=loc(f"{p}g_sig"), ip=ip).output
    fa_g = top.MulOp(T([1, L, qdim]), [fa_out, gate], loc=loc(f"{p}fag"), ip=ip).output
    if bf16_mm is not None and L >= 256:
        o = bf16_mm(m, fa_g, f"{p}o_proj.weight", hidden, qdim, L, f"{p}o_proj")
    else:
        o = _emit_bf16_rt_matmul_L(m, fa_g, f"{p}o_proj.weight", hidden, qdim, L, f"{p}o_proj")
    res = top.AddOp(T([1, L, hidden]), [res_in, o], loc=loc(f"{p}attn_add"), ip=ip).output
    mm = top.RMSNormOp(
        T([1, L, hidden]), res, m.create_weight_op(f"{p}post_attn_ln.weight", [hidden]),
        eps=eps, loc=loc(f"{p}post_attn_ln"), ip=ip,
    ).output
    shared_out, tk_idxs, s_norm = emit_shared_router_L(m, p, mm, hidden, si, ne, top_k, L, router_topk=router_topk)
    if separate:
        return res, shared_out, mm, tk_idxs, s_norm
    res_shared = top.AddOp(T([1, L, hidden]), [res, shared_out], loc=loc(f"{p}mlp_add"), ip=ip).output
    return res_shared, mm, tk_idxs, s_norm


# ---------------------------------------------------------------------------
# Shifted-Stage Builders (with zero-copy bundled Prefill per-layer graphs)
# ---------------------------------------------------------------------------

def _build_and_fold_lin_prefill(
    lid: int, sdir: Path, q_txt: Path, stage_final: Path, stage_npz: str,
    acc_bm: Path, cfg: dict, prefill_lens, target: str, only_mlir: bool, mlirs: list,
    *, router_topk=emit_iter_topk_L, prefill_conv=None, bf16_mm=None,
):
    loc, _, top, MLIRImporter, Platform = _mlir_env()
    tc = cfg["text_config"]
    hidden = tc["hidden_size"]
    kh, vh, hd = tc["linear_num_key_heads"], tc["linear_num_value_heads"], tc["linear_key_head_dim"]
    cdim, vdim, ck = 2 * kh * hd + vh * hd, vh * hd, tc["linear_conv_kernel_dim"]
    top_k = tc["num_experts_per_tok"]
    pf_pre, pf_mid = f"minicpmv47_pf_L{lid}_pre", f"minicpmv47_pf_L{lid}_mid"

    for L in prefill_lens:
        sub_pre = sdir / f"pf_L{lid}_pre_n{L}"
        sub_pre.mkdir(exist_ok=True)
        in_sh = [[1, L, hidden], [1, ck, cdim]]
        out_sh = [[1, L, kh, hd], [1, L, kh, hd], [1, L, vh, hd], [1, L, vh], [1, L, vh], [1, L, vdim], [1, ck, cdim]]
        with MLIRImporter(in_sh, out_sh, pf_pre, Platform.LLM, ["F32"] * len(in_sh), weight_file="../w.npz") as m:
            x = top.MulConstOp(m.get_tensor_type([1, L, hidden]), m.create_input_op(loc("x"), 0), const_val=1.0, loc=loc("in0_bf16"), ip=m.insert_point).output
            c_in = m.create_input_op(loc("c"), 1)
            q_o, k_o, v_o, g_o, b_o, z_o, co = emit_lin_pre_L(
                m, lid, x, c_in, cfg, L, prefill_conv=prefill_conv, bf16_mm=bf16_mm
            )
            m.create_return_op([q_o, k_o, v_o, g_o, b_o, z_o, co])
            mlir_txt = m.print_module()
            mp = sub_pre / f"{pf_pre}.mlir"
            mp.write_text(mlir_txt)
            mlirs.append(mp)
        if not only_mlir:
            bm = _deploy_and_remap_mc47(sub_pre, mlir_txt, pf_pre, q_txt, stage_final, stage_npz,
                                        sub_pre / f"{pf_pre}.bmodel", target)
            _fold_bmodel(acc_bm, bm, sdir)

        sub_mid = sdir / f"pf_L{lid}_mid_n{L}"
        sub_mid.mkdir(exist_ok=True)
        in_sh = [[1, L, hidden], [1, L, vh, hd], [1, L, vdim]]
        out_sh = [[1, L, hidden], [1, L, hidden], [1, L, top_k], [1, L, top_k]]
        with MLIRImporter(in_sh, out_sh, pf_mid, Platform.LLM, ["F32"] * 3, weight_file="../w.npz") as m:
            res_in = top.MulConstOp(m.get_tensor_type([1, L, hidden]), m.create_input_op(loc("res_in"), 0), const_val=1.0, loc=loc("in0_bf16"), ip=m.insert_point).output
            core_in = m.create_input_op(loc("core"), 1)
            z_in = m.create_input_op(loc("z"), 2)
            rs, mm, tidx, sw = emit_lin_mid_L(
                m, lid, res_in, core_in, z_in, cfg, L, router_topk=router_topk, bf16_mm=bf16_mm
            )
            m.create_return_op([rs, mm, tidx, sw])
            mlir_txt = m.print_module()
            mp = sub_mid / f"{pf_mid}.mlir"
            mp.write_text(mlir_txt)
            mlirs.append(mp)
        if not only_mlir:
            bm = _deploy_and_remap_mc47(sub_mid, mlir_txt, pf_mid, q_txt, stage_final, stage_npz,
                                        sub_mid / f"{pf_mid}.bmodel", target)
            _fold_bmodel(acc_bm, bm, sdir)


def _build_and_fold_attn_pre_prefill(
    alid: int, sdir: Path, q_txt: Path, stage_final: Path, stage_npz: str,
    acc_bm: Path, cfg: dict, prefill_lens, target: str, only_mlir: bool, mlirs: list,
    *, bf16_mm=None,
):
    loc, _, top, MLIRImporter, Platform = _mlir_env()
    tc = cfg["text_config"]
    hidden = tc["hidden_size"]
    qh, kvh, hd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
    qdim = qh * hd
    rot_dim = int(hd * tc["rope_parameters"]["partial_rotary_factor"])
    pf_pre = f"minicpmv47_pf_L{alid}_pre"

    for L in prefill_lens:
        sub_pre = sdir / f"pf_L{alid}_pre_n{L}"
        sub_pre.mkdir(exist_ok=True)
        in_sh = [[1, L, hidden], [1, L, 1, rot_dim], [1, L, 1, rot_dim]]
        out_sh = [[1, L, qh, hd], [1, L, kvh, hd], [1, L, kvh, hd], [1, L, qdim]]
        with MLIRImporter(in_sh, out_sh, pf_pre, Platform.LLM, ["F32"] * 3, weight_file="../w.npz") as m:
            x = top.MulConstOp(m.get_tensor_type([1, L, hidden]), m.create_input_op(loc("x"), 0), const_val=1.0, loc=loc("in0_bf16"), ip=m.insert_point).output
            cos, sin = m.create_input_op(loc("cos"), 1), m.create_input_op(loc("sin"), 2)
            q_o, k_o, v_o, g_o = emit_attn_pre_L(m, alid, x, cos, sin, cfg, L, bf16_mm=bf16_mm)
            m.create_return_op([q_o, k_o, v_o, g_o])
            mlir_txt = m.print_module()
            mp = sub_pre / f"{pf_pre}.mlir"
            mp.write_text(mlir_txt)
            mlirs.append(mp)
        if not only_mlir:
            bm = _deploy_and_remap_mc47(sub_pre, mlir_txt, pf_pre, q_txt, stage_final, stage_npz,
                                        sub_pre / f"{pf_pre}.bmodel", target)
            _fold_bmodel(acc_bm, bm, sdir)


def _build_and_fold_attn_mid_prefill(
    alid: int, sdir: Path, q_txt: Path, stage_final: Path, stage_npz: str,
    acc_bm: Path, cfg: dict, prefill_lens, target: str, only_mlir: bool, mlirs: list,
    *, router_topk=emit_iter_topk_L, bf16_mm=None,
):
    loc, _, top, MLIRImporter, Platform = _mlir_env()
    tc = cfg["text_config"]
    hidden = tc["hidden_size"]
    qdim = tc["num_attention_heads"] * tc["head_dim"]
    top_k = tc["num_experts_per_tok"]
    pf_mid = f"minicpmv47_pf_L{alid}_mid"

    for L in prefill_lens:
        sub_mid = sdir / f"pf_L{alid}_mid_n{L}"
        sub_mid.mkdir(exist_ok=True)
        in_sh = [[1, L, hidden], [1, L, qdim], [1, L, qdim]]
        out_sh = [[1, L, hidden], [1, L, hidden], [1, L, top_k], [1, L, top_k]]
        with MLIRImporter(in_sh, out_sh, pf_mid, Platform.LLM, ["F32"] * 3, weight_file="../w.npz") as m:
            res_in = top.MulConstOp(m.get_tensor_type([1, L, hidden]), m.create_input_op(loc("res_in"), 0), const_val=1.0, loc=loc("in0_bf16"), ip=m.insert_point).output
            fa_in = m.create_input_op(loc("fa"), 1)
            g_in = top.MulConstOp(m.get_tensor_type([1, L, qdim]), m.create_input_op(loc("gate"), 2), const_val=1.0, loc=loc("g_bf16"), ip=m.insert_point).output
            rs, mm, tidx, sw = emit_attn_mid_L(
                m, alid, res_in, fa_in, g_in, cfg, L, router_topk=router_topk, bf16_mm=bf16_mm
            )
            m.create_return_op([rs, mm, tidx, sw])
            mlir_txt = m.print_module()
            mp = sub_mid / f"{pf_mid}.mlir"
            mp.write_text(mlir_txt)
            mlirs.append(mp)
        if not only_mlir:
            bm = _deploy_and_remap_mc47(sub_mid, mlir_txt, pf_mid, q_txt, stage_final, stage_npz,
                                        sub_mid / f"{pf_mid}.bmodel", target)
            _fold_bmodel(acc_bm, bm, sdir)


def build_shift_head(ckpt: Path, out_dir: Path, prefill_lens=DEFAULT_PREFILL_LENS,
                     chip="cv84x6", only_mlir=False, *,
                     router_topk=emit_iter_topk_L, decode_conv=None):
    """Build shifted Head (`minicpmv47_shift_head.bmodel`): L0..L2 GDN + L3_PreFA + bundled Prefill."""
    from utils.tpu_info import get_tpu_info
    loc, _, top, MLIRImporter, Platform = _mlir_env()
    target = resolve_chip(chip)
    cfg = json.loads((Path(ckpt) / "config.json").read_text())
    tc = cfg["text_config"]
    hidden = tc["hidden_size"]
    kh, vh, hd = tc["linear_num_key_heads"], tc["linear_num_value_heads"], tc["linear_key_head_dim"]
    cdim, ck = 2 * kh * hd + vh * hd, tc["linear_conv_kernel_dim"]
    qh, kvh, ahd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
    qdim = qh * ahd
    rot_dim = int(ahd * tc["rope_parameters"]["partial_rotary_factor"])
    lanes = get_tpu_info(target).npu_num
    r = SafetensorsReader(ckpt)
    net_name = "minicpmv47_shift_head"
    sdir = Path(out_dir) / "shift_head"
    sdir.mkdir(parents=True, exist_ok=True)
    final_bm = Path(out_dir) / f"{net_name}.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm

    wd, q_lines = {}, []
    for lid in (0, 1, 2):
        _add_lin_layer_weights(wd, q_lines, r, lid, cfg, lanes)
    _add_attn_pre_weights(wd, q_lines, r, 3, cfg)
    np.savez(sdir / "w.npz", **wd)
    q_txt = sdir / "q.txt"
    q_txt.write_text("".join(q_lines))

    mlirs = []
    acc_bm = sdir / "_acc.bmodel"
    acc_bm.unlink(missing_ok=True)
    sub = sdir / "dec"
    sub.mkdir(exist_ok=True)
    in_sh = [
        [1, 1, hidden], [3, ck, cdim],
        [1, vh, hd, hd], [1, vh, hd, hd], [1, vh, hd, hd],
        [1, 1, 1, rot_dim], [1, 1, 1, rot_dim],
    ]
    out_sh = [[1, 1, hidden], [3, ck, cdim], [1, 1, 2 * qdim], [1, 1, kvh, ahd], [1, 1, kvh, ahd]]
    with MLIRImporter(in_sh, out_sh, net_name, Platform.LLM, ["F32"] * len(in_sh), weight_file="../w.npz") as m:
        T, ip = m.get_tensor_type, m.insert_point
        x = top.MulConstOp(T([1, 1, hidden]), m.create_input_op(loc("input_states"), 0), const_val=1.0, loc=loc("in0_bf16"), ip=ip).output
        c_all = m.create_input_op(loc("c012"), 1)
        r0, r1, r2 = m.create_input_op(loc("r0"), 2), m.create_input_op(loc("r1"), 3), m.create_input_op(loc("r2"), 4)
        cos, sin = m.create_input_op(loc("cos"), 5), m.create_input_op(loc("sin"), 6)
        c0 = _sl(m, top, loc, [1, ck, cdim], c_all, [0, 0, 0], [1, ck, cdim], "c0_sl")
        c1 = _sl(m, top, loc, [1, ck, cdim], c_all, [1, 0, 0], [2, ck, cdim], "c1_sl")
        c2 = _sl(m, top, loc, [1, ck, cdim], c_all, [2, 0, 0], [3, ck, cdim], "c2_sl")
        x, c0_o = emit_lin_layer_decode(m, 0, x, c0, r0, cfg, lanes, router_topk=router_topk, decode_conv=decode_conv)
        x, c1_o = emit_lin_layer_decode(m, 1, x, c1, r1, cfg, lanes, router_topk=router_topk, decode_conv=decode_conv)
        x, c2_o = emit_lin_layer_decode(m, 2, x, c2, r2, cfg, lanes, router_topk=router_topk, decode_conv=decode_conv)
        c_out = top.ConcatOp(T([3, ck, cdim]), [c0_o, c1_o, c2_o], axis=0, loc=loc("c012_out"), ip=ip).output
        q3, k3, v3, g3 = emit_attn_pre_L(m, 3, x, cos, sin, cfg, 1)
        q3f = top.ReshapeOp(T([1, 1, qdim]), q3, shape=[1, 1, qdim], loc=loc("q3f"), ip=ip).output
        qg3 = top.ConcatOp(T([1, 1, 2 * qdim]), [q3f, g3], axis=2, loc=loc("qg3"), ip=ip).output
        m.create_return_op([x, c_out, qg3, k3, v3])
        mp = sub / f"{net_name}.mlir"
        mp.write_text(m.print_module())
        mlirs.append(mp)

    stage_final, stage_npz = None, None
    if not only_mlir:
        bm = sub / f"{net_name}.bmodel"
        subprocess.run([
            "model_deploy.py", "--mlir", f"{net_name}.mlir", "--chip", target, "--num_core", "4",
            "--quantize", "W4BF16", "--q_group_size", "128", "--q_symmetric", "--quantize_table",
            "../q.txt", "--quant_input", "--quant_output", "--model", f"{net_name}.bmodel",
        ], cwd=sub, check=True)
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


def build_shift_stage(stage_idx: int, ckpt: Path, out_dir: Path, windows=DEFAULT_WINDOWS,
                      prefill_lens=DEFAULT_PREFILL_LENS, chip="cv84x6", only_mlir=False, *,
                      router_topk=emit_iter_topk_L, decode_conv=None):
    """Build Zero-Concat shifted stage `minicpmv47_shift_stage_{s}.bmodel` (s=0..8, 16 IOs)."""
    from utils.tpu_info import get_tpu_info
    loc, _, top, MLIRImporter, Platform = _mlir_env()
    target = resolve_chip(chip)
    cfg = json.loads((Path(ckpt) / "config.json").read_text())
    tc = cfg["text_config"]
    hidden = tc["hidden_size"]
    kh, vh, hd = tc["linear_num_key_heads"], tc["linear_num_value_heads"], tc["linear_key_head_dim"]
    cdim, ck = 2 * kh * hd + vh * hd, tc["linear_conv_kernel_dim"]
    qh, kvh, ahd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
    qdim = qh * ahd
    rot_dim = int(ahd * tc["rope_parameters"]["partial_rotary_factor"])
    lanes = get_tpu_info(target).npu_num
    r = SafetensorsReader(ckpt)
    net_name = f"minicpmv47_shift_stage_{stage_idx}"
    sdir = Path(out_dir) / f"shift_stage_{stage_idx}"
    sdir.mkdir(parents=True, exist_ok=True)
    final_bm = Path(out_dir) / f"{net_name}.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm

    alid = 4 * stage_idx + 3
    next_alid = 4 * (stage_idx + 1) + 3
    lin_lids = [alid + 1, alid + 2, alid + 3]

    wd, q_lines = {}, []
    _add_attn_post_weights(wd, q_lines, r, alid, cfg, lanes)
    for lid in lin_lids:
        _add_lin_layer_weights(wd, q_lines, r, lid, cfg, lanes)
    _add_attn_pre_weights(wd, q_lines, r, next_alid, cfg)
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
            [1, 1, hidden], [1, 1, 2 * qdim],
            [1, win, kvh, ahd], [1, win, kvh, ahd], [1, 1, 1, win],
            [3, ck, cdim], [1, vh, hd, hd], [1, vh, hd, hd], [1, vh, hd, hd],
            [1, 1, 1, rot_dim], [1, 1, 1, rot_dim],
        ]
        out_sh = [[1, 1, hidden], [3, ck, cdim], [1, 1, 2 * qdim], [1, 1, kvh, ahd], [1, 1, kvh, ahd]]
        with MLIRImporter(in_sh, out_sh, net_name, Platform.LLM, ["F32"] * len(in_sh), weight_file="../w.npz") as m:
            T, ip = m.get_tensor_type, m.insert_point
            res_in = top.MulConstOp(T([1, 1, hidden]), m.create_input_op(loc("res_in"), 0), const_val=1.0, loc=loc("in0_bf16"), ip=ip).output
            qg_in = m.create_input_op(loc("qg_in"), 1)
            hk, hv, mask = m.create_input_op(loc("hk"), 2), m.create_input_op(loc("hv"), 3), m.create_input_op(loc("mask"), 4)
            c_all = m.create_input_op(loc("c012"), 5)
            r0, r1, r2 = m.create_input_op(loc("r0"), 6), m.create_input_op(loc("r1"), 7), m.create_input_op(loc("r2"), 8)
            cos, sin = m.create_input_op(loc("cos"), 9), m.create_input_op(loc("sin"), 10)

            q_in = top.ReshapeOp(T([1, 1, qh, ahd]), _sl(m, top, loc, [1, 1, qdim], qg_in, [0, 0, 0], [1, 1, qdim], "q_in_sl"), shape=[1, 1, qh, ahd], loc=loc("q_in_r"), ip=ip).output
            gate_in = _sl(m, top, loc, [1, 1, qdim], qg_in, [0, 0, qdim], [1, 1, 2 * qdim], "g_in_sl")
            fa = emit_decode_fa(m, alid, q_in, hk, hv, mask, qh, kvh, ahd, win)
            x = emit_attn_post_decode(m, alid, res_in, fa, gate_in, cfg, lanes, router_topk=router_topk)

            c0 = _sl(m, top, loc, [1, ck, cdim], c_all, [0, 0, 0], [1, ck, cdim], "c0_sl")
            c1 = _sl(m, top, loc, [1, ck, cdim], c_all, [1, 0, 0], [2, ck, cdim], "c1_sl")
            c2 = _sl(m, top, loc, [1, ck, cdim], c_all, [2, 0, 0], [3, ck, cdim], "c2_sl")
            x, c0_o = emit_lin_layer_decode(m, lin_lids[0], x, c0, r0, cfg, lanes, router_topk=router_topk, decode_conv=decode_conv)
            x, c1_o = emit_lin_layer_decode(m, lin_lids[1], x, c1, r1, cfg, lanes, router_topk=router_topk, decode_conv=decode_conv)
            x, c2_o = emit_lin_layer_decode(m, lin_lids[2], x, c2, r2, cfg, lanes, router_topk=router_topk, decode_conv=decode_conv)
            c_out = top.ConcatOp(T([3, ck, cdim]), [c0_o, c1_o, c2_o], axis=0, loc=loc("c012_out"), ip=ip).output

            qn, kn, vn, gn = emit_attn_pre_L(m, next_alid, x, cos, sin, cfg, 1)
            qnf = top.ReshapeOp(T([1, 1, qdim]), qn, shape=[1, 1, qdim], loc=loc(f"q{next_alid}f"), ip=ip).output
            qgn = top.ConcatOp(T([1, 1, 2 * qdim]), [qnf, gn], axis=2, loc=loc(f"qg{next_alid}"), ip=ip).output
            m.create_return_op([x, c_out, qgn, kn, vn])
            mp = sub / f"{net_name}.mlir"
            mp.write_text(m.print_module())
            mlirs.append(mp)
        if not only_mlir:
            bm = sub / f"{net_name}.bmodel"
            subprocess.run([
                "model_deploy.py", "--mlir", f"{net_name}.mlir", "--chip", target, "--num_core", "4",
                "--quantize", "W4BF16", "--q_group_size", "128", "--q_symmetric", "--quantize_table",
                "../q.txt", "--quant_input", "--quant_output", "--model", f"{net_name}.bmodel",
            ], cwd=sub, check=True)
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


def build_shift_tail(ckpt: Path, out_dir: Path, windows=DEFAULT_WINDOWS,
                     prefill_lens=DEFAULT_PREFILL_LENS, chip="cv84x6", only_mlir=False, *,
                     router_topk=emit_iter_topk_L):
    """Build Zero-Concat shifted Tail (`minicpmv47_shift_tail.bmodel`): L39_FA_Post + bundled L39_mid."""
    from utils.tpu_info import get_tpu_info
    loc, _, top, MLIRImporter, Platform = _mlir_env()
    target = resolve_chip(chip)
    cfg = json.loads((Path(ckpt) / "config.json").read_text())
    tc = cfg["text_config"]
    hidden = tc["hidden_size"]
    alid = len(tc["layer_types"]) - 1
    qh, kvh, ahd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
    qdim = qh * ahd
    lanes = get_tpu_info(target).npu_num
    r = SafetensorsReader(ckpt)
    net_name = "minicpmv47_shift_tail"
    sdir = Path(out_dir) / "shift_tail"
    sdir.mkdir(parents=True, exist_ok=True)
    final_bm = Path(out_dir) / f"{net_name}.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm

    wd, q_lines = {}, []
    _add_attn_post_weights(wd, q_lines, r, alid, cfg, lanes)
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
        in_sh = [[1, 1, hidden], [1, 1, 2 * qdim], [1, win, kvh, ahd], [1, win, kvh, ahd], [1, 1, 1, win]]
        out_sh = [[1, 1, hidden]]
        with MLIRImporter(in_sh, out_sh, net_name, Platform.LLM, ["F32"] * len(in_sh), weight_file="../w.npz") as m:
            T, ip = m.get_tensor_type, m.insert_point
            res_in = top.MulConstOp(T([1, 1, hidden]), m.create_input_op(loc("res_in"), 0), const_val=1.0, loc=loc("in0_bf16"), ip=ip).output
            qg_in = m.create_input_op(loc("qg_in"), 1)
            hk, hv, mask = m.create_input_op(loc("hk"), 2), m.create_input_op(loc("hv"), 3), m.create_input_op(loc("mask"), 4)
            q_in = top.ReshapeOp(T([1, 1, qh, ahd]), _sl(m, top, loc, [1, 1, qdim], qg_in, [0, 0, 0], [1, 1, qdim], "q_in_sl"), shape=[1, 1, qh, ahd], loc=loc("q_in_r"), ip=ip).output
            gate_in = _sl(m, top, loc, [1, 1, qdim], qg_in, [0, 0, qdim], [1, 1, 2 * qdim], "g_in_sl")
            fa = emit_decode_fa(m, alid, q_in, hk, hv, mask, qh, kvh, ahd, win)
            x = emit_attn_post_decode(m, alid, res_in, fa, gate_in, cfg, lanes, router_topk=router_topk)
            m.create_return_op([x])
            mp = sub / f"{net_name}.mlir"
            mp.write_text(m.print_module())
            mlirs.append(mp)
        if not only_mlir:
            bm = sub / f"{net_name}.bmodel"
            subprocess.run([
                "model_deploy.py", "--mlir", f"{net_name}.mlir", "--chip", target, "--num_core", "4",
                "--quantize", "W4BF16", "--q_group_size", "128", "--q_symmetric", "--quantize_table",
                "../q.txt", "--quant_input", "--quant_output", "--model", f"{net_name}.bmodel",
            ], cwd=sub, check=True)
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


# ---------------------------------------------------------------------------
# LM Head (padded 248144 -> 248320, 4x62080 aligned to 64/128, -1e4 pad mask)
# ---------------------------------------------------------------------------

def build_lm_head(ckpt: Path, out_dir: Path, chip="cv84x6", only_mlir=False, batch=1,
                  quantize: str = "BF16", q_group_size: int | None = None):
    """Build `minicpmv47_lm_head` (default native BF16 with `right_transpose=True` + pad mask)."""
    name = "minicpmv47_lm_head" if batch == 1 else f"minicpmv47_cb_lm_b{batch}"
    tc = json.loads((Path(ckpt) / "config.json").read_text())["text_config"]
    padded_vocab, _ = padded_vocab_and_chunk(tc["vocab_size"])
    return build_fused4_lm_head(
        ckpt, out_dir, net_name=name, quantize=quantize, q_group_size=q_group_size,
        chip=chip, out_name=f"{name}.bmodel", only_mlir=only_mlir, batch=batch,
        pad_vocab_to=padded_vocab, pad_mask_val=-1e4, tied=False,
        lm_key="lm_head.weight", input_name="hidden",
        ldir_name=("lm_head" if batch == 1 else name),
    )


# ---------------------------------------------------------------------------
# Shared Weight-Free 4-Core Static Prefill Helper Networks
# ---------------------------------------------------------------------------

def build_pf_gdn(ckpt: Path, out_dir: Path, lens=DEFAULT_GDN_LENS, chip="cv84x6", only_mlir=False):
    final_bm = Path(out_dir) / "minicpmv47_pf_gdn.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm
    loc, _, _, MLIRImporter, Platform = _mlir_env()
    tc = json.loads((Path(ckpt) / "config.json").read_text())["text_config"]
    kh, vh, hd = tc["linear_num_key_heads"], tc["linear_num_value_heads"], tc["linear_key_head_dim"]
    target = resolve_chip(chip)
    gdir = Path(out_dir) / "pf_gdn"
    gdir.mkdir(parents=True, exist_ok=True)
    bmodels, mlirs = [], []
    for L in lens:
        C = min(int(L), 64)
        n_steps = int(math.log2(C))
        sub = gdir / f"n{L}"
        sub.mkdir(exist_ok=True)
        in_sh = [
            [1, L, kh, hd], [1, L, kh, hd], [1, L, vh, hd], [1, L, vh], [1, L, vh], [1, vh, hd, hd],
            [C, C], [1, 1, C, C], [n_steps, 1, C, C], [1, 1, C, C],
        ]
        out_sh = [[1, L, vh, hd], [1, vh, hd, hd]]
        with MLIRImporter(in_sh, out_sh, "minicpmv47_pf_gdn", Platform.LLM, ["F32"] * 10, weight_file="") as m:
            q, k, v, g, beta, rec0 = [m.create_input_op(loc(n), i) for i, n in enumerate(["q", "k", "v", "g", "beta", "r0"])]
            gc = tuple(m.create_input_op(loc(n), 6 + i) for i, n in enumerate(["tril_t", "tril_inc", "block_masks", "eye"]))
            out, sout = emit_static_chunk_gdn(m, q, k, v, g, beta, rec0, gc, L, kh=kh, vh=vh, d=hd, C=C, prefix="gdn.")
            m.create_return_op([out, sout])
            mp = sub / "minicpmv47_pf_gdn.mlir"
            mp.write_text(m.print_module())
            mlirs.append(mp)
        if not only_mlir:
            bm = sub / "minicpmv47_pf_gdn.bmodel"
            subprocess.run([
                "model_deploy.py", "--mlir", "minicpmv47_pf_gdn.mlir", "--chip", target, "--num_core", "4",
                "--quantize", "W4BF16", "--q_group_size", "128", "--q_symmetric",
                "--quant_input", "--quant_output", "--model", str(bm.resolve()),
            ], cwd=sub, check=True)
            bmodels.append(str(bm))
    if only_mlir:
        return mlirs
    subprocess.run(["model_tool", "--combine", *bmodels, "-o", str(final_bm)], check=True)
    return final_bm


def build_pf_res_add(ckpt: Path, out_dir: Path, lens=DEFAULT_PREFILL_LENS, chip="cv84x6", only_mlir=False):
    """Weight-free 4-core static BF16 residual add `res_out = res_in + moe_in` ([1, L, hidden])."""
    final_bm = Path(out_dir) / "minicpmv47_pf_res_add.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm
    loc, _, top, MLIRImporter, Platform = _mlir_env()
    hidden = json.loads((Path(ckpt) / "config.json").read_text())["text_config"]["hidden_size"]
    target = resolve_chip(chip)
    adir = Path(out_dir) / "pf_res_add"
    adir.mkdir(parents=True, exist_ok=True)
    bmodels, mlirs = [], []
    for L in lens:
        sub = adir / f"n{L}"
        sub.mkdir(exist_ok=True)
        in_sh = [[1, L, hidden], [1, L, hidden]]
        with MLIRImporter(in_sh, [[1, L, hidden]], "minicpmv47_pf_res_add", Platform.LLM, ["F32", "F32"], weight_file="") as m:
            res_in = m.create_input_op(loc("res_in"), 0)
            moe_in = m.create_input_op(loc("moe_in"), 1)
            out = top.AddOp(m.get_tensor_type([1, L, hidden]), [res_in, moe_in], loc=loc("res_add"), ip=m.insert_point).output
            m.create_return_op([out])
            mp = sub / "minicpmv47_pf_res_add.mlir"
            mp.write_text(m.print_module())
            mlirs.append(mp)
        if not only_mlir:
            bm = sub / "minicpmv47_pf_res_add.bmodel"
            subprocess.run([
                "model_deploy.py", "--mlir", "minicpmv47_pf_res_add.mlir", "--chip", target, "--num_core", "4",
                "--quantize", "BF16", "--quant_input", "--quant_output", "--model", str(bm.resolve()),
            ], cwd=sub, check=True)
            bmodels.append(str(bm))
    if only_mlir:
        return mlirs
    subprocess.run(["model_tool", "--combine", *bmodels, "-o", str(final_bm)], check=True)
    return final_bm


def batch_owners(batches=(2, 4)):
    """Each projection must use the exact coefficient block of its shifted B=1 owner."""
    result = {}
    for b in batches:
        result[f"minicpmv47_cb_lm_b{b}"] = "minicpmv47_lm_head"
        for lid in range(40):
            name = f"minicpmv47_cb_L{lid}"
            s = lid // 4
            owner = "head" if s == 0 else f"stage_{s - 1}"
            if lid % 4 == 3:
                result[f"{name}_pre_b{b}"] = "minicpmv47_shift_" + owner
                owner = "tail" if lid == 39 else f"stage_{s}"
            result[f"{name}_b{b}"] = "minicpmv47_shift_" + owner
    return result


def batch_layer_mlir(cfg, lid, batch, pre=False, *, router_topk=emit_iter_topk_L, decode_conv=None):
    loc, _, top, MLIRImporter, Platform = _mlir_env()
    t = cfg["text_config"]
    h, k = t["hidden_size"], t["num_experts_per_tok"]
    q, kv, d = t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"]
    rot = int(d * t["rope_parameters"]["partial_rotary_factor"])
    kh, vh, hd = t["linear_num_key_heads"], t["linear_num_value_heads"], t["linear_key_head_dim"]
    c = [1, t["linear_conv_kernel_dim"], (2 * kh + vh) * hd]
    x = [1, batch, h]
    inputs = {"x": x}
    outputs = [x, [1, batch, k]]
    suffix = "_pre" if pre else ""
    name = f"minicpmv47_cb_L{lid}{suffix}_b{batch}"
    if name not in batch_owners(range(2, 9)):
        raise ValueError(name)
    if pre:
        inputs.update(cos=[1, batch, 1, rot], sin=[1, batch, 1, rot])
        outputs = [[1, batch, q, d], [1, batch, q*d]] + [[1, 1, kv, d]] * (2 * batch)
    elif lid % 4 == 3:
        inputs.update(fa=[1, batch, q*d], gate=[1, batch, q*d])
    else:
        for i in range(batch):
            inputs[f"conv_{i}"] = c
            inputs[f"rec_{i}"] = [1, vh, hd, hd]
            outputs.append(c)
    with MLIRImporter(list(inputs.values()), outputs, name, Platform.LLM,
                      ["F32"] * len(inputs), weight_file="w.npz") as m:
        a = {key: m.create_input_op(loc(key), i) for i, key in enumerate(inputs)}
        hidden = top.MulConstOp(m.get_tensor_type(x), a["x"], const_val=1.0,
                                loc=loc("in0_bf16"), ip=m.insert_point).output
        if pre:
            query, key, value, gate = emit_attn_pre_L(m, lid, hidden, a["cos"], a["sin"], cfg, batch, decode_batch=True)
            out = [query, gate]
            for i in range(batch):
                for tag, v in (("k", key), ("v", value)):
                    out.append(_sl(m, top, loc, [1, 1, kv, d], v, [0, i, 0, 0],
                                   [1, i+1, kv, d], f"{tag}_{i}"))
        elif lid % 4 == 3:
            gate = top.MulConstOp(m.get_tensor_type([1, batch, q*d]), a["gate"], const_val=1.0,
                                  loc=loc("g_bf16"), ip=m.insert_point).output
            out = list(emit_attn_mid_L(m, lid, hidden, a["fa"], gate, cfg, batch, separate=True,
                                       router_topk=router_topk))
        else:
            out = emit_lin_layer_decode(m, lid, hidden, [a[f"conv_{i}"] for i in range(batch)],
                                        [a[f"rec_{i}"] for i in range(batch)], cfg, 16,
                                        router_topk=router_topk, decode_conv=decode_conv)
        if not pre:
            res, shared, mm, ids, scores, *history = out
            rows = []
            prefix = f"L{lid:02d}."
            for i in range(batch):
                tag = f"{prefix}lane{i}."
                def row(value, width, suffix):
                    return _sl(m, top, loc, [1, 1, width], value, [0, i, 0],
                               [1, i+1, width], tag + suffix)
                rows.append(_expert_row(m, prefix, tag, row(mm, h, "mm"), row(ids, k, "ids"),
                                        row(scores, k, "scores"), h, t["moe_intermediate_size"],
                                        t["num_experts"], k, 16))
            def add(left, right, suffix):
                return top.AddOp(m.get_tensor_type(x), [left, right],
                                 loc=loc(prefix + suffix), ip=m.insert_point).output
            routed = top.ConcatOp(m.get_tensor_type(x), rows, axis=1, loc=loc(prefix + "routed"),
                                  ip=m.insert_point).output
            out = [add(res, add(shared, routed, "moe_out"), "mlp_add"), ids, *history]
        m.create_return_op(out)
        return m.print_module()


def build_batch_layer(ckpt, work, lid, batch, pre=False, chip="bm1684x2"):
    """Lower a static decode graph with shared projections and lane-local routed experts."""
    cfg = json.loads((ckpt / "config.json").read_text())
    name = f"minicpmv47_cb_L{lid}{'_pre' if pre else ''}_b{batch}"
    sub = work / name
    sub.mkdir(parents=True, exist_ok=True)
    wd, table = {}, []
    reader = SafetensorsReader(ckpt)
    if pre:
        _add_attn_pre_weights(wd, table, reader, lid, cfg)
    elif lid % 4 == 3:
        _add_attn_post_weights(wd, table, reader, lid, cfg, 16)
    else:
        _add_lin_layer_weights(wd, table, reader, lid, cfg, 16)
    np.savez(sub / "w.npz", **wd)
    (sub / "q.txt").write_text("".join(table))
    (sub / f"{name}.mlir").write_text(batch_layer_mlir(cfg, lid, batch, pre))
    subprocess.run(["model_deploy.py", "--mlir", f"{name}.mlir", "--chip", resolve_chip(chip),
                    "--num_core", "4", "--quantize", "W4BF16", "--q_group_size", "128",
                    "--q_symmetric", "--quantize_table", "q.txt", "--quant_input", "--quant_output",
                    "--model", "raw.bmodel"], cwd=sub, check=True)
    return sub / f"{name}_{resolve_chip(chip)}_w4bf16_final.mlir"


def _check_decode_schedule(name, text):
    # A global RMSNorm instead of the single-row local Q/K kernel can differ
    # by one BF16 ULP. Fail closed if a compiler version changes this grouping.
    batch = int(name[-1])
    if "_pre_" in name:
        local_norms = sum('"tpu.RMSNorm"' in line and "ginfo =" in line
                          for line in text.splitlines())
        if local_norms != 2 * batch:
            raise ValueError(f"Expected paired local Q/K RMSNorm in {name}")
    elif text.count('"tpu.Mlp"') != batch:
        raise ValueError(f"Expected one routed Mlp per lane in {name}")


def link_batch_layer(final, owner_mlir, owner_model, *, target_dir=None):
    """Resolve weight references against the B=1 net before generating commands.

    Suppress the private coefficient payload. The combined model's metadata
    will reference the original CoeffMem. Verify the actual packed bytes,
    including compiler-generated copies of per-lane convolution taps.
    """
    import re
    import struct
    from debugger.bmodel_fbs import Model
    from llm.Qwen4BatchedPrefill import parse_final_mlir_weights

    sub = target_dir or final.parent
    sub.mkdir(exist_ok=True)
    text = final.read_text()
    if sub != final.parent:
        # The op sequence and quantisation are invariant within a layer type.
        # Instantiate only the command stream, never a copy of the expert data.
        def layer(path):
            return int(path.name.split("_")[2][1:])
        text = text.replace(final.parent.name, sub.name)
        text = text.replace(f"L{layer(final.parent):02d}.", f"L{layer(sub):02d}.")
    _check_decode_schedule(sub.name, text)
    base, _, _, _, weights, _ = parse_final_mlir_weights(text)
    start, size, _, _, owner, _ = parse_final_mlir_weights(owner_mlir.read_text())
    with owner_model.open("rb") as src:
        def block(f):
            hdr, length = struct.unpack_from("<II", f.read(64), 4)
            f.seek(hdr)
            coeff = Model.GetRootAs(f.read(length), 0).Net(0).Parameter(0).CoeffMem()
            binary = coeff.BinaryCoeff()
            return hdr + length + binary.Start(), binary.Size()

        source, total = block(src)
        if sub == final.parent:
            with (sub / "raw.bmodel").open("rb") as raw:
                private, _ = block(raw)
        if start != base or total != size or not weights:
            raise ValueError(f"Unexpected coefficient layout for {final}")
        lookup = {}
        for key, (shape, addr) in weights.items():
            original = re.sub(r"^L\d+\.lane\d+\.(?:cm\d+|gmul|exp_s0_mlp|[qk]_norm)(?=L)", "", key)
            original = re.sub(r"\.lane\d+\.exp_s0_mlp_", ".exp_s0_mlp_", original)
            expected, target = owner[original]
            dims = shape.split("x")
            dtype = np.dtype({"bf16": "u2", "ui8": "u1", "i8": "i1", "f32": "f4",
                              "i32": "i4"}[dims[-1]])
            n = math.prod(map(int, dims[:-1])) * dtype.itemsize
            if expected != shape or target < start or target + n > start + size:
                raise ValueError(f"Coefficient mismatch for {key}")
            if sub == final.parent:
                with (sub / "raw.bmodel").open("rb") as raw:
                    src.seek(source + target - start)
                    raw.seek(private + addr - base)
                    if src.read(n) != raw.read(n):
                        raise ValueError(f"Packed bytes differ for {key}")
            lookup[addr] = target
    text = re.sub(r"(,\s*)(\d+)(\s*:\s*i64>)",
                  lambda m: m[1] + str(lookup.get(int(m[2]), m[2])) + m[3], text)
    text = re.sub(r"module\.coeff_size = \d+ : i64", "module.coeff_size = 0 : i64", text)
    path = sub / "linked.mlir"
    path.write_text(text)
    result = sub / "commands.bmodel"
    subprocess.run(["tpuc-opt", str(path.resolve()),
                    f"--codegen=model_file={result.resolve()} embed_debug_info=False model_version=latest bmodel_only=False gdma_check=False rvti=False",
                    "-o", "/dev/null"], cwd=sub, check=True)
    return result


def combine_batch(base, work, dest, flatc="flatc"):
    """Reuse B=1 payloads without materialising 100 stage-sized expert copies."""
    import struct
    import tempfile

    manifest = json.loads((base.parent / "model-manifest.json").read_text())
    if manifest["model"] != base.name or manifest["windows"] != list(DEFAULT_WINDOWS):
        raise ValueError("Expected the original 14-window volume")
    dest.mkdir(exist_ok=True, parents=True)
    if (dest / base.name).exists() or base.resolve() == (dest / base.name).resolve():
        raise FileExistsError(dest / base.name)
    owners = batch_owners()
    parts = [work / name / "commands.bmodel" for name in owners if "_lm_" not in name]
    parts.extend(work / f"minicpmv47_cb_{tag}.bmodel" for tag in ("fa", "lm_b2", "lm_b4"))
    schema = Path(__file__).resolve().parents[2] / "include/tpu_mlir/Builder/BM168x/bmodel.fbs"
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        folder = Path(tmp)
        combined = folder / "all.bmodel"
        delta = folder / "decode.bmodel"
        subprocess.run(["model_tool", "--combine", *map(str, parts), "-o", str(delta)], check=True)

        def metadata(path):
            with path.open("rb") as f:
                header = bytearray(f.read(64))
                start, length, size = struct.unpack_from("<IIQ", header, 4)
                if start != 64 or start + length + size != path.stat().st_size:
                    raise ValueError("Unexpected BModel header")
                (folder / "meta.bin").write_bytes(f.read(length))
            subprocess.run([flatc, "-t", "--strict-json", "--raw-binary", "-o", str(folder),
                            str(schema), "--", str(folder / "meta.bin")], check=True)
            data = json.loads((folder / "meta.json").read_text())
            return data, header, start + length, size

        data, header, offset, size = metadata(base)
        extra, _, begin, _ = metadata(delta)
        nets = {n["name"]: n["parameter"][0] for n in data["net"]}
        if data["chip"] != extra["chip"] or len(nets) != manifest["network_count"]:
            raise ValueError("Unexpected base model")
        if {n["name"] for n in extra["net"]} != set(owners) | {"minicpmv47_cb_fa"}:
            raise ValueError("Unexpected decode inventory")

        # Keep all base offsets intact. Only copy Binary structs referenced
        # by the new command streams, never the repeated kernel or LM weights.
        payload = bytearray()
        def relocate(obj):
            if isinstance(obj, list):
                for item in obj:
                    relocate(item)
            elif isinstance(obj, dict):
                if obj.keys() == {"start", "size"} and obj["size"]:
                    src.seek(begin + obj["start"])
                    chunk = src.read(obj["size"])
                    if len(chunk) != obj["size"]:
                        raise ValueError("Truncated command block")
                    obj["start"] = size + len(payload)
                    payload.extend(chunk)
                    payload.extend(bytes(-len(payload) % 64))
                else:
                    for item in obj.values():
                        relocate(item)

        with delta.open("rb") as src:
            for net in extra["net"]:
                name = net["name"]
                # BMRuntime uses BF16 for activations, FP32/I32 for ArgMax.
                # Refuse implicit FP32 graph boundaries before packaging.
                if net.get("addr_mode") != 2:
                    raise ValueError(f"Expected IO_TAG for {name}")
                for stage in net["parameter"]:
                    ios = stage["input_tensor"] + stage["output_tensor"]
                    types = [t.get("data_type", 0) for t in ios]
                    expected = [8] * len(ios)
                    if "_lm_" in name:
                        expected[-2:] = [0, 6]
                    if types != expected or stage.get("is_dynamic") or stage.get("cpu_mem_size"):
                        raise ValueError(f"Non-static or incompatible decode I/O for {name}: {types}")
                param = net["parameter"][0]
                coeff = param.pop("coeff_mem", None)
                relocate(net)
                if name in owners:
                    block = nets[owners[name]]["coeff_mem"]
                    if "_lm_" in name:
                        if coeff["check_code"] != block["check_code"] or coeff["address"] != block["address"]:
                            raise ValueError("LM coefficients not shared")
                    elif coeff:
                        raise ValueError("Unexpected private coefficients")
                    param["coeff_mem"] = block
                data["net"].append(net)
                nets[name] = param
        data["neuron_size"] = max(data["neuron_size"], extra["neuron_size"])
        meta = folder / "meta.json"
        meta.write_text(json.dumps(data))
        subprocess.run([flatc, "-b", "-o", str(folder), str(schema), str(meta)], check=True)
        binary = (folder / "meta.bin").read_bytes()
        length = ((len(binary) + 64 + 4095) & ~4095) - 64
        struct.pack_into("<IQ", header, 8, length, size + len(payload))
        import shutil
        with combined.open("wb") as dst, base.open("rb") as original:
            dst.write(header + binary.ljust(length, b"\0"))
            original.seek(offset)
            shutil.copyfileobj(original, dst, 32 << 20)
            dst.write(payload)
        manifest.update(network_count=len(nets), decode_batches=[2, 4])
        (dest / "model-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        combined.rename(dest / base.name)
    return dest / base.name


DEFAULT_FA_CAUSAL_CONFIGS = (
    (64, 64), (256, 256), (512, 512), (1024, 1024), (2048, 2048),
    (2048, 4096), (2048, 6144), (2048, 8192), (2048, 10240), (2048, 12288),
    (2048, 14336), (2048, 16384),
)


def build_pf_fa_causal(ckpt: Path, out_dir: Path, configs=DEFAULT_FA_CAUSAL_CONFIGS,
                       mask_size: int = 128, chip="cv84x6", only_mlir=False, *, codegen_env=None):
    """Build 4-core M-tiled causal `minicpmv47_pf_fa_causal.bmodel` (`mask_size=128`)."""
    final_bm = Path(out_dir) / "minicpmv47_pf_fa_causal.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm
    loc, _, top, MLIRImporter, Platform = _mlir_env()
    tc = json.loads((Path(ckpt) / "config.json").read_text())["text_config"]
    qh, kvh, hd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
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
        with MLIRImporter(in_sh, [[1, mq, qdim]], "minicpmv47_pf_fa_causal", Platform.LLM, ["F32"] * 3, weight_file="../mask.npz") as m:
            T, ip = m.get_tensor_type, m.insert_point
            q, k, v = m.create_input_op(loc("q"), 0), m.create_input_op(loc("k"), 1), m.create_input_op(loc("v"), 2)
            mask_op = m.create_weight_op("mask_w", [mask_size, mask_size])
            fa = top.FAttentionOp(
                T([1, mq, qdim]), q, k, v, mask_op, m.none_op, scale=hd**-0.5,
                batch=1, q_head=qh, kv_head=kvh, dim=hd, mq=mq, mk=mk,
                keep_dims=False, mask_size=mask_size, loc=loc("fa"), ip=ip,
            ).output
            m.create_return_op([fa])
            mp = sub / "minicpmv47_pf_fa_causal.mlir"
            mp.write_text(m.print_module())
            mlirs.append(mp)
        if not only_mlir:
            bm = sub / "minicpmv47_pf_fa_causal.bmodel"
            subprocess.run([
                "model_deploy.py", "--mlir", "minicpmv47_pf_fa_causal.mlir", "--chip", target, "--num_core", "4",
                "--quantize", "BF16", "--quant_input", "--quant_output", "--model", str(bm.resolve()),
            ], cwd=sub, check=True, env=codegen_env)
            bmodels.append(str(bm))
    if only_mlir:
        return mlirs
    subprocess.run(["model_tool", "--combine", *bmodels, "-o", str(final_bm)], check=True)
    for p in fdir.rglob("*.npz"):
        p.unlink(missing_ok=True)
    return final_bm


def build_pf_fa(ckpt: Path, out_dir: Path, configs=DEFAULT_FA_CONFIGS, chip="cv84x6", only_mlir=False,
                decode=False, *, codegen_env=None):
    name = "minicpmv47_cb_fa" if decode else "minicpmv47_pf_fa"
    final_bm = Path(out_dir) / f"{name}.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm
    loc, _, top, MLIRImporter, Platform = _mlir_env()
    tc = json.loads((Path(ckpt) / "config.json").read_text())["text_config"]
    qh, kvh, hd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
    qdim = qh * hd
    target = resolve_chip(chip)
    fdir = Path(out_dir) / ("cb_fa" if decode else "pf_fa")
    fdir.mkdir(parents=True, exist_ok=True)
    bmodels, mlirs = [], []
    for mq, mk in configs:
        sub = fdir / f"q{mq}_k{mk}"
        sub.mkdir(exist_ok=True)
        in_sh = [[1, mq, qh, hd], [1, mk, kvh, hd], [1, mk, kvh, hd], [1, 1, mq, mk]]
        with MLIRImporter(in_sh, [[1, mq, qdim]], name, Platform.LLM, ["F32"] * 4, weight_file="") as m:
            T, ip = m.get_tensor_type, m.insert_point
            q, k, v, mask = [m.create_input_op(loc(n), i) for i, n in enumerate(["q", "k", "v", "mask"])]
            if decode:
                fa = emit_decode_fa(m, 3, q, k, v, mask, qh, kvh, hd, mk)
                (sub / "q.txt").write_text("".join(splitk_fa_qtable_lines(3)))
            else:
                fa = top.FAttentionOp(
                    T([1, mq, qdim]), q, k, v, mask, m.none_op, scale=hd**-0.5,
                    batch=1, q_head=qh, kv_head=kvh, dim=hd, mq=mq, mk=mk,
                    keep_dims=False, mask_size=0, loc=loc("fa"), ip=ip,
                ).output
            m.create_return_op([fa])
            mp = sub / f"{name}.mlir"
            mp.write_text(m.print_module())
            mlirs.append(mp)
        if not only_mlir:
            bm = sub / f"{name}.bmodel"
            subprocess.run([
                "model_deploy.py", "--mlir", f"{name}.mlir", "--chip", target, "--num_core", "4",
                "--quantize", "BF16", *(["--quantize_table", "q.txt"] if decode else []), "--quant_input", "--quant_output", "--model", str(bm.resolve()),
            ], cwd=sub, check=True, env=codegen_env)
            bmodels.append(str(bm))
    if only_mlir:
        return mlirs
    subprocess.run(["model_tool", "--combine", *bmodels, "-o", str(final_bm)], check=True)
    return final_bm


def build_pf_expert_mlp(ckpt: Path, out_dir: Path, *, count: int = 1, lens=None,
                        chip="cv84x6", only_mlir=False):
    """Weight-free 4-core static IO_TAG pre-interleaved packed `tpu.A16MatMul` MoE (1x, 2x, 4x)."""
    net_name = "minicpmv47_pf_expert_mlp" if count == 1 else f"minicpmv47_pf_expert_mlp_{count}x"
    if lens is None:
        lens = DEFAULT_EXPERT_MLP_LENS if count == 1 else (
            DEFAULT_EXPERT_MLP_2X_LENS if count == 2 else DEFAULT_EXPERT_MLP_4X_LENS
        )
    final_bm = Path(out_dir) / f"{net_name}.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm
    from utils.tpu_info import get_tpu_info
    tc = json.loads((Path(ckpt) / "config.json").read_text())["text_config"]
    hidden, inter = tc["hidden_size"], tc["moe_intermediate_size"]
    target = resolve_chip(chip)
    lanes = get_tpu_info(target).npu_num
    edir = Path(out_dir) / net_name
    edir.mkdir(parents=True, exist_ok=True)
    bmodels, mlirs = [], []
    for M in lens:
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
    return final_bm


def build_pf_row_gather(ckpt: Path, out_dir: Path, lens=DEFAULT_PF_ROW_GATHER_LENS,
                        src_rows: int = 2048, chip="cv84x6", only_mlir=False):
    final_bm = Path(out_dir) / "minicpmv47_pf_row_gather.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm
    hidden = json.loads((Path(ckpt) / "config.json").read_text())["text_config"]["hidden_size"]
    target = resolve_chip(chip)
    gdir = Path(out_dir) / "pf_row_gather"
    gdir.mkdir(parents=True, exist_ok=True)
    bmodels, mlirs = [], []
    for R in lens:
        sub = gdir / f"r{R}"
        sub.mkdir(exist_ok=True)
        mp = sub / "minicpmv47_pf_row_gather.mlir"
        mp.write_text(
            f'#loc = loc(unknown)\n'
            f'module @minicpmv47_pf_row_gather attributes {{module.FLOPs = 0 : i64, module.addr_mode = "io_tag", '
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
            bm = sub / "minicpmv47_pf_row_gather.bmodel"
            _compile_tpu_io_tag_bmodel(mp, bm, sub, use_lg=False)
            bmodels.append(str(bm))
    if only_mlir:
        return mlirs
    subprocess.run(["model_tool", "--combine", *bmodels, "-o", str(final_bm)], check=True)
    return final_bm


# ---------------------------------------------------------------------------
# Static 4-Core Multi-Bucket BF16 Vision Encoders (vit_16x + vit_4x, weight-shared)
# Fixes upstream MiniCPMV4_6Converter is_v47 double-gather bug!
# ---------------------------------------------------------------------------

def _collect_vit_weights(r: SafetensorsReader, cfg: dict) -> dict:
    vc = cfg["vision_config"]
    depth = int(vc["num_hidden_layers"])
    vp = "model.vision_tower"
    mp = "model.merger.mlp.0"
    vm = f"{vp}.vit_merger"
    wd = {}

    def add_ln(path):
        wd[f"{path}.weight"] = r.f32(f"{path}.weight")
        wd[f"{path}.bias"] = r.f32(f"{path}.bias")

    def add_lin(path):
        wd[f"{path}.weight"] = np.ascontiguousarray(r.f32(f"{path}.weight").T)
        wd[f"{path}.bias"] = r.f32(f"{path}.bias")

    wd[f"{vp}.embeddings.patch_embedding.weight"] = r.f32(f"{vp}.embeddings.patch_embedding.weight")
    wd[f"{vp}.embeddings.patch_embedding.bias"] = r.f32(f"{vp}.embeddings.patch_embedding.bias")
    wd[f"{vp}.embeddings.position_embedding.weight"] = r.f32(f"{vp}.embeddings.position_embedding.weight")
    add_ln(f"{vp}.post_layernorm")

    for i in range(depth):
        lp = f"{vp}.encoder.layers.{i}"
        add_ln(f"{lp}.layer_norm1")
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            add_lin(f"{lp}.self_attn.{proj}")
        add_ln(f"{lp}.layer_norm2")
        add_lin(f"{lp}.mlp.fc1")
        add_lin(f"{lp}.mlp.fc2")

    # ViT window attention merger (used by vit_16x)
    add_ln(f"{vm}.layer_norm1")
    for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
        add_lin(f"{vm}.self_attn.{proj}")
    add_ln(f"{vm}.pre_norm")
    add_lin(f"{vm}.linear_1")
    add_lin(f"{vm}.linear_2")

    # DownsampleMLP merger (model.merger.mlp.0)
    add_ln(f"{mp}.pre_norm")
    add_lin(f"{mp}.linear_1")
    add_lin(f"{mp}.linear_2")
    return wd


def _emit_vit_mlir(cfg: dict, patches: int, mode: str, net_name: str, weight_file: str) -> str:
    """Emit 100% static 4-core BF16 MiniCPM-V-4.7 ViT MLIR (exact HF v4.7 semantics).

    Static padding masks (`mask_pre [1, 1, 1, N]` and for 16x `mask_post [1, 1, 1, N//4]`) are
    tiled once inside the graph to `[1, 1, N, N]` / `[1, 1, N//4, N//4]` so valid patches attend
    exclusively to valid patches (bit-exact parity with variable-length unpadded ViT).
    """
    assert mode in ("16x", "4x")
    assert patches % 16 == 0, f"patches={patches} must be divisible by 16"
    loc, StringAttr, top, MLIRImporter, Platform = _mlir_env()
    vc, tc = cfg["vision_config"], cfg["text_config"]
    D = int(vc["hidden_size"])
    D_ff = int(vc["intermediate_size"])
    n_heads = int(vc["num_attention_heads"])
    d_head = D // n_heads
    depth = int(vc["num_hidden_layers"])
    ps = int(vc["patch_size"])
    ln_eps = float(vc.get("layer_norm_eps", 1e-6))
    insert_layer_id = int(vc.get("insert_layer_id", 6))
    num_pos = (int(vc["image_size"]) // ps) ** 2
    D_text = int(tc["hidden_size"])
    vp, vm, mp = "model.vision_tower", "model.vision_tower.vit_merger", "model.merger.mlp.0"

    post_patches = patches // 4 if mode == "16x" else patches
    out_tokens = patches // 16 if mode == "16x" else patches // 4

    in_shapes = [
        [1, 3, ps, patches * ps],  # pixel_values
        [patches],                 # pos_ids (int32)
        [post_patches],            # merger.reorder_index (int32)
        [1, 1, 1, patches],        # mask_pre (0 valid, -10000 pad)
    ]
    in_types = ["F32", "INT32", "INT32", "F32"]
    if mode == "16x":
        in_shapes.extend([[patches], [1, 1, 1, post_patches]])  # window_index, mask_post
        in_types.extend(["INT32", "F32"])

    with MLIRImporter(in_shapes, [[out_tokens, D_text]], net_name, Platform.LLM, in_types, weight_file=weight_file) as m:
        T, ip = m.get_tensor_type, m.insert_point

        def ln(x, path, dim, eps=ln_eps):
            shape = list(x.type.shape)
            return top.LayerNormOp(
                T(shape), x,
                m.create_weight_op(f"{path}.weight", [dim]),
                m.create_weight_op(f"{path}.bias", [dim]),
                normalized_shape=[dim], axis=len(shape) - 1, eps=eps,
                loc=loc(path), ip=ip,
            ).output

        def lin(x, path, in_d, out_d):
            out_sh = list(x.type.shape)[:-1] + [out_d]
            return top.MatMulOp(
                T(out_sh), x,
                m.create_weight_op(f"{path}.weight", [in_d, out_d]),
                m.create_weight_op(f"{path}.bias", [out_d]),
                loc=loc(path), ip=ip,
            ).output

        def gelu_tanh(x, name):
            return top.GELUOp(
                T(list(x.type.shape)), x, approx_mode=StringAttr.get("tanh"),
                loc=loc(name), ip=ip,
            ).output

        def vision_block(idx, x, n_tok, mask_2d):
            lp = f"{vp}.encoder.layers.{idx}"
            h = ln(x, f"{lp}.layer_norm1", D)
            q = top.ReshapeOp(T([1, n_tok, n_heads, d_head]), lin(h, f"{lp}.self_attn.q_proj", D, D), shape=[1, n_tok, n_heads, d_head], loc=loc(f"{lp}.qr"), ip=ip).output
            k = top.ReshapeOp(T([1, n_tok, n_heads, d_head]), lin(h, f"{lp}.self_attn.k_proj", D, D), shape=[1, n_tok, n_heads, d_head], loc=loc(f"{lp}.kr"), ip=ip).output
            v = top.ReshapeOp(T([1, n_tok, n_heads, d_head]), lin(h, f"{lp}.self_attn.v_proj", D, D), shape=[1, n_tok, n_heads, d_head], loc=loc(f"{lp}.vr"), ip=ip).output
            fa = top.FAttentionOp(
                T([1, n_tok, D]), q, k, v, mask_2d, m.none_op, scale=d_head**-0.5,
                batch=1, q_head=n_heads, kv_head=n_heads, dim=d_head, mq=n_tok, mk=n_tok,
                keep_dims=False, mask_size=0, loc=loc(f"{lp}.fa"), ip=ip,
            ).output
            fa2 = top.ReshapeOp(T([n_tok, D]), fa, shape=[n_tok, D], loc=loc(f"{lp}.fa2"), ip=ip).output
            ao = lin(fa2, f"{lp}.self_attn.out_proj", D, D)
            x = top.AddOp(T([n_tok, D]), [x, ao], loc=loc(f"{lp}.res1"), ip=ip).output
            h2 = ln(x, f"{lp}.layer_norm2", D)
            fc1 = gelu_tanh(lin(h2, f"{lp}.mlp.fc1", D, D_ff), f"{lp}.mlp.gelu")
            fc2 = lin(fc1, f"{lp}.mlp.fc2", D_ff, D)
            return top.AddOp(T([n_tok, D]), [x, fc2], loc=loc(f"{lp}.res2"), ip=ip).output

        def vit_window_merger(x, win_idx):
            """Exact HF MiniCPMV4_7ViTWindowAttentionMerger (no reverse_index, no double-gather)."""
            n_win = patches // 4
            win_d = D * 4
            win_ff = int(vc.get("window_intermediate_size", D_ff * 4))
            h = ln(x, f"{vm}.layer_norm1", D)
            h_w = top.GatherOp(T([patches, D]), h, win_idx, axis=0, loc=loc(f"{vm}.gather_ln"), ip=ip).output
            bw = top.ReshapeOp(T([n_win, 4, D]), h_w, shape=[n_win, 4, D], loc=loc(f"{vm}.bw"), ip=ip).output
            q = top.ReshapeOp(T([n_win, 4, n_heads, d_head]), lin(bw, f"{vm}.self_attn.q_proj", D, D), shape=[n_win, 4, n_heads, d_head], loc=loc(f"{vm}.qr"), ip=ip).output
            k = top.ReshapeOp(T([n_win, 4, n_heads, d_head]), lin(bw, f"{vm}.self_attn.k_proj", D, D), shape=[n_win, 4, n_heads, d_head], loc=loc(f"{vm}.kr"), ip=ip).output
            v = top.ReshapeOp(T([n_win, 4, n_heads, d_head]), lin(bw, f"{vm}.self_attn.v_proj", D, D), shape=[n_win, 4, n_heads, d_head], loc=loc(f"{vm}.vr"), ip=ip).output
            fa = top.FAttentionOp(
                T([n_win, 4, D]), q, k, v, m.none_op, m.none_op, scale=d_head**-0.5,
                batch=n_win, q_head=n_heads, kv_head=n_heads, dim=d_head, mq=4, mk=4,
                keep_dims=False, mask_size=0, loc=loc(f"{vm}.fa"), ip=ip,
            ).output
            ao = lin(fa, f"{vm}.self_attn.out_proj", D, D)
            ao_flat = top.ReshapeOp(T([patches, D]), ao, shape=[patches, D], loc=loc(f"{vm}.ao_flat"), ip=ip).output
            # HF line 380: hidden_states = residual[:, window_index, :] + hidden_states
            res_w = top.GatherOp(T([patches, D]), x, win_idx, axis=0, loc=loc(f"{vm}.gather_res"), ip=ip).output
            hs = top.AddOp(T([patches, D]), [res_w, ao_flat], loc=loc(f"{vm}.attn_add"), ip=ip).output
            # HF lines 389-391: patch = hs.reshape(-1, 4, D); flat = patch.flatten(1); patch_residual = patch.mean(1)
            patch = top.ReshapeOp(T([n_win, 4, D]), hs, shape=[n_win, 4, D], loc=loc(f"{vm}.patch"), ip=ip).output
            flat = top.ReshapeOp(T([n_win, win_d]), hs, shape=[n_win, win_d], loc=loc(f"{vm}.flat"), ip=ip).output
            patch_res = top.ReduceOp(T([n_win, D]), patch, axes=[1], keepdims=False, mode=StringAttr.get("ReduceMean"), loc=loc(f"{vm}.mean_res"), ip=ip).output
            pre = ln(flat, f"{vm}.pre_norm", win_d, eps=ln_eps)
            f1 = gelu_tanh(lin(pre, f"{vm}.linear_1", win_d, win_ff), f"{vm}.gelu")
            f2 = lin(f1, f"{vm}.linear_2", win_ff, D)
            return top.AddOp(T([n_win, D]), [f2, patch_res], loc=loc(f"{vm}.out_add"), ip=ip).output

        pix = m.create_input_op(loc("pixel_values"), 0)
        pos_ids = m.create_input_op(loc("pos_ids"), 1)
        reorder_idx = m.create_input_op(loc("merger.reorder_index"), 2)
        mask_pre_1d = m.create_input_op(loc("mask_pre"), 3)
        mask_pre_2d = top.TileOp(T([1, 1, patches, patches]), mask_pre_1d, tile=[1, 1, patches, 1], loc=loc("mask_pre_tile"), ip=ip).output

        if mode == "16x":
            win_idx = m.create_input_op(loc("vit_merger.window_index"), 4)
            mask_post_1d = m.create_input_op(loc("mask_post"), 5)
            mask_post_2d = top.TileOp(T([1, 1, post_patches, post_patches]), mask_post_1d, tile=[1, 1, post_patches, 1], loc=loc("mask_post_tile"), ip=ip).output

        # Patch embedding + position embedding
        pe = top.ConvOp(
            T([1, D, 1, patches]), pix,
            m.create_weight_op(f"{vp}.embeddings.patch_embedding.weight", [D, 3, ps, ps]),
            m.create_weight_op(f"{vp}.embeddings.patch_embedding.bias", [D]),
            kernel_shape=[ps, ps], strides=[ps, ps], pads=[0, 0, 0, 0],
            loc=loc(f"{vp}.patch_embed"), ip=ip,
        ).output
        pe = top.ReshapeOp(T([D, patches]), pe, shape=[D, patches], loc=loc(f"{vp}.pe_r"), ip=ip).output
        pe = top.PermuteOp(T([patches, D]), pe, order=[1, 0], loc=loc(f"{vp}.pe_p"), ip=ip).output
        pos_w = m.create_weight_op(f"{vp}.embeddings.position_embedding.weight", [num_pos, D])
        pos_e = top.GatherOp(T([patches, D]), pos_w, pos_ids, axis=0, loc=loc(f"{vp}.pos_gather"), ip=ip).output
        x = top.AddOp(T([patches, D]), [pe, pos_e], loc=loc(f"{vp}.emb_add"), ip=ip).output

        if mode == "4x":
            for i in range(depth):
                x = vision_block(i, x, patches, mask_pre_2d)
        else:
            for i in range(insert_layer_id + 1):
                x = vision_block(i, x, patches, mask_pre_2d)
            x = vit_window_merger(x, win_idx)
            for i in range(insert_layer_id + 1, depth):
                x = vision_block(i, x, post_patches, mask_post_2d)

        x = ln(x, f"{vp}.post_layernorm", D)
        # DownsampleMLP (model.merger.mlp.0): exact GELU (erf) per HF MiniCPMV4_7DownsampleMLP
        merged_d = D * 4
        gx = top.GatherOp(T([post_patches, D]), x, reorder_idx, axis=0, loc=loc("merger.gather"), ip=ip).output
        rx = top.ReshapeOp(T([out_tokens, merged_d]), gx, shape=[out_tokens, merged_d], loc=loc("merger.reshape"), ip=ip).output
        mn = ln(rx, f"{mp}.pre_norm", merged_d, eps=1e-6)
        m1 = top.GELUOp(T([out_tokens, merged_d]), lin(mn, f"{mp}.linear_1", merged_d, merged_d), loc=loc(f"{mp}.gelu"), ip=ip).output
        m2 = lin(m1, f"{mp}.linear_2", merged_d, D_text)
        m.create_return_op([m2])
        return m.print_module()


def _deploy_and_remap_bf16(sub: Path, mlir_text: str, net_name: str,
                           ref_final: Path, ref_npz_abs: str, out_bm: Path, target: str):
    sub.mkdir(parents=True, exist_ok=True)
    (sub / f"{net_name}.mlir").write_text(mlir_text)
    tmp_bm = sub / f"{net_name}_raw.bmodel"
    subprocess.run([
        "model_deploy.py", "--mlir", f"{net_name}.mlir", "--chip", target, "--num_core", "4",
        "--quantize", "BF16", "--quant_input", "--quant_output", "--model", str(tmp_bm.resolve()),
    ], cwd=sub, check=True)
    tmp_bm.unlink(missing_ok=True)
    pf_final = sub / f"{net_name}_{target}_bf16_final.mlir"
    rm_mlir = sub / f"{net_name}_remapped.mlir"
    remap_final_mlir_to_stage(pf_final, ref_final, ref_npz_abs, rm_mlir)
    tpuc_env = dict(os.environ)
    tpuc_env["PWD"] = str(sub.resolve())
    subprocess.run([
        "tpuc-opt", str(rm_mlir.resolve()),
        f"--codegen=model_file={out_bm.resolve()} embed_debug_info=False model_version=latest bmodel_only=False gdma_check=False rvti=False",
        "-o", "/dev/null",
    ], cwd=sub, env=tpuc_env, check=True)
    for npz in sub.glob("*.npz"):
        npz.unlink(missing_ok=True)
    return out_bm


def build_vit(ckpt: Path, out_dir: Path, buckets=DEFAULT_VIT_BUCKETS, chip="cv84x6", only_mlir=False):
    """Build weight-shared static 4-core BF16 `minicpmv47_vit.bmodel` containing both
    `minicpmv47_vit_16x` and `minicpmv47_vit_4x` across all `buckets` (0 duplicate weights)."""
    final_bm = Path(out_dir) / "minicpmv47_vit.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm
    target = resolve_chip(chip)
    cfg = json.loads((Path(ckpt) / "config.json").read_text())
    r = SafetensorsReader(ckpt)
    vdir = Path(out_dir) / "vit"
    vdir.mkdir(parents=True, exist_ok=True)
    np.savez(vdir / "w.npz", **_collect_vit_weights(r, cfg))

    ordered_buckets = sorted((int(b) for b in buckets), reverse=True)
    mlirs = []
    acc_bm = vdir / "_acc.bmodel"
    acc_bm.unlink(missing_ok=True)
    ref_final, ref_npz = None, None

    # Compile vit_16x at max bucket first as the superset coeff_mem reference
    for idx, N in enumerate(ordered_buckets):
        sub = vdir / f"vit16x_n{N}"
        sub.mkdir(exist_ok=True)
        mlir_txt = _emit_vit_mlir(cfg, N, "16x", "minicpmv47_vit_16x", "../w.npz")
        mp = sub / "minicpmv47_vit_16x.mlir"
        mp.write_text(mlir_txt)
        mlirs.append(mp)
        if not only_mlir:
            bm = sub / "minicpmv47_vit_16x.bmodel"
            if idx == 0:
                subprocess.run([
                    "model_deploy.py", "--mlir", "minicpmv47_vit_16x.mlir", "--chip", target, "--num_core", "4",
                    "--quantize", "BF16", "--quant_input", "--quant_output", "--model", str(bm.resolve()),
                ], cwd=sub, check=True)
                _fold_bmodel(acc_bm, bm, vdir)
                ref_final = sub / f"minicpmv47_vit_16x_{target}_bf16_final.mlir"
                ref_npz = str((sub / f"minicpmv47_vit_16x_tpu_addressed_{target}_bf16_weight.npz").resolve())
            else:
                try:
                    _deploy_and_remap_bf16(sub, mlir_txt, "minicpmv47_vit_16x", ref_final, ref_npz, bm, target)
                except ValueError:
                    # Fallback if a smaller bucket reorders any weight tensor differently
                    subprocess.run([
                        "model_deploy.py", "--mlir", "minicpmv47_vit_16x.mlir", "--chip", target, "--num_core", "4",
                        "--quantize", "BF16", "--quant_input", "--quant_output", "--model", str(bm.resolve()),
                    ], cwd=sub, check=True)
                _fold_bmodel(acc_bm, bm, vdir)

    for N in ordered_buckets:
        sub = vdir / f"vit4x_n{N}"
        sub.mkdir(exist_ok=True)
        mlir_txt = _emit_vit_mlir(cfg, N, "4x", "minicpmv47_vit_4x", "../w.npz")
        mp = sub / "minicpmv47_vit_4x.mlir"
        mp.write_text(mlir_txt)
        mlirs.append(mp)
        if not only_mlir:
            bm = sub / "minicpmv47_vit_4x.bmodel"
            try:
                _deploy_and_remap_bf16(sub, mlir_txt, "minicpmv47_vit_4x", ref_final, ref_npz, bm, target)
            except ValueError:
                subprocess.run([
                    "model_deploy.py", "--mlir", "minicpmv47_vit_4x.mlir", "--chip", target, "--num_core", "4",
                    "--quantize", "BF16", "--quant_input", "--quant_output", "--model", str(bm.resolve()),
                ], cwd=sub, check=True)
            _fold_bmodel(acc_bm, bm, vdir)

    if only_mlir:
        return mlirs
    acc_bm.replace(final_bm)
    for p in vdir.rglob("*.npz"):
        p.unlink(missing_ok=True)
    return final_bm


# ---------------------------------------------------------------------------
# Inventory, Combine & Manifest
# ---------------------------------------------------------------------------

def expected_part_names(cfg: dict) -> list[str]:
    num_stages = len(cfg["text_config"]["layer_types"]) // 4
    return [
        "minicpmv47_shift_head",
        *(f"minicpmv47_shift_stage_{s}" for s in range(num_stages - 1)),
        "minicpmv47_shift_tail",
        "minicpmv47_lm_head",
        "minicpmv47_pf_gdn",
        "minicpmv47_pf_res_add",
        "minicpmv47_pf_fa",
        "minicpmv47_pf_expert_mlp",
        "minicpmv47_pf_expert_mlp_2x",
        "minicpmv47_pf_expert_mlp_4x",
        "minicpmv47_pf_row_gather",
        "minicpmv47_vit",
    ]


def expected_network_names(cfg: dict) -> list[str]:
    """Exact ordered network list inside the combined MiniCPM-V-4.7 4-core BModel."""
    num_layers = len(cfg["text_config"]["layer_types"])
    num_stages = num_layers // 4
    names = ["minicpmv47_shift_head"]
    for lid in (0, 1, 2):
        names.extend([f"minicpmv47_pf_L{lid}_pre", f"minicpmv47_pf_L{lid}_mid"])
    names.append("minicpmv47_pf_L3_pre")
    for s in range(num_stages - 1):
        alid = 4 * s + 3
        next_alid = 4 * (s + 1) + 3
        names.append(f"minicpmv47_shift_stage_{s}")
        names.append(f"minicpmv47_pf_L{alid}_mid")
        for lid in (alid + 1, alid + 2, alid + 3):
            names.extend([f"minicpmv47_pf_L{lid}_pre", f"minicpmv47_pf_L{lid}_mid"])
        names.append(f"minicpmv47_pf_L{next_alid}_pre")
    names.append("minicpmv47_shift_tail")
    names.append(f"minicpmv47_pf_L{num_layers - 1}_mid")
    names.extend([
        "minicpmv47_lm_head",
        "minicpmv47_pf_gdn",
        "minicpmv47_pf_res_add",
        "minicpmv47_pf_fa",
        "minicpmv47_pf_expert_mlp",
        "minicpmv47_pf_expert_mlp_2x",
        "minicpmv47_pf_expert_mlp_4x",
        "minicpmv47_pf_row_gather",
        "minicpmv47_vit_16x",
        "minicpmv47_vit_4x",
    ])
    return names


def combine_all(
    out_dir: Path,
    ckpt: Path,
    *,
    capacity: int = DEFAULT_CAPACITY,
    windows=None,
    prefill_lens=DEFAULT_PREFILL_LENS,
    vit_buckets=DEFAULT_VIT_BUCKETS,
    lm_head_quantize: str = "bf16",
    embed_layout: str = "cpu_bf16",
    embed_file: str = "embed_bf16.bin",
    model_name: str = "minicpm-v-4.7-35b-a3b_w4bf16_seq131072_cv84x6_4core_fused.bmodel",
) -> Path:
    out_dir, ckpt = Path(out_dir), Path(ckpt)
    cfg = json.loads((ckpt / "config.json").read_text())
    tc = cfg["text_config"]
    windows = stage_windows(capacity) if windows is None else tuple(windows)
    fa_cfgs = fa_configs_for_capacity(capacity)
    padded_vocab, chunk = padded_vocab_and_chunk(tc["vocab_size"])

    parts, missing = [], []
    for pname in expected_part_names(cfg):
        p = out_dir / f"{pname}.bmodel"
        (missing.append(pname) if not p.is_file() else parts.append(p))
    if missing:
        raise FileNotFoundError(f"Missing bmodel parts: {missing}")

    emb_bin = out_dir / embed_file
    if not emb_bin.is_file():
        if embed_file == "embed_w8.bin":
            export_embed_w8_bin(ckpt, emb_bin)
        else:
            export_embed_bf16_bin(ckpt, emb_bin)

    final_model = out_dir / Path(model_name).name
    subprocess.run(["model_tool", "--combine", *[str(p) for p in parts], "-o", str(final_model)], check=True)
    info_txt = subprocess.check_output(["model_tool", "--info", str(final_model)], text=True)
    (out_dir / "model.info").write_text(info_txt)
    verify_zero_host_mem(info_txt)

    nets = expected_network_names(cfg)
    manifest = {
        "model": final_model.name,
        "arch": "minicpmv4_7",
        "indexer": "minicpmv47-fused4",
        "capacity": int(capacity),
        "vocab_size": int(tc["vocab_size"]),
        "padded_vocab_size": int(padded_vocab),
        "logits_slab": int(chunk),
        "stages": len(tc["layer_types"]) // 4,
        "windows": list(windows),
        "fa_splitk_min_window": SPLITK_FA_MIN_WINDOW,
        "fa_splitk_mode": "block_diag_matmul_f32sm",
        "network_count": len(nets),
        "shift_stage": True,
        "batched_prefill": True,
        "prefill_lens": list(prefill_lens),
        "gdn_lens": list(DEFAULT_GDN_LENS),
        "fa_configs": [list(c) for c in fa_cfgs],
        "moe_mode": "a16_expert_mlp",
        "moe_split": 1,
        "expert_mlp_lens": list(DEFAULT_EXPERT_MLP_LENS),
        "expert_mlp_2x_lens": list(DEFAULT_EXPERT_MLP_2X_LENS),
        "expert_mlp_4x_lens": list(DEFAULT_EXPERT_MLP_4X_LENS),
        "expert_mlp_packed_scales": True,
        "pf_row_gather_lens": list(DEFAULT_PF_ROW_GATHER_LENS),
        "conv_layout": "1x4x8192",
        "embed_layout": embed_layout,
        "embed_file": embed_file,
        "rope_layout": "cpu",
        "lm_head_argmax": True,
        "lm_head_quantize": lm_head_quantize.lower(),
        "vit_buckets": sorted(int(b) for b in vit_buckets),
        "vit_max_patches": max(int(b) for b in vit_buckets),
        "vit_modes": ["16x", "4x"],
    }
    (out_dir / "model-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    cfg_out = out_dir / "config"
    cfg_out.mkdir(exist_ok=True)
    for fn in CONFIG_FILES:
        if (ckpt / fn).is_file():
            shutil.copyfile(ckpt / fn, cfg_out / fn)
    return final_model


def build_all(
    ckpt: Path,
    out_dir: Path,
    *,
    chip: str = "cv84x6",
    capacity: int = DEFAULT_CAPACITY,
    windows=None,
    prefill_lens=DEFAULT_PREFILL_LENS,
    vit_buckets=DEFAULT_VIT_BUCKETS,
    lm_head_quantize: str = "BF16",
    only_mlir: bool = False,
    model_name: str = "minicpm-v-4.7-35b-a3b_w4bf16_seq131072_cv84x6_4core_fused.bmodel",
):
    ckpt, out_dir = Path(ckpt), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    windows = stage_windows(capacity) if windows is None else tuple(windows)
    fa_cfgs = fa_configs_for_capacity(capacity)
    cfg = json.loads((ckpt / "config.json").read_text())
    num_stages = len(cfg["text_config"]["layer_types"]) // 4

    build_shift_head(ckpt, out_dir, prefill_lens=prefill_lens, chip=chip, only_mlir=only_mlir)
    for s in range(num_stages - 1):
        build_shift_stage(s, ckpt, out_dir, windows=windows, prefill_lens=prefill_lens, chip=chip, only_mlir=only_mlir)
    build_shift_tail(ckpt, out_dir, windows=windows, prefill_lens=prefill_lens, chip=chip, only_mlir=only_mlir)
    build_lm_head(ckpt, out_dir, chip=chip, only_mlir=only_mlir, quantize=lm_head_quantize)
    build_pf_gdn(ckpt, out_dir, chip=chip, only_mlir=only_mlir)
    build_pf_res_add(ckpt, out_dir, lens=prefill_lens, chip=chip, only_mlir=only_mlir)
    build_pf_fa(ckpt, out_dir, configs=fa_cfgs, chip=chip, only_mlir=only_mlir)
    build_pf_expert_mlp(ckpt, out_dir, count=1, chip=chip, only_mlir=only_mlir)
    build_pf_expert_mlp(ckpt, out_dir, count=2, chip=chip, only_mlir=only_mlir)
    build_pf_expert_mlp(ckpt, out_dir, count=4, chip=chip, only_mlir=only_mlir)
    build_pf_row_gather(ckpt, out_dir, chip=chip, only_mlir=only_mlir)
    build_vit(ckpt, out_dir, buckets=vit_buckets, chip=chip, only_mlir=only_mlir)
    if not only_mlir:
        export_embed_bf16_bin(ckpt, out_dir / "embed_bf16.bin")
        return combine_all(
            out_dir, ckpt, capacity=capacity, windows=windows,
            prefill_lens=prefill_lens, vit_buckets=vit_buckets,
            lm_head_quantize=lm_head_quantize, model_name=model_name,
        )
    return out_dir


class MiniCPMV4_7Fused4CoreConverter:
    """Standard llm_convert.py entry point for MiniCPM-V-4.7-35B-A3B 4-core static fused compilation."""

    def __init__(self, args, config, loader=None):
        self.args, self.config, self.loader = args, config, loader

    def validate(self):
        args = self.args
        if args.chip not in ("cv84x6", "bm1684x2"):
            raise ValueError(f"MiniCPM-V-4.7 4-core fused compilation requires cv84x6/bm1684x2, got {args.chip}")
        if args.num_device != 1 or args.batch != 1 or args.dynamic:
            raise ValueError("MiniCPM-V-4.7 4-core fused compilation requires single device and static batch=1")
        capacity = args.seq_length or DEFAULT_CAPACITY
        if capacity < 64 or capacity > DEFAULT_CAPACITY:
            raise ValueError(f"seq_length ({capacity}) must be in [64, {DEFAULT_CAPACITY}]")

    def run(self):
        self.validate()
        args = self.args
        capacity = args.seq_length or DEFAULT_CAPACITY
        windows = stage_windows(capacity)
        model_name = f"minicpm-v-4.7-35b-a3b_w4bf16_seq{capacity}_{args.chip}_4core_fused.bmodel"
        return build_all(
            Path(args.model_path),
            Path(args.out_dir),
            chip=args.chip,
            capacity=capacity,
            windows=windows,
            only_mlir=bool(getattr(args, "only_mlir", False)),
            model_name=model_name,
        )


def extend_decode(ckpt, base, parts, layouts, dest, flatc, lm_head_quantize: str = "BF16"):
    """Build only the B=2/4 extension from retained B=1 compiler layouts."""
    import tempfile

    dest.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        work = Path(tmp).resolve()
        templates = {}
        for name, owner in batch_owners().items():
            batch = int(name[-1])
            if "_lm_" in name:
                build_lm_head(ckpt, work, chip="bm1684x2", batch=batch, quantize=lm_head_quantize)
                continue
            lid = int(name.split("_")[2][1:])
            sub = layouts / owner.removeprefix("minicpmv47_") / ("dec" if owner.endswith("head") else "w64")
            layout, = sub.glob("*_final.mlir")
            key = batch, lid % 4 == 3, "_pre_" in name
            if key not in templates:
                final = build_batch_layer(ckpt, work, lid, batch, key[-1])
                templates[key] = final
                link_batch_layer(final, layout, parts / f"{owner}.bmodel")
                for f in [*final.parent.glob("*.npz"), final.parent / "raw.bmodel"]:
                    f.unlink()
            else:
                link_batch_layer(templates[key], layout, parts / f"{owner}.bmodel", target_dir=work / name)
        build_pf_fa(ckpt, work, [(1, w) for w in DEFAULT_WINDOWS], chip="bm1684x2", decode=True)
        return combine_batch(base, work, dest, flatc)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model_path", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--chip", default="cv84x6")
    ap.add_argument("--capacity", type=int, default=DEFAULT_CAPACITY)
    ap.add_argument("--model_name", default=None)
    ap.add_argument("--extend_decode", type=Path, help="Existing 14-window combined BModel")
    ap.add_argument("--base_parts", type=Path, help="Directory of B=1 shift part BModels")
    ap.add_argument("--base_layouts", type=Path, help="Directory with shift_head/dec and shift_*/w64 layouts")
    ap.add_argument("--flatc", default="flatc")
    ap.add_argument("--only_mlir", action="store_true")
    ap.add_argument("--prefill_lens", default=",".join(str(x) for x in DEFAULT_PREFILL_LENS))
    ap.add_argument("--vit_buckets", default=",".join(str(x) for x in DEFAULT_VIT_BUCKETS))
    ap.add_argument("--lm_head_quantize", default="BF16", choices=["BF16", "W8BF16", "W4BF16"])
    ap.add_argument("--shift_stage_idx", type=int, default=None)
    for flag in (
        "shift_head", "shift_tail", "lm_head", "embed_bf16_bin", "embed_w8_bin",
        "pf_gdn", "pf_res_add", "pf_fa", "pf_expert_mlp", "pf_row_gather",
        "vit", "combine",
    ):
        ap.add_argument(f"--{flag}", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    windows = stage_windows(args.capacity)
    prefill_lens = tuple(int(x) for x in args.prefill_lens.split(",") if x.strip())
    vit_buckets = tuple(int(x) for x in args.vit_buckets.split(",") if x.strip())
    model_name = args.model_name or f"minicpm-v-4.7-35b-a3b_w4bf16_seq{args.capacity}_{args.chip}_4core_fused.bmodel"

    if args.extend_decode:
        if not args.base_parts or not args.base_layouts or args.only_mlir:
            ap.error("--extend_decode requires --base_parts and --base_layouts and full codegen")
        return extend_decode(args.model_path, args.extend_decode, args.base_parts,
                             args.base_layouts, args.out_dir, args.flatc,
                             lm_head_quantize=args.lm_head_quantize)
    if args.shift_head:
        build_shift_head(args.model_path, args.out_dir, prefill_lens=prefill_lens, chip=args.chip, only_mlir=args.only_mlir)
    elif args.shift_stage_idx is not None:
        build_shift_stage(args.shift_stage_idx, args.model_path, args.out_dir, windows=windows, prefill_lens=prefill_lens, chip=args.chip, only_mlir=args.only_mlir)
    elif args.shift_tail:
        build_shift_tail(args.model_path, args.out_dir, windows=windows, prefill_lens=prefill_lens, chip=args.chip, only_mlir=args.only_mlir)
    elif args.lm_head:
        build_lm_head(args.model_path, args.out_dir, chip=args.chip, only_mlir=args.only_mlir,
                      quantize=args.lm_head_quantize)
    elif args.embed_bf16_bin:
        export_embed_bf16_bin(args.model_path, args.out_dir / "embed_bf16.bin")
    elif args.embed_w8_bin:
        export_embed_w8_bin(args.model_path, args.out_dir / "embed_w8.bin")
    elif args.pf_gdn:
        build_pf_gdn(args.model_path, args.out_dir, chip=args.chip, only_mlir=args.only_mlir)
    elif args.pf_res_add:
        build_pf_res_add(args.model_path, args.out_dir, lens=prefill_lens, chip=args.chip, only_mlir=args.only_mlir)
    elif args.pf_fa:
        build_pf_fa(args.model_path, args.out_dir, configs=fa_configs_for_capacity(args.capacity), chip=args.chip, only_mlir=args.only_mlir)
    elif args.pf_expert_mlp:
        for cnt in (1, 2, 4):
            build_pf_expert_mlp(args.model_path, args.out_dir, count=cnt, chip=args.chip, only_mlir=args.only_mlir)
    elif args.pf_row_gather:
        build_pf_row_gather(args.model_path, args.out_dir, chip=args.chip, only_mlir=args.only_mlir)
    elif args.vit:
        build_vit(args.model_path, args.out_dir, buckets=vit_buckets, chip=args.chip, only_mlir=args.only_mlir)
    elif args.combine:
        combine_all(args.out_dir, args.model_path, capacity=args.capacity, windows=windows,
                    prefill_lens=prefill_lens, vit_buckets=vit_buckets,
                    lm_head_quantize=args.lm_head_quantize, model_name=model_name)
    else:
        build_all(args.model_path, args.out_dir, chip=args.chip, capacity=args.capacity,
                  windows=windows, prefill_lens=prefill_lens, vit_buckets=vit_buckets,
                  lm_head_quantize=args.lm_head_quantize,
                  only_mlir=args.only_mlir, model_name=model_name)


if __name__ == "__main__":
    main()
