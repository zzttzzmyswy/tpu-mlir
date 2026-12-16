"""Shared Top MLIR building blocks for static CV84X6 transformers.

The weight reader determines linear metadata. These emitters only consume
the declared layout. No MLIR or TPU libraries are loaded at module import.
"""
from __future__ import annotations

import re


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


def mlir_with_location():
    import tpu_mlir  # noqa: F401 - initializes libppl_host.so

    # isort: split
    from mlir.dialects import top
    from mlir.ir import Location, StringAttr
    from transform.MLIRImporter import MLIRImporter, Platform
    return Location, Location.name, StringAttr, top, MLIRImporter, Platform


def mlir_env():
    return mlir_with_location()[1:]


def slice_tensor(m, top, loc, shape, x, offset, ends, name, steps=None):
    st = steps or [1] * len(offset)
    return top.SliceOp(
        m.get_tensor_type(shape), x, m.none_op, m.none_op, m.none_op,
        offset=offset, steps=st, ends=ends, loc=loc(name), ip=m.insert_point,
    ).output


def text_config(cfg: dict) -> dict:
    return cfg.get("text_config", cfg)


def rotary_dim(tc: dict) -> int:
    hd = int(tc["head_dim"])
    rp = tc.get("rope_parameters") or {}
    factor = float(rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25)))
    return round(hd * factor)


def emit_linear(m, name: str, x_op, out_shape: list[int], meta: dict, bias_name: str | None = None):
    """Emit `top.A16MatMulOp` for pre-quantized W4 or `top.MatMulOp` for float linear."""
    loc, _, top, _, _ = mlir_env()
    T, ip = m.get_tensor_type, m.insert_point
    kind, k, n, g = meta[name]
    if bias_name is not None:
        bias_shape = [1] * (len(out_shape) - 1) + [out_shape[-1]]
        bias_op = m.create_weight_op(bias_name, bias_shape)
    else:
        bias_op = m.none_op
    if kind == "w4":
        qw_op = m.create_weight_op(f"{name}.qweight", [n, k // 2], "UINT8")
        sc_op = m.create_weight_op(f"{name}.scales", [n, k // g])
        qz_op = m.create_weight_op(f"{name}.qzeros", [n, k // g], "UINT8")
        return top.A16MatMulOp(
            T(out_shape), x_op, qw_op, sc_op, qz_op, bias_op,
            right_transpose=True, q_group_size=g, weight_bits=4,
            loc=loc(name), ip=ip,
        ).output
    w_op = m.create_weight_op(f"{name}.weight", [k, n])
    return top.MatMulOp(
        T(out_shape), x_op, w_op, bias_op, do_relu=False, loc=loc(name), ip=ip,
    ).output


def emit_rope_explicit_L(m, tag: str, x, cos, sin, L: int, heads: int, rot_dim: int):
    """Explicit contiguous_halves RoPE (avoids tpu.Rope LMEM overlap at L=2048)."""
    loc, _, top, _, _ = mlir_env()
    T, ip, half = m.get_tensor_type, m.insert_point, rot_dim // 2
    x1 = slice_tensor(m, top, loc, [1, L, heads, half], x, [0, 0, 0, 0], [1, L, heads, half], f"{tag}_x1")
    x2 = slice_tensor(m, top, loc, [1, L, heads, half], x, [0, 0, 0, half], [1, L, heads, rot_dim], f"{tag}_x2")
    nx2 = top.MulConstOp(T([1, L, heads, half]), x2, const_val=-1.0, loc=loc(f"{tag}_nx2"), ip=ip).output
    x_rot = top.ConcatOp(T([1, L, heads, rot_dim]), [nx2, x1], axis=3, loc=loc(f"{tag}_swap"), ip=ip).output
    p1 = top.MulOp(T([1, L, heads, rot_dim]), [x, cos], loc=loc(f"{tag}_xc"), ip=ip).output
    p2 = top.MulOp(T([1, L, heads, rot_dim]), [x_rot, sin], loc=loc(f"{tag}_xs"), ip=ip).output
    return top.AddOp(T([1, L, heads, rot_dim]), [p1, p2], loc=loc(f"{tag}_out"), ip=ip).output


def emit_attn_pre_L(m, lid: int, in0, cos, sin, meta: dict, cfg: dict, L: int):
    """Full-attention pre-FA subgraph: input_ln + fused qkv_proj + q/k norm + partial M-RoPE."""
    loc, StringAttr, top, _, _ = mlir_env()
    tc = text_config(cfg)
    hidden, eps = int(tc["hidden_size"]), float(tc["rms_norm_eps"])
    qh, kvh, hd = int(tc["num_attention_heads"]), int(tc["num_key_value_heads"]), int(tc["head_dim"])
    qdim, kvdim, rot_dim = qh * hd, kvh * hd, rotary_dim(tc)
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point

    ln = top.RMSNormOp(
        T([1, L, hidden]), in0, m.create_weight_op(f"{p}input_ln.weight", [hidden]),
        eps=eps, loc=loc(f"{p}input_ln"), ip=ip,
    ).output
    qkv = emit_linear(m, f"{p}qkv_proj", ln, [1, L, 2 * qdim + 2 * kvdim], meta)
    qg_flat = slice_tensor(m, top, loc, [1, L, 2 * qdim], qkv, [0, 0, 0], [1, L, 2 * qdim], f"{p}qg_s")
    qg = top.ReshapeOp(T([1, L, qh, 2 * hd]), qg_flat, shape=[1, L, qh, 2 * hd], loc=loc(f"{p}qg_r"), ip=ip).output
    q = slice_tensor(m, top, loc, [1, L, qh, hd], qg, [0, 0, 0, 0], [1, L, qh, hd], f"{p}q_s")
    gate_raw = top.ReshapeOp(
        T([1, L, qdim]),
        slice_tensor(m, top, loc, [1, L, qh, hd], qg, [0, 0, 0, hd], [1, L, qh, 2 * hd], f"{p}g_s"),
        shape=[1, L, qdim], loc=loc(f"{p}gf"), ip=ip,
    ).output
    k = top.ReshapeOp(
        T([1, L, kvh, hd]),
        slice_tensor(m, top, loc, [1, L, kvdim], qkv, [0, 0, 2 * qdim], [1, L, 2 * qdim + kvdim], f"{p}k_s"),
        shape=[1, L, kvh, hd], loc=loc(f"{p}k_r"), ip=ip,
    ).output
    v = top.ReshapeOp(
        T([1, L, kvh, hd]),
        slice_tensor(m, top, loc, [1, L, kvdim], qkv, [0, 0, 2 * qdim + kvdim], [1, L, 2 * qdim + 2 * kvdim], f"{p}v_s"),
        shape=[1, L, kvh, hd], loc=loc(f"{p}v_cache"), ip=ip,
    ).output

    q = top.RMSNormOp(T([1, L, qh, hd]), q, m.create_weight_op(f"{p}q_norm.weight", [hd]), eps=eps, loc=loc(f"{p}q_norm"), ip=ip).output
    k = top.RMSNormOp(T([1, L, kvh, hd]), k, m.create_weight_op(f"{p}k_norm.weight", [hd]), eps=eps, loc=loc(f"{p}k_norm"), ip=ip).output
    if L == 1:
        q_rot = top.RopeOp(
            T([1, 1, qh, rot_dim]),
            slice_tensor(m, top, loc, [1, 1, qh, rot_dim], q, [0, 0, 0, 0], [1, 1, qh, rot_dim], f"{p}qr"),
            sin, cos, rope_mode=StringAttr.get("contiguous_halves"), loc=loc(f"{p}q_rope"), ip=ip,
        ).output
        k_rot = top.RopeOp(
            T([1, 1, kvh, rot_dim]),
            slice_tensor(m, top, loc, [1, 1, kvh, rot_dim], k, [0, 0, 0, 0], [1, 1, kvh, rot_dim], f"{p}kr"),
            sin, cos, rope_mode=StringAttr.get("contiguous_halves"), loc=loc(f"{p}k_rope"), ip=ip,
        ).output
    else:
        q_rot = emit_rope_explicit_L(m, f"{p}q_rope", slice_tensor(m, top, loc, [1, L, qh, rot_dim], q, [0, 0, 0, 0], [1, L, qh, rot_dim], f"{p}qr"), cos, sin, L, qh, rot_dim)
        k_rot = emit_rope_explicit_L(m, f"{p}k_rope", slice_tensor(m, top, loc, [1, L, kvh, rot_dim], k, [0, 0, 0, 0], [1, L, kvh, rot_dim], f"{p}kr"), cos, sin, L, kvh, rot_dim)

    q_out = top.ConcatOp(
        T([1, L, qh, hd]),
        [q_rot, slice_tensor(m, top, loc, [1, L, qh, hd - rot_dim], q, [0, 0, 0, rot_dim], [1, L, qh, hd], f"{p}qp")],
        axis=3, loc=loc(f"{p}q_cat"), ip=ip,
    ).output
    k_out = top.ConcatOp(
        T([1, L, kvh, hd]),
        [k_rot, slice_tensor(m, top, loc, [1, L, kvh, hd - rot_dim], k, [0, 0, 0, rot_dim], [1, L, kvh, hd], f"{p}kp")],
        axis=3, loc=loc(f"{p}k_cache"), ip=ip,
    ).output
    return q_out, k_out, v, gate_raw
