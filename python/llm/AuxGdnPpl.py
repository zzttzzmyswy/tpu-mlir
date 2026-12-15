"""Shared 4-core PPL GDN + fused causal Conv1d + chunked MatMul support for
CV84X6 auxiliary linear-attention models (WeMM-Embedding-Omni-0.9B/3B, Valen-0.8B).

All three models share the exact GDN geometry: kh=16, vh=16, d=128, conv_k=4,
qkv=6144, z=2048, stateless zero initial state, L in {64, 128, 256, 512, 1024, 2048}.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np

if __package__:
    from . import Qwen3_5Fused4Core as dense
else:
    import Qwen3_5Fused4Core as dense


def _tpuc_root() -> Path:
    if "TPUC_ROOT" in os.environ:
        return Path(os.environ["TPUC_ROOT"])
    import tpu_mlir
    return Path(tpu_mlir.__file__).resolve().parent


def _jit_environment(directory: Path) -> dict[str, str]:
    home = directory.resolve() / "home"
    home.mkdir(parents=True, exist_ok=True)
    return dict(os.environ, HOME=str(home))


def _check_calls(folder: Path, kernel: str, calls: int) -> None:
    marker = folder / (kernel + ".used")
    if calls and (not marker.is_file() or marker.stat().st_size < calls):
        raise ValueError(f"Expected at least {calls} {kernel} calls in {folder}")


def _build_kernel(work: Path, src: Path, symbol: str) -> Path:
    """Compile a PPL kernel into a private shared library with call tracking."""
    root = _tpuc_root()
    project = Path(os.environ.get("PPL_PROJECT_ROOT", root / "cross_toolchains/ppl_compile"))
    runtime = project / "deps"
    repo = Path(__file__).resolve().parents[2]
    backend = repo / "lib/PplBackend"
    folder = work / src.stem
    folder.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PPL_RUNTIME_PATH=str(runtime), PPL_PROJECT_ROOT=str(project))
    subprocess.run(
        [project / "bin/ppl-compile", src, "--I", project / "inc", "--desc", "--O2", "--o", "."],
        cwd=folder, check=True, env=env,
    )
    mapping = runtime / "chip/chip_map_dev.json"
    if not mapping.is_file():
        mapping = runtime / "chip/chip_map.json"
    chips = json.loads(mapping.read_text())
    if "bm1684x2" not in chips:
        raise ValueError(f"CV84X6 missing in {mapping}")
    pairs = ",\n".join("{" + json.dumps(k) + "," + json.dumps(v) + "}" for k, v in chips.items())
    (folder / "include/chip_map.h").write_text(
        "#pragma once\n#include <unordered_map>\n#include <string>\n"
        "static std::unordered_map<std::string,std::string> CHIP_MAP = {\n" + pairs + "};\n"
    )
    sources = sorted((folder / "host").glob("*.cpp"))
    source, = sources
    text = source.read_text()
    calls = [m.end() for m in re.finditer(r'^  ret = ppl_jit_call\(.*"' + symbol + '".*$',
                                          text, flags=re.MULTILINE)]
    if len(calls) != 1:
        raise ValueError(f"Unsupported PPL host generator for {symbol}")
    end, = calls
    source.write_text(
        text[:end]
        + f'\n  if (!ret) {{\n    FILE *f = fopen("{src.stem}.used", "ab");\n'
          f"    if (!f) abort();\n    fputc('1', f);\n    fclose(f);\n  }}"
        + text[end:]
    )
    includes = [folder / "include", runtime / "common/dev/kernel", runtime / "common/host/include",
                root / "include", backend / "include"]
    lib = folder / "kernel.so"
    subprocess.run(
        ["g++", "-DSOPHON", "-std=c++17", "-O2", "-fPIC", "-shared",
         *["-I" + str(p) for p in includes], *sources, "-o", lib],
        check=True, env=env,
    )
    return lib


def build_aux_ppl_env(work: Path) -> dict[str, str]:
    """Compile private aux_gdn_recur (BF16 + FP16) PPL kernels and aux_conv_pf
    custom-op plugin into an isolated directory and return subprocess env."""
    root = _tpuc_root()
    project = Path(os.environ.get("PPL_PROJECT_ROOT", root / "cross_toolchains/ppl_compile"))
    runtime = project / "deps"
    headers = runtime / "chip/tpub_9_3/TPU1686/kernel/include"
    repo = Path(__file__).resolve().parents[2]
    backend = repo / "lib/PplBackend"
    ppl = Path(__file__).with_name("ppl")
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)

    lib_bf16 = _build_kernel(work / "gdn_bf16", ppl / "aux_gdn_recur.pl", "aux_gdn_recur_bf16")
    lib_f16 = _build_kernel(work / "gdn_f16", ppl / "aux_gdn_recur_f16.pl", "aux_gdn_recur_f16")

    inc_bf16 = lib_bf16.parent / "include"
    inc_f16 = lib_f16.parent / "include"
    plugin = work / "libbackend_custom.so"
    subprocess.run(
        [
            "g++", "-O2", "-std=c++17", "-D__bm1684x2__", "-DSOPHON", "-shared", "-fPIC",
            "-I", str(repo / "include"),
            "-I", str(headers),
            "-I", str(inc_bf16),
            "-I", str(inc_f16),
            "-I", str(runtime / "common/dev/kernel"),
            "-I", str(runtime / "common/host/include"),
            "-I", str(root / "include"),
            "-I", str(backend / "include"),
            str(ppl / "aux_gdn_recur.cpp"),
            str(ppl / "aux_conv_pf.cpp"),
            "-L", str(root / "lib"), "-lbackend_bm1684x2",
            "-o", str(plugin),
        ],
        check=True,
    )
    link = work / "libplugin_custom.so"
    if not link.exists():
        link.symlink_to(plugin.name)

    env = _jit_environment(work)
    env["TPUC_ROOT"] = str(root)
    env["LD_PRELOAD"] = f"{lib_bf16}:{lib_f16}:{root}/lib/libppl_host.so"
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        filter(None, (str(work), env.get("LD_LIBRARY_PATH")))
    )
    return env


def add_aux_mlp_weights(weights: dict, meta: dict, reader, lid: int) -> None:
    """Store split gate/up/down MLP weights so MatMulSliceMerge never diverges
    between unchunked (L<=512) and chunked (L>512) buckets, keeping 100% weight sharing."""
    p = f"L{lid:02d}."
    base = f"model.language_model.layers.{lid}."
    weights[p + "post_ln.weight"] = reader.f32(base + "post_attention_layernorm.weight") + 1.0
    for key in ("gate", "up", "down"):
        w = np.ascontiguousarray(reader.f32(base + f"mlp.{key}_proj.weight").T)
        dense.store_linear_spec(weights, p + f"mlp_{key}", ("f32", w), meta)


def add_aux_lin_weights(weights: dict, meta: dict, reader, lid: int, cfg: dict) -> None:
    """Store linear-attention weights with split MLP (gate/up/down) for 100% bucket sharing."""
    p = f"L{lid:02d}."
    base = f"model.language_model.layers.{lid}."
    la = base + "linear_attn."
    weights[p + "input_ln.weight"] = reader.f32(base + "input_layernorm.weight") + 1.0
    qkv = reader.f32(la + "in_proj_qkv.weight")
    z = reader.f32(la + "in_proj_z.weight")
    qkvz = np.ascontiguousarray(np.concatenate([qkv, z], axis=0).T)
    dense.store_linear_spec(weights, p + "in_proj_qkvz", ("f32", qkvz), meta)
    wa = np.ascontiguousarray(reader.f32(la + "in_proj_a.weight").T)
    wb = np.ascontiguousarray(reader.f32(la + "in_proj_b.weight").T)
    dense.store_linear_spec(weights, p + "in_proj_a", ("f32", wa), meta)
    dense.store_linear_spec(weights, p + "in_proj_b", ("f32", wb), meta)
    weights[p + "dt_bias.weight"] = reader.f32(la + "dt_bias").reshape(1, 1, -1)
    weights[p + "A_log.weight"] = (-np.exp(reader.f32(la + "A_log"))).reshape(1, 1, -1)
    conv_w = reader.f32(la + "conv1d.weight")[:, 0, :]  # [6144, 4]
    for k in range(4):
        weights[p + f"conv1d_k{k}.weight"] = np.ascontiguousarray(conv_w[:, k]).reshape(1, 1, -1)
    weights[p + "linear_norm.weight"] = reader.f32(la + "norm.weight")
    out_w = np.ascontiguousarray(reader.f32(la + "out_proj.weight").T)
    dense.store_linear_spec(weights, p + "out_proj", ("f32", out_w), meta)
    add_aux_mlp_weights(weights, meta, reader, lid)


def add_aux_attn_weights(weights: dict, meta: dict, reader, lid: int, cfg: dict) -> None:
    """Store full-attention weights with split Q/K/V and split MLP for 100% bucket sharing."""
    p = f"L{lid:02d}."
    base = f"model.language_model.layers.{lid}."
    sa = base + "self_attn."
    weights[p + "input_ln.weight"] = reader.f32(base + "input_layernorm.weight") + 1.0
    for key in ("q", "k", "v", "o"):
        w = np.ascontiguousarray(reader.f32(sa + f"{key}_proj.weight").T)
        dense.store_linear_spec(weights, p + f"{key}_proj", ("f32", w), meta)
    weights[p + "q_norm.weight"] = reader.f32(sa + "q_norm.weight") + 1.0
    weights[p + "k_norm.weight"] = reader.f32(sa + "k_norm.weight") + 1.0
    add_aux_mlp_weights(weights, meta, reader, lid)


def emit_linear_chunked(m, name: str, x_op, out_shape: list[int], meta: dict,
                        bias_name: str | None = None, chunk_l: int = 512,
                        right_transpose: bool = False):
    """Emit linear projection chunked along L<=chunk_l to avoid tpuc-opt's L>=1024
    MatMul GDMA-strided tiling slowdown (up to 15x slower at L=2048). Cloned
    weight SSAs are deduplicated before --address-assign for 0 extra coeff bytes."""
    L = out_shape[1]
    kind, k, n, _ = meta[name]
    if L <= chunk_l or kind == "w4":
        if not right_transpose:
            return dense.emit_linear(m, name, x_op, out_shape, meta, bias_name=bias_name)
        loc, _, top, _, _ = dense._mlir_env()
        T, ip = m.get_tensor_type, m.insert_point
        w_op = m.create_weight_op(f"{name}.weight", [n, k])
        b_op = (m.create_weight_op(bias_name, [1] * (len(out_shape) - 1) + [n])
                if bias_name is not None else m.none_op)
        return top.MatMulOp(T(out_shape), x_op, w_op, b_op, right_transpose=True,
                            do_relu=False, loc=loc(name), ip=ip).output
    loc, _, top, _, _ = dense._mlir_env()
    T, ip = m.get_tensor_type, m.insert_point
    w_op = m.create_weight_op(f"{name}.weight", [n, k] if right_transpose else [k, n])
    if bias_name is not None:
        bias_shape = [1] * (len(out_shape) - 1) + [n]
        b_op = m.create_weight_op(bias_name, bias_shape)
    else:
        b_op = m.none_op
    parts = []
    for idx, s in enumerate(range(0, L, chunk_l)):
        e = min(L, s + chunk_l)
        cl = e - s
        xs = dense._sl(m, top, loc, [1, cl, k], x_op, [0, s, 0], [1, e, k], f"{name}_s{idx}")
        sub_name = name if idx == 0 else f"{name}_c{idx}"
        parts.append(
            top.MatMulOp(T([1, cl, n]), xs, w_op, b_op, right_transpose=right_transpose,
                         do_relu=False, loc=loc(sub_name), ip=ip).output
        )
    return top.ConcatOp(T(out_shape), parts, axis=1, loc=loc(f"{name}_cat"), ip=ip).output


def dedup_chunked_weights_pre_addr(mlir_path: Path) -> int:
    """Merge cloned weight/bias ops emitted for chunked `_c{i}` MatMuls back into
    the primary weight SSA BEFORE --address-assign so coeff_mem stays 1x."""
    txt = mlir_path.read_text()
    locs = dict(re.findall(r'(#loc\d+)\s*=\s*loc\("([^"]+)"\)', txt))
    parts = re.split(r'(?=^\s*func\.func\s+@)', txt, flags=re.M)
    total = 0
    for idx, block in enumerate(parts):
        if '"top.Weight"()' not in block:
            continue
        weights: dict[str, tuple[str, str, str]] = {}
        for ln in block.splitlines():
            if '"top.Weight"()' not in ln:
                continue
            m = re.search(
                r'^\s*(%\d+)\s*=\s*"top\.Weight"\(\).*->\s*tensor<([^>]+)>\s*loc\((#loc\d+)\)',
                ln,
            )
            if m and m.group(3) in locs:
                weights[locs[m.group(3)]] = (m.group(1), m.group(2), ln)
        drop_lines = set()
        replacements = []
        for name, (ssa, shape, ln) in weights.items():
            m = re.match(r'^(.+)_c\d+(.+\.(?:weight|bias)(?:_(?:bf16|f16))?)$', name)
            if not m:
                continue
            base_name = m.group(2)
            if base_name not in weights:
                alt = m.group(1) + base_name
                base_name = alt if alt in weights else base_name
            if base_name not in weights:
                continue
            b_ssa, b_shape, _ = weights[base_name]
            if b_shape != shape:
                raise ValueError(f"Chunked weight shape mismatch: {name} ({shape}) vs {base_name} ({b_shape})")
            drop_lines.add(ln)
            replacements.append((ssa, b_ssa))
        if not replacements:
            continue
        new_lines = [ln for ln in block.splitlines() if ln not in drop_lines]
        out_block = "\n".join(new_lines)
        if block.endswith("\n"):
            out_block += "\n"
        for old_ssa, new_ssa in replacements:
            out_block = re.sub(rf'(?<![%\d]){re.escape(old_ssa)}(?!\d)', new_ssa, out_block)
        parts[idx] = out_block
        total += len(replacements)
    if total:
        mlir_path.write_text("".join(parts))
    return total


def emit_aux_mlp_ppl(m, p: str, x_op, meta: dict, cfg: dict, L: int, *, chunk_l: int = 512):
    """Emit post-LN + SwiGLU MLP with split gate/up/down and L<=chunk_l chunking."""
    loc, _, top, _, _ = dense._mlir_env()
    tc = dense._text_cfg(cfg)
    hidden, inter, eps = int(tc["hidden_size"]), int(tc["intermediate_size"]), float(tc["rms_norm_eps"])
    T, ip = m.get_tensor_type, m.insert_point
    ln = top.RMSNormOp(
        T([1, L, hidden]), x_op, m.create_weight_op(f"{p}post_ln.weight", [hidden]),
        eps=eps, loc=loc(f"{p}post_ln"), ip=ip,
    ).output
    gate = emit_linear_chunked(m, f"{p}mlp_gate", ln, [1, L, inter], meta, chunk_l=chunk_l)
    up = emit_linear_chunked(m, f"{p}mlp_up", ln, [1, L, inter], meta, chunk_l=chunk_l)
    silu = top.SiLUOp(T([1, L, inter]), gate, loc=loc(f"{p}mlp_silu"), ip=ip).output
    mul = top.MulOp(T([1, L, inter]), [silu, up], loc=loc(f"{p}mlp_mul"), ip=ip).output
    down = emit_linear_chunked(m, f"{p}mlp_down", mul, [1, L, hidden], meta, chunk_l=chunk_l)
    return top.AddOp(T([1, L, hidden]), [x_op, down], loc=loc(f"{p}mlp_add"), ip=ip).output


def emit_aux_lin_pre_ppl(m, lid: int, in0, in_conv, meta: dict, cfg: dict, L: int,
                         *, chunk_l: int = 512):
    """Emit linear-attention pre-projection + fused 4-core aux_conv_pf CustomOp."""
    from mlir.ir import ArrayAttr, Location

    loc, _, top, _, _ = dense._mlir_env()
    tc = dense._text_cfg(cfg)
    hidden, eps = int(tc["hidden_size"]), float(tc["rms_norm_eps"])
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point

    ln = top.RMSNormOp(
        T([1, L, hidden]), in0, m.create_weight_op(f"{p}input_ln.weight", [hidden]),
        eps=eps, loc=loc(f"{p}input_ln"), ip=ip,
    ).output
    qkvz = emit_linear_chunked(m, f"{p}in_proj_qkvz", ln, [1, L, 8192], meta, chunk_l=chunk_l)
    # Keep tiny a/b projections unchunked (N=16) so weight sets match across all L.
    a = dense.emit_linear(m, f"{p}in_proj_a", ln, [1, L, 16], meta, bias_name=f"{p}dt_bias.weight")
    b = dense.emit_linear(m, f"{p}in_proj_b", ln, [1, L, 16], meta)
    taps = [m.create_weight_op(f"{p}conv1d_k{k}.weight", [1, 1, 6144]) for k in range(4)]
    c_shapes = [[1, L, 16, 128], [1, L, 16, 128], [1, L, 16, 128], [1, L, 2048]]
    c_names = ("qr", "kr", "vr", "zsilu")
    q_o, k_o, v_o, z_o = top.CustomOp(
        [T(s) for s in c_shapes], [qkvz, in_conv, *taps], name="aux_conv_pf",
        params=ArrayAttr.get([]), loc=Location.fused([loc(p + n) for n in c_names]), ip=ip,
    ).outputs
    beta = top.SigmoidOp(T([1, L, 16]), b, loc=loc(f"{p}bsig"), ip=ip).output
    g = top.MulOp(
        T([1, L, 16]),
        [top.SoftplusOp(T([1, L, 16]), a, loc=loc(f"{p}asp"), ip=ip).output,
         m.create_weight_op(f"{p}A_log.weight", [1, 1, 16])],
        loc=loc(f"{p}gmul"), ip=ip,
    ).output
    return q_o, k_o, v_o, g, beta, z_o


def emit_aux_gdn_ppl(m, q, k, v, g, beta, rec, constants, L: int, prefix: str):
    """Emit stateless 4-core on-chip aux_gdn_recur CustomOp."""
    from mlir.ir import ArrayAttr

    loc, _, top, _, _ = dense._mlir_env()
    T, ip = m.get_tensor_type, m.insert_point
    tri_t, lower, schur, eye = constants
    return top.CustomOp(
        [T([1, L, 16, 128])],
        [q, k, v, g, beta, rec, tri_t, lower, schur, eye],
        name="aux_gdn_recur",
        params=ArrayAttr.get([]),
        loc=loc(f"{prefix}or_out"),
        ip=ip,
    ).outputs[0]


def emit_aux_lin_post_ppl(m, lid: int, x_op, core, z, meta: dict, cfg: dict, L: int,
                          eps: float, *, chunk_l: int = 512):
    """Emit linear-attention RMSNorm + gate + out_proj + MLP."""
    loc, _, top, _, _ = dense._mlir_env()
    tc = dense._text_cfg(cfg)
    hidden = int(tc["hidden_size"])
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point
    gain = m.create_weight_op(p + "linear_norm.weight", [128])
    core = top.RMSNormOp(T([1, L, 16, 128]), core, gain, eps=eps,
                         loc=loc(p + "gdn_norm"), ip=ip).output
    flat = [1, L, 2048]
    core = top.ReshapeOp(T(flat), core, shape=flat, loc=loc(p + "gdn_flat"), ip=ip).output
    gate = top.MulOp(T(flat), [core, z], loc=loc(p + "ggate"), ip=ip).output
    shape = [1, L, hidden]
    out = emit_linear_chunked(m, p + "out_proj", gate, shape, meta, chunk_l=chunk_l)
    res = top.AddOp(T(shape), [x_op, out], loc=loc(p + "attn_add"), ip=ip).output
    return emit_aux_mlp_ppl(m, p, res, meta, cfg, L, chunk_l=chunk_l)


def emit_aux_attn_layer_ppl(m, lid: int, x_op, cos, sin, mask, meta: dict, cfg: dict,
                            L: int, *, chunk_l: int = 512):
    """Emit full-attention layer (8 Q heads, 2->4 duplicated KV heads, head_dim=256,
    partial RoPE 64) + gated output + MLP with split weights and L<=chunk_l chunking."""
    loc, _, top, _, _ = dense._mlir_env()
    tc = dense._text_cfg(cfg)
    hidden, eps = int(tc["hidden_size"]), float(tc["rms_norm_eps"])
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point
    ln = top.RMSNormOp(
        T([1, L, hidden]), x_op, m.create_weight_op(f"{p}input_ln.weight", [hidden]),
        eps=eps, loc=loc(f"{p}input_ln"), ip=ip,
    ).output
    qg = emit_linear_chunked(m, f"{p}q_proj", ln, [1, L, 4096], meta, chunk_l=chunk_l)
    k = emit_linear_chunked(m, f"{p}k_proj", ln, [1, L, 512], meta, chunk_l=chunk_l)
    v = emit_linear_chunked(m, f"{p}v_proj", ln, [1, L, 512], meta, chunk_l=chunk_l)

    qg4 = top.ReshapeOp(T([1, L, 8, 512]), qg, shape=[1, L, 8, 512], loc=loc(f"{p}qg4"), ip=ip).output
    q = dense._sl(m, top, loc, [1, L, 8, 256], qg4, [0, 0, 0, 0], [1, L, 8, 256], f"{p}q_sl")
    gate = dense._sl(m, top, loc, [1, L, 8, 256], qg4, [0, 0, 0, 256], [1, L, 8, 512], f"{p}g_sl")
    gate = top.ReshapeOp(T([1, L, 2048]), gate, shape=[1, L, 2048], loc=loc(f"{p}gf"), ip=ip).output
    gate = top.SigmoidOp(T([1, L, 2048]), gate, loc=loc(f"{p}gsig"), ip=ip).output

    q = top.RMSNormOp(T([1, L, 8, 256]), q, m.create_weight_op(f"{p}q_norm.weight", [256]),
                      eps=eps, loc=loc(f"{p}q_norm"), ip=ip).output
    k = top.ReshapeOp(T([1, L, 2, 256]), k, shape=[1, L, 2, 256], loc=loc(f"{p}kr"), ip=ip).output
    k = top.RMSNormOp(T([1, L, 2, 256]), k, m.create_weight_op(f"{p}k_norm.weight", [256]),
                      eps=eps, loc=loc(f"{p}k_norm"), ip=ip).output
    v = top.ReshapeOp(T([1, L, 2, 256]), v, shape=[1, L, 2, 256], loc=loc(f"{p}vr"), ip=ip).output

    # Partial RoPE (64 of 256 dims)
    q_r = dense._sl(m, top, loc, [1, L, 8, 64], q, [0, 0, 0, 0], [1, L, 8, 64], f"{p}qr_p")
    q_p = dense._sl(m, top, loc, [1, L, 8, 192], q, [0, 0, 0, 64], [1, L, 8, 256], f"{p}qp_p")
    q_r = dense.emit_rope_explicit_L(m, f"{p}q_rope", q_r, cos, sin, L, 8, 64)
    q = top.ConcatOp(T([1, L, 8, 256]), [q_r, q_p], axis=3, loc=loc(f"{p}q_cat"), ip=ip).output

    k_r = dense._sl(m, top, loc, [1, L, 2, 64], k, [0, 0, 0, 0], [1, L, 2, 64], f"{p}kr_p")
    k_p = dense._sl(m, top, loc, [1, L, 2, 192], k, [0, 0, 0, 64], [1, L, 2, 256], f"{p}kp_p")
    k_r = dense.emit_rope_explicit_L(m, f"{p}k_rope", k_r, cos, sin, L, 2, 64)
    k = top.ConcatOp(T([1, L, 2, 256]), [k_r, k_p], axis=3, loc=loc(f"{p}k_cat"), ip=ip).output

    def duplicate(kv, tag):
        sh = [1, L * 2, 1, 256]
        flat = top.ReshapeOp(T(sh), kv, shape=sh, loc=loc(f"{lid}.{tag}_flat"), ip=ip).output
        tiled = top.ConcatOp(T([1, L * 2, 2, 256]), [flat, flat], axis=2,
                             loc=loc(f"{lid}.{tag}_pairs"), ip=ip).output
        return top.ReshapeOp(T([1, L, 4, 256]), tiled, shape=[1, L, 4, 256],
                             loc=loc(f"{lid}.{tag}_4"), ip=ip).output

    k, v = duplicate(k, "k"), duplicate(v, "v")
    fa = top.FAttentionOp(T([1, L, 2048]), q, k, v, mask, m.none_op,
                          scale=256**-0.5, batch=1, q_head=8, kv_head=4, dim=256,
                          mq=L, mk=L, keep_dims=False, mask_size=0,
                          loc=loc(f"L{lid}.fa"), ip=ip).output
    gated = top.MulOp(T([1, L, 2048]), [fa, gate], loc=loc(f"{p}fa_gate"), ip=ip).output
    out = emit_linear_chunked(m, f"{p}o_proj", gated, [1, L, hidden], meta, chunk_l=chunk_l)
    res = top.AddOp(T([1, L, hidden]), [x_op, out], loc=loc(f"{p}attn_add"), ip=ip).output
    return emit_aux_mlp_ppl(m, p, res, meta, cfg, L, chunk_l=chunk_l)


def wrap_all_custom_parallel(text: str, kernels: dict[str, tuple[int, int]]) -> str:
    """Wrap every matching tpu.Custom call in final.mlir inside a 4-core tpu.CoreParallel."""
    out_lines = []
    idx = 0
    for line in text.splitlines():
        if '"tpu.Custom"' not in line:
            out_lines.append(line)
            continue
        matched_kernel = None
        for k in kernels:
            if f'name = "{k}"' in line:
                matched_kernel = k
                break
        if matched_kernel is None:
            out_lines.append(line)
            continue
        inputs, outputs = kernels[matched_kernel]
        arity = f":{outputs}" if outputs > 1 else ""
        m = re.fullmatch(
            r'\s*(%\d+)' + arity + r' = "tpu\.Custom"\((.*?), (%\d+)\) (\{.*?\}) : '
            r"\((.*?), none\) -> (.*?) (loc\(.*\))",
            line,
        )
        if not m:
            raise ValueError(f"Unsupported tpu.Custom form for {matched_kernel}: {line}")
        result, operands, none, attrs, types, out, loc_s = m.groups()
        if (len(operands.split(",")) != inputs or types.count("tensor<") != inputs
                or out.count("tensor<") != outputs or out.startswith("(") != (outputs > 1)):
            raise ValueError(f"Unexpected {matched_kernel} signature: {line}")
        prefix = f"auxp{idx}_"
        idx += 1
        out_lines.append(f'      {result}{arity} = "tpu.CoreParallel"({operands}) ({{')
        for core in range(4):
            out_lines.append(
                f'        %{prefix}{core}{arity} = "tpu.Custom"({operands}, {none}) {attrs} '
                f": ({types}, none) -> {out} {loc_s}"
            )
        values = ", ".join(f"%{prefix}0#{i}" for i in range(outputs)) if outputs > 1 else f"%{prefix}0"
        sig = out if outputs > 1 else f"({out})"
        out_lines.append(f'        "tpu.Yield"({values}) : {sig} -> () {loc_s}')
        out_lines.append(f"      }}) {{offset = 0 : i64, size = 4 : i64}} : ({types}) -> {out} {loc_s}")
    return "\n".join(out_lines) + "\n"


def deploy_with_aux_ppl(folder: Path, quant: str, env: dict[str, str], *,
                        expected_gdn: int = 3, expected_conv: int = 3,
                        bf16_output: bool = False) -> Path:
    """Lower, optimize, deduplicate chunked MatMul weights, wrap aux_conv_pf/aux_gdn_recur
    in 4-core CoreParallel, and codegen."""
    q_low = quant.lower()
    tpu_mlir = folder / f"model_bm1684x2_{q_low}_tpu.mlir"
    pre_addr_mlir = folder / f"model_bm1684x2_{q_low}_pre_addr.mlir"
    final_mlir = folder / f"model_bm1684x2_{q_low}_final.mlir"
    tpu_weights = f"model_bm1684x2_{q_low}_tpu_weights.npz"
    out_bmodel = folder / "part.bmodel"
    log_path = folder / "deploy.log"

    q_group = "128" if quant.startswith("W") else "0"
    q_sym = "True" if quant.startswith("W") else "False"

    cmds = [
        [
            "tpuc-opt", "model.mlir",
            f'--processor-assign=chip=bm1684x2 mode={quant} num_device=1 num_core=4 addr_mode=io_tag high_precision=False',
            "--processor-top-optimize",
            f'--convert-top-to-tpu=weightFileName={tpu_weights} asymmetric=False doWinograd=False q_group_size={q_group} q_symmetric={q_sym} matmul_perchannel=False gelu_mode=normal',
            "--canonicalize", "--weight-fold",
            "-o", tpu_mlir.name,
        ],
        [
            "tpuc-opt", tpu_mlir.name,
            "--mlir-disable-threading",
            f'--strip-io-quant=quant_input=True quant_output=True quant_input_list= quant_output_list= quant_output_bf16={"True" if bf16_output else "False"} quant_input_int8=False quant_output_int8=False',
            "--processor-tpu-optimize", "--dev-parallel", "--weight-reorder",
            '--subnet-divide=dynamic=False', "--op-reorder", "--topo-sort",
            '--layer-group=opt=2 group_by_cores=auto compress_mode=none debugger=0 disable_group_overlap=false lgcache=true config_filename= enable_lghash=False lghash_dir=',
            "--affine-opt", "--core-parallel", "--after-layergroup-weight-reorder",
            "-o", pre_addr_mlir.name,
        ],
    ]
    with log_path.open("w") as log:
        for cmd in cmds:
            subprocess.run(cmd, cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True, env=env)

    dedup_chunked_weights_pre_addr(pre_addr_mlir)

    with log_path.open("a") as log:
        subprocess.run(
            ["tpuc-opt", pre_addr_mlir.name, "--address-assign", "-o", final_mlir.name],
            cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True, env=env,
        )

    raw_final = final_mlir.read_text()
    wrapped = wrap_all_custom_parallel(raw_final, {
        "aux_conv_pf": (6, 4),
        "aux_gdn_recur": (10, 1),
    })
    final_mlir.write_text(wrapped)

    for mk in ("aux_conv_pf.used", "aux_gdn_recur.used", "aux_gdn_recur_f16.used"):
        p = folder / mk
        if p.exists():
            p.unlink()

    with log_path.open("a") as log:
        subprocess.run(
            [
                "tpuc-opt", final_mlir.name,
                f'--codegen=model_file={out_bmodel.name} embed_debug_info=False model_version=latest bmodel_only=False gdma_check=False rvti=False',
                "-o", "/dev/null",
            ],
            cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True, env=env,
        )

    if expected_conv:
        _check_calls(folder, "aux_conv_pf", expected_conv * 4)
    if expected_gdn:
        marker = "aux_gdn_recur_f16" if quant == "F16" else "aux_gdn_recur"
        _check_calls(folder, marker, expected_gdn)

    for core in range(4):
        prof = folder / f"compiler_profile_{core}.txt"
        if not prof.is_file() or prof.stat().st_size < 100:
            raise ValueError(f"Missing or empty {prof}")

    for npz in folder.rglob("*.npz"):
        npz.unlink()
    return out_bmodel
