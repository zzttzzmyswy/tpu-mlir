"""Incremental CV84X6 Qwen3.5 Dense (4B / 9B) lossless upgrade from v0.6.74 99-net volume.

Run in tpu-mlir:1.30.2-38 with this checkout first on PYTHONPATH. The original
model and HF checkpoint are read-only. Use a new working directory on a
filesystem supporting sparse files (NVMe SSD / tmpfs).

    python3 -m llm.Qwen3_5Upgrade --checkpoint /hf --base /base \
        --output /build/upgraded --scratch /scratch
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

from llm import Qwen3_5Fused4Core as q5
from llm import Qwen3_6MoeFused4Core as q6
from llm import Qwen3_6MoeUpgrade as u6
from llm.Qwen3_5StaticVit import _strip_net_from_bmodel_inplace

HEAD = "qwen35_shift_head"
MIDDLE = "qwen35_shift_stage_0"
TAIL = "qwen35_shift_tail"
LM = "qwen35_lm_head"

UPGRADE_WINDOWS = (
    64, 256, 512, 1024, 2304, 4352, 8448, 12544, 16640, 24832, 33024,
    49408, 65792, 98560, 131072,
)
BATCHES = tuple(range(2, 9))
PACKED_FA_BATCHES = BATCHES
GDN_TILES = (64, 256, 512, 1024, 2048)
KV_PAGE_ROWS = 2048
KV_PAGE_BUCKETS = (1, 2, 4, 8, 16)


def _check_base(manifest: dict, cfg: dict):
    """Validate that the base volume is a supported Qwen3.5 Dense 128K fused4 volume."""
    name = manifest.get("model")
    if not isinstance(name, str) or Path(name).name != name or Path(name).suffix != ".bmodel":
        raise ValueError("Expected a BModel filename in the volume")
    tc = q5._text_cfg(cfg)
    hidden = int(tc["hidden_size"])
    inter = int(tc["intermediate_size"])
    if (hidden, inter) not in ((2560, 9216), (4096, 12288)):
        raise ValueError(f"Unsupported Qwen3.5 Dense dimensions: hidden={hidden}, inter={inter}")
    expected = {
        "schema": "qwen35-dense-fused4-v1",
        "indexer": "qwen35-dense-fused4",
        "capacity": 131072,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_layers": 32,
        "vocab_size": 248320,
        "windows": list(q5.DEFAULT_WINDOWS),
        "prefill_lens": list(q5.DEFAULT_PREFILL_LENS),
        "gdn_lens": list(q5.DEFAULT_GDN_LENS),
        "gdn_chunk_size": 32,
        "embed_file": "embed_bf16.bin",
        "embed_layout": "cpu_bf16",
        "lm_head_quantize": "bf16",
        "has_vit": True,
        "vit_static": True,
        "vit_buckets": [256, 576, 768, 1024, 1536, 2304],
        "lm_head_argmax": True,
        "batched_prefill": True,
        "shift_stage": True,
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"Unsupported base manifest {key}: {manifest.get(key)!r} != {value!r}")
    dims = dict(
        num_attention_heads=16, num_key_value_heads=4, head_dim=256,
        linear_num_key_heads=16, linear_num_value_heads=32,
        linear_key_head_dim=128, linear_value_head_dim=128,
        linear_conv_kernel_dim=4, vocab_size=248320,
    )
    for key, value in dims.items():
        if tc.get(key) != value:
            raise ValueError(f"Unexpected checkpoint {key}: {tc.get(key)!r} != {value!r}")
    if tc.get("layer_types") != (["linear_attention"] * 3 + ["full_attention"]) * 8:
        raise ValueError("Expected eight blocks of three linear and one full attention layer")


def _middle_copies(owners):
    reference = owners[MIDDLE]
    for i in range(7):
        net = owners[MIDDLE[:-1] + str(i)]
        if u6._layout(net) != u6._layout(reference) or u6._commands(net) != u6._commands(reference):
            raise ValueError(f"Unexpected shift_stage_{i} layout or command references")
        yield net


def _inventory(model: Path):
    _, _, nets = q6._cb_header(model)
    names = {net.Name().decode(): net for net in nets}
    if len(names) != len(nets):
        raise ValueError(f"Duplicate network in {model}")
    return names


def _check_all_static(names: dict, skip: set = ()):
    for key, net in names.items():
        if key not in skip:
            u6._static(net)


def _q35_kernel_env(work: Path, env=None):
    """Compile all Qwen3.5 private C++ custom-op kernels into a local plugin library."""
    root = Path(os.environ["TPUC_ROOT"])
    project = Path(os.environ.get("PPL_PROJECT_ROOT", root / "cross_toolchains/ppl_compile"))
    headers = project / "deps/chip/tpub_9_3/TPU1686/kernel/include"
    repo = Path(__file__).resolve().parents[2]
    ppl = Path(__file__).with_name("ppl")
    sources = [ppl / f"qwen35_{k}.cpp" for k in ("conv", "dconv", "dense", "kv", "lm")]
    work.mkdir(parents=True, exist_ok=True)
    lib = work / "libbackend_custom.so"
    subprocess.run(
        [
            "g++", "-O2", "-std=c++17", "-D__bm1684x2__", "-DSOPHON", "-shared", "-fPIC",
            "-I", str(repo / "include"), "-I", str(headers), "-I", str(ppl),
            *map(str, sources), "-L", str(root / "lib"), "-lbackend_bm1684x2", "-o", str(lib),
        ],
        check=True,
    )
    link = work / "libplugin_custom.so"
    if not link.exists():
        link.symlink_to(lib.name)
    out = (env if env is not None else os.environ).copy()
    out["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(work), out.get("LD_LIBRARY_PATH"))))
    return out


def _compile_ppl_env(work: Path, kind: str):
    """Compile one private Qwen3.5 PPL kernel library in an isolated directory."""
    root = Path(os.environ["TPUC_ROOT"])
    ppl = Path(__file__).with_name("ppl")
    if kind == "gdn":
        lib = u6._build_kernel(
            work / "ppl_gdn", ppl / "qwen35_gdn_recur.pl", "q35_gdn_recur",
            adapter=ppl / "qwen35_gdn_recur.cpp",
        )
        env = u6._jit_environment(lib.parent)
        env["LD_PRELOAD"] = f"{lib}:{root}/lib/libppl_host.so"
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            filter(None, (str(work / "ppl_gdn"), env.get("LD_LIBRARY_PATH")))
        )
        return env
    if kind == "prefill":
        lib = u6._build_kernel(
            work / "ppl_pf", ppl / "qwen35_prefill.pl", "qwen35_prefill",
            wrapper=ppl / "qwen35_prefill.cpp",
        )
    elif kind == "causal":
        lib = u6._build_kernel(
            work / "ppl_causal", ppl / "qwen35_causal.pl", "qwen35_causal",
            wrapper=ppl / "qwen35_causal.cpp",
        )
    elif kind == "decode":
        lib = u6._build_kernel(
            work / "ppl_dec", ppl / "qwen35_decode.pl", "fattention_decode_bf16",
        )
    else:
        raise ValueError(f"Unknown PPL kind: {kind}")
    env = u6._jit_environment(lib.parent)
    env["LD_PRELOAD"] = f"{lib}:{root}/lib/libppl_host.so"
    return env


def _custom_stage(sub: Path, name: str, text: str, kernel: str, inputs: int, outputs: int, env: dict,
                  *, marker: str | None = None):
    sub.mkdir(parents=True)
    (sub / "custom.mlir").write_text(text)
    subprocess.run(
        [
            "tpuc-opt", "custom.mlir", "--mlir-disable-threading", "--dev-parallel",
            "--subnet-divide=dynamic=False", "--op-reorder", "--topo-sort", "--affine-opt",
            "--core-parallel", "--address-assign", "-o", "final.mlir",
        ],
        cwd=sub, env=env, check=True, timeout=180,
    )
    (sub / "parallel.mlir").write_text(
        u6._custom_parallel((sub / "final.mlir").read_text(), kernel, inputs, outputs)
    )
    out = sub / (name + ".bmodel")
    flags = (
        f"--codegen=model_file={out.name} embed_debug_info=False model_version=latest "
        "bmodel_only=False gdma_check=False rvti=False"
    )
    subprocess.run(["tpuc-opt", "parallel.mlir", flags, "-o", "/dev/null"], cwd=sub, env=env, check=True, timeout=180)
    u6._check_calls(sub, marker or kernel, 4)
    return out


def _run_tpuc_w4bf16(sub: Path, name: str, *, lower_env=None, codegen_env=None,
                     out_bm=None, bmodel_only=True, lg_opt=2):
    qtab = sub / "_empty_q.txt"
    if not qtab.exists():
        qtab.write_text("")
    return q6._run_tpuc_w4bf16(
        sub, name, qtab, "bm1684x2", out_bm=out_bm,
        bmodel_only=bmodel_only, lower_env=lower_env, codegen_env=codegen_env, lg_opt=lg_opt,
    )


def _parallel_dconvs(text: str, expected: int) -> str:
    calls = [l for l in text.splitlines() if 'name = "q35_conv_decode"' in l]
    if len(calls) != expected:
        raise ValueError(f"Expected {expected} q35_conv_decode calls, got {len(calls)}")
    for i, line in enumerate(calls):
        text = text.replace(line, u6._custom_parallel(line, "q35_conv_decode", 6, 2, f"dconv{i}_"))
    return text


def _decode_conv(m, prefix: str, tag: str, history, row):
    loc, _, top, _, _ = q5._mlir_env()
    from mlir.ir import ArrayAttr, Location
    taps = [m.create_weight_op(f"{prefix}conv1d_k{i}.weight", [1, 1, 8192]) for i in range(4)]
    return top.CustomOp(
        [m.get_tensor_type([1, 4, 8192]), m.get_tensor_type([1, 8192])],
        [history, row, *taps], name="q35_conv_decode", params=ArrayAttr.get([]),
        loc=Location.fused([loc(tag + "cseq"), loc(tag + "csilu")]), ip=m.insert_point,
    ).outputs


def _emit_gdn_row_dconv(m, p: str, tag: str, qkv, a, b, in_conv, in_rec, kh=16, vh=32, hd=128):
    loc, _, top, _, _ = q5._mlir_env()
    T, ip = m.get_tensor_type, m.insert_point
    kdim, vdim, cdim = kh * hd, vh * hd, (2 * kh + vh) * hd
    cseq, cr = _decode_conv(m, p, tag, in_conv, qkv)
    q = q5._sl(m, top, loc, [1, kdim], cr, [0, 0], [1, kdim], f"{tag}qs")
    k_t = q5._sl(m, top, loc, [1, kdim], cr, [0, kdim], [1, 2 * kdim], f"{tag}ks")
    v = q5._sl(m, top, loc, [1, vdim], cr, [0, 2 * kdim], [1, cdim], f"{tag}vs")
    beta = top.SigmoidOp(T([1, 1, vh]), b, loc=loc(f"{tag}bsig"), ip=ip).output
    g = top.MulOp(
        T([1, 1, vh]),
        [top.SoftplusOp(T([1, 1, vh]), a, loc=loc(f"{tag}asp"), ip=ip).output,
         m.create_weight_op(f"{p}A_log.weight", [1, 1, vh])],
        loc=loc(f"{tag}gmul"), ip=ip,
    ).output
    core = q5._emit_recurrent_gdn(m, q, k_t, v, g, beta, in_rec, kh, vh, hd, 1.0 / math.sqrt(hd), f"{tag}gdn_rec")
    return core, cseq


def _emit_lin_decode_dconv(m, lid: int, in0, in_conv, in_rec, meta: dict, cfg: dict):
    loc, _, top, _, _ = q5._mlir_env()
    tc = q5._text_cfg(cfg)
    hidden, eps = int(tc["hidden_size"]), float(tc["rms_norm_eps"])
    kh, vh, hd = int(tc["linear_num_key_heads"]), int(tc["linear_num_value_heads"]), int(tc["linear_key_head_dim"])
    kdim, vdim = kh * hd, vh * hd
    cdim = 2 * kdim + vdim
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point

    batched = isinstance(in_conv, list)
    B = len(in_conv) if batched else 1
    ln = top.RMSNormOp(
        T([1, B, hidden]), in0, m.create_weight_op(f"{p}input_ln.weight", [hidden]),
        eps=eps, loc=loc(f"{p}input_ln"), ip=ip,
    ).output
    qkvz = q5.emit_linear(m, f"{p}in_proj_qkvz", ln, [1, B, cdim + vdim], meta)
    qkv = q5._sl(m, top, loc, [1, B, cdim], qkvz, [0, 0, 0], [1, B, cdim], f"{p}qkv_s")
    z = q5._sl(m, top, loc, [1, B, vdim], qkvz, [0, 0, cdim], [1, B, cdim + vdim], f"{p}z_s")
    ab = q5.emit_linear(m, f"{p}in_proj_ab", ln, [1, B, 2 * vh], meta, bias_name=f"{p}in_proj_ab.bias")
    a = q5._sl(m, top, loc, [1, B, vh], ab, [0, 0, 0], [1, B, vh], f"{p}a_s")
    b = q5._sl(m, top, loc, [1, B, vh], ab, [0, 0, vh], [1, B, 2 * vh], f"{p}b_s")

    cores, histories = [], []
    for row in range(B):
        tag = f"{p}row{row}." if batched else p

        def select(tensor, dim, nm):
            if not batched:
                return tensor
            return q5._sl(m, top, loc, [1, 1, dim], tensor, [0, row, 0], [1, row + 1, dim], tag + nm)

        core, history = _emit_gdn_row_dconv(
            m, p, tag, select(qkv, cdim, "qkv"), select(a, vh, "a"), select(b, vh, "b"),
            in_conv[row] if batched else in_conv, in_rec[row] if batched else in_rec,
            kh, vh, hd,
        )
        cores.append(core)
        histories.append(history)
    core = (
        top.ConcatOp(T([1, B, vh, hd]), cores, axis=1, loc=loc(p + "cores"), ip=ip).output
        if batched else cores[0]
    )
    z_act = top.SiLUOp(T([1, B, vdim]), z, loc=loc(f"{p}zsilu"), ip=ip).output
    out = q5.emit_lin_post_L(m, lid, in0, core, z_act, meta, cfg, B)
    return out, histories if batched else histories[0]


def _emit_lin_pre_conv_pf(m, lid: int, in0, in_conv, meta: dict, cfg: dict, L: int):
    loc, _, top, _, _ = q5._mlir_env()
    from mlir.ir import ArrayAttr, Location
    tc = q5._text_cfg(cfg)
    hidden, eps = int(tc["hidden_size"]), float(tc["rms_norm_eps"])
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point

    ln = top.RMSNormOp(
        T([1, L, hidden]), in0, m.create_weight_op(f"{p}input_ln.weight", [hidden]),
        eps=eps, loc=loc(f"{p}input_ln"), ip=ip,
    ).output
    qkvz = q5.emit_linear(m, f"{p}in_proj_qkvz", ln, [1, L, 12288], meta)
    ab = q5.emit_linear(m, f"{p}in_proj_ab", ln, [1, L, 64], meta, bias_name=f"{p}in_proj_ab.bias")
    a = q5._sl(m, top, loc, [1, L, 32], ab, [0, 0, 0], [1, L, 32], f"{p}a_s")
    b = q5._sl(m, top, loc, [1, L, 32], ab, [0, 0, 32], [1, L, 64], f"{p}b_s")
    taps = [m.create_weight_op(f"{p}conv1d_k{k}.weight", [1, 1, 8192]) for k in range(4)]
    c_shapes = [[1, L, 16, 128], [1, L, 16, 128], [1, L, 32, 128], [1, L, 4096], [1, 4, 8192]]
    c_names = ("qr", "kr", "vr", "zsilu_bf16", "conv_out")
    q_o, k_o, v_o, z_o, conv_o = top.CustomOp(
        [T(s) for s in c_shapes], [qkvz, in_conv, *taps], name="q35_conv_pf",
        params=ArrayAttr.get([]), loc=Location.fused([loc(p + n) for n in c_names]), ip=ip,
    ).outputs
    beta = top.MulConstOp(
        T([1, L, 32]), top.SigmoidOp(T([1, L, 32]), b, loc=loc(f"{p}bsig"), ip=ip).output,
        const_val=1.0, loc=loc(f"{p}beta_bf16"), ip=ip,
    ).output
    g = top.MulOp(
        T([1, L, 32]),
        [top.SoftplusOp(T([1, L, 32]), a, loc=loc(f"{p}asp"), ip=ip).output,
         m.create_weight_op(f"{p}A_log.weight", [1, 1, 32])],
        loc=loc(f"{p}gmul"), ip=ip,
    ).output
    return q_o, k_o, v_o, g, beta, z_o, conv_o


def _parse_a16(line: str):
    match = re.fullmatch(
        r'      (%\d+) = "tpu.A16MatMul"\((.+?)\) '
        r'\{dq_type = "NONE", multicore = true, q_group_size = 128 : i64, '
        r'sign = true, w_transpose = true, weight_bits = 4 : i64\} : '
        r'\((.+?), none, none\) -> (tensor<[^>]+>) (loc\(.+\))',
        line,
    )
    if not match:
        raise ValueError(f"Unsupported A16MatMul: {line}")
    name, args, sig, out, loc = match.groups()
    args = args.split(", ")
    types = re.findall(r"tensor<[^>]+>", sig)
    if len(args) != 5 or args[3] != args[4] or len(types) != 3:
        raise ValueError(f"Unexpected A16MatMul operands: {line}")
    return name, args, types, out, loc


def _a16_to_custom(line: str, kernel: str, prefix: str):
    name, args, types, out, loc = _parse_a16(line)
    call = (
        f'      {name} = "tpu.Custom"({args[0]}, {args[1]}, {args[2]}, {args[-1]}) '
        f'{{name = "{kernel}", params = []}} : ({", ".join(types)}, none) -> {out} {loc}'
    )
    return u6._custom_parallel(call, kernel, 3, 1, prefix)


def _swiglu_chain_ok(middle: str, source: str, result: str, length: int, inter: int) -> bool:
    """Verify the exact Slice(gate, up) + SiLU(gate) * up dataflow between mlp_gu and mlp_down."""
    values, region = {source: "gu"}, None
    for line in middle.splitlines():
        s = line.strip()
        if not s or s.startswith("})"):
            continue
        op = re.match(r'\s*(?:(%\d+)(?::4)? = )?"tpu\.(\w+)"\((.*?)\)', line)
        if not op:
            return False
        dest, name, args = op.groups()
        data = [values.get(v) for v in args.split(", ")]
        if name in ("Group", "CoreParallel") and region is None:
            region = dest
        elif name == "Yield" and region is not None:
            values[region] = data[0]
            region = None
        elif name in ("Load", "Store"):
            values[dest] = data[0]
        elif name == "CoreSplit" and "axis = 1 :" in line:
            for i in range(4):
                values[f"{dest}#{i}"] = data[0]
        elif name == "CoreJoin" and "axis = 1 :" in line and data == [data[0]] * 4:
            values[dest] = data[0]
        elif name == "Slice" and data[0] == "gu" and "steps = [1, 1, 1]" in line:
            if "offset = [0, 0, 0]" in line and f"ends = [1, {length}, {inter}]" in line:
                values[dest] = "gate"
            elif f"offset = [0, 0, {inter}]" in line and f"ends = [1, {length}, {2 * inter}]" in line:
                values[dest] = "up"
            else:
                return False
        elif name == "Active" and data == ["gate"] and "#tpu<active_mode SILU>" in line:
            values[dest] = "silu"
        elif name == "Mul" and data == ["silu", "up"] and "do_relu = false" in line:
            values[dest] = "hidden"
        else:
            return False
    return region is None and values.get(result) == "hidden"


def _rewrite_prefill_dense(text: str, kind: str, is_attn: bool, length: int, hidden: int, inter: int,
                           *, use_dense: bool, use_swiglu: bool) -> str:
    if length < 256 or not use_dense:
        return text
    ops = [line for line in text.splitlines() if '"tpu.A16MatMul"' in line]
    if kind == "pre":
        expected = 1 if is_attn else 2
        if len(ops) != expected:
            raise ValueError(f"Expected {expected} A16MatMul in pre, got {len(ops)}")
        # Replace in_proj_qkvz (N=12288) or qkv_proj (N=10240); keep tiny in_proj_ab (N=64) stock.
        return text.replace(ops[0], _a16_to_custom(ops[0], "q35_dense_pf", "dpf0_"))

    if len(ops) != 3:
        raise ValueError(f"Expected 3 A16MatMul in post, got {len(ops)}")
    out_line, gu_line, dn_line = ops
    if use_swiglu:
        gu_name, gu_args, gu_types, _, gu_loc = _parse_a16(gu_line)
        _, dn_args, dn_types, _, _ = _parse_a16(dn_line)
        start, end = text.index(gu_line), text.index(dn_line)
        middle = text[start + len(gu_line):end]
        if not _swiglu_chain_ok(middle, gu_name, dn_args[0], length, inter):
            raise ValueError("Unsupported Dense SwiGLU activation pattern")
        call = (
            f'      {dn_args[0]} = "tpu.Custom"({gu_args[0]}, {gu_args[1]}, {gu_args[2]}, {gu_args[-1]}) '
            f'{{name = "q35_swiglu_pf", params = []}} : ({", ".join(gu_types)}, none) -> {dn_types[0]} {gu_loc}'
        )
        sw = u6._custom_parallel(call, "q35_swiglu_pf", 3, 1, "swiglu_")
        text = text[:start] + sw + "\n" + text[end:]
        text = text.replace(out_line, _a16_to_custom(out_line, "q35_dense_pf", "dpf0_"))
        text = text.replace(dn_line, _a16_to_custom(dn_line, "q35_dense_pf", "dpf1_"))
        return text

    for i, op_line in enumerate(ops):
        text = text.replace(op_line, _a16_to_custom(op_line, "q35_dense_pf", f"dpf{i}_"))
    return text


def _codegen_from_owner(final: Path, model: Path, owner_name: str, count: int,
                        net_name: str, sub: Path, env: dict):
    tmpl = q6._cb_template(final, model, 0, count, network=owner_name)
    m_old = re.search(r"module @(\S+)", tmpl[0])
    old_name = m_old.group(1) if m_old else net_name
    text = tmpl[0].replace(f"@{old_name}", f"@{net_name}")
    path = q6._cb_codegen((text, *tmpl[1:]), model, 0, net_name, sub, network=owner_name, codegen_env=env)
    for op in ("q35_conv_decode", "q35_conv_pf", "q35_dense_pf", "q35_swiglu_pf"):
        cnt = text.count(f'name = "{op}"')
        if cnt:
            u6._check_calls(sub, op, cnt)
    if "ppl_dec/" in env.get("LD_PRELOAD", ""):
        fa_cnt = text.count('"tpu.FAttention"')
        if fa_cnt:
            u6._check_calls(sub, "qwen35_decode", fa_cnt)
    return path


def gdn_graphs(checkpoint: Path, work: Path, manifest: dict):
    """Retain L=4/16 generic solves and replace L=64..2048 with on-chip q35_gdn_recur."""
    env = _compile_ppl_env(work, "gdn")
    name = "qwen35_pf_gdn"
    small = q5.build_pf_gdn(checkpoint, work / "gdn_small", lens=(4, 16))
    stages = [small]
    profiles = {
        f"{name}/{L}": u6.compile_profile(work / "gdn_small/pf_gdn" / f"n{L}") for L in (4, 16)
    }
    names = ["q", "k", "v", "g", "beta", "r0", "tril_t", "tril_inc", "block_masks", "eye"]
    for L in GDN_TILES:
        shapes = (
            [(1, L, 16, 128)] * 2 + [(1, L, 32, 128)] + [(1, L, 32)] * 2
            + [(1, 32, 128, 128), (32, 32), (1, 1, 32, 32), (4, 1, 32, 32), (1, 1, 32, 32)]
        )
        types = ["tensor<" + "x".join(map(str, s)) + "xbf16>" for s in shapes]
        mlir = u6._custom_mlir(name, "q35_gdn_recur", list(zip(names, types)),
                               [("gdn.or_out", types[2]), ("gdn.Sout", types[5])])
        sub = work / "pf_gdn" / f"n{L}"
        stages.append(_custom_stage(sub, name, mlir, "q35_gdn_recur", 10, 2, env, marker="qwen35_gdn_recur"))
        profiles[f"{name}/{L}"] = u6.compile_profile(sub)
    model = u6._combine(stages, work / (name + ".bmodel"))
    net = _inventory(model)[name]
    u6._static(net)
    manifest["gdn_lens"] = [4, 16, *GDN_TILES]
    if net.ParameterLength() != len(manifest["gdn_lens"]):
        raise ValueError("Missing GDN stage")
    for i, L in enumerate(manifest["gdn_lens"]):
        st = net.Parameter(i)
        if u6._key(st) is not None or u6._io(st)[0] != (8, [1, L, 16, 128]):
            raise ValueError(f"Unexpected GDN stage at length {L}")
    return [model], profiles


def kv_graphs(work: Path, manifest: dict, env: dict):
    """Build in-place 4-core qwen35_kv_pack / qwen35_kv_unpack for 2048-row KV pages."""
    src = Path(__file__).with_name("ppl") / "qwen35_decode.pl"
    table = re.findall(r"if \(kvm == (\d+)\) prefix = (\d+);", src.read_text())
    expected = [
        (str(w), str((prev // KV_PAGE_ROWS) * KV_PAGE_ROWS))
        for prev, w in zip(UPGRADE_WINDOWS, UPGRADE_WINDOWS[1:])
        if prev >= 4352
    ]
    if table != expected:
        raise ValueError(f"Incompatible qwen35_decode.pl prefix table: {table} != {expected}")
    paths, profiles = [], {}
    for op, name in (("q35_kv_pack", "qwen35_kv_pack"), ("q35_kv_unpack", "qwen35_kv_unpack")):
        parts = []
        for pages in KV_PAGE_BUCKETS:
            ty = f"tensor<{pages}x{KV_PAGE_ROWS}x1024xbf16>"
            mlir = u6._custom_mlir(name, op, [(f"x{i}", ty) for i in range(4)],
                                   [(f"y{i}", ty) for i in range(4)])
            sub = work / name / str(pages)
            path = _custom_stage(sub, name, mlir, op, 4, 4, env)
            net = _inventory(path)[name]
            u6._static(net)
            if u6._io(net.Parameter(0)) != [(8, [pages, KV_PAGE_ROWS, 1024])] * 8:
                raise ValueError(f"Invalid KV IO for {name}/{pages}")
            profiles[f"{name}/{pages}"] = u6.compile_profile(sub)
            parts.append(path)
        paths.append(u6._combine(parts, work / (name + ".bmodel")))
    manifest["kv_page_rows"] = KV_PAGE_ROWS
    return paths, profiles


def mask_configs():
    """Dense explicit-mask Prefill FA (mq, mk) table covering all 15 windows + 2K/4K steps."""
    # Keep mask workspace <= 16.2 MiB (same bound as v0.6.74).
    original = [
        (m, k) for m, k in q5.default_fa_mask_configs(UPGRADE_WINDOWS)
        if m >= 64 or k <= m * 4160
    ]
    seen = set(original)
    extra = []
    for k in range(18432, 32768, 2048):
        if (256, k) not in seen:
            extra.append((256, k))
            seen.add((256, k))
    for k in range(34816, 65536, 2048):
        if (128, k) not in seen:
            extra.append((128, k))
            seen.add((128, k))
    for k in range(69632, 131072, 4096):
        if (64, k) not in seen:
            extra.append((64, k))
            seen.add((64, k))
    return original + extra


def prefill_graphs(checkpoint: Path, work: Path, manifest: dict, pf_env: dict):
    configs = mask_configs()
    sub_root = work / "pf_fa_build"
    sub_root.mkdir()
    old_env = os.environ.copy()
    os.environ.update(pf_env)
    try:
        path = q5.build_pf_fa(checkpoint, sub_root, configs=configs)
    finally:
        os.environ.clear()
        os.environ.update(old_env)
    net = _inventory(path)["qwen35_pf_fa"]
    u6._static(net)
    if net.ParameterLength() != len(configs):
        raise ValueError("Missing masked attention stage")
    manifest["fa_configs"] = [list(x) for x in configs]
    profiles = {}
    for i, (m, k) in enumerate(configs):
        st = net.Parameter(i)
        shapes = [[1, m, 16, 256], [1, k, 4, 256], [1, k, 4, 256], [1, 1, m, k], [1, m, 4096]]
        if u6._key(st) is not None or u6._io(st) != [(8, s) for s in shapes]:
            raise ValueError(f"Invalid masked attention layout at {m}/{k}")
        sub = sub_root / "pf_fa" / f"q{m}_k{k}"
        u6._check_calls(sub, "qwen35_prefill", 1)
        profiles[f"qwen35_pf_fa/{m}/{k}"] = u6.compile_profile(sub)
    return [path], profiles


def causal_graphs(checkpoint: Path, work: Path, causal_env: dict):
    configs = q5.DEFAULT_FA_CAUSAL_CONFIGS
    sub_root = work / "pf_fa_causal_build"
    sub_root.mkdir()
    old_env = os.environ.copy()
    os.environ.update(causal_env)
    try:
        path = q5.build_pf_fa_causal(checkpoint, sub_root, configs=configs)
    finally:
        os.environ.clear()
        os.environ.update(old_env)
    net = _inventory(path)["qwen35_pf_fa_causal"]
    u6._static(net)
    if net.ParameterLength() != len(configs):
        raise ValueError("Missing causal attention stage")
    profiles = {}
    for i, (m, k) in enumerate(configs):
        st = net.Parameter(i)
        shapes = [[1, m, 16, 256], [1, k, 4, 256], [1, k, 4, 256], [1, m, 4096]]
        if u6._key(st) is None or u6._io(st) != [(8, s) for s in shapes]:
            raise ValueError(f"Invalid causal attention layout at {m}/{k}")
        sub = sub_root / "pf_fa_causal" / f"q{m}_k{k}"
        u6._check_calls(sub, "qwen35_causal", 4)
        cores = u6.compile_profile(sub)
        if len({c["end"] for c in cores}) != 1:
            raise ValueError(f"Unbalanced causal attention at {m}/{k}")
        profiles[f"qwen35_pf_fa_causal/{m}/{k}"] = cores
    return [path], profiles


def _packed_fa_stage(sub: Path, batch: int, win: int, dec_env: dict) -> Path:
    """Build one static packed multi-slot Decode FA stage (B=2..8, 3+2*B <= 19 IO tags)."""
    import numpy as np
    loc, _, top, importer, platform = q5._mlir_env()
    name = f"qwen35_cb_fa_b{batch}"
    inputs = [[1, batch, 16, 256], [1, batch, 1, win]] + [[1, win, 4, 256], [1, win, 4, 256]] * batch
    output = [1, batch, 4096]
    np.savez(sub / "w.npz")
    with importer(inputs, [output], name, platform.LLM_QUANTIZED, ["F32"] * len(inputs), weight_file="w.npz") as m:
        T, ip = m.get_tensor_type, m.insert_point
        args = [m.create_input_op(loc(f"in{i}"), i) for i in range(len(inputs))]
        q_all = top.MulConstOp(T(inputs[0]), args[0], const_val=1.0, loc=loc("q_bf16"), ip=ip).output
        m_all = top.MulConstOp(T(inputs[1]), args[1], const_val=1.0, loc=loc("m_bf16"), ip=ip).output
        rows = []
        for i in range(batch):
            qi = q5._sl(m, top, loc, [1, 1, 16, 256], q_all, [0, i, 0, 0], [1, i + 1, 16, 256], f"row{i}_q")
            mi = q5._sl(m, top, loc, [1, 1, 1, win], m_all, [0, i, 0, 0], [1, i + 1, 1, win], f"row{i}_m")
            ki, vi = args[2 + 2 * i], args[3 + 2 * i]
            rows.append(top.FAttentionOp(
                T([1, 1, 4096]), qi, ki, vi, mi, m.none_op, scale=256 ** -0.5,
                batch=1, q_head=16, kv_head=4, dim=256, mq=1, mk=win,
                keep_dims=False, mask_size=0, loc=loc(f"row{i}_fa"), ip=ip,
            ).output)
        out_t = top.ConcatOp(T(output), rows, axis=1, loc=loc("all"), ip=ip).output
        m.create_return_op([out_t])
        (sub / (name + ".mlir")).write_text(m.print_module())
    target = sub / (name + ".bmodel")
    _run_tpuc_w4bf16(sub, name, out_bm=target, bmodel_only=False, codegen_env=dec_env)
    u6._check_calls(sub, "qwen35_decode", batch)
    net, = q6._cb_header(target)[2]
    u6._static(net)
    if u6._io(net.Parameter(0)) != [(8, s) for s in inputs + [output]]:
        raise ValueError(f"Unexpected BF16 IO in {name}, W={win}")
    return target


def attention_graphs(checkpoint: Path, work: Path, out: Path, dec_env: dict):
    """Build qwen35_cb_fa (B=1) and packed qwen35_cb_fa_b{2..8} over all 15 windows."""
    paths, profiles = [], {}
    # B=1 qwen35_cb_fa
    sub1 = work / "cb_fa_b1"
    sub1.mkdir()
    old_env = os.environ.copy()
    os.environ.update(dec_env)
    try:
        bm1 = q5.build_pf_fa(checkpoint, sub1, configs=[(1, w) for w in UPGRADE_WINDOWS], decode=True)
    finally:
        os.environ.clear()
        os.environ.update(old_env)
    for w in UPGRADE_WINDOWS:
        d = sub1 / "pf_fa" / f"q1_k{w}"
        u6._check_calls(d, "qwen35_decode", 1)
        profiles[f"qwen35_cb_fa/{w}"] = u6.compile_profile(d)
    dest1 = out / "qwen35_cb_fa.bmodel"
    shutil.move(bm1, dest1)
    shutil.rmtree(sub1)
    paths.append(dest1)

    for batch in PACKED_FA_BATCHES:
        name = f"qwen35_cb_fa_b{batch}"
        stages = []
        for win in UPGRADE_WINDOWS:
            sub = work / name / str(win)
            sub.mkdir(parents=True)
            stages.append(_packed_fa_stage(sub, batch, win, dec_env))
            profiles[f"{name}/{win}"] = u6.compile_profile(sub)
        paths.append(u6._combine(stages, out / (name + ".bmodel")))
        shutil.rmtree(work / name)
    return paths, profiles


def _parallel_lm(text: str, hidden: int) -> str:
    ops = re.findall(r'"tpu\.(\w+)"\(', text)
    expected = (
        ["RMSNorm", "Reshape"] + 4 * ["MatMul"] + 4 * ["Reshape"]
        + ["Group"] + 4 * ["Load"] + ["Concat", "Cast", "Store", "Yield", "Arg"]
    )
    labels = [f"lm_p{i}" for i in range(4)]
    previous = json.dumps(labels + ["lm_am", "lm_am"])
    current = json.dumps(labels + ["lm_am_value", "lm_am_index"])
    if ops != expected or previous not in text:
        raise ValueError(f"Expected BF16 lm_head pattern, got {ops}")
    layers = [l for l in text.splitlines() if '"tpu.MatMul"(' in l]
    arg, = [l for l in text.splitlines() if '"tpu.Arg"(' in l]
    if not all(k in arg for k in ('mode = "ArgMax"', 'axis = 2 : i64', 'select_last_index = false')):
        raise ValueError("Unexpected lm_head ArgMax")
    inputs, outputs = [], []
    for i, line in enumerate(layers):
        prefix = f'%{8+i} = "tpu.MatMul"(%7, %{2+i}, %0, %0, %0)'
        if not all(k in line for k in (prefix, "right_transpose = true", "left_transpose = false",
                                       "output_transpose = false", "do_relu = false")):
            raise ValueError("Unexpected lm_head MatMul order")
        hid_t, w_t, log_t = re.findall(r"tensor<[^>]+>", line)
        if not i:
            inputs.append(hid_t)
        if hid_t != inputs[0] or not w_t.startswith(f"tensor<62080x{hidden}xbf16,"):
            raise ValueError(f"Inconsistent lm_head weights: {w_t}")
        inputs.append(w_t)
        outputs.append(log_t)
    bm_m = re.match(rf"tensor<([1-8])x{hidden}xbf16,", inputs[0])
    if not bm_m:
        raise ValueError(f"Unexpected lm_head hidden shape: {inputs[0]}")
    rows = int(bm_m[1])
    src_t, idx_t, val_t = re.findall(r"tensor<[^>]+>", arg)
    if (not all(t.startswith(f"tensor<{rows}x62080xbf16,") for t in outputs)
            or not src_t.startswith(f"tensor<{rows}x4x62080xf32,")
            or not idx_t.startswith(f"tensor<{rows}x4xi32,")
            or not val_t.startswith(f"tensor<{rows}x4xf32,")):
        raise ValueError("Unexpected BF16 logits or FP32/INT32 ArgMax layout")
    outputs.extend([val_t, idx_t])
    before = "%8, %9, %10, %11, %values, %indices"
    after = ", ".join(f"%8#{i}" for i in range(6))
    ret = f"      return {before} : {', '.join(outputs)}"
    if ret not in text:
        raise ValueError("Unexpected lm_head return order")
    call = (
        '      %8:6 = "tpu.Custom"(%7, %2, %3, %4, %5, %0) {name = "q35_lm_chunk", params = []} '
        f": ({', '.join(inputs)}, none) -> ({', '.join(outputs)}) loc(fused{current})"
    )
    return (
        text[:text.index(layers[0])].replace(previous, current)
        + u6._custom_parallel(call, "q35_lm_chunk", 5, 6, "lm_") + "\n"
        + text[text.index(ret):].replace(before, after, 1)
    )


def lm_graphs(checkpoint: Path, model: Path, owners: dict, work: Path, out: Path, k_env: dict, hidden: int):
    """Build qwen35_lm_head (B=1) and qwen35_cb_lm_b{2..8}.

    Uses q35_lm_chunk for 4B (K=2560: 10.54 ms vs stock 10.81 ms), and keeps stock
    BF16 tpu.MatMul+Arg for 9B (K=4096: stock hits 118.1 GB/s / 17.22 ms vs
    q35_lm_chunk tile=224 at 106.6 GB/s / 19.08 ms — documented negative control).
    """
    import numpy as np
    raw, layout = q6._cb_owner(model, LM)
    if len(layout) != 5:
        raise ValueError(f"Unexpected lm_head layout length: {len(layout)}")
    paths, profiles = [], {}
    for batch in (1, *BATCHES):
        name = LM if batch == 1 else f"qwen35_cb_lm_b{batch}"
        if hidden == 4096 and name in owners:
            continue
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            folder = Path(tmp)
            stock = q5.build_lm_head(checkpoint, folder, batch=batch)
            if not np.array_equal(q6._cb_owner(stock)[0], raw):
                raise ValueError(f"BF16 lm_head coefficient mismatch in {name}")
            if hidden == 4096:
                if u6._io(_inventory(stock)[name].Parameter(0))[:1] != [(8, [1, batch, hidden])]:
                    raise ValueError(f"Unexpected stock lm_head IO in {name}")
                paths.append(u6.detach(stock, out / (name + ".bmodel"), owners[LM], name))
                continue
            ldir = folder / ("lm_head" if batch == 1 else name)
            final = ldir / f"{stock.stem}_bm1684x2_bf16_final.mlir"
            text = final.read_text()
            base, size, filename, _, _, weights = q5.parse_final_mlir_weights(text)
            if size != len(raw) or len(weights) != 5:
                raise ValueError(f"Unexpected lm_head weights in {name}")
            slots = {}
            for i, (key, (_, shape, address, _)) in enumerate(weights.items()):
                _, offset, _ = layout[i]
                expected_shape = f"{hidden}xbf16" if not i else f"62080x{hidden}xbf16"
                if shape != expected_shape or address != base + offset:
                    raise ValueError(f"Unexpected weight {key} ({shape}) in {name}")
                dims = [int(d) for d in shape.split("x")[:-1]]
                nbytes = 2
                for d in dims:
                    nbytes *= d
                slots[key] = (i, address, shape, nbytes)
            tmpl = (_parallel_lm(text, hidden), base, size, filename, slots, {}, layout)
            sub = folder / "kernel"
            res = q6._cb_codegen(tmpl, model, 0, name, sub, network=LM, codegen_env=k_env)
            u6._check_calls(sub, "q35_lm_chunk", 4)
            if u6._io(_inventory(res)[name].Parameter(0)) != u6._io(_inventory(stock)[name].Parameter(0)):
                raise ValueError(f"Changed lm_head IO contract in {name}")
            profiles[name] = u6.compile_profile(sub)
            paths.append(u6.detach(res, out / (name + ".bmodel"), owners[LM], name))
    return paths, profiles


def shift_graphs(checkpoint: Path, model: Path, owners: dict, work: Path, out: Path, dec_k_env: dict):
    """Rebuild shift_head, shift_stage_{0..6} (15 windows), shift_tail (15 windows) with dconv + decode FA."""
    import numpy as np
    cfg = json.loads((checkpoint / "config.json").read_text())
    tc = q5._text_cfg(cfg)
    hidden = int(tc["hidden_size"])
    r = q5.SafetensorsReader(checkpoint)
    loc, _, top, importer, platform = q5._mlir_env()
    mode = platform.LLM_QUANTIZED if q5._is_prequantized(r) else platform.LLM
    profiles, paths = {}, []

    for net_name in (HEAD, MIDDLE, TAIL):
        sdir = work / net_name.removeprefix("qwen35_")
        sdir.mkdir()
        wd, meta = {}, {}
        if net_name == HEAD:
            for lid in (0, 1, 2):
                q5.add_lin_layer_weights(wd, meta, r, lid, cfg)
            q5.add_attn_pre_weights(wd, meta, r, 3, cfg)
            variants = [None]
        elif net_name == MIDDLE:
            q5.add_attn_post_weights(wd, meta, r, 3, cfg)
            for lid in (4, 5, 6):
                q5.add_lin_layer_weights(wd, meta, r, lid, cfg)
            q5.add_attn_pre_weights(wd, meta, r, 7, cfg)
            variants = list(UPGRADE_WINDOWS)
        else:
            q5.add_attn_post_weights(wd, meta, r, 31, cfg)
            variants = list(UPGRADE_WINDOWS)
        np.savez(sdir / "w.npz", **wd)
        del wd

        sources = list(_middle_copies(owners)) if net_name == MIDDLE else [owners[net_name]]
        sparse = {n.Name().decode(): [] for n in sources}
        count = len(u6._layout(owners[net_name]))
        ref_io_by_win = {}
        if net_name != HEAD:
            for i in range(owners[net_name].ParameterLength()):
                st = owners[net_name].Parameter(i)
                w_orig = st.InputTensor(2).Shape(0).Dim(1)
                ref_io_by_win[w_orig] = u6._io(st)

        for win in variants:
            vtag = "dec" if win is None else f"w{win}"
            sub = sdir / vtag
            sub.mkdir()
            if net_name == HEAD:
                in_sh = [[1, 1, hidden], [3, 4, 8192], [1, 32, 128, 128], [1, 32, 128, 128],
                         [1, 32, 128, 128], [1, 1, 1, 64], [1, 1, 1, 64]]
                out_sh = [[1, 1, hidden], [3, 4, 8192], [1, 1, 8192], [1, 1, 4, 256], [1, 1, 4, 256]]
            elif net_name == MIDDLE:
                in_sh = [[1, 1, hidden], [1, 1, 8192], [1, win, 4, 256], [1, win, 4, 256], [1, 1, 1, win],
                         [3, 4, 8192], [1, 32, 128, 128], [1, 32, 128, 128], [1, 32, 128, 128],
                         [1, 1, 1, 64], [1, 1, 1, 64]]
                out_sh = [[1, 1, hidden], [3, 4, 8192], [1, 1, 8192], [1, 1, 4, 256], [1, 1, 4, 256]]
            else:
                in_sh = [[1, 1, hidden], [1, 1, 8192], [1, win, 4, 256], [1, win, 4, 256], [1, 1, 1, win]]
                out_sh = [[1, 1, hidden]]

            with importer(in_sh, out_sh, net_name, mode, ["F32"] * len(in_sh), weight_file="../w.npz") as m:
                T, ip = m.get_tensor_type, m.insert_point
                if net_name == HEAD:
                    x = top.MulConstOp(T([1, 1, hidden]), m.create_input_op(loc("input_states"), 0),
                                       const_val=1.0, loc=loc("in0_bf16"), ip=ip).output
                    c_all = m.create_input_op(loc("c012"), 1)
                    r0, r1, r2 = m.create_input_op(loc("r0"), 2), m.create_input_op(loc("r1"), 3), m.create_input_op(loc("r2"), 4)
                    cos, sin = m.create_input_op(loc("cos"), 5), m.create_input_op(loc("sin"), 6)
                    cs = [q5._sl(m, top, loc, [1, 4, 8192], c_all, [j, 0, 0], [j + 1, 4, 8192], f"c{j}_sl") for j in range(3)]
                    c_outs = []
                    for lid, ci, ri in zip((0, 1, 2), cs, (r0, r1, r2)):
                        x, co = _emit_lin_decode_dconv(m, lid, x, ci, ri, meta, cfg)
                        c_outs.append(co)
                    c_out = top.ConcatOp(T([3, 4, 8192]), c_outs, axis=0, loc=loc("c012_out"), ip=ip).output
                    q3, k3, v3, g3 = q5.emit_attn_pre_L(m, 3, x, cos, sin, meta, cfg, 1)
                    q3f = top.ReshapeOp(T([1, 1, 4096]), q3, shape=[1, 1, 4096], loc=loc("q3f"), ip=ip).output
                    qg3 = top.ConcatOp(T([1, 1, 8192]), [q3f, g3], axis=2, loc=loc("qg3"), ip=ip).output
                    m.create_return_op([x, c_out, qg3, k3, v3])
                elif net_name == MIDDLE:
                    res_in = top.MulConstOp(T([1, 1, hidden]), m.create_input_op(loc("res_in"), 0),
                                            const_val=1.0, loc=loc("in0_bf16"), ip=ip).output
                    qg_in = m.create_input_op(loc("qg_in"), 1)
                    hk, hv, mask = m.create_input_op(loc("hk"), 2), m.create_input_op(loc("hv"), 3), m.create_input_op(loc("mask"), 4)
                    c_all = m.create_input_op(loc("c012"), 5)
                    r0, r1, r2 = m.create_input_op(loc("r0"), 6), m.create_input_op(loc("r1"), 7), m.create_input_op(loc("r2"), 8)
                    cos, sin = m.create_input_op(loc("cos"), 9), m.create_input_op(loc("sin"), 10)
                    q_in = top.ReshapeOp(
                        T([1, 1, 16, 256]),
                        q5._sl(m, top, loc, [1, 1, 4096], qg_in, [0, 0, 0], [1, 1, 4096], "q_in_sl"),
                        shape=[1, 1, 16, 256], loc=loc("q_in_r"), ip=ip,
                    ).output
                    gate_in = q5._sl(m, top, loc, [1, 1, 4096], qg_in, [0, 0, 4096], [1, 1, 8192], "g_in_sl")
                    fa = top.FAttentionOp(
                        T([1, 1, 4096]), q_in, hk, hv, mask, m.none_op, scale=256 ** -0.5,
                        batch=1, q_head=16, kv_head=4, dim=256, mq=1, mk=win,
                        keep_dims=False, mask_size=0, loc=loc("L03.fa"), ip=ip,
                    ).output
                    x = q5.emit_attn_post_L(m, 3, res_in, fa, gate_in, meta, cfg, 1)
                    cs = [q5._sl(m, top, loc, [1, 4, 8192], c_all, [j, 0, 0], [j + 1, 4, 8192], f"c{j}_sl") for j in range(3)]
                    c_outs = []
                    for lid, ci, ri in zip((4, 5, 6), cs, (r0, r1, r2)):
                        x, co = _emit_lin_decode_dconv(m, lid, x, ci, ri, meta, cfg)
                        c_outs.append(co)
                    c_out = top.ConcatOp(T([3, 4, 8192]), c_outs, axis=0, loc=loc("c012_out"), ip=ip).output
                    q7, k7, v7, g7 = q5.emit_attn_pre_L(m, 7, x, cos, sin, meta, cfg, 1)
                    q7f = top.ReshapeOp(T([1, 1, 4096]), q7, shape=[1, 1, 4096], loc=loc("q7f"), ip=ip).output
                    qg7 = top.ConcatOp(T([1, 1, 8192]), [q7f, g7], axis=2, loc=loc("qg7"), ip=ip).output
                    m.create_return_op([x, c_out, qg7, k7, v7])
                else:
                    res_in = top.MulConstOp(T([1, 1, hidden]), m.create_input_op(loc("res_in"), 0),
                                            const_val=1.0, loc=loc("in0_bf16"), ip=ip).output
                    qg_in = m.create_input_op(loc("qg_in"), 1)
                    hk, hv, mask = m.create_input_op(loc("hk"), 2), m.create_input_op(loc("hv"), 3), m.create_input_op(loc("mask"), 4)
                    q_in = top.ReshapeOp(
                        T([1, 1, 16, 256]),
                        q5._sl(m, top, loc, [1, 1, 4096], qg_in, [0, 0, 0], [1, 1, 4096], "q_in_sl"),
                        shape=[1, 1, 16, 256], loc=loc("q_in_r"), ip=ip,
                    ).output
                    gate_in = q5._sl(m, top, loc, [1, 1, 4096], qg_in, [0, 0, 4096], [1, 1, 8192], "g_in_sl")
                    fa = top.FAttentionOp(
                        T([1, 1, 4096]), q_in, hk, hv, mask, m.none_op, scale=256 ** -0.5,
                        batch=1, q_head=16, kv_head=4, dim=256, mq=1, mk=win,
                        keep_dims=False, mask_size=0, loc=loc("L31.fa"), ip=ip,
                    ).output
                    x = q5.emit_attn_post_L(m, 31, res_in, fa, gate_in, meta, cfg, 1)
                    m.create_return_op([x])
                (sub / (net_name + ".mlir")).write_text(m.print_module())

            final = _run_tpuc_w4bf16(sub, net_name, lower_env=dec_k_env if net_name != TAIL else None)
            if net_name != TAIL:
                final.write_text(_parallel_dconvs(final.read_text(), 3))
            path = _codegen_from_owner(final, model, net_name, count, net_name, sub / "out", dec_k_env)
            net, = q6._cb_header(path)[2]
            if win is None:
                if u6._io(net.Parameter(0)) != u6._io(owners[net_name].Parameter(0)):
                    raise ValueError(f"Changed shift IO {net_name}/dec")
            elif win in ref_io_by_win and u6._io(net.Parameter(0)) != ref_io_by_win[win]:
                raise ValueError(f"Changed shift IO {net_name}/w{win}")
            profiles[f"{net_name}/{vtag}"] = u6.compile_profile(sub / "out")
            for key in sparse:
                sparse[key].append(u6.detach(path, sub / (key + ".sparse"), owners[key], key))
            path.unlink()
            for npz in sub.glob("*.npz"):
                npz.unlink()
        for key, stages in sparse.items():
            paths.append(u6._combine(stages, out / (key + ".bmodel")))
        shutil.rmtree(sdir)
    return paths, profiles


def layer_graphs(checkpoint: Path, model: Path, owners: dict, work: Path, out: Path, k_env: dict,
                 *, use_conv_pf: bool = True, use_dense: bool = True, use_swiglu: bool = True):
    """Upgrade all 64 qwen35_pf_L{0..31}_{pre,post} graphs with q35_conv_pf/dense_pf/swiglu_pf."""
    import numpy as np
    cfg = json.loads((checkpoint / "config.json").read_text())
    tc = q5._text_cfg(cfg)
    hidden, inter = int(tc["hidden_size"]), int(tc["intermediate_size"])
    r = q5.SafetensorsReader(checkpoint)
    loc, _, top, importer, platform = q5._mlir_env()
    mode = platform.LLM_QUANTIZED if q5._is_prequantized(r) else platform.LLM

    # Owner plan: (owner_name, [(lid, kind, is_attn), ...])
    plans = [
        (HEAD, [(i, k, False) for i in (0, 1, 2) for k in ("pre", "post")] + [(3, "pre", True)]),
        (MIDDLE, [(3, "post", True)] + [(i, k, False) for i in (4, 5, 6) for k in ("pre", "post")] + [(7, "pre", True)]),
        (TAIL, [(31, "post", True)]),
    ]
    paths, profiles = [], {}
    for owner_name, steps in plans:
        copies = list(_middle_copies(owners)) if owner_name == MIDDLE else [owners[owner_name]]
        owner_count = len(u6._layout(owners[owner_name]))
        for lid, kind, is_attn in steps:
            sdir = work / f"pf_L{lid}_{kind}"
            sdir.mkdir()
            wd, meta = {}, {}
            if is_attn:
                (q5.add_attn_pre_weights if kind == "pre" else q5.add_attn_post_weights)(wd, meta, r, lid, cfg)
            else:
                q5.add_lin_layer_weights(wd, meta, r, lid, cfg)
            np.savez(sdir / "w.npz", **wd)
            del wd

            groups = {f"qwen35_pf_L{lid + 4 * j}_{kind}": [] for j in range(len(copies))}
            net_name = max(groups, key=len)
            for i, L in enumerate(q5.DEFAULT_PREFILL_LENS):
                sub = sdir / f"n{L}"
                sub.mkdir()
                if not is_attn and kind == "pre":
                    in_sh = [[1, L, hidden], [1, 4, 8192]]
                    out_sh = [[1, L, 16, 128], [1, L, 16, 128], [1, L, 32, 128],
                              [1, L, 32], [1, L, 32], [1, L, 4096], [1, 4, 8192]]
                elif not is_attn and kind == "post":
                    in_sh = [[1, L, hidden], [1, L, 32, 128], [1, L, 4096]]
                    out_sh = [[1, L, hidden]]
                elif is_attn and kind == "pre":
                    in_sh = [[1, L, hidden], [1, L, 1, 64], [1, L, 1, 64]]
                    out_sh = [[1, L, 16, 256], [1, L, 4, 256], [1, L, 4, 256], [1, L, 4096]]
                else:
                    in_sh = [[1, L, hidden], [1, L, 4096], [1, L, 4096]]
                    out_sh = [[1, L, hidden]]

                with importer(in_sh, out_sh, net_name, mode, ["F32"] * len(in_sh), weight_file="../w.npz") as m:
                    T, ip = m.get_tensor_type, m.insert_point
                    x0 = top.MulConstOp(
                        T([1, L, hidden]), m.create_input_op(loc("x0"), 0),
                        const_val=1.0, loc=loc("in0_bf16"), ip=ip,
                    ).output
                    if not is_attn and kind == "pre":
                        c_in = m.create_input_op(loc("c"), 1)
                        emit_fn = _emit_lin_pre_conv_pf if use_conv_pf else q5.emit_lin_pre_L
                        m.create_return_op(list(emit_fn(m, lid, x0, c_in, meta, cfg, L)))
                    elif not is_attn and kind == "post":
                        out_t = q5.emit_lin_post_L(m, lid, x0, m.create_input_op(loc("core"), 1),
                                                   m.create_input_op(loc("z_silu"), 2), meta, cfg, L)
                        m.create_return_op([out_t])
                    elif is_attn and kind == "pre":
                        outs = q5.emit_attn_pre_L(m, lid, x0, m.create_input_op(loc("cos"), 1),
                                                  m.create_input_op(loc("sin"), 2), meta, cfg, L)
                        m.create_return_op(list(outs))
                    else:
                        fa_in = m.create_input_op(loc("fa"), 1)
                        g_in = top.MulConstOp(
                            T([1, L, 4096]), m.create_input_op(loc("gate"), 2),
                            const_val=1.0, loc=loc("g_bf16"), ip=ip,
                        ).output
                        m.create_return_op([q5.emit_attn_post_L(m, lid, x0, fa_in, g_in, meta, cfg, L)])
                    (sub / (net_name + ".mlir")).write_text(m.print_module())

                need_lower_env = (not is_attn and kind == "pre" and use_conv_pf)
                final = _run_tpuc_w4bf16(sub, net_name, lower_env=k_env if need_lower_env else None)
                txt = final.read_text()
                if need_lower_env:
                    txt = u6._custom_parallel(txt, "q35_conv_pf", 6, 5, "convpf_")
                txt = _rewrite_prefill_dense(
                    txt, kind, is_attn, L, hidden, inter,
                    use_dense=use_dense, use_swiglu=use_swiglu,
                )
                final.write_text(txt)
                bm_path = _codegen_from_owner(final, model, owner_name, owner_count, net_name, sub / "out", k_env)
                net, = q6._cb_header(bm_path)[2]
                profiles[f"{net_name}/{L}"] = u6.compile_profile(sub / "out")
                for copy, (alias, files) in zip(copies, groups.items()):
                    if u6._io(net.Parameter(0)) != u6._io(owners[alias].Parameter(i)):
                        raise ValueError(f"Changed prefill IO {alias}/{L}")
                    files.append(u6.detach(bm_path, sub / (alias + ".sparse"), copy, alias))
                bm_path.unlink()
                for npz in sub.glob("*.npz"):
                    npz.unlink()
            for alias, files in groups.items():
                paths.append(u6._combine(files, out / (alias + ".bmodel")))
            shutil.rmtree(sdir)
    if len(paths) != 64:
        raise ValueError(f"Expected 64 prefill layer graphs, got {len(paths)}")
    return paths, profiles


def _segment_layout(batch: int, stage: int, hidden: int):
    """IO contract for qwen35_cb_segment_{s}_b{B} strictly within 26 IO tags."""
    rows_h = hidden // 512
    x, conv, rec = [1, batch, hidden], [3, 4, 8192], [3, 32, 128, 128]
    # Pack [x, fa_out, gate] contiguously along rows of 512 BF16 so zero D2D copy is needed.
    first_in = [1, (rows_h + 16) * batch, 512] if stage else x
    inputs = [first_in] + [conv, rec] * batch
    outputs = [x] + [conv] * batch
    if batch <= 4:
        inputs += [[1, batch, 1, 64]] * 2
        outputs += [[1, batch, 16, 256], [1, batch, 4096]] + [[1, 1, 4, 256]] * (2 * batch)
    if len(inputs) + len(outputs) > 26:
        raise ValueError(f"Segment B={batch} stage={stage} exceeds 26 IO tags: {len(inputs)+len(outputs)}")
    return inputs, outputs


def _check_segment_states(text: str, batch: int):
    """Verify every RecurrentGatedDeltaRule writes in-place into its grouped [3,32,128,128] bank."""
    state = r"tensor<1x32x128x128xbf16, (\d+)"
    bank = r"tensor<3x32x128x128xbf16, (\d+)"

    def addresses(op, pattern):
        return [int(n) for line in text.splitlines() if op in line for n in re.findall(pattern, line)]

    bases = addresses('"top.Input"', bank)
    expected = [a + (j << 20) for j in range(3) for a in bases]
    if (len(expected) != 3 * batch or len(set(expected)) != len(expected)
            or addresses('"tpu.RecurrentGatedDeltaRule"', state) != expected):
        raise ValueError("Recurrent state is not updated directly in its input bank")


def batch_graphs(checkpoint: Path, model: Path, owners: dict, work: Path, out: Path, k_env: dict):
    """Build B=2..8 grouped-rec segment graphs, B=5..8 cb_pre graphs, and B=2..8 cb_8 tail graphs."""
    import numpy as np
    cfg = json.loads((checkpoint / "config.json").read_text())
    tc = q5._text_cfg(cfg)
    hidden = int(tc["hidden_size"])
    rows_h = hidden // 512
    r = q5.SafetensorsReader(checkpoint)
    loc, _, top, importer, platform = q5._mlir_env()
    mode = platform.LLM_QUANTIZED if q5._is_prequantized(r) else platform.LLM
    paths, profiles = [], {}

    for batch in BATCHES:
        print(f"Compiling Qwen3.5 decode batch B={batch}", flush=True)
        merged = batch <= 4

        # 1. Segment graphs: stage=0 (HEAD) and stage=1..7 (MIDDLE detached)
        for stage, owner_name in ((0, HEAD), (1, MIDDLE)):
            name = f"qwen35_cb_segment_{stage}_b{batch}"
            sub = work / name
            sub.mkdir()
            wd, meta = {}, {}
            if stage:
                q5.add_attn_post_weights(wd, meta, r, 3, cfg)
            layers = range(stage * 4, stage * 4 + 3)
            for lid in layers:
                q5.add_lin_layer_weights(wd, meta, r, lid, cfg)
            if merged:
                q5.add_attn_pre_weights(wd, meta, r, stage * 4 + 3, cfg)
            np.savez(sub / "w.npz", **wd)
            del wd
            inputs, outputs = _segment_layout(batch, stage, hidden)
            with importer(inputs, outputs, name, mode, ["F32"] * len(inputs), weight_file="w.npz") as m:
                T, ip = m.get_tensor_type, m.insert_point
                first_t, *args = [m.create_input_op(loc(f"in{i}"), i) for i in range(len(inputs))]
                if merged:
                    args, cos, sin = args[:-2], args[-2], args[-1]
                if stage:
                    def unpack(row_start, row_end, shape, tag):
                        sl = q5._sl(m, top, loc, [1, row_end - row_start, 512], first_t,
                                    [0, row_start, 0], [1, row_end, 512], tag + "_s")
                        return top.ReshapeOp(T(shape), sl, shape=shape, loc=loc(tag), ip=ip).output

                    x_t = unpack(0, rows_h * batch, [1, batch, hidden], "hid")
                    fa_t = unpack(rows_h * batch, (rows_h + 8) * batch, [1, batch, 4096], "att")
                    gate_t = unpack((rows_h + 8) * batch, (rows_h + 16) * batch, [1, batch, 4096], "gate")
                    gate_t = top.MulConstOp(T([1, batch, 4096]), gate_t, const_val=1.0, loc=loc("gate_bf16"), ip=ip).output
                    x_t = q5.emit_attn_post_L(m, 3, x_t, fa_t, gate_t, meta, cfg, batch)
                else:
                    x_t = top.MulConstOp(T([1, batch, hidden]), first_t, const_val=1.0, loc=loc("x_bf16"), ip=ip).output

                histories = [[] for _ in range(batch)]
                for j, lid in enumerate(layers):
                    cv = [q5._sl(m, top, loc, [1, 4, 8192], args[2 * i], [j, 0, 0], [j + 1, 4, 8192],
                                 f"c{i}_{j}") for i in range(batch)]
                    recs = [q5._sl(m, top, loc, [1, 32, 128, 128], args[2 * i + 1], [j, 0, 0, 0],
                                   [j + 1, 32, 128, 128], f"r{i}_{j}") for i in range(batch)]
                    x_t, updates = _emit_lin_decode_dconv(m, lid, x_t, cv, recs, meta, cfg)
                    for i, upd in enumerate(updates):
                        histories[i].append(upd)
                conv_outs = [
                    top.ConcatOp(T([3, 4, 8192]), histories[i], axis=0, loc=loc(f"conv{i}"), ip=ip).output
                    for i in range(batch)
                ]
                results = [x_t, *conv_outs]
                if merged:
                    q_o, k_o, v_o, g_o = q5.emit_attn_pre_L(m, stage * 4 + 3, x_t, cos, sin, meta, cfg, batch)
                    results.extend([q_o, g_o])
                    for i in range(batch):
                        for tensor, sfx in ((k_o, "k"), (v_o, "v")):
                            results.append(q5._sl(m, top, loc, [1, 1, 4, 256], tensor,
                                                  [0, i, 0, 0], [1, i + 1, 4, 256], f"{sfx}{i}"))
                m.create_return_op(results)
                (sub / (name + ".mlir")).write_text(m.print_module())

            def lower(opt):
                p = _run_tpuc_w4bf16(sub, name, lower_env=k_env, lg_opt=opt)
                nlines = [ln for ln in p.read_text().splitlines() if '"tpu.RMSNorm"' in ln]
                return p, nlines

            final, norms = lower(1 if batch == 2 else 2)
            if batch == 2 or any("ginfo =" in ln for ln in (norms[:-2] if merged else norms)):
                cache, = sub.glob("*.layer_group_cache.json")
                if not q6._global_gdn(cache, keep_only_qk=(batch == 2)):
                    raise ValueError(f"Cannot restore GDN reductions in {name}")
                final, norms = lower(4)
            final.write_text(_parallel_dconvs(final.read_text(), 3 * batch))
            _check_segment_states(final.read_text(), batch)
            if merged:
                q6._check_batch_qk_norm("\n".join(norms[-3:]))
                norms = norms[:-2]
            if len(norms) != 9 + stage + int(merged) or any("ginfo =" in ln for ln in norms):
                raise ValueError(f"Unexpected RMSNorm grouping in {name}: {len(norms)}")
            count = len(u6._layout(owners[owner_name]))
            graph = _codegen_from_owner(final, model, owner_name, count, name, sub / "out", k_env)
            net, = q6._cb_header(graph)[2]
            if u6._io(net.Parameter(0)) != [(8, s) for s in inputs + outputs]:
                raise ValueError(f"Unexpected BF16 IO in {name}")
            profiles[name] = u6.compile_profile(sub / "out")
            copies = list(_middle_copies(owners)) if stage else [owners[HEAD]]
            files = []
            for j, orig in enumerate(copies):
                alias = f"qwen35_cb_segment_{stage + j}_b{batch}"
                files.append(u6.detach(graph, sub / (alias + ".sparse"), orig, alias))
            paths.append(u6._combine(files, out / (name + ".bmodel")))
            shutil.rmtree(sub)

        # 2. Separate PreFA graphs for B=5..8 (emits q, gate, and per-slot k_i, v_i directly)
        if not merged:
            for stage, owner_name in ((0, HEAD), (1, MIDDLE)):
                alid = stage * 4 + 3
                name = f"qwen35_cb_pre_{stage}_b{batch}"
                sub = work / name
                sub.mkdir()
                wd, meta = {}, {}
                q5.add_attn_pre_weights(wd, meta, r, alid, cfg)
                np.savez(sub / "w.npz", **wd)
                del wd
                inputs = [[1, batch, hidden], [1, batch, 1, 64], [1, batch, 1, 64]]
                outputs = [[1, batch, 16, 256], [1, batch, 4096]] + [[1, 1, 4, 256]] * (2 * batch)
                with importer(inputs, outputs, name, mode, ["F32"] * 3, weight_file="w.npz") as m:
                    T, ip = m.get_tensor_type, m.insert_point
                    x_t = top.MulConstOp(T([1, batch, hidden]), m.create_input_op(loc("x"), 0),
                                         const_val=1.0, loc=loc("x_bf16"), ip=ip).output
                    cos, sin = m.create_input_op(loc("cos"), 1), m.create_input_op(loc("sin"), 2)
                    q_o, k_o, v_o, g_o = q5.emit_attn_pre_L(m, alid, x_t, cos, sin, meta, cfg, batch)
                    res = [q_o, g_o]
                    for i in range(batch):
                        for tensor, sfx in ((k_o, "k"), (v_o, "v")):
                            res.append(q5._sl(m, top, loc, [1, 1, 4, 256], tensor,
                                              [0, i, 0, 0], [1, i + 1, 4, 256], f"{sfx}{i}"))
                    m.create_return_op(res)
                    (sub / (name + ".mlir")).write_text(m.print_module())
                final = _run_tpuc_w4bf16(sub, name)
                count = len(u6._layout(owners[owner_name]))
                graph = _codegen_from_owner(final, model, owner_name, count, name, sub / "out", k_env)
                net, = q6._cb_header(graph)[2]
                if u6._io(net.Parameter(0)) != [(8, s) for s in inputs + outputs]:
                    raise ValueError(f"Unexpected BF16 IO in {name}")
                profiles[name] = u6.compile_profile(sub / "out")
                copies = list(_middle_copies(owners)) if stage else [owners[HEAD]]
                files = []
                for j, orig in enumerate(copies):
                    alias = f"qwen35_cb_pre_{stage + j}_b{batch}"
                    files.append(u6.detach(graph, sub / (alias + ".sparse"), orig, alias))
                paths.append(u6._combine(files, out / (name + ".bmodel")))
                shutil.rmtree(sub)

        # 3. Tail post graph qwen35_cb_8_b{B} (TAIL, L31_post)
        name = f"qwen35_cb_8_b{batch}"
        sub = work / name
        sub.mkdir()
        wd, meta = {}, {}
        q5.add_attn_post_weights(wd, meta, r, 31, cfg)
        np.savez(sub / "w.npz", **wd)
        del wd
        inputs = [[1, batch, hidden], [1, batch, 4096], [1, batch, 4096]]
        outputs = [[1, batch, hidden]]
        with importer(inputs, outputs, name, mode, ["F32"] * 3, weight_file="w.npz") as m:
            T, ip = m.get_tensor_type, m.insert_point
            x_t = top.MulConstOp(T([1, batch, hidden]), m.create_input_op(loc("x"), 0),
                                 const_val=1.0, loc=loc("x_bf16"), ip=ip).output
            fa_t = m.create_input_op(loc("fa"), 1)
            g_t = top.MulConstOp(T([1, batch, 4096]), m.create_input_op(loc("gate"), 2),
                                 const_val=1.0, loc=loc("g_bf16"), ip=ip).output
            m.create_return_op([q5.emit_attn_post_L(m, 31, x_t, fa_t, g_t, meta, cfg, batch)])
            (sub / (name + ".mlir")).write_text(m.print_module())
        final = _run_tpuc_w4bf16(sub, name)
        graph = _codegen_from_owner(final, model, TAIL, len(u6._layout(owners[TAIL])), name, sub / "out", k_env)
        net, = q6._cb_header(graph)[2]
        if u6._io(net.Parameter(0)) != [(8, s) for s in inputs + outputs]:
            raise ValueError(f"Unexpected BF16 IO in {name}")
        profiles[name] = u6.compile_profile(sub / "out")
        paths.append(u6.detach(graph, out / (name + ".bmodel"), owners[TAIL], name))
        shutil.rmtree(sub)

    return paths, profiles


def assemble(model: Path, parts: list[Path], out: Path, *, drop_legacy_cb: bool = True):
    """Combine upgraded graphs with the read-only base volume and audit 100% coeff preservation."""
    additions = {}
    for path in parts:
        for key, net in _inventory(path).items():
            u6._static(net)
            if key in additions:
                raise ValueError(f"Repeated replacement for {key}")
            additions[key] = net
    if not additions:
        raise ValueError("No replacement networks")
    old = _inventory(model)
    dropped = set()
    if drop_legacy_cb:
        for b in (2, 4):
            for s in range(8):
                legacy = f"qwen35_cb_{s}_b{b}"
                if legacy in old and legacy not in additions:
                    dropped.add(legacy)
    replacements = set(additions) | dropped
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        base = Path(temp) / "base.bmodel"
        u6._private_copy(model, base)
        temporary = u6._prepare_base(base, replacements)
        u6._combine([base, *parts], out)
        q6._cb_references(out, restore=True)
        for name in temporary:
            _strip_net_from_bmodel_inplace(out, name)
    merged = _inventory(out)
    legacy_cb_kept = set() if drop_legacy_cb else {
        f"qwen35_cb_{s}_b{b}" for b in (2, 4) for s in range(8)
    }
    _check_all_static(merged, skip=legacy_cb_kept)
    expected_keys = (old.keys() - dropped) | additions.keys()
    if merged.keys() != expected_keys:
        raise ValueError(
            f"Merged network inventory mismatch: extra={merged.keys() - expected_keys}, "
            f"missing={expected_keys - merged.keys()}"
        )
    for key, net in merged.items():
        source = additions.get(key, old.get(key))
        if net.ParameterLength() != source.ParameterLength():
            raise ValueError(f"Stage count changed in {key}")
        for i in range(net.ParameterLength()):
            after, before = net.Parameter(i), source.Parameter(i)
            if u6._key(after) != u6._key(before) or u6._io(after) != u6._io(before):
                raise ValueError(f"Bad stage mapping for {key}[{i}]")
            if key in old and u6._key(after) != u6._key(old[key].Parameter(0)):
                raise ValueError(f"Changed coefficient bank for {key}")
    hashes = u6.coefficient_hashes(out)
    if hashes != u6.coefficient_hashes(model):
        raise ValueError("Original coefficient bytes were not preserved!")
    info = subprocess.check_output(["model_tool", "--info", str(out)], text=True)
    q5.verify_zero_host_mem(info)
    return merged, hashes, info


def upgrade(checkpoint: Path, base: Path, output: Path, scratch: Path, *,
            use_gdn_ppl: bool = True, use_fa_ppl: bool = True, use_kv_pages: bool = True,
            use_conv_pf: bool = True, use_dense: bool = True, use_swiglu: bool = True,
            use_cb_pack: bool = True):
    checkpoint, base, output, scratch = (p.resolve() for p in (checkpoint, base, output, scratch))
    if output.exists():
        raise FileExistsError(output)
    if any(dst.is_relative_to(src) for src in (base, checkpoint) for dst in (output, scratch)):
        raise ValueError("Keep build directories outside both inputs")
    manifest = json.loads((base / "model-manifest.json").read_text())
    cfg = json.loads((checkpoint / "config.json").read_text())
    _check_base(manifest, cfg)
    if cfg != json.loads((base / "config/config.json").read_text()):
        raise ValueError("Base and checkpoint configurations differ")
    hidden = int(q5._text_cfg(cfg)["hidden_size"])
    embed = base / manifest["embed_file"]
    with embed.open("rb") as f:
        header = f.read(64)
    if (embed.stat().st_size != 64 + 248320 * hidden * 2 or
            struct.unpack_from("<4s6I", header) != (b"EMBF", 1, 248320, hidden, 0, hidden * 2, 64)):
        raise ValueError("Unexpected BF16 embedding layout")
    model = base / manifest["model"]
    owners = _inventory(model)
    if not set(q5.expected_network_names(cfg)).issubset(owners):
        raise ValueError("Incomplete base network inventory")
    list(_middle_copies(owners))  # validate shift_stage_0..6 symmetry up front

    output.parent.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as temp, \
            tempfile.TemporaryDirectory(dir=output.parent) as staging:
        work, stage = Path(temp), Path(staging)
        dest = stage / "volume"
        dest.mkdir()
        parts, profiles = [], {}
        k_env = _q35_kernel_env(work / "kplugin")
        dec_env = _compile_ppl_env(work, "decode") if use_kv_pages else os.environ.copy()
        dec_k_env = _q35_kernel_env(work / "kplugin_dec", dec_env)
        pf_env = _compile_ppl_env(work, "prefill") if use_fa_ppl else os.environ.copy()
        causal_env = _compile_ppl_env(work, "causal") if use_fa_ppl else os.environ.copy()

        steps = []
        if use_gdn_ppl:
            steps.append(("gdn_graphs", lambda: gdn_graphs(checkpoint, work, manifest)))
        if use_kv_pages:
            steps.append(("kv_graphs", lambda: kv_graphs(work, manifest, k_env)))
        if use_fa_ppl:
            steps.append(("prefill_graphs", lambda: prefill_graphs(checkpoint, work, manifest, pf_env)))
            steps.append(("causal_graphs", lambda: causal_graphs(checkpoint, work, causal_env)))
        if use_cb_pack:
            steps.append(("attention_graphs", lambda: attention_graphs(checkpoint, work, work, dec_env)))
            steps.append(("lm_graphs", lambda: lm_graphs(checkpoint, model, owners, work, work, k_env, hidden)))
        if use_kv_pages or use_cb_pack:
            steps.append(("shift_graphs", lambda: shift_graphs(checkpoint, model, owners, work, work, dec_k_env)))
        if use_conv_pf or use_dense:
            steps.append(("layer_graphs", lambda: layer_graphs(
                checkpoint, model, owners, work, work, k_env,
                use_conv_pf=use_conv_pf, use_dense=use_dense, use_swiglu=use_swiglu,
            )))
        if use_cb_pack:
            steps.append(("batch_graphs", lambda: batch_graphs(checkpoint, model, owners, work, work, k_env)))

        for label, fn in steps:
            print(f"[qwen35_upgrade] Building {label}...", flush=True)
            graphs, timing = fn()
            if profiles.keys() & timing.keys():
                raise ValueError(f"Duplicate compiler profile in {label}")
            parts.extend(graphs)
            profiles.update(timing)

        out_bm = dest / model.name
        merged, hashes, info = assemble(model, parts, out_bm, drop_legacy_cb=use_cb_pack)
        manifest["network_count"] = len(merged)
        if use_kv_pages or use_cb_pack:
            manifest["windows"] = list(UPGRADE_WINDOWS)
        if use_cb_pack:
            manifest["decode_batches"] = list(BATCHES)
            manifest["cb_fa_batches"] = list(PACKED_FA_BATCHES)
            manifest["cb_segment_batches"] = list(BATCHES)
        shutil.copytree(base / "config", dest / "config")
        shutil.copyfile(embed, dest / embed.name)
        if u6._sha256(embed) != u6._sha256(dest / embed.name):
            raise ValueError("BF16 embedding copy failed")
        u6._write(dest / "model-manifest.json", manifest)
        audit = dest / "audit"
        audit.mkdir()
        u6._write(audit / "compiler_profile.json", profiles)
        u6._write(audit / "coefficient_sha256.json", hashes)
        (audit / "model_info.txt").write_text(info)
        u6._write(audit / "sha256.json", {p.name: u6._sha256(p) for p in (out_bm, embed)})
        if output.exists():
            raise FileExistsError(output)
        dest.rename(output)
    return output / model.name


def main():
    import tpu_mlir  # noqa: F401
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--no-gdn-ppl", action="store_true")
    parser.add_argument("--no-fa-ppl", action="store_true")
    parser.add_argument("--no-kv-pages", action="store_true")
    parser.add_argument("--no-conv-pf", action="store_true")
    parser.add_argument("--no-dense-pf", action="store_true")
    parser.add_argument("--no-swiglu", action="store_true")
    parser.add_argument("--no-cb-pack", action="store_true")
    args = parser.parse_args()
    print(upgrade(
        args.checkpoint, args.base, args.output, args.scratch,
        use_gdn_ppl=not args.no_gdn_ppl,
        use_fa_ppl=not args.no_fa_ppl,
        use_kv_pages=not args.no_kv_pages,
        use_conv_pf=not args.no_conv_pf,
        use_dense=not args.no_dense_pf,
        use_swiglu=not args.no_swiglu,
        use_cb_pack=not args.no_cb_pack,
    ))


if __name__ == "__main__":
    main()
