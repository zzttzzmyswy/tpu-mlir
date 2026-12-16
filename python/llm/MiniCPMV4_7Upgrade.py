"""Incremental CV84X6 MiniCPM-V-4.7-35B-A3B lossless performance & ION upgrade.

Run inside ``tpu-mlir:1.30.2-38`` with this checkout first on ``PYTHONPATH``.
The base 204-network volume and AWQ checkpoint are treated as strictly read-only.
All 14 non-routed BF16 linear projections, compressed-tensors W4 expert weights,
GDN C<=64 chunk semantics, 248144->248320 vocab pad mask, and static 4x/16x
SigLIP ViT networks are preserved with zero precision compromise.

    python3 -m llm.MiniCPMV4_7Upgrade --checkpoint /hf --base /base \\
        --output /build/upgraded --scratch /scratch
"""
from __future__ import annotations

from llm import cv84x6 as cv
from llm import cv84x6_ops as ops
from llm import cv84x6_bmodel as bm
from llm import cv84x6_upgrade as up
from llm import cv84x6_kernels as build_kernels


import argparse
from bisect import bisect_right
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np

from llm import MiniCPMV4_7Fused4Core as mc
from llm import Qwen3_6MoeFused4Core as q

HEAD = "minicpmv47_shift_head"
MIDDLE = "minicpmv47_shift_stage_0"
TAIL = "minicpmv47_shift_tail"
LM = "minicpmv47_lm_head"
ROUTED = {f"tpu.Mlp.{i}".encode() for i in (1, 2, 5, 6, 9, 10)}
TEMPLATES = {"gdn": (HEAD, 0, 35), "pre": (HEAD, 105, 6), "post": (MIDDLE, 0, 23)}
BATCHES = tuple(range(2, 9))
PACKED = BATCHES
EXPERT_WIDTHS = ops.EXPERT_WIDTHS
KERNELS = build_kernels.KernelFamily("minicpmv47", attention_source="qwen36")
GDN_TILES = ops.GDN_LENGTHS
GDN = ops.ChunkGdn("minicpmv47_pf_gdn", "mc47_gdn_recur", 32)
ROW_GATHER_SIZES = list(ops.ROW_GATHER_SIZES)


def _middle_copies(owners):
    return bm.matching_stages(owners, MIDDLE, 9)


def detach(path, dest, owner, name):
    keys = ROUTED if name.startswith("minicpmv47_shift_") else ()
    return bm.detach(path, dest, owner, name, expert_keys=keys)


def _mc47_cb_codegen(template, owner: Path, start: int, name: str, sub: Path, *,
                     network: str | None = None, codegen_env=None) -> Path:
    """Rebase a static graph onto the complete original coefficient block."""
    text, base, size, filename, slots, clones, refs = template
    raw, layout = q._cb_owner(owner, network)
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
        wd[key] = raw[offset:offset + length].view(dtype).reshape(list(map(int, dims)))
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
    text = re.sub(r"module @\S+ attributes", f"module @{name} attributes", text)
    pos = re.search(r"func.func @subfunc_0[^\n]+\{\n", text).end()
    extra = []
    for i, (path, off, n) in enumerate(layout):
        if off in used:
            continue
        key = f"owner_{i}"
        wd[key] = raw[off:off + n]
        extra.append(
            f'      %extra_{i} = "top.Weight"() {{path = "{path.decode()}"}} : () -> '
            f'tensor<{n}xui8, {base + off} : i64> loc(#loc{9000 + i})'
        )
        text += f'#loc{9000 + i} = loc("{key}")\n'
    sub.mkdir(exist_ok=True, parents=True)
    (sub / "owner.mlir").write_text(text[:pos] + "\n".join(extra) + "\n" + text[pos:])
    np.savez(sub / "owner.npz", **wd)
    out = sub / (name + ".bmodel")
    subprocess.run([
        "tpuc-opt", "owner.mlir",
        f"--codegen=model_file={out.name} embed_debug_info=False "
        "model_version=latest bmodel_only=False gdma_check=False rvti=False",
        "-o", "/dev/null",
    ], cwd=sub, check=True, env=codegen_env)
    for path in sub.glob("*.npz"):
        path.unlink()
    if not np.array_equal(q._cb_owner(out)[0], raw):
        raise ValueError(f"Coefficient mismatch: {name}")
    return out


# ---------------------------------------------------------------------------
# PPL & C++ custom kernel builders
# ---------------------------------------------------------------------------

def _jit_environment(directory: Path) -> dict[str, str]:
    home = directory.resolve() / "home"
    work_p = home / ".ppl_work"
    cache_p = home / ".ppl_cache"
    for d in (home, work_p, cache_p):
        d.mkdir(parents=True, exist_ok=True)
    return dict(
        build_kernels.jit_environment(directory),
        CHIP="bm1684x2",
        PPL_WORK_PATH=str(work_p),
        PPL_CACHE_PATH=str(cache_p),
    )


def compile_ppl(work: Path, *, router: bool = False, attention: str | None = None) -> dict[str, str]:
    return KERNELS.attention(work, router=router, attention=attention, environment=_jit_environment)


def _kernel_env(work: Path, env=None, *,
                kernels=("experts", "conv", "route", "dconv", "lm", "bf16_mm")) -> dict[str, str]:
    return build_kernels.kernel_env(work, build_kernels.native_sources("minicpmv47", kernels), env)


def _gdn_env(work: Path) -> dict[str, str]:
    return build_kernels.gdn_env(work, environment=_jit_environment)


# ---------------------------------------------------------------------------
# MLIR emitters & parallel custom-op rewriters
# ---------------------------------------------------------------------------

def static_router(m, p, probs, ne, k, length):
    loc, _, top, _, _ = mc._mlir_env()
    return ops.static_router(m, p, probs, ne, k, length, loc=loc, top=top)


def decode_conv(m, prefix, tag, history, row):
    """Static BF16 4-tap decode conv1d + SiLU + rolling 4-row history."""
    from mlir.ir import ArrayAttr, Location
    loc, _, top, _, _ = mc._mlir_env()
    taps = [m.create_weight_op(f"{prefix}conv1d_k{i}.weight", [1, 1, 8192]) for i in range(4)]
    return top.CustomOp(
        [m.get_tensor_type([1, 4, 8192]), m.get_tensor_type([1, 8192])],
        [history, row, *taps], name="mc47_conv_decode", params=ArrayAttr.get([]),
        loc=Location.fused([loc(tag + "cseq"), loc(tag + "csilu")]), ip=m.insert_point,
    ).outputs


def prefill_conv(m, prefix, qkv, z, history, length):
    """Static BF16 4-tap prefill conv1d + SiLU(qkv) + SiLU(z) + last 4 raw QKV rows."""
    from mlir.ir import ArrayAttr, Location
    loc, _, top, _, _ = mc._mlir_env()
    if length not in mc.DEFAULT_PREFILL_LENS or length < 4:
        raise ValueError(f"Expected a complete MiniCPM-V-4.7 prefill tile, got {length}")
    taps = [m.create_weight_op(f"{prefix}conv1d_k{i}.weight", [1, 1, 8192]) for i in range(4)]
    shapes = [[1, length, 16, 128]] * 2 + [[1, length, 32, 128], [1, length, 4096], [1, 4, 8192]]
    names = ("qr", "kr", "vr", "zact_bf16", "conv_out")
    return top.CustomOp(
        [m.get_tensor_type(shape) for shape in shapes], [qkv, z, history, *taps],
        name="mc47_conv_pf", params=ArrayAttr.get([]),
        loc=Location.fused([loc(prefix + k) for k in names]), ip=m.insert_point,
    ).outputs


def prefill_bf16_mm(m, x, wname: str, n_out: int, k_in: int, length: int, op_name: str):
    """Full-K BF16 right_transpose=True MatMul for long Prefill tiles (L >= 256)."""
    from mlir.ir import ArrayAttr
    loc, _, top, _, _ = mc._mlir_env()
    w = m.create_weight_op(wname, [n_out, k_in])
    return top.CustomOp(
        [m.get_tensor_type([1, length, n_out])], [x, w],
        name="mc47_bf16_mm_pf", params=ArrayAttr.get([]),
        loc=loc(op_name), ip=m.insert_point,
    ).outputs[0]


def _routed_parallel(text: str) -> str:
    """Specialise single-token routed MLPs after stock weight reorder."""
    calls = [line for line in text.splitlines() if '"tpu.Mlp"' in line]
    if not calls:
        raise ValueError("Missing routed decode operator")
    expected = {
        "is_expert = true", "num_expert = 256 : i64",
        *(["multicore = true"] if cv.num_core() > 1 else []),
        "num_expert_per_tok = 8 : i64", "q_group_size = 128 : i64", "quantized = true",
        "w_transpose_down = false", "w_transpose_gate = true", "w_transpose_up = true",
        "weight_bits = 4 : i64",
    }
    for seq, line in enumerate(calls):
        match = re.fullmatch(
            r'      (%\d+) = "tpu.Mlp"\((.*?)\) \{(.*?)\} : \((.*?)\) -> (tensor<.*?>) (loc\(.*\))',
            line,
        )
        if not match or set(match[3].split(", ")) != expected:
            raise ValueError(f"Unexpected routed MLP attributes: {line}")
        result, operands, _, types, output, loc = match.groups()
        values = operands.split(", ")
        signature = re.findall(r"tensor<[^>]+>|none", types)
        missing = [4, 8, 12, 14]
        if (len(signature) != 15 or len(values) != 15 or
                [i for i, t in enumerate(signature) if t == "none"] != missing or
                [i for i, v in enumerate(values) if v == values[-1]] != missing):
            raise ValueError("Unexpected routed bias or scratch operand")
        args = ", ".join(v for v in values if v != values[-1])
        sig = ", ".join(t for t in signature if t != "none")
        call = (f'      {result} = "tpu.Custom"({args}, {values[-1]}) '
                f'{{name = "mc47_route_decode", params = []}} : ({sig}, none) -> {output} {loc}')
        text = text.replace(line, build_kernels.parallel_line(call, "mc47_route_decode", 11, 1, f"mlp{seq}_"), 1)
    return text


def codegen(template, model: Path, start: int, name: str, folder: Path, owner: str, env,
            *, use_route_decode: bool = True) -> Path:
    marker = folder / "minicpmv47_router.used"
    if marker.exists():
        raise FileExistsError(marker)
    calls = template[0].count('"tpu.TopK"')
    if not calls and any(k in name for k in ("mid", "shift", "segment")) and "_pre_" not in name:
        raise ValueError(f"No static TopK in {name}")
    mlps = template[0].count('"tpu.Mlp"')
    if mlps and use_route_decode:
        template = (_routed_parallel(template[0]), *template[1:])
    path = _mc47_cb_codegen(template, model, start, name, folder, network=owner, codegen_env=env)
    if use_route_decode:
        build_kernels.check_calls(folder, "mc47_route_decode", cv.num_core() * mlps)
    for op in ("mc47_conv_decode", "mc47_conv_pf", "mc47_bf16_mm_pf"):
        build_kernels.check_calls(folder, op, template[0].count(f'name = "{op}"'))
    build_kernels.check_calls(folder, "minicpmv47_router", calls)
    return path


# ---------------------------------------------------------------------------
# Weight & base checks
# ---------------------------------------------------------------------------

_check_expert_layout = ops.check_expert_layout


def _check_zero_points(model: Path) -> None:
    ops.check_zero_points(model, q._cb_owner, HEAD, MIDDLE, TAIL)


def _check_base(manifest: dict, cfg: dict) -> None:
    name = manifest.get("model")
    if not isinstance(name, str) or Path(name).name != name or Path(name).suffix != ".bmodel":
        raise ValueError("Expected a BModel filename in the volume")
    expected = {
        "arch": "minicpmv4_7",
        "indexer": "minicpmv47-fused4",
        "capacity": 131072,
        "vocab_size": 248144,
        "padded_vocab_size": 248320,
        "logits_slab": 248320 // cv.num_core(),
        "stages": 10,
        "windows": list(mc.DEFAULT_WINDOWS),
        "fa_splitk_min_window": mc.SPLITK_FA_MIN_WINDOW,
        "fa_splitk_mode": "block_diag_matmul_f32sm",
        "network_count": 204,
        "prefill_lens": list(mc.DEFAULT_PREFILL_LENS),
        "gdn_lens": [4, 16, 64, 256, 512, 1024],
        "decode_batches": [2, 4],
        "embed_file": "embed_bf16.bin",
        "embed_layout": "cpu_bf16",
        "lm_head_quantize": "bf16",
        "lm_head_argmax": True,
        "batched_prefill": True,
        "vit_buckets": list(mc.DEFAULT_VIT_BUCKETS),
        "vit_modes": ["16x", "4x"],
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"Unsupported base {key}: {manifest.get(key)} != {value}")
    tc = cfg["text_config"]
    dims = {
        "num_experts": 256, "num_experts_per_tok": 8, "hidden_size": 2048,
        "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
        "vocab_size": 248144, "num_attention_heads": 16, "num_key_value_heads": 2,
        "head_dim": 256, "linear_num_key_heads": 16, "linear_num_value_heads": 32,
        "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
    }
    for key, value in dims.items():
        if tc.get(key) != value:
            raise ValueError(f"Unexpected checkpoint {key}: {tc.get(key)} != {value}")
    if tc.get("layer_types") != (["linear_attention"] * 3 + ["full_attention"]) * 10:
        raise ValueError("Expected ten blocks of three linear and one full attention layer")


# ---------------------------------------------------------------------------
# Graph builders
# ---------------------------------------------------------------------------

_gdn_mlir = GDN.mlir


def gdn_graphs(checkpoint, work, manifest):
    env = _gdn_env(work / "gdn_plugin")
    return GDN.assemble(work, manifest, env, _inventory, small=mc.build_pf_gdn, checkpoint=checkpoint)


_expert_lengths = ops.expert_lengths


def _expert_mlir(name: str, count: int, rows: int) -> str:
    return ops.expert_mlir(name, count, rows, kernel="mc47_moe_pf")


EXPERTS = ops.DirectExperts("minicpmv47", "mc47_moe_pf")


def expert_graphs(work: Path, manifest: dict, env):
    manifest.update(expert_mlp_packed_scales=False, expert_mlp_direct_coeff=True)
    return EXPERTS.compile(work, manifest, env, _inventory)


def row_graphs(checkpoint: Path, work: Path, manifest: dict):
    return EXPERTS.gather(checkpoint, work, manifest, _inventory, mc.build_pf_row_gather)


def mask_configs() -> list[tuple[int, int]]:
    """Bounded <=32 MiB BF16 mask configs with fine 2K/4K K-buckets (qm=256 up to 64K, qm=128 up to 128K)."""
    base = [
        (4, 256), (4, 1024), (4, 4096), (4, 16384),
        (16, 256), (16, 1024), (16, 4096), (16, 16384),
        (64, 256), (64, 1024), (64, 4096), (64, 16384), (64, 32768), (64, 65536), (64, 131072),
        (128, 131072),
        (256, 256), (256, 1024), (256, 2048), (256, 4096), (256, 8192), (256, 16384),
        (256, 32768), (256, 65536),
    ]
    fine = [(256, k) for k in range(18432, 65536, 2048) if k != 32768]
    fine += [(128, k) for k in range(69632, 131072, 4096)]
    configs = base + fine
    for mq, mk in configs:
        if mq * mk * 2 > (32 << 20):
            raise ValueError(f"Mask exceeds 32 MiB bound: ({mq}, {mk})")
    return configs


_causal_traffic = ops.causal_traffic


def causal_graphs(checkpoint, work, manifest, env):
    return ops.GqaPrefill("minicpmv47", causal=True).build(
        checkpoint, work, mc.DEFAULT_FA_CAUSAL_CONFIGS, env, mc.build_pf_fa_causal, _inventory, manifest)


def prefill_graphs(checkpoint, work, manifest, env):
    return ops.GqaPrefill("minicpmv47", causal=False).build(
        checkpoint, work, mask_configs(), env, mc.build_pf_fa, _inventory, manifest)


def packed_fa(sub: Path, batch: int, win: int) -> Path:
    """Build multi-slot `minicpmv47_cb_fa_b{batch}` using bit-exact emit_decode_fa."""
    if batch not in PACKED or win not in mc.DEFAULT_WINDOWS:
        raise ValueError(f"Invalid packed decode FA config: b={batch}, w={win}")
    loc, _, top, MLIRImporter, Platform = mc._mlir_env()
    name = f"minicpmv47_cb_fa_b{batch}"
    # Inputs: q [1,B,16,256], mask [1,B,1,win], hk_0..hk_{B-1}, hv_0..hv_{B-1}
    # Total IO tags = 3 + 2*B <= 19 even at B=8!
    inputs = [[1, batch, 16, 256], [1, batch, 1, win]]
    for _ in range(batch):
        inputs.extend([[1, win, 2, 256], [1, win, 2, 256]])
    output = [1, batch, 4096]
    q_lines = []
    for i in range(batch):
        q_lines.extend(mc.splitk_fa_qtable_lines(i))
    (sub / "q.txt").write_text("".join(q_lines))
    with MLIRImporter(inputs, [output], name, Platform.LLM, ["F32"] * len(inputs), weight_file="") as m:
        T, ip = m.get_tensor_type, m.insert_point
        q_all = m.create_input_op(loc("q_all"), 0)
        m_all = m.create_input_op(loc("m_all"), 1)
        rows = []
        for i in range(batch):
            qi = mc._sl(m, top, loc, [1, 1, 16, 256], q_all, [0, i, 0, 0], [1, i + 1, 16, 256], f"r{i}_q")
            mi = mc._sl(m, top, loc, [1, 1, 1, win], m_all, [0, i, 0, 0], [1, i + 1, 1, win], f"r{i}_m")
            hki = m.create_input_op(loc(f"hk_{i}"), 2 + 2 * i)
            hvi = m.create_input_op(loc(f"hv_{i}"), 3 + 2 * i)
            rows.append(mc.emit_decode_fa(m, i, qi, hki, hvi, mi, 16, 2, 256, win))
        result = top.ConcatOp(T(output), rows, axis=1, loc=loc("fa_all"), ip=ip).output
        m.create_return_op([result])
        (sub / f"{name}.mlir").write_text(m.print_module())
    target = sub / f"{name}.bmodel"
    subprocess.run([
        "model_deploy.py", "--mlir", f"{name}.mlir", "--chip", cv.resolve_chip(), "--num_core", str(cv.num_core()),
        "--quantize", "BF16", "--quantize_table", "q.txt", "--quant_input", "--quant_output",
        "--model", str(target.resolve()),
    ], cwd=sub, check=True)
    net, = q._cb_header(target)[2]
    bm.check_static(net)
    if bm.tensor_layout(net.Parameter(0)) != [(8, shape) for shape in inputs + [output]]:
        raise ValueError(f"Unexpected BF16 IO in {name}, W={win}")
    return target


def attention_graphs(work: Path, out: Path, *, max_workers=8):
    """Build packed CB decode FA graphs `minicpmv47_cb_fa_b{2..8}` (keeping legacy `cb_fa`)."""
    jobs = []
    for batch in PACKED:
        name = f"minicpmv47_cb_fa_b{batch}"
        for win in mc.DEFAULT_WINDOWS:
            sub = work / name / str(win)
            sub.mkdir(parents=True)
            jobs.append((batch, name, win, sub))
    workers = min(max_workers, os.cpu_count() or 4)
    with cv.workers(workers) as pool:
        results = list(pool.map(lambda j: (j[0], j[1], j[2], j[3], packed_fa(j[3], j[0], j[2])), jobs))
    by_batch = defaultdict(list)
    profiles = {}
    for batch, name, win, sub, path in results:
        by_batch[batch].append((win, path))
        profiles[f"{name}/{win}"] = build_kernels.compile_profile(sub)
    paths = []
    for batch in PACKED:
        name = f"minicpmv47_cb_fa_b{batch}"
        stages = [p for _, p in by_batch[batch]]
        paths.append(bm.combine(stages, out / f"{name}.bmodel"))
        shutil.rmtree(work / name)
    return paths, profiles


def _parallel_lm(text: str) -> str:
    return build_kernels.parallel_lm(text, "mc47_lm_chunk", 2048, padded=True)


def _lm_graph(final: Path, path: Path, model: Path, name: str, sub: Path, env) -> Path:
    text = final.read_text()
    base, size, filename, _, _, weights = q.parse_final_mlir_weights(text)
    columns = cv.HeadLayout(248320, cv.num_core()).columns
    raw, layout = q._cb_owner(model, LM)
    if (size != len(raw) or len(layout) != cv.num_core() + 2 or len(weights) != cv.num_core() + 2
            or not np.array_equal(q._cb_owner(path)[0], raw)):
        raise ValueError(f"BF16 coefficient mismatch in {name}")
    slots = {}
    expected_specs = [
        ("2048xbf16", 4096, 4096),
        (f"1x{columns}xbf16", (columns * 2 + 4095) // 4096 * 4096, columns * 2),
        *([(f"{columns}x2048xbf16", columns * 4096, columns * 4096)] * cv.num_core()),
    ]
    for i, (key, (_, shape, address, _)) in enumerate(weights.items()):
        _, offset, capacity = layout[i]
        exp_shape, exp_cap, exp_nbytes = expected_specs[i]
        if (shape, capacity) != (exp_shape, exp_cap) or address != base + offset:
            raise ValueError(f"Unexpected weight {key} in {name}: {(shape, capacity)} != {(exp_shape, exp_cap)}")
        slots[key] = (i, address, shape, exp_nbytes)
    template = (_parallel_lm(text), base, size, filename, slots, {}, layout)
    result = _mc47_cb_codegen(template, model, 0, name, sub, network=LM, codegen_env=env)
    build_kernels.check_calls(sub, "mc47_lm_chunk", cv.num_core())
    if bm.tensor_layout(_inventory(result)[name].Parameter(0)) != bm.tensor_layout(_inventory(path)[name].Parameter(0)):
        raise ValueError(f"Changed lm_head output contract in {name}")
    return result


def lm_graphs(checkpoint: Path, model: Path, owners, work: Path, out: Path, env):
    paths, profiles = [], {}
    for batch in (1, *BATCHES):
        name = LM if batch == 1 else f"minicpmv47_cb_lm_b{batch}"
        ldir_name = "lm_head" if batch == 1 else name
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            folder = Path(tmp)
            stock = mc.build_lm_head(checkpoint, folder, batch=batch)
            final, = (folder / ldir_name).glob("*_bf16_final.mlir")
            sub = folder / "kernel"
            result = _lm_graph(final, stock, model, name, sub, env)
            profiles[name] = build_kernels.compile_profile(sub)
            paths.append(detach(result, out / f"{name}.bmodel", owners[LM], name))
    return paths, profiles


def shift_graphs(checkpoint: Path, model: Path, owners, work: Path, out: Path, env,
                 *, use_route_decode: bool = True, use_decode_conv: bool = True):
    """Upgrade shift_head / shift_stage_0..8 / shift_tail keeping exact IO & coeff layout."""
    profiles, paths = {}, []
    for name in (HEAD, MIDDLE, TAIL):
        options = dict(only_mlir=True, prefill_lens=(), router_topk=static_router)
        if name != TAIL and use_decode_conv:
            options["decode_conv"] = decode_conv
        if name == HEAD:
            mc.build_shift_head(checkpoint, work, **options)
        elif name == MIDDLE:
            mc.build_shift_stage(0, checkpoint, work, **options)
        else:
            mc.build_shift_tail(checkpoint, work, **options)
        folder = work / name.removeprefix("minicpmv47_")
        variants = ["dec"] if name == HEAD else [f"w{w}" for w in mc.DEFAULT_WINDOWS]
        sources = list(_middle_copies(owners)) if name == MIDDLE else [owners[name]]
        sparse = {n.Name().decode(): [] for n in sources}
        for i, variant in enumerate(variants):
            sub = folder / variant
            final = q._run_tpuc_w4bf16(sub, name, folder / "q.txt", "bm1684x2", lower_env=env)
            if name != TAIL and use_decode_conv:
                final.write_text(build_kernels.parallelize_all(final.read_text(), "mc47_conv_decode", 6, 2, 3, "conv"))
            count = len(bm.layout(owners[name]))
            template = q._cb_template(final, model, 0, count, network=name)
            path = codegen(template, model, 0, name, sub / "out", name, env,
                           use_route_decode=use_route_decode)
            net, = q._cb_header(path)[2]
            if bm.tensor_layout(net.Parameter(0)) != bm.tensor_layout(owners[name].Parameter(i)):
                raise ValueError(f"Changed shift IO {name}/{variant}")
            profiles[name + "/" + variant] = build_kernels.compile_profile(sub / "out")
            for key in sparse:
                sparse[key].append(detach(path, sub / f"{key}.sparse", owners[key], key))
            path.unlink()
            for npz in sub.glob("*.npz"):
                npz.unlink()
        for key, stages in sparse.items():
            paths.append(bm.combine(stages, out / f"{key}.bmodel"))
        shutil.rmtree(folder)
    return paths, profiles


def _prefill_templates(checkpoint: Path, model: Path, root: Path, layer: int, kind: str, env,
                       *, use_bf16_mm: bool = True, use_prefill_conv: bool = True):
    cfg = json.loads((checkpoint / "config.json").read_text())
    reader = mc.SafetensorsReader(checkpoint)
    wd, lines = {}, []
    attention_pre = layer == 3 and kind == "pre"
    start = 0
    if layer == 0:
        mc._add_lin_layer_weights(wd, lines, reader, layer, cfg, 16)
        emit = mc._build_and_fold_lin_prefill
        owner, count = HEAD, 35
    elif attention_pre:
        mc._add_attn_pre_weights(wd, lines, reader, layer, cfg)
        emit = mc._build_and_fold_attn_pre_prefill
        owner, start, count = TEMPLATES["pre"]
    elif layer == 3:
        mc._add_attn_post_weights(wd, lines, reader, layer, cfg, 16)
        emit = mc._build_and_fold_attn_mid_prefill
        owner, count = MIDDLE, 23
    else:
        raise ValueError("Expected layer 0 or 3")
    np.savez(root / "w.npz", **{k: v for k, v in wd.items() if "exp_s" not in k})
    qt = root / "q.txt"
    qt.write_text("".join(lines))
    bf16_hook = prefill_bf16_mm if use_bf16_mm else None
    if layer == 0:
        emit(layer, root, qt, None, None, None, cfg, mc.DEFAULT_PREFILL_LENS, "bm1684x2", True, [],
             router_topk=static_router,
             prefill_conv=(prefill_conv if use_prefill_conv else None),
             bf16_mm=bf16_hook)
    elif attention_pre:
        emit(layer, root, qt, None, None, None, cfg, mc.DEFAULT_PREFILL_LENS, "bm1684x2", True, [],
             bf16_mm=bf16_hook)
    else:
        emit(layer, root, qt, None, None, None, cfg, mc.DEFAULT_PREFILL_LENS, "bm1684x2", True, [],
             router_topk=static_router, bf16_mm=bf16_hook)
    name = f"minicpmv47_pf_L{layer}_{kind}"
    for length in mc.DEFAULT_PREFILL_LENS:
        sub = root / f"pf_L{layer}_{kind}_n{length}"
        final = q._run_tpuc_w4bf16(sub, name, qt, "bm1684x2", lower_env=env)
        mc._dedup_chunked_bf16_weights(final)
        text = final.read_text()
        if layer == 0 and kind == "pre" and use_prefill_conv:
            text = build_kernels.custom_parallel(text, "mc47_conv_pf", 7, 5, "conv")
        if use_bf16_mm and length >= 256:
            exp_mm = 2 if (layer == 0 and kind == "pre") else 1
            text = build_kernels.parallelize_all(text, "mc47_bf16_mm_pf", 2, 1, exp_mm, "mm")
        final.write_text(text)
        yield q._cb_template(final, model, start, count, network=owner)


def layer_graphs(checkpoint: Path, model: Path, owners, work: Path, out: Path, env, *,
                 kind: str = "mid", use_bf16_mm: bool = True, use_prefill_conv: bool = True):
    if kind not in ("pre", "mid"):
        raise ValueError("Expected pre or mid")
    profiles, paths = {}, []
    plans = [
        (HEAD, [(i, 35 * i) for i in range(3)]),
        (MIDDLE, [(3, 0)] + [(i + 4, 23 + 35 * i) for i in range(3)]),
        (TAIL, [(39, 0)]),
    ]
    for source in (0, 3):
        if source == 3 and kind == "pre":
            plans = [(HEAD, [(3, 105)]), (MIDDLE, [(7, 128)])]
        root = work / f"prefill_{kind}_{source}"
        root.mkdir()
        templates = list(_prefill_templates(
            checkpoint, model, root, source, kind, env,
            use_bf16_mm=use_bf16_mm, use_prefill_conv=use_prefill_conv,
        ))
        for owner, steps in plans:
            copies = list(_middle_copies(owners)) if owner == MIDDLE else [owners[owner]]
            for layer, start in steps:
                if (layer % 4 == 3) != (source == 3):
                    continue
                name = f"minicpmv47_pf_L{layer:02d}_{kind}"
                groups = {f"minicpmv47_pf_L{layer + 4 * j}_{kind}": [] for j in range(len(copies))}
                for i, (length, template) in enumerate(zip(mc.DEFAULT_PREFILL_LENS, templates)):
                    sub = root / f"{name}_{length}"
                    path = codegen(template, model, start, name, sub, owner, env)
                    net, = q._cb_header(path)[2]
                    profiles[f"{name}/{length}"] = build_kernels.compile_profile(sub)
                    for copy, (alias, files) in zip(copies, groups.items()):
                        if bm.tensor_layout(net.Parameter(0)) != bm.tensor_layout(owners[alias].Parameter(i)):
                            raise ValueError(f"Changed prefill IO {alias}/{length}: "
                                             f"{bm.tensor_layout(net.Parameter(0))} != {bm.tensor_layout(owners[alias].Parameter(i))}")
                        files.append(detach(path, sub / f"{alias}.sparse", copy, alias))
                    path.unlink()
                for alias, files in groups.items():
                    paths.append(bm.combine(files, out / f"{alias}.bmodel"))
        shutil.rmtree(root)
    if len(paths) != 40:
        raise ValueError(f"Incomplete prefill layers for {kind}: {len(paths)}")
    return paths, profiles


def conv_graphs(checkpoint: Path, model: Path, owners, work: Path, out: Path, env,
                *, use_bf16_mm: bool = True, use_prefill_conv: bool = True):
    return layer_graphs(checkpoint, model, owners, work, out, env, kind="pre",
                        use_bf16_mm=use_bf16_mm, use_prefill_conv=use_prefill_conv)


# ---------------------------------------------------------------------------
# Continuous-Batching (CB) per-layer & fused segment graphs (B=2..8)
# ---------------------------------------------------------------------------

def _segment_layout(batch: int, stage: int):
    x, conv = [1, batch, 2048], [3, 4, 8192]
    inputs = [[1, 5 * batch, 2048] if stage else x] + [conv, [3, 32, 128, 128]] * batch
    outputs = [x] + [conv] * batch
    if batch <= 4:
        inputs += [[1, batch, 1, 64]] * 2
        outputs += [[1, batch, 16, 256], [1, batch, 4096]] + [[1, 1, 2, 256]] * (2 * batch)
    if len(inputs) + len(outputs) > 26:
        raise ValueError("CV84X6 has 26 IO tags")
    return inputs, outputs


def _check_segment_states(text: str, batch: int) -> None:
    state = r'tensor<1x32x128x128xbf16, (\d+)'
    bank = r'tensor<3x32x128x128xbf16, (\d+)'

    def addresses(op, pattern):
        return [int(n) for line in text.splitlines() if op in line
                for n in re.findall(pattern, line)]

    bases = addresses('"top.Input"', bank)
    expected = [a + (j << 20) for j in range(3) for a in bases]
    if (len(expected) != 3 * batch or len(set(expected)) != len(expected)
            or addresses('"tpu.RecurrentGatedDeltaRule"', state) != expected):
        raise ValueError("Recurrent state is not updated directly in its input bank")


def _emit_batch_moe_lanes(m, prefix: str, res, shared, mm, ids, scores, cfg: dict, batch: int):
    loc, _, top, _, _ = mc._mlir_env()
    tc = cfg["text_config"]
    h, k = tc["hidden_size"], tc["num_experts_per_tok"]
    mi, ne = tc["moe_intermediate_size"], tc["num_experts"]
    x_shape = [1, batch, h]
    rows = []
    for i in range(batch):
        tag = f"{prefix}lane{i}."

        def row(value, width, suffix):
            return mc._sl(m, top, loc, [1, 1, width], value, [0, i, 0], [1, i + 1, width], tag + suffix)

        rows.append(mc._expert_row(m, prefix, tag, row(mm, h, "mm"), row(ids, k, "ids"),
                                   row(scores, k, "scores"), h, mi, ne, k, 16))
    routed = top.ConcatOp(m.get_tensor_type(x_shape), rows, axis=1,
                          loc=loc(prefix + "routed"), ip=m.insert_point).output
    moe = top.AddOp(m.get_tensor_type(x_shape), [shared, routed],
                    loc=loc(prefix + "moe_out"), ip=m.insert_point).output
    return top.AddOp(m.get_tensor_type(x_shape), [res, moe],
                     loc=loc(prefix + "mlp_add"), ip=m.insert_point).output


def segment_graphs(checkpoint: Path, model: Path, owners, work: Path, out: Path, batch: int, env,
                   *, use_route_decode: bool = True, use_decode_conv: bool = True):
    """Build `minicpmv47_cb_segment_{0..9}_b{batch}` fusing 3 GDN + attn post (+ pre if B<=4)."""
    if batch not in BATCHES:
        raise ValueError(f"Unsupported segment batch {batch}")
    merged = batch <= 4
    loc, _, top, MLIRImporter, Platform = mc._mlir_env()
    cfg = json.loads((checkpoint / "config.json").read_text())
    reader = mc.SafetensorsReader(checkpoint)
    x, att, conv, rec = [1, batch, 2048], [1, batch, 4096], [3, 4, 8192], [1, 32, 128, 128]
    profiles, paths = {}, []
    for stage, owner in enumerate((HEAD, MIDDLE)):
        name = f"minicpmv47_cb_segment_{stage}_b{batch}"
        sub = work / name
        sub.mkdir()
        weights, lines = {}, []
        if stage:
            mc._add_attn_post_weights(weights, lines, reader, 3, cfg, 16)
        layers = range(stage * 4, stage * 4 + 3)
        for layer in layers:
            mc._add_lin_layer_weights(weights, lines, reader, layer, cfg, 16)
        if merged:
            mc._add_attn_pre_weights(weights, lines, reader, stage * 4 + 3, cfg)
        np.savez(sub / "w.npz", **weights)
        del weights
        qt = sub / "q.txt"
        qt.write_text("".join(lines))
        inputs, outputs = _segment_layout(batch, stage)
        with MLIRImporter(inputs, outputs, name, Platform.LLM, ["F32"] * len(inputs), weight_file="w.npz") as m:
            hidden, *args = [m.create_input_op(loc(f"in{i}"), i) for i in range(len(inputs))]
            if merged:
                args, cos, sin = args[:-2], args[-2], args[-1]
            if stage:
                def unpack(start_r, end_r, shape, tag):
                    sl = mc._sl(m, top, loc, [1, end_r - start_r, 2048], hidden, [0, start_r, 0],
                                [1, end_r, 2048], tag + "s")
                    return top.ReshapeOp(m.get_tensor_type(shape), sl, shape=shape,
                                         loc=loc(tag), ip=m.insert_point).output

                attn = unpack(batch, 3 * batch, att, "att")
                gate = unpack(3 * batch, 5 * batch, att, "gate")
                hidden = unpack(0, batch, x, "hid")
                gate = top.MulConstOp(m.get_tensor_type(att), gate, const_val=1.0,
                                      loc=loc("gate_bf16"), ip=m.insert_point).output
                res, shared, mm, ids, scores = mc.emit_attn_mid_L(
                    m, 3, hidden, attn, gate, cfg, batch, separate=True, router_topk=static_router
                )
                hidden = _emit_batch_moe_lanes(m, "L03.", res, shared, mm, ids, scores, cfg, batch)
            else:
                hidden = top.MulConstOp(m.get_tensor_type(x), hidden, const_val=1.0,
                                        loc=loc("in0_bf16"), ip=m.insert_point).output

            histories = [[] for _ in range(batch)]
            for j, layer in enumerate(layers):
                conv_rows = [mc._sl(m, top, loc, [1, 4, 8192], args[2 * i], [j, 0, 0], [j + 1, 4, 8192],
                             f"c{i}_{j}") for i in range(batch)]
                states = [mc._sl(m, top, loc, rec, args[2 * i + 1], [j, 0, 0, 0], [j + 1, 32, 128, 128],
                                 f"r{i}_{j}") for i in range(batch)]
                res, shared, mm, ids, scores, *c_outs = mc.emit_lin_layer_decode(
                    m, layer, hidden, conv_rows, states, cfg, 16,
                    router_topk=static_router,
                    decode_conv=(decode_conv if use_decode_conv else None),
                )
                hidden = _emit_batch_moe_lanes(m, f"L{layer:02d}.", res, shared, mm, ids, scores, cfg, batch)
                for i, values in enumerate(histories):
                    values.append(c_outs[i])
            history = [top.ConcatOp(m.get_tensor_type(conv), values, axis=0, loc=loc(f"conv{i}"),
                                    ip=m.insert_point).output for i, values in enumerate(histories)]
            results = [hidden, *history]
            if merged:
                query, key, value, gate = mc.emit_attn_pre_L(
                    m, stage * 4 + 3, hidden, cos, sin, cfg, batch, decode_batch=True
                )
                results.extend((query, gate))
                for i in range(batch):
                    for tensor, suffix in ((key, "k"), (value, "v")):
                        results.append(mc._sl(m, top, loc, [1, 1, 2, 256], tensor, [0, i, 0, 0],
                                              [1, i + 1, 2, 256], f"{suffix}{i}"))
            m.create_return_op(results)
            (sub / f"{name}.mlir").write_text(m.print_module())

        def lower(opt):
            p = q._run_tpuc_w4bf16(sub, name, qt, "bm1684x2", lower_env=env, lg_opt=opt)
            norm_lines = [ln for ln in p.read_text().splitlines() if '"tpu.RMSNorm"' in ln]
            return p, norm_lines

        final, norms = lower(1 if batch == 2 else 2)
        qk_norm_cnt = 2 * batch if merged else 0
        non_qk = norms[:-qk_norm_cnt] if qk_norm_cnt else norms
        if batch == 2 or any("ginfo =" in ln for ln in non_qk):
            cache, = sub.glob("*.layer_group_cache.json")
            # Keep lane-local Q/K RMSNorms while forcing global GDN norms + state slices.
            plan = json.loads(cache.read_text())
            sf = plan["subfunc_0"]
            local_g = sf["GroupLayer"]
            if batch == 2:
                to_split = [g for g in local_g if not any(
                    ln_n.endswith((".q_norm", ".k_norm")) for ln_n in g["locs"]
                )]
            else:
                to_split = [g for g in local_g if any(
                    ln_n.endswith((".gdn_norm", ".input_ln", ".post_attn_ln")) for ln_n in g["locs"]
                )]
            if to_split:
                order = sorted([*local_g, *sf["GlobalLayer"]], key=lambda row: row["index"])
                for grp in to_split:
                    s_idx = grp["func_start_idx"]
                    idx = order.index(grp)
                    order[idx:idx + 1] = [dict(func_idx=s_idx + k, group_cost=0, loc=nm)
                                          for k, nm in enumerate(grp["locs"])]
                for idx, op in enumerate(order):
                    op["index"] = idx
                sf["GroupLayer"] = [op for op in order if "locs" in op]
                sf["GlobalLayer"] = [op for op in order if "loc" in op]
                cache.write_text(json.dumps(plan))
                final, norms = lower(4)
        text = final.read_text()
        if use_decode_conv:
            text = build_kernels.parallelize_all(text, "mc47_conv_decode", 6, 2, 3 * batch, "conv")
            final.write_text(text)
        _check_segment_states(final.read_text(), batch)
        if merged:
            qk_local = sum("ginfo =" in ln for ln in norms[-qk_norm_cnt:])
            if qk_local != qk_norm_cnt:
                raise ValueError(f"Expected {qk_norm_cnt} local Q/K RMSNorms in {name}, got {qk_local}")
            non_qk = norms[:-qk_norm_cnt]
        else:
            non_qk = norms
        if len(non_qk) != 9 + stage + int(merged) or any("ginfo =" in ln for ln in non_qk):
            raise ValueError(f"Unexpected non-QK RMSNorm grouping in {name}: {len(non_qk)}")
        nweights = 105 + 23 * stage + (6 if merged else 0)
        template = q._cb_template(final, model, 0, nweights, network=owner)
        graph = codegen(template, model, 0, name, sub / "out", owner, env,
                        use_route_decode=use_route_decode)
        net, = q._cb_header(graph)[2]
        if bm.tensor_layout(net.Parameter(0)) != [(8, shape) for shape in inputs + outputs]:
            raise ValueError(f"Unexpected BF16 IO in {name}")
        profiles[name] = build_kernels.compile_profile(sub / "out")
        copies = list(_middle_copies(owners)) if stage else [owners[HEAD]]
        files = []
        for j, original in enumerate(copies):
            key = f"minicpmv47_cb_segment_{stage + j}_b{batch}"
            files.append(detach(graph, sub / f"{key}.sparse", original, key))
        paths.append(bm.combine(files, out / f"{name}.bmodel"))
        shutil.rmtree(sub)
    return paths, profiles


def _lower_cb_layer(checkpoint: Path, sub: Path, kind: str, batch: int, env,
                    *, use_decode_conv: bool = True) -> Path:
    sub.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((checkpoint / "config.json").read_text())
    reader = mc.SafetensorsReader(checkpoint)
    wd, lines = {}, []
    lid = 0 if kind == "gdn" else 3
    pre = kind == "pre"
    if pre:
        mc._add_attn_pre_weights(wd, lines, reader, lid, cfg)
    elif kind == "post":
        mc._add_attn_post_weights(wd, lines, reader, lid, cfg, 16)
    else:
        mc._add_lin_layer_weights(wd, lines, reader, lid, cfg, 16)
    np.savez(sub / "w.npz", **wd)
    qt = sub / "q.txt"
    qt.write_text("".join(lines))
    name = f"minicpmv47_cb_L{lid}{'_pre' if pre else ''}_b{batch}"
    (sub / f"{name}.mlir").write_text(mc.batch_layer_mlir(
        cfg, lid, batch, pre=pre, router_topk=static_router,
        decode_conv=(decode_conv if (kind == "gdn" and use_decode_conv) else None),
    ))
    final = q._run_tpuc_w4bf16(sub, name, qt, "bm1684x2", lower_env=env, lg_opt=2)
    if pre:
        mc._check_decode_schedule(name, final.read_text())
    if kind == "gdn":
        def global_norms():
            ops = [ln for ln in final.read_text().splitlines() if '"tpu.RMSNorm"' in ln]
            return len(ops) == 3 and all("ginfo =" not in op for op in ops)

        if not global_norms():
            cache, = sub.glob("*.layer_group_cache.json")
            if not q._global_gdn(cache):
                raise ValueError(f"Cannot restore global GDN RMSNorm in {name}")
            final = q._run_tpuc_w4bf16(sub, name, qt, "bm1684x2", lower_env=env, lg_opt=4)
            if not global_norms():
                raise ValueError(f"Expected global GDN RMSNorm in {name}")
        if use_decode_conv:
            final.write_text(build_kernels.parallelize_all(final.read_text(), "mc47_conv_decode", 6, 2, batch, "conv"))
    keep = q.parse_final_mlir_weights(final.read_text())[2]
    for p in sub.glob("*.npz"):
        if p.name != keep:
            p.unlink()
    return final


def batch_graphs(checkpoint: Path, model: Path, owners, work: Path, out: Path, env, segments,
                 *, max_workers=4, use_route_decode: bool = True, use_decode_conv: bool = True):
    """Build CB segment graphs (B=2..8), tail post (B=2..8), pre (B=5..8), and upgraded legacy B=2,4."""
    def _build_one(batch: int):
        print(f"Compiling decode width B={batch}", flush=True)
        sub = work / f"batch{batch}"
        sub.mkdir()
        b_paths, b_prof = [], {}
        legacy = batch in (2, 4)
        need_pre = batch > 4 or legacy or (batch not in segments)
        need_gdn = legacy or (batch not in segments)
        need_post_all = legacy or (batch not in segments)

        templates = {}
        kinds = []
        if need_gdn:
            kinds.append("gdn")
        kinds.append("post")  # Always needed for tail L39_b{batch}
        if need_pre:
            kinds.append("pre")
        for kind in kinds:
            final = _lower_cb_layer(checkpoint, sub / f"{kind}{batch}", kind, batch, env,
                                    use_decode_conv=use_decode_conv)
            net_owner, start, count = TEMPLATES[kind]
            templates[kind] = q._cb_template(final, model, start, count, network=net_owner)

        plans = []
        if need_gdn:
            plans.append((HEAD, [("gdn", i, 35 * i) for i in range(3)]))
            plans.append((MIDDLE, [("gdn", i + 4, 23 + 35 * i) for i in range(3)]))
        if need_post_all:
            plans.append((MIDDLE, [("post", 3, 0)]))
        plans.append((TAIL, [("post", 39, 0)]))
        if need_pre:
            plans.append((HEAD, [("pre", 3, 105)]))
            plans.append((MIDDLE, [("pre", 7, 128)]))

        per_layer_paths = []
        for network, steps in plans:
            copies = list(_middle_copies(owners)) if network == MIDDLE else [owners[network]]
            for kind, layer, start in steps:
                suffix = "_pre" if kind == "pre" else ""
                name = f"minicpmv47_cb_L{layer:02d}{suffix}_b{batch}"
                csub = sub / name
                generated = codegen(templates[kind], model, start, name, csub, network, env,
                                    use_route_decode=use_route_decode)
                b_prof[name] = build_kernels.compile_profile(csub)
                for j, copy in enumerate(copies):
                    alias = f"minicpmv47_cb_L{layer + 4 * j}{suffix}_b{batch}"
                    per_layer_paths.append(detach(generated, csub / f"{alias}.sparse", copy, alias))
                generated.unlink()
        if per_layer_paths:
            cb_out = out / f"cb{batch}.bmodel"
            bm.combine(per_layer_paths, cb_out)
            b_paths.append(cb_out)
            for p in per_layer_paths:
                p.unlink()

        if batch in segments:
            s_sub = sub / "seg"
            s_sub.mkdir()
            s_paths, s_prof = segment_graphs(
                checkpoint, model, owners, s_sub, out, batch, env,
                use_route_decode=use_route_decode, use_decode_conv=use_decode_conv,
            )
            b_paths.extend(s_paths)
            b_prof.update(s_prof)
        shutil.rmtree(sub)
        return b_paths, b_prof

    workers = min(max_workers, os.cpu_count() or 4)
    with cv.workers(workers) as pool:
        results = list(pool.map(_build_one, BATCHES))
    paths, profiles = [], {}
    for b_paths, b_prof in results:
        paths.extend(b_paths)
        profiles.update(b_prof)
    return paths, profiles


# ---------------------------------------------------------------------------
# Inventory, Assembly & Audit
# ---------------------------------------------------------------------------

def _inventory(model: Path, *, replacing_pf_fa: bool = False) -> dict:
    names = bm.inventory(model)
    for name, net in names.items():
        if replacing_pf_fa and name == "minicpmv47_pf_fa":
            continue
        bm.check_static(net)
    return names


def assemble(model: Path, parts: list[Path], out: Path):
    additions = up.replacements(parts, _inventory)
    old = _inventory(model, replacing_pf_fa="minicpmv47_pf_fa" in additions)
    merged = up.rebuild(model, parts, out, old, additions, _inventory)
    orig_hashes = bm.coefficient_hashes(model)
    hashes = bm.coefficient_hashes(out)
    for key, expected in orig_hashes.items():
        if hashes.get(key) != expected:
            raise ValueError(f"Original coefficient bank {key} was not preserved")
    extra = {k: v for k, v in hashes.items() if k not in orig_hashes}
    allowed_extra = set()
    if "minicpmv47_pf_fa_causal" in additions:
        cnet = merged["minicpmv47_pf_fa_causal"]
        for i in range(cnet.ParameterLength()):
            k = bm.coefficient_key(cnet.Parameter(i))
            if k is not None:
                allowed_extra.add(k)
    if set(extra) - allowed_extra or any(v["bytes"] != 128 * 128 * 4 for v in extra.values()):
        raise ValueError(f"Unexpected new coefficient banks: {extra}")
    info = subprocess.check_output(["model_tool", "--info", str(out)], text=True)
    mc.verify_zero_host_mem(info)
    return merged, hashes, info


def upgrade(checkpoint: Path, base: Path, output: Path, scratch: Path, *,
            segments=BATCHES, jobs: int = 4, use_bf16_mm: bool = True, use_prefill_conv: bool = True,
            use_route_decode: bool = True, use_decode_conv: bool = True) -> Path:
    with up.workspace(checkpoint, base, output, scratch, _check_base, jobs=jobs) as volume:
        checkpoint, base, work, dest = volume.checkpoint, volume.base, volume.work, volume.dest
        cfg, manifest = volume.config, volume.manifest
        embed = up.embedding(base / manifest["embed_file"], 248144, 2048)
        model = base / manifest["model"]
        owners = _inventory(model, replacing_pf_fa=True)
        _check_zero_points(model)
        for name, layers in [(HEAD, 3), *((MIDDLE[:-1] + str(i), 4) for i in range(9)), (TAIL, 1)]:
            block = owners[name].Parameter(0).CoeffMem()
            _check_expert_layout(bm.locations(block), block.BinaryCoeff().Size(), name, layers)
        if not set(mc.expected_network_names(cfg)).issubset(owners):
            raise ValueError("Incomplete base network inventory")

        plan = up.GraphPlan()
        env = _kernel_env(work / "plugin", compile_ppl(work / "ppl_router", router=True))
        pf_env = compile_ppl(work / "ppl_prefill", attention="minicpmv47_prefill")
        causal_env = compile_ppl(work / "ppl_causal", attention="minicpmv47_causal")

        builders = [
            ("gdn_graphs", lambda bw, bo, mf: gdn_graphs(checkpoint, bw, mf)),
            ("expert_graphs", lambda bw, bo, mf: expert_graphs(bw, mf, env)),
            ("row_graphs", lambda bw, bo, mf: row_graphs(checkpoint, bw, mf)),
            ("prefill_graphs", lambda bw, bo, mf: prefill_graphs(checkpoint, bw, mf, pf_env)),
            ("causal_graphs", lambda bw, bo, mf: causal_graphs(checkpoint, bw, mf, causal_env)),
            ("attention_graphs", lambda bw, bo, mf: attention_graphs(bw, bo, max_workers=jobs)),
            ("lm_graphs", lambda bw, bo, mf: lm_graphs(checkpoint, model, owners, bw, bo, env)),
            ("shift_graphs", lambda bw, bo, mf: shift_graphs(
                checkpoint, model, owners, bw, bo, env,
                use_route_decode=use_route_decode, use_decode_conv=use_decode_conv,
            )),
            ("conv_graphs", lambda bw, bo, mf: conv_graphs(
                checkpoint, model, owners, bw, bo, env,
                use_bf16_mm=use_bf16_mm, use_prefill_conv=use_prefill_conv,
            )),
            ("layer_graphs", lambda bw, bo, mf: layer_graphs(
                checkpoint, model, owners, bw, bo, env, kind="mid",
                use_bf16_mm=use_bf16_mm, use_prefill_conv=use_prefill_conv,
            )),
            ("batch_graphs", lambda bw, bo, mf: batch_graphs(
                checkpoint, model, owners, bw, bo, env, segments, max_workers=jobs,
                use_route_decode=use_route_decode, use_decode_conv=use_decode_conv,
            )),
        ]
        plan.parallel(builders, work, manifest, jobs)
        out = dest / model.name
        merged, hashes, info = assemble(model, plan.parts, out)
        manifest.update(
            network_count=len(merged),
            decode_batches=list(BATCHES),
            cb_fa_batches=list(PACKED),
            cb_segment_batches=list(segments),
        )
        return volume.publish([embed], plan.profiles, hashes, info)


def main():
    import tpu_mlir  # noqa: F401
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Original AWQ checkpoint")
    parser.add_argument("--base", type=Path, required=True, help="204-network BF16 base volume")
    parser.add_argument("--output", type=Path, required=True, help="Upgraded volume directory")
    parser.add_argument("--scratch", type=Path, required=True, help="Temporary compiler scratch")
    parser.add_argument("--no-segments", action="store_true", help="Disable CB segment fusion")
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 4),
                        help="Maximum workers per compiler pool (1 for low scratch usage)")
    cv.add_core_argument(parser)
    args = parser.parse_args()
    with cv.target(args.num_core):
        print(upgrade(args.checkpoint, args.base, args.output, args.scratch,
                      segments=() if args.no_segments else BATCHES, jobs=args.jobs))


if __name__ == "__main__":
    main()
