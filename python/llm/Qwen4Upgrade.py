r"""Upgrade a shifted Qwen4-35B-A3B Tier-2 volume on CV84X6.

Regenerate commands for the 169-network model. The projections, expert
scales, HyperConnections and vision weights come from the original BModel.
Pass the matching Hugging Face checkpoint and the complete original volume
for either the main model or the huihui variant. Both inputs can be read-only.
An optional ple_trans_v1.bin is checked and copied without modification.

Run in the tpu-mlir:1.30.2-38 environment with this checkout's python/llm
and python directories on PYTHONPATH, ahead of the installed wheel.

    python3 -m llm.Qwen4Upgrade --checkpoint /hf --base /base \
        --output /build/volume --scratch /scratch --jobs 3

Use private SSD or RAM scratch and sufficient memory for model_tool to
combine the model. Intermediate graphs refer to the original coefficient
banks and cannot run independently. Load only the published volume with
a runtime supporting group-index gather and static widths 1 through 8.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

from llm import Qwen3_6MoeUpgrade as u
from llm import Qwen4BatchedPrefill as pf

HEAD = "qwen4_shift_head"
MIDDLE = "qwen4_shift_stage_"
TAIL = "qwen4_shift_tail"
SHIFT = [(HEAD, 3), *((MIDDLE + str(i), 4) for i in range(9)), (TAIL, 1)]
VISION = {"qwen4_vision_" + suffix for suffix in ("stem", "merger", *(str(i) for i in range(27)))}


def inventory(path, *, legacy=False):
    """No CPU or dynamic subnets. Preserve the original single-core ViT."""
    _, _, nets = u.q._cb_header(path)
    by_name = {net.Name().decode(): net for net in nets}
    if len(by_name) != len(nets):
        raise ValueError(f"Repeated network name in {path}")
    for name, net in by_name.items():
        if legacy and name == "qsa_select":
            continue
        if name in VISION:
            if net.AddrMode() != 2 or net.ParameterLength() != 1 or net.Parameter(0).CoreNum() != 1:
                raise ValueError(f"Invalid vision stage: {name}")
        else:
            u._static(net)
        for i in range(net.ParameterLength()):
            stage = net.Parameter(i)
            if stage.IsDynamic() or stage.CpuMemSize() or stage.SubNetLength() != 1 or stage.SubNet(
                    0).IsDynamic():
                raise ValueError(f"Nonstatic stage: {name}[{i}]")
    return by_name


def check_experts(model):
    """Validate the strides and zero points of all 40 layers, including aliases."""
    for name, layers in SHIFT:
        raw, layout = u.q._cb_owner(model, name)
        u._check_expert_layout(layout, len(raw), name, layers)
        for index in (3, 7, 11):
            label = f"tpu.Mlp.{index}".encode()
            spans = [(off, size) for key, off, size in layout if key == label]
            if len(spans) != layers or any(
                    size != 1 << 20 or off < 0 or off +
                    size > len(raw) or not (raw[off:off + size] == 0x88).all()
                    for off, size in spans):
                raise ValueError(f"Unsupported zero point layout: {name}/{label}")


def expert_graphs(work, manifest, env):
    """The group-128 expert layout and full-K MM2 are shared with Qwen3.6."""
    parts, profiles = [], {}
    for count in u.EXPERT_WIDTHS:
        name = "qwen4_pf_expert_mlp" + (f"_{count}x" if count != 1 else "")
        sizes = u._expert_lengths(count)
        stages = []
        for rows in sizes:
            sub = work / name / f"m{rows}"
            mlir = u._expert_mlir(name, count, rows)
            stages.append(u._custom_stage(sub, name, mlir, "moe_pf", 1 + 2 * count, 1, env))
            profiles[f"{name}/{rows}"] = u.compile_profile(sub)
        dest = u._combine(stages, work / (name + ".bmodel"))
        net = inventory(dest)[name]
        if net.ParameterLength() != len(sizes):
            raise ValueError(f"Missing stages in {name}")
        for i, rows in enumerate(sizes):
            p = net.Parameter(i)
            x = (8, [count, rows, 2048])
            bank = [(3, [517, 512, 1024]), (8, [25281, 8192])]
            if u._key(p) or u._io(p) != [x, *bank * count, x]:
                raise ValueError(f"Invalid {name} stage at {rows} rows")
        parts.append(dest)
        manifest[name.removeprefix("qwen4_pf_") + "_lens"] = sizes
    manifest.update(expert_mlp_packed_scales=False, expert_mlp_direct_views=True)
    return parts, profiles


def assemble(model, parts, out):
    old = inventory(model, legacy=True)
    additions = {}
    for path in parts:
        for name, net in inventory(path).items():
            if name in additions:
                raise ValueError(f"Duplicate replacement {name}")
            additions[name] = net
    if not additions:
        raise ValueError("Missing upgraded graphs")
    # Shifted Qwen4 does not run the dynamic HAU selector. Retain its
    # entire bank verbatim, owned by the static group-index gather.
    gather = additions.get("qwen4_qsa_kv_gather")
    retire = gather is not None and u._key(gather.Parameter(0)) == u._key(
        old["qsa_select"].Parameter(0))
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        base = Path(temp) / "base.bmodel"
        u._private_copy(model, base)
        if retire:
            u._strip_net_from_bmodel_inplace(base, "qsa_select")
        temporary = u._prepare_base(base, additions)
        u._combine([base, *parts], out)
        u.q._cb_references(out, restore=True)
        for name in temporary:
            u._strip_net_from_bmodel_inplace(out, name)
    merged = inventory(out, legacy=not retire)
    if merged.keys() != (old.keys() | additions.keys()) - ({"qsa_select"} if retire else set()):
        raise ValueError("Merged network inventory mismatch")
    for name, net in merged.items():
        src = additions.get(name, old.get(name))
        if net.ParameterLength() != src.ParameterLength():
            raise ValueError(f"Stage count changed in {name}")
        for i in range(net.ParameterLength()):
            after, before = net.Parameter(i), src.Parameter(i)
            if u._key(after) != u._key(before) or u._io(after) != u._io(before):
                raise ValueError(f"Bad stage mapping for {name}[{i}]")
            owner = "qsa_select" if retire and name == "qwen4_qsa_kv_gather" else name
            if owner in old and u._key(after) != u._key(old[owner].Parameter(0)):
                raise ValueError(f"Changed coefficient bank for {name}")
    hashes = u.coefficient_hashes(out)
    if hashes != u.coefficient_hashes(model):
        raise ValueError("Coefficient bytes changed")
    info = subprocess.check_output(["model_tool", "--info", out], text=True)
    u.q.verify_zero_host_mem(info)
    return merged, hashes, info


def kernel_env(work, kernels, base=None, *, plugins=()):
    """Build codegen plugins in private scratch, never in the installed wheel."""
    root = Path(os.environ["TPUC_ROOT"])
    project = Path(os.environ.get("PPL_PROJECT_ROOT", root / "cross_toolchains/ppl_compile"))
    headers = project / "deps/chip/tpub_9_3/TPU1686/kernel/include"
    repo = Path(__file__).resolve().parents[2]
    sources = [
        Path(__file__).with_name("ppl") /
        ("qwen36_" + key + ".cpp" if key in ("experts", "route", "dconv") else f"qwen4_{key}.cpp")
        for key in kernels
    ]
    work.mkdir(parents=True)
    lib = work / "libbackend_custom.so"
    subprocess.run(
        [
            "g++",
            "-O2",
            "-std=c++17",
            "-D__bm1684x2__",
            "-DSOPHON",
            "-shared",
            "-fPIC",
            "-I",
            repo / "include",
            "-I",
            headers,
            *sources,
            # A composite graph can require both a compiled PPL adapter
            # and plain GDMA codegen in the same dlopen symbol scope.
            *(["-Wl,--no-as-needed", *plugins] if plugins else []),
            "-L",
            root / "lib",
            "-lbackend_bm1684x2",
            "-o",
            lib,
        ],
        check=True,
    )
    (work / "libplugin_custom.so").symlink_to(lib.name)
    env = base.copy() if base else u._jit_environment(work)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(work), env.get("LD_LIBRARY_PATH"))))
    return env


def scatter_graph(work, batch, env):
    if batch not in range(5, 9):
        raise ValueError(f"Invalid packed width: {batch}")
    name = f"qwen4_cb_scatter_b{batch}"
    inputs = [("packed", f"tensor<{batch}x3072xbf16>")]
    outputs = [(f"{kind}{i}", f"tensor<1x{n}xbf16>")
               for kind, n in (("k", 512), ("v", 512), ("mixed", 2048)) for i in range(batch)]
    text = u._custom_mlir(name, "q4_scatter", inputs, outputs)
    sub = work / name
    dest = u._custom_stage(sub, name, text, "q4_scatter", 1, len(outputs), env)
    net = inventory(dest)[name]
    expected = [(8, [batch, 3072])] + [(8, [1, n]) for n in (512, 512, 2048) for _ in range(batch)]
    if u._io(net.Parameter(0)) != expected:
        raise ValueError(f"Unexpected output order in {name}")
    return dest, u.compile_profile(sub)


def gdn_mlir(length):
    """Keep the native C<=64 solve, all masks and both BF16 outputs."""
    if length not in (4, 16, 64, 256, 512, 1024, 2048):
        raise ValueError(f"Unsupported GDN tile {length}")
    c = min(64, length)
    names = ["q", "k", "v", "g", "beta", "r0", "tril_t", "tril_inc", "block_masks", "eye"]
    shapes = ([(1, length, 16, 128)] * 2 + [(1, length, 32, 128)] +
              [(1, length, 32)] * 2 + [(1, 32, 128, 128), (c, c), (1, 1, c, c),
                                       (c.bit_length() - 1, 1, c, c), (1, 1, c, c)])
    types = ["tensor<" + "x".join(map(str, shape)) + "xbf16>" for shape in shapes]
    return u._custom_mlir("qwen4_pf_gdn", "qwen4_gdn", list(zip(names, types)),
                          [("gdn.or_out", types[2]), ("gdn.Sout", types[5])])


def _ppl_env(work, source, adapter):
    root = Path(os.environ["TPUC_ROOT"])
    lib = u._build_kernel(work, source, source.stem, adapter=adapter)
    env = u._jit_environment(lib.parent)
    env["LD_PRELOAD"] = f"{lib}:{root}/lib/libppl_host.so"
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(work), env.get("LD_LIBRARY_PATH"))))
    return env


def gdn_graphs(work, manifest):
    """The short GDN graphs use C=L. Long graphs keep C=64."""
    name = "qwen4_pf_gdn"
    sizes = [4, 16, 64, 256, 512, 1024, 2048]
    profiles, stages = {}, []
    folder = Path(__file__).with_name("ppl")
    env = _ppl_env(work / "kernel", folder / "qwen4_gdn.pl", folder / "qwen4_gdn.cpp")
    for length in sizes:
        sub = work / name / f"n{length}"
        stages.append(u._custom_stage(sub, name, gdn_mlir(length), "qwen4_gdn", 10, 2, env))
        profiles[f"{name}/{length}"] = u.compile_profile(sub)
    path = u._combine(stages, work / (name + ".bmodel"))
    net = inventory(path)[name]
    if net.ParameterLength() != len(sizes):
        raise ValueError("Missing GDN stages")
    for i, n in enumerate(sizes):
        stage = net.Parameter(i)
        c = min(n, 64)
        q = (8, [1, n, 16, 128])
        v = (8, [1, n, 32, 128])
        g = (8, [1, n, 32])
        state = (8, [1, 32, 128, 128])
        mask = (8, [1, 1, c, c])
        if u._key(stage) or u._io(stage) != [
                q,
                q,
                v,
                g,
                g,
                state,
            (8, [c, c]),
                mask,
            (8, [c.bit_length() - 1, 1, c, c]),
                mask,
                v,
                state,
        ]:
            raise ValueError(f"Invalid Qwen4 GDN state/mask layout at {n}")
    manifest["gdn_lens"] = sizes
    return [path], profiles


def pair_graphs(model, work):
    """Run two independent dense decode lanes on four cores.

    Keep the stock single-query kernel and its window-specific K tiling.
    Only change the core index used to select a head within the lane.
    """
    folder = Path(__file__).with_name("ppl")
    template = Path(__file__).resolve().parents[2] / "lib/PplBackend/src/fattention_decode.pl"
    code = template.read_text().split("__KERNEL__", 1)[0]
    marker = "int core_index = get_core_index();"
    if code.count(marker) != 1 or code.count("get_core_index()") != 1:
        raise ValueError("Unsupported decode attention core mapping")
    source = work / "qwen4_pair.pl"
    source.write_text(
        code.replace(marker, "int core_index = get_core_index() % 2;") +
        (folder / source.name).read_text())
    env = _ppl_env(work / "kernel", source, folder / "qwen4_pair.cpp")
    name = "qwen4_pair_fa"
    paths, profiles = [], {}
    for n in (64, 128, 512, 2304):
        # A different compiler using a different single-query reduction
        # must not silently pick up this specialization.
        base = f"qwen4_cb_fa_{n}"
        original = work / f"original{n}"
        original.mkdir()
        mlir = original / "fa.mlir"
        mlir.write_text(pf.render_decode_fa(n, "bm1684x2"))
        ref = original / "fa.bmodel"
        pf._compile_tpu_io_tag_bmodel(mlir, ref, original)
        if command_hashes(model, {base}) != command_hashes(ref, {base}):
            raise ValueError(f"Different FA reduction at window {n}")
        shapes = [("q", "1x1x16x256"), ("k", f"1x{n}x2x256"), ("v", f"1x{n}x2x256"),
                  ("mask", f"1x1x1x{n}")]
        inputs = [(f"{arg}{i}", f"tensor<{shape}xbf16>") for i in range(2) for arg, shape in shapes]
        outputs = [(f"y{i}", "tensor<1x1x4096xbf16>") for i in range(2)]
        sub = work / f"n{n}"
        mlir = u._custom_mlir(name, "qwen4_pair", inputs, outputs)
        path = u._custom_stage(sub, name, mlir, "qwen4_pair", 8, 2, env)
        expected = u._io(inventory(ref)[base].Parameter(0))
        if u._io(inventory(path)[name].Parameter(0)) != expected[:4] * 2 + expected[4:] * 2:
            raise ValueError(f"Invalid paired FA tensor order at {n}")
        paths.append(path)
        profiles[f"{name}/{n}"] = u.compile_profile(sub)
    dense = u._combine(paths, work / (name + ".bmodel"))
    env = kernel_env(work / "plugin", ("gather", ),
                     env,
                     plugins=[work / "kernel/libbackend_custom.so"])
    name = "qwen4_pair_qsa_fa"
    paths = []
    for groups in pf.DEFAULT_QSA_KV_GATHER_ARCH_GROUPS:
        sub = work / f"sparse{groups}"
        path = _pair_window_stage(sub, name, groups, env)
        expected = [
            (8, [1, 1, 16, 256]),
            (8, [groups, 2048]),
            (8, [groups, 2048]),
            (8, [1, 1, 1, 2304]),
            (6, [513]),
        ] * 2 + [(8, [1, 1, 4096])] * 2
        if u._io(inventory(path)[name].Parameter(0)) != expected:
            raise ValueError(f"Unexpected paired archive layout for {groups}")
        profiles[f"{name}/{groups}"] = u.compile_profile(sub)
        paths.append(path)
    return [dense, u._combine(paths, work / (name + ".bmodel"))], profiles


def pair_window_mlir(name, groups):
    """Gather two independently selected windows before the same paired FA."""
    if groups not in pf.DEFAULT_QSA_KV_GATHER_ARCH_GROUPS:
        raise ValueError("Unsupported paired archive capacity")
    arch = f"tensor<{groups}x2048xbf16>"
    win = "tensor<1x2304x2x256xbf16>"
    index = "tensor<513xsi32>"
    lane = [
        ("q", "tensor<1x1x16x256xbf16>"),
        ("k", arch),
        ("v", arch),
        ("mask", "tensor<1x1x1x2304xbf16>"),
        ("idx", index),
    ]
    inputs = [(f"{arg}{j}", t) for j in range(2) for arg, t in lane]
    outputs = [(f"y{i}", "tensor<1x1x4096xbf16>") for i in range(2)]
    prefix, call = u._custom_mlir(name, "qwen4_pair", inputs, outputs).split("    %ret:2 = ")
    for j in range(2):
        prefix += (
            f'    %kv{j}:2 = "tpu.Custom"(%k{j}, %v{j}, %idx{j}, %none) {{name = "q4_gather", params = []}} '
            f': ({arch}, {arch}, {index}, none) -> ({win}, {win}) loc(fused["kw{j}", "vw{j}"])\n')
        call = call.replace(f"%k{j}, %v{j}", f"%kv{j}#0, %kv{j}#1").replace(f"%idx{j}, ", "")
    return prefix + "    %ret:2 = " + call.replace(arch, win).replace(f"{index}, ", "")


def _check_pair_storage(text, calls):
    """Prove the two K/V windows are disjoint and inside device scratch."""
    addr = re.search(r"module.neuron_addr = (\d+)", text)
    size = re.search(r"module.neuron_size = (\d+)", text)
    if not addr or not size or int(addr[1]) >> 40 != 2:
        raise ValueError("Expected paired FA device scratch")
    window = 2304 * 2 * 256 * 2
    spec = r"tensor<1x2304x2x256xbf16, (\d+) : i64>"
    destinations = [int(n) for op in calls[:2] for n in re.findall(spec, op)]
    if len(destinations) != 4 or len(set(destinations)) != 4 or destinations != list(
            map(int, re.findall(spec, calls[2]))):
        raise ValueError("Paired FA must consume four distinct K/V windows in lane order")
    end = int(addr[1])
    for start in sorted(destinations):
        if start < end or start % 64:
            raise ValueError("Overlapping or unaligned K/V windows")
        end = start + window
    if end > int(addr[1]) + int(size[1]):
        raise ValueError("K/V window exceeds its device allocation")


def _pair_window_stage(sub, name, groups, env):
    text = _allocate_custom(sub, pair_window_mlir(name, groups), env)
    calls = [line for line in text.splitlines() if '"tpu.Custom"' in line]
    kernels = [("q4_gather", 3), ("q4_gather", 3), ("qwen4_pair", 8)]
    if len(calls) != len(kernels):
        raise ValueError("Missing QSA window or paired FA")
    _check_pair_storage(text, calls)
    for j, (line, (kernel, arity)) in enumerate(zip(calls, kernels)):
        text = text.replace(line, u._custom_parallel(line, kernel, arity, 2, f"lane{j}_"))
    path = _codegen_custom(sub, name, text, env, window=True)
    u._check_calls(sub, "q4_gather", 8)
    u._check_calls(sub, "qwen4_pair", 4)
    return path


def _selector_table(model, owner, work):
    """Move the legacy HAU selector's constant bank without executing HAU.

    The shifted pipeline selects group indices in the engine. Preserve the
    index table and both padded constants as weight locations of its static
    KV gather, with exactly the original CheckCode, offsets and binary bytes.
    """
    import numpy as np

    raw, layout = u.q._cb_owner(model, "qsa_select")
    if len(raw) != 139264 or layout != [
        (b"tpu.Add.1", 0, 4096),
        (b"tpu.Compare.0", 4096, 131072),
        (b"tpu.Add.1", 135168, 4096),
    ]:
        raise ValueError("Unsupported QSA selector coefficient table")
    addr = owner.Parameter(0).CoeffMem().Address()
    ops, arrays = [], {}
    for i, ((label, offset, _), dims) in enumerate(zip(layout, [(3, ), (32768, ), (1, 4)])):
        key = f"qsa_index_table_{i}"
        shape = "x".join(map(str, dims))
        arrays[key] = np.ndarray(dims, dtype=np.float32, buffer=raw, offset=offset)
        ops.append(f'      %table{i} = "top.Weight"() {{allow_split = {[1] * len(dims)}, '
                   f'path = "{label.decode()}"}} : () -> tensor<{shape}xf32, '
                   f'{addr + offset} : i64> loc("{key}")')
    dest = work / "qsa.npz"
    np.savez(dest, **arrays)
    return dest, "\n".join(ops) + "\n"


def _allocate_custom(sub, text, env):
    sub.mkdir(parents=True)
    (sub / "custom.mlir").write_text(text)
    subprocess.run(
        [
            "tpuc-opt",
            "custom.mlir",
            "--mlir-disable-threading",
            "--dev-parallel",
            "--subnet-divide=dynamic=False",
            "--op-reorder",
            "--topo-sort",
            "--affine-opt",
            "--core-parallel",
            "--address-assign",
            "-o",
            "final.mlir",
        ],
        check=True,
        cwd=sub,
        env=env,
        timeout=180,
    )
    return (sub / "final.mlir").read_text()


def _codegen_custom(sub, name, text, env, *, window=False):
    (sub / "parallel.mlir").write_text(text)
    out = sub / (name + ".bmodel")
    # Use the same codegen flags as the unmodified FA and shifted
    # consumers for composite IO_TAG graphs. Check the actual window
    # mapping before codegen, not just graph input/output dimensions.
    flags = " gdma_check=False rvti=False" if window else ""
    subprocess.run(
        [
            "tpuc-opt",
            "parallel.mlir",
            f"--codegen=model_file={out.name} embed_debug_info=False{flags}",
            "-o",
            "/dev/null",
        ],
        cwd=sub,
        env=env,
        check=True,
        timeout=180,
    )
    return out


def _gather_stage(sub, name, text, table, env):
    """Insert the fixed-address table after address assignment, before codegen."""
    text = u._custom_parallel(_allocate_custom(sub, text, env), "q4_gather", 3, 2)
    weights, ops = table
    (sub / weights.name).symlink_to(weights)
    text, n = re.subn(r'module.weight_file = "[^"]*"', 'module.weight_file = "qsa.npz"', text)
    start = re.search(r"func\.func @subfunc_0[^\n]+\{\n", text)
    if n != 1 or not start or text.count("module.coeff_size = 0 ") != 1:
        raise ValueError("Unexpected QSA gather MLIR")
    text = text[:start.end()] + ops + text[start.end():]
    text = text.replace("module.coeff_size = 0 ", "module.coeff_size = 139264 ")
    out = _codegen_custom(sub, name, text, env)
    u._check_calls(sub, "q4_gather", 4)
    return out


def gather_graph(model, owner, work, manifest, env):
    name = "qwen4_qsa_kv_gather"
    work.mkdir(parents=True)
    table = _selector_table(model, owner, work)
    profiles, stages = {}, []
    for groups in manifest["qsa_kv_gather_arch_groups"]:
        for count in manifest["qsa_kv_gather_counts"]:
            inputs = [(kind, f"tensor<{groups}x2048xbf16>") for kind in ("k_arch", "v_arch")]
            inputs.append(("idx", f"tensor<{count}xsi32>"))
            outputs = [(kind, f"tensor<{count}x2048xbf16>") for kind in ("k_sel", "v_sel")]
            sub = work / name / f"g{groups}_n{count}"
            text = u._custom_mlir(name, "q4_gather", inputs, outputs)
            stage = _gather_stage(sub, name, text, table, env)
            net = inventory(stage)[name]
            _check_owner(net, owner)
            if u._io(net.Parameter(0)) != [(8, [groups, 2048])] * 2 + [(6, [count])
                                                                       ] + [(8, [count, 2048])] * 2:
                raise ValueError(f"Invalid KV gather layout {groups}/{count}")
            stages.append(stage)
            profiles[f"{name}/{groups}/{count}"] = u.compile_profile(sub)
    path = u._combine(stages, work / (name + ".bmodel"))
    if inventory(path)[name].ParameterLength() != len(stages):
        raise ValueError("Missing QSA gather stages")
    u.q._cb_references(path, restore=False)
    manifest["qsa_select_layout"] = "group_index_v1"
    return [path], profiles


def stage_aliases(owners, name):
    """Only share the middle seven identical four-layer command layouts."""
    if name != MIDDLE + "1":
        return [name]
    aliases = [MIDDLE + str(i) for i in range(1, 8)]
    first = owners[name]
    for alias in aliases[1:]:
        other = owners[alias]
        if (u._layout(other) != u._layout(first) or u._commands(other) != u._commands(first)
                or other.ParameterLength() != first.ParameterLength()):
            raise ValueError(f"Different shift layout at {alias}")
        for i in range(first.ParameterLength()):
            if u._io(first.Parameter(i)) != u._io(other.Parameter(i)):
                raise ValueError(f"Different shift I/O at {alias}/{i}")
    return aliases


def _template(final, model, name, owner):
    """Rebind by SHA-256 including padding. Keep original location labels.

    Fused convolution taps are operands of Custom instead of Mul. The
    compiler labels locations by consumer, so restore their original names
    after the byte match, before emitting the physical coefficient table.
    """
    result = u.q._cb_template(final, model, 0, len(u._layout(owner)), network=name)
    text, _, _, _, slots, _, refs = result
    lines = pf.parse_final_mlir_weights(text)[-1]
    for key, (index, _, _, _) in slots.items():
        line = lines[key][0]
        tag = refs[index][0].decode()
        updated, n = re.subn(r'path = "[^"]+"', f'path = "{tag}"', line)
        if n != 1:
            raise ValueError(f"Missing weight path for {key}")
        if updated != line:
            text = text.replace(line, updated)
    return (text, *result[1:])


def _check_owner(net, owner):
    """The weight declaration order can change but the offsets must not."""
    original, current = u._layout(owner), u._layout(net)
    if sorted(original) != sorted(current) or u._key(net.Parameter(0)) != u._key(
            owner.Parameter(0)):
        raise ValueError(f"Weight table differs: {net.Name()}")
    # The runtime enumerates these six labels in layer order.
    for key in u.ROUTED:
        if [x for x in original if x[0] == key] != [x for x in current if x[0] == key]:
            raise ValueError(f"Expert order differs: {net.Name()}/{key}")


def _owner_npz(text, model, name, dest):
    """For lifted static widths use the original, already packed bytes."""
    import numpy as np

    base, size, _, _, weights, _ = pf.parse_final_mlir_weights(text)
    raw, layout = u.q._cb_owner(model, name)
    if len(raw) != size or len(weights) != len(layout):
        raise ValueError(f"Invalid weight table for {name}")
    arrays = {}
    limits = {offset: length for _, offset, length in layout}
    for key, (shape, addr) in weights.items():
        *dims, dtype = shape.split("x")
        offset = addr - base
        view = np.ndarray(tuple(map(int, dims)),
                          dtype={
                              "ui8": "u1",
                              "bf16": "u2"
                          }[dtype],
                          buffer=raw,
                          offset=offset)
        if offset not in limits or view.nbytes > limits.pop(offset):
            raise ValueError(f"Invalid weight span for {key}")
        arrays[key] = view
    if limits:
        raise ValueError(f"Unreferenced spans in {name}")
    np.savez(dest, **arrays)


def _batch_name(name, width):
    return name if width == 1 else "qwen4_cb_" + name[6:] + f"_b{width}"


def _batch_stage(sub, name, width, text, weights, env):
    sub.mkdir()
    batched = pf.render_shift_batch(text, width)
    batched = batched.replace('module.weight_file = "owner.npz"',
                              f'module.weight_file = "{weights.resolve()}"')
    (sub / "batch.mlir").write_text(batched)
    dest = sub / (_batch_name(name, width) + ".bmodel")
    subprocess.run(
        [
            "tpuc-opt",
            "batch.mlir",
            "--mlir-disable-threading",
            (f"--codegen=model_file={dest.name} embed_debug_info=False "
             "model_version=latest bmodel_only=False gdma_check=False rvti=False"),
            "-o",
            "/dev/null",
        ],
        cwd=sub,
        check=True,
        env=env,
    )
    for kernel in ("conv_decode", "route_decode"):
        u._check_calls(sub, kernel, batched.count(f'name = "{kernel}"'))
    u._check_calls(sub, "qwen36_router", batched.count('"tpu.TopK"'))
    return dest


def _build_shift(checkpoint, root, name):
    opts = {
        "chip": "bm1684x2",
        "only_mlir": True,
        "prefill_lens": (),
        "router_topk": u.static_router
    }
    if name == TAIL:
        pf.build_shift_tail(checkpoint, root, **opts)
    elif name == HEAD:
        pf.build_shift_head(checkpoint, root, decode_conv=u.decode_conv, **opts)
    else:
        pf.build_shift_stage(int(name[len(MIDDLE):]),
                             checkpoint,
                             root,
                             decode_conv=u.decode_conv,
                             **opts)
    return root / name[6:]


def _window_name(name):
    if name == "qwen4_cb_fa_2304":
        return "qwen4_qsa_fa"
    if name != TAIL and not name.startswith(MIDDLE):
        raise ValueError(f"Unexpected sparse window consumer {name}")
    return name.replace("shift_", "qsa_shift_")


def join_window(text, groups, name):
    """Gather 513 four-token groups into a private 2304-token window.

    Leave the native FAttention op, tiling, mask and all HC/GDN views in
    place. The additional index uses the last IO_TAG. The K/V temporaries
    live after the original scratch region and are fully written, including
    the masked tail, before the first read.
    """
    if groups not in pf.DEFAULT_QSA_KV_GATHER_ARCH_GROUPS:
        raise ValueError("Unsupported QSA archive capacity")
    kv = 1 if name == "qwen4_cb_fa_2304" else 3
    addr = int(re.search(r"module.neuron_addr = (\d+)", text)[1])
    size = int(re.search(r"module.neuron_size = (\d+)", text)[1])
    window = 2304 * 2 * 256 * 2
    index_tag = 29 << 40
    if addr >> 40 != 2 or size % 64 or str(index_tag) in text:
        raise ValueError("Unexpected QSA IO or neuron addresses")
    text = text.replace(f"module.neuron_size = {size} ",
                        f"module.neuron_size = {size + 2 * window} ")
    text = text.replace("@" + name, "@" + _window_name(name))
    pos = re.search(r"module.inputs = \[[^\]]+\]", text).end() - 1
    text = text[:pos] + ', "index"' + text[pos:]
    typ = f"tensor<513xsi32, {index_tag} : i64>"
    simple = "tensor<513xsi32>"
    lines = text.splitlines()
    (call, ) = (line for line in lines if '"tpu.FAttention"' in line)
    args = re.search(r'"tpu.FAttention"\((.+)\) \{batch', call)[1].split(", ")
    orig = re.findall(r"tensor<1x2304x2x256xbf16, \d+ : i64>", call)
    if args[1:3] != [f"%arg{kv}", f"%arg{kv + 1}"] or len(orig) != 2 or "mk = 2304 :" not in call:
        raise ValueError(f"Unexpected KV operands in {name}")
    arch = [t.replace("1x2304x2x256", f"{groups}x2048") for t in orig]
    dest = [f"tensor<1x2304x2x256xbf16, {addr + size + i * window} : i64>" for i in range(2)]
    unused = "%" + str(1 + max(map(int, re.findall(r"%(\d+)", text))))
    custom = (f'      {unused}:2 = "tpu.Custom"({args[1]}, {args[2]}, %index, {args[-1]}) '
              f'{{name = "q4_gather", params = []}} : ({arch[0]}, {arch[1]}, {typ}, none) -> '
              f'({dest[0]}, {dest[1]}) loc("qsa_window")')
    insert = u._custom_parallel(custom, "q4_gather", 3, 2, "kv")
    fa = call
    for i in range(2):
        fa = fa.replace(orig[i], dest[i]).replace(args[1 + i] + ",", f"{unused}#{i},")
    out = []
    for line in lines:
        if line == call:
            out.extend((insert, fa))
            continue
        if "func.func @main(" in line:
            line = line.replace(") -> ", f", %index: {simple} loc(unknown)) -> ")
        if " = call @subfunc_0(" in line:
            out.append(
                f'      %idx = "top.Input"(%index) {{do_preprocess = false}} : ({simple}) -> {typ} loc("index")'
            )
            line = line.replace(") : (", ", %idx) : (").replace(") -> ", f", {typ}) -> ")
        if "func.func @subfunc_0(" in line:
            line = line.replace(") -> ", f', %index: {typ} loc("index")) -> ')
        out.append(line.replace("1x2304x2x256", f"{groups}x2048"))
    return "\n".join(out) + "\n"


def window_graphs(model, owners, name, text, work, out, env):
    """One sparse shape per supported physical archive, even for mixed CB."""
    work.mkdir(parents=True)
    cb = name == "qwen4_cb_fa_2304"
    if not cb:
        weights = work / "owner.npz"
        _owner_npz(text, model, name, weights)
        text = text.replace('module.weight_file = "owner.npz"', f'module.weight_file = "{weights}"')
    parts, profiles = [], {}
    aliases = stage_aliases(owners, name)
    for groups in pf.DEFAULT_QSA_KV_GATHER_ARCH_GROUPS:
        sub = work / str(groups)
        sub.mkdir()
        mlir = join_window(text, groups, name)
        (sub / "window.mlir").write_text(mlir)
        dest = sub / (_window_name(name) + ".bmodel")
        subprocess.run(
            [
                "tpuc-opt",
                "window.mlir",
                "--mlir-disable-threading",
                (f"--codegen=model_file={dest.name} embed_debug_info=False model_version=latest "
                 "bmodel_only=False gdma_check=False rvti=False"),
                "-o",
                "/dev/null",
            ],
            cwd=sub,
            check=True,
            env=env,
        )
        for kernel in ("q4_gather", "conv_decode", "route_decode"):
            u._check_calls(sub, kernel, mlir.count(f'name = "{kernel}"'))
        u._check_calls(sub, "qwen36_router", mlir.count('"tpu.TopK"'))
        net = inventory(dest)[dest.stem]
        old = owners[name].Parameter(0 if cb else 3)
        expected = u._io(old)
        kv = 1 if cb else 3
        expected[kv:kv + 2] = [(8, [groups, 2048])] * 2
        expected.insert(old.InputTensorLength(), (6, [513]))
        if u._io(net.Parameter(0)) != expected:
            raise ValueError(f"Unexpected sparse window layout in {name}/{groups}")
        if not cb:
            _check_owner(net, owners[name])
        stats = u.compile_profile(sub)
        for alias in aliases:
            label = _window_name(alias)
            profiles[f"{label}/{groups}"] = stats
            result = out / f"{label}_{groups}.thin"
            if cb:
                dest.rename(result)
            else:
                u.detach(dest, result, owners[alias], label)
            parts.append(result)
        shutil.rmtree(sub)
    shutil.rmtree(work)
    return parts, profiles


def shift_graphs(checkpoint, model, owners, name, root, out, env):
    """Only B=1 reads KV directly. CB uses the external, unchanged FA graphs."""
    folder = _build_shift(checkpoint, root, name)
    aliases = stage_aliases(owners, name)
    variants = ["dec"] if name == HEAD else ["w64", "w128", "w512", "w2304"]
    profiles, parts = {}, []
    owner = owners[name]
    for index, variant in enumerate(variants):
        sub = folder / variant
        print("Shift", name, variant, flush=True)
        final = u.q._run_tpuc_w4bf16(sub, name, folder / "q.txt", "bm1684x2", lower_env=env)
        if name != TAIL:
            final.write_text(u._parallel_convs(final.read_text(), 3))
        template = _template(final, model, name, owner)
        single = u.codegen(template, model, 0, name, sub / "out", name, env)
        text = (single.parent / "owner.mlir").read_text()
        if variant == "w2304":
            graphs, timing = window_graphs(model, owners, name, text, sub / "sparse", out, env)
            parts.extend(graphs)
            profiles.update(timing)
        weights = sub / "lift.npz"
        for width in range(1, 9 if index == 0 else 2):
            if width == 2:
                _owner_npz(text, model, name, weights)
            path = single if width == 1 else _batch_stage(sub / f"b{width}", name, width, text,
                                                          weights, env)
            label = _batch_name(name, width)
            net = inventory(path)[label]
            _check_owner(net, owner)
            if label in owners and u._io(net.Parameter(0)) != u._io(owners[label].Parameter(index)):
                raise ValueError(f"Different static I/O at {label}/{variant}")
            stats = u.compile_profile(path.parent)
            for alias in aliases:
                target = _batch_name(alias, width)
                sparse = out / (target + "_" + variant + ".thin")
                parts.append(u.detach(path, sparse, owners[alias], target))
                profiles[target + "/" + variant] = stats
            path.unlink()
            if width > 1:
                shutil.rmtree(path.parent)
        shutil.rmtree(sub)
    shutil.rmtree(folder)
    return parts, profiles


def row_graphs(checkpoint, work, manifest):
    """Keep the 2048-row source. Limit each static destination to one bank."""
    sizes = [128, 256, 384, 512, 768, *range(1024, 8193, 512)]
    path = pf.build_pf_row_gather(checkpoint, work, lens=sizes, src_rows=2048, chip="bm1684x2")
    name = "qwen4_pf_row_gather"
    net = inventory(path)[name]
    if net.ParameterLength() != len(sizes):
        raise ValueError("Missing expert row-gather stages")
    profiles = {}
    for i, rows in enumerate(sizes):
        stage = net.Parameter(i)
        if u._key(stage) or u._io(stage) != [(8, [2048, 2048]), (6, [rows]), (8, [rows, 2048])]:
            raise ValueError(f"Different row gather at {rows}")
        profiles[f"{name}/{rows}"] = u.compile_profile(work / "pf_row_gather" / f"r{rows}")
    manifest["pf_row_gather_lens"] = sizes
    return [path], profiles


def prefill_conv(m, prefix, projection, history, length):
    Location, loc, _, top, _, _ = u.q._mlir_env()
    from mlir.ir import ArrayAttr

    taps = [m.create_weight_op(f"{prefix}conv1d_k{i}.weight", [1, 1, 8192]) for i in range(4)]
    shapes = [[1, length, 16, 128]] * 2 + [[1, length, 32, 128], [1, 4, 8192]]
    return top.CustomOp(
        [m.get_tensor_type(sh) for sh in shapes],
        [projection, history, *taps],
        name="q4_conv",
        params=ArrayAttr.get([]),
        loc=Location.fused([loc(prefix + k) for k in ("qr", "kr", "vr", "conv_out")]),
        ip=m.insert_point,
    ).outputs


def dense_projections(text, length, kind):
    """Replace only the large group-128 W4 projections with full-K MM2."""
    if length < (512 if kind == "pre" else 256):
        return text
    count = 0
    for line in text.splitlines():
        if '"tpu.A16MatMul"' not in line:
            continue
        match = re.fullmatch(
            r'      (%\d+) = "tpu.A16MatMul"\((.+?)\) '
            r'\{dq_type = "NONE", multicore = true, q_group_size = 128 : i64, '
            r"sign = true, w_transpose = true, weight_bits = 4 : i64\} : "
            r"\((.+?), none, none\) -> (tensor<[^>]+>) (loc\(.+\))",
            line,
        )
        if not match:
            continue
        name, args, sig, out, loc = match.groups()
        x, w, sc, a, b = args.split(", ")
        shapes = [t.split(",")[0] for t in re.findall(r"tensor<[^>]+>", sig) + [out]]
        for k, n in [(2048, 8192), (2048, 4096)] if kind == "pre" else [(4096, 2048)]:
            if shapes == [
                    f"tensor<1x{length}x{k}xbf16",
                    f"tensor<{n}x{k // 2}xui8",
                    f"tensor<16x{n // 16}x{k // 64}xbf16",
                    f"tensor<1x{length}x{n}xbf16",
            ]:
                if a != b:
                    raise ValueError("unexpected bias")
                call = (f'      {name} = "tpu.Custom"({x}, {w}, {sc}, {a}) '
                        f'{{name = "q4_dense", params = []}} : ({sig}, none) -> {out} {loc}')
                text = text.replace(line, u._custom_parallel(call, "q4_dense", 3, 1,
                                                             f"proj{count}_"))
                count += 1
    if not count:
        raise ValueError("no compatible projection")
    return text


def pf_layers(name):
    """The shift boundary separates attention pre from attention mid."""
    if name == HEAD:
        return [(0, "linear"), (1, "linear"), (2, "linear"), (3, "pre")]
    if name == TAIL:
        return [(39, "mid")]
    first = 3 + 4 * int(name[len(MIDDLE):])
    return [(first, "mid"), *((first + i, "linear") for i in range(1, 4)), (first + 4, "pre")]


def prefill_graphs(checkpoint, model, owners, name, root, out, env):
    """Compile each projection against the same bank as its shifted decode."""
    import numpy as np

    from llm.Qwen4AuxGraphs import SafetensorsReader

    cfg = json.loads((checkpoint / "config.json").read_text())
    reader = SafetensorsReader(checkpoint)
    profiles, parts = {}, []
    aliases = stage_aliases(owners, name)
    lengths = (4, 16, 64, 256, 512, 1024, 2048)
    for lid, mode in pf_layers(name):
        wd, qtable = {}, []
        folder = root / f"L{lid}"
        folder.mkdir()
        emit = {
            "linear": pf._build_and_fold_lin_prefill,
            "mid": pf._build_and_fold_attn_mid_prefill,
            "pre": pf._build_and_fold_attn_pre_prefill,
        }[mode]
        args = (wd, qtable, reader, lid, cfg)
        hc8 = (lid // 4) in (0, 9)
        opts = {}
        if mode == "pre":
            pf._add_attn_pre_weights(*args, w8hc=hc8)
        else:
            opts["router_topk"] = u.static_router
            if mode == "linear":
                opts["prefill_conv"] = prefill_conv
                pf._add_lin_layer_batched_weights(*args, 16, w8hc=hc8)
            else:
                pf._add_attn_post_weights(*args, 16, w8hc=hc8)
        np.savez(folder / "w.npz", **{k: v for k, v in wd.items() if "exp_s" not in k})
        wd.clear()
        qt = folder / "q.txt"
        qt.write_text("".join(qtable))
        emit(lid, folder, qt, None, None, None, cfg, lengths, "bm1684x2", True, [], **opts)
        for phase in ("pre", "mid") if mode == "linear" else (mode, ):
            label = f"qwen4_pf_L{lid}_{phase}"
            # Reserve two digits even for L7..9 so the detached graphs can
            # be renamed for L11..33 without changing FlatBuffer offsets.
            padded = f"qwen4_pf_L{lid:02d}_{phase}"
            print("Prefill", label, flush=True)
            for index, length in enumerate(lengths):
                sub = folder / f"pf_L{lid}_{phase}_n{length}"
                final = u.q._run_tpuc_w4bf16(sub, label, qt, "bm1684x2", lower_env=env)
                text = final.read_text().replace("@" + label + " ", "@" + padded + " ")
                if mode == "linear" and phase == "pre":
                    text = u._custom_parallel(text, "q4_conv", 6, 4)
                text = dense_projections(text, length, phase)
                final.write_text(text)
                template = _template(final, model, name, owners[name])
                path = u.q._cb_codegen(template,
                                       model,
                                       0,
                                       padded,
                                       sub / "out",
                                       network=name,
                                       codegen_env=env)
                if phase == "mid":
                    u._check_calls(path.parent, "qwen36_router", 1)
                for kernel in ("q4_conv", "q4_dense"):
                    u._check_calls(path.parent, kernel, text.count(f'name = "{kernel}"'))
                net = inventory(path)[padded]
                _check_owner(net, owners[name])
                stats = u.compile_profile(path.parent)
                for i, alias in enumerate(aliases):
                    target = f"qwen4_pf_L{lid + 4 * i}_{phase}"
                    old = owners[target].Parameter(index)
                    if u._key(old) != u._key(owners[alias].Parameter(0)) or u._io(
                            net.Parameter(0)) != u._io(old):
                        raise ValueError(f"Bad PF interface or owner at {target}/{length}")
                    parts.append(
                        u.detach(path, out / f"{target}_{length}.thin", owners[alias], target))
                    profiles[f"{target}/{length}"] = stats
                shutil.rmtree(sub)
        shutil.rmtree(folder)
    return parts, profiles


def lm_graphs(checkpoint, work, owner):
    """Extra static widths share all 248320 rows of the original BF16 head."""
    from llm import Qwen4Fused4Core as fused

    work.mkdir(parents=True)
    paths, profiles = [], {}
    for b in (3, 5, 6, 7, 8):
        print(f"BF16 lm_head B={b}", flush=True)
        path = fused.build_lm_head(checkpoint, work, chip="bm1684x2", batch=b)
        name = _batch_name("qwen4_lm_head", b)
        net = inventory(path)[name]
        _check_owner(net, owner)
        expected = [(8, [1, b, 8192])] + [(8, [b, 62080])] * 4 + [(0, [b, 4]), (6, [b, 4])]
        if net.ParameterLength() != 1 or u._io(net.Parameter(0)) != expected:
            raise ValueError(f"Incorrect BF16 logits shape for {name}")
        profiles[name] = u.compile_profile(work / name[6:])
        paths.append(u.detach(path, work / (name + ".thin"), owner, name))
        path.unlink()
        shutil.rmtree(work / name[6:])
    return paths, profiles


def _check_fields(label, actual, required):
    for key, expected in required.items():
        if type(actual.get(key)) is not type(expected) or actual[key] != expected:
            raise ValueError(f"Unsupported {label} field {key}: expected {expected!r}")


def _check_base(manifest, cfg):
    """Only accept the original shifted, BF16-logit, Tier-2 Qwen4 ABI."""
    filename = manifest.get("model")
    if not isinstance(filename,
                      str) or Path(filename).name != filename or not filename.endswith(".bmodel"):
        raise ValueError("Expected one local BModel filename")
    _check_fields(
        "volume",
        manifest,
        {
            "capacity": 131072,
            "network_count": 169,
            "shift_stage": True,
            "batched_prefill": True,
            "embed_layout": "cpu_bf16",
            "embed_file": "embed_bf16.bin",
            "ple_layout": "cpu_w4",
            "ple_file": "ple_w4.bin",
            "lm_head_quantize": "BF16",
            "lm_head_argmax": True,
            "logits_slab": 62080,
            "rope_layout": "cpu",
            "conv_layout": "1x4x8192",
            "decode_batches": [1, 2, 4],
            "windows": [64, 128, 512, 2304],
            "moe_mode": "a16_expert_mlp",
            "expert_mlp_packed_scales": True,
            "prefill_lens": [4, 16, 64, 256, 512, 1024, 2048],
            "gdn_lens": [4, 16, 64, 256, 512, 1024],
            "qsa_bf16_io": True,
            "qsa_score_bf16_out": True,
            "qsa_group_q1_stage": True,
            "qsa_kv_gather": True,
            "qsa_kv_gather_arch_groups": [2048, 4096, 8192, 16384, 32768],
            "qsa_kv_gather_counts": [4, 8, 16, 32, 64, 513, 576],
        },
    )
    _check_fields("checkpoint", cfg, {"model_type": "qwen4_moe"})
    _check_fields("vision", cfg["vision_config"], {"depth": 27})
    _check_fields(
        "text",
        cfg["text_config"],
        {
            "model_type": "qwen4_moe_text",
            "num_hidden_layers": 40,
            "hidden_size": 2048,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 248320,
            "hc_count": 4,
            "hc_lowrank": 256,
            "ple_layer_ids": [2],
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "indexer_n_heads": 4,
            "indexer_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 10,
        },
    )


def network_names(cfg, *, upgraded=False):
    from llm import Qwen4Fused4Core as fused

    names = set(
        fused.expected_network_names(cfg,
                                     "cpu_w4",
                                     embed_layout="cpu_bf16",
                                     rope_layout="cpu",
                                     vision_prep="cpu",
                                     shift_stage=True))
    names.update(f"qwen4_pf_L{i}_{phase}" for i in range(40) for phase in ("pre", "mid"))
    names.update(f"qwen4_cb_fa_{w}" for w in (64, 128, 512, 2304))
    for batch in range(2, 9) if upgraded else (2, 4):
        names.update(_batch_name(n, batch) for n, _ in SHIFT)
        names.add(_batch_name("qwen4_lm_head", batch))
        if batch > 4:
            names.add(f"qwen4_cb_scatter_b{batch}")
    if upgraded:
        names.remove("qsa_select")
        names.update({"qwen4_qsa_fa", "qwen4_pair_fa", "qwen4_pair_qsa_fa"})
        names.update(_window_name(name) for name, _ in SHIFT[1:])
        names.update(f"qwen4_qsa_query_{i}" for i in range(3, 40, 4))
        names.update(f"qwen4_pf_expert_mlp_{w}x" for w in u.EXPERT_WIDTHS if w > 4)
    return names


def external_files(base):
    """Read-only validation. A transition table is optional on either variant."""
    embed, ple, trans = (base / n for n in ("embed_bf16.bin", "ple_w4.bin", "ple_trans_v1.bin"))
    with embed.open("rb") as f:
        header = f.read(64)
    if (len(header) != 64 or embed.stat().st_size != 64 + 248320 * 2048 * 2
            or struct.unpack_from("<4s6I", header) != (b"EMBF", 1, 248320, 2048, 0, 4096, 64)):
        raise ValueError("Invalid external BF16 embedding")
    with ple.open("rb") as f:
        header = f.read(256)
    if len(header) != 256 or struct.unpack_from(
            "<4s7I", header) != (b"4ELP", 1, 248044, 248320, 16, 128, 66, 256):
        raise ValueError("Invalid external W4 PLE")
    sizes = struct.unpack_from("<16I", header, 56)
    offsets = struct.unpack_from("<17Q", header, 120)
    if (not min(sizes) or offsets[0]
            or any(offsets[i] + size != offsets[i + 1] for i, size in enumerate(sizes))
            or 256 + offsets[-1] * 66 != ple.stat().st_size):
        raise ValueError("Invalid W4 PLE head offsets")
    if not trans.exists():
        return [embed, ple]
    with trans.open("rb") as f:
        header = f.read(64)
    if len(header) != 64:
        raise ValueError("Truncated PLE transition table")
    magic, version, vocab, k, bk, count, uni, bi, size = struct.unpack_from("<4s5I3Q", header)
    if (magic != b"PLTR" or version != 1 or not vocab or not 0 < k <= 12 or bk != 4 or uni < 64
            or uni % 4 or uni + 4 * vocab * k > size or bi < 64 or bi % 8 or bi + count * 24 > size
            or size != trans.stat().st_size):
        raise ValueError("Invalid PLE transition table")
    return [embed, ple, trans]


def command_hashes(model, names):
    """Hash the command bytes, independent of model_tool's relocation offsets."""
    _, buf, nets = u.q._cb_header(model)
    binary = 64 + len(buf)
    size = model.stat().st_size - binary
    result = {}
    with model.open("rb") as f:
        for net in nets:
            name = net.Name().decode()
            if name not in names:
                continue
            for i in range(net.ParameterLength()):
                stage = net.Parameter(i)
                subnet = stage.SubNet(0)
                if subnet.CoreCommandsLength() != stage.CoreNum():
                    raise ValueError(f"Missing command streams: {name}[{i}]")
                h = hashlib.sha256()
                for c in range(stage.CoreNum()):
                    core = subnet.CoreCommands(c)
                    if not core.GdmaTiuCommandsLength():
                        raise ValueError(f"Missing core {c}: {name}[{i}]")
                    for j in range(core.GdmaTiuCommandsLength()):
                        cmd = core.GdmaTiuCommands(j)
                        for blob in (cmd.BinaryBdc(), cmd.BinaryGdma()):
                            start, length = blob.Start(), blob.Size()
                            if start + length > size:
                                raise ValueError(f"Out of bounds command: {name}[{i}]")
                            f.seek(binary + start)
                            h.update(struct.pack("<IIQ", c, j, length))
                            data = f.read(length)
                            if len(data) != length:
                                raise ValueError(f"Truncated command: {name}[{i}]")
                            h.update(data)
                result[f"{name}/{i}"] = h.hexdigest()
    if {key.split("/")[0] for key in result} != set(names):
        raise ValueError("Missing inherited command streams")
    return result


def _query_template(checkpoint, root):
    """Lower the native query-only branch with BF16 hidden and FP32 RoPE."""
    (source, ) = pf.build_qsa_group_batched(checkpoint,
                                            3,
                                            root,
                                            batch_lens=(),
                                            bf16_io=True,
                                            emit_q1=True,
                                            chip="bm1684x2",
                                            only_mlir=True)
    work = source.parent
    subprocess.run(
        [
            "tpuc-opt",
            source.name,
            "--processor-assign=chip=bm1684x2 mode=BF16 num_device=1 num_core=4 addr_mode=io_tag",
            "--processor-top-optimize",
            "--convert-top-to-tpu=weightFileName=qsa.npz asymmetric=False q_group_size=0 q_symmetric=False",
            "--canonicalize",
            "--weight-fold",
            "-o",
            "lowered.mlir",
        ],
        cwd=work,
        check=True,
    )
    subprocess.run(
        [
            "tpuc-opt",
            "lowered.mlir",
            "--mlir-disable-threading",
            "--strip-io-quant=quant_input=True quant_output=True quant_input_list=1",
            "--processor-tpu-optimize",
            "--dev-parallel",
            "--weight-reorder",
            "-o",
            "query.mlir",
        ],
        cwd=work,
        check=True,
    )
    text = (work / "query.mlir").read_text()
    return text.replace('module.weight_file = "', f'module.weight_file = "{work}/')


def join_query(text, groups):
    """Connect existing BF16 ops, discarding only the unused dummy key.

    The real compressor still runs on token 4 in every group. Q1 reads
    only completed keys and returns the same full score vector for host
    selection. No TopK or archive writes move across the group boundary.
    """
    score = pf._render_qsa_score_bf16_mlir(1, groups, 4, 128, "bm1684x2")
    result = re.search(r"      return (%\d+), %\d+ : tensor<1x4x128xbf16>, tensor<1x128xbf16>",
                       text)
    empty = re.search(r'      (%\d+) = "top.None"', text)
    if not result or not empty:
        raise ValueError("Unsupported QSA group outputs")
    query = result[1]
    split = text.index(f' = "tpu.Slice"({query},')
    body = score[score.index("    %k = "):score.index("    return")]
    body = body.replace("%arg1", "%arg3").replace("%none", empty[1]).replace("(%q,", f"({query},")
    text = (text[:text.rindex("\n", 0, split) + 1] + body +
            f"    return %out_bf16 : tensor<{groups}xbf16> loc(#loc)\n" +
            text[text.index("    } loc(#loc)", split):])
    for old, new in (
        ('module.inputs = ["hidden", "cos", "sin"]',
         'module.inputs = ["hidden", "cos", "sin", "keys"]'),
        ('module.outputs = ["queries_Concat", "compressed_key_Concat"]',
         'module.outputs = ["gmax"]'),
        (
            ") -> (tensor<1x4x128xbf16>, tensor<1x128xbf16>) {",
            f", %arg3: tensor<{groups}x128xbf16> loc(unknown)) -> tensor<{groups}xbf16> {{",
        ),
    ):
        if text.count(old) != 1:
            raise ValueError(f"Unexpected QSA signature: {old}")
        text = text.replace(old, new)
    return text.replace("@qsa_group_3", "@qwen4_qsa_query_03")


def _command_locations(stage):
    sub = stage.SubNet(0)
    for i in range(stage.CoreNum()):
        core = sub.CoreCommands(i)
        for j in range(core.GdmaTiuCommandsLength()):
            cmd = core.GdmaTiuCommands(j)
            for chunk in (cmd.BinaryBdc(), cmd.BinaryGdma()):
                yield i, j, chunk.Start(), chunk.Size()


def query_graphs(checkpoint, model, owners, work, manifest):
    """Compile all Q1 score lengths once, then bind each layer's original bank."""
    net = owners["qsa_group_3"]
    if net.ParameterLength() != 3:
        raise ValueError("Expected a native Q1 group stage")
    q1 = net.Parameter(2)
    shared = tuple(_command_locations(q1))
    parts = {i: [] for i in range(3, 40, 4)}
    for layer in parts:
        other = owners[f"qsa_group_{layer}"]
        if (other.ParameterLength() != 3 or u._layout(other) != u._layout(net)
                or u._io(q1) != u._io(other.Parameter(2))
                or tuple(_command_locations(other.Parameter(2))) != shared):
            raise ValueError(f"Nonuniform QSA group at layer {layer}")
    query = _query_template(checkpoint, work)
    profiles = {}
    for mq, groups in manifest["qsa_score_configs"]:
        if mq != 1:
            continue
        sub = work / f"g{groups}"
        sub.mkdir()
        (sub / "query.mlir").write_text(join_query(query, groups))
        subprocess.run(
            [
                "tpuc-opt",
                "query.mlir",
                "--mlir-disable-threading",
                "--subnet-divide=dynamic=False",
                "--op-reorder",
                "--topo-sort",
                "--layer-group=opt=2 group_by_cores=auto compress_mode=none debugger=0",
                "--affine-opt",
                "--core-parallel",
                "--after-layergroup-weight-reorder",
                "--address-assign",
                "-o",
                "final.mlir",
            ],
            cwd=sub,
            check=True,
        )
        template = _template(sub / "final.mlir", model, "qsa_group_3", net)
        path = u.q._cb_codegen(template,
                               model,
                               0,
                               "qwen4_qsa_query_03",
                               sub / "out",
                               network="qsa_group_3")
        stage = inventory(path)[path.stem]
        _check_owner(stage, net)
        expected = u._io(q1)[:3] + [(8, [groups, 128]), (8, [groups])]
        if u._io(stage.Parameter(0)) != expected:
            raise ValueError(f"Q1 I/O mismatch for {groups} groups")
        stats = u.compile_profile(path.parent)
        for layer, stages in parts.items():
            target = f"qwen4_qsa_query_{layer}"
            owner = owners[f"qsa_group_{layer}"]
            stages.append(u.detach(path, sub / (target + ".thin"), owner, target))
            profiles[f"{target}/{groups}"] = stats
        path.unlink()
    paths = [u._combine(stages, work / f"query_{i}.bmodel") for i, stages in parts.items()]
    return paths, profiles


def _graph_job(kind, name, checkpoint, model, work, env, manifest):
    """Isolate MLIR state and mutable JIT caches across workers."""
    tag = kind if not name else f"{kind}_{name}"
    root = work / tag
    root.mkdir()
    env = dict(env, HOME=str(root / "home"))
    (root / "home").mkdir()
    print(f"Building {tag}", flush=True)
    if kind == "aux":
        updates, parts, profiles = {}, [], {}
        for build, args in (
            (gdn_graphs, (root / "gdn", updates)),
            (expert_graphs, (root, updates, env)),
            (row_graphs, (checkpoint, root, updates)),
        ):
            graphs, stats = build(*args)
            parts.extend(graphs)
            profiles.update(stats)
        qsa = dict(manifest)
        owner = inventory(model, legacy=True)["qsa_select"]
        graphs, stats = gather_graph(model, owner, root / "gather", qsa, env)
        updates["qsa_select_layout"] = qsa["qsa_select_layout"]
        profiles.update(stats)
        parts.extend(graphs)
        for batch in range(5, 9):
            path, stats = scatter_graph(root, batch, env)
            profiles[path.stem] = stats
            parts.append(path)
        return parts, profiles, updates
    if kind == "pair":
        parts, profiles = pair_graphs(model, root)
        return parts, profiles, {"paired_decode_fa": True, "paired_qsa_fa": True}
    owners = inventory(model, legacy=True)
    if kind == "window":
        name = "qwen4_cb_fa_2304"
        source = root / "fa.mlir"
        path = root / "fa.bmodel"
        source.write_text(pf.render_decode_fa(2304, "bm1684x2"))
        pf._compile_tpu_io_tag_bmodel(source, path, root)
        if command_hashes(path, {name}) != command_hashes(model, {name}):
            raise ValueError("Different single-query BF16 attention commands")
        text = (root / "fa_final.mlir").read_text()
        parts, profiles = window_graphs(model, owners, name, text, root / "sparse", root, env)
        return [u._combine(parts, root / "cb.bmodel")], profiles, {"qsa_window_fused": True}
    if kind == "query":
        parts, profiles = query_graphs(checkpoint, model, owners, root, manifest)
        return parts, profiles, {"qsa_query_fused": True}
    if kind == "lm":
        parts, profiles = lm_graphs(checkpoint, root / "lm", owners["qwen4_lm_head"])
        return parts, profiles, {}
    build = {"pf": prefill_graphs, "shift": shift_graphs}[kind]
    parts, profiles = build(checkpoint, model, owners, name, root, root, env)
    path = u._combine(parts, root / (name + ".bmodel"))
    if sum(net.ParameterLength() for net in inventory(path).values()) != len(profiles):
        raise ValueError(f"Incomplete {tag} build")
    for part in parts:
        part.unlink()
    return [path], profiles, {}


def compile_parts(checkpoint, model, work, manifest, jobs):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    env = kernel_env(
        work / "plugin",
        ("experts", "route", "dconv", "dense", "conv", "gather", "scatter"),
        u.compile_ppl(work / "ppl", router=True),
    )
    templates = (MIDDLE + "1", MIDDLE + "0", MIDDLE + "8", HEAD, TAIL)
    queue = [("pf", name) for name in templates] + [("shift", name) for name in templates]
    queue += [("aux", None), ("lm", None), ("query", None), ("window", None), ("pair", None)]
    parts, profiles = [], {}
    with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn")) as pool:
        futures = [
            pool.submit(_graph_job, kind, name, checkpoint, model, work, env, dict(manifest))
            for kind, name in queue
        ]
        for future in futures:
            paths, stats, updates = future.result()
            if profiles.keys() & stats.keys():
                raise ValueError("Duplicate compiler profile")
            parts.extend(paths)
            profiles.update(stats)
            manifest.update(updates)
    return parts, profiles


def audit_profiles(profiles):
    if not profiles:
        raise ValueError("Missing compiler profiles")
    for label, cores in profiles.items():
        if len(cores) != 4 or any(
                min(c["total"], c["end"]) <= 1 or max(c["bdc"], c["gdma"]) <= 1 for c in cores):
            raise ValueError(f"Missing core work for {label}")


def upgrade(checkpoint, base, output, scratch, *, jobs=1):
    """Export from a matched HF checkpoint and immutable 169-graph volume.

    Use private scratch with space for the simultaneous MLIR workers, and
    sufficient memory for model_tool to combine the ~20 GB BModel. Publish
    only after verifying all coefficient and external payload bytes.
    """
    checkpoint, base, output, scratch = (p.resolve() for p in (checkpoint, base, output, scratch))
    if output.exists():
        raise FileExistsError(output)
    if jobs < 1 or any(
            dst.is_relative_to(src) for src in (base, checkpoint) for dst in (output, scratch)):
        raise ValueError("Use at least one job and keep build directories outside both inputs")
    if scratch.is_relative_to(output):
        raise ValueError("Scratch must be outside the new volume")
    manifest = json.loads((base / "model-manifest.json").read_text())
    cfg = json.loads((checkpoint / "config.json").read_text())
    _check_base(manifest, cfg)
    if cfg != json.loads((base / "config/config.json").read_text()):
        raise ValueError("Checkpoint and volume configurations differ")
    model = base / manifest["model"]
    files = external_files(base)
    owners = inventory(model, legacy=True)
    if owners.keys() != network_names(cfg):
        raise ValueError("Expected complete 169-graph Qwen4 base")
    check_experts(model)
    output.parent.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    with (
            tempfile.TemporaryDirectory(dir=scratch) as temp,
            tempfile.TemporaryDirectory(dir=output.parent) as staging,
    ):
        work, dest = Path(temp), Path(staging) / "volume"
        dest.mkdir()
        parts, profiles = compile_parts(checkpoint, model, work, manifest, jobs)
        audit_profiles(profiles)
        out = dest / model.name
        merged, hashes, info = assemble(model, parts, out)
        if merged.keys() != network_names(cfg, upgraded=True):
            raise ValueError("Incomplete upgraded network inventory")
        compiled = {n for part in parts for n in inventory(part)}
        inherited = merged.keys() - compiled
        if not VISION.issubset(inherited) or sum(merged[n].ParameterLength()
                                                 for n in compiled) != len(profiles):
            raise ValueError("Incomplete compiler profile inventory")
        commands = command_hashes(model, inherited)
        if commands != command_hashes(out, inherited):
            raise ValueError("Inherited command streams changed")
        manifest.update(network_count=len(merged), decode_batches=list(range(1, 9)))
        shutil.copytree(base / "config", dest / "config")
        for source in files:
            target = dest / source.name
            shutil.copyfile(source, target)
            if u._sha256(source) != u._sha256(target):
                raise ValueError(f"Mismatch in {source.name}")
        u._write(dest / "model-manifest.json", manifest)
        audit = dest / "audit"
        audit.mkdir()
        u._write(audit / "compiler_profile.json", profiles)
        u._write(audit / "coefficient_sha256.json", hashes)
        u._write(audit / "inherited_commands_sha256.json", commands)
        (audit / "model_info.txt").write_text(info)
        u._write(
            audit / "inventory.json",
            {
                name: {
                    "addr_mode":
                    net.AddrMode(),
                    "cores":
                    net.Parameter(0).CoreNum(),
                    "stages":
                    net.ParameterLength(),
                    "dynamic":
                    sum(
                        bool(
                            net.Parameter(i).IsDynamic() or net.Parameter(i).SubNet(0).IsDynamic())
                        for i in range(net.ParameterLength())),
                    "host_bytes":
                    sum(net.Parameter(i).CpuMemSize() for i in range(net.ParameterLength())),
                    "inherited":
                    name in inherited,
                }
                for name, net in sorted(merged.items())
            },
        )
        u._write(
            audit / "sha256.json",
            {
                str(p.relative_to(dest)): u._sha256(p)
                for p in sorted(dest.rglob("*")) if p.is_file()
            },
        )
        if output.exists():
            raise FileExistsError(output)
        dest.rename(output)
    return output / model.name


def main():
    import tpu_mlir  # noqa: F401  initialise the installed compiler's tool paths

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",
                        type=Path,
                        required=True,
                        help="Matching original HF checkpoint")
    parser.add_argument("--base",
                        type=Path,
                        required=True,
                        help="Read-only 169-network Tier-2 BF16 volume")
    parser.add_argument("--output", type=Path, required=True, help="New volume directory")
    parser.add_argument("--scratch", type=Path, required=True, help="Temporary compiler storage")
    parser.add_argument("--jobs", type=int, default=1, help="Independent MLIR worker processes")
    args = parser.parse_args()
    print(upgrade(args.checkpoint, args.base, args.output, args.scratch, jobs=args.jobs))


if __name__ == "__main__":
    main()
