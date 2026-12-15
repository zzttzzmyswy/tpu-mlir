"""Incremental CV84X6 Qwen3.6-35B-A3B upgrade from the 204-network BF16 volume.

Run in tpu-mlir:1.30.2-38 with this checkout first on PYTHONPATH. The original
model is read-only. Use a new working directory on a filesystem supporting
sparse files. Only the final volume can be loaded. Intermediate graphs have
unresolved coefficient references.

    python3 -m llm.Qwen3_6MoeUpgrade --checkpoint /hf --base /base \
        --output /build/upgraded --scratch /scratch

Allow 45 GiB beside the output and 64 GiB of scratch space. The two source
directories may be mounted read-only. The output must not already exist.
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

from llm import Qwen3_6MoeFused4Core as q
from llm.Qwen3_5StaticVit import _strip_net_from_bmodel_inplace

HEAD = "qwen36_shift_head"
MIDDLE = "qwen36_shift_stage_0"
TAIL = "qwen36_shift_tail"
LM = "qwen36_lm_head"
ROUTED = {f"tpu.Mlp.{i}".encode() for i in (1, 2, 5, 6, 9, 10)}
TEMPLATES = {"gdn": (HEAD, 0, 37), "pre": (HEAD, 111, 5), "post": (MIDDLE, 0, 25)}
BATCHES = tuple(range(2, 9))
PACKED = BATCHES
EXPERT_WIDTHS = (1, 2, 4, 8, 12)
GDN_TILES = (64, 256, 512, 1024, 2048)


def compile_profile(folder):
    """TCYC includes barrier waits. Track the actual final command on every core."""
    result = []
    for core in range(4):
        path = folder / f"compiler_profile_{core}.txt"
        with path.open("rb") as f:
            f.seek(max(0, path.stat().st_size - 65536))
            data = f.read()
        cycles = re.findall(rb"TCYC : (\d+).*bdc_cycle:(\d+), gdma_cycle:(\d+)", data)
        traffic = re.findall(rb"S2L:(\d+).*L2S:(\d+).*S2S:(\d+).*L2L:(\d+)", data)
        ends = [int(x) + 1 for x in re.findall(rb"\|e:(-?\d+)\|t:", data)]
        if not cycles or not traffic or max(ends, default=0) <= 1:
            raise ValueError(f"Incomplete or inactive core: {path}")
        result.append(dict(zip(("total", "bdc", "gdma", "s2l", "l2s", "s2s", "l2l", "end"),
                               map(int, (*cycles[-1], *traffic[-1], max(ends))))))
    return result


def _locations(coeff):
    return [(coeff.Location(i).Name(), coeff.Location(i).Offset(), coeff.Location(i).Size())
            for i in range(coeff.LocationLength())]


def _static(net):
    name = net.Name().decode()
    if net.AddrMode() != 2 or not net.ParameterLength():
        raise ValueError(f"Expected IO_TAG: {name}")
    for i in range(net.ParameterLength()):
        p = net.Parameter(i)
        if p.CpuMemSize() or p.IsDynamic() or p.CoreNum() != 4 or p.SubNetLength() != 1:
            raise ValueError(f"Expected a static four-core stage: {name}[{i}]")
        sub = p.SubNet(0)
        if sub.CoreCommandsLength() != 4:
            raise ValueError(f"Missing commands: {name}[{i}]")
        groups = [sub.CoreCommands(c).GdmaTiuCommandsLength() for c in range(4)]
        if not min(groups) or len(set(groups)) != 1:
            raise ValueError(f"Asymmetric command groups: {name}[{i}] {groups}")
        io = [p.InputTensor(j) for j in range(p.InputTensorLength())]
        io += [p.OutputTensor(j) for j in range(p.OutputTensorLength())]
        tags = [(t.DeviceAddr() >> 40) & 31 for t in io]
        if len(set(tags)) != len(tags) or not all(4 <= v <= 29 for v in tags):
            raise ValueError(f"Bad IO tags: {name}[{i}] {tags}")


def _commands(net):
    """Locations in one merged BModel. Matching references prove byte identity."""
    p = net.Parameter(0)
    sub = p.SubNet(0)
    result = []
    for i in range(4):
        core = sub.CoreCommands(i)
        for j in range(core.GdmaTiuCommandsLength()):
            cmd = core.GdmaTiuCommands(j)
            for blob in (cmd.BinaryBdc(), cmd.BinaryGdma()):
                result.append((i, j, blob.Start(), blob.Size()))
    return result


def _rename(data, net, name):
    original, encoded = net.Name(), name.encode()
    if len(original) < len(encoded) or not encoded:
        raise ValueError(f"Graph name does not fit: {name}")
    off = net._tab.Pos + net._tab.Offset(4)
    off += struct.unpack_from("<I", data, off)[0] + 4
    if data[off:off+len(original)] != original:
        raise ValueError("Malformed graph name")
    # PF layer numbers are unpadded (L9, L10). Keep the table offsets fixed.
    struct.pack_into("<I", data, off-4, len(encoded))
    data[off:off+len(original)] = encoded.ljust(len(original), b"\0")


def detach(path, dest, owner, name):
    """Write a sparse copy of a checked single-stage graph for model_tool.

    The command stream uses the same offsets within each owner's block.
    Only remove the redundant payload. Keep the original file positions
    of command, profile and kernel sections until model_tool repacks them.
    """
    header, data, (net,) = q._cb_header(path)
    _static(net)
    if net.ParameterLength() != 1:
        raise ValueError("Expected one compiled stage")
    coeff = net.Parameter(0).CoeffMem()
    origin = owner.Parameter(0).CoeffMem()
    block = coeff.BinaryCoeff()
    if block.Size() != origin.BinaryCoeff().Size() or coeff.Address() != origin.Address():
        raise ValueError(f"Incompatible coefficient region: {name}")
    if name.startswith("qwen36_shift_"):
        # The engine looks up these arrays in order for zero-copy prefill.
        for key in ROUTED:
            if ([a for a in _locations(coeff) if a[0] == key] !=
                    [a for a in _locations(origin) if a[0] == key]):
                raise ValueError(f"Expert order changed: {name} {key}")
    first = 64 + len(data)
    start, size = first + block.Start(), block.Size()
    if not size or start + size > path.stat().st_size:
        raise ValueError(f"Out-of-bounds coefficient block: {path}")
    _rename(data, net, name)
    coeff.CheckCodeAsNumpy()[:] = origin.CheckCodeAsNumpy()
    struct.pack_into("<QQ", data, block._tab.Pos, 0, 0)
    with path.open("rb") as src, dest.open("xb") as dst:
        dst.write(header)
        dst.write(data)
        src.seek(first)
        dst.write(src.read(start - first))
        src.seek(start + size)
        dst.seek(src.tell())
        shutil.copyfileobj(src, dst, 8 << 20)
        dst.truncate(src.tell())
    return dest


def _combine(paths, output):
    if output.exists():
        raise FileExistsError(output)
    subprocess.run(["model_tool", "--combine", *paths, "-o", output], check=True)
    return output


def _layout(net):
    return _locations(net.Parameter(0).CoeffMem())


def _middle_copies(owners):
    reference = owners[MIDDLE]
    for i in range(9):
        net = owners[MIDDLE[:-1] + str(i)]
        if _layout(net) != _layout(reference) or _commands(net) != _commands(reference):
            raise ValueError("Unexpected shift stage layout or command references")
        yield net


def cb_graphs(model, owners, work, out, batch, *, env=None, extend=True):
    """Specialise a GDN/post/pre command once per physical layer layout.

    The nine middle networks share the same command blobs in the input.
    Their coefficient addresses within each network match exactly. Verify
    both before reusing a generated command against another layer's bank.
    """
    plans = [(HEAD, [("gdn", i, 37*i) for i in range(3)] + [("pre", 3, 111)]),
             (MIDDLE, [("post", 3, 0)] + [("gdn", i+4, 25+37*i) for i in range(3)]
              + [("pre", 7, 136)]),
             (TAIL, [("post", 39, 0)])]
    profiles, templates = {}, {}
    for kind, (network, start, count) in TEMPLATES.items():
        if not extend and kind == "pre":
            continue
        final, = (work / f"{kind}{batch}").glob("*final.mlir")
        templates[kind] = q._cb_template(final, model, start, count, network=network)
    paths = []
    for network, steps in plans:
        copies = list(_middle_copies(owners)) if network == MIDDLE else [owners[network]]
        for kind, layer, start in steps:
            if kind not in templates:
                continue
            name = f"qwen36_cb_{kind}_{layer:02d}_b{batch}"
            sub = work / name
            if env is not None:
                generated = codegen(templates[kind], model, start, name, sub, network, env)
            else:
                generated = q._cb_codegen(templates[kind], model, start, name, sub, network=network)
            profiles[name] = compile_profile(sub)
            if kind == "pre" and batch > 4 and batch in PACKED:
                net, = q._cb_header(generated)[2]
                io = _io(net.Parameter(0))
                if len(io) != 7 + 2*batch or io[-2:] != [(8, [1, batch, 2, 256])] * 2:
                    raise ValueError(f"Missing contiguous current KV in {name}")
            for j, copy in enumerate(copies):
                alias = f"qwen36_cb_{kind}_{layer+4*j:02d}_b{batch}"
                paths.append(detach(generated, sub / (alias + ".sparse"), copy, alias))
            generated.unlink()
    expected = 50 if extend else 40
    if len(q._cb_header(_combine(paths, out))[2]) != expected:
        raise ValueError(f"Missing CB networks in {out}")
    for path in paths:
        path.unlink()
    return profiles


def static_router(m, p, probs, ne, k, length):
    """Only used by graphs compiled with this exporter's private PPL host."""
    if (ne, k) != (256, 8):
        raise ValueError("Static router requires eight of 256 softmax probabilities")
    _, loc, _, top, _, _ = q._mlir_env()
    typ = m.get_tensor_type([1, length, k])
    op = top.TopKOp(typ, typ, probs, axis=2, K=k, use_hau=False, loc=loc(p+"rank"), ip=m.insert_point)
    # Preserve the existing BF16 interfaces and the exact normalisation path.
    values = top.MulConstOp(typ, op.values, const_val=1., loc=loc(p+"tk_vals"), ip=m.insert_point)
    indices = top.MulConstOp(typ, op.indices, const_val=1., loc=loc(p+"tk_idxs"), ip=m.insert_point)
    return values.output, indices.output


def _build_kernel(work, src, symbol, *, adapter=None, wrapper=None):
    """Compile a kernel for the wheel's own PPL ABI, in a private directory."""
    root = Path(os.environ["TPUC_ROOT"])
    project = Path(os.environ.get("PPL_PROJECT_ROOT", root/"cross_toolchains/ppl_compile"))
    runtime = project / "deps"
    repo = Path(__file__).resolve().parents[2]
    backend = repo / "lib/PplBackend"
    folder = work / src.stem
    folder.mkdir(parents=True)
    env = dict(os.environ, PPL_RUNTIME_PATH=str(runtime), PPL_PROJECT_ROOT=str(project))
    subprocess.run([project / "bin/ppl-compile", src, "--I", project / "inc", "--desc", "--O2",
                    "--o", "."], cwd=folder, check=True, env=env)
    mapping = runtime / "chip/chip_map_dev.json"
    if not mapping.is_file():
        mapping = runtime / "chip/chip_map.json"
    chips = json.loads(mapping.read_text())
    if "bm1684x2" not in chips:
        raise ValueError(f"CV84X6 missing in {mapping}")
    pairs = ",\n".join("{" + json.dumps(k) + "," + json.dumps(v) + "}" for k, v in chips.items())
    (folder / "include/chip_map.h").write_text(
        "#pragma once\n#include <unordered_map>\n#include <string>\n"
        "static std::unordered_map<std::string,std::string> CHIP_MAP = {\n" + pairs + "};\n")
    sources = sorted((folder / "host").glob("*.cpp"))
    # Confirm the selected entry point is really used. A missing preload
    # could silently select the stock TopK with different tie breaking.
    source, = sources
    text = source.read_text()
    calls = [m.end() for m in re.finditer(r'^  ret = ppl_jit_call\(.*"' + symbol + '".*$',
                                          text, flags=re.MULTILINE)]
    if len(calls) != 1:
        raise ValueError(f"Unsupported PPL host generator for {symbol}")
    end, = calls
    source.write_text(text[:end] + """
  if (!ret) {
    FILE *f = fopen("%s.used", "ab");
    if (!f) abort();
    fputc('1', f);
    fclose(f);
  }""" % src.stem + text[end:])
    includes = [folder / "include", runtime / "common/dev/kernel", runtime / "common/host/include",
                root / "include", backend / "include"]
    if wrapper is not None:
        sources.append(wrapper)
    lib = folder / "kernel.so"
    subprocess.run(["g++", "-DSOPHON", "-std=c++17", "-O2", "-fPIC", "-shared",
                    *["-I"+str(p) for p in includes], *sources, "-o", lib], check=True, env=env)
    if adapter:
        plugin = work / "libbackend_custom.so"
        subprocess.run(["g++", "-DSOPHON", "-std=c++17", "-O2", "-fPIC", "-shared",
                        "-I"+str(repo / "include"), *["-I"+str(p) for p in includes],
                        adapter, "-o", plugin], check=True, env=env)
        (work / "libplugin_custom.so").symlink_to(plugin.name)
    return lib


def _jit_environment(directory):
    """Keep PPL's on-disk JIT cache local to this export and kernel family."""
    # With a saturated shared ~/.ppl/cache, the 1.30.2 wheel can report
    # success yet generate a barrier-only graph. Still check all four
    # compiler profiles independently after codegen.
    home = directory.resolve() / "home"
    home.mkdir(parents=True, exist_ok=True)
    return dict(os.environ, HOME=str(home))


def compile_ppl(work, *, router=False, decode=False, attention=None):
    """Return a subprocess environment without installing a compiler library."""
    root = Path(os.environ["TPUC_ROOT"])
    folder = Path(__file__).with_name("ppl")
    libs = []
    if router:
        libs.append(_build_kernel(work, folder / "qwen36_router.pl", "allsort_topk_fp32"))
    if decode:
        libs.append(_build_kernel(work, folder / "qwen36_decode.pl", "fattention_v2_bf16_lse"))
    if attention:
        if attention not in ("qwen36_prefill", "qwen36_causal") or libs:
            raise ValueError("Build one prefill attention library per invocation")
        libs.append(_build_kernel(work, folder / f"{attention}.pl", attention,
                                  wrapper=folder / f"{attention}.cpp"))
    if not libs:
        raise ValueError("No PPL kernels requested")
    env = _jit_environment(libs[0].parent)
    env["LD_PRELOAD"] = ":".join(str(p) for p in [*libs, root / "lib/libppl_host.so"])
    return env


def _check_calls(folder, kernel, calls):
    marker = folder / (kernel + ".used")
    if calls and (not marker.is_file() or marker.stat().st_size < calls):
        raise ValueError(f"Expected at least {calls} {kernel} calls in {folder}")


def _check_expert_layout(layout, size, name, layers):
    """Check all bank locations, including the last expert's view, before codegen.

    Layout relative to the start of each layer's down scales, in MiB. The three
    weights all have a 512 KiB expert stride. The three scale strides are 16 KiB.
    Each expert therefore needs just two inputs, spanning the three projections
    without merging or transforming their contents (26 IO tags at width 12).
    """
    offsets = ((10, 0, 4), (2, 4, 4), (5, 8, 128), (9, 137, 128),
               (1, 266, 128), (6, 395, 4))
    starts = None
    for index, offset, length in offsets:
        key = f"tpu.Mlp.{index}".encode()
        spans = [(pos, n) for label, pos, n in layout if label == key]
        if len(spans) != layers or any(
                n != length << 20 or pos < 0 or pos + n > size for pos, n in spans):
            raise ValueError(f"Invalid expert bank in {name}/{key}")
        bases = [pos - (offset << 20) for pos, _ in spans]
        if starts is None:
            starts = bases
        elif bases != starts:
            raise ValueError(f"Inconsistent expert view offsets in {name}/{key}")


def _check_zero_points(model):
    """The routed kernel is only valid for the all-eight AutoRound zero points.

    Validate all 120 arrays, including layers whose commands are shared. Never
    infer this from the first layer or from the checkpoint quantization label.
    """
    expected = bytes([0x88]) * (1 << 20)
    for name, layers in [(HEAD, 3), *((MIDDLE[:-1] + str(i), 4) for i in range(9)), (TAIL, 1)]:
        raw, layout = q._cb_owner(model, name)
        for key in (b"tpu.Mlp.3", b"tpu.Mlp.7", b"tpu.Mlp.11"):
            spans = [(off, n) for label, off, n in layout if label == key]
            if len(spans) != layers or any(
                    n != len(expected) or raw[off:off+n].tobytes() != expected for off, n in spans):
                raise ValueError(f"Unsupported routed zero points: {name}/{key}")


def _routed_parallel(text):
    """Specialise single-token routed MLPs *after* the stock weight reorder."""
    calls = [line for line in text.splitlines() if '"tpu.Mlp"' in line]
    if not calls:
        raise ValueError("Missing routed decode operator")
    expected = {
        "is_expert = true", "multicore = true", "num_expert = 256 : i64",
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
            raise ValueError("Unexpected routed MLP attributes")
        result, operands, _, types, output, loc = match.groups()
        values = operands.split(", ")
        signature = re.findall(r"tensor<[^>]+>|none", types)
        missing = [4, 8, 12, 14]
        if (len(signature) != 15 or len(values) != 15 or
                [i for i, t in enumerate(signature) if t == "none"] != missing or
                [i for i, v in enumerate(values) if v == values[-1]] != missing):
            raise ValueError("Unexpected routed bias or scratch operand")
        # Shapes and element types are also checked in the codegen plugin.
        args = ", ".join(v for v in values if v != values[-1])
        sig = ", ".join(t for t in signature if t != "none")
        call = (f'      {result} = "tpu.Custom"({args}, {values[-1]}) '
                f'{{name = "route_decode", params = []}} : ({sig}, none) -> {output} {loc}')
        text = text.replace(line, _custom_parallel(call, "route_decode", 11, 1, f"mlp{seq}_"))
    return text


def codegen(template, model, start, name, folder, owner, env):
    marker = folder / "qwen36_router.used"
    if marker.exists():
        raise FileExistsError(marker)
    calls = template[0].count('"tpu.TopK"')
    if not calls and any(k in name for k in ("gdn", "post", "mid", "shift", "segment")):
        raise ValueError(f"No static TopK in {name}")
    mlps = template[0].count('"tpu.Mlp"')
    if mlps:
        template = (_routed_parallel(template[0]), *template[1:])
    path = q._cb_codegen(template, model, start, name, folder, network=owner,
                         codegen_env=env)
    _check_calls(folder, "route_decode", 4 * mlps)
    _check_calls(folder, "conv_decode", template[0].count('name = "conv_decode"'))
    for op in ("conv_pf", "dense_pf", "shared_pf"):
        _check_calls(folder, op, template[0].count(f'name = "{op}"'))
    _check_calls(folder, "qwen36_router", calls)
    if "qwen36_decode/" in env["LD_PRELOAD"]:
        _check_calls(folder, "qwen36_decode", template[0].count('"tpu.FAttentionLse"'))
    return path


def _io(stage):
    inputs = [stage.InputTensor(i) for i in range(stage.InputTensorLength())]
    outputs = [stage.OutputTensor(i) for i in range(stage.OutputTensorLength())]
    return [(t.DataType(), t.Shape(0).DimAsNumpy().tolist()) for t in inputs + outputs]


def shift_graphs(checkpoint, model, owners, work, out, env):
    """Retain the full shifted B=1 IO and coefficient layout with the static kernels."""
    profiles, paths = {}, []
    for name in (HEAD, MIDDLE, TAIL):
        options = dict(only_mlir=True, prefill_lens=(), router_topk=static_router)
        if name != TAIL:
            options["decode_conv"] = decode_conv
        if name == HEAD:
            q.build_shift_head(checkpoint, work, **options)
        elif name == MIDDLE:
            q.build_shift_stage(0, checkpoint, work, **options)
        else:
            q.build_shift_tail(checkpoint, work, **options)
        folder = work / name.removeprefix("qwen36_")
        variants = ["dec"] if name == HEAD else [f"w{w}" for w in q.DEFAULT_WINDOWS]
        sources = list(_middle_copies(owners)) if name == MIDDLE else [owners[name]]
        sparse = {n.Name().decode(): [] for n in sources}
        for i, variant in enumerate(variants):
            sub = folder / variant
            final = q._run_tpuc_w4bf16(sub, name, folder / "q.txt", "bm1684x2", lower_env=env)
            if name != TAIL:
                final.write_text(_parallel_convs(final.read_text(), 3))
            count = len(_layout(owners[name]))
            template = q._cb_template(final, model, 0, count, network=name)
            path = codegen(template, model, 0, name, sub/"out", name, env)
            net, = q._cb_header(path)[2]
            if _io(net.Parameter(0)) != _io(owners[name].Parameter(i)):
                raise ValueError(f"Changed shift IO {name}/{variant}")
            profiles[name + "/" + variant] = compile_profile(sub / "out")
            for key in sparse:
                sparse[key].append(detach(path, sub/(key+".sparse"), owners[key], key))
            path.unlink()
            for npz in sub.glob("*.npz"):
                npz.unlink()
        for key, stages in sparse.items():
            paths.append(_combine(stages, out/(key+".bmodel")))
        shutil.rmtree(folder)
    return paths, profiles


def _check_cur_lse(text, batch):
    labels = dict(re.findall(r'(#loc\d+) = loc\("([^"]+)"\)', text))
    matched = set()
    for line in text.splitlines():
        if '"tpu.Add"' not in line:
            continue
        label = labels.get(line.rsplit("loc(", 1)[-1].split(")")[0], "")
        match = re.fullmatch(r"row(\d+)\.cur_lse[\d_]*", label)
        if match:
            if "xf32" not in line.split("->")[-1]:
                raise ValueError("Current-token LSE must remain FP32")
            matched.add(int(match[1]))
    if matched != set(range(batch)):
        raise ValueError("Missing current-token LSE rows")


def packed_fa(sub, batch, win, *, env=None):
    """Share IO tags for current rows and masks when six tags/slot no longer fit."""
    import numpy as np
    if batch not in PACKED or win not in q.DEFAULT_WINDOWS:
        raise ValueError("Invalid packed decode FA configuration")
    _, loc, _, top, importer, platform = q._mlir_env()
    name = f"qwen36_cb_fa_b{batch}"
    row = [[1, win, 2, 256], [1, win, 2, 256], [1, 1, 1, win//2],
           [1, 1, 2, 256], [1, 1, 2, 256], [1, 1, 1]]
    wide = batch > 4
    if wide:
        inputs = [[1, batch, 16, 256], [1, batch, 1, win//2],
                  [1, batch, 2, 256], [1, batch, 2, 256], [1, batch, 1]] + row[:2] * batch
        cast = range(5)
    else:
        inputs = [[1, batch, 16, 256]] + row * batch
        cast = [0] + [6*i+x for i in range(batch) for x in (4, 5, 6)]
    output = [1, batch, 4096]
    fp32 = ("cur_qk_mul", "cur_qk_sum", "cur_qk_sc", "cur_lse", "lse_cat", "lse_sm")
    (sub / "q.txt").write_text("".join(f"row{i}.{op} F32\n" for i in range(batch) for op in fp32))
    np.savez(sub / "w.npz")
    with importer(inputs, [output], name, platform.LLM_QUANTIZED,
                  ["F32"]*len(inputs), weight_file="w.npz") as m:
        args = [m.create_input_op(loc(f"in{i}"), i) for i in range(len(inputs))]
        for j in cast:
            args[j] = top.MulConstOp(m.get_tensor_type(inputs[j]), args[j], const_val=1.,
                                     loc=loc(f"bf16_{j}"), ip=m.insert_point).output
        rows = []
        for i in range(batch):
            prefix = f"row{i}."
            def lane(index):
                suffix = inputs[index][2:]
                return q._sl(m, top, loc, [1, 1] + suffix, args[index], [0, i] + [0]*len(suffix),
                             [1, i+1] + suffix, prefix + f"arg{index}")

            query = lane(0)
            if wide:
                operands = [*args[5+2*i:7+2*i], lane(1), lane(2), lane(3), lane(4)]
            else:
                operands = args[6*i+1:6*i+7]
            rows.append(q.emit_evenodd_splitk_fa(m, prefix, query, *operands, win, 16, 2, 256))
        result = top.ConcatOp(m.get_tensor_type(output), rows, axis=1, loc=loc("all"),
                              ip=m.insert_point).output
        m.create_return_op([result])
        (sub / (name + ".mlir")).write_text(m.print_module())
    target = sub / (name + ".bmodel")
    final = q._run_tpuc_w4bf16(sub, name, sub / "q.txt", "bm1684x2", out_bm=target,
                               bmodel_only=False, codegen_env=env)
    _check_cur_lse(final.read_text(), batch)
    net, = q._cb_header(target)[2]
    _static(net)
    if _io(net.Parameter(0)) != [(8, shape) for shape in inputs+[output]]:
        raise ValueError(f"Unexpected BF16 IO in {name}, W={win}")
    return target


def _segment_layout(batch, stage):
    """Pack three state rows per slot, freeing tags for the next Q/K/V projection."""
    x, conv = [1, batch, 2048], [3, 4, 8192]
    inputs = [[1, 5 * batch, 2048] if stage else x] + [conv, [3, 32, 128, 128]] * batch
    outputs = [x] + [conv] * batch
    if batch <= 4:
        inputs += [[1, batch, 1, 64]] * 2
        outputs += [[1, batch, 16, 256], [1, batch, 4096]] + [[1, 1, 2, 256]] * (2 * batch)
    if len(inputs) + len(outputs) > 26:
        raise ValueError("CV84X6 has 26 IO tags")
    return inputs, outputs


def _check_segment_states(text, batch):
    """An in-place recurrent write must hit the original IO tag with no scratch copy."""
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


def segment_graphs(checkpoint, model, owners, work, out, batch, env):
    """Fuse three GDN layers with the adjacent attention projections.

    Consume the preceding attention output, gate and residual in one bank.
    Up to four slots also emit the next Q, gate and per-slot K/V directly
    (6 + 5*batch IO tags). Wider batches use 2 + 3*batch tags and launch
    the existing pre graph separately.
    """
    import numpy as np

    if batch not in BATCHES:
        raise ValueError("Segment graphs support two through eight independent slots")
    merged = batch <= 4
    _, loc, _, top, importer, platform = q._mlir_env()
    cfg = json.loads((checkpoint / "config.json").read_text())
    reader = q.SafetensorsReader(checkpoint)
    x, att, conv, rec = [1, batch, 2048], [1, batch, 4096], [3, 4, 8192], [1, 32, 128, 128]
    profiles, paths = {}, []
    for stage, owner in enumerate((HEAD, MIDDLE)):
        name = f"qwen36_cb_segment_{stage}_b{batch}"
        sub = work / name
        sub.mkdir()
        weights, meta, lines = {}, dict(router_topk=static_router, decode_conv=decode_conv), []
        if stage:
            q._add_attn_post_weights(weights, meta, lines, reader, 3, cfg, 16)
        layers = range(stage*4, stage*4+3)
        for layer in layers:
            q._add_lin_layer_weights(weights, meta, lines, reader, layer, cfg, 16)
        if merged:
            q._add_attn_pre_weights(weights, meta, lines, reader, stage*4+3, cfg)
        np.savez(sub / "w.npz", **weights)
        del weights
        qt = sub / "q.txt"
        qt.write_text("".join(lines))
        inputs, outputs = _segment_layout(batch, stage)
        with importer(inputs, outputs, name, platform.LLM_QUANTIZED,
                      ["F32"]*len(inputs), weight_file="w.npz") as m:
            hidden, *args = [m.create_input_op(loc(f"in{i}"), i) for i in range(len(inputs))]
            if merged:
                args, cos, sin = args[:-2], args[-2], args[-1]
            if stage:
                def unpack(start, end, shape, tag):
                    sl = q._sl(m, top, loc, [1, end-start, 2048], hidden, [0, start, 0],
                               [1, end, 2048], tag+"s")
                    return top.ReshapeOp(m.get_tensor_type(shape), sl, shape=shape,
                                         loc=loc(tag), ip=m.insert_point).output
                attn = unpack(batch, 3 * batch, att, "att")
                gate = unpack(3 * batch, 5*batch, att, "gate")
                hidden = unpack(0, batch, x, "hid")
                gate = top.MulConstOp(m.get_tensor_type(att), gate, const_val=1.,
                                      loc=loc("gate_bf16"), ip=m.insert_point).output
                hidden, _ = q.emit_attn_mid_L(m, 3, hidden, attn, gate, meta, cfg, batch, decode=True)
            histories = [[] for _ in range(batch)]
            for j, layer in enumerate(layers):
                cv = [q._sl(m, top, loc, [1, 4, 8192], args[2*i], [j, 0, 0], [j+1, 4, 8192],
                            f"c{i}_{j}") for i in range(batch)]
                states = [
                    q._sl(m, top, loc, rec, args[2*i+1], [j, 0, 0, 0],
                          [j+1, 32, 128, 128], f"r{i}_{j}") for i in range(batch)]
                tensors = q._batch_gdn(m, hidden, cv, states, meta, cfg, layer=layer)
                hidden = tensors[0]
                for i, values in enumerate(histories):
                    values.append(tensors[i+1])
            history = [top.ConcatOp(m.get_tensor_type(conv), values, axis=0, loc=loc(f"conv{i}"),
                                    ip=m.insert_point).output for i, values in enumerate(histories)]
            results = [hidden, *history]
            if merged:
                query, key, value, gate = q.emit_attn_pre_L(
                    m, stage*4+3, hidden, cos, sin, meta, cfg, batch)
                results.extend((query, gate))
                for i in range(batch):
                    for tensor, suffix in ((key, "k"), (value, "v")):
                        results.append(q._sl(m, top, loc, [1, 1, 2, 256], tensor, [0, i, 0, 0],
                                             [1, i+1, 2, 256], f"{suffix}{i}"))
            m.create_return_op(results)
            (sub / (name + ".mlir")).write_text(m.print_module())

        def lower(opt):
            path = q._run_tpuc_w4bf16(sub, name, qt, "bm1684x2", lower_env=env, lg_opt=opt)
            lines = [line for line in path.read_text().splitlines() if '"tpu.RMSNorm"' in line]
            return path, lines

        # opt=2 makes the two-row Q/K global. Start from opt=1 there
        # and replay without local groups around the recurrent states.
        final, norms = lower(1 if batch == 2 else 2)
        if batch == 2 or any("ginfo =" in line for line in (norms[:-2] if merged else norms)):
            cache, = sub.glob("*.layer_group_cache.json")
            if not q._global_gdn(cache, keep_only_qk=batch == 2):
                raise ValueError(f"Cannot restore GDN reductions in {name}")
            final, norms = lower(4)
        final.write_text(_parallel_convs(final.read_text(), 3 * batch))
        _check_segment_states(final.read_text(), batch)
        if merged:
            q._check_batch_qk_norm("\n".join(norms[-3:]))
            norms = norms[:-2]
        if len(norms) != 9 + stage + int(merged) or any("ginfo =" in line for line in norms):
            raise ValueError(f"Unexpected RMSNorm grouping in {name}")
        nweights = 111 + 25 * stage + (5 if merged else 0)
        template = q._cb_template(final, model, 0, nweights, network=owner)
        graph = codegen(template, model, 0, name, sub / "out", owner, env)
        net, = q._cb_header(graph)[2]
        if _io(net.Parameter(0)) != [(8, shape) for shape in inputs+outputs]:
            raise ValueError(f"Unexpected BF16 IO in {name}")
        profiles[name] = compile_profile(sub / "out")
        copies = _middle_copies(owners) if stage else [owners[HEAD]]
        files = []
        for j, original in enumerate(copies):
            key = f"qwen36_cb_segment_{stage+j}_b{batch}"
            files.append(detach(graph, sub / (key + ".sparse"), original, key))
        paths.append(_combine(files, out / (name + ".bmodel")))
        shutil.rmtree(sub)
    return paths, profiles


def decode_conv(m, prefix, tag, history, row):
    """Produce the raw four-row history and the activated convolution result."""
    Location, loc, _, top, _, _ = q._mlir_env()
    from mlir.ir import ArrayAttr
    taps = [m.create_weight_op(f"{prefix}conv1d_k{i}.weight", [1, 1, 8192]) for i in range(4)]
    return top.CustomOp(
        [m.get_tensor_type([1, 4, 8192]), m.get_tensor_type([1, 8192])],
        [history, row, *taps], name="conv_decode", params=ArrayAttr.get([]),
        loc=Location.fused([loc(tag + "cseq"), loc(tag + "csilu")]), ip=m.insert_point,
    ).outputs


def _parallel_convs(text, expected):
    calls = [l for l in text.splitlines() if 'name = "conv_decode"' in l]
    if len(calls) != expected:
        raise ValueError(f"Expected {expected} decode convolutions, got {len(calls)}")
    for i, line in enumerate(calls):
        text = text.replace(line, _custom_parallel(line, "conv_decode", 6, 2, f"conv{i}_"))
    return text


def prefill_conv(m, prefix, projection, history, length):
    """Static BF16 four-tap convolution, activation and last four unmodified QKV rows."""
    Location, loc, _, top, _, _ = q._mlir_env()
    from mlir.ir import ArrayAttr
    if length not in q.DEFAULT_PREFILL_LENS or length < 4:
        raise ValueError("Expected a complete Qwen3.6 prefill tile")
    taps = [m.create_weight_op(f"{prefix}conv1d_k{i}.weight", [1, 1, 8192]) for i in range(4)]
    shapes = [[1, length, 16, 128]] * 2 + [[1, length, 32, 128], [1, length, 4096], [1, 4, 8192]]
    names = ("qr", "kr", "vr", "zact_bf16", "conv_out")
    return top.CustomOp(
        [m.get_tensor_type(shape) for shape in shapes], [projection, history, *taps],
        name="conv_pf", params=ArrayAttr.get([]), loc=Location.fused([loc(prefix + k) for k in names]),
        ip=m.insert_point,
    ).outputs


def _shared_chain(middle, source, result, length):
    """Check the data flow from gate/up to down through LayerGroup and core splits."""
    values, region = {source: "gu"}, None
    for line in middle.splitlines():
        if not line.strip() or line.strip().startswith("})"):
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
            if "offset = [0, 0, 0]" in line and f"ends = [1, {length}, 512]" in line:
                values[dest] = "gate"
            elif "offset = [0, 0, 512]" in line and f"ends = [1, {length}, 1024]" in line:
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


def _prefill_dense(text, layer, kind, length):
    """Use the original packed weights and full K on long PF stages only.

    This is specific to emit_{lin,attn}_* and emit_shared_router_L. Keep
    address assignment and weight packing in tpuc-opt. Fail on a different
    A16MatMul ABI or a changed gated-MLP pattern.
    """
    if length < (512 if kind == "pre" else 256):
        return text
    ops = [line for line in text.splitlines() if '"tpu.A16MatMul"' in line]
    expected = (2 if layer == 0 else 1) if kind == "pre" else 3
    if len(ops) != expected:
        raise ValueError("Unexpected prefill projections")

    def projection(line, k, n):
        match = re.fullmatch(
            r'      (%\d+) = "tpu.A16MatMul"\((.+?)\) '
            r'\{dq_type = "NONE", multicore = true, q_group_size = 128 : i64, '
            r'sign = true, w_transpose = true, weight_bits = 4 : i64\} : '
            r'\((.+?), none, none\) -> (tensor<[^>]+>) (loc\(.+\))', line)
        if not match:
            raise ValueError(f"Unsupported prefill matrix: {line}")
        name, args, signature, out, loc = match.groups()
        args = args.split(", ")
        types = re.findall(r"tensor<[^>]+>", signature)
        shapes = [t.split(",")[0] for t in types + [out]]
        if (len(args) != 5 or args[3] != args[4] or shapes != [
                f"tensor<1x{length}x{k}xbf16", f"tensor<{n}x{k // 2}xui8",
                f"tensor<16x{n // 16}x{k // 64}xbf16", f"tensor<1x{length}x{n}xbf16"]):
            raise ValueError("Unexpected packed prefill matrix")
        return name, args, types, out, loc

    def replace(kernel, inputs, types, result):
        name, args, _, out, loc = result
        operands = ", ".join([*inputs, args[-1]])
        signature = ", ".join([*types, "none"])
        call = (f'      {name} = "tpu.Custom"({operands}) {{name = "{kernel}", params = []}} '
                f': ({signature}) -> {out} {loc}')
        return _custom_parallel(call, kernel, len(inputs), 1, kernel)

    k, n = (2048, 12288 if layer == 0 else 9216) if kind == "pre" else (4096, 2048)
    first = projection(ops[0], k, n)
    text = text.replace(ops[0], replace("dense_pf", first[1][:3], first[2], first))
    if kind == "pre":
        return text

    # The compiler may shard SiLU and Mul four ways or leave either in
    # LayerGroup. Only remove a gated 512+512 split, up to (and including)
    # the shared down projection. Keep the separate BF16 shared gate.
    gu_name, gu, gu_types, _, _ = projection(ops[1], 2048, 1024)
    down = projection(ops[2], 512, 2048)
    start, end = text.index(ops[1]), text.index(ops[2])
    middle = text[start + len(ops[1]):end]
    if not _shared_chain(middle, gu_name, down[1][0], length):
        raise ValueError("Unsupported shared expert activation")
    call = replace("shared_pf", gu[:3] + down[1][1:3], gu_types + down[2][1:3], down)
    return text[:start] + call + text[end + len(ops[2]):]


def _prefill_templates(checkpoint, model, root, layer, kind, env):
    """Compile the two dense prefill graphs without copying the routed experts."""
    import numpy as np
    cfg = json.loads((checkpoint / "config.json").read_text())
    reader = q.SafetensorsReader(checkpoint)
    wd, meta, lines = {}, {"router_topk": static_router}, []
    if kind == "pre" and layer == 0:
        meta["prefill_conv"] = prefill_conv
    attention_pre = layer == 3 and kind == "pre"
    start = 0
    if layer == 0:
        add, emit = q._add_lin_layer_weights, q._build_and_fold_lin_prefill
        owner, count = HEAD, 37
    elif attention_pre:
        add, emit = q._add_attn_pre_weights, q._build_and_fold_attn_pre_prefill
        owner, start, count = TEMPLATES["pre"]
    elif layer == 3:
        add, emit = q._add_attn_post_weights, q._build_and_fold_attn_mid_prefill
        owner, count = MIDDLE, 25
    else:
        raise ValueError("Expected layer 0 or 3")
    if attention_pre:
        add(wd, meta, lines, reader, layer, cfg)
    else:
        add(wd, meta, lines, reader, layer, cfg, 16)
    np.savez(root / "w.npz", **{k: v for k, v in wd.items() if "exp_s" not in k})
    qt = root / "q.txt"
    qt.write_text("".join(lines))
    platform = q._mlir_env()[-1]
    emit(layer, root, qt, None, None, None, meta, cfg, q.DEFAULT_PREFILL_LENS, "bm1684x2",
         platform.LLM_QUANTIZED, True, [])
    name = f"qwen36_pf_L{layer}_{kind}"
    for length in q.DEFAULT_PREFILL_LENS:
        sub = root / f"pf_L{layer}_{kind}_n{length}"
        final = q._run_tpuc_w4bf16(sub, name, qt, "bm1684x2",
                                   lower_env=env if kind == "pre" else None)
        text = final.read_text()
        if "prefill_conv" in meta:
            text = _custom_parallel(text, "conv_pf", 6, 5)
        final.write_text(_prefill_dense(text, layer, kind, length))
        yield q._cb_template(final, model, start, count, network=owner)


def layer_graphs(checkpoint, model, owners, work, out, env, *, kind="mid"):
    """Specialise prefill projections, convolution, shared expert and router."""
    if kind not in ("pre", "mid"):
        raise ValueError("Expected pre or mid")
    profiles, paths = {}, []
    plans = [(HEAD, [(i, 37*i) for i in range(3)]),
             (MIDDLE, [(3, 0)] + [(i+4, 25+37*i) for i in range(3)]),
             (TAIL, [(39, 0)])]
    for source in (0, 3):
        if source == 3 and kind == "pre":
            plans = [(HEAD, [(3, 111)]), (MIDDLE, [(7, 136)])]
        root = work / f"prefill_{source}"
        root.mkdir()
        templates = list(_prefill_templates(checkpoint, model, root, source, kind, env))
        for owner, steps in plans:
            copies = list(_middle_copies(owners)) if owner == MIDDLE else [owners[owner]]
            for layer, start in steps:
                if (layer % 4 == 3) != (source == 3):
                    continue
                name = f"qwen36_pf_L{layer:02d}_{kind}"
                groups = {f"qwen36_pf_L{layer+4*j}_{kind}": [] for j in range(len(copies))}
                for i, (length, template) in enumerate(zip(q.DEFAULT_PREFILL_LENS, templates)):
                    sub = root / f"{name}_{length}"
                    text = template[0].replace(f"@qwen36_pf_L{source}_{kind}", "@" + name)
                    path = codegen((text, *template[1:]), model, start, name, sub, owner, env)
                    net, = q._cb_header(path)[2]
                    profiles[f"{name}/{length}"] = compile_profile(sub)
                    for copy, (alias, files) in zip(copies, groups.items()):
                        if _io(net.Parameter(0)) != _io(owners[alias].Parameter(i)):
                            raise ValueError(f"Changed prefill IO {alias}/{length}")
                        files.append(detach(path, sub / (alias + ".sparse"), copy, alias))
                    path.unlink()
                for alias, files in groups.items():
                    paths.append(_combine(files, out / (alias + ".bmodel")))
        shutil.rmtree(root)
    if len(paths) != 40:
        raise ValueError("Incomplete prefill layers")
    return paths, profiles


def conv_graphs(checkpoint, model, owners, work, out, env):
    return layer_graphs(checkpoint, model, owners, work, out, env, kind="pre")


def _key(stage):
    coeff = stage.CoeffMem()
    if not coeff:
        return None
    key = coeff.CheckCodeAsNumpy().tobytes()
    if not key:
        raise ValueError("Empty coefficient identifier")
    return key.hex()


def _inventory(model, *, replacing_pf_fa=False):
    _, _, nets = q._cb_header(model)
    names = {net.Name().decode(): net for net in nets}
    if len(names) != len(nets):
        raise ValueError(f"Duplicate network in {model}")
    for name, net in names.items():
        # The old volume contains eight asymmetric PF mask stages. The
        # engine skips them. Drop them here, then audit every output stage.
        if replacing_pf_fa and name == "qwen36_pf_fa":
            continue
        _static(net)
    return names


def _prepare_base(path, replacements):
    """Remove replaced graphs from a *private* copy before model_tool repacks it.

    Keep at least one live reference to every coefficient bank. For example,
    replacing both shift_tail and every layer-39 PF/CB consumer can otherwise
    orphan the final bank. Temporarily retain a small graph with a distinct
    name in that case. It is removed after all aliases have been rebound.
    """
    from debugger import bmodel_fbs as fb
    _, data, nets = q._cb_header(path)
    root = fb.Model.GetRootAsModel(data, 0)
    vector = root._tab.Vector(root._tab.Offset(12))
    if struct.unpack_from("<I", data, vector-4)[0] != len(nets):
        raise ValueError("Invalid Net vector")
    banks, kept = {}, []
    for net in nets:
        key = _key(net.Parameter(0))
        if key:
            banks.setdefault(key, []).append(net)
        if net.Name().decode() not in replacements:
            kept.append(net)
    temporary = []
    for bank in banks.values():
        if any(n in kept for n in bank):
            continue
        net = min(bank, key=lambda n: n.ParameterLength())
        name = f"temp_{len(temporary)}"
        _rename(data, net, name)
        temporary.append(name)
        kept.append(net)
    # Keep coefficient order stable across builds even if the first user of
    # a shared bank changed. Every reference remains a forward FlatBuffer offset.
    order = {key: i for i, key in enumerate(banks)}
    kept.sort(key=lambda n: order.get(_key(n.Parameter(0)), len(order)))
    struct.pack_into("<I", data, vector-4, len(kept))
    for i, net in enumerate(kept):
        slot = vector + 4*i
        struct.pack_into("<I", data, slot, net._tab.Pos - slot)
    data[vector+len(kept)*4:vector+len(nets)*4] = bytes(4*(len(nets)-len(kept)))
    with path.open("r+b") as f:
        f.seek(64)
        f.write(data)
    q._cb_references(path, restore=False)
    return temporary


def coefficient_hashes(path):
    """Read every original bank once. Check every physical alias and its bounds."""
    _, buf, nets = q._cb_header(path)
    blocks = {}
    for net in nets:
        for i in range(net.ParameterLength()):
            stage = net.Parameter(i)
            key = _key(stage)
            if key is None:
                continue
            block = stage.CoeffMem().BinaryCoeff()
            start, size = block.Start()+64+len(buf), block.Size()
            if (not size or start+size > path.stat().st_size or
                    blocks.setdefault(key, (start, size)) != (start, size)):
                raise ValueError(f"Invalid coefficient reference in {net.Name()}[{i}]")
    result = {}
    with path.open("rb") as f:
        for key, (offset, size) in sorted(blocks.items(), key=lambda item: item[1]):
            f.seek(offset)
            h = hashlib.sha256()
            remaining = size
            while remaining:
                chunk = f.read(min(8 << 20, remaining))
                if not chunk:
                    raise EOFError(f"Truncated coefficient bank in {path}")
                h.update(chunk)
                remaining -= len(chunk)
            result[key] = {"bytes": size, "sha256": h.hexdigest()}
    return result


def _private_copy(model, dest):
    """model_tool needs a writable copy even for a read-only source volume."""
    subprocess.run(["cp", "--reflink=auto", "--", model, dest], check=True)
    dest.chmod(0o600)


def assemble(model, parts, out):
    """Combine sparse graphs with the immutable original volume and audit all owners."""
    additions = {}
    for path in parts:
        for key, net in _inventory(path).items():
            if key in additions:
                raise ValueError(f"Repeated replacement for {key}")
            additions[key] = net
    if not additions:
        raise ValueError("No replacement networks")
    old = _inventory(model, replacing_pf_fa="qwen36_pf_fa" in additions)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        base = Path(temp) / "base.bmodel"
        _private_copy(model, base)
        temporary = _prepare_base(base, additions)
        _combine([base, *parts], out)
        q._cb_references(out, restore=True)
        for name in temporary:
            _strip_net_from_bmodel_inplace(out, name)
    merged = _inventory(out)
    if merged.keys() != old.keys() | additions.keys():
        raise ValueError("Merged network inventory mismatch")
    for key, net in merged.items():
        source = additions.get(key, old.get(key))
        if net.ParameterLength() != source.ParameterLength():
            raise ValueError(f"Stage count changed in {key}")
        for i in range(net.ParameterLength()):
            after, before = net.Parameter(i), source.Parameter(i)
            if _key(after) != _key(before) or _io(after) != _io(before):
                raise ValueError(f"Bad stage mapping for {key}[{i}]")
            if key in old and _key(after) != _key(old[key].Parameter(0)):
                raise ValueError(f"Changed coefficient bank for {key}")
    hashes = coefficient_hashes(out)
    if hashes != coefficient_hashes(model):
        raise ValueError("The original coefficient bytes were not preserved")
    info = subprocess.check_output(["model_tool", "--info", out], text=True)
    q.verify_zero_host_mem(info)
    return merged, hashes, info


def _check_base(manifest, cfg):
    """Only accept the exact 128K architecture and packing this pass targets."""
    name = manifest.get("model")
    if not isinstance(name, str) or Path(name).name != name or Path(name).suffix != ".bmodel":
        raise ValueError("Expected a BModel filename in the volume")
    expected = {
        "schema": "qwen36-moe-fused4-v1", "indexer": "qwen36-moe-fused4",
        "capacity": 131072, "windows": list(q.DEFAULT_WINDOWS), "network_count": 204,
        "gdn_lens": [4, 16, 64, 256, 512], "gdn_chunk_size": 32,
        "decode_batches": [2, 4], "prefill_lens": list(q.DEFAULT_PREFILL_LENS),
        "embed_file": "embed_bf16.bin", "embed_layout": "cpu_bf16", "lm_head_quantize": "bf16",
        "has_vit": True, "vit_static": True, "vit_buckets": [256, 576, 768, 1024, 1536, 2304],
        "lm_head_argmax": True, "batched_prefill": True, "split_k_mode": "even_odd_lse",
    }
    dims = {"num_experts": 256, "num_experts_per_tok": 8, "hidden_size": 2048,
            "moe_intermediate_size": 512, "vocab_size": 248320}
    for key, value in {**expected, **dims}.items():
        if manifest.get(key) != value:
            raise ValueError(f"Unsupported base {key}: {manifest.get(key)}")
    tc = q._text_cfg(cfg)
    dims.update(num_attention_heads=16, num_key_value_heads=2, head_dim=256,
                linear_num_key_heads=16, linear_num_value_heads=32, linear_key_head_dim=128,
                linear_value_head_dim=128, linear_conv_kernel_dim=4)
    for key, value in dims.items():
        if tc.get(key) != value:
            raise ValueError(f"Unexpected checkpoint {key}")
    if tc.get("layer_types") != (["linear_attention"] * 3 + ["full_attention"]) * 10:
        raise ValueError("Expected ten blocks of three linear and one full attention layer")


def _expert_lengths(count):
    if count not in EXPERT_WIDTHS:
        raise ValueError(f"Unsupported group of {count} experts")
    # Four or more experts occupy whole cores and need no row alignment.
    small = [1, 2, 4, 8, 12] if count >= 4 else []
    return small + list(range(16, 1024 // min(count, 4) + 1, 16))


def _custom_mlir(name, kernel, inputs, results, *, w4=False):
    """A weight-free IO_TAG graph. Each kernel partitions rows or heads internally."""
    names, types = zip(*inputs)
    labels, targets = zip(*results)
    args = ", ".join(f"%arg{i}: {t}" for i, t in enumerate(types))
    ops = ", ".join("%" + k for k in names)
    tensors = ", ".join(types)
    outputs = ", ".join(targets)
    multiple = len(results) > 1
    shape = f"({outputs})" if multiple else outputs
    arity = f":{len(results)}" if multiple else ""
    values = ", ".join(f"%ret#{i}" for i in range(len(results))) if multiple else "%ret"
    loc = f"loc(fused{json.dumps(labels)})" if multiple else f'loc("{labels[0]}")'
    mode = "W4BF16" if w4 else "BF16"
    start = (
        f'module @{name} attributes {{module.FLOPs = 0 : i64, module.addr_mode = "io_tag", '
        'module.asymmetric = false, module.chip = "bm1684x2", module.cores = 4 : i64, '
        "module.devices = 1 : i64, module.high_precision = false, "
        f'module.inputs = {json.dumps(names)}, module.mode = "{mode}", '
        f'module.outputs = {json.dumps(labels)}, module.platform = "LLM", '
        f'module.q_group_size = {128 if w4 else 0} : i64, module.q_symmetric = {str(w4).lower()}, '
        'module.state = "TPU_REORDERED", module.weight_file = ""} {'
    )
    lines = [start, f"  func.func @main({args}) -> {shape} {{", '    %none = "top.None"() : () -> none']
    for i, (n, t) in enumerate(inputs):
        lines.append(f'    %{n} = "top.Input"(%arg{i}) : ({t}) -> {t} loc("{n}")')
    lines.extend([
        f'    %ret{arity} = "tpu.Custom"({ops}, %none) {{name = "{kernel}", params = []}} '
        f": ({tensors}, none) -> {shape} {loc}",
        f"    return {values} : {outputs}",
        "  }",
        "}",
    ])
    return "\n".join(lines) + "\n"


def _expert_mlir(name, count, rows):
    if rows not in _expert_lengths(count):
        raise ValueError(f"Invalid expert tile {count}x{rows}")
    hidden = f"tensor<{count}x{rows}x2048xbf16>"
    inputs = [("x_all", hidden)]
    for i in range(count):
        suffix = str(i) if count > 1 else ""
        inputs.extend([
            ("weights" + suffix, "tensor<517x512x1024xui8>"),
            ("scales" + suffix, "tensor<25281x8192xbf16>"),
        ])
    return _custom_mlir(name, "moe_pf", inputs, [("y_all" if count > 1 else "down0", hidden)], w4=True)


def _gdn_mlir(length):
    """The ten-input IO_TAG contract matches the generic chunked GDN stages."""
    if length not in GDN_TILES:
        raise ValueError(f"Unexpected GDN length {length}")
    names = ["q", "k", "v", "g", "beta", "r0", "tril_t", "tril_inc", "block_masks", "eye"]
    shapes = (
        [(1, length, 16, 128)] * 2
        + [(1, length, 32, 128)]
        + [(1, length, 32)] * 2
        + [(1, 32, 128, 128), (32, 32), (1, 1, 32, 32), (4, 1, 32, 32), (1, 1, 32, 32)]
    )
    types = ["tensor<" + "x".join(map(str, shape)) + "xbf16>" for shape in shapes]
    return _custom_mlir("qwen36_pf_gdn", "gdn_recur", list(zip(names, types)),
                        [("gdn.or_out", types[2]), ("gdn.Sout", types[5])])


def _custom_parallel(text, kernel, inputs, outputs, prefix="run"):
    """Each PE writes a disjoint slice. Wrap after address assignment to
    avoid a second generic split or private scratch for each result.
    """
    calls = [line for line in text.splitlines() if '"tpu.Custom"' in line]
    if len(calls) != 1 or f'name = "{kernel}"' not in calls[0]:
        raise ValueError(f"Expected one {kernel} call")
    line = calls[0]
    arity = f":{outputs}" if outputs > 1 else ""
    match = re.fullmatch(
        r'\s*(%\d+)' + arity + r' = "tpu.Custom"\((.*?), (%\d+)\) (\{.*?\}) : '
        r"\((.*?), none\) -> (.*?) (loc\(.*\))",
        line,
    )
    if not match:
        raise ValueError(f"Unsupported tpu.Custom form for {kernel}")
    result, operands, none, attrs, types, out, loc = match.groups()
    if (len(operands.split(",")) != inputs or types.count("tensor<") != inputs
            or out.count("tensor<") != outputs or out.startswith("(") != (outputs > 1)):
        raise ValueError(f"Unexpected {kernel} signature")
    parallel = [f'      {result}{arity} = "tpu.CoreParallel"({operands}) ({{']
    for i in range(4):
        parallel.append(
            f'        %{prefix}{i}{arity} = "tpu.Custom"({operands}, {none}) {attrs} '
            f": ({types}, none) -> {out} {loc}"
        )
    values = ", ".join(f"%{prefix}0#{i}" for i in range(outputs)) if outputs > 1 else f"%{prefix}0"
    signature = out if outputs > 1 else f"({out})"
    parallel.append(f'        "tpu.Yield"({values}) : {signature} -> () {loc}')
    parallel.append(f"      }}) {{offset = 0 : i64, size = 4 : i64}} : ({types}) -> {out} {loc}")
    return text.replace(line, "\n".join(parallel))


def _kernel_env(work, env=None, *, kernels=("experts", "conv", "route", "dconv", "lm", "kv", "dense")):
    """Use the CV84X6 kernel API in the same wheel as tpuc-opt."""
    root = Path(os.environ["TPUC_ROOT"])
    project = Path(os.environ.get("PPL_PROJECT_ROOT", root / "cross_toolchains/ppl_compile"))
    headers = project / "deps/chip/tpub_9_3/TPU1686/kernel/include"
    repo = Path(__file__).resolve().parents[2]
    sources = [Path(__file__).with_name("ppl") / f"qwen36_{key}.cpp" for key in kernels]
    work.mkdir(parents=True)
    lib = work / "libbackend_custom.so"
    subprocess.run(["g++", "-O2", "-std=c++17", "-D__bm1684x2__", "-DSOPHON", "-shared",
                    "-fPIC", "-I", repo / "include", "-I", headers, *sources, "-L", root / "lib",
                    "-lbackend_bm1684x2", "-o", lib], check=True)
    (work / "libplugin_custom.so").symlink_to(lib.name)
    env = (env if env is not None else os.environ).copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(work), env.get("LD_LIBRARY_PATH"))))
    return env


def _gdn_env(work):
    """Build both custom-op entry points locally. No changes to the installation."""
    root = Path(os.environ["TPUC_ROOT"])
    folder = Path(__file__).with_name("ppl")
    lib = _build_kernel(work, folder / "gdn_recur.pl", "gdn_recur", adapter=folder / "gdn_recur.cpp")
    env = _jit_environment(lib.parent)
    env["LD_PRELOAD"] = f"{lib}:{root}/lib/libppl_host.so"
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(work), env.get("LD_LIBRARY_PATH"))))
    return env


def _custom_stage(sub, name, text, kernel, inputs, outputs, env):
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
        cwd=sub,
        env=env,
        check=True,
        timeout=180,
    )
    (sub / "parallel.mlir").write_text(_custom_parallel((sub / "final.mlir").read_text(), kernel, inputs, outputs))
    out = sub / (name + ".bmodel")
    flags = f"--codegen=model_file={out.name} embed_debug_info=False model_version=latest bmodel_only=False gdma_check=False rvti=False"
    subprocess.run(
        ["tpuc-opt", "parallel.mlir", flags, "-o", "/dev/null"],
        cwd=sub,
        env=env,
        check=True,
        timeout=180,
    )
    _check_calls(sub, kernel, 4)
    return out


def gdn_graphs(checkpoint, work, manifest):
    """Retain the generic L=4/16 solves and fuse C=32 through the largest prefill."""
    env = _gdn_env(work)
    name = "qwen36_pf_gdn"
    small = q.build_pf_gdn(checkpoint, work / "small", lens=(4, 16))
    stages = [small]
    profiles = {
        f"{name}/{length}": compile_profile(work / "small/pf_gdn" / f"n{length}") for length in (4, 16)
    }
    for length in GDN_TILES:
        sub = work / "pf_gdn" / f"n{length}"
        out = _custom_stage(sub, name, _gdn_mlir(length), "gdn_recur", 10, 2, env)
        profiles[f"{name}/{length}"] = compile_profile(sub)
        stages.append(out)
    model = _combine(stages, work / (name + ".bmodel"))
    net = _inventory(model)[name]
    manifest["gdn_lens"] = [4, 16, *GDN_TILES]
    if net.ParameterLength() != len(profiles):
        raise ValueError("Missing GDN stage")
    for i, length in enumerate(manifest["gdn_lens"]):
        stage = net.Parameter(i)
        if _key(stage) is not None or _io(stage)[0] != (8, [1, length, 16, 128]):
            raise ValueError(f"Unexpected GDN stage at length {length}")
    return [model], profiles


def expert_graphs(work, manifest, env):
    """Tile the original group-128 weights and scales without host repacking."""
    paths, profiles = [], {}
    for count in EXPERT_WIDTHS:
        sizes = _expert_lengths(count)
        name = "qwen36_pf_expert_mlp" + (f"_{count}x" if count > 1 else "")
        stages = []
        for m in sizes:
            sub = work / name / f"m{m}"
            text = _expert_mlir(name, count, m)
            stages.append(_custom_stage(sub, name, text, "moe_pf", 1 + 2 * count, 1, env))
            profiles[f"{name}/{m}"] = compile_profile(sub)
        dest = _combine(stages, work / (name + ".bmodel")) if len(stages) > 1 else stages[0]
        net = _inventory(dest)[name]
        if net.ParameterLength() != len(sizes):
            raise ValueError(f"Missing expert stage in {name}")
        for i, m in enumerate(sizes):
            stage = net.Parameter(i)
            x = (8, [count, m, 2048])
            bank = [(3, [517, 512, 1024]), (8, [25281, 8192])]
            if _key(stage) is not None or _io(stage) != [x, *bank * count, x]:
                raise ValueError(f"Wrong expert stage in {name} at {m}")
        paths.append(dest)
        manifest[name.removeprefix("qwen36_pf_") + "_lens"] = sizes
    return paths, profiles


def row_graphs(checkpoint, work, manifest):
    """Gather the selected expert rows into either of two 8K banks."""
    # Small buckets reduce padding on the last wave. Use the same
    # 2048-token source layout for every static destination size.
    sizes = [128, 256, 384, 512, 768, *range(1024, 8193, 512)]
    name = "qwen36_pf_row_gather"
    model = q.build_pf_row_gather(checkpoint, work, lens=sizes, src_rows=2048)
    net = _inventory(model)[name]
    if net.ParameterLength() != len(sizes):
        raise ValueError("Missing expert row gather stage")
    profiles = {}
    for i, rows in enumerate(sizes):
        st = net.Parameter(i)
        if _key(st) is not None or _io(st) != [(8, [2048, 2048]), (6, [rows]), (8, [rows, 2048])]:
            raise ValueError(f"Invalid expert row gather layout at {rows}")
        profiles[f"{name}/{rows}"] = compile_profile(work / "pf_row_gather" / f"r{rows}")
    manifest["pf_row_gather_lens"] = sizes
    return [model], profiles


def kv_graphs(work, manifest, env):
    """Pack only complete pages below the previous decode window.

    Decode operates on even/odd pairs. Verify its compile-time prefix
    table before emitting any graph with the new addressing convention.
    """
    src = Path(__file__).with_name("ppl") / "qwen36_decode.pl"
    table = re.findall(r"if \(kvm == (\d+)\) prefix = (\d+);", src.read_text())
    expected = [(str(w // 2), str(prev // 4096 * 2048))
                for prev, w in zip(q.DEFAULT_WINDOWS, q.DEFAULT_WINDOWS[1:]) if prev >= 8192]
    if table != expected or tuple(manifest["windows"]) != q.DEFAULT_WINDOWS:
        raise ValueError("Incompatible Split-K page boundaries")
    paths, profiles = [], {}
    for kernel in ("kv_pack", "kv_unpack"):
        name = "qwen36_" + kernel
        parts = []
        for pages in (1, 2, 4, 8, 16):
            ty = f"tensor<{pages}x4096x512xbf16>"
            text = _custom_mlir(name, kernel, [(f"x{i}", ty) for i in range(4)],
                                [(f"y{i}", ty) for i in range(4)])
            sub = work / name / str(pages)
            path = _custom_stage(sub, name, text, kernel, 4, 4, env)
            net = _inventory(path)[name]
            if _io(net.Parameter(0)) != [(8, [pages, 4096, 512])] * 8:
                raise ValueError(f"Invalid KV IO for {name}/{pages}")
            profiles[f"{name}/{pages}"] = compile_profile(sub)
            parts.append(path)
        paths.append(_combine(parts, work / (name + ".bmodel")))
    manifest["kv_page_rows"] = 4096
    return paths, profiles


def mask_configs():
    # Mirror select_prefill_fa. Preserve the selected query tile and the
    # reduction along K. The added windows only drop completely masked tiles
    # at the end of a bucket, without growing the maximum mask workspace.
    original = [(m, k) for m, k in q.default_fa_mask_configs() if m >= 64 or k <= m * 4160]
    # Each range interpolates between successive original windows (which
    # already cover 24K, 48K and 96K with 256 tokens of padding).
    middle = [(256, k) for k in range(18432, 32768, 2048) if k != 24576]
    middle += [(128, k) for k in range(34816, 65536, 2048) if k != 49152]
    middle += [(64, k) for k in range(69632, 131072, 4096) if k != 98304]
    return original + middle


def _causal_traffic(m, k):
    """Bytes read per core. Each pair of opposite rows has a constant K sum."""
    tile = min(m, 64)
    kv_rows = k if m <= 64 else (m // 256) * (2 * (k - m) + m + tile)
    return m * 1024 * 2 + kv_rows * 512 * 2 + tile * tile * 4


def causal_graphs(checkpoint, work, env):
    configs = q.DEFAULT_FA_CAUSAL_CONFIGS
    path = q.build_pf_fa_causal(checkpoint, work, configs=configs, codegen_env=env)
    net = _inventory(path)["qwen36_pf_fa_causal"]
    if net.ParameterLength() != len(configs):
        raise ValueError("Missing causal attention stage")
    profiles = {}
    for i, (m, k) in enumerate(configs):
        stage = net.Parameter(i)
        shapes = [[1, m, 16, 256], [1, k, 2, 256], [1, k, 2, 256], [1, m, 4096]]
        if _key(stage) is None or _io(stage) != [(8, shape) for shape in shapes]:
            raise ValueError(f"Invalid causal attention layout at {m}/{k}")
        sub = work / "pf_fa_causal" / f"q{m}_k{k}"
        _check_calls(sub, "qwen36_causal", 4)
        cores = compile_profile(sub)
        if (any(core["s2l"] != _causal_traffic(m, k) for core in cores)
                or len({core["end"] for core in cores}) != 1):
            raise ValueError(f"Unbalanced causal attention at {m}/{k}")
        profiles[f"qwen36_pf_fa_causal/{m}/{k}"] = cores
    return [path], profiles


def prefill_graphs(checkpoint, work, manifest, env):
    configs = mask_configs()
    paths = [q.build_pf_fa(checkpoint, work, configs=configs, codegen_env=env)]
    net = _inventory(paths[0])["qwen36_pf_fa"]
    if net.ParameterLength() != len(configs):
        raise ValueError("Missing masked attention stage")
    manifest["fa_configs"] = [list(x) for x in configs]
    profiles = {}
    for i, (m, k) in enumerate(configs):
        stage = net.Parameter(i)
        shapes = [[1, m, 16, 256], [1, k, 2, 256], [1, k, 2, 256], [1, 1, m, k], [1, m, 4096]]
        if _key(stage) is not None or _io(stage) != [(8, shape) for shape in shapes]:
            raise ValueError(f"Invalid masked attention layout at {m}/{k}")
        sub = work / "pf_fa" / f"q{m}_k{k}"
        _check_calls(sub, "qwen36_prefill", 1)
        cores = compile_profile(sub)
        # One quarter of Q, one K and V head and the assigned mask rows
        # must be read by each core. Exclude writes (barriers can carry
        # stale store sizes in the wheel's traffic totals).
        rows = m if m < 64 else m // 2
        expected = 2 * (m * 1024 + k * (512 + rows))
        if any(core["s2l"] != expected for core in cores):
            raise ValueError(f"Unexpected masked attention traffic at {m}/{k}")
        profiles[f"qwen36_pf_fa/{m}/{k}"] = cores
    return paths, profiles


def attention_graphs(checkpoint, work, out, env):
    paths, profiles = [], {}
    for batch in (1, *PACKED):
        name = "qwen36_cb_fa" + (f"_b{batch}" if batch != 1 else "")
        stages = []
        for win in q.DEFAULT_WINDOWS:
            sub = work / name / str(win)
            sub.mkdir(parents=True)
            if batch == 1:
                q._lower_cb(checkpoint, sub, "fa", 2, win, codegen_env=env)
                stages.append(sub / (name + ".bmodel"))
            else:
                stages.append(packed_fa(sub, batch, win, env=env))
            _check_calls(sub, "qwen36_decode", batch)
            profiles[f"{name}/{win}"] = compile_profile(sub)
        paths.append(_combine(stages, out / (name + ".bmodel")))
        shutil.rmtree(work / name)
    return paths, profiles


def _parallel_lm(text):
    """Keep RMSNorm and all six outputs. Assign one vocabulary shard to each core."""
    ops = re.findall(r'"tpu\.(\w+)"\(', text)
    expected = (["RMSNorm", "Reshape"] + 4 * ["MatMul"] + 4 * ["Reshape"]
                + ["Group"] + 4 * ["Load"] + ["Concat", "Cast", "Store", "Yield", "Arg"])
    labels = [f"lm_p{i}" for i in range(4)]
    previous = json.dumps(labels + ["lm_am", "lm_am"])
    current = json.dumps(labels + ["lm_am_value", "lm_am_index"])
    if ops != expected or previous not in text:
        raise ValueError("Expected the BF16 lm_head with four logits and first ArgMax")
    layers = [line for line in text.splitlines() if '"tpu.MatMul"(' in line]
    arg, = [line for line in text.splitlines() if '"tpu.Arg"(' in line]
    if not all(k in arg for k in ('mode = "ArgMax"', 'axis = 2 : i64', 'select_last_index = false')):
        raise ValueError("Unexpected lm_head ArgMax")
    inputs, outputs = [], []
    for i, line in enumerate(layers):
        prefix = f'%{8+i} = "tpu.MatMul"(%7, %{2+i}, %0, %0, %0)'
        if not all(k in line for k in (prefix, "right_transpose = true", "left_transpose = false",
                                       "output_transpose = false", "do_relu = false")):
            raise ValueError("Unexpected lm_head projection or weight order")
        hidden, weight, logits = re.findall(r"tensor<[^>]+>", line)
        if not i:
            inputs.append(hidden)
        if hidden != inputs[0] or not weight.startswith("tensor<62080x2048xbf16,"):
            raise ValueError("Inconsistent lm_head weights")
        inputs.append(weight)
        outputs.append(logits)
    batch = re.match(r"tensor<([1-8])x2048xbf16,", inputs[0])
    if not batch:
        raise ValueError("Expected one to eight rows of BF16 hidden states")
    rows = int(batch[1])
    source, indices, values = re.findall(r"tensor<[^>]+>", arg)
    if (not all(t.startswith(f"tensor<{rows}x62080xbf16,") for t in outputs)
            or not source.startswith(f"tensor<{rows}x4x62080xf32,")
            or not indices.startswith(f"tensor<{rows}x4xi32,")
            or not values.startswith(f"tensor<{rows}x4xf32,")):
        raise ValueError("Unexpected BF16 logits or FP32/INT32 ArgMax layout")
    outputs.extend([values, indices])
    # The stock Arg names both results lm_am. The fused op must have distinct
    # locations because MLIR deduplicates an adjacent pair of identical names.
    before = "%8, %9, %10, %11, %values, %indices"
    after = ", ".join(f"%8#{i}" for i in range(6))
    ret = f"      return {before} : {', '.join(outputs)}"
    if ret not in text:
        raise ValueError("Unexpected lm_head return order")
    call = ('      %8:6 = "tpu.Custom"(%7, %2, %3, %4, %5, %0) {name = "lm_chunk", params = []} '
            f": ({', '.join(inputs)}, none) -> ({', '.join(outputs)}) loc(fused{current})")
    return (text[:text.index(layers[0])].replace(previous, current)
            + _custom_parallel(call, "lm_chunk", 5, 6) + "\n"
            + text[text.index(ret):].replace(before, after, 1))


def _lm_graph(final, path, model, name, sub, env):
    """The stock lowering removes its npz. Use only the verified base bank."""
    import numpy as np
    text = final.read_text()
    base, size, filename, _, _, weights = q.parse_final_mlir_weights(text)
    raw, layout = q._cb_owner(model, LM)
    if (size != len(raw) or len(layout) != 5 or len(weights) != 5
            or not np.array_equal(q._cb_owner(path)[0], raw)):
        raise ValueError(f"BF16 coefficient mismatch in {name}")
    slots = {}
    for i, (key, (_, shape, address, _)) in enumerate(weights.items()):
        _, offset, length = layout[i]
        expected = ("2048xbf16", 4096) if not i else ("62080x2048xbf16", 62080 * 4096)
        if (shape, length) != expected or address != base + offset:
            raise ValueError(f"Unexpected weight {key} in {name}")
        slots[key] = (i, address, shape, length)
    template = (_parallel_lm(text), base, size, filename, slots, {}, layout)
    result = q._cb_codegen(template, model, 0, name, sub, network=LM, codegen_env=env)
    _check_calls(sub, "lm_chunk", 4)
    if _io(_inventory(result)[name].Parameter(0)) != _io(_inventory(path)[name].Parameter(0)):
        raise ValueError(f"Changed lm_head output contract in {name}")
    return result


def lm_graphs(checkpoint, model, owners, work, out, env):
    paths, profiles = [], {}
    for batch in (1, *BATCHES):
        name = LM if batch == 1 else f"{LM}_b{batch}"
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            folder = Path(tmp)
            stock = q.build_lm_head(checkpoint, folder, batch=batch)
            final, = (folder / "lm_head_bf16").glob("*final.mlir")
            sub = folder / "kernel"
            result = _lm_graph(final, stock, model, name, sub, env)
            profiles[name] = compile_profile(sub)
            paths.append(detach(result, out / (name + ".bmodel"), owners[LM], name))
    return paths, profiles


def batch_graphs(checkpoint, model, owners, work, out, env, segments):
    paths, profiles = [], {}
    for batch in BATCHES:
        print(f"Compiling decode width {batch}", flush=True)
        sub = work / f"batch{batch}"
        extend = batch not in (2, 4)
        for kind in ("gdn", "post", "pre") if extend else ("gdn", "post"):
            q._lower_cb(checkpoint, sub / f"{kind}{batch}", kind, batch, router_topk=static_router,
                        packed_current=kind == "pre" and batch > 4 and batch in PACKED)
        path = out / f"cb{batch}.bmodel"
        profiles.update(cb_graphs(model, owners, sub, path, batch, env=env, extend=extend))
        paths.append(path)
        if batch in segments:
            shutil.rmtree(sub)
            sub.mkdir()
            graphs, timing = segment_graphs(checkpoint, model, owners, sub, out, batch, env)
            paths.extend(graphs)
            profiles.update(timing)
        shutil.rmtree(sub)
    return paths, profiles


def _sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(8 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def _write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def upgrade(checkpoint, base, output, scratch, *, segments=BATCHES):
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
    embed = base / manifest["embed_file"]
    with embed.open("rb") as f:
        header = f.read(64)
    if (embed.stat().st_size != 64 + 248320 * 2048 * 2 or
            struct.unpack_from("<4s6I", header) != (b"EMBF", 1, 248320, 2048, 0, 4096, 64)):
        raise ValueError("Unexpected BF16 embedding layout")
    model = base / manifest["model"]
    q._verify_cb_model(model)
    owners = _inventory(model, replacing_pf_fa=True)
    _check_zero_points(model)
    for name, layers in [(HEAD, 3), *((MIDDLE[:-1] + str(i), 4) for i in range(9)), (TAIL, 1)]:
        block = owners[name].Parameter(0).CoeffMem()
        _check_expert_layout(_locations(block), block.BinaryCoeff().Size(), name, layers)
    if not set(q.expected_network_names(cfg)).issubset(owners):
        raise ValueError("Incomplete base network inventory")
    output.parent.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as temp, \
            tempfile.TemporaryDirectory(dir=output.parent) as staging:
        work, stage = Path(temp), Path(staging)
        dest = stage / "volume"
        dest.mkdir()
        parts, profiles = [], {}
        env = _kernel_env(work / "plugin", compile_ppl(work, router=True, decode=True))
        pf_env = compile_ppl(work, attention="qwen36_prefill")
        causal_env = compile_ppl(work, attention="qwen36_causal")
        for builder, args in (
            (gdn_graphs, (checkpoint, work, manifest)),
            (expert_graphs, (work, manifest, env)),
            (kv_graphs, (work, manifest, env)),
            (row_graphs, (checkpoint, work, manifest)),
            (prefill_graphs, (checkpoint, work, manifest, pf_env)),
            (causal_graphs, (checkpoint, work, causal_env)),
            (attention_graphs, (checkpoint, work, work, env)),
            (lm_graphs, (checkpoint, model, owners, work, work, env)),
            (shift_graphs, (checkpoint, model, owners, work, work, env)),
            (conv_graphs, (checkpoint, model, owners, work, work, env)),
            (layer_graphs, (checkpoint, model, owners, work, work, env)),
            (batch_graphs, (checkpoint, model, owners, work, work, env, segments)),
        ):
            print(f"Building {builder.__name__}", flush=True)
            graphs, timing = builder(*args)
            if profiles.keys() & timing.keys():
                raise ValueError("Duplicate compiler profile")
            parts.extend(graphs)
            profiles.update(timing)
        out = dest / model.name
        merged, hashes, info = assemble(model, parts, out)
        q._verify_cb_model(out, batches=BATCHES, packed=PACKED, segmented=segments,
                           wide_experts=tuple(w for w in EXPERT_WIDTHS if w > 4), kv_pages=True)
        manifest.update(network_count=len(merged), decode_batches=list(BATCHES),
                        cb_fa_batches=list(PACKED), cb_segment_batches=list(segments))
        shutil.copytree(base / "config", dest / "config")
        shutil.copyfile(embed, dest / embed.name)
        if _sha256(embed) != _sha256(dest / embed.name):
            raise ValueError("BF16 embedding copy failed")
        _write(dest / "model-manifest.json", manifest)
        audit = dest / "audit"
        audit.mkdir()
        _write(audit / "compiler_profile.json", profiles)
        _write(audit / "coefficient_sha256.json", hashes)
        (audit / "model_info.txt").write_text(info)
        _write(audit / "sha256.json", {p.name: _sha256(p) for p in (out, embed)})
        if output.exists():
            raise FileExistsError(output)
        dest.rename(output)
    return output / model.name


def main():
    import tpu_mlir  # noqa: F401  initialise the wheel's tool paths
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Original AutoRound checkpoint")
    parser.add_argument("--base", type=Path, required=True, help="204-network BF16 volume")
    parser.add_argument("--output", type=Path, required=True, help="New volume directory")
    parser.add_argument("--scratch", type=Path, required=True, help="Temporary compiler storage")
    parser.add_argument("--no-segments", action="store_true", help="Use per-layer GDN at all widths")
    args = parser.parse_args()
    print(upgrade(args.checkpoint, args.base, args.output, args.scratch,
                  segments=() if args.no_segments else BATCHES))


if __name__ == "__main__":
    main()
