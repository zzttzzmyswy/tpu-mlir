"""Zero-coefficient-copy lossless upgrade for CV84X6 Qwen3.8-27B (190-net BF16 volume).

Run inside tpu-mlir:1.30.2-38 with this checkout first on PYTHONPATH. The
checkpoint and base volume are strictly read-only. Never place scratch or output
directories inside either input directory or on HDD storage.

    python3 -m llm.Qwen3_8Upgrade --checkpoint /hf --base /base \
        --output /nvme/deliverables/qwen3.8-27b-128k --scratch /dev/shm/q38_up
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

if __package__:
    from . import Qwen3_5Fused4Core as dense
    from . import Qwen3_6MoeFused4Core as q
    from . import Qwen3_8Fused4Core as q38
    from .Qwen3_5StaticVit import _strip_net_from_bmodel_inplace
else:
    import Qwen3_5Fused4Core as dense
    import Qwen3_6MoeFused4Core as q
    import Qwen3_8Fused4Core as q38
    from Qwen3_5StaticVit import _strip_net_from_bmodel_inplace

HEAD = "qwen35_shift_head"
MIDDLE = "qwen35_shift_stage_0"
TAIL = "qwen35_shift_tail"
LM = "qwen35_lm_head"

BATCHES = tuple(range(2, 9))
GDN_TILES = (64, 256, 512, 1024, 2048)
VERIFY_BATCHES = (2, 3, 4)
KV_PAGE_ROWS = 2048
KV_PAGE_COUNTS = (1, 2, 4, 8, 16)
ALL_COMPONENTS = (
    "gdn",
    "verify_rec",
    "kv",
    "causal",
    "prefill",
    "cb_fa",
    "lm",
    "shift",
    "layers",
    "cb",
)


def compile_profile(folder: Path) -> list[dict]:
    """Parse per-core TCYC/BDC/GDMA/DDR/end metrics from compiler_profile_0..3.txt."""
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
        result.append(
            dict(
                zip(
                    ("total", "bdc", "gdma", "s2l", "l2s", "s2s", "l2l", "end"),
                    map(int, (*cycles[-1], *traffic[-1], max(ends))),
                )
            )
        )
    return result


def _locations(coeff):
    return [
        (coeff.Location(i).Name(), coeff.Location(i).Offset(), coeff.Location(i).Size())
        for i in range(coeff.LocationLength())
    ]


def _layout(net):
    return _locations(net.Parameter(0).CoeffMem())


def _io(stage):
    inputs = [stage.InputTensor(i) for i in range(stage.InputTensorLength())]
    outputs = [stage.OutputTensor(i) for i in range(stage.OutputTensorLength())]
    return [(t.DataType(), t.Shape(0).DimAsNumpy().tolist()) for t in inputs + outputs]


def _key(stage):
    coeff = stage.CoeffMem()
    if not coeff:
        return None
    key = coeff.CheckCodeAsNumpy().tobytes()
    if not key:
        raise ValueError("Empty coefficient identifier")
    return key.hex()


def _static(net, *, allow_tag2_legacy: bool = False):
    name = net.Name().decode()
    if net.AddrMode() != 2 or not net.ParameterLength():
        raise ValueError(f"Expected IO_TAG addr_mode=2: {name}")
    for i in range(net.ParameterLength()):
        p = net.Parameter(i)
        if p.CpuMemSize() or p.IsDynamic() or p.CoreNum() != 4 or p.SubNetLength() != 1:
            raise ValueError(f"Expected static 4-core stage: {name}[{i}]")
        sub = p.SubNet(0)
        if sub.CoreCommandsLength() != 4:
            raise ValueError(f"Missing core commands: {name}[{i}]")
        groups = [sub.CoreCommands(c).GdmaTiuCommandsLength() for c in range(4)]
        if not min(groups) or len(set(groups)) != 1:
            raise ValueError(f"Asymmetric command groups: {name}[{i}] {groups}")
        io = [p.InputTensor(j) for j in range(p.InputTensorLength())]
        io += [p.OutputTensor(j) for j in range(p.OutputTensorLength())]
        tags = [(t.DeviceAddr() >> 40) & 31 for t in io]
        if not allow_tag2_legacy:
            if len(set(tags)) != len(tags) or not all(4 <= v <= 29 for v in tags):
                raise ValueError(f"Invalid IO tags in {name}[{i}]: {tags}")


def _commands(net):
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


def _rename(data: bytearray, net, name: str):
    original, encoded = net.Name(), name.encode()
    if len(original) < len(encoded) or not encoded:
        raise ValueError(f"Graph name does not fit: {original!r} -> {name!r}")
    off = net._tab.Pos + net._tab.Offset(4)
    off += struct.unpack_from("<I", data, off)[0] + 4
    if data[off : off + len(original)] != original:
        raise ValueError("Malformed graph name")
    struct.pack_into("<I", data, off - 4, len(encoded))
    data[off : off + len(original)] = encoded.ljust(len(original), b"\0")


def detach(path: Path, dest: Path, owner, name: str) -> Path:
    """Create a sparse single-stage BModel referencing owner's coefficient bank."""
    header, data, (net,) = q._cb_header(path)
    _static(net)
    if net.ParameterLength() != 1:
        raise ValueError("Expected single-stage compiled BModel")
    coeff = net.Parameter(0).CoeffMem()
    origin = owner.Parameter(0).CoeffMem()
    block = coeff.BinaryCoeff()
    if block.Size() != origin.BinaryCoeff().Size() or coeff.Address() != origin.Address():
        raise ValueError(f"Incompatible coefficient region for {name}")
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


def _combine(paths: list[Path], output: Path) -> Path:
    if output.exists():
        raise FileExistsError(output)
    subprocess.run(["model_tool", "--combine", *map(str, paths), "-o", str(output)], check=True)
    return output


def _middle_copies(owners: dict):
    reference = owners[MIDDLE]
    for i in range(15):
        net = owners[f"qwen35_shift_stage_{i}"]
        if _layout(net) != _layout(reference) or _commands(net) != _commands(reference):
            raise ValueError(f"Unexpected shift stage layout/commands at stage {i}")
        yield net


def _inventory(model: Path, *, allow_tag2_legacy: bool = False) -> dict:
    _, _, nets = q._cb_header(model)
    names = {net.Name().decode(): net for net in nets}
    if len(names) != len(nets):
        raise ValueError(f"Duplicate network in {model}")
    for net in names.values():
        _static(net, allow_tag2_legacy=allow_tag2_legacy)
    return names


def _check_calls(folder: Path, kernel: str, calls: int):
    marker = folder / (kernel + ".used")
    if calls and (not marker.is_file() or marker.stat().st_size < calls):
        raise ValueError(f"Expected at least {calls} {kernel} calls in {folder}")


def _jit_environment(directory: Path) -> dict[str, str]:
    home = directory.resolve() / "home"
    home.mkdir(parents=True, exist_ok=True)
    return dict(os.environ, HOME=str(home))


def _build_ppl_kernel(work: Path, src: Path, symbol: str, *, adapter: Path | None = None,
                      wrapper: Path | None = None) -> Path:
    root = Path(os.environ["TPUC_ROOT"])
    project = Path(os.environ.get("PPL_PROJECT_ROOT", root / "cross_toolchains/ppl_compile"))
    runtime = project / "deps"
    repo = Path(__file__).resolve().parents[2]
    backend = repo / "lib/PplBackend"
    folder = work / src.stem
    folder.mkdir(parents=True)
    env = dict(os.environ, PPL_RUNTIME_PATH=str(runtime), PPL_PROJECT_ROOT=str(project))
    subprocess.run(
        [str(project / "bin/ppl-compile"), str(src), "--I", str(project / "inc"), "--desc", "--O2", "--o", "."],
        cwd=folder,
        check=True,
        env=env,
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
    (source,) = sources
    text = source.read_text()
    calls = [
        m.end()
        for m in re.finditer(r'^  ret = ppl_jit_call\(.*"' + symbol + r'".*$', text, flags=re.MULTILINE)
    ]
    if len(calls) != 1:
        raise ValueError(f"Unsupported PPL host generator for {symbol}")
    (end,) = calls
    source.write_text(
        text[:end]
        + """
  if (!ret) {
    FILE *f = fopen("%s.used", "ab");
    if (!f) abort();
    fputc('1', f);
    fclose(f);
  }"""
        % src.stem
        + text[end:]
    )
    includes = [
        folder / "include",
        runtime / "common/dev/kernel",
        runtime / "common/host/include",
        root / "include",
        backend / "include",
    ]
    if wrapper is not None:
        sources.append(wrapper)
    lib = folder / "kernel.so"
    subprocess.run(
        ["g++", "-DSOPHON", "-std=c++17", "-O2", "-fPIC", "-shared", *[f"-I{p}" for p in includes], *map(str, sources), "-o", str(lib)],
        check=True,
        env=env,
    )
    if adapter is not None:
        plugin = work / "libbackend_custom.so"
        subprocess.run(
            ["g++", "-DSOPHON", "-std=c++17", "-O2", "-fPIC", "-shared", f"-I{repo / 'include'}", *[f"-I{p}" for p in includes], str(adapter), "-o", str(plugin)],
            check=True,
            env=env,
        )
        link = work / "libplugin_custom.so"
        if not link.exists():
            link.symlink_to(plugin.name)
    return lib


def compile_ppl(work: Path, *, decode: bool = False, attention: str | None = None) -> dict[str, str]:
    root = Path(os.environ["TPUC_ROOT"])
    folder = Path(__file__).with_name("ppl")
    libs = []
    if decode:
        libs.append(_build_ppl_kernel(work, folder / "qwen38_decode.pl", "fattention_decode_bf16"))
    if attention:
        if attention not in ("qwen38_prefill", "qwen38_causal") or libs:
            raise ValueError("Build one prefill attention library per invocation")
        libs.append(
            _build_ppl_kernel(
                work, folder / f"{attention}.pl", attention, wrapper=folder / f"{attention}.cpp"
            )
        )
    if not libs:
        raise ValueError("No PPL kernels requested")
    env = _jit_environment(libs[0].parent)
    env["LD_PRELOAD"] = ":".join(str(p) for p in [*libs, root / "lib/libppl_host.so"])
    return env


def _kernel_env(work: Path, env: dict[str, str] | None = None,
                *, kernels=("dense", "conv", "dconv", "kv")) -> dict[str, str]:
    root = Path(os.environ["TPUC_ROOT"])
    project = Path(os.environ.get("PPL_PROJECT_ROOT", root / "cross_toolchains/ppl_compile"))
    headers = project / "deps/chip/tpub_9_3/TPU1686/kernel/include"
    repo = Path(__file__).resolve().parents[2]
    sources = [Path(__file__).with_name("ppl") / f"qwen38_{key}.cpp" for key in kernels]
    work.mkdir(parents=True, exist_ok=True)
    lib = work / "libbackend_custom.so"
    subprocess.run(
        [
            "g++", "-O2", "-std=c++17", "-D__bm1684x2__", "-DSOPHON", "-shared", "-fPIC",
            "-I", str(repo / "include"), "-I", str(headers), *map(str, sources),
            "-L", str(root / "lib"), "-lbackend_bm1684x2", "-o", str(lib),
        ],
        check=True,
    )
    link = work / "libplugin_custom.so"
    if not link.exists():
        link.symlink_to(lib.name)
    out = (env if env is not None else os.environ).copy()
    out["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(work), out.get("LD_LIBRARY_PATH"))))
    return out


def _ppl_custom_env(work: Path, stem: str) -> dict[str, str]:
    root = Path(os.environ["TPUC_ROOT"])
    folder = Path(__file__).with_name("ppl")
    work.mkdir(parents=True, exist_ok=True)
    lib = _build_ppl_kernel(work, folder / f"{stem}.pl", stem, adapter=folder / f"{stem}.cpp")
    env = _jit_environment(lib.parent)
    env["LD_PRELOAD"] = f"{lib}:{root}/lib/libppl_host.so"
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(work), env.get("LD_LIBRARY_PATH"))))
    return env


def _custom_mlir(name: str, kernel: str, inputs: list[tuple[str, str]], results: list[tuple[str, str]],
                 *, w4: bool = False) -> str:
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
        '"module.devices" = 1 : i64, module.high_precision = false, '
        f'module.inputs = {json.dumps(names)}, module.mode = "{mode}", '
        f'module.outputs = {json.dumps(labels)}, module.platform = "LLM", '
        f'module.q_group_size = {128 if w4 else 0} : i64, module.q_symmetric = {str(w4).lower()}, '
        'module.state = "TPU_REORDERED", module.weight_file = ""} {'
    )
    lines = [
        start,
        f"  func.func @main({args}) -> {shape} {{",
        '    %none = "top.None"() : () -> none',
    ]
    for i, (n, t) in enumerate(inputs):
        lines.append(f'    %{n} = "top.Input"(%arg{i}) : ({t}) -> {t} loc("{n}")')
    lines.extend(
        [
            f'    %ret{arity} = "tpu.Custom"({ops}, %none) {{name = "{kernel}", params = []}} '
            f": ({tensors}, none) -> {shape} {loc}",
            f"    return {values} : {outputs}",
            "  }",
            "}",
        ]
    )
    return "\n".join(lines) + "\n"


def _custom_parallel(text: str, kernel: str, inputs: int, outputs: int, prefix: str = "run") -> str:
    calls = [line for line in text.splitlines() if f'name = "{kernel}"' in line and '"tpu.Custom"' in line]
    if len(calls) != 1:
        raise ValueError(f"Expected one {kernel} call, found {len(calls)}")
    line = calls[0]
    return _wrap_custom_line(text, line, kernel, inputs, outputs, prefix)


def _wrap_custom_line(text: str, line: str, kernel: str, inputs: int, outputs: int, prefix: str) -> str:
    arity = f":{outputs}" if outputs > 1 else ""
    match = re.fullmatch(
        r'\s*(%\d+)' + arity + r' = "tpu\.Custom"\((.*?), (%\d+)\) (\{.*?\}) : '
        r"\((.*?), none\) -> (.*?) (loc\(.*\))",
        line,
    )
    if not match:
        raise ValueError(f"Unsupported tpu.Custom form for {kernel}: {line}")
    result, operands, none, attrs, types, out, loc = match.groups()
    if (
        len(operands.split(",")) != inputs
        or types.count("tensor<") != inputs
        or out.count("tensor<") != outputs
        or out.startswith("(") != (outputs > 1)
    ):
        raise ValueError(f"Unexpected {kernel} signature: {line}")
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
    return text.replace(line, "\n".join(parallel), 1)


def _wrap_all_custom(text: str, kernel: str, inputs: int, outputs: int, expected: int | None = None) -> str:
    calls = [line for line in text.splitlines() if f'name = "{kernel}"' in line and '"tpu.Custom"' in line]
    if expected is not None and len(calls) != expected:
        raise ValueError(f"Expected {expected} {kernel} calls, found {len(calls)}")
    for i, line in enumerate(calls):
        text = _wrap_custom_line(text, line, kernel, inputs, outputs, f"{kernel}_{i}_")
    return text


def _custom_stage(sub: Path, name: str, text: str, kernel: str, inputs: int, outputs: int,
                  env: dict[str, str], *, marker_name: str | None = None) -> Path:
    sub.mkdir(parents=True, exist_ok=True)
    (sub / "custom.mlir").write_text(text)
    subprocess.run(
        [
            "tpuc-opt", "custom.mlir", "--mlir-disable-threading", "--dev-parallel",
            "--subnet-divide=dynamic=False", "--op-reorder", "--topo-sort", "--affine-opt",
            "--core-parallel", "--address-assign", "-o", "final.mlir",
        ],
        cwd=sub,
        env=env,
        check=True,
        timeout=180,
    )
    (sub / "parallel.mlir").write_text(
        _custom_parallel((sub / "final.mlir").read_text(), kernel, inputs, outputs)
    )
    out = sub / (name + ".bmodel")
    flags = f"--codegen=model_file={out.name} embed_debug_info=False model_version=latest bmodel_only=False gdma_check=False rvti=False"
    subprocess.run(
        ["tpuc-opt", "parallel.mlir", flags, "-o", "/dev/null"],
        cwd=sub,
        env=env,
        check=True,
        timeout=180,
    )
    _check_calls(sub, marker_name or kernel, 4)
    return out


# ---------------------------------------------------------------------------
# 1. On-chip GDN recurrence (qwen35_pf_gdn)
# ---------------------------------------------------------------------------

def _gdn_mlir(length: int) -> str:
    if length not in GDN_TILES:
        raise ValueError(f"Unexpected GDN length {length}")
    names = ["q", "k", "v", "g", "beta", "r0", "tril_t", "tril_inc", "block_masks", "eye"]
    shapes = (
        [(1, length, 16, 128)] * 2
        + [(1, length, 48, 128)]
        + [(1, length, 48)] * 2
        + [(1, 48, 128, 128), (32, 32), (1, 1, 32, 32), (4, 1, 32, 32), (1, 1, 32, 32)]
    )
    types = ["tensor<" + "x".join(map(str, shape)) + "xbf16>" for shape in shapes]
    return _custom_mlir(
        "qwen35_pf_gdn",
        "qwen38_gdn_recur",
        list(zip(names, types)),
        [("gdn.or_out", types[2]), ("gdn.Sout", types[5])],
    )


def gdn_graphs(checkpoint: Path, work: Path, manifest: dict):
    env = _ppl_custom_env(work / "gdn_env", "qwen38_gdn_recur")
    name = "qwen35_pf_gdn"
    small = dense.build_pf_gdn(checkpoint, work / "gdn_small", lens=(4, 16))
    stages = [small]
    profiles = {
        f"{name}/{length}": compile_profile(work / "gdn_small/pf_gdn" / f"n{length}")
        for length in (4, 16)
    }
    for length in GDN_TILES:
        sub = work / "pf_gdn" / f"n{length}"
        out = _custom_stage(sub, name, _gdn_mlir(length), "qwen38_gdn_recur", 10, 2, env)
        profiles[f"{name}/{length}"] = compile_profile(sub)
        stages.append(out)
    model = _combine(stages, work / (name + ".bmodel"))
    net = _inventory(model)[name]
    manifest["gdn_lens"] = [4, 16, *GDN_TILES]
    if net.ParameterLength() != len(profiles):
        raise ValueError("Missing GDN stage")
    for i, length in enumerate(manifest["gdn_lens"]):
        st = net.Parameter(i)
        if _key(st) is not None or _io(st)[0] != (8, [1, length, 16, 128]):
            raise ValueError(f"Unexpected GDN stage at length {length}")
    return [model], profiles


# ---------------------------------------------------------------------------
# 2. Multi-row MTP verify GDN recurrence (qwen38_verify_rec_b{2,3,4})
# ---------------------------------------------------------------------------

def verify_rec_graphs(work: Path, manifest: dict):
    env = _ppl_custom_env(work / "vr_env", "qwen38_verify_rec")
    paths, profiles = [], {}
    for live in VERIFY_BATCHES:
        name = f"qwen38_verify_rec_b{live}"
        inputs = [
            ("q", f"tensor<1x{live}x16x128xbf16>"),
            ("k", f"tensor<1x{live}x16x128xbf16>"),
            ("v", f"tensor<1x{live}x48x128xbf16>"),
            ("g", f"tensor<1x{live}x48xbf16>"),
            ("beta", f"tensor<1x{live}x48xbf16>"),
            ("rec0", "tensor<1x48x128x128xbf16>"),
        ]
        outputs = [("core_out", f"tensor<1x{live}x48x128xbf16>")] + [
            (f"ckpt{r}", "tensor<1x48x128x128xbf16>") for r in range(1, live)
        ]
        sub = work / name
        out = _custom_stage(
            sub, name, _custom_mlir(name, "qwen38_verify_rec", inputs, outputs),
            "qwen38_verify_rec", 6, live, env,
        )
        net = _inventory(out)[name]
        if _key(net.Parameter(0)) is not None:
            raise ValueError(f"Unexpected coeff in {name}")
        profiles[name] = compile_profile(sub)
        paths.append(out)
    manifest["verify_rec_batches"] = list(VERIFY_BATCHES)
    return paths, profiles


# ---------------------------------------------------------------------------
# 3. 2048-row KV page pack/unpack (qwen38_kv_pack, qwen38_kv_unpack)
# ---------------------------------------------------------------------------

def kv_graphs(work: Path, manifest: dict, env: dict[str, str]):
    src = Path(__file__).with_name("ppl") / "qwen38_decode.pl"
    table = re.findall(r"if \(kvm == (\d+)\) prefix = (\d+);", src.read_text())
    expected = [
        (str(w), str((prev // KV_PAGE_ROWS) * KV_PAGE_ROWS))
        for prev, w in zip(q38.WINDOWS, q38.WINDOWS[1:])
        if prev >= 8192
    ]
    if table != expected or tuple(manifest["windows"]) != q38.WINDOWS:
        raise ValueError(f"Incompatible KV page boundaries: {table} vs {expected}")
    paths, profiles = [], {}
    for kernel, name in (("q38_kv_pack", "qwen38_kv_pack"), ("q38_kv_unpack", "qwen38_kv_unpack")):
        parts = []
        for pages in KV_PAGE_COUNTS:
            ty = f"tensor<{pages}x2048x1024xbf16>"
            text = _custom_mlir(
                name, kernel, [(f"x{i}", ty) for i in range(4)], [(f"y{i}", ty) for i in range(4)]
            )
            sub = work / name / str(pages)
            path = _custom_stage(sub, name, text, kernel, 4, 4, env)
            net = _inventory(path)[name]
            if _io(net.Parameter(0)) != [(8, [pages, 2048, 1024])] * 8:
                raise ValueError(f"Invalid KV IO for {name}/{pages}")
            profiles[f"{name}/{pages}"] = compile_profile(sub)
            parts.append(path)
        paths.append(_combine(parts, work / (name + ".bmodel")))
    manifest["kv_page_rows"] = KV_PAGE_ROWS
    return paths, profiles


# ---------------------------------------------------------------------------
# 4. Causal & Explicit-Mask Prefill FA (qwen35_pf_fa_causal, qwen35_pf_fa)
# ---------------------------------------------------------------------------

def mask_configs() -> list[tuple[int, int]]:
    original = [
        (m, k)
        for m, k in dense.default_fa_mask_configs(q38.WINDOWS)
        if m >= 64 or k <= m * 4160
    ]
    middle = [(256, k) for k in range(18432, 32768, 2048) if k != 24576]
    middle += [(128, k) for k in range(34816, 65536, 2048) if k != 49152]
    middle += [(64, k) for k in range(69632, 131072, 4096) if k != 98304]
    return original + middle


def _run_with_env(code: str, env: dict[str, str]):
    repo_py = str(Path(__file__).resolve().parents[1])
    full = f"import sys, tpu_mlir; sys.path.insert(0, {repo_py!r}); " + code
    subprocess.run(["python3", "-c", full], env=env, check=True)


def causal_graphs(checkpoint: Path, work: Path, env: dict[str, str]):
    configs = list(q38.CAUSAL)
    sub_root = work / "causal"
    sub_root.mkdir(parents=True, exist_ok=True)
    _run_with_env(
        f"from pathlib import Path; from llm import Qwen3_5Fused4Core as d; "
        f"d.build_pf_fa_causal(Path({str(checkpoint)!r}), Path({str(sub_root)!r}), configs={configs!r})",
        env,
    )
    path = sub_root / "qwen35_pf_fa_causal.bmodel"
    net = _inventory(path)["qwen35_pf_fa_causal"]
    if net.ParameterLength() != len(configs):
        raise ValueError("Missing causal attention stage")
    profiles = {}
    for i, (m, k) in enumerate(configs):
        st = net.Parameter(i)
        shapes = [[1, m, 24, 256], [1, k, 4, 256], [1, k, 4, 256], [1, m, 6144]]
        if _key(st) is None or _io(st) != [(8, s) for s in shapes]:
            raise ValueError(f"Invalid causal FA layout at {m}/{k}")
        sub = sub_root / "pf_fa_causal" / f"q{m}_k{k}"
        _check_calls(sub, "qwen38_causal", 4)
        cores = compile_profile(sub)
        if len({c["end"] for c in cores}) != 1:
            raise ValueError(f"Unbalanced causal FA at {m}/{k}")
        profiles[f"qwen35_pf_fa_causal/{m}/{k}"] = cores
    return [path], profiles


def prefill_graphs(checkpoint: Path, work: Path, manifest: dict, pf_env: dict[str, str]):
    q1_configs = [(1, w) for w in q38.WINDOWS]
    m_configs = mask_configs()
    all_configs = q1_configs + m_configs
    q1_root = work / "pf_fa_q1"
    m_root = work / "pf_fa_mask"
    q1_root.mkdir(parents=True, exist_ok=True)
    m_root.mkdir(parents=True, exist_ok=True)
    # Build q=1 canonical unpacked stages with stock fattention_decode_bf16 (prefix=0).
    stock_env = _jit_environment(q1_root)
    _run_with_env(
        f"from pathlib import Path; from llm import Qwen3_5Fused4Core as d; "
        f"d.build_pf_fa(Path({str(checkpoint)!r}), Path({str(q1_root)!r}), configs={q1_configs!r})",
        stock_env,
    )
    # Build m>=4 explicit-mask stages with qwen38_prefill.pl.
    _run_with_env(
        f"from pathlib import Path; from llm import Qwen3_5Fused4Core as d; "
        f"d.build_pf_fa(Path({str(checkpoint)!r}), Path({str(m_root)!r}), configs={m_configs!r})",
        pf_env,
    )
    combined = _combine(
        [q1_root / "qwen35_pf_fa.bmodel", m_root / "qwen35_pf_fa.bmodel"],
        work / "qwen35_pf_fa.bmodel",
    )
    net = _inventory(combined)["qwen35_pf_fa"]
    if net.ParameterLength() != len(all_configs):
        raise ValueError("Missing pf_fa stages")
    manifest["fa_configs"] = [list(x) for x in all_configs]
    profiles = {}
    for i, (m, k) in enumerate(all_configs):
        st = net.Parameter(i)
        shapes = [[1, m, 24, 256], [1, k, 4, 256], [1, k, 4, 256], [1, 1, m, k], [1, m, 6144]]
        if _key(st) is not None or _io(st) != [(8, s) for s in shapes]:
            raise ValueError(f"Invalid pf_fa layout at {m}/{k}")
        if m == 1:
            sub = q1_root / "pf_fa" / f"q1_k{k}"
        else:
            sub = m_root / "pf_fa" / f"q{m}_k{k}"
            _check_calls(sub, "qwen38_prefill", 4)
        profiles[f"qwen35_pf_fa/{m}/{k}"] = compile_profile(sub)
    return [combined], profiles


# ---------------------------------------------------------------------------
# 5. Decode CB FA (qwen38_cb_fa + qwen38_cb_fa_b{2..8}) with qwen38_decode.pl
# ---------------------------------------------------------------------------

def _packed_cb_fa(sub: Path, batch: int, win: int, env: dict[str, str]) -> Path:
    import numpy as np

    loc, _, top, importer, platform = dense._mlir_env()
    name = f"qwen38_cb_fa_b{batch}" if batch > 1 else "qwen38_cb_fa"
    if batch == 1:
        inputs = [[1, 1, 24, 256], [1, win, 4, 256], [1, win, 4, 256], [1, 1, 1, win]]
        output = [1, 1, 6144]
    else:
        # 3 + 2*batch tags (<= 19 at B=8): q, masks, (k_i, v_i)*batch -> out
        inputs = [[1, batch, 24, 256], [1, batch, 1, win]] + [[1, win, 4, 256], [1, win, 4, 256]] * batch
        output = [1, batch, 6144]
    sub.mkdir(parents=True, exist_ok=True)
    np.savez(sub / "w.npz")
    with importer(inputs, [output], name, platform.LLM, ["F32"] * len(inputs), weight_file="w.npz") as m:
        T, ip = m.get_tensor_type, m.insert_point
        args = [m.create_input_op(loc(f"in{i}"), i) for i in range(len(inputs))]
        if batch == 1:
            fa = top.FAttentionOp(
                T(output), args[0], args[1], args[2], args[3], m.none_op,
                scale=256 ** -0.5, batch=1, q_head=24, kv_head=4, dim=256,
                mq=1, mk=win, keep_dims=False, mask_size=0, loc=loc("fa0"), ip=ip,
            ).output
            m.create_return_op([fa])
        else:
            rows = []
            for i in range(batch):
                qi = dense._sl(m, top, loc, [1, 1, 24, 256], args[0], [0, i, 0, 0], [1, i + 1, 24, 256], f"q{i}")
                mi = dense._sl(m, top, loc, [1, 1, 1, win], args[1], [0, i, 0, 0], [1, i + 1, 1, win], f"m{i}")
                ki, vi = args[2 + 2 * i], args[3 + 2 * i]
                rows.append(
                    top.FAttentionOp(
                        T([1, 1, 6144]), qi, ki, vi, mi, m.none_op,
                        scale=256 ** -0.5, batch=1, q_head=24, kv_head=4, dim=256,
                        mq=1, mk=win, keep_dims=False, mask_size=0, loc=loc(f"fa{i}"), ip=ip,
                    ).output
                )
            cat = top.ConcatOp(T(output), rows, axis=1, loc=loc("all"), ip=ip).output
            m.create_return_op([cat])
        (sub / f"{name}.mlir").write_text(m.print_module())
    target = sub / f"{name}.bmodel"
    subprocess.run(
        [
            "model_deploy.py", "--mlir", f"{name}.mlir", "--chip", "bm1684x2", "--num_core", "4",
            "--quantize", "BF16", "--quant_input", "--quant_output", "--model", str(target),
        ],
        cwd=sub,
        env=env,
        check=True,
    )
    for npz in sub.glob("*.npz"):
        npz.unlink()
    _check_calls(sub, "qwen38_decode", 4 * batch)
    net = _inventory(target)[name]
    if _io(net.Parameter(0)) != [(8, s) for s in [*inputs, output]]:
        raise ValueError(f"Unexpected BF16 IO in {name}, W={win}")
    return target


def cb_fa_graphs(work: Path, out: Path, manifest: dict, dec_env: dict[str, str], batches=BATCHES):
    paths, profiles = [], {}
    for batch in (1, *batches):
        name = "qwen38_cb_fa" if batch == 1 else f"qwen38_cb_fa_b{batch}"
        stages = []
        for win in q38.WINDOWS:
            sub = work / name / str(win)
            stages.append(_packed_cb_fa(sub, batch, win, dec_env))
            profiles[f"{name}/{win}"] = compile_profile(sub)
        paths.append(_combine(stages, out / f"{name}.bmodel"))
        shutil.rmtree(work / name)
    manifest["cb_fa_batches"] = list(batches)
    return paths, profiles


# ---------------------------------------------------------------------------
# 6. Stock 4-Core BF16 LM Head + ArgMax for added CB widths (qwen38_cb_lm_b{3,5,6,7,8})
#    Preserves untouched stock qwen35_lm_head / cb_lm_b{2,4} (~21.75 ms, DDR ceiling)
#    and shares the exact same LM coefficient bank with zero coefficient duplication.
# ---------------------------------------------------------------------------

def lm_graphs(checkpoint: Path, model: Path, owners: dict, work: Path, out: Path,
              env: dict[str, str], batches=BATCHES):
    import numpy as np

    new_batches = [b for b in batches if f"qwen38_cb_lm_b{b}" not in owners]
    if not new_batches:
        return [], {}

    cfg = json.loads((checkpoint / "config.json").read_text())
    eps = float(cfg["text_config"]["rms_norm_eps"])
    raw, layout = q._cb_owner(model, LM)
    if len(layout) != 5:
        raise ValueError(f"Unexpected LM layout length: {len(layout)}")
    # Build one shared w.npz in tmpfs from the checkpoint (read HDD once, not 5x).
    r = dense.SafetensorsReader(checkpoint)
    norm_w = (1.0 + r.f32("model.language_model.norm.weight")).astype(np.float32)
    lm_w = r.f32("lm_head.weight")
    chunk = lm_w.shape[0] // 4
    lm_dir = work / "lm_shared"
    lm_dir.mkdir(parents=True, exist_ok=True)
    wd = {"final_norm.weight": norm_w}
    for c in range(4):
        wd[f"lm_head_p{c}.weight"] = np.ascontiguousarray(lm_w[c * chunk : (c + 1) * chunk])
    del lm_w
    np.savez(lm_dir / "w.npz", **wd)
    del wd

    loc, StringAttr, top, importer, platform = dense._mlir_env()
    paths, profiles = [], {}
    for batch in new_batches:
        name = f"qwen38_cb_lm_b{batch}"
        sub = lm_dir / f"b{batch}"
        sub.mkdir(parents=True, exist_ok=True)
        in_sh = [[1, batch, 5120]]
        out_sh = [[batch, chunk]] * 4 + [[batch, 4], [batch, 4]]
        with importer(in_sh, out_sh, name, platform.LLM, ["F32"], weight_file="../w.npz") as m:
            T, ip = m.get_tensor_type, m.insert_point
            x = m.create_input_op(loc("hidden_states"), 0)
            ln = top.RMSNormOp(
                T([1, batch, 5120]), x, m.create_weight_op("final_norm.weight", [5120]),
                eps=eps, loc=loc("final_norm"), ip=ip,
            ).output
            flat = top.ReshapeOp(T([batch, 5120]), ln, shape=[batch, 5120], loc=loc("lm_flat"), ip=ip).output
            outs = []
            for c in range(4):
                wop = m.create_weight_op(f"lm_head_p{c}.weight", [chunk, 5120])
                mm = top.MatMulOp(
                    T([batch, chunk]), flat, wop, m.none_op, right_transpose=True,
                    loc=loc(f"lm_p{c}"), ip=ip,
                ).output
                outs.append(mm)
            r_outs = [
                top.ReshapeOp(T([batch, 1, chunk]), outs[c], shape=[batch, 1, chunk], loc=loc(f"lm_r{c}"), ip=ip).output
                for c in range(4)
            ]
            cat = top.ConcatOp(T([batch, 4, chunk]), r_outs, axis=1, loc=loc("lm_cat"), ip=ip).output
            am = top.ArgOp(
                T([batch, 4]), T([batch, 4]), cat, axis=2, keepdims=False,
                mode=StringAttr.get("ArgMax"), select_last_index=False, loc=loc("lm_am"), ip=ip,
            )
            m.create_return_op(outs + [am.values, am.indices])
            (sub / f"{name}.mlir").write_text(m.print_module())

        tpu_p = sub / f"{name}_tpu.mlir"
        final = sub / f"{name}_final.mlir"
        subprocess.run(
            [
                "tpuc-opt", f"{name}.mlir",
                "--processor-assign=chip=bm1684x2 mode=BF16 num_device=1 num_core=4 addr_mode=io_tag high_precision=False",
                "--processor-top-optimize",
                f"--convert-top-to-tpu=weightFileName={name}_tpu_weights.npz asymmetric=False doWinograd=False q_group_size=0 q_symmetric=False matmul_perchannel=False gelu_mode=normal",
                "--canonicalize", "--weight-fold", "-o", str(tpu_p),
            ],
            cwd=sub, env=env, check=True,
        )
        subprocess.run(
            [
                "tpuc-opt", str(tpu_p), "--mlir-disable-threading",
                "--strip-io-quant=quant_input=True quant_output=True quant_input_list= quant_output_list= quant_output_bf16=False quant_input_int8=False quant_output_int8=False",
                "--processor-tpu-optimize", "--dev-parallel", "--weight-reorder",
                "--subnet-divide=dynamic=False", "--op-reorder", "--topo-sort",
                "--layer-group=opt=2 group_by_cores=auto compress_mode=none debugger=0 disable_group_overlap=false lgcache=true config_filename= enable_lghash=False lghash_dir=",
                "--affine-opt", "--core-parallel", "--after-layergroup-weight-reorder", "--address-assign",
                "-o", str(final),
            ],
            cwd=sub, env=env, check=True,
        )
        text = final.read_text()
        base_addr, size, filename, _, _, weights = q.parse_final_mlir_weights(text)
        if size != len(raw) or len(weights) != 5:
            raise ValueError(f"BF16 LM size mismatch in {name}: {size} != {len(raw)}")
        slots = {}
        for i, (key, (_, shape, address, _)) in enumerate(weights.items()):
            _, offset, length = layout[i]
            expected = ("5120xbf16", 12288) if not i else ("62080x5120xbf16", 62080 * 5120 * 2)
            if (shape, length) != expected or address != base_addr + offset:
                raise ValueError(f"Unexpected LM weight {key}: {(shape, length)} != {expected}")
            logical_bytes = (5120 * 2) if not i else (62080 * 5120 * 2)
            slots[key] = (i, address, shape, logical_bytes)
        template = (text, base_addr, size, filename, slots, {}, layout)
        ksub = sub / "kernel"
        result = q._cb_codegen(template, model, 0, name, ksub, network=LM, codegen_env=env)
        expect_io = [(8, [1, batch, 5120])] + [(8, [batch, chunk])] * 4 + [(0, [batch, 4]), (6, [batch, 4])]
        if _io(_inventory(result)[name].Parameter(0)) != expect_io:
            raise ValueError(f"Changed LM IO in {name}: {_io(_inventory(result)[name].Parameter(0))}")
        profiles[name] = compile_profile(ksub)
        paths.append(detach(result, out / f"{name}.bmodel", owners[LM], name))
        for npz in sub.glob("*.npz"):
            npz.unlink()
        result.unlink()
    shutil.rmtree(lm_dir)
    return paths, profiles


# ---------------------------------------------------------------------------
# 7. Private Qwen3.8 MLIR emitters (conv_decode, conv_pf) & W4BF16 lowering
# ---------------------------------------------------------------------------

def _decode_conv(m, prefix: str, tag: str, history, row):
    from mlir.ir import ArrayAttr, Location

    loc, _, top, _, _ = dense._mlir_env()
    taps = [m.create_weight_op(f"{prefix}conv1d_k{i}.weight", [1, 1, 10240]) for i in range(4)]
    return top.CustomOp(
        [m.get_tensor_type([1, 4, 10240]), m.get_tensor_type([1, 10240])],
        [history, row, *taps],
        name="q38_conv_decode",
        params=ArrayAttr.get([]),
        loc=Location.fused([loc(tag + "cseq"), loc(tag + "csilu")]),
        ip=m.insert_point,
    ).outputs


def _prefill_conv(m, prefix: str, projection, history, length: int):
    from mlir.ir import ArrayAttr, Location

    loc, _, top, _, _ = dense._mlir_env()
    taps = [m.create_weight_op(f"{prefix}conv1d_k{i}.weight", [1, 1, 10240]) for i in range(4)]
    shapes = [[1, length, 16, 128], [1, length, 16, 128], [1, length, 48, 128], [1, length, 6144], [1, 4, 10240]]
    names = ("qr", "kr", "vr", "zsilu_bf16", "conv_out")
    return top.CustomOp(
        [m.get_tensor_type(s) for s in shapes],
        [projection, history, *taps],
        name="q38_conv_pf",
        params=ArrayAttr.get([]),
        loc=Location.fused([loc(prefix + k) for k in names]),
        ip=m.insert_point,
    ).outputs


def _emit_gdn_row_q38(m, p: str, tag: str, qkv, a, b, in_conv, in_rec):
    loc, _, top, _, _ = dense._mlir_env()
    T, ip = m.get_tensor_type, m.insert_point
    cseq, cr = _decode_conv(m, p, tag, in_conv, qkv)
    q_t = dense._sl(m, top, loc, [1, 2048], cr, [0, 0], [1, 2048], f"{tag}qs")
    k_t = dense._sl(m, top, loc, [1, 2048], cr, [0, 2048], [1, 4096], f"{tag}ks")
    v_t = dense._sl(m, top, loc, [1, 6144], cr, [0, 4096], [1, 10240], f"{tag}vs")
    beta = top.SigmoidOp(T([1, 1, 48]), b, loc=loc(f"{tag}bsig"), ip=ip).output
    g = top.MulOp(
        T([1, 1, 48]),
        [
            top.SoftplusOp(T([1, 1, 48]), a, loc=loc(f"{tag}asp"), ip=ip).output,
            m.create_weight_op(f"{p}A_log.weight", [1, 1, 48]),
        ],
        loc=loc(f"{tag}gmul"),
        ip=ip,
    ).output
    core = dense._emit_recurrent_gdn(m, q_t, k_t, v_t, g, beta, in_rec, 16, 48, 128, 128 ** -0.5, f"{tag}gdn_rec")
    return core, cseq


def _emit_lin_decode_q38(m, lid: int, in0, in_conv, in_rec, meta: dict, cfg: dict):
    loc, _, top, _, _ = dense._mlir_env()
    eps = float(cfg["text_config"]["rms_norm_eps"])
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point
    batched = isinstance(in_conv, list)
    B = len(in_conv) if batched else 1
    ln = top.RMSNormOp(
        T([1, B, 5120]), in0, m.create_weight_op(f"{p}input_ln.weight", [5120]),
        eps=eps, loc=loc(f"{p}input_ln"), ip=ip,
    ).output
    qkvz = dense.emit_linear(m, f"{p}in_proj_qkvz", ln, [1, B, 16384], meta)
    qkv = dense._sl(m, top, loc, [1, B, 10240], qkvz, [0, 0, 0], [1, B, 10240], f"{p}qkv_s")
    z = dense._sl(m, top, loc, [1, B, 6144], qkvz, [0, 0, 10240], [1, B, 16384], f"{p}z_s")
    ab = dense.emit_linear(m, f"{p}in_proj_ab", ln, [1, B, 96], meta, bias_name=f"{p}in_proj_ab.bias")
    a = dense._sl(m, top, loc, [1, B, 48], ab, [0, 0, 0], [1, B, 48], f"{p}a_s")
    b = dense._sl(m, top, loc, [1, B, 48], ab, [0, 0, 48], [1, B, 96], f"{p}b_s")
    cores, histories = [], []
    for row in range(B):
        tag = f"{p}row{row}." if batched else p

        def sel(tensor, dim, nm):
            if not batched:
                return tensor
            return dense._sl(m, top, loc, [1, 1, dim], tensor, [0, row, 0], [1, row + 1, dim], tag + nm)

        core, hist = _emit_gdn_row_q38(
            m, p, tag, sel(qkv, 10240, "qkv"), sel(a, 48, "a"), sel(b, 48, "b"),
            in_conv[row] if batched else in_conv, in_rec[row] if batched else in_rec,
        )
        cores.append(core)
        histories.append(hist)
    core = top.ConcatOp(T([1, B, 48, 128]), cores, axis=1, loc=loc(p + "cores"), ip=ip).output if batched else cores[0]
    z_act = top.SiLUOp(T([1, B, 6144]), z, loc=loc(f"{p}zsilu"), ip=ip).output
    out = dense.emit_lin_post_L(m, lid, in0, core, z_act, meta, cfg, B)
    return out, histories if batched else histories[0]


def _emit_lin_pre_q38(m, lid: int, in0, in_conv, meta: dict, cfg: dict, L: int, *, use_conv_pf: bool):
    if not use_conv_pf:
        return dense.emit_lin_pre_L(m, lid, in0, in_conv, meta, cfg, L)
    loc, _, top, _, _ = dense._mlir_env()
    eps = float(cfg["text_config"]["rms_norm_eps"])
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point
    ln = top.RMSNormOp(
        T([1, L, 5120]), in0, m.create_weight_op(f"{p}input_ln.weight", [5120]),
        eps=eps, loc=loc(f"{p}input_ln"), ip=ip,
    ).output
    qkvz = dense.emit_linear(m, f"{p}in_proj_qkvz", ln, [1, L, 16384], meta)
    ab = dense.emit_linear(m, f"{p}in_proj_ab", ln, [1, L, 96], meta, bias_name=f"{p}in_proj_ab.bias")
    a = dense._sl(m, top, loc, [1, L, 48], ab, [0, 0, 0], [1, L, 48], f"{p}a_s")
    b = dense._sl(m, top, loc, [1, L, 48], ab, [0, 0, 48], [1, L, 96], f"{p}b_s")
    q_t, k_t, v_t, z_silu, conv_out = _prefill_conv(m, p, qkvz, in_conv, L)
    beta = top.MulConstOp(
        T([1, L, 48]), top.SigmoidOp(T([1, L, 48]), b, loc=loc(f"{p}bsig"), ip=ip).output,
        const_val=1.0, loc=loc(f"{p}beta_bf16"), ip=ip,
    ).output
    g = top.MulOp(
        T([1, L, 48]),
        [
            top.SoftplusOp(T([1, L, 48]), a, loc=loc(f"{p}asp"), ip=ip).output,
            m.create_weight_op(f"{p}A_log.weight", [1, 1, 48]),
        ],
        loc=loc(f"{p}gmul"),
        ip=ip,
    ).output
    return q_t, k_t, v_t, g, beta, z_silu, conv_out


def _run_tpuc_w4bf16_split(sub: Path, name: str, qtable: Path | None, env: dict[str, str],
                           *, wr_transform=None, lg_opt: int = 2) -> Path:
    """Run top-to-tpu -> weight-reorder -> [optional wr_transform] -> layer-group -> address-assign."""
    tpu_p = sub / f"{name}_bm1684x2_w4bf16_tpu.mlir"
    wr_p = sub / f"{name}_bm1684x2_w4bf16_wr.mlir"
    final_p = sub / f"{name}_bm1684x2_w4bf16_final.mlir"
    qopt = f" qtable={qtable.resolve()}" if qtable is not None else ""
    subprocess.run(
        [
            "tpuc-opt", f"{name}.mlir",
            "--processor-assign=chip=bm1684x2 mode=W4BF16 num_device=1 num_core=4 addr_mode=io_tag high_precision=False",
            "--processor-top-optimize",
            f"--convert-top-to-tpu=weightFileName={name}_bm1684x2_w4bf16_tpu_weights.npz{qopt} asymmetric=False doWinograd=False q_group_size=128 q_symmetric=True matmul_perchannel=False gelu_mode=normal",
            "--canonicalize", "--weight-fold", "-o", str(tpu_p),
        ],
        cwd=sub,
        env=env,
        check=True,
    )
    subprocess.run(
        [
            "tpuc-opt", str(tpu_p), "--mlir-disable-threading",
            "--strip-io-quant=quant_input=True quant_output=True quant_input_list= quant_output_list= quant_output_bf16=False quant_input_int8=False quant_output_int8=False",
            "--processor-tpu-optimize", "--dev-parallel", "--weight-reorder",
            "-o", str(wr_p),
        ],
        cwd=sub,
        env=env,
        check=True,
    )
    if wr_transform is not None:
        wr_p.write_text(wr_transform(wr_p.read_text()))
    subprocess.run(
        [
            "tpuc-opt", str(wr_p), "--mlir-disable-threading",
            "--subnet-divide=dynamic=False", "--op-reorder", "--topo-sort",
            f"--layer-group=opt={lg_opt} group_by_cores=auto compress_mode=none debugger=0 disable_group_overlap=false lgcache=true config_filename= enable_lghash=False lghash_dir=",
            "--affine-opt", "--core-parallel", "--after-layergroup-weight-reorder", "--address-assign",
            "-o", str(final_p),
        ],
        cwd=sub,
        env=env,
        check=True,
    )
    return final_p


def _codegen_template(template, model: Path, start: int, name: str, sub: Path, owner: str,
                      env: dict[str, str], *, expected_decode_fa: int = 0) -> Path:
    path = q._cb_codegen(template, model, start, name, sub, network=owner, codegen_env=env)
    for op in ("q38_conv_decode", "q38_conv_pf", "q38_dense_pf", "q38_swiglu_pf"):
        _check_calls(sub, op, template[0].count(f'name = "{op}"'))
    if expected_decode_fa:
        _check_calls(sub, "qwen38_decode", 4 * expected_decode_fa)
    return path


# ---------------------------------------------------------------------------
# 8. Shifted B=1 Decode Stages (qwen35_shift_{head,stage_0..14,tail})
# ---------------------------------------------------------------------------

def shift_graphs(checkpoint: Path, model: Path, owners: dict, work: Path, out: Path,
                 env: dict[str, str], *, use_dconv: bool = True, use_decode_fa: bool = True):
    import numpy as np

    cfg = json.loads((checkpoint / "config.json").read_text())
    r = dense.SafetensorsReader(checkpoint)
    loc, _, top, importer, platform = dense._mlir_env()
    profiles, paths = {}, []

    for name in (HEAD, MIDDLE, TAIL):
        folder = work / f"shift_{name}"
        folder.mkdir(parents=True, exist_ok=True)
        wd, meta = {}, {}
        if name == HEAD:
            for lid in range(3):
                dense.add_lin_layer_weights(wd, meta, r, lid, cfg)
            dense.add_attn_pre_weights(wd, meta, r, 3, cfg)
            variants = [("dec", None)]
            sources = [owners[HEAD]]
        elif name == MIDDLE:
            dense.add_attn_post_weights(wd, meta, r, 3, cfg)
            for lid in range(4, 7):
                dense.add_lin_layer_weights(wd, meta, r, lid, cfg)
            dense.add_attn_pre_weights(wd, meta, r, 7, cfg)
            variants = [(f"w{w}", w) for w in q38.WINDOWS]
            sources = list(_middle_copies(owners))
        else:
            dense.add_attn_post_weights(wd, meta, r, 63, cfg)
            variants = [(f"w{w}", w) for w in q38.WINDOWS]
            sources = [owners[TAIL]]
        np.savez(folder / "w.npz", **wd)
        del wd
        qt = dense._write_qtable(folder / "q.txt", dense.bf16_qtable_lines(meta, prequantized=True))
        sparse = {n.Name().decode(): [] for n in sources}

        for idx, (tag, win) in enumerate(variants):
            sub = folder / tag
            sub.mkdir(parents=True, exist_ok=True)
            if name == HEAD:
                in_sh = [[1, 1, 5120], [3, 4, 10240], [1, 48, 128, 128], [1, 48, 128, 128],
                         [1, 48, 128, 128], [1, 1, 1, 64], [1, 1, 1, 64]]
                out_sh = [[1, 1, 5120], [3, 4, 10240], [1, 1, 12288], [1, 1, 4, 256], [1, 1, 4, 256]]
            elif name == MIDDLE:
                in_sh = [[1, 1, 5120], [1, 1, 12288], [1, win, 4, 256], [1, win, 4, 256], [1, 1, 1, win],
                         [3, 4, 10240], [1, 48, 128, 128], [1, 48, 128, 128], [1, 48, 128, 128],
                         [1, 1, 1, 64], [1, 1, 1, 64]]
                out_sh = [[1, 1, 5120], [3, 4, 10240], [1, 1, 12288], [1, 1, 4, 256], [1, 1, 4, 256]]
            else:
                in_sh = [[1, 1, 5120], [1, 1, 12288], [1, win, 4, 256], [1, win, 4, 256], [1, 1, 1, win]]
                out_sh = [[1, 1, 5120]]

            # Keep name length >= len("qwen35_shift_stage_14") for in-place flatbuffer rename in detach().
            graph_name = "qwen35_shift_stage_00" if name == MIDDLE else name
            with importer(in_sh, out_sh, graph_name, platform.LLM_QUANTIZED, ["F32"] * len(in_sh), weight_file="../w.npz") as m:
                T, ip = m.get_tensor_type, m.insert_point
                emit_lin = _emit_lin_decode_q38 if use_dconv else dense.emit_lin_layer_decode
                if name == HEAD:
                    x = top.MulConstOp(T([1, 1, 5120]), m.create_input_op(loc("x"), 0), const_val=1.0, loc=loc("in0_bf16"), ip=ip).output
                    conv_in = m.create_input_op(loc("conv_in"), 1)
                    recs = [m.create_input_op(loc(f"rec{j}"), 2 + j) for j in range(3)]
                    cos, sin = m.create_input_op(loc("cos"), 5), m.create_input_op(loc("sin"), 6)
                    c_outs = []
                    for j in range(3):
                        ci = dense._sl(m, top, loc, [1, 4, 10240], conv_in, [j, 0, 0], [j + 1, 4, 10240], f"ci{j}")
                        x, co = emit_lin(m, j, x, ci, recs[j], meta, cfg)
                        c_outs.append(co)
                    conv_out = top.ConcatOp(T([3, 4, 10240]), c_outs, axis=0, loc=loc("conv_out"), ip=ip).output
                    q_out, k_out, v_out, g_out = dense.emit_attn_pre_L(m, 3, x, cos, sin, meta, cfg, 1)
                    q_flat = top.ReshapeOp(T([1, 1, 6144]), q_out, shape=[1, 1, 6144], loc=loc("q_flat"), ip=ip).output
                    qg_out = top.ConcatOp(T([1, 1, 12288]), [q_flat, g_out], axis=2, loc=loc("qg_out"), ip=ip).output
                    m.create_return_op([x, conv_out, qg_out, k_out, v_out])
                elif name == MIDDLE:
                    res_in = top.MulConstOp(T([1, 1, 5120]), m.create_input_op(loc("res_in"), 0), const_val=1.0, loc=loc("in0_bf16"), ip=ip).output
                    qg_in = m.create_input_op(loc("qg_in"), 1)
                    hk, hv, mask = m.create_input_op(loc("hk"), 2), m.create_input_op(loc("hv"), 3), m.create_input_op(loc("mask"), 4)
                    conv_in = m.create_input_op(loc("conv_in"), 5)
                    recs = [m.create_input_op(loc(f"rec{j}"), 6 + j) for j in range(3)]
                    cos, sin = m.create_input_op(loc("cos"), 9), m.create_input_op(loc("sin"), 10)
                    q_in = top.ReshapeOp(T([1, 1, 24, 256]), dense._sl(m, top, loc, [1, 1, 6144], qg_in, [0, 0, 0], [1, 1, 6144], "q_in_sl"), shape=[1, 1, 24, 256], loc=loc("q_in_r"), ip=ip).output
                    gate_in = dense._sl(m, top, loc, [1, 1, 6144], qg_in, [0, 0, 6144], [1, 1, 12288], "g_in_sl")
                    fa = top.FAttentionOp(T([1, 1, 6144]), q_in, hk, hv, mask, m.none_op, scale=256 ** -0.5, batch=1, q_head=24, kv_head=4, dim=256, mq=1, mk=win, keep_dims=False, mask_size=0, loc=loc("L03.fa"), ip=ip).output
                    x = dense.emit_attn_post_L(m, 3, res_in, fa, gate_in, meta, cfg, 1)
                    c_outs = []
                    for j in range(3):
                        ci = dense._sl(m, top, loc, [1, 4, 10240], conv_in, [j, 0, 0], [j + 1, 4, 10240], f"ci{j}")
                        x, co = emit_lin(m, 4 + j, x, ci, recs[j], meta, cfg)
                        c_outs.append(co)
                    conv_out = top.ConcatOp(T([3, 4, 10240]), c_outs, axis=0, loc=loc("conv_out"), ip=ip).output
                    q_out, k_out, v_out, g_out = dense.emit_attn_pre_L(m, 7, x, cos, sin, meta, cfg, 1)
                    q_flat = top.ReshapeOp(T([1, 1, 6144]), q_out, shape=[1, 1, 6144], loc=loc("q_flat"), ip=ip).output
                    qg_out = top.ConcatOp(T([1, 1, 12288]), [q_flat, g_out], axis=2, loc=loc("qg_out"), ip=ip).output
                    m.create_return_op([x, conv_out, qg_out, k_out, v_out])
                else:
                    res_in = top.MulConstOp(T([1, 1, 5120]), m.create_input_op(loc("res_in"), 0), const_val=1.0, loc=loc("in0_bf16"), ip=ip).output
                    qg_in = m.create_input_op(loc("qg_in"), 1)
                    hk, hv, mask = m.create_input_op(loc("hk"), 2), m.create_input_op(loc("hv"), 3), m.create_input_op(loc("mask"), 4)
                    q_in = top.ReshapeOp(T([1, 1, 24, 256]), dense._sl(m, top, loc, [1, 1, 6144], qg_in, [0, 0, 0], [1, 1, 6144], "q_in_sl"), shape=[1, 1, 24, 256], loc=loc("q_in_r"), ip=ip).output
                    gate_in = dense._sl(m, top, loc, [1, 1, 6144], qg_in, [0, 0, 6144], [1, 1, 12288], "g_in_sl")
                    fa = top.FAttentionOp(T([1, 1, 6144]), q_in, hk, hv, mask, m.none_op, scale=256 ** -0.5, batch=1, q_head=24, kv_head=4, dim=256, mq=1, mk=win, keep_dims=False, mask_size=0, loc=loc("L63.fa"), ip=ip).output
                    x = dense.emit_attn_post_L(m, 63, res_in, fa, gate_in, meta, cfg, 1)
                    m.create_return_op([x])
                (sub / f"{graph_name}.mlir").write_text(m.print_module())

            final = _run_tpuc_w4bf16_split(sub, graph_name, qt, env)
            if use_dconv and name != TAIL:
                final.write_text(_wrap_all_custom(final.read_text(), "q38_conv_decode", 6, 2, expected=3))
            count = len(_layout(owners[name]))
            template = q._cb_template(final, model, 0, count, network=name)
            exp_fa = 1 if (use_decode_fa and name != HEAD) else 0
            path = _codegen_template(template, model, 0, graph_name, sub / "out", name, env, expected_decode_fa=exp_fa)
            (net,) = q._cb_header(path)[2]
            if _io(net.Parameter(0)) != _io(owners[name].Parameter(idx)):
                raise ValueError(f"Changed shift IO {name}/{tag}")
            profiles[f"{name}/{tag}"] = compile_profile(sub / "out")
            for key in sparse:
                sparse[key].append(detach(path, sub / f"{key}.sparse", owners[key], key))
            path.unlink()
            for npz in sub.glob("*.npz"):
                npz.unlink()
        for key, stages in sparse.items():
            paths.append(_combine(stages, out / f"{key}.bmodel"))
        shutil.rmtree(folder)
    return paths, profiles


# ---------------------------------------------------------------------------
# 9. Prefill Layer Projections (qwen35_pf_L{0..63}_{pre,post})
#    Replaces A16MatMul + SwiGLU BEFORE layer-group/address-assign to eliminate
#    the dead 142.6 MiB [1, 2048, 34816] neuron buffer (~750 MiB ION saved!).
# ---------------------------------------------------------------------------

def _rewrite_wr_prefill(text: str, layer: int, kind: str, length: int) -> str:
    if length < 256:
        return text
    lines = text.splitlines()

    def parse_a16(line: str, k: int, n: int):
        m = re.fullmatch(
            r'\s*(%\d+) = "tpu\.A16MatMul"\((.+?)\) '
            r'\{dq_type = "NONE", multicore = true, q_group_size = 128 : i64, '
            r'sign = true, w_transpose = true, weight_bits = 4 : i64\} : '
            r'\((.+?), none, none\) -> (tensor<[^>]+>) (loc\(.+\))',
            line,
        )
        if not m:
            raise ValueError(f"Unsupported prefill A16MatMul: {line}")
        res, args_s, sig_s, out_t, loc = m.groups()
        args = args_s.split(", ")
        types = re.findall(r"tensor<[^>]+>", sig_s)
        if (
            len(args) != 5
            or args[3] != args[4]
            or types != [f"tensor<1x{length}x{k}xbf16>", f"tensor<{n}x{k // 2}xui8>", f"tensor<16x{n // 16}x{k // 64}xbf16>"]
            or out_t != f"tensor<1x{length}x{n}xbf16>"
        ):
            raise ValueError(f"Unexpected A16MatMul shapes ({k}x{n}): {line}")
        return res, args, types, out_t, loc

    a16_lines = [l for l in lines if '"tpu.A16MatMul"' in l]
    if kind == "pre":
        if len(a16_lines) != 1:
            raise ValueError(f"Expected 1 A16MatMul in pre L{layer}, got {len(a16_lines)}")
        k, n = (5120, 16384 if layer == 0 else 14336)
        res, args, types, out_t, loc = parse_a16(a16_lines[0], k, n)
        repl = (
            f'      {res} = "tpu.Custom"({args[0]}, {args[1]}, {args[2]}, {args[3]}) '
            f'{{name = "q38_dense_pf", params = []}} : ({", ".join(types)}, none) -> {out_t} {loc}'
        )
        return text.replace(a16_lines[0], repl, 1)

    # kind == "post": out_proj (6144->5120), mlp_gu (5120->34816) + SwiGLU -> 17408, mlp_down (17408->5120)
    if len(a16_lines) != 3:
        raise ValueError(f"Expected 3 A16MatMul in post L{layer}, got {len(a16_lines)}")
    o_res, o_args, o_types, o_out, o_loc = parse_a16(a16_lines[0], 6144, 5120)
    gu_res, gu_args, gu_types, _, _ = parse_a16(a16_lines[1], 5120, 34816)
    d_res, d_args, d_types, d_out, d_loc = parse_a16(a16_lines[2], 17408, 5120)

    # Match the exact 4-op SwiGLU chain immediately between mlp_gu and mlp_down.
    idx_gu = lines.index(a16_lines[1])
    idx_dn = lines.index(a16_lines[2])
    chain = lines[idx_gu + 1 : idx_dn]
    # Keep any Weight defs between gu and down (mlp_down weight & scale are right before mlp_down).
    kept_weights = [l for l in chain if '"top.Weight"' in l]
    swiglu_ops = [l for l in chain if '"top.Weight"' not in l]
    if len(swiglu_ops) != 4:
        raise ValueError(f"Expected 4 SwiGLU ops between gu and down, got {len(swiglu_ops)}: {swiglu_ops}")
    m_s0 = re.match(r'\s*(%\d+) = "tpu\.Slice"\(' + re.escape(gu_res) + r',.*ends = \[1, ' + str(length) + r', 17408\].*offset = \[0, 0, 0\]', swiglu_ops[0])
    m_s1 = re.match(r'\s*(%\d+) = "tpu\.Slice"\(' + re.escape(gu_res) + r',.*ends = \[1, ' + str(length) + r', 34816\].*offset = \[0, 0, 17408\]', swiglu_ops[1])
    if not m_s0 or not m_s1:
        raise ValueError(f"Unexpected SwiGLU slices: {swiglu_ops[:2]}")
    m_act = re.match(r'\s*(%\d+) = "tpu\.Active"\(' + re.escape(m_s0[1]) + r'\) \{mode = #tpu<active_mode SILU>\}', swiglu_ops[2])
    if not m_act:
        raise ValueError(f"Unexpected SwiGLU SiLU: {swiglu_ops[2]}")
    m_mul = re.fullmatch(
        r'\s*(%\d+) = "tpu\.Mul"\(' + re.escape(m_act[1]) + r', ' + re.escape(m_s1[1]) + r'\) \{[^}]*do_relu = false[^}]*\} : '
        r'\(tensor<1x' + str(length) + r'x17408xbf16>, tensor<1x' + str(length) + r'x17408xbf16>\) -> '
        r'(tensor<1x' + str(length) + r'x17408xbf16>) (loc\(.+\))',
        swiglu_ops[3],
    )
    if not m_mul or m_mul[1] != d_args[0]:
        raise ValueError(f"Unexpected SwiGLU Mul: {swiglu_ops[3]} vs down input {d_args[0]}")

    o_repl = (
        f'      {o_res} = "tpu.Custom"({o_args[0]}, {o_args[1]}, {o_args[2]}, {o_args[3]}) '
        f'{{name = "q38_dense_pf", params = []}} : ({", ".join(o_types)}, none) -> {o_out} {o_loc}'
    )
    sw_repl = (
        f'      {m_mul[1]} = "tpu.Custom"({gu_args[0]}, {gu_args[1]}, {gu_args[2]}, {gu_args[3]}) '
        f'{{name = "q38_swiglu_pf", params = []}} : ({", ".join(gu_types)}, none) -> {m_mul[2]} {m_mul[3]}'
    )
    d_repl = (
        f'      {d_res} = "tpu.Custom"({d_args[0]}, {d_args[1]}, {d_args[2]}, {d_args[3]}) '
        f'{{name = "q38_dense_pf", params = []}} : ({", ".join(d_types)}, none) -> {d_out} {d_loc}'
    )
    out_lines = []
    for i, l in enumerate(lines):
        if l == a16_lines[0]:
            out_lines.append(o_repl)
        elif i == idx_gu:
            out_lines.append(sw_repl)
            out_lines.extend(kept_weights)
        elif idx_gu < i < idx_dn:
            continue
        elif i == idx_dn:
            out_lines.append(d_repl)
        else:
            out_lines.append(l)
    return "\n".join(out_lines) + "\n"


def _prefill_templates(checkpoint: Path, model: Path, root: Path, layer: int, kind: str,
                       env: dict[str, str], *, use_conv_pf: bool = True, use_dense_pf: bool = True):
    import numpy as np

    cfg = json.loads((checkpoint / "config.json").read_text())
    r = dense.SafetensorsReader(checkpoint)
    loc, _, top, importer, platform = dense._mlir_env()
    wd, meta = {}, {}
    if layer == 0:
        dense.add_lin_layer_weights(wd, meta, r, 0, cfg)
        owner, start, count = HEAD, 0, 20
    elif layer == 3 and kind == "pre":
        dense.add_attn_pre_weights(wd, meta, r, 3, cfg)
        owner, start, count = HEAD, 60, 5
    elif layer == 3 and kind == "post":
        dense.add_attn_post_weights(wd, meta, r, 3, cfg)
        owner, start, count = MIDDLE, 0, 7
    else:
        raise ValueError(f"Unexpected template ({layer}, {kind})")
    np.savez(root / "w.npz", **wd)
    del wd
    qt = dense._write_qtable(root / "q.txt", dense.bf16_qtable_lines(meta, prequantized=True))
    name = f"qwen35_pf_L{layer}_{kind}"
    templates = []
    for L in q38.PREFILL:
        sub = root / f"pf_L{layer}_{kind}_n{L}"
        sub.mkdir(parents=True, exist_ok=True)
        if layer == 0 and kind == "pre":
            in_sh = [[1, L, 5120], [1, 4, 10240]]
            out_sh = [[1, L, 16, 128], [1, L, 16, 128], [1, L, 48, 128], [1, L, 48], [1, L, 48], [1, L, 6144], [1, 4, 10240]]
            with importer(in_sh, out_sh, name, platform.LLM_QUANTIZED, ["F32"] * 2, weight_file="../w.npz") as m:
                in0, in_conv = m.create_input_op(loc("x"), 0), m.create_input_op(loc("conv_in"), 1)
                outs = _emit_lin_pre_q38(m, 0, in0, in_conv, meta, cfg, L, use_conv_pf=(use_conv_pf and L >= 256))
                m.create_return_op(list(outs))
                (sub / f"{name}.mlir").write_text(m.print_module())
        elif layer == 0 and kind == "post":
            in_sh = [[1, L, 5120], [1, L, 48, 128], [1, L, 6144]]
            out_sh = [[1, L, 5120]]
            with importer(in_sh, out_sh, name, platform.LLM_QUANTIZED, ["F32"] * 3, weight_file="../w.npz") as m:
                xs = [m.create_input_op(loc(n), i) for i, n in enumerate(["res_in", "core_in", "z_silu"])]
                m.create_return_op([dense.emit_lin_post_L(m, 0, xs[0], xs[1], xs[2], meta, cfg, L)])
                (sub / f"{name}.mlir").write_text(m.print_module())
        elif layer == 3 and kind == "pre":
            in_sh = [[1, L, 5120], [1, L, 1, 64], [1, L, 1, 64]]
            out_sh = [[1, L, 24, 256], [1, L, 4, 256], [1, L, 4, 256], [1, L, 6144]]
            with importer(in_sh, out_sh, name, platform.LLM_QUANTIZED, ["F32"] * 3, weight_file="../w.npz") as m:
                xs = [m.create_input_op(loc(n), i) for i, n in enumerate(["x", "cos", "sin"])]
                m.create_return_op(list(dense.emit_attn_pre_L(m, 3, xs[0], xs[1], xs[2], meta, cfg, L)))
                (sub / f"{name}.mlir").write_text(m.print_module())
        else:
            in_sh = [[1, L, 5120], [1, L, 6144], [1, L, 6144]]
            out_sh = [[1, L, 5120]]
            with importer(in_sh, out_sh, name, platform.LLM_QUANTIZED, ["F32"] * 3, weight_file="../w.npz") as m:
                T, ip = m.get_tensor_type, m.insert_point
                res_in = top.MulConstOp(
                    T([1, L, 5120]), m.create_input_op(loc("res_in"), 0),
                    const_val=1.0, loc=loc("in0_bf16"), ip=ip,
                ).output
                fa_in = m.create_input_op(loc("fa_out"), 1)
                g_in = top.MulConstOp(
                    T([1, L, 6144]), m.create_input_op(loc("gate"), 2),
                    const_val=1.0, loc=loc("g_bf16"), ip=ip,
                ).output
                m.create_return_op([dense.emit_attn_post_L(m, 3, res_in, fa_in, g_in, meta, cfg, L)])
                (sub / f"{name}.mlir").write_text(m.print_module())

        wr_fn = (lambda t, _l=layer, _k=kind, _L=L: _rewrite_wr_prefill(t, _l, _k, _L)) if use_dense_pf else None
        final = _run_tpuc_w4bf16_split(sub, name, qt, env, wr_transform=wr_fn)
        text = final.read_text()
        if L >= 256:
            if use_conv_pf and layer == 0 and kind == "pre":
                text = _wrap_all_custom(text, "q38_conv_pf", 6, 5, expected=1)
            if use_dense_pf:
                if kind == "pre":
                    text = _wrap_all_custom(text, "q38_dense_pf", 3, 1, expected=1)
                else:
                    text = _wrap_all_custom(text, "q38_dense_pf", 3, 1, expected=2)
                    text = _wrap_all_custom(text, "q38_swiglu_pf", 3, 1, expected=1)
        final.write_text(text)
        templates.append(q._cb_template(final, model, start, count, network=owner))
    return templates


def layer_graphs(checkpoint: Path, model: Path, owners: dict, work: Path, out: Path,
                 env: dict[str, str], *, use_conv_pf: bool = True, use_dense_pf: bool = True):
    profiles, paths = {}, []
    plans_pre = [
        (HEAD, [(0, 0), (1, 20), (2, 40), (3, 60)]),
        (MIDDLE, [(4, 7), (5, 27), (6, 47), (7, 67)]),
    ]
    plans_post = [
        (HEAD, [(0, 0), (1, 20), (2, 40)]),
        (MIDDLE, [(3, 0), (4, 7), (5, 27), (6, 47)]),
        (TAIL, [(63, 0)]),
    ]
    for kind, plans in (("pre", plans_pre), ("post", plans_post)):
        for source in (0, 3):
            root = work / f"pf_{kind}_{source}"
            root.mkdir(parents=True, exist_ok=True)
            templates = _prefill_templates(
                checkpoint, model, root, source, kind, env,
                use_conv_pf=use_conv_pf, use_dense_pf=use_dense_pf,
            )
            for owner, steps in plans:
                copies = list(_middle_copies(owners)) if owner == MIDDLE else [owners[owner]]
                for layer, start in steps:
                    if (layer % 4 == 3) != (source == 3):
                        continue
                    name = f"qwen35_pf_L{layer:02d}_{kind}"
                    groups = {f"qwen35_pf_L{layer + 4 * j}_{kind}": [] for j in range(len(copies))}
                    for i, (L, template) in enumerate(zip(q38.PREFILL, templates)):
                        sub = root / f"{name}_{L}"
                        text = template[0].replace(f"@qwen35_pf_L{source}_{kind}", "@" + name)
                        path = _codegen_template((text, *template[1:]), model, start, name, sub, owner, env)
                        (net,) = q._cb_header(path)[2]
                        profiles[f"{name}/{L}"] = compile_profile(sub)
                        for copy, (alias, files) in zip(copies, groups.items()):
                            if _io(net.Parameter(0)) != _io(owners[alias].Parameter(i)):
                                raise ValueError(f"Changed prefill IO {alias}/{L}")
                            files.append(detach(path, sub / f"{alias}.sparse", copy, alias))
                        path.unlink()
                    for alias, files in groups.items():
                        paths.append(_combine(files, out / f"{alias}.bmodel"))
            shutil.rmtree(root)
    if len(paths) != 128:
        raise ValueError(f"Expected 128 prefill layer graphs, got {len(paths)}")
    return paths, profiles


# ---------------------------------------------------------------------------
# 10. Continuous Batching Decode Stages (qwen38_cb_{0..16}_b{2..8})
#     Packs each slot's 3 rec states into [3, 48, 128, 128] (in-place, 0 tag-2
#     overflow!). B=2..5 use per-slot conv; B=6..8 pack conv_in/out [B, 3, 4, 10240].
# ---------------------------------------------------------------------------

def _replay_global_cb_norms(sub: Path, name: str, env: dict[str, str], st_idx: int, final: Path) -> Path:
    """Keep GDN/residual RMSNorms global so B>=5 matches B=1 BF16 reductions bit-for-bit.

    At B>=5, layer-group opt=2 can fuse L*.gdn_norm into a local group whose BF16
    reduction differs from the global RMSNorm used at B=1..4. Split only those
    groups in the layer-group cache and replay with opt=4, keeping Q/K norms local.
    """
    def bad_norms(text: str) -> list[str]:
        norms = [ln for ln in text.splitlines() if '"tpu.RMSNorm"' in ln]
        check = norms[:-2] if st_idx < 16 else norms
        return [ln for ln in check if "ginfo =" in ln]

    if not bad_norms(final.read_text()):
        return final
    caches = list(sub.glob("*.layer_group_cache.json"))
    if len(caches) != 1:
        raise ValueError(f"Expected 1 layer_group_cache.json in {sub}, got {caches}")
    cache = caches[0]
    plan = json.loads(cache.read_text())
    sub0 = plan["subfunc_0"]
    local = sub0["GroupLayer"]
    groups = [
        g for g in local
        if any(loc.endswith((".gdn_norm", ".input_ln", ".post_ln")) for loc in g["locs"])
    ]
    if not groups:
        raise ValueError(f"Cannot locate local RMSNorm group in {cache}")
    order = sorted([*local, *sub0["GlobalLayer"]], key=lambda row: row["index"])
    for group in groups:
        start = group["func_start_idx"]
        idx = order.index(group)
        order[idx : idx + 1] = [
            dict(func_idx=start + i, group_cost=0, loc=loc_name)
            for i, loc_name in enumerate(group["locs"])
        ]
    for idx, op in enumerate(order):
        op["index"] = idx
    sub0["GroupLayer"] = [op for op in order if "locs" in op]
    sub0["GlobalLayer"] = [op for op in order if "loc" in op]
    cache.write_text(json.dumps(plan))

    wr_p = sub / f"{name}_bm1684x2_w4bf16_wr.mlir"
    subprocess.run(
        [
            "tpuc-opt", str(wr_p), "--mlir-disable-threading",
            "--subnet-divide=dynamic=False", "--op-reorder", "--topo-sort",
            "--layer-group=opt=4 group_by_cores=auto compress_mode=none debugger=0 disable_group_overlap=false lgcache=true config_filename= enable_lghash=False lghash_dir=",
            "--affine-opt", "--core-parallel", "--after-layergroup-weight-reorder", "--address-assign",
            "-o", str(final),
        ],
        cwd=sub,
        env=env,
        check=True,
    )
    if bad_norms(final.read_text()):
        raise ValueError(f"Failed to force global RMSNorm in {name}")
    return final


def _check_cb_states(text: str, batch: int):
    state_pat = r"tensor<1x48x128x128xbf16, (\d+)"
    bank_pat = r"tensor<3x48x128x128xbf16, (\d+)"

    def addrs(op: str, pat: str):
        return [int(n) for line in text.splitlines() if op in line for n in re.findall(pat, line)]

    bases = addrs('"top.Input"', bank_pat)
    expected = [a + j * (48 * 128 * 128 * 2) for j in range(3) for a in bases]
    actual = addrs('"tpu.RecurrentGatedDeltaRule"', state_pat)
    if len(bases) != batch or len(set(expected)) != len(expected) or actual != expected:
        raise ValueError(f"Recurrent state not updated in-place: expected {len(expected)} addrs, got {len(actual)}")


def cb_graphs(checkpoint: Path, model: Path, owners: dict, work: Path, out: Path,
              manifest: dict, env: dict[str, str], batches=BATCHES, *, use_dconv: bool = True):
    import numpy as np

    cfg = json.loads((checkpoint / "config.json").read_text())
    r = dense.SafetensorsReader(checkpoint)
    loc, _, top, importer, platform = dense._mlir_env()
    profiles, paths = {}, []

    for batch in batches:
        pack_conv = batch >= 6
        stage_files = []
        for st_idx, owner in ((0, HEAD), (1, MIDDLE), (16, TAIL)):
            name = f"qwen38_cb_{st_idx:02d}_b{batch}" if st_idx == 1 else f"qwen38_cb_{st_idx}_b{batch}"
            # Keep name length >= len("qwen38_cb_15_b8") when detaching middle stages!
            sub = work / f"cb_{st_idx}_b{batch}"
            sub.mkdir(parents=True, exist_ok=True)
            wd, meta = {}, {}
            if st_idx > 0:
                dense.add_attn_post_weights(wd, meta, r, 3 if st_idx == 1 else 63, cfg)
            if st_idx < 16:
                first = st_idx * 4
                for j in range(3):
                    dense.add_lin_layer_weights(wd, meta, r, first + j, cfg)
                dense.add_attn_pre_weights(wd, meta, r, first + 3, cfg)
            np.savez(sub / "w.npz", **wd)
            del wd
            qt = dense._write_qtable(sub / "q.txt", dense.bf16_qtable_lines(meta, prequantized=True))

            inputs = {"x": [1, batch, 5120]}
            outputs = [[1, batch, 5120]]
            if st_idx > 0:
                inputs["fa"] = [1, batch, 6144]
                inputs["gate"] = [1, batch, 6144]
            if st_idx < 16:
                inputs["cos"] = [1, batch, 1, 64]
                inputs["sin"] = [1, batch, 1, 64]
                outputs.extend([[1, batch, 24, 256], [1, batch, 6144], [1, batch, 4, 256], [1, batch, 4, 256]])
                if pack_conv:
                    inputs["conv_all"] = [batch, 3, 4, 10240]
                    outputs.append([batch, 3, 4, 10240])
                else:
                    for i in range(batch):
                        inputs[f"conv_{i}"] = [3, 4, 10240]
                        outputs.append([3, 4, 10240])
                for i in range(batch):
                    inputs[f"rec_{i}"] = [3, 48, 128, 128]
            if len(inputs) + len(outputs) > 26:
                raise ValueError(f"IO tags exceed 26 for {name}: {len(inputs)}+{len(outputs)}")

            emit_lin = _emit_lin_decode_q38 if use_dconv else dense.emit_lin_layer_decode
            with importer(list(inputs.values()), outputs, name, platform.LLM_QUANTIZED, ["F32"] * len(inputs), weight_file="w.npz") as m:
                T, ip = m.get_tensor_type, m.insert_point
                args = {k: m.create_input_op(loc(k), i) for i, k in enumerate(inputs)}
                x = args["x"]
                if st_idx > 0:
                    x = top.MulConstOp(T(inputs["x"]), x, const_val=1.0, loc=loc("in0_bf16"), ip=ip).output
                    gate = top.MulConstOp(T(inputs["gate"]), args["gate"], const_val=1.0, loc=loc("g_bf16"), ip=ip).output
                    x = dense.emit_attn_post_L(m, 3 if st_idx == 1 else 63, x, args["fa"], gate, meta, cfg, batch)
                result = []
                if st_idx < 16:
                    first = st_idx * 4
                    history = [[] for _ in range(batch)]
                    for j in range(3):
                        if pack_conv:
                            conv = [
                                top.ReshapeOp(
                                    T([1, 4, 10240]),
                                    dense._sl(m, top, loc, [1, 1, 4, 10240], args["conv_all"], [i, j, 0, 0], [i + 1, j + 1, 4, 10240], f"cs{i}_{j}"),
                                    shape=[1, 4, 10240], loc=loc(f"c{i}_{j}"), ip=ip,
                                ).output
                                for i in range(batch)
                            ]
                        else:
                            conv = [
                                dense._sl(m, top, loc, [1, 4, 10240], args[f"conv_{i}"], [j, 0, 0], [j + 1, 4, 10240], f"c{i}_{j}")
                                for i in range(batch)
                            ]
                        rec = [
                            dense._sl(m, top, loc, [1, 48, 128, 128], args[f"rec_{i}"], [j, 0, 0, 0], [j + 1, 48, 128, 128], f"r{i}_{j}")
                            for i in range(batch)
                        ]
                        x, updates = emit_lin(m, first + j, x, conv, rec, meta, cfg)
                        for row, upd in zip(history, updates):
                            row.append(upd)
                    q_out, k_out, v_out, g_out = dense.emit_attn_pre_L(m, first + 3, x, args["cos"], args["sin"], meta, cfg, batch)
                    result.extend([q_out, g_out, k_out, v_out])
                    if pack_conv:
                        per_slot = [
                            top.ReshapeOp(
                                T([1, 3, 4, 10240]),
                                top.ConcatOp(T([3, 4, 10240]), history[i], axis=0, loc=loc(f"co{i}"), ip=ip).output,
                                shape=[1, 3, 4, 10240], loc=loc(f"cor{i}"), ip=ip,
                            ).output
                            for i in range(batch)
                        ]
                        result.append(top.ConcatOp(T([batch, 3, 4, 10240]), per_slot, axis=0, loc=loc("co_all"), ip=ip).output)
                    else:
                        for i in range(batch):
                            result.append(top.ConcatOp(T([3, 4, 10240]), history[i], axis=0, loc=loc(f"co{i}"), ip=ip).output)
                m.create_return_op([x] + result)
                (sub / f"{name}.mlir").write_text(m.print_module())

            final = _run_tpuc_w4bf16_split(sub, name, qt, env, lg_opt=2)
            final = _replay_global_cb_norms(sub, name, env, st_idx, final)
            text = final.read_text()
            if st_idx < 16:
                if use_dconv:
                    text = _wrap_all_custom(text, "q38_conv_decode", 6, 2, expected=3 * batch)
                _check_cb_states(text, batch)
                final.write_text(text)
            count = len(_layout(owners[owner]))
            template = q._cb_template(final, model, 0, count, network=owner)
            graph = _codegen_template(template, model, 0, name, sub / "out", owner, env)
            (net,) = q._cb_header(graph)[2]
            if _io(net.Parameter(0)) != [(8, s) for s in [*inputs.values(), *outputs]]:
                raise ValueError(f"Unexpected BF16 IO in {name}")
            profiles[f"qwen38_cb_{st_idx}_b{batch}"] = compile_profile(sub / "out")
            if st_idx == 1:
                for j, copy in enumerate(_middle_copies(owners)):
                    alias = f"qwen38_cb_{1 + j}_b{batch}"
                    stage_files.append(detach(graph, sub / f"{alias}.sparse", copy, alias))
            else:
                alias = f"qwen38_cb_{st_idx}_b{batch}"
                stage_files.append(detach(graph, sub / f"{alias}.sparse", owners[owner], alias))
            graph.unlink()
            for npz in sub.glob("*.npz"):
                npz.unlink()
        paths.append(_combine(stage_files, out / f"cb_b{batch}.bmodel"))
        for st_idx in (0, 1, 16):
            shutil.rmtree(work / f"cb_{st_idx}_b{batch}")
    manifest["decode_batches"] = list(batches)
    manifest["cb_packed_rec"] = True
    return paths, profiles


# ---------------------------------------------------------------------------
# Assembly & Full Bit-Exact Coefficient Audit
# ---------------------------------------------------------------------------

def _prepare_base(path: Path, replacements: dict) -> list[str]:
    from debugger import bmodel_fbs as fb

    _, data, nets = q._cb_header(path)
    root = fb.Model.GetRootAsModel(data, 0)
    vector = root._tab.Vector(root._tab.Offset(12))
    if struct.unpack_from("<I", data, vector - 4)[0] != len(nets):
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
    order = {key: i for i, key in enumerate(banks)}
    kept.sort(key=lambda n: order.get(_key(n.Parameter(0)), len(order)))
    struct.pack_into("<I", data, vector - 4, len(kept))
    for i, net in enumerate(kept):
        slot = vector + 4 * i
        struct.pack_into("<I", data, slot, net._tab.Pos - slot)
    data[vector + len(kept) * 4 : vector + len(nets) * 4] = bytes(4 * (len(nets) - len(kept)))
    with path.open("r+b") as f:
        f.seek(64)
        f.write(data)
    q._cb_references(path, restore=False)
    return temporary


def coefficient_hashes(path: Path) -> dict:
    _, buf, nets = q._cb_header(path)
    blocks = {}
    for net in nets:
        for i in range(net.ParameterLength()):
            stage = net.Parameter(i)
            key = _key(stage)
            if key is None:
                continue
            block = stage.CoeffMem().BinaryCoeff()
            start, size = block.Start() + 64 + len(buf), block.Size()
            if (
                not size
                or start + size > path.stat().st_size
                or blocks.setdefault(key, (start, size)) != (start, size)
            ):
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


def assemble(model: Path, parts: list[Path], out: Path, *, allow_tag2_legacy: bool = False):
    additions = {}
    for path in parts:
        for key, net in _inventory(path).items():
            if key in additions:
                raise ValueError(f"Repeated replacement for {key}")
            additions[key] = net
    if not additions:
        raise ValueError("No replacement networks")
    old = _inventory(model, allow_tag2_legacy=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        base = Path(temp) / "base.bmodel"
        subprocess.run(["cp", "--reflink=auto", "--", str(model), str(base)], check=True)
        base.chmod(0o600)
        temporary = _prepare_base(base, additions)
        _combine([base, *parts], out)
        q._cb_references(out, restore=True)
        for name in temporary:
            _strip_net_from_bmodel_inplace(out, name)
    merged = _inventory(out, allow_tag2_legacy=allow_tag2_legacy)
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
        raise ValueError("Original coefficient bytes were NOT preserved!")
    info = subprocess.check_output(["model_tool", "--info", str(out)], text=True)
    dense.verify_zero_host_mem(info)
    q38.validate_layout(info)
    q38.validate_aux_info(info)
    return merged, hashes, info


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(8 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def _check_base(manifest: dict, cfg: dict):
    q38.validate(cfg)
    expected = {
        "schema": "qwen38-dense-fused4-v1",
        "indexer": "qwen38-dense-fused4",
        "model": "qwen3.8-27b_vit_bf16lm_seq131072_fused4.bmodel",
        "capacity": 131072,
        "hidden_size": 5120,
        "intermediate_size": 17408,
        "num_layers": 64,
        "vocab_size": 248320,
        "windows": list(q38.WINDOWS),
        "prefill_lens": list(q38.PREFILL),
        "gdn_lens": list(q38.GDN),
        "embed_file": "embed_bf16.bin",
        "mtp_seed_norm": "mtp_norm.bin",
        "lm_head_quantize": "bf16",
        "has_vit": True,
        "vit_static": True,
        "network_count": 190,
        "decode_batches": [2, 4],
    }
    for k, v in expected.items():
        if manifest.get(k) != v:
            raise ValueError(f"Unsupported base manifest {k}: {manifest.get(k)} != {v}")


def upgrade(checkpoint: Path, base: Path, output: Path, scratch: Path,
            *, components: tuple[str, ...] = ALL_COMPONENTS, batches: tuple[int, ...] = BATCHES) -> Path:
    checkpoint, base, output, scratch = (p.resolve() for p in (checkpoint, base, output, scratch))
    if output.exists():
        raise FileExistsError(output)
    if any(dst.is_relative_to(src) for src in (base, checkpoint) for dst in (output, scratch)):
        raise ValueError("Keep build directories outside both inputs")
    comp = set(components)
    unknown = comp - set(ALL_COMPONENTS)
    if unknown:
        raise ValueError(f"Unknown components: {unknown}")

    manifest = json.loads((base / "model-manifest.json").read_text())
    cfg = json.loads((checkpoint / "config.json").read_text())
    _check_base(manifest, cfg)
    if cfg != json.loads((base / "config/config.json").read_text()):
        raise ValueError("Base and checkpoint config.json differ")
    model = base / manifest["model"]
    embed = base / manifest["embed_file"]
    mtp_norm = base / manifest["mtp_seed_norm"]
    owners = _inventory(model, allow_tag2_legacy=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as temp, tempfile.TemporaryDirectory(dir=output.parent) as staging:
        work, stage = Path(temp), Path(staging)
        dest = stage / "volume"
        dest.mkdir()
        parts, profiles = [], {}

        need_decode_ppl = bool(comp & {"shift", "cb_fa"}) and ("kv" in comp)
        dec_env = compile_ppl(work / "ppl_dec", decode=True) if need_decode_ppl else None
        k_env = _kernel_env(work / "plugin", dec_env)

        if "gdn" in comp:
            print("Building gdn_graphs", flush=True)
            g, p = gdn_graphs(checkpoint, work, manifest)
            parts.extend(g)
            profiles.update(p)
        if "verify_rec" in comp:
            print("Building verify_rec_graphs", flush=True)
            g, p = verify_rec_graphs(work, manifest)
            parts.extend(g)
            profiles.update(p)
        if "kv" in comp:
            print("Building kv_graphs", flush=True)
            g, p = kv_graphs(work, manifest, k_env)
            parts.extend(g)
            profiles.update(p)
        if "causal" in comp:
            print("Building causal_graphs", flush=True)
            c_env = compile_ppl(work / "ppl_causal", attention="qwen38_causal")
            g, p = causal_graphs(checkpoint, work, c_env)
            parts.extend(g)
            profiles.update(p)
        if "prefill" in comp:
            print("Building prefill_graphs", flush=True)
            pf_env = compile_ppl(work / "ppl_pf", attention="qwen38_prefill")
            g, p = prefill_graphs(checkpoint, work, manifest, pf_env)
            parts.extend(g)
            profiles.update(p)
        if "cb_fa" in comp:
            print("Building cb_fa_graphs", flush=True)
            fa_env = dec_env if dec_env is not None else _jit_environment(work / "cb_fa_stock")
            g, p = cb_fa_graphs(work, work, manifest, fa_env, batches=batches)
            parts.extend(g)
            profiles.update(p)
        if "lm" in comp:
            print("Building lm_graphs", flush=True)
            g, p = lm_graphs(checkpoint, model, owners, work, work, k_env, batches=batches if "cb" in comp else (2, 4))
            parts.extend(g)
            profiles.update(p)
        if "shift" in comp:
            print("Building shift_graphs", flush=True)
            g, p = shift_graphs(checkpoint, model, owners, work, work, k_env, use_dconv=True, use_decode_fa=("kv" in comp))
            parts.extend(g)
            profiles.update(p)
        if "layers" in comp:
            print("Building layer_graphs", flush=True)
            g, p = layer_graphs(checkpoint, model, owners, work, work, k_env)
            parts.extend(g)
            profiles.update(p)
        if "cb" in comp:
            print("Building cb_graphs", flush=True)
            g, p = cb_graphs(checkpoint, model, owners, work, work, manifest, k_env, batches=batches)
            parts.extend(g)
            profiles.update(p)

        out = dest / model.name
        # Only allow legacy tag-2 on untouched old qwen38_cb_*_b4 if cb_b4 was NOT upgraded.
        merged, hashes, info = assemble(
            model, parts, out, allow_tag2_legacy=("cb" not in comp or 4 not in batches)
        )
        manifest["network_count"] = len(merged)
        shutil.copytree(base / "config", dest / "config")
        for ext in (embed, mtp_norm):
            shutil.copyfile(ext, dest / ext.name)
            if _sha256(ext) != _sha256(dest / ext.name):
                raise ValueError(f"External file copy mismatch: {ext.name}")
        (dest / "model-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        audit = dest / "audit"
        audit.mkdir()
        (audit / "compiler_profile.json").write_text(json.dumps(profiles, indent=2) + "\n")
        (audit / "coefficient_sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")
        (audit / "model_info.txt").write_text(info)
        (audit / "sha256.json").write_text(
            json.dumps({p.name: _sha256(p) for p in (out, embed, mtp_norm)}, indent=2) + "\n"
        )
        q38.checksums(dest)
        dest.rename(output)
    return output / model.name


def main():
    import tpu_mlir  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument(
        "--components",
        default=",".join(ALL_COMPONENTS),
        help="Comma-separated subset of components for ablations",
    )
    parser.add_argument(
        "--batches",
        default=",".join(map(str, BATCHES)),
        help="Decode batch widths to build (default 2..8)",
    )
    args = parser.parse_args()
    comps = tuple(x.strip() for x in args.components.split(",") if x.strip())
    batches = tuple(int(x.strip()) for x in args.batches.split(",") if x.strip())
    print(upgrade(args.checkpoint, args.base, args.output, args.scratch, components=comps, batches=batches))


if __name__ == "__main__":
    main()
