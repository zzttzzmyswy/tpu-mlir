"""Private CV84X6 code generation. Kernels never modify the installed wheel."""
from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

if __package__:
    from . import cv84x6 as cv
else:
    import cv84x6 as cv


def compile_profile(folder):
    """TCYC includes barrier waits. Track the actual final command on every core."""
    result = []
    for core in range(cv.num_core()):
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


def jit_source(src: Path, folder: Path) -> Path:
    """PPL 1.30.2 embeds just the top-level virtual file for the second JIT.

    Inline our self-contained templates in the private build directory. Leave
    SDK includes to the compiler so both compilation passes use its own ABI.
    """
    text = src.read_text()
    include = r'^#include "(cv84x6_[a-z0-9_]+\.h)"$'

    def expand(match):
        header = src.with_name(match[1]).read_text()
        if re.search(include, header, re.MULTILINE):
            raise ValueError(f"Nested PPL template in {match[1]}")
        return header.removeprefix("#pragma once\n")

    body, count = re.subn(include, expand, text, flags=re.MULTILINE)
    if not count:
        return src
    private = folder / src.name
    private.write_text(body)
    return private


def build_kernel(work, src, symbol, *, adapter=None, wrapper=None, marker=None):
    """Compile a kernel for the wheel's own PPL ABI, in a private directory."""
    root = Path(os.environ["TPUC_ROOT"])
    project = Path(os.environ.get("PPL_PROJECT_ROOT", root/"cross_toolchains/ppl_compile"))
    runtime = project / "deps"
    repo = Path(__file__).resolve().parents[2]
    backend = repo / "lib/PplBackend"
    folder = work / src.stem
    folder.mkdir(parents=True)
    env = dict(os.environ, PPL_RUNTIME_PATH=str(runtime), PPL_PROJECT_ROOT=str(project))
    src = jit_source(src, folder)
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
  }""" % (marker or src.stem) + text[end:])
    includes = [folder / "include", runtime / "common/dev/kernel", runtime / "common/host/include",
                root / "include", backend / "include"]
    if wrapper is not None:
        sources.append(wrapper)
    lib = folder / "kernel.so"
    subprocess.run(["g++", core_flag(), "-DSOPHON", "-std=c++17", "-O2", "-fPIC", "-shared",
                    *["-I"+str(p) for p in includes], *sources, "-o", lib], check=True, env=env)
    if adapter:
        plugin = work / "libbackend_custom.so"
        subprocess.run(["g++", core_flag(), "-DSOPHON", "-std=c++17", "-O2", "-fPIC", "-shared",
                        "-I"+str(repo / "include"), *["-I"+str(p) for p in includes],
                        adapter, "-o", plugin], check=True, env=env)
        (work / "libplugin_custom.so").symlink_to(plugin.name)
    return lib


def jit_environment(directory):
    """Keep PPL's on-disk JIT cache local to this export and kernel family."""
    # With a saturated shared ~/.ppl/cache, the 1.30.2 wheel can report
    # success yet generate a barrier-only graph. Still check all requested
    # compiler profiles independently after codegen.
    home = directory.resolve() / "home"
    home.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HOME=str(home))
    # libppl_host in 1.30.2 reads this in its ELF initializer, before even
    # the tpuc-opt Python entry point can configure the wheel environment.
    if "TPUC_ROOT" in env:
        project = Path(env["TPUC_ROOT"]) / "cross_toolchains/ppl_compile"
        project = Path(env.setdefault("PPL_PROJECT_ROOT", str(project)))
        env.setdefault("PPL_RUNTIME_PATH", str(project / "deps"))
    return env


def check_calls(folder, kernel, calls):
    marker = folder / (kernel + ".used")
    if calls and (not marker.is_file() or marker.stat().st_size < calls):
        raise ValueError(f"Expected at least {calls} {kernel} calls in {folder}")


def custom_mlir(name, kernel, inputs, results, *, w4=False):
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
        f'module.asymmetric = false, module.chip = "bm1684x2", module.cores = {cv.num_core()} : i64, '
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
        (f'    %ret{arity} = "tpu.Custom"({ops}, %none) {{name = "{kernel}", params = []}} '
         f": ({tensors}, none) -> {shape} {loc}"),
        f"    return {values} : {outputs}",
        "  }",
        "}",
    ])
    return "\n".join(lines) + "\n"


def parallel_line(line: str, kernel: str, inputs: int, outputs: int, prefix: str) -> str:
    arity = f":{outputs}" if outputs > 1 else ""
    match = re.fullmatch(
        r'\s*(%\d+)' + arity + r' = "tpu.Custom"\((.*?), (%\d+)\) (\{.*?\}) : '
        r"\((.*?), none\) -> (.*?) (loc\(.*\))",
        line,
    )
    if not match:
        raise ValueError(f"Unsupported tpu.Custom form for {kernel}: {line}")
    result, operands, none, attrs, types, out, loc = match.groups()
    if (len(operands.split(",")) != inputs or types.count("tensor<") != inputs
            or out.count("tensor<") != outputs or out.startswith("(") != (outputs > 1)):
        raise ValueError(f"Unexpected {kernel} signature: {line}")
    if cv.num_core() == 1:
        return line
    parallel = [f'      {result}{arity} = "tpu.CoreParallel"({operands}) ({{']
    for i in range(cv.num_core()):
        parallel.append(
            f'        %{prefix}{i}{arity} = "tpu.Custom"({operands}, {none}) {attrs} '
            f": ({types}, none) -> {out} {loc}"
        )
    values = ", ".join(f"%{prefix}0#{i}" for i in range(outputs)) if outputs > 1 else f"%{prefix}0"
    signature = out if outputs > 1 else f"({out})"
    parallel.append(f'        "tpu.Yield"({values}) : {signature} -> () {loc}')
    parallel.append(f"      }}) {{offset = 0 : i64, size = {cv.num_core()} : i64}} : ({types}) -> {out} {loc}")
    return "\n".join(parallel)


def custom_parallel(text: str, kernel: str, inputs: int, outputs: int, prefix: str = "run") -> str:
    calls = [line for line in text.splitlines() if f'name = "{kernel}"' in line and '"tpu.Custom"' in line]
    if len(calls) != 1:
        raise ValueError(f"Expected one {kernel} call, got {len(calls)}")
    return text.replace(calls[0], parallel_line(calls[0], kernel, inputs, outputs, prefix))


def parallelize_all(text: str, kernel: str, inputs: int, outputs: int,
                         expected: int | None = None, prefix: str | None = None) -> str:
    calls = [line for line in text.splitlines() if f'name = "{kernel}"' in line and '"tpu.Custom"' in line]
    if expected is not None and len(calls) != expected:
        raise ValueError(f"Expected {expected} {kernel} calls, got {len(calls)}")
    prefix = prefix or kernel + "_"
    for idx, line in enumerate(calls):
        text = text.replace(line, parallel_line(line, kernel, inputs, outputs, f"{prefix}{idx}_"), 1)
    return text


def custom_stage(sub: Path, name: str, text: str, kernel: str, inputs: int, outputs: int, env,
                  *, marker: str | None = None) -> Path:
    sub.mkdir(parents=True)
    (sub / "custom.mlir").write_text(text)
    subprocess.run([
        "tpuc-opt", "custom.mlir", "--mlir-disable-threading", "--dev-parallel",
        "--subnet-divide=dynamic=False", "--op-reorder", "--topo-sort", "--affine-opt",
        "--core-parallel", "--address-assign", "-o", "final.mlir",
    ], cwd=sub, env=env, check=True, timeout=180)
    (sub / "parallel.mlir").write_text(custom_parallel((sub / "final.mlir").read_text(), kernel, inputs, outputs))
    out = sub / (name + ".bmodel")
    flags = (f"--codegen=model_file={out.name} embed_debug_info=False model_version=latest "
             "bmodel_only=False gdma_check=False rvti=False")
    subprocess.run(["tpuc-opt", "parallel.mlir", flags, "-o", "/dev/null"],
                   cwd=sub, env=env, check=True, timeout=180)
    check_calls(sub, marker or kernel, cv.num_core())
    return out


def core_flag():
    return f"-DCV84X6_NUM_CORES={cv.num_core()}"


def native_sources(family, keys):
    """Resolve exported ABI names to shared or model-specific code generators."""
    common = {"dconv": "decode_conv", "kv": "kv_page", "experts": "moe_experts", "route": "moe_route"}
    if family in ("qwen35", "qwen36", "minicpmv47"):
        common["conv"] = "prefill_conv"
    return [common.get(key, f"{family}_{key}") for key in keys]


def kernel_env(work, sources, env=None, *, plugins=()):
    """Link native kernel adapters and optional generated PPL libraries together."""
    root = Path(os.environ["TPUC_ROOT"])
    project = Path(os.environ.get("PPL_PROJECT_ROOT", root / "cross_toolchains/ppl_compile"))
    headers = project / "deps/chip/tpub_9_3/TPU1686/kernel/include"
    repo = Path(__file__).resolve().parents[2]
    ppl = Path(__file__).with_name("ppl")
    work.mkdir(parents=True, exist_ok=True)
    lib = work / "libbackend_custom.so"
    subprocess.run([
        "g++", "-O2", "-std=c++17", "-D__bm1684x2__", core_flag(), "-DSOPHON", "-shared",
        "-fPIC", "-I", repo / "include", "-I", headers, "-I", ppl,
        *(ppl / (source + ".cpp") for source in sources),
        *(["-Wl,--no-as-needed", *plugins] if plugins else []),
        "-L", root / "lib", "-lbackend_bm1684x2", "-o", lib,
    ], check=True)
    link = work / "libplugin_custom.so"
    if not link.exists():
        link.symlink_to(lib.name)
    out = (env if env is not None else os.environ).copy()
    out["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(work), out.get("LD_LIBRARY_PATH"))))
    return out


def parallel_lm(text: str, kernel: str, hidden: int, *, padded=False, vocab=248320) -> str:
    """Preserve the BF16 bank and first-index ArgMax contract for a split head.

    Only replace the verified projection and reduction, leaving RMSNorm alone.
    A single slab has no Concat. Depending on tile size, the compiler may
    group the cast with the Concat, split the cast or emit a plain cast.
    """
    layout = cv.HeadLayout(vocab, cv.num_core())
    n, width = layout.shards, layout.columns
    ops = re.findall(r'"tpu\.(\w+)"\(', text)
    projections = ["RMSNorm", "Reshape"] + ["MatMul"] * n + ["Reshape"] * n
    tails = [["Cast", "Arg"]] if n == 1 else [
        ["Group"] + ["Load"] * n + ["Concat", "Cast", "Store", "Yield", "Arg"],
        ["Concat", "CoreParallel", "CoreSplit"] + ["Cast"] * n + ["CoreJoin", "Yield", "Arg"],
        ["Concat", "Cast", "Arg"],
    ]
    labels = [f"lm_p{i}" for i in range(n)]
    if padded:
        labels[-1] += "_mask"
    previous = json.dumps(labels + ["lm_am", "lm_am"])
    current = json.dumps(labels + ["lm_am_value", "lm_am_index"])
    if not any(ops == projections + tail for tail in tails) or previous not in text:
        raise ValueError(f"Expected BF16 lm_head pattern, got {ops}")
    layers = [line for line in text.splitlines() if '"tpu.MatMul"(' in line]
    arg, = [line for line in text.splitlines() if '"tpu.Arg"(' in line]
    if not all(k in arg for k in ('mode = "ArgMax"', 'axis = 2 : i64', 'select_last_index = false')):
        raise ValueError("Unexpected lm_head ArgMax")
    weight = 2 + int(padded)
    normalized = weight + n + 1
    result = normalized + 1
    inputs, outputs = [], []
    operands = [f"%{normalized}"]
    for i, line in enumerate(layers):
        bias = padded and i == n - 1
        projection = f'%{result+i} = "tpu.MatMul"(%{normalized}, %{weight+i}, %{2 if bias else 0}, %0, %0)'
        if not all(k in line for k in (projection, "right_transpose = true", "left_transpose = false",
                                       "output_transpose = false", "do_relu = false")):
            raise ValueError(f"Unexpected lm_head projection {i}")
        types = re.findall(r"tensor<[^>]+>", line)
        if bias:
            hid, w, mask, logits = types
            if not mask.startswith(f"tensor<1x{width}xbf16,"):
                raise ValueError(f"Unexpected final shard pad mask: {mask}")
        else:
            hid, w, logits = types
        if not i:
            inputs.append(hid)
        if hid != inputs[0] or not w.startswith(f"tensor<{width}x{hidden}xbf16,"):
            raise ValueError("Inconsistent lm_head weights")
        inputs.append(w)
        operands.append(f"%{weight+i}")
        outputs.append(logits)
        if bias:
            inputs.append(mask)
            operands.append("%2")
    batch = re.match(rf"tensor<([1-8])x{hidden}xbf16,", inputs[0])
    if not batch:
        raise ValueError("Expected one to eight rows of BF16 hidden states")
    rows = int(batch[1])
    source, indices, values = re.findall(r"tensor<[^>]+>", arg)
    if (not all(t.startswith(f"tensor<{rows}x{width}xbf16,") for t in outputs)
            or not source.startswith(f"tensor<{rows}x{n}x{width}xf32,")
            or not indices.startswith(f"tensor<{rows}x{n}xi32,")
            or not values.startswith(f"tensor<{rows}x{n}xf32,")):
        raise ValueError("Unexpected BF16 logits or FP32/INT32 ArgMax layout")
    outputs.extend([values, indices])
    before = ", ".join([f"%{result+i}" for i in range(n)] + ["%values", "%indices"])
    after = ", ".join(f"%{result}#{i}" for i in range(n+2))
    ret = f"      return {before} : {', '.join(outputs)}"
    if ret not in text:
        raise ValueError("Unexpected lm_head return order")
    call = (
        f'      %{result}:{n+2} = "tpu.Custom"({", ".join(operands)}, %0) '
        f'{{name = "{kernel}", params = []}} : ({", ".join(inputs)}, none) '
        f'-> ({", ".join(outputs)}) loc(fused{current})'
    )
    return (text[:text.index(layers[0])].replace(previous, current)
            + custom_parallel(call, kernel, len(inputs), len(outputs), "lm_") + "\n"
            + text[text.index(ret):].replace(before, after, 1))


@dataclass(frozen=True)
class KernelSpec:
    """One PPL entry and its C++ ABI. The source may be shared by several models."""
    source: str
    symbol: str
    adapter: bool = False
    wrapper: bool = False

    def build(self, work, *, marker=None):
        if self.adapter and self.wrapper:
            raise ValueError("A PPL entry cannot have both a custom adapter and a backend wrapper")
        folder = Path(__file__).with_name("ppl")
        cpp = folder / f"{self.source}.cpp"
        return build_kernel(work, folder / f"{self.source}.pl", self.symbol,
                            adapter=cpp if self.adapter else None,
                            wrapper=cpp if self.wrapper else None, marker=marker)


def preload(work, specs, *, environment=jit_environment):
    """Make a private compiler environment. Only one custom adapter per plugin."""
    if not specs:
        raise ValueError("No PPL kernels requested")
    if len(specs) > 1 and any(spec.adapter or spec.wrapper for spec in specs.values()):
        raise ValueError("Build one prefill attention library or custom plugin per invocation")
    libs = [spec.build(work, marker=marker) for marker, spec in specs.items()]
    env = environment(libs[0].parent)
    env["LD_PRELOAD"] = os.pathsep.join(str(p) for p in [*libs, Path(os.environ["TPUC_ROOT"]) / "lib/libppl_host.so"])
    if any(spec.adapter for spec in specs.values()):
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(work), env.get("LD_LIBRARY_PATH"))))
    return env


@dataclass(frozen=True)
class KernelFamily:
    """Model-specific ABI names with optional reuse of another family's FA."""
    name: str
    decode_symbol: str = ""
    attention_source: str = ""

    def attention(self, work, *, router=False, decode=False, attention=None, environment=jit_environment):
        specs = {}
        if router:
            specs[f"{self.name}_router"] = KernelSpec("qwen36_router", "allsort_topk_fp32")
        if decode:
            if not self.decode_symbol:
                raise ValueError(f"Missing decode ABI for {self.name}")
            specs[f"{self.name}_decode"] = KernelSpec(f"{self.name}_decode", self.decode_symbol)
        if attention:
            if attention not in (f"{self.name}_prefill", f"{self.name}_causal") or specs:
                raise ValueError("Build one prefill attention library per invocation")
            source = attention.replace(self.name, self.attention_source or self.name, 1)
            specs[attention] = KernelSpec(source, source, wrapper=True)
        return preload(work, specs, environment=environment)


def gdn_env(work, *, environment=jit_environment):
    return preload(work, {"gdn_recur": KernelSpec("gdn_recur", "gdn_recur", adapter=True)},
                   environment=environment)
