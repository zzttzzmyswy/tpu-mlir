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
import json
import re
import shutil
import tempfile
from pathlib import Path

from llm import Qwen3_6MoeFused4Core as q
from llm import cv84x6 as cv
from llm import cv84x6_bmodel as bm
from llm import cv84x6_kernels as build_kernels
from llm import cv84x6_ops as ops
from llm import cv84x6_upgrade as up

_io = bm.tensor_layout
_private_copy = bm.private_copy
_custom_parallel = build_kernels.custom_parallel
compile_profile = build_kernels.compile_profile
HEAD = "qwen36_shift_head"
MIDDLE = "qwen36_shift_stage_0"
TAIL = "qwen36_shift_tail"
LM = "qwen36_lm_head"
ROUTED = {f"tpu.Mlp.{i}".encode() for i in (1, 2, 5, 6, 9, 10)}
TEMPLATES = {"gdn": (HEAD, 0, 37), "pre": (HEAD, 111, 5), "post": (MIDDLE, 0, 25)}
BATCHES = tuple(range(2, 9))
PACKED = BATCHES
EXPERT_WIDTHS = ops.EXPERT_WIDTHS
KERNELS = build_kernels.KernelFamily("qwen36", "fattention_v2_bf16_lse")
GDN_TILES = ops.GDN_LENGTHS
GDN = ops.ChunkGdn("qwen36_pf_gdn", "gdn_recur", 32)


def detach(path, dest, owner, name):
    keys = ROUTED if name.startswith("qwen36_shift_") else ()
    return bm.detach(path, dest, owner, name, expert_keys=keys)


def _middle_copies(owners):
    return bm.matching_stages(owners, MIDDLE, 9)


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
    if len(q._cb_header(bm.combine(paths, out))[2]) != expected:
        raise ValueError(f"Missing CB networks in {out}")
    for path in paths:
        path.unlink()
    return profiles


def static_router(m, p, probs, ne, k, length):
    _, loc, _, top, _, _ = q._mlir_env()
    return ops.static_router(m, p, probs, ne, k, length, loc=loc, top=top)


def compile_ppl(work, *, router=False, decode=False, attention=None):
    return KERNELS.attention(work, router=router, decode=decode, attention=attention)


_check_expert_layout = ops.check_expert_layout


def _check_zero_points(model):
    ops.check_zero_points(model, q._cb_owner, HEAD, MIDDLE, TAIL)


def _routed_parallel(text):
    """Specialise single-token routed MLPs *after* the stock weight reorder."""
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
    build_kernels.check_calls(folder, "route_decode", cv.num_core() * mlps)
    build_kernels.check_calls(folder, "conv_decode", template[0].count('name = "conv_decode"'))
    for op in ("conv_pf", "dense_pf", "shared_pf"):
        build_kernels.check_calls(folder, op, template[0].count(f'name = "{op}"'))
    build_kernels.check_calls(folder, "qwen36_router", calls)
    if "qwen36_decode/" in env["LD_PRELOAD"]:
        build_kernels.check_calls(folder, "qwen36_decode", template[0].count('"tpu.FAttentionLse"'))
    return path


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
            count = len(bm.layout(owners[name]))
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
            paths.append(bm.combine(stages, out/(key+".bmodel")))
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
    bm.check_static(net)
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
                conv_rows = [q._sl(m, top, loc, [1, 4, 8192], args[2*i], [j, 0, 0], [j+1, 4, 8192],
                            f"c{i}_{j}") for i in range(batch)]
                states = [
                    q._sl(m, top, loc, rec, args[2*i+1], [j, 0, 0, 0],
                          [j+1, 32, 128, 128], f"r{i}_{j}") for i in range(batch)]
                tensors = q._batch_gdn(m, hidden, conv_rows, states, meta, cfg, layer=layer)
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
        paths.append(bm.combine(files, out / (name + ".bmodel")))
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
    calls = [line for line in text.splitlines() if 'name = "conv_decode"' in line]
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
        op = re.match(r'\s*(?:(%\d+)(?::[24])? = )?"tpu\.(\w+)"\((.*?)\)', line)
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
            for i in range(cv.num_core()):
                values[f"{dest}#{i}"] = data[0]
        elif name == "CoreJoin" and "axis = 1 :" in line and data == [data[0]] * cv.num_core():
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
            rf'\{{dq_type = "NONE", {cv.multicore_attr()}q_group_size = 128 : i64, '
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
                    paths.append(bm.combine(files, out / (alias + ".bmodel")))
        shutil.rmtree(root)
    if len(paths) != 40:
        raise ValueError("Incomplete prefill layers")
    return paths, profiles


def conv_graphs(checkpoint, model, owners, work, out, env):
    return layer_graphs(checkpoint, model, owners, work, out, env, kind="pre")


def _inventory(model, *, replacing_pf_fa=False):
    names = bm.inventory(model)
    for name, net in names.items():
        # The old volume contains eight asymmetric PF mask stages. The
        # engine skips them. Drop them here, then audit every output stage.
        if replacing_pf_fa and name == "qwen36_pf_fa":
            continue
        bm.check_static(net)
    return names


def assemble(model, parts, out):
    """Combine sparse graphs with the immutable original volume and audit all owners."""
    additions = up.replacements(parts, _inventory)
    old = _inventory(model, replacing_pf_fa="qwen36_pf_fa" in additions)
    merged = up.rebuild(model, parts, out, old, additions, _inventory)
    hashes, info = up.audit(model, out)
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


_expert_lengths = ops.expert_lengths


def _expert_mlir(name, count, rows):
    return ops.expert_mlir(name, count, rows)


_gdn_mlir = GDN.mlir


def _kernel_env(work, env=None, *, kernels=("experts", "conv", "route", "dconv", "lm", "kv", "dense")):
    """Use the CV84X6 kernel API in the same wheel as tpuc-opt."""
    return build_kernels.kernel_env(work, build_kernels.native_sources("qwen36", kernels), env)


def _gdn_env(work):
    return build_kernels.gdn_env(work)


def gdn_graphs(checkpoint, work, manifest):
    env = _gdn_env(work)
    return GDN.assemble(work, manifest, env, _inventory, small=q.build_pf_gdn, checkpoint=checkpoint)


EXPERTS = ops.DirectExperts("qwen36")


def expert_graphs(work, manifest, env):
    return EXPERTS.compile(work, manifest, env, _inventory)


def row_graphs(checkpoint, work, manifest):
    return EXPERTS.gather(checkpoint, work, manifest, _inventory, q.build_pf_row_gather)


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
            text = build_kernels.custom_mlir(name, kernel, [(f"x{i}", ty) for i in range(4)],
                                [(f"y{i}", ty) for i in range(4)])
            sub = work / name / str(pages)
            path = build_kernels.custom_stage(sub, name, text, kernel, 4, 4, env)
            net = _inventory(path)[name]
            if _io(net.Parameter(0)) != [(8, [pages, 4096, 512])] * 8:
                raise ValueError(f"Invalid KV IO for {name}/{pages}")
            profiles[f"{name}/{pages}"] = compile_profile(sub)
            parts.append(path)
        paths.append(bm.combine(parts, work / (name + ".bmodel")))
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


_causal_traffic = ops.causal_traffic


def causal_graphs(checkpoint, work, env):
    return ops.GqaPrefill("qwen36", causal=True).build(
        checkpoint, work, q.DEFAULT_FA_CAUSAL_CONFIGS, env, q.build_pf_fa_causal, _inventory)


def prefill_graphs(checkpoint, work, manifest, env):
    return ops.GqaPrefill("qwen36", causal=False).build(
        checkpoint, work, mask_configs(), env, q.build_pf_fa, _inventory, manifest)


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
            build_kernels.check_calls(sub, "qwen36_decode", batch)
            profiles[f"{name}/{win}"] = compile_profile(sub)
        paths.append(bm.combine(stages, out / (name + ".bmodel")))
        shutil.rmtree(work / name)
    return paths, profiles


def _parallel_lm(text):
    return build_kernels.parallel_lm(text, "lm_chunk", 2048)


def _lm_graph(final, path, model, name, sub, env):
    """The stock lowering removes its npz. Use only the verified base bank."""
    import numpy as np
    text = final.read_text()
    base, size, filename, _, _, weights = q.parse_final_mlir_weights(text)
    columns = cv.HeadLayout(248320, cv.num_core()).columns
    raw, layout = q._cb_owner(model, LM)
    if (size != len(raw) or len(layout) != cv.num_core() + 1 or len(weights) != cv.num_core() + 1
            or not np.array_equal(q._cb_owner(path)[0], raw)):
        raise ValueError(f"BF16 coefficient mismatch in {name}")
    slots = {}
    for i, (key, (_, shape, address, _)) in enumerate(weights.items()):
        _, offset, length = layout[i]
        expected = ("2048xbf16", 4096) if not i else (f"{columns}x2048xbf16", columns * 4096)
        if (shape, length) != expected or address != base + offset:
            raise ValueError(f"Unexpected weight {key} in {name}")
        slots[key] = (i, address, shape, length)
    template = (_parallel_lm(text), base, size, filename, slots, {}, layout)
    result = q._cb_codegen(template, model, 0, name, sub, network=LM, codegen_env=env)
    build_kernels.check_calls(sub, "lm_chunk", cv.num_core())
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


def upgrade(checkpoint, base, output, scratch, *, segments=BATCHES):
    with up.workspace(checkpoint, base, output, scratch, _check_base) as volume:
        checkpoint, base, work, dest = volume.checkpoint, volume.base, volume.work, volume.dest
        cfg, manifest = volume.config, volume.manifest
        embed = up.embedding(base / manifest["embed_file"], 248320, 2048)
        model = base / manifest["model"]
        q._verify_cb_model(model)
        owners = _inventory(model, replacing_pf_fa=True)
        _check_zero_points(model)
        for name, layers in [(HEAD, 3), *((MIDDLE[:-1] + str(i), 4) for i in range(9)), (TAIL, 1)]:
            block = owners[name].Parameter(0).CoeffMem()
            _check_expert_layout(bm.locations(block), block.BinaryCoeff().Size(), name, layers)
        if not set(q.expected_network_names(cfg)).issubset(owners):
            raise ValueError("Incomplete base network inventory")

        plan = up.GraphPlan()
        env = _kernel_env(work / "plugin", compile_ppl(work, router=True, decode=True))
        pf_env = compile_ppl(work, attention="qwen36_prefill")
        causal_env = compile_ppl(work, attention="qwen36_causal")
        plan.build(gdn_graphs, checkpoint, work, manifest)
        plan.build(expert_graphs, work, manifest, env)
        plan.build(kv_graphs, work, manifest, env)
        plan.build(row_graphs, checkpoint, work, manifest)
        plan.build(prefill_graphs, checkpoint, work, manifest, pf_env)
        plan.build(causal_graphs, checkpoint, work, causal_env)
        plan.build(attention_graphs, checkpoint, work, work, env)
        plan.build(lm_graphs, checkpoint, model, owners, work, work, env)
        plan.build(shift_graphs, checkpoint, model, owners, work, work, env)
        plan.build(conv_graphs, checkpoint, model, owners, work, work, env)
        plan.build(layer_graphs, checkpoint, model, owners, work, work, env)
        plan.build(batch_graphs, checkpoint, model, owners, work, work, env, segments)
        out = dest / model.name
        merged, hashes, info = assemble(model, plan.parts, out)
        q._verify_cb_model(out, batches=BATCHES, packed=PACKED, segmented=segments,
                           wide_experts=tuple(w for w in EXPERT_WIDTHS if w > 4), kv_pages=True)
        manifest.update(network_count=len(merged), decode_batches=list(BATCHES),
                        cb_fa_batches=list(PACKED), cb_segment_batches=list(segments))
        return volume.publish([embed], plan.profiles, hashes, info)


def main():
    import tpu_mlir  # noqa: F401  initialise the wheel's tool paths
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Original AutoRound checkpoint")
    parser.add_argument("--base", type=Path, required=True, help="204-network BF16 volume")
    parser.add_argument("--output", type=Path, required=True, help="New volume directory")
    parser.add_argument("--scratch", type=Path, required=True, help="Temporary compiler storage")
    parser.add_argument("--no-segments", action="store_true", help="Use per-layer GDN at all widths")
    cv.add_core_argument(parser)
    args = parser.parse_args()
    with cv.target(args.num_core):
        print(upgrade(args.checkpoint, args.base, args.output, args.scratch,
                      segments=() if args.no_segments else BATCHES))


if __name__ == "__main__":
    main()
