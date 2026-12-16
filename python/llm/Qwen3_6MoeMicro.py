"""Build static A/B graphs for the server's tools/qwen36/micro.cpp.

Run inside the compiler image with --checkpoint and a fresh --output.
Use "micro rank OUTPUT/rank.bmodel", "micro layer OUTPUT", "micro moe
OUTPUT", and "micro pf_rank OUTPUT". No input model is changed.
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from llm import Qwen3_6MoeFused4Core as q
from llm import Qwen3_6MoeUpgrade as upgrade
from llm import cv84x6 as cv
from llm import cv84x6_bmodel as bm
from llm import cv84x6_kernels as kernels


def expert_bank(weights, path):
    """Eight experts from layer 0, in the original four-input prefill layout."""
    projections = ("gate", "up", "down")
    with path.open("xb") as out:
        for expert in range(8):
            for proj in projections:
                weights[f"L00.exp_s0_{proj}.qweight"][expert].tofile(out)
            for proj in projections:
                scales = weights[f"L00.exp_s0_{proj}.scales"][expert]
                if proj == "down":
                    scales = scales.T
                else:
                    scales = scales.reshape(16, 32, 16).transpose(1, 0, 2)
                pairs = np.stack([np.full_like(scales, 8), scales], axis=-1)
                torch.from_numpy(pairs).bfloat16().view(torch.int16).numpy().tofile(out)


def build(checkpoint, dest, scratch):
    _, loc, _, top, importer, platform = q._mlir_env()
    cfg = json.loads((checkpoint / "config.json").read_text())
    reader = q.SafetensorsReader(checkpoint)
    wd, meta, lines = {}, {}, []
    q._add_lin_layer_weights(wd, meta, lines, reader, 0, cfg, 16)
    expert_bank(wd, dest / "expert.bin")
    env = upgrade.compile_ppl(scratch / "rank", router=True)

    def graph(name, ins, outs, types=None):
        return importer(
            ins, outs, name, platform.LLM_QUANTIZED, types or ["F32"] * len(ins), weight_file="w.npz"
        )

    def compile_graph(name, module, weights, table, *, router=False, lg=2):
        path = dest / (name + ".bmodel")
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            folder = Path(tmp)
            (folder / (name + ".mlir")).write_text(module.print_module())
            qt = folder / "q.txt"
            qt.write_text("".join(table))
            np.savez(folder / "w.npz", **weights)
            q._run_tpuc_w4bf16(
                folder,
                name,
                qt,
                "bm1684x2",
                out_bm=path,
                bmodel_only=False,
                lg_opt=lg,
                codegen_env=env if router else None,
            )
            if router:
                kernels.check_calls(folder, "qwen36_router", 1)
            upgrade._inventory(path)
        return path

    rank = []
    for length in (1, 4, 64, 2048):
        x = [1, length, 256]
        z = [1, length, 8]
        for static in (False, True):
            name = ("static" if static else "iter") + str(length)
            with graph(name, [x], [z, z]) as m:
                data = m.create_input_op(loc("input"), 0)
                if static:
                    op = top.TopKOp(
                        m.get_tensor_type(z),
                        m.get_tensor_type(z),
                        data,
                        axis=2,
                        K=8,
                        use_hau=False,
                        loc=loc("rank"),
                        ip=m.insert_point,
                    )
                    m.create_return_op([op.values, op.indices])
                else:
                    m.create_return_op(list(q.emit_iter_topk_L(m, "L00.", data, 256, 8, length)))
                rank.append(
                    compile_graph(name, m, {k: v for k, v in wd.items() if "topk_" in k}, [], router=static)
                )
    bm.combine(rank, dest / "rank.bmodel")

    hidden, conv, state = [1, 1, 2048], [1, 4, 8192], [1, 32, 128, 128]
    with graph("routed", [hidden, [1, 1, 8]], [[1, 8, 2048]], ["F32", "INT32"]) as m:
        row = m.create_input_op(loc("x"), 0)
        ids = m.create_input_op(loc("ids"), 1)
        m.create_return_op([q._routed_experts(m, "L00.", "L00.", row, ids, 2048, 512, 256, 8, 16)])
        compile_graph("routed", m, {k: v for k, v in wd.items() if "exp_s0" in k}, [])
    for static in (False, True):
        if static:
            meta["router_topk"] = upgrade.static_router
        name = "shared_rank" if static else "shared_router"
        with graph(name, [hidden], [hidden, [1, 1, 8], [1, 1, 8]]) as m:
            x = m.create_input_op(loc("x"), 0)
            m.create_return_op(list(q.emit_shared_router_L(m, "L00.", x, 2048, 512, 256, 8, meta, 1)))
            compile_graph(name, m, {k: v for k, v in wd.items() if "exp_s0" not in k}, lines, router=static)
        for name in (["linear_rank"] if static else ["linear", "linear_lg1"]):
            with graph(name, [hidden, conv, state], [hidden, conv]) as m:
                inputs = [m.create_input_op(loc("arg" + str(i)), i) for i in range(3)]
                m.create_return_op(list(q.emit_lin_layer_decode(m, 0, *inputs, meta, cfg, 16)))
                compile_graph(name, m, wd, lines, lg=1 if name.endswith("lg1") else 2, router=static)

    for width in (1, 2, 4):
        sub = dest / f"exp{width}"
        sub.mkdir()
        q.build_pf_expert_mlp(checkpoint, sub, count=width, lens=(1, 2, 3, 4, 6, 8))

    for layer in (0, 3):
        for ranked in (False, True):
            with tempfile.TemporaryDirectory(dir=scratch) as tmp:
                prefill_probe(reader, layer, cfg, Path(tmp), dest, env if ranked else None)


def prefill_probe(reader, layer, cfg, root, output, env):
    """Test the exact top-eight routing of a linear and an attention layer."""
    orig = f"qwen36_pf_L{layer}_mid"
    name = orig + ("_rank" if env else "_ref")
    wd, meta, lines = {}, {}, []
    if env:
        meta["router_topk"] = upgrade.static_router
    add = q._add_attn_post_weights if layer == 3 else q._add_lin_layer_weights
    emit = q._build_and_fold_attn_mid_prefill if layer == 3 else q._build_and_fold_lin_prefill
    add(wd, meta, lines, reader, layer, cfg, 16)
    np.savez(root / "w.npz", **{k: v for k, v in wd.items() if "exp_s" not in k})
    qt = root / "q.txt"
    qt.write_text("".join(lines))
    platform = q._mlir_env()[-1]
    emit(
        layer,
        root,
        qt,
        None,
        None,
        None,
        meta,
        cfg,
        q.DEFAULT_PREFILL_LENS,
        "bm1684x2",
        platform.LLM_QUANTIZED,
        True,
        [],
    )
    stages = []
    for length in q.DEFAULT_PREFILL_LENS:
        sub = root / f"pf_L{layer}_mid_n{length}"
        (sub / (name + ".mlir")).write_text((sub / (orig + ".mlir")).read_text().replace(orig, name))
        path = sub / (name + ".bmodel")
        q._run_tpuc_w4bf16(sub, name, qt, "bm1684x2", out_bm=path, bmodel_only=False, codegen_env=env)
        upgrade._inventory(path)
        if env:
            kernels.check_calls(sub, "qwen36_router", 1)
        stages.append(path)
    bm.combine(stages, output / (name + ".bmodel"))


def roof(dest, scratch):
    """Calibrate bandwidth at the selected core count and BF16 MM2 compute ceilings."""
    env = upgrade._kernel_env(scratch / "plugin", kernels=("roof",))
    bank, tile, result = "4x128x512x1024", "4x512x1024", "4x512x256"
    paths, profiles = [], {}
    for op, shapes, output in (
        ("read", [bank], tile),
        ("write", [tile], bank),
        ("copy", [bank], bank),
        ("strided", ["512x512x4x256"], result),
        ("contiguous", ["512x4x512x256"], result),
        ("mm", ["4x256x2048", "4x512x2048"], "4x256x512"),
    ):
        name = "roof_" + op
        x = [(f"x{i}", f"tensor<{shape}xbf16>") for i, shape in enumerate(shapes)]
        y = [("y", f"tensor<{output}xbf16>")]
        graph = kernels.custom_mlir(name, "roof", x, y)
        sub = scratch / name
        path = kernels.custom_stage(sub, name, graph, "roof", len(x), 1, env)
        upgrade._inventory(path)
        profiles[name] = kernels.compile_profile(sub)
        paths.append(path)
    bm.combine(paths, dest / "roof.bmodel")
    (dest / "roof.json").write_text(json.dumps(profiles, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Not required with --roof-only")
    parser.add_argument("--roof-only", action="store_true", help="Build only the hardware probes")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path)
    cv.add_core_argument(parser)
    args = parser.parse_args()
    with cv.target(args.num_core):
        if not args.roof_only and args.checkpoint is None:
            parser.error("--checkpoint is required unless using --roof-only")
        checkpoint = args.checkpoint.resolve() if args.checkpoint else None
        dest = args.output.resolve()
        scratch = (args.scratch or dest.parent).resolve()
        if checkpoint and (scratch.is_relative_to(checkpoint) or dest.is_relative_to(checkpoint)):
            raise ValueError("Use separate build directories outside the checkpoint")
        scratch.mkdir(parents=True, exist_ok=True)
        dest.mkdir(parents=True)
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            if not args.roof_only:
                build(checkpoint, dest, Path(tmp))
            roof(dest, Path(tmp))


if __name__ == "__main__":
    main()
