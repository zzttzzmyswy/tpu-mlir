"""Compile PP-OCRv6 medium and PP-DocLayoutV4 for static BM1684X2 inference.

python PPOCRv6.py det.onnx rec.onnx PP-DocLayoutV4/inference.onnx OUTPUT
Recognition shares weights across the twelve batch/width stages.
"""
import argparse
from pathlib import Path
import subprocess

import onnx
from onnx import helper as h

if __package__:
    from . import cv84x6 as cv
else:
    import cv84x6 as cv


def add_ctc(model):
    """Return indices directly. Intermediate F16 concatenation rounds rare IDs."""
    g = model.graph
    probs = g.output.pop().name
    g.node.extend([
        h.make_node("ArgMax", [probs], ["ctc"], axis=2, keepdims=0),
        h.make_node("Cast", ["ctc"], ["labels"], to=onnx.TensorProto.FLOAT),
        h.make_node("ReduceMax", [probs], ["conf"], axes=[2], keepdims=0),
    ])
    for key in ("labels", "conf"):
        g.output.append(h.make_tensor_value_info(key, 1, [None, None]))


def slice_graph(model, name, inputs, outputs):
    """Backtrack to explicit boundary tensors, retaining graph and ABI order."""
    required = set(outputs)
    nodes = []
    for node in reversed(model.graph.node):
        if required.intersection(node.output):
            required.difference_update(node.output)
            required.update(key for key in node.input if key)
            required.difference_update(inputs)
            nodes.append(node)
    weights = [w for w in model.graph.initializer if w.name in required]
    missing = required.difference(w.name for w in weights)
    if missing:
        raise ValueError(f"missing {name} tensors: {sorted(missing)}")

    def ports(spec):
        return [h.make_tensor_value_info(key, 1, shape) for key, shape in spec.items()]

    graph = h.make_graph(nodes[::-1], name, ports(inputs), ports(outputs), weights)
    part = h.make_model(graph, opset_imports=model.opset_import, ir_version=model.ir_version)
    onnx.checker.check_model(part)
    return part


def split_layout(model):
    """Cut both TopK operations out of the official V4 ONNX (70eac533).

    The first selects decoder proposals, the last ranks query/class pairs.
    The server gathers both proposal tensors with the same indices. Preserve
    the two independent order matrices and all five deformation parameters.
    """
    memory = "p2o.pd_op.concat.11.0"
    encoder = slice_graph(model, "layout_encoder", {"image": [1, 3, 800, 800]}, {
        "p2o.pd_op.max.0.0": [1, 13125],
        "p2o.pd_op.add.37.0": [1, 13125, 10],
        "p2o.pd_op.layer_norm.2.0": [1, 13125, 256],
        memory: [1, 13125, 256],
        "fetch_name_5": [1, 5],
    })
    decoder = slice_graph(model, "layout_decoder", {
        "p2o.pd_op.gather_nd.0.0": [1, 300, 10],
        "p2o.pd_op.gather_nd.1.0": [1, 300, 256],
        memory: [1, 13125, 256],
    }, {
        "p2o.pd_op.slice.104.0": [1, 300, 10],
        "p2o.pd_op.slice.105.0": [1, 300, 25],
        "fetch_name_3": [1, 300, 300],
        "fetch_name_4": [1, 300, 300],
    })
    return encoder, decoder


def deploy(path, name, output, cores, precision, shape=None, net=None):
    folder = output / name
    folder.mkdir(parents=True)
    cmd = ["model_transform.py", "--model_name", net or name, "--model_def", path.resolve(),
           "--mlir", "m.mlir"]
    if shape:
        cmd += ["--input_shapes", str([shape])]
    target = output / (name + ".bmodel")
    with (folder / "build.log").open("w") as log:
        for args in (cmd, ["model_deploy.py", "--mlir", "m.mlir", "--chip", cv.resolve_chip(),
                           "--num_core", str(cores), "--addr_mode", "io_tag",
                           "--quantize", precision, "--model", target]):
            subprocess.run(args, cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True)
    info = subprocess.check_output(["model_tool", "--info", target], text=True)
    (folder / "info.txt").write_text(info)
    with cv.target(cores):
        cv.verify_core_counts(info)
    if "addr mode: 2" not in info or "host mem size: 0 " not in info or "dynamic" in info:
        raise ValueError(info)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("det", "rec", "layout", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--cores", "--num_core", type=int, choices=cv.CORE_COUNTS, default=4)
    parser.add_argument("--precision", choices=("F16", "BF16"), default="F16")
    parser.add_argument("--layout-precision", choices=("F16", "BF16"), default="BF16")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    layouts = []
    for key, part in zip(("encoder", "decoder"), split_layout(onnx.load(args.layout))):
        name = f"ppdoclayout-v4-{key}"
        onnx.save(part, out / (name + ".onnx"))
        layouts.append(deploy(out / (name + ".onnx"), name, out, args.cores,
                              args.layout_precision, net=key[:3]))
    det = f"ppocrv6-medium-det_{args.precision.lower()}_736_{args.cores}core"
    detector = deploy(args.det, det, out, args.cores, args.precision, [1, 3, 736, 736], "det")
    rec = onnx.load(args.rec)
    add_ctc(rec)
    path = out / "rec.onnx"
    onnx.save(rec, path)
    parts = []
    for width in (320, 640, 1600):
        for batch in (1, 4, 8, 16):
            parts.append(deploy(path, f"w{width}_b{batch}", out / "parts", args.cores,
                                args.precision, [batch, 3, 48, width], "rec"))
    target = out / "ppocrv6-medium-rec.bmodel"
    subprocess.run(["model_tool", "--combine", *parts, "-o", target], check=True)
    info = subprocess.check_output(["model_tool", "--info", target], text=True)
    (out / "rec.info").write_text(info)
    if "host mem size: 0 " not in info or info.count(f"core num: {args.cores}") != 12:
        raise ValueError("Unexpected recognition stage count or CPU subgraph")
    cv.write_aux_manifest(detector, additional=[target, *layouts], count=args.cores)


if __name__ == "__main__":
    main()
