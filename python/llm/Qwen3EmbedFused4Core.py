"""Static BM1684X2 Qwen3-Embedding-0.6B, with shared weights and batched FA.

Run this module in tpu-mlir 1.30.2-38 with a local, unmodified HF checkpoint:
    python Qwen3EmbedFused4Core.py CHECKPOINT OUTPUT --quantize BF16

The gather table is shared across every shape. Only the independent FA rows
use a batch dimension internally. All projections see contiguous B*S tokens.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

if __package__:
    from . import Qwen3_5Fused4Core as dense
    from . import cv84x6 as cv
else:
    import cv84x6 as cv
    import Qwen3_5Fused4Core as dense

BUCKETS = tuple((b, s) for b in (1, 4, 8) for s in (32, 64, 128, 256, 512, 1024, 2048)
                if b == 1 or s <= 128)
GROUP = 7


def require(cfg, expected):
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f"expected {key}={value}, got {cfg.get(key)}")


def validate(cfg):
    require(cfg, dict(hidden_size=1024, model_type="qwen3", head_dim=128, num_attention_heads=16,
                      num_key_value_heads=8, num_hidden_layers=28, intermediate_size=3072,
                      vocab_size=151669, rope_theta=1000000, rms_norm_eps=1e-6,
                      attention_bias=False, hidden_act="silu", use_sliding_window=False))


def projections(values):
    return np.ascontiguousarray(np.concatenate(values, axis=0).T, dtype=np.float32)


def embedding(reader, key, directory, name):
    """A single gather for all stages; the caller consumes only B*S rows."""
    loc, _, top, importer, platform = dense._mlir_env()
    table = reader.f32(key)
    np.savez(directory / "weights.npz", tokens=table)
    with importer([[1, 2048]], [[1, 2048, 1024]], name, platform.LLM,
                  ["INT32"], weight_file="weights.npz") as m:
        ids = m.create_input_op(loc("ids"), 0)
        x = top.GatherOp(m.get_tensor_type([1, 2048, 1024]),
                         m.create_weight_op("tokens", list(table.shape)), ids,
                         axis=0, loc=loc("lookup"), ip=m.insert_point).output
        m.create_return_op([x])
        (directory / "model.mlir").write_text(m.print_module())


def layer_weights(r, idx, weights, meta):
    src = f"layers.{idx}."
    p = f"L{idx:02d}."
    for dest, key in (("input_ln", "input_layernorm"), ("post_ln", "post_attention_layernorm"),
                      ("qn", "self_attn.q_norm"), ("kn", "self_attn.k_norm")):
        weights[p + dest + ".weight"] = r.f32(src + key + ".weight")
    for dest, kind, parts in (("qkv", "self_attn", ("q", "k", "v")),
                              ("o", "self_attn", ("o",)),
                              ("mlp_gu", "mlp", ("gate", "up")),
                              ("mlp_down", "mlp", ("down",))):
        mat = projections([r.f32(f"{src}{kind}.{key}_proj.weight") for key in parts])
        dense.store_linear_spec(weights, p + dest, ("f32", mat), meta)


def layer(m, x, idx, meta, cfg, batch, length, cos, sin, mask):
    loc, _, top, _, _ = dense._mlir_env()
    t, ip, n = m.get_tensor_type, m.insert_point, batch * length
    p = f"L{idx:02d}."

    def norm(val, shape, name):
        return top.RMSNormOp(t(shape), val, m.create_weight_op(p + name + ".weight", [shape[-1]]),
                             eps=1e-6, loc=loc(p + name), ip=ip).output

    def reshape(val, shape, name):
        return top.ReshapeOp(t(shape), val, shape=shape, loc=loc(p + name), ip=ip).output

    z = norm(x, [1, n, 1024], "input_ln")
    qkv = dense.emit_linear(m, p + "qkv", z, [1, n, 4096], meta)

    def part(name, offset, heads):
        w = heads * 128
        z = dense._sl(m, top, loc, [1, n, w], qkv, [0, 0, offset], [1, n, offset + w], p + name)
        if name != "v":
            sh = [1, n, heads, 128]
            z = norm(reshape(z, sh, name + "r"), sh, name + "n")
            z = dense.emit_rope_explicit_L(m, p + name + "_rope", z, cos, sin, n, heads, 128)
        return reshape(z, [batch, length, heads, 128], name + "b")

    q, k, v = part("q", 0, 16), part("k", 2048, 8), part("v", 3072, 8)
    fa = top.FAttentionOp(t([batch, length, 2048]), q, k, v, mask, m.none_op,
                          scale=128**-0.5, batch=batch, q_head=16, kv_head=8, dim=128,
                          mq=length, mk=length, keep_dims=False, mask_size=0,
                          loc=loc(p + "fa"), ip=ip).output
    fa = reshape(fa, [1, n, 2048], "merged")
    out = dense.emit_linear(m, p + "o", fa, [1, n, 1024], meta)
    res = top.AddOp(t([1, n, 1024]), [x, out], loc=loc(p + "res"), ip=ip).output
    return dense.emit_dense_mlp_L(m, p, res, meta, cfg, n)


def group(reader, cfg, directory, start, count, b, s):
    name = f"embed_b{b}_{start // GROUP}"
    weights, meta = {}, {}
    for i in range(start, start + count):
        layer_weights(reader, i, weights, meta)
    last = start + count == cfg["num_hidden_layers"]
    if last:
        weights["final_norm.weight"] = reader.f32("norm.weight")
    np.savez(directory / "weights.npz", **weights)
    loc, _, top, importer, platform = dense._mlir_env()
    hidden = [b, s, 1024]
    rope = [1, b*s, 1, 128]
    shapes = [hidden, rope, rope, [b, 1, s, s]]
    with importer(shapes, [hidden], name, platform.LLM, ["F32"]*4, weight_file="weights.npz") as m:
        x, cos, sin, mask = (m.create_input_op(loc(key), j)
                             for j, key in enumerate(("x", "cos", "sin", "mask")))
        flat = [1, b*s, 1024]
        x = top.ReshapeOp(m.get_tensor_type(flat), x, shape=flat,
                          loc=loc("flatten"), ip=m.insert_point).output
        for i in range(start, start + count):
            x = layer(m, x, i, meta, cfg, b, s, cos, sin, mask)
        if last:
            x = top.RMSNormOp(m.get_tensor_type(flat), x, m.create_weight_op("final_norm.weight", [1024]),
                              eps=1e-6, loc=loc("final_norm"), ip=m.insert_point).output
        x = top.ReshapeOp(m.get_tensor_type(hidden), x, shape=hidden,
                          loc=loc("unflatten"), ip=m.insert_point).output
        m.create_return_op([x])
        (directory / "model.mlir").write_text(m.print_module())


def deploy(folder, quant, *, quant_input=True, bf16_output=False):
    args = ["model_deploy.py", "--mlir", "model.mlir", "--chip", cv.resolve_chip(),
            "--num_core", str(cv.num_core()), "--addr_mode", "io_tag", "--quantize", quant,
            "--quant_output_bf16" if bf16_output else "--quant_output", "--model", "part.bmodel"]
    if quant_input:
        args.append("--quant_input")
    with (folder / "deploy.log").open("w") as log:
        subprocess.run(args, cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True)
    for npz in folder.rglob("*.npz"):
        npz.unlink()


def build_part(root, folder, job, quant):
    cfg = json.loads((root / "config.json").read_text())
    validate(cfg)
    r = dense.SafetensorsReader(root)
    if job is None:
        embedding(r, "embed_tokens.weight", folder, "embed_tokens")
        deploy(folder, "BF16", quant_input=False)
    else:
        group(r, cfg, folder, *job)
        deploy(folder, quant)


def run(jobs, worker, args, stem):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)

    def build(item):
        tag, job = item
        folder = out / tag
        folder.mkdir()
        print("compiling", tag, flush=True)
        worker(args.checkpoint.resolve(), folder, job, args.quantize)
        return folder / "part.bmodel"

    with cv.workers(args.workers) as pool:
        parts = list(pool.map(build, jobs))
    model = out / (stem + ".bmodel")
    subprocess.run(["model_tool", "--combine", *parts, "-o", model], check=True)
    info = subprocess.check_output(["model_tool", "--info", model], text=True)
    cv.verify_core_counts(info)
    if "host mem size: 0 " not in info or "dynamic" in info:
        raise ValueError("Expected static accelerator-only auxiliary graphs")
    cv.write_aux_manifest(model)


def options(quantizations=("W8BF16", "BF16")):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--quantize", choices=quantizations, default="BF16")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    cv.add_core_argument(parser)
    return parser.parse_args()


if __name__ == "__main__":
    jobs = [("lookup", None)]
    jobs.extend((f"g{i}_b{b}_s{s}", (i, GROUP, b, s))
                for i in range(0, 28, GROUP) for b, s in BUCKETS)
    args = options()
    with cv.target(args.num_core):
        run(jobs, build_part, args, "qwen3-embedding-0.6b-fused4")
