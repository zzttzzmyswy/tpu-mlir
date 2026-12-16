"""Static PaddleOCR-VL-1.8 for BM1684X2 (tpu-mlir 1.30.2-38).

Run python -m llm.PaddleOCRVL18 CHECKPOINT NEW_BUILD_DIR
in a scratch directory. Defaults to native BF16 across vision, prefill, decode,
and LM head. The GQA kernel partitions KV heads, so
store each pair twice, adjacent per head. Two layers share a launch and
four history inputs. Each decode window includes its current token.
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

if __package__:
    from . import Qwen3_5Fused4Core as dense
    from . import cv84x6 as cv
else:
    import cv84x6 as cv
    import Qwen3_5Fused4Core as dense


def validate(cfg):
    if cfg.get("rope_scaling", {}).get("mrope_section") != [16, 24, 24]:
        raise ValueError("incompatible mrope sections")
    for config, required in (
        (cfg, dict(hidden_size=1024, intermediate_size=3072, num_hidden_layers=18,
                   num_attention_heads=16, num_key_value_heads=2, head_dim=128,
                   rope_theta=500000, rms_norm_eps=1e-5, vocab_size=103424,
                   use_bias=False, hidden_act="silu")),
        (cfg["vision_config"], dict(hidden_size=1152, num_hidden_layers=27, patch_size=14,
                                   num_attention_heads=16, intermediate_size=4304,
                                   spatial_merge_size=2, hidden_act="gelu_pytorch_tanh")),
    ):
        for key, value in required.items():
            if config.get(key) != value:
                raise ValueError(f"expected {key}={value}")


def jobs():
    for n in (32, 40, 56):
        yield "vit", n
    yield "lm_head", 1
    for n in (1, 2048):
        yield "embedding", n
    for group in range(9):
        for n in (320, 512, 896, 2048):
            yield f"pf{group}", n
        for w in range(512, 2049, 256):
            yield f"dec{group}", w


def ports(n, w):
    hidden = [1, n, 1024]
    inputs = [hidden, [1, n, 1, 128], [1, n, 1, 128], [1, 1, n, w]]
    if n == 1:
        inputs += [[1, w-1, 4, 128]] * 4
    return inputs, [hidden] + [[1, n, 4, 128]] * 4


def vision_rope(grid):
    freq = 10000.0 ** (-np.arange(18, dtype=np.float32) / 18)
    angles = np.indices((grid, grid), dtype=np.float32).reshape(2, -1).T[:, :, None] * freq
    angles = np.tile(angles.reshape(1, -1, 1, 36), (1, 1, 1, 2))
    return np.cos(angles), np.sin(angles)


def text(m, r, cfg, group, n, w, weights):
    loc, _, top, _, _ = dense._mlir_env()
    t, ip = m.get_tensor_type, m.insert_point
    x, cos, sin, mask = [m.create_input_op(loc(key), i)
                         for i, key in enumerate(("x", "cos", "sin", "mask"))]
    meta, cache = {}, []
    for j in range(2):
        idx = group * 2 + j
        src, p = f"model.layers.{idx}.", f"L{idx}."
        for key, kind, parts in [("qkv", "self_attn", "q k v"), ("o", "self_attn", "o"),
                                 ("mlp_gu", "mlp", "gate up"), ("mlp_down", "mlp", "down")]:
            mat = np.concatenate([r.f32(src + kind + "." + k + "_proj.weight")
                                  for k in parts.split()])
            dense.store_linear_spec(weights, p + key, ("f32", np.ascontiguousarray(mat.T)), meta)
        weights[p + "input_ln.weight"] = r.f32(src + "input_layernorm.weight")
        weights[p + "post_ln.weight"] = r.f32(src + "post_attention_layernorm.weight")
        hidden = [1, n, 1024]
        norm = top.RMSNormOp(t(hidden), x, m.create_weight_op(p + "input_ln.weight", [1024]),
                             eps=1e-5, ip=ip, loc=loc(p + "norm")).output
        qkv = dense.emit_linear(m, p + "qkv", norm, [1, n, 2560], meta)

        def part(key, start, heads):
            tag = p + key
            a = dense._sl(m, top, loc, [1, n, heads * 128], qkv, [0, 0, start],
                          [1, n, start + heads * 128], tag)
            sh = [1, n, heads, 128]
            a = top.ReshapeOp(t(sh), a, shape=sh, loc=loc(tag+"r"), ip=ip).output
            if key != "v":
                a = dense.emit_rope_explicit_L(m, tag+"rot", a, cos, sin, n, heads, 128)
            if key == "q":
                return a
            # [h0,h1] -> [h0,h0,h1,h1], not [h0,h1,h0,h1].
            sh = [1, 2*n, 1, 128]
            a = top.ReshapeOp(t(sh), a, shape=sh, loc=loc(tag+"flat"), ip=ip).output
            a = top.ConcatOp(t([1, 2*n, 2, 128]), [a, a], axis=2,
                             loc=loc(tag+"pair"), ip=ip).output
            sh = [1, n, 4, 128]
            a = top.ReshapeOp(t(sh), a, shape=sh, loc=loc(tag+"out"), ip=ip).output
            if n == 1:
                hist = m.create_input_op(loc(tag+"hist"), 4+len(cache))
                full = top.ConcatOp(t([1, w, 4, 128]), [hist, a], axis=1,
                                    loc=loc(tag+"all"), ip=ip).output
            else:
                full = a
            cache.append(a)
            return full

        q, k, v = part("q", 0, 16), part("k", 2048, 2), part("v", 2304, 2)
        context = top.FAttentionOp(t([1, n, 2048]), q, k, v, mask, m.none_op,
                                   scale=128**-0.5, batch=1, q_head=16, kv_head=4,
                                   dim=128, mq=n, mk=w, keep_dims=False, mask_size=0,
                                   loc=loc(p+"fa"), ip=ip).output
        out = dense.emit_linear(m, p+"o", context, hidden, meta)
        x = top.AddOp(t(hidden), [x, out], loc=loc(p+"res"), ip=ip).output
        x = dense.emit_dense_mlp_L(m, p, x, meta, cfg, n)
    m.create_return_op([x, *cache])


def lm_head(m, r, weights, *, right_transpose=True):
    loc, attr, top, _, _ = dense._mlir_env()
    t, ip = m.get_tensor_type, m.insert_point
    weights["norm.weight"] = r.f32("model.norm.weight")
    x = top.RMSNormOp(t([1, 1024]), m.create_input_op(loc("x"), 0),
                      m.create_weight_op("norm.weight", [1024]), eps=1e-5,
                      loc=loc("norm"), ip=ip).output
    if right_transpose:
        weights["lm.weight"] = np.ascontiguousarray(r.f32("lm_head.weight"))
        w_shape = [103424, 1024]
    else:
        weights["lm.weight"] = np.ascontiguousarray(r.f32("lm_head.weight").T)
        w_shape = [1024, 103424]
    logits = top.MatMulOp(t([1, 103424]), x, m.create_weight_op("lm.weight", w_shape),
                          m.none_op, right_transpose=right_transpose,
                          loc=loc("lm"), ip=ip).output
    am = top.ArgOp(t([1, 1]), t([1, 1]), logits, axis=1, keepdims=True,
                   mode=attr.get("ArgMax"), select_last_index=False, loc=loc("token"), ip=ip)
    m.create_return_op([am.indices])


def embedding(m, table, size, weights):
    """Preserve the row-major BF16 table and the single-token lookup ABI.

    A scalar Gather otherwise lowers to one core even with --num_core 4.
    Split the vector into adjacent subrows, gather one subrow per worker,
    and present the joined output with its original shape. The prefill
    stage already splits on ids. Both stages share identical table bytes.
    """
    loc, _, top, _, _ = dense._mlir_env()
    n = cv.num_core() if size == 1 else 1
    shape = [103424 * n, 1024 // n]
    weights["tokens"] = table.reshape(shape)
    ids = m.create_input_op(loc("ids"), 0)
    if n > 1:
        scalar = m.get_tensor_type([1, 1], m.mlir_type["INT32"])
        base = top.MulConstOp(scalar, ids, const_val=float(n), loc=loc("base"), ip=m.insert_point).output
        cols = [base] + [
            top.AddConstOp(scalar, base, const_val=float(i), loc=loc(f"col{i}"), ip=m.insert_point).output
            for i in range(1, n)
        ]
        ids = top.ConcatOp(m.get_tensor_type([1, n], m.mlir_type["INT32"]), cols,
                           axis=1, loc=loc("rows"), ip=m.insert_point).output
    x = top.GatherOp(m.get_tensor_type([1, size * n, shape[1]]),
                     m.create_weight_op("tokens", shape), ids, axis=0,
                     loc=loc("vectors" if n > 1 else "lookup"), ip=m.insert_point).output
    if n > 1:
        output = [1, 1, 1024]
        x = top.ReshapeOp(m.get_tensor_type(output), x, shape=output, loc=loc("lookup"),
                          ip=m.insert_point).output
    m.create_return_op([x])


def emit(root, folder, name, size, *, quant="BF16"):
    cfg = json.loads((root / "config.json").read_text())
    validate(cfg)
    r = dense.SafetensorsReader(root)
    _, _, _, importer, platform = dense._mlir_env()
    if name == "vit":
        inputs, outputs = [[size**2, 588], [size**2]], [[size**2//4, 1024]]
    elif name == "embedding":
        inputs, outputs = [[1, size]], [[1, size, 1024]]
    elif name == "lm_head":
        inputs, outputs = [[1, 1024]], [[1, 1]]
    else:
        n = 1 if name.startswith("dec") else size
        inputs, outputs = ports(n, size)
    types = ["INT32"] if name == "embedding" else ["F32"] * len(inputs)
    if name == "vit":
        types[1] = "INT32"
    weights = {}
    with importer(inputs, outputs, name, platform.LLM, types, weight_file="weights.npz") as m:
        if name == "vit":
            vision(m, r, size, weights)
        elif name == "embedding":
            embedding(m, r.f32("model.embed_tokens.weight"), size, weights)
        elif name == "lm_head":
            lm_head(m, r, weights, right_transpose=(quant == "BF16"))
        else:
            text(m, r, cfg, int(name[-1]), n, size, weights)
        (folder / "model.mlir").write_text(m.print_module())
    np.savez(folder / "weights.npz", **weights)


def build(root, out, job, quant):
    name, size = job
    folder = out / f"{name}_{size}"
    folder.mkdir(parents=True)
    emit(root, folder, name, size, quant=quant)
    args = ["model_deploy.py", "--mlir", "model.mlir", "--chip", cv.resolve_chip(), "--num_core",
            str(cv.num_core()), "--addr_mode", "io_tag", "--quantize", quant, "--model", "part.bmodel"]
    if name == "embedding" and size == 1 and cv.num_core() > 1:
        # 1.30.2 lowers arithmetic through the selected floating-point mode.
        # F32 represents every subrow index (0..413695) exactly. BF16 cannot.
        ops = ["base", "rows", *(f"col{i}" for i in range(1, cv.num_core()))]
        (folder / "index.qtable").write_text("".join(f"{op} F32\n" for op in ops))
        args.extend(["--quantize_table", "index.qtable"])
    if name not in ("embedding", "vit"):
        args.append("--quant_input")
    args.append("--quant_output_bf16" if name == "vit" else "--quant_output")
    if quant.startswith("W4"):
        args.extend(["--q_group_size", "64", "--q_symmetric"])
    with (folder / "build.log").open("w") as log:
        subprocess.run(args, cwd=folder, check=True, stdout=log, stderr=subprocess.STDOUT)
    for path in folder.rglob("*.npz"):
        path.unlink()
    return folder / "part.bmodel"


def position_tables(base):
    """An identical bank for every stage allows coefficient sharing on the TPU."""
    positions, cos, sin = [], [], []
    for grid in (32, 40, 56):
        pos = torch.nn.functional.interpolate(base, size=(grid, grid),
                                              mode="bilinear", align_corners=False)
        positions.append(pos.permute(0, 2, 3, 1).reshape(-1, 1152).numpy())
        c, s = vision_rope(grid)
        cos.append(c.reshape(-1, 72))
        sin.append(s.reshape(-1, 72))
    return tuple(np.concatenate(v) for v in (positions, cos, sin))


def vision(m, r, grid, weights):
    """Fold position interpolation into the static grid, preserving row order."""
    loc, attr, top, _, _ = dense._mlir_env()
    t, ip = m.get_tensor_type, m.insert_point
    n, base = grid**2, "visual.vision_model."

    def const(name, array):
        weights[name] = np.ascontiguousarray(array, dtype=np.float32)
        return m.create_weight_op(name, list(array.shape))

    def linear(x, key, rows=n):
        bias = r.f32(key+".bias").reshape(1, -1)
        mat = r.f32(key+".weight").reshape(bias.size, -1).T
        return top.MatMulOp(t([rows, bias.size]), x, const(key+".weight", mat),
                            const(key+".bias", bias), do_relu=False, loc=loc(key), ip=ip).output

    def norm(x, key, eps=1e-6):
        terms = [const(key+s, r.f32(key+s).reshape(1, -1)) for s in (".weight", ".bias")]
        return top.LayerNormOp(t([n, 1152]), x, *terms, normalized_shape=[1152], axis=1,
                               eps=eps, loc=loc(key), ip=ip).output

    def reshape(x, shape, tag):
        return top.ReshapeOp(t(shape), x, shape=shape, loc=loc(tag), ip=ip).output

    def add(x, y, tag):
        return top.AddOp(t([n, 1152]), [x, y], loc=loc(tag), ip=ip).output

    pos = r.pt(base+"embeddings.position_embedding.weight").float().view(1, 27, 27, -1)
    x = linear(m.create_input_op(loc("patches"), 0), base+"embeddings.patch_embedding")
    ids = m.create_input_op(loc("positions"), 1)

    def gather(key, bank):
        return top.GatherOp(t([n, bank.shape[1]]), const(key+".bank", bank), ids,
                            axis=0, loc=loc(key), ip=ip).output

    table, c, s = position_tables(pos.permute(0, 3, 1, 2))
    x = add(x, gather("pos", table), "position")
    cos = reshape(gather("cos", c), [1, n, 1, 72], "cosr")
    sin = reshape(gather("sin", s), [1, n, 1, 72], "sinr")
    sh = [1, n, 16, 72]
    for i in range(27):
        prefix = base + f"encoder.layers.{i}."
        z = norm(x, prefix+"layer_norm1")
        heads = []
        for key in ("q", "k", "v"):
            tag = prefix+"self_attn."+key
            a = reshape(linear(z, tag+"_proj"), sh, tag+"r")
            if key != "v":
                a = top.RopeOp(t(sh), a, sin, cos, force_f32=True,
                               rope_mode=attr.get("contiguous_halves"),
                               loc=loc(tag+"rot"), ip=ip).output
            heads.append(a)
        a = top.FAttentionOp(t(sh), *heads, m.none_op, m.none_op, scale=72**-0.5,
                             batch=1, q_head=16, kv_head=16, dim=72, mq=n, mk=n,
                             keep_dims=True, loc=loc(prefix+"fa"), ip=ip).output
        a = reshape(a, [n, 1152], prefix+"context")
        x = add(x, linear(a, prefix+"self_attn.out_proj"), prefix+"res")
        z = linear(norm(x, prefix+"layer_norm2"), prefix+"mlp.fc1")
        z = top.GELUOp(t([n, 4304]), z, approx_mode=attr.get("tanh"),
                       loc=loc(prefix+"gelu"), ip=ip).output
        x = add(x, linear(z, prefix+"mlp.fc2"), prefix+"mlp_res")

    x = norm(norm(x, base+"post_layernorm"), "mlp_AR.pre_norm", 1e-5)
    half = grid//2
    x = reshape(x, [half, 2, half, 2*1152], "grid")
    x = top.PermuteOp(t([half, half, 2, 2304]), x, order=[0, 2, 1, 3],
                      loc=loc("merge"), ip=ip).output
    x = linear(reshape(x, [n//4, 4608], "cells"), "mlp_AR.linear_1", n//4)
    x = top.GELUOp(t([n//4, 4608]), x, loc=loc("gelu"), ip=ip).output
    m.create_return_op([linear(x, "mlp_AR.linear_2", n//4)])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    modes = ("BF16", "W8BF16", "W4BF16")
    parser.add_argument("--prefill", choices=modes, default="BF16")
    parser.add_argument("--decoder", choices=modes, default="BF16",
                        help="Decode blocks and ArgMax head")
    parser.add_argument("--vision", choices=("BF16", "W8BF16"), default="BF16")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    cv.add_core_argument(parser)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    with cv.target(args.num_core):
        root, out = args.checkpoint.resolve(), args.output.resolve()

        def compile_part(job):
            quant = {"vit": args.vision, "embedding": "BF16"}.get(job[0], args.decoder)
            if job[0].startswith("pf"):
                quant = args.prefill
            return build(root, out, job, quant)

        with cv.workers(args.workers) as pool:
            parts = list(pool.map(compile_part, jobs()))
        model = out / "paddleocr-vl-1.8.bmodel"
        subprocess.run(["model_tool", "--combine", *parts, "-o", model], check=True)
        info = subprocess.check_output(["model_tool", "--info", model], text=True)
        (out / "model.info").write_text(info)
        if ("host mem size: 0 " not in info or "dynamic" in info or
                info.count("addr mode: 2") != 21 or info.count("core num:") != len(parts)):
            raise ValueError("Unexpected OCR-VL graph ABI or CPU subgraph")
        cv.verify_core_counts(info)
        cv.write_aux_manifest(model)


if __name__ == "__main__":
    main()
