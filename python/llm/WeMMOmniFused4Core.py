"""Static CV84X6 WeMM-Embedding-Omni text and image encoder (0.9B / 3B).

python WeMMOmniFused4Core.py CHECKPOINT NEW_OUTPUT --workers 4

Use the tested precision for each size by default. Explicit overrides
are for comparisons and need an independent cosine check before deployment.

Each four-layer stage starts from zero state and applies three chunked
delta-rule blocks followed by causal grouped attention. The input table
is a read-only BF16 sidecar shared across buckets. No audio graph is
emitted; the service input contract accepts text and still images.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np

if __package__:
    from . import AuxGdnPpl as aux_ppl
    from . import Qwen3RerankerFused4Core as rank
    from . import cv84x6 as cv
    from .ValenFused4Core import masks
else:
    import AuxGdnPpl as aux_ppl
    import cv84x6 as cv
    import Qwen3RerankerFused4Core as rank
    from ValenFused4Core import masks

aux, dense = rank.aux, rank.dense
LENGTHS = (64, 128, 256, 512, 1024, 2048)
VISION = (256, 512, 1024, 1536, 2304)


def spec(width):
    if width not in (1024, 2048):
        raise ValueError("expected 1024 or 2048 hidden channels")
    return dict(hidden_size=width, num_hidden_layers=24, vocab_size=248078,
                model_type="qwen3_5_text", head_dim=256, num_attention_heads=8, num_key_value_heads=2,
                intermediate_size=3584 if width == 1024 else 6144, rms_norm_eps=1e-6, hidden_act="silu",
                linear_num_value_heads=16, linear_num_key_heads=16,
                linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
                layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 6)


def mrl(width):
    return [dim for dim in (64, 128, 256, 512, 1024, 2048) if dim <= width]


def validate(cfg):
    width = cfg["text_config"]["hidden_size"]
    aux.require(cfg["text_config"], spec(width))
    aux.require(cfg, dict(architectures=["WeMMEmbeddingOmniModel"], embedding_token_id=248077,
                          image_token_id=248056, vision_start_token_id=248053, vision_end_token_id=248054,
                          pooling_type="LAST", mrl_dimensions=mrl(width), embedding_dimension=width))
    aux.require(cfg["text_config"]["rope_parameters"],
                dict(rope_theta=10000000, mrope_interleaved=True, mrope_section=[11, 11, 10],
                     partial_rotary_factor=0.25))
    small = width == 1024
    aux.require(cfg["vision_config"], dict(depth=12 if small else 24, hidden_size=768 if small else 1024,
                                          num_heads=12 if small else 16, patch_size=16, spatial_merge_size=2,
                                          in_channels=3, temporal_patch_size=2, out_hidden_size=width,
                                          num_position_embeddings=2304, deepstack_visual_indexes=[]))
    return width


def gdn_precision(quant, eps):
    # On this NPU, tiny F16 V updates are flushed to zero before the
    # recurrent state is accumulated. The recurrence with zero initial
    # state is linear in V. Compensate exactly at the per-head RMSNorm.
    scale = 128 if quant == "F16" else 1
    return scale, eps * scale**2


def l2_table(start):
    # rsqrt(0 + 1e-6) on padded rows needs an F32 epsilon on BM1684X2.
    return "".join(f"gdn{i}.{side}_{op} F32\n"
                   for i in range(start, start + 3) for side in ("q", "k")
                   for op in ("sq", "sm", "eps", "rsq", "sc", "n") if side == "q" or op != "sc")


def linear_post(m, i, x, core, z, meta, cfg, n, eps):
    """Keep the ordinary post-attention layer norm at the original epsilon."""
    loc, _, top, _, _ = dense._mlir_env()
    p, t, ip = f"L{i:02d}.", m.get_tensor_type, m.insert_point
    gain = m.create_weight_op(p + "linear_norm.weight", [128])
    core = top.RMSNormOp(t([1, n, 16, 128]), core, gain, eps=eps,
                         loc=loc(p + "gdn_norm"), ip=ip).output
    flat = [1, n, 2048]
    core = top.ReshapeOp(t(flat), core, shape=flat, loc=loc(p + "gdn_flat"), ip=ip).output
    gate = top.MulOp(t(flat), [core, z], loc=loc(p + "ggate"), ip=ip).output
    shape = [1, n, cfg["text_config"]["hidden_size"]]
    out = dense.emit_linear(m, p + "out_proj", gate, shape, meta)
    res = top.AddOp(t(shape), [x, out], loc=loc(p + "attn_add"), ip=ip).output
    return dense.emit_dense_mlp_L(m, p, res, meta, cfg, n)


def group(reader, cfg, directory, start, length, count=4, quant="BF16", *, use_ppl=True):
    loc, _, top, importer, platform = dense._mlir_env()
    name = f"omni_group_{start // 4}"
    weights = {}
    meta = {}
    for i in range(start, start + count):
        if i % 4 != 3:
            if use_ppl:
                aux_ppl.add_aux_lin_weights(weights, meta, reader, i, cfg)
            else:
                dense.add_lin_layer_weights(weights, meta, reader, i, cfg)
        else:
            if use_ppl:
                aux_ppl.add_aux_attn_weights(weights, meta, reader, i, cfg)
            else:
                dense.add_attn_pre_weights(weights, meta, reader, i, cfg)
                dense.add_attn_post_weights(weights, meta, reader, i, cfg)
    last = start + count == 24
    if last:
        weights["final_norm.weight"] = reader.f32("model.language_model.norm.weight") + 1
    np.savez(directory / "weights.npz", **weights)
    width = cfg["text_config"]["hidden_size"]
    hidden = [1, length, width]
    rope = [1, length, 1, 64]
    shapes = [hidden, [1, 4, 6144], [1, 16, 128, 128], rope, rope, [1, 1, length, length]]
    if count == 1:
        shapes = shapes[:3]
    shapes += [list(a.shape) for a in masks(32)]
    with importer(shapes, [hidden], name, platform.LLM, ["F32"]*len(shapes),
                  weight_file="weights.npz") as m:
        keys = ("x", "conv0", "rec0", "cos", "sin", "mask")
        x, conv, rec, *attn = [m.create_input_op(loc(key), j) for j, key in enumerate(keys[:len(shapes)-4])]
        constants = tuple(m.create_input_op(loc(key), len(shapes)-4+j)
                          for j, key in enumerate(("tri_t", "lower", "schur", "eye")))
        for i in range(start, start + count):
            if i % 4 != 3:
                scale, eps = gdn_precision(quant, cfg["text_config"]["rms_norm_eps"])
                if use_ppl:
                    q, k, v, g, beta, z = aux_ppl.emit_aux_lin_pre_ppl(m, i, x, conv, meta, cfg, length)
                    if scale != 1:
                        v = top.MulConstOp(m.get_tensor_type([1, length, 16, 128]), v, const_val=float(scale),
                                           loc=loc(f"gdn{i}.scale_v"), ip=m.insert_point).output
                    core = aux_ppl.emit_aux_gdn_ppl(m, q, k, v, g, beta, rec, constants, length, f"gdn{i}.")
                    x = aux_ppl.emit_aux_lin_post_ppl(m, i, x, core, z, meta, cfg, length, eps)
                else:
                    q, k, v, g, beta, z, _ = dense.emit_lin_pre_L(m, i, x, conv, meta, cfg, length)
                    if scale != 1:
                        v = top.MulConstOp(m.get_tensor_type([1, length, 16, 128]), v, const_val=float(scale),
                                           loc=loc(f"gdn{i}.scale_v"), ip=m.insert_point).output
                    core, _ = dense.emit_static_chunk_gdn(m, q, k, v, g, beta, rec, constants,
                                                          length, kh=16, vh=16, prefix=f"gdn{i}.")
                    x = linear_post(m, i, x, core, z, meta, cfg, length, eps)
            else:
                cos, sin, mask = attn
                if use_ppl:
                    x = aux_ppl.emit_aux_attn_layer_ppl(m, i, x, cos, sin, mask, meta, cfg, length)
                else:
                    q, k, v, gate = dense.emit_attn_pre_L(m, i, x, cos, sin, meta, cfg, length)
                    # Duplicate each KV head next to itself. FA partitions KV heads
                    # across cores; the two distinct heads alone leave two cores idle.
                    def duplicate(kv, tag):
                        shape = [1, length * 2, 1, 256]
                        flat = top.ReshapeOp(m.get_tensor_type(shape), kv, shape=shape,
                                             loc=loc(f"{i}.{tag}_flat"), ip=m.insert_point).output
                        tiled = top.ConcatOp(m.get_tensor_type([1, length * 2, 2, 256]),
                                             [flat, flat], axis=2, loc=loc(f"{i}.{tag}_pairs"),
                                             ip=m.insert_point).output
                        shape = [1, length, 4, 256]
                        return top.ReshapeOp(m.get_tensor_type(shape), tiled, shape=shape,
                                             loc=loc(f"{i}.{tag}_4"), ip=m.insert_point).output

                    k, v = duplicate(k, "k"), duplicate(v, "v")
                    fa = top.FAttentionOp(m.get_tensor_type([1, length, 2048]), q, k, v, mask, m.none_op,
                                          scale=256**-0.5, batch=1, q_head=8, kv_head=4, dim=256,
                                          mq=length, mk=length, keep_dims=False, mask_size=0,
                                          loc=loc(f"L{i}.fa"), ip=m.insert_point).output
                    x = dense.emit_attn_post_L(m, i, x, fa, gate, meta, cfg, length)
        if last:
            x = top.RMSNormOp(m.get_tensor_type(hidden), x, m.create_weight_op("final_norm.weight", [width]),
                              eps=1e-6, loc=loc("final_norm"), ip=m.insert_point).output
        m.create_return_op([x])
        (directory / "model.mlir").write_text(m.print_module())


def vision(root, folder, n, depth):
    """Specialize the stock ViT, adding a real padding mask to all FA ops."""
    graph = dense.build_vit(root, folder, max_pixels=n * 256, vit_buckets=(n,), only_mlir=True)
    if isinstance(graph, (list, tuple)):
        graph = graph[0]
        path = graph.parent.parent / "vit_top_weights.npz"
        text = graph.read_text().replace("../vit_top_weights.npz", "vit_static/vit_top_weights.npz")
    else:
        path = graph.with_name("vit_top_weights.npz")
        text = graph.read_text().replace("vit_top_weights.npz", "vit/vit_top_weights.npz")
    # model_tool shares identical coefficient regions. Keep the two small
    # rotary tables at the same extent even for a shorter patch sequence.
    with np.load(path) as src:
        weights = dict(src)
    cos, sin = dense._vision_rotary_cos_sin(32, max(VISION))
    weights["model.visual.rotary.cos.weight"] = cos
    weights["model.visual.rotary.sin.weight"] = sin
    np.savez(path, **weights)
    (folder / "model.mlir").write_text(mask_vision_ir(text, n, depth))


def mask_vision_ir(text, n, depth):
    """Check the upstream IR layout before installing the [1,1,n,n] padding mask."""
    table = f"tensor<{n}x16xf32>"
    if text.count(table) != 4:
        raise ValueError("unexpected ViT rotary table layout")
    text = text.replace(table, f"tensor<{max(VISION)}x16xf32>")
    typ = f"tensor<1x1x{n}x{n}xf32>"
    row_typ = f"tensor<1x1x1x{n}xf32>"
    if f"%arg4: {row_typ}" in text:
        # Qwen3_5StaticVit emits a 1D [1,1,1,n] mask tiled to [1,1,n,n]; accept [1,1,n,n] directly.
        text = text.replace(f"%arg4: {row_typ}", f"%arg4: {typ}", 1)
        text, n_in = re.subn(
            rf'%\d+ = "top\.Input"\(%arg4\) \{{do_preprocess = false\}} : \({re.escape(row_typ)}\) -> {re.escape(row_typ)} (loc\([^\n]+\))\n'
            rf'\s*(%\d+) = "top\.Tile"\(%\d+\) \{{tile = \[1, 1, {n}, 1\]\}} : \({re.escape(row_typ)}\) -> {re.escape(typ)} loc\([^\n]+\)',
            rf'\2 = "top.Input"(%arg4) {{do_preprocess = false}} : ({typ}) -> {typ} \1',
            text,
            count=1,
        )
        fa_cnt = text.count(f', {typ}, none) ->')
        if n_in != 1 or fa_cnt != depth:
            raise ValueError(f"unexpected static vision IR (n_in={n_in}, fa={fa_cnt}, depth={depth})")
        return text
    text, signatures = re.subn(r"(%arg3: [^\n]+? loc\(unknown\))\) ->",
                               rf"\1, %arg4: {typ} loc(unknown)) ->", text)
    input_op = (f'    %pad = "top.Input"(%arg4) {{do_preprocess = false}} : '
                f'({typ}) -> {typ} loc("padding_mask")\n')
    text = text.replace('    %5 = "top.Weight"', input_op + '    %5 = "top.Weight"', 1)
    text, replaced = re.subn(r'("top.FAttention"\([^\n]+?), %0, %0\)([^\n]+?), none, none\)',
                             rf'\1, %pad, %0)\2, {typ}, none)', text)
    if signatures != 1 or replaced != depth or text.count("%pad =") != 1:
        raise ValueError("unexpected vision IR, refusing unmasked padding")
    return text


def vision_table(depth):
    # Low-variance patches amplify F16 error in LayerNorm. Keep the
    # residual stream and its normalizations in F32 across all blocks.
    ops = ("norm1", "norm2", "attn.proj.add", "mlp.linear_fc2.add")
    return ("".join(f"model.visual.blocks.{i}.{op} F32\n" for i in range(depth) for op in ops)
            + "model.visual.merger.norm F32\n")


def deploy(folder, table, *, quant_input=True, bf16_output=False):
    (folder / "qtable").write_text(table)
    args = ["model_deploy.py", "--mlir", "model.mlir", "--chip", cv.resolve_chip(),
            "--num_core", str(cv.num_core()), "--addr_mode", "io_tag", "--quantize", "F16",
            "--quant_output_bf16" if bf16_output else "--quant_output",
            "--model", "part.bmodel", "--quantize_table", "qtable"]
    if quant_input:
        args.append("--quant_input")
    with (folder / "deploy.log").open("w") as log:
        subprocess.run(args, cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True)
    for npz in folder.rglob("*.npz"):
        npz.unlink()


def deploy_vision(folder, quant, depth):
    # Match the text activation type for direct device-to-device copies.
    deploy(folder, vision_table(depth), quant_input=False, bf16_output=quant != "F16")


_PPL_ENV: dict[str, str] | None = None


def build_part(root, folder, job, quant):
    cfg = json.loads((root / "config.json").read_text())
    validate(cfg)
    if isinstance(job, int):
        depth = cfg["vision_config"]["depth"]
        vision(root, folder, job, depth)
        deploy_vision(folder, quant, depth)
    else:
        use_ppl = quant in ("BF16", "F16") and _PPL_ENV is not None
        group(dense.SafetensorsReader(root), cfg, folder, *job, quant=quant, use_ppl=use_ppl)
        if use_ppl:
            aux_ppl.deploy_with_aux_ppl(folder, quant, _PPL_ENV)
        elif quant == "F16":
            deploy(folder, l2_table(job[0]))
        else:
            aux.deploy(folder, quant)


def runtime_config(width):
    return dict(model_type="wemm_embedding_omni", hidden_size=width,
                seq_length=max(LENGTHS), min_pixels=65536, max_pixels=max(VISION)*256,
                mrl_dimensions=mrl(width))


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--quantize", choices=("F16", "BF16", "W8BF16", "W4BF16"),
                        help="override the defaults of F16 for 0.9B and BF16 for 3B")
    cv.add_core_argument(parser)
    return parser.parse_args(argv)


def precision(quant, width):
    # Preserve upstream native weights by default: BF16 for 3B (no W8/W4
    # requantization) and F16 for 0.9B (10-bit mantissa needed in long-text GDN).
    return quant or ("F16" if width == 1024 else "BF16")


def build(args):
    global _PPL_ENV
    root = args.checkpoint
    width = validate(json.loads((root / "config.json").read_text()))
    args.quantize = precision(args.quantize, width)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.quantize in ("BF16", "F16"):
        _PPL_ENV = aux_ppl.build_aux_ppl_env(args.output / "_ppl_env")
    table = dense.SafetensorsReader(root).pt("model.language_model.embed_tokens.weight")
    rank.export_tokens(table, args.output / "tokens.bf16", 248078, width)
    rank.write_config(root, args.output, runtime_config(width))
    jobs = [(f"vit{n}", n) for n in VISION]
    jobs.extend((f"g{i}_s{n}", (i, n)) for i in range(0, 24, 4) for n in LENGTHS)
    size = "0.9b" if width == 1024 else "3b"
    aux.run(jobs, build_part, args, f"wemm-embedding-omni-{size}-fused4")


if __name__ == "__main__":
    args = options()
    with cv.target(args.num_core):
        build(args)
