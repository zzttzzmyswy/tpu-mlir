"""CV84X6 static Qwen3-Reranker. Run in the tpu-mlir 1.30.2-38 image.

python Qwen3RerankerFused4Core.py CHECKPOINT NEW_OUTPUT --quantize BF16 --workers 4

Keep tokens.bf16 and the bmodel together. Only the embedding lookup uses
the host file. The last graph gathers the final real row of each sequence
before projecting it onto the two answer tokens.
"""
from __future__ import annotations

import json
import shutil

import numpy as np
import torch

if __package__:
    from . import Qwen3EmbedFused4Core as aux
    from . import cv84x6 as cv
else:
    import cv84x6 as cv
    import Qwen3EmbedFused4Core as aux

dense = aux.dense
BUCKETS = tuple((b, n) for b in (1, 4, 8) for n in (128, 256, 512, 1024, 2048, 4096)
                if b == 1 or n <= 512)
ANSWER_IDS = (2152, 9693)  # "no", "yes"


def classifier(table):
    if len(table) <= max(ANSWER_IDS):
        raise ValueError("answer IDs outside vocabulary")
    if isinstance(table, torch.Tensor):
        return table[list(ANSWER_IDS)].float().numpy()
    return np.asarray(table[list(ANSWER_IDS)], dtype=np.float32)


def export_tokens(table, dst, vocab, width):
    """Exact BF16, row-major. Avoid a second resident vocabulary in ION."""
    if tuple(table.shape) != (vocab, width) or table.dtype != torch.bfloat16:
        raise ValueError("unexpected token table")
    with dst.open("xb") as stream:
        table.contiguous().view(torch.int16).numpy().tofile(stream)


class Backbone:
    """HF causal LM keys include an additional 'model.' prefix."""
    def __init__(self, reader):
        self.reader = reader

    def f32(self, key):
        return self.reader.f32("model." + key)


def group(reader, cfg, folder, start, count, batch, length):
    last = start + count == 28
    weights, meta = {}, {}
    backbone = Backbone(reader)
    for i in range(start, start + count):
        aux.layer_weights(backbone, i, weights, meta)
    if last:
        weights["final_norm.weight"] = backbone.f32("norm.weight")
        table = reader.pt("model.embed_tokens.weight")
        rows = classifier(table)
        dense.store_linear_spec(weights, "lm_head", ("f32", rows.T.copy()), meta)
    np.savez(folder / "weights.npz", **weights)
    name = f"rerank_b{batch}_{start // aux.GROUP}"
    loc, _, top, importer, platform = dense._mlir_env()
    n = batch * length
    hidden = [batch, length, 1024]
    rope = [1, n, 1, 128]
    shapes = [hidden, rope, rope, [batch, 1, length, length]]
    if last:
        shapes.append([batch])
    output = [1, batch, 2] if last else hidden
    with importer(shapes, [output], name, platform.LLM, ["F32"] * 4 + (["INT32"] if last else []),
                  weight_file="weights.npz") as m:
        t, ip = m.get_tensor_type, m.insert_point
        x, cos, sin, mask = [m.create_input_op(loc(key), j)
                             for j, key in enumerate(("x", "cos", "sin", "mask"))]
        indices = m.create_input_op(loc("last_rows"), 4) if last else None
        flat = [1, n, 1024]
        x = top.ReshapeOp(t(flat), x, shape=flat, loc=loc("flat"), ip=ip).output
        for i in range(start, start + count):
            x = aux.layer(m, x, i, meta, cfg, batch, length, cos, sin, mask)
        if last:
            selected = [1, batch, 1024]
            x = top.GatherOp(t(selected), x, indices, axis=1, loc=loc("pool"), ip=ip).output
            gain = m.create_weight_op("final_norm.weight", [1024])
            x = top.RMSNormOp(t(selected), x, gain, eps=1e-6, loc=loc("final_norm"), ip=ip).output
            x = dense.emit_linear(m, "lm_head", x, output, meta)
        else:
            x = top.ReshapeOp(t(hidden), x, shape=hidden, loc=loc("rows"), ip=ip).output
        m.create_return_op([x])
        (folder / "model.mlir").write_text(m.print_module())


def precision(quant, start):
    """MIXED uses 8-bit weights only in the two middle groups."""
    if quant == "MIXED":
        return "BF16" if start in (0, 21) else "W8BF16"
    return quant


def build_part(root, folder, job, quant):
    cfg = json.loads((root / "config.json").read_text())
    aux.validate(cfg)
    aux.require(cfg, dict(tie_word_embeddings=True))
    reader = dense.SafetensorsReader(root)
    group(reader, cfg, folder, *job)
    aux.deploy(folder, precision(quant, job[0]))


def write_config(root, output, manifest=None):
    """The server prefers a model-local tokenizer over bundled defaults."""
    folder = output / "config"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / "tokenizer.json", folder / "tokenizer.json")
    if manifest is not None:
        (folder / "embedding_config.json").write_text(json.dumps(manifest, indent=2) + "\n")


def build(args):
    from tokenizers import Tokenizer
    root = args.checkpoint
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    if tuple(tokenizer.token_to_id(s) for s in ("no", "yes")) != ANSWER_IDS:
        raise ValueError("incorrect answer tokenizer")
    args.output.mkdir(parents=True, exist_ok=True)
    reader = dense.SafetensorsReader(root)
    export_tokens(reader.pt("model.embed_tokens.weight"), args.output / "tokens.bf16", 151669, 1024)
    write_config(root, args.output)
    jobs = [(f"g{i}_b{b}_s{n}", (i, aux.GROUP, b, n))
            for i in range(0, 28, aux.GROUP) for b, n in BUCKETS]
    aux.run(jobs, build_part, args, "qwen3-reranker-0.6b-fused4")


if __name__ == "__main__":
    args = aux.options(("BF16", "W8BF16", "MIXED"))
    with cv.target(args.num_core):
        build(args)
