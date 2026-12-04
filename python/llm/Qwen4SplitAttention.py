"""CV84X6 attention projections and a one-query consumer of CPU-selected physical KV IDs."""
from pathlib import Path
import subprocess

import torch
from torch import nn
from torch.nn import functional as F
from utils.mlir_parser import MlirParser


class AttentionProjection(nn.Module):

    def __init__(self, cfg, read):
        super().__init__()
        self.dim = cfg.head_dim
        self.q_heads = cfg.num_attention_heads
        self.kv_heads = cfg.num_key_value_heads
        self.eps = cfg.rms_norm_eps
        for side in ("q", "k", "v"):
            self.register_buffer(side + "_weight", read(side + "_proj.weight"))
        self.register_buffer("q_scale", 1 + read("q_norm.weight"))
        self.register_buffer("k_scale", 1 + read("k_norm.weight"))

    def _position(self, x, scale, cos, sin):
        x = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)) * scale
        width = cos.shape[-1]
        rot = x[..., :width]
        a, b = rot.chunk(2, dim=-1)
        return torch.cat((rot * cos + torch.cat((-b, a), -1) * sin, x[..., width:]), -1)

    def forward(self, mixed_input, cos, sin):
        q, gate = F.linear(mixed_input,
                           self.q_weight).unflatten(-1, (self.q_heads, 2 * self.dim)).chunk(2, -1)
        k = F.linear(mixed_input, self.k_weight).unflatten(-1, (self.kv_heads, self.dim))
        v = F.linear(mixed_input, self.v_weight).unflatten(-1, (self.kv_heads, self.dim))
        return self._position(q, self.q_scale, cos[:, None],
                              sin[:, None]), gate, self._position(k, self.k_scale, cos[:, None],
                                                                  sin[:, None]), v


class SelectedAttention(nn.Module):

    def __init__(self, cfg, read):
        super().__init__()
        self.dim = cfg.head_dim
        self.kv_heads = cfg.num_key_value_heads
        self.groups = cfg.num_attention_heads // self.kv_heads
        self.register_buffer("o_weight", read("o_proj.weight"))

    def forward(self, query, gate, keys, values, kv_indices):
        safe_ids = kv_indices.clamp_min(0)
        selected_k = keys.index_select(0, safe_ids).permute(1, 2, 0)
        selected_v = values.index_select(0, safe_ids).transpose(0, 1)
        logits = query.reshape(self.kv_heads, self.groups, self.dim) @ selected_k
        logits = (logits * self.dim**-0.5).masked_fill(kv_indices < 0, -10000.)
        result = logits.softmax(-1) @ selected_v
        return F.linear(result.flatten() * gate.flatten().sigmoid(), self.o_weight)


class TiledSelectedAttention(SelectedAttention):
    """Bound the prefill score workspace to a tile of queries over resident K/V."""

    def forward(self, query, gate, keys, values, kv_indices):
        rows, capacity = query.shape[0], keys.shape[0]
        # Column zero absorbs padding writes. Duplicate padding writes have identical values.
        mask = query.new_full((rows, capacity + 1), -10000.)
        mask = mask.scatter(1, (kv_indices + 1).long(),
                            torch.zeros_like(kv_indices, dtype=query.dtype))
        q = query.reshape(rows, self.kv_heads, self.groups, self.dim).transpose(0, 1)
        logits = (q.flatten(1, 2) @ keys.permute(1, 2, 0)).reshape(self.kv_heads, rows, self.groups,
                                                                   capacity)
        probs = (logits * self.dim**-0.5 + mask[None, :, None, 1:]).softmax(-1)
        weighted = (probs.flatten(1, 2) @ values.transpose(0, 1)).reshape(
            self.kv_heads, rows, self.groups, self.dim)
        return F.linear(
            weighted.transpose(0, 1).flatten(1) * gate.flatten(1).sigmoid(), self.o_weight)


def export_split_attention(args, cfg, loader, width):
    if cfg.attention_bias or cfg.num_attention_heads % cfg.num_key_value_heads:
        raise ValueError("Split attention requires bias-free projections and grouped query heads")
    layer = args.qsa_attention_layer
    prefix = f"model.language_model.layers.{layer}.self_attn."

    def read(key):
        return torch.from_numpy(loader.read(prefix + key))

    def export(suffix, module, inputs, outputs):
        name = f"qsa_{suffix}_{layer}"
        dest = Path(args.out_dir) / name
        dest.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            torch.onnx.export(module.eval(),
                              tuple(inputs.values()),
                              str(dest / (name + ".onnx")),
                              opset_version=17,
                              dynamo=False,
                              input_names=list(inputs),
                              output_names=outputs)
        subprocess.run([
            "model_transform.py", "--model_name", name, "--model_def", name + ".onnx", "--mlir",
            name + ".mlir"
        ],
                       cwd=dest,
                       check=True)
        cmd = [
            "model_deploy.py", "--mlir", name + ".mlir", "--chip", args.chip, "--quantize",
            args.quantize.upper(), "--model", name + ".bmodel"
        ]
        if suffix == "attend_prefill" and args.quantize == "bf16":
            # ONNX import represents the sentinel offset as float. Keep token 2077
            # addressable when adding one before ScatterElements.
            ops = MlirParser(str(dest / (name + ".mlir"))).ops
            offsets = [
                out for op in ops if op.type == "top.AddConst" and "kv_indices" in op.opds
                for out in op.outputs
            ]
            if not offsets:
                raise ValueError("Could not identify the physical KV index offset in prefill MLIR")
            table = dest / "index_precision.txt"
            table.write_text("".join(f"{out} F32\n" for out in offsets))
            cmd.extend(["--quantize_table", table.name])
        if args.only_mlir:
            return
        if args.num_core:
            cmd.extend(["--num_core", str(args.num_core)])
        subprocess.run(cmd, cwd=dest, check=True)

    projection = AttentionProjection(cfg, read)
    for suffix, length in (("project", args.chunk_length
                            or args.seq_length), ("project_decode", 1)):
        inputs = dict(mixed_input=torch.zeros(length, cfg.hidden_size),
                      cos=torch.ones(length, width),
                      sin=torch.zeros(length, width))
        export(suffix, projection, inputs, ["query", "gate", "key", "value"])
    shape = (args.seq_length, cfg.num_key_value_heads, cfg.head_dim)
    head = torch.zeros(cfg.num_attention_heads, cfg.head_dim)
    indices = torch.zeros(cfg.indexer_budget + cfg.indexer_compress_ratio - 1, dtype=torch.int32)
    inputs = dict(query=head,
                  gate=torch.zeros_like(head),
                  keys=torch.zeros(shape),
                  values=torch.zeros(shape),
                  kv_indices=indices)
    export("attend", SelectedAttention(cfg, read), inputs, ["attention_output"])
    if args.chunk_length > 1:
        rows = args.chunk_length
        inputs.update(query=head.repeat(rows, 1, 1),
                      gate=head.repeat(rows, 1, 1),
                      kv_indices=indices.repeat(rows, 1))
        export("attend_prefill", TiledSelectedAttention(cfg, read), inputs, ["attention_output"])
