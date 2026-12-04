"""Qwen4 MoE QSA scores for one unpadded prefill sequence.

Inputs are hidden states and the position-specific partial rotary cos/sin values.
Consumers mask future/incomplete groups before top-k and append the causal tail.
"""
from pathlib import Path
import subprocess

import torch
from torch import nn
from torch.nn import functional as F


def validate_qsa_options(args, config):
    layer = args.qsa_score_layer
    if layer is None:
        raise ValueError("Full Qwen4 MoE conversion is unavailable. Use --qsa_score_layer "
                         "to export the prefill indexer scores for a full-attention layer.")
    if not 0 <= layer < len(config.layer_types) or config.layer_types[layer] != "full_attention":
        raise ValueError("--qsa_score_layer must index a full_attention layer")
    if args.batch != 1 or args.num_device != 1 or args.dynamic or args.chunk_length:
        raise ValueError("QSA score export supports single-device static batch-1 prefill")
    if args.quantize not in ("auto", "bf16", "f32") or config.indexer_kv_heads != 1:
        raise ValueError("QSA score export supports BF16 or F32 and one indexer KV head")
    if args.quantize == "auto":
        args.quantize = "bf16"


class QsaScores(nn.Module):

    def __init__(self, config, layer, loader):
        super().__init__()
        prefix = f"model.language_model.layers.{layer}.self_attn.indexer."
        self.heads = config.indexer_n_heads
        self.dim = config.indexer_head_dim
        self.group = config.indexer_compress_ratio
        self.eps = config.rms_norm_eps
        fused = torch.from_numpy(loader.read(prefix + "index_qk_proj.weight"))
        if fused.shape != ((self.heads + 1) * self.dim, config.hidden_size):
            raise ValueError(f"Unexpected {prefix}index_qk_proj.weight shape {fused.shape}")
        # Separate constants keep lowered matmuls independent of fused-weight slice folding.
        q, k = fused.split([self.heads * self.dim, self.dim], dim=0)
        self.register_buffer("q_weight", q.clone())
        self.register_buffer("k_weight", k.clone())
        for side in ("q", "k"):
            norm = torch.from_numpy(loader.read(prefix + side + "_layernorm.weight"))
            if norm.shape != (self.dim, ):
                raise ValueError(f"Unexpected {prefix}{side}_layernorm.weight shape {norm.shape}")
            self.register_buffer(side + "_scale", 1 + norm)

    def norm_rope(self, x, scale, cos, sin):
        x = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)) * scale
        width = cos.shape[-1]
        a, b = x[..., :width].chunk(2, dim=-1)
        rotated = x[..., :width] * cos + torch.cat((-b, a), dim=-1) * sin
        return torch.cat((rotated, x[..., width:]), dim=-1) if width < self.dim else rotated

    def forward(self, hidden, cos, sin):
        length = hidden.shape[1]
        q = F.linear(hidden, self.q_weight).reshape(1, length, self.heads, self.dim)
        q = self.norm_rope(q, self.q_scale, cos.unsqueeze(2), sin.unsqueeze(2))
        k = F.linear(hidden, self.k_weight)
        k = F.pad(k, (0, 0, 0, (-length) % self.group)).reshape(1, -1, self.group, self.dim)
        k = self.norm_rope(k.mean(2), self.k_scale, cos[:, ::self.group], sin[:, ::self.group])
        scores = (q.flatten(1, 2) @ k.transpose(1, 2)).reshape(1, length, self.heads, -1)
        return scores.relu().sum(2) * self.dim**-0.5


class Qwen4QsaConverter:

    def __init__(self, args, config, loader):
        self.args = args
        self.config = config.text_config
        self.loader = loader

    def run(self):
        args, config = self.args, self.config
        name = f"qsa_scores_{args.qsa_score_layer}"
        directory = Path(args.out_dir) / name
        directory.mkdir(parents=True, exist_ok=True)
        net = QsaScores(config, args.qsa_score_layer, self.loader).eval()
        fraction = config.get("rope_parameters", {}).get("partial_rotary_factor")
        if fraction is None:
            fraction = config.partial_rotary_factor
        width = int(config.head_dim * fraction)
        if width <= 0 or width % 2 or width > net.dim:
            raise ValueError(f"Invalid indexer rotary width {width}")
        hidden = torch.zeros(1, args.seq_length, config.hidden_size)
        cos = torch.ones(1, args.seq_length, width)
        with torch.no_grad():
            torch.onnx.export(net, (hidden, cos, torch.zeros_like(cos)),
                              str(directory / (name + ".onnx")),
                              opset_version=17,
                              dynamo=False,
                              input_names=["hidden", "cos", "sin"],
                              output_names=["scores"])
        subprocess.run([
            "model_transform.py", "--model_name", name, "--model_def", name + ".onnx", "--mlir",
            name + ".mlir"
        ],
                       check=True,
                       cwd=directory)
        if not args.only_mlir:
            cmd = [
                "model_deploy.py", "--mlir", name + ".mlir", "--chip", args.chip, "--quantize",
                args.quantize.upper(), "--model", name + ".bmodel"
            ]
            if args.num_core:
                cmd.extend(["--num_core", str(args.num_core)])
            if args.gen_test_input:
                cmd.append("--gen_test_input")
            subprocess.run(cmd, check=True, cwd=directory)
