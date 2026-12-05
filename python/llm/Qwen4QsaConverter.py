"""Qwen4 MoE QSA scores or physical KV indices for one unpadded prefill sequence.

Inputs are hidden states and the position-specific partial rotary cos/sin values.
The indexer masks incomplete groups per query and appends the causal tail.
"""
from pathlib import Path
import subprocess

import torch
from torch import nn
from torch.nn import functional as F
from utils.mlir_parser import MlirParser


def validate_qsa_options(args, config):
    if getattr(args, 'qwen4_offline_layout', None):
        if (args.chip != 'cv84x6' or args.num_device != 1 or args.batch != 1 or args.dynamic
                or args.quantize not in ('auto', 'bf16') or args.qwen4_precision or args.only_mlir
                or not 1 <= (args.chunk_length or 8) <= args.seq_length):
            raise ValueError('The offline Qwen4 package requires static batch one, BF16 and a valid prefill tile')
        args.quantize = 'bf16'
        return
    if getattr(args, 'qwen4_vision_stage', None) is not None:
        if (args.chip != 'cv84x6' or args.num_device != 1 or args.batch != 1 or args.dynamic
                or args.quantize not in ('auto', 'bf16') or args.qwen4_precision):
            raise ValueError('Qwen4 vision requires static batch one and BF16 on a single CV84X6')
        args.quantize = 'bf16'
        return
    trunk = getattr(args, 'qwen4_trunk_layer', None)
    experts = getattr(args, 'qwen4_experts_layer', None)
    if trunk is not None or experts is not None:
        layer = trunk if trunk is not None else experts
        if not 0 <= layer < len(config.layer_types):
            raise ValueError("Invalid Qwen4 decoder layer")
        if args.chip != 'cv84x6' or args.batch != 1 or args.num_device != 1 or args.dynamic:
            raise ValueError("Qwen4 trunk export requires static batch one on a single CV84X6")
        if args.quantize not in ('auto', 'bf16') or not 0 <= args.chunk_length <= args.seq_length:
            raise ValueError("Qwen4 trunk export requires BF16 activations and a tile within capacity")
        if experts is not None and args.qwen4_precision:
            raise ValueError("The routed expert bank always uses W4/128")
        args.quantize = 'bf16'
        args.qwen4_precision = args.qwen4_precision or 'native-dense'
        return
    if getattr(args, 'qwen4_precision', None):
        raise ValueError("--qwen4_precision requires --qwen4_trunk_layer")
    layer = next((item
                  for item in (args.qsa_index_layer, args.qsa_score_layer, args.qsa_attention_layer)
                  if item is not None), None)
    if layer is None:
        raise ValueError("Select --qwen4_offline_layout for a complete Qwen4 volume or a layer for a staged export.")
    if not 0 <= layer < len(config.layer_types) or config.layer_types[layer] != "full_attention":
        raise ValueError("QSA export must index a full_attention layer")
    if args.batch != 1 or args.num_device != 1 or args.dynamic or (
            args.chunk_length and args.qsa_attention_layer is None):
        raise ValueError("QSA export requires a single device and static batch 1; "
                         "only split attention accepts a query tile length")
    if not 0 <= args.chunk_length <= args.seq_length:
        raise ValueError("Split attention query tile length must fit the sequence capacity")
    if args.quantize not in ("auto", "bf16", "f32") or config.indexer_kv_heads != 1:
        raise ValueError("QSA export supports BF16 or F32 and one indexer KV head")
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


class QsaIndexer(nn.Module):
    """Physical KV indices for one dense prefix, with -1 for unused slots."""

    def __init__(self, scores, config, length):
        super().__init__()
        self.scores = scores
        self.group = config.indexer_compress_ratio
        self.budget = config.indexer_budget
        groups = (length + self.group - 1) // self.group
        self.k = min(self.budget // self.group, groups)
        if self.k < 1:
            raise ValueError("The indexer budget must fit at least one compression group")
        counts = torch.arange(1, length + 1).unsqueeze(1)
        complete = counts // self.group
        self.register_buffer("visible", torch.arange(groups) < complete)
        self.register_buffer("kept", (torch.arange(self.k) < complete).unsqueeze(-1))
        self.register_buffer("offsets", torch.arange(self.group, dtype=torch.int32))
        tail = complete * self.group + torch.arange(self.group - 1)
        self.register_buffer("tail", torch.where(tail < counts, tail, -1).int().unsqueeze(0))

    def forward(self, hidden, cos, sin):
        scores = self.scores(hidden, cos, sin)
        # QSA sums ReLUs, so every visible group outranks a masked -1.
        scores = torch.where(self.visible, scores, -1.)
        if torch.onnx.is_in_onnx_export():
            # ONNX TopK specifies the lower axis index as the tie breaker.
            groups = scores.topk(self.k, dim=-1, sorted=True).indices
        else:
            groups = scores.argsort(dim=-1, descending=True, stable=True)[..., :self.k]
        tokens = groups.int().unsqueeze(-1) * self.group + self.offsets
        tokens = torch.where(self.kept, tokens, -1).flatten(-2)
        if self.k * self.group < self.budget:
            tokens = F.pad(tokens, (0, self.budget - self.k * self.group), value=-1)
        return torch.cat((tokens, self.tail), dim=-1)


class Qwen4QsaConverter:

    def __init__(self, args, config, loader):
        self.args = args
        self.config = config.text_config
        self.vision_config = getattr(config, 'vision_config', None)
        self.full_config = config
        self.loader = loader

    def run(self):
        args, config = self.args, self.config
        if getattr(args, 'qwen4_offline_layout', None):
            from llm.Qwen4Volume import build_volume
            return build_volume(args, self.full_config, self.loader)
        if getattr(args, 'qwen4_vision_stage', None) is not None:
            from llm.Qwen4Vision import export_vision_stage
            c = self.vision_config
            if c is None or any(n <= 0 or n % (c.patch_size * c.spatial_merge_size)
                                for n in args.max_shape):
                raise ValueError('Provide a Qwen4 vision config and an image shape aligned to the merge grid')
            grid = tuple(n // c.patch_size for n in reversed(args.max_shape))
            return export_vision_stage(c, self.loader, args.qwen4_vision_stage, grid, args.out_dir,
                                       args.num_core or 4, args.only_mlir)
        if getattr(args, 'qwen4_trunk_layer', None) is not None:
            from llm.Qwen4Trunk import export_dense
            return export_dense(args, config, self.loader)
        if getattr(args, 'qwen4_experts_layer', None) is not None:
            from llm.Qwen4RoutedExperts import export_experts
            return export_experts(args, config, self.loader)
        indexer = args.qsa_index_layer is not None
        layer = args.qsa_index_layer if indexer else args.qsa_score_layer
        name = f"qsa_index_{layer}" if indexer else f"qsa_scores_{layer}"
        directory = Path(args.out_dir) / name
        fraction = config.get("rope_parameters", {}).get("partial_rotary_factor")
        if fraction is None:
            fraction = config.partial_rotary_factor
        width = int(config.head_dim * fraction)
        if args.qsa_attention_layer is not None:
            from llm.Qwen4SplitAttention import export_split_attention
            if width <= 0 or width % 2 or width > config.head_dim:
                raise ValueError(f"Invalid attention rotary width {width}")
            return export_split_attention(args, config, self.loader, width)
        directory.mkdir(parents=True, exist_ok=True)
        net = QsaScores(config, layer, self.loader).eval()
        if width <= 0 or width % 2 or width > net.dim:
            raise ValueError(f"Invalid indexer rotary width {width}")
        if indexer:
            net = QsaIndexer(net, config, args.seq_length).eval()
        hidden = torch.zeros(1, args.seq_length, config.hidden_size)
        cos = torch.ones(1, args.seq_length, width)
        with torch.no_grad():
            torch.onnx.export(net, (hidden, cos, torch.zeros_like(cos)),
                              str(directory / (name + ".onnx")),
                              opset_version=17,
                              dynamo=False,
                              input_names=["hidden", "cos", "sin"],
                              output_names=["kv_indices" if indexer else "scores"])
        subprocess.run([
            "model_transform.py", "--model_name", name, "--model_def", name + ".onnx", "--mlir",
            name + ".mlir"
        ],
                       check=True,
                       cwd=directory)
        cmd = [
            "model_deploy.py", "--mlir", name + ".mlir", "--chip", args.chip, "--quantize",
            args.quantize.upper(), "--model", name + ".bmodel"
        ]
        if indexer and args.quantize == "bf16":
            # The importer represents index arithmetic as floats. BF16 rounds token 257
            # to 256. Preserve the selection side in F32, including for --only_mlir users.
            table = directory / "selection_precision.txt"
            ops = MlirParser(str(directory / (name + ".mlir"))).ops
            selection = set()
            for op in ops:
                if op.type in ("top.Where", "top.TopK", "top.Arg") or selection.intersection(
                        op.opds):
                    selection.update(op.outputs)
            table.write_text("".join(f"{output} F32\n" for output in sorted(selection)))
            cmd.extend(["--quantize_table", table.name])
        if args.only_mlir:
            return
        if args.num_core:
            cmd.extend(["--num_core", str(args.num_core)])
        if args.gen_test_input:
            cmd.append("--gen_test_input")
        subprocess.run(cmd, check=True, cwd=directory)
