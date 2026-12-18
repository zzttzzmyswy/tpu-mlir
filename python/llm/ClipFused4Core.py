"""Static CV84X6 dual-tower CLIP / SigLIP 2 compiler with shared multi-batch weights.

Supports all three major open-source dual-tower families in one unified exporter:
  - SigLIP / SigLIP 2 (`google/siglip2-base-patch16-224`, `google/siglip2-so400m-patch14-384`)
  - Chinese-CLIP (`OFA-Sys/chinese-clip-vit-base-patch16`)
  - OpenAI CLIP (`openai/clip-vit-large-patch14`, `openai/clip-vit-base-patch32`)

Run inside tpu-mlir:1.30.2-38 with a local, unmodified HuggingFace checkpoint:
    python3 -m llm.ClipFused4Core CHECKPOINT OUTPUT --num_core 4 --workers 4

Design invariants:
  - Native BF16 throughout (zero precision downgrade / no W8/W4 requantization).
  - Zero dynamic subnets: all stages have dynamic=0, addr_mode=2, host_mem=0.
  - Batch-First [B, S, C] layout + native top.FAttentionOp for 4-core balance.
  - 100% shared weights across multi-batch stages (B=1, 4, 8) via model_tool --combine.
  - Lossless external EMBF v1 BF16 token embedding table (embed_bf16.bin) to keep
    large vocabularies (e.g. SigLIP 2's 256K Gemma vocab) out of NPU ION.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

if __package__:
    from . import cv84x6 as cv
    from . import cv84x6_bmodel as bm
else:
    import cv84x6 as cv
    import cv84x6_bmodel as bm

DEFAULT_BATCHES = (1, 4, 8)
EMBF_MAGIC = 0x46424D45  # "EMBF" little-endian (native/src/cv84x6_embed_table.h)


@dataclass(frozen=True)
class ClipSpec:
    family: str  # "siglip" | "chinese_clip" | "clip"
    hf_model_type: str
    embed_dim: int
    # Vision tower
    image_size: int
    patch_size: int
    v_hidden: int
    v_inter: int
    v_layers: int
    v_heads: int
    v_ln_eps: float
    v_act: str  # "gelu_pytorch_tanh" | "quick_gelu" | "gelu"
    v_has_cls: bool
    v_has_ln_pre: bool
    v_has_conv_bias: bool
    v_pool: str  # "map" | "cls_ln_proj"
    # Image preprocessing
    resample: str  # "bilinear" | "bicubic"
    do_center_crop: bool
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]
    # Text tower
    vocab_size: int
    t_hidden: int
    t_inter: int
    t_layers: int
    t_heads: int
    t_ln_eps: float
    t_act: str
    t_max_pos: int
    t_seq_len: int
    t_norm_style: str  # "pre_ln" | "post_ln"
    t_mask_mode: str  # "none" | "bidirectional" | "causal"
    t_pool: str  # "last_head" | "cls_proj" | "eos_ln_proj"
    pad_token_id: int
    eos_token_id: int | None
    bos_token_id: int | None
    pad_to_max_length: bool
    add_eos_token: bool
    # Scoring
    scoring: str  # "sigmoid" | "softmax"

    @property
    def grid(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        return self.grid * self.grid

    @property
    def v_seq_len(self) -> int:
        return self.num_patches + (1 if self.v_has_cls else 0)

    @property
    def v_head_dim(self) -> int:
        return self.v_hidden // self.v_heads

    @property
    def t_head_dim(self) -> int:
        return self.t_hidden // self.t_heads

    @property
    def t_has_mask(self) -> bool:
        return self.t_mask_mode != "none"

    @property
    def t_has_pool_indices(self) -> bool:
        return self.t_pool == "eos_ln_proj"


def _parse_resample(val) -> str:
    # PIL.Image.Resampling: 2=BILINEAR, 3=BICUBIC
    if val in (2, "bilinear", "BILINEAR"):
        return "bilinear"
    if val in (3, "bicubic", "BICUBIC"):
        return "bicubic"
    raise ValueError(f"Unsupported preprocessor resample mode: {val!r}")


def parse_clip_config(
    cfg: dict,
    preproc: dict | None = None,
    *,
    text_len: int | None = None,
) -> ClipSpec:
    """Normalize HF config.json + preprocessor_config.json into a ClipSpec."""
    mtype = str(cfg.get("model_type", "")).lower()
    pre = preproc or {}
    vc = cfg.get("vision_config") or {}
    tc = cfg.get("text_config") or {}

    if mtype in ("siglip", "siglip2"):
        image_size = int(vc.get("image_size", 224))
        patch_size = int(vc.get("patch_size", 16))
        v_hidden = int(vc.get("hidden_size", 768))
        v_inter = int(vc.get("intermediate_size", 3072))
        v_layers = int(vc.get("num_hidden_layers", 12))
        v_heads = int(vc.get("num_attention_heads", 12))
        v_ln_eps = float(vc.get("layer_norm_eps", 1e-6))
        v_act = str(vc.get("hidden_act", "gelu_pytorch_tanh"))

        t_hidden = int(tc.get("hidden_size", v_hidden))
        t_inter = int(tc.get("intermediate_size", v_inter))
        t_layers = int(tc.get("num_hidden_layers", v_layers))
        t_heads = int(tc.get("num_attention_heads", v_heads))
        t_ln_eps = float(tc.get("layer_norm_eps", 1e-6))
        t_act = str(tc.get("hidden_act", "gelu_pytorch_tanh"))
        t_max_pos = int(tc.get("max_position_embeddings", 64))
        vocab_size = int(tc.get("vocab_size", 32000))
        embed_dim = int(tc.get("projection_size", t_hidden))
        seq = t_max_pos if text_len is None else int(text_len)
        if seq <= 0 or seq > t_max_pos:
            raise ValueError(f"text_len {seq} out of range (1..{t_max_pos})")
        if embed_dim != v_hidden:
            raise ValueError(f"SigLIP vision hidden {v_hidden} != text projection {embed_dim}")
        mean = tuple(float(x) for x in pre.get("image_mean", (0.5, 0.5, 0.5)))
        std = tuple(float(x) for x in pre.get("image_std", (0.5, 0.5, 0.5)))
        resample = _parse_resample(pre.get("resample", 2))
        do_crop = bool(pre.get("do_center_crop", False))
        # SigLIP 2 uses Gemma tokenizer (pad=0, eos=1); SigLIP v1 uses SP (pad=1, eos=1)
        pad_id = 0 if vocab_size >= 256000 else int(tc.get("pad_token_id", 1))
        eos_id = 1 if vocab_size >= 256000 else int(tc.get("eos_token_id", 1))
        spec = ClipSpec(
            family="siglip",
            hf_model_type=mtype,
            embed_dim=embed_dim,
            image_size=image_size,
            patch_size=patch_size,
            v_hidden=v_hidden,
            v_inter=v_inter,
            v_layers=v_layers,
            v_heads=v_heads,
            v_ln_eps=v_ln_eps,
            v_act=v_act,
            v_has_cls=False,
            v_has_ln_pre=False,
            v_has_conv_bias=True,
            v_pool="map",
            resample=resample,
            do_center_crop=do_crop,
            image_mean=mean,
            image_std=std,
            vocab_size=vocab_size,
            t_hidden=t_hidden,
            t_inter=t_inter,
            t_layers=t_layers,
            t_heads=t_heads,
            t_ln_eps=t_ln_eps,
            t_act=t_act,
            t_max_pos=t_max_pos,
            t_seq_len=seq,
            t_norm_style="pre_ln",
            t_mask_mode="none",
            t_pool="last_head",
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            bos_token_id=None,
            pad_to_max_length=True,
            add_eos_token=True,
            scoring="sigmoid",
        )
    elif mtype == "chinese_clip":
        embed_dim = int(cfg.get("projection_dim", 512))
        image_size = int(vc.get("image_size", 224))
        patch_size = int(vc.get("patch_size", 16))
        v_hidden = int(vc.get("hidden_size", 768))
        v_inter = int(vc.get("intermediate_size", 3072))
        v_layers = int(vc.get("num_hidden_layers", 12))
        v_heads = int(vc.get("num_attention_heads", 12))
        v_ln_eps = float(vc.get("layer_norm_eps", 1e-5))
        v_act = str(vc.get("hidden_act", "quick_gelu"))

        t_hidden = int(tc.get("hidden_size", 768))
        t_inter = int(tc.get("intermediate_size", 3072))
        t_layers = int(tc.get("num_hidden_layers", 12))
        t_heads = int(tc.get("num_attention_heads", 12))
        t_ln_eps = float(tc.get("layer_norm_eps", 1e-12))
        t_act = str(tc.get("hidden_act", "gelu"))
        t_max_pos = int(tc.get("max_position_embeddings", 512))
        vocab_size = int(tc.get("vocab_size", 21128))
        seq = 64 if text_len is None else int(text_len)
        if seq <= 0 or seq > t_max_pos:
            raise ValueError(f"text_len {seq} out of range (1..{t_max_pos})")
        mean = tuple(float(x) for x in pre.get("image_mean", (0.48145466, 0.4578275, 0.40821073)))
        std = tuple(float(x) for x in pre.get("image_std", (0.26862954, 0.26130258, 0.27577711)))
        resample = _parse_resample(pre.get("resample", 3))
        do_crop = bool(pre.get("do_center_crop", False))
        spec = ClipSpec(
            family="chinese_clip",
            hf_model_type=mtype,
            embed_dim=embed_dim,
            image_size=image_size,
            patch_size=patch_size,
            v_hidden=v_hidden,
            v_inter=v_inter,
            v_layers=v_layers,
            v_heads=v_heads,
            v_ln_eps=v_ln_eps,
            v_act=v_act,
            v_has_cls=True,
            v_has_ln_pre=True,
            v_has_conv_bias=False,
            v_pool="cls_ln_proj",
            resample=resample,
            do_center_crop=do_crop,
            image_mean=mean,
            image_std=std,
            vocab_size=vocab_size,
            t_hidden=t_hidden,
            t_inter=t_inter,
            t_layers=t_layers,
            t_heads=t_heads,
            t_ln_eps=t_ln_eps,
            t_act=t_act,
            t_max_pos=t_max_pos,
            t_seq_len=seq,
            t_norm_style="post_ln",
            t_mask_mode="bidirectional",
            t_pool="cls_proj",
            pad_token_id=int(tc.get("pad_token_id", 0)),
            eos_token_id=102,  # BERT [SEP]
            bos_token_id=101,  # BERT [CLS]
            pad_to_max_length=False,
            add_eos_token=False,
            scoring="softmax",
        )
    elif mtype == "clip":
        embed_dim = int(cfg.get("projection_dim", 512))
        image_size = int(vc.get("image_size", 224))
        patch_size = int(vc.get("patch_size", 32))
        v_hidden = int(vc.get("hidden_size", 768))
        v_inter = int(vc.get("intermediate_size", 3072))
        v_layers = int(vc.get("num_hidden_layers", 12))
        v_heads = int(vc.get("num_attention_heads", 12))
        v_ln_eps = float(vc.get("layer_norm_eps", 1e-5))
        v_act = str(vc.get("hidden_act", "quick_gelu"))

        t_hidden = int(tc.get("hidden_size", 512))
        t_inter = int(tc.get("intermediate_size", 2048))
        t_layers = int(tc.get("num_hidden_layers", 12))
        t_heads = int(tc.get("num_attention_heads", 8))
        t_ln_eps = float(tc.get("layer_norm_eps", 1e-5))
        t_act = str(tc.get("hidden_act", "quick_gelu"))
        t_max_pos = int(tc.get("max_position_embeddings", 77))
        vocab_size = int(tc.get("vocab_size", 49408))
        seq = t_max_pos if text_len is None else int(text_len)
        if seq <= 0 or seq > t_max_pos:
            raise ValueError(f"text_len {seq} out of range (1..{t_max_pos})")
        mean = tuple(float(x) for x in pre.get("image_mean", (0.48145466, 0.4578275, 0.40821073)))
        std = tuple(float(x) for x in pre.get("image_std", (0.26862954, 0.26130258, 0.27577711)))
        resample = _parse_resample(pre.get("resample", 3))
        do_crop = bool(pre.get("do_center_crop", True))
        spec = ClipSpec(
            family="clip",
            hf_model_type=mtype,
            embed_dim=embed_dim,
            image_size=image_size,
            patch_size=patch_size,
            v_hidden=v_hidden,
            v_inter=v_inter,
            v_layers=v_layers,
            v_heads=v_heads,
            v_ln_eps=v_ln_eps,
            v_act=v_act,
            v_has_cls=True,
            v_has_ln_pre=True,
            v_has_conv_bias=False,
            v_pool="cls_ln_proj",
            resample=resample,
            do_center_crop=do_crop,
            image_mean=mean,
            image_std=std,
            vocab_size=vocab_size,
            t_hidden=t_hidden,
            t_inter=t_inter,
            t_layers=t_layers,
            t_heads=t_heads,
            t_ln_eps=t_ln_eps,
            t_act=t_act,
            t_max_pos=t_max_pos,
            t_seq_len=seq,
            t_norm_style="pre_ln",
            t_mask_mode="causal",
            t_pool="eos_ln_proj",
            pad_token_id=49407,
            eos_token_id=49407,
            bos_token_id=49406,
            pad_to_max_length=False,
            add_eos_token=False,
            scoring="softmax",
        )
    else:
        raise ValueError(f"Unsupported CLIP/SigLIP model_type: {mtype!r}")

    if spec.image_size < spec.patch_size:
        raise ValueError(f"image_size {spec.image_size} smaller than patch_size {spec.patch_size}")
    if spec.v_hidden % spec.v_heads != 0 or spec.t_hidden % spec.t_heads != 0:
        raise ValueError("hidden_size must be divisible by num_attention_heads")
    return spec


class CheckpointWeights:
    """Unified read-only loader for HF .safetensors and pytorch_model.bin checkpoints."""

    def __init__(self, checkpoint_dir: Path):
        self.root = Path(checkpoint_dir)
        sf_files = sorted(self.root.glob("*.safetensors"))
        self._sf_handles = []
        self._sf_map: dict[str, object] = {}
        self._pt: dict | None = None
        if sf_files:
            from safetensors import safe_open

            for path in sf_files:
                handle = safe_open(str(path), framework="pt", device="cpu")
                self._sf_handles.append(handle)
                for key in handle.keys():
                    self._sf_map[key] = handle
        else:
            pt_path = self.root / "pytorch_model.bin"
            if not pt_path.is_file():
                raise FileNotFoundError(f"No .safetensors or pytorch_model.bin in {self.root}")
            import torch

            self._pt = torch.load(str(pt_path), map_location="cpu", weights_only=True)

    def has(self, key: str) -> bool:
        if self._pt is not None:
            return key in self._pt
        return key in self._sf_map

    def tensor(self, key: str):
        if self._pt is not None:
            return self._pt[key]
        return self._sf_map[key].get_tensor(key)

    def f32(self, key: str) -> np.ndarray:
        return np.ascontiguousarray(self.tensor(key).float().numpy(), dtype=np.float32)

    def linear_w(self, key: str) -> np.ndarray:
        """Return transposed [in_features, out_features] float32 weight for top.MatMulOp."""
        return np.ascontiguousarray(self.f32(key).T, dtype=np.float32)

    def bf16_u16(self, key: str) -> np.ndarray:
        """Exact IEEE-754 round-to-nearest-even BF16 payload as uint16."""
        import torch

        t = self.tensor(key)
        if t.dtype != torch.bfloat16:
            t = t.float().to(torch.bfloat16)
        return np.ascontiguousarray(t.contiguous().view(torch.uint16).numpy(), dtype=np.uint16)


def export_embf_v1(bf16_u16: np.ndarray, dst: Path, vocab: int, hidden: int) -> Path:
    """Write lossless EMBF v1 BF16 table matching cv84x6_embed_table.h."""
    arr = np.ascontiguousarray(bf16_u16, dtype=np.uint16)
    if arr.shape != (vocab, hidden):
        raise ValueError(f"Expected token table {(vocab, hidden)}, got {arr.shape}")
    header = struct.pack(
        "<16I",
        EMBF_MAGIC,
        1,
        vocab,
        hidden,
        0,
        hidden * 2,
        64,
        0, 0, 0, 0, 0, 0, 0, 0, 0,
    )
    with dst.open("wb") as f:
        f.write(header)
        arr.tofile(f)
    expected_bytes = 64 + vocab * hidden * 2
    if dst.stat().st_size != expected_bytes:
        raise RuntimeError(f"EMBF v1 size mismatch: {dst.stat().st_size} != {expected_bytes}")
    return dst


def token_embedding_key(spec: ClipSpec) -> str:
    if spec.family == "chinese_clip":
        return "text_model.embeddings.word_embeddings.weight"
    return "text_model.embeddings.token_embedding.weight"


def _mlir_env():
    from mlir.ir import Location, StringAttr
    import mlir.dialects.top as top
    from transform.MLIRImporter import MLIRImporter, Platform

    return Location, StringAttr, top, MLIRImporter, Platform


def _emit_act(m, top, StringAttr, loc, x, shape, act_name: str, op_name: str):
    t, ip = m.get_tensor_type, m.insert_point
    if act_name == "gelu_pytorch_tanh":
        return top.GELUOp(
            t(shape), x, approx_mode=StringAttr.get("tanh"), loc=loc(op_name), ip=ip
        ).output
    if act_name == "quick_gelu":
        return top.SwishOp(t(shape), x, beta=1.702, loc=loc(op_name), ip=ip).output
    if act_name == "gelu":
        return top.GELUOp(t(shape), x, loc=loc(op_name), ip=ip).output
    raise ValueError(f"Unsupported activation: {act_name!r}")


def _broadcast_token_row(m, top, loc, ref_3d, weight_1x1xc, batch: int, hidden: int, prefix: str):
    """Broadcast a [1, 1, C] constant weight to [B, 1, C] without weight-folding B.

    Using a runtime zero slice from ref_3d prevents tpuc-opt --weight-fold from
    materializing a batch-sized constant, preserving identical CoeffMem hashes
    across B=1, 4, 8 for 100% weight sharing in model_tool --combine.
    """
    t, ip = m.get_tensor_type, m.insert_point
    z0 = top.SliceOp(
        t([batch, 1, hidden]), ref_3d, m.none_op, m.none_op, m.none_op,
        offset=[0, 0, 0], steps=[1, 1, 1], ends=[batch, 1, hidden],
        loc=loc(f"{prefix}_z0"), ip=ip,
    ).output
    z0 = top.MulConstOp(
        t([batch, 1, hidden]), z0, const_val=0.0, loc=loc(f"{prefix}_zm"), ip=ip
    ).output
    return top.AddOp(
        t([batch, 1, hidden]), [z0, weight_1x1xc], loc=loc(f"{prefix}_add"), ip=ip
    ).output


def emit_vision_mlir(reader: CheckpointWeights, spec: ClipSpec, folder: Path, batch: int) -> Path:
    """Emit Batch-First static Top MLIR + weights.npz for the vision tower."""
    Location, StringAttr, top, MLIRImporter, Platform = _mlir_env()
    B = int(batch)
    C, P, G, N, S = spec.v_hidden, spec.patch_size, spec.grid, spec.num_patches, spec.v_seq_len
    H, D, I, L = spec.v_heads, spec.v_head_dim, spec.v_inter, spec.v_layers

    npz: dict[str, np.ndarray] = {}

    def add_w(name: str, arr: np.ndarray) -> np.ndarray:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        npz[name] = a
        return a

    with MLIRImporter(
        [[B, 3, spec.image_size, spec.image_size]],
        [[B, spec.embed_dim]],
        "vision_encoder",
        Platform.LLM,
        ["F32"],
        weight_file="weights.npz",
    ) as m:
        loc = lambda n: Location.fused([Location.name(n)], context=m.ctx)
        t, ip = m.get_tensor_type, m.insert_point

        def W(name: str, arr: np.ndarray):
            a = add_w(name, arr)
            return m.create_weight_op(name, list(a.shape))

        def linear(x, w_key: str, b_key: str | None, out_shape: list[int], op_name: str):
            w_op = W(op_name + ".w", reader.linear_w(w_key))
            b_op = W(op_name + ".b", reader.f32(b_key)) if b_key else m.none_op
            return top.MatMulOp(t(out_shape), x, w_op, b_op, loc=loc(op_name), ip=ip).output

        ln_names: list[str] = []

        def ln(x, w_key: str, b_key: str, shape: list[int], axis: int, op_name: str):
            ln_names.append(op_name)
            return top.LayerNormOp(
                t(shape), x, W(op_name + ".w", reader.f32(w_key)),
                W(op_name + ".b", reader.f32(b_key)),
                normalized_shape=[shape[-1]], axis=axis, eps=spec.v_ln_eps,
                loc=loc(op_name), ip=ip,
            ).output

        inp = m.create_input_op(loc("pixel_values"), 0)
        conv_w = W("patch_conv.w", reader.f32("vision_model.embeddings.patch_embedding.weight"))
        conv_b = (
            W("patch_conv.b", reader.f32("vision_model.embeddings.patch_embedding.bias"))
            if spec.v_has_conv_bias
            else m.none_op
        )
        x = top.ConvOp(
            t([B, C, G, G]), inp, conv_w, conv_b,
            kernel_shape=[P, P], strides=[P, P], pads=[0, 0, 0, 0],
            loc=loc("patch_conv"), ip=ip,
        ).output
        x = top.ReshapeOp(t([B, C, N]), x, shape=[B, C, N], loc=loc("patch_flat"), ip=ip).output
        x = top.PermuteOp(t([B, N, C]), x, order=[0, 2, 1], loc=loc("patch_perm"), ip=ip).output

        if spec.v_has_cls:
            cls_w = W(
                "cls_token",
                reader.f32("vision_model.embeddings.class_embedding").reshape(1, 1, C),
            )
            cls_b = _broadcast_token_row(m, top, loc, x, cls_w, B, C, "cls")
            x = top.ConcatOp(t([B, S, C]), [cls_b, x], axis=1, loc=loc("cls_cat"), ip=ip).output

        pos_w = W(
            "pos_emb",
            reader.f32("vision_model.embeddings.position_embedding.weight").reshape(1, S, C),
        )
        x = top.AddOp(t([B, S, C]), [x, pos_w], loc=loc("pos_add"), ip=ip).output

        if spec.v_has_ln_pre:
            x = ln(
                x, "vision_model.pre_layrnorm.weight", "vision_model.pre_layrnorm.bias",
                [B, S, C], 2, "ln_pre",
            )

        # Flatten [B, S, C] -> [1, B*S, C] for all Linear/LN/MLP ops so core-parallel
        # splits MatMul weights identically across B=1, 4, 8 (100% weight sharing!).
        BS = B * S
        x = top.ReshapeOp(t([1, BS, C]), x, shape=[1, BS, C], loc=loc("v_flat_in"), ip=ip).output

        for i in range(L):
            kp = f"vision_model.encoder.layers.{i}"
            op = f"vL{i:02d}"
            h = ln(x, f"{kp}.layer_norm1.weight", f"{kp}.layer_norm1.bias", [1, BS, C], 2, f"{op}.ln1")
            q = linear(h, f"{kp}.self_attn.q_proj.weight", f"{kp}.self_attn.q_proj.bias", [1, BS, C], f"{op}.q")
            k = linear(h, f"{kp}.self_attn.k_proj.weight", f"{kp}.self_attn.k_proj.bias", [1, BS, C], f"{op}.k")
            v = linear(h, f"{kp}.self_attn.v_proj.weight", f"{kp}.self_attn.v_proj.bias", [1, BS, C], f"{op}.v")
            q4 = top.ReshapeOp(t([B, S, H, D]), q, shape=[B, S, H, D], loc=loc(f"{op}.qr"), ip=ip).output
            k4 = top.ReshapeOp(t([B, S, H, D]), k, shape=[B, S, H, D], loc=loc(f"{op}.kr"), ip=ip).output
            v4 = top.ReshapeOp(t([B, S, H, D]), v, shape=[B, S, H, D], loc=loc(f"{op}.vr"), ip=ip).output
            fa = top.FAttentionOp(
                t([B, S, C]), q4, k4, v4, m.none_op, m.none_op,
                scale=float(D ** -0.5), batch=B, q_head=H, kv_head=H, dim=D,
                mq=S, mk=S, keep_dims=False, loc=loc(f"{op}.fa"), ip=ip,
            ).output
            fa_f = top.ReshapeOp(t([1, BS, C]), fa, shape=[1, BS, C], loc=loc(f"{op}.faf"), ip=ip).output
            ao = linear(fa_f, f"{kp}.self_attn.out_proj.weight", f"{kp}.self_attn.out_proj.bias", [1, BS, C], f"{op}.o")
            x = top.AddOp(t([1, BS, C]), [x, ao], loc=loc(f"{op}.add1"), ip=ip).output

            h2 = ln(x, f"{kp}.layer_norm2.weight", f"{kp}.layer_norm2.bias", [1, BS, C], 2, f"{op}.ln2")
            fc1 = linear(h2, f"{kp}.mlp.fc1.weight", f"{kp}.mlp.fc1.bias", [1, BS, I], f"{op}.fc1")
            act = _emit_act(m, top, StringAttr, loc, fc1, [1, BS, I], spec.v_act, f"{op}.act")
            fc2 = linear(act, f"{kp}.mlp.fc2.weight", f"{kp}.mlp.fc2.bias", [1, BS, C], f"{op}.fc2")
            x = top.AddOp(t([1, BS, C]), [x, fc2], loc=loc(f"{op}.add2"), ip=ip).output

        if spec.v_pool == "cls_ln_proj":
            x3 = top.ReshapeOp(t([B, S, C]), x, shape=[B, S, C], loc=loc("v_unflat"), ip=ip).output
            cls_out = top.SliceOp(
                t([B, 1, C]), x3, m.none_op, m.none_op, m.none_op,
                offset=[0, 0, 0], steps=[1, 1, 1], ends=[B, 1, C],
                loc=loc("cls_slice"), ip=ip,
            ).output
            cls_f = top.ReshapeOp(t([1, B, C]), cls_out, shape=[1, B, C], loc=loc("cls_1bc"), ip=ip).output
            cls_ln = ln(
                cls_f, "vision_model.post_layernorm.weight", "vision_model.post_layernorm.bias",
                [1, B, C], 2, "ln_post",
            )
            out_f = linear(cls_ln, "visual_projection.weight", None, [1, B, spec.embed_dim], "image_embeds_f")
            out = top.ReshapeOp(t([B, spec.embed_dim]), out_f, shape=[B, spec.embed_dim], loc=loc("image_embeds"), ip=ip).output
        elif spec.v_pool == "map":
            x = ln(
                x, "vision_model.post_layernorm.weight", "vision_model.post_layernorm.bias",
                [1, BS, C], 2, "ln_post",
            )
            x3 = top.ReshapeOp(t([B, S, C]), x, shape=[B, S, C], loc=loc("v_unflat"), ip=ip).output
            probe_w = W("map.probe", reader.f32("vision_model.head.probe").reshape(1, 1, C))
            probe_b = _broadcast_token_row(m, top, loc, x3, probe_w, B, C, "map_probe")
            probe_f = top.ReshapeOp(t([1, B, C]), probe_b, shape=[1, B, C], loc=loc("map_pf"), ip=ip).output

            in_w = reader.f32("vision_model.head.attention.in_proj_weight")  # [3C, C]
            in_b = reader.f32("vision_model.head.attention.in_proj_bias")    # [3C]
            wq = W("map.q.w", in_w[0:C, :].T)
            wk = W("map.k.w", in_w[C:2*C, :].T)
            wv = W("map.v.w", in_w[2*C:3*C, :].T)
            bq = W("map.q.b", in_b[0:C])
            bk = W("map.k.b", in_b[C:2*C])
            bv = W("map.v.b", in_b[2*C:3*C])

            mq = top.MatMulOp(t([1, B, C]), probe_f, wq, bq, loc=loc("map.q"), ip=ip).output
            mk = top.MatMulOp(t([1, BS, C]), x, wk, bk, loc=loc("map.k"), ip=ip).output
            mv = top.MatMulOp(t([1, BS, C]), x, wv, bv, loc=loc("map.v"), ip=ip).output
            mq4 = top.ReshapeOp(t([B, 1, H, D]), mq, shape=[B, 1, H, D], loc=loc("map.qr"), ip=ip).output
            mk4 = top.ReshapeOp(t([B, S, H, D]), mk, shape=[B, S, H, D], loc=loc("map.kr"), ip=ip).output
            mv4 = top.ReshapeOp(t([B, S, H, D]), mv, shape=[B, S, H, D], loc=loc("map.vr"), ip=ip).output
            # Explicit 3D [B*H, 1, D] MatMul + Softmax + MatMul with pre-scaled Q for mq=1
            # MAP cross-attention. Keeps the pattern out of tpuc-opt's 4D FAttention fuser,
            # avoiding PPL multicore FAttention degradation when mq=1 < num_core.
            BH = B * H
            mq_p = top.PermuteOp(t([B, H, 1, D]), mq4, order=[0, 2, 1, 3], loc=loc("map.qp"), ip=ip).output
            mk_p = top.PermuteOp(t([B, H, D, S]), mk4, order=[0, 2, 3, 1], loc=loc("map.kp"), ip=ip).output
            mv_p = top.PermuteOp(t([B, H, S, D]), mv4, order=[0, 2, 1, 3], loc=loc("map.vp"), ip=ip).output
            mq_3d = top.ReshapeOp(t([BH, 1, D]), mq_p, shape=[BH, 1, D], loc=loc("map.q3"), ip=ip).output
            mk_3d = top.ReshapeOp(t([BH, D, S]), mk_p, shape=[BH, D, S], loc=loc("map.k3"), ip=ip).output
            mv_3d = top.ReshapeOp(t([BH, S, D]), mv_p, shape=[BH, S, D], loc=loc("map.v3"), ip=ip).output
            mq_sc = top.MulConstOp(
                t([BH, 1, D]), mq_3d, const_val=float(D ** -0.5), loc=loc("map.scale"), ip=ip
            ).output
            scores = top.MatMulOp(
                t([BH, 1, S]), mq_sc, mk_3d, m.none_op, loc=loc("map.qk"), ip=ip
            ).output
            probs = top.SoftmaxOp(
                t([BH, 1, S]), scores, axis=2, loc=loc("map.softmax"), ip=ip
            ).output
            ctx_3d = top.MatMulOp(
                t([BH, 1, D]), probs, mv_3d, m.none_op, loc=loc("map.pv"), ip=ip
            ).output
            ctx = top.ReshapeOp(t([B, H, 1, D]), ctx_3d, shape=[B, H, 1, D], loc=loc("map.c4"), ip=ip).output
            mfa = top.PermuteOp(t([B, 1, H, D]), ctx, order=[0, 2, 1, 3], loc=loc("map.outp"), ip=ip).output
            mfa_f = top.ReshapeOp(t([1, B, C]), mfa, shape=[1, B, C], loc=loc("map.faf"), ip=ip).output
            h = linear(
                mfa_f, "vision_model.head.attention.out_proj.weight",
                "vision_model.head.attention.out_proj.bias", [1, B, C], "map.o",
            )
            hln = ln(
                h, "vision_model.head.layernorm.weight", "vision_model.head.layernorm.bias",
                [1, B, C], 2, "map.ln",
            )
            mfc1 = linear(hln, "vision_model.head.mlp.fc1.weight", "vision_model.head.mlp.fc1.bias", [1, B, I], "map.fc1")
            mact = _emit_act(m, top, StringAttr, loc, mfc1, [1, B, I], spec.v_act, "map.act")
            mfc2 = linear(mact, "vision_model.head.mlp.fc2.weight", "vision_model.head.mlp.fc2.bias", [1, B, C], "map.fc2")
            out_f = top.AddOp(t([1, B, C]), [h, mfc2], loc=loc("image_embeds_f"), ip=ip).output
            out = top.ReshapeOp(t([B, C]), out_f, shape=[B, C], loc=loc("image_embeds"), ip=ip).output
        else:
            raise ValueError(f"Unsupported vision pooling: {spec.v_pool!r}")

        m.create_return_op([out])
        mlir_path = folder / "model.mlir"
        mlir_path.write_text(m.print_module())

    if spec.family == "siglip" and ln_names:
        # SigLIP 2 vision residual activations reach absmax ~680; ungrouped multi-core
        # global BF16 LayerNorm loses variance precision vs local FP32-accumulated LN.
        # Pinning only the vision LayerNorm ops to F32 keeps weight sharing 100% intact
        # and restores exact FP32 parity across 1/2/4 cores and all batch sizes.
        (folder / "qtable.txt").write_text("".join(f"{name} F32\n" for name in ln_names))

    np.savez(folder / "weights.npz", **npz)
    return mlir_path


def emit_text_mlir(reader: CheckpointWeights, spec: ClipSpec, folder: Path, batch: int) -> Path:
    """Emit Batch-First static Top MLIR + weights.npz for the text tower.

    Input 0 is inputs_embeds [B, S, C] (compiled with --quant_input so BModel takes BF16
    rows looked up from the external EMBF v1 table embed_bf16.bin).
    Optional Input 1: attention_mask [B, 1, S, S] (BF16, for chinese_clip and clip).
    Optional Input 2: pool_indices [B] (INT32, flat indices b*S + eos_pos for clip).
    """
    Location, StringAttr, top, MLIRImporter, Platform = _mlir_env()
    B, S = int(batch), spec.t_seq_len
    C, H, D, I, L = spec.t_hidden, spec.t_heads, spec.t_head_dim, spec.t_inter, spec.t_layers

    in_shapes = [[B, S, C]]
    in_types = ["F32"]
    if spec.t_has_mask:
        in_shapes.append([B, 1, S, S])
        in_types.append("F32")
    if spec.t_has_pool_indices:
        in_shapes.append([B])
        in_types.append("INT32")

    npz: dict[str, np.ndarray] = {}

    def add_w(name: str, arr: np.ndarray) -> np.ndarray:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        npz[name] = a
        return a

    with MLIRImporter(
        in_shapes, [[B, spec.embed_dim]], "text_encoder", Platform.LLM, in_types,
        weight_file="weights.npz",
    ) as m:
        loc = lambda n: Location.fused([Location.name(n)], context=m.ctx)
        t, ip = m.get_tensor_type, m.insert_point

        def W(name: str, arr: np.ndarray):
            a = add_w(name, arr)
            return m.create_weight_op(name, list(a.shape))

        def linear(x, w_key: str, b_key: str | None, out_shape: list[int], op_name: str):
            w_op = W(op_name + ".w", reader.linear_w(w_key))
            b_op = W(op_name + ".b", reader.f32(b_key)) if b_key else m.none_op
            return top.MatMulOp(t(out_shape), x, w_op, b_op, loc=loc(op_name), ip=ip).output

        def ln(x, w_key: str, b_key: str, shape: list[int], axis: int, op_name: str):
            return top.LayerNormOp(
                t(shape), x, W(op_name + ".w", reader.f32(w_key)),
                W(op_name + ".b", reader.f32(b_key)),
                normalized_shape=[shape[-1]], axis=axis, eps=spec.t_ln_eps,
                loc=loc(op_name), ip=ip,
            ).output

        idx = 0
        x = m.create_input_op(loc("inputs_embeds"), idx)
        idx += 1
        mask = m.none_op
        if spec.t_has_mask:
            mask = m.create_input_op(loc("attention_mask"), idx)
            idx += 1
        pool_indices = None
        if spec.t_has_pool_indices:
            pool_indices = m.create_input_op(loc("pool_indices"), idx)
            idx += 1

        # Positional (+ token_type_0 for BERT/Chinese-CLIP) embedding
        if spec.family == "chinese_clip":
            pos = reader.f32("text_model.embeddings.position_embeddings.weight")[:S, :]
            tt0 = reader.f32("text_model.embeddings.token_type_embeddings.weight")[0:1, :]
            pos = (pos + tt0).reshape(1, S, C)
        else:
            pos = reader.f32("text_model.embeddings.position_embedding.weight")[:S, :].reshape(1, S, C)
        x = top.AddOp(t([B, S, C]), [x, W("t_pos_emb", pos)], loc=loc("t_pos_add"), ip=ip).output

        if spec.t_norm_style == "post_ln":
            x = ln(
                x, "text_model.embeddings.LayerNorm.weight", "text_model.embeddings.LayerNorm.bias",
                [B, S, C], 2, "t_emb_ln",
            )

        # Flatten [B, S, C] -> [1, B*S, C] for all Linear/LN/MLP ops so core-parallel
        # splits MatMul weights identically across B=1, 4, 8 (100% weight sharing!).
        BS = B * S
        x = top.ReshapeOp(t([1, BS, C]), x, shape=[1, BS, C], loc=loc("t_flat_in"), ip=ip).output

        for i in range(L):
            op = f"tL{i:02d}"
            if spec.t_norm_style == "pre_ln":
                kp = f"text_model.encoder.layers.{i}"
                h = ln(x, f"{kp}.layer_norm1.weight", f"{kp}.layer_norm1.bias", [1, BS, C], 2, f"{op}.ln1")
                q = linear(h, f"{kp}.self_attn.q_proj.weight", f"{kp}.self_attn.q_proj.bias", [1, BS, C], f"{op}.q")
                k = linear(h, f"{kp}.self_attn.k_proj.weight", f"{kp}.self_attn.k_proj.bias", [1, BS, C], f"{op}.k")
                v = linear(h, f"{kp}.self_attn.v_proj.weight", f"{kp}.self_attn.v_proj.bias", [1, BS, C], f"{op}.v")
                q4 = top.ReshapeOp(t([B, S, H, D]), q, shape=[B, S, H, D], loc=loc(f"{op}.qr"), ip=ip).output
                k4 = top.ReshapeOp(t([B, S, H, D]), k, shape=[B, S, H, D], loc=loc(f"{op}.kr"), ip=ip).output
                v4 = top.ReshapeOp(t([B, S, H, D]), v, shape=[B, S, H, D], loc=loc(f"{op}.vr"), ip=ip).output
                fa = top.FAttentionOp(
                    t([B, S, C]), q4, k4, v4, mask, m.none_op,
                    scale=float(D ** -0.5), batch=B, q_head=H, kv_head=H, dim=D,
                    mq=S, mk=S, keep_dims=False, loc=loc(f"{op}.fa"), ip=ip,
                ).output
                fa_f = top.ReshapeOp(t([1, BS, C]), fa, shape=[1, BS, C], loc=loc(f"{op}.faf"), ip=ip).output
                ao = linear(fa_f, f"{kp}.self_attn.out_proj.weight", f"{kp}.self_attn.out_proj.bias", [1, BS, C], f"{op}.o")
                x = top.AddOp(t([1, BS, C]), [x, ao], loc=loc(f"{op}.add1"), ip=ip).output

                h2 = ln(x, f"{kp}.layer_norm2.weight", f"{kp}.layer_norm2.bias", [1, BS, C], 2, f"{op}.ln2")
                fc1 = linear(h2, f"{kp}.mlp.fc1.weight", f"{kp}.mlp.fc1.bias", [1, BS, I], f"{op}.fc1")
                act = _emit_act(m, top, StringAttr, loc, fc1, [1, BS, I], spec.t_act, f"{op}.act")
                fc2 = linear(act, f"{kp}.mlp.fc2.weight", f"{kp}.mlp.fc2.bias", [1, BS, C], f"{op}.fc2")
                x = top.AddOp(t([1, BS, C]), [x, fc2], loc=loc(f"{op}.add2"), ip=ip).output
            else:
                # BERT / RoBERTa Post-LN (Chinese-CLIP)
                kp = f"text_model.encoder.layer.{i}"
                q = linear(x, f"{kp}.attention.self.query.weight", f"{kp}.attention.self.query.bias", [1, BS, C], f"{op}.q")
                k = linear(x, f"{kp}.attention.self.key.weight", f"{kp}.attention.self.key.bias", [1, BS, C], f"{op}.k")
                v = linear(x, f"{kp}.attention.self.value.weight", f"{kp}.attention.self.value.bias", [1, BS, C], f"{op}.v")
                q4 = top.ReshapeOp(t([B, S, H, D]), q, shape=[B, S, H, D], loc=loc(f"{op}.qr"), ip=ip).output
                k4 = top.ReshapeOp(t([B, S, H, D]), k, shape=[B, S, H, D], loc=loc(f"{op}.kr"), ip=ip).output
                v4 = top.ReshapeOp(t([B, S, H, D]), v, shape=[B, S, H, D], loc=loc(f"{op}.vr"), ip=ip).output
                fa = top.FAttentionOp(
                    t([B, S, C]), q4, k4, v4, mask, m.none_op,
                    scale=float(D ** -0.5), batch=B, q_head=H, kv_head=H, dim=D,
                    mq=S, mk=S, keep_dims=False, loc=loc(f"{op}.fa"), ip=ip,
                ).output
                fa_f = top.ReshapeOp(t([1, BS, C]), fa, shape=[1, BS, C], loc=loc(f"{op}.faf"), ip=ip).output
                ao = linear(fa_f, f"{kp}.attention.output.dense.weight", f"{kp}.attention.output.dense.bias", [1, BS, C], f"{op}.o")
                x = top.AddOp(t([1, BS, C]), [x, ao], loc=loc(f"{op}.add1"), ip=ip).output
                x = ln(
                    x, f"{kp}.attention.output.LayerNorm.weight", f"{kp}.attention.output.LayerNorm.bias",
                    [1, BS, C], 2, f"{op}.ln1",
                )
                fc1 = linear(x, f"{kp}.intermediate.dense.weight", f"{kp}.intermediate.dense.bias", [1, BS, I], f"{op}.fc1")
                act = _emit_act(m, top, StringAttr, loc, fc1, [1, BS, I], spec.t_act, f"{op}.act")
                fc2 = linear(act, f"{kp}.output.dense.weight", f"{kp}.output.dense.bias", [1, BS, C], f"{op}.fc2")
                x = top.AddOp(t([1, BS, C]), [x, fc2], loc=loc(f"{op}.add2"), ip=ip).output
                x = ln(
                    x, f"{kp}.output.LayerNorm.weight", f"{kp}.output.LayerNorm.bias",
                    [1, BS, C], 2, f"{op}.ln2",
                )

        if spec.t_pool == "last_head":
            x3 = top.ReshapeOp(t([B, S, C]), x, shape=[B, S, C], loc=loc("t_unflat"), ip=ip).output
            last_tok = top.SliceOp(
                t([B, 1, C]), x3, m.none_op, m.none_op, m.none_op,
                offset=[0, S - 1, 0], steps=[1, 1, 1], ends=[B, S, C],
                loc=loc("t_last"), ip=ip,
            ).output
            last_f = top.ReshapeOp(t([1, B, C]), last_tok, shape=[1, B, C], loc=loc("t_last1bc"), ip=ip).output
            last_ln = ln(
                last_f, "text_model.final_layer_norm.weight", "text_model.final_layer_norm.bias",
                [1, B, C], 2, "t_final_ln",
            )
            out_f = linear(last_ln, "text_model.head.weight", "text_model.head.bias", [1, B, spec.embed_dim], "text_embeds_f")
            out = top.ReshapeOp(t([B, spec.embed_dim]), out_f, shape=[B, spec.embed_dim], loc=loc("text_embeds"), ip=ip).output
        elif spec.t_pool == "cls_proj":
            x3 = top.ReshapeOp(t([B, S, C]), x, shape=[B, S, C], loc=loc("t_unflat"), ip=ip).output
            cls_tok = top.SliceOp(
                t([B, 1, C]), x3, m.none_op, m.none_op, m.none_op,
                offset=[0, 0, 0], steps=[1, 1, 1], ends=[B, 1, C],
                loc=loc("t_cls"), ip=ip,
            ).output
            cls_f = top.ReshapeOp(t([1, B, C]), cls_tok, shape=[1, B, C], loc=loc("t_cls1bc"), ip=ip).output
            out_f = linear(cls_f, "text_projection.weight", None, [1, B, spec.embed_dim], "text_embeds_f")
            out = top.ReshapeOp(t([B, spec.embed_dim]), out_f, shape=[B, spec.embed_dim], loc=loc("text_embeds"), ip=ip).output
        elif spec.t_pool == "eos_ln_proj":
            flat = top.ReshapeOp(t([BS, C]), x, shape=[BS, C], loc=loc("t_flat"), ip=ip).output
            eos = top.GatherOp(t([B, C]), flat, pool_indices, axis=0, loc=loc("t_eos"), ip=ip).output
            eos_f = top.ReshapeOp(t([1, B, C]), eos, shape=[1, B, C], loc=loc("t_eos1bc"), ip=ip).output
            eos_ln = ln(
                eos_f, "text_model.final_layer_norm.weight", "text_model.final_layer_norm.bias",
                [1, B, C], 2, "t_final_ln",
            )
            out_f = linear(eos_ln, "text_projection.weight", None, [1, B, spec.embed_dim], "text_embeds_f")
            out = top.ReshapeOp(t([B, spec.embed_dim]), out_f, shape=[B, spec.embed_dim], loc=loc("text_embeds"), ip=ip).output
        else:
            raise ValueError(f"Unsupported text pooling: {spec.t_pool!r}")

        m.create_return_op([out])
        mlir_path = folder / "model.mlir"
        mlir_path.write_text(m.print_module())

    np.savez(folder / "weights.npz", **npz)
    return mlir_path


def deploy_part(folder: Path, quant: str, *, quant_input: bool) -> Path:
    """Compile one static stage MLIR into a CV84X6 IO_TAG BModel."""
    args = [
        "model_deploy.py",
        "--mlir", "model.mlir",
        "--chip", cv.resolve_chip(),
        "--num_core", str(cv.num_core()),
        "--addr_mode", "io_tag",
        "--quantize", quant,
        "--model", "part.bmodel",
    ]
    if quant_input:
        args.append("--quant_input")
    if (folder / "qtable.txt").is_file():
        args.extend(["--quantize_table", "qtable.txt"])
    with (folder / "deploy.log").open("w") as log:
        subprocess.run(args, cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True)
    for npz in folder.rglob("*.npz"):
        npz.unlink()
    return folder / "part.bmodel"


def build_tokenizer_json(checkpoint: Path, dest: Path, spec: ClipSpec) -> Path:
    """Ensure config/tokenizer.json exists and matches HF tokenization."""
    src_json = checkpoint / "tokenizer.json"
    if src_json.is_file():
        shutil.copyfile(src_json, dest)
        return dest

    if spec.family == "chinese_clip" and (checkpoint / "vocab.txt").is_file():
        from tokenizers import Tokenizer
        from tokenizers.decoders import WordPiece as WordPieceDecoder
        from tokenizers.models import WordPiece
        from tokenizers.normalizers import BertNormalizer
        from tokenizers.pre_tokenizers import BertPreTokenizer
        from tokenizers.processors import TemplateProcessing

        vocab = {}
        with (checkpoint / "vocab.txt").open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                tok = line.rstrip("\r\n")
                if tok:
                    vocab[tok] = idx
        tok = Tokenizer(WordPiece(vocab, unk_token="[UNK]"))
        tok.normalizer = BertNormalizer(
            clean_text=True, handle_chinese_chars=True, strip_accents=None, lowercase=True
        )
        tok.pre_tokenizer = BertPreTokenizer()
        tok.decoder = WordPieceDecoder(prefix="##")
        cls_id = vocab["[CLS]"]
        sep_id = vocab["[SEP]"]
        tok.post_processor = TemplateProcessing(
            single="[CLS]:0 $A:0 [SEP]:0",
            pair="[CLS]:0 $A:0 [SEP]:0 $B:1 [SEP]:1",
            special_tokens=[("[CLS]", cls_id), ("[SEP]", sep_id)],
        )
        tok.save(str(dest))
        return dest

    # Fallback: convert via transformers fast tokenizer (e.g. Gemma tokenizer.model)
    from transformers import AutoTokenizer

    fast_tok = AutoTokenizer.from_pretrained(str(checkpoint), use_fast=True)
    if not hasattr(fast_tok, "backend_tokenizer"):
        raise RuntimeError(f"Could not produce tokenizer.json for {checkpoint}")
    fast_tok.backend_tokenizer.save(str(dest))
    return dest


def runtime_clip_config(
    spec: ClipSpec,
    batches: tuple[int, ...],
    *,
    logit_scale_raw: float,
    logit_bias: float | None,
) -> dict:
    return {
        "model_type": "clip_dual_tower",
        "clip_family": spec.family,
        "hf_model_type": spec.hf_model_type,
        "embed_dim": spec.embed_dim,
        "vision": {
            "image_size": spec.image_size,
            "patch_size": spec.patch_size,
            "resample": spec.resample,
            "do_center_crop": spec.do_center_crop,
            "mean": list(spec.image_mean),
            "std": list(spec.image_std),
            "batches": list(batches),
        },
        "text": {
            "vocab_size": spec.vocab_size,
            "hidden_size": spec.t_hidden,
            "max_seq_len": spec.t_seq_len,
            "max_position_embeddings": spec.t_max_pos,
            "batches": list(batches),
            "mask_mode": spec.t_mask_mode,
            "pool_mode": spec.t_pool,
            "pad_token_id": spec.pad_token_id,
            "eos_token_id": spec.eos_token_id,
            "bos_token_id": spec.bos_token_id,
            "pad_to_max_length": spec.pad_to_max_length,
            "add_eos_token": spec.add_eos_token,
        },
        "scoring": {
            "mode": spec.scoring,
            "logit_scale": float(math.exp(logit_scale_raw)),
            "logit_scale_raw": float(logit_scale_raw),
            "logit_bias": None if logit_bias is None else float(logit_bias),
        },
    }


def audit_bmodel(model_path: Path, batches: tuple[int, ...]) -> str:
    """Verify static contract, core count, IO_TAG, host_mem=0, and 100% weight sharing."""
    info = subprocess.check_output(["model_tool", "--info", str(model_path)], text=True)
    cv.verify_core_counts(info)
    if "host mem size: 0 (weight: 0, runtime: 0)" not in info or "dynamic" in info:
        raise ValueError(f"Expected static accelerator-only BModel with host_mem=0:\n{info}")

    _, _, nets = bm.read_header(model_path)
    names = {net.Name().decode(): net for net in nets}
    for required in ("vision_encoder", "text_encoder"):
        if required not in names:
            raise ValueError(f"Missing required network {required!r} in {model_path}")
        net = names[required]
        bm.check_static(net)
        if net.ParameterLength() != len(batches):
            raise ValueError(
                f"{required} has {net.ParameterLength()} stages, expected {len(batches)}"
            )
        keys = {bm.coefficient_key(net.Parameter(i)) for i in range(net.ParameterLength())}
        if len(keys) != 1:
            raise ValueError(
                f"{required} failed multi-batch weight sharing: {len(keys)} distinct coeff blocks"
            )
    return info


def default_stem(checkpoint: Path, spec: ClipSpec) -> str:
    slug = checkpoint.resolve().name.lower().replace("_", "-")
    return f"{slug}-bf16-{cv.num_core()}core"


def build(args) -> Path:
    root = args.checkpoint.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((root / "config.json").read_text())
    preproc_path = root / "preprocessor_config.json"
    preproc = json.loads(preproc_path.read_text()) if preproc_path.is_file() else {}
    spec = parse_clip_config(cfg, preproc, text_len=args.text_len)
    batches = tuple(int(b) for b in args.batches.split(",") if b.strip())
    if not batches or any(b <= 0 for b in batches) or len(set(batches)) != len(batches):
        raise ValueError(f"Invalid batches: {args.batches!r}")

    reader = CheckpointWeights(root)
    logit_scale_raw = float(reader.f32("logit_scale").reshape(-1)[0])
    logit_bias = (
        float(reader.f32("logit_bias").reshape(-1)[0]) if reader.has("logit_bias") else None
    )

    # 1. Export lossless EMBF v1 token embedding table
    embed_path = out / "embed_bf16.bin"
    export_embf_v1(reader.bf16_u16(token_embedding_key(spec)), embed_path, spec.vocab_size, spec.t_hidden)

    # 2. Package config & tokenizer.json
    cfg_dir = cv.copy_config(
        root, out,
        ("config.json", "preprocessor_config.json", "tokenizer_config.json", "special_tokens_map.json"),
    )
    build_tokenizer_json(root, cfg_dir / "tokenizer.json", spec)
    clip_cfg = runtime_clip_config(
        spec, batches, logit_scale_raw=logit_scale_raw, logit_bias=logit_bias
    )
    (cfg_dir / "clip_config.json").write_text(json.dumps(clip_cfg, indent=2) + "\n")

    # 3. Compile vision_encoder and text_encoder across all static batch stages
    jobs = [(f"vision_b{b}", "vision", b) for b in batches]
    jobs.extend((f"text_b{b}", "text", b) for b in batches)

    if args.scratch:
        Path(args.scratch).mkdir(parents=True, exist_ok=True)
    scratch_ctx = (
        tempfile.TemporaryDirectory(dir=args.scratch)
        if not args.keep_tmp
        else None
    )
    work_root = Path(scratch_ctx.name) if scratch_ctx is not None else (out / "_build")
    work_root.mkdir(parents=True, exist_ok=True)

    try:
        def compile_one(item):
            tag, tower, b = item
            folder = work_root / tag
            folder.mkdir(parents=True, exist_ok=True)
            print(f"[clip] compiling {tag} (num_core={cv.num_core()}, quant={args.quantize})", flush=True)
            if tower == "vision":
                emit_vision_mlir(reader, spec, folder, b)
                if args.only_mlir:
                    return folder / "model.mlir"
                return deploy_part(folder, args.quantize, quant_input=False)
            emit_text_mlir(reader, spec, folder, b)
            if args.only_mlir:
                return folder / "model.mlir"
            return deploy_part(folder, args.quantize, quant_input=True)

        with cv.workers(args.workers) as pool:
            parts = list(pool.map(compile_one, jobs))

        if args.only_mlir:
            return work_root

        stem = args.model_name or default_stem(root, spec)
        if stem.endswith(".bmodel"):
            stem = stem[:-7]
        model_path = out / f"{stem}.bmodel"
        if model_path.exists():
            model_path.unlink()
        subprocess.run(["model_tool", "--combine", *map(str, parts), "-o", str(model_path)], check=True)

        info = audit_bmodel(model_path, batches)
        (out / "model_info.txt").write_text(info)

        manifest = {
            "model": model_path.name,
            "num_core": cv.num_core(),
            "embed_file": embed_path.name,
            "clip_family": spec.family,
            "embed_dim": spec.embed_dim,
            "vision_batches": list(batches),
            "text_batches": list(batches),
            "text_seq_len": spec.t_seq_len,
        }
        (out / "model-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return model_path
    finally:
        if scratch_ctx is not None:
            scratch_ctx.cleanup()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Local HuggingFace checkpoint directory")
    parser.add_argument("output", type=Path, help="Output volume directory")
    parser.add_argument("--batches", default="1,4,8", help="Comma-separated static batch sizes")
    parser.add_argument("--text_len", type=int, default=None, help="Override static text sequence length")
    parser.add_argument("--quantize", choices=("BF16",), default="BF16",
                        help="Native precision (BF16 only, zero precision downgrade)")
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=3)
    parser.add_argument("--model_name", default=None, help="Override output .bmodel stem")
    parser.add_argument("--scratch", type=Path, default=None, help="Scratch directory (NVMe/tmpfs)")
    parser.add_argument("--only_mlir", action="store_true", help="Emit Top MLIR only without deploy")
    parser.add_argument("--keep_tmp", action="store_true", help="Keep intermediate build directory")
    cv.add_core_argument(parser)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    with cv.target(args.num_core):
        model_path = build(args)
        print(f"[clip] DONE -> {model_path}", flush=True)


if __name__ == "__main__":
    main()
