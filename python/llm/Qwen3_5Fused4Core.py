"""Compile Qwen3.5 Dense (9B / 4B) into a 128K 4-core static fused CV84X6 BModel.

Architecture highlights:
1. Half-layer shifted 4-core static Decode stages (`qwen35_shift_head`,
   `qwen35_shift_stage_{0..6}`, `qwen35_shift_tail`) with zero-Concat static
   multi-window FAttention (`mk = win` up to 131072 with +256 headroom buckets
   so 2K/4K/8K/16K/32K/64K prompts decode with zero Step-0 reallocation spikes).
2. Exact bit-preserving AutoRound INT4 (`qweight/scales/qzeros`) loading into
   `top.A16MatMulOp` with fused input projections (`in_proj_qkvz`, `in_proj_ab`,
   `qkv_proj`, `gate_up_proj`) — zero double-quantization and minimal kernel launches.
3. 4-core native BF16 `qwen35_lm_head` (`right_transpose=True`) with final zero-centered
   RMSNorm and TPU chunked ArgMax (24-byte greedy readback, full 4-slab logits retained
   for optional sampling), supporting both untied (`9B`) and `tie_word_embeddings=true` (`4B`).
4. Zero-duplication shared-weight 4-core static Batched Prefill (`L=4..2048`)
   via `remap_final_mlir_to_stage` (0 extra weight bytes), paired with shared
   weight-free `qwen35_pf_gdn` (`L=4..1024`, 3D Schur-Apply `C=min(L,32)`),
   `qwen35_pf_fa_causal` (`mask_size=128`, zero runtime mask transfer), and
   `qwen35_pf_fa` (explicit mask up to 128K for arbitrary warm/tail chunks).
5. Lossless CPU native BF16 embedding table (`embed_bf16.bin`, `EMBF` v1 64B header, 0 ION)
   + static multi-bucket 4-core BF16 ViT (`vit`, shared weights across patch buckets up to
   `max_pixels`, `addr_mode=2`, `host mem size: 0`).
"""
from __future__ import annotations

import argparse
import bisect
import concurrent.futures
import inspect
import json
import math
import os
import re
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

# Static KV windows up to 128K with +256 headroom at 2K/4K/8K/16K/32K/64K
DEFAULT_WINDOWS = (256, 512, 1024, 2304, 4352, 8448, 16640, 33024, 65792, 131072)
DEFAULT_PREFILL_LENS = (4, 16, 64, 256, 512, 1024, 2048)
# L=512 (N=16 chunks of C=32) achieves cos=1.000000 on CV84X6 hardware; L=1024/2048 run
# 2x512 / 4x512 back-to-back async ping-pong with zero syncs and zero d2d copies.
DEFAULT_GDN_LENS = (4, 16, 64, 256, 512)
DEFAULT_GDN_CHUNK_SIZE = 32
DEFAULT_FA_CAUSAL_CONFIGS = (
    (4, 4), (16, 16), (64, 64), (256, 256), (512, 512), (1024, 1024), (2048, 2048),
    (2048, 4096), (2048, 6144), (2048, 8192), (2048, 10240), (2048, 12288),
    (2048, 14336), (2048, 16384),
)
DEFAULT_MAX_PIXELS = (768, 768)

EMBED_BF16_MAGIC = 0x46424D45  # "EMBF" (little-endian)
EMBED_BF16_VERSION = 1
EMBED_BF16_HEADER_BYTES = 64

EMBED_W8_MAGIC = 0x38574D45  # "EMW8" (legacy quantized fallback)
EMBED_W8_HEADER_BYTES = 64

CONFIG_FILES = (
    "config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "chat_template.jinja",
    "merges.txt",
    "vocab.json",
)


def default_fa_mask_configs(windows=DEFAULT_WINDOWS):
    """Build (mq, mk) pairs for explicit-mask Prefill FA covering every KV window up to 128K.

    Keeps the shared BF16 mask buffer <= 16.2 MiB across all buckets up to mk=131072.
    """
    configs = []
    for mk in windows:
        mk = int(mk)
        if mk <= 33024:
            mqs = (4, 16, 64, 256)
        elif mk <= 65792:
            mqs = (4, 16, 64, 128)
        else:
            mqs = (4, 16, 64)
        for mq in mqs:
            if mq <= mk:
                configs.append((mq, mk))
    return tuple(configs)


def stage_windows(capacity: int, base=DEFAULT_WINDOWS):
    """Derive static stage KV windows capped at `capacity`."""
    cap = int(capacity)
    if cap <= 0:
        raise ValueError(f"capacity must be positive, got {capacity}")
    wins = tuple(w for w in base if w < cap)
    return wins + (cap,)


def resolve_chip(chip: str) -> str:
    c = (chip or "cv84x6").strip().lower()
    if c in ("cv84x6", "cv84x2", "bm1684x2"):
        return "bm1684x2"
    return c


def _mlir_env():
    import tpu_mlir  # noqa: F401 - initializes libppl_host.so
    from mlir.ir import Location, StringAttr
    import mlir.dialects.top as top
    from transform.MLIRImporter import MLIRImporter, Platform
    return Location.name, StringAttr, top, MLIRImporter, Platform


def _sl(m, top, loc, shape, x, offset, ends, name, steps=None):
    st = steps or [1] * len(offset)
    return top.SliceOp(
        m.get_tensor_type(shape), x, m.none_op, m.none_op, m.none_op,
        offset=offset, steps=st, ends=ends, loc=loc(name), ip=m.insert_point,
    ).output


class SafetensorsReader:
    """Thread-safe lazy safetensors reader supporting sharded and single-file checkpoints."""

    def __init__(self, ckpt_dir: Path | str):
        self.root = Path(ckpt_dir)
        idx_path = self.root / "model.safetensors.index.json"
        if idx_path.is_file():
            self.weight_map = json.loads(idx_path.read_text())["weight_map"]
        else:
            single = self.root / "model.safetensors"
            if not single.is_file():
                raise FileNotFoundError(f"No safetensors weights found under {self.root}")
            with safe_open(str(single), framework="pt") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}
        self._handles: dict[str, object] = {}

    def _open(self, filename: str):
        h = self._handles.get(filename)
        if h is None:
            h = safe_open(str(self.root / filename), framework="pt")
            self._handles[filename] = h
        return h

    def exists(self, key: str) -> bool:
        return key in self.weight_map

    def pt(self, key: str) -> torch.Tensor:
        if key not in self.weight_map:
            raise KeyError(f"Tensor {key!r} not found in {self.root}")
        return self._open(self.weight_map[key]).get_tensor(key)

    def slice(self, key: str):
        if key not in self.weight_map:
            raise KeyError(f"Tensor {key!r} not found in {self.root}")
        return self._open(self.weight_map[key]).get_slice(key)

    def f32(self, key: str) -> np.ndarray:
        return self.pt(key).float().numpy()


# ---------------------------------------------------------------------------
# AutoRound / GPTQ INT4 exact unpacking (zero double-quantization)
# ---------------------------------------------------------------------------

def unpack_gptq_int4(qweight: torch.Tensor, qzeros: torch.Tensor, scales: torch.Tensor,
                     zero_offset: int | None = None):
    """Unpack AutoRound/GPTQ int32-packed W4 weights into `top.A16MatMulOp` layout.

    Checkpoint layout:
      - qweight: int32 [K // 8, N]     (8 4-bit nibbles packed along K, low nibble first)
      - qzeros:  int32 [K // G, N // 8] (8 4-bit nibbles packed along N; GPTQ stores z - 1)
      - scales:  fp16/bf16 [K // G, N]

    Returns contiguous numpy arrays for `top.A16MatMulOp(..., right_transpose=True)`:
      - qw: uint8   [N, K // 2]   (two 4-bit codes per byte along K, low nibble first)
      - sc: float32 [N, K // G]
      - qz: uint8   [N, K // G]   (zero-point values in 0..15, 8 for symmetric)
    """
    sh = torch.arange(0, 32, 4, dtype=torch.int32)
    w_unp = ((qweight.to(torch.int32).unsqueeze(1) >> sh.view(1, 8, 1)) & 0xF).reshape(-1, qweight.shape[1])
    z_raw = ((qzeros.to(torch.int32).unsqueeze(-1) >> sh) & 0xF).reshape(qzeros.shape[0], -1)
    if zero_offset is None:
        # AutoRound auto_gptq stores qzeros = zero_point - 1 (raw 7 -> zp 8 for symmetric)
        uniq = z_raw.unique().tolist()
        zero_offset = 1 if uniq == [7] else 0
    z_unp = (z_raw + int(zero_offset)).clamp(0, 15).to(torch.uint8)
    w_np = w_unp.to(torch.uint8).numpy()
    if w_np.shape[0] % 2 != 0:
        raise ValueError(f"Unpacked K={w_np.shape[0]} must be even")
    packed = (w_np[0::2, :] | (w_np[1::2, :] << 4)).astype(np.uint8)
    qw = np.ascontiguousarray(packed.T)
    sc = np.ascontiguousarray(scales.float().numpy().T)
    qz = np.ascontiguousarray(z_unp.numpy().T)
    return qw, sc, qz


def unpack_compressed_tensors_int4(weight_packed: torch.Tensor, weight_scale: torch.Tensor,
                                   weight_shape: torch.Tensor | None = None):
    """Unpack compressed-tensors symmetric INT4-g128 (`int32 [N, K//8]`, `bf16/f32 [N, K//G]`)
    directly into `top.A16MatMulOp` (`uint8 [N, K//2]`, `float32 [N, K//G]`, `uint8 [N, K//G]`)
    with zero re-quantization (symmetric zero-point = 8)."""
    wp = np.ascontiguousarray(weight_packed.to(torch.int32).numpy(), dtype="<i4")
    if wp.ndim != 2:
        raise ValueError(f"Expected 2D weight_packed, got {wp.shape}")
    n_out, k_packed = wp.shape
    k_in = k_packed * 8
    if weight_shape is not None:
        sh = [int(x) for x in weight_shape.tolist()]
        if sh != [n_out, k_in]:
            raise ValueError(f"weight_shape {sh} != unpacked {(n_out, k_in)}")
    qw = np.ascontiguousarray(wp.view(np.uint8).reshape(n_out, k_packed * 4))
    sc = np.ascontiguousarray(weight_scale.float().numpy())
    if sc.ndim != 2 or sc.shape[0] != n_out or k_in % sc.shape[1] != 0:
        raise ValueError(f"Incompatible weight_scale shape {sc.shape} for {(n_out, k_in)}")
    qz = np.full(sc.shape, 8, dtype=np.uint8)
    return qw, sc, qz


def load_linear_spec(reader: SafetensorsReader, key: str, quant_cfg: dict | None = None):
    """Load one Linear layer as pre-quantized W4 tuple or plain FP32 transposed matrix."""
    if reader.exists(key + ".qweight"):
        qcfg = quant_cfg or {}
        packing = str(qcfg.get("packing_format", "auto_round:auto_gptq"))
        qmethod = str(qcfg.get("quant_method", "auto-round"))
        zero_off = 1 if ("gptq" in packing or qmethod in ("gptq", "auto-round")) else 0
        qw, sc, qz = unpack_gptq_int4(
            reader.pt(key + ".qweight"),
            reader.pt(key + ".qzeros"),
            reader.pt(key + ".scales"),
            zero_offset=zero_off,
        )
        return ("w4", qw, sc, qz)
    if reader.exists(key + ".weight_packed"):
        if reader.exists(key + ".weight_g_idx"):
            raise ValueError(f"Unsupported compressed-tensors g_idx on {key}")
        if reader.exists(key + ".weight_zero_point"):
            raise ValueError(f"Unsupported asymmetric compressed-tensors zero_point on {key}")
        w_shape = reader.pt(key + ".weight_shape") if reader.exists(key + ".weight_shape") else None
        qw, sc, qz = unpack_compressed_tensors_int4(
            reader.pt(key + ".weight_packed"),
            reader.pt(key + ".weight_scale"),
            w_shape,
        )
        return ("w4", qw, sc, qz)
    w = reader.f32(key + ".weight")
    return ("f32", np.ascontiguousarray(w.T))


def fuse_linear_specs(specs: list[tuple]):
    """Concatenate multiple Linear projections sharing the same input along output dim N."""
    kinds = {s[0] for s in specs}
    if len(kinds) != 1:
        raise ValueError(f"Cannot fuse mixed linear quant kinds: {kinds}")
    kind = next(iter(kinds))
    if kind == "w4":
        qw = np.ascontiguousarray(np.concatenate([s[1] for s in specs], axis=0))
        sc = np.ascontiguousarray(np.concatenate([s[2] for s in specs], axis=0))
        qz = np.ascontiguousarray(np.concatenate([s[3] for s in specs], axis=0))
        return ("w4", qw, sc, qz)
    w = np.ascontiguousarray(np.concatenate([s[1] for s in specs], axis=1))
    return ("f32", w)


def store_linear_spec(wd: dict, name: str, spec: tuple, meta: dict):
    """Store a linear spec into weight dict `wd` and record its kind/group_size in `meta`."""
    if spec[0] == "w4":
        _, qw, sc, qz = spec
        wd[f"{name}.qweight"] = qw
        wd[f"{name}.scales"] = sc
        wd[f"{name}.qzeros"] = qz
        n, k_half = qw.shape
        g = (k_half * 2) // sc.shape[1]
        meta[name] = ("w4", k_half * 2, n, g)
    else:
        _, w = spec
        wd[f"{name}.weight"] = w
        k, n = w.shape
        meta[name] = ("f32", k, n, 128)


def emit_linear(m, name: str, x_op, out_shape: list[int], meta: dict, bias_name: str | None = None):
    """Emit `top.A16MatMulOp` for pre-quantized W4 or `top.MatMulOp` for float linear."""
    loc, _, top, _, _ = _mlir_env()
    T, ip = m.get_tensor_type, m.insert_point
    kind, k, n, g = meta[name]
    if bias_name is not None:
        bias_shape = [1] * (len(out_shape) - 1) + [out_shape[-1]]
        bias_op = m.create_weight_op(bias_name, bias_shape)
    else:
        bias_op = m.none_op
    if kind == "w4":
        qw_op = m.create_weight_op(f"{name}.qweight", [n, k // 2], "UINT8")
        sc_op = m.create_weight_op(f"{name}.scales", [n, k // g])
        qz_op = m.create_weight_op(f"{name}.qzeros", [n, k // g], "UINT8")
        return top.A16MatMulOp(
            T(out_shape), x_op, qw_op, sc_op, qz_op, bias_op,
            right_transpose=True, q_group_size=g, weight_bits=4,
            loc=loc(name), ip=ip,
        ).output
    w_op = m.create_weight_op(f"{name}.weight", [k, n])
    return top.MatMulOp(
        T(out_shape), x_op, w_op, bias_op, do_relu=False, loc=loc(name), ip=ip,
    ).output


def _quant_cfg(cfg: dict) -> dict | None:
    return cfg.get("quantization_config") or cfg.get("text_config", {}).get("quantization_config")


def _text_cfg(cfg: dict) -> dict:
    return cfg.get("text_config", cfg)


def _tie_embeddings(cfg: dict) -> bool:
    tc = _text_cfg(cfg)
    if "tie_word_embeddings" in tc:
        return bool(tc["tie_word_embeddings"])
    return bool(cfg.get("tie_word_embeddings", False))


def _rotary_dim(tc: dict) -> int:
    hd = int(tc["head_dim"])
    rp = tc.get("rope_parameters") or {}
    factor = float(rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25)))
    return int(round(hd * factor))


def _is_prequantized(reader: SafetensorsReader) -> bool:
    key = "model.language_model.layers.0.mlp.gate_proj"
    return reader.exists(key + ".qweight") or reader.exists(key + ".weight_packed")


def bf16_qtable_lines(meta: dict, *, prequantized: bool = True) -> list[str]:
    """Return BF16 quantize-table lines for native-float projections in a pre-quantized checkpoint.

    Upstream AutoRound checkpoints (e.g. Qwen3.8-27B) keep small sensitive linear layers such as
    `linear_attn.in_proj_a/b` as native BF16 `.weight` tensors while quantizing the rest to INT4.
    Emitting them in `--quantize_table` prevents `model_deploy.py --quantize W4BF16` from
    down-quantizing them. Fully INT4 checkpoints (Qwen3.5-9B/4B) or unquantized BF16 checkpoints
    compiled with W4BF16 (`prequantized=False`) return an empty list.
    """
    if not prequantized:
        return []
    return [f"{name} BF16\n" for name, spec in meta.items() if spec[0] == "f32"]


def _write_qtable(path: Path, q_lines: list[str]) -> Path | None:
    if not q_lines:
        path.unlink(missing_ok=True)
        return None
    path.write_text("".join(q_lines))
    return path


# ---------------------------------------------------------------------------
# CPU Embedding Binary Export (EMBF v1 lossless BF16 default + legacy EMW8)
# ---------------------------------------------------------------------------

def export_embed_bf16_bin(
    ckpt: Path,
    out_path: Path,
    *,
    tensor_key: str = "model.language_model.embed_tokens.weight",
    chunk_rows: int = 4096,
) -> Path:
    """Export lossless native HF BF16 token embeddings to `embed_bf16.bin` (`EMBF` v1 64B header).

    Binary layout (strictly aligned with `cv84x6_embed_table.h`):
      - 64-byte little-endian header:
        `struct.pack("<7I36x", 0x46424D45, 1, vocab_size, hidden_size, 0, 2 * hidden_size, 64)`
      - Raw HF row-major `BF16[vocab_size, hidden_size]` (`uint16` bit-exact when source is BF16)
      - Exact file size: `64 + vocab_size * hidden_size * 2` bytes.
    """
    out_path = Path(out_path)
    cfg = json.loads((Path(ckpt) / "config.json").read_text())
    tc = _text_cfg(cfg)
    vocab, hidden = int(tc["vocab_size"]), int(tc["hidden_size"])
    row_stride = hidden * 2
    expected_bytes = EMBED_BF16_HEADER_BYTES + vocab * row_stride
    hdr = struct.pack(
        "<7I36x",
        EMBED_BF16_MAGIC,
        EMBED_BF16_VERSION,
        vocab,
        hidden,
        0,  # group_size = 0 (unquantized raw BF16)
        row_stride,
        EMBED_BF16_HEADER_BYTES,
    )
    assert len(hdr) == EMBED_BF16_HEADER_BYTES
    if out_path.is_file() and out_path.stat().st_size == expected_bytes:
        with out_path.open("rb") as existing:
            if existing.read(EMBED_BF16_HEADER_BYTES) == hdr:
                return out_path

    reader = SafetensorsReader(ckpt)
    sl = reader.slice(tensor_key)
    shape = tuple(int(d) for d in sl.get_shape())
    if shape != (vocab, hidden):
        raise ValueError(f"Embedding tensor {tensor_key!r} shape {shape} != ({vocab}, {hidden})")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".bin.tmp")
    with open(tmp_path, "wb") as fh:
        fh.write(hdr)
        for start in range(0, vocab, chunk_rows):
            stop = min(start + chunk_rows, vocab)
            chunk = sl[start:stop]
            if chunk.dtype != torch.bfloat16:
                chunk = chunk.to(torch.bfloat16)
            raw_u16 = chunk.contiguous().view(torch.uint16).numpy()
            fh.write(raw_u16.tobytes())
    actual_bytes = tmp_path.stat().st_size
    if actual_bytes != expected_bytes:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"embed_bf16.bin size mismatch: got {actual_bytes}, expected {expected_bytes}")
    tmp_path.replace(out_path)
    return out_path


def pack_embed_w8_rows(rows: np.ndarray, group_size: int = 128) -> np.ndarray:
    """Pack float32 [N, H] rows into interleaved uint8 codes + float16 scales per row."""
    rows = np.asarray(rows, dtype=np.float32)
    n, h = rows.shape
    if h % group_size != 0:
        raise ValueError(f"hidden_size={h} must be divisible by group_size={group_size}")
    groups = h // group_size
    g = rows.reshape(n * groups, group_size)
    scale = (np.abs(g).max(axis=1, keepdims=True) / 127.0).astype(np.float16)
    code = np.rint(g / np.maximum(scale.astype(np.float32), 1e-20)).clip(-127, 127)
    u8 = (code + 128).astype(np.uint8).reshape(n, h)
    sc_u8 = scale.reshape(n, groups).view(np.uint8).reshape(n, groups * 2)
    return np.ascontiguousarray(np.concatenate([u8, sc_u8], axis=1))


def unpack_embed_w8_rows(raw: np.ndarray, hidden_size: int, group_size: int = 128) -> np.ndarray:
    """Inverse of `pack_embed_w8_rows` for unit tests and verification."""
    groups = hidden_size // group_size
    u8 = raw[:, :hidden_size].reshape(-1, groups, group_size).astype(np.float32) - 128.0
    sc = raw[:, hidden_size:hidden_size + groups * 2].copy().view(np.float16).reshape(-1, groups, 1).astype(np.float32)
    return (u8 * sc).reshape(-1, hidden_size)


def export_embed_w8_bin(ckpt: Path, out_path: Path, group_size: int = 128, chunk_rows: int = 4096) -> Path:
    """Export `model.language_model.embed_tokens.weight` to `embed_w8.bin`."""
    out_path = Path(out_path)
    if out_path.is_file() and out_path.stat().st_size > EMBED_W8_HEADER_BYTES:
        return out_path
    cfg = json.loads((Path(ckpt) / "config.json").read_text())
    tc = _text_cfg(cfg)
    vocab, hidden = int(tc["vocab_size"]), int(tc["hidden_size"])
    if hidden % group_size != 0:
        raise ValueError(f"hidden_size={hidden} not divisible by group_size={group_size}")
    row_stride = hidden + (hidden // group_size) * 2
    reader = SafetensorsReader(ckpt)
    sl = reader.slice("model.language_model.embed_tokens.weight")
    hdr = struct.pack(
        "<7I9I",
        EMBED_W8_MAGIC, 1, vocab, hidden, group_size, row_stride, EMBED_W8_HEADER_BYTES,
        0, 0, 0, 0, 0, 0, 0, 0, 0,
    )
    assert len(hdr) == EMBED_W8_HEADER_BYTES
    tmp_path = out_path.with_suffix(".bin.tmp")
    with open(tmp_path, "wb") as fh:
        fh.write(hdr)
        for start in range(0, vocab, chunk_rows):
            stop = min(start + chunk_rows, vocab)
            rows = sl[start:stop].float().numpy()
            fh.write(pack_embed_w8_rows(rows, group_size=group_size).tobytes())
    tmp_path.replace(out_path)
    return out_path


# ---------------------------------------------------------------------------
# Layer weight loaders (Qwen3.5 Dense: zero-centered RMSNorm except linear_attn.norm)
# ---------------------------------------------------------------------------

def add_lin_layer_weights(wd: dict, meta: dict, r: SafetensorsReader, lid: int, cfg: dict):
    """Load all weights for linear-attention (GDN) layer `lid` into `wd`."""
    tc = _text_cfg(cfg)
    qcfg = _quant_cfg(cfg)
    ck = int(tc["linear_conv_kernel_dim"])
    vh = int(tc["linear_num_value_heads"])
    prefix = f"model.language_model.layers.{lid}."
    p = f"L{lid:02d}."

    # Zero-centered RMSNorms: 1.0 + weight
    wd[f"{p}input_ln.weight"] = (1.0 + r.f32(prefix + "input_layernorm.weight")).astype(np.float32)
    wd[f"{p}post_ln.weight"] = (1.0 + r.f32(prefix + "post_attention_layernorm.weight")).astype(np.float32)

    # Fused in_proj_qkv + in_proj_z -> [cdim + vdim, hidden]
    spec_qkv = load_linear_spec(r, prefix + "linear_attn.in_proj_qkv", qcfg)
    spec_z = load_linear_spec(r, prefix + "linear_attn.in_proj_z", qcfg)
    store_linear_spec(wd, f"{p}in_proj_qkvz", fuse_linear_specs([spec_qkv, spec_z]), meta)

    # Fused in_proj_a + in_proj_b -> [2 * vh, hidden], bias = [dt_bias, zeros(vh)]
    spec_a = load_linear_spec(r, prefix + "linear_attn.in_proj_a", qcfg)
    spec_b = load_linear_spec(r, prefix + "linear_attn.in_proj_b", qcfg)
    store_linear_spec(wd, f"{p}in_proj_ab", fuse_linear_specs([spec_a, spec_b]), meta)
    dt_bias = r.f32(prefix + "linear_attn.dt_bias").reshape(vh)
    wd[f"{p}in_proj_ab.bias"] = np.concatenate(
        [dt_bias, np.zeros(vh, dtype=np.float32)]
    ).reshape(1, 1, 2 * vh).astype(np.float32)

    # Split depthwise conv1d into 4 [1, 1, cdim] weights so L=1 and L>=4 share identical coeff_mem
    cw = r.f32(prefix + "linear_attn.conv1d.weight").reshape(1, -1, ck)
    for k in range(ck):
        wd[f"{p}conv1d_k{k}.weight"] = np.ascontiguousarray(cw[:, :, k].reshape(1, 1, -1))
    wd[f"{p}A_log.weight"] = (-np.exp(r.f32(prefix + "linear_attn.A_log"))).reshape(1, 1, -1).astype(np.float32)

    # linear_attn.norm is STANDARD RMSNorm (NOT zero-centered!)
    wd[f"{p}linear_norm.weight"] = r.f32(prefix + "linear_attn.norm.weight").astype(np.float32)
    store_linear_spec(wd, f"{p}out_proj", load_linear_spec(r, prefix + "linear_attn.out_proj", qcfg), meta)

    # Dense SwiGLU MLP: fused gate_up + down
    spec_g = load_linear_spec(r, prefix + "mlp.gate_proj", qcfg)
    spec_u = load_linear_spec(r, prefix + "mlp.up_proj", qcfg)
    store_linear_spec(wd, f"{p}mlp_gu", fuse_linear_specs([spec_g, spec_u]), meta)
    store_linear_spec(wd, f"{p}mlp_down", load_linear_spec(r, prefix + "mlp.down_proj", qcfg), meta)


def add_attn_pre_weights(wd: dict, meta: dict, r: SafetensorsReader, alid: int, cfg: dict):
    """Load pre-FA weights for full-attention layer `alid`."""
    qcfg = _quant_cfg(cfg)
    prefix = f"model.language_model.layers.{alid}."
    p = f"L{alid:02d}."

    wd[f"{p}input_ln.weight"] = (1.0 + r.f32(prefix + "input_layernorm.weight")).astype(np.float32)
    # Fused q_proj (2*qdim) + k_proj (kvdim) + v_proj (kvdim)
    spec_q = load_linear_spec(r, prefix + "self_attn.q_proj", qcfg)
    spec_k = load_linear_spec(r, prefix + "self_attn.k_proj", qcfg)
    spec_v = load_linear_spec(r, prefix + "self_attn.v_proj", qcfg)
    store_linear_spec(wd, f"{p}qkv_proj", fuse_linear_specs([spec_q, spec_k, spec_v]), meta)
    wd[f"{p}q_norm.weight"] = (1.0 + r.f32(prefix + "self_attn.q_norm.weight")).astype(np.float32)
    wd[f"{p}k_norm.weight"] = (1.0 + r.f32(prefix + "self_attn.k_norm.weight")).astype(np.float32)


def add_attn_post_weights(wd: dict, meta: dict, r: SafetensorsReader, alid: int, cfg: dict):
    """Load post-FA weights (o_proj + Dense SwiGLU MLP) for full-attention layer `alid`."""
    qcfg = _quant_cfg(cfg)
    prefix = f"model.language_model.layers.{alid}."
    p = f"L{alid:02d}."

    store_linear_spec(wd, f"{p}o_proj", load_linear_spec(r, prefix + "self_attn.o_proj", qcfg), meta)
    wd[f"{p}post_ln.weight"] = (1.0 + r.f32(prefix + "post_attention_layernorm.weight")).astype(np.float32)
    spec_g = load_linear_spec(r, prefix + "mlp.gate_proj", qcfg)
    spec_u = load_linear_spec(r, prefix + "mlp.up_proj", qcfg)
    store_linear_spec(wd, f"{p}mlp_gu", fuse_linear_specs([spec_g, spec_u]), meta)
    store_linear_spec(wd, f"{p}mlp_down", load_linear_spec(r, prefix + "mlp.down_proj", qcfg), meta)


# ---------------------------------------------------------------------------
# MLIR Emitters (Decode L=1 and Prefill L=4..2048 sharing identical weights)
# ---------------------------------------------------------------------------

def _emit_recurrent_gdn(m, q, k, v, g, beta, in_rec, kh, vh, hd, scale, loc_name):
    """Emit `top.RecurrentGatedDeltaRuleOp` compatible with both 1-result and 2-result bindings."""
    loc, _, top, _, _ = _mlir_env()
    T, ip = m.get_tensor_type, m.insert_point
    params = inspect.signature(top.RecurrentGatedDeltaRuleOp.__init__).parameters
    if "new_state" in params:
        return top.RecurrentGatedDeltaRuleOp(
            T([1, 1, vh, hd]), T(None), q, k, v, g, beta, in_rec,
            num_k_heads=kh, num_v_heads=vh, d=hd, use_qk_l2norm=True, scale=scale,
            loc=loc(loc_name), ip=ip,
        ).attn_out
    return top.RecurrentGatedDeltaRuleOp(
        T([1, 1, vh, hd]), q, k, v, g, beta, in_rec,
        num_k_heads=kh, num_v_heads=vh, d=hd, use_qk_l2norm=True, scale=scale,
        loc=loc(loc_name), ip=ip,
    ).attn_out


def emit_dense_mlp_L(m, p: str, res_in, meta: dict, cfg: dict, L: int):
    """post_attention_layernorm -> fused gate_up -> SiLU(gate)*up -> down_proj -> + res_in."""
    loc, _, top, _, _ = _mlir_env()
    tc = _text_cfg(cfg)
    hidden, inter, eps = int(tc["hidden_size"]), int(tc["intermediate_size"]), float(tc["rms_norm_eps"])
    T, ip = m.get_tensor_type, m.insert_point

    ln = top.RMSNormOp(
        T([1, L, hidden]), res_in, m.create_weight_op(f"{p}post_ln.weight", [hidden]),
        eps=eps, loc=loc(f"{p}post_ln"), ip=ip,
    ).output
    gu = emit_linear(m, f"{p}mlp_gu", ln, [1, L, 2 * inter], meta)
    gate = _sl(m, top, loc, [1, L, inter], gu, [0, 0, 0], [1, L, inter], f"{p}mlp_gs")
    up = _sl(m, top, loc, [1, L, inter], gu, [0, 0, inter], [1, L, 2 * inter], f"{p}mlp_us")
    act = top.SiLUOp(T([1, L, inter]), gate, loc=loc(f"{p}mlp_silu"), ip=ip).output
    prod = top.MulOp(T([1, L, inter]), [act, up], loc=loc(f"{p}mlp_mul"), ip=ip).output
    down = emit_linear(m, f"{p}mlp_down", prod, [1, L, hidden], meta)
    return top.AddOp(T([1, L, hidden]), [res_in, down], loc=loc(f"{p}mlp_add"), ip=ip).output


def emit_rope_explicit_L(m, tag: str, x, cos, sin, L: int, heads: int, rot_dim: int):
    """Explicit contiguous_halves RoPE (avoids tpu.Rope LMEM overlap at L=2048)."""
    loc, _, top, _, _ = _mlir_env()
    T, ip, half = m.get_tensor_type, m.insert_point, rot_dim // 2
    x1 = _sl(m, top, loc, [1, L, heads, half], x, [0, 0, 0, 0], [1, L, heads, half], f"{tag}_x1")
    x2 = _sl(m, top, loc, [1, L, heads, half], x, [0, 0, 0, half], [1, L, heads, rot_dim], f"{tag}_x2")
    nx2 = top.MulConstOp(T([1, L, heads, half]), x2, const_val=-1.0, loc=loc(f"{tag}_nx2"), ip=ip).output
    x_rot = top.ConcatOp(T([1, L, heads, rot_dim]), [nx2, x1], axis=3, loc=loc(f"{tag}_swap"), ip=ip).output
    p1 = top.MulOp(T([1, L, heads, rot_dim]), [x, cos], loc=loc(f"{tag}_xc"), ip=ip).output
    p2 = top.MulOp(T([1, L, heads, rot_dim]), [x_rot, sin], loc=loc(f"{tag}_xs"), ip=ip).output
    return top.AddOp(T([1, L, heads, rot_dim]), [p1, p2], loc=loc(f"{tag}_out"), ip=ip).output


def emit_lin_layer_decode(m, lid: int, in0, in_conv, in_rec, meta: dict, cfg: dict):
    """Single-token (L=1) linear-attention (GDN) + Dense MLP layer for Decode stages."""
    loc, _, top, _, _ = _mlir_env()
    tc = _text_cfg(cfg)
    hidden, eps = int(tc["hidden_size"]), float(tc["rms_norm_eps"])
    kh, vh, hd = int(tc["linear_num_key_heads"]), int(tc["linear_num_value_heads"]), int(tc["linear_key_head_dim"])
    kdim, vdim, ck = kh * hd, vh * hd, int(tc["linear_conv_kernel_dim"])
    cdim = 2 * kdim + vdim
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point

    # B is a set of independent tokens. Only projections and MLP see B rows.
    batched = isinstance(in_conv, list)
    B = len(in_conv) if batched else 1
    ln = top.RMSNormOp(
        T([1, B, hidden]), in0, m.create_weight_op(f"{p}input_ln.weight", [hidden]),
        eps=eps, loc=loc(f"{p}input_ln"), ip=ip,
    ).output
    qkvz = emit_linear(m, f"{p}in_proj_qkvz", ln, [1, B, cdim + vdim], meta)
    qkv = _sl(m, top, loc, [1, B, cdim], qkvz, [0, 0, 0], [1, B, cdim], f"{p}qkv_s")
    z = _sl(m, top, loc, [1, B, vdim], qkvz, [0, 0, cdim], [1, B, cdim + vdim], f"{p}z_s")

    ab = emit_linear(m, f"{p}in_proj_ab", ln, [1, B, 2 * vh], meta, bias_name=f"{p}in_proj_ab.bias")
    a = _sl(m, top, loc, [1, B, vh], ab, [0, 0, 0], [1, B, vh], f"{p}a_s")
    b = _sl(m, top, loc, [1, B, vh], ab, [0, 0, vh], [1, B, 2 * vh], f"{p}b_s")

    cores, histories = [], []
    for row in range(B):
        tag = f"{p}row{row}." if batched else p

        def select(tensor, dim, name):
            if not batched:
                return tensor
            return _sl(m, top, loc, [1, 1, dim], tensor, [0, row, 0],
                       [1, row + 1, dim], tag + name)

        core, history = _emit_gdn_row(
            m, p, tag, select(qkv, cdim, "qkv"), select(a, vh, "a"), select(b, vh, "b"),
            in_conv[row] if batched else in_conv, in_rec[row] if batched else in_rec,
            ck, kh, vh, hd)
        cores.append(core)
        histories.append(history)
    core = (top.ConcatOp(T([1, B, vh, hd]), cores, axis=1, loc=loc(p + "cores"), ip=ip).output
            if batched else cores[0])
    z_act = top.SiLUOp(T([1, B, vdim]), z, loc=loc(f"{p}zsilu"), ip=ip).output
    out = emit_lin_post_L(m, lid, in0, core, z_act, meta, cfg, B)
    return out, histories if batched else histories[0]


def _emit_gdn_row(m, p, tag, qkv, a, b, in_conv, in_rec, ck, kh, vh, hd):
    """Use one private convolution history and one in-place recurrent state."""
    loc, _, top, _, _ = _mlir_env()
    T, ip = m.get_tensor_type, m.insert_point
    kdim, vdim, cdim = kh * hd, vh * hd, (2 * kh + vh) * hd
    prev3 = top.MulConstOp(
        T([1, ck - 1, cdim]),
        _sl(m, top, loc, [1, ck - 1, cdim], in_conv, [0, 1, 0], [1, ck, cdim], f"{tag}prev3"),
        const_val=1.0, loc=loc(f"{tag}prev3_m"), ip=ip,
    ).output
    cseq = top.ConcatOp(T([1, ck, cdim]), [prev3, qkv], axis=1, loc=loc(f"{tag}cseq"), ip=ip).output
    acc = None
    for k in range(ck):
        tap = _sl(m, top, loc, [1, 1, cdim], cseq, [0, k, 0], [1, k + 1, cdim], f"{tag}ct{k}")
        wk = m.create_weight_op(f"{p}conv1d_k{k}.weight", [1, 1, cdim])
        prod = top.MulOp(T([1, 1, cdim]), [tap, wk], loc=loc(f"{tag}cm{k}"), ip=ip).output
        acc = prod if acc is None else top.AddOp(T([1, 1, cdim]), [acc, prod], loc=loc(f"{tag}ca{k}"), ip=ip).output

    cr = top.SiLUOp(
        T([1, cdim]),
        top.ReshapeOp(T([1, cdim]), acc, shape=[1, cdim], loc=loc(f"{tag}cr_r"), ip=ip).output,
        loc=loc(f"{tag}csilu"), ip=ip,
    ).output
    q = _sl(m, top, loc, [1, kdim], cr, [0, 0], [1, kdim], f"{tag}qs")
    k_t = _sl(m, top, loc, [1, kdim], cr, [0, kdim], [1, 2 * kdim], f"{tag}ks")
    v = _sl(m, top, loc, [1, vdim], cr, [0, 2 * kdim], [1, cdim], f"{tag}vs")

    beta = top.SigmoidOp(T([1, 1, vh]), b, loc=loc(f"{tag}bsig"), ip=ip).output
    g = top.MulOp(
        T([1, 1, vh]),
        [top.SoftplusOp(T([1, 1, vh]), a, loc=loc(f"{tag}asp"), ip=ip).output,
         m.create_weight_op(f"{p}A_log.weight", [1, 1, vh])],
        loc=loc(f"{tag}gmul"), ip=ip,
    ).output
    core = _emit_recurrent_gdn(m, q, k_t, v, g, beta, in_rec, kh, vh, hd, 1.0 / math.sqrt(hd), f"{tag}gdn_rec")
    return core, cseq


def emit_lin_pre_L(m, lid: int, in0, in_conv, meta: dict, cfg: dict, L: int):
    """Prefill (L>=4) pre-GDN subgraph: input_ln + in_proj_qkvz/ab + conv1d + SiLU(z)."""
    loc, _, top, _, _ = _mlir_env()
    tc = _text_cfg(cfg)
    hidden, eps = int(tc["hidden_size"]), float(tc["rms_norm_eps"])
    kh, vh, hd = int(tc["linear_num_key_heads"]), int(tc["linear_num_value_heads"]), int(tc["linear_key_head_dim"])
    kdim, vdim, ck = kh * hd, vh * hd, int(tc["linear_conv_kernel_dim"])
    cdim = 2 * kdim + vdim
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point

    ln = top.RMSNormOp(
        T([1, L, hidden]), in0, m.create_weight_op(f"{p}input_ln.weight", [hidden]),
        eps=eps, loc=loc(f"{p}input_ln"), ip=ip,
    ).output
    qkvz = emit_linear(m, f"{p}in_proj_qkvz", ln, [1, L, cdim + vdim], meta)
    qkv = _sl(m, top, loc, [1, L, cdim], qkvz, [0, 0, 0], [1, L, cdim], f"{p}qkv_s")
    z = _sl(m, top, loc, [1, L, vdim], qkvz, [0, 0, cdim], [1, L, cdim + vdim], f"{p}z_s")
    ab = emit_linear(m, f"{p}in_proj_ab", ln, [1, L, 2 * vh], meta, bias_name=f"{p}in_proj_ab.bias")
    a = _sl(m, top, loc, [1, L, vh], ab, [0, 0, 0], [1, L, vh], f"{p}a_s")
    b = _sl(m, top, loc, [1, L, vh], ab, [0, 0, vh], [1, L, 2 * vh], f"{p}b_s")

    # Materialize prev3 into neuron memory so Concat(prev3, qkv) safely lowers without overrunning input buffer
    prev3 = top.MulConstOp(
        T([1, ck - 1, cdim]),
        _sl(m, top, loc, [1, ck - 1, cdim], in_conv, [0, 1, 0], [1, ck, cdim], f"{p}prev3"),
        const_val=1.0, loc=loc(f"{p}prev3_m"), ip=ip,
    ).output
    cseq = top.ConcatOp(T([1, L + ck - 1, cdim]), [prev3, qkv], axis=1, loc=loc(f"{p}cseq"), ip=ip).output
    conv_out = _sl(m, top, loc, [1, ck, cdim], cseq, [0, L - 1, 0], [1, L + ck - 1, cdim], f"{p}conv_out")

    acc = None
    for k in range(ck):
        tap = _sl(m, top, loc, [1, L, cdim], cseq, [0, k, 0], [1, k + L, cdim], f"{p}ct{k}")
        wk = m.create_weight_op(f"{p}conv1d_k{k}.weight", [1, 1, cdim])
        prod = top.MulOp(T([1, L, cdim]), [tap, wk], loc=loc(f"{p}cm{k}"), ip=ip).output
        acc = prod if acc is None else top.AddOp(T([1, L, cdim]), [acc, prod], loc=loc(f"{p}ca{k}"), ip=ip).output

    cr = top.SiLUOp(T([1, L, cdim]), acc, loc=loc(f"{p}csilu"), ip=ip).output
    q = top.ReshapeOp(T([1, L, kh, hd]), _sl(m, top, loc, [1, L, kdim], cr, [0, 0, 0], [1, L, kdim], f"{p}qs"), shape=[1, L, kh, hd], loc=loc(f"{p}qr"), ip=ip).output
    k_t = top.ReshapeOp(T([1, L, kh, hd]), _sl(m, top, loc, [1, L, kdim], cr, [0, 0, kdim], [1, L, 2 * kdim], f"{p}ks"), shape=[1, L, kh, hd], loc=loc(f"{p}kr"), ip=ip).output
    v = top.ReshapeOp(T([1, L, vh, hd]), _sl(m, top, loc, [1, L, vdim], cr, [0, 0, 2 * kdim], [1, L, cdim], f"{p}vs"), shape=[1, L, vh, hd], loc=loc(f"{p}vr"), ip=ip).output
    beta = top.MulConstOp(T([1, L, vh]), top.SigmoidOp(T([1, L, vh]), b, loc=loc(f"{p}bsig"), ip=ip).output, const_val=1.0, loc=loc(f"{p}beta_bf16"), ip=ip).output
    z_silu = top.MulConstOp(T([1, L, vdim]), top.SiLUOp(T([1, L, vdim]), z, loc=loc(f"{p}zsilu"), ip=ip).output, const_val=1.0, loc=loc(f"{p}zsilu_bf16"), ip=ip).output
    g = top.MulOp(
        T([1, L, vh]),
        [top.SoftplusOp(T([1, L, vh]), a, loc=loc(f"{p}asp"), ip=ip).output,
         m.create_weight_op(f"{p}A_log.weight", [1, 1, vh])],
        loc=loc(f"{p}gmul"), ip=ip,
    ).output
    return q, k_t, v, g, beta, z_silu, conv_out


def emit_lin_post_L(m, lid: int, res_in, core_in, z_silu_in, meta: dict, cfg: dict, L: int):
    """Prefill (L>=4) post-GDN subgraph: linear_norm * z_silu -> out_proj -> +res -> Dense MLP."""
    loc, _, top, _, _ = _mlir_env()
    tc = _text_cfg(cfg)
    hidden, eps = int(tc["hidden_size"]), float(tc["rms_norm_eps"])
    vh, hd = int(tc["linear_num_value_heads"]), int(tc["linear_key_head_dim"])
    vdim = vh * hd
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point

    core = top.RMSNormOp(
        T([1, L, vh, hd]), core_in, m.create_weight_op(f"{p}linear_norm.weight", [hd]),
        eps=eps, loc=loc(f"{p}gdn_norm"), ip=ip,
    ).output
    core = top.MulOp(
        T([1, L, vdim]),
        [top.ReshapeOp(T([1, L, vdim]), core, shape=[1, L, vdim], loc=loc(f"{p}gdn_flat"), ip=ip).output, z_silu_in],
        loc=loc(f"{p}ggate"), ip=ip,
    ).output
    o = emit_linear(m, f"{p}out_proj", core, [1, L, hidden], meta)
    res = top.AddOp(T([1, L, hidden]), [res_in, o], loc=loc(f"{p}attn_add"), ip=ip).output
    return emit_dense_mlp_L(m, p, res, meta, cfg, L)


def emit_attn_pre_L(m, lid: int, in0, cos, sin, meta: dict, cfg: dict, L: int):
    """Full-attention pre-FA subgraph: input_ln + fused qkv_proj + q/k norm + partial M-RoPE."""
    loc, StringAttr, top, _, _ = _mlir_env()
    tc = _text_cfg(cfg)
    hidden, eps = int(tc["hidden_size"]), float(tc["rms_norm_eps"])
    qh, kvh, hd = int(tc["num_attention_heads"]), int(tc["num_key_value_heads"]), int(tc["head_dim"])
    qdim, kvdim, rot_dim = qh * hd, kvh * hd, _rotary_dim(tc)
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point

    ln = top.RMSNormOp(
        T([1, L, hidden]), in0, m.create_weight_op(f"{p}input_ln.weight", [hidden]),
        eps=eps, loc=loc(f"{p}input_ln"), ip=ip,
    ).output
    qkv = emit_linear(m, f"{p}qkv_proj", ln, [1, L, 2 * qdim + 2 * kvdim], meta)
    qg_flat = _sl(m, top, loc, [1, L, 2 * qdim], qkv, [0, 0, 0], [1, L, 2 * qdim], f"{p}qg_s")
    qg = top.ReshapeOp(T([1, L, qh, 2 * hd]), qg_flat, shape=[1, L, qh, 2 * hd], loc=loc(f"{p}qg_r"), ip=ip).output
    q = _sl(m, top, loc, [1, L, qh, hd], qg, [0, 0, 0, 0], [1, L, qh, hd], f"{p}q_s")
    gate_raw = top.ReshapeOp(
        T([1, L, qdim]),
        _sl(m, top, loc, [1, L, qh, hd], qg, [0, 0, 0, hd], [1, L, qh, 2 * hd], f"{p}g_s"),
        shape=[1, L, qdim], loc=loc(f"{p}gf"), ip=ip,
    ).output
    k = top.ReshapeOp(
        T([1, L, kvh, hd]),
        _sl(m, top, loc, [1, L, kvdim], qkv, [0, 0, 2 * qdim], [1, L, 2 * qdim + kvdim], f"{p}k_s"),
        shape=[1, L, kvh, hd], loc=loc(f"{p}k_r"), ip=ip,
    ).output
    v = top.ReshapeOp(
        T([1, L, kvh, hd]),
        _sl(m, top, loc, [1, L, kvdim], qkv, [0, 0, 2 * qdim + kvdim], [1, L, 2 * qdim + 2 * kvdim], f"{p}v_s"),
        shape=[1, L, kvh, hd], loc=loc(f"{p}v_cache"), ip=ip,
    ).output

    q = top.RMSNormOp(T([1, L, qh, hd]), q, m.create_weight_op(f"{p}q_norm.weight", [hd]), eps=eps, loc=loc(f"{p}q_norm"), ip=ip).output
    k = top.RMSNormOp(T([1, L, kvh, hd]), k, m.create_weight_op(f"{p}k_norm.weight", [hd]), eps=eps, loc=loc(f"{p}k_norm"), ip=ip).output
    if L == 1:
        q_rot = top.RopeOp(
            T([1, 1, qh, rot_dim]),
            _sl(m, top, loc, [1, 1, qh, rot_dim], q, [0, 0, 0, 0], [1, 1, qh, rot_dim], f"{p}qr"),
            sin, cos, rope_mode=StringAttr.get("contiguous_halves"), loc=loc(f"{p}q_rope"), ip=ip,
        ).output
        k_rot = top.RopeOp(
            T([1, 1, kvh, rot_dim]),
            _sl(m, top, loc, [1, 1, kvh, rot_dim], k, [0, 0, 0, 0], [1, 1, kvh, rot_dim], f"{p}kr"),
            sin, cos, rope_mode=StringAttr.get("contiguous_halves"), loc=loc(f"{p}k_rope"), ip=ip,
        ).output
    else:
        q_rot = emit_rope_explicit_L(m, f"{p}q_rope", _sl(m, top, loc, [1, L, qh, rot_dim], q, [0, 0, 0, 0], [1, L, qh, rot_dim], f"{p}qr"), cos, sin, L, qh, rot_dim)
        k_rot = emit_rope_explicit_L(m, f"{p}k_rope", _sl(m, top, loc, [1, L, kvh, rot_dim], k, [0, 0, 0, 0], [1, L, kvh, rot_dim], f"{p}kr"), cos, sin, L, kvh, rot_dim)

    q_out = top.ConcatOp(
        T([1, L, qh, hd]),
        [q_rot, _sl(m, top, loc, [1, L, qh, hd - rot_dim], q, [0, 0, 0, rot_dim], [1, L, qh, hd], f"{p}qp")],
        axis=3, loc=loc(f"{p}q_cat"), ip=ip,
    ).output
    k_out = top.ConcatOp(
        T([1, L, kvh, hd]),
        [k_rot, _sl(m, top, loc, [1, L, kvh, hd - rot_dim], k, [0, 0, 0, rot_dim], [1, L, kvh, hd], f"{p}kp")],
        axis=3, loc=loc(f"{p}k_cache"), ip=ip,
    ).output
    return q_out, k_out, v, gate_raw


def emit_attn_post_L(m, lid: int, res_in, fa_out, gate_raw, meta: dict, cfg: dict, L: int):
    """Full-attention post-FA subgraph: Sigmoid(gate) * fa -> o_proj -> +res -> Dense MLP."""
    loc, _, top, _, _ = _mlir_env()
    tc = _text_cfg(cfg)
    hidden, qh, hd = int(tc["hidden_size"]), int(tc["num_attention_heads"]), int(tc["head_dim"])
    qdim = qh * hd
    p, T, ip = f"L{lid:02d}.", m.get_tensor_type, m.insert_point

    gate = top.SigmoidOp(T([1, L, qdim]), gate_raw, loc=loc(f"{p}g_sig"), ip=ip).output
    fa_g = top.MulOp(T([1, L, qdim]), [fa_out, gate], loc=loc(f"{p}fag"), ip=ip).output
    o = emit_linear(m, f"{p}o_proj", fa_g, [1, L, hidden], meta)
    res = top.AddOp(T([1, L, hidden]), [res_in, o], loc=loc(f"{p}attn_add"), ip=ip).output
    return emit_dense_mlp_L(m, p, res, meta, cfg, L)


def emit_static_chunk_gdn(m, q, k, v, g, beta, rec0, gdn_consts, L: int,
                          kh: int = 16, vh: int = 32, d: int = 128, C: int = 32, prefix: str = "gdn."):
    """Pure static 4-core MLIR ChunkGatedDeltaRule with 3D [N*vh, C, ...] batching
    and direct Schur-complement apply for C >= 32 (avoiding the final CxC doubling pair)."""
    loc, StringAttr, top, _, _ = _mlir_env()
    T, ip = m.get_tensor_type, m.insert_point
    assert L % C == 0, f"L={L} must be divisible by C={C}"
    N = L // C
    B = N * vh
    scale = 1.0 / math.sqrt(d)
    p = prefix
    w_tril_t, w_tril_inc, w_bm, w_eye = gdn_consts
    schur_apply_last = (C >= 32)
    n_steps = int(math.log2(C))
    stop_step = (n_steps - 1) if schur_apply_last else n_steps

    def l2norm(x, heads, tag, mult=1.0):
        sq = top.MulOp(T([1, L, heads, d]), [x, x], loc=loc(f"{p}{tag}_sq"), ip=ip).output
        sm = top.ReduceOp(T([1, L, heads, 1]), sq, axes=[3], keepdims=True, mode=StringAttr.get("ReduceSum"), loc=loc(f"{p}{tag}_sm"), ip=ip).output
        sm_e = top.AddConstOp(T([1, L, heads, 1]), sm, const_val=1e-6, loc=loc(f"{p}{tag}_eps"), ip=ip).output
        inv = top.RsqrtOp(T([1, L, heads, 1]), sm_e, loc=loc(f"{p}{tag}_rsq"), ip=ip).output
        if mult != 1.0:
            inv = top.MulConstOp(T([1, L, heads, 1]), inv, const_val=mult, loc=loc(f"{p}{tag}_sc"), ip=ip).output
        return top.MulOp(T([1, L, heads, d]), [x, inv], loc=loc(f"{p}{tag}_n"), ip=ip).output

    qn = l2norm(q, kh, "q", scale)
    kn = l2norm(k, kh, "k", 1.0)
    rep = vh // kh

    def perm_then_rep(x, tag):
        xr = top.ReshapeOp(T([N, C, kh, d]), x, shape=[N, C, kh, d], loc=loc(f"{p}{tag}_r"), ip=ip).output
        xp = top.PermuteOp(T([N, kh, C, d]), xr, order=[0, 2, 1, 3], loc=loc(f"{p}{tag}_p"), ip=ip).output
        if rep == 1:
            return top.ReshapeOp(T([B, C, d]), xp, shape=[B, C, d], loc=loc(f"{p}{tag}c"), ip=ip).output
        x5 = top.ReshapeOp(T([N, kh, 1, C * d]), xp, shape=[N, kh, 1, C * d], loc=loc(f"{p}{tag}_5"), ip=ip).output
        xc = top.ConcatOp(T([N, kh, rep, C * d]), [x5] * rep, axis=2, loc=loc(f"{p}{tag}_c"), ip=ip).output
        return top.ReshapeOp(T([B, C, d]), xc, shape=[B, C, d], loc=loc(f"{p}{tag}c"), ip=ip).output

    qc = perm_then_rep(qn, "q")
    kc = perm_then_rep(kn, "k")
    vc4 = top.PermuteOp(T([N, vh, C, d]), top.ReshapeOp(T([N, C, vh, d]), v, shape=[N, C, vh, d], loc=loc(f"{p}vr"), ip=ip).output, order=[0, 2, 1, 3], loc=loc(f"{p}vc4"), ip=ip).output
    vc = top.ReshapeOp(T([B, C, d]), vc4, shape=[B, C, d], loc=loc(f"{p}vc"), ip=ip).output
    gc = top.PermuteOp(T([N, vh, C]), top.ReshapeOp(T([N, C, vh]), g, shape=[N, C, vh], loc=loc(f"{p}gr"), ip=ip).output, order=[0, 2, 1], loc=loc(f"{p}gc"), ip=ip).output
    bc = top.PermuteOp(T([N, vh, C]), top.ReshapeOp(T([N, C, vh]), beta, shape=[N, C, vh], loc=loc(f"{p}br"), ip=ip).output, order=[0, 2, 1], loc=loc(f"{p}bc"), ip=ip).output

    gc_2d = top.ReshapeOp(T([B, C]), gc, shape=[B, C], loc=loc(f"{p}gc2"), ip=ip).output
    gcum_2d = top.MatMulOp(T([B, C]), gc_2d, w_tril_t, m.none_op, loc=loc(f"{p}gcum_mm"), ip=ip).output

    bc_e = top.ReshapeOp(T([B, C, 1]), bc, shape=[B, C, 1], loc=loc(f"{p}bc4"), ip=ip).output
    k_beta = top.MulOp(T([B, C, d]), [kc, bc_e], loc=loc(f"{p}kb"), ip=ip).output
    v_beta = top.MulOp(T([B, C, d]), [vc, bc_e], loc=loc(f"{p}vb"), ip=ip).output

    gi = top.ReshapeOp(T([B, C, 1]), gcum_2d, shape=[B, C, 1], loc=loc(f"{p}gi"), ip=ip).output
    gj = top.ReshapeOp(T([B, 1, C]), gcum_2d, shape=[B, 1, C], loc=loc(f"{p}gj"), ip=ip).output
    w_tril_inc_s = top.ReshapeOp(T([1, C, C]), w_tril_inc, shape=[1, C, C], loc=loc(f"{p}wtis"), ip=ip).output
    w_eye_s = top.ReshapeOp(T([1, C, C]), w_eye, shape=[1, C, C], loc=loc(f"{p}weys"), ip=ip).output

    gdiff = top.SubOp(T([B, C, C]), [gi, gj], loc=loc(f"{p}gdiff"), ip=ip).output
    gdiff_inc = top.MulOp(T([B, C, C]), [gdiff, w_tril_inc_s], loc=loc(f"{p}gd_inc"), ip=ip).output
    exp_inc = top.ExpOp(T([B, C, C]), gdiff_inc, loc=loc(f"{p}exp_inc"), ip=ip).output
    dec_inc = top.MulOp(T([B, C, C]), [exp_inc, w_tril_inc_s], loc=loc(f"{p}dec_inc"), ip=ip).output

    kk = top.MatMulOp(T([B, C, C]), k_beta, kc, m.none_op, right_transpose=True, loc=loc(f"{p}kk"), ip=ip).output
    kk_exp = top.MulOp(T([B, C, C]), [kk, exp_inc], loc=loc(f"{p}kkd"), ip=ip).output
    qk = top.MatMulOp(T([B, C, C]), qc, kc, m.none_op, right_transpose=True, loc=loc(f"{p}qk"), ip=ip).output
    attn_intra = top.MulOp(T([B, C, C]), [qk, dec_inc], loc=loc(f"{p}aint"), ip=ip).output

    m0 = top.ReshapeOp(T([1, C, C]), _sl(m, top, loc, [1, 1, C, C], w_bm, [0, 0, 0, 0], [1, 1, C, C], f"{p}bm0"), shape=[1, C, C], loc=loc(f"{p}bm0r"), ip=ip).output
    l0 = top.MulOp(T([B, C, C]), [kk_exp, m0], loc=loc(f"{p}L0"), ip=ip).output
    A = top.SubOp(T([B, C, C]), [w_eye_s, l0], loc=loc(f"{p}D1"), ip=ip).output
    for s in range(1, stop_step):
        ms = top.ReshapeOp(T([1, C, C]), _sl(m, top, loc, [1, 1, C, C], w_bm, [s, 0, 0, 0], [s + 1, 1, C, C], f"{p}bm{s}"), shape=[1, C, C], loc=loc(f"{p}bm{s}r"), ip=ip).output
        ls = top.MulOp(T([B, C, C]), [kk_exp, ms], loc=loc(f"{p}L{s}"), ip=ip).output
        al = top.MatMulOp(T([B, C, C]), A, ls, m.none_op, loc=loc(f"{p}AL{s}"), ip=ip).output
        ala = top.MatMulOp(T([B, C, C]), al, A, m.none_op, loc=loc(f"{p}ALA{s}"), ip=ip).output
        A = top.SubOp(T([B, C, C]), [A, ala], loc=loc(f"{p}D{s+1}"), ip=ip).output

    exp_g = top.ExpOp(T([B, C, 1]), gi, loc=loc(f"{p}expg"), ip=ip).output
    kbg = top.MulOp(T([B, C, d]), [k_beta, exp_g], loc=loc(f"{p}kbg"), ip=ip).output
    X = top.ConcatOp(T([B, C, 2 * d]), [v_beta, kbg], axis=2, loc=loc(f"{p}X"), ip=ip).output
    if schur_apply_last:
        H = C // 2
        B0 = _sl(m, top, loc, [B, H, H], A, [0, 0, 0], [B, H, H], f"{p}B0")
        B1 = _sl(m, top, loc, [B, H, H], A, [0, H, H], [B, C, C], f"{p}B1")
        Cb = _sl(m, top, loc, [B, H, H], kk_exp, [0, H, 0], [B, C, H], f"{p}Cb")
        X0 = _sl(m, top, loc, [B, H, 2 * d], X, [0, 0, 0], [B, H, 2 * d], f"{p}X0")
        X1 = _sl(m, top, loc, [B, H, 2 * d], X, [0, H, 0], [B, C, 2 * d], f"{p}X1")
        Y0 = top.MatMulOp(T([B, H, 2 * d]), B0, X0, m.none_op, loc=loc(f"{p}Y0"), ip=ip).output
        CY0 = top.MatMulOp(T([B, H, 2 * d]), Cb, Y0, m.none_op, loc=loc(f"{p}CY0"), ip=ip).output
        X1m = top.SubOp(T([B, H, 2 * d]), [X1, CY0], loc=loc(f"{p}X1m"), ip=ip).output
        Y1 = top.MatMulOp(T([B, H, 2 * d]), B1, X1m, m.none_op, loc=loc(f"{p}Y1"), ip=ip).output
        uw = top.ConcatOp(T([B, C, 2 * d]), [Y0, Y1], axis=1, loc=loc(f"{p}uw"), ip=ip).output
    else:
        uw = top.MatMulOp(T([B, C, 2 * d]), A, X, m.none_op, loc=loc(f"{p}uw"), ip=ip).output
    u = _sl(m, top, loc, [B, C, d], uw, [0, 0, 0], [B, C, d], f"{p}u")
    w = _sl(m, top, loc, [B, C, d], uw, [0, 0, d], [B, C, 2 * d], f"{p}w")

    q_exp = top.MulOp(T([B, C, d]), [qc, exp_g], loc=loc(f"{p}qexp"), ip=ip).output
    g_last = _sl(m, top, loc, [B, 1, 1], gi, [0, C - 1, 0], [B, C, 1], f"{p}glast")
    g_last_exp = top.ExpOp(T([B, 1, 1]), g_last, loc=loc(f"{p}glexp"), ip=ip).output
    k_dec_s = top.ExpOp(T([B, C, 1]), top.SubOp(T([B, C, 1]), [g_last, gi], loc=loc(f"{p}glsub"), ip=ip).output, loc=loc(f"{p}kds"), ip=ip).output
    k_dec = top.MulOp(T([B, C, d]), [kc, k_dec_s], loc=loc(f"{p}kdec"), ip=ip).output
    k_dec_t = top.PermuteOp(T([B, d, C]), k_dec, order=[0, 2, 1], loc=loc(f"{p}kdect"), ip=ip).output

    u4 = top.ReshapeOp(T([N, vh, C, d]), u, shape=[N, vh, C, d], loc=loc(f"{p}u4"), ip=ip).output
    w4 = top.ReshapeOp(T([N, vh, C, d]), w, shape=[N, vh, C, d], loc=loc(f"{p}w4"), ip=ip).output
    qe4 = top.ReshapeOp(T([N, vh, C, d]), q_exp, shape=[N, vh, C, d], loc=loc(f"{p}qe4"), ip=ip).output
    ai4 = top.ReshapeOp(T([N, vh, C, C]), attn_intra, shape=[N, vh, C, C], loc=loc(f"{p}ai4"), ip=ip).output
    kdt4 = top.ReshapeOp(T([N, vh, d, C]), k_dec_t, shape=[N, vh, d, C], loc=loc(f"{p}kdect4"), ip=ip).output
    gl4 = top.ReshapeOp(T([N, vh, 1, 1]), g_last_exp, shape=[N, vh, 1, 1], loc=loc(f"{p}gl4"), ip=ip).output

    # Materialize 3D S so canonicalizer cannot fold rec0 back to 4D [1, vh, d, d]
    S = top.MulConstOp(
        T([vh, d, d]),
        top.ReshapeOp(T([vh, d, d]), rec0, shape=[vh, d, d], loc=loc(f"{p}S0"), ip=ip).output,
        const_val=1.0, loc=loc(f"{p}S0m"), ip=ip,
    ).output
    out_chunks = []
    for c in range(N):
        u_c = top.ReshapeOp(T([vh, C, d]), _sl(m, top, loc, [1, vh, C, d], u4, [c, 0, 0, 0], [c + 1, vh, C, d], f"{p}us{c}"), shape=[vh, C, d], loc=loc(f"{p}ur{c}"), ip=ip).output
        w_c = top.ReshapeOp(T([vh, C, d]), _sl(m, top, loc, [1, vh, C, d], w4, [c, 0, 0, 0], [c + 1, vh, C, d], f"{p}ws{c}"), shape=[vh, C, d], loc=loc(f"{p}wr{c}"), ip=ip).output
        qe_c = top.ReshapeOp(T([vh, C, d]), _sl(m, top, loc, [1, vh, C, d], qe4, [c, 0, 0, 0], [c + 1, vh, C, d], f"{p}qs{c}"), shape=[vh, C, d], loc=loc(f"{p}qr{c}"), ip=ip).output
        ai_c = top.ReshapeOp(T([vh, C, C]), _sl(m, top, loc, [1, vh, C, C], ai4, [c, 0, 0, 0], [c + 1, vh, C, C], f"{p}as{c}"), shape=[vh, C, C], loc=loc(f"{p}ar{c}"), ip=ip).output
        kdt_c = top.ReshapeOp(T([vh, d, C]), _sl(m, top, loc, [1, vh, d, C], kdt4, [c, 0, 0, 0], [c + 1, vh, d, C], f"{p}ks{c}"), shape=[vh, d, C], loc=loc(f"{p}kr{c}"), ip=ip).output
        gl_c = top.ReshapeOp(T([vh, 1, 1]), _sl(m, top, loc, [1, vh, 1, 1], gl4, [c, 0, 0, 0], [c + 1, vh, 1, 1], f"{p}gs{c}"), shape=[vh, 1, 1], loc=loc(f"{p}gr{c}"), ip=ip).output

        wq_c = top.ConcatOp(T([vh, 2 * C, d]), [w_c, qe_c], axis=1, loc=loc(f"{p}wqc{c}"), ip=ip).output
        wqS = top.MatMulOp(T([vh, 2 * C, d]), wq_c, S, m.none_op, loc=loc(f"{p}wqS{c}"), ip=ip).output
        ws = _sl(m, top, loc, [vh, C, d], wqS, [0, 0, 0], [vh, C, d], f"{p}wS{c}")
        o_inter = _sl(m, top, loc, [vh, C, d], wqS, [0, C, 0], [vh, 2 * C, d], f"{p}oi{c}")
        v_new = top.SubOp(T([vh, C, d]), [u_c, ws], loc=loc(f"{p}vn{c}"), ip=ip).output
        o_intra = top.MatMulOp(T([vh, C, d]), ai_c, v_new, m.none_op, loc=loc(f"{p}oa{c}"), ip=ip).output
        o_c = top.AddOp(T([vh, C, d]), [o_inter, o_intra], loc=loc(f"{p}oc{c}"), ip=ip).output
        out_chunks.append(top.ReshapeOp(T([1, vh, C, d]), o_c, shape=[1, vh, C, d], loc=loc(f"{p}or{c}"), ip=ip).output)

        kv_upd = top.MatMulOp(T([vh, d, d]), kdt_c, v_new, m.none_op, loc=loc(f"{p}kvu{c}"), ip=ip).output
        S_dec = top.MulOp(T([vh, d, d]), [S, gl_c], loc=loc(f"{p}Sd{c}"), ip=ip).output
        sn_name = f"{p}Sn_last" if c == N - 1 else f"{p}Sn{c}"
        S = top.AddOp(T([vh, d, d]), [S_dec, kv_upd], loc=loc(sn_name), ip=ip).output

    if N == 1:
        out_r = top.PermuteOp(T([1, L, vh, d]), out_chunks[0], order=[0, 2, 1, 3], loc=loc(f"{p}or_out"), ip=ip).output
    else:
        # Tree-concat in groups of <= 8 chunks to stay safely within tpu-mlir ConcatOp fan-in limits
        if N <= 8:
            out_4d = top.ConcatOp(T([N, vh, C, d]), out_chunks, axis=0, loc=loc(f"{p}ocat"), ip=ip).output
        else:
            groups = []
            for gi in range(0, N, 8):
                grp = out_chunks[gi:gi + 8]
                if len(grp) == 1:
                    groups.append(grp[0])
                else:
                    groups.append(top.ConcatOp(
                        T([len(grp), vh, C, d]), grp, axis=0, loc=loc(f"{p}ocat_g{gi // 8}"), ip=ip
                    ).output)
            out_4d = top.ConcatOp(T([N, vh, C, d]), groups, axis=0, loc=loc(f"{p}ocat"), ip=ip).output
        out_p = top.PermuteOp(T([N, C, vh, d]), out_4d, order=[0, 2, 1, 3], loc=loc(f"{p}op"), ip=ip).output
        out_r = top.ReshapeOp(T([1, L, vh, d]), out_p, shape=[1, L, vh, d], loc=loc(f"{p}or_out"), ip=ip).output
    S_out = top.ReshapeOp(T([1, vh, d, d]), S, shape=[1, vh, d, d], loc=loc(f"{p}Sout"), ip=ip).output
    return out_r, S_out


# ---------------------------------------------------------------------------
# Zero-duplication weight sharing (remap_final_mlir_to_stage)
# ---------------------------------------------------------------------------

def parse_final_mlir_weights(mlir_text: str):
    """Extract (coeff_addr, coeff_size, weight_file, loc_map, weights_by_name, raw_lines_by_name)."""
    m_ca = re.search(r"module\.coeff_addr\s*=\s*(\d+)\s*:\s*i64", mlir_text)
    m_cs = re.search(r"module\.coeff_size\s*=\s*(\d+)\s*:\s*i64", mlir_text)
    m_wf = re.search(r'module\.weight_file\s*=\s*"([^"]+)"', mlir_text)
    if not (m_ca and m_cs and m_wf):
        raise ValueError("Missing coeff_addr / coeff_size / weight_file in final.mlir")
    locs = dict(re.findall(r"(#loc\d+)\s*=\s*loc\(\"([^\"]+)\"\)", mlir_text))
    by_name, lines_by_name = {}, {}
    for ln in mlir_text.splitlines():
        if '"top.Weight"()' not in ln:
            continue
        m = re.search(r'->\s*tensor<([^,]+),\s*(\d+)\s*:\s*i64>\s*loc\((#loc\d+)\)', ln)
        if not m:
            continue
        tshape, addr, lid = m.group(1), int(m.group(2)), m.group(3)
        name = locs[lid]
        by_name[name] = (tshape, addr)
        lines_by_name[name] = (ln, tshape, addr, lid)
    return int(m_ca.group(1)), int(m_cs.group(1)), m_wf.group(1), locs, by_name, lines_by_name


def remap_final_mlir_to_stage(pf_mlir_path: Path, stage_mlir_path: Path,
                              stage_npz_abs: str, out_mlir_path: Path):
    """Remap all top.Weight addresses in `pf_mlir` to `stage_mlir`'s coeff_mem and inject
    unused stage weights into subfunc_0 so `CreateCoeffMem` emits a byte-identical coeff blob."""
    st_txt = stage_mlir_path.read_text()
    pf_txt = pf_mlir_path.read_text()
    st_ca, st_cs, _, _, st_w, st_lines = parse_final_mlir_weights(st_txt)
    pf_ca, pf_size, _, _, pf_w, pf_lines = parse_final_mlir_weights(pf_txt)
    if st_ca != pf_ca:
        raise ValueError(f"coeff_addr mismatch: {st_ca} vs {pf_ca}")

    missing, mismatch, addr_map = [], [], {}
    # Lowering clones shared scalar/tap constants for different row consumers.
    # Fold those clones before codegen, including all uses of their old addresses.
    aliases = {}
    if "qwen35_cb_" in pf_mlir_path.name:
        lines = pf_lines
        for name, (line, shape, addr, _) in lines.items():
            canonical = re.sub(r"^L\d+\.row\d+\.(?:cm\d+|gmul)(?=L\d+\.)", "", name)
            if canonical == name:
                continue
            original, orig_shape, _, _ = lines[canonical]
            if shape != orig_shape:
                raise ValueError(f"Invalid row constant {name}")
            aliases[line.split()[0]] = original.split()[0]
            addr_map[addr] = st_w[canonical][1]
            pf_txt = pf_txt.replace(line + "\n", "")
            del pf_w[name]
        pf_txt = re.sub(r"%\d+\b", lambda m: aliases.get(m[0], m[0]), pf_txt)
    for name, (tshape, old_addr) in pf_w.items():
        if name not in st_w:
            missing.append(name)
        elif st_w[name][0] != tshape:
            mismatch.append((name, tshape, st_w[name][0]))
        else:
            addr_map[old_addr] = st_w[name][1]
    if missing:
        raise ValueError(f"Weights in {pf_mlir_path.name} missing from stage: {missing[:10]}")
    if mismatch:
        raise ValueError(f"Weight shape/dtype mismatch in {pf_mlir_path.name}: {mismatch[:10]}")

    max_loc = max(int(x) for x in re.findall(r"#loc(\d+)", pf_txt))
    max_ssa = max(int(x) for x in re.findall(r"%(\d+)\s*=", pf_txt))

    out_txt = re.sub(r"module\.coeff_size\s*=\s*\d+\s*:\s*i64", f"module.coeff_size = {st_cs} : i64", pf_txt)
    out_txt = re.sub(r'module\.weight_file\s*=\s*"[^"]+"', f'module.weight_file = "{stage_npz_abs}"', out_txt)

    addr_re = re.compile(r"(,\s*)(\d+)(\s*:\s*i64>)")
    # A CoreSplit result points *inside* the parent's storage. Relocate the
    # whole range, or cores 1..3 will read unrelated weights after deduplication.
    bases = sorted(addr_map)

    def relocate(match):
        addr = int(match[2])
        if not (pf_ca <= addr < pf_ca + pf_size):
            return match[0]
        idx = bisect.bisect_right(bases, addr) - 1
        if idx < 0:
            raise ValueError(f"Unmapped coefficient address {addr}")
        start = bases[idx]
        return f"{match[1]}{addr_map[start] + addr - start}{match[3]}"

    out_txt = addr_re.sub(relocate, out_txt)

    extra_ops, extra_locs = [], []
    for name, (raw_ln, tshape, addr, _) in st_lines.items():
        if name in pf_w:
            continue
        max_loc += 1
        max_ssa += 1
        attr_m = re.search(r'"top\.Weight"\(\)(\s*\{[^}]*\})?', raw_ln)
        attrs = attr_m.group(1) or ""
        extra_ops.append(f'      %{max_ssa} = "top.Weight"(){attrs} : () -> tensor<{tshape}, {addr} : i64> loc(#loc{max_loc})')
        extra_locs.append(f'#loc{max_loc} = loc("{name}")')

    m_sf0 = re.search(r"(func\.func @subfunc_0[^\n]+\{\n)", out_txt)
    if not m_sf0:
        raise ValueError(f"subfunc_0 not found in {pf_mlir_path}")
    ins_pos = m_sf0.end()
    out_txt = out_txt[:ins_pos] + "\n".join(extra_ops) + "\n" + out_txt[ins_pos:]
    out_txt = out_txt.rstrip() + "\n" + "\n".join(extra_locs) + "\n"
    out_mlir_path.write_text(out_txt)
    return len(pf_w), len(extra_ops), st_cs


def _fold_bmodel(acc_bm: Path, bm_path: Path, work_dir: Path):
    if not acc_bm.exists():
        bm_path.replace(acc_bm)
    else:
        tmp_acc = work_dir / "_acc_tmp.bmodel"
        subprocess.run(["model_tool", "--combine", str(acc_bm), str(bm_path), "-o", str(tmp_acc)], check=True)
        bm_path.unlink(missing_ok=True)
        tmp_acc.replace(acc_bm)


def _deploy_and_remap(sub: Path, mlir_text: str, net_name: str,
                      stage_final: Path, stage_npz_abs: str, out_bm: Path, target: str,
                      qtable: Path | None = None):
    """Run model_deploy up to final.mlir, remap weights to stage coeff_mem, and codegen."""
    sub.mkdir(parents=True, exist_ok=True)
    (sub / f"{net_name}.mlir").write_text(mlir_text)
    tmp_bm = sub / f"{net_name}_raw.bmodel"
    cmd = [
        "model_deploy.py", "--mlir", f"{net_name}.mlir", "--chip", target, "--num_core", "4",
        "--quantize", "W4BF16", "--q_group_size", "128", "--q_symmetric",
        "--quant_input", "--quant_output", "--model", str(tmp_bm.resolve()),
    ]
    if qtable is not None:
        cmd.extend(["--quantize_table", str(qtable.resolve())])
    subprocess.run(cmd, cwd=sub, check=True)
    tmp_bm.unlink(missing_ok=True)
    pf_final = sub / f"{net_name}_{target}_w4bf16_final.mlir"
    rm_mlir = sub / f"{net_name}_remapped.mlir"
    remap_final_mlir_to_stage(pf_final, stage_final, stage_npz_abs, rm_mlir)
    env = os.environ.copy()
    env.setdefault("PPL_WORK_PATH", str(sub.resolve()))
    subprocess.run([
        "tpuc-opt", str(rm_mlir.resolve()),
        f"--codegen=model_file={out_bm.resolve()} embed_debug_info=False model_version=latest bmodel_only=False gdma_check=False rvti=False",
        "-o", "/dev/null",
    ], cwd=sub, env=env, check=True)
    for npz in sub.glob("*.npz"):
        npz.unlink(missing_ok=True)
    return out_bm


# ---------------------------------------------------------------------------
# Per-layer Prefill builders (bundled zero-copy into their owning shift stage)
# ---------------------------------------------------------------------------

def _build_and_fold_lin_prefill(lid: int, sdir: Path, stage_final: Path | None, stage_npz: str | None,
                                acc_bm: Path, meta: dict, cfg: dict, prefill_lens,
                                target: str, platform, only_mlir: bool, mlirs: list,
                                qtable: Path | None = None):
    loc, _, top, MLIRImporter, _ = _mlir_env()
    tc = _text_cfg(cfg)
    hidden = int(tc["hidden_size"])
    kh, vh, hd = int(tc["linear_num_key_heads"]), int(tc["linear_num_value_heads"]), int(tc["linear_key_head_dim"])
    ck = int(tc["linear_conv_kernel_dim"])
    cdim, vdim = 2 * kh * hd + vh * hd, vh * hd
    pf_pre, pf_post = f"qwen35_pf_L{lid}_pre", f"qwen35_pf_L{lid}_post"

    for L in prefill_lens:
        sub_pre = sdir / f"pf_L{lid}_pre_n{L}"
        sub_pre.mkdir(exist_ok=True)
        in_sh = [[1, L, hidden], [1, ck, cdim]]
        out_sh = [[1, L, kh, hd], [1, L, kh, hd], [1, L, vh, hd], [1, L, vh], [1, L, vh],
                  [1, L, vdim], [1, ck, cdim]]
        with MLIRImporter(in_sh, out_sh, pf_pre, platform, ["F32"] * 2, weight_file="../w.npz") as m:
            x = top.MulConstOp(m.get_tensor_type([1, L, hidden]), m.create_input_op(loc("x"), 0),
                               const_val=1.0, loc=loc("in0_bf16"), ip=m.insert_point).output
            c_in = m.create_input_op(loc("c"), 1)
            outs = emit_lin_pre_L(m, lid, x, c_in, meta, cfg, L)
            m.create_return_op(list(outs))
            mlir_txt = m.print_module()
            mp = sub_pre / f"{pf_pre}.mlir"
            mp.write_text(mlir_txt)
            mlirs.append(mp)
        if not only_mlir:
            bm = _deploy_and_remap(sub_pre, mlir_txt, pf_pre, stage_final, stage_npz,
                                   sub_pre / f"{pf_pre}.bmodel", target, qtable=qtable)
            _fold_bmodel(acc_bm, bm, sdir)

        sub_post = sdir / f"pf_L{lid}_post_n{L}"
        sub_post.mkdir(exist_ok=True)
        in_sh = [[1, L, hidden], [1, L, vh, hd], [1, L, vdim]]
        out_sh = [[1, L, hidden]]
        with MLIRImporter(in_sh, out_sh, pf_post, platform, ["F32"] * 3, weight_file="../w.npz") as m:
            res_in = top.MulConstOp(m.get_tensor_type([1, L, hidden]), m.create_input_op(loc("res_in"), 0),
                                    const_val=1.0, loc=loc("in0_bf16"), ip=m.insert_point).output
            core_in = m.create_input_op(loc("core"), 1)
            z_in = m.create_input_op(loc("z_silu"), 2)
            out = emit_lin_post_L(m, lid, res_in, core_in, z_in, meta, cfg, L)
            m.create_return_op([out])
            mlir_txt = m.print_module()
            mp = sub_post / f"{pf_post}.mlir"
            mp.write_text(mlir_txt)
            mlirs.append(mp)
        if not only_mlir:
            bm = _deploy_and_remap(sub_post, mlir_txt, pf_post, stage_final, stage_npz,
                                   sub_post / f"{pf_post}.bmodel", target, qtable=qtable)
            _fold_bmodel(acc_bm, bm, sdir)


def _build_and_fold_attn_pre_prefill(alid: int, sdir: Path, stage_final: Path | None, stage_npz: str | None,
                                     acc_bm: Path, meta: dict, cfg: dict, prefill_lens,
                                     target: str, platform, only_mlir: bool, mlirs: list,
                                     qtable: Path | None = None):
    loc, _, top, MLIRImporter, _ = _mlir_env()
    tc = _text_cfg(cfg)
    hidden = int(tc["hidden_size"])
    qh, kvh, hd, rot_dim = int(tc["num_attention_heads"]), int(tc["num_key_value_heads"]), int(tc["head_dim"]), _rotary_dim(tc)
    qdim = qh * hd
    pf_pre = f"qwen35_pf_L{alid}_pre"

    for L in prefill_lens:
        sub_pre = sdir / f"pf_L{alid}_pre_n{L}"
        sub_pre.mkdir(exist_ok=True)
        in_sh = [[1, L, hidden], [1, L, 1, rot_dim], [1, L, 1, rot_dim]]
        out_sh = [[1, L, qh, hd], [1, L, kvh, hd], [1, L, kvh, hd], [1, L, qdim]]
        with MLIRImporter(in_sh, out_sh, pf_pre, platform, ["F32"] * 3, weight_file="../w.npz") as m:
            x = top.MulConstOp(m.get_tensor_type([1, L, hidden]), m.create_input_op(loc("x"), 0),
                               const_val=1.0, loc=loc("in0_bf16"), ip=m.insert_point).output
            cos, sin = m.create_input_op(loc("cos"), 1), m.create_input_op(loc("sin"), 2)
            q_o, k_o, v_o, g_o = emit_attn_pre_L(m, alid, x, cos, sin, meta, cfg, L)
            m.create_return_op([q_o, k_o, v_o, g_o])
            mlir_txt = m.print_module()
            mp = sub_pre / f"{pf_pre}.mlir"
            mp.write_text(mlir_txt)
            mlirs.append(mp)
        if not only_mlir:
            bm = _deploy_and_remap(sub_pre, mlir_txt, pf_pre, stage_final, stage_npz,
                                   sub_pre / f"{pf_pre}.bmodel", target, qtable=qtable)
            _fold_bmodel(acc_bm, bm, sdir)


def _build_and_fold_attn_post_prefill(alid: int, sdir: Path, stage_final: Path | None, stage_npz: str | None,
                                      acc_bm: Path, meta: dict, cfg: dict, prefill_lens,
                                      target: str, platform, only_mlir: bool, mlirs: list,
                                      qtable: Path | None = None):
    loc, _, top, MLIRImporter, _ = _mlir_env()
    tc = _text_cfg(cfg)
    hidden, qh, hd = int(tc["hidden_size"]), int(tc["num_attention_heads"]), int(tc["head_dim"])
    qdim = qh * hd
    pf_post = f"qwen35_pf_L{alid}_post"

    for L in prefill_lens:
        sub_post = sdir / f"pf_L{alid}_post_n{L}"
        sub_post.mkdir(exist_ok=True)
        in_sh = [[1, L, hidden], [1, L, qdim], [1, L, qdim]]
        out_sh = [[1, L, hidden]]
        with MLIRImporter(in_sh, out_sh, pf_post, platform, ["F32"] * 3, weight_file="../w.npz") as m:
            res_in = top.MulConstOp(m.get_tensor_type([1, L, hidden]), m.create_input_op(loc("res_in"), 0),
                                    const_val=1.0, loc=loc("in0_bf16"), ip=m.insert_point).output
            fa_in = m.create_input_op(loc("fa"), 1)
            g_in = top.MulConstOp(m.get_tensor_type([1, L, qdim]), m.create_input_op(loc("gate"), 2),
                                  const_val=1.0, loc=loc("g_bf16"), ip=m.insert_point).output
            out = emit_attn_post_L(m, alid, res_in, fa_in, g_in, meta, cfg, L)
            m.create_return_op([out])
            mlir_txt = m.print_module()
            mp = sub_post / f"{pf_post}.mlir"
            mp.write_text(mlir_txt)
            mlirs.append(mp)
        if not only_mlir:
            bm = _deploy_and_remap(sub_post, mlir_txt, pf_post, stage_final, stage_npz,
                                   sub_post / f"{pf_post}.bmodel", target, qtable=qtable)
            _fold_bmodel(acc_bm, bm, sdir)


# ---------------------------------------------------------------------------
# Shifted 4-Core Static Decode Stages + Bundled Zero-Copy Prefill Builders
# ---------------------------------------------------------------------------

def build_shift_head(ckpt: Path, out_dir: Path, prefill_lens=DEFAULT_PREFILL_LENS,
                     chip: str = "cv84x6", only_mlir: bool = False):
    """Build `qwen35_shift_head.bmodel`: L0..L2 GDN + L3_PreFA + 7 zero-copy Prefill nets."""
    loc, _, top, MLIRImporter, Platform = _mlir_env()
    target = resolve_chip(chip)
    cfg = json.loads((Path(ckpt) / "config.json").read_text())
    tc = _text_cfg(cfg)
    hidden = int(tc["hidden_size"])
    kh, vh, hd = int(tc["linear_num_key_heads"]), int(tc["linear_num_value_heads"]), int(tc["linear_key_head_dim"])
    ck, cdim = int(tc["linear_conv_kernel_dim"]), 2 * kh * hd + vh * hd
    qh, kvh, ahd, rot_dim = int(tc["num_attention_heads"]), int(tc["num_key_value_heads"]), int(tc["head_dim"]), _rotary_dim(tc)
    qdim = qh * ahd

    r = SafetensorsReader(ckpt)
    prequantized = _is_prequantized(r)
    platform = Platform.LLM_QUANTIZED if prequantized else Platform.LLM
    net_name = "qwen35_shift_head"
    sdir = Path(out_dir) / "shift_head"
    sdir.mkdir(parents=True, exist_ok=True)
    final_bm = Path(out_dir) / f"{net_name}.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm

    wd, meta = {}, {}
    for lid in (0, 1, 2):
        add_lin_layer_weights(wd, meta, r, lid, cfg)
    add_attn_pre_weights(wd, meta, r, 3, cfg)
    np.savez(sdir / "w.npz", **wd)
    del wd
    q_txt = _write_qtable(sdir / "q.txt", bf16_qtable_lines(meta, prequantized=prequantized))

    mlirs = []
    acc_bm = sdir / "_acc.bmodel"
    acc_bm.unlink(missing_ok=True)
    sub = sdir / "dec"
    sub.mkdir(exist_ok=True)

    in_sh = [[1, 1, hidden], [3, ck, cdim], [1, vh, hd, hd], [1, vh, hd, hd], [1, vh, hd, hd],
             [1, 1, 1, rot_dim], [1, 1, 1, rot_dim]]
    out_sh = [[1, 1, hidden], [3, ck, cdim], [1, 1, 2 * qdim], [1, 1, kvh, ahd], [1, 1, kvh, ahd]]
    with MLIRImporter(in_sh, out_sh, net_name, platform, ["F32"] * len(in_sh), weight_file="../w.npz") as m:
        T, ip = m.get_tensor_type, m.insert_point
        x = top.MulConstOp(T([1, 1, hidden]), m.create_input_op(loc("input_states"), 0),
                           const_val=1.0, loc=loc("in0_bf16"), ip=ip).output
        c_all = m.create_input_op(loc("c012"), 1)
        r0, r1, r2 = m.create_input_op(loc("r0"), 2), m.create_input_op(loc("r1"), 3), m.create_input_op(loc("r2"), 4)
        cos, sin = m.create_input_op(loc("cos"), 5), m.create_input_op(loc("sin"), 6)

        c0 = _sl(m, top, loc, [1, ck, cdim], c_all, [0, 0, 0], [1, ck, cdim], "c0_sl")
        c1 = _sl(m, top, loc, [1, ck, cdim], c_all, [1, 0, 0], [2, ck, cdim], "c1_sl")
        c2 = _sl(m, top, loc, [1, ck, cdim], c_all, [2, 0, 0], [3, ck, cdim], "c2_sl")
        x, c0_o = emit_lin_layer_decode(m, 0, x, c0, r0, meta, cfg)
        x, c1_o = emit_lin_layer_decode(m, 1, x, c1, r1, meta, cfg)
        x, c2_o = emit_lin_layer_decode(m, 2, x, c2, r2, meta, cfg)
        c_out = top.ConcatOp(T([3, ck, cdim]), [c0_o, c1_o, c2_o], axis=0, loc=loc("c012_out"), ip=ip).output

        q3, k3, v3, g3 = emit_attn_pre_L(m, 3, x, cos, sin, meta, cfg, 1)
        q3f = top.ReshapeOp(T([1, 1, qdim]), q3, shape=[1, 1, qdim], loc=loc("q3f"), ip=ip).output
        qg3 = top.ConcatOp(T([1, 1, 2 * qdim]), [q3f, g3], axis=2, loc=loc("qg3"), ip=ip).output
        m.create_return_op([x, c_out, qg3, k3, v3])
        mp = sub / f"{net_name}.mlir"
        mp.write_text(m.print_module())
        mlirs.append(mp)

    stage_final, stage_npz = None, None
    if not only_mlir:
        bm = sub / f"{net_name}.bmodel"
        cmd = [
            "model_deploy.py", "--mlir", f"{net_name}.mlir", "--chip", target, "--num_core", "4",
            "--quantize", "W4BF16", "--q_group_size", "128", "--q_symmetric",
            "--quant_input", "--quant_output", "--model", f"{net_name}.bmodel",
        ]
        if q_txt is not None:
            cmd.extend(["--quantize_table", str(q_txt.resolve())])
        subprocess.run(cmd, cwd=sub, check=True)
        _fold_bmodel(acc_bm, bm, sdir)
        stage_final = sub / f"{net_name}_{target}_w4bf16_final.mlir"
        stage_npz = str((sub / f"{net_name}_tpu_addressed_{target}_w4bf16_weight.npz").resolve())

    for lid in (0, 1, 2):
        _build_and_fold_lin_prefill(lid, sdir, stage_final, stage_npz, acc_bm, meta, cfg, prefill_lens, target, platform, only_mlir, mlirs, qtable=q_txt)
    _build_and_fold_attn_pre_prefill(3, sdir, stage_final, stage_npz, acc_bm, meta, cfg, prefill_lens, target, platform, only_mlir, mlirs, qtable=q_txt)

    if only_mlir:
        return mlirs
    acc_bm.replace(final_bm)
    for p in sdir.rglob("*.npz"):
        p.unlink(missing_ok=True)
    return final_bm


def build_shift_stage(stage_idx: int, ckpt: Path, out_dir: Path, windows=DEFAULT_WINDOWS,
                      prefill_lens=DEFAULT_PREFILL_LENS, chip: str = "cv84x6", only_mlir: bool = False):
    """Build `qwen35_shift_stage_{s}.bmodel` (s=0..6):
    L(4s+3)_FA_Post (zero-Concat mk=win) + L(4s+4..4s+6) GDN + L(4s+7)_PreFA + 8 zero-copy Prefill nets.
    """
    loc, _, top, MLIRImporter, Platform = _mlir_env()
    target = resolve_chip(chip)
    cfg = json.loads((Path(ckpt) / "config.json").read_text())
    tc = _text_cfg(cfg)
    hidden = int(tc["hidden_size"])
    kh, vh, hd = int(tc["linear_num_key_heads"]), int(tc["linear_num_value_heads"]), int(tc["linear_key_head_dim"])
    ck, cdim = int(tc["linear_conv_kernel_dim"]), 2 * kh * hd + vh * hd
    qh, kvh, ahd, rot_dim = int(tc["num_attention_heads"]), int(tc["num_key_value_heads"]), int(tc["head_dim"]), _rotary_dim(tc)
    qdim = qh * ahd

    r = SafetensorsReader(ckpt)
    prequantized = _is_prequantized(r)
    platform = Platform.LLM_QUANTIZED if prequantized else Platform.LLM
    net_name = f"qwen35_shift_stage_{stage_idx}"
    sdir = Path(out_dir) / f"shift_stage_{stage_idx}"
    sdir.mkdir(parents=True, exist_ok=True)
    final_bm = Path(out_dir) / f"{net_name}.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm

    alid = 4 * stage_idx + 3
    next_alid = 4 * (stage_idx + 1) + 3
    lin_lids = [alid + 1, alid + 2, alid + 3]

    wd, meta = {}, {}
    add_attn_post_weights(wd, meta, r, alid, cfg)
    for lid in lin_lids:
        add_lin_layer_weights(wd, meta, r, lid, cfg)
    add_attn_pre_weights(wd, meta, r, next_alid, cfg)
    np.savez(sdir / "w.npz", **wd)
    del wd
    q_txt = _write_qtable(sdir / "q.txt", bf16_qtable_lines(meta, prequantized=prequantized))

    mlirs = []
    stage_final, stage_npz = None, None
    acc_bm = sdir / "_acc.bmodel"
    acc_bm.unlink(missing_ok=True)

    for win in windows:
        win = int(win)
        sub = sdir / f"w{win}"
        sub.mkdir(exist_ok=True)
        in_sh = [
            [1, 1, hidden], [1, 1, 2 * qdim],
            [1, win, kvh, ahd], [1, win, kvh, ahd], [1, 1, 1, win],
            [3, ck, cdim], [1, vh, hd, hd], [1, vh, hd, hd], [1, vh, hd, hd],
            [1, 1, 1, rot_dim], [1, 1, 1, rot_dim],
        ]
        out_sh = [[1, 1, hidden], [3, ck, cdim], [1, 1, 2 * qdim], [1, 1, kvh, ahd], [1, 1, kvh, ahd]]
        with MLIRImporter(in_sh, out_sh, net_name, platform, ["F32"] * len(in_sh), weight_file="../w.npz") as m:
            T, ip = m.get_tensor_type, m.insert_point
            res_in = top.MulConstOp(T([1, 1, hidden]), m.create_input_op(loc("res_in"), 0),
                                    const_val=1.0, loc=loc("in0_bf16"), ip=ip).output
            qg_in = m.create_input_op(loc("qg_in"), 1)
            hk, hv, mask = m.create_input_op(loc("hk"), 2), m.create_input_op(loc("hv"), 3), m.create_input_op(loc("mask"), 4)
            c_all = m.create_input_op(loc("c012"), 5)
            r0, r1, r2 = m.create_input_op(loc("r0"), 6), m.create_input_op(loc("r1"), 7), m.create_input_op(loc("r2"), 8)
            cos, sin = m.create_input_op(loc("cos"), 9), m.create_input_op(loc("sin"), 10)

            q_in = top.ReshapeOp(
                T([1, 1, qh, ahd]),
                _sl(m, top, loc, [1, 1, qdim], qg_in, [0, 0, 0], [1, 1, qdim], "q_in_sl"),
                shape=[1, 1, qh, ahd], loc=loc("q_in_r"), ip=ip,
            ).output
            gate_in = _sl(m, top, loc, [1, 1, qdim], qg_in, [0, 0, qdim], [1, 1, 2 * qdim], "g_in_sl")
            fa = top.FAttentionOp(
                T([1, 1, qdim]), q_in, hk, hv, mask, m.none_op, scale=ahd**-0.5,
                batch=1, q_head=qh, kv_head=kvh, dim=ahd, mq=1, mk=win,
                keep_dims=False, mask_size=0, loc=loc(f"L{alid:02d}.fa"), ip=ip,
            ).output
            x = emit_attn_post_L(m, alid, res_in, fa, gate_in, meta, cfg, 1)

            c0 = _sl(m, top, loc, [1, ck, cdim], c_all, [0, 0, 0], [1, ck, cdim], "c0_sl")
            c1 = _sl(m, top, loc, [1, ck, cdim], c_all, [1, 0, 0], [2, ck, cdim], "c1_sl")
            c2 = _sl(m, top, loc, [1, ck, cdim], c_all, [2, 0, 0], [3, ck, cdim], "c2_sl")
            x, c0_o = emit_lin_layer_decode(m, lin_lids[0], x, c0, r0, meta, cfg)
            x, c1_o = emit_lin_layer_decode(m, lin_lids[1], x, c1, r1, meta, cfg)
            x, c2_o = emit_lin_layer_decode(m, lin_lids[2], x, c2, r2, meta, cfg)
            c_out = top.ConcatOp(T([3, ck, cdim]), [c0_o, c1_o, c2_o], axis=0, loc=loc("c012_out"), ip=ip).output

            qn, kn, vn, gn = emit_attn_pre_L(m, next_alid, x, cos, sin, meta, cfg, 1)
            qnf = top.ReshapeOp(T([1, 1, qdim]), qn, shape=[1, 1, qdim], loc=loc(f"q{next_alid}f"), ip=ip).output
            qgn = top.ConcatOp(T([1, 1, 2 * qdim]), [qnf, gn], axis=2, loc=loc(f"qg{next_alid}"), ip=ip).output
            m.create_return_op([x, c_out, qgn, kn, vn])
            mp = sub / f"{net_name}.mlir"
            mp.write_text(m.print_module())
            mlirs.append(mp)

        if not only_mlir:
            bm = sub / f"{net_name}.bmodel"
            cmd = [
                "model_deploy.py", "--mlir", f"{net_name}.mlir", "--chip", target, "--num_core", "4",
                "--quantize", "W4BF16", "--q_group_size", "128", "--q_symmetric",
                "--quant_input", "--quant_output", "--model", f"{net_name}.bmodel",
            ]
            if q_txt is not None:
                cmd.extend(["--quantize_table", str(q_txt.resolve())])
            subprocess.run(cmd, cwd=sub, check=True)
            _fold_bmodel(acc_bm, bm, sdir)
            if stage_final is None:
                stage_final = sub / f"{net_name}_{target}_w4bf16_final.mlir"
                stage_npz = str((sub / f"{net_name}_tpu_addressed_{target}_w4bf16_weight.npz").resolve())
            else:
                for npz in sub.glob("*.npz"):
                    npz.unlink(missing_ok=True)

    _build_and_fold_attn_post_prefill(alid, sdir, stage_final, stage_npz, acc_bm, meta, cfg, prefill_lens, target, platform, only_mlir, mlirs, qtable=q_txt)
    for lid in lin_lids:
        _build_and_fold_lin_prefill(lid, sdir, stage_final, stage_npz, acc_bm, meta, cfg, prefill_lens, target, platform, only_mlir, mlirs, qtable=q_txt)
    _build_and_fold_attn_pre_prefill(next_alid, sdir, stage_final, stage_npz, acc_bm, meta, cfg, prefill_lens, target, platform, only_mlir, mlirs, qtable=q_txt)

    if only_mlir:
        return mlirs
    acc_bm.replace(final_bm)
    for p in sdir.rglob("*.npz"):
        p.unlink(missing_ok=True)
    return final_bm


def build_shift_tail(ckpt: Path, out_dir: Path, windows=DEFAULT_WINDOWS,
                     prefill_lens=DEFAULT_PREFILL_LENS, chip: str = "cv84x6", only_mlir: bool = False):
    """Build `qwen35_shift_tail.bmodel`: L(N-1)_FA_Post (zero-Concat mk=win) + 1 zero-copy Prefill net."""
    loc, _, top, MLIRImporter, Platform = _mlir_env()
    target = resolve_chip(chip)
    cfg = json.loads((Path(ckpt) / "config.json").read_text())
    tc = _text_cfg(cfg)
    alid = len(tc["layer_types"]) - 1
    hidden = int(tc["hidden_size"])
    qh, kvh, ahd = int(tc["num_attention_heads"]), int(tc["num_key_value_heads"]), int(tc["head_dim"])
    qdim = qh * ahd

    r = SafetensorsReader(ckpt)
    prequantized = _is_prequantized(r)
    platform = Platform.LLM_QUANTIZED if prequantized else Platform.LLM
    net_name = "qwen35_shift_tail"
    sdir = Path(out_dir) / "shift_tail"
    sdir.mkdir(parents=True, exist_ok=True)
    final_bm = Path(out_dir) / f"{net_name}.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm

    wd, meta = {}, {}
    add_attn_post_weights(wd, meta, r, alid, cfg)
    np.savez(sdir / "w.npz", **wd)
    del wd
    q_txt = _write_qtable(sdir / "q.txt", bf16_qtable_lines(meta, prequantized=prequantized))

    mlirs = []
    stage_final, stage_npz = None, None
    acc_bm = sdir / "_acc.bmodel"
    acc_bm.unlink(missing_ok=True)

    for win in windows:
        win = int(win)
        sub = sdir / f"w{win}"
        sub.mkdir(exist_ok=True)
        in_sh = [[1, 1, hidden], [1, 1, 2 * qdim], [1, win, kvh, ahd], [1, win, kvh, ahd], [1, 1, 1, win]]
        out_sh = [[1, 1, hidden]]
        with MLIRImporter(in_sh, out_sh, net_name, platform, ["F32"] * len(in_sh), weight_file="../w.npz") as m:
            T, ip = m.get_tensor_type, m.insert_point
            res_in = top.MulConstOp(T([1, 1, hidden]), m.create_input_op(loc("res_in"), 0),
                                    const_val=1.0, loc=loc("in0_bf16"), ip=ip).output
            qg_in = m.create_input_op(loc("qg_in"), 1)
            hk, hv, mask = m.create_input_op(loc("hk"), 2), m.create_input_op(loc("hv"), 3), m.create_input_op(loc("mask"), 4)
            q_in = top.ReshapeOp(
                T([1, 1, qh, ahd]),
                _sl(m, top, loc, [1, 1, qdim], qg_in, [0, 0, 0], [1, 1, qdim], "q_in_sl"),
                shape=[1, 1, qh, ahd], loc=loc("q_in_r"), ip=ip,
            ).output
            gate_in = _sl(m, top, loc, [1, 1, qdim], qg_in, [0, 0, qdim], [1, 1, 2 * qdim], "g_in_sl")
            fa = top.FAttentionOp(
                T([1, 1, qdim]), q_in, hk, hv, mask, m.none_op, scale=ahd**-0.5,
                batch=1, q_head=qh, kv_head=kvh, dim=ahd, mq=1, mk=win,
                keep_dims=False, mask_size=0, loc=loc(f"L{alid:02d}.fa"), ip=ip,
            ).output
            x = emit_attn_post_L(m, alid, res_in, fa, gate_in, meta, cfg, 1)
            m.create_return_op([x])
            mp = sub / f"{net_name}.mlir"
            mp.write_text(m.print_module())
            mlirs.append(mp)

        if not only_mlir:
            bm = sub / f"{net_name}.bmodel"
            cmd = [
                "model_deploy.py", "--mlir", f"{net_name}.mlir", "--chip", target, "--num_core", "4",
                "--quantize", "W4BF16", "--q_group_size", "128", "--q_symmetric",
                "--quant_input", "--quant_output", "--model", f"{net_name}.bmodel",
            ]
            if q_txt is not None:
                cmd.extend(["--quantize_table", str(q_txt.resolve())])
            subprocess.run(cmd, cwd=sub, check=True)
            _fold_bmodel(acc_bm, bm, sdir)
            if stage_final is None:
                stage_final = sub / f"{net_name}_{target}_w4bf16_final.mlir"
                stage_npz = str((sub / f"{net_name}_tpu_addressed_{target}_w4bf16_weight.npz").resolve())
            else:
                for npz in sub.glob("*.npz"):
                    npz.unlink(missing_ok=True)

    _build_and_fold_attn_post_prefill(alid, sdir, stage_final, stage_npz, acc_bm, meta, cfg, prefill_lens, target, platform, only_mlir, mlirs, qtable=q_txt)

    if only_mlir:
        return mlirs
    acc_bm.replace(final_bm)
    for p in sdir.rglob("*.npz"):
        p.unlink(missing_ok=True)
    return final_bm


# ---------------------------------------------------------------------------
# 4-Core W4BF16 lm_head (with final zero-centered RMSNorm + TPU ArgMax)
# ---------------------------------------------------------------------------

def build_batch_stage(ckpt: Path, out_dir: Path, stage: int, batch: int,
                      base_dir=None, chip="cv84x6", only_mlir=False):
    """One shift stage without FA. Return K/V and history directly to each slot."""
    loc, _, top, importer, platform = _mlir_env()
    cfg = json.loads((ckpt / "config.json").read_text())
    tc = _text_cfg(cfg)
    last = tc["num_hidden_layers"] // 4
    if batch not in (2, 4) or not 0 <= stage <= last:
        raise ValueError("invalid batch or shift stage")
    h, d, kv = tc["hidden_size"], tc["head_dim"], tc["num_key_value_heads"]
    qh, rot = tc["num_attention_heads"], _rotary_dim(tc)
    vh, hd = tc["linear_num_value_heads"], tc["linear_key_head_dim"]
    ck = tc["linear_conv_kernel_dim"]
    cd = (2 * tc["linear_num_key_heads"] + vh) * hd
    reader = SafetensorsReader(ckpt)
    wd, meta = {}, {}
    name = f"qwen35_cb_{stage}_b{batch}"
    sub = out_dir / name
    sub.mkdir(parents=True, exist_ok=True)
    first = stage * 4
    inputs = {"x": [1, batch, h]}
    outputs = [[1, batch, h]]
    if stage:
        add_attn_post_weights(wd, meta, reader, first - 1, cfg)
        inputs.update(fa=[1, batch, qh * d], gate=[1, batch, qh * d])
    if stage < last:
        for j in range(3):
            add_lin_layer_weights(wd, meta, reader, first + j, cfg)
        add_attn_pre_weights(wd, meta, reader, first + 3, cfg)
        inputs.update(cos=[1, batch, 1, rot], sin=[1, batch, 1, rot])
        outputs.extend([[1, batch, qh, d], [1, batch, qh * d]])
        for i in range(batch):
            inputs[f"conv_{i}"] = [3, ck, cd]
            for j in range(3):
                inputs[f"rec_{i}_{j}"] = [1, vh, hd, hd]
            outputs.extend([[3, ck, cd], [1, 1, kv, d], [1, 1, kv, d]])
    np.savez(sub / "w.npz", **wd)
    del wd
    prequantized = _is_prequantized(reader)
    q_txt = _write_qtable(sub / "q.txt", bf16_qtable_lines(meta, prequantized=prequantized))
    mode = platform.LLM_QUANTIZED if prequantized else platform.LLM
    with importer(list(inputs.values()), outputs, name, mode, ["F32"] * len(inputs),
                  weight_file="w.npz") as m:
        args = {k: m.create_input_op(loc(k), i) for i, k in enumerate(inputs)}
        x = args["x"]
        if stage:
            # Sigmoid would otherwise leave a float32 input on a BF16 IO chain.
            gate = top.MulConstOp(m.get_tensor_type(inputs["gate"]), args["gate"],
                                  const_val=1.0, loc=loc("g_bf16"), ip=m.insert_point).output
            x = emit_attn_post_L(m, first - 1, x, args["fa"], gate, meta, cfg, batch)
        result = []
        if stage < last:
            history = [[] for _ in range(batch)]
            for j in range(3):
                conv = [_sl(m, top, loc, [1, ck, cd], args[f"conv_{i}"],
                            [j, 0, 0], [j + 1, ck, cd], f"c{i}_{j}") for i in range(batch)]
                rec = [args[f"rec_{i}_{j}"] for i in range(batch)]
                x, updates = emit_lin_layer_decode(m, first + j, x, conv, rec, meta, cfg)
                for row, update in zip(history, updates):
                    row.append(update)
            q, k, v, gate = emit_attn_pre_L(m, first + 3, x, args["cos"], args["sin"], meta, cfg, batch)
            result.extend([q, gate])
            for i in range(batch):
                result.append(top.ConcatOp(m.get_tensor_type([3, ck, cd]), history[i], axis=0,
                                           loc=loc(f"co{i}"), ip=m.insert_point).output)
                for tag, tensor in (("k", k), ("v", v)):
                    result.append(_sl(m, top, loc, [1, 1, kv, d], tensor, [0, i, 0, 0],
                                      [1, i + 1, kv, d], tag + str(i)))
        m.create_return_op([x] + result)
        text = m.print_module()
    if only_mlir:
        path = sub / f"{name}.mlir"
        path.write_text(text)
        return path
    owner = "shift_head" if not stage else "shift_tail" if stage == last else f"shift_stage_{stage-1}"
    target = resolve_chip(chip)
    ref = Path(base_dir) / owner / ("dec" if not stage else "w256")
    final = ref / f"qwen35_{owner}_{target}_w4bf16_final.mlir"
    # The batch graph uses exactly the same weight inventory as its B=1 owner.
    npz = sub / f"{name}_tpu_addressed_{target}_w4bf16_weight.npz"
    return _deploy_and_remap(sub, text, name, final, str(npz.resolve()),
                             out_dir / f"{name}.bmodel", target, qtable=q_txt)


def build_fused4_lm_head(
    ckpt: Path,
    out_dir: Path,
    *,
    net_name: str,
    quantize: str = "BF16",
    q_group_size: int | None = None,
    chip: str = "cv84x6",
    out_name: str | None = None,
    only_mlir: bool = False,
    batch: int = 1,
    pad_vocab_to: int | None = None,
    pad_mask_val: float = -1e4,
    tied: bool | None = None,
    norm_key: str = "model.language_model.norm.weight",
    lm_key: str | None = None,
    embed_key: str = "model.language_model.embed_tokens.weight",
    input_name: str = "hidden_states",
    ldir_name: str | None = None,
) -> Path:
    """Shared 4-core static `lm_head` builder (zero-centered RMSNorm + 4-way split + TPU ArgMax).

    Defaults to lossless native `BF16` with `right_transpose=True` (row-major `[chunk, hidden]`
    weights, avoiding 2D strided GDMA for ~4.4x faster DDR bandwidth vs `right_transpose=False`).
    Supports optional vocab padding (`pad_vocab_to`, e.g. MiniCPM-V-4.7 248144 -> 248320) and
    legacy quantized modes (`W8BF16`/`W4BF16`) when explicitly requested.
    """
    loc, StringAttr, top, MLIRImporter, Platform = _mlir_env()
    final_bm = Path(out_dir) / (out_name or f"{net_name}.bmodel")
    if not only_mlir and final_bm.exists():
        return final_bm

    cfg = json.loads((Path(ckpt) / "config.json").read_text())
    tc = _text_cfg(cfg)
    hidden, eps, vocab = int(tc["hidden_size"]), float(tc["rms_norm_eps"]), int(tc["vocab_size"])
    padded_vocab = int(pad_vocab_to) if pad_vocab_to is not None else vocab
    if padded_vocab < vocab or padded_vocab % 4 != 0:
        raise ValueError(f"Invalid padded_vocab={padded_vocab} for vocab={vocab}")
    chunk = padded_vocab // 4
    pad_cols = padded_vocab - vocab

    q_up = quantize.upper()
    if q_up not in ("BF16", "W8BF16", "W4BF16"):
        raise ValueError(f"Unsupported lm_head quantize={quantize!r} (expected BF16|W8BF16|W4BF16)")
    if q_group_size is None:
        q_group_size = 64 if q_up.startswith("W4") else 128

    r = SafetensorsReader(ckpt)
    ldir = Path(out_dir) / (ldir_name or f"{net_name}_{q_up.lower()}")
    ldir.mkdir(parents=True, exist_ok=True)

    if lm_key is None:
        is_tied = _tie_embeddings(cfg) if tied is None else bool(tied)
        lm_key = embed_key if (is_tied or not r.exists("lm_head.weight")) else "lm_head.weight"

    use_rt = (q_up == "BF16")
    lm_w = r.f32(lm_key)  # [vocab, hidden]
    if pad_cols > 0:
        lm_w = np.pad(lm_w, ((0, pad_cols), (0, 0)), mode="constant", constant_values=0.0)

    wd = {
        "final_norm.weight": (1.0 + r.f32(norm_key)).astype(np.float32),
    }
    if use_rt:
        for i in range(4):
            wd[f"lm_w_{i}"] = np.ascontiguousarray(lm_w[i * chunk:(i + 1) * chunk, :])
    else:
        lm_wt = np.ascontiguousarray(lm_w.T)  # [hidden, padded_vocab]
        for i in range(4):
            wd[f"lm_w_{i}"] = np.ascontiguousarray(lm_wt[:, i * chunk:(i + 1) * chunk])
        del lm_wt
    del lm_w
    if pad_cols > 0:
        mask3 = np.zeros((1, chunk), dtype=np.float32)
        mask3[0, chunk - pad_cols:] = float(pad_mask_val)
        wd["lm_pad_mask_3"] = mask3
    np.savez(ldir / "w.npz", **wd)
    del wd

    w_shape = [chunk, hidden] if use_rt else [hidden, chunk]
    with MLIRImporter(
        [[1, batch, hidden]], [[batch, chunk]] * 4 + [[batch, 4], [batch, 4]],
        net_name, Platform.LLM, ["F32"], weight_file="w.npz",
    ) as m:
        T, ip = m.get_tensor_type, m.insert_point
        x_in = m.create_input_op(loc(input_name), 0)
        x_norm = top.RMSNormOp(
            T([1, batch, hidden]), x_in, m.create_weight_op("final_norm.weight", [hidden]),
            eps=eps, loc=loc("final_norm"), ip=ip,
        ).output
        x2d = top.ReshapeOp(T([batch, hidden]), x_norm, shape=[batch, hidden], loc=loc("x2d"), ip=ip).output
        outs = []
        for i in range(4):
            o = top.MatMulOp(
                T([batch, chunk]), x2d, m.create_weight_op(f"lm_w_{i}", w_shape), m.none_op,
                right_transpose=use_rt, loc=loc(f"lm_p{i}"), ip=ip,
            ).output
            if i == 3 and pad_cols > 0:
                o = top.AddOp(
                    T([batch, chunk]), [o, m.create_weight_op("lm_pad_mask_3", [1, chunk])],
                    loc=loc("lm_p3_mask"), ip=ip,
                ).output
            outs.append(o)
        cat = top.ConcatOp(
            T([batch, 4, chunk]),
            [top.ReshapeOp(T([batch, 1, chunk]), o, shape=[batch, 1, chunk], loc=loc(f"lm_r{i}"), ip=ip).output
             for i, o in enumerate(outs)],
            axis=1, loc=loc("lm_cat"), ip=ip,
        ).output
        am = top.ArgOp(
            T([batch, 4]), T([batch, 4]), cat, axis=2, keepdims=False,
            mode=StringAttr.get("ArgMax"), select_last_index=False, loc=loc("lm_am"), ip=ip,
        )
        m.create_return_op(outs + [am.values, am.indices])
        mlir_path = ldir / f"{net_name}.mlir"
        mlir_path.write_text(m.print_module())

    if only_mlir:
        return mlir_path
    target = resolve_chip(chip)
    cmd = [
        "model_deploy.py", "--mlir", mlir_path.name, "--chip", target, "--num_core", "4",
        "--quantize", q_up, "--quant_input", "--quant_output",
        "--model", str(final_bm.resolve()),
    ]
    if q_up.startswith(("W4", "W8")):
        cmd += ["--q_group_size", str(int(q_group_size)), "--q_symmetric"]
    subprocess.run(cmd, cwd=ldir, check=True)
    for p in ldir.glob("*.npz"):
        p.unlink(missing_ok=True)
    return final_bm


def build_lm_head(ckpt: Path, out_dir: Path, quantize: str = "BF16",
                  q_group_size: int | None = None, chip: str = "cv84x6",
                  only_mlir: bool = False, batch: int = 1):
    """Build `qwen35_lm_head.bmodel` (default native lossless BF16 with `right_transpose=True`)."""
    name = "qwen35_lm_head" if batch == 1 else f"qwen35_cb_lm_b{batch}"
    return build_fused4_lm_head(
        ckpt, out_dir, net_name=name, quantize=quantize,
        q_group_size=q_group_size, chip=chip, out_name=f"{name}.bmodel",
        only_mlir=only_mlir, batch=batch,
        ldir_name=("lm_head" if batch == 1 else name),
    )


# ---------------------------------------------------------------------------
# Shared Weight-Free Prefill Nets: GDN (3D Schur-Apply C=32), FA Causal & Mask
# ---------------------------------------------------------------------------

def build_pf_gdn(ckpt: Path, out_dir: Path, lens=DEFAULT_GDN_LENS,
                 chunk_size: int = DEFAULT_GDN_CHUNK_SIZE, chip: str = "cv84x6", only_mlir: bool = False):
    """Build weight-free 4-core static `qwen35_pf_gdn.bmodel` with 3D Schur-Apply (C=min(L, chunk_size))."""
    final_bm = Path(out_dir) / "qwen35_pf_gdn.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm
    loc, _, top, MLIRImporter, Platform = _mlir_env()
    tc = _text_cfg(json.loads((Path(ckpt) / "config.json").read_text()))
    kh, vh, hd = int(tc["linear_num_key_heads"]), int(tc["linear_num_value_heads"]), int(tc["linear_key_head_dim"])
    target = resolve_chip(chip)
    gdir = Path(out_dir) / "pf_gdn"
    gdir.mkdir(parents=True, exist_ok=True)
    bmodels, mlirs = [], []
    for L in lens:
        L = int(L)
        C = min(L, int(chunk_size))
        n_steps = int(math.log2(C))
        stop_step = (n_steps - 1) if C >= 32 else n_steps
        sub = gdir / f"n{L}"
        sub.mkdir(exist_ok=True)
        in_sh = [[1, L, kh, hd], [1, L, kh, hd], [1, L, vh, hd], [1, L, vh], [1, L, vh], [1, vh, hd, hd],
                 [C, C], [1, 1, C, C], [stop_step, 1, C, C], [1, 1, C, C]]
        out_sh = [[1, L, vh, hd], [1, vh, hd, hd]]
        with MLIRImporter(in_sh, out_sh, "qwen35_pf_gdn", Platform.LLM, ["F32"] * 10, weight_file="") as m:
            q, k, v, g, beta, rec0 = [m.create_input_op(loc(n), i) for i, n in enumerate(["q", "k", "v", "g", "beta", "r0"])]
            gc = tuple(m.create_input_op(loc(n), 6 + i) for i, n in enumerate(["tril_t", "tril_inc", "block_masks", "eye"]))
            out, sout = emit_static_chunk_gdn(m, q, k, v, g, beta, rec0, gc, L, kh=kh, vh=vh, d=hd, C=C, prefix="gdn.")
            m.create_return_op([out, sout])
            mp = sub / "qwen35_pf_gdn.mlir"
            mp.write_text(m.print_module())
            mlirs.append(mp)
        if not only_mlir:
            bm = sub / "qwen35_pf_gdn.bmodel"
            subprocess.run([
                "model_deploy.py", "--mlir", "qwen35_pf_gdn.mlir", "--chip", target, "--num_core", "4",
                "--quantize", "BF16", "--quant_input", "--quant_output", "--model", str(bm.resolve()),
            ], cwd=sub, check=True)
            bmodels.append(str(bm))
    if only_mlir:
        return mlirs
    subprocess.run(["model_tool", "--combine", *bmodels, "-o", str(final_bm)], check=True)
    for b in bmodels:
        Path(b).unlink(missing_ok=True)
    return final_bm


def build_pf_fa_causal(ckpt: Path, out_dir: Path, configs=DEFAULT_FA_CAUSAL_CONFIGS,
                       mask_size: int = 128, chip: str = "cv84x6", only_mlir: bool = False):
    """Build 4-core static `qwen35_pf_fa_causal.bmodel` using tiny 32 KiB `mask_size=128` weight.

    Eliminates runtime mask transfers for cold chunks and exact 2K-aligned multi-chunk prefill.
    """
    final_bm = Path(out_dir) / "qwen35_pf_fa_causal.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm
    loc, _, top, MLIRImporter, Platform = _mlir_env()
    tc = _text_cfg(json.loads((Path(ckpt) / "config.json").read_text()))
    qh, kvh, hd = int(tc["num_attention_heads"]), int(tc["num_key_value_heads"]), int(tc["head_dim"])
    qdim = qh * hd
    target = resolve_chip(chip)
    fdir = Path(out_dir) / "pf_fa_causal"
    fdir.mkdir(parents=True, exist_ok=True)
    mask_small = np.triu(np.ones((mask_size, mask_size), dtype=np.float32) * (-1.0e4), k=1)
    np.savez(fdir / "mask.npz", mask_w=mask_small)

    bmodels, mlirs = [], []
    for mq, mk in configs:
        mq, mk = int(mq), int(mk)
        sub = fdir / f"q{mq}_k{mk}"
        sub.mkdir(exist_ok=True)
        in_sh = [[1, mq, qh, hd], [1, mk, kvh, hd], [1, mk, kvh, hd]]
        out_sh = [[1, mq, qdim]]
        with MLIRImporter(in_sh, out_sh, "qwen35_pf_fa_causal", Platform.LLM, ["F32"] * 3, weight_file="../mask.npz") as m:
            T, ip = m.get_tensor_type, m.insert_point
            q, k, v = m.create_input_op(loc("q"), 0), m.create_input_op(loc("k"), 1), m.create_input_op(loc("v"), 2)
            mask_op = m.create_weight_op("mask_w", [mask_size, mask_size])
            fa = top.FAttentionOp(
                T([1, mq, qdim]), q, k, v, mask_op, m.none_op, scale=hd**-0.5,
                batch=1, q_head=qh, kv_head=kvh, dim=hd, mq=mq, mk=mk,
                keep_dims=False, mask_size=mask_size, loc=loc("fa"), ip=ip,
            ).output
            m.create_return_op([fa])
            mp = sub / "qwen35_pf_fa_causal.mlir"
            mp.write_text(m.print_module())
            mlirs.append(mp)
        if not only_mlir:
            bm = sub / "qwen35_pf_fa_causal.bmodel"
            subprocess.run([
                "model_deploy.py", "--mlir", "qwen35_pf_fa_causal.mlir", "--chip", target, "--num_core", "4",
                "--quantize", "BF16", "--quant_input", "--quant_output", "--model", str(bm.resolve()),
            ], cwd=sub, check=True)
            bmodels.append(str(bm))
    if only_mlir:
        return mlirs
    subprocess.run(["model_tool", "--combine", *bmodels, "-o", str(final_bm)], check=True)
    for p in fdir.rglob("*.npz"):
        p.unlink(missing_ok=True)
    for b in bmodels:
        Path(b).unlink(missing_ok=True)
    return final_bm


def build_pf_fa(ckpt: Path, out_dir: Path, configs=None, windows=DEFAULT_WINDOWS,
                chip: str = "cv84x6", only_mlir: bool = False, decode=False):
    """Build weight-free 4-core static `qwen35_pf_fa.bmodel` with explicit BF16 mask up to 128K."""
    name = "qwen35_cb_fa" if decode else "qwen35_pf_fa"
    final_bm = Path(out_dir) / f"{name}.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm
    if configs is None:
        configs = default_fa_mask_configs(windows)
    loc, _, top, MLIRImporter, Platform = _mlir_env()
    tc = _text_cfg(json.loads((Path(ckpt) / "config.json").read_text()))
    qh, kvh, hd = int(tc["num_attention_heads"]), int(tc["num_key_value_heads"]), int(tc["head_dim"])
    qdim = qh * hd
    target = resolve_chip(chip)
    fdir = Path(out_dir) / "pf_fa"
    fdir.mkdir(parents=True, exist_ok=True)
    bmodels, mlirs = [], []
    for mq, mk in configs:
        mq, mk = int(mq), int(mk)
        sub = fdir / f"q{mq}_k{mk}"
        sub.mkdir(exist_ok=True)
        in_sh = [[1, mq, qh, hd], [1, mk, kvh, hd], [1, mk, kvh, hd], [1, 1, mq, mk]]
        out_sh = [[1, mq, qdim]]
        with MLIRImporter(in_sh, out_sh, name, Platform.LLM, ["F32"] * 4, weight_file="") as m:
            T, ip = m.get_tensor_type, m.insert_point
            q = m.create_input_op(loc("q"), 0)
            k = m.create_input_op(loc("k"), 1)
            v = m.create_input_op(loc("v"), 2)
            mask = m.create_input_op(loc("mask"), 3)
            fa = top.FAttentionOp(
                T([1, mq, qdim]), q, k, v, mask, m.none_op, scale=hd**-0.5,
                batch=1, q_head=qh, kv_head=kvh, dim=hd, mq=mq, mk=mk,
                keep_dims=False, mask_size=0, loc=loc("fa"), ip=ip,
            ).output
            m.create_return_op([fa])
            mp = sub / "qwen35_pf_fa.mlir"
            mp.write_text(m.print_module())
            mlirs.append(mp)
        if not only_mlir:
            bm = sub / "qwen35_pf_fa.bmodel"
            subprocess.run([
                "model_deploy.py", "--mlir", "qwen35_pf_fa.mlir", "--chip", target, "--num_core", "4",
                "--quantize", "BF16", "--quant_input", "--quant_output", "--model", str(bm.resolve()),
            ], cwd=sub, check=True)
            bmodels.append(str(bm))
    if only_mlir:
        return mlirs
    subprocess.run(["model_tool", "--combine", *bmodels, "-o", str(final_bm)], check=True)
    for b in bmodels:
        Path(b).unlink(missing_ok=True)
    return final_bm


# ---------------------------------------------------------------------------
# Static Multi-Bucket 4-Core BF16 Vision Tower (`vit`, shared Qwen3.5 framework)
# ---------------------------------------------------------------------------

def _vision_rotary_cos_sin(dim: int, seqlen: int, theta: float = 10000.0):
    inv_freq = 1.0 / (theta ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
    seq = np.arange(seqlen, dtype=np.float32)
    freqs = np.outer(seq, inv_freq)
    return np.cos(freqs).astype(np.float32), np.sin(freqs).astype(np.float32)


def build_vit(ckpt: Path, out_dir: Path, max_pixels=DEFAULT_MAX_PIXELS,
              chip: str = "cv84x6", only_mlir: bool = False, vit_buckets=None,
              keep_profiles: bool = False):
    """Build weight-shared static multi-bucket 4-core BF16 `vit.bmodel` via `Qwen3_5StaticVit`."""
    from llm.Qwen3_5StaticVit import build_static_qwen35_vit

    return build_static_qwen35_vit(
        Path(ckpt),
        Path(out_dir),
        max_pixels=max_pixels,
        buckets=vit_buckets,
        chip=chip,
        only_mlir=only_mlir,
        net_name="vit",
        keep_profiles=keep_profiles,
    )


# ---------------------------------------------------------------------------
# Inventory, Combine, Manifest & CLI Converter
# ---------------------------------------------------------------------------

def expected_network_names(cfg: dict, include_vit: bool = True) -> list[str]:
    """Return the exact ordered list of network names in the combined BModel."""
    tc = _text_cfg(cfg)
    num_layers = len(tc["layer_types"])
    stages = num_layers // 4
    names = ["qwen35_shift_head"]
    names += [f"qwen35_shift_stage_{s}" for s in range(stages - 1)]
    names += ["qwen35_shift_tail", "qwen35_lm_head", "qwen35_pf_gdn", "qwen35_pf_fa_causal", "qwen35_pf_fa"]
    for lid in range(num_layers):
        names.append(f"qwen35_pf_L{lid}_pre")
        names.append(f"qwen35_pf_L{lid}_post")
    if include_vit and "vision_config" in cfg:
        names.append("vit")
    return names


def stage_bmodel_names(cfg: dict, include_vit: bool = True) -> list[str]:
    """Return the component .bmodel file stems combined into the final BModel."""
    tc = _text_cfg(cfg)
    stages = len(tc["layer_types"]) // 4
    parts = ["qwen35_shift_head"]
    parts += [f"qwen35_shift_stage_{s}" for s in range(stages - 1)]
    parts += ["qwen35_shift_tail", "qwen35_lm_head", "qwen35_pf_gdn", "qwen35_pf_fa_causal", "qwen35_pf_fa"]
    if include_vit and "vision_config" in cfg:
        parts.append("vit")
    return parts


def copy_config_files(ckpt: Path, out_dir: Path) -> Path:
    """Copy tokenizer and config files into `out_dir/config/`."""
    cfg_dst = Path(out_dir) / "config"
    cfg_dst.mkdir(parents=True, exist_ok=True)
    for fn in CONFIG_FILES:
        src = Path(ckpt) / fn
        if src.is_file():
            shutil.copy2(src, cfg_dst / fn)
    return cfg_dst


def verify_zero_host_mem(model_info_text: str):
    """Fail compilation if the combined BModel requires any host memory (CPU fallback)."""
    m = re.search(r"host mem size:\s*(\d+)", model_info_text)
    if not m:
        raise RuntimeError("Could not find 'host mem size:' in model_tool --info output")
    if int(m.group(1)) != 0:
        raise RuntimeError(f"Non-zero host mem size in combined BModel: {m.group(0)}")


def build_manifest(cfg: dict, model_name: str, capacity: int, windows,
                   prefill_lens=DEFAULT_PREFILL_LENS, gdn_lens=DEFAULT_GDN_LENS,
                   gdn_chunk_size: int = DEFAULT_GDN_CHUNK_SIZE,
                   fa_causal_configs=DEFAULT_FA_CAUSAL_CONFIGS,
                   fa_configs=None, include_vit: bool = True,
                   max_pixels=DEFAULT_MAX_PIXELS, lm_head_quantize: str = "bf16",
                   vit_buckets=None, embed_layout: str = "cpu_bf16",
                   embed_file: str = "embed_bf16.bin") -> dict:
    tc = _text_cfg(cfg)
    if fa_configs is None:
        fa_configs = default_fa_mask_configs(windows)
    has_vit = bool(include_vit and "vision_config" in cfg)
    resolved_vit_buckets = None
    if has_vit:
        from llm.Qwen3_5StaticVit import parse_max_patches, resolve_vit_buckets

        vc = cfg.get("vision_config") or {}
        if "patch_size" in vc and "spatial_merge_size" in vc:
            max_p = parse_max_patches(cfg, max_pixels)
            sm = int(vc["spatial_merge_size"])
        else:
            max_p = parse_max_patches(
                {"vision_config": {"patch_size": 16, "spatial_merge_size": 2}}, max_pixels
            )
            sm = 2
        resolved_vit_buckets = list(
            resolve_vit_buckets(max_p, buckets=vit_buckets, spatial_merge_size=sm)
        )
    names = expected_network_names(cfg, include_vit=has_vit)
    return {
        "schema": "qwen35-dense-fused4-v1",
        "indexer": "qwen35-dense-fused4",
        "model_type": str(cfg.get("model_type", "qwen3_5")),
        "model": model_name,
        "capacity": int(capacity),
        "hidden_size": int(tc["hidden_size"]),
        "intermediate_size": int(tc["intermediate_size"]),
        "num_layers": int(len(tc["layer_types"])),
        "vocab_size": int(tc["vocab_size"]),
        "tie_word_embeddings": _tie_embeddings(cfg),
        "windows": [int(w) for w in windows],
        "shift_stage": True,
        "batched_prefill": True,
        "prefill_lens": [int(x) for x in prefill_lens],
        "gdn_lens": [int(x) for x in gdn_lens],
        "gdn_chunk_size": int(gdn_chunk_size),
        "fa_causal_configs": [[int(q), int(k)] for q, k in fa_causal_configs],
        "fa_configs": [[int(q), int(k)] for q, k in fa_configs],
        "embed_layout": embed_layout,
        "embed_file": embed_file,
        "rope_layout": "cpu",
        "lm_head_argmax": True,
        "lm_head_quantize": lm_head_quantize.lower(),
        "has_vit": has_vit,
        "vit_static": has_vit,
        "vit_buckets": resolved_vit_buckets,
        "max_pixels": [int(max_pixels[0]), int(max_pixels[1])] if has_vit else None,
        "network_count": len(names),
    }


def combine_all(out_dir: Path, ckpt: Path, capacity: int = 131072, windows=None,
                prefill_lens=DEFAULT_PREFILL_LENS, gdn_lens=DEFAULT_GDN_LENS,
                gdn_chunk_size: int = DEFAULT_GDN_CHUNK_SIZE,
                fa_causal_configs=DEFAULT_FA_CAUSAL_CONFIGS, fa_configs=None,
                include_vit: bool = True, max_pixels=DEFAULT_MAX_PIXELS,
                lm_head_quantize: str = "bf16", model_name: str | None = None,
                vit_buckets=None, embed_layout: str = "cpu_bf16",
                embed_file: str = "embed_bf16.bin") -> Path:
    out_dir, ckpt = Path(out_dir), Path(ckpt)
    cfg = json.loads((ckpt / "config.json").read_text())
    windows = stage_windows(capacity) if windows is None else tuple(int(w) for w in windows)
    if fa_configs is None:
        fa_configs = default_fa_mask_configs(windows)
    has_vit = bool(include_vit and "vision_config" in cfg)

    parts = stage_bmodel_names(cfg, include_vit=has_vit)
    bmodels = []
    for name in parts:
        bm = out_dir / f"{name}.bmodel"
        if not bm.is_file():
            raise FileNotFoundError(f"Missing component bmodel: {bm}")
        bmodels.append(str(bm))

    if not model_name:
        tag = ckpt.name.lower().replace("_", "-")
        model_name = f"{tag}_w4bf16_seq{capacity}_cv84x6_4core_fused4.bmodel"
    final_bm = out_dir / model_name
    subprocess.run(["model_tool", "--combine", *bmodels, "-o", str(final_bm)], check=True)
    info = subprocess.check_output(["model_tool", "--info", str(final_bm)], text=True)
    (out_dir / "model.log").write_text(info)
    verify_zero_host_mem(info)
    copy_config_files(ckpt, out_dir)
    manifest = build_manifest(
        cfg, model_name, capacity, windows,
        prefill_lens=prefill_lens, gdn_lens=gdn_lens, gdn_chunk_size=gdn_chunk_size,
        fa_causal_configs=fa_causal_configs, fa_configs=fa_configs,
        include_vit=has_vit, max_pixels=max_pixels, lm_head_quantize=lm_head_quantize,
        vit_buckets=vit_buckets, embed_layout=embed_layout, embed_file=embed_file,
    )
    (out_dir / "model-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return final_bm


def build_all(ckpt: Path, out_dir: Path, capacity: int = 131072, windows=None,
              prefill_lens=DEFAULT_PREFILL_LENS, gdn_lens=DEFAULT_GDN_LENS,
              gdn_chunk_size: int = DEFAULT_GDN_CHUNK_SIZE,
              fa_causal_configs=DEFAULT_FA_CAUSAL_CONFIGS, fa_configs=None,
              include_vit: bool = True, max_pixels=DEFAULT_MAX_PIXELS,
              lm_head_quantize: str = "BF16", chip: str = "cv84x6",
              workers: int = 4, model_name: str | None = None, only_mlir: bool = False,
              vit_buckets=None) -> Path:
    """Build all components (in parallel up to `workers`), export embed_bf16.bin, and combine."""
    ckpt, out_dir = Path(ckpt), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ckpt / "config.json").read_text())
    tc = _text_cfg(cfg)
    num_layers = len(tc["layer_types"])
    if num_layers % 4 != 0:
        raise ValueError(f"Expected num_layers divisible by 4, got {num_layers}")
    stages = num_layers // 4
    windows = stage_windows(capacity) if windows is None else tuple(int(w) for w in windows)
    if fa_configs is None:
        fa_configs = default_fa_mask_configs(windows)
    has_vit = bool(include_vit and "vision_config" in cfg)

    tasks = [
        ("embed_bf16", lambda: export_embed_bf16_bin(ckpt, out_dir / "embed_bf16.bin")),
        ("lm_head", lambda: build_lm_head(ckpt, out_dir, quantize=lm_head_quantize, chip=chip, only_mlir=only_mlir)),
        ("pf_gdn", lambda: build_pf_gdn(ckpt, out_dir, lens=gdn_lens, chunk_size=gdn_chunk_size, chip=chip, only_mlir=only_mlir)),
        ("pf_fa_causal", lambda: build_pf_fa_causal(ckpt, out_dir, configs=fa_causal_configs, chip=chip, only_mlir=only_mlir)),
        ("pf_fa", lambda: build_pf_fa(ckpt, out_dir, configs=fa_configs, windows=windows, chip=chip, only_mlir=only_mlir)),
        ("shift_head", lambda: build_shift_head(ckpt, out_dir, prefill_lens=prefill_lens, chip=chip, only_mlir=only_mlir)),
        ("shift_tail", lambda: build_shift_tail(ckpt, out_dir, windows=windows, prefill_lens=prefill_lens, chip=chip, only_mlir=only_mlir)),
    ]
    for s in range(stages - 1):
        tasks.append((
            f"shift_stage_{s}",
            lambda s=s: build_shift_stage(s, ckpt, out_dir, windows=windows, prefill_lens=prefill_lens, chip=chip, only_mlir=only_mlir),
        ))
    if has_vit:
        tasks.append(("vit", lambda: build_vit(ckpt, out_dir, max_pixels=max_pixels, chip=chip, only_mlir=only_mlir, vit_buckets=vit_buckets)))

    if only_mlir or workers <= 1:
        for label, fn in tasks:
            print(f"[qwen35_fused4] building {label} ...", flush=True)
            fn()
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=int(workers)) as pool:
            futs = {pool.submit(fn): label for label, fn in tasks}
            for fut in concurrent.futures.as_completed(futs):
                label = futs[fut]
                res = fut.result()
                print(f"[qwen35_fused4] finished {label}: {res}", flush=True)

    if only_mlir:
        return out_dir
    return combine_all(
        out_dir, ckpt, capacity=capacity, windows=windows,
        prefill_lens=prefill_lens, gdn_lens=gdn_lens, gdn_chunk_size=gdn_chunk_size,
        fa_causal_configs=fa_causal_configs, fa_configs=fa_configs,
        include_vit=has_vit, max_pixels=max_pixels,
        lm_head_quantize=lm_head_quantize, model_name=model_name,
        vit_buckets=vit_buckets,
    )


class Qwen3_5Fused4CoreConverter:
    """`llm_convert.py` adapter for Qwen3.5 Dense 4-core static fusion (`--batched_prefill`)."""

    def __init__(self, args, config, loader=None):
        self.args = args
        self.config = config
        self.loader = loader

    def validate(self):
        chip = str(getattr(self.args, "chip", "")).lower()
        if chip not in ("cv84x6", "cv84x2", "bm1684x2"):
            raise ValueError(f"Qwen3_5Fused4Core only supports cv84x6/bm1684x2, got {chip!r}")
        if getattr(self.args, "dynamic", False):
            raise ValueError("Qwen3_5Fused4Core requires static compilation (--dynamic is not supported)")
        if int(getattr(self.args, "batch", 1)) != 1:
            raise ValueError(f"Qwen3_5Fused4Core only supports batch=1, got {self.args.batch}")
        if int(getattr(self.args, "num_device", 1)) != 1:
            raise ValueError(f"Qwen3_5Fused4Core only supports num_device=1, got {self.args.num_device}")
        seq = int(getattr(self.args, "seq_length", 0))
        if seq < 256 or seq > 131072:
            raise ValueError(f"Qwen3_5Fused4Core requires seq_length in [256, 131072], got {seq}")
        tc = getattr(self.config, "text_config", self.config)
        layer_types = getattr(tc, "layer_types", None)
        if layer_types is not None:
            if len(layer_types) % 4 != 0:
                raise ValueError(f"Expected layer_types multiple of 4, got {len(layer_types)}")
            for i, lt in enumerate(layer_types):
                want = "full_attention" if (i % 4 == 3) else "linear_attention"
                if lt != want:
                    raise ValueError(f"Layer {i} expected {want}, got {lt}")
        if not getattr(self.args, "llm_only", False):
            vc = getattr(self.config, "vision_config", None)
            if vc is not None:
                pm = int(vc.patch_size) * int(vc.spatial_merge_size)
                ms = getattr(self.args, "max_shape", list(DEFAULT_MAX_PIXELS))
                if len(ms) != 2 or (int(ms[0]) * int(ms[1])) % (pm * pm) != 0:
                    raise ValueError(f"max_shape {ms} must be divisible by {pm}*{pm}")

    def run(self):
        self.validate()
        seq = int(self.args.seq_length)
        max_shape = tuple(getattr(self.args, "max_shape", DEFAULT_MAX_PIXELS))
        workers = int(os.environ.get("QWEN35_FUSED4_WORKERS", "4"))
        return build_all(
            Path(self.args.model_path),
            Path(self.args.out_dir),
            capacity=seq,
            windows=stage_windows(seq),
            include_vit=not bool(getattr(self.args, "llm_only", False)),
            max_pixels=max_shape,
            chip=self.args.chip,
            workers=workers,
            only_mlir=bool(getattr(self.args, "only_mlir", False)),
        )


def _parse_int_list(s: str) -> tuple[int, ...]:
    return tuple(int(x.strip()) for x in s.split(",") if x.strip())


def extend_decode(ckpt: Path, out_dir: Path, base_dir: Path, base_model: Path,
                  workers=4, chip="cv84x6"):
    """Extend a fused volume using its original shift-stage build directory."""
    cfg = _text_cfg(json.loads((ckpt / "config.json").read_text()))
    manifest = json.loads((base_model.parent / "model-manifest.json").read_text())
    lm_q = str(manifest.get("lm_head_quantize", "bf16")).upper()
    if (manifest.get("model") != base_model.name or manifest.get("decode_batches")
            or lm_q not in ("BF16", "W8BF16", "W4BF16")
            or manifest["hidden_size"] != cfg["hidden_size"]
            or manifest["num_layers"] != cfg["num_hidden_layers"]):
        raise ValueError("Expected the matching single-row fused volume")
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.iterdir()):
        raise ValueError("Use a new output directory for the incremental build")
    work = out_dir / "stages"
    work.mkdir()
    jobs = []
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        for b in (2, 4):
            for i in range(cfg["num_hidden_layers"] // 4 + 1):
                jobs.append(pool.submit(build_batch_stage, ckpt, work, i, b, base_dir, chip))
            jobs.append(pool.submit(build_lm_head, ckpt, work, quantize=lm_q, chip=chip, batch=b))
        configs = [(1, w) for w in manifest["windows"]]
        jobs.append(pool.submit(build_pf_fa, ckpt, work, configs=configs, chip=chip, decode=True))
        graphs = sorted(j.result() for j in jobs)
    # model_tool opens even input files for update. Keep the original read-only.
    tmp = work / "base.bmodel"
    shutil.copyfile(base_model, tmp)
    target = out_dir / base_model.name
    try:
        subprocess.run(["model_tool", "--combine", str(tmp), *map(str, graphs),
                        "-o", str(target)], check=True)
    finally:
        tmp.unlink(missing_ok=True)
    info = subprocess.check_output(["model_tool", "--info", str(target)], text=True)
    manifest["decode_batches"] = [2, 4]
    manifest["network_count"] += len(graphs)
    if (len(re.findall(r"^net \d+:", info, re.M)) != manifest["network_count"]
            or not re.search(r"host mem size: 0\b", info)
            or re.search(r"static\s+addr mode: (?!2\b)", info)
            or re.search(r"input: gate, .*float32", info)
            or target.stat().st_size > base_model.stat().st_size + (64 << 20)):
        raise ValueError("Unexpected graph inventory, IO, host memory or duplicated coefficients")
    (out_dir / "model-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    shutil.copytree(base_model.parent / "config", out_dir / "config")
    shutil.copyfile(base_model.parent / manifest["embed_file"], out_dir / manifest["embed_file"])
    return target


def main(argv=None):
    ap = argparse.ArgumentParser(description="Compile Qwen3.5 Dense 128K 4-core static fused BModel")
    ap.add_argument("-m", "--model_path", required=True, help="HF checkpoint directory")
    ap.add_argument("-o", "--out_dir", required=True, help="Output directory")
    ap.add_argument("-s", "--seq_length", type=int, default=131072)
    ap.add_argument("--windows", type=str, default="", help="Comma-separated KV windows override")
    ap.add_argument("--prefill_lens", type=str, default="", help="Comma-separated prefill bucket lengths")
    ap.add_argument("--gdn_lens", type=str, default="", help="Comma-separated GDN bucket lengths")
    ap.add_argument("--gdn_chunk_size", type=int, default=DEFAULT_GDN_CHUNK_SIZE)
    ap.add_argument("--lm_head_quantize", type=str, default="BF16", choices=["BF16", "W8BF16", "W4BF16"])
    ap.add_argument("--max_pixels", type=str, default="768,768")
    ap.add_argument("--vit_buckets", type=str, default="",
                    help="Comma-separated static ViT patch buckets (default: 256,576,768,1024,1536,2304)")
    ap.add_argument("--llm_only", action="store_true")
    ap.add_argument("--chip", type=str, default="cv84x6")
    ap.add_argument("-j", "--workers", type=int, default=4)
    ap.add_argument("--model_name", type=str, default=None)
    ap.add_argument("--only_mlir", action="store_true")
    ap.add_argument("--extend_decode", type=Path, help="Existing fused BModel for B=2/4 extension")
    ap.add_argument("--shift_build", type=Path, help="Original shift build with addressed MLIR")
    a = ap.parse_args(argv)
    if a.extend_decode:
        if not a.shift_build:
            ap.error("--extend_decode requires --shift_build")
        return extend_decode(Path(a.model_path), Path(a.out_dir), a.shift_build,
                             a.extend_decode, a.workers, a.chip)

    wins = _parse_int_list(a.windows) if a.windows else stage_windows(a.seq_length)
    pf_lens = _parse_int_list(a.prefill_lens) if a.prefill_lens else DEFAULT_PREFILL_LENS
    gdn_lens = _parse_int_list(a.gdn_lens) if a.gdn_lens else DEFAULT_GDN_LENS
    mp = tuple(int(x.strip()) for x in a.max_pixels.split(","))
    vb = _parse_int_list(a.vit_buckets) if a.vit_buckets else None
    out = build_all(
        Path(a.model_path), Path(a.out_dir),
        capacity=a.seq_length, windows=wins,
        prefill_lens=pf_lens, gdn_lens=gdn_lens, gdn_chunk_size=a.gdn_chunk_size,
        include_vit=not a.llm_only, max_pixels=mp,
        lm_head_quantize=a.lm_head_quantize, chip=a.chip,
        workers=a.workers, model_name=a.model_name, only_mlir=a.only_mlir,
        vit_buckets=vb,
    )
    print(f"[qwen35_fused4] DONE -> {out}", flush=True)


if __name__ == "__main__":
    main()
