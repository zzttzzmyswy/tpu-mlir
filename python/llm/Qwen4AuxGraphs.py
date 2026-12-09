"""Self-contained auxiliary TPU subgraphs for Qwen4-35B-A3B (PLE, embedding, M-RoPE, QSA, vision controls)."""
import json
import os
import re
import struct
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors import safe_open
from torch import nn

from llm.Qwen4Vision import vision_positions


def resolve_chip(chip: str) -> str:
    """Resolve cv84x6/bm1684x2 alias against the active tpu-mlir runtime."""
    from utils.tpu_info import get_tpu_info
    try:
        get_tpu_info(chip)
        return chip
    except KeyError:
        alt = {"cv84x6": "bm1684x2", "bm1684x2": "cv84x6"}.get(chip)
        if alt is not None:
            get_tpu_info(alt)
            return alt
        raise


class SafetensorsReader:
    """Direct reader for sharded or single-file HF safetensors checkpoints."""

    def __init__(self, ckpt: Path):
        self.ckpt = Path(ckpt)
        index_path = self.ckpt / "model.safetensors.index.json"
        if index_path.is_file():
            self.wmap = json.loads(index_path.read_text())["weight_map"]
        else:
            self.wmap = {}
            for sf in sorted(self.ckpt.glob("*.safetensors")):
                with safe_open(str(sf), framework="pt", device="cpu") as f:
                    for key in f.keys():
                        self.wmap[key] = sf.name
        self._handles = {}

    def _handle(self, key: str):
        fn = self.wmap[key]
        if fn not in self._handles:
            self._handles[fn] = safe_open(str(self.ckpt / fn), framework="pt", device="cpu")
        return self._handles[fn]

    def pt(self, key: str) -> torch.Tensor:
        return self._handle(key).get_tensor(key)

    def slice(self, key: str):
        return self._handle(key).get_slice(key)

    def f32(self, key: str) -> np.ndarray:
        return self.pt(key).float().numpy()

    read = f32


def _load_configs(ckpt: Path):
    raw = json.loads((Path(ckpt) / "config.json").read_text())
    return SimpleNamespace(**raw["text_config"]), SimpleNamespace(**raw["vision_config"]), raw


def _mlir_header(name: str, weight_file: str, chip: str, cores: int = 1) -> str:
    return (
        f'module @{name} attributes {{module.FLOPs = 1024 : i64, module.addr_mode = "io_tag", '
        f'module.asymmetric = false, module.chip = "{chip}", module.cores = {cores} : i64, '
        f'module.devices = 1 : i64, module.high_precision = false, module.mode = "F32", '
        f'module.platform = "LLM", module.q_group_size = 0 : i64, module.q_symmetric = false, '
        f'module.state = "TPU_LOWERED", module.top_run_mode = "STATIC", '
        f'module.weight_file = "{weight_file}"}} {{\n'
    )


def _compile_tpu_mlir(mlir_path: Path, bmodel_path: Path, cleanup_npz: Path = None):
    from utils.mlir_shell import mlir_to_model
    prev = Path.cwd()
    os.chdir(mlir_path.parent)
    try:
        mlir_to_model(tpu_mlir=mlir_path.name, final_mlir=f"{mlir_path.stem}_final.mlir",
                      bmodel_path=str(bmodel_path.resolve()), disable_layer_group=True)
    finally:
        os.chdir(prev)
    if cleanup_npz is not None:
        cleanup_npz.unlink(missing_ok=True)
    return bmodel_path


def compile_onnx_subgraph(name, net, sample_args, input_names, output_names, out_dir: Path, *,
                          chip="cv84x6", precision="F32", cores=1, opset=13, only_mlir=False,
                          bf16_matmul=False):
    """Export a PyTorch module to ONNX -> TOP MLIR -> optional CV84X6 BModel."""
    folder = Path(out_dir) / name
    folder.mkdir(parents=True, exist_ok=True)
    onnx_path, mlir_path = folder / f"{name}.onnx", folder / f"{name}.mlir"
    bmodel_path = Path(out_dir) / f"{name}.bmodel"
    with torch.no_grad():
        torch.onnx.export(net.eval(), sample_args, str(onnx_path), input_names=input_names,
                          output_names=output_names, opset_version=opset, dynamo=False)
    subprocess.run(["model_transform.py", "--model_name", name, "--model_def", onnx_path.name,
                    "--mlir", mlir_path.name], cwd=folder, check=True)
    if only_mlir:
        return mlir_path
    cmd = ["model_deploy.py", "--mlir", mlir_path.name, "--chip", resolve_chip(chip),
           "--num_core", str(cores), "--quantize", precision, "--model", str(bmodel_path.resolve())]
    if bf16_matmul:
        mlir_txt = mlir_path.read_text()
        q_lines = []
        for ln in re.findall(r"top\.MatMul.*loc\((#loc\d+)\)", mlir_txt):
            m = re.search(rf'{re.escape(ln)} = loc\("([^"]+)"\)', mlir_txt)
            if m:
                q_lines.append(f"{m.group(1)} BF16\n")
        if q_lines:
            qtable = folder / f"{name}_qtable.txt"
            qtable.write_text("".join(q_lines))
            cmd += ["--quantize_table", qtable.name]
    subprocess.run(cmd, cwd=folder, check=True)
    return bmodel_path


# --- PLE lexical hash & 3/4-bit bit-plane packing ---

def _quantize_rows(values, peak):
    scale = (np.max(np.abs(values), axis=1, keepdims=True) / peak).astype(np.float16)
    divisor = np.where(scale == 0, np.float16(1), scale)
    return np.rint(values / divisor).clip(-peak, peak).astype(np.int8).view(np.uint8), scale


def pack_rows(values):
    if values.ndim != 2 or values.shape[1] % 2:
        raise ValueError("Expected a matrix with an even channel count")
    codes, scale = _quantize_rows(values, 7)
    codes &= 15
    return codes[:, ::2] | (codes[:, 1::2] << 4), scale


def unpack_rows(packed, scales):
    codes = np.stack((packed & 15, packed >> 4), axis=-1).astype(np.int8)
    return (((codes ^ 8) - 8).reshape(len(codes), -1)).astype(np.float32) * scales.astype(np.float32)


def _quantize_ple_codes(values, bits, *, fit_scale=False):
    if bits not in (3, 4):
        raise ValueError("Expected three or four lexical bit planes")
    bound = 1 << (bits - 1)
    if values.ndim != 2 or values.shape[1] % 8:
        raise ValueError("Expected a matrix with a channel count divisible by eight")
    if fit_scale:
        direction = np.where(values.min(1, keepdims=True) + values.max(1, keepdims=True) > 0,
                             np.float32(-1), np.float32(1))
        x = values * direction
        scale = np.sqrt(np.mean(x * x, axis=1, keepdims=True)) * np.float32(0.65 if bits == 3 else 0.34)
        for _ in range(6):
            q = np.rint(x / np.maximum(scale, 1e-20)).clip(-bound, bound - 1)
            scale = (x * q).sum(1, keepdims=True) / np.maximum((q * q).sum(1, keepdims=True), 1)
        scale = scale.astype(np.float16)
        codes = np.rint(x / np.maximum(scale.astype(np.float32), 1e-20)).clip(-bound, bound - 1).astype(np.int8)
        scale = (scale * direction).astype(np.float16)
    else:
        codes, scale = _quantize_rows(values, bound - 1)
    return codes, scale


def pack_ple_planes(values, bits, *, fit_scale=False):
    codes, scale = _quantize_ple_codes(values, bits, fit_scale=fit_scale)
    planes = [np.packbits((codes >> bit) & 1, axis=1, bitorder="little") for bit in range(bits)]
    return np.stack(planes, axis=1), scale


PLE_W4_MAGIC = 0x504C4534  # "PLE4"
PLE_W4_VERSION = 1
PLE_W4_HEADER_BYTES = 256
PLE_W4_ROW_STRIDE = 66  # 64B packed nibbles (128 x int4) + 2B fp16 scale
EMBED_W8_MAGIC = 0x454D4238  # "EMB8"
EMBED_W8_VERSION = 1
EMBED_W8_HEADER_BYTES = 64


def pack_ple_w4_rows(values, *, fit_scale=True):
    """Pack [N, 128] PLE rows into CPU NEON-friendly [N, 66] uint8: [64B nibbles | 2B fp16 scale]."""
    if values.ndim != 2 or values.shape[1] != 128:
        raise ValueError(f"Expected [N, 128] PLE rows, got {values.shape}")
    codes, scale = _quantize_ple_codes(values, 4, fit_scale=fit_scale)
    u4 = codes.view(np.uint8) & np.uint8(0x0F)
    out = np.empty((values.shape[0], PLE_W4_ROW_STRIDE), dtype=np.uint8)
    out[:, :64] = u4[:, 0::2] | (u4[:, 1::2] << np.uint8(4))
    out[:, 64:66] = np.ascontiguousarray(scale, dtype="<f2").view(np.uint8).reshape(-1, 2)
    return out


def unpack_ple_w4_rows(raw_rows):
    """Decode [N, 66] packed CPU PLE W4 rows back to [N, 128] float32."""
    raw = np.asarray(raw_rows, dtype=np.uint8)
    if raw.ndim != 2 or raw.shape[1] != PLE_W4_ROW_STRIDE:
        raise ValueError(f"Expected [N, {PLE_W4_ROW_STRIDE}] uint8 rows, got {raw.shape}")
    nib = raw[:, :64]
    lo = ((nib & np.uint8(0x0F)).astype(np.int16) ^ 8) - 8
    hi = ((nib >> np.uint8(4)).astype(np.int16) ^ 8) - 8
    codes = np.empty((raw.shape[0], 128), dtype=np.float32)
    codes[:, 0::2] = lo
    codes[:, 1::2] = hi
    scales = np.ascontiguousarray(raw[:, 64:66]).view("<f2").reshape(-1, 1).astype(np.float32)
    return codes * scales


def pack_embed_w8_rows(values, *, group_size=128):
    """Pack [N, H] embedding rows into CPU NEON-friendly [N, H + 2*(H/G)] uint8: [int8 codes | fp16 scales]."""
    if values.ndim != 2 or values.shape[1] % group_size != 0:
        raise ValueError(f"Expected [N, H] divisible by {group_size}, got {values.shape}")
    n, hidden = values.shape
    groups = hidden // group_size
    u8_codes, scales = pack_embedding_groups(values.reshape(-1, group_size), 8)
    i8_codes = (u8_codes.astype(np.int16) - 128).astype(np.int8).reshape(n, hidden)
    out = np.empty((n, hidden + groups * 2), dtype=np.uint8)
    out[:, :hidden] = i8_codes.view(np.uint8)
    out[:, hidden:] = np.ascontiguousarray(scales.reshape(n, groups), dtype="<f2").view(np.uint8)
    return out


def unpack_embed_w8_rows(raw_rows, hidden_size=2048, group_size=128):
    """Decode [N, H + 2*(H/G)] packed CPU W8 embedding rows back to [N, H] float32."""
    raw = np.asarray(raw_rows, dtype=np.uint8)
    groups = hidden_size // group_size
    stride = hidden_size + groups * 2
    if raw.ndim != 2 or raw.shape[1] != stride:
        raise ValueError(f"Expected [N, {stride}] uint8 rows, got {raw.shape}")
    codes = raw[:, :hidden_size].view(np.int8).astype(np.float32).reshape(-1, groups, group_size)
    scales = np.ascontiguousarray(raw[:, hidden_size:]).view("<f2").reshape(-1, groups, 1).astype(np.float32)
    return (codes * scales).reshape(-1, hidden_size)


def export_ple_w4_bin(ckpt: Path, out_path: Path, *, fit_scale=True, reader: SafetensorsReader = None,
                      workers: int = 8, chunk_rows: int = 16384) -> Path:
    """Export Qwen4 PLE W4 table to a standalone CPU/ION-mmap binary with fixed 256B header."""
    text, _, _ = _load_configs(ckpt)
    reader = reader or SafetensorsReader(ckpt)
    ctrl = load_ple_controls(ckpt, reader)
    num_heads = len(ctrl.widths)
    if num_heads > 16 or len(ctrl.multipliers) != 3:
        raise ValueError(f"Unsupported PLE head/multiplier layout: {num_heads} heads, {len(ctrl.multipliers)} mults")
    eos = int(text.eos_token_id[0] if isinstance(text.eos_token_id, list) else text.eos_token_id)
    vocab = int(text.vocab_size)
    widths_pad = [int(w) for w in ctrl.widths] + [0] * (16 - num_heads)
    offsets_pad = [int(o) for o in ctrl.offsets] + [0] * (16 - num_heads)
    total_rows = int(sum(ctrl.widths))
    hdr = struct.pack(
        "<8I3Q16I16QQ",
        PLE_W4_MAGIC, PLE_W4_VERSION, eos, vocab, num_heads, 128,
        PLE_W4_ROW_STRIDE, PLE_W4_HEADER_BYTES,
        int(ctrl.multipliers[0]), int(ctrl.multipliers[1]), int(ctrl.multipliers[2]),
        *widths_pad, *offsets_pad, total_rows,
    )
    assert len(hdr) == PLE_W4_HEADER_BYTES
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    def _pack_chunk(arr_f32):
        return pack_ple_w4_rows(arr_f32, fit_scale=fit_scale)

    max_workers = max(1, int(workers))
    with open(tmp_path, "wb") as f:
        f.write(hdr)
        written = 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for key, first, rows in ctrl.extents:
                if first >= total_rows:
                    break
                take = min(rows, total_rows - first)
                sl = reader.slice(key)
                pending = []
                for off in range(0, take, chunk_rows):
                    stop = min(off + chunk_rows, take)
                    arr = sl[off:stop].float().numpy()
                    pending.append(pool.submit(_pack_chunk, arr))
                    if len(pending) >= max_workers * 2:
                        f.write(pending.pop(0).result().tobytes())
                for fut in pending:
                    f.write(fut.result().tobytes())
                written += take
        if written != total_rows:
            raise ValueError(f"Expected {total_rows} PLE rows, wrote {written}")
    tmp_path.replace(out_path)
    return out_path


def export_embed_w8_bin(ckpt: Path, out_path: Path, *, group_size: int = 128,
                        reader: SafetensorsReader = None, chunk_rows: int = 4096) -> Path:
    """Export Qwen4 token_embedding W8 table to a standalone CPU/ION-mmap binary with fixed 64B header."""
    text, _, _ = _load_configs(ckpt)
    reader = reader or SafetensorsReader(ckpt)
    vocab, hidden = int(text.vocab_size), int(text.hidden_size)
    if hidden % group_size != 0:
        raise ValueError(f"hidden_size {hidden} not divisible by group_size {group_size}")
    row_stride = hidden + (hidden // group_size) * 2
    hdr = struct.pack(
        "<7I9I",
        EMBED_W8_MAGIC, EMBED_W8_VERSION, vocab, hidden, group_size,
        row_stride, EMBED_W8_HEADER_BYTES, *([0] * 9),
    )
    assert len(hdr) == EMBED_W8_HEADER_BYTES
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    sl = reader.slice("model.language_model.embed_tokens.weight")
    with open(tmp_path, "wb") as f:
        f.write(hdr)
        for start in range(0, vocab, chunk_rows):
            rows = sl[start:min(start + chunk_rows, vocab)].float().numpy()
            f.write(pack_embed_w8_rows(rows, group_size=group_size).tobytes())
    tmp_path.replace(out_path)
    return out_path


def pack_three_bit_rows(values, *, fit_scale=False):
    return pack_ple_planes(values, 3, fit_scale=fit_scale)


class PleHash(nn.Module):
    """Produce exact head-local row indices from [current, previous, older] token IDs in FP32."""

    def __init__(self, multipliers, sizes, eos, vocab_size):
        super().__init__()
        if (len(multipliers) != 3 or len(sizes) == 0 or len(sizes) % 2
                or not 0 < vocab_size <= 2**24 or not 0 <= eos < vocab_size or min(multipliers) < 0
                or max(multipliers) * (vocab_size - 1) >= 2**63 or min(sizes) < 1
                or max(sizes) >= 2**24 - 1):
            raise ValueError("PLE controls exceed exact graph arithmetic bounds")
        self.eos, self.half = float(eos), len(sizes) // 2
        for name, val in [
            ("digits", [[(int(m) >> (8 * i)) & 255 for m in multipliers] for i in range(8)]),
            ("bit_divisors", [1 / (2**i) for i in range(8)]),
        ]:
            self.register_buffer(name, torch.tensor(val, dtype=torch.float32))
        residues = np.array([[pow(2, i, int(m)) for i in range(64)] for m in sizes])
        widths = np.asarray(sizes)
        for name, val in [("hi", residues // 1024), ("lo", residues % 1024), ("widths", widths),
                          ("width_hi", widths // 1024), ("width_lo", widths % 1024)]:
            self.register_buffer(name, torch.tensor(val, dtype=torch.float32))

    def forward(self, windows):
        tokens = windows.float()
        older = torch.where(tokens[:, 1:2] == self.eos, self.eos, tokens[:, 2:3])
        tokens = torch.cat((tokens[:, :2], older), dim=1)
        mid = torch.floor(tokens / 256)
        high = torch.floor(mid / 256)
        parts = (tokens - mid * 256, mid - high * 256, high)
        carry, octets = 0, []
        for i in range(8):
            value = carry + parts[0] * self.digits[i]
            for j in range(1, min(i, 2) + 1):
                value = value + parts[j] * self.digits[i - j]
            carry = torch.floor(value / 256)
            octets.append(value - carry * 256)
        shifted = torch.floor(torch.stack(octets, dim=-1).unsqueeze(-1) * self.bit_divisors)
        bits = (shifted - 2 * torch.floor(shifted / 2)).flatten(2)
        two = torch.abs(bits[:, 0:1] - bits[:, 1:2])
        three = torch.abs(two - bits[:, 2:3])
        hi = torch.cat(((two * self.hi[:self.half]).sum(-1), (three * self.hi[self.half:]).sum(-1)), dim=1)
        lo = torch.cat(((two * self.lo[:self.half]).sum(-1), (three * self.lo[self.half:]).sum(-1)), dim=1)
        q = torch.floor((hi * 1024 + lo) / self.widths)
        rem = (hi - q * self.width_hi) * 1024 + (lo - q * self.width_lo)
        rem = torch.where(rem < 0, rem + self.widths, rem)
        return torch.where(rem >= self.widths, rem - self.widths, rem)


class RowIndices(PleHash):
    def forward(self, windows):
        return super().forward(windows).transpose(0, 1).int()


def render_ple_lookup_mlir(name, rows, preceding_heads=0, *, bits=4, chip="cv84x6"):
    if bits not in (3, 4):
        raise ValueError("Expected three or four lexical bit planes")
    rt = "tensor<8x128xf32>"
    extra_args = "".join(f", %arg{i + 1}: {rt}" for i in range(preceding_heads))
    extra_in = "".join(f'    %h{i} = "top.Input"(%arg{i + 1}) : ({rt}) -> {rt} loc("head_{i:02}")\n'
                       for i in range(preceding_heads))
    width = (preceding_heads + 1) * 128
    join = ""
    if preceding_heads:
        vals = ", ".join([f"%h{i}" for i in range(preceding_heads)] + ["%out"])
        types = ", ".join([rt] * (preceding_heads + 1))
        join = f'    %lexical = "tpu.Concat"({vals}) {{axis=1:si32}} : ({types}) -> tensor<8x{width}xf32> loc("lexical")\n'
    res = "lexical" if preceding_heads else "out"
    return _mlir_header(name, f"{name}.npz", chip) + (
        f'  func.func @main(%arg0: tensor<8xsi32>{extra_args}) -> tensor<8x{width}xf32> {{\n'
        f'    %none = "top.None"() : () -> none loc(unknown)\n'
        f'    %i = "top.Input"(%arg0) : (tensor<8xsi32>) -> tensor<8xsi32> loc("row")\n{extra_in}'
        f'    %w = "top.Weight"() : () -> tensor<{rows}x{bits}x16xui8> loc("pairs")\n'
        f'    %s = "top.Weight"() : () -> tensor<{rows}x1xf16> loc("scales")\n'
        f'    %lut = "top.Weight"() : () -> tensor<256x8xf32> loc("bits")\n'
        f'    %packed = "tpu.Gather"(%w,%i,%none) {{axis=0:si32,if_neg_index=false}} : (tensor<{rows}x{bits}x16xui8>,tensor<8xsi32>,none) -> tensor<8x{bits}x16xui8> loc("packed_rows")\n'
        f'    %lookup = "tpu.Cast"(%packed) {{with_scale=false}} : (tensor<8x{bits}x16xui8>) -> tensor<8x{bits}x16xsi32> loc("index")\n'
        f'    %codes = "tpu.Gather"(%lut,%lookup,%none) {{axis=0:si32,if_neg_index=false}} : (tensor<256x8xf32>,tensor<8x{bits}x16xsi32>,none) -> tensor<8x{bits}x16x8xf32> loc("pairs_to_codes")\n'
        f'    %sign = "top.Weight"() : () -> tensor<1x{bits}x1x1xf32> loc("bit_weights")\n'
        f'    %signed = "tpu.Mul"(%codes,%sign) : (tensor<8x{bits}x16x8xf32>,tensor<1x{bits}x1x1xf32>) -> tensor<8x{bits}x16x8xf32> loc("weighted_bits")\n'
        f'    %sum = "tpu.Reduce"(%signed,%none,%none) {{axes=[1],keepdims=false,mode="ReduceSum"}} : (tensor<8x{bits}x16x8xf32>,none,none) -> tensor<8x16x8xf32> loc("integer_codes")\n'
        f'    %flat = "tpu.Reshape"(%sum) {{shape=[8,128]}} : (tensor<8x16x8xf32>) -> tensor<8x128xf32> loc("codes")\n'
        f'    %scale = "tpu.Gather"(%s,%i,%none) {{axis=0:si32,if_neg_index=false}} : (tensor<{rows}x1xf16>,tensor<8xsi32>,none) -> tensor<8x1xf16> loc("row_scales")\n'
        f'    %float = "tpu.Cast"(%scale) {{with_scale=false}} : (tensor<8x1xf16>) -> tensor<8x1xf32> loc("scale_f32")\n'
        f'    %out = "tpu.Mul"(%flat,%float) : (tensor<8x128xf32>,tensor<8x1xf32>) -> tensor<8x128xf32> loc("rows")\n{join}'
        f'    return %{res} : tensor<8x{width}xf32>\n  }}\n}}\n'
    )


def load_ple_controls(ckpt: Path, reader: SafetensorsReader = None):
    text, _, _ = _load_configs(ckpt)
    reader = reader or SafetensorsReader(ckpt)
    ple_layer = int(text.ple_layer_ids[0]) - 1
    prefix = f"model.language_model.layers.{ple_layer}.ple.ple_embedding."
    multipliers = reader.pt(prefix + "layer_multipliers").tolist()
    widths = reader.pt(prefix + "ngram_heads_vocab_sizes").tolist()
    offsets = reader.pt(prefix + "ngram_heads_offsets").tolist()
    extents, cursor = [], 0
    for s in range(int(getattr(text, "split_ngram_parts", 128))):
        key = f"{prefix}ngram_embedding.shard_{s}.weight"
        shape = reader.slice(key).get_shape()
        if len(shape) != 2 or shape[1] != 128:
            raise ValueError(f"Expected 128-channel PLE shard for {key}, got {shape}")
        extents.append((key, cursor, int(shape[0])))
        cursor += int(shape[0])
    if offsets != list(np.cumsum([0] + widths[:-1])) or sum(widths) > cursor:
        raise ValueError("Inconsistent PLE head offsets/widths in HF checkpoint")
    return SimpleNamespace(
        ple_layer=ple_layer, multipliers=multipliers, widths=widths, offsets=offsets,
        counts=widths[:-1] + [cursor - offsets[-1]], extents=extents, total_rows=cursor,
    )


def pack_ple_head_from_ckpt(ckpt: Path, start: int, count: int, *, bits=4, fit_scale=True,
                            reader: SafetensorsReader = None, extents=None):
    reader = reader or SafetensorsReader(ckpt)
    extents = extents if extents is not None else load_ple_controls(ckpt, reader).extents
    packed = np.empty((count, bits, 16), np.uint8)
    scales = np.empty((count, 1), np.float16)
    end, written = start + count, 0
    for key, first, rows in extents:
        lo, hi = max(first, start), min(first + rows, end)
        if lo >= hi:
            continue
        sl = reader.slice(key)
        for off in range(lo - first, hi - first, 4096):
            stop = min(off + 4096, hi - first)
            dest = slice((first + off) - start, (first + stop) - start)
            packed[dest], scales[dest] = pack_ple_planes(sl[off:stop].float().numpy(), bits, fit_scale=fit_scale)
        written += hi - lo
    if written != count:
        raise ValueError(f"PLE head range [{start}, {end}) exceeds checkpoint shards")
    return packed, scales


def render_ple_quad_mlir(name, head_base, counts, rows_n, *, preceding_quads=0, bits=4,
                         chip="cv84x6", cores=4, weight_file=None):
    """Merge 4 PLE heads into one 4-core static TPU MLIR graph outputting BF16 directly."""
    if bits not in (3, 4) or len(counts) != 4:
        raise ValueError("Expected 4 PLE heads with 3 or 4 lexical bit planes")
    dt = "bf16"
    qt = f"tensor<{rows_n}x512x{dt}>"
    extra_args = "".join(f", %arg{i + 1}: {qt}" for i in range(preceding_quads))
    extra_in = "".join(f'    %q{i} = "top.Input"(%arg{i + 1}) : ({qt}) -> {qt} loc("quad_{i}")\n'
                       for i in range(preceding_quads))
    in_ty = f"tensor<16x{rows_n}xsi32>"
    w_out = (preceding_quads + 1) * 512
    lines = [
        _mlir_header(name, weight_file or f"{name}.npz", chip, cores=cores),
        f'  func.func @main(%arg0: {in_ty}{extra_args}) -> tensor<{rows_n}x{w_out}x{dt}> {{\n',
        '    %none = "top.None"() : () -> none loc(unknown)\n',
        f'    %ids = "top.Input"(%arg0) : ({in_ty}) -> {in_ty} loc("rows")\n{extra_in}',
        '    %lut = "top.Weight"() : () -> tensor<256x8xf32> loc("bits")\n',
        f'    %sign = "top.Weight"() : () -> tensor<1x{bits}x1x1xf32> loc("bit_weights")\n',
    ]
    h_outs = []
    for k, nrows in enumerate(counts):
        row_off = head_base + k
        lines += [
            f'    %w{k} = "top.Weight"() : () -> tensor<{nrows}x{bits}x16xui8> loc("pairs_{k}")\n',
            f'    %s{k} = "top.Weight"() : () -> tensor<{nrows}x1xf16> loc("scales_{k}")\n',
            f'    %sl{k} = "tpu.Slice"(%ids,%none,%none,%none,%none) {{ends=[{row_off + 1},{rows_n}],hasparamConvert_axes=[],offset=[{row_off},0],steps=[1,1]}} : ({in_ty},none,none,none,none) -> tensor<1x{rows_n}xsi32> loc("sl_{k}")\n',
            f'    %i{k} = "tpu.Reshape"(%sl{k}) {{shape=[{rows_n}]}} : (tensor<1x{rows_n}xsi32>) -> tensor<{rows_n}xsi32> loc("row_{k}")\n',
            f'    %p{k} = "tpu.Gather"(%w{k},%i{k},%none) {{axis=0:si32,if_neg_index=false}} : (tensor<{nrows}x{bits}x16xui8>,tensor<{rows_n}xsi32>,none) -> tensor<{rows_n}x{bits}x16xui8> loc("packed_{k}")\n',
            f'    %idx{k} = "tpu.Cast"(%p{k}) {{with_scale=false}} : (tensor<{rows_n}x{bits}x16xui8>) -> tensor<{rows_n}x{bits}x16xsi32> loc("idx_{k}")\n',
            f'    %c{k} = "tpu.Gather"(%lut,%idx{k},%none) {{axis=0:si32,if_neg_index=false}} : (tensor<256x8xf32>,tensor<{rows_n}x{bits}x16xsi32>,none) -> tensor<{rows_n}x{bits}x16x8xf32> loc("codes_{k}")\n',
            f'    %sg{k} = "tpu.Mul"(%c{k},%sign) : (tensor<{rows_n}x{bits}x16x8xf32>,tensor<1x{bits}x1x1xf32>) -> tensor<{rows_n}x{bits}x16x8xf32> loc("wbits_{k}")\n',
            f'    %sm{k} = "tpu.Reduce"(%sg{k},%none,%none) {{axes=[1],keepdims=false,mode="ReduceSum"}} : (tensor<{rows_n}x{bits}x16x8xf32>,none,none) -> tensor<{rows_n}x16x8xf32> loc("icodes_{k}")\n',
            f'    %fl{k} = "tpu.Reshape"(%sm{k}) {{shape=[{rows_n},128]}} : (tensor<{rows_n}x16x8xf32>) -> tensor<{rows_n}x128xf32> loc("flat_{k}")\n',
            f'    %sc{k} = "tpu.Gather"(%s{k},%i{k},%none) {{axis=0:si32,if_neg_index=false}} : (tensor<{nrows}x1xf16>,tensor<{rows_n}xsi32>,none) -> tensor<{rows_n}x1xf16> loc("rsc_{k}")\n',
            f'    %sf{k} = "tpu.Cast"(%sc{k}) {{with_scale=false}} : (tensor<{rows_n}x1xf16>) -> tensor<{rows_n}x1xf32> loc("scf_{k}")\n',
            f'    %o{k} = "tpu.Mul"(%fl{k},%sf{k}) : (tensor<{rows_n}x128xf32>,tensor<{rows_n}x1xf32>) -> tensor<{rows_n}x128xf32> loc("h_{k}")\n',
        ]
        h_outs.append(f"%o{k}")
    lines.append(f'    %qcat = "tpu.Concat"({",".join(h_outs)}) {{axis=1:si32}} : ({",".join([f"tensor<{rows_n}x128xf32>"] * 4)}) -> tensor<{rows_n}x512xf32> loc("qcat")\n')
    lines.append(f'    %qout = "tpu.Cast"(%qcat) {{with_scale=false}} : (tensor<{rows_n}x512xf32>) -> {qt} loc("qout")\n')
    if preceding_quads:
        for i in range(preceding_quads):
            lines.append(f'    %qp{i} = "tpu.AddConst"(%q{i}) {{const_val = 0.0 : f64}} : ({qt}) -> {qt} loc("cp_{i}")\n')
        vals = ", ".join([f"%qp{i}" for i in range(preceding_quads)] + ["%qout"])
        types = ", ".join([qt] * (preceding_quads + 1))
        lines.append(f'    %all = "tpu.Concat"({vals}) {{axis=1:si32}} : ({types}) -> tensor<{rows_n}x{w_out}x{dt}> loc("lexical")\n')
        lines.append(f'    return %all : tensor<{rows_n}x{w_out}x{dt}>\n  }}\n}}\n')
    else:
        lines.append(f'    return %qout : {qt}\n  }}\n}}\n')
    return "".join(lines)


def export_ple_ids(ckpt: Path, out_dir: Path, chip="cv84x6", only_mlir=False, two_stage=True, cores=4):
    text, _, _ = _load_configs(ckpt)
    ctrl = load_ple_controls(ckpt)
    eos = text.eos_token_id[0] if isinstance(text.eos_token_id, list) else text.eos_token_id
    net = RowIndices(ctrl.multipliers, ctrl.widths, eos, text.vocab_size)
    if only_mlir or not two_stage:
        return compile_onnx_subgraph("ple_ids", net, torch.zeros(8, 3, dtype=torch.int32),
                                     ["window"], ["row_ids"], out_dir, chip=chip, cores=1, only_mlir=only_mlir)
    bms = []
    for rn in (1, 8):
        sub = Path(out_dir) / f"ple_ids_r{rn}"
        sub.mkdir(parents=True, exist_ok=True)
        bms.append(str(compile_onnx_subgraph("ple_ids", net, torch.zeros(rn, 3, dtype=torch.int32),
                                             ["window"], ["row_ids"], sub, chip=chip, cores=cores)))
    out_bm = Path(out_dir) / "ple_ids.bmodel"
    subprocess.run(["model_tool", "--combine", *bms, "-o", str(out_bm)], check=True)
    return out_bm


def export_ple_quad(ckpt: Path, quad_idx: int, out_dir: Path, *, bits=4, fit_scale=True,
                    chip="cv84x6", cores=4, only_mlir=False):
    reader = SafetensorsReader(ckpt)
    ctrl = load_ple_controls(ckpt, reader)
    name = f"ple_quad_{quad_idx}"
    head_base = quad_idx * 4
    counts = ctrl.counts[head_base:head_base + 4]
    preceding = 3 if quad_idx == 3 else 0
    folder = Path(out_dir) / name
    folder.mkdir(parents=True, exist_ok=True)
    target = chip if only_mlir else resolve_chip(chip)
    bit_lut = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder="little").astype(np.float32)
    weights = np.array([1 << i for i in range(bits)], dtype=np.float32)
    weights[-1] *= -1
    wd = {"bits": bit_lut, "bit_weights": weights.reshape(1, bits, 1, 1)}
    for k in range(4):
        h = head_base + k
        packed, scales = pack_ple_head_from_ckpt(ckpt, ctrl.offsets[h], ctrl.counts[h],
                                                 bits=bits, fit_scale=fit_scale, reader=reader, extents=ctrl.extents)
        wd[f"pairs_{k}"] = packed
        wd[f"scales_{k}"] = scales.view(np.uint16)
    npz_path = folder / f"{name}.npz"
    np.savez(npz_path, **wd)
    del wd
    if only_mlir:
        mlir_path = folder / f"{name}.mlir"
        mlir_path.write_text(render_ple_quad_mlir(name, head_base, counts, 1, preceding_quads=preceding,
                                                  bits=bits, chip=target, cores=cores))
        return mlir_path
    bms = []
    for rn in (1, 8):
        sub = folder / f"r{rn}"
        sub.mkdir(exist_ok=True)
        mp = sub / f"{name}.mlir"
        mp.write_text(render_ple_quad_mlir(name, head_base, counts, rn, preceding_quads=preceding,
                                           bits=bits, chip=target, cores=cores, weight_file=f"../{name}.npz"))
        bms.append(str(_compile_tpu_mlir(mp, sub / f"{name}.bmodel")))
    out_bm = Path(out_dir) / f"{name}.bmodel"
    subprocess.run(["model_tool", "--combine", *bms, "-o", str(out_bm)], check=True)
    npz_path.unlink(missing_ok=True)
    for b in bms:
        Path(b).unlink(missing_ok=True)
    return out_bm


def export_ple_head(ckpt: Path, head_idx: int, out_dir: Path, *, bits=4, fit_scale=True,
                    chip="cv84x6", only_mlir=False):
    reader = SafetensorsReader(ckpt)
    ctrl = load_ple_controls(ckpt, reader)
    name = f"ple_head_{head_idx:02d}"
    folder = Path(out_dir) / name
    folder.mkdir(parents=True, exist_ok=True)
    target = chip if only_mlir else resolve_chip(chip)
    preceding = len(ctrl.widths) - 1 if head_idx == len(ctrl.widths) - 1 else 0
    mlir_path = folder / f"{name}.mlir"
    mlir_path.write_text(render_ple_lookup_mlir(name, ctrl.counts[head_idx], preceding, bits=bits, chip=target))
    packed, scales = pack_ple_head_from_ckpt(ckpt, ctrl.offsets[head_idx], ctrl.counts[head_idx],
                                             bits=bits, fit_scale=fit_scale, reader=reader, extents=ctrl.extents)
    bit_lut = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder="little")
    weights = np.array([1 << i for i in range(bits)], dtype=np.float32)
    weights[-1] *= -1
    npz_path = folder / f"{name}.npz"
    np.savez(npz_path, pairs=packed, scales=scales.view(np.uint16),
             bits=bit_lut.astype(np.float32), bit_weights=weights.reshape(1, bits, 1, 1))
    del packed, scales
    return mlir_path if only_mlir else _compile_tpu_mlir(mlir_path, Path(out_dir) / f"{name}.bmodel", npz_path)


# --- Token embedding (W8/W4 grouped or native BF16) ---

def pack_embedding_groups(rows, bits):
    if bits == 4:
        return pack_rows(rows)
    if bits != 8:
        raise ValueError("Expected W4 or W8 embedding groups")
    scale = (np.abs(rows).max(axis=1, keepdims=True) / 127).astype(np.float16)
    code = np.rint(rows / np.maximum(scale.astype(np.float32), 1e-20)).clip(-127, 127)
    return (code + 128).astype(np.uint8), scale


def render_embedding_mlir(vocab: int, width: int, *, bits=8, chip="cv84x6",
                          rows_n=8, bf16_tiled=False, cores=1, weight_file="token_embedding.npz"):
    hdr = _mlir_header("token_embedding", weight_file, chip, cores=cores)
    if bits == 16:
        return hdr + (
            f'  func.func @main(%arg0: tensor<{rows_n}xsi32>) -> tensor<{rows_n}x{width}xf32> {{\n'
            f'    %none = "top.None"() : () -> none loc(unknown)\n'
            f'    %i = "top.Input"(%arg0) : (tensor<{rows_n}xsi32>) -> tensor<{rows_n}xsi32> loc("row")\n'
            f'    %w = "top.Weight"() : () -> tensor<{vocab}x{width}xbf16> loc("bf16")\n'
            f'    %rows = "tpu.Gather"(%w,%i,%none) {{axis=0:si32,if_neg_index=false}} : (tensor<{vocab}x{width}xbf16>,tensor<{rows_n}xsi32>,none) -> tensor<{rows_n}x{width}xbf16> loc("rows")\n'
            f'    %out = "tpu.Cast"(%rows) {{with_scale=false}} : (tensor<{rows_n}x{width}xbf16>) -> tensor<{rows_n}x{width}xf32> loc("embedding")\n'
            f'    return %out : tensor<{rows_n}x{width}xf32>\n  }}\n}}\n'
        )
    if bits not in (4, 8) or width % 128:
        raise ValueError("Grouped token_embedding requires bits in (4, 8) and width divisible by 128")
    per_byte, groups = 8 // bits, width // 128
    stored = width // per_byte
    ret_ty = f"tensor<{rows_n}x{width * 4}xbf16>" if bf16_tiled else f"tensor<{rows_n}x{width}xf32>"
    tail = (
        f'    %emb = "tpu.Reshape"(%group) {{shape=[{rows_n},{width}]}} : (tensor<{rows_n}x{groups}x128xf32>) -> tensor<{rows_n}x{width}xf32> loc("emb_f32")\n'
        f'    %bf = "tpu.Cast"(%emb) {{with_scale=false}} : (tensor<{rows_n}x{width}xf32>) -> tensor<{rows_n}x{width}xbf16> loc("emb_bf16")\n'
        f'    %out = "tpu.Concat"(%bf,%bf,%bf,%bf) {{axis=1:si32}} : (tensor<{rows_n}x{width}xbf16>,tensor<{rows_n}x{width}xbf16>,tensor<{rows_n}x{width}xbf16>,tensor<{rows_n}x{width}xbf16>) -> {ret_ty} loc("embedding")\n'
        if bf16_tiled else
        f'    %out = "tpu.Reshape"(%group) {{shape=[{rows_n},{width}]}} : (tensor<{rows_n}x{groups}x128xf32>) -> {ret_ty} loc("embedding")\n'
    )
    return hdr + (
        f'  func.func @main(%arg0: tensor<{rows_n}xsi32>) -> {ret_ty} {{\n'
        f'    %none = "top.None"() : () -> none loc(unknown)\n'
        f'    %i = "top.Input"(%arg0) : (tensor<{rows_n}xsi32>) -> tensor<{rows_n}xsi32> loc("row")\n'
        f'    %w = "top.Weight"() : () -> tensor<{vocab}x{stored}xui8> loc("pairs")\n'
        f'    %s = "top.Weight"() : () -> tensor<{vocab}x{groups}xf16> loc("scales")\n'
        f'    %lut = "top.Weight"() : () -> tensor<256x{per_byte}xf32> loc("nibbles")\n'
        f'    %packed = "tpu.Gather"(%w,%i,%none) {{axis=0:si32,if_neg_index=false}} : (tensor<{vocab}x{stored}xui8>,tensor<{rows_n}xsi32>,none) -> tensor<{rows_n}x{stored}xui8> loc("packed_rows")\n'
        f'    %lookup = "tpu.Cast"(%packed) {{with_scale=false}} : (tensor<{rows_n}x{stored}xui8>) -> tensor<{rows_n}x{stored}xsi32> loc("index")\n'
        f'    %codes = "tpu.Gather"(%lut,%lookup,%none) {{axis=0:si32,if_neg_index=false}} : (tensor<256x{per_byte}xf32>,tensor<{rows_n}x{stored}xsi32>,none) -> tensor<{rows_n}x{stored}x{per_byte}xf32> loc("pairs_to_codes")\n'
        f'    %flat = "tpu.Reshape"(%codes) {{shape=[{rows_n},{groups},128]}} : (tensor<{rows_n}x{stored}x{per_byte}xf32>) -> tensor<{rows_n}x{groups}x128xf32> loc("codes")\n'
        f'    %scale = "tpu.Gather"(%s,%i,%none) {{axis=0:si32,if_neg_index=false}} : (tensor<{vocab}x{groups}xf16>,tensor<{rows_n}xsi32>,none) -> tensor<{rows_n}x{groups}xf16> loc("row_scales")\n'
        f'    %float = "tpu.Cast"(%scale) {{with_scale=false}} : (tensor<{rows_n}x{groups}xf16>) -> tensor<{rows_n}x{groups}xf32> loc("scale_f32")\n'
        f'    %row_scale = "tpu.Reshape"(%float) {{shape=[{rows_n},{groups},1]}} : (tensor<{rows_n}x{groups}xf32>) -> tensor<{rows_n}x{groups}x1xf32> loc("group_scale")\n'
        f'    %group = "tpu.Mul"(%flat,%row_scale) : (tensor<{rows_n}x{groups}x128xf32>,tensor<{rows_n}x{groups}x1xf32>) -> tensor<{rows_n}x{groups}x128xf32> loc("scaled")\n'
        f'{tail}'
        f'    return %out : {ret_ty}\n  }}\n}}\n'
    )


def export_token_embedding(ckpt: Path, out_dir: Path, *, bits=8, chip="cv84x6", only_mlir=False,
                           bf16_tiled=True, cores=4):
    text, _, _ = _load_configs(ckpt)
    vocab, width = text.vocab_size, text.hidden_size
    folder = Path(out_dir) / "token_embedding"
    folder.mkdir(parents=True, exist_ok=True)
    target = chip if only_mlir else resolve_chip(chip)
    sl = SafetensorsReader(ckpt).slice("model.language_model.embed_tokens.weight")
    npz_path = folder / "token_embedding.npz"
    if bits == 16:
        np.savez(npz_path, bf16=sl[:].bfloat16().view(torch.int16).numpy().astype("<u2", copy=False))
    else:
        per_byte = 8 // bits
        pairs = np.empty((vocab, width // per_byte), np.uint8)
        scales = np.empty((vocab, width // 128), np.float16)
        for start in range(0, vocab, 1024):
            rows = sl[start:min(start + 1024, vocab)].float().numpy()
            codes, scale = pack_embedding_groups(rows.reshape(-1, 128), bits)
            dest = slice(start, start + len(rows))
            pairs[dest], scales[dest] = codes.reshape(len(rows), -1), scale.reshape(len(rows), -1)
        byte = np.arange(256, dtype=np.int32)
        nibbles = (np.stack(((byte & 15) ^ 8, (byte >> 4) ^ 8), axis=1) - 8) if bits == 4 else (byte - 128)[:, None]
        np.savez(npz_path, pairs=pairs, scales=scales.view(np.uint16), nibbles=nibbles.astype(np.float32))
    if not bf16_tiled or bits == 16 or only_mlir:
        mlir_path = folder / "token_embedding.mlir"
        mlir_path.write_text(render_embedding_mlir(vocab, width, bits=bits, chip=target,
                                                   rows_n=1 if bf16_tiled and bits != 16 else 8,
                                                   bf16_tiled=(bf16_tiled and bits != 16),
                                                   cores=cores if bf16_tiled and bits != 16 else 1))
        return mlir_path if only_mlir else _compile_tpu_mlir(mlir_path, Path(out_dir) / "token_embedding.bmodel", npz_path)
    bms = []
    for rn in (1, 8):
        sub = folder / f"r{rn}"
        sub.mkdir(exist_ok=True)
        mp = sub / "token_embedding.mlir"
        mp.write_text(render_embedding_mlir(vocab, width, bits=bits, chip=target, rows_n=rn,
                                            bf16_tiled=True, cores=cores, weight_file="../token_embedding.npz"))
        bms.append(str(_compile_tpu_mlir(mp, sub / "token_embedding.bmodel")))
    out_bm = Path(out_dir) / "token_embedding.bmodel"
    subprocess.run(["model_tool", "--combine", *bms, "-o", str(out_bm)], check=True)
    npz_path.unlink(missing_ok=True)
    for b in bms:
        Path(b).unlink(missing_ok=True)
    return out_bm


def export_decode_rope_prep(ckpt: Path, out_dir: Path, *, capacity=2304, chip="cv84x6", cores=4, only_mlir=False):
    """4-core 1-token text RoPE Gather table outputting BF16 stage inputs + FP32 QSA history."""
    text, _, _ = _load_configs(ckpt)
    tp = TextPositions(text, capacity)
    cos_tbl = torch.cat([tp.cos, tp.cos], dim=-1).numpy().astype(np.float32)
    sin_tbl = torch.cat([tp.sin, tp.sin], dim=-1).numpy().astype(np.float32)
    rot_w = cos_tbl.shape[1]
    folder = Path(out_dir) / "decode_prep"
    folder.mkdir(parents=True, exist_ok=True)
    target = chip if only_mlir else resolve_chip(chip)
    npz_path = folder / "qwen4_decode_prep.npz"
    np.savez(npz_path, cos_tbl=cos_tbl, sin_tbl=sin_tbl)
    mlir_path = folder / "qwen4_decode_prep.mlir"
    mlir_path.write_text(
        _mlir_header("qwen4_decode_prep", "qwen4_decode_prep.npz", target, cores=cores) + (
            f'  func.func @main(%arg0: tensor<1xsi32>) -> (tensor<1x1x1x{rot_w}xbf16>, tensor<1x1x1x{rot_w}xbf16>, tensor<1x{rot_w}xf32>, tensor<1x{rot_w}xf32>) {{\n'
            f'    %none = "top.None"() : () -> none loc(unknown)\n'
            f'    %p = "top.Input"(%arg0) : (tensor<1xsi32>) -> tensor<1xsi32> loc("pos")\n'
            f'    %ct = "top.Weight"() : () -> tensor<{capacity}x{rot_w}xf32> loc("cos_tbl")\n'
            f'    %st = "top.Weight"() : () -> tensor<{capacity}x{rot_w}xf32> loc("sin_tbl")\n'
            f'    %cf = "tpu.Gather"(%ct,%p,%none) {{axis=0:si32,if_neg_index=false}} : (tensor<{capacity}x{rot_w}xf32>,tensor<1xsi32>,none) -> tensor<1x{rot_w}xf32> loc("cos_f32")\n'
            f'    %sf = "tpu.Gather"(%st,%p,%none) {{axis=0:si32,if_neg_index=false}} : (tensor<{capacity}x{rot_w}xf32>,tensor<1xsi32>,none) -> tensor<1x{rot_w}xf32> loc("sin_f32")\n'
            f'    %cb = "tpu.Cast"(%cf) {{with_scale=false}} : (tensor<1x{rot_w}xf32>) -> tensor<1x{rot_w}xbf16> loc("cb2")\n'
            f'    %sb = "tpu.Cast"(%sf) {{with_scale=false}} : (tensor<1x{rot_w}xf32>) -> tensor<1x{rot_w}xbf16> loc("sb2")\n'
            f'    %c4 = "tpu.Reshape"(%cb) {{shape=[1,1,1,{rot_w}]}} : (tensor<1x{rot_w}xbf16>) -> tensor<1x1x1x{rot_w}xbf16> loc("cos_out")\n'
            f'    %s4 = "tpu.Reshape"(%sb) {{shape=[1,1,1,{rot_w}]}} : (tensor<1x{rot_w}xbf16>) -> tensor<1x1x1x{rot_w}xbf16> loc("sin_out")\n'
            f'    return %c4, %s4, %cf, %sf : tensor<1x1x1x{rot_w}xbf16>, tensor<1x1x1x{rot_w}xbf16>, tensor<1x{rot_w}xf32>, tensor<1x{rot_w}xf32>\n'
            f'  }}\n}}\n'
        )
    )
    return mlir_path if only_mlir else _compile_tpu_mlir(mlir_path, Path(out_dir) / "qwen4_decode_prep.bmodel", npz_path)


# --- M-RoPE & Vision control subgraphs ---

class TextPositions(nn.Module):
    def __init__(self, c, capacity):
        super().__init__()
        spec = c.rope_parameters
        width = int(c.head_dim * spec["partial_rotary_factor"])
        inv = 1 / (spec["rope_theta"]**(torch.arange(0, width, 2).float() / width))
        phase = torch.arange(capacity).float()[:, None] * inv
        self.register_buffer("cos", phase.cos())
        self.register_buffer("sin", phase.sin())
        axes = torch.zeros(width // 2, dtype=torch.int64)
        for a in (1, 2):
            axes[a:spec["mrope_section"][a] * 3:3] = a
        self.register_buffer("axis", axes)

    def forward(self, positions):
        def lookup(table):
            three = table.index_select(0, positions)
            row = torch.where(self.axis == 1, three[1], torch.where(self.axis == 2, three[2], three[0]))
            return torch.cat([row, row]).reshape(1, -1)
        return lookup(self.cos), lookup(self.sin)


class MultimodalPositionStep(TextPositions):
    def __init__(self, text, capacity, feature_grid):
        super().__init__(text, capacity)
        h, w = feature_grid
        steps = [[0, 0, 0, 1]] + [[0, r, c, 0] for r in range(h) for c in range(w)]
        steps[-1][3] = max(h, w)
        table = torch.tensor(steps, dtype=torch.float32)
        self.register_buffer("offsets", table[:, :3].contiguous())
        self.register_buffer("advances", table[:, 3].contiguous())

    def forward(self, cursor, patch):
        idx = (patch + 1).int()
        pos = (cursor + self.offsets.index_select(0, idx).reshape(3)).int()
        nxt = cursor + self.advances.index_select(0, idx)
        cos, sin = super().forward(pos)
        return cos, sin, pos, nxt.int()


class VisionPositions(nn.Module):
    def __init__(self, v, grid=(16, 16)):
        super().__init__()
        theta = (getattr(v, "rope_parameters", None) or {}).get("rope_theta", 10000.0)
        _, _, cos, sin = vision_positions(grid[0], grid[1], v.spatial_merge_size,
                                          v.hidden_size // v.num_heads, theta)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, rows):
        return self.cos.index_select(0, rows), self.sin.index_select(0, rows)


class NormalizePixels(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).reshape(1, 3, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).reshape(1, 3, 1))

    def forward(self, pixels):
        return ((pixels.reshape(pixels.shape[0], 3, -1) / 255.0 - self.mean) / self.std).flatten(1)


def export_text_positions(ckpt: Path, out_dir: Path, capacity=2304, grid=(16, 16), chip="cv84x6", only_mlir=False):
    text, vision, _ = _load_configs(ckpt)
    fgrid = (grid[0] // vision.spatial_merge_size, grid[1] // vision.spatial_merge_size)
    return compile_onnx_subgraph("text_positions", MultimodalPositionStep(text, capacity, fgrid),
                                 (torch.zeros(1), torch.full((1,), -1.0)), ["cursor", "patch"],
                                 ["cos", "sin", "position_ids", "next_cursor"], out_dir, chip=chip, only_mlir=only_mlir)


def export_vision_positions(ckpt: Path, out_dir: Path, grid=(16, 16), chip="cv84x6", only_mlir=False):
    _, vision, _ = _load_configs(ckpt)
    return compile_onnx_subgraph("vision_positions", VisionPositions(vision, grid),
                                 torch.arange(grid[0] * grid[1], dtype=torch.int32), ["rows"],
                                 ["cos", "sin"], out_dir, chip=chip, only_mlir=only_mlir)


def export_vision_normalize(ckpt: Path, out_dir: Path, grid=(16, 16), chip="cv84x6", only_mlir=False):
    _, vision, _ = _load_configs(ckpt)
    prep_path = Path(ckpt) / "preprocessor_config.json"
    prep = json.loads(prep_path.read_text()) if prep_path.is_file() else {}
    pixels = vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
    net = NormalizePixels(prep.get("image_mean", [0.5, 0.5, 0.5]), prep.get("image_std", [0.5, 0.5, 0.5]))
    return compile_onnx_subgraph("vision_normalize", net, torch.zeros(grid[0] * grid[1], pixels),
                                 ["pixels"], ["normalized"], out_dir, chip=chip, only_mlir=only_mlir)


# --- QSA group projection & top-k block selection ---

class ProjectGroup(nn.Module):
    def __init__(self, config, layer, loader):
        super().__init__()
        prefix = f"model.language_model.layers.{layer}.self_attn.indexer."
        self.heads, self.dim, self.group, self.eps = (
            config.indexer_n_heads, config.indexer_head_dim, config.indexer_compress_ratio, config.rms_norm_eps)
        fused = torch.from_numpy(loader.read(prefix + "index_qk_proj.weight"))
        if fused.shape != ((self.heads + 1) * self.dim, config.hidden_size):
            raise ValueError(f"Unexpected {prefix}index_qk_proj.weight shape {fused.shape}")
        q, k = fused.split([self.heads * self.dim, self.dim], dim=0)
        self.register_buffer("q_weight", q.clone())
        self.register_buffer("k_weight", k.clone())
        for side in ("q", "k"):
            norm = torch.from_numpy(loader.read(prefix + side + "_layernorm.weight"))
            if norm.shape != (self.dim,):
                raise ValueError(f"Unexpected {prefix}{side}_layernorm.weight shape {norm.shape}")
            self.register_buffer(side + "_scale", 1.0 + norm)

    def norm_rope(self, x, scale, cos, sin):
        x = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)) * scale
        width = cos.shape[-1]
        a, b = x[..., :width].chunk(2, dim=-1)
        rot = x[..., :width] * cos + torch.cat((-b, a), dim=-1) * sin
        return torch.cat((rot, x[..., width:]), dim=-1) if width < self.dim else rot

    def forward(self, hidden, cos, sin):
        proj = (hidden[:, None, :] * torch.cat((self.q_weight, self.k_weight))).sum(-1)
        q, k = proj.split((self.heads * self.dim, self.dim), dim=-1)
        q = self.norm_rope(q.reshape(self.group, self.heads, self.dim), self.q_scale, cos[:, None, :], sin[:, None, :])
        k = self.norm_rope(k.mean(0, keepdim=True), self.k_scale, cos[:1], sin[:1])
        return q, k


class SelectBlocks(nn.Module):
    def __init__(self, config, capacity, *, as_int=False):
        super().__init__()
        self.group, self.dim, self.as_int = config.indexer_compress_ratio, config.indexer_head_dim, as_int
        self.k = config.indexer_budget // self.group
        if self.k < 1 or capacity < config.indexer_budget or capacity > 2**24:
            raise ValueError("Capacity must fit the block budget and exact FP32 position arithmetic")
        groups = (capacity + self.group - 1) // self.group
        self.register_buffer("groups", torch.arange(groups, dtype=torch.float32))
        self.register_buffer("lanes", torch.arange(self.group, dtype=torch.float32))

    def forward(self, query, keys, count):
        scores = torch.matmul(query, keys.transpose(0, 1)).relu().sum(0) * (self.dim**-0.5)
        complete = torch.floor(count / self.group)
        masked = torch.where(self.groups < complete, scores, -1.0)
        best = masked.topk(self.k, sorted=True).indices if torch.onnx.is_in_onnx_export() else masked.argsort(descending=True, stable=True)[:self.k]
        pos = (best.float()[:, None] * self.group + self.lanes).flatten()
        valid = torch.where(pos < complete * self.group, pos, -1.0)
        tail = complete * self.group + self.lanes[:-1]
        out = torch.cat((valid, torch.where(tail < count, tail, -1.0)))
        return out.int() if self.as_int else out


def export_qsa_group(ckpt: Path, layer: int, out_dir: Path, chip="cv84x6", only_mlir=False):
    text, _, _ = _load_configs(ckpt)
    net = ProjectGroup(text, layer, SafetensorsReader(ckpt))
    rotary = int(text.head_dim * text.rope_parameters["partial_rotary_factor"])
    args = (torch.zeros(net.group, text.hidden_size), torch.zeros(net.group, rotary), torch.zeros(net.group, rotary))
    return compile_onnx_subgraph(f"qsa_group_{layer}", net, args, ["hidden", "cos", "sin"],
                                 ["queries", "compressed_key"], out_dir, chip=chip, only_mlir=only_mlir)


def export_qsa_select(ckpt: Path, out_dir: Path, capacity=2304, chip="cv84x6", only_mlir=False):
    text, _, _ = _load_configs(ckpt)
    net = SelectBlocks(text, capacity, as_int=True)
    args = (torch.zeros(text.indexer_n_heads, net.dim), torch.zeros(len(net.groups), net.dim), torch.ones(1))
    return compile_onnx_subgraph("qsa_select", net, args, ["query", "keys", "count"], ["indices"],
                                 out_dir, chip=chip, only_mlir=only_mlir, bf16_matmul=True)
