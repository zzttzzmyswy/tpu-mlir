"""Unit tests for the Qwen3.5 Dense (9B / 4B) 128K 4-core static fused compiler."""
from __future__ import annotations

import json
import math
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from safetensors.torch import save_file

_PY_ROOT = Path(__file__).resolve().parents[1]
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))
if "llm" not in sys.modules:
    try:
        import llm  # noqa: F401
    except ModuleNotFoundError:
        _pkg = types.ModuleType("llm")
        _pkg.__path__ = [str(_PY_ROOT / "llm")]
        sys.modules["llm"] = _pkg

from llm.Qwen3_5Fused4Core import (
    DEFAULT_FA_CAUSAL_CONFIGS,
    DEFAULT_GDN_CHUNK_SIZE,
    DEFAULT_GDN_LENS,
    DEFAULT_PREFILL_LENS,
    DEFAULT_WINDOWS,
    EMBED_BF16_HEADER_BYTES,
    EMBED_BF16_MAGIC,
    EMBED_W8_HEADER_BYTES,
    EMBED_W8_MAGIC,
    Qwen3_5Fused4CoreConverter,
    SafetensorsReader,
    add_attn_post_weights,
    add_attn_pre_weights,
    add_lin_layer_weights,
    bf16_qtable_lines,
    build_batch_stage,
    build_lm_head,
    build_manifest,
    build_pf_fa,
    build_pf_fa_causal,
    build_pf_gdn,
    build_shift_head,
    build_shift_stage,
    build_shift_tail,
    build_vit,
    combine_all,
    default_fa_mask_configs,
    expected_network_names,
    export_embed_bf16_bin,
    export_embed_w8_bin,
    fuse_linear_specs,
    load_linear_spec,
    pack_embed_w8_rows,
    parse_final_mlir_weights,
    remap_final_mlir_to_stage,
    stage_bmodel_names,
    stage_windows,
    unpack_compressed_tensors_int4,
    unpack_embed_w8_rows,
    unpack_gptq_int4,
)


def _pack_gptq_int4(codes_kn: torch.Tensor, zeros_gn: torch.Tensor, zero_offset: int = 1):
    """Helper: pack uint8 [K, N] nibbles & [K//G, N] zeros into AutoRound/GPTQ int32 tensors."""
    K, N = codes_kn.shape
    sh = torch.arange(0, 32, 4, dtype=torch.int32)
    qw = (codes_kn.to(torch.int32).reshape(K // 8, 8, N) << sh.view(1, 8, 1)).sum(dim=1).to(torch.int32)
    z_raw = (zeros_gn.to(torch.int32) - zero_offset).clamp(0, 15)
    qz = (z_raw.reshape(zeros_gn.shape[0], N // 8, 8) << sh.view(1, 1, 8)).sum(dim=2).to(torch.int32)
    return qw, qz


def _dequant_a16(qw: np.ndarray, sc: np.ndarray, qz: np.ndarray) -> np.ndarray:
    """Dequantize `top.A16MatMulOp` (qw [N, K/2], sc [N, K/G], qz [N, K/G]) to float32 [N, K]."""
    n, k_half = qw.shape
    k = k_half * 2
    g = k // sc.shape[1]
    u = np.empty((n, k), dtype=np.float32)
    u[:, 0::2] = (qw & 0x0F).astype(np.float32)
    u[:, 1::2] = ((qw >> 4) & 0x0F).astype(np.float32)
    return (u - np.repeat(qz.astype(np.float32), g, axis=1)) * np.repeat(sc.astype(np.float32), g, axis=1)


def _make_synthetic_ckpt(root: Path, *, hidden: int = 256, inter: int = 512, num_layers: int = 8,
                         vocab: int = 64, tied: bool = False, quantized: bool = True, with_vit: bool = True):
    kh, vh, hd, ck = 2, 4, 32, 4
    kdim, vdim = kh * hd, vh * hd
    cdim = 2 * kdim + vdim
    qh, kvh, ahd = 4, 2, 64
    qdim, kvdim = qh * ahd, kvh * ahd
    cfg = {
        "model_type": "qwen3_5",
        "tie_word_embeddings": tied,
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": hidden,
            "intermediate_size": inter,
            "num_hidden_layers": num_layers,
            "layer_types": ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(num_layers)],
            "num_attention_heads": qh,
            "num_key_value_heads": kvh,
            "head_dim": ahd,
            "linear_num_key_heads": kh,
            "linear_num_value_heads": vh,
            "linear_key_head_dim": hd,
            "linear_value_head_dim": hd,
            "linear_conv_kernel_dim": ck,
            "rms_norm_eps": 1e-6,
            "vocab_size": vocab,
            "eos_token_id": 1,
            "tie_word_embeddings": tied,
            "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000000.0, "mrope_section": [3, 3, 2]},
        },
    }
    if quantized:
        cfg["quantization_config"] = {
            "quant_method": "auto-round",
            "packing_format": "auto_round:auto_gptq",
            "bits": 4,
            "group_size": 128,
            "sym": True,
        }
    if with_vit:
        cfg["vision_config"] = {
            "depth": 2,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 4,
            "in_channels": 3,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "num_position_embeddings": 64,
            "out_hidden_size": hidden,
            "hidden_act": "gelu_pytorch_tanh",
        }
    (root / "config.json").write_text(json.dumps(cfg))
    (root / "tokenizer.json").write_text("{}")

    rng = torch.Generator().manual_seed(1234)
    sd = {
        "model.language_model.embed_tokens.weight": torch.randn(vocab, hidden, generator=rng).bfloat16(),
        "model.language_model.norm.weight": torch.randn(hidden, generator=rng).bfloat16(),
    }
    if not tied:
        sd["lm_head.weight"] = torch.randn(vocab, hidden, generator=rng).bfloat16()

    def add_lin(key, out_d, in_d):
        if quantized and in_d % 128 == 0 and out_d % 8 == 0:
            codes = torch.randint(0, 16, (in_d, out_d), generator=rng, dtype=torch.int32)
            zeros = torch.full((in_d // 128, out_d), 8, dtype=torch.int32)
            scales = torch.full((in_d // 128, out_d), 0.01, dtype=torch.float16)
            qw, qz = _pack_gptq_int4(codes, zeros, zero_offset=1)
            sd[key + ".qweight"] = qw
            sd[key + ".qzeros"] = qz
            sd[key + ".scales"] = scales
        else:
            sd[key + ".weight"] = torch.randn(out_d, in_d, generator=rng).bfloat16()

    for lid in range(num_layers):
        p = f"model.language_model.layers.{lid}."
        sd[p + "input_layernorm.weight"] = torch.randn(hidden, generator=rng).bfloat16()
        sd[p + "post_attention_layernorm.weight"] = torch.randn(hidden, generator=rng).bfloat16()
        add_lin(p + "mlp.gate_proj", inter, hidden)
        add_lin(p + "mlp.up_proj", inter, hidden)
        add_lin(p + "mlp.down_proj", hidden, inter)
        if lid % 4 != 3:
            add_lin(p + "linear_attn.in_proj_qkv", cdim, hidden)
            add_lin(p + "linear_attn.in_proj_z", vdim, hidden)
            add_lin(p + "linear_attn.in_proj_a", vh, hidden)
            add_lin(p + "linear_attn.in_proj_b", vh, hidden)
            add_lin(p + "linear_attn.out_proj", hidden, vdim)
            sd[p + "linear_attn.dt_bias"] = torch.randn(vh, generator=rng).bfloat16()
            sd[p + "linear_attn.A_log"] = torch.zeros(vh, dtype=torch.float32)
            sd[p + "linear_attn.conv1d.weight"] = torch.randn(cdim, 1, ck, generator=rng).bfloat16()
            sd[p + "linear_attn.norm.weight"] = torch.ones(hd, dtype=torch.bfloat16) * 1.5
        else:
            add_lin(p + "self_attn.q_proj", 2 * qdim, hidden)
            add_lin(p + "self_attn.k_proj", kvdim, hidden)
            add_lin(p + "self_attn.v_proj", kvdim, hidden)
            add_lin(p + "self_attn.o_proj", hidden, qdim)
            sd[p + "self_attn.q_norm.weight"] = torch.randn(ahd, generator=rng).bfloat16()
            sd[p + "self_attn.k_norm.weight"] = torch.randn(ahd, generator=rng).bfloat16()

    if with_vit:
        vp = "model.visual."
        pdim = 3 * 16 * 16 * 2
        ed = 64
        sd[vp + "patch_embed.proj.weight"] = torch.randn(ed, 3, 2, 16, 16, generator=rng).bfloat16()
        sd[vp + "patch_embed.proj.bias"] = torch.zeros(ed, dtype=torch.bfloat16)
        sd[vp + "pos_embed.weight"] = torch.randn(64, ed, generator=rng).bfloat16()
        sd[vp + "merger.norm.weight"] = torch.ones(ed, dtype=torch.bfloat16)
        sd[vp + "merger.norm.bias"] = torch.zeros(ed, dtype=torch.bfloat16)
        sd[vp + "merger.linear_fc1.weight"] = torch.randn(ed * 4, ed * 4, generator=rng).bfloat16()
        sd[vp + "merger.linear_fc1.bias"] = torch.zeros(ed * 4, dtype=torch.bfloat16)
        sd[vp + "merger.linear_fc2.weight"] = torch.randn(hidden, ed * 4, generator=rng).bfloat16()
        sd[vp + "merger.linear_fc2.bias"] = torch.zeros(hidden, dtype=torch.bfloat16)
        for i in range(2):
            bp = f"{vp}blocks.{i}."
            for ln in ("norm1", "norm2"):
                sd[bp + ln + ".weight"] = torch.ones(ed, dtype=torch.bfloat16)
                sd[bp + ln + ".bias"] = torch.zeros(ed, dtype=torch.bfloat16)
            sd[bp + "attn.qkv.weight"] = torch.randn(3 * ed, ed, generator=rng).bfloat16()
            sd[bp + "attn.qkv.bias"] = torch.zeros(3 * ed, dtype=torch.bfloat16)
            sd[bp + "attn.proj.weight"] = torch.randn(ed, ed, generator=rng).bfloat16()
            sd[bp + "attn.proj.bias"] = torch.zeros(ed, dtype=torch.bfloat16)
            sd[bp + "mlp.linear_fc1.weight"] = torch.randn(128, ed, generator=rng).bfloat16()
            sd[bp + "mlp.linear_fc1.bias"] = torch.zeros(128, dtype=torch.bfloat16)
            sd[bp + "mlp.linear_fc2.weight"] = torch.randn(ed, 128, generator=rng).bfloat16()
            sd[bp + "mlp.linear_fc2.bias"] = torch.zeros(ed, dtype=torch.bfloat16)

    save_file(sd, str(root / "model.safetensors"))
    return cfg


class Qwen35Fused4CoreTest(unittest.TestCase):

    def test_unpack_gptq_int4_bit_exact_and_fusion(self):
        rng = torch.Generator().manual_seed(7)
        K, N1, N2 = 256, 32, 64
        c1 = torch.randint(0, 16, (K, N1), generator=rng, dtype=torch.int32)
        c2 = torch.randint(0, 16, (K, N2), generator=rng, dtype=torch.int32)
        z1 = torch.full((K // 128, N1), 8, dtype=torch.int32)
        z2 = torch.full((K // 128, N2), 8, dtype=torch.int32)
        s1 = (torch.rand(K // 128, N1, generator=rng) * 0.05 + 0.005).half()
        s2 = (torch.rand(K // 128, N2, generator=rng) * 0.05 + 0.005).half()

        qw1, qz1 = _pack_gptq_int4(c1, z1, zero_offset=1)
        qw2, qz2 = _pack_gptq_int4(c2, z2, zero_offset=1)
        w1_a16 = unpack_gptq_int4(qw1, qz1, s1, zero_offset=1)
        w2_a16 = unpack_gptq_int4(qw2, qz2, s2, zero_offset=1)

        # Reference dequant matching qwen35_hf_ref.py
        ref1 = ((c1.float() - z1.repeat_interleave(128, 0).float()) * s1.float().repeat_interleave(128, 0)).t().numpy()
        ref2 = ((c2.float() - z2.repeat_interleave(128, 0).float()) * s2.float().repeat_interleave(128, 0)).t().numpy()
        np.testing.assert_allclose(_dequant_a16(*w1_a16), ref1, rtol=0, atol=1e-6)
        np.testing.assert_allclose(_dequant_a16(*w2_a16), ref2, rtol=0, atol=1e-6)

        fused = fuse_linear_specs([("w4", *w1_a16), ("w4", *w2_a16)])
        self.assertEqual(fused[0], "w4")
        np.testing.assert_allclose(_dequant_a16(*fused[1:]), np.concatenate([ref1, ref2], axis=0), rtol=0, atol=1e-6)

    def test_unpack_compressed_tensors_int4_bit_exact_and_load_linear_spec(self):
        rng = np.random.default_rng(2026)
        K, N1, N2 = 256, 32, 64
        c1 = rng.integers(0, 16, size=(N1, K), dtype=np.int32)
        c2 = rng.integers(0, 16, size=(N2, K), dtype=np.int32)
        s1 = (rng.uniform(0.005, 0.05, size=(N1, K // 128))).astype(np.float32)
        s2 = (rng.uniform(0.005, 0.05, size=(N2, K // 128))).astype(np.float32)

        def pack_ct(codes):
            n, k = codes.shape
            c8 = codes.reshape(n, k // 8, 8)
            packed = np.zeros((n, k // 8), dtype=np.int32)
            for i in range(8):
                packed |= (c8[:, :, i] & 0xF) << (4 * i)
            return torch.from_numpy(packed)

        wp1, ws1 = pack_ct(c1), torch.from_numpy(s1).bfloat16()
        wp2, ws2 = pack_ct(c2), torch.from_numpy(s2).bfloat16()
        w1 = unpack_compressed_tensors_int4(wp1, ws1, torch.tensor([N1, K], dtype=torch.int64))
        w2 = unpack_compressed_tensors_int4(wp2, ws2, torch.tensor([N2, K], dtype=torch.int64))
        ref1 = (c1.astype(np.float32) - 8.0) * np.repeat(ws1.float().numpy(), 128, axis=1)
        ref2 = (c2.astype(np.float32) - 8.0) * np.repeat(ws2.float().numpy(), 128, axis=1)
        np.testing.assert_allclose(_dequant_a16(*w1), ref1, rtol=0, atol=1e-6)
        np.testing.assert_allclose(_dequant_a16(*w2), ref2, rtol=0, atol=1e-6)
        self.assertTrue(np.all(w1[2] == 8))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_file({
                "a.weight_packed": wp1,
                "a.weight_scale": ws1,
                "a.weight_shape": torch.tensor([N1, K], dtype=torch.int64),
                "b.weight_packed": wp2,
                "b.weight_scale": ws2,
                "b.weight_shape": torch.tensor([N2, K], dtype=torch.int64),
                "bad_gidx.weight_packed": wp1.clone(),
                "bad_gidx.weight_scale": ws1.clone(),
                "bad_gidx.weight_g_idx": torch.zeros(K, dtype=torch.int32),
                "bad_zp.weight_packed": wp1.clone(),
                "bad_zp.weight_scale": ws1.clone(),
                "bad_zp.weight_zero_point": torch.zeros((N1, K // 128), dtype=torch.int32),
            }, str(root / "model.safetensors"))
            reader = SafetensorsReader(root)
            sa = load_linear_spec(reader, "a")
            sb = load_linear_spec(reader, "b")
            self.assertEqual(sa[0], "w4")
            fused = fuse_linear_specs([sa, sb])
            np.testing.assert_allclose(_dequant_a16(*fused[1:]), np.concatenate([ref1, ref2], axis=0), rtol=0, atol=1e-6)
            with self.assertRaisesRegex(ValueError, "g_idx"):
                load_linear_spec(reader, "bad_gidx")
            with self.assertRaisesRegex(ValueError, "zero_point"):
                load_linear_spec(reader, "bad_zp")

    def test_bf16_qtable_for_float_projections_and_zero_regression_for_all_int4(self):
        """Mixed INT4+BF16 checkpoints (Qwen3.8 in_proj_ab) emit BF16 qtable; all-INT4 Qwen3.5 emits none."""
        try:
            import tpu_mlir  # noqa: F401
        except ImportError:
            self.skipTest("tpu_mlir not installed")

        # 1. All-INT4 checkpoint (Qwen3.5-9B/4B style: vh=8 divisible by 8 -> in_proj_a/b quantized)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt, out = root / "ckpt_int4", root / "out_int4"
            ckpt.mkdir()
            out.mkdir()
            cfg = _make_synthetic_ckpt(ckpt, num_layers=8, quantized=True, with_vit=False)
            # Upgrade vh=4 in_proj_a/b to quantized INT4 so every linear projection is w4 (like Qwen3.5-9B/4B)
            r = SafetensorsReader(ckpt)
            sd = {k: r.pt(k) for k in r.weight_map}
            rng = torch.Generator().manual_seed(99)
            for lid in (0, 1, 2, 4, 5, 6):
                for ab in ("in_proj_a", "in_proj_b"):
                    key = f"model.language_model.layers.{lid}.linear_attn.{ab}"
                    sd.pop(key + ".weight")
                    codes = torch.randint(0, 16, (256, 8), generator=rng, dtype=torch.int32)
                    zeros = torch.full((2, 8), 8, dtype=torch.int32)
                    scales = torch.full((2, 8), 0.01, dtype=torch.float16)
                    qw, qz = _pack_gptq_int4(codes, zeros, zero_offset=1)
                    sd[key + ".qweight"] = qw[:, :4]
                    sd[key + ".qzeros"] = qz[:, :1]
                    sd[key + ".scales"] = scales[:, :4]
            # Wait: check pure helper contract directly with all-w4 meta + synthetic mixed checkpoint
            self.assertEqual(bf16_qtable_lines({"L00.in_proj_qkvz": ("w4", 256, 256, 128), "L00.in_proj_ab": ("w4", 256, 8, 128)}, prequantized=True), [])
            self.assertEqual(bf16_qtable_lines({"L00.in_proj_ab": ("f32", 256, 8, 128)}, prequantized=False), [])
            self.assertEqual(
                bf16_qtable_lines({"L00.in_proj_qkvz": ("w4", 256, 256, 128), "L00.in_proj_ab": ("f32", 256, 8, 128)}, prequantized=True),
                ["L00.in_proj_ab BF16\n"],
            )

            # In default _make_synthetic_ckpt (vh=4 not divisible by 8), in_proj_a/b are BF16 while all other linear ops are w4 (exact Qwen3.8 layout!)
            build_shift_head(ckpt, out, prefill_lens=(4,), only_mlir=True)
            build_shift_stage(0, ckpt, out, windows=(64,), prefill_lens=(4,), only_mlir=True)
            build_shift_tail(ckpt, out, windows=(64,), prefill_lens=(4,), only_mlir=True)
            build_batch_stage(ckpt, out, 0, 2, only_mlir=True)
            build_batch_stage(ckpt, out, 1, 2, only_mlir=True)
            build_batch_stage(ckpt, out, 2, 2, only_mlir=True)

            self.assertEqual((out / "shift_head" / "q.txt").read_text().splitlines(),
                             ["L00.in_proj_ab BF16", "L01.in_proj_ab BF16", "L02.in_proj_ab BF16"])
            self.assertEqual((out / "shift_stage_0" / "q.txt").read_text().splitlines(),
                             ["L04.in_proj_ab BF16", "L05.in_proj_ab BF16", "L06.in_proj_ab BF16"])
            self.assertFalse((out / "shift_tail" / "q.txt").exists())
            self.assertEqual((out / "qwen35_cb_0_b2" / "q.txt").read_text().splitlines(),
                             ["L00.in_proj_ab BF16", "L01.in_proj_ab BF16", "L02.in_proj_ab BF16"])
            self.assertEqual((out / "qwen35_cb_1_b2" / "q.txt").read_text().splitlines(),
                             ["L04.in_proj_ab BF16", "L05.in_proj_ab BF16", "L06.in_proj_ab BF16"])
            self.assertFalse((out / "qwen35_cb_2_b2" / "q.txt").exists())

    def test_embed_bf16_binary_export_embf_v1_bit_exact(self):
        """Verify EMBF v1 64B header protocol and bit-exact BF16 rows across vocab/hidden sizes."""
        for vocab, hidden in ((16, 2560), (19, 4096), (24, 2048)):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                cfg = {"model_type": "qwen3_5", "text_config": {"vocab_size": vocab, "hidden_size": hidden}}
                (root / "config.json").write_text(json.dumps(cfg))
                rng = torch.Generator().manual_seed(vocab * 10000 + hidden)
                emb = torch.randn(vocab, hidden, generator=rng).bfloat16()
                emb[0] = 0.0
                emb[-1] = -3.25
                save_file({"model.language_model.embed_tokens.weight": emb}, str(root / "model.safetensors"))

                out = export_embed_bf16_bin(root, root / "embed_bf16.bin", chunk_rows=7)
                blob = out.read_bytes()
                stride = hidden * 2
                self.assertEqual(len(blob), EMBED_BF16_HEADER_BYTES + vocab * stride)
                hdr = struct.unpack("<7I36x", blob[:EMBED_BF16_HEADER_BYTES])
                self.assertEqual(hdr, (EMBED_BF16_MAGIC, 1, vocab, hidden, 0, stride, EMBED_BF16_HEADER_BYTES))
                self.assertEqual(blob[:4], b"EMBF")
                self.assertEqual(blob[28:64], bytes(36))
                got_u16 = np.frombuffer(blob[EMBED_BF16_HEADER_BYTES:], dtype=np.uint16).reshape(vocab, hidden)
                ref_u16 = emb.contiguous().view(torch.uint16).numpy()
                np.testing.assert_array_equal(got_u16, ref_u16)
                # Idempotent re-export returns existing verified file cleanly.
                self.assertEqual(export_embed_bf16_bin(root, root / "embed_bf16.bin", chunk_rows=7), out)

    def test_embed_w8_binary_export_both_hidden_sizes(self):
        for hidden in (2560, 4096):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                vocab = 16
                cfg = {"model_type": "qwen3_5", "text_config": {"vocab_size": vocab, "hidden_size": hidden}}
                (root / "config.json").write_text(json.dumps(cfg))
                rng = torch.Generator().manual_seed(hidden)
                emb = torch.randn(vocab, hidden, generator=rng).bfloat16()
                emb[0] = 0.0
                save_file({"model.language_model.embed_tokens.weight": emb}, str(root / "model.safetensors"))

                out = export_embed_w8_bin(root, root / "embed_w8.bin", chunk_rows=5)
                blob = out.read_bytes()
                stride = hidden + (hidden // 128) * 2
                self.assertEqual(len(blob), EMBED_W8_HEADER_BYTES + vocab * stride)
                hdr = struct.unpack("<7I9I", blob[:EMBED_W8_HEADER_BYTES])
                self.assertEqual(hdr[:7], (EMBED_W8_MAGIC, 1, vocab, hidden, 128, stride, EMBED_W8_HEADER_BYTES))
                raw = np.frombuffer(blob[EMBED_W8_HEADER_BYTES:], dtype=np.uint8).reshape(vocab, stride)
                got = unpack_embed_w8_rows(raw, hidden_size=hidden)
                ref = emb.float().numpy()
                np.testing.assert_array_equal(got[0], ref[0])
                cos = float(np.dot(got.ravel(), ref.ravel()) / (np.linalg.norm(got) * np.linalg.norm(ref)))
                self.assertGreater(cos, 0.9999)

    def test_rmsnorm_zero_centered_vs_standard_linear_norm(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_synthetic_ckpt(root, num_layers=4, quantized=True, with_vit=False)
            r = SafetensorsReader(root)
            wd, meta = {}, {}
            add_lin_layer_weights(wd, meta, r, 0, cfg)
            add_attn_pre_weights(wd, meta, r, 3, cfg)
            add_attn_post_weights(wd, meta, r, 3, cfg)

            # input_layernorm, post_attention_layernorm, q_norm, k_norm are ZERO-CENTERED (1 + w)
            np.testing.assert_allclose(
                wd["L00.input_ln.weight"], 1.0 + r.f32("model.language_model.layers.0.input_layernorm.weight"), atol=1e-6
            )
            np.testing.assert_allclose(
                wd["L00.post_ln.weight"], 1.0 + r.f32("model.language_model.layers.0.post_attention_layernorm.weight"), atol=1e-6
            )
            np.testing.assert_allclose(
                wd["L03.q_norm.weight"], 1.0 + r.f32("model.language_model.layers.3.self_attn.q_norm.weight"), atol=1e-6
            )
            # linear_attn.norm is STANDARD RMSNorm (NOT 1 + w!)
            np.testing.assert_allclose(
                wd["L00.linear_norm.weight"], r.f32("model.language_model.layers.0.linear_attn.norm.weight"), atol=1e-6
            )
            # in_proj_ab bias = [dt_bias, zeros(vh)]
            vh = cfg["text_config"]["linear_num_value_heads"]
            dt = r.f32("model.language_model.layers.0.linear_attn.dt_bias")
            np.testing.assert_allclose(wd["L00.in_proj_ab.bias"][0, 0, :vh], dt, atol=1e-6)
            np.testing.assert_array_equal(wd["L00.in_proj_ab.bias"][0, 0, vh:], np.zeros(vh, dtype=np.float32))

    def test_inventory_windows_manifest_and_converter_validation(self):
        layer_types = ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(32)]
        cfg = {
            "model_type": "qwen3_5",
            "text_config": {
                "layer_types": layer_types,
                "hidden_size": 4096,
                "intermediate_size": 12288,
                "vocab_size": 248320,
            },
            "vision_config": {"depth": 27, "patch_size": 16, "spatial_merge_size": 2},
        }
        names = expected_network_names(cfg, include_vit=True)
        self.assertEqual((len(names), len(set(names))), (78, 78))
        self.assertEqual(names[:13], [
            "qwen35_shift_head",
            *(f"qwen35_shift_stage_{s}" for s in range(7)),
            "qwen35_shift_tail",
            "qwen35_lm_head",
            "qwen35_pf_gdn",
            "qwen35_pf_fa_causal",
            "qwen35_pf_fa",
        ])
        self.assertIn("qwen35_pf_L0_pre", names)
        self.assertIn("qwen35_pf_L31_post", names)
        self.assertEqual(names[-1], "vit")
        self.assertEqual(len(expected_network_names(cfg, include_vit=False)), 77)

        self.assertEqual(stage_windows(131072), DEFAULT_WINDOWS)
        self.assertEqual(stage_windows(4096), (256, 512, 1024, 2304, 4096))
        fa_cfgs = default_fa_mask_configs(DEFAULT_WINDOWS)
        # Ensure max explicit mask BF16 size stays <= 17 MiB across all buckets up to 128K
        for mq, mk in fa_cfgs:
            self.assertLessEqual(mq * mk * 2, 17 * 1024 * 1024)

        # Converter validation
        cfg_ns = SimpleNamespace(
            text_config=SimpleNamespace(layer_types=layer_types),
            vision_config=SimpleNamespace(patch_size=16, spatial_merge_size=2),
        )
        ok = SimpleNamespace(
            model_path="/unused", out_dir="/unused", chip="cv84x6", num_device=1,
            batch=1, dynamic=False, seq_length=131072, max_shape=[768, 768], llm_only=False, only_mlir=True,
        )
        Qwen3_5Fused4CoreConverter(ok, cfg_ns).validate()
        for bad_kw in (
            {"chip": "bm1684x"}, {"dynamic": True}, {"batch": 2},
            {"num_device": 2}, {"seq_length": 64}, {"max_shape": [750, 768]},
        ):
            with self.assertRaises(ValueError):
                Qwen3_5Fused4CoreConverter(SimpleNamespace(**{**ok.__dict__, **bad_kw}), cfg_ns).validate()

    def test_combine_all_and_manifest_contract(self):
        layer_types = ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(32)]
        cfg = {
            "model_type": "qwen3_5",
            "tie_word_embeddings": True,
            "text_config": {
                "layer_types": layer_types,
                "hidden_size": 2560,
                "intermediate_size": 9216,
                "vocab_size": 248320,
                "tie_word_embeddings": True,
            },
            "vision_config": {"depth": 24},
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt, out_dir = root / "ckpt", root / "out"
            ckpt.mkdir()
            out_dir.mkdir()
            (ckpt / "config.json").write_text(json.dumps(cfg))
            (ckpt / "tokenizer.json").write_text("{}")
            for stem in stage_bmodel_names(cfg, include_vit=True):
                (out_dir / f"{stem}.bmodel").write_bytes(b"stub")
            with mock.patch("llm.Qwen3_5Fused4Core.subprocess.run") as run_mock, \
                 mock.patch("llm.Qwen3_5Fused4Core.subprocess.check_output", return_value="host mem size: 0"):
                final = combine_all(out_dir, ckpt, capacity=131072, model_name="qwen35-4b.bmodel")
                self.assertEqual(final, out_dir / "qwen35-4b.bmodel")
                cmd = run_mock.call_args.args[0]
                self.assertEqual(cmd[:2], ["model_tool", "--combine"])
                self.assertEqual(len(cmd), 2 + 14 + 2)  # 14 part bmodels
            manifest = json.loads((out_dir / "model-manifest.json").read_text())
            self.assertEqual(manifest["indexer"], "qwen35-dense-fused4")
            self.assertEqual(manifest["network_count"], 78)
            self.assertTrue(manifest["tie_word_embeddings"])
            self.assertEqual(manifest["hidden_size"], 2560)
            self.assertEqual(manifest["gdn_chunk_size"], 32)
            self.assertEqual(manifest["embed_layout"], "cpu_bf16")
            self.assertEqual(manifest["embed_file"], "embed_bf16.bin")
            self.assertEqual(manifest["lm_head_quantize"], "bf16")
            self.assertTrue((out_dir / "config/config.json").is_file())
            self.assertTrue((out_dir / "config/tokenizer.json").is_file())

    def test_batch_remap_preserves_core_split_offsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, cb, out = (Path(tmp) / name for name in ("base.mlir", "qwen35_cb_1.mlir", "out.mlir"))
            shared = ('module.coeff_addr = 1000 : i64, module.coeff_size = 100000 : i64, '
                      'module.weight_file = "ref.npz"\nfunc.func @subfunc_0() {\n'
                      '  %1 = "top.Weight"() : () -> tensor<1x1x8192xbf16, 1000 : i64> loc(#loc1)\n'
                      '#loc1 = loc("L00.conv1d_k1.weight_bf16")\n')
            base.write_text(shared)
            cb.write_text(shared + (
                '  %2 = "top.Weight"() : () -> tensor<1x1x8192xbf16, 21000 : i64> loc(#loc2)\n'
                '#loc2 = loc("L00.row1.cm1L00.conv1d_k1.weight_bf16")\n'
                '  %3 = "tpu.CoreSplit"(%2) : () -> tensor<1x1x2048xbf16, 25096 : i64> loc(#loc3)\n'))
            remap_final_mlir_to_stage(cb, base, "ref.npz", out)
            self.assertIn('CoreSplit"(%1)', out.read_text())
            self.assertIn('2048xbf16, 5096 : i64>', out.read_text())

    def test_remap_final_mlir_to_stage_preserves_coeff_layout(self):
        stage_mlir = (
            'module @"stage" attributes {module.coeff_addr = 4294967296 : i64, '
            'module.coeff_size = 4096 : i64, module.weight_file = "stage_w.npz"} {\n'
            '  func.func @subfunc_0() {\n'
            '      %0 = "top.Weight"() : () -> tensor<16x64xbf16, 4294967296 : i64> loc(#loc1)\n'
            '      %1 = "top.Weight"() : () -> tensor<32x64xui8, 4294969344 : i64> loc(#loc2)\n'
            '      return\n'
            '  }\n'
            '}\n'
            '#loc1 = loc("L00.w_used")\n'
            '#loc2 = loc("L00.w_unused")\n'
        )
        pf_mlir = (
            'module @"pf" attributes {module.coeff_addr = 4294967296 : i64, '
            'module.coeff_size = 2048 : i64, module.weight_file = "pf_w.npz"} {\n'
            '  func.func @subfunc_0() {\n'
            '      %0 = "top.Weight"() : () -> tensor<16x64xbf16, 4294967296 : i64> loc(#loc1)\n'
            '      return\n'
            '  }\n'
            '}\n'
            '#loc1 = loc("L00.w_used")\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            st_p, pf_p, out_p = p / "st.mlir", p / "pf.mlir", p / "out.mlir"
            st_p.write_text(stage_mlir)
            pf_p.write_text(pf_mlir)
            n_used, n_extra, cs = remap_final_mlir_to_stage(pf_p, st_p, "/abs/stage_w.npz", out_p)
            self.assertEqual((n_used, n_extra, cs), (1, 1, 4096))
            out_txt = out_p.read_text()
            self.assertIn('module.coeff_size = 4096 : i64', out_txt)
            self.assertIn('module.weight_file = "/abs/stage_w.npz"', out_txt)
            _, cs2, _, _, by_name, _ = parse_final_mlir_weights(out_txt)
            self.assertEqual(cs2, 4096)
            self.assertEqual(set(by_name.keys()), {"L00.w_used", "L00.w_unused"})
            self.assertEqual(by_name["L00.w_unused"][1], 4294969344)

    def test_mlir_generation_untied_and_tied_checkpoints(self):
        try:
            import tpu_mlir  # noqa: F401
        except ImportError:
            self.skipTest("tpu_mlir not installed")

        for tied in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                ckpt, out = root / "ckpt", root / "out"
                ckpt.mkdir()
                out.mkdir()
                _make_synthetic_ckpt(root / "ckpt", num_layers=8, tied=tied, quantized=True, with_vit=True)

                from llm.Qwen3_5Fused4Core import build_batch_stage
                for batch in (2, 4):
                    for stage in range(3):
                        graph = build_batch_stage(ckpt, out, stage, batch, only_mlir=True).read_text()
                        self.assertEqual(graph.count("top.RecurrentGatedDeltaRule"),
                                         3 * batch if stage < 2 else 0)
                        self.assertEqual(graph.count("L00.in_proj_qkvz\""), int(stage == 0))
                        for row in range(batch):
                            if stage < 2:
                                self.assertIn(f"conv_{row}", graph)
                                self.assertIn(f"rec_{row}_2", graph)
                    lm = build_lm_head(ckpt, out, only_mlir=True, batch=batch).read_text()
                    self.assertIn(f"tensor<1x{batch}x256xf32>", lm)
                    self.assertIn(f"tensor<{batch}x4xf32>", lm)
                    self.assertIn("right_transpose = true", lm)

                head_mlirs = build_shift_head(ckpt, out, prefill_lens=(4,), only_mlir=True)
                self.assertEqual(len(head_mlirs), 8)  # 1 dec + 7 prefill
                # Verify SiLU is used for Qwen3.5 GDN gate (NOT Sigmoid)
                head_txt = head_mlirs[0].read_text()
                self.assertIn("top.A16MatMul", head_txt)
                self.assertIn("L00.zsilu", head_txt)
                self.assertIn("top.SiLU", head_txt)

                st_mlirs = build_shift_stage(0, ckpt, out, windows=(64,), prefill_lens=(4,), only_mlir=True)
                self.assertEqual(len(st_mlirs), 9)  # 1 dec + 8 prefill
                tail_mlirs = build_shift_tail(ckpt, out, windows=(64,), prefill_lens=(4,), only_mlir=True)
                self.assertEqual(len(tail_mlirs), 2)

                lm_mlir = build_lm_head(ckpt, out, only_mlir=True)
                lm_txt = lm_mlir.read_text()
                self.assertIn("final_norm", lm_txt)
                self.assertIn("top.Arg", lm_txt)
                self.assertIn("right_transpose = true", lm_txt)
                self.assertIn("tensor<16x256xf32>", lm_txt)
                # Explicit legacy W8BF16 still uses right_transpose = false ([hidden, chunk]).
                lm_w8 = build_lm_head(ckpt, out / "w8_legacy", quantize="W8BF16", only_mlir=True).read_text()
                self.assertNotIn("right_transpose = true", lm_w8)
                self.assertIn("tensor<256x16xf32>", lm_w8)

                gdn_mlirs = build_pf_gdn(ckpt, out, lens=(4, 16, 64), chunk_size=32, only_mlir=True)
                self.assertEqual(len(gdn_mlirs), 3)
                self.assertIn("gdn.Y1", gdn_mlirs[2].read_text())  # Schur-apply active for C=32

                fac_mlirs = build_pf_fa_causal(ckpt, out, configs=((4, 4),), only_mlir=True)
                self.assertEqual(len(fac_mlirs), 1)
                fam_mlirs = build_pf_fa(ckpt, out, configs=((4, 64),), only_mlir=True)
                self.assertEqual(len(fam_mlirs), 1)

                vit_mlirs = build_vit(ckpt, out, max_pixels=(256, 256), only_mlir=True)
                self.assertIsInstance(vit_mlirs, list)
                self.assertGreaterEqual(len(vit_mlirs), 1)
                for vm in vit_mlirs:
                    vtxt = vm.read_text()
                    self.assertIn("model.visual.merger.linear_fc2", vtxt)
                    self.assertIn("attention_mask.tile", vtxt)

    def test_gdn_c32_schur_apply_bf16_numerical_accuracy(self):
        try:
            import subprocess
            import tpu_mlir  # noqa: F401
            from tools.model_runner import mlir_inference
        except ImportError:
            self.skipTest("tpu_mlir not installed")

        L, C, kh, vh, d = 64, 32, 4, 8, 32
        rng = np.random.default_rng(2026)
        q = rng.normal(0, 0.5, (1, L, kh, d)).astype(np.float32)
        k = rng.normal(0, 0.5, (1, L, kh, d)).astype(np.float32)
        v = rng.normal(0, 0.5, (1, L, vh, d)).astype(np.float32)
        g = (-rng.uniform(0.01, 0.2, (1, L, vh))).astype(np.float32)
        beta = rng.uniform(0.05, 0.4, (1, L, vh)).astype(np.float32)
        rec0 = rng.normal(0, 0.2, (1, vh, d, d)).astype(np.float32)

        # Build GDN constants for C=32, stop_step=4 (Schur-apply on H=16)
        tril_inc = np.tril(np.ones((C, C), dtype=np.float32))
        tril_t = tril_inc.T.copy()
        eye = np.eye(C, dtype=np.float32)
        n_steps = int(math.log2(C))
        stop_step = n_steps - 1
        bms = np.zeros((stop_step, 1, C, C), dtype=np.float32)
        for s in range(stop_step):
            blk = 1 << s
            for r in range(C):
                for c in range(r):
                    if ((r // blk) % 2 == 1) and ((c // blk) == (r // blk) - 1):
                        bms[s, 0, r, c] = 1.0

        # PyTorch FP32 exact sequential Gated Delta Rule reference
        qt = torch.from_numpy(q)
        kt = torch.from_numpy(k)
        vt = torch.from_numpy(v)
        qn = (qt * torch.rsqrt((qt * qt).sum(-1, keepdim=True) + 1e-6)) * (d ** -0.5)
        kn = kt * torch.rsqrt((kt * kt).sum(-1, keepdim=True) + 1e-6)
        qn = qn.repeat_interleave(vh // kh, dim=2)
        kn = kn.repeat_interleave(vh // kh, dim=2)
        S = torch.from_numpy(rec0[0].copy())
        outs = []
        for t in range(L):
            gt = torch.exp(torch.from_numpy(g[0, t])).view(vh, 1, 1)
            bt = torch.from_numpy(beta[0, t]).view(vh, 1)
            S = S * gt
            kv_mem = (S * kn[0, t].unsqueeze(-1)).sum(dim=1)  # [vh, d]
            delta = (vt[0, t] - kv_mem) * bt
            S = S + kn[0, t].unsqueeze(-1) * delta.unsqueeze(1)
            ot = (S * qn[0, t].unsqueeze(-1)).sum(dim=1)
            outs.append(ot)
        ref_out = torch.stack(outs, dim=0).unsqueeze(0).numpy()
        ref_S = S.unsqueeze(0).numpy()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt, out_dir = root / "ckpt", root / "out"
            ckpt.mkdir()
            out_dir.mkdir()
            cfg = {"model_type": "qwen3_5", "text_config": {
                "linear_num_key_heads": kh, "linear_num_value_heads": vh, "linear_key_head_dim": d,
            }}
            (ckpt / "config.json").write_text(json.dumps(cfg))
            mlirs = build_pf_gdn(ckpt, out_dir, lens=(L,), chunk_size=C, only_mlir=True)
            sub = mlirs[0].parent
            subprocess.run([
                "model_deploy.py", "--mlir", "qwen35_pf_gdn.mlir", "--chip", "bm1684x2", "--num_core", "4",
                "--quantize", "BF16", "--quant_input", "--quant_output", "--debug", "--model", "qwen35_pf_gdn.bmodel",
            ], cwd=sub, check=True, stdout=subprocess.DEVNULL)
            inputs = {
                "q": q, "k": k, "v": v, "g": g, "beta": beta, "r0": rec0,
                "tril_t": tril_t, "tril_inc": tril_inc[None, None], "block_masks": bms, "eye": eye[None, None],
            }
            res = mlir_inference(inputs, str(sub / "qwen35_pf_gdn_bm1684x2_bf16_tpu.mlir"))
            out_tpu = res["gdn.or_out"]
            s_tpu = res["gdn.Sout"]
            cos_o = float(np.dot(out_tpu.ravel(), ref_out.ravel()) / (np.linalg.norm(out_tpu) * np.linalg.norm(ref_out)))
            cos_s = float(np.dot(s_tpu.ravel(), ref_S.ravel()) / (np.linalg.norm(s_tpu) * np.linalg.norm(ref_S)))
            self.assertGreater(cos_o, 0.999)
            self.assertGreater(cos_s, 0.999)


if __name__ == "__main__":
    unittest.main()
