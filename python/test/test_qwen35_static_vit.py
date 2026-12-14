#!/usr/bin/env python3
"""Unit tests for the shared static multi-bucket Qwen3.5/3.6/3.8 ViT framework."""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm import Qwen3_5Fused4Core as q35
from llm import Qwen3_5StaticVit as svit
from llm import Qwen3_6MoeFused4Core as q36
from llm import Qwen3_8Fused4Core as q38


def _synthetic_qwen35_vit_cfg(depth=2, embed_dim=64, num_heads=4, inter=128,
                              hidden_size=96, patch_size=16, merge=2, num_pos_emb=256):
    return {
        "model_type": "qwen3_5_moe",
        "text_config": {
            "hidden_size": hidden_size,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        },
        "vision_config": {
            "depth": depth,
            "hidden_size": embed_dim,
            "num_heads": num_heads,
            "intermediate_size": inter,
            "patch_size": patch_size,
            "temporal_patch_size": 2,
            "spatial_merge_size": merge,
            "in_channels": 3,
            "num_position_embeddings": num_pos_emb,
            "hidden_act": "gelu_pytorch_tanh",
            "out_hidden_size": hidden_size,
        },
    }


def _write_synthetic_vit_ckpt(root: Path, cfg: dict):
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(cfg))
    vc, tc = cfg["vision_config"], cfg["text_config"]
    d = vc["hidden_size"]
    inter = vc["intermediate_size"]
    ps = vc["patch_size"]
    pdim = vc["in_channels"] * ps * ps * vc["temporal_patch_size"]
    merge = vc["spatial_merge_size"]
    out_d = d * (merge ** 2)
    h = tc["hidden_size"]
    vp = "model.visual"
    rng = np.random.default_rng(42)
    tensors = {
        f"{vp}.patch_embed.proj.weight": rng.standard_normal((d, vc["in_channels"], vc["temporal_patch_size"], ps, ps)).astype(np.float32),
        f"{vp}.patch_embed.proj.bias": np.zeros(d, dtype=np.float32),
        f"{vp}.pos_embed.weight": rng.standard_normal((vc["num_position_embeddings"], d)).astype(np.float32),
        f"{vp}.merger.norm.weight": np.ones(d, dtype=np.float32),
        f"{vp}.merger.norm.bias": np.zeros(d, dtype=np.float32),
        f"{vp}.merger.linear_fc1.weight": rng.standard_normal((out_d, out_d)).astype(np.float32) * 0.02,
        f"{vp}.merger.linear_fc1.bias": np.zeros(out_d, dtype=np.float32),
        f"{vp}.merger.linear_fc2.weight": rng.standard_normal((h, out_d)).astype(np.float32) * 0.02,
        f"{vp}.merger.linear_fc2.bias": np.zeros(h, dtype=np.float32),
    }
    for i in range(vc["depth"]):
        bp = f"{vp}.blocks.{i}"
        tensors[f"{bp}.norm1.weight"] = np.ones(d, dtype=np.float32)
        tensors[f"{bp}.norm1.bias"] = np.zeros(d, dtype=np.float32)
        tensors[f"{bp}.norm2.weight"] = np.ones(d, dtype=np.float32)
        tensors[f"{bp}.norm2.bias"] = np.zeros(d, dtype=np.float32)
        tensors[f"{bp}.attn.qkv.weight"] = rng.standard_normal((3 * d, d)).astype(np.float32) * 0.02
        tensors[f"{bp}.attn.qkv.bias"] = np.zeros(3 * d, dtype=np.float32)
        tensors[f"{bp}.attn.proj.weight"] = rng.standard_normal((d, d)).astype(np.float32) * 0.02
        tensors[f"{bp}.attn.proj.bias"] = np.zeros(d, dtype=np.float32)
        tensors[f"{bp}.mlp.linear_fc1.weight"] = rng.standard_normal((inter, d)).astype(np.float32) * 0.02
        tensors[f"{bp}.mlp.linear_fc1.bias"] = np.zeros(inter, dtype=np.float32)
        tensors[f"{bp}.mlp.linear_fc2.weight"] = rng.standard_normal((d, inter)).astype(np.float32) * 0.02
        tensors[f"{bp}.mlp.linear_fc2.bias"] = np.zeros(d, dtype=np.float32)
    save_file(tensors, str(root / "model.safetensors"))


class TestQwen35StaticVit(unittest.TestCase):

    def test_resolve_vit_buckets(self):
        self.assertEqual(svit.resolve_vit_buckets(2304), (256, 576, 768, 1024, 1536, 2304))
        self.assertEqual(svit.resolve_vit_buckets(1024), (256, 576, 768, 1024))
        self.assertEqual(svit.resolve_vit_buckets(1600), (256, 576, 768, 1024, 1536, 1600))
        self.assertEqual(svit.resolve_vit_buckets(256, buckets=[64, 256, 128]), (64, 128, 256))
        with self.assertRaises(ValueError):
            svit.resolve_vit_buckets(2304, buckets=[])
        with self.assertRaises(ValueError):
            svit.resolve_vit_buckets(2304, buckets=[256, 578, 2304])
        with self.assertRaises(ValueError):
            svit.resolve_vit_buckets(2304, buckets=[256, 1024])
        with self.assertRaises(ValueError):
            svit.resolve_vit_buckets(2304, buckets=[256, 2304, 2560])

    def test_padded_masked_attention_matches_unpadded_reference(self):
        """Prove static bucket padding + attention_mask (-10000) has zero leakage into valid tokens."""
        torch.manual_seed(0)
        d, n_heads, hd = 64, 4, 16
        w_q = torch.randn(d, d) * 0.1
        w_k = torch.randn(d, d) * 0.1
        w_v = torch.randn(d, d) * 0.1
        w_o = torch.randn(d, d) * 0.1
        ln = torch.nn.LayerNorm(d, eps=1e-6)
        m_fc1 = torch.nn.Linear(d * 4, d * 4)
        m_fc2 = torch.nn.Linear(d * 4, 96)

        def forward(x, mask_1d=None):
            n = x.shape[0]
            h = ln(x)
            q = (h @ w_q).view(n, n_heads, hd).transpose(0, 1)
            k = (h @ w_k).view(n, n_heads, hd).transpose(0, 1)
            v = (h @ w_v).view(n, n_heads, hd).transpose(0, 1)
            scores = torch.matmul(q, k.transpose(-2, -1)) * (hd ** -0.5)
            if mask_1d is not None:
                scores = scores + mask_1d.view(1, 1, n)
            probs = torch.softmax(scores, dim=-1)
            attn = torch.matmul(probs, v).transpose(0, 1).contiguous().view(n, d)
            x2 = x + attn @ w_o
            # Row-wise LN + 2x2 spatial merger
            mn = ln(x2).view(n // 4, d * 4)
            return m_fc2(torch.nn.functional.gelu(m_fc1(mn)))

        bucket_n = 32
        for valid_n in (4, 12, 20, 28, 32):
            x_valid = torch.randn(valid_n, d)
            ref = forward(x_valid)

            x_pad = torch.zeros(bucket_n, d)
            x_pad[:valid_n] = x_valid
            mask_1d = torch.zeros(bucket_n)
            mask_1d[valid_n:] = -10000.0
            out_pad = forward(x_pad, mask_1d=mask_1d)
            self.assertFalse(torch.isnan(out_pad).any().item(), f"NaN in padded output for valid_n={valid_n}")
            got = out_pad[:valid_n // 4]
            cos = torch.nn.functional.cosine_similarity(ref.flatten(), got.flatten(), dim=0).item()
            max_diff = (ref - got).abs().max().item()
            self.assertGreaterEqual(cos, 0.999999, f"valid_n={valid_n} cos={cos}")
            self.assertLess(max_diff, 1e-5, f"valid_n={valid_n} max_diff={max_diff}")

    def test_static_mlir_emission_and_shared_rotary_shape(self):
        cfg = _synthetic_qwen35_vit_cfg()
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "ckpt"
            out = Path(td) / "out"
            _write_synthetic_vit_ckpt(ckpt, cfg)
            mlirs = svit.build_static_qwen35_vit(
                ckpt, out, max_pixels=(256, 256), buckets=[64, 128, 256], only_mlir=True
            )
            self.assertEqual(len(mlirs), 3)
            for p, n in zip(mlirs, [256, 128, 64]):
                txt = p.read_text()
                self.assertIn("attention_mask.tile", txt)
                self.assertIn(f"tensor<1x1x1x{n}xf32>", txt)
                self.assertIn(f"tensor<1x1x{n}x{n}xf32>", txt)
                self.assertIn("top.FAttention", txt)
                self.assertIn("mask_size = 0", txt)
                # Rotary table weight shape must be fixed at max_patches=256 across all buckets
                self.assertIn("tensor<256x4xf32>", txt)
                self.assertNotIn("[-1", txt)

    def test_qwen36_manifest_records_static_vit_buckets(self):
        cfg = _synthetic_qwen35_vit_cfg()
        cfg["text_config"].update(
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=128,
            shared_expert_intermediate_size=128,
            vocab_size=256,
        )
        m = q36.build_manifest(
            cfg, "q36.bmodel", capacity=256, windows=[64, 256],
            prefill_lens=[4], gdn_lens=[4], gdn_chunk_size=32,
            fa_causal_configs=[(4, 4)], fa_configs=[(4, 64)],
            include_vit=True,
        )
        self.assertTrue(m["has_vit"])
        self.assertTrue(m["vit_static"])
        self.assertEqual(m["vit_buckets"], [256, 576, 768, 1024, 1536, 2304])

    def test_qwen35_and_qwen38_manifests_record_static_vit_buckets(self):
        # Qwen3.5-9B (depth=27, embed=1152, hidden=4096) and Qwen3.5-4B (depth=24, embed=1024, hidden=2560)
        for hidden_size, v_depth, v_embed, v_inter in (
            (4096, 27, 1152, 4304),
            (2560, 24, 1024, 4096),
        ):
            cfg = _synthetic_qwen35_vit_cfg(
                depth=v_depth, embed_dim=v_embed, num_heads=16, inter=v_inter,
                hidden_size=hidden_size, num_pos_emb=2304,
            )
            cfg["model_type"] = "qwen3_5"
            cfg["text_config"].update(intermediate_size=hidden_size * 3, vocab_size=248320)
            m = q35.build_manifest(
                cfg, "q35.bmodel", capacity=131072, windows=[256, 131072], include_vit=True
            )
            self.assertTrue(m["has_vit"])
            self.assertTrue(m["vit_static"])
            self.assertEqual(m["vit_buckets"], [256, 576, 768, 1024, 1536, 2304])

        # Qwen3.8-27B (depth=27, embed=1152, hidden=5120)
        cfg38 = _synthetic_qwen35_vit_cfg(
            depth=27, embed_dim=1152, num_heads=16, inter=4304,
            hidden_size=5120, num_pos_emb=2304,
        )
        cfg38["model_type"] = "qwen3_5"
        cfg38["quantization_config"] = {
            "quant_method": "auto-round",
            "packing_format": "auto_round:auto_gptq",
            "bits": 4,
            "group_size": 128,
            "sym": True,
        }
        cfg38["text_config"].update(
            intermediate_size=17408,
            num_hidden_layers=64,
            layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 16,
            num_attention_heads=24,
            num_key_value_heads=4,
            head_dim=256,
            linear_num_key_heads=16,
            linear_num_value_heads=48,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_conv_kernel_dim=4,
            vocab_size=248320,
            mtp_num_hidden_layers=1,
            mtp_use_dedicated_embeddings=False,
            rms_norm_eps=1e-6,
            max_position_embeddings=262144,
        )
        m38 = q38.manifest(cfg38, "W4BF16")
        self.assertTrue(m38["has_vit"])
        self.assertTrue(m38["vit_static"])
        self.assertEqual(m38["vit_buckets"], [256, 576, 768, 1024, 1536, 2304])

    def test_static_vit_mlir_for_qwen35_4b_and_qwen38_27b_dimensions(self):
        for hidden_size, v_depth, v_embed, v_inter in (
            (2560, 2, 1024, 4096),   # Qwen3.5-4B visual dims (2-layer fast check)
            (5120, 2, 1152, 4304),   # Qwen3.8-27B visual dims (2-layer fast check)
        ):
            cfg = _synthetic_qwen35_vit_cfg(
                depth=v_depth, embed_dim=v_embed, num_heads=16, inter=v_inter,
                hidden_size=hidden_size, num_pos_emb=256,
            )
            with tempfile.TemporaryDirectory() as td:
                ckpt = Path(td) / "ckpt"
                out = Path(td) / "out"
                _write_synthetic_vit_ckpt(ckpt, cfg)
                mlirs = q35.build_vit(
                    ckpt, out, max_pixels=(256, 256), vit_buckets=[64, 128, 256], only_mlir=True
                )
                self.assertEqual(len(mlirs), 3)
                for p, n in zip(mlirs, [256, 128, 64]):
                    txt = p.read_text()
                    self.assertIn(f"tensor<{n // 4}x{hidden_size}xf32>", txt)
                    self.assertIn("attention_mask.tile", txt)


if __name__ == "__main__":
    unittest.main()
