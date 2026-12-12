"""Model contracts which do not require downloading either checkpoint."""
import importlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'llm'))


class RetrievalExport(unittest.TestCase):
    def module(self, name):
        self.assertIsNotNone(importlib.util.find_spec(name), f"missing {name} exporter")
        return importlib.import_module(name)

    def test_two_logits_no_then_yes(self):
        rank = self.module("Qwen3RerankerFused4Core")
        table = np.arange(10000 * 3, dtype=np.float32).reshape(-1, 3)
        head = rank.classifier(table)
        self.assertEqual(head.shape, (2, 3))
        np.testing.assert_array_equal(head @ [1, 0, -1], [-2, -2])
        np.testing.assert_array_equal(head[:, 0], [6456, 29079])
        with self.assertRaises(ValueError):
            rank.classifier(table[:1000])

    def test_all_document_buckets_fit_the_activation_buffer(self):
        rank = self.module("Qwen3RerankerFused4Core")
        self.assertEqual([n for b, n in rank.BUCKETS if b == 1],
                         [128, 256, 512, 1024, 2048, 4096])
        for batch in (4, 8):
            self.assertIn((batch, 128), rank.BUCKETS)
            self.assertIn((batch, 256), rank.BUCKETS)
        self.assertLessEqual(max(b*s for b, s in rank.BUCKETS), 4096)

    def test_token_file_preserves_bf16_bits(self):
        import torch
        rank = self.module("Qwen3RerankerFused4Core")
        with tempfile.TemporaryDirectory() as tmp:
            rows = torch.tensor([[1, -2], [0.25, 0]], dtype=torch.bfloat16)
            dst = Path(tmp) / "tokens.bf16"
            rank.export_tokens(rows, dst, 2, 2)
            self.assertEqual(dst.read_bytes(), bytes.fromhex("803f00c0803e0000"))
            with self.assertRaises(ValueError):
                rank.export_tokens(rows, dst, 3, 2)

    def test_width_selects_feed_forward_and_mrl_dimensions(self):
        omni = self.module("WeMMOmniFused4Core")
        for h, width in [(1024, 3584), (2048, 6144)]:
            with self.subTest(h=h):
                self.assertEqual(omni.spec(h)["intermediate_size"], width)
        with self.assertRaises(ValueError):
            omni.spec(4096)
        self.assertEqual(omni.mrl(1024), [64, 128, 256, 512, 1024])
        self.assertEqual(omni.mrl(2048), [64, 128, 256, 512, 1024, 2048])

    def test_vision_padding_must_reach_every_block(self):
        omni = self.module("WeMMOmniFused4Core")
        with self.assertRaises(ValueError):
            omni.mask_vision_ir("corrupt", 256, 24)

    def test_runtime_package_uses_its_own_tokenizer_and_vision_limits(self):
        import json
        rank = self.module("Qwen3RerankerFused4Core")
        omni = self.module("WeMMOmniFused4Core")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tokenizer.json").write_text('{"tokenizer":1}')
            for width in (1024, 2048):
                manifest = omni.runtime_config(width)
                self.assertEqual(manifest["hidden_size"], width)
                self.assertEqual(manifest["model_type"], "wemm_embedding_omni")
                self.assertEqual(manifest["mrl_dimensions"][-1], width)
                self.assertEqual(manifest["max_pixels"], 2304*256)
                self.assertEqual(manifest["seq_length"], 2048)
                out = root / str(width)
                rank.write_config(root, out, manifest)
                config = out / "config"
                self.assertEqual(json.loads((config / "embedding_config.json").read_text()), manifest)
                self.assertEqual((config / "tokenizer.json").read_bytes(), (root / "tokenizer.json").read_bytes())
            rank.write_config(root, root / "rerank")
            self.assertFalse((root / "rerank/config/embedding_config.json").exists())

    def test_mixed_reranking_retains_bf16_at_both_ends(self):
        rank = self.module("Qwen3RerankerFused4Core")
        starts = (0, 7, 14, 21)
        self.assertEqual([rank.precision("MIXED", i) for i in starts],
                         ["BF16", "W8BF16", "W8BF16", "BF16"])
        for q in ("BF16", "W8BF16"):
            self.assertEqual([rank.precision(q, i) for i in starts], [q]*4)

    def test_vision_and_text_share_the_same_activation_format(self):
        from unittest.mock import patch
        omni = self.module("WeMMOmniFused4Core")
        for mode in ("BF16", "W8BF16", "W4BF16", "F16"):
            with patch.object(omni, "deploy") as deploy:
                omni.deploy_vision(Path("test"), mode, 12)
                deploy.assert_called_once_with(Path("test"), omni.vision_table(12), quant_input=False,
                                               bf16_output=mode != "F16")

    def test_scaled_values_preserve_gdn_normalization(self):
        omni = self.module("WeMMOmniFused4Core")
        # With zero recurrent state the GDN is linear in V. The epsilon
        # of *only* the first downstream RMSNorm must follow the square.
        x = np.array([0.0, -3e-5, 1e-4, 2e-3], dtype=np.float32)
        def norm(v, eps):
            return v / np.sqrt(np.mean(v*v) + eps)
        for mode in ("BF16", "W8BF16", "W4BF16", "F16"):
            scale, eps = omni.gdn_precision(mode, 1e-6)
            self.assertEqual(scale, 128 if mode == "F16" else 1)
            np.testing.assert_allclose(norm(x*scale, eps), norm(x, 1e-6))

    def test_f16_keeps_l2_epsilon_after_padding(self):
        omni = self.module("WeMMOmniFused4Core")
        ops = set(omni.l2_table(4).splitlines())
        self.assertIn("gdn4.q_eps F32", ops)
        self.assertIn("gdn6.k_rsq F32", ops)
        self.assertNotIn("gdn7.k_sq F32", ops)
        self.assertNotIn("gdn3.q_n F32", ops)

    def test_vision_norms_and_residuals_stay_in_f32(self):
        omni = self.module("WeMMOmniFused4Core")
        for depth in (12, 24):
            table = set(omni.vision_table(depth).splitlines())
            self.assertIn("model.visual.merger.norm F32", table)
            for i in range(depth):
                self.assertIn(f"model.visual.blocks.{i}.norm2 F32", table)
                self.assertIn(f"model.visual.blocks.{i}.attn.proj.add F32", table)
            self.assertEqual(len(table), 4*depth+1)

    def test_omni_precision_defaults_match_the_validated_widths(self):
        omni = self.module("WeMMOmniFused4Core")
        args = omni.options(["checkpoint", "out"])
        self.assertEqual(omni.precision(args.quantize, 1024), "F16")
        self.assertEqual(omni.precision(args.quantize, 2048), "W8BF16")
        for q in ("BF16", "W8BF16", "W4BF16", "F16"):
            args = omni.options(["checkpoint", "out", "--quantize", q])
            self.assertEqual(omni.precision(args.quantize, 1024), q)
            self.assertEqual(omni.precision(args.quantize, 2048), q)
