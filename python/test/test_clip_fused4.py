"""Unit tests for ClipFused4Core dual-tower static export & 1/2/4-core contracts."""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

if __package__:
    from .cv84x6_test_env import PY_ROOT
else:
    from cv84x6_test_env import PY_ROOT

from llm import ClipFused4Core as clip
from llm import cv84x6 as cv


SIGLIP2_BASE_CFG = {
    "model_type": "siglip",
    "text_config": {"model_type": "siglip_text_model", "vocab_size": 256000},
    "vision_config": {"model_type": "siglip_vision_model"},
}
SIGLIP2_SO400M_CFG = {
    "model_type": "siglip",
    "text_config": {
        "hidden_size": 1152,
        "intermediate_size": 4304,
        "model_type": "siglip_text_model",
        "num_attention_heads": 16,
        "num_hidden_layers": 27,
        "projection_size": 1152,
        "vocab_size": 256000,
    },
    "vision_config": {
        "hidden_size": 1152,
        "image_size": 384,
        "intermediate_size": 4304,
        "model_type": "siglip_vision_model",
        "num_attention_heads": 16,
        "num_hidden_layers": 27,
        "patch_size": 14,
    },
}
CN_CLIP_CFG = {
    "model_type": "chinese_clip",
    "projection_dim": 512,
    "text_config": {
        "hidden_act": "gelu",
        "hidden_size": 768,
        "intermediate_size": 3072,
        "layer_norm_eps": 1e-12,
        "max_position_embeddings": 512,
        "num_attention_heads": 12,
        "num_hidden_layers": 12,
        "pad_token_id": 0,
        "vocab_size": 21128,
    },
    "vision_config": {
        "hidden_act": "quick_gelu",
        "hidden_size": 768,
        "image_size": 224,
        "intermediate_size": 3072,
        "layer_norm_eps": 1e-5,
        "num_attention_heads": 12,
        "num_hidden_layers": 12,
        "patch_size": 16,
        "projection_dim": 512,
    },
}
CLIP_L14_CFG = {
    "model_type": "clip",
    "projection_dim": 768,
    "text_config": {
        "hidden_act": "quick_gelu",
        "hidden_size": 768,
        "intermediate_size": 3072,
        "layer_norm_eps": 1e-5,
        "max_position_embeddings": 77,
        "num_attention_heads": 12,
        "num_hidden_layers": 12,
        "projection_dim": 768,
        "vocab_size": 49408,
    },
    "vision_config": {
        "hidden_act": "quick_gelu",
        "hidden_size": 1024,
        "image_size": 224,
        "intermediate_size": 4096,
        "layer_norm_eps": 1e-5,
        "num_attention_heads": 16,
        "num_hidden_layers": 24,
        "patch_size": 14,
        "projection_dim": 768,
    },
}
CLIP_B32_CFG = {
    "model_type": "clip",
    "projection_dim": 512,
    "text_config": {
        "hidden_act": "quick_gelu",
        "hidden_size": 512,
        "intermediate_size": 2048,
        "layer_norm_eps": 1e-5,
        "max_position_embeddings": 77,
        "num_attention_heads": 8,
        "num_hidden_layers": 12,
        "projection_dim": 512,
        "vocab_size": 49408,
    },
    "vision_config": {
        "hidden_act": "quick_gelu",
        "hidden_size": 768,
        "image_size": 224,
        "intermediate_size": 3072,
        "layer_norm_eps": 1e-5,
        "num_attention_heads": 12,
        "num_hidden_layers": 12,
        "patch_size": 32,
        "projection_dim": 512,
    },
}


class ClipConfigContractTest(unittest.TestCase):
    def test_parse_all_five_models(self):
        s_base = clip.parse_clip_config(SIGLIP2_BASE_CFG, {"resample": 2})
        self.assertEqual(s_base.family, "siglip")
        self.assertEqual((s_base.image_size, s_base.patch_size, s_base.num_patches, s_base.v_seq_len), (224, 16, 196, 196))
        self.assertEqual((s_base.v_hidden, s_base.v_layers, s_base.v_heads, s_base.v_head_dim), (768, 12, 12, 64))
        self.assertEqual((s_base.vocab_size, s_base.t_seq_len, s_base.embed_dim), (256000, 64, 768))
        self.assertEqual((s_base.v_pool, s_base.t_pool, s_base.t_mask_mode, s_base.scoring), ("map", "last_head", "none", "sigmoid"))
        self.assertEqual((s_base.resample, s_base.do_center_crop), ("bilinear", False))
        self.assertFalse(s_base.t_has_mask)
        self.assertFalse(s_base.t_has_pool_indices)

        s_so = clip.parse_clip_config(SIGLIP2_SO400M_CFG, {"resample": 2})
        self.assertEqual((s_so.image_size, s_so.patch_size, s_so.num_patches, s_so.v_head_dim), (384, 14, 729, 72))
        self.assertEqual((s_so.v_layers, s_so.t_layers, s_so.embed_dim), (27, 27, 1152))

        s_cn = clip.parse_clip_config(CN_CLIP_CFG, {"resample": 3, "do_center_crop": False})
        self.assertEqual(s_cn.family, "chinese_clip")
        self.assertEqual((s_cn.v_seq_len, s_cn.t_seq_len, s_cn.embed_dim), (197, 64, 512))
        self.assertEqual((s_cn.t_norm_style, s_cn.t_mask_mode, s_cn.t_pool, s_cn.scoring), ("post_ln", "bidirectional", "cls_proj", "softmax"))
        self.assertTrue(s_cn.t_has_mask)
        self.assertFalse(s_cn.t_has_pool_indices)
        self.assertEqual((s_cn.resample, s_cn.do_center_crop), ("bicubic", False))
        self.assertEqual(clip.token_embedding_key(s_cn), "text_model.embeddings.word_embeddings.weight")

        s_l14 = clip.parse_clip_config(CLIP_L14_CFG, {"resample": 3, "do_center_crop": True})
        self.assertEqual(s_l14.family, "clip")
        self.assertEqual((s_l14.v_seq_len, s_l14.t_seq_len, s_l14.embed_dim), (257, 77, 768))
        self.assertEqual((s_l14.v_hidden, s_l14.v_layers, s_l14.t_hidden, s_l14.t_heads), (1024, 24, 768, 12))
        self.assertEqual((s_l14.t_mask_mode, s_l14.t_pool, s_l14.scoring), ("causal", "eos_ln_proj", "softmax"))
        self.assertTrue(s_l14.t_has_mask)
        self.assertTrue(s_l14.t_has_pool_indices)
        self.assertTrue(s_l14.do_center_crop)

        s_b32 = clip.parse_clip_config(CLIP_B32_CFG, {"resample": 3, "do_center_crop": True})
        self.assertEqual((s_b32.grid, s_b32.num_patches, s_b32.v_seq_len, s_b32.t_hidden, s_b32.embed_dim), (7, 49, 50, 512, 512))

    def test_reject_invalid_configs(self):
        with self.assertRaises(ValueError):
            clip.parse_clip_config({"model_type": "unknown"})
        with self.assertRaises(ValueError):
            clip.parse_clip_config(CN_CLIP_CFG, text_len=1024)
        with self.assertRaises(ValueError):
            clip.parse_clip_config(CLIP_B32_CFG, {"resample": 99})

    def test_embf_v1_header_and_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "embed_bf16.bin"
            data = np.arange(16 * 32, dtype=np.uint16).reshape(16, 32)
            clip.export_embf_v1(data, dst, 16, 32)
            raw = dst.read_bytes()
            self.assertEqual(len(raw), 64 + 16 * 32 * 2)
            hdr = struct.unpack_from("<16I", raw, 0)
            self.assertEqual(hdr[:7], (clip.EMBF_MAGIC, 1, 16, 32, 0, 64, 64))
            self.assertEqual(hdr[7:], (0,) * 9)
            payload = np.frombuffer(raw[64:], dtype=np.uint16).reshape(16, 32)
            np.testing.assert_array_equal(payload, data)

            with self.assertRaises(ValueError):
                clip.export_embf_v1(data, dst, 16, 64)

    def test_core_contract_and_cli_options(self):
        for n in cv.CORE_COUNTS:
            args = clip.parse_args(["/ckpt", "/out", "--num_core", str(n)])
            self.assertEqual(args.num_core, n)
            self.assertEqual(args.quantize, "BF16")
            with cv.target(args.num_core):
                spec = clip.parse_clip_config(SIGLIP2_BASE_CFG)
                stem = clip.default_stem(Path("/hf/siglip2-base-patch16-224"), spec)
                self.assertTrue(stem.endswith(f"-bf16-{n}core"))
        with self.assertRaises(SystemExit):
            clip.parse_args(["/ckpt", "/out", "--num_core", "3"])
        with self.assertRaises(SystemExit):
            clip.parse_args(["/ckpt", "/out", "--quantize", "W4BF16"])

    def test_runtime_clip_config_scoring_fields(self):
        s_sig = clip.parse_clip_config(SIGLIP2_BASE_CFG)
        cfg_sig = clip.runtime_clip_config(s_sig, (1, 4, 8), logit_scale_raw=4.60517, logit_bias=-12.5)
        self.assertEqual(cfg_sig["model_type"], "clip_dual_tower")
        self.assertEqual(cfg_sig["scoring"]["mode"], "sigmoid")
        self.assertAlmostEqual(cfg_sig["scoring"]["logit_scale"], 100.0, places=2)
        self.assertEqual(cfg_sig["scoring"]["logit_bias"], -12.5)

        s_clip = clip.parse_clip_config(CLIP_B32_CFG)
        cfg_clip = clip.runtime_clip_config(s_clip, (1, 4, 8), logit_scale_raw=4.60517, logit_bias=None)
        self.assertEqual(cfg_clip["scoring"]["mode"], "softmax")
        self.assertIsNone(cfg_clip["scoring"]["logit_bias"])

    def test_audit_bmodel_rejects_unshared_weights_and_host_mem(self):
        def make_net(name: str, keys: list[str]):
            net = MagicMock()
            net.Name.return_value = name.encode()
            net.ParameterLength.return_value = len(keys)
            stages = []
            for k in keys:
                st = MagicMock()
                stages.append(st)
            net.Parameter.side_effect = lambda idx: stages[idx]
            return net

        info_ok = (
            "net 0: [vision_encoder] static\n"
            "stage 0, core num: 4\n"
            "stage 1, core num: 4\n"
            "net 1: [text_encoder] static\n"
            "stage 0, core num: 4\n"
            "stage 1, core num: 4\n"
            "host mem size: 0 (weight: 0, runtime: 0)\n"
        )
        v_net = make_net("vision_encoder", ["aa", "aa"])
        t_net = make_net("text_encoder", ["bb", "bb"])
        with cv.target(4):
            with patch.object(clip.subprocess, "check_output", return_value=info_ok), \
                 patch.object(clip.bm, "read_header", return_value=(None, None, [v_net, t_net])), \
                 patch.object(clip.bm, "check_static"), \
                 patch.object(clip.bm, "coefficient_key", side_effect=["aa", "aa", "bb", "bb"]):
                self.assertEqual(clip.audit_bmodel(Path("m.bmodel"), (1, 4)), info_ok)

            # Unshared weights across stages must fail
            with patch.object(clip.subprocess, "check_output", return_value=info_ok), \
                 patch.object(clip.bm, "read_header", return_value=(None, None, [v_net, t_net])), \
                 patch.object(clip.bm, "check_static"), \
                 patch.object(clip.bm, "coefficient_key", side_effect=["aa", "cc", "bb", "bb"]):
                with self.assertRaisesRegex(ValueError, "weight sharing"):
                    clip.audit_bmodel(Path("m.bmodel"), (1, 4))

            # Non-zero host mem must fail
            info_bad = info_ok.replace("host mem size: 0 (weight: 0, runtime: 0)", "host mem size: 1024 (weight: 0, runtime: 1024)")
            with patch.object(clip.subprocess, "check_output", return_value=info_bad):
                with self.assertRaisesRegex(ValueError, "host_mem=0"):
                    clip.audit_bmodel(Path("m.bmodel"), (1, 4))

    def test_build_bert_tokenizer_json(self):
        try:
            from tokenizers import Tokenizer
        except ImportError:
            self.skipTest("tokenizers package not installed")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ckpt"
            root.mkdir()
            (root / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n你\n好\n", encoding="utf-8")
            # Put [CLS] at 101 / [SEP] at 102 style? Any index works in build_tokenizer_json!
            spec = clip.parse_clip_config(CN_CLIP_CFG)
            out = Path(tmp) / "tokenizer.json"
            clip.build_tokenizer_json(root, out, spec)
            tok = Tokenizer.from_file(str(out))
            enc = tok.encode("你好")
            self.assertEqual(enc.ids, [2, 4, 5, 3])

    def test_emit_mlir_all_three_families(self):
        try:
            clip._mlir_env()
            import torch
            from safetensors.torch import save_file
        except ImportError:
            self.skipTest("mlir / safetensors / torch not installed")

        def make_tiny_weights(spec: clip.ClipSpec) -> dict[str, "torch.Tensor"]:
            w = {"logit_scale": torch.tensor([2.6592], dtype=torch.float32)}
            vc, vi, vs = spec.v_hidden, spec.v_inter, spec.v_seq_len
            tc, ti, tm = spec.t_hidden, spec.t_inter, spec.t_max_pos
            ed = spec.embed_dim
            # Vision
            w["vision_model.embeddings.patch_embedding.weight"] = torch.zeros(vc, 3, spec.patch_size, spec.patch_size)
            if spec.v_has_conv_bias:
                w["vision_model.embeddings.patch_embedding.bias"] = torch.zeros(vc)
            if spec.v_has_cls:
                w["vision_model.embeddings.class_embedding"] = torch.zeros(vc)
            w["vision_model.embeddings.position_embedding.weight"] = torch.zeros(vs, vc)
            if spec.v_has_ln_pre:
                w["vision_model.pre_layrnorm.weight"] = torch.ones(vc)
                w["vision_model.pre_layrnorm.bias"] = torch.zeros(vc)
            for i in range(spec.v_layers):
                kp = f"vision_model.encoder.layers.{i}"
                for ln in ("layer_norm1", "layer_norm2"):
                    w[f"{kp}.{ln}.weight"] = torch.ones(vc)
                    w[f"{kp}.{ln}.bias"] = torch.zeros(vc)
                for p in ("q_proj", "k_proj", "v_proj", "out_proj"):
                    w[f"{kp}.self_attn.{p}.weight"] = torch.zeros(vc, vc)
                    w[f"{kp}.self_attn.{p}.bias"] = torch.zeros(vc)
                w[f"{kp}.mlp.fc1.weight"] = torch.zeros(vi, vc)
                w[f"{kp}.mlp.fc1.bias"] = torch.zeros(vi)
                w[f"{kp}.mlp.fc2.weight"] = torch.zeros(vc, vi)
                w[f"{kp}.mlp.fc2.bias"] = torch.zeros(vc)
            w["vision_model.post_layernorm.weight"] = torch.ones(vc)
            w["vision_model.post_layernorm.bias"] = torch.zeros(vc)
            if spec.v_pool == "map":
                w["logit_bias"] = torch.tensor([-10.0], dtype=torch.float32)
                w["vision_model.head.probe"] = torch.zeros(1, 1, vc)
                w["vision_model.head.attention.in_proj_weight"] = torch.zeros(3 * vc, vc)
                w["vision_model.head.attention.in_proj_bias"] = torch.zeros(3 * vc)
                w["vision_model.head.attention.out_proj.weight"] = torch.zeros(vc, vc)
                w["vision_model.head.attention.out_proj.bias"] = torch.zeros(vc)
                w["vision_model.head.layernorm.weight"] = torch.ones(vc)
                w["vision_model.head.layernorm.bias"] = torch.zeros(vc)
                w["vision_model.head.mlp.fc1.weight"] = torch.zeros(vi, vc)
                w["vision_model.head.mlp.fc1.bias"] = torch.zeros(vi)
                w["vision_model.head.mlp.fc2.weight"] = torch.zeros(vc, vi)
                w["vision_model.head.mlp.fc2.bias"] = torch.zeros(vc)
            else:
                w["visual_projection.weight"] = torch.zeros(ed, vc)

            # Text
            w[clip.token_embedding_key(spec)] = torch.zeros(spec.vocab_size, tc)
            if spec.family == "chinese_clip":
                w["text_model.embeddings.position_embeddings.weight"] = torch.zeros(tm, tc)
                w["text_model.embeddings.token_type_embeddings.weight"] = torch.zeros(2, tc)
                w["text_model.embeddings.LayerNorm.weight"] = torch.ones(tc)
                w["text_model.embeddings.LayerNorm.bias"] = torch.zeros(tc)
                for i in range(spec.t_layers):
                    kp = f"text_model.encoder.layer.{i}"
                    for p in ("query", "key", "value"):
                        w[f"{kp}.attention.self.{p}.weight"] = torch.zeros(tc, tc)
                        w[f"{kp}.attention.self.{p}.bias"] = torch.zeros(tc)
                    w[f"{kp}.attention.output.dense.weight"] = torch.zeros(tc, tc)
                    w[f"{kp}.attention.output.dense.bias"] = torch.zeros(tc)
                    w[f"{kp}.attention.output.LayerNorm.weight"] = torch.ones(tc)
                    w[f"{kp}.attention.output.LayerNorm.bias"] = torch.zeros(tc)
                    w[f"{kp}.intermediate.dense.weight"] = torch.zeros(ti, tc)
                    w[f"{kp}.intermediate.dense.bias"] = torch.zeros(ti)
                    w[f"{kp}.output.dense.weight"] = torch.zeros(tc, ti)
                    w[f"{kp}.output.dense.bias"] = torch.zeros(tc)
                    w[f"{kp}.output.LayerNorm.weight"] = torch.ones(tc)
                    w[f"{kp}.output.LayerNorm.bias"] = torch.zeros(tc)
                w["text_projection.weight"] = torch.zeros(ed, tc)
            else:
                w["text_model.embeddings.position_embedding.weight"] = torch.zeros(tm, tc)
                for i in range(spec.t_layers):
                    kp = f"text_model.encoder.layers.{i}"
                    for ln in ("layer_norm1", "layer_norm2"):
                        w[f"{kp}.{ln}.weight"] = torch.ones(tc)
                        w[f"{kp}.{ln}.bias"] = torch.zeros(tc)
                    for p in ("q_proj", "k_proj", "v_proj", "out_proj"):
                        w[f"{kp}.self_attn.{p}.weight"] = torch.zeros(tc, tc)
                        w[f"{kp}.self_attn.{p}.bias"] = torch.zeros(tc)
                    w[f"{kp}.mlp.fc1.weight"] = torch.zeros(ti, tc)
                    w[f"{kp}.mlp.fc1.bias"] = torch.zeros(ti)
                    w[f"{kp}.mlp.fc2.weight"] = torch.zeros(tc, ti)
                    w[f"{kp}.mlp.fc2.bias"] = torch.zeros(tc)
                w["text_model.final_layer_norm.weight"] = torch.ones(tc)
                w["text_model.final_layer_norm.bias"] = torch.zeros(tc)
                if spec.t_pool == "last_head":
                    w["text_model.head.weight"] = torch.zeros(ed, tc)
                    w["text_model.head.bias"] = torch.zeros(ed)
                else:
                    w["text_projection.weight"] = torch.zeros(ed, tc)
            return w

        tiny_cfgs = [
            {
                "model_type": "siglip",
                "vision_config": {"image_size": 32, "patch_size": 16, "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 1, "num_attention_heads": 4},
                "text_config": {"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 1, "num_attention_heads": 4, "max_position_embeddings": 16, "vocab_size": 64, "projection_size": 64},
            },
            {
                "model_type": "chinese_clip",
                "projection_dim": 32,
                "vision_config": {"image_size": 32, "patch_size": 16, "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 1, "num_attention_heads": 4, "projection_dim": 32},
                "text_config": {"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 1, "num_attention_heads": 4, "max_position_embeddings": 32, "vocab_size": 64},
            },
            {
                "model_type": "clip",
                "projection_dim": 32,
                "vision_config": {"image_size": 32, "patch_size": 16, "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 1, "num_attention_heads": 4, "projection_dim": 32},
                "text_config": {"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 1, "num_attention_heads": 4, "max_position_embeddings": 16, "vocab_size": 64, "projection_dim": 32},
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for cfg in tiny_cfgs:
                spec = clip.parse_clip_config(cfg, text_len=16)
                ckpt = Path(tmp) / spec.family
                ckpt.mkdir()
                save_file(make_tiny_weights(spec), str(ckpt / "model.safetensors"))
                reader = clip.CheckpointWeights(ckpt)
                for b in (1, 4):
                    vdir = Path(tmp) / f"{spec.family}_v{b}"
                    tdir = Path(tmp) / f"{spec.family}_t{b}"
                    vdir.mkdir()
                    tdir.mkdir()
                    v_mlir = clip.emit_vision_mlir(reader, spec, vdir, b).read_text()
                    t_mlir = clip.emit_text_mlir(reader, spec, tdir, b).read_text()
                    self.assertIn("top.FAttention", v_mlir)
                    self.assertIn("top.FAttention", t_mlir)
                    if spec.family == "clip":
                        self.assertIn("top.Gather", t_mlir)
                    if spec.family == "siglip":
                        self.assertIn("map.softmax", v_mlir)
                        self.assertNotIn("mq = 1 : i64", v_mlir)
                        qtab = (vdir / "qtable.txt").read_text()
                        self.assertIn("vL00.ln1 F32", qtab)
                        self.assertIn("ln_post F32", qtab)
                        self.assertIn("map.ln F32", qtab)
                    else:
                        self.assertFalse((vdir / "qtable.txt").exists())


if __name__ == "__main__":
    unittest.main()
