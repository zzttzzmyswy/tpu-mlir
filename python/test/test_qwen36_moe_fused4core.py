"""Unit tests for Qwen3.6-35B-A3B 128K 4-core static fused CV84X6 compiler."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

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

from llm import Qwen3_6MoeFused4Core as q36
from llm.Qwen3_5Fused4Core import (
    SafetensorsReader,
    fuse_linear_specs,
    load_linear_spec,
    unpack_gptq_int4,
)
from llm.Qwen4BatchedPrefill import (
    remap_final_mlir_to_stage,
    verify_shift_stage_expert_coeff_order,
)


def _has_tpu_mlir() -> bool:
    try:
        import tpu_mlir  # noqa: F401
        import mlir.dialects.top  # noqa: F401
        return True
    except Exception:
        return False


def _pack_gptq_int4(w_u4: torch.Tensor, scales: torch.Tensor, zp_val: int = 8):
    """Pack uint4 [K, N] into AutoRound auto_gptq int32 qweight [K//8, N], qzeros [K//G, N//8]."""
    k, n = w_u4.shape
    g = k // scales.shape[0]
    assert k % 8 == 0 and n % 8 == 0 and k % g == 0
    sh = torch.arange(0, 32, 4, dtype=torch.int32)
    qw = (w_u4.to(torch.int32).reshape(k // 8, 8, n) << sh.view(1, 8, 1)).sum(dim=1).to(torch.int32)
    z_raw = torch.full((k // g, n // 8, 8), zp_val - 1, dtype=torch.int32)
    qz = (z_raw << sh.view(1, 1, 8)).sum(dim=2).to(torch.int32)
    return qw, qz, scales.to(torch.bfloat16)


def _dequant_gptq_ref(qw: torch.Tensor, qz: torch.Tensor, sc: torch.Tensor) -> np.ndarray:
    """Reference GPTQ/AutoRound dequantization to [N, K] float32."""
    sh = torch.arange(0, 32, 4, dtype=torch.int32)
    w_u4 = ((qw.unsqueeze(1) >> sh.view(1, 8, 1)) & 0xF).reshape(-1, qw.shape[1]).float()
    z_u4 = (((qz.unsqueeze(-1) >> sh) & 0xF).reshape(qz.shape[0], -1) + 1).float()
    g = w_u4.shape[0] // sc.shape[0]
    z_exp = z_u4.repeat_interleave(g, dim=0)
    s_exp = sc.float().repeat_interleave(g, dim=0)
    return ((w_u4 - z_exp) * s_exp).T.numpy()


def _dequant_a16_packed(packed_u8: np.ndarray, scales_f32: np.ndarray, qzeros_u8: np.ndarray) -> np.ndarray:
    """Inverse of `unpack_gptq_int4` (`top.A16MatMulOp` / `top.MlpOp` layout) -> [N, K] float32."""
    n, k_half = packed_u8.shape
    k = k_half * 2
    lo = (packed_u8 & 0x0F).astype(np.float32)
    hi = ((packed_u8 >> 4) & 0x0F).astype(np.float32)
    u4 = np.empty((n, k), dtype=np.float32)
    u4[:, 0::2] = lo
    u4[:, 1::2] = hi
    g = k // scales_f32.shape[1]
    sc = np.repeat(scales_f32, g, axis=1)
    zp = np.repeat(qzeros_u8.astype(np.float32), g, axis=1)
    return (u4 - zp) * sc


def _make_synthetic_qwen36_ckpt(root: Path, num_layers: int = 8, num_experts: int = 8,
                                hidden: int = 256, inter: int = 128, vocab: int = 256):
    """Build a small AutoRound-quantized Qwen3.6 MoE safetensors checkpoint for MLIR tests."""
    root.mkdir(parents=True, exist_ok=True)
    layer_types = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(num_layers)]
    qh, kvh, ahd = 4, 2, 64
    kh, vh, lhd = 4, 8, 32
    cdim, vdim, qdim, kvdim = 2 * kh * lhd + vh * lhd, vh * lhd, qh * ahd, kvh * ahd
    cfg = {
        "model_type": "qwen3_5_moe",
        "quantization_config": {
            "bits": 4, "group_size": 128, "sym": True,
            "quant_method": "auto-round", "packing_format": "auto_round:auto_gptq",
        },
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": hidden,
            "num_hidden_layers": num_layers,
            "layer_types": layer_types,
            "num_attention_heads": qh,
            "num_key_value_heads": kvh,
            "head_dim": ahd,
            "linear_num_key_heads": kh,
            "linear_num_value_heads": vh,
            "linear_key_head_dim": lhd,
            "linear_value_head_dim": lhd,
            "linear_conv_kernel_dim": 4,
            "num_experts": num_experts,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": inter,
            "shared_expert_intermediate_size": inter,
            "vocab_size": vocab,
            "rms_norm_eps": 1e-6,
            "eos_token_id": 248044,
            "tie_word_embeddings": False,
            "rope_parameters": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
            },
        },
        "vision_config": {
            "depth": 2, "hidden_size": 128, "intermediate_size": 256,
            "num_heads": 4, "in_channels": 3, "patch_size": 16,
            "temporal_patch_size": 2, "spatial_merge_size": 2,
            "num_position_embeddings": 64, "out_hidden_size": hidden,
            "hidden_act": "gelu_pytorch_tanh",
        },
    }
    (root / "config.json").write_text(json.dumps(cfg))
    tensors = {}

    def add_ar(key: str, k_dim: int, n_dim: int):
        w_u4 = torch.randint(0, 16, (k_dim, n_dim), dtype=torch.int32)
        sc = torch.ones((k_dim // 128, n_dim), dtype=torch.float32) * 0.01
        qw, qz, sc_bf = _pack_gptq_int4(w_u4, sc, zp_val=8)
        tensors[f"{key}.qweight"] = qw
        tensors[f"{key}.qzeros"] = qz
        tensors[f"{key}.scales"] = sc_bf

    tensors["model.language_model.embed_tokens.weight"] = torch.zeros((vocab, hidden), dtype=torch.bfloat16)
    tensors["model.language_model.norm.weight"] = torch.zeros((hidden,), dtype=torch.bfloat16)
    tensors["lm_head.weight"] = torch.zeros((vocab, hidden), dtype=torch.bfloat16)

    for lid, lt in enumerate(layer_types):
        p = f"model.language_model.layers.{lid}."
        tensors[p + "input_layernorm.weight"] = torch.zeros((hidden,), dtype=torch.bfloat16)
        tensors[p + "post_attention_layernorm.weight"] = torch.zeros((hidden,), dtype=torch.bfloat16)
        tensors[p + "mlp.gate.weight"] = torch.zeros((num_experts, hidden), dtype=torch.bfloat16)
        tensors[p + "mlp.shared_expert_gate.weight"] = torch.zeros((1, hidden), dtype=torch.bfloat16)
        add_ar(p + "mlp.shared_expert.gate_proj", hidden, inter)
        add_ar(p + "mlp.shared_expert.up_proj", hidden, inter)
        add_ar(p + "mlp.shared_expert.down_proj", inter, hidden)
        for e in range(num_experts):
            add_ar(f"{p}mlp.experts.{e}.gate_proj", hidden, inter)
            add_ar(f"{p}mlp.experts.{e}.up_proj", hidden, inter)
            add_ar(f"{p}mlp.experts.{e}.down_proj", inter, hidden)
        if lt == "linear_attention":
            add_ar(p + "linear_attn.in_proj_qkv", hidden, cdim)
            add_ar(p + "linear_attn.in_proj_z", hidden, vdim)
            add_ar(p + "linear_attn.in_proj_a", hidden, vh)
            add_ar(p + "linear_attn.in_proj_b", hidden, vh)
            tensors[p + "linear_attn.dt_bias"] = torch.zeros((vh,), dtype=torch.float32)
            tensors[p + "linear_attn.A_log"] = torch.zeros((vh,), dtype=torch.float32)
            tensors[p + "linear_attn.conv1d.weight"] = torch.zeros((cdim, 1, 4), dtype=torch.bfloat16)
            tensors[p + "linear_attn.norm.weight"] = torch.ones((lhd,), dtype=torch.bfloat16)
            add_ar(p + "linear_attn.out_proj", vdim, hidden)
        else:
            add_ar(p + "self_attn.q_proj", hidden, 2 * qdim)
            add_ar(p + "self_attn.k_proj", hidden, kvdim)
            add_ar(p + "self_attn.v_proj", hidden, kvdim)
            add_ar(p + "self_attn.o_proj", qdim, hidden)
            tensors[p + "self_attn.q_norm.weight"] = torch.zeros((ahd,), dtype=torch.bfloat16)
            tensors[p + "self_attn.k_norm.weight"] = torch.zeros((ahd,), dtype=torch.bfloat16)

    save_file(tensors, str(root / "model.safetensors"))
    return cfg


class TestAutoRoundUnpackParity(unittest.TestCase):
    def test_autoround_unpack_exact_bit_parity(self):
        torch.manual_seed(0)
        for k, n in ((2048, 512), (512, 2048), (2048, 32), (4096, 2048)):
            w_u4 = torch.randint(0, 16, (k, n), dtype=torch.int32)
            sc = (torch.rand((k // 128, n), dtype=torch.float32) * 0.05 + 1e-4)
            qw, qz, sc_bf = _pack_gptq_int4(w_u4, sc, zp_val=8)

            ref = _dequant_gptq_ref(qw, qz, sc_bf)
            u8, sc_out, qz_out = unpack_gptq_int4(qw, qz, sc_bf, zero_offset=1)
            got = _dequant_a16_packed(u8, sc_out, qz_out)
            np.testing.assert_allclose(got, ref, rtol=0.0, atol=0.0)

            exp_u8, exp_sc = q36.unpack_autoround_expert_w4(qw, qz, sc_bf, zero_offset=1)
            got_exp = _dequant_a16_packed(exp_u8, exp_sc, np.full_like(qz_out, 8))
            np.testing.assert_allclose(got_exp, ref, rtol=0.0, atol=0.0)

    def test_autoround_expert_rejects_asymmetric_qzeros(self):
        w_u4 = torch.randint(0, 16, (256, 64), dtype=torch.int32)
        sc = torch.ones((2, 64), dtype=torch.float32) * 0.02
        qw, qz, sc_bf = _pack_gptq_int4(w_u4, sc, zp_val=6)  # asymmetric zp=6
        with self.assertRaises(ValueError):
            q36.unpack_autoround_expert_w4(qw, qz, sc_bf, zero_offset=1)

    def test_fused_linear_specs_parity(self):
        torch.manual_seed(7)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            w1, z1, s1 = _pack_gptq_int4(torch.randint(0, 16, (256, 32)), torch.rand(2, 32) * 0.1, 8)
            w2, z2, s2 = _pack_gptq_int4(torch.randint(0, 16, (256, 32)), torch.rand(2, 32) * 0.1, 8)
            save_file(
                {"a.qweight": w1, "a.qzeros": z1, "a.scales": s1,
                 "b.qweight": w2, "b.qzeros": z2, "b.scales": s2},
                str(p / "model.safetensors"),
            )
            r = SafetensorsReader(p)
            qcfg = {"quant_method": "auto-round", "packing_format": "auto_round:auto_gptq"}
            spec_a = load_linear_spec(r, "a", qcfg)
            spec_b = load_linear_spec(r, "b", qcfg)
            fused = fuse_linear_specs([spec_a, spec_b])
            self.assertEqual(fused[0], "w4")
            got = _dequant_a16_packed(fused[1], fused[2], fused[3])
            ref = np.concatenate([_dequant_gptq_ref(w1, z1, s1), _dequant_gptq_ref(w2, z2, s2)], axis=0)
            np.testing.assert_allclose(got, ref, rtol=0.0, atol=0.0)


class TestEvenOddSplitKFA(unittest.TestCase):
    def test_window_table_alignment_and_headroom(self):
        wins = q36.DEFAULT_WINDOWS
        self.assertEqual(wins, tuple(sorted(set(wins))))
        self.assertEqual(wins[-1], 131072)
        for w in wins:
            self.assertEqual(w % 64, 0, f"window {w} must be multiple of 64")
        # Every standard benchmark prompt length gets >= 256 tokens headroom in its bucket
        for prompt_len in (1024, 2048, 4096, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 98304):
            bucket = next(w for w in wins if w >= prompt_len + 256)
            self.assertEqual(bucket, prompt_len + 256)

    def test_stage_windows_validation(self):
        self.assertEqual(q36.stage_windows(4352), (64, 256, 1280, 2304, 4352))
        with self.assertRaises(ValueError):
            q36.stage_windows(100)  # not divisible by 64

    def test_evenodd_splitk_lse_merge_exact_math(self):
        """Verify Even/Odd Split-K + 3-way FP32 online-softmax merge against dense causal attention."""
        rng = np.random.default_rng(42)
        W, qh, kvh, d = 256, 16, 2, 64
        rep = qh // kvh
        scale = 1.0 / math.sqrt(d)
        q = rng.normal(0.0, 0.5, size=(qh, d)).astype(np.float32)
        k_full = rng.normal(0.0, 0.5, size=(W, kvh, d)).astype(np.float32)
        v_full = rng.normal(0.0, 0.5, size=(W, kvh, d)).astype(np.float32)

        for pos in (0, 1, 2, 3, 63, 64, 65, 127, 128, 254, 255):
            # Zero tail beyond pos (matching runtime sliding-zero invariant)
            k = k_full.copy()
            v = v_full.copy()
            k[pos + 1 :] = 0.0
            v[pos + 1 :] = 0.0

            # Dense reference over [0..pos]
            ref = np.zeros((qh, d), dtype=np.float64)
            for h in range(qh):
                kv = h // rep
                s = (k[: pos + 1, kv, :].astype(np.float64) @ q[h].astype(np.float64)) * scale
                s -= s.max()
                p = np.exp(s)
                p /= p.sum()
                ref[h] = p @ v[: pos + 1, kv, :].astype(np.float64)

            # Even/Odd Split-K simulation: reshape [W, 2, d] -> [W/2, 4, d]
            k_eo = k.reshape(W // 2, 2 * kvh, d)  # heads 0,1 = even; heads 2,3 = odd
            v_eo = v.reshape(W // 2, 2 * kvh, d)
            full_pairs = (pos + 1) // 2
            is_even = (pos % 2) == 0
            mask_half = np.where(np.arange(W // 2) < full_pairs, 0.0, -10000.0).astype(np.float32)
            cur_mask = 0.0 if is_even else -10000.0

            o_eo = np.zeros((2, qh, d), dtype=np.float32)
            l_eo = np.zeros((2, qh, 1), dtype=np.float32)
            for parity in (0, 1):
                for h in range(qh):
                    kv_e = parity * kvh + (h // rep)
                    scores = (k_eo[:, kv_e, :] @ q[h]) * scale + mask_half
                    mx = scores.max()
                    ex = np.exp(scores - mx)
                    sm = ex.sum()
                    l_eo[parity, h, 0] = mx + np.log(sm)
                    o_eo[parity, h] = (ex / sm) @ v_eo[:, kv_e, :]

            # Current token branch
            k_cur = k[pos]  # [kvh, d]
            v_cur = v[pos]  # [kvh, d]
            q_g = q.reshape(kvh, rep, d)
            l_cur = ((q_g * k_cur[:, None, :]).sum(axis=2, keepdims=True) * scale).reshape(1, qh, 1) + cur_mask

            # 3-way FP32 merge
            l_all = np.concatenate([l_eo, l_cur], axis=0)  # [3, qh, 1]
            l_shift = l_all - l_all.max(axis=0, keepdims=True)
            w_all = np.exp(l_shift)
            w_all /= w_all.sum(axis=0, keepdims=True)
            eo_sum = (o_eo * w_all[:2]).sum(axis=0)
            cur_w = (v_cur[:, None, :] * w_all[2].reshape(kvh, rep, 1)).reshape(qh, d)
            got = eo_sum + cur_w

            self.assertTrue(np.all(np.isfinite(got)), f"NaN/Inf at pos={pos}")
            np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-5, err_msg=f"Mismatch at pos={pos}")


class TestShiftStageCoeffOrderAndManifest(unittest.TestCase):
    def test_batch_qk_norm_uses_local_kernel(self):
        # Both query and key must use the same local reduction as shift_head.
        for lowered in ('%q = "tpu.RMSNorm"() {}', '%q = "tpu.RMSNorm"() {ginfo = #tpu.lg}'):
            with self.assertRaisesRegex(ValueError, "Q/K"):
                q36._check_batch_qk_norm(lowered)
        q36._check_batch_qk_norm('\n'.join([
            '%x = "tpu.RMSNorm"() {}',
            '%q = "tpu.RMSNorm"() {ginfo = #tpu.lg}',
            '%k = "tpu.RMSNorm"() {ginfo = #tpu.lg}',
        ]))

    def test_batch_relinks_relocated_empty_coefficients(self):
        import struct
        from unittest.mock import Mock, patch

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "combined.bmodel"
            path.write_bytes(bytes(96))
            data = bytearray(32)
            net = Mock()
            net.ParameterLength.return_value = 2
            params = [Mock(), Mock()]
            net.Parameter.side_effect = params.__getitem__
            for i, param in enumerate(params):
                coeff = param.CoeffMem.return_value
                coeff.CheckCodeAsNumpy.return_value = np.arange(32, dtype=np.uint8)
                block = coeff.BinaryCoeff.return_value
                block.Start.return_value = 4096 + i * 8192
                block.Size.return_value = 8192 if not i else 0
                block._tab.Pos = i * 16
            with patch.object(q36, "_cb_header", return_value=(None, data, [net])):
                q36._cb_references(path, restore=True)
                self.assertEqual(struct.unpack_from("<QQ", path.read_bytes(), 80), (4096, 8192))
                block.Size.return_value = 1
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    q36._cb_references(path, restore=True)

    def test_batch_rejects_incompatible_base(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            (base / "config.json").write_text(json.dumps({"layer_types": ["linear_attention"] * 40}))
            for field, value in (("network_count", 204), ("lm_head_quantize", "int2"),
                                 ("windows", [64, 256]), ("capacity", 32768)):
                manifest = dict(network_count=101, windows=list(q36.DEFAULT_WINDOWS),
                                lm_head_quantize="bf16", capacity=131072, has_vit=True)
                manifest[field] = value
                (base / "model-manifest.json").write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "101"):
                    q36.extend_decode(base, base, base, "qwen36_lm_head", "invalid.bmodel")

    def test_batch_weight_digest_includes_page_padding(self):
        import hashlib
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "test.npz"
            np.savez(path, x=np.array([1, 2, 3], dtype=np.uint8))
            expected = hashlib.sha256(bytes([1, 2, 3]) + bytes(4093)).digest()
            self.assertEqual(q36._weight_signatures(path), {"x": (expected, 3)})

    def test_batch_lanes(self):
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "ckpt"
            _make_synthetic_qwen36_ckpt(ckpt, num_layers=8, num_experts=8, hidden=256, inter=128, vocab=256)
            for batch in (2, 4):
                for kind in ("gdn", "pre", "post", "fa"):
                    text = q36._batch_mlir(ckpt, Path(td), kind, batch, 64)
                    self.assertEqual(text.count('"top.Mlp"'), batch if kind in ("gdn", "post") else 0)
                    if kind == "gdn":
                        self.assertEqual(text.count('"top.RecurrentGatedDeltaRule"'), batch)
                    if kind == "fa":
                        self.assertIn("top.FAttentionLse", text)
                lm = q36.build_lm_head(ckpt, Path(td), only_mlir=True, batch=batch)
                lm_txt = lm.read_text()
                self.assertIn(f"qwen36_lm_head_b{batch}", lm_txt)
                self.assertIn("right_transpose = true", lm_txt)
            with self.assertRaises(ValueError):
                q36._batch_mlir(ckpt, Path(td), "gdn", 3, 64)

    def test_verify_shift_stage_expert_coeff_order(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            # Construct valid final.mlir with contiguous expert weights for layers [3, 4, 5, 6]
            lines = [
                'module @qwen36_shift_stage_0 attributes {module.coeff_addr = 4096 : i64, module.coeff_size = 1000000 : i64, module.weight_file = "w.npz"} {',
                "  func.func @subfunc_0() {",
            ]
            locs = []
            addr = 4096
            lid_i = 1
            for layer in (3, 4, 5, 6):
                for idx, (tag, sz) in enumerate([
                    ("1", 1024), ("2", 256), ("3", 128),
                    ("5", 1024), ("6", 256), ("7", 128),
                    ("9", 1024), ("10", 256), ("11", 128),
                ]):
                    name = f"L{layer:02d}.exp_s0_w{tag}"
                    lines.append(
                        f'      %{lid_i} = "top.Weight"() {{path = "tpu.Mlp.{tag}"}} : () -> tensor<8x16xui8, {addr} : i64> loc(#loc{lid_i})'
                    )
                    locs.append(f'#loc{lid_i} = loc("{name}")')
                    addr += sz
                    lid_i += 1
            lines.append("  }\n}")
            good = p / "good_final.mlir"
            good.write_text("\n".join(lines + locs) + "\n")
            verify_shift_stage_expert_coeff_order(good, [3, 4, 5, 6])

            # Wrong layer order must fail
            with self.assertRaises((ValueError, RuntimeError, AssertionError)):
                verify_shift_stage_expert_coeff_order(good, [4, 3, 5, 6])

    def test_verify_zero_host_mem(self):
        q36.verify_zero_host_mem("device mem size: 100\nhost mem size: 0 (weight: 0, runtime: 0)\n")
        with self.assertRaises(RuntimeError):
            q36.verify_zero_host_mem("device mem size: 100\nhost mem size: 4096 (weight: 0, runtime: 4096)\n")

    def test_inventory_manifest_and_converter_validation(self):
        cfg = {
            "model_type": "qwen3_5_moe",
            "text_config": {
                "hidden_size": 2048,
                "layer_types": ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(40)],
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "vocab_size": 248320,
            },
            "vision_config": {"patch_size": 16, "spatial_merge_size": 2},
        }
        names_vl = q36.expected_network_names(cfg, include_vit=True)
        names_llm = q36.expected_network_names(cfg, include_vit=False)
        self.assertEqual(len(names_vl), 101)
        self.assertEqual(len(names_llm), 100)
        self.assertIn("vit", names_vl)
        self.assertNotIn("vit", names_llm)

        mf = q36.build_manifest(cfg, "qwen36.bmodel", 131072, q36.DEFAULT_WINDOWS)
        self.assertEqual(mf["lm_head_quantize"], "bf16")
        self.assertEqual(mf["embed_layout"], "cpu_bf16")
        self.assertEqual(mf["embed_file"], "embed_bf16.bin")
        self.assertEqual(mf["indexer"], "qwen36-moe-fused4")
        self.assertTrue(mf["split_k_fa"])
        self.assertEqual(mf["split_k_mode"], "even_odd_lse")
        self.assertEqual(mf["network_count"], 101)
        self.assertEqual(mf["windows"], list(q36.DEFAULT_WINDOWS))

        cfg_ns = SimpleNamespace(
            text_config=SimpleNamespace(layer_types=cfg["text_config"]["layer_types"]),
            vision_config=SimpleNamespace(patch_size=16, spatial_merge_size=2),
        )
        ok_args = SimpleNamespace(
            chip="cv84x6", dynamic=False, batch=1, num_device=1,
            seq_length=131072, llm_only=False, max_shape=[768, 768],
        )
        q36.Qwen3_6MoeFused4CoreConverter(ok_args, cfg_ns).validate()

        for bad_kw in (
            {"chip": "bm1684x"},
            {"dynamic": True},
            {"batch": 2},
            {"num_device": 2},
            {"seq_length": 100},
            {"max_shape": [700, 700]},
        ):
            bad = SimpleNamespace(**{**vars(ok_args), **bad_kw})
            with self.assertRaises(ValueError):
                q36.Qwen3_6MoeFused4CoreConverter(bad, cfg_ns).validate()

    @unittest.skipUnless(_has_tpu_mlir(), "requires tpu_mlir runtime")
    def test_only_mlir_emission_synthetic_autoround(self):
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "ckpt"
            out = Path(td) / "out"
            _make_synthetic_qwen36_ckpt(ckpt, num_layers=8, num_experts=8, hidden=256, inter=128, vocab=256)

            mlirs_head = q36.build_shift_head(ckpt, out, prefill_lens=(4,), only_mlir=True)
            mlirs_s0 = q36.build_shift_stage(0, ckpt, out, windows=(64,), prefill_lens=(4,), only_mlir=True)
            mlirs_tail = q36.build_shift_tail(ckpt, out, windows=(64,), prefill_lens=(4,), only_mlir=True)
            lm_mlir = q36.build_lm_head(ckpt, out, quantize="W8BF16", only_mlir=True)

            self.assertTrue(mlirs_head and mlirs_s0 and mlirs_tail and lm_mlir.is_file())
            s0_txt = mlirs_s0[0].read_text()
            self.assertIn("top.FAttentionLse", s0_txt)
            self.assertIn("top.A16MatMul", s0_txt)
            self.assertIn("top.Mlp", s0_txt)
            q_txt = (out / "shift_stage_0" / "q.txt").read_text()
            self.assertIn("L03.router BF16", q_txt)
            self.assertIn("L03.shared_gate BF16", q_txt)
            self.assertIn("L03.lse_sm F32", q_txt)

    @unittest.skipUnless(_has_tpu_mlir(), "requires tpu_mlir runtime")
    def test_llm_convert_dry_run_opt_in_dispatch(self):
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "ckpt"
            _make_synthetic_qwen36_ckpt(ckpt, num_layers=4, num_experts=4, hidden=256, inter=128, vocab=256)
            runner = (
                "import runpy, sys; "
                f"sys.path.insert(0, {str(_PY_ROOT)!r}); "
                "sys.argv = sys.argv[1:]; "
                f"runpy.run_path({str(_PY_ROOT / 'tools/llm_convert.py')!r}, run_name='__main__')"
            )
            base_argv = [
                str(_PY_ROOT / "tools/llm_convert.py"),
                "-m", str(ckpt), "-s", "4352", "-c", "cv84x6", "-q", "w4bf16",
                "--llm_only", "--dry_run",
            ]
            out_fused = subprocess.check_output(
                [sys.executable, "-c", runner, *base_argv, "--fused4"], text=True,
            )
            self.assertIn("llm.Qwen3_6MoeFused4Core.Qwen3_6MoeFused4CoreConverter", out_fused)
            out_orig = subprocess.check_output(
                [sys.executable, "-c", runner, *base_argv], text=True,
            )
            self.assertIn("llm.Qwen3_5Converter.Qwen3_5Converter", out_orig)


if __name__ == "__main__":
    unittest.main()
