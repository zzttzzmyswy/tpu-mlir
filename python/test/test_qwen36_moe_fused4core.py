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
            for batch in range(2, 9):
                for kind in ("gdn", "pre", "post", "fa"):
                    text = q36._batch_mlir(ckpt, Path(td), kind, batch, 64)
                    self.assertEqual(text.count('"top.Mlp"'), batch if kind in ("gdn", "post") else 0)
                    if kind == "gdn":
                        self.assertEqual(text.count('"top.RecurrentGatedDeltaRule"'), batch)
                    if kind == "fa":
                        self.assertIn("top.FAttentionLse", text)
                    if kind == "pre" and batch > 4:
                        extra = q36._batch_mlir(ckpt, Path(td), kind, batch, packed_current=True)
                        self.assertEqual(extra.count('"top.Slice"'), text.count('"top.Slice"'))
                        ret = next(line for line in extra.splitlines() if 'return ' in line)
                        self.assertEqual(ret.count("tensor<"), 4 + 2*batch)
                lm = q36.build_lm_head(ckpt, Path(td), only_mlir=True, batch=batch)
                lm_txt = lm.read_text()
                self.assertIn(f"qwen36_lm_head_b{batch}", lm_txt)
                self.assertIn("right_transpose = true", lm_txt)
            with self.assertRaises(ValueError):
                q36._batch_mlir(ckpt, Path(td), "gdn", 9, 64)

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


class TestLosslessUpgrade(unittest.TestCase):
    def test_prefill_projection_contract(self):
        from llm import Qwen3_6MoeUpgrade as upgrade
        def op(result, source, k, n):
            return (
                f'      %{result} = "tpu.A16MatMul"(%{source}, %2, %3, %0, %0) '
                '{dq_type = "NONE", multicore = true, q_group_size = 128 : i64, '
                'sign = true, w_transpose = true, weight_bits = 4 : i64} : '
                f'(tensor<1x512x{k}xbf16, 32 : i64>, tensor<{n}x{k//2}xui8, 64 : i64>, '
                f'tensor<16x{n//16}x{k//64}xbf16, 96 : i64>, none, none) -> '
                f'tensor<1x512x{n}xbf16, 128 : i64> loc(#loc1)'
            )

        text = op(10, 1, 2048, 9216)
        self.assertEqual(upgrade._prefill_dense(text, 3, "pre", 256), text)
        out = upgrade._prefill_dense(text, 3, "pre", 512)
        self.assertEqual(out.count('name = "dense_pf"'), 4)
        self.assertNotIn("A16MatMul", out)
        for bad in (text.replace("128 : i64", "64 : i64"), text.replace("4 : i64}", "8 : i64}"),
                    text.replace("true", "false"), text.replace("none, none", "none, tensor<1xbf16>"),
                    text.replace("9216x", "12288x"), text.replace("%0, %0", "%0, %1")):
            with self.assertRaises(ValueError):
                upgrade._prefill_dense(bad, 3, "pre", 512)

        mid = "\n".join([
            op(10, 1, 4096, 2048), op(11, 4, 2048, 1024),
            '%12 = "tpu.Slice"(%11) {offset = [0, 0, 0], ends = [1, 512, 512], steps = [1, 1, 1]}',
            '%13 = "tpu.Group"(%12, %11) ({',
            '  %20 = "tpu.Load"(%12)',
            '  %21 = "tpu.Load"(%11)',
            '  %22 = "tpu.Active"(%20) {mode = #tpu<active_mode SILU>}',
            '  %23 = "tpu.Slice"(%21) {offset = [0, 0, 512], ends = [1, 512, 1024], steps = [1, 1, 1]}',
            '  %24 = "tpu.Mul"(%22, %23) {do_relu = false}',
            '  %25 = "tpu.Store"(%24, %0)',
            '  "tpu.Yield"(%25)', '})', op(14, 13, 512, 2048),
        ])
        out = upgrade._prefill_dense(mid, 0, "mid", 512)
        self.assertEqual(out.count('name = "shared_pf"'), 4)
        self.assertEqual(out.count('name = "dense_pf"'), 4)
        self.assertIn('%14 = "tpu.CoreParallel"(%4, %2, %3, %2, %3)', out)
        for bad in (mid.replace("SILU", "GELU"), mid.replace("0, 0, 512", "0, 0, 128"),
                    mid.replace("(%20)", "(%21)"), mid.replace("tpu.Mul", "tpu.Add"),
                    mid.replace("(%25)", "(%22)"), mid.replace("false", "true")):
            with self.assertRaises(ValueError):
                upgrade._prefill_dense(bad, 0, "mid", 512)

    def test_read_only_volume_stays_read_only(self):
        from llm import Qwen3_6MoeUpgrade as upgrade
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / "stock", Path(d) / "copy"
            src.write_bytes(b"v1")
            src.chmod(0o444)
            upgrade._private_copy(src, dst)
            self.assertFalse(src.samefile(dst))
            self.assertEqual(dst.stat().st_mode & 0o777, 0o600)
            dst.write_bytes(b"v2")
            self.assertEqual(src.read_bytes(), b"v1")
            self.assertEqual(src.stat().st_mode & 0o777, 0o444)

    def test_base_invariants(self):
        from llm import Qwen3_6MoeUpgrade as upgrade
        dims = dict(num_experts=256, num_experts_per_tok=8, hidden_size=2048,
                    moe_intermediate_size=512, vocab_size=248320)
        manifest = dict(dims, model="model.bmodel", schema="qwen36-moe-fused4-v1",
                        indexer="qwen36-moe-fused4", capacity=131072, windows=list(q36.DEFAULT_WINDOWS),
                        network_count=204, decode_batches=[2, 4], prefill_lens=list(q36.DEFAULT_PREFILL_LENS),
                        gdn_lens=[4, 16, 64, 256, 512], gdn_chunk_size=32,
                        embed_file="embed_bf16.bin", embed_layout="cpu_bf16", lm_head_quantize="bf16",
                        has_vit=True, vit_static=True, vit_buckets=[256, 576, 768, 1024, 1536, 2304],
                        lm_head_argmax=True, batched_prefill=True, split_k_mode="even_odd_lse")
        text = dict(dims, num_attention_heads=16, num_key_value_heads=2, head_dim=256,
                    linear_num_key_heads=16, linear_num_value_heads=32, linear_key_head_dim=128,
                    linear_value_head_dim=128, linear_conv_kernel_dim=4,
                    layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 10)
        cfg = dict(text_config=text)
        upgrade._check_base(manifest, cfg)
        for key, value in [("model", "../wrong.bmodel"), ("decode_batches", [2, 3, 4]),
                           ("num_experts_per_tok", 6), ("lm_head_quantize", "w8bf16"),
                           ("embed_layout", "cpu_w8"), ("has_vit", False), ("windows", [64]),
                           ("gdn_chunk_size", 64), ("gdn_lens", [64, 256])]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                upgrade._check_base({**manifest, key: value}, cfg)
        for key, value in [("layer_types", text["layer_types"][4:]), ("head_dim", 128),
                           ("linear_num_key_heads", 32), ("linear_value_head_dim", 64)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                upgrade._check_base(manifest, dict(text_config={**text, key: value}))

    def test_mask_buckets(self):
        from llm import Qwen3_6MoeUpgrade as upgrade
        configs = upgrade.mask_configs()
        self.assertEqual(len(configs), len(set(configs)))
        base = {(m, k) for m, k in q36.default_fa_mask_configs() if m >= 64 or k <= 4160 * m}
        self.assertLessEqual(base, set(configs))
        self.assertEqual(len(configs) - len(base), 34)
        for length in range(18432, 131072, 2048):
            m = 256 if length <= 32768 else 128 if length <= 65536 else 64
            selected = min(k for query, k in configs if query == m and k >= length)
            self.assertLessEqual(selected - length, 2304 if m == 64 else 256)
        self.assertEqual(max(m*k for m, k in configs), max(m*k for m, k in base))
        for m, k in set(configs) - base:
            self.assertIn(m, (64, 128, 256))
            self.assertEqual(k % 2048, 0)
            limit = min(w for w in q36.DEFAULT_WINDOWS if w >= k)
            self.assertIn((m, limit), base)
            self.assertEqual(m, max(q for q, length in base if length == limit))

    def test_causal_four_core_coverage(self):
        from llm import Qwen3_6MoeUpgrade as upgrade
        for m, k in q36.DEFAULT_FA_CAUSAL_CONFIGS:
            tile = min(64, m)
            per_group = 4 if m <= 64 else 8
            assigned = set()
            for core in range(4):
                traffic = tile * tile * 4  # A single FP32 mask load.
                for group in range(1 if m <= 64 else 2):
                    first = 0 if m <= 64 else (core if not group else 3 - core) * tile
                    head = core * 4 if m <= 64 else group * 8
                    for start in range(first, m, 4 * tile):
                        end = k - m + start + tile
                        self.assertEqual(end % tile, 0)
                        self.assertLessEqual(end, k)
                        traffic += 2 * 256 * (tile * per_group + 2 * end)
                        for j in range(per_group):
                            self.assertNotIn((start, head+j), assigned)
                            assigned.add((start, head+j))
                self.assertEqual(traffic, upgrade._causal_traffic(m, k))
            self.assertEqual(assigned, {(start, head) for start in range(0, m, tile)
                                        for head in range(16)})

    def test_routed_requires_all_zero_points(self):
        from unittest.mock import patch
        from llm import Qwen3_6MoeUpgrade as upgrade
        length = 1 << 20
        data = np.full(length, 0x88, dtype=np.uint8)
        other = data.copy()
        other[-1] = 0x89
        labels = [(b"tpu.Mlp.%d" % i, 0, length) for i in (3, 7, 11)]

        def owner(model, name):
            layers = 3 if name == upgrade.HEAD else 1 if name == upgrade.TAIL else 4
            return (model if name == "qwen36_shift_stage_8" else data), labels * layers

        with patch.object(q36, "_cb_owner", side_effect=owner):
            upgrade._check_zero_points(data)
            for malformed in (other, data[:-1]):
                with self.assertRaisesRegex(ValueError, "zero points"):
                    upgrade._check_zero_points(malformed)
        with patch.object(q36, "_cb_owner", return_value=(data, labels)):
            with self.assertRaisesRegex(ValueError, "zero points"):
                upgrade._check_zero_points(data)

    def test_routed_rewrite_retains_banks_and_lane_order(self):
        from llm import Qwen3_6MoeUpgrade as upgrade
        args = [f"%{i}" if i not in (4, 8, 12, 14) else "%99" for i in range(15)]
        types = ["none" if v == "%99" else "tensor<1xbf16>" for v in args]
        attrs = ("is_expert = true, multicore = true, num_expert = 256 : i64, "
                 "num_expert_per_tok = 8 : i64, q_group_size = 128 : i64, quantized = true, "
                 "w_transpose_down = false, w_transpose_gate = true, w_transpose_up = true, "
                 "weight_bits = 4 : i64")
        line = ('      %32 = "tpu.Mlp"(' + ", ".join(args) + ") {" + attrs + "} : (" +
                ", ".join(types) + ") -> tensor<1x8x2048xbf16> loc(#loc1)")
        parallel = upgrade._routed_parallel(line + "\n" + line.replace("%32 =", "%33 ="))
        self.assertEqual(parallel.count('"tpu.CoreParallel"'), 2)
        self.assertEqual(parallel.count('name = "route_decode"'), 8)
        bank = ", ".join(v for v in args if v != "%99")
        self.assertEqual(parallel.count('"tpu.Custom"(' + bank + ", %99)"), 8)
        for i in range(2):
            self.assertIn(f'"tpu.Yield"(%mlp{i}_0)', parallel)
        for bad in ("", line.replace("128 :", "32 :"), line.replace("%99", "%3", 1),
                    line.replace("none,", "tensor<1xf32>,", 1), line.replace("true", "false")):
            with self.assertRaises(ValueError):
                upgrade._routed_parallel(bad)

    def test_gdn_static_io_and_cores(self):
        from llm import Qwen3_6MoeUpgrade as upgrade
        for length in (64, 256, 512, 1024, 2048):
            text = upgrade._gdn_mlir(length)
            self.assertEqual(text.count('"top.Input"'), 10)
            self.assertIn(f"1x{length}x32x128xbf16", text)
            self.assertIn("1x32x128x128xbf16", text)
            self.assertIn("4x1x32x32xbf16", text)
            call, = [line for line in text.splitlines() if '"tpu.Custom"' in line]
            call = call.replace("%ret", "%11").replace("%none", "%0")
            parallel = upgrade._custom_parallel(call, "gdn_recur", 10, 2)
            self.assertEqual(parallel.count('"tpu.Custom"'), 4)
            self.assertIn('size = 4 : i64', parallel)
            self.assertIn('"tpu.Yield"(%run0#0, %run0#1)', parallel)
            for bad in ("", call + "\n" + call, call.replace("%r0, ", ""),
                        call.replace("gdn_recur", "other"), call.replace(":2 =", ":1 =")):
                with self.assertRaises(ValueError):
                    upgrade._custom_parallel(bad, "gdn_recur", 10, 2)
        for length in (4, 16, 32, 65, 4096):
            with self.assertRaises(ValueError):
                upgrade._gdn_mlir(length)

    def test_bf16_lm_projection_and_first_argmax(self):
        from llm import Qwen3_6MoeUpgrade as upgrade
        labels = [f"lm_p{i}" for i in range(4)] + ["lm_am", "lm_am"]
        attrs = ("right_transpose = true, left_transpose = false, "
                 "output_transpose = false, do_relu = false")
        for batch in range(1, 9):
            def row(shape, addr):
                return f"tensor<{batch}x{shape}, {addr} : i64>"
            logits = [row("62080xbf16", 10+i) for i in range(4)]
            values, indices = row("4xf32", 14), row("4xi32", 15)
            hidden = row("2048xbf16", 1)
            lines = [json.dumps(labels), '"tpu.RMSNorm"()', '"tpu.Reshape"()']
            for i in range(4):
                weight = f"tensor<62080x2048xbf16, {2+i} : i64>"
                lines.append(f'      %{8+i} = "tpu.MatMul"(%7, %{2+i}, %0, %0, %0) '
                             f'{{{attrs}}} : ({hidden}, {weight}) -> {logits[i]}')
            tail = (4 * ["Reshape"] + ["Group"] + 4 * ["Load"] +
                    ["Concat", "Cast", "Store", "Yield"])
            lines.extend(f'"tpu.{op}"()' for op in tail)
            lines += [
                '      %indices, %values = "tpu.Arg"(%16) '
                '{axis = 2 : i64, mode = "ArgMax", select_last_index = false} '
                f': ({row("4x62080xf32", 9)}) -> ({indices}, {values})',
                '      return %8, %9, %10, %11, %values, %indices : ' +
                ', '.join(logits + [values, indices]),
            ]
            text = "\n".join(lines)
            result = upgrade._parallel_lm(text)
            self.assertIn('"tpu.RMSNorm"', result)
            self.assertEqual(result.count('name = "lm_chunk"'), 4)
            self.assertIn("return %8#0, %8#1, %8#2, %8#3, %8#4, %8#5", result)
            self.assertIn('"lm_am_value", "lm_am_index"', result)
            for old, new in [
                ('"ArgMax"', '"ArgMin"'), ("axis = 2", "axis = 1"),
                ("select_last_index = false", "select_last_index = true"),
                ("%7, %3", "%7, %2"), ("right_transpose = true", "right_transpose = false"),
                ("2048xbf16", "2048xf16"), ("62080xbf16", "62080xi8"),
                ("4xf32", "4xbf16"), ("4xi32", "4xi64"),
                ("%values, %indices", "%indices, %values"),
            ]:
                with self.subTest(batch=batch, field=old), self.assertRaises(ValueError):
                    upgrade._parallel_lm(text.replace(old, new))

    def test_expert_view_offsets_and_sizes(self):
        from llm import Qwen3_6MoeUpgrade as upgrade
        banks = [(10, 0, 4), (2, 4, 4), (5, 8, 128), (9, 137, 128),
                 (1, 266, 128), (6, 395, 4)]
        layout = [(f"tpu.Mlp.{idx}".encode(), (base + off) << 20, size << 20)
                  for base in (1, 413) for idx, off, size in banks]
        end = 812 << 20
        upgrade._check_expert_layout(layout, end, "test", 2)
        with self.assertRaises(ValueError):
            upgrade._check_expert_layout(layout, end - 1, "test", 2)
        for i, (k, off, size) in enumerate(layout):
            for span in [(k, off + 4096, size), (k, off, size - 1), (b"other", off, size)]:
                with self.assertRaises(ValueError):
                    upgrade._check_expert_layout(layout[:i] + [span] + layout[i+1:], end, "test", 2)

    def test_completed_kv_pages(self):
        from llm import Qwen3_6MoeUpgrade as upgrade
        from unittest.mock import patch

        windows = list(upgrade.q.DEFAULT_WINDOWS)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "Split-K page boundaries"):
                upgrade.kv_graphs(Path(tmp), {"windows": windows[:-1]}, {})
            # Each new window must have room for the whole packed prefix
            # before consuming even its very first input token.
            expected = (0, 0, 0, 0, 0, 0, 2, 3, 4, 6, 8, 12, 16, 24)
            self.assertEqual(len(windows), len(expected))
            for prev, count in zip([0]+windows, expected):
                self.assertEqual(count, prev // 4096 if prev >= 8192 else 0)
            with patch.object(upgrade, "_custom_stage", side_effect=RuntimeError("stop")) as build:
                with self.assertRaisesRegex(RuntimeError, "stop"):
                    upgrade.kv_graphs(Path(tmp), {"windows": windows}, {})
            _, name, mlir, kernel, inputs, outputs, _ = build.call_args.args
            self.assertEqual((name, kernel, inputs, outputs), ("qwen36_kv_pack", "kv_pack", 4, 4))
            self.assertIn("tensor<1x4096x512xbf16>", mlir)

    def test_row_gather_stages(self):
        from unittest.mock import Mock, patch
        from llm import Qwen3_6MoeUpgrade as upgrade
        name = "qwen36_pf_row_gather"
        net = Mock()
        rows = [128, 256, 384, 512, 768, *range(1024, 8193, 512)]
        net.ParameterLength.return_value = len(rows)
        net.Parameter.side_effect = lambda i: rows[i]
        manifest = {}
        with (patch.object(q36, "build_pf_row_gather", return_value="rows") as build,
              patch.object(upgrade, "_inventory", return_value={name: net}),
              patch.object(upgrade, "_key", return_value=None),
              patch.object(upgrade, "_io") as io, patch.object(upgrade, "compile_profile")):
            io.side_effect = lambda r: [(8, [2048, 2048]), (6, [r]), (8, [r, 2048])]
            paths, profiles = upgrade.row_graphs("checkpoint", Path("work"), manifest)
            self.assertEqual(paths, ["rows"])
            self.assertEqual(len(profiles), len(rows))
            self.assertEqual(manifest["pf_row_gather_lens"], rows)
            build.assert_called_once_with("checkpoint", Path("work"), lens=rows, src_rows=2048)
            io.side_effect = lambda r: [(8, [2048, 2048]), (6, [r]), (8, [min(4096, r), 2048])]
            with self.assertRaisesRegex(ValueError, "layout at 4608"):
                upgrade.row_graphs("checkpoint", Path("work"), manifest)
            net.ParameterLength.return_value = 4
            with self.assertRaisesRegex(ValueError, "Missing"):
                upgrade.row_graphs("checkpoint", Path("work"), manifest)

    def test_expert_stage_layout(self):
        from llm import Qwen3_6MoeUpgrade as upgrade
        for width in (1, 2, 4, 8, 12):
            sizes = upgrade._expert_lengths(width)
            self.assertEqual(sizes, sorted(set(sizes)))
            self.assertEqual([n for n in sizes if n < 16], [1, 2, 4, 8, 12] if width >= 4 else [])
            self.assertEqual([n for n in sizes if 16 <= n <= 256], list(range(16, 257, 16)))
            original = [16, 32, 64, 128, 256] + ([512, 1024] if width == 1 else [])
            self.assertLessEqual(set(original), set(sizes))
            self.assertEqual(sizes[-1], 1024 // min(width, 4))
            self.assertLessEqual(2 + 2 * width, 26)
        for width in (0, 3, 6):
            with self.assertRaises(ValueError):
                upgrade._expert_lengths(width)

    def test_fused_expert_io_and_cores(self):
        from llm import Qwen3_6MoeUpgrade as upgrade
        for count in (1, 2, 4, 8, 12):
            for m in upgrade._expert_lengths(count):
                text = upgrade._expert_mlir("test", count, m)
                self.assertEqual(text.count('"top.Input"'), 1 + 2 * count)
                self.assertIn("tensor<517x512x1024xui8>", text)
                self.assertIn("tensor<25281x8192xbf16>", text)
                self.assertIn(f"tensor<{count}x{m}x2048xbf16>", text)
                self.assertIn('loc("down0")' if count == 1 else 'loc("y_all")', text)
                call, = [line for line in text.splitlines() if '"tpu.Custom"' in line]
                call = call.replace("%ret", "%50").replace("%none", "%0")
                parallel = upgrade._custom_parallel(call, "moe_pf", 1 + 2 * count, 1)
                self.assertEqual(parallel.count('"tpu.Custom"'), 4)
                self.assertIn('"tpu.Yield"(%run0) : (tensor<', parallel)
                for n, k in [(2 * count, 1), (2 * count + 1, 2)]:
                    with self.assertRaises(ValueError):
                        upgrade._custom_parallel(call, "moe_pf", n, k)
        for width, rows in [(1, 0), (2, 528), (3, 32), (4, 17), (6, 16)]:
            with self.assertRaises(ValueError):
                upgrade._expert_mlir("test", width, rows)

    def test_fp32_cur_lse_per_row(self):
        from llm import Qwen3_6MoeUpgrade as upgrade
        lines = [f'%{i} = "tpu.Add"() : () -> tensor<1x16xf32> loc(#loc{i})\n'
                 f'#loc{i} = loc("row{i}.cur_lse_1")' for i in range(4)]
        text = "\n".join(lines)
        upgrade._check_cur_lse(text, 4)
        for invalid in ("\n".join(lines[:-1]), text.replace("xf32", "xbf16", 1)):
            with self.assertRaises(ValueError):
                upgrade._check_cur_lse(invalid, 4)

    def test_split_only_local_gdn_norm(self):
        orig = {"subfunc_0": {
            "GroupLayer": [{"func_start_idx": 0, "locs": ["keep"], "index": 0},
                           {"func_start_idx": 2, "locs": ["L00.gdn_norm", "mul"], "index": 2}],
            "GlobalLayer": [{"func_idx": 1, "loc": "before", "index": 1},
                            {"func_idx": 4, "loc": "after", "index": 3}]}}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cache.json"
            path.write_text(json.dumps(orig))
            self.assertTrue(q36._global_gdn(path))
            data = json.loads(path.read_text())["subfunc_0"]
            self.assertEqual(data["GroupLayer"], orig["subfunc_0"]["GroupLayer"][:1])
            self.assertEqual([g["loc"] for g in data["GlobalLayer"]], ["before", "L00.gdn_norm", "mul", "after"])
            self.assertEqual([(g["index"], g["func_idx"]) for g in data["GlobalLayer"]],
                             [(i, i) for i in range(1, 5)])
            self.assertFalse(q36._global_gdn(path))

    def test_segment_archive_includes_pre_only_for_merged_widths(self):
        from llm import Qwen3_6MoeUpgrade as upgrade
        from unittest.mock import Mock, patch

        class ArchiveReady(Exception):
            pass

        def weights(kind):
            def add(wd, meta, lines, reader, layer, *args):
                wd[f"{kind}{layer}"] = np.array([layer], dtype=np.int32)
            return add

        importer = Mock(side_effect=ArchiveReady)
        mlir = (None, None, None, None, importer, SimpleNamespace(LLM_QUANTIZED=1))
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(q36, "_mlir_env", return_value=mlir), \
                patch.object(q36, "SafetensorsReader"), \
                patch.object(q36, "_add_lin_layer_weights", side_effect=weights("lin")), \
                patch.object(q36, "_add_attn_pre_weights", side_effect=weights("pre")):
            root = Path(tmp)
            (root / "config.json").write_text("{}")
            for width in (2, 4, 5, 8):
                with self.assertRaises(ArchiveReady):
                    upgrade.segment_graphs(root, None, {}, root, root, width, {})
                path = root / f"qwen36_cb_segment_0_b{width}" / "w.npz"
                with np.load(path, allow_pickle=False) as saved:
                    expected = ["lin0", "lin1", "lin2"]
                    if width <= 4:
                        expected.append("pre3")
                    self.assertEqual(saved.files, expected)
                    for key in expected:
                        self.assertEqual(int(saved[key][0]), int(key[-1]))

    def test_combined_segment_uses_all_tags_and_preserves_state_views(self):
        from llm import Qwen3_6MoeUpgrade as upgrade
        for width in range(2, 9):
            for stage in (0, 1):
                inputs, outputs = upgrade._segment_layout(width, stage)
                self.assertEqual(inputs[0], [1, width * (5 if stage else 1), 2048])
                self.assertEqual(inputs[1:1+2*width],
                                 [[3, 4, 8192], [3, 32, 128, 128]] * width)
                self.assertLessEqual(len(inputs) + len(outputs), 26)
                if width <= 4:
                    self.assertEqual(inputs[-2:], [[1, width, 1, 64]] * 2)
                    self.assertEqual(outputs[1+width:], [[1, width, 16, 256], [1, width, 4096]] +
                                     [[1, 1, 2, 256]] * (2 * width))
                else:
                    self.assertEqual(len(inputs) + len(outputs), 2 + 3 * width)
                if width in (4, 8):
                    self.assertEqual(len(inputs) + len(outputs), 26)
            addresses = [(4 + slot) << 40 for slot in range(width)]
            base = [f'"top.Input" tensor<3x32x128x128xbf16, {a}>' for a in addresses]
            states = [f'"tpu.RecurrentGatedDeltaRule" tensor<1x32x128x128xbf16, {a + (i << 20)}>'
                      for i in range(3) for a in addresses]
            upgrade._check_segment_states("\n".join(base + states), width)
            for bad in (states[1:], states[::-1], [states[1], *states[1:]]):
                with self.assertRaises(ValueError):
                    upgrade._check_segment_states("\n".join(base + bad), width)

    def test_combined_segment_keeps_only_qk_local(self):
        layers = [["state", "L00.gdn_norm"], ["L03.q_norm", "rope"], ["L03.k_norm"], ["slice"]]
        groups = [dict(index=i, func_start_idx=sum(map(len, layers[:i])), locs=names)
                  for i, names in enumerate(layers)]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cache.json"
            path.write_text(json.dumps({"subfunc_0": {"GroupLayer": groups, "GlobalLayer": []}}))
            self.assertTrue(q36._global_gdn(path, keep_only_qk=True))
            result = json.loads(path.read_text())["subfunc_0"]
            self.assertEqual([g["locs"] for g in result["GroupLayer"]], layers[1:3])
            self.assertEqual([g["func_idx"] for g in result["GlobalLayer"]], [0, 1, 5])
            self.assertFalse(q36._global_gdn(path, keep_only_qk=True))

    def test_compiler_profile_fails_on_idle_core(self):
        from llm import Qwen3_6MoeUpgrade as upgrade
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            summary = "TCYC : 10. (bdc_cycle:3, gdma_cycle:4)\nS2L:5 L2S:6 S2S:7 L2L:8\n"
            for i in range(4):
                (root / f"compiler_profile_{i}.txt").write_text(f"|e:{9-i}|t:3\n" + summary)
            result = upgrade.compile_profile(root)
            self.assertEqual([r["end"] for r in result], [10, 9, 8, 7])
            self.assertEqual(result[0]["s2s"], 7)
            (root / "compiler_profile_3.txt").write_text("|e:-1|t:0\n" + summary)
            with self.assertRaises(ValueError):
                upgrade.compile_profile(root)


if __name__ == "__main__":
    unittest.main()
