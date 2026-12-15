"""Unit tests for MiniCPM-V-4.7-35B-A3B 4-core static fused CV84X6 compiler."""
import importlib.util
import json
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

from llm import MiniCPMV4_7Fused4Core as mc47


def _load_llm_convert():
    injected = []
    for name, attrs in (("pymlir", {}), ("utils", {}), ("utils.tpu_info", {"normalize_chip": lambda c: c})):
        if name not in sys.modules:
            try:
                __import__(name)
            except ModuleNotFoundError:
                m = types.ModuleType(name)
                for k, v in attrs.items():
                    setattr(m, k, v)
                sys.modules[name] = m
                injected.append(name)
    try:
        spec = importlib.util.spec_from_file_location("llm_convert_under_test", _PY_ROOT / "tools/llm_convert.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for name in injected:
            sys.modules.pop(name, None)


def _make_mini_config(num_layers=8, num_experts=16, hidden=256, inter=128,
                      vocab=248144, vit_depth=4, vit_hidden=128, vit_heads=4,
                      vit_inter=256, insert_layer_id=1):
    layer_types = [
        "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
        for i in range(num_layers)
    ]
    return {
        "model_type": "minicpmv4_7",
        "version": 4.7,
        "merge_kernel_size": [2, 2],
        "merger_times": 1,
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": hidden,
            "num_hidden_layers": num_layers,
            "layer_types": layer_types,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4,
            "num_experts": num_experts,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": inter,
            "shared_expert_intermediate_size": inter,
            "rms_norm_eps": 1e-6,
            "vocab_size": vocab,
            "rope_parameters": {
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25,
                "mrope_section": [3, 3, 2],
                "mrope_interleaved": True,
            },
        },
        "vision_config": {
            "hidden_size": vit_hidden,
            "intermediate_size": vit_inter,
            "window_hidden_size": vit_hidden * 4,
            "window_intermediate_size": vit_inter * 4,
            "num_attention_heads": vit_heads,
            "num_hidden_layers": vit_depth,
            "patch_size": 14,
            "image_size": 980,
            "layer_norm_eps": 1e-6,
            "insert_layer_id": insert_layer_id,
            "window_kernel_size": [2, 2],
            "hidden_act": "gelu_pytorch_tanh",
        },
    }


def _pack_ct_int4(mat_f32: np.ndarray):
    """Pack float32 [N, K] into compressed-tensors symmetric int4 (int32 [N, K//8], bf16 [N, K//128])."""
    n, k = mat_f32.shape
    g = mat_f32.reshape(n, -1, 128)
    scale = (np.max(np.abs(g), axis=-1) / 7.0).astype(np.float32)
    scale = np.maximum(scale, 1e-6)
    q = np.clip(np.rint(g / scale[:, :, None]), -8, 7).astype(np.int32) + 8  # 0..15
    q = q.reshape(n, k // 8, 8)
    packed = np.zeros((n, k // 8), dtype=np.int32)
    for i in range(8):
        packed |= (q[:, :, i] & 0xF) << (4 * i)
    return packed, scale


def _make_synthetic_ckpt(tmp_path: Path, cfg: dict, use_compressed_tensors: bool = True) -> Path:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "config.json").write_text(json.dumps(cfg))
    tc, vc = cfg["text_config"], cfg["vision_config"]
    rng = np.random.default_rng(42)
    H = tc["hidden_size"]
    V = tc["vocab_size"]
    ne, mi, si = tc["num_experts"], tc["moe_intermediate_size"], tc["shared_expert_intermediate_size"]
    kh, vh, hd = tc["linear_num_key_heads"], tc["linear_num_value_heads"], tc["linear_key_head_dim"]
    cdim, vdim, ck = 2 * kh * hd + vh * hd, vh * hd, tc["linear_conv_kernel_dim"]
    qh, kvh, ahd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
    qdim, kvdim = qh * ahd, kvh * ahd

    tensors = {
        "model.language_model.norm.weight": torch.zeros(H, dtype=torch.bfloat16),
        "model.language_model.embed_tokens.weight": torch.from_numpy((rng.standard_normal((V, H)) * 0.02).astype(np.float32)).to(torch.bfloat16),
        "lm_head.weight": torch.from_numpy((rng.standard_normal((V, H)) * 0.02).astype(np.float32)).to(torch.bfloat16),
    }

    def rand_bf16(shape):
        return torch.from_numpy((rng.standard_normal(shape) * 0.02).astype(np.float32)).to(torch.bfloat16)

    for lid, kind in enumerate(tc["layer_types"]):
        p = f"model.language_model.layers.{lid}."
        tensors[p + "input_layernorm.weight"] = torch.zeros(H, dtype=torch.bfloat16)
        tensors[p + "post_attention_layernorm.weight"] = torch.zeros(H, dtype=torch.bfloat16)
        if kind == "linear_attention":
            tensors[p + "linear_attn.in_proj_qkv.weight"] = rand_bf16((cdim, H))
            tensors[p + "linear_attn.in_proj_z.weight"] = rand_bf16((vdim, H))
            tensors[p + "linear_attn.in_proj_a.weight"] = rand_bf16((vh, H))
            tensors[p + "linear_attn.dt_bias"] = torch.zeros(vh, dtype=torch.bfloat16)
            tensors[p + "linear_attn.in_proj_b.weight"] = rand_bf16((vh, H))
            tensors[p + "linear_attn.conv1d.weight"] = rand_bf16((cdim, 1, ck))
            tensors[p + "linear_attn.A_log"] = torch.zeros(vh, dtype=torch.bfloat16)
            tensors[p + "linear_attn.norm.weight"] = torch.ones(hd, dtype=torch.bfloat16)
            tensors[p + "linear_attn.out_proj.weight"] = rand_bf16((H, vdim))
        else:
            tensors[p + "self_attn.q_proj.weight"] = rand_bf16((2 * qdim, H))
            tensors[p + "self_attn.k_proj.weight"] = rand_bf16((kvdim, H))
            tensors[p + "self_attn.v_proj.weight"] = rand_bf16((kvdim, H))
            tensors[p + "self_attn.o_proj.weight"] = rand_bf16((H, qdim))
            tensors[p + "self_attn.q_norm.weight"] = torch.zeros(ahd, dtype=torch.bfloat16)
            tensors[p + "self_attn.k_norm.weight"] = torch.zeros(ahd, dtype=torch.bfloat16)

        tensors[p + "mlp.gate.weight"] = rand_bf16((ne, H))
        tensors[p + "mlp.shared_expert_gate.weight"] = rand_bf16((1, H))
        tensors[p + "mlp.shared_expert.gate_proj.weight"] = rand_bf16((si, H))
        tensors[p + "mlp.shared_expert.up_proj.weight"] = rand_bf16((si, H))
        tensors[p + "mlp.shared_expert.down_proj.weight"] = rand_bf16((H, si))
        for e in range(ne):
            for proj, sh in (("gate", (mi, H)), ("up", (mi, H)), ("down", (H, mi))):
                w = (rng.standard_normal(sh) * 0.02).astype(np.float32)
                if use_compressed_tensors:
                    wp, ws = _pack_ct_int4(w)
                    tensors[f"{p}mlp.experts.{e}.{proj}_proj.weight_packed"] = torch.from_numpy(wp)
                    tensors[f"{p}mlp.experts.{e}.{proj}_proj.weight_scale"] = torch.from_numpy(ws).to(torch.bfloat16)
                else:
                    tensors[f"{p}mlp.experts.{e}.{proj}_proj.weight"] = torch.from_numpy(w).to(torch.bfloat16)

    # Vision weights
    D, Dff, depth, ps = vc["hidden_size"], vc["intermediate_size"], vc["num_hidden_layers"], vc["patch_size"]
    num_pos = (vc["image_size"] // ps) ** 2
    vp, vm, mp = "model.vision_tower", "model.vision_tower.vit_merger", "model.merger.mlp.0"
    tensors[f"{vp}.embeddings.patch_embedding.weight"] = rand_bf16((D, 3, ps, ps))
    tensors[f"{vp}.embeddings.patch_embedding.bias"] = torch.zeros(D, dtype=torch.bfloat16)
    tensors[f"{vp}.embeddings.position_embedding.weight"] = rand_bf16((num_pos, D))
    tensors[f"{vp}.post_layernorm.weight"] = torch.ones(D, dtype=torch.bfloat16)
    tensors[f"{vp}.post_layernorm.bias"] = torch.zeros(D, dtype=torch.bfloat16)
    for i in range(depth):
        lp = f"{vp}.encoder.layers.{i}"
        for ln in ("layer_norm1", "layer_norm2"):
            tensors[f"{lp}.{ln}.weight"] = torch.ones(D, dtype=torch.bfloat16)
            tensors[f"{lp}.{ln}.bias"] = torch.zeros(D, dtype=torch.bfloat16)
        for pr in ("q_proj", "k_proj", "v_proj", "out_proj"):
            tensors[f"{lp}.self_attn.{pr}.weight"] = rand_bf16((D, D))
            tensors[f"{lp}.self_attn.{pr}.bias"] = torch.zeros(D, dtype=torch.bfloat16)
        tensors[f"{lp}.mlp.fc1.weight"] = rand_bf16((Dff, D))
        tensors[f"{lp}.mlp.fc1.bias"] = torch.zeros(Dff, dtype=torch.bfloat16)
        tensors[f"{lp}.mlp.fc2.weight"] = rand_bf16((D, Dff))
        tensors[f"{lp}.mlp.fc2.bias"] = torch.zeros(D, dtype=torch.bfloat16)
    tensors[f"{vm}.layer_norm1.weight"] = torch.ones(D, dtype=torch.bfloat16)
    tensors[f"{vm}.layer_norm1.bias"] = torch.zeros(D, dtype=torch.bfloat16)
    for pr in ("q_proj", "k_proj", "v_proj", "out_proj"):
        tensors[f"{vm}.self_attn.{pr}.weight"] = rand_bf16((D, D))
        tensors[f"{vm}.self_attn.{pr}.bias"] = torch.zeros(D, dtype=torch.bfloat16)
    tensors[f"{vm}.pre_norm.weight"] = torch.ones(4 * D, dtype=torch.bfloat16)
    tensors[f"{vm}.pre_norm.bias"] = torch.zeros(4 * D, dtype=torch.bfloat16)
    tensors[f"{vm}.linear_1.weight"] = rand_bf16((4 * Dff, 4 * D))
    tensors[f"{vm}.linear_1.bias"] = torch.zeros(4 * Dff, dtype=torch.bfloat16)
    tensors[f"{vm}.linear_2.weight"] = rand_bf16((D, 4 * Dff))
    tensors[f"{vm}.linear_2.bias"] = torch.zeros(D, dtype=torch.bfloat16)
    tensors[f"{mp}.pre_norm.weight"] = torch.ones(4 * D, dtype=torch.bfloat16)
    tensors[f"{mp}.pre_norm.bias"] = torch.zeros(4 * D, dtype=torch.bfloat16)
    tensors[f"{mp}.linear_1.weight"] = rand_bf16((4 * D, 4 * D))
    tensors[f"{mp}.linear_1.bias"] = torch.zeros(4 * D, dtype=torch.bfloat16)
    tensors[f"{mp}.linear_2.weight"] = rand_bf16((H, 4 * D))
    tensors[f"{mp}.linear_2.bias"] = torch.zeros(H, dtype=torch.bfloat16)

    save_file(tensors, str(ckpt / "model.safetensors"))
    return ckpt


class MiniCPMV4_7Fused4CoreTest(unittest.TestCase):

    def test_unpack_compressed_tensors_w4_bit_exact(self):
        rng = np.random.default_rng(123)
        raw = (rng.standard_normal((512, 2048)) * 0.05).astype(np.float32)
        wp, ws = _pack_ct_int4(raw)
        packed_u8, scales = mc47.unpack_compressed_tensors_w4(wp, ws)
        self.assertEqual(packed_u8.shape, (512, 1024))
        self.assertEqual(packed_u8.dtype, np.uint8)
        self.assertEqual(scales.shape, (512, 16))
        lo = (packed_u8 & 0x0F).astype(np.int32)
        hi = (packed_u8 >> 4).astype(np.int32)
        nibs_u8 = np.empty((512, 2048), dtype=np.int32)
        nibs_u8[:, 0::2] = lo
        nibs_u8[:, 1::2] = hi
        nibs_ref = np.stack([(wp >> (4 * i)) & 0xF for i in range(8)], axis=-1).reshape(512, 2048)
        self.assertTrue(np.array_equal(nibs_u8, nibs_ref))
        deq = (nibs_u8.astype(np.float32) - 8.0) * np.repeat(scales, 128, axis=1)
        cos = float(np.dot(raw.ravel(), deq.ravel()) / (np.linalg.norm(raw) * np.linalg.norm(deq)))
        self.assertGreater(cos, 0.99)

    def test_padded_vocab_and_windows_and_inventory(self):
        pv, chunk = mc47.padded_vocab_and_chunk(248144)
        self.assertEqual(pv, 248320)
        self.assertEqual(chunk, 62080)
        self.assertEqual(chunk % 64, 0)
        self.assertEqual(chunk % 128, 0)
        self.assertEqual(len(mc47.DEFAULT_WINDOWS), 14)
        self.assertEqual(
            mc47.DEFAULT_WINDOWS,
            (64, 256, 1024, 2304, 4352, 8448, 12544, 16640, 24832, 33024, 49408, 65792, 98560, 131072),
        )
        self.assertEqual(mc47.stage_windows(131072), mc47.DEFAULT_WINDOWS)
        self.assertEqual(
            mc47.stage_windows(32768),
            (64, 256, 1024, 2304, 4352, 8448, 12544, 16640, 24832, 32768),
        )
        # Every standard context length 2K..96K has >= 256 decode-token headroom without crossing window
        for ctx in (2048, 4096, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 98304):
            win = next(w for w in mc47.DEFAULT_WINDOWS if w >= ctx + 1)
            self.assertEqual(win, ctx + 256, f"expected +256 headroom for ctx={ctx}")
        # Split-K chunking schedule: native FA for <= 1024, 4-core balanced Split-K for >= 2304
        for w in (64, 256, 1024):
            self.assertEqual(mc47.splitk_fa_chunks(w), 0)
        for w in mc47.DEFAULT_WINDOWS[3:]:
            s = mc47.splitk_fa_chunks(w)
            self.assertGreaterEqual(s, 4)
            self.assertEqual(s % 4, 0)
            self.assertEqual(w % s, 0)
            self.assertLessEqual(w // s, mc47.SPLITK_FA_MAX_CHUNK_K)
        self.assertEqual(mc47.splitk_fa_chunks(65792), 32)
        self.assertEqual(mc47.splitk_fa_chunks(131072), 64)

        cfg = _make_mini_config(num_layers=40)
        nets = mc47.expected_network_names(cfg)
        # 11 shift nets + 80 pf_L{0..39}_{pre,mid} + lm_head + 7 pf helpers + 2 vit = 101 nets
        self.assertEqual(len(nets), 101)
        self.assertEqual(len(set(nets)), 101)
        self.assertIn("minicpmv47_vit_16x", nets)
        self.assertIn("minicpmv47_vit_4x", nets)
        self.assertIn("minicpmv47_pf_res_add", nets)

    def test_mlir_generation_end_to_end(self):
        cfg = _make_mini_config(num_layers=8, num_experts=16, hidden=256, inter=128, vocab=1000)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ckpt = _make_synthetic_ckpt(tmp_path, cfg, use_compressed_tensors=True)
            out = tmp_path / "mlir_out"

            head_mlirs = mc47.build_shift_head(ckpt, out, prefill_lens=(4, 16), only_mlir=True)
            self.assertEqual(len(head_mlirs), 1 + 7 * 2)
            head_txt = head_mlirs[0].read_text()
            self.assertIn("L00.zsilu", head_txt)
            self.assertNotIn("L00.zsig", head_txt)
            self.assertNotIn("attn_hc", head_txt)

            stage_mlirs = mc47.build_shift_stage(0, ckpt, out, windows=(64, 2304, 65792), prefill_lens=(4,), only_mlir=True)
            self.assertEqual(len(stage_mlirs), 3 + 8)
            w64_txt = stage_mlirs[0].read_text()
            self.assertIn("top.FAttention", w64_txt)
            self.assertNotIn("L03.fa_qk_mm", w64_txt)
            w2304_txt = stage_mlirs[1].read_text()
            self.assertNotIn("top.FAttention", w2304_txt)
            self.assertIn("L03.fa_qk_mm", w2304_txt)
            self.assertIn("L03.fa_sm_exp", w2304_txt)
            self.assertIn("L03.fa_pv_mm", w2304_txt)
            self.assertIn("L03.fa_pv_div", w2304_txt)
            self.assertIn("L03.fa_o_bf16", w2304_txt)
            self.assertIn("4x576x128", w2304_txt)
            w65792_txt = stage_mlirs[2].read_text()
            self.assertIn("32x2056x128", w65792_txt)
            q_txt = (out / "shift_stage_0" / "q.txt").read_text()
            for op in ("fa_sm_exp", "fa_sm_lc", "fa_sm_lg", "fa_pv_sum", "fa_pv_div"):
                self.assertIn(f"L03.{op} F32", q_txt)

            tail_mlirs = mc47.build_shift_tail(ckpt, out, windows=(64, 2304), prefill_lens=(4,), only_mlir=True)
            self.assertEqual(len(tail_mlirs), 2 + 1)
            self.assertIn("top.FAttention", tail_mlirs[0].read_text())
            self.assertIn("L07.fa_qk_mm", tail_mlirs[1].read_text())
            self.assertNotIn("top.FAttention", tail_mlirs[1].read_text())

            lm_mlir = mc47.build_lm_head(ckpt, out, only_mlir=True)
            lm_txt = lm_mlir.read_text()
            self.assertIn("lm_pad_mask_3", lm_txt)
            self.assertIn("final_norm", lm_txt)
            self.assertIn("right_transpose = true", lm_txt)

            self.assertEqual(len(mc47.build_pf_gdn(ckpt, out, lens=(4, 16), only_mlir=True)), 2)
            self.assertEqual(len(mc47.build_pf_res_add(ckpt, out, lens=(4, 16), only_mlir=True)), 2)
            self.assertEqual(len(mc47.build_pf_fa(ckpt, out, configs=((4, 256), (16, 1024)), only_mlir=True)), 2)
            self.assertEqual(len(mc47.build_pf_expert_mlp(ckpt, out, count=4, lens=(16,), only_mlir=True)), 1)
            self.assertEqual(len(mc47.build_pf_row_gather(ckpt, out, lens=(512,), src_rows=64, only_mlir=True)), 1)

            vit_mlirs = mc47.build_vit(ckpt, out, buckets=(64, 128), only_mlir=True)
            self.assertEqual(len(vit_mlirs), 4)
            vit16_txt = vit_mlirs[0].read_text()
            self.assertIn("mask_pre_tile", vit16_txt)
            self.assertIn("mask_post_tile", vit16_txt)
            self.assertIn("vit_merger.gather_res", vit16_txt)
            self.assertNotIn("reverse_dummy", vit16_txt)
            self.assertNotIn("mean.gather", vit16_txt)

    def test_converter_validation_and_llm_convert_dispatch(self):
        args = SimpleNamespace(chip="cv84x6", num_device=1, batch=1, dynamic=False, seq_length=131072)
        conv = mc47.MiniCPMV4_7Fused4CoreConverter(args, SimpleNamespace())
        conv.validate()

        bad = SimpleNamespace(chip="bm1684x", num_device=1, batch=1, dynamic=False, seq_length=2048)
        with self.assertRaisesRegex(ValueError, "cv84x6"):
            mc47.MiniCPMV4_7Fused4CoreConverter(bad, SimpleNamespace()).validate()

        bad_dyn = SimpleNamespace(chip="cv84x6", num_device=1, batch=1, dynamic=True, seq_length=2048)
        with self.assertRaisesRegex(ValueError, "static"):
            mc47.MiniCPMV4_7Fused4CoreConverter(bad_dyn, SimpleNamespace()).validate()

        mod = _load_llm_convert()
        self.assertEqual(
            mod.find_converter_spec("minicpmv4_7")[:2],
            ("llm.MiniCPMV4_6Converter", "MiniCPMV4_6Converter"),
        )
        # Verify combine_all writes exact manifest contract
        from unittest import mock
        cfg = _make_mini_config(num_layers=40)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt, out_dir = root / "ckpt", root / "out"
            ckpt.mkdir()
            out_dir.mkdir()
            (ckpt / "config.json").write_text(json.dumps(cfg))
            for name in mc47.expected_part_names(cfg):
                (out_dir / f"{name}.bmodel").write_bytes(b"stub")
            (out_dir / "embed_bf16.bin").write_bytes(b"stub")
            with mock.patch("llm.MiniCPMV4_7Fused4Core.subprocess.run") as run_mock, \
                 mock.patch("llm.MiniCPMV4_7Fused4Core.subprocess.check_output", return_value="host mem size: 0"):
                final = mc47.combine_all(out_dir, ckpt, capacity=131072,
                                         model_name="minicpm-v-4.7-test.bmodel")
                self.assertEqual(final, out_dir / "minicpm-v-4.7-test.bmodel")
                self.assertEqual(run_mock.call_args.args[0][:2], ["model_tool", "--combine"])
            manifest = json.loads((out_dir / "model-manifest.json").read_text())
            self.assertEqual(manifest["indexer"], "minicpmv47-fused4")
            self.assertEqual(manifest["network_count"], 101)
            self.assertEqual(manifest["capacity"], 131072)
            self.assertEqual(manifest["embed_layout"], "cpu_bf16")
            self.assertEqual(manifest["embed_file"], "embed_bf16.bin")
            self.assertEqual(manifest["lm_head_quantize"], "bf16")
            self.assertEqual(manifest["windows"], list(mc47.DEFAULT_WINDOWS))
            self.assertEqual(manifest["fa_splitk_min_window"], mc47.SPLITK_FA_MIN_WINDOW)
            self.assertEqual(manifest["fa_splitk_mode"], "block_diag_matmul_f32sm")
            self.assertEqual(manifest["vit_buckets"], list(mc47.DEFAULT_VIT_BUCKETS))
            self.assertEqual(manifest["padded_vocab_size"], 248320)


class DecodeBatchTest(unittest.TestCase):
    def test_batch_owners(self):
        owners = mc47.batch_owners()
        self.assertEqual(len(owners), 102)
        self.assertEqual(owners["minicpmv47_cb_L0_b2"], "minicpmv47_shift_head")
        self.assertEqual(owners["minicpmv47_cb_L3_pre_b4"], "minicpmv47_shift_head")
        self.assertEqual(owners["minicpmv47_cb_L3_b4"], "minicpmv47_shift_stage_0")
        self.assertEqual(owners["minicpmv47_cb_L39_b2"], "minicpmv47_shift_tail")
        self.assertEqual(owners["minicpmv47_cb_lm_b4"], "minicpmv47_lm_head")

    def test_attention_batch_contract(self):
        cfg = _make_mini_config()
        for b in (2, 3, 4, 5, 6, 7, 8):
            pre = mc47.batch_layer_mlir(cfg, 3, b, pre=True)
            for lane in range(b):
                self.assertIn(f'loc("k_{lane}")', pre)
                self.assertIn(f'loc("v_{lane}")', pre)
                self.assertIn(f'loc("L03.lane{lane}.q_norm")', pre)
                self.assertIn(f'loc("L03.lane{lane}.k_norm")', pre)
            self.assertEqual(pre.count('loc("L03.q_proj")'), 1)
            post = mc47.batch_layer_mlir(cfg, 3, b)
            self.assertIn('loc("g_bf16")', post)
            self.assertEqual(post.count('"top.Mlp"'), b)
            self.assertEqual(post.count('loc("L03.router")'), 1)
        for lid, batch, pre in [(0, 2, True), (0, 9, False), (40, 4, False)]:
            with self.assertRaises(ValueError):
                mc47.batch_layer_mlir(cfg, lid, batch, pre)

    def test_decode_schedule_rejects_global_norm_and_merged_mlp(self):
        with self.assertRaisesRegex(ValueError, "local Q/K"):
            mc47._check_decode_schedule("minicpmv47_cb_L3_pre_b2", '"tpu.RMSNorm"()' * 4)
        with self.assertRaisesRegex(ValueError, "Mlp per lane"):
            mc47._check_decode_schedule("minicpmv47_cb_L0_b2", '"tpu.Mlp"()')

    def test_gdn_isolation(self):
        cfg = _make_mini_config()
        for b in [2, 4]:
            graph = mc47.batch_layer_mlir(cfg, 0, b)
            self.assertEqual(graph.count('"top.RecurrentGatedDeltaRule"'), b)
            for lane in range(b):
                self.assertIn(f'loc("rec_{lane}")', graph)
                self.assertIn(f'loc("conv_{lane}")', graph)
            self.assertEqual(graph.count('loc("L00.in_proj_qkv")'), 1)
            self.assertEqual(graph.count('"top.Mlp"'), b)


    def test_non_routed_bf16_qtable_alignment_all_paths(self):
        """All 14 upstream-BF16 non-routed linear classes must emit BF16 qtable entries across Decode/Prefill/CB."""
        cfg = _make_mini_config(num_layers=8, num_experts=16, hidden=256, inter=128, vocab=1000)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ckpt = _make_synthetic_ckpt(tmp_path, cfg, use_compressed_tensors=True)
            out = tmp_path / "qt_out"

            mc47.build_shift_head(ckpt, out, prefill_lens=(4,), only_mlir=True)
            mc47.build_shift_stage(0, ckpt, out, windows=(64, 2304), prefill_lens=(4,), only_mlir=True)
            mc47.build_shift_tail(ckpt, out, windows=(64, 2304), prefill_lens=(4,), only_mlir=True)

            head_q = set((out / "shift_head" / "q.txt").read_text().splitlines())
            stage_q = set((out / "shift_stage_0" / "q.txt").read_text().splitlines())
            tail_q = set((out / "shift_tail" / "q.txt").read_text().splitlines())

            lin_ops = (
                "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
                "shared_gate", "se_gu", "se_down", "router",
            )
            attn_pre_ops = ("q_proj", "kv_proj")
            attn_post_ops = ("o_proj", "shared_gate", "se_gu", "se_down", "router")

            for lid in (0, 1, 2):
                for op in lin_ops:
                    self.assertIn(f"L{lid:02d}.{op} BF16", head_q)
            for op in attn_pre_ops:
                self.assertIn(f"L03.{op} BF16", head_q)
            for op in attn_post_ops:
                self.assertIn(f"L03.{op} BF16", stage_q)
            for lid in (4, 5, 6):
                for op in lin_ops:
                    self.assertIn(f"L{lid:02d}.{op} BF16", stage_q)
            for op in attn_pre_ops:
                self.assertIn(f"L07.{op} BF16", stage_q)
            for op in attn_post_ops:
                self.assertIn(f"L07.{op} BF16", tail_q)

            # No W8BF16 fallback on kv_proj and no routed expert ops in qtable.
            all_q = head_q | stage_q | tail_q
            self.assertFalse(any("W8BF16" in ln for ln in all_q))
            self.assertFalse(any("exp_s0" in ln for ln in all_q))

            # Verify CB build_batch_layer writes identical BF16 qtable entries for GDN, attn pre, and attn post.
            from unittest import mock
            with mock.patch("llm.MiniCPMV4_7Fused4Core.subprocess.run") as run_mock:
                cb_work = out / "cb"
                for lid, pre, want in (
                    (0, False, [f"L00.{op} BF16" for op in lin_ops]),
                    (3, True, [f"L03.{op} BF16" for op in attn_pre_ops]),
                    (3, False, [f"L03.{op} BF16" for op in attn_post_ops]),
                ):
                    mc47.build_batch_layer(ckpt, cb_work, lid, 2, pre=pre)
                    name = f"minicpmv47_cb_L{lid}{'_pre' if pre else ''}_b2"
                    cb_q = set((cb_work / name / "q.txt").read_text().splitlines())
                    for entry in want:
                        self.assertIn(entry, cb_q)
                    self.assertFalse(any("W8BF16" in ln for ln in cb_q))
                    cmd = run_mock.call_args.args[0]
                    self.assertIn("--quantize_table", cmd)

    def test_dedup_chunked_bf16_weights_merges_cloned_weight_ssa(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "pf_final.mlir"
            p.write_text(
                'module {\n'
                '  %8 = "top.Weight"() {path = "tpu.MatMul.weight"} : () -> tensor<1x2048x4096xbf16, 1000 : i64> loc(#loc1)\n'
                '  %9 = "top.Weight"() {path = "tpu.MatMul.weight"} : () -> tensor<1x2048x4096xbf16, 2000 : i64> loc(#loc2)\n'
                '  %20 = "tpu.MatMul"(%1, %8) : (tensor<1x256x4096xbf16, 3000 : i64>, tensor<1x2048x4096xbf16, 1000 : i64>) -> tensor<1x256x2048xbf16, 4000 : i64> loc(#loc3)\n'
                '  %21 = "tpu.MatMul"(%2, %9) : (tensor<1x256x4096xbf16, 5000 : i64>, tensor<1x2048x4096xbf16, 2000 : i64>) -> tensor<1x256x2048xbf16, 6000 : i64> loc(#loc4)\n'
                '}\n'
                '#loc1 = loc("L00.out_proj.weight_bf16")\n'
                '#loc2 = loc("L00.out_proj_c1L00.out_proj.weight_bf16")\n'
                '#loc3 = loc("L00.out_proj")\n'
                '#loc4 = loc("L00.out_proj_c1")\n'
            )
            mc47._dedup_chunked_bf16_weights(p)
            out = p.read_text()
            self.assertEqual(out.count('"top.Weight"()'), 1)
            self.assertNotIn("%9", out)
            self.assertNotIn("2000 : i64", out)
            self.assertIn('"tpu.MatMul"(%2, %8) : (tensor<1x256x4096xbf16, 5000 : i64>, tensor<1x2048x4096xbf16, 1000 : i64>)', out)


if __name__ == "__main__":
    unittest.main()
