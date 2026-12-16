"""Focused unit tests for the unified self-contained Qwen4 4-core fused compiler."""
import importlib.util
import json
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

if __package__:
    from .cv84x6_test_env import PY_ROOT as _PY_ROOT
else:
    from cv84x6_test_env import PY_ROOT as _PY_ROOT

from llm.Qwen4AuxGraphs import (
    EMBED_W8_HEADER_BYTES,
    EMBED_W8_MAGIC,
    PLE_W4_HEADER_BYTES,
    PLE_W4_MAGIC,
    PLE_W4_ROW_STRIDE,
    MultimodalPositionStep,
    NormalizePixels,
    PleHash,
    ProjectGroup,
    RowIndices,
    SafetensorsReader,
    SelectBlocks,
    TextPositions,
    VisionPositions,
    export_decode_rope_prep,
    export_embed_w8_bin,
    export_ple_w4_bin,
    load_ple_controls,
    pack_embed_w8_rows,
    pack_embedding_groups,
    pack_ple_head_from_ckpt,
    pack_ple_planes,
    pack_ple_w4_rows,
    pack_rows,
    pack_three_bit_rows,
    render_embedding_mlir,
    render_ple_lookup_mlir,
    render_ple_quad_mlir,
    unpack_embed_w8_rows,
    unpack_ple_w4_rows,
    unpack_rows,
)
from llm.Qwen4BatchedPrefill import (
    DEFAULT_EXPERT_MLP_2X_LENS,
    DEFAULT_EXPERT_MLP_4X_LENS,
    DEFAULT_EXPERT_MLP_LENS,
    DEFAULT_FA_CONFIGS,
    DEFAULT_GDN_LENS,
    DEFAULT_PF_ROW_GATHER_LENS,
    DEFAULT_PREFILL_LENS,
    DEFAULT_QSA_KV_GATHER_ARCH_GROUPS,
    DEFAULT_QSA_KV_GATHER_COUNTS,
    DEFAULT_QSA_SCORE_CONFIGS,
    _render_pf_expert_mlp_mlir,
    _render_pf_expert_mlp_packed_mlir,
    _render_qsa_score_bf16_mlir,
    add_expert_weights_split2,
    build_pf_row_gather,
    build_qsa_group_batched,
    build_qsa_kv_gather,
    parse_final_mlir_weights,
    remap_final_mlir_to_stage,
    verify_shift_stage_expert_coeff_order,
    verify_stage_expert_coeff_order,
)
from llm.Qwen4Fused4Core import (
    DEFAULT_WINDOWS,
    EMBED_BF16_HEADER_BYTES,
    EMBED_BF16_MAGIC,
    Qwen4Fused4CoreConverter,
    _resolve_prebuilt,
    add_expert_weights,
    build_decode_batches,
    combine_all,
    expected_network_names,
    export_embed_bf16_bin,
    pack_expert_w4,
    stage_windows,
)
from llm.Qwen4Vision import VisionBlock, vision_positions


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


class Qwen4Fused4CoreTest(unittest.TestCase):
    def test_static_decode_inventory_requires_io_tags(self):
        from llm.Qwen4Fused4Core import validate_decode_inventory

        base = [f"net {n}: [base{n}]  static\naddr mode: 2" for n in range(141)]
        names = [f"qwen4_cb_{n}" for n in range(28)]
        info = "\n".join(base + [
            f"net {n}: [{name}]  static\naddr mode: 2\nstage 0, core num: 4"
            for n, name in enumerate(names, 141)]) + "\nhost mem size: 0 (weight: 0, runtime: 0)"
        validate_decode_inventory(info, names)
        for bad in (info.replace("addr mode: 2", "addr mode: 1"),
                    info.replace("core num: 4", "core num: 1"),
                    info.replace("static", "dynamic"),
                    info.replace("host mem size: 0", "host mem size: 1"),
                    info.replace("qwen4_cb_27", "qwen4_cb_26")):
            with self.assertRaises(ValueError):
                validate_decode_inventory(bad, names)


    def test_decode_fa_uses_original_window(self):
        from llm.Qwen4BatchedPrefill import render_decode_fa, render_shift_batch
        for win in (64, 128, 512, 2304):
            text = render_decode_fa(win, "bm1684x2")
            self.assertIn(f"@qwen4_cb_fa_{win}", text)
            self.assertIn(f"mk = {win} : i64", text)
            self.assertIn("mq = 1 : i64", text)
            self.assertIn(f"1x1x1x{win}xbf16", text)
            self.assertNotIn("top.Weight", text)
        with self.assertRaises(ValueError):
            render_decode_fa(256, "bm1684x2")
        with self.assertRaises(ValueError):
            render_shift_batch("dynamic", 4)
        with self.assertRaises(ValueError):
            render_shift_batch("TPU_STATIC", 3)

    def test_batched_lm_head_keeps_lane_axis_and_reuses_weights(self):
        from llm.Qwen4Fused4Core import build_lm_head

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = dict(hidden_size=64, hc_count=4, hc_lowrank=8, rms_norm_eps=1e-6,
                       vocab_size=512)
            (root / "config.json").write_text(json.dumps({"text_config": cfg}))
            p = "model.language_model.hyper_connection_mixer."
            save_file({p + "hc_norm.weight": torch.zeros(256),
                       p + "input_mix_weight_down.weight": torch.ones(8, 256),
                       p + "input_mix_weight_up.weight": torch.ones(256, 8),
                       "lm_head.weight": torch.arange(512 * 64).reshape(512, 64).float()},
                      root / "model.safetensors")
            single = build_lm_head(root, root, only_mlir=True)
            self.assertIn("right_transpose = true", single.read_text())
            for b in (2, 3, 4, 5, 8):
                graph = build_lm_head(root, root, only_mlir=True, batch=b)
                self.assertNotEqual(single, graph)
                ir = graph.read_text()
                self.assertIn("right_transpose = true", ir)
                self.assertIn(f"tensor<1x{b}x256xf32>", ir)
                self.assertIn(f"tensor<{b}x128xf32>", ir)
                self.assertIn(f"tensor<{b}x4x128xf32>", ir)
                with np.load(single.parent / "w.npz") as one, np.load(graph.parent / "w.npz") as many:
                    self.assertEqual(one.files, many.files)
                    self.assertEqual(one["lm_w_0"].shape, (128, 64))
                    for key in one.files:
                        np.testing.assert_array_equal(one[key], many[key])
            with self.assertRaises(ValueError):
                build_lm_head(root, root, only_mlir=True, batch=9)
            with self.assertRaises(ValueError):
                build_lm_head(root, root, only_mlir=True, quantize="INT8")

    def test_pack_expert_w4_roundtrip_accuracy(self):
        rng = np.random.default_rng(7)
        w = torch.from_numpy(rng.normal(0.0, 0.05, size=(64, 256)).astype(np.float32))
        packed, scales = pack_expert_w4(w)
        self.assertEqual((packed.shape, packed.dtype), ((64, 128), np.uint8))
        self.assertEqual((scales.shape, scales.dtype), ((64, 2), np.float32))
        codes = np.empty((64, 256), dtype=np.float32)
        codes[:, 0::2] = (packed & 0x0F).astype(np.int16) - 8
        codes[:, 1::2] = ((packed >> 4) & 0x0F).astype(np.int16) - 8
        deq = (codes.reshape(64, 2, 128) * scales[:, :, None]).reshape(64, 256)
        ref = w.numpy()
        cos = float(np.dot(ref.ravel(), deq.ravel()) / (np.linalg.norm(ref) * np.linalg.norm(deq)))
        self.assertGreater(cos, 0.992)

    def test_add_expert_weights_layout(self):
        ne, hidden, inter, lanes = 2, 256, 256, 16
        prefix = "model.language_model.layers.0."
        rng = torch.Generator().manual_seed(11)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_file({
                prefix + "mlp.experts.gate_up_proj": torch.randn(ne, 2 * inter, hidden, generator=rng),
                prefix + "mlp.experts.down_proj": torch.randn(ne, hidden, inter, generator=rng),
            }, str(root / "model.safetensors"))
            wd = {}
            add_expert_weights(wd, SafetensorsReader(root), prefix, "L0.", ne, hidden, inter, lanes)
        self.assertEqual(wd["L0.exp_s0_gate.qweight"].shape, (ne, inter, hidden // 2))
        self.assertEqual(wd["L0.exp_s0_gate.scales"].shape, (ne, lanes, (inter // lanes) * (hidden // 128)))
        self.assertEqual(wd["L0.exp_s0_up.qzeros"].shape, (ne, lanes, (inter // lanes) * (hidden // 256)))
        self.assertEqual(wd["L0.exp_s0_down.scales"].shape, (ne, inter // 128, hidden))
        self.assertTrue((wd["L0.exp_s0_down.qzeros"] == 0x88).all())

    def test_61_and_73_graph_contract_and_no_hardcoded_prebuilt_paths(self):
        layer_types = ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(40)]
        cfg = {"text_config": {"layer_types": layer_types, "heads_per_ngram": 8, "ngram_size": 3},
               "vision_config": {"depth": 27}}
        names = expected_network_names(cfg)
        self.assertEqual((len(names), len(set(names))), (61, 61))
        self.assertEqual(names[:15], [*(f"qwen4_stage_{i}" for i in range(10)), "qwen4_lm_head",
                                      "qwen4_decode_prep", "token_embedding", "text_positions", "ple_ids"])
        self.assertEqual(names[15:19], [f"ple_quad_{i}" for i in range(4)])
        self.assertEqual(names[19:33], [*(f"qsa_group_{i}" for i in range(3, 40, 4)), "qsa_select",
                                        "vision_normalize", "vision_positions", "qwen4_vision_stem"])
        self.assertEqual(names[33:], [*(f"qwen4_vision_{i}" for i in range(27)), "qwen4_vision_merger"])
        legacy = expected_network_names(cfg, ple_layout="head16")
        self.assertEqual((len(legacy), len(set(legacy))), (73, 73))
        self.assertEqual(legacy[15:31], [f"ple_head_{i:02d}" for i in range(16)])
        with tempfile.TemporaryDirectory() as tmp:
            out_dir, cache_dir = Path(tmp) / "out", Path(tmp) / "cache"
            (cache_dir / "parts").mkdir(parents=True)
            out_dir.mkdir()
            self.assertIsNone(_resolve_prebuilt("qsa_select", out_dir, None))
            cached = cache_dir / "parts/qsa_select.bmodel"
            cached.write_bytes(b"stub")
            self.assertEqual(_resolve_prebuilt("qsa_select", out_dir, cache_dir), cached)
            local = out_dir / "qsa_select.bmodel"
            local.write_bytes(b"local")
            self.assertEqual(_resolve_prebuilt("qsa_select", out_dir, cache_dir), local)
        src = (_PY_ROOT / "llm/Qwen4Fused4Core.py").read_text()
        self.assertNotIn("/m3244", src)
        self.assertNotIn('"/int"', src)

    def test_llm_convert_routing_and_converter_validation(self):
        mod = _load_llm_convert()
        self.assertEqual(mod.find_converter_spec("qwen4_moe"),
                         ("llm.Qwen4Fused4Core", "Qwen4Fused4CoreConverter", {"default_max_shape": (256, 256)}))
        cfg = SimpleNamespace(text_config=SimpleNamespace(indexer_budget=2048),
                              vision_config=SimpleNamespace(patch_size=16, spatial_merge_size=2))
        ok = SimpleNamespace(model_path="/unused", out_dir="/unused", chip="cv84x6", num_device=1,
                             batch=1, dynamic=False, seq_length=DEFAULT_WINDOWS[-1], max_shape=[256, 256], only_mlir=True)
        Qwen4Fused4CoreConverter(ok, cfg).validate()
        for bad_kw in ({"chip": "bm1684x"}, {"dynamic": True}, {"batch": 2},
                       {"num_device": 2}, {"max_shape": [250, 256]}, {"seq_length": 1024}):
            with self.assertRaises(ValueError):
                Qwen4Fused4CoreConverter(SimpleNamespace(**{**ok.__dict__, **bad_kw}), cfg).validate()

    def test_128k_stage_windows_and_combine_model_name(self):
        self.assertEqual(stage_windows(131072), DEFAULT_WINDOWS)
        self.assertEqual(stage_windows(2304), DEFAULT_WINDOWS)
        self.assertEqual(stage_windows(2048), (64, 128, 512, 2048))
        cfg = SimpleNamespace(text_config=SimpleNamespace(indexer_budget=2048),
                              vision_config=SimpleNamespace(patch_size=16, spatial_merge_size=2))
        args = SimpleNamespace(model_path="/unused", out_dir="/unused", chip="cv84x6", num_device=1,
                               batch=1, dynamic=False, seq_length=131072, max_shape=[256, 256], only_mlir=True)
        with mock.patch("llm.Qwen4Fused4Core.build_all", return_value=Path("/unused")) as build_mock:
            Qwen4Fused4CoreConverter(args, cfg).run()
            self.assertEqual(build_mock.call_args.kwargs["capacity"], 131072)
            self.assertEqual(build_mock.call_args.kwargs["windows"], DEFAULT_WINDOWS)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt, out_dir, cache_a, cache_b = root / "ckpt", root / "out", root / "a", root / "b"
            for d in (ckpt, out_dir, cache_a, cache_b):
                d.mkdir()
            layer_types = ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(40)]
            cfg_json = {"text_config": {"layer_types": layer_types, "vocab_size": 248320, "heads_per_ngram": 8, "ngram_size": 3},
                        "vision_config": {"depth": 27}}
            (ckpt / "config.json").write_text(json.dumps(cfg_json))
            names = expected_network_names(cfg_json)
            for idx, name in enumerate(names):
                target = cache_a if idx < 20 else cache_b
                (target / f"{name}.bmodel").write_bytes(b"stub")
            custom_name = "qwen4-35b-a3b_w4bf16_seq131072_cv84x6_4core_fused4_quad4_20261209.bmodel"
            with mock.patch("llm.Qwen4Fused4Core.subprocess.run") as run_mock, \
                 mock.patch("llm.Qwen4Fused4Core.subprocess.check_output",
                            return_value="net 0: [test] static\nstage 0, core num: 4\nhost mem size: 0"):
                final = combine_all(out_dir, ckpt, capacity=131072, windows=stage_windows(131072),
                                    prebuilt_dir=[cache_a, cache_b], model_name=custom_name, lm_quantize="W8BF16")
                self.assertEqual(final, out_dir / custom_name)
                self.assertIn(str(out_dir / custom_name), run_mock.call_args.args[0])
            manifest = json.loads((out_dir / "model-manifest.json").read_text())
            self.assertEqual(manifest["model"], custom_name)
            self.assertEqual(manifest["lm_head_quantize"], "W8BF16")
            self.assertEqual(manifest["capacity"], 131072)
            self.assertEqual(manifest["windows"], list(DEFAULT_WINDOWS))
            self.assertEqual(manifest["network_count"], 61)

    def test_slim_51_net_cpu_ple_inventory_and_manifest(self):
        layer_types = ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(40)]
        cfg = {"text_config": {"layer_types": layer_types, "vocab_size": 248320, "heads_per_ngram": 8, "ngram_size": 3},
               "vision_config": {"depth": 27}}
        slim = expected_network_names(cfg, ple_layout="cpu_w4", embed_layout="cpu_w8", rope_layout="cpu", vision_prep="cpu")
        self.assertEqual((len(slim), len(set(slim))), (51, 51))
        for stripped in ("qwen4_decode_prep", "token_embedding", "text_positions", "ple_ids",
                         "ple_quad_0", "ple_quad_1", "ple_quad_2", "ple_quad_3", "ple_head_00",
                         "vision_normalize", "vision_positions"):
            self.assertNotIn(stripped, slim)
        for kept in ("qwen4_stage_0", "qwen4_stage_9", "qwen4_lm_head", "qsa_group_3", "qsa_group_39",
                     "qsa_select", "qwen4_vision_stem", "qwen4_vision_0", "qwen4_vision_26", "qwen4_vision_merger"):
            self.assertIn(kept, slim)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt, out_dir, cache = root / "ckpt", root / "out", root / "cache"
            for d in (ckpt, out_dir, cache):
                d.mkdir()
            (ckpt / "config.json").write_text(json.dumps(cfg))
            for name in slim:
                (cache / f"{name}.bmodel").write_bytes(b"stub")
            slim_name = "qwen4-35b-a3b_w4bf16_seq131072_cv84x6_4core_fused4_cpuple_20261209.bmodel"
            with mock.patch("llm.Qwen4Fused4Core.subprocess.run") as run_mock, \
                 mock.patch("llm.Qwen4Fused4Core.subprocess.check_output",
                            return_value="net 0: [test] static\nstage 0, core num: 4\nhost mem size: 0"):
                final = combine_all(out_dir, ckpt, capacity=131072, windows=stage_windows(131072),
                                    prebuilt_dir=[cache], model_name=slim_name, cpu_ple=True)
                self.assertEqual(final, out_dir / slim_name)
                cmd = run_mock.call_args.args[0]
                self.assertEqual(cmd[:2], ["model_tool", "--combine"])
                self.assertEqual(len(cmd), 2 + 51 + 2)
            manifest = json.loads((out_dir / "model-manifest.json").read_text())
            self.assertEqual(manifest["model"], slim_name)
            self.assertEqual(manifest["network_count"], 51)
            self.assertEqual(manifest["capacity"], 131072)
            self.assertEqual(manifest["ple_layout"], "cpu_w4")
            self.assertEqual(manifest["ple_file"], "ple_w4.bin")
            self.assertEqual(manifest["embed_layout"], "cpu_bf16")
            self.assertEqual(manifest["embed_file"], "embed_bf16.bin")
            self.assertEqual(manifest["rope_layout"], "cpu")
            self.assertTrue(manifest["lm_head_argmax"])

    def test_cpu_ple_w4_and_embed_w8_binary_export_bit_exact(self):
        rng = np.random.default_rng(20261209)
        x_ple = rng.normal(0.0, 0.08, size=(32, 128)).astype(np.float32)
        x_ple[0] = 0.0
        # Bit-exact check vs pack_ple_planes(..., bits=4, fit_scale=True)
        enc_planes, sc_planes = pack_ple_planes(x_ple, 4, fit_scale=True)
        planes = np.unpackbits(enc_planes, axis=-1, bitorder="little").astype(np.float32)
        bw = np.array([1.0, 2.0, 4.0, -8.0], dtype=np.float32)
        ref_ple = (planes * bw[None, :, None]).sum(1) * sc_planes.astype(np.float32)
        raw_ple = pack_ple_w4_rows(x_ple, fit_scale=True)
        self.assertEqual(raw_ple.shape, (32, PLE_W4_ROW_STRIDE))
        got_ple = unpack_ple_w4_rows(raw_ple)
        np.testing.assert_array_equal(got_ple, ref_ple)

        # Bit-exact check vs pack_embedding_groups(..., bits=8)
        x_emb = rng.normal(0.0, 0.1, size=(12, 2048)).astype(np.float32)
        x_emb[0] = 0.0
        u8_ref, sc_ref = pack_embedding_groups(x_emb.reshape(-1, 128), 8)
        ref_emb = ((u8_ref.astype(np.float32) - 128.0) * sc_ref.astype(np.float32)).reshape(12, 2048)
        raw_emb = pack_embed_w8_rows(x_emb, group_size=128)
        self.assertEqual(raw_emb.shape, (12, 2048 + 32))
        got_emb = unpack_embed_w8_rows(raw_emb, hidden_size=2048, group_size=128)
        np.testing.assert_array_equal(got_emb, ref_emb)

        # End-to-end binary file export + header/payload verification
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {"model_type": "qwen4_moe",
                   "text_config": {"ple_layer_ids": [2], "split_ngram_parts": 3, "vocab_size": 12,
                                   "hidden_size": 2048, "eos_token_id": [1, 2]},
                   "vision_config": {"depth": 1}}
            (root / "config.json").write_text(json.dumps(cfg))
            p = "model.language_model.layers.1.ple.ple_embedding."
            s0 = torch.from_numpy(x_ple[:12]).bfloat16()
            s1 = torch.from_numpy(x_ple[12:22]).bfloat16()
            s2 = torch.from_numpy(x_ple[22:32]).bfloat16()
            emb_t = torch.from_numpy(x_emb).bfloat16()
            save_file({
                p + "layer_multipliers": torch.tensor([3, 5, 7], dtype=torch.int64),
                p + "ngram_heads_vocab_sizes": torch.tensor([11, 17], dtype=torch.int64),
                p + "ngram_heads_offsets": torch.tensor([0, 11], dtype=torch.int64),
                f"{p}ngram_embedding.shard_0.weight": s0,
                f"{p}ngram_embedding.shard_1.weight": s1,
                f"{p}ngram_embedding.shard_2.weight": s2,
                "model.language_model.embed_tokens.weight": emb_t,
            }, str(root / "model.safetensors"))

            ple_bin = export_ple_w4_bin(root, root / "ple_w4.bin", workers=2, chunk_rows=7)
            blob = ple_bin.read_bytes()
            self.assertEqual(len(blob), PLE_W4_HEADER_BYTES + 28 * PLE_W4_ROW_STRIDE)
            hdr = struct.unpack("<8I3Q16I16QQ", blob[:PLE_W4_HEADER_BYTES])
            self.assertEqual(hdr[:8], (PLE_W4_MAGIC, 1, 1, 12, 2, 128, PLE_W4_ROW_STRIDE, PLE_W4_HEADER_BYTES))
            self.assertEqual(hdr[8:11], (3, 5, 7))
            self.assertEqual(hdr[11:13], (11, 17))
            self.assertEqual(hdr[27:29], (0, 11))
            self.assertEqual(hdr[43], 28)
            rows_from_bin = np.frombuffer(blob[PLE_W4_HEADER_BYTES:], dtype=np.uint8).reshape(28, PLE_W4_ROW_STRIDE)
            full_bf16_f32 = torch.cat([s0, s1, s2], dim=0)[:28].float().numpy()
            np.testing.assert_array_equal(unpack_ple_w4_rows(rows_from_bin), unpack_ple_w4_rows(pack_ple_w4_rows(full_bf16_f32)))

            emb_bin = export_embed_w8_bin(root, root / "embed_w8.bin", chunk_rows=5)
            eblob = emb_bin.read_bytes()
            self.assertEqual(len(eblob), EMBED_W8_HEADER_BYTES + 12 * 2080)
            ehdr = struct.unpack("<7I9I", eblob[:EMBED_W8_HEADER_BYTES])
            self.assertEqual(ehdr[:7], (EMBED_W8_MAGIC, 1, 12, 2048, 128, 2080, EMBED_W8_HEADER_BYTES))
            erows = np.frombuffer(eblob[EMBED_W8_HEADER_BYTES:], dtype=np.uint8).reshape(12, 2080)
            np.testing.assert_array_equal(unpack_embed_w8_rows(erows), unpack_embed_w8_rows(pack_embed_w8_rows(emb_t.float().numpy())))

            bf16_bin = export_embed_bf16_bin(root, root / "embed_bf16.bin")
            bblob = bf16_bin.read_bytes()
            self.assertEqual(len(bblob), EMBED_BF16_HEADER_BYTES + 12 * 2048 * 2)
            bhdr = struct.unpack("<7I9I", bblob[:EMBED_BF16_HEADER_BYTES])
            self.assertEqual(bhdr[:7], (EMBED_BF16_MAGIC, 1, 12, 2048, 0, 4096, EMBED_BF16_HEADER_BYTES))
            self.assertEqual(bhdr[7:], (0,) * 9)
            brows = np.frombuffer(bblob[EMBED_BF16_HEADER_BYTES:], dtype=np.uint16).reshape(12, 2048)
            np.testing.assert_array_equal(brows, emb_t.contiguous().view(torch.uint16).numpy())

    def test_mrope_128k_bf16_exact_cpu_formula(self):
        cfg = SimpleNamespace(head_dim=256, rope_parameters={"partial_rotary_factor": 0.25, "rope_theta": 1e7, "mrope_section": [11, 11, 10]})
        tp = TextPositions(cfg, 131072)
        inv = (1.0 / (1e7 ** (np.arange(0, 64, 2, dtype=np.float64) / 64.0))).astype(np.float32)
        for p in (0, 1, 37, 2050, 2051, 4096):
            phase = np.float32(p) * inv
            c_cpu = torch.from_numpy(np.concatenate([np.cos(phase), np.cos(phase)])).bfloat16()
            s_cpu = torch.from_numpy(np.concatenate([np.sin(phase), np.sin(phase)])).bfloat16()
            c_ref, s_ref = tp(torch.tensor([p, p, p], dtype=torch.int32))
            self.assertEqual(int((c_cpu.view(torch.uint16) != c_ref.reshape(-1).bfloat16().view(torch.uint16)).sum()), 0)
            self.assertEqual(int((s_cpu.view(torch.uint16) != s_ref.reshape(-1).bfloat16().view(torch.uint16)).sum()), 0)
        for p in (65535, 131070, 131071):
            phase = np.float32(p) * inv
            c_cpu = np.concatenate([np.cos(phase), np.cos(phase)])
            s_cpu = np.concatenate([np.sin(phase), np.sin(phase)])
            c_ref, s_ref = tp(torch.tensor([p, p, p], dtype=torch.int32))
            self.assertLess(float(np.abs(c_cpu - c_ref.reshape(-1).numpy()).max()), 5e-3)
            self.assertLess(float(np.abs(s_cpu - s_ref.reshape(-1).numpy()).max()), 5e-3)


class Qwen4AuxGraphsTest(unittest.TestCase):

    def test_ple_hash_and_row_indices(self):
        mult = [23703573157769, 20109073645365, 8052911324071]
        sizes, eos = [10000019, 10000079, 10000223, 10000339], 248046
        windows = np.random.default_rng(3244).integers(0, 248320, (300, 3), dtype=np.int32)
        windows[:5] = [(0, 0, 0), (248319, 248319, 248319), (1, eos, 248319), (eos, 42, 1), (100000, 65536, 255)]
        eff = windows.copy()
        eff[eff[:, 1] == eos, 2] = eos
        a, b, c = (eff * np.array(mult, dtype=np.int64)).T
        expected = np.stack([a ^ b, a ^ b, a ^ b ^ c, a ^ b ^ c], axis=1) % sizes
        np.testing.assert_array_equal(PleHash(mult, sizes, eos, 248320)(torch.from_numpy(windows)).numpy(), expected)
        rids = RowIndices(mult, sizes, eos, 248320)(torch.from_numpy(windows[:8]))
        self.assertEqual((rids.shape, rids.dtype), ((4, 8), torch.int32))
        np.testing.assert_array_equal(rids.numpy(), expected[:8].T)

    def test_ple_bit_planes_and_mlir_render(self):
        x = np.random.default_rng(41).normal(size=(16, 128)).astype(np.float32)
        x[0], errors = 0, []
        for bits in (3, 4):
            enc, sc = pack_ple_planes(x, bits, fit_scale=True)
            self.assertEqual((enc.shape, sc.dtype), ((16, bits, 16), np.float16))
            planes = np.unpackbits(enc, axis=-1, bitorder="little").astype(np.float32)
            w = np.array([1 << i for i in range(bits)], np.float32)
            w[-1] *= -1
            dec = (planes * w[None, :, None]).sum(1) * sc
            np.testing.assert_array_equal(dec[0], x[0])
            errors.append(np.linalg.norm(dec - x))
            self.assertIn(f"16x{bits}x16xui8", render_ple_lookup_mlir("ple_head_00", 16, 0, bits=bits))
            self.assertIn("8x2048xf32", render_ple_lookup_mlir("ple_head_15", 16, 15, bits=bits))
            q0_mlir = render_ple_quad_mlir("ple_quad_0", 0, [16, 17, 18, 19], 1, bits=bits)
            q3_mlir = render_ple_quad_mlir("ple_quad_3", 12, [16, 17, 18, 19], 8, preceding_quads=3, bits=bits)
            self.assertIn("module.cores = 4", q0_mlir)
            self.assertIn("tensor<1x512xbf16>", q0_mlir)
            self.assertIn("tensor<8x2048xbf16>", q3_mlir)
            self.assertIn("offset=[15,0]", q3_mlir)
        self.assertLess(errors[1], 0.65 * errors[0])
        p3, s3 = pack_three_bit_rows(np.array([[-3, -2, -1, 0, 1, 2, 3, 0]], dtype=np.float32))
        np.testing.assert_array_equal(p3.ravel(), [0b01010101, 0b01100110, 0b00000111])
        self.assertEqual(s3.item(), 1.0)
        r = np.array([[0, 0, 0, 0], [-7, -1, 0, 7], [2, 6, -4, -6]], np.float32)
        packed, sc = pack_rows(r)
        restored = unpack_rows(packed, sc)
        np.testing.assert_array_equal(restored[:2], r[:2])
        self.assertLessEqual(np.max(np.abs(restored[2] - r[2])), sc[2, 0] * 0.51)

    def test_self_contained_ple_shard_slicing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {"model_type": "qwen4_moe",
                   "text_config": {"ple_layer_ids": [2], "split_ngram_parts": 3, "vocab_size": 100, "eos_token_id": 1},
                   "vision_config": {"depth": 1}}
            (root / "config.json").write_text(json.dumps(cfg))
            p, rng = "model.language_model.layers.1.ple.ple_embedding.", torch.Generator().manual_seed(99)
            shards = [torch.randn(10, 128, generator=rng).bfloat16() for _ in range(3)]
            full = torch.cat(shards, dim=0).float().numpy()
            save_file({
                p + "layer_multipliers": torch.tensor([3, 5, 7], dtype=torch.int64),
                p + "ngram_heads_vocab_sizes": torch.tensor([12, 14], dtype=torch.int64),
                p + "ngram_heads_offsets": torch.tensor([0, 12], dtype=torch.int64),
                **{f"{p}ngram_embedding.shard_{i}.weight": shards[i] for i in range(3)},
            }, str(root / "model.safetensors"))
            ctrl = load_ple_controls(root)
            self.assertEqual((ctrl.total_rows, ctrl.counts), (30, [12, 18]))
            packed, scales = pack_ple_head_from_ckpt(root, 12, 18, bits=4, fit_scale=True)
            ref_p, ref_s = pack_ple_planes(full[12:30], 4, fit_scale=True)
            np.testing.assert_array_equal(packed, ref_p)
            np.testing.assert_array_equal(scales, ref_s)

    def test_token_embedding_packing_and_mlir(self):
        x = np.zeros((2, 128), dtype=np.float32)
        x[1] = np.arange(-64, 64)
        codes, scales = pack_embedding_groups(x, 8)
        self.assertEqual((codes.shape, scales.shape, scales.dtype), ((2, 128), (2, 1), np.float16))
        dec = (codes.astype(np.float32) - 128) * scales
        np.testing.assert_array_equal(dec[0], x[0])
        self.assertLess(np.abs(dec - x).max(), 0.26)
        self.assertIn("248320x2048xui8", render_embedding_mlir(248320, 2048, bits=8))
        self.assertIn("248320x1024xui8", render_embedding_mlir(248320, 2048, bits=4))
        self.assertIn("248320x2048xbf16", render_embedding_mlir(248320, 2048, bits=16))
        tiled = render_embedding_mlir(248320, 2048, bits=8, rows_n=1, bf16_tiled=True, cores=4)
        self.assertIn("module.cores = 4", tiled)
        self.assertIn("tensor<1x8192xbf16>", tiled)

    def test_decode_rope_prep_mlir_and_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {
                "text_config": {
                    "head_dim": 256,
                    "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 1e7, "mrope_section": [11, 11, 10]},
                },
                "vision_config": {"depth": 1},
            }
            (root / "config.json").write_text(json.dumps(cfg))
            out = root / "out"
            mp = export_decode_rope_prep(root, out, capacity=64, only_mlir=True)
            text = mp.read_text()
            self.assertIn("module.cores = 4", text)
            self.assertIn("tensor<1x1x1x64xbf16>", text)
            self.assertIn("tensor<1x64xf32>", text)
            npz = np.load(out / "decode_prep/qwen4_decode_prep.npz")
            self.assertEqual(npz["cos_tbl"].shape, (64, 64))
            self.assertEqual(npz["sin_tbl"].shape, (64, 64))
            np.testing.assert_allclose(npz["cos_tbl"][0], np.ones(64, dtype=np.float32), atol=1e-6)
            np.testing.assert_allclose(npz["sin_tbl"][0], np.zeros(64, dtype=np.float32), atol=1e-6)

    def test_mrope_positions_and_multimodal_cursor(self):
        cfg = SimpleNamespace(head_dim=256, rope_parameters={"partial_rotary_factor": 0.25, "rope_theta": 1e7, "mrope_section": [11, 11, 10]})
        p = torch.tensor([2011, 230, 73], dtype=torch.int32)
        lookup = TextPositions(cfg, 2304)
        cos, sin = lookup(p)
        inv = 1 / (1e7**(torch.arange(0, 64, 2).float() / 64))
        phase = (p[0] * inv).clone()
        phase[1:33:3], phase[2:30:3] = p[1] * inv[1:33:3], p[2] * inv[2:30:3]
        torch.testing.assert_close(cos, phase.repeat(2).cos().reshape(1, -1))
        torch.testing.assert_close(sin, phase.repeat(2).sin().reshape(1, -1))

        step, cursor = MultimodalPositionStep(cfg, 2304, (8, 8)), torch.tensor([0], dtype=torch.int32)
        patches = [-1, *range(64), -1, *range(64), -1]
        refs = [[0, 0, 0], *[[1, 1 + h, 1 + w] for h in range(8) for w in range(8)],
                [9, 9, 9], *[[10, 10 + h, 10 + w] for h in range(8) for w in range(8)], [18, 18, 18]]
        for patch, exp in zip(patches, refs):
            c, s, pos, cursor = step(cursor, torch.tensor([patch], dtype=torch.int32))
            ids = torch.tensor(exp, dtype=torch.int32)
            torch.testing.assert_close(pos, ids)
            wc, ws = lookup(ids)
            torch.testing.assert_close(c, wc)
            torch.testing.assert_close(s, ws)
        self.assertEqual(cursor.item(), 19)

    def test_qsa_project_group_and_select_blocks(self):
        prefix = "model.language_model.layers.3.self_attn.indexer."
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_file({
                prefix + "index_qk_proj.weight": torch.tensor([[1., 0.], [0., 1.], [0., 1.], [1., 1.]]),
                prefix + "q_layernorm.weight": torch.zeros(2),
                prefix + "k_layernorm.weight": torch.zeros(2),
            }, str(root / "model.safetensors"))
            cfg = SimpleNamespace(hidden_size=2, indexer_n_heads=1, indexer_head_dim=2,
                                  indexer_compress_ratio=2, indexer_budget=8, rms_norm_eps=1e-6)
            proj = ProjectGroup(cfg, 3, SafetensorsReader(root))
        q, k = proj(torch.tensor([[1., 0.], [1., 0.]]), torch.ones(2, 2), torch.zeros(2, 2))
        torch.testing.assert_close(q[0, 0], torch.tensor([2**0.5, 0.0]), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(k[0], torch.tensor([0.0, 2**0.5]), atol=1e-5, rtol=1e-5)

        sel_cfg = SimpleNamespace(indexer_compress_ratio=4, indexer_budget=8, indexer_head_dim=2)
        keys, query = torch.tensor([[-1., 0.], [1., 0.], [2., 0.], [3., 0.]]), torch.tensor([[1., 0.]])
        np.testing.assert_array_equal(SelectBlocks(sel_cfg, 16)(query, keys, torch.tensor([13.])),
                                      [8, 9, 10, 11, 4, 5, 6, 7, 12, -1, -1])
        out_i32 = SelectBlocks(sel_cfg, 16, as_int=True)(query * 0, keys, torch.tensor([6.]))
        self.assertEqual(out_i32.dtype, torch.int32)
        np.testing.assert_array_equal(out_i32.numpy(), [0, 1, 2, 3, -1, -1, -1, -1, 4, 5, -1])

        # Verify matmul equivalence against broadcast sum and 128K (32768-group) shape/selection
        gen = torch.Generator().manual_seed(128)
        q_ref = torch.randn(8, 32, generator=gen)
        k_ref = torch.randn(256, 32, generator=gen)
        broadcast_scores = (q_ref[:, None, :] * k_ref).sum(-1).relu().sum(0) * (32**-0.5)
        matmul_scores = torch.matmul(q_ref, k_ref.transpose(0, 1)).relu().sum(0) * (32**-0.5)
        torch.testing.assert_close(matmul_scores, broadcast_scores, atol=1e-5, rtol=1e-5)
        sel_128k_cfg = SimpleNamespace(indexer_compress_ratio=4, indexer_budget=2048, indexer_head_dim=128)
        sel_128k = SelectBlocks(sel_128k_cfg, 131072, as_int=True)
        self.assertEqual(len(sel_128k.groups), 32768)
        q_128k = torch.zeros(32, 128)
        q_128k[0, 0] = 1.0
        k_128k = torch.zeros(32768, 128)
        k_128k[32767, 0] = 10.0
        k_128k[12345, 0] = 5.0
        idx_128k = sel_128k(q_128k, k_128k, torch.tensor([131071.])).numpy()
        self.assertEqual(idx_128k.shape, (2051,))
        # count=131071 -> complete=32767 (group 32767 is tail: 131068,131069,131070), top complete group is 12345
        np.testing.assert_array_equal(idx_128k[:4], [12345 * 4 + i for i in range(4)])
        np.testing.assert_array_equal(idx_128k[-3:], [131068, 131069, 131070])

    def test_vision_positions_block_and_normalize(self):
        h, w, c, s = vision_positions(4, 6, 2, 8, 10000.0)
        self.assertEqual((h[:8].tolist(), w[:8].tolist()), ([0, 0, 1, 1, 0, 0, 1, 1], [0, 1, 0, 1, 2, 3, 2, 3]))
        torch.testing.assert_close(c[:, :4], c[:, 4:])
        torch.testing.assert_close(s[:, 2], w.float().sin())
        vc = SimpleNamespace(hidden_size=16, num_heads=2, intermediate_size=24, spatial_merge_size=2)
        vc_cos, vc_sin = VisionPositions(vc, grid=(2, 4))(torch.arange(8, dtype=torch.int32))
        _, _, ref_cos, ref_sin = vision_positions(2, 4, 2, 8, 10000.0)
        torch.testing.assert_close(vc_cos, ref_cos)
        torch.testing.assert_close(vc_sin, ref_sin)

        torch.manual_seed(3246)
        block, x = VisionBlock(vc), torch.randn(8, 16)
        q, k, v = block.attn.qkv(block.norm1(x)).reshape(8, 3, 2, 8).unbind(1)

        def rot(a):
            left, right = a.chunk(2, -1)
            return a * ref_cos[:, None] + torch.cat((-right, left), -1) * ref_sin[:, None]

        out = torch.nn.functional.scaled_dot_product_attention(rot(q).transpose(0, 1), rot(k).transpose(0, 1), v.transpose(0, 1))
        mid = x + block.attn.proj(out.transpose(0, 1).reshape(8, 16))
        expected = mid + block.mlp.linear_fc2(torch.nn.functional.gelu(block.mlp.linear_fc1(block.norm2(mid)), approximate="tanh"))
        torch.testing.assert_close(block(x, ref_cos, ref_sin), expected)
        pix = torch.tensor([[0.0, 255.0, 127.5, 0.0, 255.0, 127.5]])
        torch.testing.assert_close(NormalizePixels([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])(pix), (pix / 255.0 - 0.5) / 0.5)

    def test_batched_prefill_inventory_expert_mlp_and_weight_remap(self):
        layer_types = ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(40)]
        cfg = {"text_config": {"layer_types": layer_types, "heads_per_ngram": 8, "ngram_size": 3},
               "vision_config": {"depth": 27}}
        names = expected_network_names(cfg, ple_layout="cpu_w4", embed_layout="cpu_w8",
                                       rope_layout="cpu", vision_prep="cpu", batched_prefill=True)
        self.assertEqual((len(names), len(set(names))), (57, 57))
        for req in ("qwen4_pf_gdn", "qwen4_pf_hc_add", "qwen4_pf_fa", "qwen4_qsa_score",
                    "qwen4_pf_expert_mlp", "qwen4_pf_expert_mlp_2x"):
            self.assertIn(req, names)
        self.assertEqual(DEFAULT_PREFILL_LENS, (4, 16, 64, 256, 512, 1024, 2048))
        self.assertEqual(DEFAULT_GDN_LENS, (4, 16, 64, 256, 512, 1024))
        self.assertEqual(DEFAULT_EXPERT_MLP_LENS, (16, 32, 64, 128, 256, 512, 1024))
        self.assertEqual(DEFAULT_EXPERT_MLP_2X_LENS, (16, 32, 64, 128, 256))
        self.assertEqual(DEFAULT_FA_CONFIGS, ((4, 2112), (16, 2112), (64, 2112), (256, 2304), (512, 2560)))
        self.assertGreaterEqual(len(DEFAULT_QSA_SCORE_CONFIGS), 15)

        mlir_1x = _render_pf_expert_mlp_mlir(64, 2048, 512, 16, "bm1684x2", "qwen4_pf_expert_mlp", count=1)
        self.assertIn('module.addr_mode = "io_tag"', mlir_1x)
        self.assertIn('module.cores = 4 : i64', mlir_1x)
        self.assertIn('tpu.A16MatMul', mlir_1x)
        mlir_2x = _render_pf_expert_mlp_mlir(64, 2048, 512, 16, "bm1684x2", "qwen4_pf_expert_mlp_2x", count=2)
        self.assertIn('module.outputs = ["down0", "down1"]', mlir_2x)
        self.assertEqual(mlir_2x.count('tpu.A16MatMul'), 6)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Verify monotonic L08..L11 ordering check catches lexicographical L10/L11/L8/L9 traps
            ok_final = root / "ok_stage2.mlir"
            bad_final = root / "bad_stage2.mlir"
            def _mk(order):
                ops, locs = [], []
                idx = 1
                for lid in order:
                    for path, tag in (("tpu.Mlp.1", "mlp_weight"), ("tpu.Mlp.2", "gate.scales_bf16"),
                                      ("tpu.Mlp.5", "mlp_1_weight"), ("tpu.Mlp.6", "up.scales_bf16"),
                                      ("tpu.Mlp.9", "mlp_2_weight"), ("tpu.Mlp.10", "down.scales_bf16")):
                        ops.append(f'  %{idx} = "top.Weight"() {{path = "{path}"}} : () -> tensor<1xbf16, {idx} : i64> loc(#loc{idx})')
                        locs.append(f'#loc{idx} = loc("L{lid:02d}.exp_s0_{tag}")')
                        idx += 1
                return "\n".join(ops + locs) + "\n"
            ok_final.write_text(_mk([8, 9, 10, 11]))
            bad_final.write_text(_mk([10, 11, 8, 9]))
            verify_stage_expert_coeff_order(ok_final, 8)
            with self.assertRaises(ValueError):
                verify_stage_expert_coeff_order(bad_final, 8)

            # Legacy Split-2 MoE weight layout helper still works
            ne, hidden, inter, lanes = 2, 256, 512, 16
            prefix = "model.language_model.layers.0."
            rng = torch.Generator().manual_seed(3402)
            save_file({
                prefix + "mlp.experts.gate_up_proj": torch.randn(ne, 2 * inter, hidden, generator=rng),
                prefix + "mlp.experts.down_proj": torch.randn(ne, hidden, inter, generator=rng),
            }, str(root / "model.safetensors"))
            wd = {}
            add_expert_weights_split2(wd, SafetensorsReader(root), prefix, "L0.", ne, hidden, inter, lanes, pack_expert_w4)
            for sp in (0, 1):
                self.assertEqual(wd[f"L0.exp_s{sp}_gate.qweight"].shape, (ne, inter // 2, hidden // 2))
                self.assertEqual(wd[f"L0.exp_s{sp}_down.scales"].shape, (ne, (inter // 2) // 128, hidden))

            # Weight address remapping for zero-duplication model_tool --combine
            stage_mlir = root / "stage.mlir"
            pf_mlir = root / "pf.mlir"
            out_mlir = root / "out.mlir"
            stage_mlir.write_text(
                'module @st attributes {module.coeff_addr = 4294967296 : i64, module.coeff_size = 8192 : i64, module.weight_file = "stage_w.npz"} {\n'
                '  func.func @subfunc_0() {\n'
                '    %0 = "top.Weight"() {do_compress = false} : () -> tensor<64x64xbf16, 4294967296 : i64> loc(#loc1)\n'
                '    %1 = "top.Weight"() {do_compress = false} : () -> tensor<64x64xbf16, 4294971392 : i64> loc(#loc2)\n'
                '    return\n'
                '  }\n'
                '}\n#loc1 = loc("L00.w1")\n#loc2 = loc("L01.w2")\n'
            )
            pf_mlir.write_text(
                'module @pf attributes {module.coeff_addr = 4294967296 : i64, module.coeff_size = 4096 : i64, module.weight_file = "pf_w.npz"} {\n'
                '  func.func @subfunc_0() {\n'
                '    %0 = "top.Weight"() {do_compress = false} : () -> tensor<64x64xbf16, 4294975488 : i64> loc(#loc9)\n'
                '    return\n'
                '  }\n'
                '}\n#loc9 = loc("L00.w1")\n'
            )
            ca, cs, wf, _, by_name, _ = parse_final_mlir_weights(stage_mlir.read_text())
            self.assertEqual((ca, cs, wf), (4294967296, 8192, "stage_w.npz"))
            self.assertEqual(by_name["L00.w1"], ("64x64xbf16", 4294967296))
            remap_final_mlir_to_stage(pf_mlir, stage_mlir, "/abs/stage_w.npz", out_mlir)
            remapped = out_mlir.read_text()
            self.assertIn("4294967296 : i64", remapped)
            self.assertNotIn("4294975488 : i64", remapped)
            self.assertIn("module.coeff_size = 8192 : i64", remapped)
            self.assertIn('module.weight_file = "/abs/stage_w.npz"', remapped)
            self.assertIn("L01.w2", remapped)

    def test_prefill_1024_stage_contract_manifest_and_zero_weight_overhead(self):
        # 1) Ascending 4-aligned static prefill ladder with 1024 included
        self.assertIn(1024, DEFAULT_PREFILL_LENS)
        self.assertEqual(list(DEFAULT_PREFILL_LENS), sorted(DEFAULT_PREFILL_LENS))
        self.assertTrue(all(L >= 4 and L % 4 == 0 for L in DEFAULT_PREFILL_LENS))

        # 2) FA slices cover L=1024 cleanly in both causal (mq=512, mk>=2051) and QSA (mq=256, mk>=2304)
        self.assertTrue(any(mq == 512 and 1024 % mq == 0 and mk >= 2051 for mq, mk in DEFAULT_FA_CONFIGS))
        self.assertTrue(any(mq == 256 and 1024 % mq == 0 and mk >= 2048 + 256 for mq, mk in DEFAULT_FA_CONFIGS))
        # 3) QSA score configs cover <= 40K (40960 / 4 = 10240 groups <= 16384) for every mq
        for req_mq in (4, 16, 64, 256):
            max_g = max(g for mq, g in DEFAULT_QSA_SCORE_CONFIGS if mq == req_mq)
            self.assertGreaterEqual(max_g, 10240)
        self.assertIn((256, 16384), DEFAULT_QSA_SCORE_CONFIGS)

        # 4) combine_all records 1024 in model-manifest.json and keeps 137-net inventory
        layer_types = ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(40)]
        cfg = {"text_config": {"layer_types": layer_types, "vocab_size": 248320, "heads_per_ngram": 8, "ngram_size": 3},
               "vision_config": {"depth": 27}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt, out_dir, cache = root / "ckpt", root / "out", root / "cache"
            for d in (ckpt, out_dir, cache):
                d.mkdir()
            (ckpt / "config.json").write_text(json.dumps(cfg))
            for name in expected_network_names(cfg, ple_layout="cpu_w4", embed_layout="cpu_w8",
                                               rope_layout="cpu", vision_prep="cpu", batched_prefill=True):
                (cache / f"{name}.bmodel").write_bytes(b"stub")
            with mock.patch("llm.Qwen4Fused4Core.subprocess.run") as run_mock, \
                 mock.patch("llm.Qwen4Fused4Core.subprocess.check_output",
                            return_value="net 0: [test] static\nstage 0, core num: 4\nhost mem size: 0"):
                combine_all(out_dir, ckpt, capacity=131072, windows=stage_windows(131072),
                            prebuilt_dir=[cache], model_name="batched1024.bmodel",
                            cpu_ple=True, batched_prefill=True)
                self.assertEqual(run_mock.call_args.args[0][:2], ["model_tool", "--combine"])
            manifest = json.loads((out_dir / "model-manifest.json").read_text())
            self.assertEqual(manifest["network_count"], 137)
            self.assertEqual(manifest["prefill_lens"], [4, 16, 64, 256, 512, 1024, 2048])

            # 5) Remapping an L=1024 pre/mid final.mlir to stage_s coeff_mem adds 0 weight bytes
            stage_mlir = root / "stage_s.mlir"
            pf1024_mlir = root / "pf_L0_pre_n1024_final.mlir"
            out_mlir = root / "pf_L0_pre_n1024_remapped.mlir"
            stage_mlir.write_text(
                'module @qwen4_stage_0 attributes {module.coeff_addr = 4294967296 : i64, module.coeff_size = 16384 : i64, module.weight_file = "stage_w.npz"} {\n'
                '  func.func @subfunc_0() {\n'
                '    %0 = "top.Weight"() {do_compress = false} : () -> tensor<2048x8192xbf16, 4294967296 : i64> loc(#loc1)\n'
                '    %1 = "top.Weight"() {do_compress = false} : () -> tensor<256x512x1024xui8, 4294975488 : i64> loc(#loc2)\n'
                '    return\n'
                '  }\n'
                '}\n#loc1 = loc("L00.in_proj_qkv.weight")\n#loc2 = loc("L00.exp_s0_gate.qweight")\n'
            )
            pf1024_mlir.write_text(
                'module @qwen4_pf_L0_pre attributes {module.coeff_addr = 4294967296 : i64, module.coeff_size = 8192 : i64, module.weight_file = "pf1024_w.npz"} {\n'
                '  func.func @subfunc_0(%arg0: tensor<1x1024x8192xbf16>) {\n'
                '    %0 = "top.Weight"() {do_compress = false} : () -> tensor<2048x8192xbf16, 4294967296 : i64> loc(#loc3)\n'
                '    return\n'
                '  }\n'
                '}\n#loc3 = loc("L00.in_proj_qkv.weight")\n'
            )
            matched, injected, coeff_sz = remap_final_mlir_to_stage(
                pf1024_mlir, stage_mlir, "/abs/stage_w.npz", out_mlir
            )
            self.assertEqual((matched, injected, coeff_sz), (1, 1, 16384))
            remapped_1024 = out_mlir.read_text()
            self.assertIn("module.coeff_size = 16384 : i64", remapped_1024)
            self.assertIn("tensor<1x1024x8192xbf16>", remapped_1024)
            self.assertIn("L00.exp_s0_gate.qweight", remapped_1024)

        # 6) CLI default --prefill_lens matches DEFAULT_PREFILL_LENS (includes 1024)
        src_core = (_PY_ROOT / "llm/Qwen4Fused4Core.py").read_text()
        self.assertNotIn('default="4,16,64,256,512,2048"', src_core)

    def test_block_recursive_gdn_triangular_inverse_bf16_stability(self):
        C = 64
        rng = np.random.default_rng(42)
        k = rng.normal(0.0, 0.25, size=(C, 32)).astype(np.float32)
        k = k / (np.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)
        # Coherent keys + strict lower triangular decay
        k = 0.7 * k[0:1] + 0.3 * k
        k = k / (np.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)
        L = np.tril(k @ k.T * 0.5, k=-1).astype(np.float32)
        ref = np.linalg.inv(np.eye(C, dtype=np.float32) + L)
        L_bf = torch.from_numpy(L).bfloat16()
        eye_bf = torch.eye(C, dtype=torch.bfloat16)
        masks = []
        for s in range(6):
            bs = 1 << s
            m = torch.zeros((C, C), dtype=torch.bfloat16)
            for r in range(C):
                for c in range(C):
                    if (r // (2 * bs) == c // (2 * bs)) and ((r % (2 * bs)) >= bs) and ((c % (2 * bs)) < bs):
                        m[r, c] = 1.0
            masks.append(m)
        A = eye_bf - (L_bf * masks[0])
        for s in range(1, 6):
            Ls = L_bf * masks[s]
            A = A - (A @ Ls) @ A
        got = A.float().numpy()
        cos = float(np.dot(ref.ravel(), got.ravel()) / (np.linalg.norm(ref) * np.linalg.norm(got)))
        self.assertGreater(cos, 0.9999)

    def test_p1_shift_stage_inventory_and_manifest(self):
        layer_types = ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(40)]
        cfg = {"text_config": {"layer_types": layer_types, "vocab_size": 248320, "heads_per_ngram": 8, "ngram_size": 3},
               "vision_config": {"depth": 27}}
        names = expected_network_names(cfg, ple_layout="cpu_w4", embed_layout="cpu_w8",
                                       rope_layout="cpu", vision_prep="cpu", shift_stage=True)
        # 11 shift stages + 1 lm_head + 9 weight-free prefill/QSA nets + 10 qsa_group + 1 qsa_select + 29 vision = 61 parts
        # + 80 bundled per-layer prefill nets (7 in head + 9*8 in shift_stage + 1 in tail) = 141 total nets
        self.assertEqual((len(names), len(set(names))), (61, 61))
        self.assertIn("qwen4_shift_head", names)
        self.assertIn("qwen4_shift_tail", names)
        for s in range(9):
            self.assertIn(f"qwen4_shift_stage_{s}", names)
        self.assertNotIn("qwen4_stage_0", names)
        for p1_net in ("qwen4_qsa_kv_gather", "qwen4_pf_expert_mlp_4x", "qwen4_pf_row_gather"):
            self.assertIn(p1_net, names)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt, out_dir, cache = root / "ckpt", root / "out", root / "cache"
            for d in (ckpt, out_dir, cache):
                d.mkdir()
            (ckpt / "config.json").write_text(json.dumps(cfg))
            for name in names:
                (cache / f"{name}.bmodel").write_bytes(b"stub")
            with mock.patch("llm.Qwen4Fused4Core.subprocess.run") as run_mock, \
                 mock.patch("llm.Qwen4Fused4Core.subprocess.check_output",
                            return_value="net 0: [test] static\nstage 0, core num: 4\nhost mem size: 0"):
                combine_all(out_dir, ckpt, capacity=131072, windows=stage_windows(131072),
                            prebuilt_dir=[cache], model_name="p1_shift.bmodel",
                            cpu_ple=True, shift_stage=True)
                self.assertEqual(run_mock.call_args.args[0][:2], ["model_tool", "--combine"])
            manifest = json.loads((out_dir / "model-manifest.json").read_text())
            self.assertEqual(manifest["network_count"], 141)
            self.assertTrue(manifest["shift_stage"])
            self.assertTrue(manifest["expert_mlp_packed_scales"])
            self.assertTrue(manifest["qsa_bf16_io"])
            self.assertTrue(manifest["qsa_kv_gather"])
            self.assertEqual(manifest["expert_mlp_4x_lens"], list(DEFAULT_EXPERT_MLP_4X_LENS))
            self.assertEqual(manifest["pf_row_gather_lens"], list(DEFAULT_PF_ROW_GATHER_LENS))
            self.assertEqual(manifest["gdn_lens"], list(DEFAULT_GDN_LENS))
            self.assertIn(1024, DEFAULT_GDN_LENS)
            self.assertIn((1, 12288), DEFAULT_QSA_SCORE_CONFIGS)
            self.assertIn((256, 12288), DEFAULT_QSA_SCORE_CONFIGS)

    def test_packed_4x_expert_mlp_mlir_18_io_and_gather_emitters(self):
        mlir4 = _render_pf_expert_mlp_packed_mlir(64, 2048, 512, 16, "bm1684x2", "qwen4_pf_expert_mlp_4x", count=4)
        self.assertIn('module.addr_mode = "io_tag"', mlir4)
        self.assertIn('module.weight_file = ""', mlir4)
        self.assertIn("tensor<4x64x2048xbf16>", mlir4)
        self.assertIn("tensor<3x16384xbf16>", mlir4)
        # 1 x_all + 4 * (gw, uw, dw, s_gud) = 17 inputs + 1 output = 18 IOs (<= 26 CV84X6 IO_TAG limit)
        self.assertEqual(mlir4.count('"top.Input"'), 17)
        self.assertEqual(mlir4.count('"tpu.A16MatMul"'), 12)
        self.assertNotIn("zp_gu", mlir4)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt, out_dir = root / "ckpt", root / "out"
            ckpt.mkdir()
            out_dir.mkdir()
            cfg = {"text_config": {"hidden_size": 2048, "indexer_compress_ratio": 4,
                                   "num_key_value_heads": 2, "head_dim": 256}}
            (ckpt / "config.json").write_text(json.dumps(cfg))
            rg_mlirs = build_pf_row_gather(ckpt, out_dir, chip="bm1684x2", only_mlir=True)
            self.assertEqual(len(rg_mlirs), len(DEFAULT_PF_ROW_GATHER_LENS))
            self.assertIn('"tpu.Gather"', rg_mlirs[0].read_text())
            kv_mlirs = build_qsa_kv_gather(ckpt, out_dir, chip="bm1684x2", only_mlir=True)
            self.assertEqual(len(kv_mlirs), len(DEFAULT_QSA_KV_GATHER_ARCH_GROUPS) * len(DEFAULT_QSA_KV_GATHER_COUNTS))
            kv_txt = kv_mlirs[0].read_text()
            self.assertIn('module.addr_mode = "io_tag"', kv_txt)
            self.assertEqual(kv_txt.count('"tpu.Gather"'), 2)

    def test_verify_shift_stage_expert_coeff_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "shift_head_final.mlir"
            lines = []
            locs = []
            lid_i = 1
            for lid in (0, 1, 2):
                for path in ("tpu.Mlp.1", "tpu.Mlp.2", "tpu.Mlp.5", "tpu.Mlp.6", "tpu.Mlp.9", "tpu.Mlp.10"):
                    lines.append(f'  %{lid_i} = "top.Weight"() {{path = "{path}"}} : () -> tensor<1xui8> loc(#loc{lid_i})')
                    locs.append(f'#loc{lid_i} = loc("L{lid:02d}.exp_s0_gate.qweight")')
                    lid_i += 1
            p.write_text("\n".join(lines + locs) + "\n")
            verify_shift_stage_expert_coeff_order(p, [0, 1, 2])
            with self.assertRaises(ValueError):
                verify_shift_stage_expert_coeff_order(p, [0, 2, 1])

    def test_schur_apply_gdn_inverse_parity(self):
        C = 64
        H = C // 2
        rng = np.random.default_rng(99)
        k = rng.normal(0.0, 0.25, size=(C, 32)).astype(np.float32)
        k = k / (np.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)
        L = np.tril(k @ k.T * 0.5, k=-1).astype(np.float32)
        X = rng.normal(0.0, 0.5, size=(C, 16)).astype(np.float32)
        ref = np.linalg.solve(np.eye(C, dtype=np.float32) + L, X)
        # Invert only up to 32x32 diagonal blocks B0, B1, then Schur-apply on X
        B0 = np.linalg.inv(np.eye(H, dtype=np.float32) + L[:H, :H])
        B1 = np.linalg.inv(np.eye(H, dtype=np.float32) + L[H:, H:])
        Cb = L[H:, :H]
        Y0 = B0 @ X[:H]
        Y1 = B1 @ (X[H:] - Cb @ Y0)
        got = np.concatenate([Y0, Y1], axis=0)
        np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)

    def test_tier2_qsa_score_4core_split_bf16_out_and_anti_jump_ladder(self):
        # 1) Anti-power-of-2-jump mq=1 G_pad ladder (multiples of 256 up to 32768)
        mq1_gs = [g for mq, g in DEFAULT_QSA_SCORE_CONFIGS if mq == 1]
        self.assertEqual(mq1_gs, sorted(set(mq1_gs)))
        self.assertTrue(all(g % 256 == 0 for g in mq1_gs))
        for req_g in (1024, 1536, 2048, 3072, 4096, 4608, 6144, 8192, 8704, 10752, 12288, 16384, 16896, 20480, 24576, 32768):
            self.assertIn(req_g, mq1_gs)

        # 2) mq=1 & mq=16 use q4 @ k4^T with 4-batch G_pad split and optional BF16 output
        m1_bf16 = _render_qsa_score_bf16_mlir(1, 20480, 4, 128, "bm1684x2", bf16_output=True)
        self.assertIn('module.addr_mode = "io_tag"', m1_bf16)
        self.assertIn('module.cores = 4 : i64', m1_bf16)
        self.assertIn('module.outputs = ["gmax"]', m1_bf16)
        self.assertIn("shape = [4, 5120, 128]", m1_bf16)
        self.assertIn("(tensor<4x4x128xbf16>, tensor<4x5120x128xbf16>", m1_bf16)
        self.assertIn("-> tensor<20480xbf16>", m1_bf16)
        self.assertNotIn('"tpu.Cast"', m1_bf16)

        m1_f32 = _render_qsa_score_bf16_mlir(1, 20480, 4, 128, "bm1684x2", bf16_output=False)
        self.assertIn('module.outputs = ["gmax_f32"]', m1_f32)
        self.assertIn('"tpu.Cast"', m1_f32)
        self.assertIn("-> tensor<20480xf32>", m1_f32)

        m16 = _render_qsa_score_bf16_mlir(16, 8192, 4, 128, "bm1684x2", bf16_output=True)
        self.assertIn("(tensor<4x64x128xbf16>, tensor<4x2048x128xbf16>", m16)

        # 3) mq>=64 uses k4 @ q4^T for high TIU utilization during prefill
        m256 = _render_qsa_score_bf16_mlir(256, 20480, 4, 128, "bm1684x2", bf16_output=True)
        self.assertIn("(tensor<4x5120x128xbf16>, tensor<4x1024x128xbf16>", m256)
        self.assertIn("axes = [3]", m256)
        self.assertIn("axes = [2]", m256)

        # 4) Exact mathematical equivalence of both 4-batch factorizations vs reference flat matmul
        gen = torch.Generator().manual_seed(3447)
        for mq, gpad in ((1, 1024), (16, 1024), (64, 1024)):
            q = torch.randn(mq, 4, 128, generator=gen)
            k = torch.randn(gpad, 128, generator=gen)
            scale = 128 ** -0.5
            ref = torch.matmul(q.reshape(mq * 4, 128), k.T).relu().reshape(mq, 4, gpad).sum(1).mul(scale).amax(0)
            k4 = k.reshape(4, gpad // 4, 128)
            q4 = q.reshape(1, mq * 4, 128).expand(4, mq * 4, 128)
            if mq < 64:
                got = torch.matmul(q4, k4.transpose(1, 2)).relu().reshape(4, mq, 4, gpad // 4).sum(2).mul(scale).amax(1).reshape(gpad)
            else:
                got = torch.matmul(k4, q4.transpose(1, 2)).relu().reshape(4, gpad // 4, mq, 4).sum(3).mul(scale).amax(2).reshape(gpad)
            torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)

    def test_tier2_qsa_kv_gather_small_n_and_qsa_group_q1_stage(self):
        self.assertEqual(DEFAULT_QSA_KV_GATHER_COUNTS, (4, 8, 16, 32, 64, 513, 576))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt, out_dir = root / "ckpt", root / "out"
            ckpt.mkdir()
            out_dir.mkdir()
            cfg = {
                "text_config": {
                    "hidden_size": 256, "indexer_n_heads": 4, "indexer_head_dim": 64,
                    "indexer_compress_ratio": 4, "rms_norm_eps": 1e-6, "head_dim": 256,
                    "rope_parameters": {"partial_rotary_factor": 0.25},
                    "layer_types": ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(40)],
                    "vocab_size": 248320, "heads_per_ngram": 8, "ngram_size": 3,
                },
                "vision_config": {"depth": 27},
            }
            (ckpt / "config.json").write_text(json.dumps(cfg))
            prefix = "model.language_model.layers.3.self_attn.indexer."
            save_file({
                prefix + "index_qk_proj.weight": torch.randn((4 + 1) * 64, 256),
                prefix + "q_layernorm.weight": torch.zeros(64),
                prefix + "k_layernorm.weight": torch.zeros(64),
            }, str(ckpt / "model.safetensors"))

            # Verify MLIRImporter-based emit_q1 emits 3 MLIR stages when tpu_mlir is present
            try:
                import tpu_mlir  # noqa: F401
                has_tpu_mlir = True
            except ModuleNotFoundError:
                has_tpu_mlir = False
            if has_tpu_mlir:
                mlirs = build_qsa_group_batched(ckpt, 3, out_dir, bf16_io=True, emit_q1=True, chip="bm1684x2", only_mlir=True)
                self.assertEqual(len(mlirs), 3)
                q1_txt = mlirs[2].read_text()
                self.assertIn("tensor<1x256xf32>", q1_txt)
                self.assertIn("tensor<1x4x64xf32>", q1_txt)
                self.assertNotIn("k_weight", q1_txt)
                self.assertNotIn("k_proj", q1_txt)

            # Verify manifest includes Tier-2 QSA flags and keeps 141-net inventory
            cache = root / "cache"
            cache.mkdir()
            for name in expected_network_names(cfg, ple_layout="cpu_w4", embed_layout="cpu_w8",
                                               rope_layout="cpu", vision_prep="cpu", shift_stage=True):
                (cache / f"{name}.bmodel").write_bytes(b"stub")
            with mock.patch("llm.Qwen4Fused4Core.subprocess.run"), \
                 mock.patch("llm.Qwen4Fused4Core.subprocess.check_output",
                            return_value="net 0: [test] static\nstage 0, core num: 4\nhost mem size: 0"):
                combine_all(out_dir, ckpt, capacity=131072, windows=stage_windows(131072),
                            prebuilt_dir=[cache], model_name="tier2_qsa.bmodel",
                            cpu_ple=True, shift_stage=True)
            manifest = json.loads((out_dir / "model-manifest.json").read_text())
            self.assertEqual(manifest["network_count"], 141)
            self.assertEqual(manifest["lm_head_quantize"], "BF16")
            with self.assertRaisesRegex(ValueError, "lm_head_quantize"):
                build_decode_batches(ckpt, root / "extend", out_dir / manifest["model"],
                                     cache, "cb.bmodel", "cv84x6", lm_quantize="W4BF16")
            self.assertTrue(manifest["qsa_score_bf16_out"])
            self.assertTrue(manifest["qsa_group_q1_stage"])
            self.assertEqual(manifest["qsa_kv_gather_counts"], [4, 8, 16, 32, 64, 513, 576])


if __name__ == "__main__":
    unittest.main()
