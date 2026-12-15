"""Contracts for Qwen3.8 static export, independent of a downloaded checkpoint."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm"))


def config():
    return dict(model_type='qwen3_5', text_config=dict(
        hidden_size=5120, intermediate_size=17408, num_hidden_layers=64,
        layer_types=['linear_attention'] * 3 + ['full_attention'],
        num_attention_heads=24, num_key_value_heads=4, head_dim=256,
        linear_num_key_heads=16, linear_num_value_heads=48,
        linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
        vocab_size=248320, mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False,
        rms_norm_eps=1e-6, max_position_embeddings=262144),
        quantization_config=dict(quant_method='auto-round', packing_format='auto_round:auto_gptq',
                                 bits=4, group_size=128, sym=True))


class ExportTest(unittest.TestCase):
    def setUp(self):
        import Qwen3_8Fused4Core as q
        self.q = q
        self.cfg = config()
        self.cfg["text_config"]["layer_types"] *= 16

    def test_non_mtp_or_wrong_attention_grouping_rejected(self):
        self.q.validate(self.cfg)
        for key in ['num_key_value_heads', 'mtp_num_hidden_layers', 'linear_num_value_heads']:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.q.validate(dict(self.cfg, text_config=dict(self.cfg['text_config'], **{key: 2})))

    def test_window_boundaries_and_last_bucket(self):
        wins = self.q.windows(131072)
        for n in [2048, 4096, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 98304]:
            self.assertEqual(next(w for w in wins if w > n), n+256)
        self.assertEqual(self.q.windows(1000), (64, 256, 1000))
        self.assertEqual(wins[-1], 131072)
        with self.assertRaises(ValueError):
            self.q.windows(131073)

    def test_quantization_must_preserve_group_and_zero_point(self):
        for key, value in [('group_size', 32), ('bits', 8), ('packing_format', 'auto_round:auto_awq')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.q.validate(dict(self.cfg, quantization_config=dict(self.cfg['quantization_config'], **{key: value})))
        ct_qcfg = dict(
            quant_method='compressed-tensors',
            format='pack-quantized',
            config_groups=dict(group_0=dict(weights=dict(
                num_bits=4, group_size=128, symmetric=True, type='int', strategy='group',
            ))),
        )
        self.q.validate(dict(self.cfg, quantization_config=ct_qcfg))
        for key, bad_val in [('num_bits', 8), ('group_size', 64), ('symmetric', False)]:
            bad_w = dict(ct_qcfg['config_groups']['group_0']['weights'], **{key: bad_val})
            bad_q = dict(ct_qcfg, config_groups=dict(group_0=dict(weights=bad_w)))
            with self.subTest(ct_key=key), self.assertRaises(ValueError):
                self.q.validate(dict(self.cfg, quantization_config=bad_q))

    def test_mtp_head_reuses_vocab_without_applying_main_norm_twice(self):
        import numpy as np
        gain = self.q.shared_head_gain(np.array([1., 3.]), np.array([0., 1.]))
        np.testing.assert_allclose(gain, [0.5, 0.5])
        with self.assertRaises(ValueError):
            self.q.shared_head_gain(np.array([-1.]), np.array([0.]))

    def test_mtp_rejects_missing_norm_or_unquantized_projection(self):
        with self.assertRaisesRegex(ValueError, 'mtp'):
            self.q.validate_mtp_keys(set())
        base_keys = {
            'mtp.norm.weight', 'mtp.pre_fc_norm_hidden.weight',
            'mtp.pre_fc_norm_embedding.weight', 'mtp.fc.weight',
            'mtp.layers.0.input_layernorm.weight', 'mtp.layers.0.post_attention_layernorm.weight',
            'mtp.layers.0.self_attn.k_norm.weight', 'mtp.layers.0.self_attn.q_norm.weight',
        }
        projs = ['mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj',
                 'self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj']
        # RedHatAI native BF16 MTP keys accepted
        self.q.validate_mtp_keys(base_keys | {f'mtp.layers.0.{p}.weight' for p in projs})
        # AutoRound GPTQ INT4 MTP keys accepted
        self.q.validate_mtp_keys(base_keys | {f'mtp.layers.0.{p}.{s}' for p in projs for s in ('qweight', 'scales', 'qzeros')})
        # Missing one projection fails
        with self.assertRaisesRegex(ValueError, 'missing mtp'):
            self.q.validate_mtp_keys(base_keys | {f'mtp.layers.0.{p}.weight' for p in projs[:-1]})

    def test_mtp_qtable_preserves_mt_fc_and_bf16_mtp_projections(self):
        self.assertEqual(
            self.q.mtp_pre_qtable_lines({'L00.qkv_proj': ('w4', 5120, 14336, 128)}),
            ['mt_fc BF16\n'],
        )
        self.assertEqual(
            self.q.mtp_pre_qtable_lines({'L00.qkv_proj': ('f32', 5120, 14336, 128)}),
            ['mt_fc BF16\n', 'L00.qkv_proj BF16\n'],
        )
        bf16_post_keys = {
            'mtp.layers.0.self_attn.o_proj.weight',
            'mtp.layers.0.mlp.gate_proj.weight',
            'mtp.layers.0.mlp.up_proj.weight',
            'mtp.layers.0.mlp.down_proj.weight',
        }
        self.assertTrue(self.q.mtp_post_is_bf16(bf16_post_keys))
        self.assertFalse(self.q.mtp_post_is_bf16({'mtp.layers.0.self_attn.o_proj.qweight'}))
        self.assertEqual(
            self.q.mtp_post_qtable_lines({}, bf16_rt=True),
            ['mtp.o_proj BF16\n', 'mtp.mlp_gate BF16\n', 'mtp.mlp_up BF16\n', 'mtp.mlp_down BF16\n'],
        )
        self.assertEqual(
            self.q.mtp_post_qtable_lines({'L00.o_proj': ('w4', 6144, 5120, 128)}, bf16_rt=False),
            [],
        )

    def test_compiled_mtp_handoff_needs_bf16_gate(self):
        with self.assertRaisesRegex(ValueError, "gate"):
            self.q.validate_aux_info('net 2: [qwen38_mtp_post]  static\ninput: gate, [1, 1, 6144], float32, scale: 1')
        self.q.validate_aux_info('net 2: [qwen38_mtp_post]  static\ninput: gate, [1, 1, 6144], bfloat16, scale: 1')

    def test_manifest_has_all_verify_windows_and_shared_lm(self):
        self.cfg["vision_config"] = {}
        default_m = self.q.manifest(self.cfg)
        self.assertEqual(default_m["lm_head_quantize"], "bf16")
        self.assertEqual(default_m["embed_layout"], "cpu_bf16")
        self.assertEqual(default_m["embed_file"], "embed_bf16.bin")
        self.assertEqual(default_m["model"], "qwen3.8-27b_vit_bf16lm_seq131072_fused4.bmodel")
        for lm in ("BF16", "W4BF16", "W8BF16"):
            m = self.q.manifest(self.cfg, lm)
            self.assertEqual(m["network_count"], 153)
            self.assertEqual(m["mtp_seed_norm"], "mtp_norm.bin")
            self.assertTrue(m["has_vit"])
            self.assertTrue(m["vit_static"])
            self.assertEqual(m["vit_buckets"], [256, 576, 768, 1024, 1536, 2304])
            self.assertTrue(all(mq >= 256 for mq, _ in m["fa_causal_configs"]))
            self.assertEqual(m["indexer"], "qwen38-dense-fused4")
            self.assertEqual(m["lm_head_quantize"], lm.lower())
            self.assertEqual([k for q, k in m["fa_configs"] if q == 1], list(self.q.WINDOWS))
            self.assertIn("_seq131072_", m["model"])

    def test_checksums_cover_only_volume_and_are_repeatable(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "embed_w8.bin").write_bytes(b"abc")
            (folder / "model.log").write_text("log")
            self.q.checksums(folder)
            self.q.checksums(folder)
            sums = json.loads((folder / "checksums.json").read_text())
            self.assertEqual(list(sums), ["embed_w8.bin"])
            self.assertEqual(sums["embed_w8.bin"]["md5"], "900150983cd24fb0d6963f7d28e17f72")

    def test_all_networks_including_vit_require_static_addr_mode_2(self):
        example = ('net 0: [qwen35_shift_head]  static\naddr mode: 2\nstage 0, core num: 4\n'
                   'net 1: [vit]  static\naddr mode: 2\nstage 0, core num: 4\nhost mem size: 0 (weight: 0)\n')
        self.q.validate_layout(example)
        dynamic_vit = ('net 0: [qwen35_shift_head]  static\naddr mode: 2\nstage 0, core num: 4\n'
                       'net 1: [vit]  dynamic\nstage 0, core num: 4\nhost mem size: 0 (weight: 0)\n')
        with self.assertRaises(ValueError):
            self.q.validate_layout(dynamic_vit)
        for wrong in ('addr mode: 1', '', 'addr mode: 0'):
            with self.assertRaises(ValueError):
                self.q.validate_layout(example.replace('addr mode: 2', wrong, 1))
        with self.assertRaises(ValueError):
            self.q.validate_layout(example.replace('core num: 4', 'core num: 1', 1))

    def test_stage_rebinding_maps_both_fa_boundaries(self):
        for source, target in [('qwen35_shift_stage_0', 'qwen35_shift_stage_14'),
                               ('qwen35_pf_L3_post', 'qwen35_pf_L59_post'),
                               ('qwen35_pf_L7_pre', 'qwen35_pf_L63_pre')]:
            self.assertEqual(self.q.stage_name(source, 14), target)
        for wrong in ['vit', 'qwen35_pf_L7_post', 'qwen35_shift_stage_1']:
            with self.assertRaises(ValueError):
                self.q.stage_name(wrong, 1)

    def test_rebinding_requires_compiler_layout_and_identical_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'example.bmodel'
            path.write_bytes(b'invalid' * 100)
            with self.assertRaisesRegex(ValueError, 'header'):
                self.q.bind_stage(path, path, 1, Path(tmp) / 'out.bmodel')

    def test_batch_inventory_preserves_single_row_graphs(self):
        self.cfg["vision_config"] = {}
        for lm in ("BF16", "W4BF16"):
            base = self.q.manifest(self.cfg, lm)
            extended = self.q.batch_manifest(self.cfg, base)
            self.assertEqual(extended["network_count"], 190)
            self.assertEqual(extended["decode_batches"], [2, 4])
            self.assertEqual(base["network_count"], 153)
            for key in ("windows", "verify_rows", "mtp_seed_norm", "lm_head_quantize"):
                self.assertEqual(extended[key], base[key])
        base = self.q.manifest(self.cfg, "BF16")
        extended = self.q.batch_manifest(self.cfg, base)
        for bad in (extended, dict(base, hidden_size=4096), dict(base, network_count=152)):
            with self.assertRaises(ValueError):
                self.q.batch_manifest(self.cfg, bad)
