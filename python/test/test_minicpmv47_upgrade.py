"""Unit tests for MiniCPM-V-4.7-35B-A3B offline lossless upgrade exporter."""
import sys
import types
import unittest
from pathlib import Path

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
from llm import MiniCPMV4_7Upgrade as up


class MiniCPMV4_7UpgradeTest(unittest.TestCase):

    def test_causal_configs_and_mask_configs(self):
        self.assertEqual(len(mc47.DEFAULT_FA_CAUSAL_CONFIGS), 12)
        self.assertIn((2048, 2048), mc47.DEFAULT_FA_CAUSAL_CONFIGS)
        self.assertIn((2048, 16384), mc47.DEFAULT_FA_CAUSAL_CONFIGS)
        mc_cfgs = up.mask_configs()
        self.assertIn((128, 131072), mc_cfgs)
        # All masked configs fit within 32 MiB BF16 mask buffer (16M elements)
        for mq, mk in mc_cfgs:
            self.assertLessEqual(mq * mk, 256 * 65536)

    def test_expert_lengths_and_widths(self):
        self.assertEqual(up.EXPERT_WIDTHS, (1, 2, 4, 8, 12))
        self.assertEqual(up._expert_lengths(1)[0], 16)
        self.assertEqual(up._expert_lengths(1)[-1], 1024)
        self.assertEqual(up._expert_lengths(2)[-1], 512)
        self.assertEqual(up._expert_lengths(4)[:5], [1, 2, 4, 8, 12])
        self.assertEqual(up._expert_lengths(4)[-1], 256)
        self.assertEqual(up._expert_lengths(8)[:5], [1, 2, 4, 8, 12])
        self.assertEqual(up._expert_lengths(12)[-1], 256)
        with self.assertRaises(ValueError):
            up._expert_lengths(3)

    def test_batch_owners_supports_b2_to_b8(self):
        owners = mc47.batch_owners(batches=(2, 3, 4, 5, 6, 7, 8))
        self.assertEqual(owners["minicpmv47_cb_lm_b8"], "minicpmv47_lm_head")
        self.assertEqual(owners["minicpmv47_cb_L0_b7"], "minicpmv47_shift_head")
        self.assertEqual(owners["minicpmv47_cb_L39_b8"], "minicpmv47_shift_tail")
        self.assertEqual(owners["minicpmv47_cb_L3_pre_b6"], "minicpmv47_shift_head")

    def test_causal_traffic_formula(self):
        self.assertEqual(up._causal_traffic(64, 64), 64 * 1024 * 2 + 64 * 512 * 2 + 64 * 64 * 4)
        self.assertEqual(
            up._causal_traffic(2048, 2048),
            2048 * 1024 * 2 + 8 * (2048 + 64) * 512 * 2 + 64 * 64 * 4,
        )

    def test_check_expert_layout(self):
        good = [
            (b"tpu.Mlp.10", 0 << 20, 4 << 20),
            (b"tpu.Mlp.2", 4 << 20, 4 << 20),
            (b"tpu.Mlp.5", 8 << 20, 128 << 20),
            (b"tpu.Mlp.9", 137 << 20, 128 << 20),
            (b"tpu.Mlp.1", 266 << 20, 128 << 20),
            (b"tpu.Mlp.6", 395 << 20, 4 << 20),
        ]
        up._check_expert_layout(good, 400 << 20, "test_bank", 1)
        bad = list(good)
        bad[0] = (b"tpu.Mlp.10", 1 << 20, 4 << 20)
        with self.assertRaises(ValueError):
            up._check_expert_layout(bad, 400 << 20, "test_bank", 1)

    def test_check_base_validates_strictly(self):
        cfg = {
            "text_config": {
                "num_experts": 256, "num_experts_per_tok": 8, "hidden_size": 2048,
                "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
                "vocab_size": 248144, "num_attention_heads": 16, "num_key_value_heads": 2,
                "head_dim": 256, "linear_num_key_heads": 16, "linear_num_value_heads": 32,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
                "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 10,
            }
        }
        manifest = {
            "model": "minicpm-v-4.7-35b-a3b_w4bf16_seq131072_cv84x6_4core_fused.bmodel",
            "arch": "minicpmv4_7",
            "indexer": "minicpmv47-fused4",
            "capacity": 131072,
            "vocab_size": 248144,
            "padded_vocab_size": 248320,
            "logits_slab": 62080,
            "stages": 10,
            "windows": list(mc47.DEFAULT_WINDOWS),
            "fa_splitk_min_window": mc47.SPLITK_FA_MIN_WINDOW,
            "fa_splitk_mode": "block_diag_matmul_f32sm",
            "network_count": 204,
            "prefill_lens": list(mc47.DEFAULT_PREFILL_LENS),
            "gdn_lens": [4, 16, 64, 256, 512, 1024],
            "decode_batches": [2, 4],
            "embed_file": "embed_bf16.bin",
            "embed_layout": "cpu_bf16",
            "lm_head_quantize": "bf16",
            "lm_head_argmax": True,
            "batched_prefill": True,
            "vit_buckets": list(mc47.DEFAULT_VIT_BUCKETS),
            "vit_modes": ["16x", "4x"],
        }
        up._check_base(manifest, cfg)
        bad = dict(manifest, network_count=101)
        with self.assertRaises(ValueError):
            up._check_base(bad, cfg)


if __name__ == "__main__":
    unittest.main()
