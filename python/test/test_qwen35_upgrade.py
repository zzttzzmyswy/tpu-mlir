"""Unit tests for Qwen3.5 Dense (4B / 9B) lossless upgrade exporter."""
from __future__ import annotations

import re
import unittest
from pathlib import Path

from llm import Qwen3_5Fused4Core as q5
from llm import Qwen3_5Upgrade as u5


def _sample_cfg(hidden=2560, inter=9216):
    return {
        "model_type": "qwen3_5",
        "text_config": {
            "hidden_size": hidden,
            "intermediate_size": inter,
            "num_hidden_layers": 32,
            "vocab_size": 248320,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 8,
        },
        "vision_config": {"patch_size": 16, "spatial_merge_size": 2},
    }


def _sample_manifest(hidden=2560, inter=9216):
    return {
        "schema": "qwen35-dense-fused4-v1",
        "indexer": "qwen35-dense-fused4",
        "model": "qwen35.bmodel",
        "capacity": 131072,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_layers": 32,
        "vocab_size": 248320,
        "windows": list(q5.DEFAULT_WINDOWS),
        "prefill_lens": list(q5.DEFAULT_PREFILL_LENS),
        "gdn_lens": list(q5.DEFAULT_GDN_LENS),
        "gdn_chunk_size": 32,
        "embed_file": "embed_bf16.bin",
        "embed_layout": "cpu_bf16",
        "lm_head_quantize": "bf16",
        "has_vit": True,
        "vit_static": True,
        "vit_buckets": [256, 576, 768, 1024, 1536, 2304],
        "lm_head_argmax": True,
        "batched_prefill": True,
        "shift_stage": True,
        "network_count": 99,
    }


class TestQwen35Upgrade(unittest.TestCase):
    def test_check_base_accepts_4b_and_9b(self):
        for hidden, inter in ((2560, 9216), (4096, 12288)):
            u5._check_base(_sample_manifest(hidden, inter), _sample_cfg(hidden, inter))

    def test_check_base_rejects_bad_dims_or_schema(self):
        with self.assertRaises(ValueError):
            u5._check_base(_sample_manifest(2048, 8192), _sample_cfg(2048, 8192))
        mf = _sample_manifest()
        mf["lm_head_quantize"] = "w4bf16"
        with self.assertRaises(ValueError):
            u5._check_base(mf, _sample_cfg())

    def test_decode_pl_prefix_table_matches_upgrade_windows(self):
        src = Path(u5.__file__).with_name("ppl") / "qwen35_decode.pl"
        table = re.findall(r"if \(kvm == (\d+)\) prefix = (\d+);", src.read_text())
        expected = [
            (str(w), str((prev // u5.KV_PAGE_ROWS) * u5.KV_PAGE_ROWS))
            for prev, w in zip(u5.UPGRADE_WINDOWS, u5.UPGRADE_WINDOWS[1:])
            if prev >= 4352
        ]
        self.assertEqual(table, expected)

    def test_mask_configs_safe_and_complete(self):
        cfgs = u5.mask_configs()
        self.assertEqual(len(cfgs), len(set(cfgs)))
        for m, k in cfgs:
            self.assertLessEqual(m, k)
            self.assertLessEqual(m * k * 2, 17 * 1024 * 1024)
            if m < 64:
                self.assertLessEqual(k, m * 4160)
        mks = {k for _, k in cfgs}
        for w in u5.UPGRADE_WINDOWS:
            self.assertIn(w, mks)
        for k in (20480, 36864, 53248, 73728, 114688):
            self.assertIn(k, mks)

    def test_segment_layout_within_26_io_tags(self):
        for hidden in (2560, 4096):
            for batch in u5.BATCHES:
                for stage in (0, 1):
                    ins, outs = u5._segment_layout(batch, stage, hidden)
                    self.assertLessEqual(len(ins) + len(outs), 26)
                    if stage == 1:
                        self.assertEqual(ins[0], [1, (hidden // 512 + 16) * batch, 512])
                    else:
                        self.assertEqual(ins[0], [1, batch, hidden])

    def test_swiglu_chain_validator(self):
        good = """
      %20 = "tpu.Slice"(%10, %0, %0, %0) {ends = [1, 2048, 9216], offset = [0, 0, 0], steps = [1, 1, 1]} : () -> tensor<1x2048x9216xbf16>
      %21 = "tpu.Slice"(%10, %0, %0, %0) {ends = [1, 2048, 18432], offset = [0, 0, 9216], steps = [1, 1, 1]} : () -> tensor<1x2048x9216xbf16>
      %22 = "tpu.Active"(%20) {mode = #tpu<active_mode SILU>} : () -> tensor<1x2048x9216xbf16>
      %23 = "tpu.Mul"(%22, %21) {do_relu = false} : () -> tensor<1x2048x9216xbf16>
"""
        self.assertTrue(u5._swiglu_chain_ok(good, "%10", "%23", 2048, 9216))
        self.assertFalse(u5._swiglu_chain_ok(good, "%10", "%23", 2048, 12288))
        bad = good.replace("SILU", "GELU")
        self.assertFalse(u5._swiglu_chain_ok(bad, "%10", "%23", 2048, 9216))

    def test_check_segment_states_inplace(self):
        b0 = 4 << 40
        b1 = 5 << 40
        lines = [
            f'  %1 = "top.Input"(%arg1) : (tensor<3x32x128x128xbf16>) -> tensor<3x32x128x128xbf16, {b0} : i64>',
            f'  %2 = "top.Input"(%arg2) : (tensor<3x32x128x128xbf16>) -> tensor<3x32x128x128xbf16, {b1} : i64>',
        ]
        for j in range(3):
            for base in (b0, b1):
                a = base + (j << 20)
                lines.append(
                    f'  %x = "tpu.RecurrentGatedDeltaRule"(%q, %k, %v, %g, %b, %s) : '
                    f'(tensor<1x32x128x128xbf16, {a} : i64>) -> tensor<1x1x32x128xbf16>'
                )
        text = "\n".join(lines)
        u5._check_segment_states(text, 2)
        with self.assertRaises(ValueError):
            u5._check_segment_states(text.replace(str(b1 + (2 << 20)), str(b1 + (3 << 20))), 2)


if __name__ == "__main__":
    unittest.main()
