"""Unit tests for Qwen3_8Upgrade contracts (no checkpoint or TPU hardware required)."""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm"))


class Qwen38UpgradeContractTest(unittest.TestCase):
    def setUp(self):
        import Qwen3_8Fused4Core as q38
        import Qwen3_8Upgrade as up

        self.q38 = q38
        self.up = up

    def test_decode_prefix_table_matches_windows_and_2048_pages(self):
        src = Path(self.up.__file__).with_name("ppl") / "qwen38_decode.pl"
        table = re.findall(r"if \(kvm == (\d+)\) prefix = (\d+);", src.read_text())
        expected = [
            (str(w), str((prev // 2048) * 2048))
            for prev, w in zip(self.q38.WINDOWS, self.q38.WINDOWS[1:])
            if prev >= 8192
        ]
        self.assertEqual(table, expected)
        self.assertEqual(table[0], ("12544", "8192"))
        self.assertEqual(table[-1], ("131072", "98304"))

    def test_mask_configs_drop_tiny_long_stages_and_interpolate_mid_windows(self):
        cfgs = self.up.mask_configs()
        self.assertNotIn((4, 131072), cfgs)
        self.assertNotIn((16, 131072), cfgs)
        self.assertIn((4, 16640), cfgs)
        self.assertIn((16, 65792), cfgs)
        self.assertIn((256, 20480), cfgs)
        self.assertIn((128, 36864), cfgs)
        self.assertIn((64, 73728), cfgs)
        self.assertEqual(len(cfgs), len(set(cfgs)))

    def test_gdn_mlir_preserves_10_input_2_output_bf16_contract(self):
        for L in self.up.GDN_TILES:
            mlir = self.up._gdn_mlir(L)
            self.assertIn(f"tensor<1x{L}x16x128xbf16>", mlir)
            self.assertIn(f"tensor<1x{L}x48x128xbf16>", mlir)
            self.assertIn("tensor<1x48x128x128xbf16>", mlir)
            self.assertIn('name = "qwen38_gdn_recur"', mlir)
        with self.assertRaises(ValueError):
            self.up._gdn_mlir(16)

    def test_rewrite_wr_prefill_replaces_pre_and_post_swiglu(self):
        pre_mlir = (
            '      %10 = "tpu.A16MatMul"(%7, %8, %9, %0, %0) '
            '{dq_type = "NONE", multicore = true, q_group_size = 128 : i64, '
            'sign = true, w_transpose = true, weight_bits = 4 : i64} : '
            '(tensor<1x2048x5120xbf16>, tensor<16384x2560xui8>, tensor<16x1024x80xbf16>, none, none) '
            '-> tensor<1x2048x16384xbf16> loc(#loc10)\n'
        )
        rewritten_pre = self.up._rewrite_wr_prefill(pre_mlir, 0, "pre", 2048)
        self.assertIn('name = "q38_dense_pf"', rewritten_pre)
        self.assertNotIn("tpu.A16MatMul", rewritten_pre)
        # Short lengths remain untouched
        self.assertEqual(self.up._rewrite_wr_prefill(pre_mlir, 0, "pre", 64), pre_mlir)

        post_mlir = "\n".join([
            '      %10 = "tpu.A16MatMul"(%7, %8, %9, %0, %0) {dq_type = "NONE", multicore = true, q_group_size = 128 : i64, sign = true, w_transpose = true, weight_bits = 4 : i64} : (tensor<1x2048x6144xbf16>, tensor<5120x3072xui8>, tensor<16x320x96xbf16>, none, none) -> tensor<1x2048x5120xbf16> loc(#loc10)',
            '      %16 = "tpu.A16MatMul"(%13, %14, %15, %0, %0) {dq_type = "NONE", multicore = true, q_group_size = 128 : i64, sign = true, w_transpose = true, weight_bits = 4 : i64} : (tensor<1x2048x5120xbf16>, tensor<34816x2560xui8>, tensor<16x2176x80xbf16>, none, none) -> tensor<1x2048x34816xbf16> loc(#loc16)',
            '      %17 = "tpu.Slice"(%16, %0, %0, %0, %0) {axes = [], ends = [1, 2048, 17408], hasparamConvert_axes = [], offset = [0, 0, 0], steps = [1, 1, 1]} : (tensor<1x2048x34816xbf16>, none, none, none, none) -> tensor<1x2048x17408xbf16> loc(#loc17)',
            '      %18 = "tpu.Slice"(%16, %0, %0, %0, %0) {axes = [], ends = [1, 2048, 34816], hasparamConvert_axes = [], offset = [0, 0, 17408], steps = [1, 1, 1]} : (tensor<1x2048x34816xbf16>, none, none, none, none) -> tensor<1x2048x17408xbf16> loc(#loc18)',
            '      %19 = "tpu.Active"(%17) {mode = #tpu<active_mode SILU>} : (tensor<1x2048x17408xbf16>) -> tensor<1x2048x17408xbf16> loc(#loc19)',
            '      %20 = "tpu.Mul"(%19, %18) {do_relu = false, is_scalar = false} : (tensor<1x2048x17408xbf16>, tensor<1x2048x17408xbf16>) -> tensor<1x2048x17408xbf16> loc(#loc20)',
            '      %21 = "top.Weight"() {path = "tpu.A16MatMul.weight"} : () -> tensor<5120x8704xui8> loc(#loc21)',
            '      %22 = "top.Weight"() {path = "tpu.A16MatMul.scale"} : () -> tensor<16x320x272xbf16> loc(#loc22)',
            '      %23 = "tpu.A16MatMul"(%20, %21, %22, %0, %0) {dq_type = "NONE", multicore = true, q_group_size = 128 : i64, sign = true, w_transpose = true, weight_bits = 4 : i64} : (tensor<1x2048x17408xbf16>, tensor<5120x8704xui8>, tensor<16x320x272xbf16>, none, none) -> tensor<1x2048x5120xbf16> loc(#loc23)',
        ]) + "\n"
        rewritten_post = self.up._rewrite_wr_prefill(post_mlir, 0, "post", 2048)
        self.assertEqual(rewritten_post.count('name = "q38_dense_pf"'), 2)
        self.assertEqual(rewritten_post.count('name = "q38_swiglu_pf"'), 1)
        self.assertNotIn("34816xbf16", rewritten_post)
        self.assertIn("%21 = \"top.Weight\"", rewritten_post)

    def test_check_cb_states_enforces_in_place_io_tag_writes(self):
        step = 48 * 128 * 128 * 2
        b0 = 4 << 40
        b1 = 5 << 40
        good = "\n".join([
            f'%a = "top.Input"(%arg0) -> tensor<3x48x128x128xbf16, {b0} : i64>',
            f'%b = "top.Input"(%arg1) -> tensor<3x48x128x128xbf16, {b1} : i64>',
            *[
                f'%r{j}_{i} = "tpu.RecurrentGatedDeltaRule"(..., tensor<1x48x128x128xbf16, {base + j * step} : i64>)'
                for j in range(3)
                for i, base in enumerate((b0, b1))
            ],
        ])
        self.up._check_cb_states(good, 2)
        bad = good.replace(str(b1 + step), str(2 << 40))
        with self.assertRaises(ValueError):
            self.up._check_cb_states(bad, 2)

    def test_replay_global_cb_norms_splits_only_gdn_norm_groups(self):
        import json, tempfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            sub = Path(td)
            final = sub / "cb_bm1684x2_w4bf16_final.mlir"
            cache = sub / "cb.layer_group_cache.json"
            # Local gdn_norm triggers replay; local q_norm/k_norm must stay untouched.
            final.write_text(
                '%1 = "tpu.RMSNorm"(%0) {ginfo = #tpu.ginfo<...>} loc("L00.gdn_norm")\n'
                '%2 = "tpu.RMSNorm"(%1) {ginfo = #tpu.ginfo<...>} loc("L03.q_norm")\n'
                '%3 = "tpu.RMSNorm"(%2) {ginfo = #tpu.ginfo<...>} loc("L03.k_norm")\n'
            )
            cache.write_text(json.dumps({
                "subfunc_0": {
                    "GroupLayer": [
                        {"index": 0, "func_start_idx": 10, "locs": ["L00.gdn_norm", "L00.z_mul"]},
                        {"index": 1, "func_start_idx": 20, "locs": ["L03.q_norm", "L03.k_norm"]},
                    ],
                    "GlobalLayer": [{"index": 2, "func_idx": 30, "group_cost": 0, "loc": "L03.o_proj"}],
                }
            }))

            def fake_run(cmd, cwd, env, check):
                self.assertIn("--layer-group=opt=4", " ".join(cmd))
                final.write_text(
                    '%1 = "tpu.RMSNorm"(%0) loc("L00.gdn_norm")\n'
                    '%2 = "tpu.RMSNorm"(%1) {ginfo = #tpu.ginfo<...>} loc("L03.q_norm")\n'
                    '%3 = "tpu.RMSNorm"(%2) {ginfo = #tpu.ginfo<...>} loc("L03.k_norm")\n'
                )

            with mock.patch("subprocess.run", side_effect=fake_run) as mrun:
                self.up._replay_global_cb_norms(sub, "cb", {}, 0, final)
                mrun.assert_called_once()
            plan = json.loads(cache.read_text())["subfunc_0"]
            self.assertEqual(len(plan["GroupLayer"]), 1)
            self.assertEqual(plan["GroupLayer"][0]["locs"], ["L03.q_norm", "L03.k_norm"])
            self.assertEqual([g["loc"] for g in plan["GlobalLayer"]], ["L00.gdn_norm", "L00.z_mul", "L03.o_proj"])


if __name__ == "__main__":
    unittest.main()
