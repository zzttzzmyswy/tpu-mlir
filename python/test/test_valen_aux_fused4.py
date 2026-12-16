import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'llm'))


class ValenGraphs(unittest.TestCase):
    def test_schur_masks(self):
        import ValenFused4Core as v
        t, lower, blocks, eye = v.masks(32)
        np.testing.assert_array_equal(lower[0, 0], np.tri(32))
        np.testing.assert_array_equal(t, np.tri(32).T)
        np.testing.assert_array_equal(eye[0, 0], np.eye(32))
        self.assertEqual(blocks.shape, (4, 1, 32, 32))
        for i in range(2):
            start = i * 16
            np.testing.assert_array_equal(blocks.sum(axis=0)[0, start:start+16, start:start+16],
                                          np.tri(16, k=-1))
        self.assertEqual(blocks.sum(), 240)

    def test_reject_causal_checkpoint(self):
        import ValenFused4Core as v
        with self.assertRaisesRegex(ValueError, 'bbox_blocks'):
            v.validate({'valen_full_attention_mask': 'causal'})

    def test_budgets(self):
        import ValenFused4Core as v
        self.assertEqual(max(v.VISION), 2304)
        self.assertTrue(all(n % 4 == 0 for n in v.VISION))
        self.assertTrue({128, 256, 512, 1024, 2048} <= set(v.LENGTHS))

    def test_all_attention_inputs_masked_and_rotary_tables_shared(self):
        import ValenFused4Core as v
        graph = ("%arg3: tensor<256x4x1xf32> loc(unknown)) ->\n"
                 '    %5 = "top.Weight" ' + "tensor<256x16xf32> " * 4 + "\n")
        op = '"top.FAttention"(%q, %k, %v, %0, %0) : (a, b, c, none, none)\n'
        ir = v.mask_vision_ir(graph + op * 12, 256)
        self.assertEqual(ir.count("%pad, %0"), 12)
        self.assertEqual(ir.count("tensor<2304x16xf32>"), 4)
        self.assertIn("%arg4: tensor<1x1x256x256xf32>", ir)
        with self.assertRaisesRegex(ValueError, "unmasked"):
            v.mask_vision_ir(graph + op * 11, 256)
        with self.assertRaisesRegex(ValueError, "rotary"):
            v.mask_vision_ir(graph + op * 12, 512)

    def test_vision_preserves_bf16_abi_with_fp16_compute(self):
        import tempfile
        from unittest import mock
        import ValenFused4Core as v
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text("{}")
            with mock.patch.object(v, "validate"), mock.patch.object(v, "vision"), \
                    mock.patch.object(v.dense, "SafetensorsReader"), \
                    mock.patch.object(v.aux.cv, "resolve_chip", return_value="bm1684x2"), \
                    v.cv.target(2), mock.patch.object(v.aux.subprocess, "run") as run:
                v.build_part(root, root, 256, "W8BF16")
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[cmd.index("--num_core") + 1], "2")
            self.assertEqual(cmd[cmd.index("--quantize") + 1], "F16")
            self.assertIn("--quant_output_bf16", cmd)
            self.assertNotIn("--quant_output", cmd)
            self.assertNotIn("--quant_input", cmd)

    def test_mixed_precision_preserves_outer_text_groups(self):
        from unittest import mock
        import ValenFused4Core as v
        with mock.patch.object(sys, "argv", ["convert", "ckpt", "out"]):
            self.assertEqual(v.options().quantize, "BF16")
        with mock.patch.object(sys, "argv", ["convert", "ckpt", "out", "--quantize", "MIXED"]):
            self.assertEqual(v.options().quantize, "MIXED")
        for quant in ("BF16", "W8BF16"):
            self.assertEqual([v.text_precision(quant, start) for start in range(0, 24, 4)],
                             [quant] * 6)
        self.assertEqual([v.text_precision("MIXED", start) for start in range(0, 24, 4)],
                         ["BF16"] + ["W8BF16"] * 4 + ["BF16"])
