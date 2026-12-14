import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm"))
import PaddleOCRVL18 as vl


class TestStaticVL(unittest.TestCase):
    def test_patch_coordinates_are_row_major(self):
        cos, sin = vl.vision_rope(4)
        # Pixel (row 1, col 2). Each 36-wide half has 18 h and 18 w angles.
        np.testing.assert_allclose(sin.reshape(16, 72)[6, [0, 18, 36, 54]],
                                   np.sin([1, 2, 1, 2]), atol=1e-6)
        np.testing.assert_allclose(cos**2 + sin**2, 1, atol=2e-7)

    def test_static_port_sizes_and_last_position(self):
        ins, outs = vl.ports(1, 1280)
        self.assertEqual(ins[3], [1, 1, 1, 1280])
        self.assertEqual(ins[4:], [[1, 1279, 4, 128]] * 4)
        self.assertEqual(outs[1:], [[1, 1, 4, 128]] * 4)
        ins, outs = vl.ports(320, 320)
        self.assertEqual(len(ins), 4)
        self.assertEqual(outs[1:], [[1, 320, 4, 128]] * 4)

    def test_rejects_incompatible_mrope(self):
        with self.assertRaisesRegex(ValueError, "mrope"):
            vl.validate(dict(rope_scaling={"mrope_section": [24, 16, 24]}))

    def test_shared_position_bank(self):
        import torch
        pos = torch.ones(1, 1152, 27, 27)
        xy, cos, sin = vl.position_tables(pos)
        self.assertEqual(xy.shape, (5760, 1152))
        self.assertTrue(np.allclose(xy, 1.0))
        np.testing.assert_allclose(sin[1024:2624], vl.vision_rope(40)[1].reshape(-1, 72))

    def test_decoder_grid_coverage(self):
        jobs = list(vl.jobs())
        self.assertEqual(len(jobs), len(set(jobs)))
        for grid in [32, 40, 56]:
            self.assertIn(("vit", grid), jobs)
            self.assertTrue(any(name == "pf0" and n >= (grid//2)**2 + 16
                                for name, n in jobs))
        for i in range(9):
            self.assertEqual([n for name, n in jobs if name == f"dec{i}"],
                             list(range(512, 2049, 256)))
            self.assertIn((f"dec{i}", 1280), jobs)
            self.assertIn((f"dec{i}", 2048), jobs)

    def test_defaults_are_native_bf16(self):
        args = vl.parse_args(["ckpt", "out"])
        self.assertEqual((args.vision, args.prefill, args.decoder), ("BF16", "BF16", "BF16"))
