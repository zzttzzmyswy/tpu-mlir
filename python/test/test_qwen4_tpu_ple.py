import unittest
from types import SimpleNamespace

import numpy as np
import torch

from qwen4_ple_probe.qsa import SelectBlocks
from llm.Qwen4TpuPle import PleHash, pack_rows, pack_three_bit_rows, unpack_rows


class TpuPleTest(unittest.TestCase):

    def test_exact_large_hashes_and_eos(self):
        mult = [23703573157769, 20109073645365, 8052911324071]
        sizes = [10000019, 10000079, 10000223, 10000339]
        eos = 248046
        rng = np.random.default_rng(3244)
        windows = rng.integers(0, 248320, (300, 3), dtype=np.int32)
        windows[:5] = [(0, 0, 0), (248319, 248319, 248319), (1, eos, 248319), (eos, 42, 1),
                       (100000, 65536, 255)]
        effective = windows.copy()
        effective[effective[:, 1] == eos, 2] = eos
        a, b, c = (effective * np.array(mult, dtype=np.int64)).T
        hashes = np.stack([a ^ b, a ^ b, a ^ b ^ c, a ^ b ^ c], axis=1)
        output = PleHash(mult, sizes, eos, 248320)(torch.from_numpy(windows))
        np.testing.assert_array_equal(output.numpy(), hashes % sizes)

    def test_visible_blocks_and_partial_tail(self):
        config = SimpleNamespace(indexer_compress_ratio=4, indexer_budget=8, indexer_head_dim=2)
        select = SelectBlocks(config, capacity=16)
        keys = torch.tensor([[-1., 0.], [1., 0.], [2., 0.], [3., 0.]])
        query = torch.tensor([[1., 0.]])
        np.testing.assert_array_equal(select(query, keys, torch.tensor([13.])),
                                      [8, 9, 10, 11, 4, 5, 6, 7, 12, -1, -1])
        np.testing.assert_array_equal(select(query * 0, keys, torch.tensor([6.])),
                                      [0, 1, 2, 3, -1, -1, -1, -1, 4, 5, -1])

    def test_signed_three_bit_planes(self):
        values = np.array([[-3, -2, -1, 0, 1, 2, 3, 0]], dtype=np.float32)
        packed, scale = pack_three_bit_rows(values)
        self.assertEqual(packed.shape, (1, 3, 1))
        np.testing.assert_array_equal(packed.ravel(), [0b01010101, 0b01100110, 0b00000111])
        self.assertEqual(scale.item(), 1.0)

    def test_fitted_three_bit_scales_use_both_signs_and_preserve_zero_rows(self):
        values = np.random.default_rng(32).normal(size=(32, 128)).astype(np.float32)
        values[0] = 0
        errors = []
        for fitted in (False, True):
            packed, scale = pack_three_bit_rows(values, fit_scale=fitted)
            bits = np.unpackbits(packed, axis=2, bitorder='little').astype(np.float32)
            decoded = (bits[:, 0] + 2 * bits[:, 1] - 4 * bits[:, 2]) * scale
            np.testing.assert_array_equal(decoded[0], values[0])
            errors.append(np.linalg.norm(decoded - values))
        self.assertTrue((scale < 0).any() and (scale > 0).any())
        self.assertLess(errors[1], errors[0])

    def test_four_planes_reduce_error_with_the_same_signed_scale_layout(self):
        from llm.Qwen4TpuPle import pack_ple_planes
        from qwen4_ple_probe.lookup import render_lookup

        x = np.random.default_rng(41).normal(size=(16, 128)).astype(np.float32)
        x[0] = 0
        errors = []
        for bits in (3, 4):
            encoded, scales = pack_ple_planes(x, bits, fit_scale=True)
            self.assertEqual(encoded.shape, (16, bits, 16))
            self.assertEqual(scales.dtype, np.float16)
            planes = np.unpackbits(encoded, axis=-1, bitorder='little').astype(np.float32)
            weights = np.array([1 << i for i in range(bits)], np.float32)
            weights[-1] *= -1
            values = (planes * weights[None, :, None]).sum(1) * scales
            np.testing.assert_array_equal(values[0], x[0])
            errors.append(np.linalg.norm(values - x))
            graph = render_lookup('lookup', 16, 15, bits=bits)
            self.assertIn(f'16x{bits}x16xui8', graph)
            self.assertIn('8x2048xf32', graph)
        self.assertLess(errors[1], .65 * errors[0])

    def test_signed_byte_embedding_uses_one_fp16_scale_per_group(self):
        from qwen4_ple_probe.embedding import pack_embedding_groups

        x = np.zeros((2, 128), dtype=np.float32)
        x[1] = np.arange(-64, 64)
        codes, scales = pack_embedding_groups(x, 8)
        self.assertEqual(codes.shape, (2, 128))
        self.assertEqual(scales.shape, (2, 1))
        self.assertEqual(scales.dtype, np.float16)
        decoded = (codes.astype(np.float32) - 128) * scales
        np.testing.assert_array_equal(decoded[0], x[0])
        self.assertLess(np.abs(decoded - x).max(), .26)

    def test_packed_rows(self):
        x = np.array([[0, 0, 0, 0], [-7, -1, 0, 7], [2, 6, -4, -6]], np.float32)
        packed, scales = pack_rows(x)
        assert packed.dtype == np.uint8 and scales.dtype == np.float16
        assert packed.shape == (3, 2)
        restored = unpack_rows(packed, scales)
        assert np.isfinite(restored).all()
        np.testing.assert_array_equal(restored[:2], x[:2])
        assert np.max(abs(restored[2] - x[2])) <= scales[2, 0] * .51


if __name__ == "__main__":
    unittest.main()
