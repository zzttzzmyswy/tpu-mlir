import unittest
from types import SimpleNamespace
import torch
from llm.Qwen4Vision import VisionBlock, vision_positions


class VisionTest(unittest.TestCase):

    def test_merge_order_and_2d_rotary(self):
        h, w, c, s = vision_positions(4, 6, 2, 8, 10000.)
        self.assertEqual(h[:8].tolist(), [0, 0, 1, 1, 0, 0, 1, 1])
        self.assertEqual(w[:8].tolist(), [0, 1, 0, 1, 2, 3, 2, 3])
        torch.testing.assert_close(c[:, :4], c[:, 4:])
        torch.testing.assert_close(s[:, 2], w.float().sin())

    def test_rotated_attention_matches_sdpa(self):
        c = SimpleNamespace(hidden_size=16, num_heads=2, intermediate_size=24)
        torch.manual_seed(3246)
        block = VisionBlock(c)
        x = torch.randn(8, 16)
        _, _, cos, sin = vision_positions(2, 4, 2, 8, 10000.)
        q, k, v = block.attn.qkv(block.norm1(x)).reshape(8, 3, 2, 8).unbind(1)

        def rotate(a):
            a1, a2 = a.chunk(2, -1)
            return a * cos[:, None] + torch.cat((-a2, a1), -1) * sin[:, None]

        out = torch.nn.functional.scaled_dot_product_attention(
            rotate(q).transpose(0, 1),
            rotate(k).transpose(0, 1), v.transpose(0, 1))
        h = x + block.attn.proj(out.transpose(0, 1).reshape(8, 16))
        expected = h + block.mlp.linear_fc2(
            torch.nn.functional.gelu(block.mlp.linear_fc1(block.norm2(h)), approximate='tanh'))
        torch.testing.assert_close(block(x, cos, sin), expected)
