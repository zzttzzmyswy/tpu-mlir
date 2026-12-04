import unittest
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import torch

from llm.Qwen4CpuQsa import Qwen4CpuQsa
from llm.Qwen4SplitAttention import SelectedAttention, TiledSelectedAttention
from llm.Qwen4SplitSession import Qwen4SplitSession


class Qwen4CpuQsaTest(unittest.TestCase):

    def test_failed_device_step_can_retry_without_advancing_kv(self):
        cfg = SimpleNamespace(layer_types=["full_attention"],
                              hc_count=2,
                              hidden_size=2,
                              rms_norm_eps=1e-6,
                              indexer_n_heads=1,
                              indexer_head_dim=2,
                              indexer_compress_ratio=2,
                              indexer_budget=2,
                              indexer_kv_heads=1)
        shapes = {
            "hc_norm.weight": (4, ),
            "input_mix_weight_down.weight": (1, 4),
            "input_mix_weight_up.weight": (4, 1),
            "block_inject_weight.weight": (2, 4),
            "index_qk_proj.weight": (4, 2),
            "q_layernorm.weight": (2, ),
            "k_layernorm.weight": (2, )
        }
        loader = SimpleNamespace(
            read=lambda key: np.zeros(shapes[".".join(key.split(".")[-2:])], np.float32))

        def port(k, shape, dtype=np.float32):
            return SimpleNamespace(name=k, data=np.zeros(shape, dtype))

        def open_model(path):
            project = "project" in Path(path).stem
            inputs = ([port(k, (1, 2)) for k in ("mixed_input", "cos", "sin")] if project else [
                port("keys", (4, 1, 2)),
                port("values", (4, 1, 2)),
                port("query", (1, 2)),
                port("gate", (1, 2)),
                port("kv_indices", (3, ), np.int32)
            ])
            outputs = [port(str(i), (1, 1, 2))
                       for i in range(4)] if project else [port("out", (1, 2))]
            net = SimpleNamespace(inputs=inputs, outputs=outputs, forward=lambda: None)
            return SimpleNamespace(networks=["net"], Net=lambda name: net)

        with TemporaryDirectory() as root:
            session = Qwen4SplitSession(cfg, loader, 0, root, open_model)
            h = torch.ones(1, 1, 4)
            c = torch.ones(1, 1, 2)
            session.append(h, c, c * 0)

            def fail():
                raise RuntimeError("injected device failure")

            net = session.nets["attend"]
            net.forward = fail
            with self.assertRaises(RuntimeError):
                session.append(h, c, c * 0)
            self.assertEqual(session.indexer.cache.length, 1)
            self.assertEqual(session.indexer.cache.tail_length, 1)
            net.forward = lambda: None
            updated, ids, _ = session.append(h, c, c * 0)
            self.assertEqual(ids.tolist(), [[[0, 1, -1]]])
            torch.testing.assert_close(updated, h)

    def test_tile_uses_only_its_own_physical_positions(self):
        cfg = SimpleNamespace(head_dim=2, num_key_value_heads=1, num_attention_heads=2)
        read = lambda name: torch.eye(4)
        single, tiled = SelectedAttention(cfg, read), TiledSelectedAttention(cfg, read)
        query = torch.zeros(2, 2, 2)
        keys = torch.zeros(259, 1, 2)
        values = torch.arange(518, dtype=torch.float32).view(259, 1, 2)
        ids = torch.tensor([[257, -1, -1], [0, 258, -1]], dtype=torch.int32)
        result = tiled(query, query, keys, values, ids)
        expected = torch.stack([single(q, q, keys, values, i) for q, i in zip(query, ids)])
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(result[0], values[257, 0].repeat(2) / 2)

    def test_partitioned_cache_keeps_group_start_rope_and_returns_exact_physical_ids(self):
        cfg = SimpleNamespace(indexer_n_heads=1,
                              indexer_head_dim=2,
                              indexer_compress_ratio=2,
                              indexer_budget=2,
                              indexer_kv_heads=1,
                              rms_norm_eps=1.e-6)
        weights = torch.eye(2).repeat(2, 1)
        make = lambda: Qwen4CpuQsa(cfg, weights, torch.zeros(2), torch.zeros(2), capacity=6)
        h = torch.tensor([[[1., 0.], [1., 0.], [0., 1.], [0., 1.], [0., 1.], [1., 0.]]])
        cos = torch.ones_like(h)
        sin = torch.zeros_like(h)
        cos[:, 1], sin[:, 1] = 0, 1
        whole = make().append(h, cos, sin)
        cache = make()
        chunks = []
        for lo, hi in [(0, 1), (1, 3), (3, 4), (4, 6)]:
            chunks.append(cache.append(h[:, lo:hi], cos[:, lo:hi], sin[:, lo:hi]))
        torch.testing.assert_close(torch.cat(chunks, 1), whole)
        self.assertEqual(whole[0, 4].tolist(), [2, 3, 4])
        self.assertEqual(cache.length, 6)
        self.assertEqual(cache.completed, 3)
        self.assertEqual(cache.tail_length, 0)
        with self.assertRaises(ValueError):
            cache.append(h[:, :1], cos[:, :1], sin[:, :1])
        self.assertEqual(cache.length, 6)

    def test_ties_stay_causal_and_input_precision_is_explicit(self):
        cfg = SimpleNamespace(indexer_n_heads=1,
                              indexer_head_dim=2,
                              indexer_compress_ratio=2,
                              indexer_budget=2,
                              indexer_kv_heads=1,
                              rms_norm_eps=1.e-6)
        h = torch.zeros(1, 5, 2)
        cache = Qwen4CpuQsa(cfg, torch.zeros(4, 2), torch.zeros(2), torch.zeros(2), capacity=5)
        with self.assertRaises(ValueError):
            cache.append(h.bfloat16(), h, h)
        result = cache.append(h, torch.ones_like(h), h)
        self.assertEqual(result.dtype, torch.int32)
        self.assertEqual(result.tolist(),
                         [[[-1, -1, 0], [0, 1, -1], [0, 1, 2], [0, 1, -1], [0, 1, 4]]])


if __name__ == '__main__':
    unittest.main()
