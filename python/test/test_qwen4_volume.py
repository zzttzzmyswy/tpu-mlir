import hashlib
import json
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from llm.Qwen4Volume import expected_networks, prepare_host_weights, stage_ple
from llm.Qwen4VolumeSession import Qwen4VolumeSession, text_rotary
from llm.transformers_compat import Config


class VolumeDispatchTest(unittest.TestCase):

    def test_control_file_inherits_model_reader_permissions(self):
        c = SimpleNamespace(layer_types=['linear_attention'], ple_layer_ids=[1],
                            vocab_size=2, hidden_size=4)
        loader = SimpleNamespace(read=lambda key: np.ones(1, dtype=np.int64),
                                 read_rows=lambda key, start, end: torch.ones(
                                     end - start, c.hidden_size, dtype=torch.bfloat16))
        for mask in (0o002, 0o027, 0o077):
            with self.subTest(umask=mask), TemporaryDirectory() as temp:
                root = Path(temp)
                previous = os.umask(mask)
                try:
                    prepare_host_weights(c, loader, root)
                finally:
                    os.umask(previous)
                control = stat.S_IMODE((root / 'cpu/control.safetensors').stat().st_mode)
                embedding = stat.S_IMODE((root / 'cpu/embedding.bf16').stat().st_mode)
                self.assertEqual(embedding, 0o666 & ~mask)
                self.assertEqual(control & 0o444, embedding & 0o444)
                self.assertEqual(control & 0o022, 0)

    def test_inventory_includes_each_attention_and_vocab_slice(self):
        cfg = dict(text_config=dict(layer_types=['linear_attention', 'full_attention'],
                                    vocab_size=12),
                   vision_config=dict(depth=2))
        nets = expected_networks(cfg, tile=8, slab=5)
        self.assertEqual(len(nets), 20)
        self.assertIn('qsa_attend_prefill_1', nets)
        self.assertNotIn('qsa_attend_prefill_0', nets)
        self.assertIn('qwen4_logits_10', nets)
        single = expected_networks(cfg, tile=1, slab=12)
        self.assertNotIn('qsa_attend_prefill_1', single)
        self.assertEqual(len(single), 13)

    def test_same_size_corruption_not_published(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, volume = root / 'source', root / 'volume'
            source.mkdir()
            volume.mkdir()
            shard = source / 'lexical.safetensors'
            expected = bytes(range(16))
            shard.write_bytes(expected[::-1])
            layout = root / 'layout.json'
            layout.write_text(
                json.dumps(
                    dict(revision='fixed',
                         total_rows=4,
                         row_bytes=4,
                         files=[
                             dict(file=shard.name,
                                  size=16,
                                  sha256=hashlib.sha256(expected).hexdigest())
                         ],
                         tables=[dict(first_row=0, rows=4, byte_offset=0, file=shard.name)])))
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                stage_ple(source, volume, layout)
            self.assertFalse((volume / 'ple-shards' / shard.name).exists())
            shard.write_bytes(expected)
            self.assertEqual(stage_ple(source, volume, layout), 'fixed')
            self.assertEqual((volume / 'ple-shards' / shard.name).read_bytes(), expected)
            self.assertTrue(shard.samefile(volume / 'ple-shards' / shard.name))

    def test_private_ple_source_can_be_staged_for_a_separate_reader(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, volume = root / 'source', root / 'volume'
            source.mkdir()
            (volume / 'ple-shards').mkdir(parents=True)
            shard = source / 'lexical.safetensors'
            shard.write_bytes(bytes(range(16)))
            shard.chmod(0o600)
            layout = root / 'layout.json'
            layout.write_text(json.dumps(dict(
                revision='fixed', total_rows=4, row_bytes=4,
                files=[dict(file=shard.name, size=16,
                            sha256=hashlib.sha256(shard.read_bytes()).hexdigest())],
                tables=[dict(first_row=0, rows=4, byte_offset=0, file=shard.name)])))
            output = volume / 'ple-shards' / shard.name
            # A previous provisioning run may already have linked the private source.
            os.link(shard, output)
            previous = os.umask(0o027)
            try:
                stage_ple(source, volume, layout)
                first_inode = output.stat().st_ino
                stage_ple(source, volume, layout)
            finally:
                os.umask(previous)
            self.assertEqual(output.stat().st_ino, first_inode)
            self.assertEqual(stat.S_IMODE(output.stat().st_mode), 0o640)
            self.assertEqual(stat.S_IMODE(shard.stat().st_mode), 0o600)
            self.assertEqual(output.read_bytes(), shard.read_bytes())

    def test_image_positions_interleaved_and_failed_head_rolls_back(self):
        c = Config(
            dict(vocab_size=24,
                 hidden_size=4,
                 hc_count=2,
                 head_dim=8,
                 rope_parameters=dict(partial_rotary_factor=1.,
                                      rope_theta=10000.,
                                      mrope_section=[2, 1, 1])))
        config = Config(
            dict(image_token_id=23, text_config=c, vision_config=dict(spatial_merge_size=2)))
        pos = torch.tensor([[7, 7], [8, 8], [9, 10]])
        cos, sin = text_rotary(c, pos)
        inv = torch.tensor([1., 0.1, 0.01, 0.001])
        expected = torch.stack((pos[0], pos[1], pos[2], pos[0]), -1) * inv
        torch.testing.assert_close(sin[0], expected.sin().repeat(1, 2))
        torch.testing.assert_close(cos[0], expected.cos().repeat(1, 2))

        class Trunk:

            def __init__(self):
                self.state, self.length, self.token_history = {}, 0, ()

            def append_tokens(self, ids, residual):
                self.length += len(ids)
                self.state[0] = self.length
                self.token_history = tuple(ids[-2:])
                return residual

        s = Qwen4VolumeSession.__new__(Qwen4VolumeSession)
        s.config, s.tile, s.capacity, s.grid, s.slab = config, 2, 20, [4, 4], 24
        s.length, s.position = 0, 0
        s.attention, s.trunks = {}, [Trunk()]
        s.embeddings = np.zeros((24, 4), dtype='<u2')

        def fail(name, **kwargs):
            raise RuntimeError('injected output failure')

        s._run = fail
        ids = [5, 23, 23, 23, 23, 6]
        features = [np.ones((4, 4), dtype=np.float32)]
        with self.assertRaisesRegex(RuntimeError, 'injected'):
            s.append(ids, features)
        self.assertEqual((s.length, s.position, s.trunks[0].state, s.trunks[0].token_history),
                         (0, 0, {}, ()))
        s._run = lambda name, **kw: np.ones((1, 24), dtype=np.float32)
        s.append(ids, features)
        self.assertEqual((s.length, s.position, s.trunks[0].length), (6, 4, 6))

        # A partial prefill must reach QSA as a group. Only one-row dense
        # networks are available for this suffix. Decode remains a single row.
        attention_rows, dense_rows = [], []
        state = SimpleNamespace(length=0, tail=None)

        def attend(value, cos, sin):
            attention_rows.append(value.shape[1])
            state.length += value.shape[1]
            return value, None, None

        dense = s.trunks[0].append_tokens

        def record_dense(tokens, value):
            dense_rows.append(len(tokens))
            return dense(tokens, value)

        s.tile = 8
        s.attention[0] = SimpleNamespace(
            indexer=SimpleNamespace(cache=state),
            append=attend,
            append_prefill=lambda value, cos, sin: attend(value, cos, sin)[0])
        s.trunks[0].append_tokens = record_dense
        s.append(list(range(1, 14)))
        s.append([6])
        self.assertEqual(attention_rows, [13, 1])
        self.assertEqual(dense_rows, [8] + [1] * 6)
