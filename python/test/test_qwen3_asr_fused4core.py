# Copyright (C) 2026 Sophgo Technologies Inc. All rights reserved.
# SPDX-License-Identifier: BSD-2-Clause
import contextlib
import io
import importlib.util
import sys
import unittest
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'llm'))


class TestAsr(unittest.TestCase):

    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('Qwen3AsrFused4Core'),
                             'ASR static graph builder is unavailable')
        import Qwen3AsrFused4Core
        self.asr = Qwen3AsrFused4Core

    def test_audio_layout(self):
        ins, outs = self.asr.audio_shapes(5, 896, 1024)
        self.assertEqual(ins, [[1, 65, 896], [1, 1, 65, 65]])
        self.assertEqual(outs, [[1, 65, 1024]])
        self.assertEqual(self.asr.audio_shapes(38, 1024, 2048)[1], [[1, 494, 2048]])

    def test_convolution_tile(self):
        self.assertEqual(self.asr.conv_shapes(896), ([[4, 1, 128, 100]], [[1, 52, 896]]))

    def test_kv_layout(self):
        ins, outs = self.asr.text_shapes(2048, 3, 1, 256)
        self.assertEqual(ins[:4], [[1, 1, 2048], [1, 1, 1, 128],
                                  [1, 1, 1, 128], [1, 1, 1, 257]])
        self.assertEqual(ins[4:], [[1, 256, 8, 128]] * 6)
        self.assertEqual(outs, [[1, 1, 2048]] + [[1, 1, 8, 128]] * 6)
        ins, outs = self.asr.text_shapes(1024, 1, 96, 0)
        self.assertEqual(len(ins), 4)
        self.assertEqual(ins[3], [1, 1, 96, 96])
        self.assertEqual(outs[1:], [[1, 96, 8, 128]] * 2)

    def test_complete_layer_coverage(self):
        groups = self.asr.groups(28)
        self.assertEqual([i for group in groups for i in group], list(range(28)))
        for group in groups:
            ins, outs = self.asr.text_shapes(1024, len(group), 1, 1024)
            self.assertLessEqual(len(ins) + len(outs), 18)

    def test_audio_positions_restart_each_second(self):
        x = self.asr.positions(4)
        self.assertEqual(x.shape, (1, 13, 4))
        np.testing.assert_array_equal(x[0, 0], [0, 0, 1, 1])
        np.testing.assert_allclose(x[0, 1], np.sin([1, .0001, np.pi/2+1, np.pi/2+.0001]),
                                   atol=1.e-6)

    def test_bad_shapes(self):
        for args in [(1024, 4, 1, 256), (1024, 1, 96, 256), (1024, 1, 0, 0)]:
            with self.assertRaises(ValueError):
                self.asr.text_shapes(*args)

    @unittest.skipUnless(importlib.util.find_spec('mlir'), 'needs the TPU-MLIR Python bindings')
    def test_keep_four_logit_slabs_alive(self):
        # A concat of four private W8 projections miscompiles on 1.30.2-38.
        class Weights:
            def f32(self, key):
                return np.ones(16 if 'norm' in key else (512, 16), dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            config = dict(audio_config=dict(d_model=896),
                          text_config=dict(hidden_size=16, vocab_size=512, rms_norm_eps=1.e-6))
            self.asr.build_component(Weights(), config, 'lm', 1, Path(tmp), quant='BF16')
            graph = (Path(tmp) / 'asr_lm.mlir').read_text()
            self.assertEqual(graph.count('"top.MatMul"'), 4)
            self.assertIn('right_transpose = true', graph)
            self.assertIn('tensor<1x4x128xf32>', graph)
            self.assertIn('mode = "ArgMax"', graph)
            self.assertRegex(graph, r'return .*%values, %indices')
            self.assertEqual(graph.split('return ')[1].split(' : ')[0].count(','), 5)
            with np.load(Path(tmp) / 'w.npz') as weights:
                for i in range(4):
                    self.assertEqual(weights[f'w{i}'].shape, (128, 16))
            self.asr.build_component(Weights(), config, 'lm', 1, Path(tmp), quant='W8BF16')
            with np.load(Path(tmp) / 'w.npz') as weights:
                for i in range(4):
                    self.assertEqual(weights[f'w{i}'].shape, (16, 128))

    def test_vocab_order(self):
        matrix = np.arange(32, dtype=np.float32).reshape(8, 4)
        parts = self.asr.vocab_weights(matrix)
        self.assertEqual(len(parts), 4)
        np.testing.assert_array_equal(np.hstack(parts), matrix.T)
        with self.assertRaises(ValueError):
            self.asr.vocab_weights(matrix[:7])

    def test_quantization_group_size(self):
        args = ['--checkpoint=x', '--output=asr.bmodel']
        parsed = self.asr.parse_args(args)
        self.assertEqual(parsed.encoder, 'BF16')
        self.assertEqual(parsed.decoder, 'BF16')
        self.assertEqual(parsed.group_size, 128)
        self.assertEqual(self.asr.parse_args(args + ['--group-size=32']).group_size, 32)

    def test_cli_rejects_unsafe_build_options(self):
        for option in ('--group-size=7', '--workers=0', '--workers=5', '--encoder=W4BF16', '--decoder=INT8'):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.asr.parse_args(['--checkpoint=x', '--output=asr.bmodel', option])

    def test_reject_wrong_checkpoint(self):
        with self.assertRaisesRegex(ValueError, 'Qwen3-ASR'):
            self.asr.validate_config({'model_type': 'qwen3'})

    def test_quantization_matrix(self):
        bf16_plan = self.asr.plan('BF16', 'BF16')
        self.assertIn(('lm', 1, 'BF16'), bf16_plan)
        self.assertTrue(all(q == 'BF16' for _, _, q in bf16_plan))
        plan = self.asr.plan('W8BF16', 'W4BF16')
        self.assertEqual([n for name, n, q in plan if name == 'audio' and q == 'W8BF16'],
                         [5, 10, 20, 30, 38])
        self.assertEqual([n for name, n, q in plan if name == 'dec9' and q == 'W4BF16'],
                         [256, 512, 768, 1024])
        self.assertIn(('lm', 1, 'W8BF16'), plan)
        self.assertIn(('embed', 512, 'BF16'), plan)
        self.assertNotIn(('embed', 1, 'BF16'), plan)
        self.assertEqual(len(plan), len(set(plan)))

    def test_head_abi(self):
        info = """net 0: [asr_lm]  static
addr mode: 2
stage 0, core num: 4
input: in0, [1, 1, 1024], bfloat16, scale: 1, zero_point: 0
output: p0, [1, 37984], bfloat16, scale: 1
output: p1, [1, 37984], bfloat16, scale: 1
output: p2, [1, 37984], bfloat16, scale: 1
output: p3, [1, 37984], bfloat16, scale: 1
output: argmax, [1, 4], float32, scale: 1
output: argmax, [1, 4], int32, scale: 1
device mem size: 128 (weight: 64, instruct: 32, runtime: 32)
host mem size: 0 (weight: 0, runtime: 0)
"""
        self.asr.verify(info, {'asr_lm': 1}, 64)
        for before, after in [('1024', '3072'), ('37984', '37983'), ('int32', 'float32'),
                              ('[1, 4]', '[1, 1]')]:
            with self.assertRaisesRegex(ValueError, 'ArgMax'):
                self.asr.verify(info.replace(before, after, 1), {'asr_lm': 1}, 64)

    def test_detect_missing_weight_reuse(self):
        info = """net 0: [asr_audio]  static
addr mode: 2
stage 0, core num: 4
stage 1, core num: 4
device mem size: 128 (weight: 64, instruct: 32, runtime: 32)
host mem size: 0 (weight: 0, runtime: 0)
"""
        self.asr.verify(info, {'asr_audio': 2}, 64)
        for bad in ('weight: 128', 'addr mode: 1', 'core num: 2', 'host mem size: 1'):
            with self.assertRaises(ValueError):
                key = bad.split(':')[0] + ':'
                import re
                self.asr.verify(re.sub(key + r' \d+', bad, info, count=1), {'asr_audio': 2}, 64)
        with self.assertRaises(ValueError):
            self.asr.verify(info, {'asr_audio': 3}, 64)
