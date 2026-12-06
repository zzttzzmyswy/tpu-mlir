import unittest
from types import SimpleNamespace

import torch
from qwen4_ple_probe.controls import PickToken, TextPositions


class ControlsTest(unittest.TestCase):

    def test_vocabulary_argmax_retains_high_ids_and_first_tie(self):
        x = torch.zeros(1, 248320)
        x[0, [248046, 95887]] = 9
        self.assertEqual(PickToken()(x).item(), 95887)
        x[0, 248046] = 10
        self.assertEqual(PickToken()(x).item(), 248046)

    def test_mixed_axis_rotary_matches_interleaved_reference(self):
        cfg = SimpleNamespace(head_dim=256,
                              rope_parameters=dict(partial_rotary_factor=.25,
                                                   rope_theta=1e7,
                                                   mrope_section=[11, 11, 10]))
        p = torch.tensor([2011, 230, 73], dtype=torch.int32)
        cos, sin = TextPositions(cfg, 2304)(p)
        inv = 1 / (1e7**(torch.arange(0, 64, 2).float() / 64))
        phase = (p[0] * inv).clone()
        phase[1:33:3] = p[1] * inv[1:33:3]
        phase[2:30:3] = p[2] * inv[2:30:3]
        torch.testing.assert_close(cos, phase.repeat(2).cos().reshape(1, -1))
        torch.testing.assert_close(sin, phase.repeat(2).sin().reshape(1, -1))

    def test_multimodal_positions_and_cursor_at_image_boundaries(self):
        from qwen4_ple_probe.controls import MultimodalPositionStep
        cfg = SimpleNamespace(head_dim=256, rope_parameters=dict(partial_rotary_factor=.25,
                                                               rope_theta=1e7, mrope_section=[11, 11, 10]))
        step = MultimodalPositionStep(cfg, 2304, (8, 8))
        lookup = TextPositions(cfg, 2304)
        cursor = torch.tensor([0], dtype=torch.int32)
        patches = [-1, *range(64), -1, *range(64), -1]
        reference = [[0, 0, 0], *[[1, 1+h, 1+w] for h in range(8) for w in range(8)],
                     [9, 9, 9], *[[10, 10+h, 10+w] for h in range(8) for w in range(8)],
                     [18, 18, 18]]
        for patch, expected in zip(patches, reference):
            cos, sin, positions, cursor = step(cursor, torch.tensor([patch], dtype=torch.int32))
            ids = torch.tensor(expected, dtype=torch.int32)
            torch.testing.assert_close(positions, ids)
            want_cos, want_sin = lookup(ids)
            torch.testing.assert_close(cos, want_cos)
            torch.testing.assert_close(sin, want_sin)
        self.assertEqual(cursor.item(), 19)
