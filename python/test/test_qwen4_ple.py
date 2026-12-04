"""Exercise the disk-backed lexical input, including autoregressive history."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from llm.Qwen4Ple import Qwen4PleVolume


class VolumeTest(unittest.TestCase):

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rows = np.arange(16 * 2, dtype='<u2').reshape(16, 2) + 0x3f80
        # Tables are deliberately stored out of logical order, above 2 GiB.
        start = (1 << 31) + 64
        with (self.root / 'weights').open('wb') as f:
            f.seek(start)
            f.write(self.rows[7:].tobytes())
            f.write(self.rows[:7].tobytes())
        layout = dict(row_bytes=4,
                      total_rows=16,
                      files=[dict(file='weights', size=start + 64)],
                      tables=[
                          dict(first_row=0, rows=7, file='weights', byte_offset=start + 36),
                          dict(first_row=7, rows=9, file='weights', byte_offset=start)
                      ])
        self.layout = self.root / 'layout.json'
        self.layout.write_text(json.dumps(layout))

    def test_offsets_repeats_and_bounds(self):
        with Qwen4PleVolume(self.root, self.layout) as volume:
            ids = np.array([[15, 0, 7], [6, 7, 0]])
            self.assertEqual(volume.read_bf16(ids).tobytes(), self.rows[ids].tobytes())
            for bad in ([-1], [16], [1.5]):
                with self.assertRaises(ValueError):
                    volume.read_bf16(bad)

    def test_streaming_eos_int64_and_retry(self):
        # Include a multiplier that overflows signed 64-bit during the calculation.
        from llm.Qwen4Ple import Qwen4PleInput
        mult = [2**62 + 1, 5, 7]
        sizes, offsets = [5, 3, 5, 3], [0, 5, 8, 13]
        eos = 3
        ids = [8, 2, eos, 8, 2, 5]
        with Qwen4PleVolume(self.root, self.layout) as volume:
            lookup = Qwen4PleInput(volume, mult, sizes, offsets, eos)
            previous = ()
            chunks = []
            for tokens in (ids[:2], ids[2:3], ids[3:]):
                got, previous = lookup.prepare(tokens, previous)
                chunks.append(got)
            gold = []
            p2 = p1 = eos
            for token in ids:
                mix = token * mult[0] ^ p1 * mult[1]
                keys = [mix] * 2 + [mix ^ (p2 * mult[2])] * 2
                signed = [(k + 2**63) % 2**64 - 2**63 for k in keys]
                row = [k % n + off for k, n, off in zip(signed, sizes, offsets)]
                gold.append((self.rows[row].astype(np.uint32) << 16).view(np.float32).ravel())
                p2, p1 = (eos, eos) if token == eos else (p1, token)
            np.testing.assert_array_equal(np.concatenate(chunks), gold)
            np.testing.assert_array_equal(lookup.prepare(ids, ())[0], gold)
            self.assertEqual(previous, tuple(ids[-2:]))
