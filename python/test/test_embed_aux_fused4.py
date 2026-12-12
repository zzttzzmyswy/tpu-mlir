import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'llm'))


class EmbeddingGraphs(unittest.TestCase):
    def test_static_shapes(self):
        import Qwen3EmbedFused4Core as e
        self.assertEqual([s for b, s in e.BUCKETS if b == 1],
                         [32, 64, 128, 256, 512, 1024, 2048])
        self.assertTrue({(4, 32), (8, 32), (4, 64), (8, 64)} <= set(e.BUCKETS))
        self.assertEqual(len(e.BUCKETS), len(set(e.BUCKETS)))
        self.assertLessEqual(max(b * s for b, s in e.BUCKETS), 2048)

    def test_qkv_layout(self):
        import Qwen3EmbedFused4Core as e
        weights = {'q': [[1, 2], [3, 4]], 'k': [[5, 6]], 'v': [[7, 8]]}
        np.testing.assert_array_equal(e.projections([np.array(weights[x]) for x in 'qkv']),
                                      [[1, 3, 5, 7], [2, 4, 6, 8]])

    def test_bad_config(self):
        import Qwen3EmbedFused4Core as e
        with self.assertRaisesRegex(ValueError, 'hidden_size'):
            e.validate({'hidden_size': 4096})

    def test_reusing_a_stage_directory_does_not_delete_user_data(self):
        from argparse import Namespace
        from tempfile import TemporaryDirectory
        import Qwen3EmbedFused4Core as e
        with TemporaryDirectory() as root:
            output = Path(root)
            (output / "lookup").mkdir()
            args = Namespace(workers=1, output=output, checkpoint=output, quantize="BF16")
            with self.assertRaises(FileExistsError):
                e.run([("lookup", None)], lambda *_: self.fail("must not run"), args, "model")
