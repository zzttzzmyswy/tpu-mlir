import io
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
from qwen4_ple_probe.fuse_decode import weight_arrays


class FusedWeightTest(unittest.TestCase):
    def test_standard_and_local_headers_preserve_weight_names_and_values(self):
        buf = io.BytesIO()
        values = np.arange(10, dtype=np.uint16)
        np.save(buf, values)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'weights.npz'
            with zipfile.ZipFile(path, 'w', zipfile.ZIP_STORED) as archive:
                archive.writestr('/projection/weights.npy', buf.getvalue())
            regular = path.read_bytes()
            for data in (regular, regular[:regular.index(b'PK\x01\x02') + 4]):
                path.write_bytes(data)
                [(name, weight)] = list(weight_arrays(path))
                self.assertEqual(name, '/projection/weights')
                np.testing.assert_array_equal(weight, values)
