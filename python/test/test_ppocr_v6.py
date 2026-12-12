import unittest

import numpy as np
import onnx
from onnx import helper as h
import onnxruntime as ort

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm"))
import PPOCRv6 as ocr


class TestExport(unittest.TestCase):
    def test_blank_repeated_and_rare_class(self):
        probs = np.zeros((4, 5, 18710), np.float32)
        probs[:, np.arange(5), [0, 18709, 18709, 0, 4]] = .875
        probs[0, 2, 9] = .875
        def val(n):
            return h.make_tensor_value_info(n, 1, list(probs.shape))
        m = h.make_model(h.make_graph([h.make_node('Identity', ['x'], ['y'])], 'rec',
                                      [val('x')], [val('y')]),
                         opset_imports=[h.make_opsetid('', 14)], ir_version=8)
        ocr.add_ctc(m)
        ids, conf = ort.InferenceSession(m.SerializeToString()).run(None, {'x': probs})
        np.testing.assert_equal(ids[0], [0, 18709, 9, 0, 4])
        np.testing.assert_equal(ids[-1], [0, 18709, 18709, 0, 4])
        np.testing.assert_equal(conf, np.full((4, 5), .875))

    def test_layout_rejects_incompatible_graph(self):
        with self.assertRaisesRegex(ValueError, 'missing'):
            ocr.split_layout(onnx.ModelProto())

    def test_layout_split_excludes_unselected_branches(self):
        g = h.make_graph([h.make_node("Neg", ["x"], ["mid"]),
                          h.make_node("Identity", ["mid"], ["wanted"]),
                          h.make_node("Relu", ["x"], ["other"])], "source", [], [])
        part = ocr.slice_graph(h.make_model(g), "head", {"mid": [1]}, {"wanted": [1]})
        self.assertEqual([n.op_type for n in part.graph.node], ["Identity"])
        self.assertEqual(part.graph.input[0].name, "mid")
