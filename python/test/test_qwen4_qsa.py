"""Run with the TPU-MLIR Python environment and its command-line tools on PATH."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnxruntime
import torch
from safetensors.torch import save_file

CLI = Path(__file__).resolve().parents[1] / "tools/llm_convert.py"


class Qwen4QsaTest(unittest.TestCase):

    def test_rotary_width_from_nested_rope_parameters(self):
        # The text config can store the fraction only in rope_parameters.
        self.check_projection({"rope_parameters": {"partial_rotary_factor": 1.0}})

    def test_indexer_weight_order_and_partial_group(self):
        self.check_projection({"partial_rotary_factor": 1.0})

    def check_projection(self, rope):
        # Q is the identity. K maps e1 to e2 and e2 to (1, 1).
        # A partial last group is zero padded before the mean.
        config = dict(hidden_size=2,
                      indexer_n_heads=1,
                      indexer_kv_heads=1,
                      indexer_head_dim=2,
                      indexer_compress_ratio=2,
                      head_dim=2,
                      **rope,
                      rms_norm_eps=1e-6,
                      layer_types=["linear_attention", "full_attention"])
        prefix = "model.language_model.layers.1.self_attn.indexer."
        weights = {
            "index_qk_proj.weight": torch.tensor([[1., 0.], [0., 1.], [0., 1.], [1., 1.]]),
            "q_layernorm.weight": torch.zeros(2),
            "k_layernorm.weight": torch.zeros(2)
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(
                json.dumps(dict(model_type="qwen4_moe", text_config=config)))
            save_file({prefix + k: v for k, v in weights.items()}, str(root / "model.safetensors"))
            cmd = [
                sys.executable,
                str(CLI), "-m", tmp, "-c", "cv84x6", "-s", "3", "-q", "bf16", "--only_mlir", "-o",
                tmp, "--qsa_score_layer", "1"
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            graph, = root.rglob("*.onnx")
            session = onnxruntime.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
            hidden = np.array([[[1, 0], [1, 0], [0, 1]]], dtype=np.float32)
            scores, = session.run(None, {
                "hidden": hidden,
                "cos": np.ones_like(hidden),
                "sin": np.zeros_like(hidden)
            })
            np.testing.assert_allclose(scores, [[[0, 1], [0, 1], [2**0.5, 1]]], atol=1e-5)


if __name__ == "__main__":
    unittest.main()
