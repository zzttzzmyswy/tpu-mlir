"""Run with the TPU-MLIR Python environment and its command-line tools on PATH."""
import json
import os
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

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # Q is the identity. K maps e1 to e2 and e2 to (1, 1).
        prefix = "model.language_model.layers.1.self_attn.indexer."
        weights = {
            "index_qk_proj.weight": torch.tensor([[1., 0.], [0., 1.], [0., 1.], [1., 1.]]),
            "q_layernorm.weight": torch.zeros(2),
            "k_layernorm.weight": torch.zeros(2)
        }
        save_file({prefix + k: v for k, v in weights.items()}, str(self.root / "model.safetensors"))

    def export(self, option, length, rope, only_mlir=True, extra_args=()):
        config = dict(hidden_size=2,
                      indexer_n_heads=1,
                      indexer_kv_heads=1,
                      indexer_head_dim=2,
                      indexer_compress_ratio=2,
                      indexer_budget=2,
                      head_dim=2,
                      rms_norm_eps=1e-6,
                      layer_types=["linear_attention", "full_attention"],
                      **rope)
        (self.root / "config.json").write_text(
            json.dumps(dict(model_type="qwen4_moe", text_config=config)))
        cmd = [
            sys.executable,
            str(CLI), "-m",
            str(self.root), "-c", "cv84x6", "-s",
            str(length), "-q", "bf16", "--num_core", "4", "-o",
            str(self.root), option, "1"
        ]
        cmd.extend(extra_args)
        if only_mlir:
            cmd.append("--only_mlir")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def onnx_session(self):
        graph, = self.root.rglob("*.onnx")
        return onnxruntime.InferenceSession(str(graph), providers=["CPUExecutionProvider"])

    def inputs(self, hidden):
        return {"hidden": hidden, "cos": np.ones_like(hidden), "sin": np.zeros_like(hidden)}

    def test_rotary_width_from_nested_rope_parameters(self):
        self.check_projection({"rope_parameters": {"partial_rotary_factor": 1.0}})

    def test_indexer_weight_order_and_partial_group(self):
        self.check_projection({"partial_rotary_factor": 1.0})

    def check_projection(self, rope):
        self.export("--qsa_score_layer", 3, rope)
        hidden = np.array([[[1, 0], [1, 0], [0, 1]]], dtype=np.float32)
        scores, = self.onnx_session().run(None, self.inputs(hidden))
        np.testing.assert_allclose(scores, [[[0, 1], [0, 1], [2**0.5, 1]]], atol=1e-5)

    def test_causal_indexer_prefers_lower_block_on_equal_scores(self):
        self.export("--qsa_index_layer", 5, {"partial_rotary_factor": 1.0})
        session = self.onnx_session()
        hidden = np.zeros((1, 5, 2), dtype=np.float32)
        tied, = session.run(None, self.inputs(hidden))
        np.testing.assert_array_equal(tied,
                                      [[[-1, -1, 0], [0, 1, -1], [0, 1, 2], [0, 1, -1], [0, 1, 4]]])
        hidden[0, 2:] = [0, 1]
        distinct, = session.run(None, self.inputs(hidden))
        np.testing.assert_array_equal(distinct[0, -1], [2, 3, 4])

    def test_bf16_indexer_preserves_token_257_in_cmodel(self):
        self.export("--qsa_index_layer", 259, {"partial_rotary_factor": 1.0}, only_mlir=False)
        # Block 128 wins at prefix 259. Token 257 and tail 258 must remain exact.
        hidden = np.zeros((1, 259, 2), dtype=np.float32)
        hidden[:, 256:] = [0, 1]
        np.savez(self.root / "input.npz", **self.inputs(hidden))
        model, = self.root.rglob("*.bmodel")
        subprocess.run([
            "model_runner.py", "--model",
            str(model), "--input", "input.npz", "--output", "output.npz"
        ],
                       cwd=self.root,
                       check=True)
        with np.load(self.root / "output.npz") as result:
            np.testing.assert_array_equal(result[result.files[0]][0, -1], [256, 257, 258])

    def test_bf16_tiled_attention_keeps_distinct_physical_ids(self):
        prefix = "model.language_model.layers.1.self_attn."
        weights = {side + "_proj.weight": torch.eye(2) for side in ("k", "v", "o")}
        weights.update({
            "q_proj.weight": torch.eye(2).repeat(2, 1),
            "q_norm.weight": torch.zeros(2),
            "k_norm.weight": torch.zeros(2)
        })
        save_file({
            prefix + k: v
            for k, v in weights.items()
        }, str(self.root / "attention.safetensors"))
        self.export("--qsa_attention_layer",
                    260, {
                        "partial_rotary_factor": 1.,
                        "attention_bias": False,
                        "num_attention_heads": 1,
                        "num_key_value_heads": 1
                    },
                    only_mlir=False,
                    extra_args=("--chunk_length", "2"))
        values = np.zeros((260, 1, 2), np.float32)
        values[257, 0], values[258, 0] = [2, 0], [0, 4]
        query = np.zeros((2, 1, 2), np.float32)
        np.savez(self.root / "tile.npz",
                 query=query,
                 gate=query,
                 keys=np.zeros_like(values),
                 values=values,
                 kv_indices=np.array([[257, -1, -1], [258, -1, -1]], np.int32))
        model, = self.root.rglob("qsa_attend_prefill_1.bmodel")
        subprocess.run([
            "model_runner.py", "--model",
            str(model), "--input", "tile.npz", "--output", "attn.npz"
        ],
                       cwd=self.root,
                       check=True)
        with np.load(self.root / "attn.npz") as output:
            np.testing.assert_allclose(output[output.files[0]].reshape(2, 2), [[1, 0], [0, 2]],
                                       atol=.02)


@unittest.skipUnless(os.environ.get("QWEN4_QSA_CHECKPOINT"),
                     "requires the Qwen4-35B-A3B indexer weights")
class Qwen4QsaCheckpointTest(unittest.TestCase):

    def test_zero_boundary_groups_in_cmodel(self):
        # Official checkpoint 849378c8; stable FP32 reference at transformers c7dbc44b.
        # Each query has 513 complete blocks. The reference drops exactly one.
        length = 2055
        hidden = torch.randn(1, length, 2048, generator=torch.Generator().manual_seed(3244))
        inv = 1 / (10000000**(torch.arange(0, 64, 2).float() / 64))
        angles = (torch.arange(length).float().unsqueeze(-1) * inv).repeat(1, 2).unsqueeze(0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(root / "input.npz",
                     hidden=hidden.numpy(),
                     cos=angles.cos().numpy(),
                     sin=angles.sin().numpy())
            for layer, prefix, omitted in [(11, 2053, 502), (23, 2052, 479), (31, 2053, 473)]:
                with self.subTest(layer=layer, prefix=prefix):
                    cmd = [
                        sys.executable,
                        str(CLI), "-m", os.environ["QWEN4_QSA_CHECKPOINT"], "-s",
                        str(length), "-c", "cv84x6", "-q", "bf16", "--num_core", "4",
                        "--qsa_index_layer",
                        str(layer), "-o", tmp
                    ]
                    subprocess.run(cmd, check=True, cwd=root)
                    model = root / f"qsa_index_{layer}" / f"qsa_index_{layer}.bmodel"
                    subprocess.run([
                        "model_runner.py", "--model",
                        str(model), "--input", "input.npz", "--output", "ids.npz"
                    ],
                                   check=True,
                                   cwd=root)
                    with np.load(root / "ids.npz") as z:
                        indices = z[z.files[0]][0, prefix - 1]
                    expected = np.delete(np.arange(2052), np.s_[4 * omitted:4 * omitted + 4])
                    np.testing.assert_array_equal(np.sort(indices[:2048]), expected)
                    np.testing.assert_array_equal(indices[2048:],
                                                  [2052 if prefix == 2053 else -1, -1, -1])


if __name__ == "__main__":
    unittest.main()
