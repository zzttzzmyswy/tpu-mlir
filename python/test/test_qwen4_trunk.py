"""Weight policy and cached recurrent export regressions for Qwen4."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from llm.Qwen4RoutedExperts import pack_projection
from llm.Qwen4Trunk import LinearTrunk, MoeFront, export_dense, trunk_precision
from llm.Qwen4TrunkSession import Qwen4TrunkSession


class TestQwen4Trunk(unittest.TestCase):

    def test_precision(self):
        for policy in ('native-dense', 'gates-router-native-others-w8'):
            self.assertEqual(trunk_precision('mlp.experts.gate_up_proj', policy), 'W4BF16')
            for key in [
                    'mlp.gate.weight', 'mlp_hyper_connection.input_mix_weight_up.weight',
                    'ple.key_proj.weight', 'linear_attn.norm.weight', 'linear_attn.conv1d.weight'
            ]:
                self.assertEqual(trunk_precision(key, policy), 'BF16')
            for key in ['linear_attn.in_proj_qkv.weight', 'mlp.shared_expert_gate.weight']:
                expected = 'BF16' if policy == 'native-dense' else 'W8BF16'
                self.assertEqual(trunk_precision(key, policy), expected)

    def test_tile_and_decode(self):
        torch.manual_seed(3246)
        cfg = SimpleNamespace(hidden_size=8,
                              hc_count=2,
                              hc_lowrank=4,
                              linear_num_value_heads=2,
                              linear_num_key_heads=1,
                              linear_key_head_dim=4,
                              linear_value_head_dim=4,
                              linear_conv_kernel_dim=4,
                              rms_norm_eps=1e-6,
                              output_gate_type='sigmoid',
                              hidden_act='silu',
                              shared_expert_intermediate_size=4,
                              num_experts=4,
                              ple_layer_ids=[],
                              ngram_size=3)
        net = LinearTrunk(cfg, 0)
        h = torch.randn(3, 16)
        conv = torch.randn(16, 3)
        state = torch.randn(2, 4, 4)
        all_rows = net(h, conv, state)
        outputs = []
        for row in h.split(1):
            step = net(row, conv, state)
            outputs.append(step)
            conv, state = step[5:7]
        for i in range(5):
            torch.testing.assert_close(torch.cat([step[i] for step in outputs]), all_rows[i])
        for x, y in zip((conv, state), all_rows[5:7]):
            torch.testing.assert_close(x, y)

    def test_packed_nibbles_and_zero_groups(self):
        weight = torch.zeros(2, 256)
        weight[0, :4] = torch.tensor([-7., 7., -1., 2.])
        code, scale = pack_projection(weight)
        self.assertEqual(code.shape, (2, 128))
        np.testing.assert_array_equal(code[0, :2], [0xf1, 0xa7])
        np.testing.assert_array_equal(code[1], np.full(128, 0x88))
        np.testing.assert_array_equal(scale, [[1., 0.], [0., 0.]])

    def test_optimized_shared_gate_stays_w8(self):
        torch.manual_seed(3246)
        c = SimpleNamespace(hidden_size=256,
                            hc_count=2,
                            hc_lowrank=16,
                            rms_norm_eps=1e-6,
                            shared_expert_intermediate_size=256,
                            num_experts=16,
                            layer_types=['full_attention'])
        net = MoeFront(c, 0).eval()
        state = {name: value.numpy() for name, value in net.state_dict().items()}
        x = torch.randn(8, 512)
        reference = net(x)
        net.align_shared_gate(16)
        for expected, actual in zip(reference, net(x)):
            torch.testing.assert_close(expected, actual)
        prefix = 'model.language_model.layers.0.'
        loader = SimpleNamespace(read=lambda name: state[name.removeprefix(prefix)])
        with TemporaryDirectory() as folder:
            options = SimpleNamespace(qwen4_trunk_layer=0,
                                      qwen4_precision='gates-router-native-others-w8',
                                      chunk_length=1,
                                      out_dir=folder,
                                      chip='cv84x6',
                                      num_core=4,
                                      only_mlir=False)
            export_dense(options, c, loader)
            ir = next(Path(folder).glob('*/*_tpu_opt.mlir')).read_text()
            self.assertEqual(ir.count('"tpu.A16MatMul"'), 4)
            self.assertIn('shared_expert_gate/MatMul_output_0_MatMul_uint', ir)
            self.assertNotIn('MatMul_dequant_bf16', ir)

    def test_moe_session_retries_after_expert_failure(self):

        def port(name, shape, dtype=np.float32):
            return SimpleNamespace(name=name, data=np.zeros(shape, dtype=dtype))

        dense = SimpleNamespace(inputs=[port('residual', (1, 4))],
                                outputs=[
                                    port('hidden', (1, 2)),
                                    port('inject', (1, 2)),
                                    port('shared', (1, 2)),
                                    port('logits', (1, 3))
                                ])

        def front():
            dense.outputs[1].data[:] = 1
            dense.outputs[2].data[:] = [2, 3]
            dense.outputs[3].data[:] = [-4, 4, 0]

        dense.forward = front
        expert = SimpleNamespace(
            inputs=[port('hidden', (1, 1, 2)),
                    port('expert_ids', (1, 1, 1), np.int32)],
            outputs=[port('experts', (1, 1, 2))])
        model = SimpleNamespace(Net=lambda name: expert if 'experts' in name else dense)
        session = Qwen4TrunkSession(model, [3])

        def fail():
            raise RuntimeError('device operation failed')

        expert.forward = fail
        x = np.ones((1, 4), dtype=np.float32)
        with self.assertRaisesRegex(RuntimeError, 'device'):
            session.append(x)
        self.assertEqual((session.length, session.state), (0, {}))

        def succeed():
            np.testing.assert_array_equal(expert.inputs[1].data, [[[1]]])
            expert.outputs[0].data[:] = [4, 5]

        expert.forward = succeed
        np.testing.assert_array_equal(session.append(x), [[7, 9, 7, 9]])
        self.assertEqual(session.length, 1)
