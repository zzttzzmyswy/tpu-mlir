"""Block-prefill planning, join and tail convention regressions for Qwen4."""
import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from qwen4_ple_probe.prefill import blocks, join_layer, split

DENSE = """module @{name} attributes {{module.FLOPs = 1 : i64, module.chip = "cv84x6", module.cores = 4 : i64, module.mode = "W8BF16", module.state = "TPU_LOWERED", module.weight_file = "dense.npz"}} {{
  func.func @main(%arg0: tensor<8x8192xf32> loc(unknown), %arg1: tensor<8192x3xf32> loc(unknown), %arg2: tensor<32x128x128xf32> loc(unknown)) -> ({outputs}) {{
    %0 = "top.Input"(%arg0) {{do_preprocess = true}} : (tensor<8x8192xf32>) -> tensor<8x8192xf32> loc(#loc1)
    %1 = "top.Input"(%arg1) {{do_preprocess = true}} : (tensor<8192x3xf32>) -> tensor<8192x3xf32> loc(#loc2)
    %2 = "top.Input"(%arg2) {{do_preprocess = true}} : (tensor<32x128x128xf32>) -> tensor<32x128x128xf32> loc(#loc3)
    %hidden = "tpu.Cast"(%0) {{to = "F32"}} : (tensor<8x8192xf32>) -> tensor<8x2048xf32> loc(#loc4)
    %logits = "tpu.Cast"(%0) {{to = "F32"}} : (tensor<8x8192xf32>) -> tensor<8x256xf32> loc(#loc5)
    %state = "tpu.Add"(%2, %2) {{}} : (tensor<32x128x128xf32>, tensor<32x128x128xf32>) -> tensor<32x128x128xf32> loc(#loc6)
    return {returns} : {outputs}
  }} loc(#loc)
}}
#loc1 = loc("residual")
#loc2 = loc("conv_history")
#loc3 = loc("recurrent_state")
#loc4 = loc("expert_input")
#loc5 = loc("logits")
#loc6 = loc("state_out")
"""

ROUTE = """module @{name} attributes {{module.FLOPs = 1 : i64, module.chip = "cv84x6", module.cores = 1 : i64, module.mode = "F32", module.state = "TPU_LOWERED", module.weight_file = "route.npz"}} {{
  func.func @main(%arg0: tensor<8x256xf32> loc(unknown)) -> (tensor<8x8xsi32>, tensor<8x8xf32>) {{
    %0 = "top.Input"(%arg0) {{do_preprocess = true}} : (tensor<8x256xf32>) -> tensor<8x256xf32> loc(#loc1)
    %ids = "tpu.Cast"(%0) {{to = "INT32"}} : (tensor<8x256xf32>) -> tensor<8x8xsi32> loc(#loc2)
    %weights = "tpu.Cast"(%0) {{to = "F32"}} : (tensor<8x256xf32>) -> tensor<8x8xf32> loc(#loc3)
    return %ids, %weights : tensor<8x8xsi32>, tensor<8x8xf32>
  }} loc(#loc)
}}
#loc1 = loc("logits")
#loc2 = loc("expert_ids")
#loc3 = loc("weights")
"""

STATES = 'tensor<8192x3xf32>, tensor<32x128x128xf32>'


class PlanningTest(unittest.TestCase):

    def test_full_blocks_and_tail(self):
        self.assertEqual(blocks(37, 8), [(0, 8), (8, 8), (16, 8), (24, 8), (32, 5)])
        self.assertEqual(split(37, 8), (4, 5))
        self.assertEqual(blocks(8, 8), [(0, 8)])
        self.assertEqual(split(8, 8), (1, 0))
        self.assertEqual(blocks(1, 8), [(0, 1)])
        self.assertEqual(split(1, 8), (0, 1))
        self.assertEqual(blocks(9, 8), [(0, 8), (8, 1)])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            blocks(0, 8)
        with self.assertRaises(ValueError):
            blocks(4, 0)


class JoinTest(unittest.TestCase):

    def make(self, folder, dense, route):
        (Path(folder) / 'dense.mlir').write_text(dense)
        (Path(folder) / 'route.mlir').write_text(route)

    def test_linear_layer_exposes_router_ports(self):
        outputs = ('tensor<8x2048xf32>, tensor<8x8192xf32>, tensor<8x4xf32>, '
                   'tensor<8x2048xf32>, tensor<8x256xf32>, ' + STATES)
        returns = '%hidden, %0, %0, %hidden, %logits, %1, %state'
        dense = DENSE.format(name='qwen4_dense_1_8', outputs=outputs, returns=returns)
        route = ROUTE.format(name='qwen4_route_8')
        with TemporaryDirectory() as folder:
            self.make(folder, dense, route)
            mlir = join_layer(1, 8, Path(folder) / 'dense.mlir', Path(folder) / 'route.mlir',
                              Path(folder) / 'out')
            text = mlir.read_text()
        self.assertIn('module @qwen4_prefill_layer_1_8 ', text)
        self.assertIn('module.cores = 1 : i64', text)
        self.assertIn('module.weight_file = "weights.npz"', text)
        signature, = [line for line in text.splitlines() if 'func.func @main' in line]
        results = signature.split(' -> ')[1]
        self.assertEqual(results.count('tensor<'), 8)
        self.assertIn('tensor<8x8xsi32>', signature)
        self.assertIn('tensor<8x8xf32>', signature)
        self.assertIn('return %densehidden, %dense0, %dense0, %densehidden, %routeids, '
                      '%routeweights, %dense1, %densestate', text)
        self.assertIn('loc("route_expert_ids")', text)
        self.assertIn('loc("dense_residual")', text)

    def test_attention_export_has_no_aliased_residual_output(self):
        outputs = ('tensor<8x2048xf32>, tensor<8x4xf32>, tensor<8x2048xf32>, '
                   'tensor<8x256xf32>')
        returns = '%hidden, %0, %0, %hidden'
        dense = DENSE.format(name='qwen4_dense_3_8', outputs=outputs, returns=returns)
        route = ROUTE.format(name='qwen4_route_8')
        with TemporaryDirectory() as folder:
            self.make(folder, dense, route)
            mlir = join_layer(3, 8, Path(folder) / 'dense.mlir', Path(folder) / 'route.mlir',
                              Path(folder) / 'out')
            text = mlir.read_text()
        signature, = [line for line in text.splitlines() if 'func.func @main' in line]
        results = signature.split(' -> ')[1]
        self.assertEqual(results.count('tensor<'), 5)
        self.assertIn('return %densehidden, %dense0, %dense0, %routeids, %routeweights',
                      text)

    def test_unexpected_outputs_are_rejected(self):
        dense = DENSE.format(name='qwen4_dense_1_8', outputs='tensor<8x2048xf32>',
                             returns='%hidden')
        route = ROUTE.format(name='qwen4_route_8')
        with TemporaryDirectory() as folder:
            self.make(folder, dense, route)
            with self.assertRaises(ValueError):
                join_layer(1, 8, Path(folder) / 'dense.mlir', Path(folder) / 'route.mlir',
                           Path(folder) / 'out')


if __name__ == '__main__':
    unittest.main()


@pytest.mark.parametrize('width,length', [
    (2, 8), (2, 9), (2, 37), (4, 8), (4, 9), (4, 11), (4, 37), (8, 8), (8, 9), (8, 37),
])
def test_block_request_sends_last_valid_token_to_single_row_head(width, length):
    from qwen4_ple_probe.prefill_sim import BlockSequence

    class RequestRunner:
        text = dict(hc_count=4, hidden_size=2048, layer_types=['linear_attention', 'full_attention'],
                    vocab_size=1)
        prefill_layers = {0}
        trace = None
        slab = 1

        def record(self, key, array):
            pass

        def run(self, name, **inputs):
            if name == 'token_embedding':
                row = inputs['row']
                assert len(row) == 8
                return (np.repeat(np.array(row, dtype=np.float32)[:, None], 2048, axis=1),)
            if name == 'qwen4_output_mix':
                hidden = inputs['hidden']
                assert hidden.shape == (1, 8192)
                return (hidden[:, :1],)
            if name == 'qwen4_logits_0':
                return (inputs['hidden'],)
            assert name == 'pick_token'
            return (inputs['logits'].astype(np.int32),)

    class Request(BlockSequence):
        def lexical(self, ids):
            return np.zeros((len(ids), 2048), np.float32)

        def rotary(self):
            return None, None

        def sparse(self, layer, residual, cos, sin, index):
            return residual

        def row_layer(self, layer, residual, lexical):
            return residual + layer + 1

        def block_layer(self, layer, residual, lexical):
            assert layer == 0
            return residual + 1

    runner = RequestRunner()
    runner.width = width
    seq = Request(runner)
    token, _ = seq.append(list(range(1, length + 1)))
    assert token == length + 3
    assert seq.length == length


def test_prefill_widths_fit_the_fixed_embedding_tile():
    from qwen4_ple_probe.prefill import validate_width

    for width in (2, 4, 8):
        validate_width(width)
    for width in (0, 1, 3, 5, 7, 9, 16, 32):
        with pytest.raises(ValueError):
            validate_width(width)


def test_fused_prefill_build_exports_experts_and_rejects_missing_graph():
    from qwen4_ple_probe.single import decoder_jobs, validate_text_graphs

    text = dict(layer_types=['linear_attention', 'full_attention'], vocab_size=16)
    manifest = dict(fused_layers=[1], prefill_rows=8, prefill_layers=[0, 1], logits_slab=16)
    jobs = decoder_jobs(range(2), manifest['fused_layers'], manifest['prefill_layers'])
    assert set(jobs) == {
        ('dense', 0), ('expert', 0), ('expert', 1), ('fused', 1),
        ('prefill', 0), ('prefill', 1),
    }
    assert set(decoder_jobs(range(2), [1], [0])) == {
        ('dense', 0), ('expert', 0), ('fused', 1), ('prefill', 0),
    }
    expected = {
        'token_embedding', 'text_positions', 'ple_ids', 'pick_token', 'qwen4_output_mix',
        'qwen4_logits_0', 'qwen4_layer_1', 'qwen4_dense_0_1', 'qwen4_dense_0_8',
        'qwen4_route', 'qwen4_merge', 'qwen4_merge_8',
        'qwen4_experts_0_1', 'qwen4_experts_1_1',
        'qwen4_prefill_layer_0_8', 'qwen4_prefill_layer_1_8',
        'qsa_select', 'attention_residual', 'qwen4_sparse_gate_1', 'qsa_group_1',
        'qsa_project_decode_1', 'qsa_attend_1', *(f'ple_head_{i:02d}' for i in range(16)),
    }
    validate_text_graphs(expected, text, manifest)
    validate_text_graphs(expected - {'qwen4_experts_1_1', 'qwen4_prefill_layer_1_8'},
                         text, {**manifest, 'prefill_layers': [0]})
    for name in ('qwen4_experts_1_1', 'qwen4_prefill_layer_1_8', 'qsa_group_1', 'ple_head_15'):
        with pytest.raises(ValueError, match=name):
            validate_text_graphs(expected - {name}, text, manifest)


@pytest.mark.parametrize('omit_ple', [False, True])
def test_replay_compares_ple_state_from_the_exported_layer(tmp_path, omit_ple):
    from qwen4_ple_probe.replay_prefill import TEXT2_IDS, compare

    vocab = 248320
    config = dict(text_config=dict(vocab_size=vocab, layer_types=['linear_attention'] * 3,
                                   ple_layer_ids=[2]))
    logits = np.zeros((1, vocab), dtype=np.float32)
    digest = hashlib.sha256(logits.tobytes()).hexdigest()
    trace = {}
    for boundary in (8, 16, 24, 32, 37):
        trace[f'lexical/{boundary}'] = 'lexical'
        for layer in (0, 1, 2):
            prefix = f'{layer}/{boundary}'
            for field in ('residual', 'conv_history', 'recurrent_state'):
                trace[f'{prefix}/{field}'] = field
        trace[f'1/{boundary}/ple_history'] = 'ple'
    if omit_ple:
        del trace['1/37/ple_history']

    for mode in ('row', 'block'):
        report = dict(mode=mode, ids=TEXT2_IDS, dry_run=False, trace=trace, token=0,
                      digest=digest, seconds=1, calls=1, bytes=4)
        (tmp_path / f'{mode}.json').write_text(json.dumps(report))
        np.save(tmp_path / f'{mode}.npy', logits)
    passed = compare(tmp_path, config)
    result = json.loads((tmp_path / 'comparison.json').read_text())
    assert passed == (not omit_ple)
    assert result['vocab_exact'] == vocab
    assert result['mismatched_trace_entries'] == (['1/37/ple_history'] if omit_ple else [])


@pytest.mark.parametrize('legacy_port', [False, True])
def test_sparse_block_merges_with_the_original_input_residual(legacy_port):
    from qwen4_ple_probe.prefill_sim import Sequence

    residual = np.arange(16, dtype=np.float32).reshape(8, 2)

    class SparseRunner:
        text = dict(layer_types=['full_attention'], hidden_size=1)

        def net(self, name):
            assert name == 'qwen4_prefill_layer_0_8'
            return None, {'dense_residual': None}

        def run(self, name, **inputs):
            if name == 'qwen4_prefill_layer_0_8':
                head = [np.ones((8, 1), np.float32)]
                if legacy_port:
                    head.append(np.full_like(residual, -1))
                return head + [np.ones((8, 1), np.float32)] * 4
            if name == 'qwen4_experts_0_1':
                return [np.ones((1, 1, 1), np.float32)]
            assert name == 'qwen4_merge_8'
            assert inputs['skip'] is residual
            return [inputs['skip']]

    result = Sequence(SparseRunner()).block_layer(0, residual, None)
    np.testing.assert_array_equal(result, residual)


@pytest.mark.parametrize('linear_prefix,expected', [(False, [0, 1, 2, 3]), (True, [0, 1])])
def test_prefill_layer_selection(linear_prefix, expected):
    from qwen4_ple_probe.single import select_prefill_layers

    layout = ['linear_attention', 'linear_attention', 'full_attention', 'linear_attention']
    assert select_prefill_layers(layout, linear_prefix) == expected
