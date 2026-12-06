"""Block-prefill planning, join and tail convention regressions for Qwen4."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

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

    def test_attention_layer_reuses_the_residual_input_as_skip(self):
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
        self.assertEqual(results.count('tensor<'), 6)
        self.assertIn('return %densehidden, %dense0, %dense0, %dense0, %routeids, '
                      '%routeweights', text)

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
