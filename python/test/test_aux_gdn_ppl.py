#!/usr/bin/env python3
"""Unit tests for MYS-3536 auxiliary PPL GDN, chunked weight dedup, and ASR 1.7B right_transpose."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm"))

import AuxGdnPpl
import Qwen3AsrFused4Core as asr_mod
import ValenFused4Core as valen_mod
import WeMMOmniFused4Core as wemm_mod


class TestAuxGdnPpl(unittest.TestCase):
    def test_dedup_chunked_weights_preserves_main_and_dedups_func(self):
        mlir = """\
module {
  func.func @main(%arg0: tensor<1x4xbf16>, %arg1: tensor<1x4xbf16>) -> tensor<1x4xbf16> {
    %0 = "top.Input"(%arg0) : (tensor<1x4xbf16>) -> tensor<1x4xbf16>
    %4 = "top.Input"(%arg1) : (tensor<1x4xbf16>) -> tensor<1x4xbf16>
    %1 = call @sub(%0, %4) : (tensor<1x4xbf16>, tensor<1x4xbf16>) -> tensor<1x4xbf16>
    return %1 : tensor<1x4xbf16>
  }
  func.func @sub(%arg0: tensor<1x4xbf16>, %arg1: tensor<1x4xbf16>) -> tensor<1x4xbf16> {
    %3 = "top.Weight"() : () -> tensor<4x4xbf16> loc(#loc1)
    %4 = "top.Weight"() : () -> tensor<4x4xbf16> loc(#loc2)
    %5 = "top.MatMul"(%arg0, %3) : (tensor<1x4xbf16>, tensor<4x4xbf16>) -> tensor<1x4xbf16> loc(#loc3)
    %6 = "top.MatMul"(%arg1, %4) : (tensor<1x4xbf16>, tensor<4x4xbf16>) -> tensor<1x4xbf16> loc(#loc4)
    return %6 : tensor<1x4xbf16>
  }
}
#loc1 = loc("L00.mlp_up_filter.weight_bf16")
#loc2 = loc("L00.mlp_up_c1_filter.weight_bf16")
#loc3 = loc("mm0")
#loc4 = loc("mm1")
"""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "test.mlir"
            p.write_text(mlir)
            replaced = AuxGdnPpl.dedup_chunked_weights_pre_addr(p)
            out = p.read_text()
            self.assertEqual(replaced, 1)
            # @main's %4 input must remain untouched
            self.assertIn('%4 = "top.Input"(%arg1)', out)
            self.assertIn("call @sub(%0, %4)", out)
            # @sub's duplicate %4 weight is removed and remapped to %3
            self.assertNotIn("loc(#loc2)", out)
            self.assertIn('"top.MatMul"(%arg1, %3)', out)

    def test_wrap_all_custom_parallel_wraps_aux_ops(self):
        mlir = """\
module {
  func.func @g0(%arg0: tensor<1x64xbf16>, %0: none) -> tensor<1x64xbf16> {
    %1 = "tpu.Custom"(%arg0, %0) {name = "aux_conv_pf"} : (tensor<1x64xbf16>, none) -> tensor<1x64xbf16> loc(#loc1)
    %2 = "tpu.Custom"(%1, %0) {name = "aux_gdn_recur"} : (tensor<1x64xbf16>, none) -> tensor<1x64xbf16> loc(#loc2)
    return %2 : tensor<1x64xbf16>
  }
}
#loc1 = loc("conv")
#loc2 = loc("gdn")
"""
        out = AuxGdnPpl.wrap_all_custom_parallel(mlir, {"aux_conv_pf": (1, 1), "aux_gdn_recur": (1, 1)})
        self.assertEqual(out.count('"tpu.CoreParallel"'), 2)
        self.assertEqual(out.count('"tpu.Yield"'), 2)

    def test_mask_vision_ir_rewrites_static_vit_mask(self):
        ir_wemm = """\
module {
  func.func @main(%arg0: tensor<1x16xf32>, %arg1: tensor<1x16xi32>, %arg2: tensor<1x16xf32>, %arg3: tensor<1x16xf32>, %arg4: tensor<1x1x1x16xf32>) -> tensor<1x16xf32> {
    %r0 = "top.Weight"() : () -> tensor<16x16xf32>
    %r1 = "top.Weight"() : () -> tensor<16x16xf32>
    %r2 = "top.Weight"() : () -> tensor<16x16xf32>
    %r3 = "top.Weight"() : () -> tensor<16x16xf32>
    %0 = "top.Input"(%arg4) {do_preprocess = false} : (tensor<1x1x1x16xf32>) -> tensor<1x1x1x16xf32> loc(#loc1)
    %1 = "top.Tile"(%0) {tile = [1, 1, 16, 1]} : (tensor<1x1x1x16xf32>) -> tensor<1x1x16x16xf32> loc(#loc2)
    %2 = "top.FAttention"(%arg0, %arg0, %arg0, %1, %0) : (tensor<1x16xf32>, tensor<1x16xf32>, tensor<1x16xf32>, tensor<1x1x16x16xf32>, none) -> tensor<1x16xf32> loc(#loc3)
    return %2 : tensor<1x16xf32>
  }
}
"""
        out_w = wemm_mod.mask_vision_ir(ir_wemm, 16, 1)
        self.assertIn("%arg4: tensor<1x1x16x16xf32>", out_w)
        self.assertNotIn("top.Tile", out_w)
        self.assertIn('(tensor<1x1x16x16xf32>) -> tensor<1x1x16x16xf32>', out_w)

        ir_valen = ir_wemm.replace(
            '    %2 = "top.FAttention"(%arg0, %arg0, %arg0, %1, %0) : (tensor<1x16xf32>, tensor<1x16xf32>, tensor<1x16xf32>, tensor<1x1x16x16xf32>, none) -> tensor<1x16xf32> loc(#loc3)\n',
            ''.join(
                f'    %f{i} = "top.FAttention"(%arg0, %arg0, %arg0, %1, %0) : (tensor<1x16xf32>, tensor<1x16xf32>, tensor<1x16xf32>, tensor<1x1x16x16xf32>, none) -> tensor<1x16xf32> loc(#loc3)\n'
                for i in range(12)
            ),
        )
        out_v = valen_mod.mask_vision_ir(ir_valen, 16)
        self.assertIn("%arg4: tensor<1x1x16x16xf32>", out_v)
        self.assertNotIn("top.Tile", out_v)

    def test_asr_right_transpose_gated_by_hidden_size(self):
        # 1.7B (h=2048) uses right_transpose=True for BF16; 0.6B (h=1024) stays False.
        self.assertTrue(hasattr(asr_mod, "right_transpose_enabled"))
        self.assertFalse(asr_mod.right_transpose_enabled(1024, "bf16"))
        self.assertTrue(asr_mod.right_transpose_enabled(2048, "bf16"))
        self.assertFalse(asr_mod.right_transpose_enabled(2048, "w4bf16"))


if __name__ == "__main__":
    unittest.main()
