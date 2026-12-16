"""CV84X6 static export contracts. No checkpoint, SDK or TPU required."""
import argparse
import io
import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

if __package__:
    from .cv84x6_test_env import PY_ROOT
else:
    from cv84x6_test_env import PY_ROOT

from llm import MiniCPMV4_7Upgrade as mini
from llm import Qwen3_5Upgrade as dense
from llm import Qwen3_6MoeUpgrade as moe
from llm import Qwen3_8Upgrade as mtp
from llm import Qwen4Upgrade as qsa
from llm import cv84x6 as cv
from llm import cv84x6_bmodel as bm
from llm import cv84x6_graph as graph
from llm import cv84x6_kernels as kernels
from llm import cv84x6_ops as ops
from llm.cv84x6_gdn import GDN32, GDN64


class TargetTest(unittest.TestCase):
    def test_static_gdn_masks_and_schur_step_are_part_of_the_graph_abi(self):
        for layout in (GDN32, GDN64):
            for length in (4, 16):
                self.assertEqual(layout.mask_count(length, length), length.bit_length() - 1)
            for length, chunk in ((0, 4), (9, 8), (96, 24), (16, 0), (1, 1)):
                with self.assertRaises(ValueError):
                    layout.steps(length, chunk)
        self.assertEqual(GDN32.steps(2048, 32), (5, 4))
        self.assertEqual(GDN32.mask_count(2048, 32), 4)
        self.assertEqual(GDN64.steps(2048, 32), (5, 5))
        self.assertEqual(GDN64.steps(2048, 64), (6, 5))
        self.assertEqual(GDN64.mask_count(2048, 64), 6)
        for cores in cv.CORE_COUNTS:
            with cv.target(cores):
                for chunk, layout in ((32, GDN32), (64, GDN64)):
                    op = ops.ChunkGdn("test", "test", chunk=chunk)
                    for length in ops.GDN_LENGTHS:
                        self.assertEqual(op.input_shapes(length)[8],
                                         (layout.mask_count(length, chunk), 1, chunk, chunk))

    def test_chip_alias_follows_active_deploy_tool(self):
        for chip in ("bm1684x2", "cv84x6"):
            tool = f"/{chip}/model_deploy.py"
            with patch.object(cv.shutil, "which", return_value=tool), \
                    patch.object(cv.subprocess, "check_output",
                                 return_value=f"  --chip {{auto,{chip},cpu}}") as probe:
                for alias in ("BM1684X2", "cv84x6", "cv84x2"):
                    self.assertEqual(cv.resolve_chip(alias), chip)
                self.assertEqual(cv.resolve_chip("other"), "other")
                probe.assert_called_once_with([tool, "--help"], text=True)
        with patch.object(cv.shutil, "which", return_value=None):
            self.assertEqual(cv.resolve_chip("cv84x6"), "bm1684x2")


    def test_standalone_target_without_package_path(self):
        # Legacy direct-script invocations see the llm directory itself.
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        program = """
import cv84x6 as cv
import AuxGdnPpl as aux
import Qwen3AsrFused4Core as asr
import Qwen3_5StaticVit as vit
import Qwen3_8Fused4Core as dense
import Qwen3EmbedFused4Core as embed
import Qwen3RerankerFused4Core as rank
import ValenFused4Core as valen
import WeMMOmniFused4Core as wemm
with cv.target(2):
    for module in (aux, asr, vit, dense, embed, rank, valen, wemm,
                   dense.dense, vit.bm, dense.dense.gdn, aux.build_kernels):
        assert module.cv.num_core() == 2
"""
        subprocess.run([sys.executable, "-c", program], cwd=PY_ROOT / "llm", env=env, check=True)

    def test_cli_and_scope(self):
        parser = argparse.ArgumentParser()
        cv.add_core_argument(parser)
        self.assertEqual(parser.parse_args([]).num_core, 4)
        for n in (1, 2, 4):
            self.assertEqual(parser.parse_args(["--num_core", str(n)]).num_core, n)
            with cv.target(n):
                self.assertEqual(cv.num_core(), n)
                self.assertEqual(kernels.core_flag(), f"-DCV84X6_NUM_CORES={n}")
                self.assertEqual(bool(cv.multicore_attr()), n > 1)
                with self.assertRaises(RuntimeError), cv.target(1):
                    raise RuntimeError
                self.assertEqual(cv.num_core(), n)
        self.assertEqual(cv.num_core(), 4)
        for bad in (-1, 0, 3, 5, 1.0, True, "2", None):
            with self.assertRaises(ValueError):
                cv.check_count(bad)
        for bad in (-1, 0, 3, 5, 1.0, True, "2,3", None):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                parser.parse_args(["--num_core", str(bad)])

    def test_converter_dispatch(self):
        self.assertEqual(cv.converter_cores(argparse.Namespace()), 4)
        self.assertEqual(cv.converter_cores(argparse.Namespace(num_core=None)), 4)
        for count in cv.CORE_COUNTS:
            self.assertEqual(cv.converter_cores(argparse.Namespace(num_core=count)), count)
        for count in (0, "2", True, 3):
            with self.assertRaises(ValueError):
                cv.converter_cores(argparse.Namespace(num_core=count))

    def test_worker_target_survives_scope_and_spawn(self):
        with cv.target(2):
            threads = cv.workers(2)
        with threads:
            self.assertEqual(threads.submit(cv.num_core).result(), 2)
        with cv.target(1), cv.workers(1, processes=True,
                                      mp_context=multiprocessing.get_context("spawn")) as pool:
            self.assertEqual(pool.submit(cv.num_core).result(timeout=60), 1)
        self.assertEqual(cv.num_core(), 4)

    def test_final_mlir_coefficients_preserve_owner_and_location(self):
        header = ('module.coeff_addr = 4096 : i64, module.coeff_size = 128 : i64, '
                  'module.weight_file = "weights.npz"')
        line = '%0 = "top.Weight"() : () -> tensor<32xbf16, 4160 : i64> loc(#loc7)'
        text = header + '\n' + line + '\n#loc7 = loc("L0.proj")'
        base, size, filename, locations, weights, source = graph.parse_final_mlir_weights(text)
        self.assertEqual((base, size, filename), (4096, 128, "weights.npz"))
        self.assertEqual(locations, {"#loc7": "L0.proj"})
        self.assertEqual(weights, {"L0.proj": ("32xbf16", 4160)})
        self.assertEqual(source["L0.proj"], (line, "32xbf16", 4160, "#loc7"))
        with self.assertRaisesRegex(ValueError, "coeff_size"):
            graph.parse_final_mlir_weights(line)

    def test_package_only_declared_config_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text("{}")
            (root / "index.json").touch()
            for keep in (True, False):
                path = cv.copy_config(root, root / str(keep), ("config.json", "optional.json"),
                                      preserve_metadata=keep)
                self.assertEqual([item.name for item in path.iterdir()], ["config.json"])
                self.assertEqual((path / "config.json").read_text(), "{}")

    def test_manifests(self):
        cv.check_base({"model": "legacy.bmodel"})
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for n in (1, 2, 4):
                with cv.target(n):
                    cv.write_aux_manifest(root / "det.bmodel", additional=[root / "rec.bmodel"])
                    data = json.loads((root / "model-manifest.json").read_text())
                    self.assertEqual(data, {"num_core": n, "model": "det.bmodel", "parts": ["rec.bmodel"]})
                    cv.check_base(data)
                    if n != 4:
                        with self.assertRaises(ValueError):
                            cv.check_base({"model": "legacy.bmodel"})
        for name in (None, "/other.bmodel", "../other.bmodel", "net.onnx", "a\\b.bmodel", "a\0.bmodel"):
            with self.assertRaises(ValueError):
                cv.check_base({"model": name})

    def test_mixed_width_requires_legacy_vision(self):
        def info(name, count):
            return f"net 0: [{name}] static\nstage 0, core num: {count}\n"

        for n in (2, 4):
            with cv.target(n):
                text = info("qwen4_lm", n)
                cv.verify_core_counts(text)
                mixed = text + info("qwen4_vision_448", 1)
                cv.verify_core_counts(mixed, legacy_vision=True)
                with self.assertRaises(ValueError):
                    cv.verify_core_counts(mixed)
                for bad in ("", text + info("qwen4_lm", 1), text + info("qwen4_vision_448", 3),
                            text + "stage 1, core num: 1\n"):
                    with self.assertRaises(ValueError):
                        cv.verify_core_counts(bad, legacy_vision=True)

    def test_scalar_and_parallel_command_streams(self):
        stage = Mock()
        sub = stage.SubNet.return_value
        sub.IsDynamic.return_value = False
        stage.CoreNum.return_value = 1
        sub.CoreCommandsLength.return_value = 0
        sub.CmdGroupLength.return_value = 1
        self.assertEqual(cv.command_groups(stage), [[sub.CmdGroup(0)]])
        for n in (2, 4):
            stage.CoreNum.return_value = n
            with self.assertRaises(ValueError):
                cv.command_groups(stage)
            sub.CoreCommandsLength.return_value = n
            sub.CoreCommands.return_value.GdmaTiuCommandsLength.return_value = 1
            self.assertEqual(list(map(len, cv.command_groups(stage))), [1] * n)

    def test_private_jit_source_keeps_sdk_includes(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "test.pl"
            stage = Path(td) / "build"
            stage.mkdir()
            sdk = '#include "ppl.h"\n'
            src.write_text(sdk)
            self.assertEqual(kernels.jit_source(src, stage), src)
            header = src.with_name("cv84x6_fa.h")
            header.write_text("#pragma once\nvoid test() {}")
            src.write_text(sdk + '#include "cv84x6_fa.h"\n')
            private = kernels.jit_source(src, stage)
            self.assertEqual(private, stage / src.name)
            self.assertEqual(private.read_text(), sdk + "void test() {}\n")
            self.assertIn("cv84x6_fa.h", src.read_text())
            header.write_text('#include "cv84x6_nested.h"\n')
            with self.assertRaisesRegex(ValueError, "Nested"):
                kernels.jit_source(src, stage)

    def test_preload_before_wheel_import(self):
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {"TPUC_ROOT": td}, clear=True):
            env = kernels.jit_environment(Path(td))
            project = Path(td) / "cross_toolchains/ppl_compile"
            self.assertEqual(env["PPL_PROJECT_ROOT"], str(project))
            self.assertEqual(env["PPL_RUNTIME_PATH"], str(project / "deps"))
            self.assertNotIn("PPL_PROJECT_ROOT", os.environ)
            os.environ["PPL_PROJECT_ROOT"] = "/custom"
            self.assertEqual(kernels.jit_environment(Path(td))["PPL_RUNTIME_PATH"], "/custom/deps")


def lm_ir(n):
    """Minimal final.mlir signature, with physical addresses elided."""
    width = 248320 // n
    names = [f"lm_p{i}" for i in range(n)]
    lines = [json.dumps(names + ["lm_am", "lm_am"]), '"tpu.RMSNorm"()', '"tpu.Reshape"()']
    src = 3 + n
    hid = "tensor<2x2560xbf16, 1>"
    weight = f"tensor<{width}x2560xbf16, 2>"
    slab = f"tensor<2x{width}xbf16, 3>"
    values = f"tensor<2x{n}xf32, 4>"
    indices = f"tensor<2x{n}xi32, 5>"
    ids = [f"%{src + 1 + i}" for i in range(n)]
    for i, result in enumerate(ids):
        lines.append(f'      {result} = "tpu.MatMul"(%{src}, %{2+i}, %0, %0, %0) '
                     '{right_transpose = true, left_transpose = false, output_transpose = false, '
                     f'do_relu = false}} : ({hid}, {weight}) -> {slab}')
    lines.extend(['"tpu.Reshape"()'] * n)
    if n > 1:
        lines.append('"tpu.Concat"()')
    lines.append('"tpu.Cast"()')
    lines.append('"tpu.Arg"() {mode = "ArgMax", axis = 2 : i64, select_last_index = false} '
                 f': (tensor<2x{n}x{width}xf32, 6>) -> ({indices}, {values})')
    lines.append("      return " + ", ".join(ids + ["%values", "%indices"]) + " : "
                 + ", ".join([slab] * n + [values, indices]))
    return "\n".join(lines)


class OperatorTest(unittest.TestCase):
    def test_projection_and_first_index_reduction(self):
        for n in (1, 2, 4):
            with cv.target(n):
                layout = cv.HeadLayout(248320, n)
                self.assertEqual(layout.output_types(8), [(8, [8, 248320 // n])] * n
                                 + [(0, [8, n]), (6, [8, n])])
                graph = lm_ir(n)
                text = kernels.parallel_lm(graph, "head", 2560)
                self.assertEqual(text.count('"tpu.Custom"'), n)
                self.assertEqual(text.count('"tpu.CoreParallel"'), int(n > 1))
                self.assertIn(f"%{4 + n}#{n+1}", text)
                for wrong in (graph.replace("index = false", "index = true"),
                              graph.replace("ArgMax", "ArgMin"), graph.replace("lm_p0", "bad")):
                    with self.assertRaises(ValueError):
                        kernels.parallel_lm(wrong, "head", 2560)
                top, m = Mock(), Mock()
                cv.emit_candidates(m, top, str, Mock(), layout, 2, list(range(n)))
                self.assertEqual(top.ConcatOp.call_count, int(n > 1))
                self.assertFalse(top.ArgOp.call_args.kwargs["select_last_index"])
                self.assertEqual(len(m.create_return_op.call_args.args[0]), n + 2)
        for n in (2, 3, 4):
            with self.assertRaises(ValueError):
                cv.HeadLayout(5, n)

    def test_gdn_profiles(self):
        for n in (1, 2, 4):
            with cv.target(n):
                for mod, heads in ((dense, 32), (moe, 32), (mtp, 48), (mini, 32), (qsa, 32)):
                    op = mod.GDN
                    ir = op.mlir(512)
                    self.assertIn(f"module.cores = {n} : i64", ir)
                    self.assertIn(f'tensor<1x512x{heads}x128xbf16>', ir)
                    self.assertIn(f'tensor<1x{heads}x128x128xbf16>', ir)
                    self.assertIn(f'name = "{op.kernel}"', ir)
                    self.assertIn("6x1x64x64" if mod is qsa else "4x1x32x32", ir)
                    with self.assertRaises(ValueError):
                        op.mlir(63)
                self.assertIn("2x1x4x4", qsa.GDN.mlir(4))
                with self.assertRaises(ValueError):
                    moe.GDN.mlir(4)
        with self.assertRaises(ValueError):
            ops.ChunkGdn("test", "test", 48, 64)

    def test_prefill_geometry_and_traffic(self):
        for n in (1, 2, 4):
            with cv.target(n):
                for causal in (True, False):
                    for family in ("qwen36", "minicpmv47"):
                        op = ops.GqaPrefill(family, causal)
                        m, k = 256, 512
                        config = [(m, k)]
                        net = Mock()
                        net.ParameterLength.return_value = 1
                        name = family + ("_pf_fa_causal" if causal else "_pf_fa")
                        shapes = [[1, m, 16, 256], [1, k, 2, 256], [1, k, 2, 256]]
                        shapes += [] if causal else [[1, 1, m, k]]
                        shapes.append([1, m, 4096])
                        expected = (2 * (m * 1024 + 832 * 512) + 64 * 64 * 4 if causal else
                                    2 * (m * 1024 + k * 640)) * (4 // n)
                        traffic = [{"s2l": expected, "end": 10} for _ in range(n)]
                        inventory = Mock(return_value={name: net})
                        manifest = {}
                        with patch.object(bm, "coefficient_key", return_value=1 if causal else None), \
                                patch.object(bm, "tensor_layout", return_value=[(8, s) for s in shapes]), \
                                patch.object(kernels, "check_calls") as check, \
                                patch.object(kernels, "compile_profile", return_value=traffic):
                            op.build(None, Path(), config, {}, Mock(), inventory, manifest)
                            check.assert_called_once()
                            self.assertEqual(check.call_args.args[-1], n if causal else 4 // n)
                            self.assertIn([[m, k]], manifest.values())
                            traffic[-1]["s2l"] = 0
                            with self.assertRaises(ValueError):
                                op.build(None, Path(), config, {}, Mock(), inventory)

    def test_reused_kernels_keep_family_marker(self):
        with patch.object(kernels, "preload") as preload:
            mini.KERNELS.attention(Path(), attention="minicpmv47_prefill")
            specs = preload.call_args.args[1]
            self.assertEqual(specs["minicpmv47_prefill"].source, "qwen36_prefill")
            mini.KERNELS.attention(Path(), router=True)
            self.assertEqual(preload.call_args.args[1]["minicpmv47_router"].source, "qwen36_router")
            with self.assertRaises(ValueError):
                moe.KERNELS.attention(Path(), router=True, attention="qwen36_causal")

    def test_expert_bank_projection_order(self):
        ne, hidden, inter, lanes = 2, 256, 512, 16
        x = np.arange(ne * inter * 2 * hidden, dtype=np.uint8).reshape(ne, inter * 2, hidden)
        down = np.full((ne, hidden, inter), 8, dtype=np.uint8)

        def pack(w):
            return w[:, ::2], np.arange(w.size // 128).reshape(len(w), -1)

        for n in (1, 2, 4):
            with cv.target(n):
                weights = {}
                ops.pack_stacked(weights, "L.", ne, hidden, inter, lanes, x, down, pack, splits=2)
                self.assertEqual(len(weights), 18)
                self.assertTrue(np.all(weights["L.exp_s1_down.qzeros"] == 0x88))
                self.assertTrue(np.all(weights["L.exp_s1_down.qweight"] == 8))
                np.testing.assert_array_equal(weights["L.exp_s1_gate.scales"][0, 1, :4],
                                              [2, 3, 34, 35])
                ir = ops.expert_mlir("experts", 12, 16)
                self.assertEqual(ir.count('"top.Input"'), 25)
                self.assertIn(f"module.cores = {n} : i64", ir)
                with self.assertRaises(ValueError):
                    ops.expert_mlir("experts", 3, 16)
        with self.assertRaises(ValueError):
            ops.pack_experts({}, "", ne, hidden, inter, lanes, lambda *_: (x, x))


if __name__ == "__main__":
    unittest.main()
