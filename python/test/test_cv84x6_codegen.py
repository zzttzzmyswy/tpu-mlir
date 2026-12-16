"""Weight-free integration tests for the CV84X6 TPU-MLIR toolchain.

Run inside the export image with a private executable TMPDIR and the
checkout's python/ first on PYTHONPATH. No board or model download.
"""
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if __package__:
    from .cv84x6_test_env import PY_ROOT
else:
    from cv84x6_test_env import PY_ROOT  # noqa: F401 - prepare package imports

from llm import MiniCPMV4_7Upgrade as mini
from llm import Qwen3_5Upgrade as dense
from llm import Qwen3_6MoeUpgrade as moe
from llm import Qwen3_8Upgrade as mtp
from llm import Qwen4Upgrade as qsa
from llm import cv84x6 as cv
from llm import cv84x6_bmodel as bm
from llm import cv84x6_kernels as kernels


@unittest.skipUnless(os.environ.get("TPUC_ROOT") and shutil.which("tpuc-opt"),
                     "requires the TPU-MLIR export image")
class CodegenTest(unittest.TestCase):
    def setUp(self):
        import tpu_mlir  # noqa: F401 - initialize PPL before the MLIR bindings
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        # An invalid PPL tile may emit a device assertion in the host JIT.
        # Bound each subprocess so a regression cannot hang the test suite.
        run = subprocess.run

        def bounded(*args, **kwargs):
            kwargs.setdefault("timeout", 180)
            return run(*args, **kwargs)

        patcher = patch.object(subprocess, "run", bounded)
        patcher.start()
        self.addCleanup(patcher.stop)

    def check_stage(self, path):
        _, _, nets = bm.read_header(path)
        net, = nets
        bm.check_static(net)
        self.assertEqual(net.ParameterLength(), 1)
        stage = net.Parameter(0)
        self.assertEqual(stage.CoreNum(), cv.num_core())
        self.assertEqual(len(kernels.compile_profile(path.parent)), cv.num_core())

    def test_split_k_lse(self):
        # The v2 LSE backend suggests 4/2/1 KV heads per core. The PPL
        # recurrence must visit all of them without growing the SRAM tile.
        for count in cv.CORE_COUNTS:
            with self.subTest(count=count), cv.target(count):
                sub = self.work / str(count)
                env = moe.compile_ppl(sub / "plugins", decode=True)
                self.check_stage(moe.packed_fa(sub, 2, 256, env=env))
                kernels.check_calls(sub, "qwen36_decode", 2)

    def test_recurrent_and_expert_abis(self):
        for count in cv.CORE_COUNTS:
            with self.subTest(count=count), cv.target(count):
                root = self.work / str(count)
                env = kernels.gdn_env(root / "ppl")
                for family in (dense, moe, mini, mtp):
                    op = family.GDN
                    self.check_stage(op.build(root / op.kernel, 64, env))
                env = kernels.kernel_env(root / "moe", ["moe_experts"])
                for family, kernel in ((moe, "moe_pf"), (mini, "mc47_moe_pf")):
                    name = f"{kernel}_group"
                    text = family._expert_mlir(name, 12, 16)
                    self.check_stage(kernels.custom_stage(root / name, name, text, kernel, 25, 1, env))

    def test_qsa_static_score(self):
        for count in cv.CORE_COUNTS:
            with self.subTest(count=count), cv.target(count):
                sub = self.work / str(count)
                sub.mkdir()
                source, model = sub / "qsa.mlir", sub / "qsa.bmodel"
                source.write_text(qsa.pf._render_qsa_score_bf16_mlir(
                    16, 20480, 4, 128, "bm1684x2", bf16_output=True))
                qsa.pf._compile_tpu_io_tag_bmodel(source, model, sub)
                self.check_stage(model)

    def test_qsa_score_ladder(self):
        # Exercise the actual layer grouping and combined model, including
        # the short 64-query prefill bucket that can lose its second core.
        cfg = {"text_config": {"indexer_n_heads": 4, "indexer_head_dim": 128}}
        (self.work / "config.json").write_text(json.dumps(cfg))
        configs = qsa.pf.DEFAULT_QSA_SCORE_CONFIGS
        self.assertIn((64, 1024), configs)
        for count in cv.CORE_COUNTS:
            with self.subTest(count=count), cv.target(count):
                sub = self.work / str(count)
                model = qsa.pf.build_qsa_score(self.work, sub, bf16_input=True, bf16_output=True)
                _, _, (net,) = bm.read_header(model)
                self.assertEqual(net.ParameterLength(), len(configs))
                bm.check_static(net)
                for i, (mq, groups) in enumerate(configs):
                    stage = net.Parameter(i)
                    self.assertEqual(stage.InputTensor(0).Shape(0).Dim(0), mq)
                    self.assertEqual(stage.InputTensor(1).Shape(0).Dim(0), groups)


if __name__ == "__main__":
    unittest.main()
