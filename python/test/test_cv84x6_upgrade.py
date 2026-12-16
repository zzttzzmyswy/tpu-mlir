"""CPU-only regression checks for immutable inputs and ordered graph assembly."""
import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

if __package__:
    from .cv84x6_test_env import PY_ROOT
else:
    from cv84x6_test_env import PY_ROOT  # noqa: F401 - prepare package imports

from llm import cv84x6 as cv
from llm import cv84x6_bmodel as bm
from llm import cv84x6_upgrade as up


class UpgradeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.hf = root / "hf"
        self.base = root / "base"
        self.output = root / "final"
        self.work = root / "scratch"
        self.hf.mkdir()
        (self.base / "config").mkdir(parents=True)
        for folder in (self.hf, self.base / "config"):
            bm.write_json(folder / "config.json", {"hidden": 16})
        (self.base / "old.bmodel").write_bytes(b"old")
        self.meta = self.base / "model-manifest.json"
        bm.write_json(self.meta, {"model": "old.bmodel"})
        self.validate = Mock()

    def begin(self, **kwargs):
        return up.workspace(self.hf, self.base, self.output, self.work, self.validate, **kwargs)

    def test_legacy_source_and_external_payload(self):
        payload = self.base / "external.bin"
        payload.write_bytes(b"original")
        with self.begin() as volume:
            self.validate.assert_called_once_with({"model": "old.bmodel", "num_core": 4},
                                                  {"hidden": 16})
            self.assertEqual(volume.model.read_bytes(), b"old")
            (volume.dest / volume.model.name).write_bytes(b"new")
            self.assertFalse(self.output.exists())
            result = volume.publish([payload], {"net": 1}, {"weight": 2}, "static")
        self.assertFalse(volume.work.exists())
        self.assertEqual(result.read_bytes(), b"new")
        self.assertEqual((self.base / "old.bmodel").read_bytes(), b"old")
        self.assertNotIn("num_core", json.loads(self.meta.read_text()))
        digests = json.loads((self.output / "audit/sha256.json").read_text())
        self.assertEqual(digests, {"old.bmodel": hashlib.sha256(b"new").hexdigest(),
                                   "external.bin": hashlib.sha256(b"original").hexdigest()})
        self.assertEqual((self.output / "audit/model_info.txt").read_text(), "static")
        with self.assertRaises(FileExistsError), self.begin():
            self.fail("overwriting an existing output")

    def test_reject_bad_inputs_before_staging(self):
        for jobs in (0, -1):
            with self.assertRaisesRegex(ValueError, "job"), self.begin(jobs=jobs):
                self.fail()
        with cv.target(2), self.assertRaisesRegex(ValueError, "Base uses 4"), self.begin():
            self.fail()
        bm.write_json(self.hf / "config.json", {"hidden": 8})
        with self.assertRaisesRegex(ValueError, "configurations differ"), self.begin():
            self.fail()
        self.work = self.base / "scratch"
        with self.assertRaisesRegex(ValueError, "outside"), self.begin():
            self.fail()
        self.assertFalse(self.work.exists())
        self.assertFalse(self.output.exists())

    def test_failure_does_not_publish_partial_files(self):
        with self.assertRaisesRegex(RuntimeError, "seal"), self.begin() as volume:
            (volume.dest / volume.model.name).write_bytes(b"new")
            volume.publish([], {}, {}, "", seal=Mock(side_effect=RuntimeError("seal")))
        self.assertFalse(volume.dest.exists())
        self.assertFalse(self.output.exists())
        with self.assertRaises(FileExistsError), self.begin() as volume:
            (volume.dest / volume.model.name).write_bytes(b"new")
            self.output.mkdir()
            volume.publish([], {}, {}, "")
        self.assertEqual(list(self.output.iterdir()), [])

    def test_missing_model_never_publishes_full_inventory(self):
        for invalid in ("missing", "empty", "link"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError), self.begin() as volume:
                out = volume.dest / volume.model.name
                if invalid == "empty":
                    out.touch()
                if invalid == "link":
                    out.symlink_to(volume.model)
                volume.publish([], {}, {}, "", full_checksums=True)
            self.assertFalse(self.output.exists())

    def test_full_checksums_and_metadata(self):
        for n in cv.CORE_COUNTS:
            bm.write_json(self.meta, {"model": "old.bmodel", "num_core": n})
            self.output = self.base.parent / f"out{n}"
            with cv.target(n), self.begin() as volume:
                (volume.dest / volume.model.name).write_bytes(b"new")
                volume.publish([], {}, {}, "", extra_audit={"inventory": {"net": n}},
                               full_checksums=True)
            self.assertEqual(json.loads((self.output / self.meta.name).read_text())["num_core"], n)
            checks = json.loads((self.output / "audit/sha256.json").read_text())
            self.assertIn("audit/inventory.json", checks)
            self.assertNotIn("audit/sha256.json", checks)
            for name, digest in checks.items():
                self.assertEqual(bm.sha256(self.output / name), digest)

    def test_embedding_header_and_stride(self):
        table = self.base / "embed_bf16.bin"
        header = struct.pack("<4s6I", b"EMBF", 1, 3, 4, 0, 8, 64).ljust(64, b"\0")
        table.write_bytes(header + bytes(24))
        self.assertEqual(up.embedding(table, 3, 4), table)
        with self.assertRaises(ValueError):
            up.embedding(table, 4, 3)
        table.write_bytes(header + bytes(23))
        with self.assertRaises(ValueError):
            up.embedding(table, 3, 4)

    def test_graph_order_target_and_duplicate_profiles(self):
        plan = up.GraphPlan()
        manifest = {}

        def stage(name):
            def compile_graph(src, dest, updates):
                self.assertNotEqual(src, dest)
                self.assertTrue(src.is_dir() and dest.is_dir())
                updates[name] = cv.num_core()
                return [dest.name], {name: cv.num_core()}
            return compile_graph

        with cv.target(2):
            plan.parallel([("b", stage("b")), ("a", stage("a"))], self.base, manifest, 2)
        self.assertEqual(plan.parts, ["o_b", "o_a"])
        self.assertEqual(manifest, {"b": 2, "a": 2})
        self.assertEqual(list(plan.profiles.items()), list(manifest.items()))
        with self.assertRaisesRegex(ValueError, "Duplicate compiler profile"):
            plan.extend("late", ["unused"], {"b": 4})
        self.assertNotIn("unused", plan.parts)

    def test_scalar_embedding_indices_never_use_bf16(self):
        from llm import PaddleOCRVL18 as vl
        for n in cv.CORE_COUNTS:
            for length in (1, 2048):
                with cv.target(n), patch.object(cv, "resolve_chip", return_value="bm1684x2"), \
                        patch.object(vl, "emit"), patch.object(vl.subprocess, "run") as run:
                    out = vl.build(self.hf, self.work / str(n), ("embedding", length), "BF16")
                    args = run.call_args.args[0]
                    self.assertEqual(args[args.index("--num_core") + 1], str(n))
                    if n > 1 and length == 1:
                        table = out.parent / args[args.index("--quantize_table") + 1]
                        expected = {"base F32", "rows F32", *(f"col{i} F32" for i in range(1, n))}
                        self.assertEqual(set(table.read_text().splitlines()), expected)
                    else:
                        self.assertNotIn("--quantize_table", args)


class AssemblyTest(unittest.TestCase):
    @staticmethod
    def graph(name, key, size=64, stages=1):
        net = Mock()
        net.Name.return_value = name.encode()
        net.ParameterLength.return_value = stages
        stage = net.Parameter.return_value
        stage.InputTensorLength.return_value = stage.OutputTensorLength.return_value = 0
        coeff = stage.CoeffMem.return_value
        coeff.CheckCodeAsNumpy.return_value.tobytes.return_value = key
        coeff.BinaryCoeff.return_value.Size.return_value = size
        return net

    def test_alias_needs_owner_even_if_later_part_contains_full_bank(self):
        source = self.graph("shift_tail", b"w")
        alias = self.graph("shift_tail", b"w", size=0)
        other = self.graph("later", b"w")
        with patch.object(bm, "read_header", return_value=(None, None, [source])), \
                patch.object(bm, "_write_nets") as write, patch.object(bm, "rename"), \
                patch.object(bm, "bind_references"):
            temporary = bm.prepare_base(None, {"shift_tail": alias, "later": other})
            self.assertEqual(temporary, ["temp_0"])
            self.assertEqual(write.call_args.args[-1], [source])
            self.assertFalse(bm.prepare_base(None, {"later": other, "shift_tail": alias}))
            self.assertEqual(write.call_args.args[-1], [])

    def test_full_replacement_drops_old_commands_but_keeps_needed_banks(self):
        old = self.graph("pf_causal", b"mask", stages=11)
        selector = self.graph("qsa_select", b"selector")
        keep = self.graph("vit", b"vision")
        replacement = self.graph("pf_causal", b"mask", stages=11)
        gather = self.graph("gather", b"selector")
        with patch.object(bm, "read_header", return_value=(None, None, [old, selector, keep])), \
                patch.object(bm, "_write_nets") as write, patch.object(bm, "rename"), \
                patch.object(bm, "bind_references"):
            additions = {"pf_causal": replacement, "gather": gather}
            self.assertFalse(bm.prepare_base(None, additions, drop={"qsa_select"}))
            self.assertEqual(write.call_args.args[-1], [keep])
            replacement.Parameter.return_value.CoeffMem.return_value.BinaryCoeff.return_value.Size.return_value = 32
            self.assertEqual(bm.prepare_base(None, additions, drop={"qsa_select"}), ["temp_0"])
            self.assertEqual(write.call_args.args[-1], [old, keep])

    def test_missing_or_duplicate_part(self):
        with self.assertRaisesRegex(ValueError, "No replacement"):
            up.replacements([], None)
        with self.assertRaisesRegex(ValueError, "Repeated replacement"):
            up.replacements(["a", "b"], lambda path: {"alias": path})

    def test_post_combine_stage_and_coefficient_checks(self):
        old = {"select": self.graph("select", b"w")}
        new = {"gather": self.graph("gather", b"w")}
        kwargs = {"drop": {"select"}, "owners": {"gather": "select"}}
        up.check_mapping(old, new, new, **kwargs)
        for merged, reason in (({}, "inventory"),
                               ({"gather": self.graph("gather", b"w", stages=2)}, "Stage count"),
                               ({"gather": self.graph("gather", b"bad")}, "Bad stage mapping")):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                up.check_mapping(old, new, merged, **kwargs)
        bad = {"gather": self.graph("gather", b"bad")}
        with self.assertRaisesRegex(ValueError, "Changed coefficient"):
            up.check_mapping(old, bad, bad, **kwargs)

    def test_missing_or_ambiguous_net_rejected_before_write(self):
        net = self.graph("vit", b"w")
        with patch.object(bm, "read_header", return_value=(None, None, [net, net])), \
                patch.object(bm, "_write_nets") as write:
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                bm.drop_nets(None, ["vit"])
            with self.assertRaisesRegex(ValueError, "Missing"):
                bm.drop_nets(None, ["other"])
            write.assert_not_called()


    def test_owner_and_alias_offsets_round_trip(self):
        owner = self.graph("decode", b"same")
        alias = self.graph("prefill", b"same")

        def positions(net, start, size, offset):
            block = net.Parameter(0).CoeffMem().BinaryCoeff()
            block.Start.return_value = start
            block.Size.return_value = size
            block._tab.Pos = offset

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "acc"
            path.write_bytes(bytes(128))
            data = bytearray(64)
            positions(owner, 12, 64, 16)
            positions(alias, 12, 64, 32)
            reader = Mock(return_value=(None, data, [owner, alias]))
            struct.pack_into("<QQ", data, 32, 12, 64)
            bm.bind_references(path, restore=False, reader=reader)
            self.assertEqual(struct.unpack_from("<QQ", path.read_bytes(), 96), (0, 0))
            # The combined file relocates the bank and may relocate empty entries.
            positions(owner, 1234, 64, 16)
            positions(alias, 60, 0, 32)
            bm.bind_references(path, restore=True, reader=reader)
            self.assertEqual(struct.unpack_from("<QQ", path.read_bytes(), 96), (1234, 64))
            positions(alias, 12, 64, 32)
            with self.assertRaisesRegex(ValueError, "reference mismatch"):
                bm.bind_references(path, restore=False, reader=reader)
            reader.return_value = None, data, [alias, owner]
            positions(alias, 0, 0, 32)
            with self.assertRaisesRegex(ValueError, "No owner"):
                bm.bind_references(path, restore=True, reader=reader)

    def test_fold_failure_preserves_previous_stage_and_input(self):
        def bind(path, *, restore):
            path.write_bytes(b"original" if restore else b"compact")

        def fail(parts, out):
            self.assertEqual([p.read_bytes() for p in parts], [b"compact", b"extra"])
            out.write_bytes(b"partial")
            raise RuntimeError("interrupted combine")

        with tempfile.TemporaryDirectory() as directory, patch.object(bm, "bind_references", bind), \
                patch.object(bm, "combine", fail):
            work = Path(directory)
            acc, part = work / "acc", work / "part"
            part.write_bytes(b"original")
            bm.fold_bmodel(acc, part, work)
            part.write_bytes(b"extra")
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                bm.fold_bmodel(acc, part, work)
            self.assertEqual(acc.read_bytes(), b"original")
            self.assertEqual(part.read_bytes(), b"extra")
            self.assertEqual(set(work.iterdir()), {acc, part})

    def test_batch_fold_consumes_only_its_private_inputs_in_order(self):
        def combine(parts, out):
            out.write_bytes(b"".join(p.read_bytes() for p in parts))

        with tempfile.TemporaryDirectory() as directory, patch.object(bm, "combine", combine), \
                patch.object(bm, "bind_references") as bind:
            work = Path(directory)
            acc = bm.StageAccumulator(work, batch=3)
            with self.assertRaisesRegex(ValueError, "No bmodels"):
                acc.finish(work / "empty")
            for i in range(6):
                part = work / f"p{i}"
                part.write_bytes(bytes([i]))
                acc.add(part)
            dest = acc.finish(work / "stage")
            self.assertEqual(dest.read_bytes(), bytes(range(6)))
            self.assertEqual(list(work.iterdir()), [dest])
            self.assertEqual(bind.call_count, 6)
            self.assertTrue(all(call.args[0].name in ("_acc.bmodel", "combined.bmodel")
                                for call in bind.call_args_list))

    def test_read_only_extension_restores_aliases_before_publish(self):
        def bind(path, *, restore):
            if restore:
                self.assertEqual(path.read_bytes(), b"compact+graphs")
                self.assertFalse(output.exists())
                path.write_bytes(b"restored")
            else:
                self.assertNotEqual(path, source)
                self.assertEqual(path.read_bytes(), b"stock")
                path.write_bytes(b"compact")

        def combine(parts, out):
            out.write_bytes(b"+".join(part.read_bytes() for part in parts))
            return out

        with tempfile.TemporaryDirectory() as directory, patch.object(bm, "combine", combine):
            root = Path(directory)
            source, graphs, output = root / "base", root / "graphs", root / "result"
            source.write_bytes(b"stock")
            source.chmod(0o444)
            graphs.write_bytes(b"graphs")
            with patch.object(bm, "bind_references", side_effect=ValueError("bad key")):
                with self.assertRaisesRegex(ValueError, "bad key"):
                    bm.combine_extension(source, [graphs], output)
                self.assertEqual(set(root.iterdir()), {source, graphs})
            with patch.object(bm, "bind_references", bind):
                bm.combine_extension(source, [graphs], output)
                with self.assertRaises(FileExistsError):
                    bm.combine_extension(source, [graphs], output)
            self.assertEqual(output.read_bytes(), b"restored")
            self.assertEqual(source.read_bytes(), b"stock")
            self.assertEqual(source.stat().st_mode & 0o777, 0o444)


    def test_batch_volume_includes_external_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, dest = root / "B1", root / "CB"
            (source / "config").mkdir(parents=True)
            (source / "config/config.json").write_text("{}")
            dest.mkdir()
            (dest / "model.bmodel").touch()
            manifest = {"model": "model.bmodel", "num_core": 2,
                        "embed_file": "embed_bf16.bin", "mtp_seed_norm": "mtp_norm.bin"}
            with cv.target(2):
                with self.assertRaises(FileNotFoundError):
                    bm.publish_extension(source, dest, manifest)
                self.assertFalse((dest / "model-manifest.json").exists())
                for key in ("embed_file", "mtp_seed_norm"):
                    (source / manifest[key]).write_bytes(key.encode())
                with self.assertRaises(ValueError):
                    bm.publish_extension(source, dest, dict(manifest, embed_file="../outside.bin"))
                bm.publish_extension(source, dest, manifest)
                self.assertEqual(json.loads((dest / "model-manifest.json").read_text()), manifest)
                self.assertEqual((dest / "config/config.json").read_text(), "{}")
                for key in ("embed_file", "mtp_seed_norm"):
                    self.assertEqual((dest / manifest[key]).read_bytes(), key.encode())
                with self.assertRaises(FileExistsError):
                    bm.publish_extension(source, dest, manifest)

    def test_minicpm_extension_rejects_stale_stage_width(self):
        from llm import MiniCPMV4_7Fused4Core as mc
        net = {"name": "shift", "addr_mode": 2, "parameter": [{"core_num": 2}, {"core_num": 2}]}
        with cv.target(2):
            mc.check_batch_stages([net])
            for field, value in (("core_num", 4), ("cpu_mem_size", 1), ("is_dynamic", True)):
                bad = dict(net, parameter=[net["parameter"][0], {"core_num": 2, field: value}])
                with self.assertRaisesRegex(ValueError, "shift"):
                    mc.check_batch_stages([bad])
