"""Lossless Qwen4 upgrade contracts. No model, board or compiler process required."""

import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

if __package__:
    from .cv84x6_test_env import PY_ROOT
else:
    from cv84x6_test_env import PY_ROOT  # noqa: F401 - prepare package imports

from llm import Qwen4Upgrade as upgrade


class UpgradeTest(unittest.TestCase):

    def test_inventory_keeps_all_layer_owners_and_vision(self):
        cfg = {
            "text_config": {
                "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 10
            },
            "vision_config": {
                "depth": 27
            },
        }
        base = upgrade.network_names(cfg)
        new = upgrade.network_names(cfg, upgraded=True)
        self.assertEqual(len(base), 169)
        self.assertEqual(len(new), 257)
        self.assertIn("qwen4_pair_qsa_fa", new)
        self.assertIn("qwen4_pair_fa", new)
        self.assertEqual(base - new, {"qsa_select"})
        self.assertTrue(upgrade.VISION <= base)
        self.assertIn("qwen4_qsa_shift_tail", new)
        self.assertIn("qwen4_qsa_fa", new)
        self.assertNotIn("qwen4_qsa_shift_head", new)
        for layer in range(40):
            self.assertEqual(f"qwen4_qsa_query_{layer}" in new, layer % 4 == 3)
        for width in range(2, 9):
            self.assertEqual(f"qwen4_cb_scatter_b{width}" in new, width > 4)
            for name, _ in upgrade.SHIFT:
                batch = f"qwen4_cb_{name[6:]}_b{width}"
                self.assertIn(batch, new)
                self.assertEqual(batch in base, width in (2, 4))
        self.assertNotIn("qwen4_cb_lm_head_b9", new)

    def test_narrow_shifted_cpu_ple_never_packages_hau(self):
        from llm import Qwen4Fused4Core as fused
        cfg = {
            "text_config": {"layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 10,
                            "vocab_size": 248320},
            "vision_config": {"depth": 27},
        }
        approved = upgrade.network_names(cfg, upgraded=True)
        for count in (1, 2, 4):
            with self.subTest(count=count), upgrade.cv.target(count), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                (root / "config.json").write_text(json.dumps(cfg))
                legacy = count == 4
                parts = fused.expected_network_names(cfg, "cpu_w4", embed_layout="cpu_bf16",
                                                     rope_layout="cpu", vision_prep="cpu", shift_stage=True)
                self.assertEqual("qsa_select" in parts, legacy)
                self.assertIn("qwen4_qsa_kv_gather", parts)
                self.assertIn("qsa_select", fused.expected_network_names(cfg, "cpu_w4"))
                for name in [*parts, "qsa_select"]:  # Also exercise a stale prebuilt selector.
                    (root / (name + ".bmodel")).touch()
                out = root / "volume"
                out.mkdir()
                info = f"net 0: [test] static\nstage 0, core num: {count}\nhost mem size: 0"
                with mock.patch.object(fused.subprocess, "run") as run, mock.patch.object(
                        fused.subprocess, "check_output", return_value=info):
                    fused.combine_all(out, root, prebuilt_dir=root, cpu_ple=True, shift_stage=True)
                self.assertEqual(str(root / "qsa_select.bmodel") in run.call_args.args[0], legacy)
                meta = json.loads((out / "model-manifest.json").read_text())
                self.assertEqual(meta.get("qsa_select_layout"), None if legacy else "group_index_v1")
                self.assertEqual(meta["network_count"], 140 + legacy)
                base = upgrade.network_names(cfg)
                self.assertEqual(len(base), 168 + legacy)
                self.assertEqual("qsa_select" in base, legacy)
                self.assertEqual(upgrade.network_names(cfg, upgraded=True), approved)

    def test_shifted_batch_inventory_checks_selector_layout(self):
        from llm import Qwen4Fused4Core as fused
        names = [f"qwen4_cb_{n}" for n in range(28)]
        base = [f"base{i}" for i in range(139)] + ["qwen4_qsa_kv_gather"]
        meta = {"qsa_select_layout": "group_index_v1"}
        with upgrade.cv.target(2):
            info = "".join(f"net {i}: [{net}] static\naddr mode: 2\nstage 0, core num: 2\n"
                           for i, net in enumerate(base + names)) + "host mem size: 0 (weight: 0)"
            fused.validate_decode_inventory(info, names, manifest=meta)
            for invalid in (info.replace("qwen4_qsa_kv_gather", "qsa_select"),
                            info.replace("addr mode: 2", "addr mode: 0", 1)):
                with self.assertRaises(ValueError):
                    fused.validate_decode_inventory(invalid, names, manifest=meta)
            with self.assertRaises(ValueError):
                fused.validate_decode_inventory(info, names)
            with self.assertRaisesRegex(ValueError, "qsa_select_layout"):
                fused.validate_decode_inventory(info, names, manifest={"qsa_select_layout": "unknown"})

    def test_shift_ownership_splits_only_full_attention(self):
        ownership = {n: upgrade.pf_layers(n) for n, _ in upgrade.SHIFT}
        self.assertEqual(ownership[upgrade.HEAD][-1], (3, "pre"))
        self.assertEqual(ownership[upgrade.TAIL], [(39, "mid")])
        for i in range(40):
            phases = [phase for group in ownership.values() for layer, phase in group if layer == i]
            self.assertEqual(phases, ["pre", "mid"] if i % 4 == 3 else ["linear"])

    def test_command_aliases_require_matching_command_and_layout(self):
        names = [upgrade.MIDDLE + str(i) for i in range(1, 8)]
        owners = {n: mock.Mock() for n in names}
        for net in owners.values():
            net.ParameterLength.return_value = 1
        with (
                mock.patch.object(upgrade.bm, "layout", return_value=()),
                mock.patch.object(upgrade.bm, "command_refs", return_value=b"cmd") as commands,
                mock.patch.object(upgrade.bm, "tensor_layout", return_value=[]),
        ):
            self.assertEqual(upgrade.stage_aliases(owners, names[0]), names)
            self.assertEqual(upgrade.stage_aliases(owners, upgrade.TAIL), [upgrade.TAIL])
            commands.side_effect = lambda net: b"other" if net is owners[names[-1]] else b"cmd"
            with self.assertRaisesRegex(ValueError, "layout"):
                upgrade.stage_aliases(owners, names[0])

    def test_header_and_optional_transition_table(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            embed = root / "embed_bf16.bin"
            with embed.open("wb") as f:
                f.write(struct.pack("<4s6I", b"EMBF", 1, 248320, 2048, 0, 4096, 64))
                f.truncate(64 + 248320 * 2048 * 2)
            ple = root / "ple_w4.bin"
            header = bytearray(256)
            struct.pack_into("<4s7I", header, 0, b"4ELP", 1, 248044, 248320, 16, 128, 66, 256)
            struct.pack_into("<16I", header, 56, *([1] * 16))
            struct.pack_into("<17Q", header, 120, *range(17))
            ple.write_bytes(header + bytes(16 * 66))
            self.assertEqual(upgrade.external_files(root), [embed, ple])
            trans = root / "ple_trans_v1.bin"
            trans.write_bytes(
                struct.pack("<4s5I3Q", b"PLTR", 1, 2, 1, 4, 1, 64, 72, 96).ljust(96, b"\0"))
            self.assertEqual(upgrade.external_files(root), [embed, ple, trans])
            trans.write_bytes(trans.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "transition"):
                upgrade.external_files(root)
            struct.pack_into("<Q", header, 120 + 8, 2)
            ple.write_bytes(header + bytes(16 * 66))
            with self.assertRaisesRegex(ValueError, "offset"):
                upgrade.external_files(root)

    def test_refuse_unrelated_input_or_in_place_publication(self):
        for filename in ("../x.bmodel", "/x.bmodel", "", None):
            with self.assertRaisesRegex(ValueError, "filename"):
                upgrade._check_base({"model": filename}, {})
        with self.assertRaisesRegex(ValueError, "shift_stage"):
            upgrade._check_base(
                {
                    "model": "a.bmodel",
                    "network_count": 169,
                    "capacity": 131072,
                    "shift_stage": 1
                }, {})
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            with self.assertRaises(FileExistsError):
                upgrade.upgrade(base, base, base, base)
            with self.assertRaisesRegex(ValueError, "outside"):
                upgrade.upgrade(base, base, base / "out", base / "scratch")
            self.assertEqual(list(base.iterdir()), [])

    def test_exclude_nonstatic_stages_and_duplicate_networks(self):
        net = mock.Mock()
        net.Name.return_value = b"qwen4_vision_merger"
        net.AddrMode.return_value = 2
        net.ParameterLength.return_value = 1
        stage = net.Parameter.return_value
        stage.CoreNum.return_value = 1
        stage.IsDynamic.return_value = stage.CpuMemSize.return_value = 0
        stage.SubNetLength.return_value = 1
        stage.SubNet.return_value.IsDynamic.return_value = 0
        with mock.patch.object(upgrade.bm, "read_header", return_value=(0, 0, [net])) as header:
            self.assertEqual(upgrade.inventory(None), {"qwen4_vision_merger": net})
            for field in (stage.IsDynamic, stage.CpuMemSize, stage.SubNet.return_value.IsDynamic):
                field.return_value = 1
                with self.assertRaisesRegex(ValueError, "Nonstatic"):
                    upgrade.inventory(None)
                field.return_value = 0
            stage.CoreNum.return_value = 4
            self.assertEqual(upgrade.inventory(None), {"qwen4_vision_merger": net})
            stage.CoreNum.return_value = 2
            with self.assertRaisesRegex(ValueError, "vision"):
                upgrade.inventory(None)
            header.return_value = (0, 0, [net, net])
            with self.assertRaisesRegex(ValueError, "Duplicate network"):
                upgrade.inventory(None)

    def test_gdn_fixed_chunk_and_both_bf16_results(self):
        text = upgrade.gdn_mlir(2048)
        for shape in ("6x1x64x64", "1x32x128x128", "1x2048x32x128"):
            self.assertIn(f"tensor<{shape}xbf16>", text)
        for unsupported in (0, 128, 4096):
            with self.assertRaises(ValueError):
                upgrade.gdn_mlir(unsupported)

    def test_reject_incompatible_transform_instead_of_guessing(self):
        with self.assertRaises(ValueError):
            upgrade.join_query("unknown ABI", 2048)
        with self.assertRaises(ValueError):
            upgrade.join_window("", 512, upgrade.TAIL)
        with self.assertRaises(ValueError):
            upgrade._window_name(upgrade.HEAD)
        with self.assertRaises(ValueError):
            upgrade.dense_projections("unmatched", 2048, "pre")
        self.assertEqual(upgrade.dense_projections("unchanged", 64, "mid"), "unchanged")

    def test_paired_attention_keeps_masks_and_indices_independent(self):
        for groups in (2048, 4096, 8192, 16384, 32768):
            text = upgrade.pair_window_mlir("qwen4_pair_qsa_fa", groups)
            self.assertEqual(text.count('name = "q4_gather"'), 2)
            for i in range(2):
                self.assertIn(f"%k{i}, %v{i}, %idx{i}, %none", text)
                self.assertIn(f"%q{i}, %kv{i}#0, %kv{i}#1, %mask{i}", text)
        with self.assertRaises(ValueError):
            upgrade.pair_window_mlir("bad", 513)

    def test_paired_scratch_checks_extent_overlap_and_lane_order(self):
        base, size = 2 << 40, 2304 * 1024
        text = f"module.neuron_addr = {base} module.neuron_size = {size * 4}"
        kv = [f"tensor<1x2304x2x256xbf16, {base + i * size} : i64>" for i in range(4)]
        calls = [", ".join(kv[:2]), ", ".join(kv[2:]), ", ".join(kv)]
        upgrade._check_pair_storage(text, calls)
        with self.assertRaises(ValueError):
            upgrade._check_pair_storage(text.replace(str(4 * size), str(4 * size - 1)), calls)
        with self.assertRaises(ValueError):
            upgrade._check_pair_storage(text, [calls[0], calls[1], calls[1] + ", " + calls[0]])
        with self.assertRaises(ValueError):
            upgrade._check_pair_storage(text, [line.replace(kv[3], kv[0]) for line in calls])
        with self.assertRaises(ValueError):
            upgrade._check_pair_storage(
                text,
                [line.replace(str(base + 2 * size), str(base + 2 * size - 64)) for line in calls])

    def test_per_layer_expert_order_cannot_change_inside_one_bank(self):
        first, second = mock.Mock(), mock.Mock()
        key = next(iter(upgrade.u.ROUTED))
        ordered = [(key, 0, 8), (key, 8, 8)]
        with (
                mock.patch.object(upgrade.bm, "layout", side_effect=[ordered, ordered[::-1]]),
                mock.patch.object(upgrade.bm, "coefficient_key", return_value="same-bank"),
        ):
            with self.assertRaisesRegex(ValueError, "Expert order"):
                upgrade._check_owner(first, second)

    def test_reject_incomplete_command_payload(self):
        net = mock.Mock()
        net.Name.return_value = b"net"
        net.ParameterLength.return_value = 1
        stage = net.Parameter.return_value
        stage.CoreNum.return_value = 1
        subnet = stage.SubNet.return_value
        subnet.CoreCommandsLength.return_value = 1
        core = subnet.CoreCommands.return_value
        core.GdmaTiuCommandsLength.return_value = 1
        cmd = core.GdmaTiuCommands.return_value
        for blob in (cmd.BinaryBdc.return_value, cmd.BinaryGdma.return_value):
            blob.Start.return_value = 0
            blob.Size.return_value = 8
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / "tiny.bmodel"
            model.write_bytes(bytes(72))
            with mock.patch.object(upgrade.u.q, "_cb_header", return_value=(0, b"", [net])):
                actual = upgrade.command_hashes(model, {"net"})
                self.assertEqual(set(actual), {"net/0"})
                with self.assertRaisesRegex(ValueError, "Missing inherited"):
                    upgrade.command_hashes(model, {"net", "extra"})
                cmd.BinaryGdma.return_value.Start.return_value = 1
                with self.assertRaisesRegex(ValueError, "Out of bounds"):
                    upgrade.command_hashes(model, {"net"})

    def test_profile_requires_work_on_all_cores(self):
        with self.assertRaisesRegex(ValueError, "profiles"):
            upgrade.audit_profiles({})
        core = {"total": 8, "end": 7, "bdc": 5, "gdma": 2}
        upgrade.audit_profiles({"test": [core] * 4})
        for cores in ([core] * 3, [core] * 3 + [dict(core, bdc=0, gdma=1)]):
            with self.assertRaisesRegex(ValueError, "test"):
                upgrade.audit_profiles({"test": cores})


if __name__ == "__main__":
    unittest.main()
