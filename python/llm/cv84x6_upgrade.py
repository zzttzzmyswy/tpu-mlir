"""Lossless upgrade scaffolding, independent of a model's graph inventory.

A family supplies a base validator, an ordered set of graph builders and
its own final inventory checks. Parts only become visible after the external
banks, profiles and audit data have been written and verified.
"""
from __future__ import annotations

import json
import shutil
import struct
import subprocess
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from llm import cv84x6 as cv
from llm import cv84x6_bmodel as bm


def embedding(path, vocab, width):
    with path.open("rb") as f:
        header = f.read(64)
    stride = width * 2
    if (len(header) != 64 or path.stat().st_size != 64 + vocab * stride or
            struct.unpack_from("<4s6I", header) != (b"EMBF", 1, vocab, width, 0, stride, 64)):
        raise ValueError("Invalid external BF16 embedding")
    return path


class GraphPlan:
    """Collect parts in declaration order even when compilation is parallel."""

    def __init__(self):
        self.parts = []
        self.profiles = {}

    def extend(self, label, graphs, timings):
        overlap = self.profiles.keys() & timings.keys()
        if overlap:
            raise ValueError(f"Duplicate compiler profile in {label}: {sorted(overlap)}")
        self.parts.extend(graphs)
        self.profiles.update(timings)

    def build(self, builder, *args, **kwargs):
        label = builder.__name__
        print(f"Building {label}", flush=True)
        self.extend(label, *builder(*args, **kwargs))

    def parallel(self, builders, work, manifest, jobs):
        """Each builder owns a directory and returns only its manifest updates."""
        def run(item):
            label, builder = item
            print(f"Building {label}", flush=True)
            src, dest = work / f"b_{label}", work / f"o_{label}"
            src.mkdir()
            dest.mkdir()
            updates = {}
            graphs, timings = builder(src, dest, updates)
            return label, graphs, timings, updates

        with cv.workers(jobs) as pool:
            for label, graphs, timings, updates in pool.map(run, builders):
                self.extend(label, graphs, timings)
                manifest.update(updates)


def replacements(parts, inventory):
    """One graph per name, ordered exactly as the files will reach model_tool."""
    additions = {}
    for path in parts:
        for name, net in inventory(path).items():
            if name in additions:
                raise ValueError(f"Repeated replacement for {name}")
            additions[name] = net
    if not additions:
        raise ValueError("No replacement networks")
    return additions


def check_mapping(old, additions, merged, *, drop=(), owners=None):
    """Check every stage after relocation, including graph renames and retired aliases."""
    expected = (old.keys() - set(drop)) | additions.keys()
    if merged.keys() != expected:
        raise ValueError(f"Merged network inventory mismatch: extra={merged.keys() - expected}, "
                         f"missing={expected - merged.keys()}")
    owners = owners or {}
    for name, net in merged.items():
        source = additions.get(name, old.get(name))
        if net.ParameterLength() != source.ParameterLength():
            raise ValueError(f"Stage count changed in {name}")
        owner = old.get(owners.get(name, name))
        for i in range(net.ParameterLength()):
            after, before = net.Parameter(i), source.Parameter(i)
            key = bm.coefficient_key(after)
            if key != bm.coefficient_key(before) or bm.tensor_layout(after) != bm.tensor_layout(before):
                raise ValueError(f"Bad stage mapping for {name}[{i}]")
            if owner is not None and key != bm.coefficient_key(owner.Parameter(0)):
                raise ValueError(f"Changed coefficient bank for {name}")


def rebuild(model, parts, out, old, additions, inventory, *, drop=(), owners=None):
    """Combine on a private copy, bind sparse banks and audit the final inventory."""
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        base = Path(temp) / "base.bmodel"
        bm.private_copy(model, base)
        temporary = bm.prepare_base(base, additions, drop=drop)
        bm.combine([base, *parts], out)
        bm.bind_references(out, restore=True)
        if temporary:
            bm.drop_nets(out, temporary)
    merged = inventory(out)
    check_mapping(old, additions, merged, drop=drop, owners=owners)
    return merged


def audit(model, out):
    hashes = bm.coefficient_hashes(out)
    if hashes != bm.coefficient_hashes(model):
        raise ValueError("Original coefficient bytes were not preserved")
    return hashes, subprocess.check_output(["model_tool", "--info", out], text=True)


@dataclass
class Upgrade:
    checkpoint: Path
    base: Path
    output: Path
    work: Path
    dest: Path
    config: dict
    manifest: dict

    @property
    def model(self):
        return self.base / self.manifest["model"]

    def publish(self, external, profiles, hashes, info, *, extra_audit=None,
                full_checksums=False, seal=None):
        """Hash each payload before publication. Keep per-family audit formats."""
        out = self.dest / self.model.name
        if out.is_symlink() or not out.is_file() or not out.stat().st_size:
            raise ValueError(f"Missing or invalid output model: {out.name}")
        shutil.copytree(self.base / "config", self.dest / "config")
        payload = {}
        for source in external:
            target = self.dest / source.name
            if target.exists():
                raise ValueError(f"Duplicate volume member: {source.name}")
            shutil.copyfile(source, target)
            digest = bm.sha256(source)
            if bm.sha256(target) != digest:
                raise ValueError(f"External file copy mismatch: {source.name}")
            payload[source.name] = digest
        bm.write_json(self.dest / "model-manifest.json", self.manifest)
        audit = self.dest / "audit"
        audit.mkdir()
        bm.write_json(audit / "compiler_profile.json", profiles)
        bm.write_json(audit / "coefficient_sha256.json", hashes)
        (audit / "model_info.txt").write_text(info)
        for key, data in (extra_audit or {}).items():
            bm.write_json(audit / f"{key}.json", data)
        if full_checksums:
            checksums = {str(p.relative_to(self.dest)): bm.sha256(p)
                         for p in sorted(self.dest.rglob("*")) if p.is_file()}
        else:
            checksums = {out.name: bm.sha256(out), **payload}
        bm.write_json(audit / "sha256.json", checksums)
        if seal:
            seal(self.dest)
        if self.output.exists():
            raise FileExistsError(self.output)
        self.dest.rename(self.output)
        return self.output / out.name


@contextmanager
def workspace(checkpoint, base, output, scratch, validate, *, jobs=1):
    """Open immutable inputs and a private same-filesystem staging directory."""
    checkpoint, base, output, scratch = (p.resolve() for p in (checkpoint, base, output, scratch))
    if output.exists():
        raise FileExistsError(output)
    if jobs < 1:
        raise ValueError("Use at least one job")
    if any(dst.is_relative_to(src) for src in (base, checkpoint) for dst in (output, scratch)):
        raise ValueError("Keep build directories outside both inputs")
    if scratch.is_relative_to(output):
        raise ValueError("Scratch must be outside the new volume")
    manifest = json.loads((base / "model-manifest.json").read_text())
    cv.check_base(manifest)
    manifest["num_core"] = cv.num_core()
    cfg = json.loads((checkpoint / "config.json").read_text())
    validate(manifest, cfg)
    if cfg != json.loads((base / "config/config.json").read_text()):
        raise ValueError("Base and checkpoint configurations differ")
    output.parent.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    with (tempfile.TemporaryDirectory(dir=scratch) as temp,
          tempfile.TemporaryDirectory(dir=output.parent) as staging):
        dest = Path(staging) / "volume"
        dest.mkdir()
        yield Upgrade(checkpoint, base, output, Path(temp), dest, cfg, manifest)
