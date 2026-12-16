"""Static BModel inspection, coefficient ownership and sparse graph assembly.

All header edits operate on private copies. A detached graph can only be
combined with a checked owner. Do not load detached graphs on a device.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

if __package__:
    from . import cv84x6 as cv
else:
    import cv84x6 as cv


def read_header(path):
    from debugger import bmodel_fbs as fb
    with path.open("rb") as f:
        header = bytearray(f.read(64))
        magic, size, length, binary = struct.unpack_from("<IIIQ", header)
        if (magic, size) != (0xff55aaee, 64) or size + length + binary != path.stat().st_size:
            raise ValueError(f"Invalid BModel: {path}")
        data = bytearray(f.read(length))
    root = fb.Model.GetRootAsModel(data, 0)
    return header, data, [root.Net(i) for i in range(root.NetLength())]


def bind_references(path, *, restore, reader=read_header):
    """Let model_tool copy each shift stage's payload once.

    Some model_tool versions re-read the entire 1.7 GB block for every
    parameter alias (~1.3 TB per model). In temporary stage copies only,
    leave the first reference intact and omit the repeated Binary structs.
    Restore their relocated offsets from the combined file by CheckCode.
    """
    _, data, nets = reader(path)
    blocks = {}
    for net in nets:
        for j in range(net.ParameterLength()):
            coeff = net.Parameter(j).CoeffMem()
            if not coeff:
                continue
            key = coeff.CheckCodeAsNumpy().tobytes()
            block = coeff.BinaryCoeff()
            pos = block.Start(), block.Size()
            if not key:
                raise ValueError(f"No coefficient check code in {path}")
            if key not in blocks:
                if not pos[1]:
                    raise ValueError(f"No owner before alias in {path}")
                blocks[key] = pos
            elif restore and not pos[1]:
                # model_tool relocates the start of empty entries as well.
                struct.pack_into("<QQ", data, block._tab.Pos, *blocks[key])
            elif pos != blocks[key]:
                raise ValueError(f"Coefficient reference mismatch in {path}")
            elif not restore:
                struct.pack_into("<QQ", data, block._tab.Pos, 0, 0)
    with path.open("r+b") as f:
        f.seek(64)
        f.write(data)


def locations(coeff):
    return [(coeff.Location(i).Name(), coeff.Location(i).Offset(), coeff.Location(i).Size())
            for i in range(coeff.LocationLength())]


def layout(net):
    return locations(net.Parameter(0).CoeffMem())


def coefficient_key(stage):
    coeff = stage.CoeffMem()
    if not coeff:
        return None
    key = coeff.CheckCodeAsNumpy().tobytes()
    if not key:
        raise ValueError("Empty coefficient identifier")
    return key.hex()


def tensor_layout(stage):
    inputs = [stage.InputTensor(i) for i in range(stage.InputTensorLength())]
    outputs = [stage.OutputTensor(i) for i in range(stage.OutputTensorLength())]
    return [(t.DataType(), t.Shape(0).DimAsNumpy().tolist()) for t in inputs + outputs]


def check_static(net, *, allow_tag2_legacy=False):
    name = net.Name().decode()
    if net.AddrMode() != 2 or not net.ParameterLength():
        raise ValueError(f"Expected IO_TAG: {name}")
    for i in range(net.ParameterLength()):
        p = net.Parameter(i)
        if p.CpuMemSize() or p.IsDynamic() or p.CoreNum() != cv.num_core() or p.SubNetLength() != 1:
            raise ValueError(f"Expected a static {cv.num_core()}-core stage: {name}[{i}]")
        if p.SubNet(0).IsDynamic():
            raise ValueError(f"Dynamic subnet: {name}[{i}]")
        groups = list(map(len, cv.command_groups(p)))
        if not min(groups) or len(set(groups)) != 1:
            raise ValueError(f"Asymmetric command groups: {name}[{i}] {groups}")
        io = [p.InputTensor(j) for j in range(p.InputTensorLength())]
        io += [p.OutputTensor(j) for j in range(p.OutputTensorLength())]
        tags = [(t.DeviceAddr() >> 40) & 31 for t in io]
        if allow_tag2_legacy:
            continue
        if len(set(tags)) != len(tags) or not all(4 <= v <= 29 for v in tags):
            raise ValueError(f"Bad IO tags: {name}[{i}] {tags}")


def command_refs(net):
    """Locations in one merged BModel. Matching references prove byte identity."""
    p = net.Parameter(0)
    result = []
    for i, groups in enumerate(cv.command_groups(p)):
        for j, cmd in enumerate(groups):
            for blob in (cmd.BinaryBdc(), cmd.BinaryGdma()):
                result.append((i, j, blob.Start(), blob.Size()))
    return result


def rename(data, net, name):
    original, encoded = net.Name(), name.encode()
    if len(original) < len(encoded) or not encoded:
        raise ValueError(f"Graph name does not fit: {name}")
    off = net._tab.Pos + net._tab.Offset(4)
    off += struct.unpack_from("<I", data, off)[0] + 4
    if data[off:off+len(original)] != original:
        raise ValueError("Malformed graph name")
    # PF layer numbers are unpadded (L9, L10). Keep the table offsets fixed.
    struct.pack_into("<I", data, off-4, len(encoded))
    data[off:off+len(original)] = encoded.ljust(len(original), b"\0")


def combine(paths, output):
    if output.exists():
        raise FileExistsError(output)
    subprocess.run(["model_tool", "--combine", *paths, "-o", output], check=True)
    return output


def combine_extension(base, graphs, output):
    """Add private CB graphs to a full volume without rewriting the source.

    model_tool opens all inputs read/write. Use one disposable copy of the
    base even if it is writable, and restore coefficient references before
    publishing the extended file. The model can be tens of GiB.
    """
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        source = Path(directory) / "base.bmodel"
        private_copy(base, source)
        bind_references(source, restore=False)
        result = combine([source, *graphs], Path(directory) / "extended.bmodel")
        bind_references(result, restore=True)
        result.replace(output)
    return output


def publish_extension(source, dest, manifest):
    """Copy the full B=1 runtime assets before advertising the extended volume."""
    cv.check_base(manifest)
    if not (dest / manifest["model"]).is_file():
        raise FileNotFoundError(dest / manifest["model"])
    assets = [manifest["embed_file"]]
    if "mtp_seed_norm" in manifest:
        assets.append(manifest["mtp_seed_norm"])
    for name in assets:
        if (not isinstance(name, str) or Path(name).name != name or
                not name.endswith(".bin") or "\\" in name or "\0" in name):
            raise ValueError(f"Invalid external weight file: {name!r}")
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)
    for name in ["config", "model-manifest.json", *assets]:
        if (dest / name).exists() or (dest / name).is_symlink():
            raise FileExistsError(dest / name)
    shutil.copytree(source / "config", dest / "config")
    for name in assets:
        shutil.copyfile(source / name, dest / name)
    write_json(dest / "model-manifest.json", manifest)


def _fold_parts(parts, acc, work_dir):
    """Consume private stage files. The first part may be our previous fold.

    Remapped windows share a coefficient block (up to 1.7 GiB). Reading it
    once per alias on every fold makes a long profile quadratic in weight
    traffic. Only collapse aliases in our own accumulator, keep new inputs
    intact and restore the previous fold even if model_tool fails.
    """
    with tempfile.TemporaryDirectory(dir=work_dir) as tmp:
        output = Path(tmp) / "combined.bmodel"
        previous = parts[0] == acc
        if previous:
            bind_references(acc, restore=False)
        try:
            combine(parts, output)
            if previous:
                bind_references(output, restore=True)
        finally:
            if previous:
                bind_references(acc, restore=True)
        output.replace(acc)
    for path in parts:
        if path != acc:
            path.unlink()


def fold_bmodel(acc, graph, work_dir):
    """Append a private graph to one stage and promptly release its weights."""
    if acc.exists():
        _fold_parts([acc, graph], acc, work_dir)
    else:
        graph.replace(acc)


class StageAccumulator:
    """Fold in small batches when the scratch budget allows extra parts."""

    def __init__(self, work_dir, batch=3):
        self.work_dir = Path(work_dir)
        self.acc = self.work_dir / "_acc.bmodel"
        self.batch = max(2, int(batch))
        self.pending = []

    def add(self, graph):
        self.pending.append(Path(graph))
        if len(self.pending) >= self.batch:
            self._fold()

    def _fold(self):
        if len(self.pending) > 1:
            _fold_parts(self.pending, self.acc, self.work_dir)
            self.pending = [self.acc]

    def finish(self, output):
        if not self.pending:
            raise ValueError("No bmodels accumulated for stage")
        self._fold()
        # The finished model and per-worker scratch can be on different filesystems.
        shutil.move(str(self.pending[0]), str(output))
        self.pending.clear()
        return Path(output)


def detach(path, dest, owner, name, *, expert_keys=()):
    """Write a sparse copy of a checked single-stage graph for model_tool.

    The command stream uses the same offsets within each owner's block.
    Only remove the redundant payload. Keep the original file positions
    of command, profile and kernel sections until model_tool repacks them.
    """
    header, data, (net,) = read_header(path)
    check_static(net)
    if net.ParameterLength() != 1:
        raise ValueError("Expected one compiled stage")
    coeff = net.Parameter(0).CoeffMem()
    origin = owner.Parameter(0).CoeffMem()
    block = coeff.BinaryCoeff()
    if block.Size() != origin.BinaryCoeff().Size() or coeff.Address() != origin.Address():
        raise ValueError(f"Incompatible coefficient region: {name}")
    if expert_keys:
        # The engine looks up these arrays in order for zero-copy prefill.
        for key in expert_keys:
            if ([a for a in locations(coeff) if a[0] == key] !=
                    [a for a in locations(origin) if a[0] == key]):
                raise ValueError(f"Expert order changed: {name} {key}")
    first = 64 + len(data)
    start, size = first + block.Start(), block.Size()
    if not size or start + size > path.stat().st_size:
        raise ValueError(f"Out-of-bounds coefficient block: {path}")
    rename(data, net, name)
    coeff.CheckCodeAsNumpy()[:] = origin.CheckCodeAsNumpy()
    struct.pack_into("<QQ", data, block._tab.Pos, 0, 0)
    with path.open("rb") as src, dest.open("xb") as dst:
        dst.write(header)
        dst.write(data)
        src.seek(first)
        dst.write(src.read(start - first))
        src.seek(start + size)
        dst.seek(src.tell())
        shutil.copyfileobj(src, dst, 8 << 20)
        dst.truncate(src.tell())
    return dest


def inventory(path):
    _, _, nets = read_header(path)
    by_name = {net.Name().decode(): net for net in nets}
    if len(by_name) != len(nets):
        raise ValueError(f"Duplicate network in {path}")
    return by_name


def _write_nets(path, data, nets, kept):
    """Rewrite a Net vector on a private copy. Offsets are relative to each slot."""
    from debugger import bmodel_fbs as fb
    root = fb.Model.GetRootAsModel(data, 0)
    field = root._tab.Offset(12)
    if not field or len(kept) > len(nets):
        raise ValueError("Invalid Net vector")
    vector = root._tab.Vector(field)
    if struct.unpack_from("<I", data, vector-4)[0] != len(nets):
        raise ValueError("Invalid Net vector length")
    struct.pack_into("<I", data, vector-4, len(kept))
    for i, net in enumerate(kept):
        slot = vector + 4*i
        struct.pack_into("<I", data, slot, net._tab.Pos - slot)
    data[vector+len(kept)*4:vector+len(nets)*4] = bytes(4*(len(nets)-len(kept)))
    with path.open("r+b") as f:
        f.seek(64)
        f.write(data)


def drop_nets(path, names):
    """Remove exactly one occurrence of each requested Net from a private file."""
    _, data, nets = read_header(path)
    names = set(names)
    missing = names.copy()
    kept = []
    for net in nets:
        name = net.Name().decode()
        if name in names:
            if name not in missing:
                raise ValueError(f"Duplicate network {name} in {path}")
            missing.remove(name)
        else:
            kept.append(net)
    if missing:
        raise ValueError(f"Missing networks in {path}: {sorted(missing)}")
    _write_nets(path, data, nets, kept)
    return len(kept)


def _first_payloads(additions):
    """A zero-size first reader needs an owner before it, even if a later part is full."""
    sizes = {}
    for net in additions.values():
        for i in range(net.ParameterLength()):
            p = net.Parameter(i)
            key = coefficient_key(p)
            if key:
                sizes.setdefault(key, p.CoeffMem().BinaryCoeff().Size())
    return sizes


def prepare_base(path, additions, *, drop=()):
    """Keep the minimum set of coefficient owners before model_tool repacks the base.

    Detached shift graphs rely on the old bank, even when all old consumers
    are being replaced. A self-contained replacement (e.g. causal attention)
    already carries its bank. Keeping the obsolete graph in this case would
    leave hundreds of MB of unreferenced commands after dropping its Net.
    """
    _, data, nets = read_header(path)
    banks, kept = {}, []
    for net in nets:
        key = coefficient_key(net.Parameter(0))
        if key:
            banks.setdefault(key, []).append(net)
        name = net.Name().decode()
        if name not in additions and name not in drop:
            kept.append(net)
    temporary = []
    payloads = _first_payloads(additions)
    for key, bank in banks.items():
        if any(n in kept for n in bank):
            continue
        net = min(bank, key=lambda n: n.ParameterLength())
        if payloads.get(key) == net.Parameter(0).CoeffMem().BinaryCoeff().Size():
            continue
        name = f"temp_{len(temporary)}"
        if name in additions or any(n.Name().decode() == name for n in kept):
            raise ValueError(f"Reserved temporary network name: {name}")
        rename(data, net, name)
        temporary.append(name)
        kept.append(net)
    # Keep coefficient order stable even if the first user of a shared bank changed.
    order = {key: i for i, key in enumerate(banks)}
    kept.sort(key=lambda n: order.get(coefficient_key(n.Parameter(0)), len(order)))
    _write_nets(path, data, nets, kept)
    bind_references(path, restore=False)
    return temporary


def coefficient_hashes(path):
    """Read every original bank once. Check every physical alias and its bounds."""
    _, buf, nets = read_header(path)
    blocks = {}
    for net in nets:
        for i in range(net.ParameterLength()):
            stage = net.Parameter(i)
            key = coefficient_key(stage)
            if key is None:
                continue
            block = stage.CoeffMem().BinaryCoeff()
            start, size = block.Start()+64+len(buf), block.Size()
            if (not size or start+size > path.stat().st_size or
                    blocks.setdefault(key, (start, size)) != (start, size)):
                raise ValueError(f"Invalid coefficient reference in {net.Name()}[{i}]")
    result = {}
    with path.open("rb") as f:
        for key, (offset, size) in sorted(blocks.items(), key=lambda item: item[1]):
            f.seek(offset)
            h = hashlib.sha256()
            remaining = size
            while remaining:
                chunk = f.read(min(8 << 20, remaining))
                if not chunk:
                    raise EOFError(f"Truncated coefficient bank in {path}")
                h.update(chunk)
                remaining -= len(chunk)
            result[key] = {"bytes": size, "sha256": h.hexdigest()}
    return result


def private_copy(model, dest):
    """model_tool needs a writable copy even for a read-only source volume."""
    subprocess.run(["cp", "--reflink=auto", "--", model, dest], check=True)
    dest.chmod(0o600)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(8 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def matching_stages(owners, first: str, count: int):
    """Verify all offsets and command references before cloning a layer segment."""
    reference = owners[first]
    layout0, commands0 = layout(reference), command_refs(reference)
    for i in range(count):
        name = first.removesuffix("0") + str(i)
        net = owners[name]
        if layout(net) != layout0 or command_refs(net) != commands0:
            raise ValueError(f"Unexpected layout or commands in {name}")
        yield net
