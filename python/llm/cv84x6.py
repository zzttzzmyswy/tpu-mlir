"""Shared compilation contract for CV84X6 static volumes.

The number of *logical* cores is a property of an entire volume. Physical
affinity is chosen by the application at load time. A scoped value lets a
model reuse other families' graph builders without mutating process state.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache
from pathlib import Path

CORE_COUNTS = (1, 2, 4)
_count = ContextVar("cv84x6_num_core", default=4)


@cache
def _deploy_chips(executable):
    """The installed CLI and the imported Python sources may be different builds."""
    help_text = subprocess.check_output([executable, "--help"], text=True)
    match = re.search(r"--chip\s+\{([^}]+)\}", help_text)
    return {s.strip() for s in match.group(1).split(",")} if match else set()


def resolve_chip(chip: str = "cv84x6") -> str:
    """Use the spelling accepted by model_deploy (bm1684x2 on 1.30.2)."""
    name = (chip or "cv84x6").strip().lower()
    if name not in ("cv84x6", "bm1684x2", "cv84x2"):
        return name
    tool = shutil.which("model_deploy.py")
    # MLIR-only export is also useful on hosts without model_deploy.
    choices = _deploy_chips(tool) if tool else set()
    if "cv84x6" in choices and ("bm1684x2" not in choices or name == "cv84x6"):
        return "cv84x6"
    return "bm1684x2"


def check_count(value: int) -> int:
    if type(value) is not int or value not in CORE_COUNTS:
        raise ValueError(f"Expected num_core in {CORE_COUNTS}, got {value!r}")
    return value


def converter_cores(args) -> int:
    """llm_convert leaves the core count unspecified until model dispatch."""
    count = getattr(args, "num_core", None)
    return check_count(4 if count is None else count)


def num_core() -> int:
    return _count.get()


@contextmanager
def target(count: int):
    token = _count.set(check_count(count))
    try:
        yield
    finally:
        _count.reset(token)


def multicore_attr() -> str:
    """The lowering pass omits the multicore flag on scalar execution."""
    return "multicore = true, " if num_core() > 1 else ""


def add_core_argument(parser):
    parser.add_argument("--num_core", type=int, choices=CORE_COUNTS, default=4,
                        help="Logical TPU cores per graph (default: 4)")


def _init_worker(count):
    _count.set(count)


def workers(max_workers, *, processes=False, **options):
    """Propagate the target to threads and to both fork and spawn workers."""
    pool = ProcessPoolExecutor if processes else ThreadPoolExecutor
    return pool(max_workers, initializer=_init_worker, initargs=(num_core(),), **options)


def check_base(manifest):
    count = check_count(manifest.get("num_core", 4))
    if count != num_core():
        raise ValueError(f"Base uses {count} cores, requested {num_core()}. "
                         "Rebuild the base with the same --num_core before upgrading.")
    name = manifest.get("model")
    if (not isinstance(name, str) or not name.endswith(".bmodel") or Path(name).name != name
            or "\\" in name or "\0" in name):
        raise ValueError("Expected a BModel filename in the volume")


@dataclass(frozen=True)
class HeadLayout:
    """Output order: BF16 slabs in vocabulary order, FP32 maxima, i32 indices."""
    vocab: int
    shards: int

    def __post_init__(self):
        if self.vocab <= 0 or self.vocab % check_count(self.shards):
            raise ValueError(f"Cannot split {self.vocab} tokens into {self.shards} equal slabs")

    @property
    def columns(self):
        return self.vocab // self.shards

    def output_types(self, batch):
        """BModel dtype codes for BF16 slabs, F32 scores and I32 indices."""
        return list(zip([8] * self.shards + [0, 6], self.shapes(batch)))

    def shapes(self, batch):
        return [[batch, self.columns]] * self.shards + [[batch, self.shards]] * 2


def command_groups(stage):
    """FlatBuffers stores a 1-core command stream on SubNet itself."""
    sub = stage.SubNet(0)
    count = sub.CoreCommandsLength()
    if not count and stage.CoreNum() == 1:
        return [[sub.CmdGroup(i) for i in range(sub.CmdGroupLength())]]
    if count != stage.CoreNum():
        raise ValueError(f"Expected {stage.CoreNum()} command streams, got {count}")
    result = []
    for i in range(count):
        core = sub.CoreCommands(i)
        result.append([core.GdmaTiuCommands(j) for j in range(core.GdmaTiuCommandsLength())])
    return result


def emit_candidates(m, top, loc, string_attr, layout: HeadLayout, batch, logits):
    """Export ordered logits and a local first-index ArgMax per vocab shard."""
    if len(logits) != layout.shards:
        raise ValueError("Inconsistent LM projection count")
    T, ip = m.get_tensor_type, m.insert_point
    shape = [batch, 1, layout.columns]
    slabs = [top.ReshapeOp(T(shape), o, shape=shape, loc=loc(f"lm_r{i}"), ip=ip).output
             for i, o in enumerate(logits)]
    # A one-input Concat trips the 1.30.2 backend's concat simplifier.
    cat = slabs[0] if layout.shards == 1 else top.ConcatOp(
        T([batch, layout.shards, layout.columns]), slabs, axis=1, loc=loc("lm_cat"), ip=ip,
    ).output
    am = top.ArgOp(
        T([batch, layout.shards]), T([batch, layout.shards]), cat, axis=2, keepdims=False,
        mode=string_attr.get("ArgMax"), select_last_index=False, loc=loc("lm_am"), ip=ip,
    )
    m.create_return_op(logits + [am.values, am.indices])


def copy_config(ckpt: Path, out_dir: Path, files, *, preserve_metadata=False) -> Path:
    """Package the family's declared, available tokenizer and processor assets."""
    dest = Path(out_dir) / "config"
    dest.mkdir(parents=True, exist_ok=True)
    copy = shutil.copy2 if preserve_metadata else shutil.copyfile
    for name in files:
        src = Path(ckpt) / name
        if src.is_file():
            copy(src, dest / name)
    return dest


def write_aux_manifest(model: Path, *, additional=(), count=None):
    """Uniform core metadata for standalone ASR, embedding and OCR exports."""
    import json
    data = {"model": model.name, "num_core": check_count(num_core() if count is None else count)}
    if additional:
        data["parts"] = [p.name for p in additional]
    path = model.with_name("model-manifest.json")
    path.write_text(json.dumps(data, indent=2) + "\n")


def verify_core_counts(info, *, legacy_vision=False):
    """Fail closed on stale parts from a different --num_core compilation."""
    networks = re.split(r"^net \d+: ", info, flags=re.MULTILINE)[1:]
    if not networks:
        raise ValueError("No BModel networks to check")
    for block in networks:
        name = block.splitlines()[0]
        counts = {int(c) for c in re.findall(r"^stage \d+, core num: (\d+)", block, re.MULTILINE)}
        if legacy_vision and name.startswith("[qwen4_vision_") and counts == {1}:
            continue
        if counts != {num_core()}:
            raise ValueError(f"{name} uses {sorted(counts)} cores, expected {num_core()}. "
                             "Use a fresh output directory for each target.")
