"""Declarations for static CV84X6 operators shared by the model exporters.

A declaration names graph IO, a private backend ABI and tile geometry. It
doesn't select a layer schedule, attention semantics or checkpoint format.
"""
from __future__ import annotations

from dataclasses import dataclass

from llm import cv84x6 as cv
from llm import cv84x6_bmodel as bm
from llm import cv84x6_kernels as kernels
from llm.cv84x6_gdn import GDN32, GDN64

EXPERT_WIDTHS = (1, 2, 4, 8, 12)
GDN_LENGTHS = (64, 256, 512, 1024, 2048)


@dataclass(frozen=True)
class ChunkGdn:
    """On-chip BF16 recurrence. Short C=32 stages keep their generic solver."""

    network: str
    kernel: str
    value_heads: int = 32
    chunk: int = 32

    def __post_init__(self):
        if (self.chunk, self.value_heads) not in ((32, 32), (32, 48), (64, 32)):
            raise ValueError("Unsupported recurrence geometry")

    def input_shapes(self, length):
        if length not in GDN_LENGTHS and not (self.chunk == 64 and length in (4, 16)):
            raise ValueError(f"Unexpected GDN length {length}")
        h, c = self.value_heads, min(length, self.chunk)
        # The C=32 solver builds the first pair directly. C=64 consumes
        # the full hierarchy, including the C=L paths for short prompts.
        masks = (GDN32 if self.chunk == 32 else GDN64).mask_count(length, c)
        return (
            [(1, length, 16, 128)] * 2 + [(1, length, h, 128)] + [(1, length, h)] * 2
            + [(1, h, 128, 128), (c, c), (1, 1, c, c), (masks, 1, c, c), (1, 1, c, c)]
        )

    def mlir(self, length):
        names = ["q", "k", "v", "g", "beta", "r0", "tril_t", "tril_inc", "block_masks", "eye"]
        types = ["tensor<" + "x".join(map(str, s)) + "xbf16>" for s in self.input_shapes(length)]
        return kernels.custom_mlir(self.network, self.kernel, list(zip(names, types)),
                                   [("gdn.or_out", types[2]), ("gdn.Sout", types[5])])

    def build(self, folder, length, env):
        marker = "gdn_recur" if self.chunk == 32 else self.kernel
        return kernels.custom_stage(folder, self.network, self.mlir(length), self.kernel,
                                    10, 2, env, marker=marker)

    def assemble(self, work, manifest, env, inventory, *, small=None, checkpoint=None):
        if (self.chunk == 32) != (small is not None):
            raise ValueError("C=32 requires a separate short-sequence solver")
        short = (4, 16)
        lengths = (*short, *GDN_LENGTHS)
        stages, profiles = [], {}
        if small:
            stages.append(small(checkpoint, work / "small", lens=short))
        for length in lengths:
            use_generic = small and length in short
            folder = (work / "small" if use_generic else work) / "pf_gdn" / f"n{length}"
            if not use_generic:
                stages.append(self.build(folder, length, env))
            profiles[f"{self.network}/{length}"] = kernels.compile_profile(folder)
        model = bm.combine(stages, work / (self.network + ".bmodel"))
        net = inventory(model)[self.network]
        bm.check_static(net)
        if net.ParameterLength() != len(lengths):
            raise ValueError(f"Missing {self.network} stages")
        for i, n in enumerate(lengths):
            stage = net.Parameter(i)
            io = bm.tensor_layout(stage)
            if bm.coefficient_key(stage) is not None or not io or io[0] != (8, [1, n, 16, 128]):
                raise ValueError(f"Unexpected {self.network} stage at length {n}")
            if not small or n not in short:
                shapes = self.input_shapes(n)
                if io != [(8, list(s)) for s in [*shapes, shapes[2], shapes[5]]]:
                    raise ValueError(f"Invalid {self.network} state/mask layout at {n}")
        manifest["gdn_lens"] = list(lengths)
        return [model], profiles


def static_router(m, p, probs, ne, k, length, *, loc, top):
    """Top-8 from 256 FP32 probabilities, preserving the BF16 interface."""
    if (ne, k) != (256, 8):
        raise ValueError("Static router requires eight of 256 softmax probabilities")
    typ = m.get_tensor_type([1, length, k])
    op = top.TopKOp(typ, typ, probs, axis=2, K=k, use_hau=False, loc=loc(p + "rank"), ip=m.insert_point)
    values = top.MulConstOp(typ, op.values, const_val=1., loc=loc(p + "tk_vals"), ip=m.insert_point)
    indices = top.MulConstOp(typ, op.indices, const_val=1., loc=loc(p + "tk_idxs"), ip=m.insert_point)
    return values.output, indices.output


def pack_experts(weights, prefix, count, hidden, inter, lanes, read, *, split=0):
    """Pack symmetric W4 group-128 banks. The reader owns checkpoint decoding.

    The coefficient order is part of the direct-view ABI. "lanes" is the
    hardware lane count within a core, independent of the worker count.
    """
    import numpy as np

    if min(count, hidden, inter, lanes) <= 0 or inter % lanes or hidden % 256 or inter % 128:
        raise ValueError("Expert geometry does not fit the group-128 layout")

    def reorder(x):
        by_lane = x.reshape(count, -1, lanes, x.shape[-1]).transpose(0, 2, 1, 3)
        return np.ascontiguousarray(by_lane.reshape(count, lanes, -1))

    for proj, rows, cols in (("gate", inter, hidden), ("up", inter, hidden), ("down", hidden, inter)):
        packed = np.empty((count, rows, cols // 2), dtype=np.uint8)
        scales = np.empty((count, rows, cols // 128), dtype=np.float32)
        for expert in range(count):
            w, scale = read(expert, proj)
            if w.shape != packed.shape[1:] or scale.shape != scales.shape[1:]:
                raise ValueError(f"Invalid expert {expert} {proj} projection: {w.shape}, {scale.shape}")
            packed[expert], scales[expert] = w, scale
        zeros = np.full((count, rows, cols // 256), 0x88, dtype=np.uint8)
        if proj == "down":
            scales = np.ascontiguousarray(scales.transpose(0, 2, 1))
            zeros = np.ascontiguousarray(zeros.transpose(0, 2, 1))
        else:
            scales, zeros = reorder(scales), reorder(zeros)
        key = f"{prefix}exp_s{split}_{proj}"
        weights[key + ".qweight"] = packed
        weights[key + ".scales"] = scales
        weights[key + ".qzeros"] = zeros


def pack_stacked(weights, prefix, count, hidden, inter, lanes, gate_up, down, pack, *, splits=1):
    """Read stacked experts, including legacy split-intermediate Qwen4 banks."""
    if splits not in (1, 2) or inter % splits:
        raise ValueError(f"Invalid expert split {inter}/{splits}")
    width = inter // splits

    def read(expert, proj):
        if proj == "down":
            return pack(down[expert, :, lo:hi])
        offset = inter if proj == "up" else 0
        return pack(gate_up[expert, offset + lo:offset + hi, :])

    for split in range(splits):
        lo, hi = split * width, (split + 1) * width
        pack_experts(weights, prefix, count, hidden, width, lanes, read, split=split)


def check_expert_layout(layout, size, name, layers):
    """Validate group-128 direct views. Offsets and sizes are in MiB.

    Each expert needs two inputs, spanning all three projections. At
    width 12 this consumes all 26 data tags. Keep *each* layer in order.
    """
    offsets = ((10, 0, 4), (2, 4, 4), (5, 8, 128), (9, 137, 128),
               (1, 266, 128), (6, 395, 4))
    starts = None
    for index, offset, length in offsets:
        key = f"tpu.Mlp.{index}".encode()
        spans = [(pos, n) for label, pos, n in layout if label == key]
        if len(spans) != layers or any(
                n != length << 20 or pos < 0 or pos + n > size for pos, n in spans):
            raise ValueError(f"Invalid expert bank in {name}/{key}")
        bases = [pos - (offset << 20) for pos, _ in spans]
        if starts is None:
            starts = bases
        elif bases != starts:
            raise ValueError(f"Inconsistent expert view offsets in {name}/{key}")


def check_zero_points(model, owner, head, middle, tail, *, blocks=10):
    """Every packed pair of W4 zero points must equal 0x88."""
    expected = bytes([0x88]) * (1 << 20)
    banks = [(head, 3), *((middle.removesuffix("0") + str(i), 4) for i in range(blocks - 1)), (tail, 1)]
    for name, layers in banks:
        raw, layout = owner(model, name)
        for key in (b"tpu.Mlp.3", b"tpu.Mlp.7", b"tpu.Mlp.11"):
            spans = [(off, n) for label, off, n in layout if label == key]
            if len(spans) != layers or any(
                    n != len(expected) or off < 0 or off+n > len(raw) or raw[off:off+n].tobytes() != expected
                    for off, n in spans):
                raise ValueError(f"Unsupported routed zero points: {name}/{key}")


def expert_lengths(count):
    if count not in EXPERT_WIDTHS:
        raise ValueError(f"Unsupported group of {count} experts")
    # At four or more experts each logical tile handles whole experts.
    small = [1, 2, 4, 8, 12] if count >= 4 else []
    return small + list(range(16, 1024 // min(count, 4) + 1, 16))


def expert_mlir(name, count, rows, *, kernel="moe_pf"):
    if rows not in expert_lengths(count):
        raise ValueError(f"Invalid expert tile {count}x{rows}")
    hidden = f"tensor<{count}x{rows}x2048xbf16>"
    inputs = [("x_all", hidden)]
    for i in range(count):
        suffix = str(i) if count > 1 else ""
        inputs.extend([
            ("weights" + suffix, "tensor<517x512x1024xui8>"),
            ("scales" + suffix, "tensor<25281x8192xbf16>"),
        ])
    return kernels.custom_mlir(name, kernel, inputs, [("y_all" if count > 1 else "down0", hidden)], w4=True)


ROW_GATHER_SIZES = (128, 256, 384, 512, 768, *range(1024, 8193, 512))


@dataclass(frozen=True)
class DirectExperts:
    """Group-128 W4 weights and resident BF16 scales, with no host repacking."""
    prefix: str
    kernel: str = "moe_pf"

    def compile(self, work, manifest, env, inventory):
        paths, profiles = [], {}
        for count in EXPERT_WIDTHS:
            sizes = expert_lengths(count)
            key = "expert_mlp" + (f"_{count}x" if count > 1 else "")
            name = f"{self.prefix}_pf_{key}"
            stages = []
            for rows in sizes:
                sub = work / name / f"m{rows}"
                text = expert_mlir(name, count, rows, kernel=self.kernel)
                stages.append(kernels.custom_stage(sub, name, text, self.kernel, 1 + 2 * count, 1, env))
                profiles[f"{name}/{rows}"] = kernels.compile_profile(sub)
            dest = bm.combine(stages, work / (name + ".bmodel")) if len(stages) > 1 else stages[0]
            net = inventory(dest)[name]
            if net.ParameterLength() != len(sizes):
                raise ValueError(f"Missing expert stage in {name}")
            for i, rows in enumerate(sizes):
                stage = net.Parameter(i)
                x = (8, [count, rows, 2048])
                bank = [(3, [517, 512, 1024]), (8, [25281, 8192])]
                if bm.coefficient_key(stage) is not None or bm.tensor_layout(stage) != [x, *bank * count, x]:
                    raise ValueError(f"Invalid {name} stage at {rows} rows")
            paths.append(dest)
            manifest[key + "_lens"] = sizes
        return paths, profiles

    def gather(self, checkpoint, work, manifest, inventory, build, **options):
        """Pad only the final wave of the two 8K destination banks."""
        sizes = list(ROW_GATHER_SIZES)
        name = f"{self.prefix}_pf_row_gather"
        path = build(checkpoint, work, lens=sizes, src_rows=2048, **options)
        net = inventory(path)[name]
        if net.ParameterLength() != len(sizes):
            raise ValueError(f"Missing stages in {name}")
        profiles = {}
        for i, rows in enumerate(sizes):
            stage = net.Parameter(i)
            layout = [(8, [2048, 2048]), (6, [rows]), (8, [rows, 2048])]
            if bm.coefficient_key(stage) is not None or bm.tensor_layout(stage) != layout:
                raise ValueError(f"Invalid {name} layout at {rows}")
            profiles[f"{name}/{rows}"] = kernels.compile_profile(work / "pf_row_gather" / f"r{rows}")
        manifest["pf_row_gather_lens"] = sizes
        return [path], profiles


def causal_traffic(m: int, k: int) -> int:
    """Bytes read per worker, with opposite rows paired to balance KV lengths."""
    tile = min(m, 64)
    kv_rows = k if m <= 64 else (m // 256) * (2 * (k - m) + m + tile)
    return (m * 1024 * 2 + kv_rows * 512 * 2 + tile * tile * 4) * (4 // cv.num_core())


def masked_traffic(m: int, k: int) -> int:
    """Each independent tile reads a quarter of Q, one KV head and its mask rows."""
    rows = m if m < 64 else m // 2
    return 2 * (m * 1024 + k * (512 + rows)) * (4 // cv.num_core())


@dataclass(frozen=True)
class GqaPrefill:
    """16 Q heads / 2 KV heads, 256-wide BF16. The family owns its shape buckets."""
    family: str
    causal: bool

    def build(self, checkpoint, work, configs, env, builder, inventory, manifest=None):
        graph = "pf_fa_causal" if self.causal else "pf_fa"
        network = f"{self.family}_{graph}"
        marker = f"{self.family}_causal" if self.causal else f"{self.family}_prefill"
        path = builder(checkpoint, work, configs=configs, codegen_env=env)
        net = inventory(path)[network]
        if net.ParameterLength() != len(configs):
            raise ValueError(f"Missing {network} stage")
        profiles = {}
        for i, (m, k) in enumerate(configs):
            stage = net.Parameter(i)
            shapes = [[1, m, 16, 256], [1, k, 2, 256], [1, k, 2, 256]]
            if not self.causal:
                shapes.append([1, 1, m, k])
            shapes.append([1, m, 4096])
            if ((bm.coefficient_key(stage) is not None) != self.causal
                    or bm.tensor_layout(stage) != [(8, shape) for shape in shapes]):
                raise ValueError(f"Invalid {network} layout at {m}/{k}")
            sub = work / graph / f"q{m}_k{k}"
            # Causal uses a per-core codegen callback. Masked attention is
            # emitted once per group. Dead or partial command streams also
            # fail the independent profile and exact read-traffic checks.
            kernels.check_calls(sub, marker, cv.num_core() if self.causal else 4 // cv.num_core())
            profiles[f"{network}/{m}/{k}"] = cores = kernels.compile_profile(sub)
            expected = causal_traffic(m, k) if self.causal else masked_traffic(m, k)
            if (any(core["s2l"] != expected for core in cores)
                    or (self.causal and len({core["end"] for core in cores}) != 1)):
                raise ValueError(f"Unbalanced {network} at {m}/{k}, expected {expected} bytes per core")
        if manifest is not None:
            manifest["fa_causal_configs" if self.causal else "fa_configs"] = [list(x) for x in configs]
        return [path], profiles
