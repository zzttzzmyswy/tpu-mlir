# Copyright (C) 2025 Sophgo Technologies Inc.  All rights reserved.
#
# TPU-MLIR is licensed under the 2-Clause BSD License except for the
# third-party components.
#
# ==============================================================================
"""Shared static multi-bucket 4-core BF16 Vision Tower framework for Qwen3.5/3.6/3.8.

Eliminates `sg_api_dynamic_fullnet` (func id 0xb5) completely by compiling a single
weight-shared static 4-core `vit` network (`addr_mode = 2`, `is_dynamic = 0`,
`host mem size = 0`) across multiple patch-count buckets with an explicit
`attention_mask [1, 1, 1, N]` input (0.0 for valid patches, -10000.0 for padded
patches).

Reusable across:
  - Stage 1: Qwen3.6-35B-A3B, Huihui-Qwen3.6-35B-A3B (`Qwen3_6MoeFused4Core`)
  - Stage 2: Qwen3.8-27B, Qwen3.5-9B, Qwen3.5-4B (`Qwen3_8Fused4Core`, `Qwen3_5Fused4Core`)
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from llm.Qwen3_5Fused4Core import (
    DEFAULT_MAX_PIXELS,
    SafetensorsReader,
    _fold_bmodel,
    _text_cfg,
    _vision_rotary_cos_sin,
    remap_final_mlir_to_stage,
    resolve_chip,
)

# Default static patch-count buckets up to 768x768 (2304 patches, patch_size=16).
# Every bucket is a multiple of 64 so 4-core splits and 2x2 spatial merges are exact:
#   256  -> covers <= 256x256 (e.g. 224x224 = 196 patches)
#   576  -> exact fit for 384x384 (576 patches)
#   768  -> exact fit for 768x256 (768 patches)
#   1024 -> exact fit for 512x512 (1024 patches)
#   1536 -> covers 560x560 (smart_resize -> 576x576 = 1296 patches) and 768x512
#   2304 -> exact fit for 768x768 / 784x784 (2304) and covers 1024x768 (2160)
DEFAULT_VIT_BUCKETS: tuple[int, ...] = (256, 576, 768, 1024, 1536, 2304)


def _mlir_env():
    import tpu_mlir  # noqa: F401 - initializes libppl_host.so
    from mlir.ir import Location, StringAttr
    import mlir.dialects.top as top
    from transform.MLIRImporter import MLIRImporter, Platform
    return Location.name, StringAttr, top, MLIRImporter, Platform


def parse_max_patches(cfg: dict, max_pixels=DEFAULT_MAX_PIXELS) -> int:
    vc = cfg["vision_config"]
    patch_size = int(vc["patch_size"])
    spatial_merge_size = int(vc["spatial_merge_size"])
    max_pix_area = (
        int(max_pixels[0]) * int(max_pixels[1])
        if isinstance(max_pixels, (tuple, list))
        else int(max_pixels)
    )
    pm = patch_size * spatial_merge_size
    if max_pix_area <= 0 or max_pix_area % (pm * pm) != 0:
        raise ValueError(f"max_pixels={max_pixels} must be a non-zero multiple of {pm}*{pm}")
    return max_pix_area // (patch_size * patch_size)


def resolve_vit_buckets(
    max_patches: int,
    buckets: Iterable[int] | None = None,
    spatial_merge_size: int = 2,
) -> tuple[int, ...]:
    """Validate and sort ascending static ViT patch buckets capped at `max_patches`."""
    mp = int(max_patches)
    merge_area = int(spatial_merge_size) ** 2
    if mp <= 0 or mp % merge_area != 0:
        raise ValueError(f"max_patches={mp} must be a positive multiple of {merge_area}")
    if buckets is None:
        selected = sorted({b for b in DEFAULT_VIT_BUCKETS if b <= mp} | {mp})
    else:
        selected = sorted({int(b) for b in buckets})
        if not selected:
            raise ValueError("buckets must not be empty")
        for b in selected:
            if b <= 0 or b > mp or b % merge_area != 0:
                raise ValueError(
                    f"Invalid ViT bucket {b}: must be in (0, {mp}] and divisible by {merge_area}"
                )
        if selected[-1] != mp:
            raise ValueError(
                f"Largest ViT bucket {selected[-1]} must equal max_patches {mp}"
            )
    return tuple(selected)


def collect_qwen35_vit_weights(ckpt: Path, max_patches: int) -> tuple[dict, dict]:
    """Load Qwen3.5/3.6/3.8 vision tower weights as float32 dict for static multi-bucket export.

    `rotary.cos.weight` and `rotary.sin.weight` are always sized `[max_patches, vhead_dim // 4]`
    so every bucket shares byte-identical weight shapes and `coeff_mem` layout, and wide/tall
    aspect ratios with coordinate indices > bucket_patches remain in-bounds.
    """
    cfg = json.loads((Path(ckpt) / "config.json").read_text())
    vc = cfg["vision_config"]
    patch_size = int(vc["patch_size"])
    temporal_patch_size = int(vc["temporal_patch_size"])
    in_channels = int(vc["in_channels"])
    depth = int(vc["depth"])
    embed_dim = int(vc["hidden_size"])
    vnum_heads = int(vc["num_heads"])
    vhead_dim = embed_dim // vnum_heads
    patch_dim = in_channels * patch_size * patch_size * temporal_patch_size

    r = SafetensorsReader(ckpt)
    vp = "model.visual"
    cos_w, sin_w = _vision_rotary_cos_sin(vhead_dim // 2, int(max_patches))
    wd = {
        f"{vp}.rotary.cos.weight": cos_w,
        f"{vp}.rotary.sin.weight": sin_w,
        f"{vp}.patch_embed.proj.weight": np.ascontiguousarray(
            r.f32(f"{vp}.patch_embed.proj.weight").reshape(embed_dim, patch_dim).T
        ),
        f"{vp}.patch_embed.proj.bias": r.f32(f"{vp}.patch_embed.proj.bias"),
        f"{vp}.pos_embed.weight": r.f32(f"{vp}.pos_embed.weight"),
        f"{vp}.merger.norm.weight": r.f32(f"{vp}.merger.norm.weight"),
        f"{vp}.merger.norm.bias": r.f32(f"{vp}.merger.norm.bias"),
        f"{vp}.merger.linear_fc1.weight": np.ascontiguousarray(
            r.f32(f"{vp}.merger.linear_fc1.weight").T
        ),
        f"{vp}.merger.linear_fc1.bias": r.f32(f"{vp}.merger.linear_fc1.bias"),
        f"{vp}.merger.linear_fc2.weight": np.ascontiguousarray(
            r.f32(f"{vp}.merger.linear_fc2.weight").T
        ),
        f"{vp}.merger.linear_fc2.bias": r.f32(f"{vp}.merger.linear_fc2.bias"),
    }
    for i in range(depth):
        bp = f"{vp}.blocks.{i}"
        for ln in ("norm1", "norm2"):
            wd[f"{bp}.{ln}.weight"] = r.f32(f"{bp}.{ln}.weight")
            wd[f"{bp}.{ln}.bias"] = r.f32(f"{bp}.{ln}.bias")
        for lin in ("attn.proj", "mlp.linear_fc1", "mlp.linear_fc2"):
            wd[f"{bp}.{lin}.weight"] = np.ascontiguousarray(r.f32(f"{bp}.{lin}.weight").T)
            wd[f"{bp}.{lin}.bias"] = r.f32(f"{bp}.{lin}.bias")
        qkv_w = r.f32(f"{bp}.attn.qkv.weight").reshape(3 * embed_dim, embed_dim)
        qkv_b = r.f32(f"{bp}.attn.qkv.bias").reshape(3 * embed_dim)
        for idx_s, nm in enumerate(("q", "k", "v")):
            wd[f"{bp}.attn.{nm}.weight"] = np.ascontiguousarray(
                qkv_w[idx_s * embed_dim:(idx_s + 1) * embed_dim, :].T
            )
            wd[f"{bp}.attn.{nm}.bias"] = np.ascontiguousarray(
                qkv_b[idx_s * embed_dim:(idx_s + 1) * embed_dim]
            )
    return cfg, wd


def emit_qwen35_vit_mlir(
    cfg: dict,
    bucket_patches: int,
    max_patches: int,
    weight_file: str = "../vit_top_weights.npz",
    net_name: str = "vit",
) -> str:
    """Emit 100% static 4-core BF16 Qwen3.5/3.6/3.8 ViT TOP MLIR for one bucket `N`.

    Inputs:
      0. `input_states`   : `[N, patch_dim]`  (F32 -> BF16 via `--quant_input`)
      1. `position_ids`   : `[N, 2]`          (INT32, padded rows set to 0)
      2. `pos_idx`        : `[N, 4]`          (INT32, padded rows set to 0)
      3. `pos_weight`     : `[N, 4, 1]`       (F32 -> BF16, padded rows set to 0)
      4. `attention_mask` : `[1, 1, 1, N]`    (F32 -> BF16; 0.0 valid, -10000.0 pad)

    Output:
      0. `model.visual.merger.linear_fc2` : `[N // (spatial_merge_size**2), hidden_size]` (BF16)
    """
    loc, StringAttr, top, MLIRImporter, Platform = _mlir_env()
    tc, vc = _text_cfg(cfg), cfg["vision_config"]
    hidden_size = int(tc["hidden_size"])
    patch_size = int(vc["patch_size"])
    temporal_patch_size = int(vc["temporal_patch_size"])
    spatial_merge_size = int(vc["spatial_merge_size"])
    in_channels = int(vc["in_channels"])
    depth = int(vc["depth"])
    embed_dim = int(vc["hidden_size"])
    vnum_heads = int(vc["num_heads"])
    vhead_dim = embed_dim // vnum_heads
    vinter = int(vc["intermediate_size"])
    num_pos_emb = int(vc["num_position_embeddings"])
    hidden_act = str(vc.get("hidden_act", "gelu_pytorch_tanh"))

    n = int(bucket_patches)
    mp = int(max_patches)
    merge_area = spatial_merge_size ** 2
    if n <= 0 or n > mp or n % merge_area != 0:
        raise ValueError(f"bucket_patches={n} invalid for max_patches={mp}, merge_area={merge_area}")

    patch_dim = in_channels * patch_size * patch_size * temporal_patch_size
    out_tokens = n // merge_area
    vp = "model.visual"

    input_shapes = [[n, patch_dim], [n, 2], [n, 4], [n, 4, 1], [1, 1, 1, n]]
    input_types = ["F32", "INT32", "INT32", "F32", "F32"]
    with MLIRImporter(
        input_shapes,
        [[out_tokens, hidden_size]],
        net_name,
        Platform.LLM,
        input_types,
        weight_file=weight_file,
    ) as m:
        T, ip = m.get_tensor_type, m.insert_point

        def ln_op(x, path):
            sh = list(x.type.shape)
            nsh = [1] * (len(sh) - 1) + [sh[-1]]
            return top.LayerNormOp(
                T(sh),
                x,
                m.create_weight_op(path + ".weight", nsh),
                m.create_weight_op(path + ".bias", nsh),
                normalized_shape=[sh[-1]],
                axis=len(sh) - 1,
                eps=1e-6,
                loc=loc(path),
                ip=ip,
            ).output

        def mm_op(x, path, w_sh, o_sh):
            b_sh = [1] * (len(o_sh) - 1) + [o_sh[-1]]
            return top.MatMulOp(
                T(o_sh),
                x,
                m.create_weight_op(path + ".weight", w_sh),
                m.create_weight_op(path + ".bias", b_sh),
                do_relu=False,
                loc=loc(path),
                ip=ip,
            ).output

        in0 = m.create_input_op(loc("input_states"), 0)
        in1 = m.create_input_op(loc("position_ids"), 1)
        in2 = m.create_input_op(loc("pos_idx"), 2)
        in3 = m.create_input_op(loc("pos_weight"), 3)
        in4 = m.create_input_op(loc("attention_mask"), 4)

        # Broadcast [1, 1, 1, N] -> [1, 1, N, N] once so padded keys are masked (-10000)
        # across all 27 attention layers while padded queries still attend to valid keys (no NaN).
        mask_2d = top.TileOp(
            T([1, 1, n, n]),
            in4,
            tile=[1, 1, n, 1],
            loc=loc("attention_mask.tile"),
            ip=ip,
        ).output

        x = mm_op(in0, f"{vp}.patch_embed.proj", [patch_dim, embed_dim], [n, embed_dim])
        pos_w = m.create_weight_op(f"{vp}.pos_embed.weight", [num_pos_emb, embed_dim])
        pos_g = top.GatherOp(
            T([n, 4, embed_dim]), pos_w, in2, axis=0, loc=loc(f"{vp}.pos_embed"), ip=ip
        ).output
        pos_m = top.MulOp(
            T([n, 4, embed_dim]), [pos_g, in3], loc=loc(f"{vp}.pos_embed.mul"), ip=ip
        ).output
        pos_s = top.ReduceOp(
            T([n, embed_dim]),
            pos_m,
            axes=[1],
            keepdims=False,
            mode=StringAttr.get("ReduceSum"),
            loc=loc(f"{vp}.pos_embed.sum"),
            ip=ip,
        ).output
        x = top.AddOp(T([n, embed_dim]), [x, pos_s], loc=loc(f"{vp}.pos_embed.add"), ip=ip).output

        def make_rot(tag):
            rw = m.create_weight_op(f"{vp}.rotary.{tag}.weight", [mp, vhead_dim // 4])
            g = top.GatherOp(
                T([n, 2, vhead_dim // 4]), rw, in1, axis=0, loc=loc(f"{vp}.rotary.{tag}"), ip=ip
            ).output
            rs = top.ReshapeOp(
                T([1, n, 1, vhead_dim // 2]),
                g,
                shape=[1, n, 1, vhead_dim // 2],
                loc=loc(f"{vp}.rotary.{tag}.reshape"),
                ip=ip,
            ).output
            return top.TileOp(
                T([1, n, 1, vhead_dim]),
                rs,
                tile=[1, 1, 1, 2],
                loc=loc(f"{vp}.rotary.{tag}.tile"),
                ip=ip,
            ).output

        cos_op, sin_op = make_rot("cos"), make_rot("sin")
        qk_sh = [1, n, vnum_heads, vhead_dim]

        for i in range(depth):
            bp = f"{vp}.blocks.{i}"
            n1 = ln_op(x, f"{bp}.norm1")
            qo = top.ReshapeOp(
                T(qk_sh),
                mm_op(n1, f"{bp}.attn.q", [embed_dim, embed_dim], [n, embed_dim]),
                shape=qk_sh,
                loc=loc(f"{bp}.attn.q.reshape"),
                ip=ip,
            ).output
            ko = top.ReshapeOp(
                T(qk_sh),
                mm_op(n1, f"{bp}.attn.k", [embed_dim, embed_dim], [n, embed_dim]),
                shape=qk_sh,
                loc=loc(f"{bp}.attn.k.reshape"),
                ip=ip,
            ).output
            vo = top.ReshapeOp(
                T(qk_sh),
                mm_op(n1, f"{bp}.attn.v", [embed_dim, embed_dim], [n, embed_dim]),
                shape=qk_sh,
                loc=loc(f"{bp}.attn.v.reshape"),
                ip=ip,
            ).output
            qo = top.RopeOp(
                T(qk_sh),
                qo,
                sin_op,
                cos_op,
                force_f32=True,
                rope_mode=StringAttr.get("contiguous_halves"),
                loc=loc(f"{bp}.attn.q.rotary"),
                ip=ip,
            ).output
            ko = top.RopeOp(
                T(qk_sh),
                ko,
                sin_op,
                cos_op,
                force_f32=True,
                rope_mode=StringAttr.get("contiguous_halves"),
                loc=loc(f"{bp}.attn.k.rotary"),
                ip=ip,
            ).output
            fa = top.FAttentionOp(
                T([1, n, embed_dim]),
                qo,
                ko,
                vo,
                mask_2d,
                m.none_op,
                scale=vhead_dim ** -0.5,
                batch=1,
                q_head=vnum_heads,
                kv_head=vnum_heads,
                dim=vhead_dim,
                mq=n,
                mk=n,
                keep_dims=False,
                mask_size=0,
                loc=loc(f"{bp}.fattention"),
                ip=ip,
            ).output
            fa = top.ReshapeOp(
                T([n, embed_dim]),
                fa,
                shape=[n, embed_dim],
                loc=loc(f"{bp}.fattention.reshape"),
                ip=ip,
            ).output
            ao = mm_op(fa, f"{bp}.attn.proj", [embed_dim, embed_dim], [n, embed_dim])
            x = top.AddOp(T([n, embed_dim]), [x, ao], loc=loc(f"{bp}.attn.proj.add"), ip=ip).output

            n2 = ln_op(x, f"{bp}.norm2")
            fc1 = mm_op(n2, f"{bp}.mlp.linear_fc1", [embed_dim, vinter], [n, vinter])
            if hidden_act == "gelu_pytorch_tanh":
                act = top.GELUOp(
                    T([n, vinter]),
                    fc1,
                    approx_mode=StringAttr.get("tanh"),
                    loc=loc(f"{bp}.mlp.linear_fc1.gelu"),
                    ip=ip,
                ).output
            else:
                act = top.GELUOp(
                    T([n, vinter]), fc1, loc=loc(f"{bp}.mlp.linear_fc1.gelu"), ip=ip
                ).output
            fc2 = mm_op(act, f"{bp}.mlp.linear_fc2", [vinter, embed_dim], [n, embed_dim])
            x = top.AddOp(
                T([n, embed_dim]), [x, fc2], loc=loc(f"{bp}.mlp.linear_fc2.add"), ip=ip
            ).output

        out_dim = embed_dim * merge_area
        m_n = ln_op(x, f"{vp}.merger.norm")
        m_r = top.ReshapeOp(
            T([out_tokens, out_dim]),
            m_n,
            shape=[out_tokens, out_dim],
            loc=loc(f"{vp}.merger.linear_fc1.preshape"),
            ip=ip,
        ).output
        m_1 = mm_op(m_r, f"{vp}.merger.linear_fc1", [out_dim, out_dim], [out_tokens, out_dim])
        m_a = top.GELUOp(
            T([out_tokens, out_dim]), m_1, loc=loc(f"{vp}.merger.linear_fc1.gelu"), ip=ip
        ).output
        m_2 = mm_op(m_a, f"{vp}.merger.linear_fc2", [out_dim, hidden_size], [out_tokens, hidden_size])
        m.create_return_op([m_2])
        return m.print_module()


def _deploy_and_remap_vit_bf16(
    sub: Path,
    mlir_text: str,
    net_name: str,
    ref_final: Path,
    ref_npz_abs: str,
    out_bm: Path,
    target: str,
) -> Path:
    sub.mkdir(parents=True, exist_ok=True)
    (sub / f"{net_name}.mlir").write_text(mlir_text)
    tmp_bm = sub / f"{net_name}_raw.bmodel"
    subprocess.run(
        [
            "model_deploy.py",
            "--mlir",
            f"{net_name}.mlir",
            "--chip",
            target,
            "--num_core",
            "4",
            "--quantize",
            "BF16",
            "--quant_input",
            "--quant_output",
            "--addr_mode",
            "io_tag",
            "--model",
            str(tmp_bm.resolve()),
        ],
        cwd=sub,
        check=True,
    )
    tmp_bm.unlink(missing_ok=True)
    pf_final = sub / f"{net_name}_{target}_bf16_final.mlir"
    rm_mlir = sub / f"{net_name}_remapped.mlir"
    remap_final_mlir_to_stage(pf_final, ref_final, ref_npz_abs, rm_mlir)
    tpuc_env = dict(os.environ)
    tpuc_env["PWD"] = str(sub.resolve())
    subprocess.run(
        [
            "tpuc-opt",
            str(rm_mlir.resolve()),
            f"--codegen=model_file={out_bm.resolve()} embed_debug_info=False "
            "model_version=latest bmodel_only=False gdma_check=False rvti=False",
            "-o",
            "/dev/null",
        ],
        cwd=sub,
        env=tpuc_env,
        check=True,
    )
    for npz in sub.glob("*.npz"):
        npz.unlink(missing_ok=True)
    return out_bm


def _read_bmodel_header(path: Path):
    import tpu_mlir  # noqa: F401
    from debugger import bmodel_fbs as fb

    with path.open("rb") as f:
        header = bytearray(f.read(64))
        magic, size, length, binary = struct.unpack_from("<IIIQ", header)
        if (magic, size) != (0xFF55AAEE, 64) or size + length + binary != path.stat().st_size:
            raise ValueError(f"Invalid BModel header: {path}")
        data = bytearray(f.read(length))
    root = fb.Model.GetRootAsModel(data, 0)
    return header, data, root, [root.Net(i) for i in range(root.NetLength())]


def _stage_cmd_groups(param) -> list[tuple[int, int, int, int]]:
    """Return per-core (bdc_groups, gdma_groups, bdc_bytes, gdma_bytes) for a static 4-core stage."""
    if param.SubNetLength() == 0:
        return []
    sn = param.SubNet(0)
    nc = sn.CoreCommandsLength()
    if nc == 0:
        return []
    stats = []
    for c in range(nc):
        cc = sn.CoreCommands(c)
        ng = cc.GdmaTiuCommandsLength()
        bdc_n = 0
        gdma_n = 0
        bdc_b = 0
        gdma_b = 0
        for g in range(ng):
            cg = cc.GdmaTiuCommands(g)
            bdc_n += int(cg.BdcNum())
            gdma_n += int(cg.GdmaNum())
            if cg.BinaryBdc():
                bdc_b += int(cg.BinaryBdc().Size())
            if cg.BinaryGdma():
                gdma_b += int(cg.BinaryGdma().Size())
        stats.append((ng, bdc_n, gdma_n, bdc_b + gdma_b))
    return stats


def verify_static_vit_bmodel(
    path: Path,
    expected_buckets: Sequence[int] | None = None,
    net_name: str = "vit",
) -> dict:
    """Strictly verify static multi-bucket ViT gates:
      - `addr_mode == 2`, `is_dynamic == 0`, `cpu_mem_size == 0`, `core_num == 4`
      - 5 inputs (pixels, pos_ids, pos_idx, pos_weight, attention_mask), 1 output
      - 100% shared single `coeff_mem` across all stages (zero duplicate weights)
      - 4-core `cmd_group` symmetry across all stages
    """
    _, _, _, nets = _read_bmodel_header(Path(path))
    vit_nets = [n for n in nets if n.Name().decode() == net_name]
    if len(vit_nets) != 1:
        raise ValueError(f"Expected exactly 1 {net_name!r} net in {path}, got {len(vit_nets)}")
    net = vit_nets[0]
    if net.AddrMode() != 2:
        raise ValueError(f"{net_name} addr_mode={net.AddrMode()}, expected 2 (io_tag)")
    st_num = net.ParameterLength()
    if st_num < 1:
        raise ValueError(f"{net_name} has 0 stages")

    buckets_found = []
    coeff_ref = None
    stage_reports = []
    for j in range(st_num):
        p = net.Parameter(j)
        if p.IsDynamic():
            raise ValueError(f"{net_name} stage {j} is dynamic (expected static)")
        if p.CpuMemSize() != 0:
            raise ValueError(f"{net_name} stage {j} cpu_mem_size={p.CpuMemSize()} != 0")
        if p.CoreNum() != 4:
            raise ValueError(f"{net_name} stage {j} core_num={p.CoreNum()} != 4")
        if p.InputTensorLength() != 5 or p.OutputTensorLength() != 1:
            raise ValueError(
                f"{net_name} stage {j} IO count={p.InputTensorLength()}/{p.OutputTensorLength()} != 5/1"
            )
        in0 = p.InputTensor(0).Shape(0)
        n_patches = int(in0.Dim(0))
        mask_sh = p.InputTensor(4).Shape(0)
        mask_dims = [int(mask_sh.Dim(k)) for k in range(mask_sh.DimLength())]
        if mask_dims != [1, 1, 1, n_patches]:
            raise ValueError(f"{net_name} stage {j} attention_mask shape={mask_dims} != [1, 1, 1, {n_patches}]")
        cm = p.CoeffMem()
        if not cm:
            raise ValueError(f"{net_name} stage {j} missing coeff_mem")
        bc = cm.BinaryCoeff()
        sig = (int(bc.Start()), int(bc.Size()), cm.CheckCodeAsNumpy().tobytes().hex())
        if coeff_ref is None:
            coeff_ref = sig
        elif sig != coeff_ref:
            raise ValueError(
                f"{net_name} stage {j} (N={n_patches}) duplicated coeff_mem: {sig} != {coeff_ref}"
            )
        cg = _stage_cmd_groups(p)
        if len(cg) != 4:
            raise ValueError(f"{net_name} stage {j} core_commands={len(cg)} != 4")
        if len({g[0] for g in cg}) != 1:
            raise ValueError(f"{net_name} stage {j} (N={n_patches}) asymmetric 4-core cmd_group counts: {cg}")
        bdc_counts = [g[1] for g in cg]
        if max(bdc_counts) > 0 and (max(bdc_counts) - min(bdc_counts)) / max(bdc_counts) > 0.15:
            raise ValueError(f"{net_name} stage {j} (N={n_patches}) unbalanced 4-core bdc_num: {bdc_counts}")
        buckets_found.append(n_patches)
        stage_reports.append(
            {
                "stage": j,
                "patches": n_patches,
                "ctx_size": int(p.CtxSize()),
                "cmd_groups_per_core": [g[0] for g in cg],
                "bdc_per_core": bdc_counts,
                "gdma_per_core": [g[2] for g in cg],
            }
        )

    if expected_buckets is not None and sorted(buckets_found) != sorted(int(b) for b in expected_buckets):
        raise ValueError(f"{net_name} buckets={buckets_found} != expected {list(expected_buckets)}")
    return {
        "net_name": net_name,
        "addr_mode": int(net.AddrMode()),
        "buckets": buckets_found,
        "coeff_start": coeff_ref[0],
        "coeff_size": coeff_ref[1],
        "coeff_check_code": coeff_ref[2],
        "stages": stage_reports,
    }


def build_static_qwen35_vit(
    ckpt: Path,
    out_dir: Path,
    max_pixels=DEFAULT_MAX_PIXELS,
    buckets: Iterable[int] | None = None,
    chip: str = "cv84x6",
    only_mlir: bool = False,
    net_name: str = "vit",
    keep_profiles: bool = False,
) -> Path | list[Path]:
    """Build weight-shared static 4-core BF16 multi-bucket `vit.bmodel` for Qwen3.5/3.6/3.8."""
    final_bm = Path(out_dir) / f"{net_name}.bmodel"
    if not only_mlir and final_bm.exists():
        return final_bm

    cfg = json.loads((Path(ckpt) / "config.json").read_text())
    vc = cfg["vision_config"]
    max_patches = parse_max_patches(cfg, max_pixels=max_pixels)
    spatial_merge_size = int(vc["spatial_merge_size"])
    resolved_buckets = resolve_vit_buckets(
        max_patches, buckets=buckets, spatial_merge_size=spatial_merge_size
    )

    vdir = Path(out_dir) / f"{net_name}_static"
    vdir.mkdir(parents=True, exist_ok=True)
    _, wd = collect_qwen35_vit_weights(Path(ckpt), max_patches=max_patches)
    np.savez(vdir / "vit_top_weights.npz", **wd)
    del wd

    target = resolve_chip(chip)
    ordered_desc = sorted(resolved_buckets, reverse=True)
    mlirs: list[Path] = []
    acc_bm = vdir / "_acc.bmodel"
    acc_bm.unlink(missing_ok=True)
    ref_final: Path | None = None
    ref_npz: str | None = None

    for idx, n_patches in enumerate(ordered_desc):
        sub = vdir / f"{net_name}_n{n_patches}"
        sub.mkdir(exist_ok=True)
        mlir_txt = emit_qwen35_vit_mlir(
            cfg,
            bucket_patches=n_patches,
            max_patches=max_patches,
            weight_file="../vit_top_weights.npz",
            net_name=net_name,
        )
        mp = sub / f"{net_name}.mlir"
        mp.write_text(mlir_txt)
        mlirs.append(mp)
        if only_mlir:
            continue
        bm = sub / f"{net_name}.bmodel"
        if idx == 0:
            subprocess.run(
                [
                    "model_deploy.py",
                    "--mlir",
                    f"{net_name}.mlir",
                    "--chip",
                    target,
                    "--num_core",
                    "4",
                    "--quantize",
                    "BF16",
                    "--quant_input",
                    "--quant_output",
                    "--addr_mode",
                    "io_tag",
                    "--model",
                    str(bm.resolve()),
                ],
                cwd=sub,
                check=True,
            )
            ref_final = sub / f"{net_name}_{target}_bf16_final.mlir"
            ref_npz = str((sub / f"{net_name}_tpu_addressed_{target}_bf16_weight.npz").resolve())
        else:
            assert ref_final is not None and ref_npz is not None
            _deploy_and_remap_vit_bf16(sub, mlir_txt, net_name, ref_final, ref_npz, bm, target)
        _fold_bmodel(acc_bm, bm, vdir)

    if only_mlir:
        return mlirs

    if not keep_profiles:
        for p in vdir.rglob("*.npz"):
            p.unlink(missing_ok=True)
    else:
        for p in vdir.glob("*.npz"):
            p.unlink(missing_ok=True)
        for p in vdir.rglob("*_weight.npz"):
            p.unlink(missing_ok=True)

    acc_bm.replace(final_bm)
    verify_static_vit_bmodel(final_bm, expected_buckets=resolved_buckets, net_name=net_name)
    return final_bm


def _dedup_or_restore_coeff_refs(path: Path, *, restore: bool) -> int:
    """Zero duplicate BinaryCoeff refs before `model_tool --combine` or restore after."""
    _, data, _, nets = _read_bmodel_header(path)
    blocks: dict[bytes, tuple[int, int]] = {}
    touched = 0
    for net in nets:
        for j in range(net.ParameterLength()):
            coeff = net.Parameter(j).CoeffMem()
            if not coeff:
                continue
            key = coeff.CheckCodeAsNumpy().tobytes()
            block = coeff.BinaryCoeff()
            pos = (int(block.Start()), int(block.Size()))
            if not key:
                raise ValueError(f"Missing coeff check code in {path}")
            if key not in blocks:
                if not pos[1]:
                    raise ValueError(f"No owner coeff block before alias in {path}")
                blocks[key] = pos
            elif restore and not pos[1]:
                struct.pack_into("<QQ", data, block._tab.Pos, *blocks[key])
                touched += 1
            elif pos != blocks[key]:
                raise ValueError(f"Coefficient reference mismatch in {path}: {pos} != {blocks[key]}")
            elif not restore:
                struct.pack_into("<QQ", data, block._tab.Pos, 0, 0)
                touched += 1
    with path.open("r+b") as f:
        f.seek(64)
        f.write(data)
    return touched


def _strip_net_from_bmodel_inplace(path: Path, drop_net_name: str = "vit") -> int:
    """Drop one `Net` entry from a FlatBuffer `Model.net` vector in-place.

    FlatBuffer vectors store `[uint32 len][uoffset_t rel_0]...[uoffset_t rel_{n-1}]`.
    Shifting slot `i+1` left by 4 bytes to slot `i` preserves its table target by
    writing `rel_{i+1} + 4`. Subsequent `model_tool --combine` re-serializes a clean
    FlatBuffer and garbage-collects the dropped net's binary payload automatically.
    """
    _, data, root, nets = _read_bmodel_header(path)
    drop_indices = [i for i, n in enumerate(nets) if n.Name().decode() == drop_net_name]
    if len(drop_indices) != 1:
        raise ValueError(
            f"Expected exactly 1 {drop_net_name!r} net to strip in {path}, found {len(drop_indices)}"
        )
    k = drop_indices[0]
    n_total = len(nets)

    # Locate Model.net vector (field vtable offset 12 in bmodel.fbs -> fb.Model.Net)
    vtable_off = root._tab.Offset(12)
    if vtable_off == 0:
        raise ValueError(f"Model.net vector missing in {path}")
    vec_data_pos = root._tab.Vector(vtable_off)
    vec_len_pos = vec_data_pos - 4
    stored_len = struct.unpack_from("<I", data, vec_len_pos)[0]
    if stored_len != n_total:
        raise ValueError(f"Vector length mismatch: {stored_len} != {n_total}")

    for i in range(k, n_total - 1):
        old_rel = struct.unpack_from("<I", data, vec_data_pos + 4 * (i + 1))[0]
        struct.pack_into("<I", data, vec_data_pos + 4 * i, old_rel + 4)
    struct.pack_into("<I", data, vec_data_pos + 4 * (n_total - 1), 0)
    struct.pack_into("<I", data, vec_len_pos, n_total - 1)

    with path.open("r+b") as f:
        f.seek(64)
        f.write(data)
    return n_total - 1


def replace_nets_in_bmodel(
    base_bmodel: Path,
    new_net_bmodels: Sequence[Path],
    out_bmodel: Path,
    *,
    drop_net_names: Sequence[str],
    work_dir: Path | None = None,
) -> None:
    """Incrementally replace selected subnets inside a multi-net BModel via `model_tool --combine`.

    Preserves every untouched subnet's command streams, weights, and shared-weight aliases with
    zero recompilation and zero coefficient duplication.
    """
    base_bmodel = Path(base_bmodel).resolve()
    out_bmodel = Path(out_bmodel).resolve()
    out_bmodel.parent.mkdir(parents=True, exist_ok=True)
    new_paths = [Path(p).resolve() for p in new_net_bmodels]
    if not new_paths:
        raise ValueError("new_net_bmodels must not be empty")

    tmp_parent = Path(work_dir) if work_dir is not None else out_bmodel.parent
    tmp_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_parent, prefix="replace_nets_") as td:
        tdir = Path(td)
        base_copy = tdir / "base_stripped.bmodel"
        shutil.copyfile(base_bmodel, base_copy)
        for name in drop_net_names:
            _strip_net_from_bmodel_inplace(base_copy, drop_net_name=name)
        _dedup_or_restore_coeff_refs(base_copy, restore=False)

        copied_new: list[Path] = []
        for idx, src in enumerate(new_paths):
            dst = tdir / f"new_{idx}.bmodel"
            shutil.copyfile(src, dst)
            copied_new.append(dst)

        if len(copied_new) == 1:
            merged_new = copied_new[0]
        else:
            merged_new = tdir / "new_merged.bmodel"
            subprocess.run(
                ["model_tool", "--combine", *map(str, copied_new), "-o", str(merged_new)],
                check=True,
            )
        _dedup_or_restore_coeff_refs(merged_new, restore=False)

        nvme_out = tdir / out_bmodel.name
        subprocess.run(
            ["model_tool", "--combine", str(base_copy), str(merged_new), "-o", str(nvme_out)],
            check=True,
        )
        _dedup_or_restore_coeff_refs(nvme_out, restore=True)
        shutil.copyfile(nvme_out, out_bmodel)


def replace_vit_in_bmodel(
    base_bmodel: Path,
    new_vit_bmodel: Path,
    out_bmodel: Path,
    *,
    net_name: str = "vit",
    expected_buckets: Sequence[int] | None = None,
    work_dir: Path | None = None,
) -> dict:
    """Incrementally replace ONLY `vit` inside an existing multi-net BModel via `model_tool --combine`.

    Leaves every other LLM subnet's command streams, weights, and shared-weight links
    100% untouched (zero recompilation, zero weight duplication).
    """
    verify_static_vit_bmodel(new_vit_bmodel, expected_buckets=expected_buckets, net_name=net_name)
    replace_nets_in_bmodel(
        base_bmodel,
        [new_vit_bmodel],
        out_bmodel,
        drop_net_names=[net_name],
        work_dir=work_dir,
    )
    return verify_replaced_bmodel(
        base_bmodel, out_bmodel, expected_buckets=expected_buckets, net_name=net_name
    )


def verify_replaced_lm_head_bmodel(
    old_bmodel: Path,
    new_bmodel: Path,
    *,
    lm_net_names: Sequence[str],
) -> dict:
    """Verify full-BModel static gate, 100% non-lm_head invariance, and shared BF16 lm_head coeff."""
    _, _, _, old_nets = _read_bmodel_header(Path(old_bmodel))
    _, _, _, new_nets = _read_bmodel_header(Path(new_bmodel))
    lm_set = set(lm_net_names)

    old_by = {n.Name().decode(): n for n in old_nets}
    new_by = {n.Name().decode(): n for n in new_nets}
    if set(old_by) != set(new_by):
        raise ValueError(
            f"Net inventory changed: missing={set(old_by) - set(new_by)}, extra={set(new_by) - set(old_by)}"
        )
    if not lm_set.issubset(new_by):
        raise ValueError(f"Missing expected lm_head nets: {sorted(lm_set - set(new_by))}")

    for name, net in new_by.items():
        for j in range(net.ParameterLength()):
            p = net.Parameter(j)
            if p.IsDynamic():
                raise ValueError(f"Replaced BModel contains dynamic subnet: {name}[{j}]")
            if p.CpuMemSize() != 0:
                raise ValueError(f"Replaced BModel has non-zero host/cpu mem: {name}[{j}]")

    untouched_checked = 0
    for name, onet in old_by.items():
        if name in lm_set:
            continue
        nnet = new_by[name]
        if onet.AddrMode() != nnet.AddrMode() or onet.ParameterLength() != nnet.ParameterLength():
            raise ValueError(f"Non-lm_head net {name} metadata changed")
        for j in range(onet.ParameterLength()):
            op, np_ = onet.Parameter(j), nnet.Parameter(j)
            if op.CoreNum() != np_.CoreNum() or op.IsDynamic() != np_.IsDynamic():
                raise ValueError(f"Non-lm_head net {name}[{j}] core/dynamic changed")
            ocm, ncm = op.CoeffMem(), np_.CoeffMem()
            if bool(ocm) != bool(ncm):
                raise ValueError(f"Non-lm_head net {name}[{j}] coeff_mem presence changed")
            if ocm:
                if (ocm.CheckCodeAsNumpy().tobytes() != ncm.CheckCodeAsNumpy().tobytes()
                        or int(ocm.BinaryCoeff().Size()) != int(ncm.BinaryCoeff().Size())):
                    raise ValueError(f"Non-lm_head net {name}[{j}] coeff_mem changed")
            if _stage_cmd_groups(op) != _stage_cmd_groups(np_):
                raise ValueError(f"Non-lm_head net {name}[{j}] cmd_groups changed")
        untouched_checked += 1

    coeff_ref = None
    lm_reports = {}
    for name in lm_net_names:
        net = new_by[name]
        if net.AddrMode() != 2 or net.ParameterLength() != 1:
            raise ValueError(f"{name}: expected addr_mode=2 and 1 stage, got {net.AddrMode()}/{net.ParameterLength()}")
        p = net.Parameter(0)
        if p.CoreNum() != 4 or p.IsDynamic() or p.CpuMemSize() != 0:
            raise ValueError(f"{name}: expected 4-core static zero-cpu stage")
        cm = p.CoeffMem()
        if not cm:
            raise ValueError(f"{name}: missing coeff_mem")
        bc = cm.BinaryCoeff()
        sig = (int(bc.Start()), int(bc.Size()), cm.CheckCodeAsNumpy().tobytes().hex())
        if coeff_ref is None:
            coeff_ref = sig
        elif sig != coeff_ref:
            raise ValueError(f"{name}: duplicated lm_head coeff_mem {sig} != {coeff_ref}")
        cg = _stage_cmd_groups(p)
        if len(cg) != 4 or len({g[0] for g in cg}) != 1:
            raise ValueError(f"{name}: asymmetric 4-core cmd_groups {cg}")
        lm_reports[name] = {
            "addr_mode": int(net.AddrMode()),
            "ctx_size": int(p.CtxSize()),
            "cmd_groups_per_core": [g[0] for g in cg],
            "bdc_per_core": [g[1] for g in cg],
            "gdma_per_core": [g[2] for g in cg],
        }

    assert coeff_ref is not None
    return {
        "network_count": len(new_by),
        "untouched_subnets_verified": untouched_checked,
        "dynamic_subnet_count": 0,
        "host_mem_bytes": 0,
        "lm_head_coeff_start": coeff_ref[0],
        "lm_head_coeff_size": coeff_ref[1],
        "lm_head_coeff_check_code": coeff_ref[2],
        "lm_head_nets": lm_reports,
        "old_size_bytes": Path(old_bmodel).stat().st_size,
        "new_size_bytes": Path(new_bmodel).stat().st_size,
        "delta_bytes": Path(new_bmodel).stat().st_size - Path(old_bmodel).stat().st_size,
    }


def verify_replaced_bmodel(
    old_bmodel: Path,
    new_bmodel: Path,
    *,
    expected_buckets: Sequence[int] | None = None,
    net_name: str = "vit",
) -> dict:
    """Verify full-BModel static gate and 100% non-vit LLM subnet invariance."""
    _, _, _, old_nets = _read_bmodel_header(Path(old_bmodel))
    _, _, _, new_nets = _read_bmodel_header(Path(new_bmodel))

    old_by = {n.Name().decode(): n for n in old_nets}
    new_by = {n.Name().decode(): n for n in new_nets}
    if set(old_by) != set(new_by):
        raise ValueError(
            f"Net inventory changed: missing={set(old_by) - set(new_by)}, extra={set(new_by) - set(old_by)}"
        )

    dynamic_nets = []
    cpu_mem_nets = []
    for name, net in new_by.items():
        for j in range(net.ParameterLength()):
            p = net.Parameter(j)
            if p.IsDynamic():
                dynamic_nets.append((name, j))
            if p.CpuMemSize() != 0:
                cpu_mem_nets.append((name, j, int(p.CpuMemSize())))
    if dynamic_nets:
        raise ValueError(f"Replaced BModel still contains dynamic subnets: {dynamic_nets[:5]}")
    if cpu_mem_nets:
        raise ValueError(f"Replaced BModel has non-zero host/cpu mem: {cpu_mem_nets[:5]}")

    # Verify every non-vit subnet preserved exact topology, coeff check_codes, and cmd_groups.
    llm_checked = 0
    for name, onet in old_by.items():
        if name == net_name:
            continue
        nnet = new_by[name]
        if onet.AddrMode() != nnet.AddrMode():
            raise ValueError(f"LLM net {name} addr_mode changed: {onet.AddrMode()} -> {nnet.AddrMode()}")
        if onet.ParameterLength() != nnet.ParameterLength():
            raise ValueError(f"LLM net {name} stage_num changed")
        for j in range(onet.ParameterLength()):
            op, np_ = onet.Parameter(j), nnet.Parameter(j)
            if op.CoreNum() != np_.CoreNum() or op.IsDynamic() != np_.IsDynamic():
                raise ValueError(f"LLM net {name} stage {j} core/dynamic changed")
            ocm, ncm = op.CoeffMem(), np_.CoeffMem()
            if bool(ocm) != bool(ncm):
                raise ValueError(f"LLM net {name} stage {j} coeff_mem presence changed")
            if ocm:
                if ocm.CheckCodeAsNumpy().tobytes() != ncm.CheckCodeAsNumpy().tobytes():
                    raise ValueError(f"LLM net {name} stage {j} coeff_mem check_code changed")
                if int(ocm.BinaryCoeff().Size()) != int(ncm.BinaryCoeff().Size()):
                    raise ValueError(f"LLM net {name} stage {j} coeff_mem size changed")
            if _stage_cmd_groups(op) != _stage_cmd_groups(np_):
                raise ValueError(f"LLM net {name} stage {j} cmd_groups changed")
        llm_checked += 1

    vit_report = verify_static_vit_bmodel(
        Path(new_bmodel), expected_buckets=expected_buckets, net_name=net_name
    )
    return {
        "network_count": len(new_by),
        "llm_subnets_verified_unchanged": llm_checked,
        "dynamic_subnet_count": 0,
        "host_mem_bytes": 0,
        "old_size_bytes": Path(old_bmodel).stat().st_size,
        "new_size_bytes": Path(new_bmodel).stat().st_size,
        "vit": vit_report,
    }
