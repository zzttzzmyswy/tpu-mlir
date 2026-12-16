"""Weight-free static Gated Delta Net used by the fused prefill graphs.

The volume ABI depends on the triangular mask bank and the chunk layout.
Keep those decisions independent of logical core count and model naming.
"""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

if __package__:
    from . import cv84x6 as cv
    from .cv84x6_graph import mlir_env, slice_tensor, text_config
else:
    import cv84x6 as cv
    from cv84x6_graph import mlir_env, slice_tensor, text_config


@dataclass(frozen=True)
class ChunkLayout:
    schur_threshold: int
    full_mask_bank: bool
    concat_group: int = 0

    def steps(self, length, chunk):
        """Return the full triangular solve depth and the materialized steps."""
        if chunk < 2 or chunk & (chunk - 1) or length <= 0 or length % chunk:
            raise ValueError(f"Invalid GDN length {length} and power-of-two chunk {chunk}")
        depth = chunk.bit_length() - 1
        return depth, depth - int(chunk >= self.schur_threshold)

    def mask_count(self, length, chunk):
        depth, stop = self.steps(length, chunk)
        return depth if self.full_mask_bank else stop


# Qwen3.5/3.6/3.8 omit the last mask when applying the Schur complement.
# Qwen4 and MiniCPM expose every mask in the graph ABI, including unused rows.
GDN32 = ChunkLayout(32, full_mask_bank=False, concat_group=8)
GDN64 = ChunkLayout(64, full_mask_bank=True)


def emit_chunk(
    m, q, k, v, g, beta, rec0, gdn_consts, L, kh=16, vh=32, d=128, C=32, prefix="gdn.", *, layout=GDN32
):
    """Build 3-D chunk recurrence, preserving the operation and reduction order.

    Use block-recursive inversion D' = D - (D @ L) @ D. Above the threshold
    directly apply the final Schur complement to [v_beta, kbg] and fuse
    [w_c; q_exp_c] @ S. Materialize S0 before splitting across head groups.
    """
    loc, StringAttr, top, _, _ = mlir_env()
    T, ip = m.get_tensor_type, m.insert_point
    if kh < 1 or vh < 1 or vh % kh:
        raise ValueError(f"Expected integral GDN head repetition, got {kh} -> {vh}")
    n_steps, stop_step = layout.steps(L, C)
    schur_apply_last = stop_step != n_steps
    N = L // C
    B = N * vh
    scale = 1.0 / math.sqrt(d)
    p = prefix
    w_tril_t, w_tril_inc, w_bm, w_eye = gdn_consts

    def l2norm(x, heads, tag, mult=1.0):
        sq = top.MulOp(T([1, L, heads, d]), [x, x], loc=loc(f"{p}{tag}_sq"), ip=ip).output
        sm = top.ReduceOp(
            T([1, L, heads, 1]),
            sq,
            axes=[3],
            keepdims=True,
            mode=StringAttr.get("ReduceSum"),
            loc=loc(f"{p}{tag}_sm"),
            ip=ip,
        ).output
        sm_e = top.AddConstOp(T([1, L, heads, 1]), sm, const_val=1e-6, loc=loc(f"{p}{tag}_eps"), ip=ip).output
        inv = top.RsqrtOp(T([1, L, heads, 1]), sm_e, loc=loc(f"{p}{tag}_rsq"), ip=ip).output
        if mult != 1.0:
            inv = top.MulConstOp(T([1, L, heads, 1]), inv, const_val=mult, loc=loc(f"{p}{tag}_sc"), ip=ip).output
        return top.MulOp(T([1, L, heads, d]), [x, inv], loc=loc(f"{p}{tag}_n"), ip=ip).output

    qn = l2norm(q, kh, "q", scale)
    kn = l2norm(k, kh, "k", 1.0)
    rep = vh // kh

    def perm_then_rep(x, tag):
        xr = top.ReshapeOp(T([N, C, kh, d]), x, shape=[N, C, kh, d], loc=loc(f"{p}{tag}_r"), ip=ip).output
        xp = top.PermuteOp(T([N, kh, C, d]), xr, order=[0, 2, 1, 3], loc=loc(f"{p}{tag}_p"), ip=ip).output
        if rep == 1:
            return top.ReshapeOp(T([B, C, d]), xp, shape=[B, C, d], loc=loc(f"{p}{tag}c"), ip=ip).output
        x5 = top.ReshapeOp(
            T([N, kh, 1, C * d]), xp, shape=[N, kh, 1, C * d], loc=loc(f"{p}{tag}_5"), ip=ip
        ).output
        xc = top.ConcatOp(T([N, kh, rep, C * d]), [x5] * rep, axis=2, loc=loc(f"{p}{tag}_c"), ip=ip).output
        return top.ReshapeOp(T([B, C, d]), xc, shape=[B, C, d], loc=loc(f"{p}{tag}c"), ip=ip).output

    qc = perm_then_rep(qn, "q")
    kc = perm_then_rep(kn, "k")
    vc4 = top.PermuteOp(
        T([N, vh, C, d]),
        top.ReshapeOp(T([N, C, vh, d]), v, shape=[N, C, vh, d], loc=loc(f"{p}vr"), ip=ip).output,
        order=[0, 2, 1, 3],
        loc=loc(f"{p}vc4"),
        ip=ip,
    ).output
    vc = top.ReshapeOp(T([B, C, d]), vc4, shape=[B, C, d], loc=loc(f"{p}vc"), ip=ip).output
    gc = top.PermuteOp(
        T([N, vh, C]),
        top.ReshapeOp(T([N, C, vh]), g, shape=[N, C, vh], loc=loc(f"{p}gr"), ip=ip).output,
        order=[0, 2, 1],
        loc=loc(f"{p}gc"),
        ip=ip,
    ).output
    bc = top.PermuteOp(
        T([N, vh, C]),
        top.ReshapeOp(T([N, C, vh]), beta, shape=[N, C, vh], loc=loc(f"{p}br"), ip=ip).output,
        order=[0, 2, 1],
        loc=loc(f"{p}bc"),
        ip=ip,
    ).output

    gc_2d = top.ReshapeOp(T([B, C]), gc, shape=[B, C], loc=loc(f"{p}gc2"), ip=ip).output
    gcum_2d = top.MatMulOp(T([B, C]), gc_2d, w_tril_t, m.none_op, loc=loc(f"{p}gcum_mm"), ip=ip).output

    bc_e = top.ReshapeOp(T([B, C, 1]), bc, shape=[B, C, 1], loc=loc(f"{p}bc4"), ip=ip).output
    k_beta = top.MulOp(T([B, C, d]), [kc, bc_e], loc=loc(f"{p}kb"), ip=ip).output
    v_beta = top.MulOp(T([B, C, d]), [vc, bc_e], loc=loc(f"{p}vb"), ip=ip).output

    gi = top.ReshapeOp(T([B, C, 1]), gcum_2d, shape=[B, C, 1], loc=loc(f"{p}gi"), ip=ip).output
    gj = top.ReshapeOp(T([B, 1, C]), gcum_2d, shape=[B, 1, C], loc=loc(f"{p}gj"), ip=ip).output
    w_tril_inc_s = top.ReshapeOp(T([1, C, C]), w_tril_inc, shape=[1, C, C], loc=loc(f"{p}wtis"), ip=ip).output
    w_eye_s = top.ReshapeOp(T([1, C, C]), w_eye, shape=[1, C, C], loc=loc(f"{p}weys"), ip=ip).output

    gdiff = top.SubOp(T([B, C, C]), [gi, gj], loc=loc(f"{p}gdiff"), ip=ip).output
    gdiff_inc = top.MulOp(T([B, C, C]), [gdiff, w_tril_inc_s], loc=loc(f"{p}gd_inc"), ip=ip).output
    exp_inc = top.ExpOp(T([B, C, C]), gdiff_inc, loc=loc(f"{p}exp_inc"), ip=ip).output
    dec_inc = top.MulOp(T([B, C, C]), [exp_inc, w_tril_inc_s], loc=loc(f"{p}dec_inc"), ip=ip).output

    kk = top.MatMulOp(T([B, C, C]), k_beta, kc, m.none_op, right_transpose=True, loc=loc(f"{p}kk"), ip=ip).output
    kk_exp = top.MulOp(T([B, C, C]), [kk, exp_inc], loc=loc(f"{p}kkd"), ip=ip).output
    qk = top.MatMulOp(T([B, C, C]), qc, kc, m.none_op, right_transpose=True, loc=loc(f"{p}qk"), ip=ip).output
    attn_intra = top.MulOp(T([B, C, C]), [qk, dec_inc], loc=loc(f"{p}aint"), ip=ip).output

    m0 = top.ReshapeOp(
        T([1, C, C]),
        slice_tensor(m, top, loc, [1, 1, C, C], w_bm, [0, 0, 0, 0], [1, 1, C, C], f"{p}bm0"),
        shape=[1, C, C],
        loc=loc(f"{p}bm0r"),
        ip=ip,
    ).output
    l0 = top.MulOp(T([B, C, C]), [kk_exp, m0], loc=loc(f"{p}L0"), ip=ip).output
    A = top.SubOp(T([B, C, C]), [w_eye_s, l0], loc=loc(f"{p}D1"), ip=ip).output
    for s in range(1, stop_step):
        ms = top.ReshapeOp(
            T([1, C, C]),
            slice_tensor(m, top, loc, [1, 1, C, C], w_bm, [s, 0, 0, 0], [s + 1, 1, C, C], f"{p}bm{s}"),
            shape=[1, C, C],
            loc=loc(f"{p}bm{s}r"),
            ip=ip,
        ).output
        ls = top.MulOp(T([B, C, C]), [kk_exp, ms], loc=loc(f"{p}L{s}"), ip=ip).output
        al = top.MatMulOp(T([B, C, C]), A, ls, m.none_op, loc=loc(f"{p}AL{s}"), ip=ip).output
        ala = top.MatMulOp(T([B, C, C]), al, A, m.none_op, loc=loc(f"{p}ALA{s}"), ip=ip).output
        A = top.SubOp(T([B, C, C]), [A, ala], loc=loc(f"{p}D{s + 1}"), ip=ip).output

    exp_g = top.ExpOp(T([B, C, 1]), gi, loc=loc(f"{p}expg"), ip=ip).output
    kbg = top.MulOp(T([B, C, d]), [k_beta, exp_g], loc=loc(f"{p}kbg"), ip=ip).output
    X = top.ConcatOp(T([B, C, 2 * d]), [v_beta, kbg], axis=2, loc=loc(f"{p}X"), ip=ip).output
    if schur_apply_last:
        H = C // 2
        B0 = slice_tensor(m, top, loc, [B, H, H], A, [0, 0, 0], [B, H, H], f"{p}B0")
        B1 = slice_tensor(m, top, loc, [B, H, H], A, [0, H, H], [B, C, C], f"{p}B1")
        Cb = slice_tensor(m, top, loc, [B, H, H], kk_exp, [0, H, 0], [B, C, H], f"{p}Cb")
        X0 = slice_tensor(m, top, loc, [B, H, 2 * d], X, [0, 0, 0], [B, H, 2 * d], f"{p}X0")
        X1 = slice_tensor(m, top, loc, [B, H, 2 * d], X, [0, H, 0], [B, C, 2 * d], f"{p}X1")
        Y0 = top.MatMulOp(T([B, H, 2 * d]), B0, X0, m.none_op, loc=loc(f"{p}Y0"), ip=ip).output
        CY0 = top.MatMulOp(T([B, H, 2 * d]), Cb, Y0, m.none_op, loc=loc(f"{p}CY0"), ip=ip).output
        X1m = top.SubOp(T([B, H, 2 * d]), [X1, CY0], loc=loc(f"{p}X1m"), ip=ip).output
        Y1 = top.MatMulOp(T([B, H, 2 * d]), B1, X1m, m.none_op, loc=loc(f"{p}Y1"), ip=ip).output
        uw = top.ConcatOp(T([B, C, 2 * d]), [Y0, Y1], axis=1, loc=loc(f"{p}uw"), ip=ip).output
    else:
        uw = top.MatMulOp(T([B, C, 2 * d]), A, X, m.none_op, loc=loc(f"{p}uw"), ip=ip).output
    u = slice_tensor(m, top, loc, [B, C, d], uw, [0, 0, 0], [B, C, d], f"{p}u")
    w = slice_tensor(m, top, loc, [B, C, d], uw, [0, 0, d], [B, C, 2 * d], f"{p}w")

    q_exp = top.MulOp(T([B, C, d]), [qc, exp_g], loc=loc(f"{p}qexp"), ip=ip).output
    g_last = slice_tensor(m, top, loc, [B, 1, 1], gi, [0, C - 1, 0], [B, C, 1], f"{p}glast")
    g_last_exp = top.ExpOp(T([B, 1, 1]), g_last, loc=loc(f"{p}glexp"), ip=ip).output
    k_dec_s = top.ExpOp(
        T([B, C, 1]),
        top.SubOp(T([B, C, 1]), [g_last, gi], loc=loc(f"{p}glsub"), ip=ip).output,
        loc=loc(f"{p}kds"),
        ip=ip,
    ).output
    k_dec = top.MulOp(T([B, C, d]), [kc, k_dec_s], loc=loc(f"{p}kdec"), ip=ip).output
    k_dec_t = top.PermuteOp(T([B, d, C]), k_dec, order=[0, 2, 1], loc=loc(f"{p}kdect"), ip=ip).output

    u4 = top.ReshapeOp(T([N, vh, C, d]), u, shape=[N, vh, C, d], loc=loc(f"{p}u4"), ip=ip).output
    w4 = top.ReshapeOp(T([N, vh, C, d]), w, shape=[N, vh, C, d], loc=loc(f"{p}w4"), ip=ip).output
    qe4 = top.ReshapeOp(T([N, vh, C, d]), q_exp, shape=[N, vh, C, d], loc=loc(f"{p}qe4"), ip=ip).output
    ai4 = top.ReshapeOp(T([N, vh, C, C]), attn_intra, shape=[N, vh, C, C], loc=loc(f"{p}ai4"), ip=ip).output
    kdt4 = top.ReshapeOp(T([N, vh, d, C]), k_dec_t, shape=[N, vh, d, C], loc=loc(f"{p}kdect4"), ip=ip).output
    gl4 = top.ReshapeOp(T([N, vh, 1, 1]), g_last_exp, shape=[N, vh, 1, 1], loc=loc(f"{p}gl4"), ip=ip).output

    # Materialize 3D S so canonicalizer cannot fold rec0 back to 4D [1, vh, d, d]
    S = top.MulConstOp(
        T([vh, d, d]),
        top.ReshapeOp(T([vh, d, d]), rec0, shape=[vh, d, d], loc=loc(f"{p}S0"), ip=ip).output,
        const_val=1.0,
        loc=loc(f"{p}S0m"),
        ip=ip,
    ).output
    out_chunks = []
    for c in range(N):
        u_c = top.ReshapeOp(
            T([vh, C, d]),
            slice_tensor(m, top, loc, [1, vh, C, d], u4, [c, 0, 0, 0], [c + 1, vh, C, d], f"{p}us{c}"),
            shape=[vh, C, d],
            loc=loc(f"{p}ur{c}"),
            ip=ip,
        ).output
        w_c = top.ReshapeOp(
            T([vh, C, d]),
            slice_tensor(m, top, loc, [1, vh, C, d], w4, [c, 0, 0, 0], [c + 1, vh, C, d], f"{p}ws{c}"),
            shape=[vh, C, d],
            loc=loc(f"{p}wr{c}"),
            ip=ip,
        ).output
        qe_c = top.ReshapeOp(
            T([vh, C, d]),
            slice_tensor(m, top, loc, [1, vh, C, d], qe4, [c, 0, 0, 0], [c + 1, vh, C, d], f"{p}qs{c}"),
            shape=[vh, C, d],
            loc=loc(f"{p}qr{c}"),
            ip=ip,
        ).output
        ai_c = top.ReshapeOp(
            T([vh, C, C]),
            slice_tensor(m, top, loc, [1, vh, C, C], ai4, [c, 0, 0, 0], [c + 1, vh, C, C], f"{p}as{c}"),
            shape=[vh, C, C],
            loc=loc(f"{p}ar{c}"),
            ip=ip,
        ).output
        kdt_c = top.ReshapeOp(
            T([vh, d, C]),
            slice_tensor(m, top, loc, [1, vh, d, C], kdt4, [c, 0, 0, 0], [c + 1, vh, d, C], f"{p}ks{c}"),
            shape=[vh, d, C],
            loc=loc(f"{p}kr{c}"),
            ip=ip,
        ).output
        gl_c = top.ReshapeOp(
            T([vh, 1, 1]),
            slice_tensor(m, top, loc, [1, vh, 1, 1], gl4, [c, 0, 0, 0], [c + 1, vh, 1, 1], f"{p}gs{c}"),
            shape=[vh, 1, 1],
            loc=loc(f"{p}gr{c}"),
            ip=ip,
        ).output

        wq_c = top.ConcatOp(T([vh, 2 * C, d]), [w_c, qe_c], axis=1, loc=loc(f"{p}wqc{c}"), ip=ip).output
        wqS = top.MatMulOp(T([vh, 2 * C, d]), wq_c, S, m.none_op, loc=loc(f"{p}wqS{c}"), ip=ip).output
        ws = slice_tensor(m, top, loc, [vh, C, d], wqS, [0, 0, 0], [vh, C, d], f"{p}wS{c}")
        o_inter = slice_tensor(m, top, loc, [vh, C, d], wqS, [0, C, 0], [vh, 2 * C, d], f"{p}oi{c}")
        v_new = top.SubOp(T([vh, C, d]), [u_c, ws], loc=loc(f"{p}vn{c}"), ip=ip).output
        o_intra = top.MatMulOp(T([vh, C, d]), ai_c, v_new, m.none_op, loc=loc(f"{p}oa{c}"), ip=ip).output
        o_c = top.AddOp(T([vh, C, d]), [o_inter, o_intra], loc=loc(f"{p}oc{c}"), ip=ip).output
        out_chunks.append(
            top.ReshapeOp(T([1, vh, C, d]), o_c, shape=[1, vh, C, d], loc=loc(f"{p}or{c}"), ip=ip).output
        )

        kv_upd = top.MatMulOp(T([vh, d, d]), kdt_c, v_new, m.none_op, loc=loc(f"{p}kvu{c}"), ip=ip).output
        S_dec = top.MulOp(T([vh, d, d]), [S, gl_c], loc=loc(f"{p}Sd{c}"), ip=ip).output
        sn_name = f"{p}Sn_last" if c == N - 1 else f"{p}Sn{c}"
        S = top.AddOp(T([vh, d, d]), [S_dec, kv_upd], loc=loc(sn_name), ip=ip).output

    if N == 1:
        out_r = top.PermuteOp(
            T([1, L, vh, d]), out_chunks[0], order=[0, 2, 1, 3], loc=loc(f"{p}or_out"), ip=ip
        ).output
    else:
        # Tree-concat in groups of <= 8 chunks to stay safely within tpu-mlir ConcatOp fan-in limits
        if not layout.concat_group or N <= layout.concat_group:
            out_4d = top.ConcatOp(T([N, vh, C, d]), out_chunks, axis=0, loc=loc(f"{p}ocat"), ip=ip).output
        else:
            groups = []
            for gi in range(0, N, layout.concat_group):
                grp = out_chunks[gi : gi + layout.concat_group]
                if len(grp) == 1:
                    groups.append(grp[0])
                else:
                    groups.append(
                        top.ConcatOp(
                            T([len(grp), vh, C, d]),
                            grp,
                            axis=0,
                            loc=loc(f"{p}ocat_g{gi // layout.concat_group}"),
                            ip=ip,
                        ).output
                    )
            out_4d = top.ConcatOp(T([N, vh, C, d]), groups, axis=0, loc=loc(f"{p}ocat"), ip=ip).output
        out_p = top.PermuteOp(T([N, C, vh, d]), out_4d, order=[0, 2, 1, 3], loc=loc(f"{p}op"), ip=ip).output
        out_r = top.ReshapeOp(T([1, L, vh, d]), out_p, shape=[1, L, vh, d], loc=loc(f"{p}or_out"), ip=ip).output
    S_out = top.ReshapeOp(T([1, vh, d, d]), S, shape=[1, vh, d, d], loc=loc(f"{p}Sout"), ip=ip).output
    return out_r, S_out


def build_prefill(
    ckpt, out_dir, name, lens, chip, only_mlir, *, layout, chunk_size, quantization, keep_parts=False
):
    """Build one weight-free GDN network with a static stage per length."""
    final = Path(out_dir) / f"{name}.bmodel"
    if not only_mlir and final.exists():
        return final
    loc, _, _, importer, platform = mlir_env()
    tc = text_config(json.loads((Path(ckpt) / "config.json").read_text()))
    kh, vh, hd = (
        int(tc[key]) for key in ("linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim")
    )
    root = Path(out_dir) / "pf_gdn"
    parts, mlirs = [], []
    for length in lens:
        length = int(length)
        chunk = min(length, int(chunk_size))
        masks = layout.mask_count(length, chunk)
        sub = root / f"n{length}"
        sub.mkdir(parents=True, exist_ok=True)
        inputs = [
            [1, length, kh, hd],
            [1, length, kh, hd],
            [1, length, vh, hd],
            [1, length, vh],
            [1, length, vh],
            [1, vh, hd, hd],
            [chunk, chunk],
            [1, 1, chunk, chunk],
            [masks, 1, chunk, chunk],
            [1, 1, chunk, chunk],
        ]
        outputs = [[1, length, vh, hd], [1, vh, hd, hd]]
        path = sub / f"{name}.mlir"
        with importer(inputs, outputs, name, platform.LLM, ["F32"] * 10, weight_file="") as m:
            operands = ["q", "k", "v", "g", "beta", "r0", "tril_t", "tril_inc", "block_masks", "eye"]
            xs = [m.create_input_op(loc(tag), i) for i, tag in enumerate(operands)]
            result = emit_chunk(m, *xs[:6], xs[6:], length, kh, vh, hd, C=chunk, layout=layout)
            m.create_return_op(list(result))
            path.write_text(m.print_module())
            mlirs.append(path)
        if only_mlir:
            continue
        part = sub / f"{name}.bmodel"
        subprocess.run(
            [
                "model_deploy.py",
                "--mlir",
                path.name,
                "--chip",
                cv.resolve_chip(chip),
                "--num_core",
                str(cv.num_core()),
                "--quantize",
                *quantization,
                "--quant_input",
                "--quant_output",
                "--model",
                str(part.resolve()),
            ],
            cwd=sub,
            check=True,
        )
        parts.append(part)
    if only_mlir:
        return mlirs
    subprocess.run(["model_tool", "--combine", *parts, "-o", final], check=True)
    if not keep_parts:
        for path in parts:
            path.unlink(missing_ok=True)
    return final
