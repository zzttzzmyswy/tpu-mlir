"""Qwen3.8-27B CV84X6 dense export with a shared LM head and one MTP layer.

The transformer ABI (qwen35_* networks) is shared with Qwen3.5 dense.
The manifest, MTP and verification graphs are local to Qwen3.8.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import struct
import json
import subprocess
from pathlib import Path

import numpy as np

if __package__:
    from . import Qwen3_5Fused4Core as dense
else:
    import Qwen3_5Fused4Core as dense


WINDOWS = (64, 256, 1024, 2304, 4352, 8448, 12544, 16640, 24832, 33024, 49408, 65792, 98560, 131072)
PREFILL = (4, 16, 64, 256, 512, 1024, 2048)
GDN = (4, 16, 64, 256, 512)
# Tiny causal FA launches leave 2-3 cores idle. Use explicit masks below L=256.
CAUSAL = tuple((q, k) for q, k in dense.DEFAULT_FA_CAUSAL_CONFIGS if q >= 256)


def windows(capacity: int) -> tuple[int, ...]:
    if not 1 <= capacity <= WINDOWS[-1]:
        raise ValueError("Capacity must fit the 128K static profile")
    return dense.stage_windows(capacity, WINDOWS)


def validate(cfg: dict) -> None:
    tc = cfg['text_config']
    expected = dict(hidden_size=5120, intermediate_size=17408, num_hidden_layers=64,
                    num_attention_heads=24, num_key_value_heads=4, head_dim=256,
                    linear_num_key_heads=16, linear_num_value_heads=48,
                    linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
                    vocab_size=248320, mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False)
    for key, value in expected.items():
        if tc.get(key) != value:
            raise ValueError(f'Qwen3.8-27B requires {key}={value}')
    if tc['layer_types'] != (['linear_attention'] * 3 + ['full_attention']) * 16:
        raise ValueError('Expected 16 groups of GDN/GDN/GDN/FA')
    quant = cfg.get('quantization_config', {})
    if quant.get('quant_method') == 'compressed-tensors':
        if quant.get('format') != 'pack-quantized':
            raise ValueError("compressed-tensors requires format='pack-quantized'")
        groups = quant.get('config_groups') or {}
        wcfg = (groups.get('group_0') or {}).get('weights') or {}
        for key, value in dict(num_bits=4, group_size=128, symmetric=True, type='int', strategy='group').items():
            if wcfg.get(key) != value:
                raise ValueError(f'compressed-tensors requires weights.{key}={value}')
    else:
        for key, value in dict(bits=4, group_size=128, sym=True, packing_format='auto_round:auto_gptq').items():
            if quant.get(key) != value:
                raise ValueError(f'AutoRound requires {key}={value}')


def shared_head_gain(main_weight, draft_weight):
    """Adjust the draft residual for the main head's zero-centered RMSNorm.

    The remaining RMS denominator is a positive scalar per row and hence
    irrelevant for greedy draft selection. The verifier always uses the
    unmodified main head, including its original final norm.
    """
    gain = 1.0 + main_weight
    if not np.all(np.isfinite(gain)) or np.any(gain == 0):
        raise ValueError("non-invertible LM head norm")
    return (1.0 + draft_weight) / gain


def validate_mtp_keys(keys):
    required = {'mtp.' + tag + '.weight' for tag in
                ['norm', 'pre_fc_norm_hidden', 'pre_fc_norm_embedding', 'fc']}
    for tag in ['input_layernorm', 'post_attention_layernorm', 'self_attn.k_norm', 'self_attn.q_norm']:
        required.add('mtp.layers.0.' + tag + '.weight')
    missing = sorted(required.difference(keys))
    for tag in ['mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj', 'self_attn.q_proj',
                'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj']:
        base = 'mtp.layers.0.' + tag
        has_bf16 = (base + '.weight') in keys
        has_gptq = all((base + '.' + s) in keys for s in ('qweight', 'scales', 'qzeros'))
        has_ct = all((base + '.' + s) in keys for s in ('weight_packed', 'weight_scale'))
        if not (has_bf16 or has_gptq or has_ct):
            missing.append(base + '.weight')
    if missing:
        raise ValueError(f'missing mtp parameters: {sorted(missing)}')


class _MtpLayer:
    """Map only the layer-zero projections to the common dense FA emitter."""
    def __init__(self, reader):
        self.reader = reader

    def _key(self, name):
        return name.replace('model.language_model.layers.0.', 'mtp.layers.0.')

    def exists(self, name):
        return self.reader.exists(self._key(name))

    def f32(self, name):
        return self.reader.f32(self._key(name))

    def pt(self, name):
        return self.reader.pt(self._key(name))


def mtp_pre_qtable_lines(meta: dict) -> list[str]:
    """Return BF16 quantize-table lines for `qwen38_mtp_pre` (`mt_fc` + any float linear ops)."""
    return ['mt_fc BF16\n', *dense.bf16_qtable_lines(meta, prequantized=True)]


_MTP_POST_BF16_KEYS = (
    'mtp.layers.0.self_attn.o_proj.weight',
    'mtp.layers.0.mlp.gate_proj.weight',
    'mtp.layers.0.mlp.up_proj.weight',
    'mtp.layers.0.mlp.down_proj.weight',
)
_MTP_POST_BF16_QTABLE = (
    'mtp.o_proj BF16\n',
    'mtp.mlp_gate BF16\n',
    'mtp.mlp_up BF16\n',
    'mtp.mlp_down BF16\n',
)


def mtp_post_is_bf16(keys) -> bool:
    """True when all four post-FA MTP linear layers are native float `.weight` tensors."""
    return all(k in keys for k in _MTP_POST_BF16_KEYS)


def mtp_post_qtable_lines(meta: dict, *, bf16_rt: bool = False) -> list[str]:
    """Return BF16 quantize-table lines for `qwen38_mtp_post`."""
    if bf16_rt:
        return list(_MTP_POST_BF16_QTABLE)
    return dense.bf16_qtable_lines(meta, prequantized=True)


def _deploy(folder, name, module, weights, qtable_lines=None):
    folder.mkdir(exist_ok=True, parents=True)
    (folder / (name + '.mlir')).write_text(module)
    if weights:
        np.savez(folder / 'w.npz', **weights)
    q_txt = None
    if qtable_lines:
        q_txt = folder / 'q.txt'
        q_txt.write_text(''.join(qtable_lines))
    dst = (folder.parent / (name + '.bmodel')).resolve()
    cmd = ['model_deploy.py', '--mlir', name + '.mlir', '--chip', 'bm1684x2',
           '--num_core', '4', '--quantize', 'W4BF16' if weights else 'BF16',
           '--quant_input', '--quant_output', '--model', str(dst)]
    if weights:
        cmd += ['--q_group_size', '128', '--q_symmetric']
    if q_txt is not None:
        cmd += ['--quantize_table', q_txt.name]
    subprocess.run(cmd, cwd=folder, check=True)
    for npz in folder.glob('*.npz'):
        npz.unlink()
    return dst


def build_aux(ckpt, out):
    """One-layer MTP and ordered recurrent updates for the four-lane verifier."""
    loc, _, top, importer, platform = dense._mlir_env()
    cfg = json.loads((ckpt / 'config.json').read_text())
    validate(cfg)
    r = dense.SafetensorsReader(ckpt)
    validate_mtp_keys(r.weight_map)
    mtp = _MtpLayer(r)
    eps = cfg['text_config']['rms_norm_eps']
    hidden = [1, 1, 5120]
    rot = [1, 1, 1, 64]
    q = [1, 1, 24, 256]
    kv = [1, 1, 4, 256]
    gate = [1, 1, 6144]
    parts = []
    # Same in-place state ABI as shift_head. Launch once per live row in
    # causal order, keeping individual state checkpoints for rollback.
    name = 'qwen38_verify_rec'
    inputs = [[1, 2048], [1, 2048], [1, 6144], [1, 1, 48], [1, 1, 48], [1, 48, 128, 128]]
    with importer(inputs, [[1, 1, 48, 128]], name, platform.LLM, ['F32'] * 6, weight_file='') as m:
        xs = [m.create_input_op(loc(n), i) for i, n in enumerate(['q', 'k', 'v', 'g', 'beta', 'rec'])]
        core = dense._emit_recurrent_gdn(m, *xs, 16, 48, 128, 128**-0.5, 'verify_rec')
        m.create_return_op([core])
        parts.append(_deploy(out / name, name, m.print_module(), {}))

    name = 'qwen38_mtp_pre'
    weights, meta = {}, {}
    dense.add_attn_pre_weights(weights, meta, mtp, 0, cfg)
    weights['mt_fc.weight'] = np.ascontiguousarray(r.f32('mtp.fc.weight'))
    pre_plat = platform.LLM_QUANTIZED if any(v[0] == 'w4' for v in meta.values()) else platform.LLM
    with importer([hidden, hidden, rot, rot], [hidden, q, kv, kv, gate], name,
                  pre_plat, ['F32'] * 4, weight_file='w.npz') as m:
        T, ip = m.get_tensor_type, m.insert_point
        xs = []
        for i, tag in enumerate(('embedding', 'hidden')):
            norm = f'mtp.pre_fc_norm_{tag}.weight'
            weights[norm] = 1 + r.f32(norm)
            xs.append(top.RMSNormOp(T(hidden), m.create_input_op(loc(tag), i),
                                    m.create_weight_op(norm, [5120]), eps=eps,
                                    loc=loc(tag + '_norm'), ip=ip).output)
        cat = top.ConcatOp(T([1, 1, 10240]), xs, axis=2, loc=loc('fc_cat'), ip=ip).output
        x = top.MatMulOp(T(hidden), cat, m.create_weight_op('mt_fc.weight', [5120, 10240]),
                         m.none_op, right_transpose=True, loc=loc('mt_fc'), ip=ip).output
        cos, sin = [m.create_input_op(loc(n), i) for i, n in enumerate(['cos', 'sin'], 2)]
        m.create_return_op([x, *dense.emit_attn_pre_L(m, 0, x, cos, sin, meta, cfg, 1)])
        parts.append(_deploy(out / name, name, m.print_module(), weights,
                             qtable_lines=mtp_pre_qtable_lines(meta)))

    name = 'qwen38_mtp_post'
    weights, meta = {}, {}
    use_bf16_rt = mtp_post_is_bf16(r.weight_map)
    if use_bf16_rt:
        # Row-major [N, K] with right_transpose=True avoids 2D strided GDMA on large BF16 MatMuls
        # (cuts qwen38_mtp_post from ~18.3 ms to ~2.3 ms at 130% DDR BW utilization).
        weights['mtp.o_proj.weight'] = np.ascontiguousarray(r.f32('mtp.layers.0.self_attn.o_proj.weight'))
        weights['mtp.post_ln.weight'] = 1 + r.f32('mtp.layers.0.post_attention_layernorm.weight')
        weights['mtp.mlp_gate.weight'] = np.ascontiguousarray(r.f32('mtp.layers.0.mlp.gate_proj.weight'))
        weights['mtp.mlp_up.weight'] = np.ascontiguousarray(r.f32('mtp.layers.0.mlp.up_proj.weight'))
        weights['mtp.mlp_down.weight'] = np.ascontiguousarray(r.f32('mtp.layers.0.mlp.down_proj.weight'))
        post_plat = platform.LLM
    else:
        dense.add_attn_post_weights(weights, meta, mtp, 0, cfg)
        post_plat = platform.LLM_QUANTIZED if any(v[0] == 'w4' for v in meta.values()) else platform.LLM
    weights['mtp.gain'] = shared_head_gain(r.f32('model.language_model.norm.weight'),
                                           r.f32('mtp.norm.weight')).reshape(hidden)
    weights['mtp.norm'] = 1 + r.f32('mtp.norm.weight')
    inter = [1, 1, int(cfg['text_config']['intermediate_size'])]
    with importer([hidden, gate, gate], [hidden, hidden], name, post_plat,
                  ['F32'] * 3, weight_file='w.npz') as m:
        T, ip = m.get_tensor_type, m.insert_point
        xs = [m.create_input_op(loc(n), i) for i, n in enumerate(['res', 'attn', 'gate'])]
        xs[2] = top.MulConstOp(T(gate), xs[2], const_val=1.0, loc=loc("gate_bf16"), ip=ip).output
        if use_bf16_rt:
            gsig = top.SigmoidOp(T(gate), xs[2], loc=loc('mtp.g_sig'), ip=ip).output
            fag = top.MulOp(T(gate), [xs[1], gsig], loc=loc('mtp.fag'), ip=ip).output
            o = top.MatMulOp(T(hidden), fag, m.create_weight_op('mtp.o_proj.weight', [5120, 6144]),
                             m.none_op, right_transpose=True, loc=loc('mtp.o_proj'), ip=ip).output
            res = top.AddOp(T(hidden), [xs[0], o], loc=loc('mtp.attn_add'), ip=ip).output
            ln = top.RMSNormOp(T(hidden), res, m.create_weight_op('mtp.post_ln.weight', [5120]),
                               eps=eps, loc=loc('mtp.post_ln'), ip=ip).output
            mg = top.MatMulOp(T(inter), ln, m.create_weight_op('mtp.mlp_gate.weight', [inter[-1], 5120]),
                              m.none_op, right_transpose=True, loc=loc('mtp.mlp_gate'), ip=ip).output
            mu = top.MatMulOp(T(inter), ln, m.create_weight_op('mtp.mlp_up.weight', [inter[-1], 5120]),
                              m.none_op, right_transpose=True, loc=loc('mtp.mlp_up'), ip=ip).output
            act = top.MulOp(T(inter), [top.SiLUOp(T(inter), mg, loc=loc('mtp.silu'), ip=ip).output, mu],
                            loc=loc('mtp.swiglu'), ip=ip).output
            md = top.MatMulOp(T(hidden), act, m.create_weight_op('mtp.mlp_down.weight', [5120, inter[-1]]),
                              m.none_op, right_transpose=True, loc=loc('mtp.mlp_down'), ip=ip).output
            x = top.AddOp(T(hidden), [res, md], loc=loc('mtp.mlp_add'), ip=ip).output
        else:
            x = dense.emit_attn_post_L(m, 0, *xs, meta, cfg, 1)
        for_head = top.MulOp(T(hidden), [x, m.create_weight_op('mtp.gain', hidden)],
                             loc=loc('for_head'), ip=ip).output
        next_hidden = top.RMSNormOp(T(hidden), x, m.create_weight_op('mtp.norm', [5120]),
                                    eps=eps, loc=loc('draft_hidden'), ip=ip).output
        m.create_return_op([for_head, next_hidden])
        parts.append(_deploy(out / name, name, m.print_module(), weights,
                             qtable_lines=mtp_post_qtable_lines(meta, bf16_rt=use_bf16_rt)))
    dest = out / 'qwen38_aux.bmodel'
    subprocess.run(['model_tool', '--combine', *map(str, parts), '-o', str(dest)], check=True)
    validate_aux_info(subprocess.check_output(["model_tool", "--info", str(dest)], text=True))
    return dest


def validate_aux_info(info):
    if "input: gate, [1, 1, 6144], bfloat16," not in info:
        raise ValueError("MTP gate must consume the BF16 tensor emitted by mtp_pre")


def manifest(cfg, lm='BF16'):
    validate(cfg)
    lm_up = lm.upper()
    if lm_up not in ('BF16', 'W8BF16', 'W4BF16') or 'vision_config' not in cfg:
        raise ValueError('Expected a BF16/W8/W4 LM head and a vision checkpoint')
    tag = 'bf16' if lm_up == 'BF16' else lm_up[:2].lower()
    name = f'qwen3.8-27b_vit_{tag}lm_seq131072_fused4.bmodel'
    configs = tuple((1, w) for w in WINDOWS) + dense.default_fa_mask_configs(WINDOWS)
    m = dense.build_manifest(cfg, name, WINDOWS[-1], WINDOWS, PREFILL, GDN,
                             fa_causal_configs=CAUSAL, fa_configs=configs, lm_head_quantize=lm_up)
    m.update(indexer='qwen38-dense-fused4', schema='qwen38-dense-fused4-v1',
             mtp_layers=1, mtp_seed_norm='mtp_norm.bin', verify_rows=[2, 3, 4], verify_projection_bucket=4,
             network_count=m['network_count'] + 3)
    return m


def checksums(folder):
    files = {}
    for path in sorted(folder.rglob('*')):
        if not path.is_file() or path.name in ('checksums.json', 'model.log'):
            continue
        sha, md5 = hashlib.sha256(), hashlib.md5()
        with path.open('rb') as f:
            for block in iter(lambda: f.read(8 << 20), b''):
                sha.update(block)
                md5.update(block)
        files[path.relative_to(folder).as_posix()] = dict(
            bytes=path.stat().st_size, sha256=sha.hexdigest(), md5=md5.hexdigest())
    (folder / 'checksums.json').write_text(json.dumps(files, indent=2) + '\n')


def validate_layout(info):
    # All networks (including static multi-bucket ViT) must be 4-core static addr mode 2.
    blocks = re.split(r'^net [0-9]+: ', info, flags=re.M)[1:]
    if not blocks or not re.search(r'^host mem size: 0 ', info, re.M):
        raise ValueError('Missing networks or nonzero CPU memory')
    for block in blocks:
        if set(re.findall(r'core num: ([0-9]+)', block)) != {'4'}:
            raise ValueError('All networks require four cores')
        if 'static' not in block.splitlines()[0] or not re.search(r'^addr mode: 2$', block, re.M):
            raise ValueError('All networks including vit require static address mode 2')


def combine(ckpt, folder, parts, lm):
    cfg = json.loads((ckpt / 'config.json').read_text())
    meta = manifest(cfg, lm)
    folder.mkdir(exist_ok=True, parents=True)
    model = folder / meta['model']
    subprocess.run(['model_tool', '--combine', *map(str, parts), '-o', str(model)], check=True)
    info = subprocess.check_output(['model_tool', '--info', str(model)], text=True)
    (folder / 'model.log').write_text(info)
    validate_aux_info(info)
    names = re.findall(r'^net \d+: \[([^]]+)\]', info, re.M)
    required = set(dense.expected_network_names(cfg)) | {
        'qwen38_verify_rec', 'qwen38_mtp_pre', 'qwen38_mtp_post'}
    if set(names) != required or len(names) != meta['network_count']:
        raise ValueError(f'Invalid network inventory: {set(names) ^ required}')
    validate_layout(info)
    # shift_tail emits the residual before final RMSNorm. The MTP head
    # consumes the normalized target state, including its per-channel gain.
    reader = dense.SafetensorsReader(ckpt)
    gain = 1 + reader.f32('model.language_model.norm.weight')
    gain.astype('<f4').tofile(folder / meta['mtp_seed_norm'])
    dense.copy_config_files(ckpt, folder)
    processor = ckpt / 'processor_config.json'
    if processor.is_file():
        shutil.copy2(processor, folder / 'config')
    (folder / 'model-manifest.json').write_text(json.dumps(meta, indent=2) + '\n')
    return model


def stage_name(name, index):
    """Map a stage-0 network to its peer. The FA blocks straddle two stages."""
    if not 1 <= index < 15:
        raise ValueError('Only middle stages 1..14 can reuse stage 0')
    if name == 'qwen35_shift_stage_0':
        return f'qwen35_shift_stage_{index}'
    match = re.fullmatch('qwen35_pf_L([3-7])_(pre|post)', name)
    if not match or name in ('qwen35_pf_L3_pre', 'qwen35_pf_L7_post'):
        raise ValueError(f'Unexpected network in stage 0: {name}')
    return f'qwen35_pf_L{int(match[1]) + 4 * index}_{match[2]}'


def _weight_layout(model, index):
    folder = model.parent / f'shift_stage_{index}' / 'w64'
    mlir = next(folder.glob('*_final.mlir')).read_text()
    locs = dict(re.findall(r'(#loc\d+)\s*=\s*loc\("([^"]+)"\)', mlir))
    layout = {}
    pattern = r'"top.Weight"\(\).*?->\s*tensor<([^,]+),\s*(\d+)\s*:\s*i64>\s*loc\((#loc\d+)\)'
    for shape, addr, label in re.findall(pattern, mlir):
        key = re.sub(r'^L(\d+)\.', lambda m: f'L{int(m[1]) - 4 * index:02d}.', locs[label])
        layout[key] = (shape, int(addr))
    if len(layout) != 72:
        raise ValueError('Unexpected W64 weight map, use the full compiler path')
    return layout


def _stage_header(stream):
    """Read BM1684X2 BModel v2.2 (1.30.2) using the FlatBuffers table API."""
    from flatbuffers.table import Table

    header = bytearray(stream.read(64))
    if len(header) != 64 or struct.unpack_from('<II', header) != (0xff55aaee, 64):
        raise ValueError('Invalid BModel header')
    length, binary = struct.unpack_from('<IQ', header, 8)
    if length > 64 << 20 or 64 + length + binary != Path(stream.name).stat().st_size:
        raise ValueError('Invalid BModel header lengths')
    buf = bytearray(stream.read(length))

    def vector(table, field):
        offset = table.Offset(field)
        return [Table(buf, table.Indirect(table.Vector(offset) + 4 * j))
                for j in range(table.VectorLen(offset))]

    # Model.net, Net.parameter, NetParameter.coeff_mem. Every profile
    # in the middle stage must reference exactly one shared Binary block.
    nets = vector(Table(buf, struct.unpack_from('<I', buf)[0]), 12)
    names, slots, codes = {}, set(), []
    for net in nets:
        pointer = net.Pos + net.Offset(4)
        names[net.String(pointer).decode()] = pointer
        for param in vector(net, 10):
            coeff = Table(buf, param.Indirect(param.Pos + param.Offset(12)))
            if coeff.VectorLen(coeff.Offset(6)) != 32:
                raise ValueError('Invalid compiler check code')
            codes.append(coeff.Vector(coeff.Offset(6)))
            slots.add(struct.unpack_from('<QQ', buf, coeff.Pos + coeff.Offset(8)))
    if len(slots) != 1 or len(names) != len(nets) or not codes:
        raise ValueError('Expected unique networks with one shared coefficient block')
    offset, size = slots.pop()
    if size != 811081728 or offset + size > binary:
        raise ValueError('Unknown coefficient layout, disable stage reuse')
    return header, buf, names, codes, offset, size


def bind_stage(template, source, index, output):
    """Optional fast build for 1.30.2 only. Compile W64 separately for each
    stage and compare the lowered weight map and command bytes before reuse.
    Preserve the per-stage compiler check code and all binary offsets.
    """
    with template.open('rb') as t, source.open('rb') as s:
        header, buf, names, codes, offset, size = _stage_header(t)
        _, raw, src_names, src_codes, start, length = _stage_header(s)
        if (len(names) != 9 or len(codes) != 70 or len(src_codes) != 1 or
                set(src_names) != {stage_name('qwen35_shift_stage_0', index)} or
                offset != start or size != length or
                _weight_layout(template, 0) != _weight_layout(source, index)):
            raise ValueError('Incompatible stage, disable stage reuse')
        t_base, s_base = t.tell(), s.tell()
        t.seek(t_base + offset + size)
        s.seek(s_base + start + size)
        commands = s.read()
        if not commands or commands != t.read(len(commands)):
            raise ValueError('W64 command streams differ, disable stage reuse')
        for code in codes:
            buf[code:code + 32] = raw[src_codes[0]:src_codes[0] + 32]
        for old, ptr in names.items():
            name = stage_name(old, index).encode()
            struct.pack_into('<I', buf, ptr, len(buf) - ptr)
            buf.extend(struct.pack('<I', len(name)) + name + b'\0')
            buf.extend(b'\0' * (-len(buf) % 4))
        buf.extend(b'\0' * (-(len(buf) + 64) % 4096))
        struct.pack_into('<I', header, 8, len(buf))
        t.seek(t_base)
        s.seek(s_base + start)
        sha = hashlib.sha256()
        with output.open('wb') as dst:
            dst.write(header)
            dst.write(buf)
            dst.write(t.read(offset))
            t.seek(size, 1)
            for pos in range(0, size, 8 << 20):
                data = s.read(min(size - pos, 8 << 20))
                sha.update(data)
                dst.write(data)
            shutil.copyfileobj(t, dst, 8 << 20)
        return dict(stage=index, coeff_size=size, payload_sha256=sha.hexdigest(),
                    command_bytes=len(commands), command_sha256=hashlib.sha256(commands).hexdigest(),
                    profiles=len(codes), checked_weight_slots=72)


def build(ckpt, work, folder, lm='BF16', reuse_stage_layout=False):
    """Export with the dense compiler, using a separate scratch path per component."""
    cfg = json.loads((ckpt / 'config.json').read_text())
    manifest(cfg, lm)
    validate_mtp_keys(dense.SafetensorsReader(ckpt).weight_map)
    folder.mkdir(parents=True, exist_ok=True)
    if work.resolve().is_relative_to(folder.resolve()):
        raise ValueError('Scratch files must be outside the delivery directory')
    dense.export_embed_bf16_bin(ckpt, folder / 'embed_bf16.bin')

    def scratch(tag):
        path = work / tag
        path.mkdir(parents=True, exist_ok=True)
        return path

    parts = [dense.build_shift_head(ckpt, scratch('head'), prefill_lens=PREFILL)]
    for i in range(15):
        fast = i > 0 and reuse_stage_layout
        stage = dense.build_shift_stage(i, ckpt, scratch(f'stage_{i}'),
                                        windows=(64,) if fast else WINDOWS,
                                        prefill_lens=() if fast else PREFILL)
        if fast:
            bound = scratch('bound') / stage.name
            print(bind_stage(parts[1], stage, i, bound), flush=True)
            stage = bound
        parts.append(stage)
    parts.extend([
        dense.build_shift_tail(ckpt, scratch('tail'), windows=WINDOWS, prefill_lens=PREFILL),
        dense.build_pf_gdn(ckpt, scratch('gdn'), lens=GDN),
        dense.build_pf_fa_causal(ckpt, scratch('causal'), configs=CAUSAL),
        dense.build_pf_fa(ckpt, scratch('q1'), configs=[(1, w) for w in WINDOWS]),
        dense.build_pf_fa(ckpt, scratch('fa'), configs=dense.default_fa_mask_configs(WINDOWS)),
        build_aux(ckpt, scratch('aux')),
        dense.build_vit(ckpt, scratch('vit')),
        dense.build_lm_head(ckpt, scratch('lm'), quantize=lm),
    ])
    model = combine(ckpt, folder, parts, lm)
    checksums(folder)
    return model


def batch_manifest(cfg, base):
    lm = str(base.get("lm_head_quantize", "bf16")).upper()
    if lm not in ("BF16", "W8BF16", "W4BF16") or base != manifest(cfg, lm):
        raise ValueError("Expected a matching single-row 153-network volume")
    # Head, 15 middle stages, tail and LM per width, plus one shared FA.
    return dict(base, decode_batches=[2, 4], network_count=base["network_count"] + 37)


def _rename_batch_graph(path):
    """Keep the dense lowering ABI. Change only Net.name, never command or weight data."""
    from flatbuffers.table import Table

    with path.open("r+b") as f:
        magic, header, size = struct.unpack("<III", f.read(12))
        if (magic, header) != (0xff55aaee, 64) or size > 64 << 20:
            raise ValueError("Invalid BModel header")
        f.seek(header)
        buf = f.read(size)
        root = Table(buf, struct.unpack_from("<I", buf)[0])
        nets = root.Offset(12)
        if root.VectorLen(nets) != 1 or not path.stem.startswith("qwen35_cb_"):
            raise ValueError("Expected one incremental graph")
        net = Table(buf, root.Indirect(root.Vector(nets)))
        ptr = net.Pos + net.Offset(4)
        if net.String(ptr) != path.stem.encode():
            raise ValueError("Unexpected graph name")
        f.seek(header + net.Indirect(ptr) + 4)
        f.write(b"qwen38")
    return path


def extend_decode(ckpt, work, folder, base, shift_build, workers=4):
    """Reuse addressed W64 maps from either the archived or full build."""
    from concurrent.futures import ProcessPoolExecutor

    cfg = json.loads((ckpt / "config.json").read_text())
    meta = batch_manifest(cfg, json.loads((base.parent / "model-manifest.json").read_text()))
    if base.name != meta["model"] or work.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Check base model and scratch directory")
    for directory in (work, folder):
        directory.mkdir(exist_ok=True, parents=True)
        if any(directory.iterdir()):
            raise ValueError(f"Expected an empty directory: {directory}")
    # The archive retained w64 but omitted the head's dec MLIR. Rebuild
    # just this single decode graph if needed, without prefill buckets.
    head = shift_build / "head" / "shift_head" / "dec"
    if list(head.glob("*_final.mlir")):
        shutil.copytree(head, work / "shift_head" / "dec", ignore=shutil.ignore_patterns("*.npz"))
    else:
        dense.build_shift_head(ckpt, work, prefill_lens=())
    for i in range(16):
        owner = "shift_tail" if i == 15 else f"shift_stage_{i}"
        parent = shift_build / ("tail" if i == 15 else f"s{i}")
        if not parent.exists():
            parent = shift_build / f"stage_{i}"
        # Dense remapping only reads the coefficient layout, independent of KV length.
        target = work / owner / "w256"
        target.mkdir(parents=True)
        mlir = next((parent / owner / "w64").glob("*_final.mlir"))
        shutil.copyfile(mlir, target / mlir.name)

    lm_q = str(meta.get("lm_head_quantize", "bf16")).upper()
    with ProcessPoolExecutor(workers) as pool:
        jobs = [pool.submit(dense.build_batch_stage, ckpt, work, i, b, work)
                for i in range(17) for b in meta["decode_batches"]]
        jobs.extend(pool.submit(dense.build_lm_head, ckpt, work, quantize=lm_q, batch=b)
                    for b in meta["decode_batches"])
        jobs.append(pool.submit(dense.build_pf_fa, ckpt, work,
                                configs=[(1, w) for w in WINDOWS], decode=True))
        graphs = [_rename_batch_graph(job.result()) for job in jobs]
    # model_tool opens inputs for update.
    tmp = work / "base.bmodel"
    shutil.copyfile(base, tmp)
    model = folder / base.name
    try:
        subprocess.run(["model_tool", "--combine", str(tmp), *map(str, graphs),
                        "-o", str(model)], check=True)
    finally:
        tmp.unlink(missing_ok=True)
    info = subprocess.check_output(["model_tool", "--info", str(model)], text=True)
    (work / "model.log").write_text(info)
    validate_layout(info)
    validate_aux_info(info)
    names = re.findall(r"^net \d+: \[([^]]+)\]", info, re.M)
    expected = set(dense.expected_network_names(cfg)) | {
        "qwen38_verify_rec", "qwen38_mtp_pre", "qwen38_mtp_post"}
    expected.update(p.stem.replace("qwen35_", "qwen38_") for p in graphs)
    if (len(names) != meta["network_count"] or set(names) != expected
            or model.stat().st_size > base.stat().st_size + (128 << 20)
            or re.search(r"input: gate, .*float32", info)):
        raise ValueError("Unexpected graph inventory, coefficient duplication or invalid gate type")
    shutil.copytree(base.parent / "config", folder / "config")
    for name in (meta["embed_file"], meta["mtp_seed_norm"]):
        shutil.copyfile(base.parent / name, folder / name)
    (folder / "model-manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    checksums(folder)
    return model


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--lm-head', choices=('BF16', 'W8BF16', 'W4BF16'), default='BF16')
    parser.add_argument('--reuse-stage-layout', action='store_true',
                        help='Use a fresh scratch directory and verified 1.30.2 middle-stage reuse')
    parser.add_argument('--extend_decode', type=Path, help='Original 153-network BModel')
    parser.add_argument('--shift_build', type=Path, help='Original shift build directory')
    parser.add_argument('-j', type=int, default=4)
    args = parser.parse_args()
    paths = (args.model_path.resolve(), args.work_dir.resolve(), args.out_dir.resolve())
    if args.extend_decode:
        if not args.shift_build:
            parser.error("--extend_decode requires --shift_build")
        print(extend_decode(*paths, args.extend_decode.resolve(), args.shift_build.resolve(), args.j))
    else:
        print(build(*paths, args.lm_head, args.reuse_stage_layout))
