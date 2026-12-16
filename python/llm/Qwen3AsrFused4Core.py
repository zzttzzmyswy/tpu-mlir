# Copyright (C) 2026 Sophgo Technologies Inc. All rights reserved.
# SPDX-License-Identifier: BSD-2-Clause
"""Qwen3-ASR 0.6B/1.7B, static BM1684X2 export.

Run this file directly in the TPU-MLIR environment. Use a local scratch
filesystem for --work. Only the finished single BModel is needed at runtime.
"""
import argparse
import json
import re
from collections import Counter
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

if __package__:
    from . import cv84x6 as cv
else:
    import cv84x6 as cv

AUDIO = (5, 10, 20, 30, 38)
PREFILL = (96, 160, 288, 512)
WINDOWS = (256, 512, 768, 1024)


def groups(layers):
    # A grouped decode needs 4 inputs + 1 output and 4 IO tags per layer.
    return [range(i, min(i + 3, layers)) for i in range(0, layers, 3)]


def conv_shapes(channels):
    return [[4, 1, 128, 100]], [[1, 52, channels]]


def audio_shapes(seconds, channels, hidden):
    n = seconds * 13
    return [[1, n, channels], [1, 1, n, n]], [[1, n, hidden]]


def text_shapes(hidden, count, length, window):
    if not 1 <= count <= 3 or length < 1 or (window and length != 1):
        raise ValueError("invalid ASR group or sequence size")
    x = [1, length, hidden]
    inputs = [x, [1, length, 1, 128], [1, length, 1, 128],
              [1, 1, length, length + window]]
    if window:
        inputs += [[1, window, 8, 128]] * (2 * count)
    return inputs, [x] + [[1, length, 8, 128]] * (2 * count)


def positions(channels):
    # Same sinusoid for each 100-frame convolution chunk.
    scale = np.exp(-np.log(10000.) * np.arange(channels // 2) / (channels // 2 - 1))
    a = np.arange(13)[:, None] * scale
    return np.concatenate([np.sin(a), np.cos(a)], axis=-1)[None].astype(np.float32)


def helpers():
    if __package__:
        from . import Qwen3_5Fused4Core as ops
    else:
        import Qwen3_5Fused4Core as ops
    return ops


class Graph:
    """Emit Top ops and collect the weights in a fixed order across stages."""

    def __init__(self, importer, reader):
        self.m = importer
        self.r = reader
        self.loc, self.string, self.top, _, _ = helpers()._mlir_env()
        self.weights = {}
        self.ip = importer.insert_point
        self.T = importer.get_tensor_type

    def weight(self, key, data):
        self.weights[key] = np.ascontiguousarray(data, dtype=np.float32)
        return self.m.create_weight_op(key, list(data.shape))

    def op(self, typ, key, shape, *args, **attrs):
        return getattr(self.top, typ + 'Op')(self.T(shape), *args, loc=self.loc(key),
                                             ip=self.ip, **attrs).output

    def linear(self, x, path, bias=False, *, right_transpose=False):
        raw = self.r.f32(path + '.weight')
        out_dim, in_dim = raw.shape
        w = np.ascontiguousarray(raw if right_transpose else raw.T)
        shape = list(x.type.shape)[:-1] + [out_dim]
        wt = self.weight(path + '.weight', w)
        b = self.m.none_op
        if bias:
            b = self.weight(path + '.bias', self.r.f32(path + '.bias').reshape(1, 1, -1))
        length = x.type.shape[1]
        if right_transpose and len(x.type.shape) == 3 and length * in_dim > 1048576:
            # Chunk along sequence axis so M_chunk * K <= 1,048,576, avoiding the
            # tpu-mlir 1.30.2-38 multi-core BF16 right_transpose K-tiling assert.
            # Cloned weight ops are deduplicated before --address-assign for 0 extra coeff.
            chunk_l = max(1, 1048576 // in_dim)
            parts = []
            for idx, start in enumerate(range(0, length, chunk_l)):
                end = min(length, start + chunk_l)
                cl = end - start
                xs = helpers()._sl(self.m, self.top, self.loc, [1, cl, in_dim], x,
                                   [0, start, 0], [1, end, in_dim], f'{path}_s{idx}')
                sub = path if idx == 0 else f'{path}_c{idx}'
                parts.append(self.op('MatMul', sub, [1, cl, out_dim], xs, wt, b,
                                     right_transpose=True, do_relu=False))
            return self.op('Concat', f'{path}_cat', shape, parts, axis=1)
        return self.op('MatMul', path, shape, x, wt, b, right_transpose=right_transpose, do_relu=False)

    def norm(self, x, path, eps=None):
        shape = list(x.type.shape)
        w = self.r.f32(path + '.weight')
        if eps is not None:
            return self.op('RMSNorm', path, shape, x, self.weight(path + '.weight', w), eps=eps)
        return self.op('LayerNorm', path, shape, x,
                       self.weight(path + '.weight', w.reshape(1, 1, -1)),
                       self.weight(path + '.bias', self.r.f32(path + '.bias').reshape(1, 1, -1)),
                       normalized_shape=[shape[-1]], axis=2, eps=1.e-5)

    def attention(self, name, q, k, v, mask):
        _, length, heads, dim = q.type.shape
        return self.op('FAttention', name, [1, length, heads * dim], q, k, v, mask, self.m.none_op,
                       scale=dim**-0.5, batch=1, q_head=heads, kv_head=k.type.shape[2], dim=dim,
                       mq=length, mk=k.type.shape[1], keep_dims=False, mask_size=0)

    def conv(self, cfg, x):
        n, _, h, w = x.type.shape
        d = cfg['d_model']
        channels = cfg['downsample_hidden_size']
        base = 'thinker.audio_tower.'
        for i in range(1, 4):
            p = base + f'conv2d{i}'
            h, w = (h + 1) // 2, (w + 1) // 2
            shape = [n, channels, h, w]
            x = self.op('Conv', p, shape, x,
                        self.weight(p + '.weight', self.r.f32(p + '.weight')),
                        self.weight(p + '.bias', self.r.f32(p + '.bias')),
                        kernel_shape=[3, 3], strides=[2, 2], dilations=[1, 1], pads=[1]*4)
            x = self.op('GELU', p + '.act', shape, x)
        x = self.op('Permute', 'conv_permute', [n, w, channels, h], x, order=[0, 3, 1, 2])
        x = self.op('Reshape', 'conv_view', [n, w, channels * h], x)
        x = self.linear(x, base + 'conv_out')
        x = self.op('Add', 'add_pos', [n, w, d], [x, self.weight('pos', positions(d))])
        return [self.op('Reshape', 'sequence', [1, n*w, d], x)]

    def audio(self, cfg, x, mask):
        d, heads = cfg['d_model'], cfg['encoder_attention_heads']
        base = 'thinker.audio_tower.'
        # Match the CPU Transformers SDPA path. Convolutions are independent
        # per second, attention spans valid tokens of the whole segment.
        shape = list(x.type.shape)
        for i in range(cfg['encoder_layers']):
            p = base + f'layers.{i}.'
            y = self.norm(x, p + 'self_attn_layer_norm')
            qkv = []
            for name in 'qkv':
                z = self.linear(y, p + 'self_attn.' + name + '_proj', True)
                qkv.append(self.op('Reshape', p + name, [1, shape[1], heads, d//heads], z))
            y = self.attention(p + 'fa', *qkv, mask)
            y = self.linear(y, p + 'self_attn.out_proj', True)
            x = self.op('Add', p + 'res', shape, [x, y])
            y = self.linear(self.norm(x, p + 'final_layer_norm'), p + 'fc1', True)
            y = self.op('GELU', p + 'act', list(y.type.shape), y)
            x = self.op('Add', p + 'out', shape, [x, self.linear(y, p + 'fc2', True)])
        x = self.linear(self.norm(x, base + 'ln_post'), base + 'proj1', True)
        x = self.op('GELU', 'proj_act', shape, x)
        return [self.linear(x, base + 'proj2', True)]

    def text(self, cfg, layers, x, cos, sin, mask, *history, right_transpose=False):
        length = x.type.shape[1]
        eps = cfg['rms_norm_eps']
        outputs = []
        for i, layer in enumerate(layers):
            base = f'thinker.model.layers.{layer}.'
            z = self.norm(x, base + 'input_layernorm', eps)
            attn = base + 'self_attn.'
            qkv = []
            for key, heads in zip('qkv', (16, 8, 8)):
                t = self.linear(z, attn + key + '_proj', right_transpose=right_transpose)
                t = self.op('Reshape', attn + key, [1, length, heads, 128], t)
                if key != 'v':
                    t = self.norm(t, attn + key + '_norm', eps)
                    t = helpers().emit_rope_explicit_L(self.m, attn + key, t, cos, sin,
                                                       length, heads, 128)
                qkv.append(t)
            q, k, v = qkv
            outputs.extend([k, v])
            if history:
                kv = history[i*2:i*2+2]
                shape = [1, kv[0].type.shape[1] + 1, 8, 128]
                k = self.op('Concat', attn + 'keys', shape, [kv[0], k], axis=1)
                v = self.op('Concat', attn + 'values', shape, [kv[1], v], axis=1)
            a = self.attention(attn + 'fa', q, k, v, mask)
            a = self.linear(a, attn + 'o_proj', right_transpose=right_transpose)
            shape = list(x.type.shape)
            x = self.op('Add', base + 'res', shape, [x, a])
            z = self.norm(x, base + 'post_attention_layernorm', eps)
            p = base + 'mlp.'
            gate = self.linear(z, p + 'gate_proj', right_transpose=right_transpose)
            up = self.linear(z, p + 'up_proj', right_transpose=right_transpose)
            shape2 = list(up.type.shape)
            gate = self.op('SiLU', p + 'silu', shape2, gate)
            z = self.op('Mul', p + 'product', shape2, [gate, up])
            x = self.op('Add', p + 'out', shape, [x, self.linear(z, p + 'down_proj', right_transpose=right_transpose)])
        return [x, *outputs]

    def head(self, cfg, x, *, right_transpose=False):
        h, v = cfg['hidden_size'], cfg['vocab_size']
        x = self.norm(x, 'thinker.model.norm', cfg['rms_norm_eps'])
        x = self.op('Reshape', 'last', [1, h], x)
        # Keep the four logit slabs as IO_TAG outputs on device. With
        # 1.30.2-38 private W8 slabs followed by Concat can yield wrong
        # scores. Read back only four (score, index) pairs.
        raw = self.r.f32('thinker.lm_head.weight')
        if right_transpose:
            if raw.shape[0] % cv.num_core():
                raise ValueError("vocabulary size must be divisible by num_core")
            weights = [np.ascontiguousarray(w) for w in np.split(raw, cv.num_core())]
        else:
            weights = vocab_weights(raw)
        parts = [self.op('MatMul', f'p{i}', [1, v//cv.num_core()], x, self.weight(f'w{i}', w),
                         self.m.none_op, right_transpose=right_transpose)
                 for i, w in enumerate(weights)]
        views = [self.op('Reshape', f'r{i}', [1, 1, v//cv.num_core()], part)
                 for i, part in enumerate(parts)]
        logits = views[0] if len(views) == 1 else self.op('Concat', 'logits', [1, cv.num_core(), v//cv.num_core()], views, axis=1)
        arg = self.top.ArgOp(self.T([1, cv.num_core()]), self.T([1, cv.num_core()]), logits, axis=2, keepdims=False,
                             mode=self.string.get('ArgMax'), select_last_index=False,
                             loc=self.loc('argmax'), ip=self.ip)
        return [*parts, arg.values, arg.indices]

    def embed(self, ids):
        w = self.r.f32('thinker.model.embed_tokens.weight')
        return [self.op('Gather', 'embed', [1, ids.type.shape[1], w.shape[1]],
                        self.weight('table', w), ids, axis=0)]


def vocab_weights(rows):
    if rows.shape[0] % cv.num_core():
        raise ValueError("vocabulary size must be divisible by num_core")
    return [np.ascontiguousarray(w.T) for w in np.split(rows, cv.num_core())]


def right_transpose_enabled(hidden_size: int, quant: str) -> bool:
    """Enable BF16 right_transpose=True for hidden_size >= 2048 (1.7B), keep False for 0.6B."""
    return str(quant).upper() == 'BF16' and int(hidden_size) >= 2048


def build_component(reader, config, part, size, path, *, quant='BF16'):
    text, audio = config['text_config'], config['audio_config']
    d, h = audio['d_model'], text['hidden_size']
    name = 'asr_' + part
    if part == 'conv':
        emit(reader, name, conv_shapes(d), lambda g, x: g.conv(audio, x), path)
    elif part == 'audio':
        emit(reader, name, audio_shapes(size, d, h), lambda g, *a: g.audio(audio, *a), path)
    elif part == 'lm':
        outputs = cv.HeadLayout(text['vocab_size'], cv.num_core()).shapes(1)
        use_rt = (quant == 'BF16')
        emit(reader, name, ([[1, 1, h]], outputs),
             lambda g, x: g.head(text, x, right_transpose=use_rt), path)
    elif part == 'embed':
        emit(reader, name, ([[1, size]], [[1, size, h]]), Graph.embed, path, ['INT32'])
    else:
        decode = part.startswith('dec')
        layers = groups(text['num_hidden_layers'])[int(part[3:] if decode else part[2:])]
        layout = text_shapes(h, len(layers), 1 if decode else size, size if decode else 0)
        # Empirically measured on CV84X6 EVB: right_transpose=True boosts 1.7B (h=2048)
        # decode by +40% (70 -> 98 GB/s) and prefill by +82%, while 0.6B (h=1024) is
        # 8.5% faster with right_transpose=False.
        use_rt = right_transpose_enabled(h, quant)
        emit(reader, name, layout, lambda g, *a: g.text(text, layers, *a, right_transpose=use_rt), path)


def emit(reader, name, shapes, build, path, types=None):
    loc, _, _, importer, platform = helpers()._mlir_env()
    inputs, outputs = shapes
    path.mkdir(exist_ok=True, parents=True)
    with importer(inputs, outputs, name, platform.LLM, types or ['F32'] * len(inputs),
                  weight_file='w.npz') as m:
        g = Graph(m, reader)
        args = [m.create_input_op(loc(f'in{i}'), i) for i in range(len(inputs))]
        m.create_return_op(build(g, *args))
        (path / (name + '.mlir')).write_text(m.print_module())
        np.savez(path / 'w.npz', **g.weights)


def deploy(path, name, quant, quant_input=True, group_size=128):
    mlir_text = (path / (name + '.mlir')).read_text()
    if '_c1"' in mlir_text:
        # Chunked right_transpose=True prefill: deduplicate cloned weight SSAs before
        # --address-assign so prefill and decode share 100% of coeff_mem.
        if __package__:
            from . import AuxGdnPpl as aux_ppl
        else:
            import AuxGdnPpl as aux_ppl
        q_low = quant.lower()
        tpu_mlir = path / f'{name}_bm1684x2_{q_low}_tpu.mlir'
        pre_addr = path / f'{name}_bm1684x2_{q_low}_pre_addr.mlir'
        final_mlir = path / f'{name}_bm1684x2_{q_low}_final.mlir'
        tpu_w = f'{name}_bm1684x2_{q_low}_tpu_weights.npz'
        cmds = [
            ['tpuc-opt', name + '.mlir',
             f'--processor-assign=chip=bm1684x2 mode={quant} num_device=1 num_core={cv.num_core()} addr_mode=io_tag high_precision=False',
             '--processor-top-optimize',
             f'--convert-top-to-tpu=weightFileName={tpu_w} asymmetric=False doWinograd=False q_group_size=0 q_symmetric=False matmul_perchannel=False gelu_mode=normal',
             '--canonicalize', '--weight-fold', '-o', tpu_mlir.name],
            ['tpuc-opt', tpu_mlir.name, '--mlir-disable-threading',
             f'--strip-io-quant=quant_input={"True" if quant_input else "False"} quant_output=True quant_input_list= quant_output_list= quant_output_bf16=False quant_input_int8=False quant_output_int8=False',
             '--processor-tpu-optimize', '--dev-parallel', '--weight-reorder',
             '--subnet-divide=dynamic=False', '--op-reorder', '--topo-sort',
             '--layer-group=opt=2 group_by_cores=auto compress_mode=none debugger=0 disable_group_overlap=false lgcache=true config_filename= enable_lghash=False lghash_dir=',
             '--affine-opt', '--core-parallel', '--after-layergroup-weight-reorder',
             '-o', pre_addr.name],
        ]
        with (path / 'build.log').open('w') as log:
            for cmd in cmds:
                subprocess.run(cmd, cwd=path, stdout=log, stderr=subprocess.STDOUT, check=True)
        aux_ppl.dedup_chunked_weights_pre_addr(pre_addr)
        with (path / 'build.log').open('a') as log:
            subprocess.run(['tpuc-opt', pre_addr.name, '--address-assign', '-o', final_mlir.name],
                           cwd=path, stdout=log, stderr=subprocess.STDOUT, check=True)
            subprocess.run(['tpuc-opt', final_mlir.name,
                            f'--codegen=model_file={name}.bmodel embed_debug_info=False model_version=latest bmodel_only=False gdma_check=False rvti=False',
                            '-o', '/dev/null'],
                           cwd=path, stdout=log, stderr=subprocess.STDOUT, check=True)
        return path / (name + '.bmodel')
    cmd = ['model_deploy.py', '--mlir', name + '.mlir', '--chip', 'bm1684x2',
           '--num_core', str(cv.num_core()), '--addr_mode', 'io_tag', '--quantize', quant,
           '--quant_output', '--model', name + '.bmodel']
    if quant_input:
        cmd.append('--quant_input')
    if quant.startswith('W'):
        cmd += ['--q_group_size', str(group_size), '--q_symmetric']
    with (path / 'build.log').open('w') as log:
        subprocess.run(cmd, cwd=path, stdout=log, stderr=subprocess.STDOUT, check=True)
    return path / (name + '.bmodel')


def plan(encoder, decoder):
    """Default to native BF16 end-to-end; preserve W8 LM head only for quantized overrides."""
    lm_quant = 'BF16' if decoder == 'BF16' else 'W8BF16'
    parts = [('conv', 4, 'BF16'), ('embed', 512, 'BF16'),
             ('lm', 1, lm_quant)]
    parts += [('audio', n, encoder) for n in AUDIO]
    for index, _ in enumerate(groups(28)):
        parts += [(f'pf{index}', n, decoder) for n in PREFILL]
        parts += [(f'dec{index}', n, decoder) for n in WINDOWS]
    return parts


def weight_size(info):
    match = re.search(r'device mem size: \d+ \(weight: (\d+)', info)
    if not match:
        raise ValueError("missing BModel weight size")
    return int(match[1])


def verify(info, counts, expected_weights):
    if 'host mem size: 0 (weight: 0, runtime: 0)' not in info:
        raise ValueError('model requires host memory')
    nets = info.split('net 0: ')[-1] if 'net 0: ' in info else ''
    sections = re.split(r'^net \d+: ', nets, flags=re.M)
    seen = {}
    for section in sections:
        match = re.match(r'\[([^]]+)\]\s+static', section)
        if not match or 'addr mode: 2' not in section:
            raise ValueError('non-static or non-IO_TAG network')
        cores = re.findall(r'^stage \d+, core num: (\d+)', section, flags=re.M)
        if set(cores) != {str(cv.num_core())}:
            raise ValueError('expected target core count at every stage')
        if match[1] == 'asr_lm':
            fmt = r'^{}: [^,]+, (\[[^\]]+\]), (\w+),'
            inputs = re.findall(fmt.format('input'), section, re.M)
            outputs = re.findall(fmt.format('output'), section, re.M)
            valid = [(f'[1, {151936 // cv.num_core()}]', 'bfloat16')] * cv.num_core() + [
                (f'[1, {cv.num_core()}]', 'float32'), (f'[1, {cv.num_core()}]', 'int32')]
            if (inputs not in ([('[1, 1, 1024]', 'bfloat16')], [('[1, 1, 2048]', 'bfloat16')])
                    or outputs != valid):
                raise ValueError('invalid ASR ArgMax projection or candidate layout')
        seen[match[1]] = len(cores)
    if seen != counts or len(sections) != len(counts):
        raise ValueError(f'graph ABI mismatch: {seen}')
    if weight_size(info) != expected_weights:
        raise ValueError('weight reuse across ASR buckets or prefill/decode failed')


def combine(parts, output):
    counts = Counter()
    weights = {}
    paths = []
    for (part, _, _), path in parts:
        counts['asr_' + part] += 1
        group = re.sub(r'^(pf|dec)', 'group', part)
        if group not in weights:
            weights[group] = weight_size(subprocess.check_output(
                ['model_tool', '--info', str(path)], text=True))
        paths.append(str(path))
    subprocess.run(['model_tool', '--combine', *paths, '-o', str(output)], check=True)
    info = subprocess.check_output(['model_tool', '--info', str(output)], text=True)
    verify(info, counts, sum(weights.values()))
    return info


def validate_config(config):
    """Reject incompatible checkpoints before compiling the fixed C++ ABI."""
    cfg = config.get('thinker_config', {})
    a, t = cfg.get('audio_config', {}), cfg.get('text_config', {})
    dims = (t.get('hidden_size'), a.get('d_model'), a.get('encoder_layers'),
            a.get('encoder_attention_heads'))
    text = dict(num_attention_heads=16, num_key_value_heads=8, head_dim=128,
                num_hidden_layers=28, vocab_size=151936, rope_theta=1000000)
    audio = dict(num_mel_bins=128, n_window=50, output_dim=t.get('hidden_size'))
    if (config.get('model_type') != 'qwen3_asr'
            or dims not in ((1024, 896, 18, 14), (2048, 1024, 24, 16))
            or any(t.get(k) != v for k, v in text.items())
            or any(a.get(k) != v for k, v in audio.items())):
        raise ValueError("expected the 0.6B or 1.7B Qwen3-ASR architecture")
    return cfg


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path,
                        help='directory with config.json and safetensors')
    parser.add_argument('--output', type=Path, required=True, help='output .bmodel file')
    parser.add_argument('--work', type=Path, default=Path.cwd(),
                        help='scratch directory for intermediate MLIR and BModels')
    parser.add_argument('--profiles', type=Path, help='optional directory for per-stage profiles')
    parser.add_argument('--encoder', choices=['BF16', 'W8BF16'], default='BF16')
    parser.add_argument('--decoder', choices=['BF16', 'W8BF16', 'W4BF16'], default='BF16')
    parser.add_argument('--group-size', type=int, choices=(32, 64, 128), default=128,
                        help='weights per scale for the quantized projections')
    parser.add_argument('--workers', type=int, default=2, choices=range(1, 5))
    cv.add_core_argument(parser)
    return parser.parse_args(argv)


def export(args):
    config = validate_config(json.loads((args.checkpoint / 'config.json').read_text()))
    helpers()._mlir_env()
    reader = helpers().SafetensorsReader(args.checkpoint)
    args.work.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def compile_one(item):
        part, size, quant = item
        name = 'asr_' + part
        tag = f'{name}_{size}_{quant}'
        with tempfile.TemporaryDirectory(prefix=tag, dir=root) as scratch:
            path = Path(scratch)
            build_component(reader, config, part, size, path, quant=quant)
            try:
                model = deploy(path, name, quant, part not in ('conv', 'embed'), args.group_size)
            except subprocess.CalledProcessError as exc:
                with (path / 'build.log').open('rb') as log:
                    log.seek(max(0, log.seek(0, 2) - 4096))
                    raise RuntimeError(f'{tag} failed\n{log.read().decode(errors="replace")}') from exc
            if args.profiles:
                target = args.profiles / tag
                target.mkdir(parents=True, exist_ok=True)
                for core in range(cv.num_core()):
                    shutil.copyfile(path / f'compiler_profile_{core}.txt',
                                    target / f'compiler_profile_{core}.txt')
            return item, model.rename(root / (tag + '.bmodel'))

    with tempfile.TemporaryDirectory(dir=args.work, prefix='q3_asr_') as work:
        root = Path(work)
        with cv.workers(args.workers) as pool:
            parts = list(pool.map(compile_one, plan(args.encoder, args.decoder)))
        result = root / 'model.bmodel'
        info = combine(parts, result)
        # Copy via a private file on the destination filesystem. Do not expose
        # an incomplete model if /dev/shm and the output use different mounts.
        with tempfile.TemporaryDirectory(dir=args.output.parent) as dest:
            staged = Path(dest) / result.name
            shutil.copyfile(result, staged)
            staged.replace(args.output)
        cv.write_aux_manifest(args.output)
        print(info)


if __name__ == '__main__':
    args = parse_args()
    with cv.target(args.num_core):
        export(args)
