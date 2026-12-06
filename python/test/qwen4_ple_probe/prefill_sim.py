"""Run a Qwen4 prompt through the row-wise and block prefill paths on CModel.

The row-wise path mirrors the shipping ``TpuSequence.append``: one query row per
decoder layer, the eight-row layer-0 tile, then a row-wise expert dispatch. The
block path groups prompt rows in blocks of ``width`` and runs the exported
``qwen4_prefill_layer_{layer}_{width}`` graph per block; the expert bank stays
row-wise because the multi-row kernel is not bit-identical, and rows that do not
fill a block keep the row-wise path.

Both paths count every subgraph dispatch and the declared input and output bytes
of each dispatched network. The prompt's first generated token and the logits
digest are compared at the end.
"""
import argparse
import hashlib
import json
import subprocess
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
if __package__:
    from .prefill import BLOCK, validate_width
    from .single import graph_names, model_descriptor, text_graphs, validate_text_graphs
else:
    from prefill import BLOCK, validate_width
    from single import graph_names, model_descriptor, text_graphs, validate_text_graphs


class Runner:

    def __init__(self, model, config, manifest, width=BLOCK, forward=True, trace=False):
        self.model = model
        self.forward = forward
        self.config = config
        self.text = config['text_config']
        self.fused_layers = set(manifest.get('fused_layers', ()))
        self.prefill_layers = set(manifest.get('prefill_layers', ()))
        self.width = width
        self.slab = manifest['logits_slab']
        self.nets = {}
        self.calls = {}
        self.sizes = {}
        self.bytes = 0
        self.trace = {} if trace else None
        self.trace_seconds = 0.0

    def record(self, key, array):
        if self.trace is not None:
            started = time.perf_counter()
            self.trace[key] = dict(shape=list(array.shape), dtype=str(array.dtype),
                                   digest=hashlib.sha256(array.tobytes()).hexdigest())
            self.trace_seconds += time.perf_counter() - started

    def net(self, name):
        if name not in self.nets:
            net = self.model.Net(name)
            self.nets[name] = (net, {p.name: p.data for p in net.inputs})
        return self.nets[name]

    def release(self):
        self.nets.clear()

    def run(self, name, **inputs):
        net, buffers = self.net(name)
        for key, value in inputs.items():
            buffers[key][...] = value
        self.calls[name] = self.calls.get(name, 0) + 1
        size = sum(p.data.nbytes for p in net.inputs) + sum(p.data.nbytes for p in net.outputs)
        self.sizes[name] = size
        self.bytes += size
        if self.forward:
            net.forward()
        return [p.data.copy() for p in net.outputs]


class Sequence:

    def __init__(self, runner):
        self.r = runner
        self.t = runner.text
        self.length = 0
        self.position = 0
        self.history = []
        self.recurrent = {}
        self.sparse_cache = {}

    def lexical(self, ids):
        run = self.r.run
        eos = self.t['eos_token_id']
        eos = eos[0] if isinstance(eos, list) else eos
        windows = np.full((BLOCK, 3), eos, dtype=np.int32)
        for i, token in enumerate(ids):
            previous = [eos, eos, *self.history]
            windows[i] = token, previous[-1], previous[-2]
            self.history = [] if token == eos else [previous[-1], token]
        indices, = run('ple_ids', window=windows)
        pieces = {}
        for i in range(15):
            head, = run(f'ple_head_{i:02d}', row=indices[i])
            pieces[f'head_{i:02d}'] = head
        result, = run('ple_head_15', row=indices[15], **pieces)
        return result

    def embedding(self, batch):
        embed, = self.r.run('token_embedding', row=batch + [0] * (BLOCK - len(batch)))
        return embed

    def checkpoint(self, layer, count, residual):
        r = self.r
        if r.trace is None:
            return
        prefix = f'{layer}/{count}'
        r.record(f'{prefix}/residual', residual[-1:])
        for key, value in self.recurrent.get(layer, {}).items():
            r.record(f'{prefix}/{key}', value)
        if layer in self.sparse_cache:
            cache = self.sparse_cache[layer]
            group = cache['group']
            for key, value in group.items():
                r.record(f'{prefix}/qsa_group_{key}', value)
            r.record(f'{prefix}/qsa_compressed', cache['compressed'][:count // len(group['hidden'])])
            r.record(f'{prefix}/qsa_keys', cache['keys'][:count])
            r.record(f'{prefix}/qsa_values', cache['values'][:count])

    def rotary(self, patch=-1):
        cos, sin, _, cursor = self.r.run('text_positions', cursor=self.position, patch=patch)
        self.position = int(cursor.item())
        return cos, sin

    def sparse(self, layer, residual, cos, sin, index):
        r = self.r
        mixed, inject = r.run(f'qwen4_sparse_gate_{layer}', residual=residual)
        name = f'qsa_group_{layer}'
        _, inputs = r.net(name)
        _, attn = r.net(f'qsa_attend_{layer}')
        _, select = r.net('qsa_select')
        if layer not in self.sparse_cache:
            self.sparse_cache[layer] = {
                'group': {k: np.zeros_like(a) for k, a in inputs.items()},
                'compressed': np.zeros_like(select['keys']),
                'keys': np.zeros_like(attn['keys']),
                'values': np.zeros_like(attn['values']),
            }
        cache = self.sparse_cache[layer]
        group = cache['group']
        group_size = len(group['hidden'])
        row = index % group_size
        for key, data in (('hidden', mixed), ('cos', cos), ('sin', sin)):
            group[key][row] = data[0]
        queries, key = r.run(name, **group)
        if row + 1 == group_size:
            cache['compressed'][index // group_size] = key[0]
        indices, = r.run('qsa_select', query=queries[row], keys=cache['compressed'],
                         count=index + 1)
        r.record(f'{layer}/{index + 1}/qsa_indices', indices)
        query, gate, k, val = r.run(f'qsa_project_decode_{layer}', mixed_input=mixed,
                                    cos=cos, sin=sin)
        cache['keys'][index] = k[0]
        cache['values'][index] = val[0]
        attention, = r.run(f'qsa_attend_{layer}', query=query[0], gate=gate[0],
                           keys=cache['keys'], values=cache['values'], kv_indices=indices)
        updated, = r.run('attention_residual', residual=residual,
                         attention=attention.reshape(1, -1), injection=inject)
        return updated

    def row_layer(self, layer, residual, lexical):
        r = self.r
        if layer in r.fused_layers:
            name = f'qwen4_layer_{layer}'
            net, ports = r.net(name)
            state = self.recurrent.setdefault(layer, {})
            inputs = {'dense_residual': residual}
            if 'dense_ngram_rows' in ports:
                inputs['dense_ngram_rows'] = lexical
            keys = [k for k in ports if k not in inputs]
            for key in keys:
                inputs[key] = state.get(key[len('dense_'):], 0)
            out = r.run(name, **inputs)
            for key, value in zip(keys, out[1:]):
                state[key[len('dense_'):]] = value
            return out[0]
        name = f'qwen4_dense_{layer}_1'
        net, ports = r.net(name)
        state = self.recurrent.setdefault(layer, {})
        inputs = {'residual': residual}
        if 'ngram_rows' in ports:
            inputs['ngram_rows'] = lexical
        keys = [k for k in ports if k not in inputs]
        for key in keys:
            inputs[key] = state.get(key, 0)
        out = r.run(name, **inputs)
        if keys:
            hidden, skip, injection, shared, logits, *states = out
            for key, value in zip(keys, states):
                state[key] = value
        else:
            hidden, injection, shared, logits = out
            skip = residual
        return self.experts(layer, hidden, skip, injection, shared, logits)

    def scalar_rows(self, layer, residual, lexical):
        return np.concatenate([
            self.row_layer(layer, residual[i:i + 1], lexical[i:i + 1])
            for i in range(len(residual))
        ])

    def experts(self, layer, hidden, skip, injection, shared, logits):
        ids, weights = self.r.run('qwen4_route', logits=logits)
        expert, = self.r.run(f'qwen4_experts_{layer}_1', hidden=hidden, expert_ids=ids)
        updated, = self.r.run('qwen4_merge', experts=expert, weights=weights, shared=shared,
                              injection=injection, skip=skip)
        return updated

    def first_tile(self, embedding):
        r = self.r
        state = self.recurrent.setdefault(0, {})
        front = np.broadcast_to(embedding[:, None, :],
                                (BLOCK, self.t['hc_count'], embedding.shape[-1]))
        out = r.run('qwen4_dense_0_8', residual=front.reshape(BLOCK, -1),
                    conv_history=state.get('conv_history', 0),
                    recurrent_state=state.get('recurrent_state', 0))
        hidden, skip, inject, shared, logits, state['conv_history'], state['recurrent_state'] = out
        return [
            self.experts(0, *(a[i:i + 1] for a in (hidden, skip, inject, shared, logits)))
            for i in range(BLOCK)
        ]

    def block_layer(self, layer, residual, lexical):
        r = self.r
        rows = residual.shape[0]
        name = f'qwen4_prefill_layer_{layer}_{rows}'
        net, ports = r.net(name)
        state = self.recurrent.setdefault(layer, {})
        inputs = {'dense_residual': residual}
        if 'dense_ngram_rows' in ports:
            inputs['dense_ngram_rows'] = lexical
        keys = [k for k in ports if k not in inputs]
        for key in keys:
            inputs[key] = state.get(key[len('dense_'):], 0)
        out = r.run(name, **inputs)
        if self.t['layer_types'][layer] == 'full_attention':
            # Older experimental BModels exposed an alias of dense_residual
            # between hidden and injection. Merge always uses the caller's input.
            hidden, injection, shared, ids, weights = out[:1] + out[-4:]
            skip, states = residual, []
        else:
            hidden, skip, injection, shared, ids, weights, *states = out
        for key, value in zip(keys, states):
            state[key[len('dense_'):]] = value
        banks = [
            r.run(f'qwen4_experts_{layer}_1', hidden=hidden[row:row + 1].reshape(1, 1, self.t['hidden_size']),
                  expert_ids=ids[row:row + 1].reshape(1, 1, -1))[0]
            for row in range(rows)
        ]
        merged, = r.run(f'qwen4_merge_{rows}', experts=np.concatenate(banks), weights=weights,
                        shared=shared, injection=injection, skip=skip)
        return merged

    def finish(self, residual):
        r = self.r
        mixed, = r.run('qwen4_output_mix', hidden=residual)
        pieces = [r.run(f'qwen4_logits_{i}', hidden=mixed)[0].reshape(-1)
                  for i in range(0, self.t['vocab_size'], r.slab)]
        logits = np.concatenate(pieces).reshape(1, -1)
        token, = r.run('pick_token', logits=logits)
        self.logits = logits
        return int(token.item()), hashlib.sha256(logits.tobytes()).hexdigest()


class RowSequence(Sequence):

    def append(self, ids):
        residual = None
        for start in range(0, len(ids), BLOCK):
            batch = ids[start:start + BLOCK]
            embed = self.embedding(batch)
            lexical = self.lexical(batch)
            self.r.record(f'lexical/{start + len(batch)}', lexical[:len(batch)])
            first_block = self.first_tile(embed) if len(batch) == BLOCK else None
            for j in range(len(batch)):
                cos, sin = self.rotary()
                first = embed[j]
                residual = np.broadcast_to(first, (self.t['hc_count'], len(first))).reshape(1, -1)
                for layer, kind in enumerate(self.t['layer_types']):
                    if layer == 0 and first_block is not None:
                        residual = first_block[j].copy()
                    else:
                        if kind == 'full_attention':
                            residual = self.sparse(layer, residual, cos, sin, self.length)
                        residual = self.row_layer(layer, residual, lexical[j:j + 1])
                    if j + 1 == len(batch):
                        self.checkpoint(layer, self.length + 1, residual)
                self.length += 1
        return self.finish(residual)


class BlockSequence(Sequence):

    def append(self, ids):
        r = self.r
        width = r.width
        validate_width(width)
        residual = None
        for start in range(0, len(ids), BLOCK):
            batch = ids[start:start + BLOCK]
            embed = self.embedding(batch)
            lexical = self.lexical(batch)
            self.r.record(f'lexical/{start + len(batch)}', lexical[:len(batch)])
            for block_start in range(0, len(batch), width):
                rows = batch[block_start:block_start + width]
                block = np.broadcast_to(
                    embed[block_start:block_start + len(rows)][:, None, :],
                    (len(rows), self.t['hc_count'], self.t['hidden_size']))
                residual = block.reshape(len(rows), -1)
                if len(rows) < width:
                    # Tail convention: the remainder runs the single-row path.
                    for j in range(len(rows)):
                        cos, sin = self.rotary()
                        row = residual[j:j + 1]
                        for layer, kind in enumerate(self.t['layer_types']):
                            if kind == 'full_attention':
                                row = self.sparse(layer, row, cos, sin, self.length)
                            row = self.row_layer(layer, row,
                                                 lexical[block_start + j:block_start + j + 1])
                            if block_start + j + 1 == len(batch):
                                self.checkpoint(layer, self.length + 1, row)
                        residual[j:j + 1] = row
                        self.length += 1
                    continue
                angles = [self.rotary() for _ in rows]
                for layer, kind in enumerate(self.t['layer_types']):
                    if kind == 'full_attention':
                        residual = np.concatenate([
                            self.sparse(layer, residual[j:j + 1], *angles[j], index=self.length + j)
                            for j in range(len(rows))
                        ])
                    lexical_rows = lexical[block_start:block_start + len(rows)]
                    if layer in r.prefill_layers:
                        residual = self.block_layer(layer, residual, lexical_rows)
                    else:
                        residual = self.scalar_rows(layer, residual, lexical_rows)
                    if block_start + len(rows) == len(batch):
                        self.checkpoint(layer, self.length + len(rows), residual)
                self.length += len(rows)
        return self.finish(residual[-1:])


class MetadataModel:
    """Provide declared tensor buffers for a dispatch check without loading weights."""

    def __init__(self, path, names):
        self.descriptor = model_descriptor(path)
        self.indices = {name: i for i, name in enumerate(names)}

    def Net(self, name):
        stage = self.descriptor.Net(self.indices[name]).Parameter(0)

        def port(tensor):
            dtype = {0: np.float32, 6: np.int32}[tensor.DataType()]
            shape = tuple(tensor.Shape(0).DimAsNumpy())
            return SimpleNamespace(name=tensor.Name().decode(), data=np.zeros(shape, dtype=dtype))

        return SimpleNamespace(
            inputs=[port(stage.InputTensor(i)) for i in range(stage.InputTensorLength())],
            outputs=[port(stage.OutputTensor(i)) for i in range(stage.OutputTensorLength())],
        )


class ExtractedModel:
    """Load one execution stage at a time from networks extracted from the final BModel."""

    def __init__(self, model_class, directory, names):
        self.model_class = model_class
        self.files = {
            name: directory / f'bm_net{i}_stage0.bmodel' for i, name in enumerate(names)
        }
        self.models = {}

    def Net(self, name):
        model = self.models[name]
        return model.Net(name)

    @contextmanager
    def resident(self, runner, names):
        try:
            for name in sorted(names):
                model = self.model_class(str(self.files[name]), 0)
                if list(model.networks) != [name]:
                    raise ValueError(f'Extracted model {self.files[name]} does not contain {name}')
                self.models[name] = model
                runner.net(name)
            yield
        finally:
            runner.release()
            self.models.clear()


def replay_by_layer(seq, ids, stages, block, progress):
    """Carry genuine activations forward in layer order with bounded CModel residency."""
    r = seq.r
    width = r.width if block else BLOCK
    timings = {}

    @contextmanager
    def measure(stage):
        trace_before = r.trace_seconds
        with r.model.resident(r, stages[stage]):
            started = time.perf_counter()
            yield
            timings[str(stage)] = time.perf_counter() - started - (r.trace_seconds - trace_before)
        if progress:
            print('STAGE', json.dumps(dict(stage=stage, seconds=timings[str(stage)])), flush=True)

    with measure('input'):
        embeddings, lexical, angles = [], [], []
        for start in range(0, len(ids), BLOCK):
            batch = ids[start:start + BLOCK]
            embeddings.append(seq.embedding(batch)[:len(batch)])
            lexical.append(seq.lexical(batch)[:len(batch)])
            r.record(f'lexical/{start + len(batch)}', lexical[-1])
            angles.extend(seq.rotary() for _ in batch)
        embeddings = np.concatenate(embeddings)
        lexical = np.concatenate(lexical)
        shape = (len(ids), seq.t['hc_count'], seq.t['hidden_size'])
        residual = np.broadcast_to(embeddings[:, None, :], shape).reshape(len(ids), -1).copy()

    for layer, kind in enumerate(seq.t['layer_types']):
        with measure(layer):
            for start in range(0, len(ids), width):
                end = min(start + width, len(ids))
                rows = residual[start:end]
                if kind == 'full_attention':
                    rows = np.concatenate([
                        seq.sparse(layer, residual[i:i + 1], *angles[i], index=i)
                        for i in range(start, end)
                    ])
                if block and layer in r.prefill_layers and end - start == width:
                    rows = seq.block_layer(layer, rows, lexical[start:end])
                elif not block and layer == 0 and end - start == BLOCK:
                    rows = np.concatenate(seq.first_tile(embeddings[start:end]))
                else:
                    rows = seq.scalar_rows(layer, rows, lexical[start:end])
                residual[start:end] = rows
                if end % BLOCK == 0 or end == len(ids):
                    seq.checkpoint(layer, end, rows)
            seq.recurrent.pop(layer, None)
            seq.sparse_cache.pop(layer, None)
    seq.length = len(ids)
    with measure('output'):
        token, digest = seq.finish(residual[-1:])
    return token, digest, timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--ids', required=True)
    parser.add_argument('--block', action='store_true')
    parser.add_argument('--width', type=int, help='Override the manifest block width')
    parser.add_argument('--trace', action='store_true', help='Hash state at embedding-tile boundaries')
    parser.add_argument('--logits-out', type=Path, help='Save the full first-step vocabulary as NPY')
    parser.add_argument('--dry-run', action='store_true',
                        help='Count dispatches and declared bytes without forwarding')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--layerwise', action='store_true',
                        help='Extract the validated file and load one execution stage at a time')
    parser.add_argument('--scratch', type=Path,
                        help='Parent for temporary per-network BModels in layerwise mode')
    parser.add_argument('--progress', action='store_true', help='Print completed stage timings')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    manifest = json.loads(args.manifest.read_text())
    ids = [int(x) for x in args.ids.split(',')]
    width = manifest.get('prefill_rows', 0)
    if args.block:
        validate_width(width)
        if not manifest.get('prefill_layers'):
            parser.error('The model manifest must list the enabled prefill layers')
        if args.width is not None and args.width != width:
            parser.error('--width must match the model manifest')
    if not ids or len(ids) > manifest['capacity'] or any(
            not 0 <= token < config['text_config']['vocab_size'] for token in ids):
        parser.error('Invalid prompt tokens or context length')
    names = graph_names(args.model)
    validate_text_graphs(names, config['text_config'], manifest)
    if args.dry_run and args.layerwise:
        parser.error('--dry-run already runs without loading any BModel weights')
    storage = TemporaryDirectory(dir=args.scratch) if args.layerwise else nullcontext()
    with storage as directory:
        run_request(args, config, manifest, ids, names, width or BLOCK, directory)


def run_request(args, config, manifest, ids, names, width, directory):
    if args.dry_run:
        model = MetadataModel(args.model, names)
    else:
        import pyruntime_bm as rt

        if args.layerwise:
            subprocess.run(['model_tool', '--extract', str(args.model.resolve())],
                           cwd=directory, check=True, stdout=subprocess.DEVNULL)
            model = ExtractedModel(rt.Model, Path(directory), names)
        else:
            model = rt.Model(str(args.model), 0)
    runner = Runner(model, config, manifest, width, forward=not args.dry_run,
                    trace=args.trace)
    seq = BlockSequence(runner) if args.block else RowSequence(runner)
    started = time.perf_counter()
    if args.layerwise:
        stages = text_graphs(config['text_config'], manifest)
        token, digest, timings = replay_by_layer(seq, ids, stages, args.block, args.progress)
        seconds = sum(timings.values())
    else:
        token, digest = seq.append(ids)
        seconds = time.perf_counter() - started - runner.trace_seconds
        timings = None
    if args.logits_out:
        np.save(args.logits_out, seq.logits)
    report = dict(mode='block' if args.block else 'row', tokens=len(ids), width=runner.width, ids=ids,
                  calls=sum(runner.calls.values()), bytes=runner.bytes, seconds=seconds,
                  token=None if args.dry_run else token,
                  digest=None if args.dry_run else digest, networks=len(names),
                  counts=dict(sorted(runner.calls.items())),
                  sizes=dict(sorted(runner.sizes.items())), trace=runner.trace,
                  trace_seconds=runner.trace_seconds, dry_run=args.dry_run,
                  stage_seconds=timings, layerwise=args.layerwise)
    print('PREFILL', json.dumps({k: v for k, v in report.items()
                                 if k not in ('counts', 'sizes', 'trace', 'ids', 'stage_seconds')}), flush=True)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
