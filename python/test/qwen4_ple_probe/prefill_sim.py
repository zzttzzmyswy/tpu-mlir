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
import time
from pathlib import Path

import numpy as np
import pyruntime_bm as rt


class Runner:

    def __init__(self, model, config, manifest, width=8, forward=True, block_model=None):
        self.model = model
        self.block_model = block_model
        self.forward = forward
        self.config = config
        self.text = config['text_config']
        self.fused_layers = set(manifest.get('fused_layers', ()))
        self.width = width
        self.slab = manifest['logits_slab']
        self.nets = {}
        self.calls = {}
        self.bytes = 0

    def net(self, name):
        if name not in self.nets:
            try:
                net = self.model.Net(name)
            except Exception:
                if self.block_model is None:
                    raise
                net = self.block_model.Net(name)
            self.nets[name] = (net, {p.name: p.data for p in net.inputs})
        return self.nets[name]

    def run(self, name, **inputs):
        net, buffers = self.net(name)
        for key, value in inputs.items():
            buffers[key][...] = value
        self.calls[name] = self.calls.get(name, 0) + 1
        self.bytes += sum(p.data.nbytes for p in net.inputs)
        self.bytes += sum(p.data.nbytes for p in net.outputs)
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
        windows = np.full((8, 3), eos, dtype=np.int32)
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
                                (8, self.t['hc_count'], embedding.shape[-1]))
        out = r.run('qwen4_dense_0_8', residual=front.reshape(8, -1),
                    conv_history=state.get('conv_history', 0),
                    recurrent_state=state.get('recurrent_state', 0))
        hidden, skip, inject, shared, logits, state['conv_history'], state['recurrent_state'] = out
        return [
            self.experts(0, *(a[i:i + 1] for a in (hidden, skip, inject, shared, logits)))
            for i in range(8)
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
        hidden, skip, injection, shared, ids, weights, *states = out
        for key, value in zip(keys, states):
            state[key[len('dense_'):]] = value
        banks = [
            r.run(f'qwen4_experts_{layer}_1', hidden=hidden[row:row + 1].reshape(1, 1, 2048),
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
        return int(token.item()), hashlib.sha256(logits.tobytes()).hexdigest()


class RowSequence(Sequence):

    def append(self, ids):
        r = self.r
        residual = None
        for start in range(0, len(ids), 8):
            batch = ids[start:start + 8]
            embed, = r.run('token_embedding', row=batch + [0] * (8 - len(batch)))
            lexical = self.lexical(batch)
            first_block = self.first_tile(embed) if len(batch) == 8 else None
            for j in range(len(batch)):
                cos, sin = self.rotary()
                first = embed[j]
                residual = np.broadcast_to(first, (self.t['hc_count'], len(first))).reshape(1, -1)
                for layer, kind in enumerate(self.t['layer_types']):
                    if layer == 0 and first_block is not None:
                        residual = first_block[j].copy()
                        continue
                    if kind == 'full_attention':
                        residual = self.sparse(layer, residual, cos, sin, self.length)
                    residual = self.row_layer(layer, residual, lexical[j:j + 1])
                self.length += 1
        return self.finish(residual)


class BlockSequence(Sequence):

    def append(self, ids):
        r = self.r
        width = r.width
        residual = None
        for start in range(0, len(ids), 8):
            batch = ids[start:start + 8]
            embed, = r.run('token_embedding', row=batch + [0] * (8 - len(batch)))
            lexical = self.lexical(batch)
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
                    residual = self.block_layer(layer, residual,
                                                lexical[block_start:block_start + len(rows)])
                self.length += len(rows)
        return self.finish(residual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--block-model', type=Path,
                        help='BModel holding the block layers, experts and merge')
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--ids', required=True)
    parser.add_argument('--block', action='store_true')
    parser.add_argument('--width', type=int, default=8)
    parser.add_argument('--dry-run', action='store_true',
                        help='Count dispatches and declared bytes without forwarding')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    manifest = json.loads(args.manifest.read_text())
    ids = [int(x) for x in args.ids.split(',')]
    model = rt.Model(str(args.model), 0)
    block = rt.Model(str(args.block_model), 0) if args.block_model else None
    runner = Runner(model, config, manifest, args.width, forward=not args.dry_run,
                    block_model=block)
    seq = BlockSequence(runner) if args.block else RowSequence(runner)
    started = time.perf_counter()
    token, digest = seq.append(ids)
    seconds = time.perf_counter() - started
    report = dict(mode='block' if args.block else 'row', tokens=len(ids), width=args.width,
                  calls=sum(runner.calls.values()), bytes=runner.bytes, seconds=seconds,
                  token=token, digest=digest, counts=dict(sorted(runner.calls.items())))
    print('PREFILL', json.dumps({k: v for k, v in report.items() if k != 'counts'}), flush=True)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
