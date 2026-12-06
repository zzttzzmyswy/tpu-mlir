"""Build an offline single-core CV84X6 Qwen4 BModel and its non-weight configuration."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
from shutil import copyfile
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

if __package__:
    from .prefill import validate_width
else:
    from prefill import validate_width


@contextmanager
def working_in(folder):
    previous = Path.cwd()
    os.chdir(folder)
    try:
        yield
    finally:
        os.chdir(previous)


def build_stage(job):
    import torch
    from llm.ModelHandle import SafetensorsModelHandle
    from llm.Qwen4Output import export_output_stage
    from llm.Qwen4RoutedExperts import export_experts
    from llm.Qwen4SplitAttention import export_split_attention
    from llm.Qwen4Trunk import export_dense
    from llm.Qwen4Vision import export_vision_stage
    from controls import compile_controls
    from exact_embedding import compile_embedding
    from full import compile_io
    from qsa import ProjectGroup, SelectBlocks
    from sparse_gate import SparseGate
    from routing import compile_routing

    kind, index, args, work = job
    config = json.loads((args.checkpoint / 'config.json').read_text())
    text = SimpleNamespace(**config['text_config'])
    vision = SimpleNamespace(**config['vision_config'])
    loader = SafetensorsModelHandle(str(args.checkpoint))
    scripts = Path(__file__).resolve().parent
    with TemporaryDirectory(dir=work) as tmp, working_in(tmp):
        folder = Path(tmp)
        if kind in ('dense', 'expert', 'sparse', 'fused', 'prefill'):
            layer = int(index)
            options = SimpleNamespace(out_dir=tmp,
                                      chip='cv84x6',
                                      num_core=1,
                                      only_mlir=False,
                                      qwen4_trunk_layer=layer,
                                      qwen4_experts_layer=layer,
                                      qsa_attention_layer=layer,
                                      qwen4_precision=('gates-router-native-others-w8' if args.compact_text
                                                       else 'native-dense'),
                                      quantize='bf16',
                                      seq_length=args.capacity,
                                      chunk_length=1)
            if kind == 'fused':
                from fuse_decode import compile_layer
                compile_layer(options, text, loader, work / 'routing')
            elif kind == 'prefill':
                from prefill import join_layer
                from utils.mlir_shell import mlir_lowering, mlir_to_model
                rows = args.prefill_rows
                name = f'qwen4_dense_{layer}_{rows}'
                options.chunk_length, options.only_mlir = rows, True
                export_dense(options, text, loader)
                with working_in(folder / name):
                    mlir_lowering(name + '.mlir', 'lowered.mlir', 'W8BF16', 'cv84x6',
                                  num_core=1, quantize_table='precision.txt',
                                  q_group_size=128, q_symmetric=True)
                    dense = Path.cwd() / 'lowered.mlir'
                route = work / 'prefill-routing' / f'route_{rows}.mlir'
                with working_in(folder):
                    mlir = join_layer(layer, rows, dense, route, folder)
                    mlir_to_model(tpu_mlir=mlir.name, final_mlir='final.mlir',
                                  bmodel_path=f'qwen4_prefill_layer_{layer}_{rows}.bmodel')
            elif kind == 'dense':
                export_dense(options, text, loader)
                if layer == 0:
                    options.chunk_length = 8
                    export_dense(options, text, loader)
            elif kind == 'expert':
                export_experts(options, text, loader)
            else:
                width = int(text.head_dim * text.rope_parameters['partial_rotary_factor'])
                export_split_attention(options, text, loader, width)
                group = ProjectGroup(text, layer, loader)
                compile_io(f'qsa_group_{layer}', group,
                           (torch.zeros(group.group, text.hidden_size),
                            torch.zeros(group.group, width), torch.zeros(group.group, width)),
                           ['hidden', 'cos', 'sin'], ['queries', 'compressed_key'])
                prefix = f'model.language_model.layers.{layer}.attn_hyper_connection.'
                names = ('hc_norm', 'input_mix_weight_down', 'input_mix_weight_up',
                         'block_inject_weight')
                weights = [
                    torch.from_numpy(loader.read(prefix + n + '.weight')).float() for n in names
                ]
                gate = SparseGate(text.hc_count, text.rms_norm_eps, *weights)
                compile_io(f'qwen4_sparse_gate_{layer}', gate,
                           torch.zeros(1, text.hc_count * text.hidden_size), ['residual'],
                           ['mixed', 'injection'])
        elif kind == 'vision':
            export_vision_stage(vision, loader, index, (16, 16), folder, 1)
        elif kind == 'output':
            export_output_stage(text, loader, None if index == 'mix' else index, folder, 1,
                                compact_head=args.compact_text)
        elif kind == 'embedding':
            if args.embedding == 'bf16':
                compile_embedding(args.volume, text)
            else:
                subprocess.run([sys.executable, scripts / 'embedding.py', args.volume,
                                '--bits', args.embedding[1:]], check=True,
                               env={**os.environ, 'PYTHONPATH': os.pathsep.join(sys.path)})
        elif kind == 'controls':
            preprocess = json.loads((args.volume / 'config/preprocessor_config.json').read_text())
            compile_controls(text, vision, preprocess, args.capacity)
            compile_routing(config['text_config'])

            class Positions(SelectBlocks):

                def forward(self, query, keys, count):
                    return super().forward(query, keys, count).int()

            select = Positions(text, args.capacity)
            compile_io('qsa_select', select,
                       (torch.zeros(text.indexer_n_heads, select.dim),
                        torch.zeros(len(select.groups), select.dim), torch.ones(1)),
                       ['query', 'keys', 'count'], ['indices'])
        models = []
        for file in sorted([*folder.glob('*.bmodel'), *folder.glob('*/*.bmodel')]):
            if kind == 'sparse' and file.stem == f'qsa_project_{index}':
                continue
            target = work / file.name
            file.rename(target)
            models.append(target)
        if not models:
            raise RuntimeError(f'No BModel generated for {kind} {index}')
        return models


def model_descriptor(model):
    from debugger import bmodel_fbs as fb
    with model.open('rb') as f:
        magic, header_size, metadata_size = struct.unpack('<III', f.read(12))
        if magic != 0xff55aaee:
            raise ValueError('Invalid BModel header')
        f.seek(header_size)
        return fb.Model.GetRootAsModel(f.read(metadata_size), 0)


def graph_names(model):
    descriptor = model_descriptor(model)
    names = []
    seen = set()
    for i in range(descriptor.NetLength()):
        net = descriptor.Net(i)
        if net.ParameterLength() != 1:
            raise ValueError('Expected one static stage per network')
        stage = net.Parameter(0)
        name = net.Name().decode()
        if name in seen or stage.CoreNum() > 1 or stage.IsDynamic():
            raise ValueError(f'Invalid single-core stage {name}')
        for index in range(stage.SubNetLength()):
            subnet = stage.SubNet(index)
            if subnet.SubnetMode() != 0 or subnet.CpuParamLength():
                raise ValueError(f'Unexpected non-TPU subnet in {name}')
        seen.add(name)
        names.append(name)
    return names


def select_prefill_layers(layer_types, linear_prefix=False):
    layers = range(len(layer_types))
    if linear_prefix:
        first_sparse = next((i for i in layers if layer_types[i] == 'full_attention'), len(layers))
        layers = range(first_sparse)
    return list(layers)


def decoder_jobs(layers, fused_layers, prefill_layers):
    jobs = [('dense', i) for i in layers if i not in fused_layers]
    jobs += [('expert', i) for i in layers if i in prefill_layers or i not in fused_layers]
    jobs += [('fused', i) for i in fused_layers]
    jobs += [('prefill', i) for i in prefill_layers]
    return jobs


def text_graphs(text, manifest):
    """Return graph names by text execution stage, including scalar tails."""
    width = manifest.get('prefill_rows', 0)
    fused = set(manifest.get('fused_layers', ()))
    prefill_layers = set(manifest.get('prefill_layers', ()))
    stages = {
        'input': {'token_embedding', 'text_positions', 'ple_ids',
                  *(f'ple_head_{i:02d}' for i in range(16))},
        'output': {'qwen4_output_mix', 'pick_token',
                   *(f'qwen4_logits_{i}'
                     for i in range(0, text['vocab_size'], manifest['logits_slab']))},
    }
    for layer, kind in enumerate(text['layer_types']):
        names = set()
        if layer == 0:
            names.add('qwen4_dense_0_8')
        if layer in fused:
            names.add(f'qwen4_layer_{layer}')
        else:
            names.update({f'qwen4_dense_{layer}_1', 'qwen4_route', 'qwen4_merge'})
        if layer in prefill_layers or layer not in fused:
            names.add(f'qwen4_experts_{layer}_1')
        if layer in prefill_layers:
            names.update({f'qwen4_prefill_layer_{layer}_{width}', f'qwen4_merge_{width}'})
        if kind == 'full_attention':
            names.update({
                'qsa_select', 'attention_residual', f'qwen4_sparse_gate_{layer}',
                f'qsa_group_{layer}', f'qsa_project_decode_{layer}', f'qsa_attend_{layer}',
            })
        stages[layer] = names
    return stages


def validate_text_graphs(names, text, manifest):
    missing = set.union(*text_graphs(text, manifest).values()).difference(names)
    if missing:
        raise ValueError(f'Missing Qwen4 text graphs: {", ".join(sorted(missing))}')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('checkpoint', type=Path)
    cli.add_argument('volume', type=Path, help='Verified reference volume')
    cli.add_argument('output', type=Path, help='New deployment directory')
    cli.add_argument('--lexical',
                     type=Path,
                     help='Reuse a validated complete 17-network lexical BModel')
    cli.add_argument('--compact-text', action='store_true',
                     help='Use grouped W8 for supported decoder and vocabulary matrices')
    cli.add_argument('--ple-bits', type=int, choices=(3, 4), default=3)
    cli.add_argument('--fit-ple-scale', action='store_true',
                     help='Fit lexical row scales when rebuilding PLE from the checkpoint')
    cli.add_argument('--embedding', choices=('bf16', 'w4', 'w8'), default='bf16')
    cli.add_argument('--fuse-decode', action='store_true',
                     help='Join scalar compact-text layers 1–39 in the TPU graph')
    cli.add_argument('--prefill-rows', default=0, type=int,
                     help='Compile this many prompt rows per block')
    cli.add_argument('--prefill-linear-prefix', action='store_true',
                     help='Enable block graphs only before the first sparse attention layer')
    cli.add_argument('--capacity', default=2304, type=int)
    cli.add_argument('--jobs', default=1, type=int)
    args = cli.parse_args()
    if args.lexical and (args.fit_ple_scale or args.ple_bits != 3):
        cli.error('Lexical precision options require rebuilding the lexical weights')
    if args.fuse_decode and not args.compact_text:
        cli.error('--fuse-decode requires --compact-text')
    if args.prefill_linear_prefix and not args.prefill_rows:
        cli.error('--prefill-linear-prefix requires --prefill-rows')
    if args.prefill_rows:
        if not args.compact_text:
            cli.error('--prefill-rows requires --compact-text')
        try:
            validate_width(args.prefill_rows)
        except ValueError as error:
            cli.error(str(error))
    if args.jobs < 1:
        cli.error('--jobs must be positive')
    args.checkpoint, args.volume, args.output = (p.resolve() for p in (args.checkpoint, args.volume,
                                                                       args.output))
    if args.lexical:
        args.lexical = args.lexical.resolve(strict=True)
    config = json.loads((args.checkpoint / 'config.json').read_text())
    t, v = config['text_config'], config['vision_config']
    if t['ple_layer_ids'] != [2] or t['layer_types'][0] != 'linear_attention':
        cli.error('Unexpected Qwen4 lexical or first-layer layout')
    if args.capacity < t['indexer_budget']:
        cli.error('Capacity must cover the indexer budget')
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        work = Path(tmp)
        output = work / 'deployment'
        output.mkdir()
        layers = range(len(t['layer_types']))
        fused_layers = list(layers[1:]) if args.fuse_decode else []
        if fused_layers:
            from routing import compile_routing
            from utils.mlir_shell import mlir_lowering
            controls = work / 'routing'
            controls.mkdir()
            with working_in(controls):
                compile_routing(t)
                for name, mode in [('route', 'F32'), ('merge', 'BF16')]:
                    mlir_lowering(f'qwen4_{name}.mlir', f'{name}.mlir', mode, 'cv84x6', num_core=1)
        prefill_layers = []
        if args.prefill_rows:
            prefill_layers = select_prefill_layers(t['layer_types'], args.prefill_linear_prefix)
            from prefill import compile_routing as compile_prefill_routing
            from utils.mlir_shell import mlir_lowering
            rows = args.prefill_rows
            controls = work / 'prefill-routing'
            controls.mkdir()
            with working_in(controls):
                compile_prefill_routing(t, rows)
                mlir_lowering(f'qwen4_route_{rows}.mlir', f'route_{rows}.mlir', 'F32',
                              'cv84x6', num_core=1)
        jobs = decoder_jobs(layers, fused_layers, prefill_layers)
        jobs += [('sparse', i) for i, kind in enumerate(t['layer_types'])
                 if kind == 'full_attention']
        jobs += [('output', i) for i in ['mix', *range(0, t['vocab_size'], 16384)]]
        jobs += [('vision', s) for s in ['stem', *range(v['depth']), 'merger']]
        jobs += [('embedding', 0), ('controls', 0)]
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            stages = pool.map(build_stage, [(k, i, args, work) for k, i in jobs])
            parts = [file for stage in stages for file in stage]
        if prefill_layers:
            parts.append(work / 'prefill-routing' / f'qwen4_merge_{args.prefill_rows}.bmodel')
        lexical = work / 'lexical.bmodel'
        if args.lexical:
            copyfile(args.lexical, lexical)
        else:
            subprocess.run(
                [sys.executable,
                 Path(__file__).with_name('full.py'), args.volume, lexical,
                 '--ple-bits', str(args.ple_bits), *(['--fit-ple-scale'] if args.fit_ple_scale else [])],
                check=True, env={**os.environ, 'PYTHONPATH': os.pathsep.join(sys.path)})
        subprocess.run(['model_tool', '--combine', *parts, lexical, '-o', output / 'model.bmodel'],
                       check=True)
        names = set(graph_names(output / 'model.bmodel'))
        expected = {f'ple_head_{i:02d}' for i in range(16)} | {'ple_ids'} | {p.stem for p in parts}
        if names != expected:
            raise ValueError(f'Network inventory differs: {names ^ expected}')
        manifest = dict(model='model.bmodel', capacity=args.capacity, tile=1, grid=[16, 16],
                        logits_slab=16384, indexer='tpu-qsa', network_count=len(names))
        if fused_layers:
            manifest['fused_layers'] = fused_layers
        if prefill_layers:
            manifest.update(prefill_rows=args.prefill_rows, prefill_layers=prefill_layers)
        validate_text_graphs(names, t, manifest)
        (output / 'model-manifest.json').write_text(json.dumps(manifest, indent=2))
        (output / 'config').mkdir()
        for name in ('config.json', 'preprocessor_config.json', 'tokenizer_config.json',
                     'generation_config.json', 'tiktoken.model'):
            copyfile(args.volume / 'config' / name, output / 'config' / name)
        output.rename(args.output)


if __name__ == '__main__':
    main()
