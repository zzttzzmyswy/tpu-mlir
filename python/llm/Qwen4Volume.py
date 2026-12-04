"""Build a read-only Qwen4 package from the checkpoint and the verified PLE layout."""
from copy import copy
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

from llm.Qwen4Output import export_output_stage
from llm.Qwen4Ple import Qwen4PleVolume
from llm.Qwen4RoutedExperts import export_experts
from llm.Qwen4SplitAttention import export_split_attention
from llm.Qwen4Trunk import export_dense
from llm.Qwen4Vision import export_vision_stage


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _stage_ple_file(checkpoint, output, item, staging, reader):
    source = output if output.is_file() else checkpoint / output.name
    st = source.stat()
    if st.st_size != item['size'] or file_hash(source) != item['sha256']:
        raise ValueError(f'PLE source identity mismatch for {output.name}')
    # A hard link keeps the checkpoint's ownership and access mode. Only reuse
    # its inode when the same accounts can read a normally created volume file.
    readers = reader.st_mode & 0o444
    can_link = ((st.st_mode & 0o444) == readers and
                (readers & 0o004 or st.st_uid == reader.st_uid) and
                (readers & 0o004 or not readers & 0o040 or st.st_gid == reader.st_gid))
    if can_link and source == output:
        return
    tmp = staging / output.name
    if can_link:
        try:
            os.link(source, tmp)
        except OSError:
            shutil.copyfile(source, tmp)
    else:
        shutil.copyfile(source, tmp)
    if file_hash(tmp) != item['sha256']:
        raise OSError(f'Failed to stage {output.name}')
    tmp.replace(output)


def stage_ple(checkpoint, volume, layout_path):
    spec = json.loads(Path(layout_path).read_text())
    dest = volume / 'ple-shards'
    dest.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=dest) as tmp:
        staging = Path(tmp)
        with (staging / '.reader-mode').open('xb') as probe:
            reader = os.fstat(probe.fileno())
        for item in spec['files']:
            name = item['file']
            if name != Path(name).name:
                raise ValueError('Invalid shard filename')
            _stage_ple_file(checkpoint, dest / name, item, staging, reader)
    with Qwen4PleVolume(dest, layout_path):
        pass
    verify = volume / 'verification'
    verify.mkdir(exist_ok=True)
    target = verify / 'ple-layout.json'
    if Path(layout_path).resolve() != target.resolve():
        shutil.copyfile(layout_path, target)
    return spec['revision']


def prepare_host_weights(c, loader, volume):
    """Retain checkpoint BF16 for storage. Only the indexer expands its weights to FP32."""
    keys = {}
    for layer, kind in enumerate(c.layer_types):
        if kind != 'full_attention':
            continue
        prefix = f'model.language_model.layers.{layer}.'
        for sub in ('attn_hyper_connection.hc_norm.weight',
                    'attn_hyper_connection.input_mix_weight_down.weight',
                    'attn_hyper_connection.input_mix_weight_up.weight',
                    'attn_hyper_connection.block_inject_weight.weight',
                    'self_attn.indexer.index_qk_proj.weight',
                    'self_attn.indexer.q_layernorm.weight', 'self_attn.indexer.k_layernorm.weight'):
            name = prefix + sub
            keys[name] = torch.from_numpy(loader.read(name)).bfloat16()
    for layer in c.ple_layer_ids:
        prefix = f'model.language_model.layers.{layer-1}.ple.ple_embedding.'
        for name in ('layer_multipliers', 'ngram_heads_vocab_sizes', 'ngram_heads_offsets'):
            keys[prefix + name] = torch.from_numpy(loader.read(prefix + name))
    sidecar = volume / 'cpu'
    sidecar.mkdir(exist_ok=True)
    control = sidecar / 'control.safetensors.incoming'
    embedding = sidecar / 'embedding.bf16.incoming'
    save_file(keys, str(control))
    with embedding.open('wb') as f:
        for start in range(0, c.vocab_size, 1024):
            rows = loader.read_rows('model.language_model.embed_tokens.weight', start,
                                    min(start + 1024, c.vocab_size))
            if rows.dtype != torch.bfloat16 or rows.shape[1] != c.hidden_size:
                raise ValueError('Expected native BF16 token embeddings')
            f.write(rows.view(torch.int16).numpy().astype('<i2', copy=False).tobytes())
    # safetensors creates an owner-only file. Give the model's readers access
    # to the controls while preserving the provisioning account's umask.
    control.chmod((control.stat().st_mode & 0o600) | (embedding.stat().st_mode & 0o044))
    control.replace(sidecar / 'control.safetensors')
    embedding.replace(sidecar / 'embedding.bf16')


def combine(files, output):
    tmp = output.with_name(output.stem + '.incoming.bmodel')
    subprocess.run(['model_tool', '--combine', *map(str, files), '-o', str(tmp)], check=True)
    tmp.replace(output)


def build_volume(args, cfg, loader):
    import fcntl
    volume = Path(args.out_dir)
    volume.mkdir(parents=True, exist_ok=True)
    if volume.resolve() == Path(args.model_path).resolve():
        raise ValueError('The checkpoint and output volume must be separate directories')
    with (volume / '.build.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (volume / 'model-manifest.json').exists():
            raise FileExistsError('This volume already contains a published model manifest')
        return _build_volume(args, cfg, loader, volume)


def _build_volume(args, cfg, loader, volume):
    c = cfg.text_config
    checkpoint = Path(args.model_path)
    layout = Path(args.qwen4_offline_layout)
    prepare_host_weights(c, loader, volume)
    config_dir = volume / 'config'
    config_dir.mkdir(exist_ok=True)
    for f in checkpoint.iterdir():
        if f.is_file() and (f.suffix == '.py' or f.name in {
                'config.json', 'tokenizer_config.json', 'tiktoken.model', 'generation_config.json',
                'processor_config.json', 'preprocessor_config.json',
                'video_preprocessor_config.json', 'LICENSE'
        }):
            shutil.copyfile(f, config_dir / f.name)
    tile = args.chunk_length or 8
    cores = args.num_core or 4
    vision = cfg.vision_config
    if any(n <= 0 or n % (vision.patch_size * vision.spatial_merge_size) for n in args.max_shape):
        raise ValueError('Image dimensions must align to the patch merge grid')
    grid = tuple(n // vision.patch_size for n in reversed(args.max_shape))
    width = int(c.head_dim * c.rope_parameters['partial_rotary_factor'])
    with TemporaryDirectory(dir=volume, prefix='.compile-') as workdir:
        work = Path(workdir)
        models = []
        for layer, kind in enumerate(c.layer_types):
            # Drop ONNX, MLIR and extra packed coefficients after combining both tile sizes.
            with TemporaryDirectory(dir=work) as stage:
                opt = copy(args)
                opt.out_dir = stage
                opt.quantize = 'bf16'
                opt.qwen4_precision = 'native-dense'
                opt.qwen4_trunk_layer = opt.qwen4_experts_layer = layer
                for rows in sorted({1, tile}):
                    opt.chunk_length = rows
                    export_dense(opt, c, loader)
                    export_experts(opt, c, loader)
                if kind == 'full_attention':
                    opt.chunk_length = tile
                    opt.qsa_attention_layer = layer
                    export_split_attention(opt, c, loader, width)
                models.append(work / f'decoder-{layer}.bmodel')
                combine(sorted(Path(stage).glob('*/*.bmodel')), models[-1])
        for stage in ['stem', *map(str, range(vision.depth)), 'merger']:
            models.append(export_vision_stage(vision, loader, stage, grid, work, cores))
        slab = 16384
        for start in [None, *range(0, c.vocab_size, slab)]:
            models.append(export_output_stage(c, loader, start, work, cores, slab))
        combine(models, volume / 'qwen4.bmodel')
    publish_manifest(volume, checkpoint, layout, args.seq_length, tile, grid, slab)


def expected_networks(config, tile, slab):
    text = config['text_config']
    names = {'qwen4_vision_stem', 'qwen4_vision_merger', 'qwen4_output_mix'}
    for layer, kind in enumerate(text['layer_types']):
        for rows in {1, tile}:
            names.add(f'qwen4_dense_{layer}_{rows}')
            names.add(f'qwen4_experts_{layer}_{rows}')
        if kind == 'full_attention':
            for part in ('project', 'project_decode', 'attend'):
                names.add(f'qsa_{part}_{layer}')
            if tile > 1:
                names.add(f'qsa_attend_prefill_{layer}')
    names.update(f'qwen4_vision_{i}' for i in range(config['vision_config']['depth']))
    names.update(f'qwen4_logits_{i}' for i in range(0, text['vocab_size'], slab))
    return names


def publish_manifest(volume, checkpoint, layout, capacity, tile, grid, slab):
    """Publish the inventory after checking complete files and the combined CV84X6 model."""
    revision = stage_ple(checkpoint, volume, layout)
    info = subprocess.check_output(
        ['model_tool', '--info', str(volume / 'qwen4.bmodel')], text=True)
    config = json.loads((volume / 'config/config.json').read_text())
    expected = expected_networks(config, tile, slab)
    actual = re.findall(r'^net \d+: \[([^\]]+)\]', info, re.MULTILINE)
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError(f'Combined model network inventory differs: '
                         f'missing={sorted(expected - set(actual))}, '
                         f'unexpected={sorted(set(actual) - expected)}')
    (volume / 'verification/compiled-model.info').write_text(info)
    memory = re.search(r'device mem size: (\d+) \(weight: (\d+), instruct: (\d+), runtime: (\d+)\)',
                       info)
    if not memory:
        raise ValueError('The compiler did not report combined device memory')
    requirements = dict(
        zip(('total', 'weights', 'instructions', 'workspace'), map(int, memory.groups())))
    manifest = dict(revision=revision,
                    model='qwen4.bmodel',
                    capacity=capacity,
                    tile=tile,
                    grid=grid,
                    logits_slab=slab,
                    network_count=len(actual),
                    precision='native-dense',
                    indexer='cpu-fp32-stable',
                    compiler_device_bytes=requirements,
                    files={})
    for root in (volume / 'config', volume / 'cpu', volume / 'ple-shards', volume / 'verification'):
        for f in sorted(root.iterdir()):
            if f.is_file():
                manifest['files'][str(f.relative_to(volume))] = dict(bytes=f.stat().st_size,
                                                                     sha256=file_hash(f))
    f = volume / 'qwen4.bmodel'
    manifest['files'][f.name] = dict(bytes=f.stat().st_size, sha256=file_hash(f))
    temp = volume / 'model-manifest.json.incoming'
    temp.write_text(json.dumps(manifest, indent=2))
    temp.replace(volume / 'model-manifest.json')
