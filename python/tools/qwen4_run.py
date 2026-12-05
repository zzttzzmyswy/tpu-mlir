"""Run greedy text or single-image turns on a local Qwen4 CModel package."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time

from PIL import Image
from filelock import FileLock


def load_tokenizer(folder):
    # The official tokenizer imports its encoder relatively. Its optional
    # structured-generation hook is not required for greedy inference.
    name = '_qwen4_volume_tokenizer'
    spec = importlib.util.spec_from_file_location(name,
                                                  folder / 'tokenization_qwen4.py',
                                                  submodule_search_locations=[str(folder)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.Qwen4Tokenizer.from_pretrained(str(folder), local_files_only=True)


def image_pixels(file, config, preprocess, grid):
    import numpy as np

    h, w = grid
    v = config['vision_config']
    p, m, t = v['patch_size'], v['spatial_merge_size'], v['temporal_patch_size']
    with Image.open(file) as im:
        im = im.convert('RGB').resize((w * p, h * p), Image.Resampling.BICUBIC)
        values = np.asarray(im).astype(np.float64) / 255.
    mean = np.asarray(preprocess['image_mean'], dtype=np.float32)
    std = np.asarray(preprocess['image_std'], dtype=np.float32)
    values = ((values - mean) / std).astype(np.float32).transpose(2, 0, 1)
    frames = np.repeat(values[None], t, axis=0)
    patches = frames.reshape(t, 3, h // m, m, p, w // m, m, p).transpose(2, 5, 3, 6, 1, 0, 4, 7)
    return np.ascontiguousarray(patches.reshape(h * w, 3 * t * p * p))


def generate(directory, prompts, image, limit, output):
    # Match the pinned x86 oracle before torch initializes its BLAS kernels.
    # Different GEMM paths can reorder nearly equal FP32 scores between tile sizes.
    os.environ['MKL_CBWR'] = 'COMPATIBLE'
    import torch
    import model_runner as runner
    from llm.Qwen4VolumeSession import Qwen4VolumeSession
    directory = Path(directory)
    meta = json.loads((directory / 'model-manifest.json').read_text())
    config_dir = directory / 'config'
    config = json.loads((config_dir / 'config.json').read_text())
    tokenizer = load_tokenizer(config_dir)
    stops = json.loads((config_dir / 'generation_config.json').read_text())['eos_token_id']
    stops = set(stops if isinstance(stops, list) else [stops])
    required = meta.get('compiler_device_bytes', {}).get('total', 0)
    # The simulator defaults to 4 GiB. Use a power-of-two arena for larger models.
    arena = os.environ.setdefault('CMODEL_GLOBAL_MEM_SIZE',
                                  str(1 << max(32, required.bit_length())))
    with FileLock('/tmp/cmodel_so.lock'):
        runner.link_cmodel_so('CV84X6')
        runner.link_custom_so('CV84X6')
        runner.link_bmlib_so('CV84X6')
        import pyruntime_bm
        runner.bind_cmodel_so('CV84X6')
    torch.set_num_threads(1)

    def open_model(path):
        return pyruntime_bm.Model(path, 0, '')

    started = time.monotonic()
    session = Qwen4VolumeSession(directory, open_model)
    report = dict(revision=meta['revision'],
                  torch_threads=torch.get_num_threads(),
                  mkl_cbwr=os.environ['MKL_CBWR'],
                  load_seconds=time.monotonic() - started,
                  simulator_arena_bytes=int(arena, 0),
                  turns=[])
    messages = []
    consumed = []
    features = []
    if image:
        prep = json.loads((config_dir / 'preprocessor_config.json').read_text())
        pixels = image_pixels(image, config, prep, meta['grid'])
        started = time.monotonic()
        features = [session.image(pixels)]
        report['image'] = dict(sha256=hashlib.sha256(Path(image).read_bytes()).hexdigest(),
                               grid=meta['grid'],
                               features=list(features[0].shape),
                               seconds=time.monotonic() - started)
    try:
        for turn, prompt in enumerate(prompts):
            content = prompt
            if turn == 0 and image:
                content = [{'type': 'image'}, {'type': 'text', 'text': prompt}]
            messages.append({'role': 'user', 'content': content})
            rendered = tokenizer.apply_chat_template(messages, enable_thinking=False, tokenize=True)
            ids = []
            for token in rendered:
                repeat = len(features[0]) if features and token == config['image_token_id'] else 1
                ids.extend([int(token)] * repeat)
            if ids[:len(consumed)] != consumed:
                session.close()
                del session
                session = Qwen4VolumeSession(directory, open_model)
                consumed = []
            reused = len(consumed)
            if len(ids) + limit - 1 > session.capacity:
                raise ValueError('Prompt and requested generation exceed the compiled capacity')
            new_ids = ids[reused:]
            started = time.monotonic()
            logits = session.append(new_ids, features if config['image_token_id'] in new_ids else
                                    ())
            prefill = time.monotonic() - started
            consumed = list(ids)
            tokens = []
            times = []
            for i in range(limit):
                token = int(logits.argmax())
                tokens.append(token)
                if token in stops or i + 1 == limit:
                    break
                started = time.monotonic()
                logits = session.append([token])
                consumed.append(token)
                times.append(time.monotonic() - started)
            text = tokenizer.decode(tokens, skip_special_tokens=True)
            messages.append({'role': 'assistant', 'content': text})
            record = dict(prompt=prompt,
                          text=text,
                          generated_ids=tokens,
                          prompt_tokens=len(ids),
                          reused_tokens=reused,
                          prefill_seconds=prefill,
                          decode_seconds=times,
                          cache_tokens=session.length,
                          compressed_K_bytes=sum(a.indexer.cache.completed * a.indexer.cache.dim * 4
                                                 for a in session.attention.values()),
                          peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            report['turns'].append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
            if output:
                Path(output).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    finally:
        session.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--volume', required=True)
    parser.add_argument('--prompt',
                        action='append',
                        required=True,
                        help='Repeat for multi-turn reuse')
    parser.add_argument('--image', help='Image for the first turn')
    parser.add_argument('--max-new-tokens', type=int, default=16)
    parser.add_argument('--output', help='Write a JSON record outside the read-only model volume')
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error('max-new-tokens must be positive')
    generate(args.volume, args.prompt, args.image, args.max_new_tokens, args.output)
