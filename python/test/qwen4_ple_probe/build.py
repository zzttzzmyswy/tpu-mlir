"""Compile real Qwen4 lexical hash and packed lookup probes for CV84X6."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from lookup import render_lookup

import numpy as np
import torch

from llm.Qwen4Ple import Qwen4PleVolume
from llm.Qwen4TpuPle import PleHash, pack_rows, pack_three_bit_rows
from utils.mlir_shell import mlir_to_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('volume', type=Path, help='read-only Qwen4 offline volume')
    parser.add_argument('--boundary', type=int, default=1, help='first table after the split')
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    config = args.volume / 'config'
    text = json.loads((config / 'config.json').read_text())['text_config']
    controls = json.loads((config / 'ple-controls.json').read_text())
    eos = text['eos_token_id']
    net = PleHash(controls['layer_multipliers'], controls['ngram_heads_vocab_sizes'],
                  eos[0] if isinstance(eos, list) else eos, text['vocab_size'])
    torch.onnx.export(net,
                      torch.zeros(8, 3, dtype=torch.int32),
                      'ple_hash.onnx',
                      input_names=['window'],
                      output_names=['head_local'],
                      opset_version=13,
                      dynamo=False)

    layout = args.volume / 'verification/ple-layout.json'
    with Qwen4PleVolume(args.volume / 'ple-shards', layout) as volume:
        if not 0 < args.boundary < len(volume.starts) or volume.width != 256:
            parser.error('expected a boundary between two official 128-channel PLE tables')
        boundary = volume.starts[args.boundary]
        raw = volume.read_bf16(np.arange(boundary - 512, boundary + 512))
    rows = (raw.astype(np.uint32) << 16).view(np.float32)
    pairs, scale = pack_rows(rows)
    np.savez('ple_gather_weights.npz',
             pairs=pairs ^ 0x88,
             scales=scale.astype(np.float32),
             zeros=np.full(scale.shape, 8, dtype=np.uint8))
    byte = np.arange(256, dtype=np.int32)
    nibbles = np.stack(((byte & 15) ^ 8, (byte >> 4) ^ 8), axis=1) - 8
    # The lowered weight archive stores raw 16-bit float bit patterns.
    np.savez('ple_portable.npz',
             pairs=pairs,
             scales=scale.view(np.uint16),
             nibbles=nibbles.astype(np.float32))
    planes, plane_scale = pack_three_bit_rows(rows)
    bits = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder='little')
    np.savez('ple_three.npz',
             pairs=planes,
             scales=plane_scale.view(np.uint16),
             bits=bits.astype(np.float32),
             bit_weights=np.array([1, 2, -4], dtype=np.float32).reshape(1, 3, 1, 1))
    Path('ple_three_tpu.mlir').write_text(render_lookup('ple_three', len(rows)))
    for template in ('ple_gather.mlir', 'ple_portable_tpu.mlir'):
        shutil.copyfile(source / template, Path(template))

    subprocess.run([
        'model_transform.py', '--model_name', 'ple_hash', '--model_def', 'ple_hash.onnx', '--mlir',
        'ple_hash.mlir'
    ],
                   check=True)
    for name, precision in [('ple_hash', 'F32'), ('ple_gather', 'F16')]:
        subprocess.run([
            'model_deploy.py', '--mlir', name + '.mlir', '--chip', 'cv84x6', '--num_core', '4',
            '--quantize', precision, '--model', name + '.bmodel'
        ],
                       check=True)
    for name in ('ple_portable', 'ple_three'):
        mlir_to_model(tpu_mlir=name + '_tpu.mlir',
                      final_mlir=name + '_final.mlir',
                      bmodel_path=name + '.bmodel',
                      disable_layer_group=True)
    subprocess.run([
        'model_tool', '--combine', 'ple_hash.bmodel', 'ple_portable.bmodel', 'ple_three.bmodel',
        '-o', 'ple_probe.bmodel'
    ],
                   check=True)


if __name__ == '__main__':
    main()
