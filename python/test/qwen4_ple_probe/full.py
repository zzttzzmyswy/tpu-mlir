"""Build all Qwen4 lexical heads into one CV84X6 BModel from a provisioned volume."""
import argparse
import json
import os
from pathlib import Path
from lookup import render_lookup
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch

from llm.Qwen4Ple import Qwen4PleVolume
from llm.Qwen4TpuPle import PleHash, pack_ple_planes
from utils.mlir_shell import mlir_to_model


class RowIndices(PleHash):

    def forward(self, windows):
        # Each contiguous output row can be bound directly as a head's index tensor.
        return super().forward(windows).transpose(0, 1).int()


def compile_io(name, net, args, inputs, outputs, precision='F32'):
    torch.onnx.export(net,
                      args,
                      name + '.onnx',
                      input_names=inputs,
                      output_names=outputs,
                      opset_version=13,
                      dynamo=False)
    subprocess.run([
        'model_transform.py', '--model_name', name, '--model_def', name + '.onnx', '--mlir',
        name + '.mlir'
    ],
                   check=True)
    subprocess.run([
        'model_deploy.py', '--mlir', name + '.mlir', '--chip', 'cv84x6', '--num_core', '1',
        '--quantize', precision, '--model', name + '.bmodel'
    ],
                   check=True)


def pack_head(volume, start, count, *, bits=3, fit_scale=False):
    packed = np.empty((count, bits, 16), np.uint8)
    scales = np.empty((count, 1), np.float16)
    end = start + count
    written = 0
    for table in volume.tables:
        first = table['first_row']
        lo, hi = max(first, start), min(first + table['rows'], end)
        if lo >= hi:
            continue
        offset = table['byte_offset'] + (lo - first) * volume.width
        raw = np.memmap(volume.files[table['file']],
                        mode='r',
                        dtype='<u2',
                        offset=offset,
                        shape=(hi - lo, 128))
        for i in range(0, len(raw), 4096):
            values = (raw[i:i + 4096].astype(np.uint32) << 16).view(np.float32)
            dest = slice(lo - start + i, lo - start + i + len(values))
            packed[dest], scales[dest] = pack_ple_planes(values, bits, fit_scale=fit_scale)
        written += hi - lo
    if written != count:
        raise ValueError('Head extends outside the official lexical tables')
    return packed, scales


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('volume', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--ple-bits', type=int, choices=(3, 4), default=3)
    parser.add_argument('--fit-ple-scale', action='store_true',
                        help='Fit a signed FP16 scale to each lexical row')
    args = parser.parse_args()
    source, output = args.volume.resolve(), args.output.resolve()
    text = json.loads((source / 'config/config.json').read_text())['text_config']
    controls = json.loads((source / 'config/ple-controls.json').read_text())
    widths, offsets = controls['ngram_heads_vocab_sizes'], controls['ngram_heads_offsets']
    eos = text['eos_token_id']
    net = RowIndices(controls['layer_multipliers'], widths,
                     eos[0] if isinstance(eos, list) else eos, text['vocab_size'])
    names = [f'ple_head_{i:02d}' for i in range(len(widths))]
    if output.exists():
        raise FileExistsError(output)
    # Keep only the current head's compiler intermediates. The final combine
    # needs the individual BModels but none of the original checkpoint shards.
    with TemporaryDirectory(dir=output.parent) as temporary:
        build = Path(temporary)
        original = Path.cwd()
        try:
            os.chdir(build)
            compile_io('ple_ids', net, torch.zeros(8, 3, dtype=torch.int32), ['window'],
                       ['row_ids'])
            with Qwen4PleVolume(source / 'ple-shards',
                                source / 'verification/ple-layout.json') as volume:
                if (volume.width != 256 or offsets != list(np.cumsum([0] + widths[:-1]))
                        or sum(widths) > volume.total):
                    raise ValueError('Expected official 128-channel lexical tables')
                bits = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None],
                                     axis=1,
                                     bitorder='little')
                # The physical checkpoint pads the last table past the hashed vocabulary.
                # Embed those rows too; the hash still uses the official widths.
                counts = widths[:-1] + [volume.total - offsets[-1]]
                for name, start, count in zip(names, offsets, counts):
                    with TemporaryDirectory(dir=build) as work:
                        os.chdir(work)
                        pairs, scales = pack_head(volume, start, count, bits=args.ple_bits,
                                                  fit_scale=args.fit_ple_scale)
                        weights = np.array([1 << i for i in range(args.ple_bits)], dtype=np.float32)
                        weights[-1] *= -1
                        np.savez(name + '.npz',
                                 pairs=pairs,
                                 scales=scales.view(np.uint16),
                                 bits=bits.astype(np.float32),
                                 bit_weights=weights.reshape(1, args.ple_bits, 1, 1))
                        del pairs, scales
                        previous = len(names) - 1 if name == names[-1] else 0
                        Path('input.mlir').write_text(
                            render_lookup(name, count, previous, bits=args.ple_bits))
                        mlir_to_model(tpu_mlir='input.mlir',
                                      final_mlir='final.mlir',
                                      bmodel_path=str(build / (name + '.bmodel')),
                                      disable_layer_group=True)
                        os.chdir(build)
            models = [name + '.bmodel' for name in ('ple_ids', *names)]
            subprocess.run(['model_tool', '--combine', *models, '-o', 'lexical.bmodel'], check=True)
            os.link(build / 'lexical.bmodel', output)
        finally:
            os.chdir(original)


if __name__ == '__main__':
    main()
