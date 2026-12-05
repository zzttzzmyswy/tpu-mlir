"""Compile the official 2048-channel token embedding with one FP16 scale per 128 channels."""
import argparse
import json
from pathlib import Path
from string import Template

import numpy as np

from llm.Qwen4TpuPle import pack_rows
from utils.mlir_shell import mlir_to_model


def pack_embedding_groups(rows, bits):
    if bits == 4:
        return pack_rows(rows)
    if bits != 8:
        raise ValueError('Expected W4 or W8 embedding groups')
    scale = (np.abs(rows).max(axis=1, keepdims=True) / 127).astype(np.float16)
    code = np.rint(rows / np.maximum(scale.astype(np.float32), 1e-20)).clip(-127, 127)
    return (code + 128).astype(np.uint8), scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('volume', type=Path)
    parser.add_argument('--bits', type=int, choices=(4, 8), default=4)
    args = parser.parse_args()
    config = json.loads((args.volume / 'config/config.json').read_text())['text_config']
    width, vocab = config['hidden_size'], config['vocab_size']
    path = args.volume / 'cpu/embedding.bf16'
    if width != 2048 or path.stat().st_size != 2 * width * vocab:
        parser.error('Expected the official BF16 [vocab, 2048] embedding')
    raw = np.memmap(path, mode='r', dtype='<u2', shape=(vocab, width))
    per_byte = 8 // args.bits
    pairs = np.empty((vocab, width // per_byte), np.uint8)
    scales = np.empty((vocab, width // 128), np.float16)
    for start in range(0, vocab, 128):
        rows = (raw[start:start + 128].astype(np.uint32) << 16).view(np.float32)
        codes, scale = pack_embedding_groups(rows.reshape(-1, 128), args.bits)
        target = slice(start, start + len(rows))
        pairs[target] = codes.reshape(len(rows), -1)
        scales[target] = scale.reshape(len(rows), -1)
    byte = np.arange(256, dtype=np.int32)
    if args.bits == 4:
        nibbles = np.stack(((byte & 15) ^ 8, (byte >> 4) ^ 8), axis=1) - 8
    else:
        nibbles = (byte - 128)[:, None]
    np.savez('token_embedding.npz',
             pairs=pairs,
             scales=scales.view(np.uint16),
             nibbles=nibbles.astype(np.float32))
    template = Template(Path(__file__).with_name('embedding.mlir.in').read_text())
    Path('embedding.mlir').write_text(template.substitute(vocab=vocab, stored_width=width // per_byte,
                                                          codes_per_byte=per_byte))
    mlir_to_model(tpu_mlir='embedding.mlir',
                  final_mlir='final.mlir',
                  bmodel_path='token_embedding.bmodel',
                  disable_layer_group=True)


if __name__ == '__main__':
    main()
