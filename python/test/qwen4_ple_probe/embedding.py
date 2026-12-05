"""Compile the official 2048-channel token embedding with one W4 scale per 128 channels."""
import argparse
import json
from pathlib import Path
from string import Template

import numpy as np

from llm.Qwen4TpuPle import pack_rows
from utils.mlir_shell import mlir_to_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('volume', type=Path)
    args = parser.parse_args()
    config = json.loads((args.volume / 'config/config.json').read_text())['text_config']
    width, vocab = config['hidden_size'], config['vocab_size']
    path = args.volume / 'cpu/embedding.bf16'
    if width != 2048 or path.stat().st_size != 2 * width * vocab:
        parser.error('Expected the official BF16 [vocab, 2048] embedding')
    raw = np.memmap(path, mode='r', dtype='<u2', shape=(vocab, width))
    pairs = np.empty((vocab, width // 2), np.uint8)
    scales = np.empty((vocab, width // 128), np.float16)
    for start in range(0, vocab, 128):
        rows = (raw[start:start + 128].astype(np.uint32) << 16).view(np.float32)
        codes, scale = pack_rows(rows.reshape(-1, 128))
        target = slice(start, start + len(rows))
        pairs[target] = codes.reshape(len(rows), -1)
        scales[target] = scale.reshape(len(rows), -1)
    byte = np.arange(256, dtype=np.int32)
    nibbles = np.stack(((byte & 15) ^ 8, (byte >> 4) ^ 8), axis=1) - 8
    np.savez('token_embedding.npz',
             pairs=pairs,
             scales=scales.view(np.uint16),
             nibbles=nibbles.astype(np.float32))
    template = Template(Path(__file__).with_name('embedding.mlir.in').read_text())
    Path('embedding.mlir').write_text(template.substitute(vocab=vocab))
    mlir_to_model(tpu_mlir='embedding.mlir',
                  final_mlir='final.mlir',
                  bmodel_path='token_embedding.bmodel',
                  disable_layer_group=True)


if __name__ == '__main__':
    main()
