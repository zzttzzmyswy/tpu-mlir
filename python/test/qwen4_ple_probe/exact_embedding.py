"""Compile a native BF16 lookup from the official little-endian embedding table."""
from pathlib import Path

import numpy as np
from utils.mlir_shell import mlir_to_model


def compile_embedding(volume, config):
    vocab, width = config.vocab_size, config.hidden_size
    path = Path(volume) / 'cpu/embedding.bf16'
    if path.stat().st_size != vocab * width * 2:
        raise ValueError('Embedding file size differs from the official configuration')
    data = np.memmap(path, mode='r', dtype='<u2', shape=(vocab, width))
    np.savez('embedding-raw.npz', bf16=data)
    template = Path(__file__).with_name('exact_embedding.mlir.in').read_text()
    Path('embedding.mlir').write_text(
        template.replace('$VOCAB', str(vocab)).replace('$WIDTH', str(width)))
    mlir_to_model(tpu_mlir='embedding.mlir',
                  final_mlir='embedding-final.mlir',
                  bmodel_path='token_embedding.bmodel',
                  disable_layer_group=True)
