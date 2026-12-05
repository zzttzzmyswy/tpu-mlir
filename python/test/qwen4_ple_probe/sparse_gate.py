"""Compile one sparse layer's pre-attention gate using the checkpoint's FP32 projections."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class SparseGate(nn.Module):
    """Normalize the four residual streams, mix their channels and compute injection weights."""

    def __init__(self, streams, epsilon, norm_weight, down, up, injection):
        super().__init__()
        self.streams = streams
        self.epsilon = epsilon
        self.register_buffer('norm_weight', 1 + norm_weight)
        self.register_buffer('down', down)
        self.register_buffer('up', up)
        self.register_buffer('injection', injection)

    @staticmethod
    def project(data, weight):
        return (data.unsqueeze(1) * weight).sum(-1)

    def forward(self, residual):
        streams = residual.reshape(residual.shape[0], self.streams, -1)
        norm = (streams * (streams.square().mean(-1, keepdim=True) + self.epsilon).rsqrt())
        norm = norm.flatten(1) * self.norm_weight
        down = F.silu(self.project(norm, self.down) / self.streams)
        mix = self.project(down, self.up).sigmoid()
        mixed = (mix * norm).reshape_as(streams).mean(1)
        injection = 2 * (self.project(norm, self.injection) / self.streams).sigmoid()
        return mixed, injection


def main():
    from full import compile_io
    from llm.ModelHandle import SafetensorsModelHandle

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--layer', type=int, required=True)
    args = parser.parse_args()
    config = json.loads((args.checkpoint / 'config.json').read_text())['text_config']
    if (not 0 <= args.layer < len(config['layer_types']) or
            config['layer_types'][args.layer] != 'full_attention'):
        parser.error('Expected a sparse attention layer')
    loader = SafetensorsModelHandle(str(args.checkpoint))
    prefix = f'model.language_model.layers.{args.layer}.attn_hyper_connection.'
    names = ('hc_norm', 'input_mix_weight_down', 'input_mix_weight_up', 'block_inject_weight')
    weights = [torch.from_numpy(loader.read(prefix + name + '.weight')).float() for name in names]
    streams = config['hc_count']
    model = SparseGate(streams, config['rms_norm_eps'], *weights)
    compile_io(f'qwen4_sparse_gate_{args.layer}', model,
               torch.zeros(config['indexer_compress_ratio'], streams * config['hidden_size']),
               ['residual'], ['mixed', 'injection'])


if __name__ == '__main__':
    main()
