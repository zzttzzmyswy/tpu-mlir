"""Compile the single-row Qwen4 MoE router and residual merge for CV84X6."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn


class DispatchExperts(nn.Module):
    """Return selected experts and their normalized gate weights in accumulation order."""

    def __init__(self, top_k):
        super().__init__()
        self.top_k = top_k

    def forward(self, logits):
        probabilities, selected = logits.float().softmax(-1).topk(self.top_k)
        weights = probabilities / probabilities.sum(-1, keepdim=True)
        # Expert IDs are unique and exactly representable as FP32 on CV84X6.
        sorted_ids, order = selected.float().neg().topk(self.top_k)
        return sorted_ids.neg().int(), weights.gather(-1, order)


class MergeExperts(nn.Module):
    """Apply the model's BF16 rounding after every ordered addition and residual update."""

    def __init__(self, top_k):
        super().__init__()
        self.top_k = top_k

    def forward(self, experts, weights, shared, injection, skip):
        contributions = experts.bfloat16() * weights.bfloat16().unsqueeze(-1)
        total = contributions[:, 0]
        for i in range(1, self.top_k):
            total = total + contributions[:, i]
        merged = total + shared.bfloat16()
        update = injection.bfloat16().unsqueeze(-1) * merged.unsqueeze(1)
        return (skip.bfloat16() + update.flatten(1)).float()


def compile_routing(cfg):
    from full import compile_io

    width, streams = cfg['hidden_size'], cfg['hc_count']
    k = cfg['num_experts_per_tok']
    compile_io('qwen4_route', DispatchExperts(k), torch.zeros(1, cfg['num_experts']),
               ['logits'], ['expert_ids', 'weights'])
    compile_io('qwen4_merge', MergeExperts(k),
               (torch.zeros(1, k, width), torch.zeros(1, k), torch.zeros(1, width),
                torch.zeros(1, streams), torch.zeros(1, streams * width)),
               ['experts', 'weights', 'shared', 'injection', 'skip'], ['residual'], precision='BF16')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path, help='Official config.json')
    args = parser.parse_args()
    compile_routing(json.loads(args.config.read_text())['text_config'])


if __name__ == '__main__':
    main()
