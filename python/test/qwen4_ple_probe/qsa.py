"""Compile a batch-one QSA probe with FP32 vector reductions on CV84X6."""
import argparse
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import torch
from torch import nn

from llm.ModelHandle import SafetensorsModelHandle
from llm.Qwen4QsaConverter import QsaScores


class ProjectGroup(QsaScores):
    """Project one compression group and return normalized queries and one complete key."""

    def forward(self, hidden, cos, sin):
        weight = torch.cat((self.q_weight, self.k_weight))
        projected = (hidden[:, None, :] * weight).sum(-1)
        q, k = projected.split((self.heads * self.dim, self.dim), dim=-1)
        q = self.norm_rope(q.reshape(self.group, self.heads, self.dim), self.q_scale,
                           cos[:, None, :], sin[:, None, :])
        k = self.norm_rope(k.mean(0, keepdim=True), self.k_scale, cos[:1], sin[:1])
        return q, k


class SelectBlocks(nn.Module):
    """Score compressed keys for one query and expand selected blocks to physical positions."""

    def __init__(self, config, capacity):
        super().__init__()
        self.group = config.indexer_compress_ratio
        self.k = config.indexer_budget // self.group
        self.dim = config.indexer_head_dim
        if self.k < 1 or capacity < config.indexer_budget or capacity > 2**24:
            raise ValueError(
                'Capacity must fit the block budget and exact FP32 position arithmetic')
        groups = (capacity + self.group - 1) // self.group
        self.register_buffer('groups', torch.arange(groups, dtype=torch.float32))
        self.register_buffer('lanes', torch.arange(self.group, dtype=torch.float32))

    def forward(self, query, keys, count):
        scores = (query[:, None, :] * keys).sum(-1).relu().sum(0) * (self.dim**-0.5)
        complete = torch.floor(count / self.group)
        masked = torch.where(self.groups < complete, scores, -1.)
        if torch.onnx.is_in_onnx_export():
            best = masked.topk(self.k, sorted=True).indices
        else:
            best = masked.argsort(descending=True, stable=True)[:self.k]
        positions = (best.float()[:, None] * self.group + self.lanes).flatten()
        valid = torch.where(positions < complete * self.group, positions, -1.)
        tail = complete * self.group + self.lanes[:-1]
        return torch.cat((valid, torch.where(tail < count, tail, -1.)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path, help='official config and indexer safetensors')
    parser.add_argument('--layer', type=int, default=3)
    parser.add_argument('--capacity', type=int, default=2304)
    args = parser.parse_args()
    config = SimpleNamespace(**json.loads((args.checkpoint /
                                           'config.json').read_text())['text_config'])
    loader = SafetensorsModelHandle(str(args.checkpoint))
    project = ProjectGroup(config, args.layer, loader)
    select = SelectBlocks(config, args.capacity)
    group, width, heads = project.group, project.dim, project.heads
    rotary = int(config.head_dim * config.rope_parameters['partial_rotary_factor'])
    nets = [
        ('qsa_group', project, (torch.zeros(group, config.hidden_size), torch.zeros(group, rotary),
                                torch.zeros(group, rotary)), ['hidden', 'cos',
                                                              'sin'], ['queries',
                                                                       'compressed_key']),
        ('qsa_select', select, (torch.zeros(heads, width), torch.zeros(len(select.groups), width),
                                torch.ones(1)), ['query', 'keys', 'count'], ['indices']),
    ]
    for name, net, values, inputs, outputs in nets:
        torch.onnx.export(net,
                          values,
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
            '--quantize', 'F32', '--model', name + '.bmodel'
        ],
                       check=True)
    subprocess.run([
        'model_tool', '--combine', 'qsa_group.bmodel', 'qsa_select.bmodel', '-o',
        'qsa_vector.bmodel'
    ],
                   check=True)


if __name__ == '__main__':
    main()
