"""Static single-image Qwen4 vision graphs in spatial-merge order."""
from llm import cv84x6 as cv
from pathlib import Path
import math
import subprocess

import torch
from torch import nn
import torch.nn.functional as F


def vision_positions(height, width, merge, head_dim, theta):
    if height % merge or width % merge or head_dim % 4:
        raise ValueError('Image grid and axial rotary dimensions must align')
    row, col = torch.meshgrid(torch.arange(height), torch.arange(width), indexing='ij')

    def ordered(x):
        return x.reshape(height // merge, merge, width // merge, merge).permute(0, 2, 1,
                                                                                3).flatten()

    row, col = ordered(row), ordered(col)
    inv = 1 / (theta**(torch.arange(0, head_dim // 2, 2).float() / (head_dim // 2)))
    phase = (torch.stack((row, col), dim=1).unsqueeze(-1) * inv).flatten(1).repeat(1, 2)
    return row, col, phase.cos(), phase.sin()


class VisionBlock(nn.Module):

    def __init__(self, c):
        super().__init__()
        width = c.hidden_size
        self.heads = c.num_heads
        self.head_dim = width // self.heads
        self.norm1 = nn.LayerNorm(width, eps=1e-6)
        self.norm2 = nn.LayerNorm(width, eps=1e-6)
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(width, 3 * width)
        self.attn.proj = nn.Linear(width, width)
        self.mlp = nn.Module()
        self.mlp.linear_fc1 = nn.Linear(width, c.intermediate_size)
        self.mlp.linear_fc2 = nn.Linear(c.intermediate_size, width)

    def forward(self, hidden, cos, sin):
        n, h = hidden.shape
        q, k, v = self.attn.qkv(self.norm1(hidden)).reshape(n, 3, self.heads,
                                                            self.head_dim).unbind(1)

        def rotate(x):
            a, b = x.chunk(2, -1)
            return (x * cos[:, None] + torch.cat((-b, a), -1) * sin[:, None]).transpose(0, 1)

        logits = rotate(q) @ rotate(k).transpose(1, 2)
        probs = (logits * self.head_dim**-0.5).softmax(-1)
        value = (probs @ v.transpose(0, 1)).transpose(0, 1).reshape(n, h)
        hidden = hidden + self.attn.proj(value)
        mid = F.gelu(self.mlp.linear_fc1(self.norm2(hidden)), approximate='tanh')
        return hidden + self.mlp.linear_fc2(mid)


class PatchStem(nn.Module):

    def __init__(self, c, height, width, loader, row, col):
        super().__init__()

        def read(key):
            return torch.from_numpy(loader.read('model.visual.' + key))

        weight = read('patch_embed.proj.weight').flatten(1)
        self.register_buffer('weight', weight)
        self.register_buffer('bias', read('patch_embed.proj.bias'))
        side = math.isqrt(c.num_position_embeddings)
        grid = read('pos_embed.weight').reshape(side, side, c.hidden_size).permute(2, 0, 1)
        resized = F.interpolate(grid[None], (height, width), mode='bilinear', align_corners=True)
        self.register_buffer('position', resized[0].permute(1, 2, 0)[row, col])

    def forward(self, pixels):
        return F.linear(pixels, self.weight, self.bias) + self.position


class PatchMerger(nn.Module):

    def __init__(self, c):
        super().__init__()
        self.width = c.hidden_size * c.spatial_merge_size**2
        self.norm = nn.LayerNorm(c.hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.width, self.width)
        self.linear_fc2 = nn.Linear(self.width, c.out_hidden_size)

    def forward(self, hidden):
        x = self.norm(hidden).reshape(-1, self.width)
        return self.linear_fc2(F.gelu(self.linear_fc1(x)))


def export_vision_stage(config, loader, stage, grid, directory, cores=None, only_mlir=False,
                        chip='cv84x6'):
    """Export one stage. Stem, all blocks and merger share the configured grid."""
    c = config
    height, width = grid
    theta = (getattr(c, 'rope_parameters', None) or {}).get('rope_theta', 10000.)
    row, col, cos, sin = vision_positions(height, width, c.spatial_merge_size,
                                          c.hidden_size // c.num_heads, theta)
    rows = height * width
    hidden = torch.zeros(rows, c.hidden_size)
    if stage == 'stem':
        net = PatchStem(c, height, width, loader, row, col)
        inputs = {
            'pixels': torch.zeros(rows, c.in_channels * c.temporal_patch_size * c.patch_size**2)
        }
    else:
        if stage == 'merger':
            net = PatchMerger(c)
            prefix = 'model.visual.merger.'
            inputs = {'hidden': hidden}
        else:
            layer = int(stage)
            if not 0 <= layer < c.depth:
                raise ValueError('Unknown vision block')
            net = VisionBlock(c)
            prefix = f'model.visual.blocks.{layer}.'
            inputs = {'hidden': hidden, 'cos': cos, 'sin': sin}
        net.load_state_dict(
            {k: torch.from_numpy(loader.read(prefix + k))
             for k in net.state_dict()})
    name = f'qwen4_vision_{stage}'
    folder = Path(directory) / name
    folder.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(net.eval(), tuple(inputs.values()), str(folder / (name + '.onnx')),
                      opset_version=17, dynamo=False, input_names=list(inputs), output_names=['features'])
    subprocess.run(['model_transform.py', '--model_name', name, '--model_def', name + '.onnx',
                    '--mlir', name + '.mlir'], cwd=folder, check=True)
    if only_mlir:
        return folder / (name + '.mlir')
    from llm.Qwen4AuxGraphs import resolve_chip
    target = (Path(directory) / (name + '.bmodel')).resolve()
    subprocess.run(['model_deploy.py', '--mlir', name + '.mlir', '--chip', resolve_chip(chip),
                    '--quantize', 'BF16', '--num_core', str(cv.num_core() if cores is None else cv.check_count(cores)), '--model', str(target)],
                   cwd=folder, check=True)
    return target
