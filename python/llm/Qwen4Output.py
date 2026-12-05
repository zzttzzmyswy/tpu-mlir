"""Single-token output mixer and vocabulary projection for the Qwen4 decoder."""
from pathlib import Path
import subprocess

import torch
from torch import nn
from torch.nn import functional as F
from llm.Qwen4Trunk import GroupNorm


class OutputMix(nn.Module):

    def __init__(self, c):
        super().__init__()
        total = c.hidden_size * c.hc_count
        self.width = c.hidden_size
        self.count = c.hc_count
        self.hc_norm = GroupNorm(total, self.width, c.rms_norm_eps)
        self.input_mix_weight_down = nn.Linear(total, c.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(c.hc_lowrank, total, bias=False)

    def forward(self, residual):
        x = self.hc_norm(residual)
        gate = self.input_mix_weight_up(F.silu(self.input_mix_weight_down(x) / self.count))
        return (x * gate.sigmoid()).reshape(-1, self.count, self.width).mean(1)


def export_output_stage(config, loader, start, directory, cores, slab=16384, *, compact_head=False):
    if start is None:
        net = OutputMix(config)
        prefix = 'model.language_model.hyper_connection_mixer.'
        net.load_state_dict(
            {k: torch.from_numpy(loader.read(prefix + k))
             for k in net.state_dict()})
        width = config.hidden_size * config.hc_count
        name = 'qwen4_output_mix'
    else:
        end = min(start + slab, config.vocab_size)
        if not 0 <= start < end:
            raise ValueError('Invalid vocabulary interval')
        width = config.hidden_size
        net = nn.Linear(width, end - start, bias=False)
        rows = loader.read_rows('lm_head.weight', start, end)
        net.weight = nn.Parameter(rows.float(), requires_grad=False)
        name = f'qwen4_logits_{start}'
    folder = Path(directory) / name
    folder.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(net.eval(),
                      torch.zeros(1, width),
                      str(folder / (name + '.onnx')),
                      opset_version=17,
                      dynamo=False,
                      input_names=['hidden'],
                      output_names=['result'])
    subprocess.run([
        'model_transform.py', '--model_name', name, '--model_def', name + '.onnx', '--mlir',
        name + '.mlir'
    ],
                   cwd=folder,
                   check=True)
    precision = ['--quantize', 'BF16']
    if start is not None and compact_head:
        precision = ['--quantize', 'W8BF16', '--q_group_size', '128', '--q_symmetric']
    subprocess.run([
        'model_deploy.py', '--mlir', name + '.mlir', '--chip', 'cv84x6', '--num_core',
        str(cores), *precision, '--model', name + '.bmodel'
    ],
                   cwd=folder,
                   check=True)
    return folder / (name + '.bmodel')
