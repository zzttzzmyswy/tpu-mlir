"""Static, batch-one Qwen4 linear decoder front, with explicit GDN and PLE state."""
from pathlib import Path
import math
import subprocess

import torch
from torch import nn
from torch.nn import functional as F

POLICIES = ('native-dense', 'gates-router-native-others-w8')


def trunk_precision(key, policy):
    if policy not in POLICIES:
        raise ValueError(f'Unknown Qwen4 trunk policy {policy}')
    if key.startswith('mlp.experts.'):
        return 'W4BF16'
    w8 = key.startswith(('linear_attn.in_proj_', 'linear_attn.out_proj.', 'mlp.shared_expert'))
    return 'W8BF16' if policy == POLICIES[1] and w8 else 'BF16'


class GroupNorm(nn.Module):

    def __init__(self, width, group, eps):
        super().__init__()
        self.group = group
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        groups = x.reshape(-1, x.shape[-1] // self.group, self.group)
        norm = groups * torch.rsqrt(groups.square().mean(-1, keepdim=True) + self.eps)
        return norm.reshape_as(x) * (1 + self.weight)


class HyperConnection(nn.Module):

    def __init__(self, c):
        super().__init__()
        self.streams, self.width = c.hc_count, c.hidden_size
        total = self.streams * self.width
        self.hc_norm = GroupNorm(total, self.width, c.rms_norm_eps)
        self.input_mix_weight_down = nn.Linear(total, c.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(c.hc_lowrank, total, bias=False)
        self.block_inject_weight = nn.Linear(total, self.streams, bias=False)

    def forward(self, x):
        x = self.hc_norm(x)
        gate = self.input_mix_weight_up(F.silu(self.input_mix_weight_down(x) / self.streams))
        mixed = (x * gate.sigmoid()).reshape(-1, self.streams, self.width).mean(1)
        return mixed, 2 * (self.block_inject_weight(x) / self.streams).sigmoid()


def cached_conv(conv, values, history):
    sequence = torch.cat((history, values.transpose(0, 1)), 1)
    result = F.silu(conv(sequence.unsqueeze(0))).squeeze(0).transpose(0, 1)
    return result, sequence[:, -history.shape[1]:]


class LexicalEmbedding(nn.Module):

    def __init__(self, c):
        super().__init__()
        h, hc = c.hidden_size, c.hc_count
        self.width, self.streams = h, hc
        self.key_proj = nn.Linear(c.ple_embed_dim, h * hc, bias=False)
        self.value_proj = nn.Linear(c.ple_embed_dim, h, bias=False)
        for name in ('norm_key', 'norm_query', 'norm_conv'):
            setattr(self, name, GroupNorm(h * hc, h, c.rms_norm_eps))
        self.conv1d = nn.Conv1d(h * hc,
                                h * hc,
                                c.ple_conv_kernel_size,
                                groups=h * hc,
                                dilation=c.ngram_size,
                                bias=False)

    def forward(self, residual, embeddings, history):
        keys = self.norm_key(self.key_proj(embeddings))
        scores = (keys * self.norm_query(residual)).reshape(-1, self.streams, self.width).sum(-1)
        scores = scores / math.sqrt(self.width)
        gate = (scores.sign() * scores.abs().clamp_min(1e-6).sqrt()).sigmoid()
        values = (gate.unsqueeze(-1) * self.value_proj(embeddings).unsqueeze(1)).flatten(1)
        local, history = cached_conv(self.conv1d, self.norm_conv(values), history)
        return residual + (values + local), history


class DeltaNet(nn.Module):

    def __init__(self, c):
        super().__init__()
        h = c.hidden_size
        self.kh, self.vh = c.linear_num_key_heads, c.linear_num_value_heads
        self.kd, self.vd = c.linear_key_head_dim, c.linear_value_head_dim
        self.eps = c.rms_norm_eps
        self.gate_type = c.output_gate_type or c.hidden_act
        self.keys, self.values = self.kh * self.kd, self.vh * self.vd
        channels = 2 * self.keys + self.values
        self.in_proj_qkv = nn.Linear(h, channels, bias=False)
        self.in_proj_z = nn.Linear(h, self.values, bias=False)
        self.in_proj_a = nn.Linear(h, self.vh, bias=False)
        self.in_proj_b = nn.Linear(h, self.vh, bias=False)
        self.out_proj = nn.Linear(self.values, h, bias=False)
        self.conv1d = nn.Conv1d(channels,
                                channels,
                                c.linear_conv_kernel_dim,
                                groups=channels,
                                bias=False)
        self.A_log = nn.Parameter(torch.zeros(self.vh))
        self.dt_bias = nn.Parameter(torch.ones(self.vh))
        self.norm = nn.Module()
        self.norm.weight = nn.Parameter(torch.ones(self.vd))

    def forward(self, hidden, history, state):
        qkv, history = cached_conv(self.conv1d, self.in_proj_qkv(hidden), history)
        q, k, v = qkv.split((self.keys, self.keys, self.values), dim=-1)

        def unit(x):
            x = x.reshape(-1, self.kh, self.kd)
            x = x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)
            return x.repeat_interleave(self.vh // self.kh, dim=1)

        q, k = unit(q) / math.sqrt(self.kd), unit(k)
        v = v.reshape(-1, self.vh, self.vd)
        decay = (-self.A_log.exp() * F.softplus(self.in_proj_a(hidden) + self.dt_bias)).exp()
        beta = self.in_proj_b(hidden).sigmoid()
        outputs = []
        for t in range(hidden.shape[0]):
            state = state * decay[t, :, None, None]
            key = k[t].unsqueeze(-1)
            delta = (v[t] - (state * key).sum(1)) * beta[t, :, None]
            state = state + key * delta.unsqueeze(1)
            outputs.append((state * q[t].unsqueeze(-1)).sum(1))
        y = torch.stack(outputs)
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps) * self.norm.weight
        z = self.in_proj_z(hidden).reshape_as(y)
        gate = z.sigmoid() if self.gate_type == 'sigmoid' else F.silu(z)
        return self.out_proj((y * gate).flatten(1)), history, state


class SharedExpert(nn.Module):

    def __init__(self, c):
        super().__init__()
        h, i = c.hidden_size, c.shared_expert_intermediate_size
        self.gate_proj = nn.Linear(h, i, bias=False)
        self.up_proj = nn.Linear(h, i, bias=False)
        self.down_proj = nn.Linear(i, h, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MoeFront(nn.Module):

    def __init__(self, c, layer):
        super().__init__()
        self.mlp_hyper_connection = HyperConnection(c)
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(c.hidden_size, c.num_experts, bias=False)
        self.mlp.shared_expert = SharedExpert(c)
        self.mlp.shared_expert_gate = nn.Linear(c.hidden_size, 1, bias=False)

    def align_shared_gate(self, lanes):
        # The processor optimizer dequantizes W8 matrices with unaligned output widths.
        # Replicate the scalar projection, then average the identical logits before sigmoid.
        old = self.mlp.shared_expert_gate
        gate = nn.Linear(old.in_features, lanes, bias=False)
        gate.weight = nn.Parameter(old.weight.detach().repeat(lanes, 1), requires_grad=False)
        self.mlp.shared_expert_gate = gate

    def forward(self, residual):
        mixed, injection = self.mlp_hyper_connection(residual)
        logits = self.mlp.shared_expert_gate(mixed)
        if self.mlp.shared_expert_gate.out_features > 1:
            logits = logits.mean(-1, keepdim=True)
        shared = self.mlp.shared_expert(mixed) * logits.sigmoid()
        return mixed, injection, shared, self.mlp.gate(mixed)


class LinearTrunk(MoeFront):

    def __init__(self, c, layer):
        super().__init__(c, layer)
        self.attn_hyper_connection = HyperConnection(c)
        self.linear_attn = DeltaNet(c)
        self.ple = LexicalEmbedding(c) if layer + 1 in c.ple_layer_ids else None

    def forward(self, residual, conv_history, recurrent_state, *ple_inputs):
        extra = ()
        if self.ple is not None:
            residual, history = self.ple(residual, *ple_inputs)
            extra = (history, )
        mixed, injection = self.attn_hyper_connection(residual)
        y, history, state = self.linear_attn(mixed, conv_history, recurrent_state)
        residual = residual + (injection.unsqueeze(-1) * y.unsqueeze(1)).flatten(1)
        mixed, injection, shared, logits = super().forward(residual)
        return mixed, residual, injection, shared, logits, history, state, *extra


def export_dense(args, c, loader):
    import onnx
    from utils.mlir_parser import MlirParser, Operation
    from utils.tpu_info import get_tpu_info
    layer, policy = args.qwen4_trunk_layer, args.qwen4_precision
    rows = args.chunk_length or 1
    name = f'qwen4_dense_{layer}_{rows}'
    folder = Path(args.out_dir) / name
    folder.mkdir(parents=True, exist_ok=True)
    recurrent = c.layer_types[layer] == 'linear_attention'
    net = LinearTrunk(c, layer) if recurrent else MoeFront(c, layer)
    prefix = f'model.language_model.layers.{layer}.'
    net.load_state_dict({k: torch.from_numpy(loader.read(prefix + k)) for k in net.state_dict()})
    if policy == POLICIES[1]:
        net.align_shared_gate(get_tpu_info(args.chip).npu_num)
    inputs = [torch.zeros(rows, c.hc_count * c.hidden_size)]
    names = ['residual']
    outputs = ['expert_input', 'injection', 'shared', 'logits']
    if recurrent:
        outputs.insert(1, 'skip')
        g = net.linear_attn
        inputs.extend([
            torch.zeros(g.conv1d.in_channels, c.linear_conv_kernel_dim - 1),
            torch.zeros(g.vh, g.kd, g.vd)
        ])
        names.extend(['conv_history', 'recurrent_state'])
        outputs.extend(['conv_out', 'state_out'])
    if recurrent and net.ple is not None:
        inputs += [
            torch.zeros(rows, c.ple_embed_dim),
            torch.zeros(c.hc_count * c.hidden_size, (c.ple_conv_kernel_size - 1) * c.ngram_size)
        ]
        names += ['ngram_rows', 'ple_history']
        outputs += ['ple_out']
    torch.onnx.export(net.eval(),
                      tuple(inputs),
                      str(folder / (name + '.onnx')),
                      input_names=names,
                      output_names=outputs,
                      opset_version=17,
                      dynamo=False)
    subprocess.run([
        'model_transform.py', '--model_name', name, '--model_def', name + '.onnx', '--mlir',
        name + '.mlir'
    ],
                   cwd=folder,
                   check=True)
    quant = 'BF16'
    extra = []
    if policy == POLICIES[1]:
        # Run W8 lowering with group size enabled. Override each remaining operation to BF16.
        quant = 'W8BF16'
        matrices = {
            k.removeprefix('mlp.').removesuffix('.weight').replace('.', '/')
            for k in net.state_dict() if trunk_precision(k, policy) == 'W8BF16'
        }
        # Folding the GDN time bias changes the MatMul output name to Gemm.
        # Track its constant RHS from the exported ONNX node through this fusion.
        rhs = {}
        for node in onnx.load(str(folder / (name + '.onnx')), load_external_data=False).graph.node:
            scope = node.name.strip('/').rsplit('/', 1)[0]
            if node.op_type == 'MatMul' and scope in matrices:
                rhs[node.input[1]] = scope
        matched = set()
        table = []
        parser = MlirParser(str(folder / (name + '.mlir')))
        for op in parser.ops:
            for output in op.outputs:
                match = rhs.get(Operation.name(
                    op.op.operands[1].owner)) if op.type == 'top.MatMul' else None
                if match:
                    matched.add(match)
                else:
                    table.append(f'{output} BF16\n')
        if matched != matrices:
            raise ValueError(f'Unmapped W8 projections: {sorted(matrices - matched)}')
        (folder / 'precision.txt').write_text(''.join(table))
        extra = ['--quantize_table', 'precision.txt', '--q_group_size', '128', '--q_symmetric']
    if not args.only_mlir:
        subprocess.run([
            'model_deploy.py', '--mlir', name + '.mlir', '--chip', args.chip, '--num_core',
            str(args.num_core or get_tpu_info(args.chip).max_core_num), '--quantize', quant, *extra,
            '--model', name + '.bmodel', '--debug'
        ],
                       cwd=folder,
                       check=True)
