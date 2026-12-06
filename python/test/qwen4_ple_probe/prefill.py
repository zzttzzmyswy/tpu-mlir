"""Block-parallel Qwen4 prefill exports for CV84X6.

The decode path submits one query row per decoder layer, so a short prompt pays
one complete layer chain per token before the first generated token. These
exports join the trunk and router for a block of prompt rows. The caller runs
the single-row expert banks and submits one residual merge for the block. All
of these networks can run on the TPU from a single BModel.

Measured on the CV84X6 host simulator with the official checkpoint (see
``prefill.md``):

* the block trunk, router and residual merge are bit-identical to the row-wise
  path;
* the multi-row routed-expert bank is not bit-identical (81959 of 131072 elements
  in the eight-row layer-17 probe, largest difference 1/512), so a block keeps
  the validated single-row expert bank. The block layer therefore stops before
  expert dispatch and publishes the hidden state plus the eight expert ids and
  weights for the row-wise dispatches, which the existing merge child consumes.

Block and tail convention: rows are grouped in fixed blocks of ``width``. Only
full blocks use the block graphs. The remaining ``length % width`` rows run the
existing single-row path, which keeps the recurrent state, the KV cache and the
causal ordering of every block independent of the tail.
"""
import re
from pathlib import Path

import numpy as np

try:
    from fuse_decode import JoinedLayer
except ImportError:  # Imported as a package from python/test.
    from qwen4_ple_probe.fuse_decode import JoinedLayer

BLOCK = 8
PREFILL_WIDTHS = (2, 4, BLOCK)


def validate_width(width):
    if width not in PREFILL_WIDTHS:
        raise ValueError(f'Block width must be one of {PREFILL_WIDTHS} for the {BLOCK}-row embedding tile')


def blocks(length, width=BLOCK):
    """Split a prompt into full blocks and one tail, in token order."""
    if length <= 0:
        raise ValueError('Prefill length must be positive')
    if width < 1:
        raise ValueError('Prefill block width must be positive')
    return [(start, min(width, length - start)) for start in range(0, length, width)]


def split(length, width=BLOCK):
    """Return the full-block count and the row-wise tail length."""
    plan = blocks(length, width)
    tail = plan[-1][1] if plan[-1][1] < width else 0
    return len(plan) - (1 if tail else 0), tail


def compile_routing(cfg, rows):
    """Compile the router and residual merge for ``rows`` query rows."""
    import torch

    from full import compile_io
    from routing import DispatchExperts, MergeExperts

    if rows < 1:
        raise ValueError('Router rows must be positive')
    width, streams, k = cfg['hidden_size'], cfg['hc_count'], cfg['num_experts_per_tok']
    suffix = '' if rows == 1 else f'_{rows}'
    compile_io(f'qwen4_route{suffix}', DispatchExperts(k), torch.zeros(rows, cfg['num_experts']),
               ['logits'], ['expert_ids', 'weights'])
    compile_io(f'qwen4_merge{suffix}', MergeExperts(k),
               (torch.zeros(rows, k, width), torch.zeros(rows, k), torch.zeros(rows, width),
                torch.zeros(rows, streams), torch.zeros(rows, streams * width)),
               ['experts', 'weights', 'shared', 'injection', 'skip'], ['residual'],
               precision='BF16')


def _arg_types(lines):
    signature, = [line for line in lines if 'func.func @main' in line]
    head = signature.split(' -> ')[0]
    return re.findall(r'tensor<[^>]+>', head)


def join_layer(layer, rows, dense, route, out):
    """Join a block trunk and its router into one TPU function.

    ``dense`` is the lowered ``qwen4_dense_{layer}_{rows}`` graph and ``route``
    the lowered router for the same row count. The result publishes the trunk
    outputs and the router selection, so the caller keeps the expert bank
    row-wise and finishes with the matching merge graph.
    """
    graph = JoinedLayer()
    name = f'qwen4_dense_{layer}_{rows}'
    front, types, ports = graph.append(dense, 'dense', name)
    lines = dense.read_text().splitlines()
    arg_types = _arg_types(lines)
    if len(front) == 4:
        hidden, injection, shared, logits = front
        skip, states, state_types = ports[0], [], []
        head_types = [types[0], arg_types[0], types[1], types[2]]
    elif len(front) in (7, 8):
        hidden, skip, injection, shared, logits, *states = front
        state_types = types[5:]
        head_types = types[:4]
    else:
        raise ValueError(f'Unexpected outputs from {name}')
    route_name = 'qwen4_route' if rows == 1 else f'qwen4_route_{rows}'
    (ids, weights), route_types, _ = graph.append(route, 'route', route_name, [logits])
    outputs = [hidden, skip, injection, shared, ids, weights, *states]
    output_types = [*head_types, route_types[0], route_types[1], *state_types]
    graph.body.append(f'    return {", ".join(outputs)} : {", ".join(output_types)}')
    signature = ', '.join(output_types)
    if len(output_types) > 1:
        signature = '(' + signature + ')'
    module, = [line for line in lines if line.startswith('module @')]
    module = module.replace('@' + name, f'@qwen4_prefill_layer_{layer}_{rows}')
    module = re.sub(r'module.cores = \d+', 'module.cores = 1', module)
    module = re.sub(r'module.weight_file = "[^"]+"', 'module.weight_file = "weights.npz"', module)
    signature_line = lines[[i for i, l in enumerate(lines) if 'func.func @main' in l][0]]
    signature_line = signature_line.split(' -> ')[0] + ' -> ' + signature + ' {'
    out = Path(out)
    out.mkdir(exist_ok=True)
    (out / 'layer.mlir').write_text('\n'.join([module, signature_line, *graph.body, '  }', '}',
                                              *graph.locations]) + '\n')
    np.savez(out / 'weights.npz', **graph.weights)
    return out / 'layer.mlir'
