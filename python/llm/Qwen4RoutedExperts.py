"""Compile a shared indexed bank of real Qwen4 routed experts for CV84X6."""
from pathlib import Path
import subprocess

import numpy as np
import torch


def pack_projection(weights):
    """Pack two signed symmetric W4 codes per byte with the kernel's zero point of eight."""
    grouped = weights.float().reshape(weights.shape[0], -1, 128)
    scales = (grouped.abs().amax(-1) / 7).half().float()
    codes = (grouped / scales.clamp_min(1e-20).unsqueeze(-1)).round().clamp(-7, 7)
    codes = (codes.reshape_as(weights).to(torch.int16) + 8).byte()
    packed = codes[:, ::2] | (codes[:, 1::2] << 4)
    return packed.numpy(), scales.numpy()


def export_experts(args, config, loader):
    from mlir.ir import Location
    import mlir.dialects.top as top
    from transform.MLIRImporter import MLIRImporter, Platform
    from utils.tpu_info import get_tpu_info

    layer = args.qwen4_experts_layer
    rows = args.chunk_length or 1
    count, top_k = config.num_experts, config.num_experts_per_tok
    hidden, width = config.hidden_size, config.moe_intermediate_size
    chip = get_tpu_info(args.chip)
    lanes = chip.npu_num
    if width % 256 or hidden % 256 or not 0 < top_k <= count:
        raise ValueError('Packed experts require paired groups of 128 and a valid router top-k')
    name = f'qwen4_experts_{layer}_{rows}'
    folder = Path(args.out_dir) / name
    folder.mkdir(parents=True, exist_ok=True)
    prefix = f'model.language_model.layers.{layer}.mlp.experts.'
    tensors = {}
    for proj, out_dim, in_dim in [('gate', width, hidden), ('up', width, hidden),
                                  ('down', hidden, width)]:
        packed = np.empty((count, out_dim, in_dim // 2), dtype=np.uint8)
        scales = np.empty((count, out_dim, in_dim // 128), dtype=np.float32)
        for expert in range(count):
            if proj == 'down':
                matrix = loader.read_row(prefix + 'down_proj', expert)
            else:
                fused = loader.read_row(prefix + 'gate_up_proj', expert)
                matrix = fused[:width] if proj == 'gate' else fused[width:]
            packed[expert], scales[expert] = pack_projection(matrix)
        zeros = np.full((count, out_dim, in_dim // 256), 0x88, dtype=np.uint8)
        if proj == 'down':
            scales, zeros = scales.transpose(0, 2, 1), zeros.transpose(0, 2, 1)
        else:

            def lane_order(x):
                return x.reshape(count, -1, lanes,
                                 x.shape[-1]).transpose(0, 2, 1, 3).reshape(count, lanes, -1)

            scales, zeros = lane_order(scales), lane_order(zeros)
        tensors[proj] = packed
        tensors[proj + '_scale'] = np.ascontiguousarray(scales)
        tensors[proj + '_zero'] = np.ascontiguousarray(zeros)
    np.savez(folder / 'weights.npz', **tensors)
    out_shape = [rows, top_k, hidden]
    with MLIRImporter([[1, rows, hidden], [1, rows, top_k]], [out_shape],
                      name,
                      Platform.LLM,
                      input_types=['F32', 'INT32'],
                      weight_file='weights.npz') as m:
        hidden_op = m.create_input_op(Location.name('hidden'), 0)
        ids_op = m.create_input_op(Location.name('expert_ids'), 1)
        weights = {
            key:
            m.create_weight_op(key, list(array.shape),
                               'F32' if array.dtype == np.float32 else 'UINT8')
            for key, array in tensors.items()
        }
        operands = [
            weights[k + suffix] for suffix in ('_scale', '_zero') for k in ('gate', 'up', 'down')
        ]
        result = top.MlpOp(m.get_tensor_type(out_shape),
                           hidden_op,
                           weights['gate'],
                           weights['up'],
                           weights['down'],
                           m.none_op,
                           m.none_op,
                           m.none_op,
                           ids_op,
                           *operands,
                           right_transpose_gate=True,
                           right_transpose_up=True,
                           right_transpose_down=False,
                           is_expert=True,
                           quantized=True,
                           q_group_size=128,
                           weight_bits=4,
                           num_expert=count,
                           num_expert_per_tok=top_k,
                           loc=Location.name('expert_output'),
                           ip=m.insert_point)
        m.create_return_op([result.output])
        (folder / (name + '.mlir')).write_text(m.print_module())
    if not args.only_mlir:
        # The CV84X6 multicore prefill Mlp kernel stalls with two or more query rows.
        cores = 1 if rows > 1 else (args.num_core or chip.max_core_num)
        subprocess.run([
            'model_deploy.py', '--mlir', name + '.mlir', '--quantize', 'W4BF16', '--q_group_size',
            '128', '--q_symmetric', '--chip', args.chip, '--num_core',
            str(cores), '--model', name + '.bmodel', '--debug'
        ],
                       cwd=folder,
                       check=True)
