"""Join single-row Qwen4 trunk, routing, W4 expert and merge at TPU_LOWERED."""
import binascii
import io
import re
import struct
import zipfile
from pathlib import Path

import numpy as np


def weight_arrays(path):
    try:
        archive = np.load(path, allow_pickle=False)
    except zipfile.BadZipFile:
        pass
    else:
        with archive:
            for name in archive.files:
                yield name, archive[name]
        return
    # The CV84X6 wheel's cnpy archives have stored NPY members and a malformed
    # Zip64 end record. Read the local headers and verify every member's CRC.
    with path.open('rb') as f:
        while True:
            signature = f.read(4)
            if signature == b'PK\x01\x02':
                return
            if signature != b'PK\x03\x04':
                raise ValueError(f'Unexpected weight archive header in {path}')
            _, flags, method, _, _, crc, compressed, size, n, extra = struct.unpack(
                '<5H3I2H', f.read(26))
            if flags or method or compressed != size or size == 0xffffffff:
                raise ValueError(f'Expected a stored cnpy member in {path}')
            name = f.read(n).decode()
            f.read(extra)
            raw = f.read(size)
            if not name.endswith('.npy') or len(raw) != size or binascii.crc32(raw) != crc:
                raise ValueError(f'Invalid weight {name!r} in {path}')
            yield name[:-4], np.load(io.BytesIO(raw), allow_pickle=False)


class JoinedLayer:
    """Construct one flat function from the four static exporter functions."""

    def __init__(self):
        self.body = []
        self.locations = []
        self.weights = {}

    def append(self, path, prefix, expected, feed=None):
        lines = path.read_text().splitlines()
        module, = [line for line in lines if line.startswith('module @')]
        if not module.startswith(f'module @{expected} ') or 'module.state = "TPU_LOWERED"' not in module:
            raise ValueError(f'Expected the lowered {expected} graph in {path}')
        if any('"top.Weight"' in line for line in lines):
            filename = re.search(r'module.weight_file = "([^"]+)"', module)[1]
            for name, array in weight_arrays(path.parent / filename):
                self.weights[f'{prefix}_{name}'] = array
        replacements = {}
        ports = {}
        outputs = types = None

        def rename(match):
            name = match[0]
            if feed is None and name.startswith('%arg'):
                return name
            return replacements.get(name, '%' + prefix + name[1:])

        for line in lines:
            line = re.sub(r'#loc(\d*)', r'#loc' + prefix + r'\1', line)
            if line.startswith('#loc'):
                line = re.sub(r'loc\("([^"]+)"\)', lambda m: f'loc("{prefix}_{m[1]}")', line)
                self.locations.append(line)
            elif line.startswith('    '):
                port = re.search(r'(%\w+) = "top.Input"\(%arg(\d+)\)', line)
                if port:
                    index = int(port[2])
                    ports[index] = '%' + prefix + port[1][1:]
                    if feed is not None:
                        replacements[port[1]] = feed[index]
                        continue
                if line.strip().startswith('return '):
                    operands, result_types = line.split(':', 1)
                    outputs = [rename(m) for m in re.finditer(r'%\w+', operands)]
                    types = re.findall(r'tensor<[^>]+>', result_types)
                else:
                    self.body.append(re.sub(r'%\w+', rename, line))
        if not outputs or len(types) != len(outputs) or (feed is not None and len(feed) != len(ports)):
            raise ValueError(f'Unexpected static ports in {path}')
        return outputs, types, ports

    def reshape(self, name, value, before, after):
        self.body.append(f'    %{name} = "tpu.Reshape"({value}) : '
                         f'(tensor<{before}>) -> tensor<{after}> loc("{name}")')
        return '%' + name


def join_layer(layer, dense, expert, route, merge, out):
    graph = JoinedLayer()
    name = f'qwen4_dense_{layer}_1'
    front, types, ports = graph.append(dense, 'dense', name)
    if len(front) == 4:
        hidden, injection, shared, logits = front
        skip, states = ports[0], []
    elif len(front) in (7, 8):
        hidden, skip, injection, shared, logits, *states = front
    else:
        raise ValueError(f'Unexpected outputs from {name}')
    (ids, weights), _, _ = graph.append(route, 'route', 'qwen4_route', [logits])
    hidden = graph.reshape('bank_hidden', hidden, '1x2048xf32', '1x1x2048xf32')
    ids = graph.reshape('bank_ids', ids, '1x8xsi32', '1x1x8xsi32')
    (bank,), _, _ = graph.append(expert, 'expert', f'qwen4_experts_{layer}_1', [hidden, ids])
    (residual,), _, _ = graph.append(merge, 'merge', 'qwen4_merge',
                                      [bank, weights, shared, injection, skip])
    types = ', '.join(['tensor<1x8192xf32>', *types[5:]])
    graph.body.append(f'    return {", ".join([residual, *states])} : {types}')
    lines = dense.read_text().splitlines()
    module, = [line for line in lines if line.startswith('module @')]
    module = module.replace('@' + name, f'@qwen4_layer_{layer}')
    module = re.sub(r'module.cores = \d+', 'module.cores = 1', module)
    module = re.sub(r'module.weight_file = "[^"]+"', 'module.weight_file = "weights.npz"', module)
    signature, = [line.split(' -> ')[0] for line in lines if 'func.func @main' in line]
    signature += ' -> ' + ('(' + types + ')' if states else types) + ' {'
    out.mkdir(exist_ok=True)
    (out / 'layer.mlir').write_text('\n'.join([module, signature, *graph.body, '  }', '}',
                                              *graph.locations]) + '\n')
    np.savez(out / 'weights.npz', **graph.weights)


def compile_layer(options, text, loader, controls):
    from llm.Qwen4RoutedExperts import export_experts
    from llm.Qwen4Trunk import export_dense
    from single import working_in
    from utils.mlir_shell import mlir_lowering, mlir_to_model

    layer = options.qwen4_trunk_layer
    folder = Path(options.out_dir).resolve()
    lowered = []
    options.only_mlir = True
    for kind, export, precision in [('dense', export_dense, 'W8BF16'),
                                    ('experts', export_experts, 'W4BF16')]:
        name = f'qwen4_{kind}_{layer}_1'
        with working_in(folder):
            export(options, text, loader)
        with working_in(folder / name):
            mlir_lowering(name + '.mlir', 'lowered.mlir', precision, 'cv84x6', num_core=1,
                          quantize_table='precision.txt' if kind == 'dense' else None,
                          q_group_size=128, q_symmetric=True)
            lowered.append(Path.cwd() / 'lowered.mlir')
    join_layer(layer, *lowered, controls / 'route.mlir', controls / 'merge.mlir', folder)
    with working_in(folder):
        mlir_to_model(tpu_mlir='layer.mlir', final_mlir='final.mlir',
                      bmodel_path=f'qwen4_layer_{layer}.bmodel')
