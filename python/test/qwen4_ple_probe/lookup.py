"""Render a packed lookup, optionally assembling the preceding heads on the TPU."""
from pathlib import Path
from string import Template


def render_lookup(name, rows, preceding_heads=0):
    row_type = 'tensor<8x128xf32>'
    args = [f', %arg{i + 1}: {row_type}' for i in range(preceding_heads)]
    inputs = [
        f'    %h{i} = "top.Input"(%arg{i + 1}) : ({row_type}) -> {row_type} loc("head_{i:02}")\n'
        for i in range(preceding_heads)
    ]
    width = (preceding_heads + 1) * 128
    join = ''
    if preceding_heads:
        values = ', '.join([f'%h{i}' for i in range(preceding_heads)] + ['%out'])
        types = ', '.join([row_type] * (preceding_heads + 1))
        join = (f'    %lexical = "tpu.Concat"({values}) {{axis=1:si32}} : ({types}) -> '
                f'tensor<8x{width}xf32> loc("lexical")\n')
    template = Template(Path(__file__).with_name('three.mlir.in').read_text())
    return template.substitute(name=name,
                               rows=rows,
                               extra_args=''.join(args),
                               extra_inputs=''.join(inputs),
                               width=width,
                               join=join,
                               result='lexical' if preceding_heads else 'out')
