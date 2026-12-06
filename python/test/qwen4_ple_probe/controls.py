"""Compile shared rotary lookup, sparse residual update, and full vocabulary selection."""

import torch
from torch import nn
from llm.Qwen4Vision import vision_positions


class TextPositions(nn.Module):

    def __init__(self, c, capacity):
        super().__init__()
        spec = c.rope_parameters
        width = int(c.head_dim * spec['partial_rotary_factor'])
        inv = 1 / (spec['rope_theta']**(torch.arange(0, width, 2).float() / width))
        phase = torch.arange(capacity).float()[:, None] * inv
        self.register_buffer('cos', phase.cos())
        self.register_buffer('sin', phase.sin())
        axes = torch.zeros(width // 2, dtype=torch.int64)
        for a in (1, 2):
            axes[a:spec['mrope_section'][a] * 3:3] = a
        self.register_buffer('axis', axes)

    def forward(self, positions):

        def lookup(table):
            three = table.index_select(0, positions)
            row = torch.where(self.axis == 1, three[1],
                              torch.where(self.axis == 2, three[2], three[0]))
            return torch.cat([row, row]).reshape(1, -1)

        return lookup(self.cos), lookup(self.sin)


class MultimodalPositionStep(TextPositions):
    """Map a text sentinel or raster-order image feature to its axes and next cursor."""

    def __init__(self, text, capacity, feature_grid):
        super().__init__(text, capacity)
        height, width = feature_grid
        # Entry zero describes text. All image features share the image's starting cursor.
        steps = [[0, 0, 0, 1]]
        steps.extend([0, row, column, 0] for row in range(height) for column in range(width))
        steps[-1][3] = max(height, width)
        table = torch.tensor(steps, dtype=torch.float32)
        self.register_buffer('offsets', table[:, :3].contiguous())
        self.register_buffer('advances', table[:, 3].contiguous())

    def forward(self, cursor, patch):
        index = (patch + 1).int()
        offsets = self.offsets.index_select(0, index).reshape(3)
        positions = (cursor + offsets).int()
        next_cursor = cursor + self.advances.index_select(0, index)
        cos, sin = super().forward(positions)
        return cos, sin, positions, next_cursor.int()


def compile_text_positions(text, vision, capacity):
    from full import compile_io
    side = 16 // vision.spatial_merge_size
    module = MultimodalPositionStep(text, capacity, (side, side))
    # Every cursor and feature ordinal in this static layout is exactly representable in FP32.
    args = (torch.zeros(1), torch.full((1,), -1.0))
    compile_io('text_positions', module, args, ['cursor', 'patch'],
               ['cos', 'sin', 'position_ids', 'next_cursor'])


class VisionPositions(nn.Module):

    def __init__(self, v):
        super().__init__()
        _, _, cos, sin = vision_positions(16, 16, v.spatial_merge_size,
                                          v.hidden_size // v.num_heads, 10000.)
        self.register_buffer('cos', cos)
        self.register_buffer('sin', sin)

    def forward(self, rows):
        return self.cos.index_select(0, rows), self.sin.index_select(0, rows)


class Residual(nn.Module):

    def forward(self, residual, attention, injection):
        return residual + (attention.unsqueeze(1) * injection.unsqueeze(-1)).flatten(1)


class PickToken(nn.Module):

    def forward(self, logits):
        values, lanes = logits.reshape(-1, 256).max(1)
        row = values.argmax().reshape(1)
        return (row.int() * 256 + lanes.int().index_select(0, row)).int()


class NormalizePixels(nn.Module):

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer('mean', torch.tensor(mean).reshape(1, 3, 1))
        self.register_buffer('std', torch.tensor(std).reshape(1, 3, 1))

    def forward(self, pixels):
        channels = pixels.reshape(pixels.shape[0], 3, -1) / 255
        return ((channels - self.mean) / self.std).flatten(1)


def compile_controls(text, vision, preprocess, capacity):
    from full import compile_io
    compile_text_positions(text, vision, capacity)
    compile_io('vision_positions', VisionPositions(vision), torch.arange(256, dtype=torch.int32),
               ['rows'], ['cos', 'sin'])
    compile_io('attention_residual', Residual(),
               (torch.zeros(1, text.hidden_size * text.hc_count), torch.zeros(1, text.hidden_size),
                torch.zeros(1, text.hc_count)), ['residual', 'attention', 'injection'], ['updated'])
    compile_io('pick_token', PickToken(), torch.zeros(1, text.vocab_size), ['logits'], ['token'])
    pixels = 3 * vision.temporal_patch_size * vision.patch_size**2
    compile_io('vision_normalize',
               NormalizePixels(preprocess['image_mean'], preprocess['image_std']),
               torch.zeros(256, pixels), ['pixels'], ['normalized'])
