"""TPU-exportable Qwen4 lexical hash and row-wise packed signed-4-bit weights."""

import numpy as np
import torch
from torch import nn


def _quantize_rows(values, peak):
    scale = (np.max(np.abs(values), axis=1, keepdims=True) / peak).astype(np.float16)
    divisor = np.where(scale == 0, np.float16(1), scale)
    codes = np.rint(values / divisor).clip(-peak, peak).astype(np.int8)
    return codes.view(np.uint8), scale


def pack_rows(values):
    """Quantize pairs of channels, low nibble first, with one FP16 scale per row."""
    if values.ndim != 2 or values.shape[1] % 2:
        raise ValueError('Expected a matrix with an even channel count')
    codes, scale = _quantize_rows(values, 7)
    codes &= 15
    return codes[:, ::2] | (codes[:, 1::2] << 4), scale


def pack_three_bit_rows(values, *, fit_scale=False):
    """Store eight signed 3-bit values as three little-endian bit planes."""
    return pack_ple_planes(values, 3, fit_scale=fit_scale)


def pack_ple_planes(values, bits, *, fit_scale=False):
    """Quantize lexical rows with one FP16 scale and a signed little-endian code."""
    if bits not in (3, 4):
        raise ValueError('Expected three or four lexical bit planes')
    bound = 1 << (bits - 1)
    if values.ndim != 2 or values.shape[1] % 8:
        raise ValueError('Expected a matrix with a channel count divisible by eight')
    if fit_scale:
        # Orient the wider side of each row toward the extra negative code.
        direction = np.where(values.min(1, keepdims=True) + values.max(1, keepdims=True) > 0,
                             np.float32(-1), np.float32(1))
        x = values * direction
        scale = np.sqrt(np.mean(x * x, axis=1, keepdims=True)) * np.float32(.65 if bits == 3 else .34)
        for _ in range(6):
            q = np.rint(x / np.maximum(scale, 1e-20)).clip(-bound, bound - 1)
            scale = (x * q).sum(1, keepdims=True) / np.maximum((q * q).sum(1, keepdims=True), 1)
        scale = scale.astype(np.float16)
        codes = np.rint(x / np.maximum(scale.astype(np.float32), 1e-20)).clip(-bound, bound - 1).astype(np.int8)
        scale = (scale * direction).astype(np.float16)
    else:
        codes, scale = _quantize_rows(values, bound - 1)
    planes = [np.packbits((codes >> bit) & 1, axis=1, bitorder='little') for bit in range(bits)]
    return np.stack(planes, axis=1), scale


def unpack_rows(packed, scales):
    codes = np.stack((packed & 15, packed >> 4), axis=-1).astype(np.int8)
    signed = ((codes ^ 8) - 8).reshape(len(codes), -1)
    return signed.astype(np.float32) * scales.astype(np.float32)


class PleHash(nn.Module):
    """Produce exact head-local row indices from [current, previous, older] token IDs.

    Byte products and the two radix-1024 sums stay within the exact integer
    range of FP32. No 64-bit arithmetic or host-computed row IDs at inference.
    """

    def __init__(self, multipliers, sizes, eos, vocab_size):
        super().__init__()
        if (len(multipliers) != 3 or len(sizes) == 0 or len(sizes) % 2
                or not 0 < vocab_size <= 2**24 or not 0 <= eos < vocab_size or min(multipliers) < 0
                or max(multipliers) * (vocab_size - 1) >= 2**63 or min(sizes) < 1
                or max(sizes) >= 2**24 - 1):
            raise ValueError('PLE controls exceed exact graph arithmetic bounds')
        self.eos = float(eos)
        self.half = len(sizes) // 2

        def constant(name, value):
            self.register_buffer(name, torch.tensor(value, dtype=torch.float32))

        constant('digits', [[(int(m) >> (8 * i)) & 255 for m in multipliers] for i in range(8)])
        constant('bit_divisors', [1 / (2**i) for i in range(8)])
        residues = np.array([[pow(2, i, int(m)) for i in range(64)] for m in sizes])
        constant('hi', residues // 1024)
        constant('lo', residues % 1024)
        widths = np.asarray(sizes)
        constant('widths', widths)
        constant('width_hi', widths // 1024)
        constant('width_lo', widths % 1024)

    def forward(self, windows):
        tokens = windows.float()
        older = torch.where(tokens[:, 1:2] == self.eos, self.eos, tokens[:, 2:3])
        tokens = torch.cat((tokens[:, :2], older), dim=1)
        mid = torch.floor(tokens / 256)
        high = torch.floor(mid / 256)
        parts = (tokens - mid * 256, mid - high * 256, high)
        carry = 0
        octets = []
        for i in range(8):
            value = carry + parts[0] * self.digits[i]
            for j in range(1, min(i, 2) + 1):
                value = value + parts[j] * self.digits[i - j]
            carry = torch.floor(value / 256)
            octets.append(value - carry * 256)
        octets = torch.stack(octets, dim=-1)
        shifted = torch.floor(octets.unsqueeze(-1) * self.bit_divisors)
        bits = (shifted - 2 * torch.floor(shifted / 2)).flatten(2)
        two = torch.abs(bits[:, 0:1] - bits[:, 1:2])
        three = torch.abs(two - bits[:, 2:3])

        # Keep the two hash orders separate. Broadcasting avoids copying one bit
        # vector for every lexical head before multiplication.

        def dot(weights):
            return torch.cat(
                ((two * weights[:self.half]).sum(-1), (three * weights[self.half:]).sum(-1)), dim=1)

        hi, lo = dot(self.hi), dot(self.lo)
        q = torch.floor((hi * 1024 + lo) / self.widths)
        rem = (hi - q * self.width_hi) * 1024 + (lo - q * self.width_lo)
        rem = torch.where(rem < 0, rem + self.widths, rem)
        return torch.where(rem >= self.widths, rem - self.widths, rem)
