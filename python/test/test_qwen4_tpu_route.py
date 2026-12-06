"""Check routed-expert dispatch order and the decoder's BF16 accumulation points."""
import unittest

import torch
from qwen4_ple_probe.routing import DispatchExperts, MergeExperts
from qwen4_ple_probe.sparse_gate import SparseGate


class RoutingTest(unittest.TestCase):

    def test_sparse_gate_reduces_each_residual_stream(self):
        rng = torch.Generator().manual_seed(163)
        x = torch.randn(4, 32, generator=rng)
        norm_weight = torch.randn(32, generator=rng)
        down = torch.randn(3, 32, generator=rng)
        up = torch.randn(32, 3, generator=rng)
        inject = torch.randn(4, 32, generator=rng)
        gate = SparseGate(4, 1e-6, norm_weight, down, up, inject)
        mixed, injection = gate(x)
        stream = x.reshape(4, 4, 8)
        norm = (stream * (stream.square().mean(-1, keepdim=True) + 1e-6).rsqrt()).flatten(1)
        norm = norm * (1 + norm_weight)
        scale = (torch.nn.functional.silu(norm @ down.T / 4) @ up.T).sigmoid()
        torch.testing.assert_close(mixed, (scale * norm).reshape(4, 4, 8).mean(1))
        torch.testing.assert_close(injection, 2 * (norm @ inject.T / 4).sigmoid())

    def test_routed_residual_matches_reference(self):
        rng = torch.Generator().manual_seed(3244)
        logits = torch.randn(1, 256, generator=rng)
        bank = torch.randn(256, 128, generator=rng)
        shared = torch.randn(1, 128, generator=rng)
        inject = torch.randn(1, 4, generator=rng)
        skip = torch.randn(1, 512, generator=rng)
        ids, weights = DispatchExperts(8)(logits)
        probs, picked = logits.softmax(-1).topk(8)
        values = bank[picked].bfloat16()
        routed = values * (probs / probs.sum(-1, keepdim=True)).bfloat16().unsqueeze(-1)
        total = torch.zeros_like(routed[:, 0])
        for index in picked.argsort(-1).unbind(1):
            total += routed[torch.arange(len(logits)), index]
        want = (skip.bfloat16() + (inject.bfloat16().unsqueeze(-1) *
                                   (total + shared.bfloat16()).unsqueeze(1)).flatten(1)).float()
        order = picked.argsort(-1)
        normalized = probs / probs.sum(-1, keepdim=True)
        torch.testing.assert_close(ids, picked.gather(-1, order).int(), rtol=0, atol=0)
        torch.testing.assert_close(weights, normalized.gather(-1, order), rtol=0, atol=0)
        got = MergeExperts(8)(bank[ids.long()], weights, shared, inject, skip)
        torch.testing.assert_close(got, want, rtol=0, atol=0)
