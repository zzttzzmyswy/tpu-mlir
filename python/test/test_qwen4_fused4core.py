"""Unit tests for Qwen4Fused4Core weight packing and layout invariants."""
import numpy as np
import torch


def _import_pack():
    # Import pack_expert_w4 directly without requiring tpu_mlir runtime on pure-CPU test hosts
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "llm/Qwen4Fused4Core.py").read_text()
    marker = "def pack_expert_w4("
    idx = src.index(marker)
    end = src.index("\ndef add_expert_weights(", idx)
    ns = {"torch": torch, "np": np}
    exec(src[idx:end], ns)
    return ns["pack_expert_w4"]


def test_pack_expert_w4_roundtrip_accuracy():
    pack_expert_w4 = _import_pack()
    rng = np.random.default_rng(7)
    w = torch.from_numpy(rng.normal(0.0, 0.05, size=(64, 256)).astype(np.float32))
    packed, scales = pack_expert_w4(w)
    assert packed.shape == (64, 128)
    assert packed.dtype == np.uint8
    assert scales.shape == (64, 2)
    assert scales.dtype == np.float32

    lo = (packed & 0x0F).astype(np.int16) - 8
    hi = ((packed >> 4) & 0x0F).astype(np.int16) - 8
    codes = np.empty((64, 256), dtype=np.float32)
    codes[:, 0::2] = lo
    codes[:, 1::2] = hi
    deq = (codes.reshape(64, 2, 128) * scales[:, :, None]).reshape(64, 256)
    ref = w.numpy()
    cos = float(np.dot(ref.ravel(), deq.ravel()) / (np.linalg.norm(ref) * np.linalg.norm(deq)))
    assert cos > 0.992, f"unexpectedly low W4 cosine: {cos}"
