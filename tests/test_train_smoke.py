"""
Training smoke test — the parity gate used by benchmark-verifier.

Runs 20 optimizer steps of a tiny GPT on synthetic data with the production defaults
(FP16 matmul, FP16 activations, WMMA attention) and asserts the loss falls by a
meaningful margin with no inf/nan. ~10 s on an RTX 3090, <1 GB VRAM.

  venv/bin/python3 tests/test_train_smoke.py
"""
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gpu_array as ga                       # noqa: E402
from gpu_array import GpuArray, gpu          # noqa: E402
from model.gpt_gpu import GPTGpu             # noqa: E402
from training.optimizer_gpu import FusedAdamWGpu  # noqa: E402


def main():
    assert ga._fp16_matmul is True, "performance default _fp16_matmul must be ON"
    import model.gpt_gpu as mg
    assert mg.USE_FP16_ACTIVATIONS is True and mg.USE_CUBLAS_ATTENTION is False, \
        "performance defaults USE_FP16_ACTIVATIONS=True / USE_CUBLAS_ATTENTION=False must be ON"

    V, D, H, L, S, B = 8192, 768, 12, 2, 64, 4   # GPT-2 Small width, 2 layers
    rng = np.random.default_rng(0)
    model = GPTGpu(V, D, H, L, 4 * D, S, dropout=0.0)
    opt = FusedAdamWGpu(model.parameters(), lr=3e-3, weight_decay=0.0, max_norm=1.0,
                        fp16_weights=model.fp16_weight_map(), fp16_mv=False)  # FP16 m/v diverges (N9)

    # A fixed, highly learnable synthetic sequence: token[i+1] = (token[i] * 7 + 3) % V
    base = (rng.integers(0, V, size=B) [:, None] * 1)
    seq = np.zeros((B, S + 1), dtype=np.int64)
    seq[:, 0] = base[:, 0]
    for t in range(S):
        seq[:, t + 1] = (seq[:, t] * 7 + 3) % V
    x, y = seq[:, :-1], seq[:, 1:]

    losses = []
    t0 = time.time()
    for step in range(20):
        logits = model.forward(x, training=False)
        targets = GpuArray.from_numpy_int32(y.ravel().astype(np.int32))
        loss, grad_2d = gpu.cross_entropy(logits.reshape(B * S, V), targets)
        targets.free()
        model.backward(grad_2d.reshape(B, S, V))
        (grad_2d._parent or grad_2d).free()
        opt.step()          # fused: clip + AdamW + zero_grad + FP16 cast
        gpu.sync()
        logits.free()
        losses.append(float(loss))
        assert math.isfinite(losses[-1]), f"non-finite loss at step {step}: {losses[-1]}"
    dt = time.time() - t0
    first, last = np.mean(losses[:3]), np.mean(losses[-3:])
    print(f"loss {first:.3f} → {last:.3f} over 20 steps ({dt:.1f}s)")
    assert last < first * 0.8, f"loss did not fall enough: {first:.3f} → {last:.3f}"
    print("PASS")


if __name__ == "__main__":
    main()
