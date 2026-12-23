"""
Carry gradient scale: one scale per accumulation window.

With carry_loss_scale on (--carry_grad_scale), backward multiplies the
gradient by a power-of-two scale that depends on B*S, the accumulate kernels
add the scaled gradient into the persistent buffers, and the caller divides
the sum by one scale. Micro-batches of different B*S in one accumulation
window would therefore be summed at different scales. The model refuses this.

Checks:
  (a) fixed B*S in one window, with different numbers of masked targets and
      an evaluation forward of another shape in between: no error, one scale;
  (b) a backward with another B*S in the open window raises ValueError naming
      both scales, and leaves the accumulated gradients untouched;
  (c) after zero_grad() the other B*S is accepted;
  (d) after zeroing the gradient buffers directly, end_grad_window() opens a
      new window and the other B*S is accepted; without it the guard still
      refuses;
  (e) carry_loss_scale off: mixed B*S in one window is accepted (the plain
      path has no shared scale).

Usage (needs the GPU and cuda/tensor_ops_cuda.so):
    venv/bin/python3 tests/test_carry_window_guard.py
"""

import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpu_array import GpuArray, gpu, set_fp16_matmul  # noqa: E402
import model.gpt_gpu as M  # noqa: E402
from model.gpt_gpu import GPTGpu  # noqa: E402

_passed = 0
_failed = 0


def check(cond, name, detail=""):
    global _passed, _failed
    if cond:
        _passed += 1
    else:
        _failed += 1
        print("FAIL: " + name + (" (" + detail + ")" if detail else ""))


def build(D=256, H=4, L=2, V=1000, S=128, seed=1):
    random.seed(seed)
    np.random.seed(seed)
    return GPTGpu(V, D, H, L, 4 * D, S, dropout=0.0)


def data(B, S, V, seed, valid=None):
    """Random ids and targets; with `valid`, all but that many targets are -1."""
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, V, (B, S)).astype(np.int32)
    tg = rng.integers(0, V, (B, S)).astype(np.int32)
    if valid is not None:
        flat = tg.reshape(-1)
        keep = np.zeros(flat.size, bool)
        keep[rng.choice(flat.size, valid, replace=False)] = True
        flat[~keep] = -1
    return ids, tg


def fwd_bwd(model, ids, tg):
    """Forward, cross-entropy, backward. Returns the scale backward used."""
    B, S = ids.shape
    V = model.vocab_size
    nv = int((tg >= 0).sum())
    logits = model.forward(ids.ravel().tolist(), training=False, B=B, S=S)
    T = GpuArray.from_numpy_int32(tg.ravel().astype(np.int32))
    _loss, g = gpu.cross_entropy(logits.reshape(B * S, V), T, n_valid=nv)
    T.free()
    g = g.reshape(B, S, V)
    (logits._parent or logits).free()
    model.backward(g)
    gpu.sync()
    return model.loss_scale


def grads(model):
    return [gr.to_numpy(np.float32).copy() for _p, gr in model.parameters()]


def zero(model):
    model.zero_grad()
    gpu.sync()


def raises_value_error(fn):
    try:
        fn()
    except ValueError as exc:
        return str(exc)
    return None


def main():
    gpu.create_stream()
    set_fp16_matmul(True)
    M.USE_CUBLAS_ATTENTION = False
    M.USE_FP16_ACTIVATIONS = True
    M.FP16_CACHE = False

    model = build()
    V = model.vocab_size
    model.carry_loss_scale = True
    zero(model)

    # (a) fixed B*S: the scale depends on B*S only, not on the valid targets
    scales = []
    msg = None
    try:
        for i, nv in enumerate((None, 37, 1)):
            ids, tg = data(4, 64, V, seed=20 + i, valid=nv)
            scales.append(fwd_bwd(model, ids, tg))
            ev = model.forward(data(1, 32, V, 99)[0].ravel().tolist(),
                               training=False, B=1, S=32)
            (ev._parent or ev).free()
    except ValueError as exc:
        msg = str(exc)
    check(msg is None and len(scales) == 3 and len(set(scales)) == 1,
          "fixed B*S window with masked targets and eval forwards",
          "scales %s, error %s" % (scales, msg))

    # (b) another B*S in the open window is refused, gradients untouched
    before = grads(model)
    ids1, tg1 = data(1, 64, V, seed=30)
    msg = raises_value_error(lambda: fwd_bwd(model, ids1, tg1))
    gpu.sync()
    after = grads(model)
    check(msg is not None, "other B*S in an open window raises ValueError")
    check(msg is not None and "mixed micro-batch sizes are not supported" in msg
          and "64" in msg and "%g" % scales[0] in msg,
          "the error names both scales", str(msg))
    check(all(np.array_equal(a, b) for a, b in zip(before, after)),
          "a refused backward leaves the accumulated gradients untouched")

    # (c) zero_grad() opens a new window
    zero(model)
    msg = raises_value_error(lambda: fwd_bwd(model, ids1, tg1))
    check(msg is None and model.loss_scale == 64.0,
          "after zero_grad() the other B*S is accepted",
          "error %s, scale %g" % (msg, model.loss_scale))

    # (d) buffers zeroed directly: refused until end_grad_window()
    ids3, tg3 = data(3, 64, V, seed=40)
    for _p, g in model.parameters():
        g.zero_()
    gpu.sync()
    msg = raises_value_error(lambda: fwd_bwd(model, ids3, tg3))
    check(msg is not None,
          "zeroing the buffers directly does not open a new window")
    model.end_grad_window()
    msg = raises_value_error(lambda: fwd_bwd(model, ids3, tg3))
    check(msg is None, "end_grad_window() opens a new window", str(msg))

    # (e) carry off: no shared scale, mixed sizes are accepted
    model.carry_loss_scale = False
    zero(model)
    msg = raises_value_error(lambda: (fwd_bwd(model, ids3, tg3),
                                      fwd_bwd(model, ids1, tg1)))
    check(msg is None, "carry off: mixed B*S in one window is accepted", str(msg))
    zero(model)

    print("carry window guard: %d passed, %d failed" % (_passed, _failed))
    return 1 if _failed else 0


if __name__ == "__main__":
    sys.exit(main())
