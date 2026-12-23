"""
Cross-entropy ignore index (packing gap 1).

cross_entropy_kernel ignores a row whose target is < 0 (loss 0, zero gradient
row) and takes the mean over n_valid = number of rows with target >= 0.

Checks:
  (a) loss and gradient with -1 targets match a NumPy float64 reference, on the
      sync path (gpu.cross_entropy) and the async path (cross_entropy_async +
      read_last_loss), including ignored rows in the first / last position and
      targets in column 0 and V-1;
  (b) ignored gradient rows are exactly 0, valid rows sum to 0;
  (c) the two paths give the same gradient bit for bit;
  (d) without ignored targets, n_valid=N is bit-identical to n_valid=None;
  (e) all rows ignored: loss 0, gradient 0, finite;
  (f) n_valid outside 0..N raises; fused_lm_head_ce rejects negative targets and
      still runs on non-negative ones.

Usage (needs the GPU and cuda/tensor_ops_cuda.so):
    venv/bin/python3 tests/test_ce_ignore_index.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpu_array import GpuArray, GpuArrayFP16, GpuOps, gpu  # noqa: E402

_passed = 0
_failed = 0


def check(cond, name):
    global _passed, _failed
    if cond:
        _passed += 1
    else:
        _failed += 1
        print("FAIL: " + name)


def reference(logits, targets):
    """Mean over valid rows; float64."""
    N = logits.shape[0]
    valid = targets >= 0
    nv = int(valid.sum())
    z = logits.astype(np.float64)
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    rows = np.arange(N)[valid]
    loss = -np.sum(np.log(p[rows, targets[valid]])) / max(nv, 1)
    g = p.copy()
    g[rows, targets[valid]] -= 1.0
    g[~valid] = 0.0
    return loss, g / max(nv, 1), nv


def run_sync(logits, targets, n_valid):
    lg = GpuArray.from_numpy(logits)
    tg = GpuArray.from_numpy_int32(targets)
    loss, grad = GpuOps.cross_entropy(lg, tg, n_valid=n_valid)
    g = grad.to_numpy(dtype=np.float32)
    grad.free(); lg.free(); tg.free()
    return loss, g


def run_async(logits, targets, n_valid):
    lg = GpuArray.from_numpy(logits)
    tg = GpuArray.from_numpy_int32(targets)
    grad = GpuOps.cross_entropy_async(lg, tg, n_valid=n_valid)
    gpu.sync()
    loss = GpuOps.read_last_loss()
    g = grad.to_numpy(dtype=np.float32)
    grad.free(); lg.free(); tg.free()
    return loss, g


def case(name, N, V, ignore_frac, seed):
    rng = np.random.default_rng(seed)
    logits = (rng.standard_normal((N, V)) * 2.0).astype(np.float32)
    targets = rng.integers(0, V, size=N).astype(np.int32)
    targets[N // 2] = 0
    targets[N // 2 + 1] = V - 1
    ign = rng.random(N) < ignore_frac
    ign[0] = True
    ign[-1] = True
    ign[N // 2] = False
    ign[N // 2 + 1] = False
    targets[ign] = -1
    ref_loss, ref_grad, nv = reference(logits, targets)

    out = {}
    for path, fn in (("sync", run_sync), ("async", run_async)):
        loss, g = fn(logits, targets, nv)
        out[path] = g
        tag = "%s %s (N=%d V=%d valid=%d)" % (name, path, N, V, nv)
        check(np.isfinite(loss) and abs(loss - ref_loss) <= 2e-5 * max(1.0, abs(ref_loss)),
              "%s: loss %r vs reference %r" % (tag, loss, ref_loss))
        check(np.all(np.isfinite(g)), tag + ": gradient finite")
        err = float(np.max(np.abs(g.astype(np.float64) - ref_grad)))
        check(err <= 2e-6 / nv * 100, "%s: gradient max abs error %.3e" % (tag, err))
        rel = float(np.linalg.norm(g.astype(np.float64) - ref_grad) / np.linalg.norm(ref_grad))
        check(rel <= 1e-5, "%s: gradient relative error %.3e" % (tag, rel))
        check(not np.any(g[ign]), tag + ": ignored rows are exactly zero")
        rowsum = float(np.max(np.abs(g[~ign].astype(np.float64).sum(axis=1))))
        check(rowsum <= 1e-5 / nv * 100, "%s: valid rows sum to 0 (worst %.3e)" % (tag, rowsum))
    check(np.array_equal(out["sync"], out["async"]), name + ": sync and async gradients bit-identical")


def test_unpacked_identity():
    N, V = 2048, 8192
    rng = np.random.default_rng(7)
    logits = (rng.standard_normal((N, V)) * 2.0).astype(np.float32)
    targets = rng.integers(0, V, size=N).astype(np.int32)
    l0, g0 = run_sync(logits, targets, None)
    l1, g1 = run_sync(logits, targets, N)
    check(l0 == l1 and np.array_equal(g0, g1), "n_valid=N bit-identical to n_valid=None (sync)")
    a0, h0 = run_async(logits, targets, None)
    a1, h1 = run_async(logits, targets, N)
    check(a0 == a1 and np.array_equal(h0, h1), "n_valid=N bit-identical to n_valid=None (async)")
    check(np.array_equal(g0, h0), "sync and async gradients bit-identical without ignored rows")
    ref_loss, ref_grad, _ = reference(logits, targets)
    check(abs(l0 - ref_loss) <= 2e-5 * ref_loss, "no ignored rows: loss vs reference")
    check(float(np.max(np.abs(g0.astype(np.float64) - ref_grad))) <= 1e-7,
          "no ignored rows: gradient vs reference")


def test_all_ignored():
    N, V = 64, 8192
    rng = np.random.default_rng(3)
    logits = rng.standard_normal((N, V)).astype(np.float32)
    targets = np.full(N, -1, dtype=np.int32)
    for path, fn in (("sync", run_sync), ("async", run_async)):
        loss, g = fn(logits, targets, 0)
        check(loss == 0.0, "all ignored (%s): loss is 0 (%r)" % (path, loss))
        check(not np.any(g), "all ignored (%s): gradient is 0" % path)


def test_rejections():
    N, V, D = 32, 512, 64
    rng = np.random.default_rng(5)
    logits = rng.standard_normal((N, V)).astype(np.float32)
    targets = rng.integers(0, V, size=N).astype(np.int32)
    for bad in (-1, N + 1):
        try:
            run_sync(logits, targets, bad)
            check(False, "n_valid=%d raises ValueError" % bad)
        except ValueError:
            check(True, "n_valid raises")

    x = GpuArray.from_numpy(rng.standard_normal((N, D)).astype(np.float32))
    w32 = GpuArray.from_numpy((rng.standard_normal((V, D)) * 0.05).astype(np.float32))
    w16 = GpuArrayFP16.from_fp32(w32)
    bias = GpuArray.zeros((V,))
    tg = GpuArray.from_numpy_int32(targets)
    loss, gx = GpuOps.fused_lm_head_ce(x, w16, bias, tg, D, V)
    check(np.isfinite(loss) and np.all(np.isfinite(gx.to_numpy())),
          "fused_lm_head_ce still runs on non-negative targets")
    gx.free(); tg.free()
    neg = targets.copy()
    neg[5] = -1
    tg = GpuArray.from_numpy_int32(neg)
    try:
        GpuOps.fused_lm_head_ce(x, w16, bias, tg, D, V)
        check(False, "fused_lm_head_ce rejects a negative target")
    except ValueError:
        check(True, "fused rejects")
    tg.free()


def main():
    case("training shape", 2048, 8192, 0.05, 20261222)
    case("half ignored", 512, 8192, 0.5, 1)
    case("small vocab", 300, 100, 0.2, 2)       # V < block size
    case("odd vocab", 257, 1000, 0.1, 3)
    test_unpacked_identity()
    test_all_ignored()
    test_rejections()
    print("ce ignore index: %d passed, %d failed" % (_passed, _failed))
    return 1 if _failed else 0


if __name__ == "__main__":
    sys.exit(main())
