"""
Per-document positions (packing gap 2).

GpuEmbedding.forward(..., pos_ids=) adds pos_weight[pos_ids] instead of
pos_weight[0..S-1]; backward scatter-adds the gradient into d_pos_weight by
pos_ids. Without pos_ids the old path runs.

Checks:
  (a) embedding forward with reset pos_ids equals NumPy token_weight[ids] +
      pos_weight[pos_ids];
  (b) embedding backward: d_pos_weight equals the NumPy scatter-add (np.add.at)
      of the incoming gradient, rows never addressed stay 0, d_token_weight is
      the same as on the default path;
  (c) pos_ids = arange gives the default path's output (bit for bit) and its
      position gradient (float32 tolerance: atomics change the sum order);
  (d) whole model: logits with pos_ids = arange equal the default logits, the
      position gradient agrees with the default one, and reset pos_ids change
      the logits;
  (e) whole model, reset pos_ids: d_pos_weight agrees with a central finite
      difference of the loss along a random direction of pos_weight.

Usage (needs the GPU and cuda/tensor_ops_cuda.so):
    venv/bin/python3 tests/test_packed_positions.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpu_array import GpuArray, gpu  # noqa: E402
from model.gpt_gpu import GpuEmbedding, GPTGpu  # noqa: E402

_passed = 0
_failed = 0


def check(cond, name):
    global _passed, _failed
    if cond:
        _passed += 1
    else:
        _failed += 1
        print("FAIL: " + name)


def reset_positions(B, S, rng):
    """Row-local document positions: restart at 0 at random document starts."""
    pos = np.zeros((B, S), dtype=np.int32)
    for b in range(B):
        cuts = sorted(set(rng.integers(1, S, size=rng.integers(1, 6)).tolist()))
        p = 0
        for s in range(S):
            if s in cuts:
                p = 0
            pos[b, s] = p
            p += 1
    pos[0] = np.arange(S)          # one row with no boundary
    if B > 1:
        pos[1, :] = 0              # one row of 1-token documents
    return pos


def test_embedding(B, S, D, V, max_len, seed):
    tag = "embedding B=%d S=%d D=%d" % (B, S, D)
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    emb = GpuEmbedding(V, D, max_len, dropout=0.0)
    tw = emb.token_weight.to_numpy(dtype=np.float32)
    pw = emb.pos_weight.to_numpy(dtype=np.float32)
    ids = rng.integers(0, V, size=(B, S)).astype(np.int32)
    pos = reset_positions(B, S, rng)
    grad = rng.standard_normal((B, S, D)).astype(np.float32)

    def run(pos_np):
        emb.d_pos_weight.zero_()
        emb.d_token_weight.zero_()
        ids_g = GpuArray.from_numpy_int32(ids.ravel())
        pos_g = None if pos_np is None else GpuArray.from_numpy_int32(pos_np.ravel())
        out = emb.forward(ids_g, B, S, training=False, pos_ids=pos_g)
        o = out.to_numpy(dtype=np.float32)
        g = GpuArray.from_numpy(grad)
        emb.backward(g)
        gpu.sync()
        dp = emb.d_pos_weight.to_numpy(dtype=np.float32)
        dt = emb.d_token_weight.to_numpy(dtype=np.float32)
        g.free(); out.free(); ids_g.free()
        if pos_g is not None:
            pos_g.free()
        return o, dp, dt

    o_def, dp_def, dt_def = run(None)
    o_ar, dp_ar, dt_ar = run(np.tile(np.arange(S, dtype=np.int32), (B, 1)))
    o_rs, dp_rs, dt_rs = run(pos)

    # (a)
    ref_o = tw[ids] + pw[pos]
    check(np.array_equal(o_rs, ref_o), tag + ": forward with reset pos_ids equals NumPy gather + add")
    # (b)
    ref_dp = np.zeros((max_len, D), dtype=np.float64)
    np.add.at(ref_dp, pos.ravel(), grad.reshape(B * S, D).astype(np.float64))
    err = float(np.max(np.abs(dp_rs.astype(np.float64) - ref_dp)))
    scale = float(np.max(np.abs(ref_dp)))
    check(err <= 1e-5 * scale, "%s: position gradient vs NumPy scatter-add (err %.3e, max %.3e)"
          % (tag, err, scale))
    unused = np.setdiff1d(np.arange(max_len), np.unique(pos))
    if max_len > S:                 # with max_len == S the arange row addresses every position
        check(len(unused) > 0 and not np.any(dp_rs[unused]), tag + ": unaddressed position rows stay 0")
    terr = float(np.max(np.abs(dt_rs.astype(np.float64) - dt_def)))
    check(terr <= 1e-5 * float(np.max(np.abs(dt_def))), tag + ": token gradient unchanged by pos_ids")
    # (c)
    check(np.array_equal(o_ar, o_def), tag + ": pos_ids=arange forward bit-identical to default")
    ref_def = np.zeros((max_len, D), dtype=np.float64)
    ref_def[:S] = grad.astype(np.float64).sum(axis=0)
    e1 = float(np.max(np.abs(dp_ar.astype(np.float64) - ref_def)))
    e2 = float(np.max(np.abs(dp_def.astype(np.float64) - ref_def)))
    sc = float(np.max(np.abs(ref_def)))
    check(e1 <= 1e-5 * sc and e2 <= 1e-5 * sc,
          "%s: pos_ids=arange position gradient equals default (%.3e / %.3e of %.3e)" % (tag, e1, e2, sc))
    check(emb._pos_ids is None, tag + ": pos_ids not kept after backward")


def model_loss_grad(model, ids, targets, pos_np, want_grad=True):
    B, S = ids.shape
    V = model.vocab_size
    pos_g = None if pos_np is None else GpuArray.from_numpy_int32(pos_np.ravel())
    logits = model.forward(ids, training=False, pos_ids=pos_g)
    lg = logits.to_numpy(dtype=np.float32)
    tg = GpuArray.from_numpy_int32(targets.ravel())
    loss, grad_2d = gpu.cross_entropy(logits.reshape(B * S, V), tg)
    tg.free()
    dp = None
    for _p, g in model.parameters():
        g.zero_()
    model.backward(grad_2d.reshape(B, S, V))
    gpu.sync()
    if want_grad:
        dp = model.embedding.d_pos_weight.to_numpy(dtype=np.float64)
    for _p, g in model.parameters():
        g.zero_()
    (grad_2d._parent or grad_2d).free()
    (logits._parent or logits).free()
    if pos_g is not None:
        pos_g.free()
    # float64 loss from the logits (the kernel's float32 mean is too coarse for a difference)
    z = lg.reshape(B * S, V).astype(np.float64)
    z -= z.max(axis=1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    loss64 = -float(np.mean(lp[np.arange(B * S), targets.ravel()]))
    return lg, loss, loss64, dp


def test_model():
    V, D, H, L, S, B = 8192, 256, 4, 2, 64, 4
    np.random.seed(11)
    rng = np.random.default_rng(11)
    model = GPTGpu(V, D, H, L, 4 * D, S, dropout=0.0)
    ids = rng.integers(0, V, size=(B, S)).astype(np.int64)
    targets = rng.integers(0, V, size=(B, S)).astype(np.int32)
    arange = np.tile(np.arange(S, dtype=np.int32), (B, 1))
    pos = reset_positions(B, S, rng)

    lg_def, loss_def, _, dp_def = model_loss_grad(model, ids, targets, None)
    lg_ar, loss_ar, _, dp_ar = model_loss_grad(model, ids, targets, arange)
    lg_rs, loss_rs, l64_rs, dp_rs = model_loss_grad(model, ids, targets, pos)

    # (d)
    check(np.array_equal(lg_ar, lg_def) and loss_ar == loss_def,
          "model: logits with pos_ids=arange bit-identical to default")
    rel = float(np.linalg.norm(dp_ar - dp_def) / np.linalg.norm(dp_def))
    check(rel <= 1e-4, "model: pos_ids=arange position gradient equals default (rel %.3e)" % rel)
    check(not np.array_equal(lg_rs, lg_def), "model: reset pos_ids change the logits")
    check(np.all(np.isfinite(lg_rs)) and np.all(np.isfinite(dp_rs)), "model: reset pos_ids finite")
    unused = np.setdiff1d(np.arange(S), np.unique(pos))
    check(not np.any(dp_rs[unused]) if len(unused) else True,
          "model: unaddressed position rows have zero gradient")

    # (e) directional finite difference on pos_weight
    pw = model.embedding.pos_weight
    pw0 = pw.to_numpy(dtype=np.float32)
    direction = rng.standard_normal(pw0.shape).astype(np.float32)
    direction /= np.linalg.norm(direction)
    analytic = float(np.sum(dp_rs * direction.astype(np.float64)))
    best = None
    for eps in (0.3, 0.1, 0.03):
        vals = []
        for sign in (+1.0, -1.0):
            pw.copy_from(GpuArray.from_numpy((pw0 + sign * eps * direction).astype(np.float32)))
            _, _, l64, _ = model_loss_grad(model, ids, targets, pos, want_grad=False)
            vals.append(l64)
        fd = (vals[0] - vals[1]) / (2 * eps)
        relerr = abs(fd - analytic) / max(abs(analytic), 1e-12)
        if best is None or relerr < best[0]:
            best = (relerr, eps, fd)
    pw.copy_from(GpuArray.from_numpy(pw0))
    check(best[0] <= 0.05,
          "model: position gradient vs finite difference (analytic %.5e, fd %.5e at eps %g, rel %.3e)"
          % (analytic, best[2], best[1], best[0]))
    print("  finite difference: analytic %.5e, fd %.5e (eps %g), rel err %.3e"
          % (analytic, best[2], best[1], best[0]))


def main():
    test_embedding(4, 64, 64, 1000, 64, 1)
    test_embedding(8, 256, 768, 8192, 256, 2)
    test_embedding(3, 37, 48, 500, 128, 3)      # S < max_seq_len, odd sizes
    test_model()
    print("packed positions: %d passed, %d failed" % (_passed, _failed))
    return 1 if _failed else 0


if __name__ == "__main__":
    sys.exit(main())
