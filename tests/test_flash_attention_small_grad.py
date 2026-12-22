"""WMMA flash-attention backward with small / large upstream gradients.

Regression test for the flash-attention backward FP16 underflow: both WMMA backward
kernels (FP32-QKV `wmma_flash_attention_backward` and FP16-QKV
`wmma_flash_attention_backward_fp16qkv`, the two entry points
model/gpt_gpu.py calls) cast dO and dS to FP16. A mean-reduced loss puts a
1/N factor (N = B*S) on dO, so unscaled it is subnormal in FP16 and dQ/dK/dV
come out badly wrong. The kernels now scale dO per block by a power of two.

Reference: FP64 NumPy softmax-attention backward on the same FP16-rounded
Q/K/V. Pass: relative L2 error < 2e-2 for dQ and dK, < 1e-2 for dV, at every
dO magnitude, and the error must not grow as dO shrinks.

Run: python3 tests/test_flash_attention_small_grad.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpu_array import GpuArray, gpu  # noqa: E402

TOL_QK = 2e-2
TOL_V = 1e-2
# dO = randn * mag. 0.1 is what the old test used; 1/N for N = B*S of
# 2048 (B=8), 10240 (B=40), 81920 (B=40 with 8x accumulation); 3e-7 = median
# |dO| measured at the Large step-22k checkpoint (max 6.9e-6); 4 = sum loss.
MAGS = [0.1, 1.0 / 2048, 1.0 / 10240, 1.0 / 81920, 3e-7, 4.0]


def _mask(B, H, S, doc_ids):
    """(BH, S, S) bool: key j visible from query i."""
    m = np.tril(np.ones((S, S), dtype=bool))[None].repeat(B * H, axis=0)
    if doc_ids is not None:
        d = doc_ids.reshape(B, S)
        same = d[:, :, None] == d[:, None, :]            # (B, S, S)
        m &= np.repeat(same, H, axis=0)                  # bh // H == b
    return m


def _reference(Q, K, V, dO, scale, mask):
    """FP64 attention backward. Returns O, dQ, dK, dV."""
    Q = Q.astype(np.float64); K = K.astype(np.float64)
    V = V.astype(np.float64); dO = dO.astype(np.float64)
    s = np.matmul(Q, K.transpose(0, 2, 1)) * scale
    s = np.where(mask, s, -np.inf)
    s -= s.max(axis=-1, keepdims=True)
    P = np.exp(s)
    P /= P.sum(axis=-1, keepdims=True)
    O = np.matmul(P, V)
    dV = np.matmul(P.transpose(0, 2, 1), dO)
    dP = np.matmul(dO, V.transpose(0, 2, 1))
    dS = P * (dP - (dP * P).sum(axis=-1, keepdims=True))
    dQ = np.matmul(dS, K) * scale
    dK = np.matmul(dS.transpose(0, 2, 1), Q) * scale
    return O, dQ, dK, dV


def _rel(a, ref):
    return float(np.linalg.norm(a.astype(np.float64) - ref) / max(np.linalg.norm(ref), 1e-300))


def _run_case(variant, B, H, S, dk, doc_ids_np, seed, qk_gain=1.0):
    """Returns list of (mag, eq, ek, ev) for one variant / masking setup."""
    BH = B * H
    rng = np.random.RandomState(seed)
    # FP16-rounded inputs, so both kernels and the reference see the same values.
    # qk_gain > 1 gives peaked attention rows, as trained late layers have.
    Q_np = (rng.randn(BH, S, dk) * qk_gain).astype(np.float16).astype(np.float32)
    K_np = (rng.randn(BH, S, dk) * qk_gain).astype(np.float16).astype(np.float32)
    V_np = rng.randn(BH, S, dk).astype(np.float16).astype(np.float32)
    G_np = rng.randn(BH, S, dk).astype(np.float32)
    scale = 1.0 / np.sqrt(dk)          # Q is passed raw; the kernel pre-scales it
    mask = _mask(B, H, S, doc_ids_np)

    Q = GpuArray.from_numpy(Q_np); K = GpuArray.from_numpy(K_np); V = GpuArray.from_numpy(V_np)
    doc = GpuArray.from_numpy_int32(doc_ids_np) if doc_ids_np is not None else None
    O, L, M = gpu.wmma_flash_attention_forward(Q, K, V, BH, S, dk, scale, doc_ids=doc, n_heads=H)
    if variant == 'fp16qkv':
        Qh = Q.to_fp16(free_self=False); Kh = K.to_fp16(free_self=False); Vh = V.to_fp16(free_self=False)

    out = []
    for mag in MAGS:
        dO_np = (G_np * np.float32(mag)).astype(np.float32)
        O_ref, dQ_ref, dK_ref, dV_ref = _reference(Q_np, K_np, V_np, dO_np, scale, mask)
        dO = GpuArray.from_numpy(dO_np)
        if variant == 'fp16qkv':
            dQ, dK, dV = gpu.wmma_flash_attention_backward_fp16qkv(
                Qh, Kh, Vh, O, dO, L, M, BH, S, dk, scale, doc_ids=doc, n_heads=H)
        else:
            dQ, dK, dV = gpu.wmma_flash_attention_backward(
                Q, K, V, O, dO, L, M, BH, S, dk, scale, doc_ids=doc, n_heads=H)
        gpu.sync()
        out.append((mag, _rel(dQ.to_numpy(np.float32), dQ_ref),
                    _rel(dK.to_numpy(np.float32), dK_ref),
                    _rel(dV.to_numpy(np.float32), dV_ref)))
        for g in (dO, dQ, dK, dV):
            g.free()
    o_err = _rel(O.to_numpy(np.float32), O_ref)
    assert o_err < 1e-2, "forward O mismatch vs reference: %.3e" % o_err
    for g in (Q, K, V, O, L, M):
        g.free()
    if doc is not None:
        doc.free()
    if variant == 'fp16qkv':
        Qh.free(); Kh.free(); Vh.free()
    return out


def _check(name, rows):
    ok = True
    base = rows[0]                                       # mag 0.1
    for mag, eq, ek, ev in rows:
        good = eq < TOL_QK and ek < TOL_QK and ev < TOL_V
        # error must not grow as dO shrinks (or grows): scale-invariant
        flat = (eq <= 1.5 * base[1] + 1e-4 and ek <= 1.5 * base[2] + 1e-4
                and ev <= 1.5 * base[3] + 1e-4)
        ok &= good and flat
        print("  %-22s dO=randn*%-10.3e relL2 dQ=%.3e dK=%.3e dV=%.3e [%s]%s" % (
            name, mag, eq, ek, ev, "PASS" if good and flat else "FAIL",
            "" if flat or not good else " (error grows with |dO| scale)"))
    return ok


def _doc_ids(B, S):
    """Packed sequences. All boundaries are inside the first 64-wide KV tile:
    the WMMA *forward* kernel returns NaN for a query whose document starts at
    position >= 64 (first KV tile fully masked -> exp(-inf - -inf)), which is
    a separate, pre-existing forward bug and not what this file tests."""
    d = np.zeros((B, S), dtype=np.int32)
    cuts = [[17, 40], [7, 63]]
    for b in range(B):
        for c in cuts[b % len(cuts)]:
            if c < S:
                d[b, c:] += 1
        d[b] += 10 * b
    return d.reshape(-1)


def test_small_grad():
    print("=== WMMA flash attention backward vs FP64 reference (small/large dO) ===")
    ok = True
    B, H, S, dk = 2, 4, 256, 64                          # BH = 8
    for variant in ('fp32qkv', 'fp16qkv'):
        ok &= _check(variant + " causal", _run_case(variant, B, H, S, dk, None, 11))
        ok &= _check(variant + " causal sharp", _run_case(variant, B, H, S, dk, None, 14, qk_gain=2.0))
        ok &= _check(variant + " doc_ids", _run_case(variant, B, H, S, dk, _doc_ids(B, S), 12))
    # A second shape (3 Q tiles, B=1). S stays a multiple of 64: with a partial
    # last Q tile both backward kernels read never-written rows of Ph_dSh
    # (0 * garbage -> intermittent NaN in dK/dV), a separate pre-existing bug.
    for variant in ('fp32qkv', 'fp16qkv'):
        ok &= _check(variant + " S=192", _run_case(variant, 1, 8, 192, dk, None, 13))
    return ok


def test_mixed_magnitude_blocks():
    """dO whose magnitude differs by 2^20 between Q tiles and between (b,h):
    each block must unscale its own dK/dV partial before the atomicAdd."""
    print("=== per-block scale: mixed dO magnitudes across Q tiles / heads ===")
    B, H, S, dk = 2, 4, 256, 64
    BH = B * H
    rng = np.random.RandomState(21)
    Q_np = rng.randn(BH, S, dk).astype(np.float16).astype(np.float32)
    K_np = rng.randn(BH, S, dk).astype(np.float16).astype(np.float32)
    V_np = rng.randn(BH, S, dk).astype(np.float16).astype(np.float32)
    dO_np = rng.randn(BH, S, dk).astype(np.float32)
    mags = np.array([1e-6, 1.0, 3e-4, 1e-2], dtype=np.float32)   # per Q tile
    for t in range(4):
        dO_np[:, t * 64:(t + 1) * 64] *= mags[t]
    dO_np[1::2] *= np.float32(1.0 / 512)
    dO_np[3, 64:128] = 0.0                                # an all-zero tile (s = 1)
    scale = 1.0 / np.sqrt(dk)
    _, dQ_ref, dK_ref, dV_ref = _reference(Q_np, K_np, V_np, dO_np, scale, _mask(B, H, S, None))

    ok = True
    Q = GpuArray.from_numpy(Q_np); K = GpuArray.from_numpy(K_np); V = GpuArray.from_numpy(V_np)
    dO = GpuArray.from_numpy(dO_np)
    O, L, M = gpu.wmma_flash_attention_forward(Q, K, V, BH, S, dk, scale)
    Qh = Q.to_fp16(free_self=False); Kh = K.to_fp16(free_self=False); Vh = V.to_fp16(free_self=False)
    for variant in ('fp32qkv', 'fp16qkv'):
        if variant == 'fp16qkv':
            dQ, dK, dV = gpu.wmma_flash_attention_backward_fp16qkv(Qh, Kh, Vh, O, dO, L, M, BH, S, dk, scale)
        else:
            dQ, dK, dV = gpu.wmma_flash_attention_backward(Q, K, V, O, dO, L, M, BH, S, dk, scale)
        gpu.sync()
        dQ_np = dQ.to_numpy(np.float32)
        # dQ per Q tile (each tile has its own scale); dK/dV are sums over tiles
        worst_q = 0.0
        for t in range(4):
            sl = slice(t * 64, (t + 1) * 64)
            for bh in range(BH):
                n = np.linalg.norm(dQ_ref[bh, sl])
                if n > 0:
                    worst_q = max(worst_q, _rel(dQ_np[bh, sl], dQ_ref[bh, sl]))
                else:
                    worst_q = max(worst_q, float(np.abs(dQ_np[bh, sl]).max()))
        ek = _rel(dK.to_numpy(np.float32), dK_ref)
        ev = _rel(dV.to_numpy(np.float32), dV_ref)
        good = worst_q < TOL_QK and ek < TOL_QK and ev < TOL_V
        ok &= good
        print("  %-8s worst per-(bh,tile) dQ=%.3e  dK=%.3e dV=%.3e [%s]" % (
            variant, worst_q, ek, ev, "PASS" if good else "FAIL"))
        for g in (dQ, dK, dV):
            g.free()
    for g in (Q, K, V, dO, O, L, M, Qh, Kh, Vh):
        g.free()
    return ok


if __name__ == "__main__":
    ok = test_small_grad()
    ok &= test_mixed_magnitude_blocks()
    print("\nALL PASS" if ok else "\nFAILED")
    sys.exit(0 if ok else 1)
