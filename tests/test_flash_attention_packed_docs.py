"""WMMA forward NaN for a document start >= 64: WMMA flash-attention forward (and the
backward fed by it) with packed documents whose start lies in KV tile >= 1.

Root cause: wmma_flash_attention_fwd_kernel's online softmax computes
__expf(prev_max - new_max) with both = -inf when every key in the first KV
tile(s) is masked by doc_ids -> NaN in O and l for the whole row.
Deterministic: fails on the pre-fix library (NaN rows), passes since the fix
landed on 2026-12-18. Reference: independent FP64 NumPy attention on the same
FP16-rounded inputs, with the batch row of bh taken as bh // H.

Cases cover B>1 where only a LATER batch row starts a document at >= 64 (so a
wrong bh -> batch-row mapping shows up as an error against the reference, and
the per-batch-row NaN counts printed for the old library show which rows are
hit), and S=65 with a document starting at 64.

Backward and S % 64 != 0: a partial last Q tile is the separate backward bug
(NaN when S is not a multiple of 64; intermittent, fixed at the same time). For
such cases the backward is run only with --bwd-odd-s. The forward is always
checked.

Run (GPU must be free; never while a training run is live):
  fixed library (default):  python3 tests/test_flash_attention_packed_docs.py [--bwd-odd-s]
     must end with "ALL PASS" (exit 0; any failure exits 1).
  old library, power check (every trigger case must give forward NaN):
     python3 tests/test_flash_attention_packed_docs.py --lib /path/to/old/tensor_ops_cuda.so --expect-fail
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wmma_test_common as C  # noqa: E402

TOL_O, TOL_QK, TOL_V = 1e-2, 2e-2, 1e-2


def _docs(B, S, starts_per_batch):
    d = np.zeros((B, S), np.int32)
    for b, starts in enumerate(starts_per_batch):
        for k, st in enumerate(sorted(starts)):
            d[b, st:] = k + 1
    return d.reshape(-1)


# (B, H, S, document starts per batch row). A start >= 64 puts the first
# visible key of a query in KV tile >= 1 (the trigger).
CASES = [
    (1, 2, 256, [[40]]),                         # control: no start >= 64
    (2, 3, 256, [[17], [7, 63]]),                # control, B>1
    (1, 2, 256, [[64]]),                         # repro: 192 NaN rows before the fix
    (1, 2, 256, [[150]]),                        # repro: 106 NaN rows
    (2, 2, 256, [[10, 200], [128]]),             # middle-tile and tile-aligned starts
    (2, 3, 256, [[20], [100]]),                  # B>1: ONLY batch row 1 triggers (bh 3..5)
    (3, 2, 192, [[], [30], [64, 130]]),          # B>1: only the last batch row triggers
    (1, 2, 256, [[63, 64, 65, 191, 192, 255]]),  # 1-token docs at tile edges
    (1, 2, 65, [[64]]),                          # S=65, doc starts at 64 (partial Q tile)
    (2, 2, 65, [[], [64]]),                      # S=65, B>1, second row only
    (1, 2, 100, [[70, 71]]),                     # odd S, start in the partial tile
    (1, 4, 1024, [[300, 700, 1000]]),            # S=1024 training shape
]


def run(args):
    ga, _ = C.load_gpu(args.lib, args.repo)
    GpuArray, gpu = ga.GpuArray, ga.gpu
    fails = 0
    for B, H, S, starts in CASES:
        dk = 64
        BH = B * H
        scale = 1.0 / np.sqrt(dk)
        trigger = any(st >= 64 for row in starts for st in row)
        rng = np.random.RandomState(1000 * B + 10 * H + S)
        Qn, Kn, Vn = (rng.randn(BH, S, dk).astype(np.float16).astype(np.float32) for _ in range(3))
        dOn = (rng.randn(BH, S, dk) * 1e-3).astype(np.float32)
        doc_np = _docs(B, S, starts)
        Or, dQr, dKr, dVr = C.reference(Qn, Kn, Vn, dOn, scale, C.mask(B, H, S, doc_np))
        nV, ndO = np.linalg.norm(Vn), np.linalg.norm(dOn)
        Q, K, V, dO = (GpuArray.from_numpy(x) for x in (Qn, Kn, Vn, dOn))
        doc = GpuArray.from_numpy_int32(doc_np)
        O, L, M = gpu.wmma_flash_attention_forward(Q, K, V, BH, S, dk, scale, doc_ids=doc, n_heads=H)
        gpu.sync()
        o = O.to_numpy(np.float32)
        l = L.to_numpy(np.float32)
        bad = ~np.isfinite(o).all(axis=2) | ~np.isfinite(l)          # (BH, S)
        per_b = bad.reshape(B, H, S).any(axis=1).sum(axis=1).tolist()  # bad positions per batch row
        n_bad = int(bad.any(axis=0).sum())
        tag = "B=%d H=%d S=%d starts=%s%s" % (B, H, S, starts, "" if trigger else " [control]")

        if args.expect_fail:
            # Old library: trigger cases must be non-finite, controls must be clean.
            ok = (n_bad > 0) if trigger else (n_bad == 0 and C.rel(o, Or, nV)[0] < TOL_O)
            print("%s %s: fwd non-finite positions=%d per batch row=%s (expected %s)" % (
                "PASS" if ok else "FAIL", tag, n_bad, per_b, "non-finite" if trigger else "clean"))
            fails += not ok
            for x in (Q, K, V, dO, doc, O, L, M):
                x.free()
            continue

        eo = C.rel(o, Or, nV) if n_bad == 0 else (float("nan"), False)
        ok = n_bad == 0 and eo[0] < TOL_O
        res = ["%s: fwd non-finite positions=%d per batch row=%s relO=%s" % (tag, n_bad, per_b, C.fmt(eo))]
        if S % 64 != 0 and not args.bwd_odd_s:
            res.append("  backward skipped (S %% 64 != 0; use --bwd-odd-s)")
        else:
            Qh, Kh, Vh = (x.to_fp16(free_self=False) for x in (Q, K, V))
            for variant in ("fp32qkv", "fp16qkv"):
                if variant == "fp16qkv":
                    g = gpu.wmma_flash_attention_backward_fp16qkv(
                        Qh, Kh, Vh, O, dO, L, M, BH, S, dk, scale, doc_ids=doc, n_heads=H)
                else:
                    g = gpu.wmma_flash_attention_backward(
                        Q, K, V, O, dO, L, M, BH, S, dk, scale, doc_ids=doc, n_heads=H)
                gpu.sync()
                dq, dk_, dv = (x.to_numpy(np.float32) for x in g)
                for x in g:
                    x.free()
                fin = all(np.isfinite(x).all() for x in (dq, dk_, dv))
                if fin:
                    e = (C.rel(dq, dQr, ndO), C.rel(dk_, dKr, ndO), C.rel(dv, dVr, ndO))
                    ok &= e[0][0] < TOL_QK and e[1][0] < TOL_QK and e[2][0] < TOL_V
                    res.append("  %s: finite rel dQ/dK/dV=%s/%s/%s" % (variant, C.fmt(e[0]), C.fmt(e[1]), C.fmt(e[2])))
                else:
                    ok = False
                    res.append("  %s: NON-FINITE gradients" % variant)
            for x in (Qh, Kh, Vh):
                x.free()
        print(("PASS " if ok else "FAIL ") + "\n".join(res))
        fails += not ok
        for x in (Q, K, V, dO, doc, O, L, M):
            x.free()
    if args.expect_fail:
        print("EXPECT-FAIL %s" % ("CONFIRMED: the old library fails every trigger case" if fails == 0
                                  else "NOT CONFIRMED: %d case(s) did not behave as expected" % fails))
    else:
        print("ALL PASS" if fails == 0 else "%d FAILED" % fails)
    return fails == 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(ap)
    ap.add_argument("--bwd-odd-s", action="store_true",
                    help="also run the backward when S %% 64 != 0 (library must include the 2026-12-18 backward fix)")
    sys.exit(0 if run(ap.parse_args()) else 1)
