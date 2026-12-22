"""WMMA backward NaN when S is not a multiple of 64: WMMA flash-attention backward with a
partial last Q tile (S % 64 != 0).

Regression test for the fix landed on 2026-12-18. Default mode expects the FIXED library
(the repo's cuda/tensor_ops_cuda.so): ends with "ALL PASS", exit 0; any
failure exits 1. --expect-fail is the power check against an UNFIXED library
(--lib): it was run on the pre-fix library before landing ("EXPECT-FAIL
CONFIRMED") and must be re-run if this file changes.

Root cause: both backward kernels (wmma_flash_attention_bwd_kernel and
wmma_flash_attention_bwd_fp16qkv_kernel) skip rows >= q_len in Phase 2, so
those rows of the FP16 Ph_dSh shared buffer keep whatever the previous block
on that SM left there. Phase 3 (P^T @ dO) and Phase 7 (dS^T @ Q) multiply them
by the zero-padded dO_s / Q_s rows: finite garbage x 0 = 0, but Inf/NaN
garbage x 0 = NaN, so dK/dV go NaN. A full-tile backward block that ran on the
SM just before leaves finite values, which is why the bug is intermittent and
why a test without controlled poisoning can pass on the old library.

Design:
  * smem_poison.cu (beside this file; TEST-ONLY, built here with nvcc into a
    temp dir, never part of cuda/Makefile.cuda or tensor_ops_cuda.so) fills
    the full dynamic shared memory of the backward kernels (74496 B at dk=64;
    Ph_dSh = bytes [49152, 57344)) with FP16 NaN (0x7E00) on 8 x 82 blocks of
    512 threads, reads it back, and synchronises. It runs IMMEDIATELY before
    each backward launch: outputs are allocated and zeroed first, then
    sync -> poison -> backward C entry point called directly (the Python
    wrapper would put its memset launches between poison and kernel).
  * Trigger cases keep BH x q_tiles <= 82 (one 74.5 KB block per SM), so every
    block, including each partial-tile block, is in the first wave and starts
    on poisoned memory. S=1 and S=63 have a single, partial tile: no full-tile
    block exists at all. Also S=100/130/200 and an 80-block case.
  * Controls S=64/128 (no partial tile) must stay finite on BOTH libraries:
    the poison must not hurt full tiles.
  * S=1000 is an ACCURACY-ONLY case (BH x q_tiles = 128 > 82: placement of
    its partial tiles is not controlled); it is skipped under --expect-fail.
  * Each case is repeated N times per kernel variant; all repeats must be
    finite and within tolerance of an FP64 NumPy reference.

Assumptions the poison relies on (same per-SM shared-memory bytes for both
kernels, not cleared between launches, <= 82 blocks spread one per SM) are
undocumented hardware behaviour; --expect-fail is what tests them.

Run (GPU must be free; never while a training run is live):
  fixed library (default):  python3 tests/test_flash_attention_odd_seq.py
     must end with "ALL PASS".
  old library, power check: python3 tests/test_flash_attention_odd_seq.py --lib /path/to/old/tensor_ops_cuda.so --expect-fail
     must end with "EXPECT-FAIL CONFIRMED".
  Optional: --no-poison on the old library shows what the draft test saw.
"""
import argparse
import atexit
import ctypes
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wmma_test_common as C  # noqa: E402

TOL_O, TOL_QK, TOL_V = 1e-2, 2e-2, 1e-2
WMMA_BR = WMMA_BC = 64          # cuda/tensor_ops_cuda.cu
N_SM = 82                       # RTX 3090
PATTERNS = {"nan": 0x7E00, "inf": 0x7C00}

# (BH, S, kind). kind: 'trigger' = partial last Q tile, all blocks in the first
# wave; 'control' = no partial tile; 'accuracy' = accuracy only (see header).
CASES = [
    (8, 1, "trigger"),
    (82, 1, "trigger"),      # one partial-tile block on every SM
    (8, 63, "trigger"),
    (8, 65, "trigger"),
    (8, 100, "trigger"),
    (40, 100, "trigger"),    # 80 blocks
    (8, 130, "trigger"),
    (8, 200, "trigger"),
    (8, 64, "control"),
    (8, 128, "control"),
    (8, 1000, "accuracy"),
]


def bwd_smem_bytes(dk):
    """Mirror of smem_bytes in cuda_wmma_flash_attention_backward{,_fp16qkv}_dev."""
    return ((WMMA_BR * dk + WMMA_BC * dk + WMMA_BC * dk + WMMA_BR * dk) * 2
            + (WMMA_BR * WMMA_BC) * 4 + (WMMA_BR * WMMA_BC) * 2
            + (WMMA_BR * dk) * 4 + 3 * WMMA_BR * 4)


def build_poison(prebuilt=None):
    if prebuilt:
        so = os.path.abspath(prebuilt)
    else:
        tmp = tempfile.mkdtemp(prefix="smem_poison_")
        atexit.register(shutil.rmtree, tmp, ignore_errors=True)
        so = os.path.join(tmp, "smem_poison.so")
        cmd = [os.environ.get("NVCC", "nvcc"), "-shared", "-Xcompiler", "-fPIC", "-O3",
               "-arch=sm_86", "-o", so, os.path.join(HERE, "smem_poison.cu")]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so)
    lib.smem_poison_bwd_bytes.restype = ctypes.c_int
    lib.smem_poison_bwd_bytes.argtypes = [ctypes.c_int]
    lib.smem_poison_run.restype = ctypes.c_longlong
    lib.smem_poison_run.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_int]
    return lib


def run(args):
    ga, _ = C.load_gpu(args.lib, args.repo)
    GpuArray, gpu, lib = ga.GpuArray, ga.gpu, ga._lib
    dk = 64
    smem = bwd_smem_bytes(dk)
    assert smem == 74496, smem
    plib = None
    if not args.no_poison:
        plib = build_poison(args.poison_lib)
        assert plib.smem_poison_bwd_bytes(dk) == smem
    blocks = N_SM * args.poison_waves
    pattern = PATTERNS[args.pattern]
    N = args.repeats
    print("poison: %s; %d blocks x %d B, pattern 0x%04X; repeats %d; mode %s" % (
        "OFF" if plib is None else "on", blocks, smem, pattern, N,
        "EXPECT-FAIL (old library)" if args.expect_fail else "normal"))

    def poison():
        if plib is None:
            return
        got = plib.smem_poison_run(blocks, smem, pattern, args.poison_passes)
        if got != blocks * (smem // 2):
            raise SystemExit("smem poison failed: returned %d, expected %d" % (got, blocks * (smem // 2)))

    fails = 0
    for BH, S, kind in CASES:
        q_tiles = (S + WMMA_BR - 1) // WMMA_BR
        if kind == "trigger":
            assert S % WMMA_BR != 0 and BH * q_tiles <= N_SM, (BH, S)
        elif kind == "control":
            assert S % WMMA_BR == 0 and BH * q_tiles <= N_SM, (BH, S)
        label = "BH=%d S=%d blocks=%d [%s]" % (BH, S, BH * q_tiles, kind)
        if kind == "accuracy" and args.expect_fail:
            print("SKIP %s: accuracy-only case, not part of the power check" % label)
            continue
        scale = 1.0 / np.sqrt(dk)
        rng = np.random.RandomState(7919 * BH + S)
        Qn, Kn, Vn = (rng.randn(BH, S, dk).astype(np.float16).astype(np.float32) for _ in range(3))
        dOn = (rng.randn(BH, S, dk) * 1e-3).astype(np.float32)
        Or, dQr, dKr, dVr = C.reference(Qn, Kn, Vn, dOn, scale, C.mask(BH, 1, S, None))
        nV, ndO = np.linalg.norm(Vn), np.linalg.norm(dOn)
        Q, K, V, dO = (GpuArray.from_numpy(x) for x in (Qn, Kn, Vn, dOn))
        O, L, M = gpu.wmma_flash_attention_forward(Q, K, V, BH, S, dk, scale)
        gpu.sync()
        eo = C.rel(O.to_numpy(np.float32), Or, nV)
        if not eo[0] < TOL_O:
            print("FAIL %s: forward O mismatch vs reference: %s" % (label, C.fmt(eo)))
            fails += 1
        Qh, Kh, Vh = (x.to_fp16(free_self=False) for x in (Q, K, V))
        for variant in ("fp32qkv", "fp16qkv"):
            nonfinite, out_of_tol = 0, 0
            worst = [(0.0, False)] * 3
            for _ in range(N):
                g = [GpuArray.zeros((BH, S, dk)) for _ in range(3)]   # dQ, dK, dV
                gpu.sync()
                poison()     # nothing else is launched between this and the backward
                if variant == "fp16qkv":
                    lib.cuda_wmma_flash_attention_backward_fp16qkv_dev(
                        Qh.ptr, Kh.ptr, Vh.ptr, O.ptr, dO.ptr, L.ptr, M.ptr,
                        g[0].ptr, g[1].ptr, g[2].ptr, None, BH, S, dk, scale, 1)
                else:
                    lib.cuda_wmma_flash_attention_backward_dev(
                        Q.ptr, K.ptr, V.ptr, O.ptr, dO.ptr, L.ptr, M.ptr,
                        g[0].ptr, g[1].ptr, g[2].ptr, None, BH, S, dk, scale, 1)
                gpu.sync()
                got = [x.to_numpy(np.float32) for x in g]
                for x in g:
                    x.free()
                if not all(np.isfinite(x).all() for x in got):
                    nonfinite += 1
                    continue
                e = [C.rel(a, r, ndO) for a, r in zip(got, (dQr, dKr, dVr))]
                out_of_tol += not (e[0][0] < TOL_QK and e[1][0] < TOL_QK and e[2][0] < TOL_V)
                worst = [max(w, x) for w, x in zip(worst, e)]
            if args.expect_fail and kind == "trigger":
                ok = nonfinite == N
                want = "expected %d/%d on the old library" % (N, N)
            else:
                ok = nonfinite == 0 and out_of_tol == 0
                want = "expected 0"
            print("%s %s %s: non-finite repeats %d/%d (%s), out-of-tol %d, worst rel dQ/dK/dV=%s/%s/%s" % (
                "PASS" if ok else "FAIL", label, variant, nonfinite, N, want, out_of_tol,
                C.fmt(worst[0]), C.fmt(worst[1]), C.fmt(worst[2])))
            fails += not ok
        for x in (Q, K, V, dO, O, L, M, Qh, Kh, Vh):
            x.free()
    if args.expect_fail:
        if plib is None:
            print("EXPECT-FAIL run without poison proves nothing")
            return False
        print("EXPECT-FAIL CONFIRMED: old library is non-finite in N/N repeats of every trigger case"
              if fails == 0 else
              "EXPECT-FAIL NOT CONFIRMED (%d failed): the test cannot yet tell old from new" % fails)
    else:
        print("ALL PASS" if fails == 0 else "%d FAILED" % fails)
    return fails == 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(ap)
    ap.add_argument("--repeats", type=int, default=10, help="N repeats per case and variant")
    ap.add_argument("--pattern", choices=sorted(PATTERNS), default="nan", help="FP16 poison bit pattern")
    ap.add_argument("--poison-waves", type=int, default=8, help="poison blocks = 82 x this (>= 2)")
    ap.add_argument("--poison-passes", type=int, default=16, help="fill passes per poison block")
    ap.add_argument("--poison-lib", default=None, help="prebuilt smem_poison.so (default: build with nvcc)")
    ap.add_argument("--no-poison", action="store_true", help="diagnostic: skip the poison step")
    a = ap.parse_args()
    if a.poison_waves < 2:
        ap.error("--poison-waves must be >= 2")
    sys.exit(0 if run(a) else 1)
