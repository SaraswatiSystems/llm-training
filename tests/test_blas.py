"""
Test BLAS acceleration: correctness and benchmarks.

Usage:
    python3 tests/test_blas.py
    pypy3 test_blas.py
"""

import os
import sys
import time
import random
import platform

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tensor_ops as T
from blas_ops import blas_matmul_2d, BLAS_AVAILABLE, BLAS_THRESHOLD


def pure_python_matmul_2d(A, B):
    """Reference pure-Python implementation."""
    M, K, N = len(A), len(A[0]), len(B[0])
    result = [[0.0] * N for _ in range(M)]
    for i in range(M):
        for j in range(N):
            s = 0.0
            for k in range(K):
                s += A[i][k] * B[k][j]
            result[i][j] = s
    return result


def rand_matrix(rows, cols):
    return [[random.gauss(0, 1) for _ in range(cols)] for _ in range(rows)]


def max_diff(A, B):
    md = 0.0
    for i in range(len(A)):
        for j in range(len(A[0])):
            d = abs(A[i][j] - B[i][j])
            if d > md:
                md = d
    return md


def test_correctness():
    # This suite's subject is the BLAS / pure-Python path, and its reference is
    # a float64 pure-Python matmul at 1e-9. tensor_ops now dispatches to the
    # CUDA backend when it is present, whose FP16 tensor-core matmul carries
    # ~1e-2 absolute error -- so every comparison below was silently measuring
    # the GPU against a float64 reference and reporting FAIL for correct
    # results. Pin the dispatcher to the path this test is named for.
    _cuda_was = T._TENSOR_CUDA_AVAILABLE
    T._TENSOR_CUDA_AVAILABLE = False
    try:
        return _test_correctness_body()
    finally:
        T._TENSOR_CUDA_AVAILABLE = _cuda_was


def _test_correctness_body():
    print("=" * 60)
    print("  Correctness Tests")
    print("=" * 60)
    print(f"  Runtime:        {platform.python_implementation()} {platform.python_version()}")
    print(f"  BLAS available: {BLAS_AVAILABLE}")
    print(f"  BLAS threshold: {BLAS_THRESHOLD}")
    print()

    sizes = [
        (1, 1, 1),
        (2, 3, 4),
        (4, 4, 4),
        (8, 16, 8),
        (16, 16, 16),
        (32, 64, 64),
        (32, 64, 256),
        (32, 256, 64),
        (64, 128, 64),
        (64, 128, 128),
    ]

    all_pass = True
    for M, K, N in sizes:
        A = rand_matrix(M, K)
        B = rand_matrix(K, N)

        expected = pure_python_matmul_2d(A, B)
        actual = T.matmul_2d(A, B)

        md = max_diff(expected, actual)
        elems = M * K + K * N
        uses_blas = BLAS_AVAILABLE and elems >= BLAS_THRESHOLD
        ok = md < 1e-9
        status = "PASS" if ok else "FAIL"
        if not ok:
            all_pass = False

        print(f"  {status}: ({M:3d},{K:3d})@({K:3d},{N:3d})  "
              f"elems={elems:6d}  blas={str(uses_blas):5s}  max_diff={md:.2e}")

    # Test 3D matmul (batch)
    print()
    B_size, M, K, N = 4, 32, 64, 64
    A3 = [rand_matrix(M, K) for _ in range(B_size)]
    B2 = rand_matrix(K, N)
    B3 = [rand_matrix(K, N) for _ in range(B_size)]

    r1 = T.matmul_3d(A3, B2)
    r1_ref = [pure_python_matmul_2d(A3[b], B2) for b in range(B_size)]
    md1 = max(max_diff(r1[b], r1_ref[b]) for b in range(B_size))
    ok1 = md1 < 1e-9
    print(f"  {'PASS' if ok1 else 'FAIL'}: matmul_3d broadcast  max_diff={md1:.2e}")
    if not ok1:
        all_pass = False

    r2 = T.matmul_3d(A3, B3)
    r2_ref = [pure_python_matmul_2d(A3[b], B3[b]) for b in range(B_size)]
    md2 = max(max_diff(r2[b], r2_ref[b]) for b in range(B_size))
    ok2 = md2 < 1e-9
    print(f"  {'PASS' if ok2 else 'FAIL'}: matmul_3d batched    max_diff={md2:.2e}")
    if not ok2:
        all_pass = False

    # Test 4D matmul (attention)
    B_size, H, S, D = 2, 4, 32, 16
    A4 = [[rand_matrix(S, D) for _ in range(H)] for _ in range(B_size)]
    B4 = [[rand_matrix(D, S) for _ in range(H)] for _ in range(B_size)]
    r4 = T.matmul(A4, B4)
    r4_ref = [[pure_python_matmul_2d(A4[b][h], B4[b][h])
                for h in range(H)] for b in range(B_size)]
    md4 = max(max_diff(r4[b][h], r4_ref[b][h])
              for b in range(B_size) for h in range(H))
    ok4 = md4 < 1e-9
    print(f"  {'PASS' if ok4 else 'FAIL'}: matmul 4D attention   max_diff={md4:.2e}")
    if not ok4:
        all_pass = False

    print()
    print(f"  {'ALL TESTS PASSED' if all_pass else 'SOME TESTS FAILED'}")
    return all_pass


def test_benchmark():
    print()
    print("=" * 60)
    print("  Benchmarks")
    print("=" * 60)

    sizes = [
        ("Small  (16,16)@(16,16)", 16, 16, 16, 100),
        ("Medium (32,64)@(64,64)", 32, 64, 64, 20),
        ("Large  (32,64)@(64,256)", 32, 64, 256, 10),
        ("XLarge (64,128)@(128,128)", 64, 128, 128, 5),
    ]

    for label, M, K, N, reps in sizes:
        A = rand_matrix(M, K)
        B = rand_matrix(K, N)

        # Pure Python
        t0 = time.time()
        for _ in range(reps):
            pure_python_matmul_2d(A, B)
        t_python = (time.time() - t0) / reps

        # BLAS (via T.matmul_2d)
        t0 = time.time()
        for _ in range(reps):
            T.matmul_2d(A, B)
        t_blas = (time.time() - t0) / reps

        speedup = t_python / t_blas if t_blas > 0 else float('inf')
        print(f"  {label}")
        print(f"    Pure Python: {t_python*1000:8.2f} ms")
        print(f"    BLAS:        {t_blas*1000:8.2f} ms")
        print(f"    Speedup:     {speedup:8.1f}x")
        print()


if __name__ == "__main__":
    ok = test_correctness()
    test_benchmark()
    sys.exit(0 if ok else 1)
