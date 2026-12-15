"""
BLAS-accelerated matrix operations via ctypes.

Provides a drop-in replacement for matmul_2d using system BLAS (cblas_dgemm).
Falls back gracefully if BLAS is unavailable.

No pip installs needed — uses system libblas.so via ctypes.

Usage:
    from blas_ops import blas_matmul_2d, BLAS_AVAILABLE
"""

import ctypes
import ctypes.util
import os
import platform

# ---- Configuration ----
_is_pypy = platform.python_implementation() == "PyPy"

# Matrices smaller than this total input element count use pure Python.
# PyPy's JIT makes the pure-Python loops faster, so raise the threshold.
BLAS_THRESHOLD = int(os.environ.get(
    "BLAS_THRESHOLD",
    "100000" if _is_pypy else "1024"
))

# CBLAS constants
_CblasRowMajor = 101
_CblasNoTrans = 111

# ---- BLAS Loading ----

BLAS_AVAILABLE = False
_blas_func = None
_is_cblas = False


def _load_blas():
    """Attempt to load BLAS and bind cblas_dgemm. Returns (func, is_cblas) or (None, False)."""

    # Candidate library paths, ordered by preference
    candidates = [
        "/usr/lib/x86_64-linux-gnu/libopenblas.so.0",   # OpenBLAS (fastest)
        "/usr/lib/x86_64-linux-gnu/libblas.so.3",       # Reference BLAS
    ]

    # Also try ctypes.util.find_library for portability
    for name in ("openblas", "cblas", "blas"):
        found = ctypes.util.find_library(name)
        if found:
            candidates.append(found)

    for path in candidates:
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue

        # Try CBLAS C interface first (row-major support)
        try:
            func = lib.cblas_dgemm
            func.restype = None
            func.argtypes = [
                ctypes.c_int,                        # Order
                ctypes.c_int,                        # TransA
                ctypes.c_int,                        # TransB
                ctypes.c_int,                        # M
                ctypes.c_int,                        # N
                ctypes.c_int,                        # K
                ctypes.c_double,                     # alpha
                ctypes.POINTER(ctypes.c_double),     # A
                ctypes.c_int,                        # lda
                ctypes.POINTER(ctypes.c_double),     # B
                ctypes.c_int,                        # ldb
                ctypes.c_double,                     # beta
                ctypes.POINTER(ctypes.c_double),     # C
                ctypes.c_int,                        # ldc
            ]
            return func, True
        except AttributeError:
            pass

        # Fallback: Fortran dgemm_ (column-major, pass-by-pointer)
        try:
            func = lib.dgemm_
            func.restype = None
            return func, False
        except AttributeError:
            pass

    return None, False


_blas_func, _is_cblas = _load_blas()
if _blas_func is not None:
    BLAS_AVAILABLE = True


# ---- Conversion: nested Python lists <-> flat ctypes arrays ----

def _flatten_to_ctypes_double(matrix, rows, cols):
    """Convert 2D nested Python list to flat row-major ctypes c_double array."""
    arr = (ctypes.c_double * (rows * cols))()
    idx = 0
    for i in range(rows):
        row = matrix[i]
        for j in range(cols):
            arr[idx] = row[j]
            idx += 1
    return arr


def _ctypes_double_to_nested(arr, rows, cols):
    """Convert flat ctypes c_double array back to 2D nested Python list."""
    result = []
    idx = 0
    for i in range(rows):
        row = [0.0] * cols
        for j in range(cols):
            row[j] = arr[idx]
            idx += 1
        result.append(row)
    return result


# ---- Accelerated matmul ----

def blas_matmul_2d(A, B):
    """
    BLAS-accelerated 2D matrix multiply: (M,K) @ (K,N) -> (M,N).

    Returns the result matrix, or None if below size threshold
    (signaling the caller to use pure Python instead).
    """
    M = len(A)
    K = len(A[0])
    N = len(B[0])

    # Below threshold: let caller use pure Python
    if M * K + K * N < BLAS_THRESHOLD:
        return None

    # Flatten inputs to row-major ctypes arrays
    a_arr = _flatten_to_ctypes_double(A, M, K)
    b_arr = _flatten_to_ctypes_double(B, K, N)
    c_arr = (ctypes.c_double * (M * N))()

    if _is_cblas:
        # CBLAS interface: row-major, no transpose
        # C = alpha * A @ B + beta * C
        _blas_func(
            _CblasRowMajor, _CblasNoTrans, _CblasNoTrans,
            M, N, K,
            1.0,
            a_arr, K,
            b_arr, N,
            0.0,
            c_arr, N,
        )
    else:
        # Fortran dgemm_ fallback (column-major, pass-by-reference)
        # Row-major A@B = column-major B^T @ A^T
        # Since flat row-major of X == flat column-major of X^T:
        #   dgemm_('N','N', N, M, K, 1.0, B, N, A, K, 0.0, C, N)
        _n = ctypes.c_int(N)
        _m = ctypes.c_int(M)
        _k = ctypes.c_int(K)
        _alpha = ctypes.c_double(1.0)
        _beta = ctypes.c_double(0.0)
        _ldb = ctypes.c_int(N)
        _lda = ctypes.c_int(K)
        _ldc = ctypes.c_int(N)
        _trans = ctypes.c_char(b'N')

        _blas_func(
            ctypes.byref(_trans), ctypes.byref(_trans),
            ctypes.byref(_n), ctypes.byref(_m), ctypes.byref(_k),
            ctypes.byref(_alpha),
            b_arr, ctypes.byref(_ldb),
            a_arr, ctypes.byref(_lda),
            ctypes.byref(_beta),
            c_arr, ctypes.byref(_ldc),
        )

    return _ctypes_double_to_nested(c_arr, M, N)
