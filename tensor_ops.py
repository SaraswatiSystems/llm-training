"""
Tensor Operations — NumPy backend with optional C+OpenMP or CUDA acceleration.

All tensors are NumPy ndarrays (float64). Acceleration priority:
  1. CUDA GPU (tensor_ops_cuda.so) — float32 on GPU, auto-converts float64<->float32
  2. C+OpenMP (tensor_ops_c.so) — float64 on CPU with OpenMP parallelism
  3. NumPy fallback — pure NumPy (BLAS-backed matmul)

Phase 3: NumPy backend
Phase 4: C+OpenMP acceleration
Phase 5: CUDA GPU acceleration
"""

import ctypes
import math
import os
import numpy as np


# ============================================================
# C backend loading (optional)
# ============================================================
_TENSOR_C_AVAILABLE = False
_tensor_lib = None
_c_double_p = ctypes.POINTER(ctypes.c_double)
_c_int64_p = ctypes.POINTER(ctypes.c_int64)


def _load_tensor_c():
    so_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cuda", "tensor_ops_c.so")
    if not os.path.exists(so_path):
        return None
    try:
        lib = ctypes.CDLL(so_path)

        # matmul
        lib.c_matmul_2d.restype = None
        lib.c_matmul_2d.argtypes = [_c_double_p, _c_double_p, _c_double_p,
                                     ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
        lib.c_matmul_3d.restype = None
        lib.c_matmul_3d.argtypes = [_c_double_p, _c_double_p, _c_double_p,
                                     ctypes.c_int64, ctypes.c_int64,
                                     ctypes.c_int64, ctypes.c_int64]

        # gelu
        lib.c_gelu.restype = None
        lib.c_gelu.argtypes = [_c_double_p, _c_double_p, ctypes.c_int64]
        lib.c_gelu_backward.restype = None
        lib.c_gelu_backward.argtypes = [_c_double_p, _c_double_p, _c_double_p,
                                         ctypes.c_int64]

        # softmax
        lib.c_softmax.restype = None
        lib.c_softmax.argtypes = [_c_double_p, _c_double_p,
                                   ctypes.c_int64, ctypes.c_int64]

        # sigmoid
        lib.c_sigmoid.restype = None
        lib.c_sigmoid.argtypes = [_c_double_p, _c_double_p, ctypes.c_int64]

        # layer norm
        lib.c_layer_norm_forward.restype = None
        lib.c_layer_norm_forward.argtypes = [
            _c_double_p, _c_double_p, _c_double_p, _c_double_p,
            _c_double_p, _c_double_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_double]
        lib.c_layer_norm_backward.restype = None
        lib.c_layer_norm_backward.argtypes = [
            _c_double_p, _c_double_p, _c_double_p, _c_double_p, _c_double_p,
            _c_double_p, _c_double_p, _c_double_p,
            ctypes.c_int64, ctypes.c_int64]

        # cross entropy
        lib.c_cross_entropy_forward.restype = ctypes.c_double
        lib.c_cross_entropy_forward.argtypes = [
            _c_double_p, _c_int64_p, _c_double_p,
            ctypes.c_int64, ctypes.c_int64]

        # reductions
        lib.c_sum_last_dim.restype = None
        lib.c_sum_last_dim.argtypes = [_c_double_p, _c_double_p,
                                        ctypes.c_int64, ctypes.c_int64]
        lib.c_mean_last_dim.restype = None
        lib.c_mean_last_dim.argtypes = [_c_double_p, _c_double_p,
                                         ctypes.c_int64, ctypes.c_int64]

        return lib
    except OSError:
        return None


_tensor_lib = _load_tensor_c()
if _tensor_lib is not None:
    _TENSOR_C_AVAILABLE = True


def _ptr(arr):
    """Get a double* pointer from a contiguous numpy array."""
    return arr.ctypes.data_as(_c_double_p)


def _ptr_int64(arr):
    """Get an int64* pointer from a contiguous numpy array."""
    return arr.ctypes.data_as(_c_int64_p)


# ============================================================
# CUDA backend loading (optional, takes priority over C)
# ============================================================
_TENSOR_CUDA_AVAILABLE = False
_cuda_lib = None
_c_float_p = ctypes.POINTER(ctypes.c_float)
_c_int_p = ctypes.POINTER(ctypes.c_int)


def _load_tensor_cuda():
    so_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cuda", "tensor_ops_cuda.so")
    if not os.path.exists(so_path):
        return None
    try:
        lib = ctypes.CDLL(so_path)

        # matmul (float32)
        lib.cuda_matmul_2d.restype = None
        lib.cuda_matmul_2d.argtypes = [_c_float_p, _c_float_p, _c_float_p,
                                        ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.cuda_matmul_batched.restype = None
        lib.cuda_matmul_batched.argtypes = [_c_float_p, _c_float_p, _c_float_p,
                                             ctypes.c_int, ctypes.c_int,
                                             ctypes.c_int, ctypes.c_int]

        # gelu
        lib.cuda_gelu.restype = None
        lib.cuda_gelu.argtypes = [_c_float_p, _c_float_p, ctypes.c_int]
        lib.cuda_gelu_backward.restype = None
        lib.cuda_gelu_backward.argtypes = [_c_float_p, _c_float_p, _c_float_p,
                                            ctypes.c_int]

        # softmax
        lib.cuda_softmax.restype = None
        lib.cuda_softmax.argtypes = [_c_float_p, _c_float_p,
                                      ctypes.c_int, ctypes.c_int]

        # sigmoid
        lib.cuda_sigmoid.restype = None
        lib.cuda_sigmoid.argtypes = [_c_float_p, _c_float_p, ctypes.c_int]

        # layer norm forward
        lib.cuda_layer_norm_forward.restype = None
        lib.cuda_layer_norm_forward.argtypes = [
            _c_float_p, _c_float_p, _c_float_p, _c_float_p,
            _c_float_p, _c_float_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_float]

        # layer norm backward
        lib.cuda_layer_norm_backward.restype = None
        lib.cuda_layer_norm_backward.argtypes = [
            _c_float_p, _c_float_p, _c_float_p, _c_float_p, _c_float_p,
            _c_float_p, _c_float_p, _c_float_p,
            ctypes.c_int, ctypes.c_int]

        # cross entropy (returns float)
        lib.cuda_cross_entropy_forward.restype = ctypes.c_float
        lib.cuda_cross_entropy_forward.argtypes = [
            _c_float_p, _c_int_p, _c_float_p,
            ctypes.c_int, ctypes.c_int]

        # reductions
        lib.cuda_sum_last_dim.restype = None
        lib.cuda_sum_last_dim.argtypes = [_c_float_p, _c_float_p,
                                           ctypes.c_int, ctypes.c_int]
        lib.cuda_mean_last_dim.restype = None
        lib.cuda_mean_last_dim.argtypes = [_c_float_p, _c_float_p,
                                            ctypes.c_int, ctypes.c_int]

        # GPU info
        lib.cuda_device_count.restype = ctypes.c_int
        lib.cuda_device_count.argtypes = []
        lib.cuda_mem_free.restype = ctypes.c_size_t
        lib.cuda_mem_free.argtypes = []
        lib.cuda_mem_total.restype = ctypes.c_size_t
        lib.cuda_mem_total.argtypes = []

        # Verify GPU is actually available
        if lib.cuda_device_count() <= 0:
            return None

        return lib
    except OSError:
        return None


_cuda_lib = _load_tensor_cuda()
if _cuda_lib is not None:
    _TENSOR_CUDA_AVAILABLE = True
    _gpu_mem = _cuda_lib.cuda_mem_total() / (1024**3)
    print(f"[tensor_ops] CUDA backend loaded — GPU memory: {_gpu_mem:.1f} GB")


def _f32(arr):
    """Convert to contiguous float32 array for CUDA."""
    return np.ascontiguousarray(arr, dtype=np.float32)


def _f32_ptr(arr):
    """Get float* pointer from a float32 numpy array."""
    return arr.ctypes.data_as(_c_float_p)


def _i32(arr):
    """Convert to contiguous int32 array for CUDA."""
    return np.ascontiguousarray(arr, dtype=np.int32)


def _i32_ptr(arr):
    """Get int* pointer from an int32 numpy array."""
    return arr.ctypes.data_as(_c_int_p)


# ============================================================
# Creation
# ============================================================

def zeros(shape):
    """Create a tensor filled with zeros."""
    return np.zeros(shape, dtype=np.float64)


def ones(shape):
    """Create a tensor filled with ones."""
    return np.ones(shape, dtype=np.float64)


def randn(shape, mean=0.0, std=1.0):
    """Create a tensor with random normal values."""
    return np.random.randn(*shape).astype(np.float64) * std + mean


def xavier_uniform(shape):
    """Xavier/Glorot uniform initialization."""
    fan_in = shape[0] if len(shape) >= 1 else 1
    fan_out = shape[1] if len(shape) >= 2 else 1
    limit = math.sqrt(6.0 / (fan_in + fan_out))
    return np.random.uniform(-limit, limit, size=shape).astype(np.float64)


# ============================================================
# Shape utilities
# ============================================================

def shape(t):
    """Get the shape of a tensor."""
    if isinstance(t, np.ndarray):
        return t.shape
    if not isinstance(t, (list, tuple)):
        return ()
    s = []
    current = t
    while isinstance(current, (list, tuple)):
        s.append(len(current))
        if len(current) == 0:
            break
        current = current[0]
    return tuple(s)


def reshape_2d(flat, rows, cols):
    """Reshape a 1D array into a 2D matrix."""
    return np.asarray(flat, dtype=np.float64).reshape(rows, cols)


def flatten_2d(mat):
    """Flatten a 2D matrix into a 1D array."""
    return np.asarray(mat, dtype=np.float64).ravel()


def flatten_3d(t):
    """Flatten a 3D tensor into a 1D array."""
    return np.asarray(t, dtype=np.float64).ravel()


def reshape_3d(flat, d0, d1, d2):
    """Reshape a 1D array into a 3D tensor."""
    return np.asarray(flat, dtype=np.float64).reshape(d0, d1, d2)


def transpose_2d(mat):
    """Transpose a 2D matrix: (R, C) -> (C, R)."""
    return np.asarray(mat, dtype=np.float64).T


def transpose_3d_12(t):
    """Transpose dims 1 and 2 of a 3D tensor: (B, S, D) -> (B, D, S)."""
    return np.swapaxes(np.asarray(t, dtype=np.float64), 1, 2)


# ============================================================
# Element-wise operations
# ============================================================

def add(a, b):
    """Element-wise addition with broadcasting."""
    return np.asarray(a, dtype=np.float64) + np.asarray(b, dtype=np.float64)


def sub(a, b):
    """Element-wise subtraction with broadcasting."""
    return np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)


def mul(a, b):
    """Element-wise multiplication. Supports scalar * tensor."""
    if isinstance(a, (int, float)):
        return np.asarray(b, dtype=np.float64) * a
    if isinstance(b, (int, float)):
        return np.asarray(a, dtype=np.float64) * b
    return np.asarray(a, dtype=np.float64) * np.asarray(b, dtype=np.float64)


def scale(t, s):
    """Multiply every element by scalar s."""
    return np.asarray(t, dtype=np.float64) * s


def neg(t):
    """Negate every element."""
    return -np.asarray(t, dtype=np.float64)


# ============================================================
# Matrix multiplication
# ============================================================

def matmul_2d(A, B):
    """Matrix multiply: (M, K) @ (K, N) -> (M, N)."""
    if _TENSOR_CUDA_AVAILABLE:
        A32 = _f32(A)
        B32 = _f32(B)
        M, K = A32.shape
        N = B32.shape[1]
        C32 = np.empty((M, N), dtype=np.float32)
        _cuda_lib.cuda_matmul_2d(_f32_ptr(A32), _f32_ptr(B32), _f32_ptr(C32), M, K, N)
        return C32.astype(np.float64)
    A = np.ascontiguousarray(A, dtype=np.float64)
    B = np.ascontiguousarray(B, dtype=np.float64)
    return np.matmul(A, B)


def matmul_3d(A, B):
    """Batched matrix multiply: (B, M, K) @ (K, N) or (B, M, K) @ (B, K, N)."""
    # Normalise first: the CUDA fast path below reads .ndim, which raised
    # AttributeError on the list-of-lists inputs this function's own broadcast
    # form is documented to accept (matmul_2d and matmul already convert first).
    # Only wrap non-arrays so ndarray callers keep their dtype and avoid a copy.
    if not isinstance(A, np.ndarray):
        A = np.asarray(A, dtype=np.float64)
    if not isinstance(B, np.ndarray):
        B = np.asarray(B, dtype=np.float64)
    if _TENSOR_CUDA_AVAILABLE and A.ndim == 3 and B.ndim == 3 and A.shape[0] == B.shape[0]:
        A32 = _f32(A)
        B32 = _f32(B)
        batch, M, K = A32.shape
        N = B32.shape[2]
        C32 = np.empty((batch, M, N), dtype=np.float32)
        _cuda_lib.cuda_matmul_batched(
            _f32_ptr(A32), _f32_ptr(B32), _f32_ptr(C32), batch, M, K, N)
        return C32.astype(np.float64)
    A = np.ascontiguousarray(A, dtype=np.float64)
    B = np.ascontiguousarray(B, dtype=np.float64)
    return np.matmul(A, B)


def matmul(A, B):
    """General matrix multiply dispatcher — works for 2D, 3D, 4D."""
    A = np.ascontiguousarray(A, dtype=np.float64)
    B = np.ascontiguousarray(B, dtype=np.float64)

    # NumPy's BLAS-backed matmul is faster than our tiled C for all shapes
    if True:
        if A.ndim == 2 and B.ndim == 2:
            return matmul_2d(A, B)
        if A.ndim == 3 and B.ndim == 3 and A.shape[0] == B.shape[0]:
            return matmul_3d(A, B)
        # 4D: reshape to 3D batch, compute, reshape back
        if A.ndim == 4 and B.ndim == 4 and A.shape[:2] == B.shape[:2]:
            s = A.shape
            A_3d = A.reshape(s[0] * s[1], s[2], s[3])
            B_3d = B.reshape(s[0] * s[1], B.shape[2], B.shape[3])
            C_3d = matmul_3d(A_3d, B_3d)
            return C_3d.reshape(s[0], s[1], s[2], B.shape[3])
        # 4D @ 4D with broadcasting (e.g. attention: (B,H,S,dk) @ (B,H,dk,S))
        if A.ndim == 4 and B.ndim == 4:
            s = A.shape
            A_3d = A.reshape(-1, s[-2], s[-1])
            B_3d = B.reshape(-1, B.shape[-2], B.shape[-1])
            if A_3d.shape[0] == B_3d.shape[0]:
                C_3d = matmul_3d(A_3d, B_3d)
                return C_3d.reshape(*s[:-1], B.shape[-1])

    return np.matmul(A, B)


# ============================================================
# Reduction operations
# ============================================================

def sum_all(t):
    """Sum all elements in a tensor."""
    return float(np.sum(np.asarray(t, dtype=np.float64)))


def sum_last_dim(t):
    """Sum along the last dimension."""
    t = np.ascontiguousarray(t, dtype=np.float64)
    if _TENSOR_CUDA_AVAILABLE and t.ndim >= 2:
        outer = int(np.prod(t.shape[:-1]))
        inner = t.shape[-1]
        t32 = _f32(t.reshape(outer, inner))
        out32 = np.empty(outer, dtype=np.float32)
        _cuda_lib.cuda_sum_last_dim(_f32_ptr(t32), _f32_ptr(out32), outer, inner)
        return out32.astype(np.float64).reshape(t.shape[:-1])
    if _TENSOR_C_AVAILABLE and t.ndim >= 2:
        outer = int(np.prod(t.shape[:-1]))
        inner = t.shape[-1]
        out = np.empty(t.shape[:-1], dtype=np.float64)
        _tensor_lib.c_sum_last_dim(_ptr(t.reshape(outer, inner)),
                                    _ptr(out.ravel()), outer, inner)
        return out
    return np.sum(t, axis=-1)


def sum_dim0(mat):
    """Sum along dim 0 of a 2D matrix: (R, C) -> (C,)."""
    return np.sum(np.asarray(mat, dtype=np.float64), axis=0)


def mean_last_dim(t):
    """Mean along the last dimension."""
    t = np.ascontiguousarray(t, dtype=np.float64)
    if _TENSOR_CUDA_AVAILABLE and t.ndim >= 2:
        outer = int(np.prod(t.shape[:-1]))
        inner = t.shape[-1]
        t32 = _f32(t.reshape(outer, inner))
        out32 = np.empty(outer, dtype=np.float32)
        _cuda_lib.cuda_mean_last_dim(_f32_ptr(t32), _f32_ptr(out32), outer, inner)
        return out32.astype(np.float64).reshape(t.shape[:-1])
    if _TENSOR_C_AVAILABLE and t.ndim >= 2:
        outer = int(np.prod(t.shape[:-1]))
        inner = t.shape[-1]
        out = np.empty(t.shape[:-1], dtype=np.float64)
        _tensor_lib.c_mean_last_dim(_ptr(t.reshape(outer, inner)),
                                     _ptr(out.ravel()), outer, inner)
        return out
    return np.mean(t, axis=-1)


def mean_dim1(t):
    """Mean along dim 1 of a 3D tensor: (B, S, D) -> (B, D)."""
    return np.mean(np.asarray(t, dtype=np.float64), axis=1)


# ============================================================
# Activation functions
# ============================================================

_GELU_CONST = math.sqrt(2.0 / math.pi)

def gelu(x):
    """GELU activation (tanh approximation)."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    if _TENSOR_CUDA_AVAILABLE:
        x32 = _f32(x)
        out32 = np.empty_like(x32)
        _cuda_lib.cuda_gelu(_f32_ptr(x32), _f32_ptr(out32), x32.size)
        return out32.astype(np.float64)
    if _TENSOR_C_AVAILABLE:
        out = np.empty_like(x)
        _tensor_lib.c_gelu(_ptr(x), _ptr(out), x.size)
        return out
    return 0.5 * x * (1.0 + np.tanh(_GELU_CONST * (x + 0.044715 * x ** 3)))


def gelu_backward(x, grad_out):
    """Derivative of GELU."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    grad_out = np.ascontiguousarray(grad_out, dtype=np.float64)
    if _TENSOR_CUDA_AVAILABLE:
        x32 = _f32(x)
        g32 = _f32(grad_out)
        out32 = np.empty_like(x32)
        _cuda_lib.cuda_gelu_backward(_f32_ptr(x32), _f32_ptr(g32), _f32_ptr(out32), x32.size)
        return out32.astype(np.float64)
    if _TENSOR_C_AVAILABLE:
        out = np.empty_like(x)
        _tensor_lib.c_gelu_backward(_ptr(x), _ptr(grad_out), _ptr(out), x.size)
        return out
    z = _GELU_CONST * (x + 0.044715 * x ** 3)
    tanh_z = np.tanh(z)
    sech2_z = 1.0 - tanh_z ** 2
    dz_dx = _GELU_CONST * (1.0 + 3.0 * 0.044715 * x ** 2)
    dgelu = 0.5 * (1.0 + tanh_z) + 0.5 * x * sech2_z * dz_dx
    return grad_out * dgelu


def softmax(logits):
    """Softmax along the last dimension. Numerically stable."""
    x = np.ascontiguousarray(logits, dtype=np.float64)
    if _TENSOR_CUDA_AVAILABLE and x.ndim >= 1:
        orig_shape = x.shape
        cols = x.shape[-1]
        rows = x.size // cols
        x32 = _f32(x.reshape(rows, cols))
        out32 = np.empty_like(x32)
        _cuda_lib.cuda_softmax(_f32_ptr(x32), _f32_ptr(out32), rows, cols)
        return out32.astype(np.float64).reshape(orig_shape)
    if _TENSOR_C_AVAILABLE and x.ndim >= 1:
        orig_shape = x.shape
        cols = x.shape[-1]
        rows = x.size // cols
        flat = x.reshape(rows, cols)
        out = np.empty_like(flat)
        _tensor_lib.c_softmax(_ptr(flat), _ptr(out), rows, cols)
        return out.reshape(orig_shape)
    x_max = np.max(x, axis=-1, keepdims=True)
    exps = np.exp(x - x_max)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def _softmax_1d(x):
    """Softmax of a 1D array. Returns ndarray."""
    x = np.asarray(x, dtype=np.float64)
    x_max = np.max(x)
    exps = np.exp(x - x_max)
    return exps / np.sum(exps)


def sigmoid(x):
    """Element-wise sigmoid. Numerically stable."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    if _TENSOR_CUDA_AVAILABLE:
        x32 = _f32(x)
        out32 = np.empty_like(x32)
        _cuda_lib.cuda_sigmoid(_f32_ptr(x32), _f32_ptr(out32), x32.size)
        return out32.astype(np.float64)
    if _TENSOR_C_AVAILABLE:
        out = np.empty_like(x)
        _tensor_lib.c_sigmoid(_ptr(x), _ptr(out), x.size)
        return out
    pos = 1.0 / (1.0 + np.exp(-np.clip(x, 0, None)))
    neg_exp = np.exp(np.clip(x, None, 0))
    neg_val = neg_exp / (1.0 + neg_exp)
    return np.where(x >= 0, pos, neg_val)


# ============================================================
# Loss functions
# ============================================================

def cross_entropy_loss(logits_2d, targets_1d):
    """
    Cross-entropy loss.

    Args:
        logits_2d: (N, V) ndarray — raw logits
        targets_1d: (N,) — integer class indices (list or ndarray)

    Returns:
        (loss_scalar, grad_logits_2d)
    """
    logits = np.ascontiguousarray(logits_2d, dtype=np.float64)
    targets = np.ascontiguousarray(targets_1d, dtype=np.int64)
    N, V = logits.shape

    if _TENSOR_CUDA_AVAILABLE:
        logits32 = _f32(logits)
        targets32 = _i32(targets)
        grad32 = np.empty_like(logits32)
        loss = _cuda_lib.cuda_cross_entropy_forward(
            _f32_ptr(logits32), _i32_ptr(targets32), _f32_ptr(grad32), N, V)
        return float(loss), grad32.astype(np.float64)

    if _TENSOR_C_AVAILABLE:
        grad = np.empty_like(logits)
        loss = _tensor_lib.c_cross_entropy_forward(
            _ptr(logits), _ptr_int64(targets), _ptr(grad), N, V)
        return float(loss), grad

    # NumPy fallback
    x_max = np.max(logits, axis=-1, keepdims=True)
    shifted = logits - x_max
    exps = np.exp(shifted)
    sum_exp = np.sum(exps, axis=-1, keepdims=True)
    log_sum_exp = np.log(sum_exp)

    log_probs = shifted - log_sum_exp
    target_log_probs = log_probs[np.arange(N), targets]
    loss = float(-np.sum(target_log_probs) / N)

    probs = exps / sum_exp
    grad = probs / N
    grad[np.arange(N), targets] -= 1.0 / N

    return loss, grad


# ============================================================
# Layer normalization (C-accelerated helpers)
# ============================================================

def layer_norm_forward_c(x, gamma, beta, eps=1e-5):
    """C or CUDA-accelerated layer norm forward. Returns (out, mean, rstd)."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    orig_shape = x.shape
    D = x.shape[-1]
    outer = x.size // D

    if _TENSOR_CUDA_AVAILABLE:
        x32 = _f32(x.reshape(outer, D))
        g32 = _f32(gamma)
        b32 = _f32(beta)
        out32 = np.empty_like(x32)
        mean32 = np.empty(outer, dtype=np.float32)
        rstd32 = np.empty(outer, dtype=np.float32)
        _cuda_lib.cuda_layer_norm_forward(
            _f32_ptr(x32), _f32_ptr(g32), _f32_ptr(b32), _f32_ptr(out32),
            _f32_ptr(mean32), _f32_ptr(rstd32), outer, D, ctypes.c_float(eps))
        return (out32.astype(np.float64).reshape(orig_shape),
                mean32.astype(np.float64), rstd32.astype(np.float64))

    gamma = np.ascontiguousarray(gamma, dtype=np.float64)
    beta = np.ascontiguousarray(beta, dtype=np.float64)
    flat = x.reshape(outer, D)
    out = np.empty_like(flat)
    mean_out = np.empty(outer, dtype=np.float64)
    rstd_out = np.empty(outer, dtype=np.float64)
    _tensor_lib.c_layer_norm_forward(
        _ptr(flat), _ptr(gamma), _ptr(beta), _ptr(out),
        _ptr(mean_out), _ptr(rstd_out), outer, D, eps)
    return out.reshape(orig_shape), mean_out, rstd_out


def layer_norm_backward_c(grad_out, x, gamma, mean, rstd):
    """C or CUDA-accelerated layer norm backward. Returns (grad_x, grad_gamma, grad_beta)."""
    grad_out = np.ascontiguousarray(grad_out, dtype=np.float64)
    x = np.ascontiguousarray(x, dtype=np.float64)
    orig_shape = grad_out.shape
    D = grad_out.shape[-1]
    outer = grad_out.size // D

    if _TENSOR_CUDA_AVAILABLE:
        go32 = _f32(grad_out.reshape(outer, D))
        x32 = _f32(x.reshape(outer, D))
        g32 = _f32(gamma)
        m32 = _f32(mean)
        r32 = _f32(rstd)
        gx32 = np.empty_like(go32)
        gg32 = np.empty(D, dtype=np.float32)
        gb32 = np.empty(D, dtype=np.float32)
        _cuda_lib.cuda_layer_norm_backward(
            _f32_ptr(go32), _f32_ptr(x32), _f32_ptr(g32),
            _f32_ptr(m32), _f32_ptr(r32),
            _f32_ptr(gx32), _f32_ptr(gg32), _f32_ptr(gb32), outer, D)
        return (gx32.astype(np.float64).reshape(orig_shape),
                gg32.astype(np.float64), gb32.astype(np.float64))

    gamma = np.ascontiguousarray(gamma, dtype=np.float64)
    mean = np.ascontiguousarray(mean, dtype=np.float64)
    rstd = np.ascontiguousarray(rstd, dtype=np.float64)
    grad_x = np.empty_like(grad_out.reshape(outer, D))
    grad_gamma = np.empty(D, dtype=np.float64)
    grad_beta = np.empty(D, dtype=np.float64)
    _tensor_lib.c_layer_norm_backward(
        _ptr(grad_out.reshape(outer, D)), _ptr(x.reshape(outer, D)),
        _ptr(gamma), _ptr(mean), _ptr(rstd),
        _ptr(grad_x), _ptr(grad_gamma), _ptr(grad_beta),
        outer, D)
    return grad_x.reshape(orig_shape), grad_gamma, grad_beta


# ============================================================
# Utility: apply function element-wise
# ============================================================

def _apply_elementwise(t, fn):
    """Apply a scalar function to every element."""
    x = np.asarray(t, dtype=np.float64)
    return np.vectorize(fn)(x)


def _apply_elementwise_2(a, b, fn):
    """Apply a binary function element-wise to two same-shape tensors."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return np.vectorize(fn)(a, b)


def clip(t, min_val, max_val):
    """Clip all values to [min_val, max_val]."""
    return np.clip(np.asarray(t, dtype=np.float64), min_val, max_val)


def sqrt_elem(t):
    """Element-wise square root."""
    return np.sqrt(np.asarray(t, dtype=np.float64))


def pow_elem(t, p):
    """Element-wise power."""
    return np.power(np.asarray(t, dtype=np.float64), p)


def exp_elem(t):
    """Element-wise exponential."""
    return np.exp(np.asarray(t, dtype=np.float64))


def log_elem(t):
    """Element-wise natural logarithm."""
    return np.log(np.asarray(t, dtype=np.float64))


def abs_elem(t):
    """Element-wise absolute value."""
    return np.abs(np.asarray(t, dtype=np.float64))


def div(a, b):
    """Element-wise division a / b. b can be scalar or same-shape tensor."""
    if isinstance(b, (int, float)):
        return np.asarray(a, dtype=np.float64) / b
    return np.asarray(a, dtype=np.float64) / np.asarray(b, dtype=np.float64)


# ============================================================
# Argmax / Top-k / Sampling utilities
# ============================================================

def argmax_1d(x):
    """Return index of maximum value in a 1D array."""
    return int(np.argmax(np.asarray(x)))


def top_k_indices(x, k):
    """Return indices of top-k values in a 1D array (descending order)."""
    x = np.asarray(x)
    return list(np.argsort(x)[::-1][:k])


def top_p_mask(probs, p):
    """Return a boolean mask for nucleus (top-p) sampling."""
    probs = np.asarray(probs, dtype=np.float64)
    sorted_idx = np.argsort(probs)[::-1]
    cumsum = np.cumsum(probs[sorted_idx])
    cutoff = np.searchsorted(cumsum, p) + 1
    mask = np.zeros(len(probs), dtype=bool)
    mask[sorted_idx[:cutoff]] = True
    return mask


def concat_1d(a, b):
    """Concatenate two 1D arrays."""
    return np.concatenate([np.asarray(a, dtype=np.float64),
                           np.asarray(b, dtype=np.float64)])


def concat_2d_dim0(a, b):
    """Concatenate two 2D matrices along dim 0 (row-wise)."""
    return np.concatenate([np.asarray(a, dtype=np.float64),
                           np.asarray(b, dtype=np.float64)], axis=0)


def stack_1d(vectors):
    """Stack a list of 1D vectors into a 2D matrix."""
    return np.stack([np.asarray(v, dtype=np.float64) for v in vectors])


# ============================================================
# Deep copy
# ============================================================

def copy(t):
    """Deep copy a tensor."""
    return np.array(t, dtype=np.float64, copy=True)
