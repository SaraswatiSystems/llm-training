"""
Correctness test: C backend vs NumPy backend for all tensor_ops functions.
Verifies that the C implementations match NumPy within tolerance.
"""

import numpy as np
import sys
import os

# Force-load both backends for comparison
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# First, test with C backend
import tensor_ops as tops

if not tops._TENSOR_C_AVAILABLE:
    print("ERROR: C backend not available! Build tensor_ops_c.so first.")
    sys.exit(1)

# This suite verifies the C backend against a float64 NumPy reference at
# atol=1e-10. Several tensor_ops entry points (layer_norm_forward_c /
# layer_norm_backward_c) prefer the CUDA path when it is present, and that path
# computes in FLOAT32 -- so those checks were comparing a float32 GPU result
# against a float64 reference and reporting FAIL at ~1e-7 for correct output.
# Pin the dispatcher to the backend this file is named for.
tops._TENSOR_CUDA_AVAILABLE = False

print(f"C backend loaded: {tops._TENSOR_C_AVAILABLE}")
print()

np.random.seed(42)
ATOL = 1e-10
RTOL = 1e-8
all_passed = True


def check(name, c_result, np_result, atol=ATOL, rtol=RTOL):
    global all_passed
    c_arr = np.asarray(c_result, dtype=np.float64)
    np_arr = np.asarray(np_result, dtype=np.float64)
    if c_arr.shape != np_arr.shape:
        print(f"  FAIL {name}: shape mismatch C={c_arr.shape} vs NP={np_arr.shape}")
        all_passed = False
        return
    max_diff = np.max(np.abs(c_arr - np_arr))
    if np.allclose(c_arr, np_arr, atol=atol, rtol=rtol):
        print(f"  PASS {name}  (max_diff={max_diff:.2e})")
    else:
        print(f"  FAIL {name}  (max_diff={max_diff:.2e})")
        all_passed = False


# Helper: run function with C enabled, then with C disabled, compare
def run_both(func_name, *args, **kwargs):
    """Call tops.func with C on, then C off, return both results."""
    func = getattr(tops, func_name)

    # C backend
    tops._TENSOR_C_AVAILABLE = True
    c_result = func(*args, **kwargs)

    # NumPy backend
    tops._TENSOR_C_AVAILABLE = False
    np_result = func(*args, **kwargs)

    # Restore
    tops._TENSOR_C_AVAILABLE = True
    return c_result, np_result


# ============================================================
# Test 1: matmul_2d
# ============================================================
print("=== matmul_2d ===")
A = np.random.randn(64, 128).astype(np.float64)
B = np.random.randn(128, 96).astype(np.float64)
c_res, np_res = run_both('matmul', A, B)
check("matmul_2d (64x128 @ 128x96)", c_res, np_res, atol=1e-8)

# ============================================================
# Test 2: matmul_3d (batched)
# ============================================================
print("\n=== matmul_3d ===")
A3 = np.random.randn(8, 32, 64).astype(np.float64)
B3 = np.random.randn(8, 64, 48).astype(np.float64)
c_res, np_res = run_both('matmul', A3, B3)
check("matmul_3d (8x32x64 @ 8x64x48)", c_res, np_res, atol=1e-8)

# ============================================================
# Test 3: matmul_4d (multi-head attention shape)
# ============================================================
print("\n=== matmul_4d ===")
A4 = np.random.randn(2, 4, 16, 32).astype(np.float64)
B4 = np.random.randn(2, 4, 32, 16).astype(np.float64)
c_res, np_res = run_both('matmul', A4, B4)
check("matmul_4d (2x4x16x32 @ 2x4x32x16)", c_res, np_res, atol=1e-8)

# ============================================================
# Test 4: gelu
# ============================================================
print("\n=== gelu ===")
x = np.random.randn(32, 128).astype(np.float64)
c_res, np_res = run_both('gelu', x)
check("gelu (32x128)", c_res, np_res, atol=1e-10)

# ============================================================
# Test 5: gelu_backward
# ============================================================
print("\n=== gelu_backward ===")
grad_out = np.random.randn(32, 128).astype(np.float64)
c_res, np_res = run_both('gelu_backward', x, grad_out)
check("gelu_backward (32x128)", c_res, np_res, atol=1e-10)

# ============================================================
# Test 6: softmax
# ============================================================
print("\n=== softmax ===")
logits = np.random.randn(16, 64).astype(np.float64)
c_res, np_res = run_both('softmax', logits)
check("softmax (16x64)", c_res, np_res, atol=1e-12)

# Large values (numerical stability test)
logits_big = logits * 100.0
c_res, np_res = run_both('softmax', logits_big)
check("softmax large vals (16x64)", c_res, np_res, atol=1e-10)

# ============================================================
# Test 7: sigmoid
# ============================================================
print("\n=== sigmoid ===")
c_res, np_res = run_both('sigmoid', x)
check("sigmoid (32x128)", c_res, np_res, atol=1e-14)

# ============================================================
# Test 8: cross_entropy_loss
# ============================================================
print("\n=== cross_entropy_loss ===")
N, V = 32, 64
ce_logits = np.random.randn(N, V).astype(np.float64)
targets = np.random.randint(0, V, size=(N,)).astype(np.int64)
c_res, np_res = run_both('cross_entropy_loss', ce_logits, targets)
# cross_entropy_loss returns (loss, grad)
check("cross_entropy loss", c_res[0], np_res[0], atol=1e-10)
check("cross_entropy grad", c_res[1], np_res[1], atol=1e-10)

# ============================================================
# Test 9: sum_last_dim
# ============================================================
print("\n=== sum_last_dim ===")
x_sum = np.random.randn(16, 32).astype(np.float64)
c_res, np_res = run_both('sum_last_dim', x_sum)
check("sum_last_dim (16x32)", c_res, np_res, atol=1e-10)

# ============================================================
# Test 10: mean_last_dim
# ============================================================
print("\n=== mean_last_dim ===")
c_res, np_res = run_both('mean_last_dim', x_sum)
check("mean_last_dim (16x32)", c_res, np_res, atol=1e-12)

# ============================================================
# Test 11: layer_norm_forward (C helper)
# ============================================================
print("\n=== layer_norm_forward_c ===")
B, S, D = 4, 16, 64
x_ln = np.random.randn(B, S, D).astype(np.float64)
gamma = np.random.randn(D).astype(np.float64)
beta = np.random.randn(D).astype(np.float64)
eps = 1e-5

# C version
out_c, mean_c, rstd_c = tops.layer_norm_forward_c(x_ln, gamma, beta, eps)

# NumPy reference
x_flat = x_ln.reshape(B * S, D)
mean_np = x_flat.mean(axis=1)
var_np = x_flat.var(axis=1)
rstd_np = 1.0 / np.sqrt(var_np + eps)
x_hat = (x_flat - mean_np[:, None]) * rstd_np[:, None]
out_np = (x_hat * gamma + beta).reshape(B, S, D)

check("layer_norm_forward output", out_c, out_np, atol=1e-10)
check("layer_norm_forward mean", mean_c, mean_np, atol=1e-12)
check("layer_norm_forward rstd", rstd_c, rstd_np, atol=1e-12)

# ============================================================
# Test 12: layer_norm_backward (C helper)
# ============================================================
print("\n=== layer_norm_backward_c ===")
grad_out_ln = np.random.randn(B, S, D).astype(np.float64)
grad_x_c, grad_gamma_c, grad_beta_c = tops.layer_norm_backward_c(
    grad_out_ln, x_ln, gamma, mean_c, rstd_c
)

# NumPy reference for layer_norm backward
grad_out_flat = grad_out_ln.reshape(B * S, D)
x_hat_np = (x_flat - mean_np[:, None]) * rstd_np[:, None]
grad_beta_np = grad_out_flat.sum(axis=0)
grad_gamma_np = (grad_out_flat * x_hat_np).sum(axis=0)
dx_hat = grad_out_flat * gamma
dvar = (dx_hat * (x_flat - mean_np[:, None]) * (-0.5) * (var_np[:, None] + eps) ** (-1.5)).sum(axis=1, keepdims=True)
dmean = (dx_hat * (-rstd_np[:, None])).sum(axis=1, keepdims=True) + dvar * (-2.0 / D) * (x_flat - mean_np[:, None]).sum(axis=1, keepdims=True)
grad_x_np = (dx_hat * rstd_np[:, None] + dvar * 2.0 / D * (x_flat - mean_np[:, None]) + dmean / D).reshape(B, S, D)

check("layer_norm_backward grad_x", grad_x_c, grad_x_np, atol=1e-8)
check("layer_norm_backward grad_gamma", grad_gamma_c, grad_gamma_np, atol=1e-8)
check("layer_norm_backward grad_beta", grad_beta_c, grad_beta_np, atol=1e-10)

# ============================================================
# Summary
# ============================================================
print("\n" + "=" * 50)
if all_passed:
    print("ALL TESTS PASSED — C backend matches NumPy!")
else:
    print("SOME TESTS FAILED — check output above.")
    sys.exit(1)
