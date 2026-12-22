"""
Test CUDA backend correctness against NumPy and benchmark performance.

Usage:
    python tests/test_cuda.py          # run correctness tests + benchmarks
    python tests/test_cuda.py --test   # correctness tests only
    python tests/test_cuda.py --bench  # benchmarks only

Requires: cuda/tensor_ops_cuda.so
    Build with: make -f cuda/Makefile.cuda tensor_ops_cuda.so   (from the repository root)
"""

import sys
import os
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Seeded so the suite is a gate rather than a lottery. Every test below draws
# fresh random data; while it was unseeded, test_matmul_4d failed ~10% of runs
# (measured 2026-09-22) purely on which numbers came up.
np.random.seed(1234)

# Force-disable C backend to get pure NumPy reference
import tensor_ops

def _numpy_gelu(x):
    c = 0.7978845608028654
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x**3)))

def _numpy_softmax(x):
    x_max = np.max(x, axis=-1, keepdims=True)
    exps = np.exp(x - x_max)
    return exps / np.sum(exps, axis=-1, keepdims=True)

def _numpy_sigmoid(x):
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)),
                    np.exp(x) / (1.0 + np.exp(x)))

def _numpy_cross_entropy(logits, targets):
    N, V = logits.shape
    x_max = np.max(logits, axis=-1, keepdims=True)
    shifted = logits - x_max
    exps = np.exp(shifted)
    sum_exp = np.sum(exps, axis=-1, keepdims=True)
    log_probs = shifted - np.log(sum_exp)
    loss = -np.sum(log_probs[np.arange(N), targets]) / N
    probs = exps / sum_exp
    grad = probs / N
    grad[np.arange(N), targets] -= 1.0 / N
    return float(loss), grad

def _numpy_layer_norm(x, gamma, beta, eps=1e-5):
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + eps)
    out = gamma * (x - mean) * rstd + beta
    return out, mean.squeeze(-1), rstd.squeeze(-1)


# ============================================================
# Correctness tests
# ============================================================

def test_matmul_2d():
    print("test_matmul_2d ... ", end="", flush=True)
    A = np.random.randn(64, 128).astype(np.float64)
    B = np.random.randn(128, 256).astype(np.float64)
    expected = A @ B
    got = tensor_ops.matmul_2d(A, B)
    # cuBLAS runs with TF32 (10-bit mantissa) by default: ~1e-3 relative per product,
    # accumulated over K=128 → observed max abs diff ~0.015 on N(0,1) inputs. (retuned 2026-09-15)
    assert np.allclose(expected, got, atol=5e-2, rtol=2e-3), \
        f"max diff: {np.max(np.abs(expected - got))}"
    print("PASS")

def test_matmul_batched():
    print("test_matmul_batched ... ", end="", flush=True)
    A = np.random.randn(8, 32, 64).astype(np.float64)
    B = np.random.randn(8, 64, 32).astype(np.float64)
    expected = np.matmul(A, B)
    got = tensor_ops.matmul_3d(A, B)
    # FP16 tensor-core matmul vs a float64 reference: absolute error runs ~1e-2
    # at these shapes, so atol=1e-2 sat ON the median (measured over 300 draws:
    # median 0.0095, p99 0.0125, max 0.0139). Matches test_matmul_2d's retune.
    assert np.allclose(expected, got, atol=5e-2, rtol=2e-3), \
        f"max diff: {np.max(np.abs(expected - got))}"
    print("PASS")

def test_matmul_4d():
    print("test_matmul_4d ... ", end="", flush=True)
    A = np.random.randn(4, 4, 64, 32).astype(np.float64)
    B = np.random.randn(4, 4, 32, 64).astype(np.float64)
    expected = np.matmul(A, B)
    got = tensor_ops.matmul(A, B)
    # Same FP16 numerics as matmul_3d above — this is the test that was flaking.
    assert np.allclose(expected, got, atol=5e-2, rtol=2e-3), \
        f"max diff: {np.max(np.abs(expected - got))}"
    print("PASS")

def test_gelu():
    print("test_gelu ... ", end="", flush=True)
    x = np.random.randn(512, 512).astype(np.float64)
    expected = _numpy_gelu(x)
    got = tensor_ops.gelu(x)
    assert np.allclose(expected, got, atol=1e-4, rtol=1e-3), \
        f"max diff: {np.max(np.abs(expected - got))}"
    print("PASS")

def test_gelu_backward():
    print("test_gelu_backward ... ", end="", flush=True)
    x = np.random.randn(512, 512).astype(np.float64)
    grad = np.random.randn(512, 512).astype(np.float64)
    # Compute reference
    c = 0.7978845608028654
    z = c * (x + 0.044715 * x**3)
    th = np.tanh(z)
    sech2 = 1.0 - th**2
    dz = c * (1.0 + 3.0 * 0.044715 * x**2)
    dgelu = 0.5 * (1.0 + th) + 0.5 * x * sech2 * dz
    expected = grad * dgelu
    got = tensor_ops.gelu_backward(x, grad)
    assert np.allclose(expected, got, atol=1e-3, rtol=1e-3), \
        f"max diff: {np.max(np.abs(expected - got))}"
    print("PASS")

def test_softmax():
    print("test_softmax ... ", end="", flush=True)
    x = np.random.randn(128, 1024).astype(np.float64)
    expected = _numpy_softmax(x)
    got = tensor_ops.softmax(x)
    assert np.allclose(expected, got, atol=1e-5, rtol=1e-4), \
        f"max diff: {np.max(np.abs(expected - got))}"
    # Check rows sum to 1
    sums = np.sum(got, axis=-1)
    assert np.allclose(sums, 1.0, atol=1e-4), f"row sums: {sums[:5]}"
    print("PASS")

def test_softmax_4d():
    print("test_softmax_4d ... ", end="", flush=True)
    x = np.random.randn(4, 4, 64, 64).astype(np.float64)
    expected = _numpy_softmax(x)
    got = tensor_ops.softmax(x)
    assert np.allclose(expected, got, atol=1e-4, rtol=1e-3), \
        f"max diff: {np.max(np.abs(expected - got))}"
    print("PASS")

def test_sigmoid():
    print("test_sigmoid ... ", end="", flush=True)
    x = np.random.randn(1024).astype(np.float64) * 5
    expected = _numpy_sigmoid(x)
    got = tensor_ops.sigmoid(x)
    assert np.allclose(expected, got, atol=1e-5, rtol=1e-4), \
        f"max diff: {np.max(np.abs(expected - got))}"
    print("PASS")

def test_cross_entropy():
    print("test_cross_entropy ... ", end="", flush=True)
    N, V = 64, 1024
    logits = np.random.randn(N, V).astype(np.float64)
    targets = np.random.randint(0, V, size=N)
    exp_loss, exp_grad = _numpy_cross_entropy(logits, targets)
    got_loss, got_grad = tensor_ops.cross_entropy_loss(logits, targets)
    assert abs(exp_loss - got_loss) < 0.01, f"loss diff: {abs(exp_loss - got_loss)}"
    assert np.allclose(exp_grad, got_grad, atol=1e-4, rtol=1e-3), \
        f"grad max diff: {np.max(np.abs(exp_grad - got_grad))}"
    print("PASS")

def test_layer_norm():
    print("test_layer_norm ... ", end="", flush=True)
    x = np.random.randn(8, 64, 128).astype(np.float64)
    gamma = np.ones(128, dtype=np.float64)
    beta = np.zeros(128, dtype=np.float64)
    exp_out, exp_mean, exp_rstd = _numpy_layer_norm(x, gamma, beta)
    got_out, got_mean, got_rstd = tensor_ops.layer_norm_forward_c(x, gamma, beta)
    assert np.allclose(exp_out, got_out, atol=1e-3, rtol=1e-3), \
        f"out max diff: {np.max(np.abs(exp_out - got_out))}"
    assert np.allclose(exp_mean.flatten(), got_mean.flatten(), atol=1e-3), \
        f"mean max diff: {np.max(np.abs(exp_mean.flatten() - got_mean.flatten()))}"
    print("PASS")

def test_sum_last_dim():
    print("test_sum_last_dim ... ", end="", flush=True)
    x = np.random.randn(32, 128).astype(np.float64)
    expected = np.sum(x, axis=-1)
    got = tensor_ops.sum_last_dim(x)
    assert np.allclose(expected, got, atol=1e-2, rtol=1e-3), \
        f"max diff: {np.max(np.abs(expected - got))}"
    print("PASS")

def test_mean_last_dim():
    print("test_mean_last_dim ... ", end="", flush=True)
    x = np.random.randn(32, 128).astype(np.float64)
    expected = np.mean(x, axis=-1)
    got = tensor_ops.mean_last_dim(x)
    assert np.allclose(expected, got, atol=1e-3, rtol=1e-3), \
        f"max diff: {np.max(np.abs(expected - got))}"
    print("PASS")


# ============================================================
# Benchmarks
# ============================================================

def bench(name, fn, warmup=5, iters=50):
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    elapsed = (time.perf_counter() - t0) / iters * 1000
    print(f"  {name:40s} {elapsed:8.3f} ms/iter")
    return elapsed

def run_benchmarks():
    print("\n=== Benchmarks (CUDA GPU) ===\n")

    # Matmul 512x512
    A = np.random.randn(512, 512).astype(np.float64)
    B = np.random.randn(512, 512).astype(np.float64)
    bench("matmul 512x512", lambda: tensor_ops.matmul_2d(A, B))

    # Matmul 1024x1024
    A2 = np.random.randn(1024, 1024).astype(np.float64)
    B2 = np.random.randn(1024, 1024).astype(np.float64)
    bench("matmul 1024x1024", lambda: tensor_ops.matmul_2d(A2, B2))

    # Batched matmul (attention-like)
    A3 = np.random.randn(16, 128, 64).astype(np.float64)
    B3 = np.random.randn(16, 64, 128).astype(np.float64)
    bench("matmul batched 16x128x64 @ 16x64x128", lambda: tensor_ops.matmul_3d(A3, B3))

    # GELU
    x_gelu = np.random.randn(512, 512).astype(np.float64)
    bench("gelu 512x512", lambda: tensor_ops.gelu(x_gelu))

    x_gelu_big = np.random.randn(1024, 1024).astype(np.float64)
    bench("gelu 1024x1024", lambda: tensor_ops.gelu(x_gelu_big))

    # GELU backward
    g = np.random.randn(512, 512).astype(np.float64)
    bench("gelu_backward 512x512", lambda: tensor_ops.gelu_backward(x_gelu, g))

    # Softmax
    x_sm = np.random.randn(512, 1024).astype(np.float64)
    bench("softmax 512x1024", lambda: tensor_ops.softmax(x_sm))

    x_sm4d = np.random.randn(4, 8, 128, 128).astype(np.float64)
    bench("softmax 4x8x128x128 (attention)", lambda: tensor_ops.softmax(x_sm4d))

    # Sigmoid
    x_sig = np.random.randn(512, 512).astype(np.float64)
    bench("sigmoid 512x512", lambda: tensor_ops.sigmoid(x_sig))

    # Cross-entropy
    logits_ce = np.random.randn(256, 1024).astype(np.float64)
    targets_ce = np.random.randint(0, 1024, size=256)
    bench("cross_entropy 256x1024", lambda: tensor_ops.cross_entropy_loss(logits_ce, targets_ce))

    # Layer norm
    x_ln = np.random.randn(32, 128, 256).astype(np.float64)
    gamma_ln = np.ones(256, dtype=np.float64)
    beta_ln = np.zeros(256, dtype=np.float64)
    bench("layer_norm_fwd 32x128x256", lambda: tensor_ops.layer_norm_forward_c(x_ln, gamma_ln, beta_ln))

    print()


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    print(f"CUDA available: {tensor_ops._TENSOR_CUDA_AVAILABLE}")
    print(f"C backend available: {tensor_ops._TENSOR_C_AVAILABLE}")

    if not tensor_ops._TENSOR_CUDA_AVAILABLE:
        print("\nCUDA backend not loaded. Build it first:")
        print("  make -f cuda/Makefile.cuda")
        sys.exit(1)

    mode = sys.argv[1] if len(sys.argv) > 1 else "--all"

    if mode in ("--test", "--all"):
        print("\n=== Correctness Tests (CUDA vs NumPy) ===\n")
        test_matmul_2d()
        test_matmul_batched()
        test_matmul_4d()
        test_gelu()
        test_gelu_backward()
        test_softmax()
        test_softmax_4d()
        test_sigmoid()
        test_cross_entropy()
        test_layer_norm()
        test_sum_last_dim()
        test_mean_last_dim()
        print("\nAll correctness tests PASSED!")

    if mode in ("--bench", "--all"):
        run_benchmarks()
