"""
Benchmark WMMA Flash Attention vs CUDA-core Flash Attention vs cuBLAS Attention.

Tests correctness (output matches reference) and performance.
"""
import sys
import os
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpu_array import GpuArray, GpuOps as gpu


def benchmark_attention(B, H, S, dk, warmup=10, iters=100):
    """Compare WMMA, scalar flash, and cuBLAS attention."""
    BH = B * H
    scale = 1.0 / np.sqrt(dk)

    # Create random Q, K, V on GPU
    np.random.seed(42)
    Q_np = np.random.randn(BH, S, dk).astype(np.float32) * 0.1
    K_np = np.random.randn(BH, S, dk).astype(np.float32) * 0.1
    V_np = np.random.randn(BH, S, dk).astype(np.float32) * 0.1

    Q = GpuArray.from_numpy(Q_np)
    K = GpuArray.from_numpy(K_np)
    V = GpuArray.from_numpy(V_np)

    print(f"\n{'='*60}")
    print(f"  B={B}, H={H}, S={S}, dk={dk}  (BH={BH})")
    print(f"  Attention FLOPs: {2 * BH * S * S * dk + 2 * BH * S * S * dk:,}")
    print(f"{'='*60}")

    # ---- 1. Scalar Flash Attention (CUDA cores) ----
    for _ in range(warmup):
        O_fa, L_fa, M_fa = gpu.flash_attention_forward(Q, K, V, BH, S, dk, scale)
        O_fa.free(); L_fa.free(); M_fa.free()
    gpu.sync()

    t0 = time.perf_counter()
    for _ in range(iters):
        O_fa, L_fa, M_fa = gpu.flash_attention_forward(Q, K, V, BH, S, dk, scale)
        O_fa.free(); L_fa.free(); M_fa.free()
    gpu.sync()
    t_fa = (time.perf_counter() - t0) / iters * 1000
    # Get reference output
    O_fa, L_fa, M_fa = gpu.flash_attention_forward(Q, K, V, BH, S, dk, scale)
    O_fa_np = O_fa.to_numpy(np.float32)

    print(f"  Scalar Flash Attention:  {t_fa:.3f} ms")

    # ---- 2. WMMA Flash Attention (Tensor cores) ----
    for _ in range(warmup):
        O_wm, L_wm, M_wm = gpu.wmma_flash_attention_forward(Q, K, V, BH, S, dk, scale)
        O_wm.free(); L_wm.free(); M_wm.free()
    gpu.sync()

    t0 = time.perf_counter()
    for _ in range(iters):
        O_wm, L_wm, M_wm = gpu.wmma_flash_attention_forward(Q, K, V, BH, S, dk, scale)
        O_wm.free(); L_wm.free(); M_wm.free()
    gpu.sync()
    t_wm = (time.perf_counter() - t0) / iters * 1000
    # Get output for correctness check
    O_wm, L_wm, M_wm = gpu.wmma_flash_attention_forward(Q, K, V, BH, S, dk, scale)
    O_wm_np = O_wm.to_numpy(np.float32)

    print(f"  WMMA Flash Attention:    {t_wm:.3f} ms")

    # ---- 3. Correctness: WMMA vs Scalar Flash ----
    diff = np.abs(O_wm_np - O_fa_np)
    max_diff = diff.max()
    mean_diff = diff.mean()
    rel_error = np.linalg.norm(diff) / (np.linalg.norm(O_fa_np) + 1e-8)
    print(f"\n  Correctness (WMMA vs Scalar Flash):")
    print(f"    max abs diff:  {max_diff:.6e}")
    print(f"    mean abs diff: {mean_diff:.6e}")
    print(f"    rel L2 error:  {rel_error:.6e}")
    ok = max_diff < 0.05  # FP16 intermediate → ~0.01 tolerance
    print(f"    Status: {'PASS' if ok else 'FAIL'}")

    # ---- 4. Speedup ----
    speedup = t_fa / t_wm
    print(f"\n  Speedup: {speedup:.2f}x {'faster' if speedup > 1 else 'slower'}")

    # Cleanup
    Q.free(); K.free(); V.free()
    O_fa.free(); L_fa.free(); M_fa.free()
    O_wm.free(); L_wm.free(); M_wm.free()

    return t_fa, t_wm, max_diff


if __name__ == '__main__':
    print("WMMA Flash Attention Benchmark")
    print("Tensor Cores (FP16 input, FP32 accum) vs CUDA Cores (FP32)")

    configs = [
        # GPT-2 Small: B=4, H=12, S=256, dk=64
        (4, 12, 256, 64),
        # GPT-2 Medium: B=16, H=16, S=256, dk=64
        (16, 16, 256, 64),
        # Longer sequence test
        (4, 12, 512, 64),
        # Single head, large S
        (1, 1, 256, 64),
    ]

    results = []
    for B, H, S, dk in configs:
        t_fa, t_wm, max_diff = benchmark_attention(B, H, S, dk)
        results.append((B, H, S, dk, t_fa, t_wm, max_diff))

    print(f"\n{'='*60}")
    print("Summary:")
    print(f"{'Config':<25} {'Flash':>8} {'WMMA':>8} {'Speedup':>8} {'MaxDiff':>10}")
    for B, H, S, dk, t_fa, t_wm, max_diff in results:
        cfg = f"B={B},H={H},S={S}"
        speedup = t_fa / t_wm
        print(f"  {cfg:<23} {t_fa:>7.3f}ms {t_wm:>7.3f}ms {speedup:>7.2f}x {max_diff:>10.2e}")
