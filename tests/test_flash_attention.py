"""Test Flash Attention correctness and benchmark speed."""
import numpy as np
import time
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpu_array import GpuArray, gpu

def reference_attention(Q, K, V, scale):
    """Standard attention in numpy for correctness comparison."""
    # Q, K, V: (BH, S, dk)
    BH, S, dk = Q.shape
    scores = np.matmul(Q, K.transpose(0, 2, 1)) * scale  # (BH, S, S)
    # Causal mask
    mask = np.triu(np.ones((S, S), dtype=np.float32) * (-1e9), k=1)
    scores += mask
    # Softmax
    scores_max = scores.max(axis=-1, keepdims=True)
    exp_scores = np.exp(scores - scores_max)
    attn_weights = exp_scores / exp_scores.sum(axis=-1, keepdims=True)
    # Output
    out = np.matmul(attn_weights, V)
    return out, attn_weights

def test_flash_attention_forward():
    """Test flash attention forward against numpy reference."""
    print("=== Flash Attention Forward Correctness ===")
    np.random.seed(42)

    for B, H, S, dk in [(1, 1, 32, 64), (2, 4, 64, 64), (4, 12, 256, 64), (1, 1, 128, 64)]:
        BH = B * H
        Q_np = np.random.randn(BH, S, dk).astype(np.float32) * 0.1
        K_np = np.random.randn(BH, S, dk).astype(np.float32) * 0.1
        V_np = np.random.randn(BH, S, dk).astype(np.float32) * 0.1
        scale = 1.0 / np.sqrt(dk)

        # Reference
        ref_out, _ = reference_attention(Q_np, K_np, V_np, scale)

        # Flash attention
        Q_gpu = GpuArray.from_numpy(Q_np)
        K_gpu = GpuArray.from_numpy(K_np)
        V_gpu = GpuArray.from_numpy(V_np)

        O_gpu, L_gpu, M_gpu = gpu.flash_attention_forward(Q_gpu, K_gpu, V_gpu, BH, S, dk, scale)
        flash_out = O_gpu.to_numpy(np.float32)

        max_diff = np.abs(ref_out - flash_out).max()
        mean_diff = np.abs(ref_out - flash_out).mean()
        rel_err = max_diff / (np.abs(ref_out).max() + 1e-8)

        status = "PASS" if max_diff < 1e-3 else "FAIL"
        print(f"  B={B}, H={H}, S={S}, dk={dk}: max_diff={max_diff:.6f}, "
              f"mean_diff={mean_diff:.8f}, rel_err={rel_err:.6f} [{status}]")

        Q_gpu.free(); K_gpu.free(); V_gpu.free()
        O_gpu.free(); L_gpu.free(); M_gpu.free()

def test_flash_attention_backward():
    """Test flash attention backward against numerical gradient."""
    print("\n=== Flash Attention Backward Correctness ===")
    np.random.seed(123)

    for B, H, S, dk in [(1, 1, 32, 64), (2, 4, 64, 64), (1, 2, 128, 64)]:
        BH = B * H
        Q_np = np.random.randn(BH, S, dk).astype(np.float32) * 0.1
        K_np = np.random.randn(BH, S, dk).astype(np.float32) * 0.1
        V_np = np.random.randn(BH, S, dk).astype(np.float32) * 0.1
        dO_np = np.random.randn(BH, S, dk).astype(np.float32) * 0.1
        scale = 1.0 / np.sqrt(dk)

        # Reference backward via numpy
        scores = np.matmul(Q_np, K_np.transpose(0, 2, 1)) * scale
        mask = np.triu(np.ones((S, S), dtype=np.float32) * (-1e9), k=1)
        scores += mask
        scores_max = scores.max(axis=-1, keepdims=True)
        exp_scores = np.exp(scores - scores_max)
        attn = exp_scores / exp_scores.sum(axis=-1, keepdims=True)

        # Backward
        dV_ref = np.matmul(attn.transpose(0, 2, 1), dO_np)
        dAttn = np.matmul(dO_np, V_np.transpose(0, 2, 1))
        # Softmax backward
        dot = (dAttn * attn).sum(axis=-1, keepdims=True)
        dScores = attn * (dAttn - dot) * scale
        dQ_ref = np.matmul(dScores, K_np)
        dK_ref = np.matmul(dScores.transpose(0, 2, 1), Q_np)

        # Flash attention backward
        Q_gpu = GpuArray.from_numpy(Q_np)
        K_gpu = GpuArray.from_numpy(K_np)
        V_gpu = GpuArray.from_numpy(V_np)
        dO_gpu = GpuArray.from_numpy(dO_np)

        O_gpu, L_gpu, M_gpu = gpu.flash_attention_forward(Q_gpu, K_gpu, V_gpu, BH, S, dk, scale)
        dQ_gpu, dK_gpu, dV_gpu = gpu.flash_attention_backward(
            Q_gpu, K_gpu, V_gpu, O_gpu, dO_gpu, L_gpu, M_gpu, BH, S, dk, scale)

        dQ_flash = dQ_gpu.to_numpy(np.float32)
        dK_flash = dK_gpu.to_numpy(np.float32)
        dV_flash = dV_gpu.to_numpy(np.float32)

        dQ_diff = np.abs(dQ_ref - dQ_flash).max()
        dK_diff = np.abs(dK_ref - dK_flash).max()
        dV_diff = np.abs(dV_ref - dV_flash).max()

        status = "PASS" if max(dQ_diff, dK_diff, dV_diff) < 1e-2 else "FAIL"
        print(f"  B={B}, H={H}, S={S}: dQ_diff={dQ_diff:.6f}, dK_diff={dK_diff:.6f}, "
              f"dV_diff={dV_diff:.6f} [{status}]")

        for g in [Q_gpu, K_gpu, V_gpu, dO_gpu, O_gpu, L_gpu, M_gpu, dQ_gpu, dK_gpu, dV_gpu]:
            g.free()

def benchmark():
    """Benchmark flash attention vs standard separate kernels."""
    print("\n=== Speed Benchmark (B=4, H=12, S=256, dk=64) ===")
    np.random.seed(42)
    B, H, S, dk = 4, 12, 256, 64
    BH = B * H
    scale = 1.0 / np.sqrt(dk)

    Q_np = np.random.randn(BH, S, dk).astype(np.float32) * 0.1
    K_np = np.random.randn(BH, S, dk).astype(np.float32) * 0.1
    V_np = np.random.randn(BH, S, dk).astype(np.float32) * 0.1

    Q = GpuArray.from_numpy(Q_np)
    K = GpuArray.from_numpy(K_np)
    V = GpuArray.from_numpy(V_np)

    # Warmup
    for _ in range(5):
        O, L, M = gpu.flash_attention_forward(Q, K, V, BH, S, dk, scale)
        O.free(); L.free(); M.free()
    gpu.sync()

    # Benchmark flash attention forward
    iters = 100
    t0 = time.perf_counter()
    for _ in range(iters):
        O, L, M = gpu.flash_attention_forward(Q, K, V, BH, S, dk, scale)
        O.free(); L.free(); M.free()
    gpu.sync()
    flash_fwd = (time.perf_counter() - t0) / iters * 1000

    # Benchmark standard approach: matmul + scale + mask + softmax + matmul
    Q4 = Q.reshape(B, H, S, dk)
    K4 = K.reshape(B, H, S, dk)
    V4 = V.reshape(B, H, S, dk)

    # Warmup
    for _ in range(5):
        scores = gpu.matmul_nt(Q4, K4)
        gpu.scale(scores, scale)
        gpu.masked_fill(scores.reshape(BH * S, S), S)
        aw = gpu.softmax(scores)
        ao = gpu.matmul(aw, V4)
        scores.free(); aw.free(); ao.free()
    gpu.sync()

    t0 = time.perf_counter()
    for _ in range(iters):
        scores = gpu.matmul_nt(Q4, K4)
        gpu.scale(scores, scale)
        gpu.masked_fill(scores.reshape(BH * S, S), S)
        aw = gpu.softmax(scores)
        ao = gpu.matmul(aw, V4)
        scores.free(); aw.free(); ao.free()
    gpu.sync()
    std_fwd = (time.perf_counter() - t0) / iters * 1000

    print(f"  Flash Attention forward:    {flash_fwd:.3f} ms")
    print(f"  Standard (5 kernels):       {std_fwd:.3f} ms")
    print(f"  Speedup:                    {std_fwd/flash_fwd:.2f}x")

    # Benchmark backward
    dO_np = np.random.randn(BH, S, dk).astype(np.float32) * 0.1
    dO = GpuArray.from_numpy(dO_np)

    O, L_s, M_s = gpu.flash_attention_forward(Q, K, V, BH, S, dk, scale)

    # Warmup backward
    for _ in range(5):
        dQ, dK, dV = gpu.flash_attention_backward(Q, K, V, O, dO, L_s, M_s, BH, S, dk, scale)
        dQ.free(); dK.free(); dV.free()
    gpu.sync()

    t0 = time.perf_counter()
    for _ in range(iters):
        dQ, dK, dV = gpu.flash_attention_backward(Q, K, V, O, dO, L_s, M_s, BH, S, dk, scale)
        dQ.free(); dK.free(); dV.free()
    gpu.sync()
    flash_bwd = (time.perf_counter() - t0) / iters * 1000
    print(f"  Flash Attention backward:   {flash_bwd:.3f} ms")
    print(f"  Flash total (fwd+bwd):      {flash_fwd + flash_bwd:.3f} ms")

    Q.free(); K.free(); V.free(); dO.free(); O.free(); L_s.free(); M_s.free()


if __name__ == "__main__":
    test_flash_attention_forward()
    test_flash_attention_backward()
    benchmark()
