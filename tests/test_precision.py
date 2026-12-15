"""Test multi-precision system — verifies all 8 precision types."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from gpu_array import GpuArray, GpuOps as gpu

def test_precision(name, handler, test_data):
    """Test quantize -> dequantize roundtrip for a precision handler."""
    fp32_arr = GpuArray.from_numpy(test_data.astype(np.float32))

    # Quantize
    quantized = handler.quantize(fp32_arr)

    # Dequantize
    restored = handler.dequantize(quantized)
    restored_np = restored.to_numpy()

    # Compute error
    max_err = np.max(np.abs(test_data.astype(np.float32) - restored_np))
    mean_err = np.mean(np.abs(test_data.astype(np.float32) - restored_np))
    rel_err = mean_err / (np.mean(np.abs(test_data)) + 1e-10)

    return max_err, mean_err, rel_err


def test_memory_estimate(handler, num_params=719_212_032):
    """Test memory estimation for GPT-2 Large."""
    info = handler.estimate_memory(num_params)
    return info


def main():
    print("=" * 70)
    print("Multi-Precision System Test")
    print("=" * 70)

    # Test data — normally distributed (realistic for neural net weights)
    np.random.seed(42)
    test_data = np.random.randn(1024, 64).astype(np.float32)

    from precision import load_all, PRECISION_REGISTRY
    load_all()

    results = []
    for name in ['int4', 'int8', 'fp8', 'fp16', 'bf16', 'fp32', 'fp64', 'fp128']:
        if name not in PRECISION_REGISTRY:
            print(f"  SKIP {name:6s} — not registered")
            continue

        handler = PRECISION_REGISTRY[name]()
        try:
            max_err, mean_err, rel_err = test_precision(name, handler, test_data)
            info = test_memory_estimate(handler)
            weights_gb = info['weights_gb']

            status = "PASS" if rel_err < 0.5 else "WARN"  # INT4 can have higher error
            results.append((name, status, max_err, mean_err, rel_err, weights_gb))
            print(f"  {status} {name:6s} | max_err={max_err:.6f} | mean_err={mean_err:.6f} | "
                  f"rel_err={rel_err:.4%} | 719M weights={weights_gb:.2f} GB")
        except Exception as e:
            results.append((name, "FAIL", 0, 0, 0, 0))
            print(f"  FAIL {name:6s} | {e}")

    print()
    print("=" * 70)
    print("Memory Comparison for GPT-2 Large (719M params)")
    print("=" * 70)
    print(f"  {'Precision':8s} | {'Bits':>4s} | {'Weights':>10s} | {'Compression':>11s}")
    print(f"  {'-'*8} | {'-'*4} | {'-'*10} | {'-'*11}")

    fp32_gb = 719_212_032 * 4 / (1024**3)
    for name in ['int4', 'int8', 'fp8', 'fp16', 'bf16', 'fp32', 'fp64', 'fp128']:
        if name not in PRECISION_REGISTRY:
            continue
        handler = PRECISION_REGISTRY[name]()
        info = handler.estimate_memory(719_212_032)
        ratio = fp32_gb / info['weights_gb'] if info['weights_gb'] > 0 else 0
        print(f"  {name:8s} | {handler.bits:4d} | {info['weights_gb']:8.2f} GB | {ratio:9.1f}x")

    # Test matmul for precisions that support it
    print()
    print("=" * 70)
    print("Matmul Test (256x128 x 128x64)")
    print("=" * 70)

    A_np = np.random.randn(256, 128).astype(np.float32)
    B_np = np.random.randn(128, 64).astype(np.float32)
    ref = A_np @ B_np

    A_gpu = GpuArray.from_numpy(A_np)
    B_gpu = GpuArray.from_numpy(B_np)

    for name in ['fp32', 'bf16', 'fp64']:
        if name not in PRECISION_REGISTRY:
            continue
        handler = PRECISION_REGISTRY[name]()
        try:
            A_q = handler.quantize(A_gpu)
            B_q = handler.quantize(B_gpu)
            C_q = handler.matmul(A_q, B_q)

            # Convert result to numpy for comparison
            if hasattr(C_q, 'to_fp32'):
                C_fp32 = C_q.to_fp32()
                C_np = C_fp32.to_numpy()
            else:
                C_np = C_q.to_numpy()

            err = np.max(np.abs(ref - C_np))
            print(f"  {name:6s} matmul | max_err vs FP32 ref: {err:.6f}")
        except Exception as e:
            print(f"  {name:6s} matmul | FAIL: {e}")

    print()
    passed = sum(1 for _, s, _, _, _, _ in results if s == "PASS")
    total = len(results)
    print(f"Results: {passed}/{total} passed")
    return 0 if passed == total else 1


if __name__ == '__main__':
    sys.exit(main())
