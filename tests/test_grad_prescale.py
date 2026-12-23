"""Gradient pre-scale of the fused AdamW step (FusedAdamWGpu.grad_unscale).

The model can leave its gradients multiplied by a power of two s
(GPTGpu.carry_loss_scale, so the FP16 backward does not underflow). The
optimizer then runs with grad_unscale = 1/s, and the kernel multiplies every
gradient by it before the clip and before m and v.

Checked here on the real kernels, for the FP32, FP16 and BF16 moment variants:

1. Exactness without clipping (max_norm 0): gradients g*s with grad_unscale 1/s
   give bit-identical parameters and moments to gradients g with grad_unscale 1
   (s is a power of two, so g*s*(1/s) is exact). BF16 is compared on the
   parameters and moments too: its stochastic rounding is keyed by step and
   position, not by the gradient value.
2. The returned norm and compute_grad_norm() are the norm of g, not of g*s.
3. With clipping active (max_norm below the norm) the parameters agree to
   FP32 rounding (the norm is summed with atomicAdd, so not bit-exact).
4. The clip threshold is applied in true units: a gradient whose true norm is
   below max_norm is NOT clipped even though its stored norm is s times larger.
5. grad_unscale = 1.0 is the default.

GPU test (a few MB). Run alone: one GPU job at a time.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpu_array import GpuArray, gpu  # noqa: E402
from training.optimizer_gpu import FusedAdamWGpu  # noqa: E402

_passed = 0
_failed = 0
SHAPES = [(257,), (64, 33), (1000,)]
STEPS = 6


def check(cond, name, detail=""):
    global _passed, _failed
    if cond:
        _passed += 1
        print("PASS:", name, detail)
    else:
        _failed += 1
        print("FAIL:", name, detail)


def run(s, max_norm, variant, g_mag):
    """STEPS optimizer steps; stored gradients are g*s, grad_unscale = 1/s.
    Returns (params, m, v, norms from step(), norms from compute_grad_norm())."""
    rng = np.random.default_rng(5)
    params = [GpuArray.from_numpy(rng.standard_normal(sh).astype(np.float32)) for sh in SHAPES]
    grads = [GpuArray.from_numpy(np.zeros(sh, dtype=np.float32)) for sh in SHAPES]
    opt = FusedAdamWGpu(list(zip(params, grads)), lr=1e-2, betas=(0.9, 0.999), eps=1e-8,
                        weight_decay=0.01, max_norm=max_norm,
                        fp16_mv=(variant == "fp16"), bf16_mv=(variant == "bf16"))
    if s == 1.0:
        check(opt.grad_unscale == 1.0, f"[{variant}] grad_unscale defaults to 1.0")
    opt.grad_unscale = 1.0 / s
    norms, pre = [], []
    for t in range(STEPS):
        for g, sh in zip(grads, SHAPES):
            a = (rng.standard_normal(sh) * g_mag).astype(np.float32)
            src = GpuArray.from_numpy(a * np.float32(s))
            g.copy_from(src)
            src.free()
        pre.append(opt.compute_grad_norm())
        norms.append(opt.step())
    gpu.sync()
    out = ([p.to_numpy(np.float32) for p in params],
           [m.to_numpy(np.float32) for m in opt.m],
           [v.to_numpy(np.float32) for v in opt.v], norms, pre)
    return out


def same(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a, b))


def close(a, b, rtol):
    return all(np.allclose(x, y, rtol=rtol, atol=1e-9) for x, y in zip(a, b))


def true_norms(g_mag):
    rng = np.random.default_rng(5)
    for sh in SHAPES:
        rng.standard_normal(sh)
    out = []
    for t in range(STEPS):
        sq = 0.0
        for sh in SHAPES:
            a = (rng.standard_normal(sh) * g_mag).astype(np.float32).astype(np.float64)
            sq += float((a * a).sum())
        out.append(sq ** 0.5)
    return out


def main():
    for variant in ("fp32", "fp16", "bf16"):
        for s in (2048.0, 8192.0):
            # 1 + 2: no clipping, exact
            base = run(1.0, 0.0, variant, 1e-3)
            scaled = run(s, 0.0, variant, 1e-3)
            check(same(base[0], scaled[0]), f"[{variant}] s={s:g} no clip: parameters bit-identical")
            check(same(base[1], scaled[1]) and same(base[2], scaled[2]),
                  f"[{variant}] s={s:g} no clip: m and v bit-identical (true units)")
            tn = true_norms(1e-3)
            check(np.allclose(scaled[3], tn, rtol=1e-4) and np.allclose(scaled[4], tn, rtol=1e-4),
                  f"[{variant}] s={s:g}: step() and compute_grad_norm() return the unscaled norm",
                  f"({scaled[3][0]:.6f} / {scaled[4][0]:.6f} vs {tn[0]:.6f})")
            # 3: clipping active (true norm ~0.036 x 30 > max_norm 1.0)
            base = run(1.0, 1.0, variant, 3e-2 * 30)
            scaled = run(s, 1.0, variant, 3e-2 * 30)
            tol = 2e-2 if variant == "bf16" else (5e-3 if variant == "fp16" else 1e-4)
            check(min(base[3]) > 1.0 and close(base[0], scaled[0], 1e-4) and close(base[1], scaled[1], tol),
                  f"[{variant}] s={s:g} clip active: parameters equal to FP32 rounding",
                  f"(norm {base[3][0]:.3f})")
            # 4: true norm below max_norm although the stored norm is s times larger
            base = run(1.0, 1.0, variant, 1e-3)
            scaled = run(s, 1.0, variant, 1e-3)
            check(max(base[3]) < 1.0 and max(scaled[3]) < 1.0 and same(base[0], scaled[0]),
                  f"[{variant}] s={s:g}: clip threshold applies to the true norm (no clip, bit-identical)",
                  f"(true norm {scaled[3][0]:.4f}, stored norm {scaled[3][0] * s:.1f})")
    print(f"\n{_passed} passed, {_failed} failed")
    sys.exit(1 if _failed else 0)


if __name__ == "__main__":
    main()
