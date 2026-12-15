"""N9 gate 1: BF16 Adam moment buffers with stochastic rounding.

Two things are checked here:

1. `test_v_tracks_fp32` — the real GPU kernel. Adam's v must DECAY when the
   gradient magnitude drops. With BF16 + stochastic rounding it does, and stays
   within 5% of an FP32 reference over 5000 steps.

2. `test_rtn_ratchets` — the falsification of `exp-bf16-rtn-adam-moments`.
   Same recursion, same BF16 storage, but round-to-nearest instead: v gets stuck
   at its running max, because BF16's half-ulp (3.9e-3 relative) is larger than
   Adam's per-step decay (1-beta2)*(g^2/v - 1). This is why the plain-RTN
   version was rejected and why the kernel must round stochastically.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpu_array import GpuArray
from training.optimizer_gpu import FusedAdamWGpu

N = 4096
BETA2 = 0.999
G_HI = 0.1
G_LO = 0.02
PHASE = 2500


def _require_vram(min_mb=2048):
    """The GPU tests need only a few MB, but VRAMPool reserves a slab up front.
    Fail with a readable message instead of a NoneType error from a failed malloc."""
    out = os.popen("nvidia-smi --query-gpu=memory.used,memory.total "
                   "--format=csv,noheader,nounits").read().strip().split("\n")[0]
    used, total = (int(x) for x in out.split(","))
    free = total - used
    if free < min_mb:
        raise RuntimeError(
            f"only {free} MiB VRAM free (need >= {min_mb} MiB). "
            "Another process is holding the card; free it before running this gate.")


def _run(bf16_mv):
    """Run Adam on a constant-gradient problem; return mean(v) sampled every 100 steps."""
    param = GpuArray.from_numpy(np.zeros(N, dtype=np.float32))
    grad = GpuArray.from_numpy(np.zeros(N, dtype=np.float32))
    opt = FusedAdamWGpu([(param, grad)], lr=0.0, betas=(0.9, BETA2), eps=1e-8,
                        weight_decay=0.0, max_norm=0.0, bf16_mv=bf16_mv)
    g_hi = np.full(N, G_HI, dtype=np.float32)
    g_lo = np.full(N, G_LO, dtype=np.float32)
    trace = []
    for t in range(2 * PHASE):
        src = GpuArray.from_numpy(g_hi if t < PHASE else g_lo)
        grad.copy_from(src)
        src.free()
        opt.step()
        if (t + 1) % 100 == 0:
            trace.append(float(np.mean(opt.v[0].to_numpy(np.float32))))
    return np.array(trace)


def test_v_tracks_fp32():
    """BF16-SR v must track the FP32 reference within 5% and decay in phase 2."""
    _require_vram()
    v_bf16 = _run(bf16_mv=True)
    v_fp32 = _run(bf16_mv=False)

    rel = np.abs(v_bf16 - v_fp32) / np.maximum(v_fp32, 1e-12)
    assert rel.max() < 0.05, f"BF16 v deviates {rel.max():.3%} from FP32 (limit 5%)"

    # Phase 2 = samples after step PHASE. v must fall toward G_LO^2, not stall.
    tail = v_bf16[PHASE // 100:]
    assert tail[-1] < tail[0] * 0.5, (
        f"v did not decay after the gradient dropped: {tail[0]:.3e} -> {tail[-1]:.3e}")
    # v relaxes toward G_LO^2 with time constant 1/(1-beta2)=1000 steps, so after
    # PHASE steps it is only e^-2.5 of the way there -- compare against the
    # analytic value, not the asymptote.
    expected = G_LO ** 2 + (G_HI ** 2 - G_LO ** 2) * BETA2 ** PHASE
    assert abs(tail[-1] - expected) / expected < 0.10, (
        f"v at {tail[-1]:.3e}, analytic FP32 value is {expected:.3e}")

    # Sampled mean must be monotone downward (SR noise is zero-mean, so the
    # average over 4096 elements should not wander upward).
    assert np.all(np.diff(tail) <= 1e-9), "v is not monotonically decaying in phase 2"


def _bf16_rtn(x):
    """Round-to-nearest-even FP32 -> BF16, in numpy (truncate with rounding bias)."""
    u = x.astype(np.float32).view(np.uint32)
    lsb = (u >> 16) & 1
    u = (u + 0x7FFF + lsb) & 0xFFFF0000
    return u.view(np.float32)


def test_rtn_ratchets():
    """The rejected variant: with RTN, v stops decaying once the step is sub-ulp."""
    v_rtn = np.float32(G_HI ** 2)
    v_ref = np.float32(G_HI ** 2)
    g2 = np.float32(G_LO ** 2)
    for _ in range(PHASE):
        v_rtn = _bf16_rtn(np.array([BETA2 * v_rtn + (1 - BETA2) * g2], np.float32))[0]
        v_ref = np.float32(BETA2 * v_ref + (1 - BETA2) * g2)

    # After 2500 steps at beta2=0.999 the FP32 reference has decayed ~e^-2.5
    # of the way from G_HI^2 down toward G_LO^2.
    assert v_ref < G_HI ** 2 * 0.15, "FP32 reference should have decayed"
    # RTN is stuck far above the true value — that is the LR ratchet.
    assert v_rtn > v_ref * 2, (
        f"expected RTN to stall high, got rtn={v_rtn:.3e} ref={v_ref:.3e}")


if __name__ == "__main__":
    test_rtn_ratchets()
    print("RTN ratchet reproduced (exp-bf16-rtn-adam-moments confirmed)")
    test_v_tracks_fp32()
    print("BF16-SR v tracks FP32 within 5% and decays correctly")
    print("PASS")
