# Optimization Guide

What makes the trainer fast, with the measurements behind each decision. For how the code is
organised and what happens in a training step, read [architecture.md](architecture.md) first.

All numbers on this page were measured on one RTX 3090. They were not re-measured for this
release, except that the Small B=4 S=256 step time was reproduced (27.8 ms) from the release tree.
Dates are when a measurement was taken.

## Hardware Target
- **GPU**: NVIDIA RTX 3090 (24GB VRAM, 82 SMs, sm_86 Ampere)
- **Tensor Cores**: 142 TFLOPS FP16 (via nvcuda::wmma + cublasGemmEx)
- **Memory Bandwidth**: 936 GB/s GDDR6X

---

## Model Configurations

| Model | d_model | n_heads | n_layers | d_ff | dk | Params |
|-------|---------|---------|----------|------|----|--------|
| GPT-2 Small  | 768  | 12 | 12 | 3072 | 64 | 91.6M  |
| GPT-2 Medium | 1024 | 16 | 24 | 4096 | 64 | 311M   |
| GPT-2 Large  | 1280 | 20 | 36 | 5120 | 64 | 719M   |

All models use V=8192 BPE tokenizer, max S=256 (training default).

---

## Benchmark Methodology

**Discard the first ~25 steps, not 5.** The RTX 3090's clocks ramp until about step 20:
29.90 ms/step at steps 2-9 against 27.85 ms/step from step 20 on (Small B=4, same code, measured
2026-09-21). A "warm" window that discards only 5 steps is still on the ramp and biases the result.

`benchmarks/benchmark_fair_e2e.py` is the reference harness: each measurement runs in its own
process, with 15 warm-up steps and 40 timed steps, and reports the median.

## Benchmark Results (RTX 3090, full training step incl. optimizer)

### GPT-2 Small (91.6M)

| Batch | ms/step | tok/s | VRAM Free | Notes |
|-------|---------|-------|-----------|-------|
| B=4   | 27.2    | 37,596  | 21.3 GB | Baseline |
| B=8   | 43.5    | 47,059  | 20.4 GB | |
| B=16  | 76.3    | **53,684**  | 18.6 GB | Past 50K |
| B=32  | 147.7   | **55,470**  | 14.7 GB | |
| B=40  | 172.4   | **59,398**  | 12.8 GB | |
| B=56  | 241.5   | **59,352**  | 8.8 GB | |
| B=72  | 304.6   | **60,508**  | 5.1 GB | |
| B=80  | 330.9   | **61,885**  | 3.2 GB | Peak throughput (max w/o recompute) |

With `--recompute` (trades ~15-20% speed for ~30-40% VRAM):

| Batch | ms/step | tok/s | VRAM Free | Notes |
|-------|---------|-------|-----------|-------|
| B=80  | 397.4   | 51,537  | 9.0 GB | +5.8 GB vs normal |
| B=96  | 465.0   | 52,853  | 6.3 GB | OOM without recompute |
| B=112 | 578.4   | 49,573  | 3.6 GB | Max batch with recompute |

### GPT-2 Medium (311M)

| Batch | ms/step | tok/s | VRAM Free | Notes |
|-------|---------|-------|-----------|-------|
| B=4   | 78.0    | 13,123  | 16.5 GB | |
| B=8   | 129.1   | 15,866  | 14.2 GB | Recommended for training |
| B=16  | 229.7   | **17,833**  | 9.6 GB  | Peak (max w/o recompute) |

With `--recompute`:

| Batch | ms/step | tok/s | VRAM Free | Notes |
|-------|---------|-------|-----------|-------|
| B=20  | 319.1   | 16,043  | 11.3 GB | OOM without recompute |
| B=24  | 389.3   | 15,782  | 9.7 GB | |
| B=28  | 466.4   | 15,368  | 8.3 GB | |

### GPT-2 Large (719M) — with FP16 cache (fullcache + FP16 QKV backward)

| Batch | ms/step | tok/s | VRAM | Notes |
|-------|---------|-------|------|-------|
| B=8   | 284.4   | 7,200  | 18.4 GB | -5% vs baseline, -2.4 GB VRAM |
| B=10  | 347.2   | 7,373  | 20.7 GB | |
| B=12  | 408.1   | 7,527  | 22.1 GB | |
| B=14  | 470.6   | **7,616**  | 24.0 GB | Peak — exceeds B=8 baseline (7,576) |

With `--recompute --fp16_cache`:

| Batch | ms/step | tok/s | VRAM Free | Notes |
|-------|---------|-------|-----------|-------|
| B=8   | 306.1   | 6,691  | 6.3 GB | 10% slower, +1.7 GB saved |
| B=12  | 439.0   | 6,997  | 4.4 GB | OOM without recompute |
| B=16  | 560.7   | **7,305**  | 2.8 GB | Matches normal B=8 tok/s! |

### vs PyTorch (same model, same GPU)

Full training step (forward + cross-entropy + backward + grad clip + AdamW), same shapes
(V=8192, tied head), same dropout placement (embeddings 0.1), tanh GELU, medians of 2 reps x 40
steps, each measurement in its own process. Measured 2026-09-27 on the RTX 3090 with
`benchmarks/benchmark_fair_e2e.py`. PyTorch AMP = autocast fp16 + GradScaler + SDPA + fused AdamW;
custom = documented performance defaults.

**Honest summary:** the custom stack **matches PyTorch's mixed-precision training at B=4** and is
**5-22% slower than PyTorch AMP and 12-29% slower than `torch.compile` at larger batches**. The
"vs FP32" column compares this FP16 path against PyTorch in plain FP32 (no autocast). That
2.1-2.45x figure is real but is not a like-for-like comparison, so do not read it as
"2x faster than PyTorch".

| Config | Custom | PyTorch FP32 eager | PyTorch AMP fp16 | torch.compile + AMP | vs FP32 | vs AMP | vs compile |
|---|---|---|---|---|---|---|---|
| Small B=4 S=256 | 27.1 ms | 56.3 | 27.1 | 27.9 | 2.08x | **1.00x** | 1.03x |
| Small B=8 S=512 | 82.6 ms | 202.6 | 64.5 | 60.4 | 2.45x | **0.78x** | 0.73x |
| Small B=16 S=256 | 78.0 ms | 169.9 | 63.5 | 58.1 | 2.18x | **0.81x** | 0.74x |
| Small B=40 S=256 | 171.3 ms | 382.9 | 133.9 | 121.7 | 2.24x | **0.78x** | 0.71x |
| Medium B=8 S=256 | 127.9 ms | 293.8 | 120.9 | 111.9 | 2.30x | **0.95x** | 0.88x |

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────┐
│                    Python Layer                      │
│  training/train_gpt2_gpu.py → model/gpt_gpu.py → gpu_array.py│
└──────────────────────┬──────────────────────────────┘
                       │ ctypes FFI
┌──────────────────────▼──────────────────────────────┐
│                  CUDA Layer                          │
│         cuda/tensor_ops_cuda.cu (.so)                 │
│  ┌──────────┐ ┌───────────┐ ┌──────────────────┐   │
│  │ cuBLAS   │ │ Custom    │ │ WMMA Flash       │   │
│  │ GemmEx   │ │ Kernels   │ │ Attention        │   │
│  │ (matmul) │ │ (LN,GELU) │ │ (tensor cores)   │   │
│  └──────────┘ └───────────┘ └──────────────────┘   │
└─────────────────────────────────────────────────────┘
```

### Key Files

| File | Purpose |
|------|---------|
| `cuda/tensor_ops_cuda.cu` | The 69 training kernels (~7,400 lines): matmul wrappers, attention, LayerNorm, optimizer, etc. |
| `gpu_array.py` | GpuArray class, VRAMPool, Python↔CUDA bindings, GpuOps API |
| `model/gpt_gpu.py` | Full GPT-2 model (forward + backward), all-GPU data path |
| `training/optimizer_gpu.py` | FusedAdamWGpu: 2-kernel optimizer (grad_norm + clip+update+zero) |
| `training/train_gpt2_gpu.py` | Training loop, CLI args, checkpoint save/load |
| `cuda/Makefile.cuda` | Build: `nvcc -shared -Xcompiler -fPIC -O3 -arch=sm_86` |

---

## Optimization Stack (Bottom-Up)

### 1. VRAMPool — Zero-Allocation GPU Memory Manager
- **Bucketed free-list**: allocations are rounded to bucket sizes, freed buffers are recycled
- **1MB granularity** for large allocations (>1MB), power-of-2 for small ones
- **100% reuse after warmup**: no cudaMalloc/cudaFree in the training hot path
- **Why**: cudaMalloc is ~10μs per call; at hundreds of allocations per step, this adds up
- **Why 1MB steps**: pure power-of-2 bucketing wasted about 5GB for the Large model (d=1280 matrices). 1MB granularity saved 2.2GB

```python
# gpu_array.py — VRAMPool._bucket()
@staticmethod
def _bucket(nbytes):
    if nbytes <= 256: return 256
    _1MB = 1 << 20
    if nbytes > _1MB:
        return ((nbytes + _1MB - 1) // _1MB) * _1MB  # 1MB aligned
    # Power-of-2 for small allocations
    n = nbytes - 1
    n |= n >> 1; n |= n >> 2; n |= n >> 4
    n |= n >> 8; n |= n >> 16; n |= n >> 32
    return n + 1
```

### 2. FP16 Tensor-Core Matmuls (`set_fp16_matmul(True)`)
- All matmuls use `cublasGemmEx` with FP16 inputs, FP32 accumulation, FP32 output
- Tensor cores provide 142 TFLOPS vs 35 TFLOPS for FP32 CUDA cores
- **Default: ON** — always use tensor cores on Ampere+
- Weights stored as FP16 (`W_qkv_fp16`, `W_o_fp16`, etc.); gradients computed in FP32

### 3. FP16 Activation Path (`USE_FP16_ACTIVATIONS = True`)
- LayerNorm outputs FP16 directly (fused in kernel)
- Downstream matmuls skip the FP32→FP16 input cast
- Eliminates cast overhead in attention QKV projection and FFN first matmul
- **Default: ON** — no precision impact (matmul accumulates in FP32)

### 4. WMMA Flash Attention (`USE_CUBLAS_ATTENTION = False`)
- Tensor-core flash attention via `nvcuda::wmma` intrinsics
- Tiles Q/K/V in SRAM, never materializes S×S attention matrix in VRAM
- **VRAM savings**: 3.4GB at S=1024 B=4 (enables 2× batch size vs cuBLAS path)
- **Speed**: +5% vs cuBLAS at S=512, +11% at S=1024
- `dk=64` works for all models (Small/Medium/Large all use 64-dim heads)

### 5. FP16 Activation Cache (`FP16_CACHE = True`, opt-in)
- Forward-pass cached activations stored as FP16 (half memory)
- Cast back to FP32 on-the-fly in backward pass
- **Fused bias+split+QKV kernel**: single kernel reads FP16 QKV matmul output, adds bias in FP32 registers, splits + transposes to head layout, writes both FP32 (for flash attention) and FP16 (for cache)
- Replaces 6 kernel launches with 2 (matmul + fused kernel)
- **When to use**: Large model (719M+) where VRAM is tight. Hurts Small throughput due to cast overhead
- **Default: OFF** — enable via `--fp16_cache` CLI flag

```
Before fused kernel (6 launches per layer):
  matmul → add_bias_fp16 → split_qkv_fp16 → cast_Q → cast_K → cast_V

After fused kernel (2 launches per layer):
  matmul_fp16out (no bias) → fused_bias_split_qkv_fp16
```

#### FP16 Cache Optimizations (3 layers of elimination)

**1. FFN Fullcache** — fused FP32→FP16 cast inside C kernels
- `cuda_ffn_forward_fp16fullcache_dev`: casts both `hidden` and `hidden_pre` to FP16 inside a single C call, frees FP32 temps internally
- `cuda_ffn_backward_fp16fullcache_dev`: accepts `hidden_h` (FP16) directly for dW2 matmul (TN), casts `hidden_pre_h` FP16→FP32 inline for DGELU
- Eliminates standalone `_cache_fp16()` calls in Python FFN forward/backward

**2. Attention selective caching** — keep small tensors FP32
- `fa_O` (flash attention output) and `merged` (post-projection): kept as FP32, not cached as FP16
- These are small (2.6M elems each = 10 MB) — caching would cost more in cast time than it saves in VRAM
- Q/K/V already stored as native FP16 from fused bias+split+QKV kernel

**3. WMMA flash attention backward FP16 QKV** — eliminate 3 restore casts per layer
- `wmma_flash_attention_bwd_fp16qkv_kernel`: reads Q/K/V as `const half*` directly
- K/V tile loads are direct half→half copies (50% bandwidth savings on inner loop loads vs FP32 path)
- Q loaded as half, converted to float only for scaling in registers
- Eliminates 3× `_restore_fp32()` calls per layer in attention backward (Q, K, V)

#### Overhead Analysis (GPT-2 Large B=8 S=256)

| Source | Per-layer | ×36 layers | % of 14ms overhead |
|--------|-----------|------------|-------------------|
| `hidden_pre` FP16→FP32 (DGELU) | 103 μs | 3.7 ms | 27% |
| Fused kernel overhead vs non-fused | — | ~10.3 ms | 73% |
| **Total overhead** | | **~14 ms** | -5% vs baseline |

The `hidden_pre` FP16→FP32 cast is unavoidable — cuBLASLt DGELU epilogue requires FP32 AUX pointer.
The remaining 73% is inherent overhead from the fused kernel paths (extra bookkeeping, different memory access patterns).

**Net result**: -5% at same batch, but 2.4 GB VRAM savings enables B=14 → **+0.5% throughput** over B=8 baseline.

### 5b. BF16 Adam Moment Buffers with Stochastic Rounding (`--bf16_mv`)
- Both Adam moments (`m`, `v`) stored as BF16 (top 16 bits of FP32) instead of FP32, written with
  hash(idx,step) stochastic rounding so `E[stored] = exact value` — a plain round-to-nearest write
  was analytically rejected because it makes `v` a monotone
  running max and silently ratchets the effective LR down.
- Measured 2026-09-21 (30-step runs, first 5 discarded, 2 runs per arm, n=50, median + 95%
  bootstrap CI). Only relative differences are given: another process was using the GPU during
  that session, so its absolute step times ran 5-6% slower than the tables above.
  - **VRAM**: exactly 4 bytes × n_params freed, confirmed at two scales — Small +0.3 GB free,
    Medium B=4 +1.1 GB, Medium B=8 +1.2 GB.
  - **Speed**: Medium B=4 **-2.84%** step time (CI entirely negative, per-step distributions
    disjoint — not noise); Small B=16 **-0.93%**.
  - **Quality**: Medium loss deltas 0.004-0.04% vs FP32 m/v, the same magnitude as FP32's own
    run-to-run spread (runs are not bit-deterministic even with `--seed`), so deltas this small
    are not attributable to BF16 either way — still comfortably inside all gate bars. 500-step
    Small A/B: 0.18-0.22% (bar was 1%). Checkpoint save→resume with `--bf16_mv` continues cleanly
    (no loss spike); `m`/`v` are still stored FP32 in the `.npz`, so checkpoint size is unchanged
    and old checkpoints load unaffected.
- **Large (719M): not measured.** The VRAM saving follows from 4 bytes per parameter, about
  2.9 GB. A speed gain of roughly 5-6 ms/step is a projection from the Small and Medium points,
  not a measurement.
- **Why not plain FP16 moments** (`--fp16_mv`): the second moment `v = (1-β2)·g²` is around 1e-11
  for typical gradients, which underflows FP16 to zero. The update then becomes `lr·m/eps` and
  training diverges. The flag is kept only so that result can be reproduced.
- **Default: OFF** — opt in via `--bf16_mv`.

### 6. Fused Multi-Tensor Optimizer
- **2 kernels for entire optimizer step** (all parameters):
  1. `compute_grad_norm()` — single kernel computes L2 norm across all param gradients
  2. `fused_adam_step()` — clip + Adam update + weight decay + zero grads, all in one kernel
- Eliminates per-parameter kernel launches (hundreds of small launches → 2 launches)
- Gradient skip: if `grad_norm > threshold` AND `step > warmup_steps`, skip update (zero grads only)

### 7. Fused Element-wise Kernels

| Kernel | Replaces | Savings |
|--------|----------|---------|
| `fused_bias_gelu` | bias_add + GELU activation | 1 launch, 1 read/write |
| `fused_bias_split_qkv_fp16` | bias_add + split + transpose + 3× cast | 5→1 launches |
| `bias_gelu_fp16out` | matmul bias + GELU → FP16 output | 1 launch |
| `layer_norm_backward_acc` | LN backward + gradient accumulation | avoids temp allocs |

### 8. Activation Recomputation (`--recompute`, opt-in)
- FFN forward frees `hidden` and `hidden_pre` from cache after forward pass
- Backward recomputes FFN activations from saved input (FFN runs twice)
- Saves ~1.2GB per batch (FFN activations) at cost of ~15-20% slower step
- **When to use**: when VRAM is the bottleneck and you want larger batch sizes
- Key result: Large B=16 recompute matches Large B=8 normal on tok/s (7.3K) with smoother gradients
- Combinable with `--fp16_cache` for maximum VRAM savings
- **Default: OFF** — enable via `--recompute` CLI flag

### 9. CUDA Stream
- All kernel launches go to a single CUDA stream (not default stream)
- Enables overlap between kernel launches and CPU-side Python work
- `gpu.create_stream()` called once at startup

### 10. Fail-Loud CUDA Errors — no measurable cost
- **The bug this fixes**: `CUDA_CHECK` (about 190 call sites) originally only `fprintf`'d and fell through. A failed `cudaMalloc`
  returned NULL; `VRAMPool.malloc` stored it as a device pointer AND poisoned the pool
  (`_alloc_size[None] = bkt`, so a later `free(None)` put None on the free list and every subsequent
  malloc of that bucket "hit" and returned None with `_hits` incrementing — reuse stats looked
  healthy). A run past the OOM point kept printing plausible step lines (`Step 1/30 | Loss: 9.5842 |
  Grad: 0.00 | 24299 tok/s | GPU: 0.0GB free`) — a data-integrity bug, not a crash-handling nicety.
  `GPU: 0.0GB free` was a
  second, independent swallowed error: `cuda_mem_free` ignored a failed `cudaMemGetInfo`.
- **The fix**: sticky error flag set only inside the already-taken `CUDA_CHECK`/`CUBLAS_CHECK` error
  branch + `cuda_last_error()` export (`cuda/tensor_ops_cuda.cu`); explicit NULL from `cuda_malloc`
  + honest `cuda_mem_free`; `MemoryError` in `VRAMPool.malloc` raised BEFORE pool bookkeeping
  (`gpu_array.py`); one poll of `cuda_last_error()` in `GpuOps.sync()` (called exactly once/step).
- **Cost, measured 2026-09-21** (paired ABBA A/B, 4 runs per arm, steps 26-50): Small B=4 **+0.028 ms (+0.10%)**, 95% CI [-0.017, +0.074]; Small
  B=16 **+0.050 ms (+0.06%)**, 95% CI [-0.011, +0.111] — both CIs span zero, the point estimate is
  5-19x below run-to-run noise. VRAM identical both arms. Zero false positives across 438 healthy
  steps / 10 runs (a healthy run never raises at sync). `tests/test_oom_fails_loud.py` proven
  non-vacuous: it FAILS on a purpose-built pre-fix `.so` with the exact bug signature and PASSES on
  the fixed one.
- **Rejected alternatives**: per-launch
  `cudaGetLastError()` — 0.3-0.9 ms/step (0.4-1.1%) and only catches launch errors, not async
  execution faults; per-launch `cudaStreamSynchronize()` — 1.5-2.5x regression, forbidden (destroys
  the single-stream CPU/GPU overlap this framework relies on); `abort()` inside `CUDA_CHECK` —
  hostile across ~190 call sites including `GpuArray.__del__` (GC) and interpreter-shutdown paths.

---

## Training Stability Fixes

### GPT-2 Residual Scaling (Critical for Medium/Large)
- `W_o` and `W2` (output projections) initialized with `std = 0.02 / sqrt(2 * n_layers)`
- GPT-2 paper prescription — prevents residual stream magnitude from growing with depth
- Without this: Medium diverges at ~step 1700, Large diverges almost immediately

### Gradient Skip (Post-Warmup)
- `--grad_skip 10.0`: if `grad_norm > 10` AND `step > warmup_steps`, skip optimizer step
- Prevents bad batches from corrupting Adam's momentum/variance state
- Only zeroes gradients (no parameter update), training continues normally next step

### Learning Rate
- Small: LR=3e-4 (stable)
- Medium: LR=1e-4 (3e-4 too aggressive — gradients 8-14× over 200 steps)
- Large: LR=1e-4 or lower

---

## Performance Settings Summary

| Setting | Default | Effect | When to Change |
|---------|---------|--------|----------------|
| `_fp16_matmul` | **True** | FP16 tensor-core matmuls | Never (always on) |
| `USE_FP16_ACTIVATIONS` | **True** | FP16 LayerNorm output, skip input cast | Never |
| `USE_CUBLAS_ATTENTION` | **False** | WMMA flash attention | True only for debugging |
| `FP16_CACHE` | **False** | FP16 activation caching | True for Large (719M+) |
| `--recompute` | **False** | Recompute FFN activations in backward | When VRAM-limited, want larger B |
| `--bf16_mv` | **False** | BF16 Adam moments (stochastic rounding) | To free 4 bytes per parameter of VRAM. Verified on Small and Medium (0.9-2.8% faster); Large not measured |

### CLI flags for training:
```bash
# GPT-2 Small (best throughput)
python training/train_gpt2_gpu.py --d_model 768 --n_heads 12 --n_layers 12 \
    --batch_size 32 --learning_rate 3e-4

# GPT-2 Medium
python training/train_gpt2_gpu.py --d_model 1024 --n_heads 16 --n_layers 24 \
    --batch_size 8 --learning_rate 1e-4 --warmup_steps 500 --grad_skip 10.0

# GPT-2 Medium (max batch with recompute)
python training/train_gpt2_gpu.py --d_model 1024 --n_heads 16 --n_layers 24 \
    --batch_size 24 --learning_rate 1e-4 --warmup_steps 500 --grad_skip 10.0 \
    --recompute

# GPT-2 Large (enable FP16 cache for VRAM — B=14 fits in 24GB)
python training/train_gpt2_gpu.py --d_model 1280 --n_heads 20 --n_layers 36 \
    --batch_size 14 --learning_rate 1e-4 --warmup_steps 500 --grad_skip 10.0 \
    --fp16_cache

# GPT-2 Large (max batch with recompute + FP16 cache)
python training/train_gpt2_gpu.py --d_model 1280 --n_heads 20 --n_layers 36 \
    --batch_size 16 --learning_rate 1e-4 --warmup_steps 500 --grad_skip 10.0 \
    --fp16_cache --recompute
```

---

## How close to the hardware limit

Counting about 6 floating-point operations per parameter per token for a training step, plus the
attention term, Small at B=40 (59.4K tok/s) performs roughly 32 TFLOPS of useful arithmetic. The
RTX 3090's nominal FP16 tensor-core peak is 142 TFLOPS, so that is about 22% of nominal peak.

What was tried and did not help:
- Hand-written matmul kernels (kernel fusion, shared-memory tiling, register blocking): no
  improvement over cuBLAS.
- A Triton matmul backend: +1-2% at best. It is not included in this release.
- CUTLASS matmuls: the raw kernels were 15-38% faster on some shapes, but the FP32→FP16 input
  cast they need cancelled the gain end to end. The sources are in `cuda/` and are optional.

At B=4 S=256 the step is dominated by per-launch overhead, not arithmetic, and about 27-28 ms/step
is the practical floor for this design.

---

## Optimization History (Chronological)

| Phase | Optimization | Speedup | tok/s |
|-------|-------------|---------|-------|
| Baseline | Pure Python | 1× | ~10 |
| Phase 2 | ctypes OpenBLAS | ~100× | ~1,000 |
| Phase 3 | NumPy (vectorized ops) | ~500× | ~5,000 |
| Phase 4 | C extension + OpenMP | ~1,000× | ~10,000 |
| Phase 5 | CUDA GPU (all ops) | ~2,000× | ~20,000 |
| 6.1 | FP16 tensor-core matmuls | +40% | ~28,000 |
| 6.2 | WMMA flash attention | +15% | ~32,000 |
| 6.3 | Fused optimizer (2 kernels) | +10% | ~35,000 |
| 6.4 | FP16 activations | +8% | ~38,000 |
| 6.5 | Kernel fusion (bias+GELU, split+QKV) | +5% | ~40,000 |
| 6.6 | VRAMPool 1MB granularity | +VRAM | — |
| 6.7 | FP16 cache + fused bias+split+QKV | +VRAM | — |
| 6.8 | FFN fullcache + WMMA FP16 QKV backward | -8%→-5% overhead | — |
| **Peak** | **B=40 S=256** | **~5,940×** | **59,398** |
