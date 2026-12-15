# Performance

[Home](index.md) · Previous: [Python API](Python-API.md) · Next: [Tests and Troubleshooting](Tests-and-Troubleshooting.md)

All numbers on this page were measured on one RTX 3090. They are full training steps: forward, loss, backward, gradient clipping and the AdamW update. Sequence length is 256 unless stated.

## Speed by model and batch size

| Model | Batch | ms/step | Tokens/s | VRAM used |
|---|---|---|---|---|
| Small (91.6M) | 4 | 27 | 37,596 | 2.7 GB |
| Small | 16 | 76 | 53,684 | 5.4 GB |
| Small | **40** | **172** | **59,398** | 11.2 GB |
| Medium (311M) | 8 | 129 | 15,866 | 9.8 GB |
| Medium | **16** | **230** | **17,833** | 14.4 GB |
| Large (719M) | 8 | 284 | 7,200 | 18.4 GB |
| Large, `--fp16_cache` | **14** | **471** | **7,616** | 24.0 GB |

How to read it:

- **Larger batches give more tokens per second,** up to a point. Small gains little after batch 40.
- **At batch 4 the step is mostly launch overhead,** not arithmetic. About 27-28 ms per step is the practical floor for this design.

The tables for every batch size, with and without `--recompute`, are in [Optimisation](../optimisation.md).

## Compared with PyTorch

Same model, same GPU, same shapes, same dropout placement, measured on 2026-09-27 with `benchmarks/benchmark_fair_e2e.py`. Times are milliseconds per step.

| Configuration | This trainer | PyTorch FP32 | PyTorch AMP | `torch.compile` + AMP | Speed relative to AMP |
|---|---|---|---|---|---|
| Small, B=4, S=256 | 27.1 | 56.3 | 27.1 | 27.9 | **1.00x** |
| Small, B=8, S=512 | 82.6 | 202.6 | 64.5 | 60.4 | **0.78x** |
| Small, B=16, S=256 | 78.0 | 169.9 | 63.5 | 58.1 | **0.81x** |
| Small, B=40, S=256 | 171.3 | 382.9 | 133.9 | 121.7 | **0.78x** |
| Medium, B=8, S=256 | 127.9 | 293.8 | 120.9 | 111.9 | **0.95x** |

The honest summary:

- This trainer **matches PyTorch mixed-precision training at batch 4**.
- It is **5-22% slower than PyTorch AMP** and 12-29% slower than `torch.compile` at larger batches.
- It is 2.1-2.45 times faster than PyTorch in plain FP32, but that compares an FP16 path with an FP32 path. It is not a like-for-like result, so do not read it as "2x faster than PyTorch".

PyTorch AMP here means autocast to FP16, a gradient scaler, scaled-dot-product attention and fused AdamW.

## Reproduce it

One configuration, this trainer only, no PyTorch needed:

```bash
python benchmarks/benchmark_fair_e2e.py --configs small:4:256 --backends ours --reps 2
```

On an RTX 3090 this should print about 27-28 ms per step.

The full sweep, including the PyTorch columns (needs `torch`):

```bash
python benchmarks/benchmark_fair_e2e.py
```

A configuration is written `model:batch:sequence`, for example `medium:8:256`. Each measurement runs in its own process, with 15 warm-up steps and 40 timed steps, and reports the median.

## Measuring your own changes

- **Discard the first 25 steps or so.** The card's clocks ramp up until about step 20. A window that discards only 5 steps is still on the ramp.
- **Keep the GPU to yourself.** Another process on the card changes the numbers by several percent.
- **Compare medians of several runs.** Run-to-run noise is larger than many real effects. A change of under 1% needs paired runs to be believed.
- **Check VRAM as well as time.** Many of the options trade one for the other.

## What makes it fast

In order of size of effect:

| Technique | What it does |
|---|---|
| FP16 tensor-core matmuls | Matmul inputs in FP16, accumulation in FP32 |
| Flash attention on tensor cores | Never stores the `S × S` attention matrix |
| Fused optimizer | The whole AdamW step in two kernel launches |
| FP16 activations | LayerNorm writes the FP16 input of the next matmul directly |
| Fused element-wise kernels | Bias and GELU in one kernel; bias, split and transpose of QKV in one kernel |
| VRAM pool | No driver allocations in the training loop |
| One CUDA stream, one sync per step | Python queues work and does not wait |

Each of these is explained, with its measurement, in [Optimisation](../optimisation.md).

## What was tried and did not help

- Hand-written matmul kernels: no improvement over cuBLAS.
- A Triton matmul backend: 1-2% at best. It is not in this release.
- CUTLASS matmuls: faster on some shapes in isolation, but the input cast they need cancelled the gain. The sources are in `cuda/` and are optional.

## How close to the hardware limit

Small at batch 40 performs roughly 32 TFLOPS of useful arithmetic. The nominal FP16 tensor-core peak of the RTX 3090 is 142 TFLOPS, so that is about 22% of nominal peak.

## Where next

- [Tests and Troubleshooting](Tests-and-Troubleshooting.md).
