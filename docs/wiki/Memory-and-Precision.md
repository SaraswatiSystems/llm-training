# Memory and Precision

[Home](index.md) · Previous: [Model Architecture](Model-Architecture.md) · Next: [Python API](Python-API.md)

## Where the VRAM goes

| Use | Size |
|---|---|
| Weights, gradients, two Adam moments | 4 FP32 arrays: 16 bytes per parameter |
| FP16 shadow copies of the matmul weights | About 2 bytes per parameter |
| Activations cached for backward | Grows with `batch_size × max_seq_len × n_layers` |

The first two are fixed by the model. The third is the one you control with the batch size. For Small at batch 4 the whole run uses about 2.7 GB; at batch 40, 11.2 GB.

## The VRAM pool

Every allocation goes through `VRAMPool`, a free-list keyed by size. Small requests are rounded up to a power of two; requests above 1 MB are rounded up to the next 1 MB. A freed buffer goes back to the list and is handed out again.

After the first few steps every request is served from the pool. The training loop then makes no `cudaMalloc` or `cudaFree` calls.

Two consequences:

- **Other programs see the VRAM as full.** Memory returns to the pool, not to the driver. `nvidia-smi` shows the high-water mark of the run.
- **Large buffers are freed explicitly.** Each layer frees its cache as soon as its backward pass is done. The code does not wait for Python's garbage collector.

## Running out of memory

An allocation that fails raises `MemoryError: cudaMalloc(...) failed`, with the requested size and the free VRAM. The run stops; it does not continue on bad data.

Your options, in the order to try them:

1. Lower `--batch_size`. Add `--accum_steps` to keep the effective batch.
2. Add `--recompute`.
3. For Large, add `--fp16_cache`.
4. Stop other programs that use the GPU.

## Options that trade speed for memory

| Option | What it does | Cost | Use it when |
|---|---|---|---|
| `--recompute` | Drops the feed-forward activations after forward and recomputes them in backward | About 15-20% slower | VRAM limits your batch size |
| `--fp16_cache` | Stores cached activations as FP16 | About 5% slower at the same batch on Large; hurts Small | Training Large |
| `--bf16_mv` | Stores both Adam moments as BF16 | None measured; 0.9-2.8% faster on Small and Medium | You want 4 bytes per parameter back |

The options combine. On a 24 GB card:

| Model | Largest batch measured, defaults | With options |
|---|---|---|
| Small | 80 | 112 with `--recompute` |
| Medium | 16 | 28 with `--recompute` |
| Large | 8 | 14 with `--fp16_cache`; 16 with `--fp16_cache --recompute` |

`--bf16_mv` matched FP32 over 300 steps on Small, Medium and Large, and saves 2.9 GB on Large. It has had no long run since the 1.0.1 gradient fixes, and the released models did not use it.

## Precision

The trainer is mixed-precision by construction:

| What | Format |
|---|---|
| Master weights, gradients, Adam moments | FP32 |
| Matmul inputs | FP16, so the multiply runs on tensor cores |
| Matmul accumulation and outputs | FP32 |
| Weight copies used by matmuls | FP16 shadow copies, rewritten by the optimizer after each update |
| LayerNorm output | Written as FP32 for backward and as FP16 for the next matmul |

There is no loss scaling. Gradients are computed and stored in FP32, so they do not underflow the way FP16 gradients do.

### Why BF16 moments work and FP16 moments do not

Adam's second moment is a running average of squared gradients, with typical values around 1e-11. FP16 cannot represent a number that small: it becomes zero, the update divides by almost nothing, and training diverges. That is `--fp16_mv`, kept only so the result can be reproduced.

BF16 keeps the exponent range of FP32 and gives up precision instead. The kernel rounds each stored value up or down at random, in proportion, so the stored value is right on average. That is `--bf16_mv`. Checkpoints still store the moments as FP32, so a checkpoint is the same with or without the option.

## Switches in the source

Three settings are module-level variables, not command-line options. The trainer sets them for you.

| Setting | Where | Value | Meaning |
|---|---|---|---|
| `_fp16_matmul` | `gpu_array.py` | on | FP16 tensor-core matmuls |
| `USE_FP16_ACTIVATIONS` | `model/gpt_gpu.py` | on | LayerNorm writes FP16, saving a cast |
| `USE_CUBLAS_ATTENTION` | `model/gpt_gpu.py` | off | Off selects the flash-attention kernel |

Because they are global, two differently configured models cannot share one process.

## Where next

- [Performance](Performance.md) for the speed and VRAM of each batch size.
- [Optimisation](../optimisation.md) for the measurement behind each number on this page.
