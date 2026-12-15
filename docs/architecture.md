# Architecture

This document explains how the trainer is put together: which file does what, what happens in one training step, how GPU memory and precision are handled, and what you have to write to change the model. For measured numbers and the reasoning behind each optimization, see [optimisation.md](optimisation.md).

## The idea in one paragraph

A training step is a fixed sequence of GPU kernel launches driven from Python. Python holds no tensor data: it holds device pointers and shapes, and calls C functions in one shared library through `ctypes`. Every layer has a `forward` that saves what its `backward` will need, and a hand-written `backward` that adds into preallocated gradient buffers. There is no autograd graph. The optimizer then updates every parameter in two kernel launches.

## Layers of the system

```
 training/train_gpt2_gpu.py     training loop: data, LR schedule, loss, logging, checkpoints
            │
 model/gpt_gpu.py               GPTGpu and its layers: forward(), backward(), parameters()
 training/optimizer_gpu.py      FusedAdamWGpu: gradient norm + clip + AdamW + zero grads
            │
 gpu_array.py                   GpuArray (pointer + shape), VRAMPool, GpuOps (`gpu.*` functions)
            │  ctypes
 cuda/tensor_ops_cuda.so        built from cuda/tensor_ops_cuda.cu
            │
 cuBLAS / cuBLASLt (matmuls)    custom CUDA kernels (everything else)
```

| File | Role |
|---|---|
| `training/train_gpt2_gpu.py` | Command-line trainer. Loads data, builds the model, runs the loop, evaluates, saves checkpoints |
| `model/gpt_gpu.py` | `GPTGpu`, `GpuTransformerBlock`, `GpuMultiHeadAttention`, `GpuFeedForward`, `GpuLayerNorm`, `GpuEmbedding` |
| `training/optimizer_gpu.py` | `FusedAdamWGpu` (used by the trainer), plus `AdamWGpu` (one launch per parameter) and `PipelinedAdamWGpu` (experimental, see [Known limits](#known-limits)) |
| `training/scheduler.py` | Linear warmup, then cosine decay to 10% of the base learning rate |
| `gpu_array.py` | `GpuArray`, `GpuArrayFP16`, `GpuArrayBF16`, the `VRAMPool` allocator and the `gpu` operation table |
| `cuda/tensor_ops_cuda.cu` | The training kernels and their C entry points: about 7,400 lines, 69 kernels |
| `model/save_load_gpu.py` | `.npz` checkpoints |
| `tokenizer/bpe.py`, `tokenizer/bpe_fast.c` | BPE tokenizer and its C fast path |
| `data/dataset.py`, `data/streaming_dataset.py` | In-memory and streaming data loaders |

## The model

`GPTGpu` is a decoder-only, pre-norm transformer:

```
tokens ─► token embedding + learned positional embedding ─► dropout
       ─► N × [ x + Attention(LayerNorm(x)),  then  x + FFN(LayerNorm(x)) ]
       ─► LayerNorm ─► logits = x · token_embeddingᵀ + bias
```

| Model | `d_model` | heads | layers | `d_ff` | Parameters (V=8192, S=256) |
|---|---|---|---|---|---|
| Small | 768 | 12 | 12 | 3072 | 91.6M |
| Medium | 1024 | 16 | 24 | 4096 | 311M |
| Large | 1280 | 20 | 36 | 5120 | 719M |

Details that differ from a textbook description:

- **Weight tying.** The output projection reuses the token embedding matrix, so that matrix receives gradient from both ends.
- **Packed QKV.** Attention uses one `(D, 3D)` projection for queries, keys and values, not three matrices.
- **GELU** is the tanh approximation.
- **Initialization.** The two matrices that write into the residual stream (`W_o` in attention, `W2` in the FFN) are scaled by `1/sqrt(2·n_layers)`. Without this, Medium and Large diverge.
- **Dropout.** `--dropout p` is applied to the embedding output and at two places in every FFN (after GELU and after the second matmul). Attention dropout is not implemented. With FFN dropout on, the FFN uses separate kernels instead of the fused ones; the published benchmark numbers use embedding dropout only.
- **Head size.** The flash-attention kernel is written for 64-dimensional heads, so `d_model / n_heads` must be exactly 64. All three sizes satisfy this. Any other head size produces NaN losses; the trainer refuses to start instead.

## One training step

```
1. batch            Python lists of token ids are flattened into array.array('i') and copied to the GPU
2. forward          model.forward(...) returns logits (B, S, V); each layer keeps its cache
3. loss             gpu.cross_entropy(...) returns the scalar loss and d(loss)/d(logits)
4. backward         model.backward(grad) walks the layers in reverse, adding into the gradient buffers
5. optimizer.step   kernel 1: global gradient norm
                    kernel 2: clip, AdamW update, zero the gradients, refresh the FP16 weight copies
6. gpu.sync()       wait for the GPU once, and raise if any CUDA call failed during the step
```

Two things follow from this design:

- **Only two values come back to the CPU per step:** the loss and the gradient norm. Everything else stays on the device.
- **Kernel launches are asynchronous.** Python queues work on one CUDA stream and keeps going. The only place the trainer waits is `gpu.sync()` at the end of the step, which is also where a failed CUDA call (for example, out of memory) is turned into a Python exception.

With `--grad_skip N`, step 5 becomes: compute the norm, and if it exceeds `N` after warmup, zero the gradients without updating. With `--accum_steps K`, steps 1 to 4 run `K` times before step 5.

## Forward and backward inside a layer

Every layer follows the same contract:

- `parameters()` returns a list of `(weight, gradient)` pairs of `GpuArray`s.
- `forward(...)` computes the output and stores in `self._cache` exactly the tensors `backward` needs.
- `backward(grad_out)` computes the input gradient, **adds** parameter gradients into the gradient buffers (the `*_acc` operations), frees the cached tensors and clears the cache.

Gradients are accumulated, never assigned, because the optimizer kernel zeroes them at the end of each step. That is also what makes gradient accumulation across micro-batches work without extra code.

A transformer block does not add its FFN output to the residual itself. It returns `(ffn_out, x1)` and the next block's first operation is one kernel that does "add residual, LayerNorm, and also write an FP16 copy". The last block's pair is added by `GPTGpu.forward`.

## Memory

`GpuArray` is a small Python object: a device pointer, a shape, and an ownership flag.

- **`VRAMPool`.** All allocations go through a free-list keyed by size bucket (powers of two up to 1 MB, then 1 MB steps). After the first few steps every request is served from the pool, so the training loop makes no `cudaMalloc` or `cudaFree` calls. Memory returns to the pool, not to the driver, so other processes will see the VRAM as in use.
- **Explicit frees.** Activations are freed by the layer that cached them, as soon as its backward pass is done. The code does not rely on Python garbage collection for large buffers.
- **Views.** `reshape` returns a view that does not own memory and holds a reference to the owning array. Code that needs to free a possibly-reshaped tensor frees `(x._parent or x)`.
- **Out of memory** raises `MemoryError` with the requested size and the free VRAM, and names the options: a smaller batch, `--recompute`, or freeing another process.

Two options trade speed for memory: `--recompute` drops the FFN activations after the forward pass and recomputes them in backward, and `--fp16_cache` stores cached activations as FP16.

## Precision

The trainer is mixed-precision by construction, not through a wrapper:

| What | Format |
|---|---|
| Master weights, gradients, Adam moments | FP32 (moments optionally BF16 with `--bf16_mv`) |
| Matmul inputs | FP16, so the multiply runs on tensor cores |
| Matmul accumulation and outputs | FP32 |
| Weight copies used by matmuls | FP16 "shadow" copies, rewritten by the optimizer kernel after each update |
| LayerNorm output | Written as both FP32 (for backward) and FP16 (for the next matmul) |

There is no loss scaling: gradients are computed and stored in FP32, so they do not underflow the way FP16 gradients do. If you load weights by hand, call `model.update_fp16_weights()` afterwards; `load_checkpoint` does this for you.

## Attention

The default path is a flash-attention kernel written with tensor-core (`nvcuda::wmma`) intrinsics. It processes queries and keys in tiles and never stores the `S × S` attention matrix, so its memory use grows linearly with sequence length. Forward saves the per-row normalization terms it needs; backward recomputes the tiles.

Setting `USE_CUBLAS_ATTENTION = True` in `model/gpt_gpu.py` selects an alternative path that builds the full attention matrix with cuBLAS. It exists for debugging and comparison.

## Data

- **In-memory mode (default).** Every `.txt` file over 0.1 MB in `--data_dir` is concatenated (files with `_val` or `_test` in the name are skipped), tokenized, and split 90/10 into training and validation by position. Sequences are consecutive, non-overlapping windows of `--max_seq_len` tokens; the training windows are shuffled each epoch.
- **Streaming mode (`--token_file`).** Reads a binary token file in chunks, so memory use does not depend on corpus size. The format is an 8-byte little-endian token count followed by one little-endian `uint32` per token.
- **Sequence packing.** If the token file contains end-of-document tokens (id 3), several short documents are packed into each sequence and a per-position document id is passed to attention, which then blocks attention across documents.

Evaluation runs every `--eval_interval` steps on at most 20 validation batches.

## Tokenizer

A byte-pair-encoding tokenizer trained on the corpus, with four special tokens: `<PAD>` (0), `<UNK>` (1), `<BOS>` (2), `<EOS>` (3). Training and encoding use `tokenizer/bpe_fast.so` when it has been built and fall back to pure Python otherwise. The trainer saves it as `tokenizer.json` in the checkpoint directory and reuses it on later runs; delete that file to retrain it.

## Checkpoints

A checkpoint is a NumPy `.npz` file containing:

- `param_0 … param_N`: the weights, in `model.parameters()` order, as FP32;
- `config`: the model configuration as JSON bytes;
- `step`, and the optimizer state (`optimizer_t`, `optimizer_m_i`, `optimizer_v_i`).

The trainer writes `best.npz` when validation loss improves, `step_<n>.npz` every `--save_interval` steps (except on steps that are also evaluation steps), and `final.npz` at the end. Because parameters are stored by position, a checkpoint can only be loaded into a model built with the same configuration. `scripts/generate_gpu.py` reads the configuration from the file and does this for you.

When resuming, pass the same `--max_iters` you want the whole run to have: the cosine schedule is computed from the total step count, not from the resume point.

## Changing the model

Because there is no autograd, a change to the model has three parts:

1. **Forward.** Write it with existing `gpu.*` operations where possible (`gpu_array.py`, class `GpuOps`). Save what backward needs in `self._cache`.
2. **Backward.** Derive the gradients by hand. Accumulate parameter gradients with the `*_acc` operations, free everything you cached, and return the input gradient.
3. **Registration.** Return the new `(weight, gradient)` pairs from `parameters()`. If a weight is used in an FP16 matmul, keep an FP16 copy and add it to `fp16_weight_map()` and `update_fp16_weights()` at the matching position, so the optimizer refreshes it.

If you need an operation that does not exist, add a kernel and a C entry point in `cuda/tensor_ops_cuda.cu`, declare its argument types in `gpu_array.py`, and wrap it in `GpuOps`. Check new gradients against a NumPy reference the way `tests/test_cuda.py` does, then run `tests/test_train_smoke.py`.

## Other code in the repository

These are earlier stages of the project and standalone tools. The GPU trainer does not depend on them.

| Path | What it is |
|---|---|
| `model/gpt.py` and the other `model/*.py` layers, `training/train.py` | A NumPy reference implementation of the same model, useful for reading the math. Checkpoints are JSON |
| `training/train_gpt2.py`, `tensor_ops.py`, `cuda/tensor_ops_c.c` | An earlier trainer that calls C or CUDA one operation at a time, copying data between CPU and GPU. Much slower than the GPU trainer |
| `training/lr_finder.py` | Learning-rate range test for the GPU model |
| `precision/` and `cuda/tensor_ops_precision.cu` | A library of number formats (INT4 to FP128) with quantize and dequantize kernels |
| `blas_ops.py` | A `ctypes` wrapper for a system OpenBLAS |
| `cuda/cutlass_gemm.cu`, `cuda/cutlass_ln_gemm.cu` | Optional CUTLASS matmul kernels with fused epilogues. Not used by default |
| `data/db_loader.py`, `scripts/prepare_data.py` | Loading text from a separate database project, located through the `UDB_PATH` environment variable |

## Known limits

- **One GPU, one process.** There is no multi-GPU or distributed training.
- **Tested on one card.** All measurements are from an RTX 3090 (Ampere, `sm_86`). The kernels need FP16 tensor cores.
- **Fixed architecture.** GPT-2-style decoder with 64-dimensional heads (`d_model = 64 × n_heads`). Anything else is new forward and backward code.
- **Module-level switches.** `_fp16_matmul`, `USE_FP16_ACTIVATIONS`, `USE_CUBLAS_ATTENTION` and `FP16_CACHE` are global variables, so two differently configured models cannot share one process.
- **Runs are not bit-reproducible**, even with `--seed`. Several reductions on the GPU use atomic adds, whose order varies between runs. `--seed` fixes the weight initialization and the data order.
- **`PipelinedAdamWGpu`** and the matching `forward_overlapped` / `backward_pipelined` methods are an unfinished experiment in overlapping the optimizer with the next forward pass. The trainer does not use them and `forward_overlapped` does not work with the current block interface.
- **`--fp16_mv`** (FP16 Adam moments) is kept only to reproduce a negative result: the second moment underflows and training can diverge. Use `--bf16_mv`.
