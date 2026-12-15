# Core Concepts

[Home](index.md) · Previous: [Getting Started](Getting-Started.md) · Next: [Training Guide](Training-Guide.md)

## The idea in one paragraph

A training step is a fixed sequence of GPU kernel launches driven from Python. Python holds no tensor data. It holds device pointers and shapes, and calls C functions in one shared library through `ctypes`. Every layer has a `forward` that saves what its `backward` will need, and a hand-written `backward`. There is no autograd graph.

## Layers of the system

```text
 training/train_gpt2_gpu.py     training loop: data, LR schedule, loss, logging, checkpoints
            │
 model/gpt_gpu.py               GPTGpu and its layers: forward(), backward(), parameters()
 training/optimizer_gpu.py      FusedAdamWGpu: gradient norm + clip + AdamW + zero grads
            │
 gpu_array.py                   GpuArray (pointer + shape), VRAMPool, GpuOps (the gpu.* functions)
            │  ctypes
 cuda/tensor_ops_cuda.so        built from cuda/tensor_ops_cuda.cu
            │
 cuBLAS / cuBLASLt (matmuls)    custom CUDA kernels (everything else)
```

Each layer only talks to the one below it. The trainer never calls a kernel directly, and the kernels know nothing about transformers.

## Words used in this wiki

| Word | Meaning |
|---|---|
| Kernel | A function that runs on the GPU. The training library has 69 of them |
| Launch | One call that starts a kernel. Launches are queued; Python does not wait for them |
| `GpuArray` | A small Python object: a device pointer, a shape and an ownership flag. The numbers stay on the GPU |
| VRAM pool | The allocator that recycles GPU buffers, so the training loop never asks the driver for memory |
| Cache | What a layer's `forward` keeps for its `backward` |
| Shadow copy | An FP16 copy of a weight, used as a matmul input. The optimizer rewrites it after each update |
| B, S, V, D | Batch size, sequence length, vocabulary size, `d_model` |

## One training step

```text
1. batch            token ids are flattened and copied to the GPU
2. forward          model.forward(...) returns logits (B, S, V); each layer keeps its cache
3. loss             gpu.cross_entropy(...) returns the loss and d(loss)/d(logits)
4. backward         model.backward(grad) walks the layers in reverse, adding into the gradient buffers
5. optimizer.step   kernel 1: global gradient norm
                    kernel 2: clip, AdamW update, zero the gradients, refresh the FP16 shadow copies
6. gpu.sync()       wait for the GPU once, and raise if any CUDA call failed during the step
```

Two things follow from this design:

- **Only two numbers come back to the CPU per step:** the loss and the gradient norm.
- **The trainer waits for the GPU in one place,** `gpu.sync()`. That is also where a failed CUDA call, such as running out of memory, becomes a Python exception.

## No autograd

In PyTorch you write the forward pass and the library derives the backward pass. Here both are written by hand, for every layer. This keeps the step short and predictable, and it means every gradient in the code can be read.

The cost: a new kind of layer needs a new backward pass, and often a new kernel. [Model Architecture](Model-Architecture.md#changing-the-model) shows the steps.

## Mixed precision by construction

Weights, gradients and optimizer state are FP32. Matmul inputs are FP16, so the multiply runs on tensor cores, and the result is accumulated in FP32. There is no loss scaling, because gradients are never stored in FP16. More in [Memory and Precision](Memory-and-Precision.md).

## The source tree

| Path | Contents |
|---|---|
| `training/` | `train_gpt2_gpu.py` (the trainer), the fused AdamW optimizer, the scheduler, the LR finder |
| `model/` | `gpt_gpu.py` (the GPU model), `save_load_gpu.py` (checkpoints), a NumPy reference model |
| `gpu_array.py` | GPU arrays, the VRAM pool and the `ctypes` bindings to the kernels |
| `cuda/` | Kernel sources. `tensor_ops_cuda.cu` holds the training kernels |
| `tokenizer/` | The BPE tokenizer and its C fast path |
| `data/` | Dataset loaders: in-memory and streaming. Downloaded text also lands here |
| `scripts/` | Dataset download and text generation |
| `tests/`, `benchmarks/` | Test scripts, and the benchmark behind the PyTorch comparison |
| `docs/` | This wiki and two deep dives |

The repository also holds earlier stages of the project: a NumPy reference model (`model/gpt.py`, `training/train.py`), an earlier one-operation-at-a-time trainer (`training/train_gpt2.py`), and a number-format library (`precision/`). The GPU trainer does not depend on them. The NumPy model is useful for reading the math.

## Where next

- [Training Guide](Training-Guide.md) for the options you will use most.
- [Architecture](../architecture.md) for the full description of the design.
