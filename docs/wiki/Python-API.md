# Python API

[Home](index.md) · Previous: [Memory and Precision](Memory-and-Precision.md) · Next: [Performance](Performance.md)

You can use the pieces of the trainer from your own script. Start Python from the repository root, so that `import gpu_array` works. Importing `gpu_array` loads `cuda/tensor_ops_cuda.so`, so the kernels must be built first.

## GPU arrays

A `GpuArray` is a float32 array that lives on the GPU. The Python object holds a pointer and a shape.

```python
import numpy as np
from gpu_array import GpuArray, gpu, gpu_mem_info

a = np.ones((64, 128), dtype=np.float32)

ga = GpuArray.from_numpy(a)        # copy CPU -> GPU
z = GpuArray.zeros((64, 128))      # allocate on the GPU, filled with zeros
c = ga.clone()                     # a second copy on the GPU

print(ga.shape, ga.size, ga.nbytes)
# (64, 128) 8192 32768

back = ga.to_numpy(np.float32)     # copy GPU -> CPU
print(back.sum())
# 8192.0

free_gb, total_gb = gpu_mem_info()
```

| Call | Result |
|---|---|
| `GpuArray.from_numpy(arr)` | A float32 copy of `arr` on the GPU |
| `GpuArray.zeros(shape)`, `GpuArray.empty(shape)` | A new array, zeroed or uninitialized |
| `GpuArray.from_numpy_int32(arr)` | An int32 array, used for token ids |
| `x.to_numpy(np.float32)` | A NumPy copy. Without the argument it returns float64 |
| `x.clone()`, `x.zero_()`, `x.copy_from(other)` | Copy, clear, overwrite |
| `x.reshape(...)` | A view on the same memory |
| `x.free()` | Return the memory to the pool |

### Freeing memory

Free large arrays yourself when you are done with them: `x.free()`. Do not rely on the garbage collector inside a loop.

`reshape` returns a view. The view does not own the memory, and freeing it does nothing. To free an array that may be a view, free its owner:

```python
(x._parent or x).free()
```

## Operations

`gpu` is a table of operations. Each takes and returns `GpuArray`s.

```python
rng = np.random.default_rng(0)
a = rng.standard_normal((64, 128)).astype(np.float32)
b = rng.standard_normal((128, 32)).astype(np.float32)

ga, gb = GpuArray.from_numpy(a), GpuArray.from_numpy(b)
gc = gpu.matmul(ga, gb)
gpu.sync()

c = gc.to_numpy(np.float32)
print(gc.shape, float(np.abs(c - a @ b).max()))
# (64, 32) 0.012343406677246094
```

Two things to notice:

- **The result differs from NumPy by about 0.01.** Matmul inputs are rounded to FP16 so the multiply can run on tensor cores. This is the intended behaviour, not an error.
- **`gpu.sync()` waits for the GPU** and raises `RuntimeError` if any CUDA call failed since the last sync. Launches are queued, so a failure can surface later than the call that caused it. Call `gpu.sync()` once per step in your own loops.

The full list of operations is the class `GpuOps` in `gpu_array.py`. Most are building blocks of the model: `matmul`, `add`, `add_`, `scale`, `gelu`, `layer_norm_forward`, `cross_entropy`, and the fused kernels.

## The model

```python
from model.gpt_gpu import GPTGpu

model = GPTGpu(vocab_size=512, d_model=256, n_heads=4, n_layers=2,
               d_ff=1024, max_seq_len=64, dropout=0.0)
print(f"{model.count_parameters():,}")
# 1,728,000
```

`GPTGpu.from_config(config)` builds the same thing from a dict with these keys, which is how checkpoints are loaded.

| Call | Result |
|---|---|
| `model.forward(x, training=False)` | Logits, a `GpuArray` of shape `(B, S, V)`. `x` is a NumPy integer array of shape `(B, S)` |
| `model.backward(grad_logits)` | Adds gradients into the gradient buffers |
| `model.parameters()` | A list of `(weight, gradient)` pairs |
| `model.count_parameters()` | The number of weights |
| `model.fp16_weight_map()` | The FP16 shadow copies, for the optimizer |
| `model.update_fp16_weights()` | Refresh the shadow copies after you change weights by hand |

`training=True` turns dropout on.

## A complete training step

```python
import numpy as np
from gpu_array import GpuArray, gpu
from model.gpt_gpu import GPTGpu
from training.optimizer_gpu import FusedAdamWGpu

V, D, H, L, S, B = 512, 256, 4, 2, 64, 8
model = GPTGpu(V, D, H, L, 4 * D, S, dropout=0.0)
opt = FusedAdamWGpu(model.parameters(), lr=3e-3, weight_decay=0.0, max_norm=1.0,
                    fp16_weights=model.fp16_weight_map())

x = np.random.default_rng(0).integers(0, V, size=(B, S))
y = (x + 1) % V                                   # the target: each token plus one

logits = model.forward(x, training=False)                         # 1. forward
targets = GpuArray.from_numpy_int32(y.ravel().astype(np.int32))
loss, grad = gpu.cross_entropy(logits.reshape(B * S, V), targets) # 2. loss
targets.free()
model.backward(grad.reshape(B, S, V))                             # 3. backward
(grad._parent or grad).free()
grad_norm = opt.step()                                            # 4. update
gpu.sync()                                                        # 5. wait and check
logits.free()

print(float(loss), grad_norm)
```

- `gpu.cross_entropy` takes logits of shape `(B × S, V)` and int32 targets of length `B × S`. It returns the mean loss and the gradient with respect to the logits.
- `opt.step()` clips to `max_norm`, applies AdamW, zeroes the gradients and refreshes the shadow copies. It returns the gradient norm before clipping.
- Always pass `fp16_weights=model.fp16_weight_map()`. Without it the optimizer does not refresh the FP16 copies that the matmuls read, so the forward pass keeps using the old weights.

[Lab 9](Practice-Labs.md#lab-9-a-training-loop-by-hand) turns this step into a loop.

## Scheduler

```python
from training.scheduler import CosineWarmupScheduler

sched = CosineWarmupScheduler(base_lr=3e-4, warmup_steps=50, max_steps=600, min_lr=3e-5)
opt.set_lr(sched.get_lr(25))       # 1.5e-4, half way through warmup
```

## Checkpoints

```python
from model.save_load_gpu import save_checkpoint, load_checkpoint

config = {"vocab_size": V, "d_model": D, "n_heads": H, "n_layers": L,
          "d_ff": 4 * D, "max_seq_len": S, "dropout": 0.0}

save_checkpoint(model, "checkpoints/mine/step_1.npz", config=config, step=1, optimizer=opt)

model2 = GPTGpu.from_config(config)
meta = load_checkpoint(model2, "checkpoints/mine/step_1.npz")
print(meta["step"])
# 1
```

Pass `optimizer=` to `load_checkpoint` as well when you want to continue training.

## Tokenizer and data

`BPETokenizer` is shown in [Data and Tokenizer](Data-and-Tokenizer.md#using-it-from-python). The in-memory loader is two calls:

```python
from data.dataset import create_dataloaders

train_loader, val_loader = create_dataloaders(token_ids, seq_len=256, batch_size=4)
for inputs, targets in train_loader:
    ...     # each is a list of batch_size lists of seq_len token ids
```

## What is not a stable API

These modules were written for the trainer, not as a library. Names starting with `_`, the module-level switches, and `PipelinedAdamWGpu` with its `forward_overlapped` and `backward_pipelined` methods may change or are unfinished. The safest reference for how the pieces are meant to be used is `training/train_gpt2_gpu.py` itself.
