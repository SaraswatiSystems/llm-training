# Model Architecture

[Home](index.md) · Previous: [Checkpoints and Generation](Checkpoints-and-Generation.md) · Next: [Memory and Precision](Memory-and-Precision.md)

## The model

`GPTGpu` in `model/gpt_gpu.py` is a decoder-only, pre-norm transformer:

```text
tokens ─► token embedding + learned positional embedding ─► dropout
       ─► N × [ x + Attention(LayerNorm(x)),  then  x + FFN(LayerNorm(x)) ]
       ─► LayerNorm ─► logits = x · token_embeddingᵀ + bias
```

| Model | `d_model` | Heads | Layers | `d_ff` | Parameters (V=8192, S=256) |
|---|---|---|---|---|---|
| Small | 768 | 12 | 12 | 3072 | 91.6M |
| Medium | 1024 | 16 | 24 | 4096 | 311M |
| Large | 1280 | 20 | 36 | 5120 | 719M |

## Details that differ from a textbook

- **Weight tying.** The output projection reuses the token embedding matrix. That matrix receives gradient from both ends of the model.
- **Packed QKV.** Attention uses one `(D, 3D)` projection for queries, keys and values, not three matrices.
- **GELU** is the tanh approximation.
- **Initialization.** The two matrices that write into the residual stream (`W_o` in attention, `W2` in the feed-forward block) are scaled by `1/sqrt(2 × n_layers)`. Without this, Medium and Large diverge.
- **Dropout** is applied to the embedding output and at two places in every feed-forward block. Attention dropout is not implemented.
- **Head size** is fixed at 64. All three sizes satisfy `d_model = 64 × n_heads`.

## The classes

| Class | Role |
|---|---|
| `GPTGpu` | The whole model |
| `GpuEmbedding` | Token and positional embeddings, dropout |
| `GpuTransformerBlock` | One block: attention and feed-forward with their LayerNorms |
| `GpuMultiHeadAttention` | Packed QKV projection, flash attention, output projection |
| `GpuFeedForward` | Two matmuls with GELU between them |
| `GpuLayerNorm` | Layer normalization |

## The layer contract

Every layer has the same three methods:

- `parameters()` returns a list of `(weight, gradient)` pairs.
- `forward(...)` computes the output and stores in `self._cache` exactly what `backward` needs.
- `backward(grad_out)` returns the input gradient, **adds** the parameter gradients into the gradient buffers, and frees what was cached.

Gradients are added, never assigned. The optimizer kernel zeroes them at the end of each step. This is also why gradient accumulation over several micro-batches needs no extra code.

## Attention

The default path is a flash-attention kernel written with tensor-core intrinsics. It works on tiles of queries and keys and never stores the `S × S` attention matrix, so its memory use grows linearly with the sequence length. The forward pass saves the per-row normalization terms; the backward pass recomputes the tiles.

A second path builds the full attention matrix with cuBLAS. It is selected by setting `USE_CUBLAS_ATTENTION = True` in `model/gpt_gpu.py` and exists for debugging and comparison.

## One detail of the blocks

A block does not add its feed-forward output to the residual stream itself. It returns the pair `(ffn_out, x1)`, and the next block starts with one kernel that does three jobs: add the residual, apply LayerNorm, and write an FP16 copy for the next matmul. `GPTGpu.forward` adds the pair of the last block. If you read `GpuTransformerBlock.forward` and wonder where the second residual addition went, this is the answer.

## The optimizer

`FusedAdamWGpu` updates every parameter in two kernel launches:

1. One kernel computes the global gradient norm.
2. One kernel clips, applies the AdamW update with weight decay, zeroes the gradients, and rewrites the FP16 shadow copies.

A per-parameter optimizer would need hundreds of small launches per step. `AdamWGpu` in the same file is that simpler version, kept for reference.

## Changing the model

There is no autograd, so a change has three parts:

1. **Forward.** Write it with existing `gpu.*` operations where you can (`gpu_array.py`, class `GpuOps`). Save what backward needs in `self._cache`.
2. **Backward.** Derive the gradients by hand. Add parameter gradients with the `*_acc` operations, free everything you cached, return the input gradient.
3. **Registration.** Return the new `(weight, gradient)` pairs from `parameters()`. If a weight feeds an FP16 matmul, keep an FP16 copy and add it to `fp16_weight_map()` and `update_fp16_weights()` at the matching position, so the optimizer refreshes it.

If the operation you need does not exist, add a kernel and a C entry point in `cuda/tensor_ops_cuda.cu`, declare its argument types in `gpu_array.py`, and wrap it in `GpuOps`.

Then check your work in two steps: compare the new gradients with a NumPy reference, as `tests/test_cuda.py` does, and run `tests/test_train_smoke.py`.

Remember that parameters are saved by position. Adding a parameter makes older checkpoints unloadable.

## Where next

- [Memory and Precision](Memory-and-Precision.md) for where the bytes go.
- [Architecture](../architecture.md) for the full description.
