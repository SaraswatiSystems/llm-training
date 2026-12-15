# Changelog

## 1.0.0

First release: the training stack only. Dual-licensed, source-available: PolyForm Small Business 1.0.0 (LICENSE.md) or PolyForm Noncommercial 1.0.0 (LICENSE-NONCOMMERCIAL.md), at the user's choice, under the binding offer in NOTICE; contributions require the CLA (CLA.md).

### Highlights
- GPT-2 Small (91.6M), Medium (311M) and Large (719M) training on one 24 GB GPU, with hand-written forward and backward passes and no PyTorch in the training path.
- Custom CUDA kernels: FP16 tensor-core matmuls, WMMA flash attention, fused bias+GELU and QKV kernels, and a two-kernel fused AdamW.
- VRAM pool, optional FP16 activation cache and FFN recomputation for larger batches.
- BPE tokenizer with a C fast path; in-memory and streaming datasets; binary `.npz` checkpoints with resume.
- Matches PyTorch AMP training speed at B=4 on an RTX 3090 and is 5-22% slower at larger batches.

### Behaviour to know
- Not a pip package: run the scripts from the repository root after building the kernels.
- Developed and tested on an RTX 3090 (`sm_86`) only. Other GPUs build with `ARCH=` and are untested.
- Medium and Large need `--learning_rate 1e-4 --grad_skip 10.0`.
- `--bf16_mv` is verified on Small and Medium only. `--fp16_mv` can diverge.
- The trainer exits with a clear error when the data directory has no usable text.
- `d_model / n_heads` must be exactly 64; the trainer refuses other shapes, which would otherwise train to NaN.
- `--dropout` applies to the embeddings and inside every feed-forward block. There is no attention dropout.
- Runs are not bit-reproducible, even with `--seed`.

### Not included
- The serving stack, the Mixture-of-Experts model and the Triton matmul experiment from the earlier development tree.
