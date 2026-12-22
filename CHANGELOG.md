# Changelog

## 1.0.1

Bug-fix release. Version 1.0.0 computed wrong gradients in four places; the loss value was right, so training ran but learned worse than it should. Disregard training results obtained with 1.0.0. The models published on Hugging Face were trained with this version.

### Fixed
- **Cross-entropy gradient race.** A thread race in the cross-entropy kernel corrupted part of the gradient.
- **Attention backward underflow.** The flash-attention backward kernel lost small gradients to FP16 underflow. The fix costs 0.2-0.5% step time.
- **Feed-forward buffer overlap.** With `--fp16_cache` and dropout 0, the feed-forward backward pass read a buffer it had already overwritten.
- **Output-layer backward underflow.** The gradient entering the output layer underflowed in FP16; it is now scaled by a power of two and scaled back.
- With all four, whole-model gradient error against an independent reference fell from 11.2% to 1.45% on Large and from 3.52% to 0.36% on Small.
- **Attention NaN.** The forward kernel returned NaN when a packed document started at position 64 or later, and the backward kernel returned NaN when the context length was not a multiple of 64.

### Added
- **Checkpoint safety.** Saves write a temporary file and rename it. A new run refuses to start in a directory that already holds checkpoints unless `--overwrite_checkpoints` is given.
- **Stall guard.** With `--grad_skip`, the trainer exits with status 3 after `--grad_skip_abort` (default 200) skipped steps in a row, and the log reports the number of skipped steps.
- **Input checks.** A missing or empty `--token_file`, or a `--data_dir` with no text, ends the run with a one-line error and exit status 2.
- `scripts/eval_full_val.py`: validation loss over the whole validation split with a standard error.
- `scripts/hf_release/`: converter from a checkpoint to Hugging Face `safetensors`, with its tokenizer export and a loader.
- `scripts/train_medium.sh`: the tested GPT-2 Medium recipe.
- `--pack_docs` (experimental, off by default) and its loader test.
- `KNOWN_ISSUES.md`.

### Changed
- Recommended settings: Small learning rate 1.5e-4; Medium 1e-4 with 500 warm-up steps; Large 6e-5 with 500 warm-up steps (1e-4 stalled). The 1.0.0 advice "Medium and Large need `--learning_rate 1e-4 --grad_skip 10.0`" is replaced by the recipes in the README.
- Step time is unchanged within 0.3%.

### Known limits
- Packed training (`--pack_docs`) is not validated: a short test skipped updates and reached a worse loss than unpacked training.
- With gradient accumulation (`--accum_steps` above 1) FP16 gradient error grows with the number of tokens per update: about 9% at 8,192 tokens per update on Large, against 1.8% at 2,048. Keep `--accum_steps 1` for now.
- On `--resume`, the token-file stream restarts from the beginning and the learning rate does not warm up again.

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
