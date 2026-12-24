# Changelog

## 1.1.2

2026-12-23. Fix for the document-packing loader (`--pack_docs`), and a new evaluation script. Training without `--pack_docs` is unchanged.

### Fixed
- **Packed batches held consecutive rows.** With `--pack_docs` each batch was filled with consecutive rows of the document stream, so a batch held only a few documents: on Wikipedia at context 1024 and batch 16 the median was 4 documents per batch, and its gradient was correlated. On GPT-2 Small at context 1024 this cost about 0.5 nats of validation loss at 3,000 steps against the unpacked loader. Packed rows now go through a shuffle pool of 64 batches before batches are cut from it (median 18 documents per batch). With the pool the difference fell to +0.018 and -0.042 nats on two seeds (3,000 steps each), so packed and unpacked are level in that short test. In a longer test (10,000 steps, three paired seeds, equal tokens) packed training was worse on ordinary unpacked validation text by 0.028 nats on average (0.014 to 0.046 by seed) and better by about 0.037 nats on packed validation text, so packing stays off by default and is not recommended unless the model will also be used on packed input. Every row keeps its own targets, document ids, positions and mask, and one pass still holds exactly the same rows.

### Added
- `--pack_shuffle_batches N` (default 64; only with `--pack_docs`). Size of the row shuffle pool in batches; 0 or 1 gives the consecutive batches of 1.1.1. The pool needs about 21 MB at batch 16 and context 1024. Packed validation is never shuffled.
- `scripts/eval_downstream.py`. Scores a checkpoint on the held-out validation split beyond validation loss: last-word prediction on passages cut from the held-out text (built in the style of LAMBADA, but it is not that benchmark and is not comparable with published LAMBADA numbers), top-1 and top-5 next-token accuracy, and text samples from a fixed list of prompts. It needs the GPU.
- Test: `test_eval_downstream.py` (CPU only). `test_doc_packing_loader.py` covers the pool and compares the loader with the one in the `v1.1.1` tag.

### Not changed
- `--pack_docs` stays off by default. In the 10,000-step comparison above, packing was worse than the unpacked loader on ordinary validation text.
- `--resume` with `--pack_docs` restarts the packed stream at the start of the training split (in the same order as the first run when `--seed` is the same).

## 1.1.1

2026-12-23. Bug-fix release for `--carry_grad_scale`. Normal training is unchanged.

### Fixed
- **Mixed micro-batch sizes with `--carry_grad_scale`.** With the option on, micro-batches of different sizes (batch size times context length) inside one accumulation window gave a wrong accumulated gradient: they were summed at different scales and the sum was divided by the scale of the last one only. The trainer never does this, because every micro-batch of a run has the same size; the fault was found by a differential probe that calls the model directly. The backward pass now raises a `ValueError` in this case.

### Added
- `end_grad_window()` on the model closes the accumulation window, so the next backward pass may use another size. `zero_grad()` and the trainer call it. Code that zeroes the gradient buffers itself and then changes the batch size or the context length must call it.
- Test: `test_carry_window_guard.py`.

### Changed
- `test_grad_accum_equivalence.py` closes the window where it zeroes gradients itself.

## 1.1.0

Gradient accumulation now works at full precision, an option removes the remaining FP16 gradient underflow, and a resumed run can continue through the data where it stopped. The default training path computes the same gradients as 1.0.1 at the same speed.

### Fixed
- **Gradient accumulation.** With `--accum_steps` above 1 each micro-batch gradient was divided by the number of micro-batches before the backward pass, which pushed the FP16 backward further into underflow. Micro-batch gradients are now accumulated unscaled and divided once before the optimizer step. On Large at context 1024, 4 micro-batches of 2 sequences: gradient error against a high-precision reference fell from about 7.6% to 1.8%, the level of one micro-batch.
- **Packing: masked targets and positions.** With `--pack_docs`, padded and masked targets no longer contribute to the loss (the loss is averaged over valid targets), and position numbers restart at each document. Packed training is still not validated; see Known limits.

### Added
- `--carry_grad_scale` (off by default). Keeps the power-of-two gradient scale of the output layer through the whole backward pass and divides it out inside the optimizer step. This removes the FP16 underflow in the transformer blocks: gradient error on Large at context 1024, batch 4, fell from 4.3% to 0.11%, and on Small from 0.95% to 0.03%. It costs 0.6% to 1.0% step time. Paired runs on Small (two seeds, 2,000 steps) showed no difference in validation loss, and Medium (three seeds, 2,000 steps) showed none either: the paired difference changed sign between seeds, so it is an option, not the default. Recommended with gradient accumulation and with more than about 2,048 tokens per update.
- `--data_skip_tokens N`. Starts the training stream N tokens into the training split (rounded down to a 500,000-token chunk, printed at start-up). Use it with `--resume` to continue through unseen text; without it a resumed run starts again at the beginning of the token file.
- Tests: `test_grad_prescale.py`, `test_grad_accum_equivalence.py`, `test_data_skip_tokens.py`, `test_ce_ignore_index.py`, `test_packed_positions.py`.

### Changed
- `gpt2-large-wiki-1024` was trained for 50,000 more updates with this version (4 accumulated micro-batches of 2 sequences, `--data_skip_tokens`): validation loss 2.6597 ± 0.0052 at context 1024, against 2.7741 ± 0.0050 after the first 200,000 steps. It has seen twice the training tokens, so the gain shows that more training helped.
- Step time on the default path is unchanged (within 0.1% of 1.0.1).

### Known limits
- Packed training (`--pack_docs`) is not validated. In short test runs with 50 warm-up steps it stopped on the stall guard in 2 of 4 seeds. Leave it off.
- About 0.1% gradient error remains on Large with `--carry_grad_scale`; its source is not identified.
- On `--resume` the learning rate does not warm up again, and the schedule is recomputed from the new `--max_iters`, so the rate can step up at the resume point.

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
