# Known issues and limits, version 1.1.2

Dated 2026-12-23. "Untested" means nobody has run it; it does not mean it is known to fail.

## Hardware

- **One GPU only.** There is no multi-GPU or distributed training.
- **Built and tested on the NVIDIA RTX 3090 only** (architecture `sm_86`, CUDA 12.0). The Makefile has an `ARCH` option for other GPUs, but no other GPU has been built or run. Several kernels are tuned for this card.
- Large at batch 8, context 256 uses almost all 24 GB (0.25 GB free without `--fp16_cache`). Large at context 1024 fits at batch 2; batch 3 runs out of memory.
- Run one GPU job at a time. Starting a benchmark or a second run while training is in progress has caused training to diverge.

## Results

- **Every published result is from one seed.** A second Medium seed at context 1024 scored 0.012 higher (2.8801 against 2.8679); no other run was repeated.
- **Vocabulary of 8,192 tokens.** The losses are not comparable with models that use another tokenizer, including the original GPT-2.
- **Long-run stability of Large has been shown once per configuration**: one 100,000-step run at batch 8, context 256, and one 200,000-step run at batch 2, context 1024, both at learning rate 6e-5 with 500 warm-up steps. Before the 2026-12-17 gradient fixes the same learning rate stalled at about 25,500 steps, and learning rate 1e-4 stalled twice. One completed run does not prove a recipe is stable.
- The validation loss printed during training is the mean of the first 20 validation batches and came out 0.015 to 0.05 lower than a full evaluation. Use `scripts/eval_full_val.py` for a number you intend to quote.
- Training results from before 2026-12-17 were produced with wrong gradients (see CHANGELOG.md, version 1.0.1) and should not be used.

## Speed

- Slower than PyTorch with automatic mixed precision in four of the five measured configurations (0.78x to 0.94x); level only at Small, batch 4.
- Not compared with `torch.compile`. Large was not compared with PyTorch at all.
- Full dropout (the trainer default) is about 8% slower than embeddings-only dropout. The trainer has no option for embeddings-only dropout; the benchmark sets it directly on the model.
- `--fp16_cache` saves GPU memory but costs about 5% in step time.

## Training options

- **Trainer defaults do not suit Medium and Large.** The defaults are learning rate 3e-4 and 50 warm-up steps. Use the recipes in the README. For Small, 1.5e-4 is better than the default 3e-4.
- **FP16 gradient error grows with the number of tokens in one backward pass** on the default path: on Large, about 1.8% at 2,048 tokens and 4.3% at 4,096 (against a high-precision reference). `--carry_grad_scale` removes this (0.11% at 4,096 tokens) at 0.6% to 1.0% step time; it is off by default because paired Small runs showed no difference in validation loss, and no long run has used it yet.
- **`--carry_grad_scale` needs every micro-batch of an update to have the same batch size and context length.** The trainer always does this. Since 1.1.1, micro-batches of different sizes in one accumulation window are refused with a `ValueError`. Code that zeroes the gradients itself (not through `zero_grad()` or the trainer) and then changes the batch size or the context length must call `end_grad_window()` on the model first.
- **Gradient accumulation (`--accum_steps` above 1)** is fixed in 1.1.0: the accumulated gradient has the error of one micro-batch (1.8% for 4 micro-batches of 2 sequences on Large at context 1024, without `--carry_grad_scale`). One 50,000-update run has used it. Keep the micro-batch at about 2,048 tokens on the default path.
- **`--fp16_mv`** (optimizer state in FP16) makes training diverge. Do not use it. **`--bf16_mv`** (optimizer state in the BF16 format) matched FP32 over 300 steps on Large and saves 2.9 GB, but its only long run was the one that stalled before the gradient fixes, and it has not been repeated since. The released models did not use it.
- The alternative matrix-multiply backend named `cutlass` in `gpu_array.py` is optional and was not tested for this release. It needs CUTLASS cloned under `cuda/third_party/` (see THIRD_PARTY_NOTICES.md). The default backend (cuBLAS) is the one that was tested.
- Do not add a dynamic gradient scaler (in the style of PyTorch's `GradScaler`) to the trainer. The output-layer fix applies its own scaling and the two together can overflow FP16.
- Attention dropout is accepted as a setting but never applied.
- The attention backward fix uses one scale per block of 64 rows. A row whose gradient is more than about 16,000 times larger than the others in its block still loses precision in the small rows.

## Document packing (`--pack_docs`)

Document packing puts several short documents into one training sequence and stops attention from crossing document boundaries. It is off by default and not yet adopted:

- Since 1.1.0 position numbers restart at each document and masked targets are left out of the loss.
- Up to 1.1.1 a packed batch was made of consecutive rows of the document stream and held few documents (median 4 at context 1024, batch 16, on Wikipedia), which cost about 0.5 nats of validation loss at 3,000 steps on Small. Since 1.1.2 rows are shuffled across a pool of batches (`--pack_shuffle_batches`, default 64); with it the difference fell to +0.018 and -0.042 nats on two seeds of 3,000 steps on Small at context 1024. Over 10,000 steps and three paired seeds, packed training was 0.028 nats worse on unpacked validation text (0.014 to 0.046 by seed) and about 0.037 nats better on packed validation text; `--pack_docs` stays off by default.
- Packing is not better than the unpacked loader in the one configuration compared (Small at context 1024, three paired seeds, 10,000 steps). Other model sizes and longer runs have not been compared. No published model has been trained with it.
- The earlier short tests (stall guard stops in 2 of 4 seeds with 50 warm-up steps; a 200-step test at 7.32 against 6.82 without packing) were made with the consecutive-row loader and have not been repeated with the fixed one.
- With `--pack_docs`, `--resume` restarts the packed stream at the start of the training split, in the same order as the first run when `--seed` is the same; it does not continue where the checkpoint stopped. `--data_skip_tokens` is refused with packing.

Separately, when the trainer finds end-of-document tokens (id 3) in the first 10,000 tokens of a token file, it switches to an older packing loader on its own. The released models were trained on a token file without such markers, so that loader was not used for them.

## Data

- **No dataset ships.** `scripts/download_wikipedia.py --tokenize` downloads English Wikipedia and writes a token file; it was not re-run for this release. The released models used a token file made with `data/db_loader.py`, which imports a database module from a separate project and cannot run from this release.
- `training/train.py` (an early CPU trainer) imports the same module and does not run. `training/train_gpt2.py` (CPU, NumPy) was not tested for this release. The supported trainer is `training/train_gpt2_gpu.py`.
- `training/train_tokenizer.py` resolves its `--data` path relative to the `training/` directory, not the directory you run it from. The GPU trainer trains a tokenizer itself, so this script is not needed for the quick start.
- The in-memory loader ignores text files under 100 kB and files with `_test` or `_val` in the name.

## Build and tests

- `make -f cuda/Makefile.cuda` with no target also builds the optional CUTLASS libraries, which need CUTLASS cloned under `cuda/third_party/`. Build with the named targets `tensor_ops_cuda.so tensor_ops_precision.so`.
- The compiler prints warnings when building the kernels.
- `tests/test_doc_packing_loader.py` skips one comparison that needs the project's private git history, compares the loader with the one in the `v1.1.1` tag, and skips its document-count check without a tokenized Wikipedia file at `data/wikipedia/wikipedia_en.tokens`. `tests/test_data_skip_tokens.py` compares the loader with the one in the `v1.0.1` tag. Both need a git checkout with tags; from an archive download they print SKIP for those comparisons.
- `tests/test_grad_accum_equivalence.py` is a measurement harness: it needs a tokenized Wikipedia file (at `data/wikipedia/wikipedia_en.tokens`, or set `TOKEN_FILE`) and, for the Large figures, a trained checkpoint.
- `tests/test_hf_release_gpt2.py` skips its tokenizer checks and its real-checkpoint part when no trained checkpoint is present, and skips its PyTorch checks without PyTorch 2.6 or later and transformers.
- `scripts/eval_full_val.py` has presets whose default checkpoint paths are the directories used on the development machine. Pass `--checkpoint` and `--token_file` explicitly. It writes its result into a `logs/` directory. It was not re-run from the exported tree for this release.
- `scripts/eval_downstream.py` uses the same presets plus one more, with the same caveat: pass `--checkpoint` and `--token_file` explicitly. It needs the GPU and was not re-run from the exported tree for this release.

## Checkpoints

- A checkpoint is 1.1 GB for Small and grows with the model. A save writes a temporary file and then renames it, so the disk needs room for one extra checkpoint.
- Checkpoints are this project's own `.npz` layout. Use `scripts/hf_release/convert_gpt2.py` to produce `safetensors` files.

## Not in this release

Inference serving, quantisation and anything for models other than GPT-2 are separate work and are not part of version 1.1.2.
