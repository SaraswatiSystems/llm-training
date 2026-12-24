# LLM Training Framework

Train GPT-2 from scratch on one NVIDIA GPU, with no PyTorch in the training path. The forward pass, the hand-written backward pass, the optimizer and the GPU memory manager are all implemented here, in Python over custom CUDA kernels. The only Python dependency is NumPy.

On an RTX 3090 it matches PyTorch mixed-precision training speed at small batch and is 5-22% slower than PyTorch AMP at larger batches (see [vs PyTorch](#vs-pytorch-same-model-same-gpu)).

This release contains the training stack only. New here? Read [docs/architecture.md](docs/architecture.md) for how it works, then [docs/optimisation.md](docs/optimisation.md) for the measurements.

## Documentation

Read the documentation at **[saraswatisystems.github.io/llm-training](https://saraswatisystems.github.io/llm-training/)**: step-by-step guides, a cheat sheet and practice labs with solutions.

The same pages are in this repository under [docs/wiki](docs/wiki/index.md).

## Models

Five models are public on Hugging Face under [saraswatisystems](https://huggingface.co/saraswatisystems). Three were trained with this code on English Wikipedia (context 1024, vocabulary 8,192):

| Model | Parameters | Training | Validation loss (nats per token) |
|---|---|---|---|
| [gpt2-large-wiki-1024](https://huggingface.co/saraswatisystems/gpt2-large-wiki-1024) | 720M | 250,000 steps | 2.6597 ± 0.0052 |
| [gpt2-medium-wiki-1024](https://huggingface.co/saraswatisystems/gpt2-medium-wiki-1024) | 312M | 100,000 steps | 2.8679 ± 0.0040 |
| [gpt2-small-wiki-1024](https://huggingface.co/saraswatisystems/gpt2-small-wiki-1024) | 92M | 10,000 steps | 3.4849 ± 0.0023 |

Each is one seed, scored on about 2,000 batches spread over the validation split with `scripts/eval_full_val.py`. They were trained with version 1.0.1 of this code (the last 50,000 steps of the Large model with version 1.1.0, using gradient accumulation); version 1.0.0 has gradient bugs that 1.0.1 fixes (see [CHANGELOG.md](CHANGELOG.md)). `scripts/hf_release/` converts a checkpoint to `safetensors`.

Two are 4-bit quantised builds of Qwen2.5-Coder (Apache-2.0). They were made with a separate quantiser that is not part of this repository and is not released:

- [Qwen2.5-Coder-1.5B-Instruct-AWQ-GPTQ](https://huggingface.co/saraswatisystems/Qwen2.5-Coder-1.5B-Instruct-AWQ-GPTQ): 4-bit build of Qwen2.5-Coder-1.5B-Instruct.
- [Qwen2.5-Coder-7B-Instruct-AWQ-GPTQ](https://huggingface.co/saraswatisystems/Qwen2.5-Coder-7B-Instruct-AWQ-GPTQ): 4-bit build of Qwen2.5-Coder-7B-Instruct.

## What it is, and what it is not

- **It is** a complete, readable GPT-2 trainer: Small (91.6M), Medium (311M) and Large (719M) have each completed 10,000-step runs on English Wikipedia on a single 24 GB card.
- **It is not** a general deep-learning library. There is no autograd: every layer has a hand-written backward pass, so a new layer type means writing its backward pass and usually a kernel.
- **It is not** a pip package. Download and unpack the source, build the kernels, and run the scripts from the source directory.
- **It has been run on one GPU model**, the RTX 3090 (Ampere, `sm_86`). Other architectures build with `ARCH=` but are untested.

## Requirements

- Linux, an NVIDIA GPU with FP16 tensor cores, and the CUDA Toolkit (`nvcc`, cuBLAS). Developed with CUDA 12.0.
- `gcc` with OpenMP, for the CPU helpers and the fast tokenizer.
- Python 3.10+ and NumPy.
- Optional: PyTorch, only for the comparison benchmark.

## Quick start

```bash
# 1. Python environment
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Build: the CUDA training kernels, then the C helpers and fast tokenizer
make -f cuda/Makefile.cuda tensor_ops_cuda.so        # add ARCH=sm_89 etc. for other GPUs
make

# 3. Check the build (about 10 seconds, under 1 GB of VRAM)
python tests/test_train_smoke.py

# 4. Get a small dataset (WikiText-2, about 11 MB, into data/)
python scripts/download_data.py

# 5. Train GPT-2 Small for 200 steps
python training/train_gpt2_gpu.py --max_iters 200 --eval_interval 100

# 6. Generate text from the checkpoint
python scripts/generate_gpu.py --checkpoint checkpoints/gpt2_gpu/best.npz --prompt "The "
```

The first run trains a BPE tokenizer (vocabulary 8192) and tokenizes the corpus, which takes about two minutes on WikiText-2; the tokenizer is then reused from the checkpoint directory. Step 2 matters: without `make`, the tokenizer falls back to a much slower pure-Python path.

After 200 steps the validation loss is about 6.9 and the samples are word salad; that is expected for a few seconds of training. Checkpoints are written to `checkpoints/gpt2_gpu/` (`best.npz`, `final.npz`, `tokenizer.json`). Continue a run with `--resume checkpoints/gpt2_gpu/final.npz`.

## Training recipes

```bash
# GPT-2 Small (91.6M)
python training/train_gpt2_gpu.py --d_model 768 --n_heads 12 --n_layers 12 \
    --batch_size 32 --learning_rate 1.5e-4

# GPT-2 Medium (311M)
python training/train_gpt2_gpu.py --d_model 1024 --n_heads 16 --n_layers 24 \
    --batch_size 8 --learning_rate 1e-4 --warmup_steps 500 --grad_skip 10.0

# GPT-2 Large (719M)
python training/train_gpt2_gpu.py --d_model 1280 --n_heads 20 --n_layers 36 \
    --batch_size 8 --learning_rate 6e-5 --warmup_steps 500 --grad_skip 100 \
    --fp16_cache
```

These are the settings the published models were trained with (version 1.0.1). Small: 1.5e-4 is better than the trainer default of 3e-4. Medium: 1e-4 with 500 warm-up steps; `scripts/train_medium.sh` runs this recipe. Large: 6e-5 with 500 warm-up steps; 1e-4 stalled twice. For context 1024 add `--max_seq_len 1024` and lower the batch size (Medium 4, Large 2 on 24 GB).

Rules for your own model sizes:

- `d_model / n_heads` must be exactly 64 (for example `--d_model 256 --n_heads 4`). The attention kernel is written for 64-dimensional heads, and the trainer refuses any other shape.
- The feed-forward width is always `4 × d_model`.
- `--dropout` (default 0.1) applies to the embeddings and inside every feed-forward block; there is no attention dropout.
- When you `--resume`, keep `--max_iters` at the total you want for the whole run. The learning-rate schedule is computed from it.
- To find a learning rate for a new shape: `python -m training.lr_finder --d_model 768 --n_heads 12 --n_layers 12`.

To train on a corpus too large for memory, tokenize it once into a binary token file and stream it:

```bash
pip install wikiextractor
python scripts/download_wikipedia.py --tokenize
python training/train_gpt2_gpu.py --token_file data/wikipedia/wikipedia_en.tokens \
    --batch_size 16 --max_iters 10000
```

The Wikipedia script downloads the full English dump (tens of GB) and tokenizes it with the tokenizer at `checkpoints/gpt2_gpu/tokenizer.json`, so run the quick start once first to create that tokenizer. Streaming mode also expects it at `<checkpoint_dir>/tokenizer.json`. This script was not re-run for this release.

Do not run a second GPU job while training: VRAM pressure has caused divergence.

## Performance flags

| Setting | Default | Purpose |
|---------|---------|---------|
| `_fp16_matmul` (`gpu_array.py`) | ON | FP16 tensor-core matmuls |
| `USE_FP16_ACTIVATIONS` (`model/gpt_gpu.py`) | ON | LayerNorm writes FP16, skipping input casts |
| `USE_CUBLAS_ATTENTION` (`model/gpt_gpu.py`) | OFF | OFF selects the WMMA flash attention kernel |
| `--fp16_cache` | OFF | Cache activations as FP16; enable for Large |
| `--recompute` | OFF | Recompute the FFN in backward, trading speed for VRAM |
| `--grad_skip N` | OFF | Skip the optimizer step when the gradient norm exceeds N |
| `--grad_skip_abort N` | 200 | With `--grad_skip`: exit with status 3 after N skipped steps in a row |
| `--overwrite_checkpoints` | OFF | Allow a new run to start in a directory that already holds checkpoints |
| `--carry_grad_scale` | OFF | Keep the gradient scale through the whole FP16 backward pass: FP16 gradient error on Large at 4,096 tokens falls from 4.3% to 0.11%, at 0.6-1.0% step time. Recommended with `--accum_steps` above 1 |
| `--accum_steps N` | 1 | Accumulate N micro-batches per optimizer step (fixed in 1.1.0) |
| `--data_skip_tokens N` | 0 | Start the training stream N tokens into the training split; use with `--resume` to continue through unseen text |
| `--pack_docs` | OFF | Experimental: one document boundary mask per row in streaming mode. Not yet shown to beat the unpacked loader; see KNOWN_ISSUES.md |
| `--pack_shuffle_batches N` | 64 | With `--pack_docs`: shuffle packed rows across a pool of N batches (1.1.2 fix); 0 or 1 = consecutive rows as in 1.1.1 |
| `--bf16_mv` | OFF | BF16 Adam moments with stochastic rounding (matched FP32 over 300 steps on Small, Medium and Large; no long run) |

The benchmark numbers below assume the defaults in this table.

## Benchmark Results (RTX 3090, full training step)

| Model | Batch | ms/step | tok/s | VRAM Used |
|-------|-------|---------|-------|-----------|
| GPT-2 Small (91.6M) | B=4 | 27 | 37,596 | 2.7 GB |
| GPT-2 Small | B=16 | 76 | 53,684 | 5.4 GB |
| GPT-2 Small | **B=40** | **172** | **59,398** | 11.2 GB |
| GPT-2 Medium (311M) | B=8 | 129 | 15,866 | 9.8 GB |
| GPT-2 Medium | **B=16** | **230** | **17,833** | 14.4 GB |
| GPT-2 Large (719M) | B=8 | 284 | 7,200 | 18.4 GB |
| GPT-2 Large (FP16 cache) | **B=14** | **471** | **7,616** | 24.0 GB |

### vs PyTorch (same model, same GPU)

Full training step (forward + cross-entropy + backward + grad clip + AdamW), same shapes
(V=8192, tied head), same dropout placement (embeddings 0.1), tanh GELU, medians of 2 reps x 40
steps, each measurement in its own process. Measured 2026-09-27 on the RTX 3090 with
`benchmarks/benchmark_fair_e2e.py`. PyTorch AMP = autocast fp16 + GradScaler + SDPA + fused AdamW;
custom = documented performance defaults.

**Honest summary:** the custom stack **matches PyTorch's mixed-precision training at B=4** and is
**5-22% slower than PyTorch AMP and 12-29% slower than `torch.compile` at larger batches**. The
long-quoted "2.0-2.3x faster than PyTorch" compared our FP16 path against PyTorch in plain FP32
(no autocast) -- reproduced above (2.1-2.45x) but not a like-for-like result.

| Config | Custom | PyTorch FP32 eager | PyTorch AMP fp16 | torch.compile + AMP | vs FP32 | vs AMP | vs compile |
|---|---|---|---|---|---|---|---|
| Small B=4 S=256 | 27.1 ms | 56.3 | 27.1 | 27.9 | 2.08x | **1.00x** | 1.03x |
| Small B=8 S=512 | 82.6 ms | 202.6 | 64.5 | 60.4 | 2.45x | **0.78x** | 0.73x |
| Small B=16 S=256 | 78.0 ms | 169.9 | 63.5 | 58.1 | 2.18x | **0.81x** | 0.74x |
| Small B=40 S=256 | 171.3 ms | 382.9 | 133.9 | 121.7 | 2.24x | **0.78x** | 0.71x |
| Medium B=8 S=256 | 127.9 ms | 293.8 | 120.9 | 111.9 | 2.30x | **0.95x** | 0.88x |

---

## Layout

| Path | Contents |
|---|---|
| `training/` | `train_gpt2_gpu.py` (the trainer), fused AdamW optimizer, scheduler, LR finder, and two earlier trainers kept for reference |
| `model/` | `gpt_gpu.py` (GPU GPT-2), a NumPy reference model, checkpoint formats |
| `gpu_array.py` | GPU arrays, VRAM pool and the `ctypes` bindings to the kernels |
| `cuda/` | Kernel sources: `tensor_ops_cuda.cu` (training), precision and C/OpenMP backends, optional CUTLASS kernels |
| `tokenizer/` | BPE tokenizer with a C fast path |
| `data/` | Dataset loaders (in-memory, streaming, database) |
| `precision/` | Number-format library (INT4 to FP128) with quantize and dequantize kernels |
| `scripts/` | Dataset download and preparation, evaluation (`eval_full_val.py`, `eval_downstream.py`), and text generation. `generate_gpu.py` reads the GPU trainer's `.npz` checkpoints; `generate_text.py` reads the NumPy trainer's JSON checkpoints |
| `tests/`, `benchmarks/` | Tests, and the benchmark behind the PyTorch comparison |
| `docs/` | [wiki/](docs/wiki/index.md): guides, cheat sheet and practice labs. [architecture.md](docs/architecture.md): how it works. [optimisation.md](docs/optimisation.md): what makes it fast, with measurements. The rest of the folder is the docs site |

The CUTLASS kernels are optional, are not used by default, and are not built by the quick start. To build them, place CUTLASS v3.7.0 under `cuda/third_party/cutlass` and run `make -f cuda/Makefile.cuda cutlass_gemm.so cutlass_ln_gemm.so`.

## Reproducing the benchmark

```bash
python benchmarks/benchmark_fair_e2e.py --configs small:4:256 --backends ours --reps 2
python benchmarks/benchmark_fair_e2e.py          # full sweep, including PyTorch (needs torch)
```

The first command should print about 27-28 ms per step on an RTX 3090.

## Common problems

| Symptom | Cause and fix |
|---|---|
| `OSError: ... tensor_ops_cuda.so: cannot open shared object file` | The kernels are not built. Run `make -f cuda/Makefile.cuda tensor_ops_cuda.so` |
| `ERROR: no training text found in 'data'` | Run `python scripts/download_data.py`, or point `--data_dir` at a folder of `.txt` files |
| `ERROR: d_model / n_heads must be exactly 64` | Choose `n_heads = d_model / 64` |
| `MemoryError: cudaMalloc(...) failed` | Out of VRAM. Lower `--batch_size`, add `--recompute`, or for Large add `--fp16_cache` |
| Tokenizer training takes many minutes | `tokenizer/bpe_fast.so` is missing. Run `make` |
| Loss becomes `nan` or jumps on Medium or Large | Use `--learning_rate 1e-4 --grad_skip 10.0`, and make sure nothing else is using the GPU |
| `nvcc: command not found` | Install the CUDA Toolkit and put `nvcc` on your `PATH` |
| Another process sees the VRAM as full during training | Expected: freed buffers go back to the trainer's pool, not to the driver |

## Tests

Each test is a standalone script, run from the repository root:

```bash
python tests/test_train_smoke.py       # 20 training steps, loss must fall
python tests/test_cuda.py              # kernel correctness vs NumPy
python tests/test_flash_attention.py
python tests/test_flash_attention_small_grad.py    # backward pass with small gradients (1.0.1 fix)
python tests/test_flash_attention_packed_docs.py   # document masks (1.0.1 fix)
python tests/test_flash_attention_odd_seq.py       # context lengths that are not multiples of 64 (1.0.1 fix)
python tests/test_doc_packing_loader.py            # CPU only; needs a git checkout with tags
python tests/test_eval_downstream.py               # CPU only (1.1.2)
python tests/test_data_skip_tokens.py              # CPU only; needs a git checkout with tags
python tests/test_grad_prescale.py                 # optimizer gradient pre-scale (1.1.0)
python tests/test_ce_ignore_index.py               # masked targets in the loss (1.1.0)
python tests/test_packed_positions.py              # per-document positions (1.1.0)
python tests/test_carry_window_guard.py            # --carry_grad_scale refuses mixed micro-batch sizes (1.1.1)
python tests/test_hf_release_gpt2.py               # converter; needs safetensors and tokenizers
python tests/test_bf16_moments.py
python tests/test_oom_fails_loud.py
python tests/test_precision.py         # needs: make -f cuda/Makefile.cuda tensor_ops_precision.so
python tests/test_tensor_ops_c.py
python tests/test_blas.py              # needs a system OpenBLAS
```

## License

This project is **source-available**, not OSI "open source". The binding offer is in [NOTICE](NOTICE): the software is licensed under **either** of two licenses, at your option. If neither covers your use, you need a commercial license. This section is a plain-language summary only and grants no rights. If it conflicts with NOTICE or a license text, NOTICE and the license texts govern.

| License | File | Who it covers | Cost |
|---|---|---|---|
| PolyForm Noncommercial 1.0.0 | [LICENSE-NONCOMMERCIAL.md](LICENSE-NONCOMMERCIAL.md) | Noncommercial use, personal research and study, and charitable, educational, public research and government organizations | Free |
| PolyForm Small Business 1.0.0 | [LICENSE.md](LICENSE.md) | Companies with fewer than 100 people and less than 1,000,000 USD revenue in the prior tax year (2019 dollars, inflation-adjusted). Commercial use is allowed | Free |
| Commercial license | Written agreement with Saraswati Systems LLP | Everyone else | Paid |

Companies that qualify under neither license may evaluate the software for 30 days (NOTICE, section 5). For a commercial license, email admin@saraswatisystems.com.

Third-party components, including NVIDIA CUTLASS (BSD-3-Clause), keep their own licenses: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Contributions are accepted only under the [Contributor License Agreement](CLA.md).

Required Notice: Copyright (c) 2026 Saraswati Systems LLP (LLPIN ACX-8687), Gopalganj, Bihar, India. Author: Abhinav Priyadarshi.
