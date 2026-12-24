# Limitations and FAQ

[Home](index.md)

## What this project is for

- Training GPT-2-style language models from scratch on one NVIDIA GPU.
- Learning how training works, by reading and changing a complete trainer: every forward pass, backward pass and kernel is in the repository.
- Experiments on the training step itself: precision, memory, kernel fusion, the optimizer.

Release 1.1.2 is the training stack only. Check the limits below against your needs before you plan a long run.

## Known limitations in 1.1.2

| Area | Limitation |
|---|---|
| Hardware | One GPU and one process. No multi-GPU or distributed training |
| Tested cards | Developed and measured on an RTX 3090 (`sm_86`) only. Other GPUs build with `ARCH=` and are untested. The kernels need FP16 tensor cores |
| Architecture | A GPT-2-style decoder with 64-dimensional heads: `d_model = 64 × n_heads`. Anything else is new forward and backward code |
| Autograd | None. A new layer type needs a hand-written backward pass and usually a kernel |
| Packaging | Not a pip package. Run the scripts from the repository root after building the kernels |
| Dropout | Embeddings and feed-forward blocks only. No attention dropout |
| Reproducibility | Runs are not bit-reproducible, even with `--seed`. `--seed` fixes the weight initialization and the data order |
| Results | Every published result is from one seed. Training results from before the 1.0.1 gradient fixes used wrong gradients and should not be used |
| Gradient precision | On the default path FP16 gradient error grows with the tokens in one backward pass (on Large about 1.8% at 2,048 tokens, 4.3% at 4,096). `--carry_grad_scale` removes it (0.11%) at 0.6-1.0% step time. Gradient accumulation is fixed in 1.1.0: keep the micro-batch near 2,048 tokens, or add `--carry_grad_scale` |
| Document packing | `--pack_docs` is off by default. Its loader was fixed in 1.1.2 (rows shuffled across batches), but packing is not yet shown to beat the unpacked loader and no published model has been trained with it |
| `--bf16_mv` | Matched FP32 over 300 steps on Small, Medium and Large. No long run since the gradient fixes; the released models did not use it |
| `--fp16_mv` | Can diverge. Kept only to reproduce that result |
| Global switches | The precision and attention switches are module-level variables, so two differently configured models cannot share one process |
| Generation | A simple sampler that reruns the whole context for each token. There is no top-k or top-p, and no fast inference path |
| Checkpoints | Weights are stored by position. A checkpoint loads only into a model with the same configuration |
| Wikipedia script | `scripts/download_wikipedia.py` was not re-run for this release |
| Unfinished code | `PipelinedAdamWGpu`, `forward_overlapped` and `backward_pipelined` are an unfinished experiment. The trainer does not use them |

Not included in this release: the serving stack, the Mixture-of-Experts model and the Triton matmul experiment from the earlier development tree.

The full list is in [KNOWN_ISSUES.md](https://github.com/SaraswatiSystems/llm-training/blob/main/KNOWN_ISSUES.md); the changes per version are in the [CHANGELOG](https://github.com/SaraswatiSystems/llm-training/blob/main/CHANGELOG.md).

## Frequently asked questions

**I get `OSError: ... tensor_ops_cuda.so: cannot open shared object file`.**
The kernels are not built. Run `make -f cuda/Makefile.cuda tensor_ops_cuda.so` from the repository root.

**I get `ERROR: d_model / n_heads must be exactly 64`.**
The attention kernel is written for 64-dimensional heads. Choose `n_heads = d_model / 64`: 4 heads for 256, 12 for 768, 16 for 1024.

**I get `MemoryError: cudaMalloc(...) failed`.**
You are out of VRAM. Lower `--batch_size`, add `--recompute`, or for Large add `--fp16_cache`. See [Memory and Precision](Memory-and-Precision.md#running-out-of-memory).

**The first run sits at "Training BPE tokenizer" for a long time.**
About two minutes on WikiText-2 is normal. Many minutes means `tokenizer/bpe_fast.so` is missing: run `make`.

**The loss becomes `nan` or jumps on Medium or Large.**
First check that you are not on 1.0.0: version 1.0.0 has gradient bugs that stalled Large runs. Then use the recipe for your model size from the [Training Guide](Training-Guide.md#recipes) (Medium: `--learning_rate 1e-4 --warmup_steps 500 --grad_skip 10.0`; Large: `--learning_rate 6e-5 --warmup_steps 500`), and make sure nothing else is using the GPU.

**The generated text is nonsense.**
The model is undertrained. A few hundred steps give frequent words in random order. Judge progress by the validation loss.

**`nvidia-smi` shows much more memory in use than the model needs.**
Freed buffers go back to the trainer's own pool, not to the driver. This is expected, and the memory is released when the process ends.

**Is it faster than PyTorch?**
It matches PyTorch mixed-precision training at batch 4 and is 5-22% slower than PyTorch AMP at larger batches. It is about twice as fast as PyTorch in plain FP32, which is not a like-for-like comparison. See [Performance](Performance.md#compared-with-pytorch).

**Does the training path use PyTorch?**
No. The only Python dependency is NumPy. PyTorch is needed only for the comparison columns of the benchmark.

**Can I run it without a GPU?**
Not the GPU trainer. The repository also holds a NumPy reference model (`model/gpt.py`, `training/train.py`) that is useful for reading the math; it is far too slow for real training.

**Will it run on my GPU?**
It needs an NVIDIA GPU with FP16 tensor cores. Build with the matching `ARCH=`, for example `ARCH=sm_89`, and run `python tests/test_train_smoke.py` and `python tests/test_cuda.py`. Only the RTX 3090 has been tested.

**Can I train on my own text?**
Yes. Put `.txt` files in a folder and pass `--data_dir` and a new `--checkpoint_dir`. See [Data and Tokenizer](Data-and-Tokenizer.md).

**Can I change the vocabulary size?**
Pass `--vocab_size` on the first run in a new `--checkpoint_dir`. An existing `tokenizer.json` in the folder always wins.

**I resumed and the learning rate is not what I expected.**
`--max_iters` is the total for the whole run. The schedule is computed from it, not from the resume point.

**Can I load the weights into another framework?**
The checkpoint is a plain `.npz` file of FP32 arrays in `model.parameters()` order, so you can read it with NumPy. Since 1.0.1, `scripts/hf_release/convert_gpt2.py` converts a checkpoint to `safetensors` in the layout of the Hugging Face GPT-2 model.

**Are there trained models?**
Yes, three, trained on English Wikipedia with this code at context 1024: [Small, Medium and Large](https://huggingface.co/saraswatisystems). They use this project's 8,192-token vocabulary, so their losses are not comparable with the original GPT-2.

**A new run refuses to start: the checkpoint directory is not empty.**
Since 1.0.1 a fresh run exits when its `--checkpoint_dir` already holds `best.npz`, `final.npz` or a `step_<N>.npz`, so it cannot overwrite an earlier run. Use a new directory, `--resume`, or `--overwrite_checkpoints`.

**Can I use this at work?**
Read the licence section of the [README](https://github.com/SaraswatiSystems/llm-training/blob/main/README.md#license). Noncommercial use and small businesses are covered for free; larger companies need a commercial licence.

## Getting help and contributing

- Start with the trainer itself, [training/train_gpt2_gpu.py](https://github.com/SaraswatiSystems/llm-training/blob/main/training/train_gpt2_gpu.py). It is the reference for how the pieces are used.
- [Architecture](../architecture.md) and [Optimisation](../optimisation.md) explain the design and the measurements.
- Contributions need a signed [Contributor License Agreement](https://github.com/SaraswatiSystems/llm-training/blob/main/CLA.md).
