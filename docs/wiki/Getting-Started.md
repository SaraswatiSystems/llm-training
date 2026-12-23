# Getting Started

[Home](index.md) · Next: [Core Concepts](Core-Concepts.md)

## Requirements

- Linux and an NVIDIA GPU with FP16 tensor cores. Release 1.1.0 was developed and tested on an RTX 3090.
- The CUDA Toolkit (`nvcc` and cuBLAS). Developed with CUDA 12.0.
- `gcc` with OpenMP, for the CPU helpers and the fast tokenizer.
- Python 3.10 or newer, and NumPy.

This is not a pip package. You download the source, build the kernels, and run the scripts from the repository root.

## Build

```bash
# 1. Python environment
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. The CUDA training kernels, then the C helpers and the fast tokenizer
make -f cuda/Makefile.cuda tensor_ops_cuda.so
make
```

The first `make` line builds `cuda/tensor_ops_cuda.so` for the RTX 30 series (`sm_86`). For another GPU add `ARCH=`, for example `ARCH=sm_89`; other architectures build but are untested.

Do not skip the plain `make`. Without it the tokenizer falls back to a much slower pure-Python path.

## Check the build

```bash
python tests/test_train_smoke.py
```

```text
loss 6.883 → 1.662 over 20 steps (0.1s)
PASS
```

The test trains a small model for 20 steps on synthetic data and fails if the loss does not fall. It needs under 1 GB of VRAM.

## Get a dataset

```bash
python scripts/download_data.py
```

This downloads WikiText-2 (about 11 MB of Wikipedia text) into `data/`.

## Train your first model

```bash
python training/train_gpt2_gpu.py --max_iters 200 --eval_interval 100
```

With no size options this trains GPT-2 Small (91.6M parameters) at batch size 4. The first run also trains a BPE tokenizer with a vocabulary of 8192 and tokenizes the corpus, which takes about two minutes. Later runs reuse the tokenizer.

You will see one line every 10 steps:

```text
  Step    10/200 | Loss: 8.0929 (avg: 8.5879) | LR: 6.00e-05 | Grad: 6.07 | 0.03s/step | 34798 tok/s | GPU: 20.0GB free
  Step   100/200 | Loss: 7.0199 (avg: 7.1228) | LR: 2.32e-04 | Grad: 1.27 | 0.03s/step | 35216 tok/s | GPU: 20.0GB free

  [Eval] Step 100 | Val Loss: 7.0926 | (20 batches, 0.1s)
  New best! Saved to checkpoints/gpt2_gpu/best.npz (0.5s)
```

What happened:

1. The trainer loaded every large `.txt` file in `data/` and split the tokens 90/10 into training and validation.
2. Each step ran a forward pass, a loss, a backward pass and one optimizer update, all on the GPU.
3. Every 100 steps it measured the validation loss and saved `best.npz` when the loss improved.
4. At the end it saved `final.npz` and printed three short samples.

After 200 steps the validation loss is about 6.9 and the samples are word salad. That is expected for a few seconds of training. [Training Guide](Training-Guide.md#reading-the-log) explains each field of the log line.

## Generate text

```bash
python scripts/generate_gpu.py --checkpoint checkpoints/gpt2_gpu/best.npz --prompt "The "
```

The script reads the model shape from the checkpoint and the tokenizer from the same folder, so the checkpoint path is all it needs.

## Continue a run

```bash
python training/train_gpt2_gpu.py --max_iters 1000 --resume checkpoints/gpt2_gpu/final.npz
```

`--max_iters` is the total for the whole run, not the number of extra steps. This command continues from step 201 to step 1000.

## What was written

| File | Contents |
|---|---|
| `checkpoints/gpt2_gpu/tokenizer.json` | The BPE tokenizer |
| `checkpoints/gpt2_gpu/best.npz` | The weights with the lowest validation loss so far |
| `checkpoints/gpt2_gpu/final.npz` | The weights at the last step |

Each Small checkpoint is about 1.1 GB, because it also holds the optimizer state.

## Where next

- Do [Lab 1](Practice-Labs.md#lab-1-build-and-check) to practise what you just read.
- Read [Core Concepts](Core-Concepts.md) to see what happens inside one training step.
