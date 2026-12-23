# Training Guide

[Home](index.md) · Previous: [Core Concepts](Core-Concepts.md) · Next: [Data and Tokenizer](Data-and-Tokenizer.md)

The trainer is one script, run from the repository root:

```bash
python training/train_gpt2_gpu.py [options]
```

## Recipes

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

Add `--max_iters` to set the length of the run; the default is only 500 steps. These are the recipes the released models were trained with, at context 256 (the 1024-context models used batch 16, 4 and 2). Each was run once, with one seed. On Large, a learning rate of 1e-4 stalled twice; use 6e-5. For Small, 1.5e-4 gave a lower loss than the default 3e-4.

A model small enough to train in seconds, useful for experiments and for the labs:

```bash
python training/train_gpt2_gpu.py --d_model 256 --n_heads 4 --n_layers 4 --batch_size 16
```

## Rules for model sizes

- `d_model / n_heads` must be exactly 64. The attention kernel is written for 64-dimensional heads.
- The feed-forward width is always `4 × d_model`.
- `--dropout` applies to the embeddings and inside every feed-forward block. There is no attention dropout.

The trainer refuses any other head size before it starts:

```text
ERROR: d_model / n_heads must be exactly 64 (got 256 / 8). For example: --d_model 256 --n_heads 4, or --d_model 768 --n_heads 12.
```

## Options

### Model

| Option | Default | Meaning |
|---|---|---|
| `--d_model` | 768 | Width of the model |
| `--n_heads` | 12 | Attention heads. Must be `d_model / 64` |
| `--n_layers` | 12 | Transformer blocks |
| `--max_seq_len` | 256 | Tokens per training sequence |
| `--vocab_size` | 8192 | Used only when a new tokenizer is trained |
| `--dropout` | 0.1 | Dropout rate |

### Training

| Option | Default | Meaning |
|---|---|---|
| `--batch_size` | 4 | Sequences per step |
| `--max_iters` | 500 | Total steps of the whole run |
| `--learning_rate` | 3e-4 | Peak learning rate |
| `--warmup_steps` | 50 | Steps of linear warmup |
| `--weight_decay` | 0.01 | AdamW weight decay |
| `--grad_clip` | 1.0 | Clip the global gradient norm to this value |
| `--grad_skip` | 0 (off) | After warmup, skip the update when the gradient norm is above this value |
| `--accum_steps` | 1 | Micro-batches per optimizer step |
| `--seed` | none | Fixes weight initialization and data order |

### Memory

| Option | Meaning |
|---|---|
| `--recompute` | Recompute feed-forward activations in backward. Less VRAM, about 15-20% slower |
| `--fp16_cache` | Store cached activations as FP16. Use it for Large |
| `--bf16_mv` | Store the Adam moments as BF16. Frees 4 bytes per parameter. Matched FP32 over 300 steps on Small, Medium and Large; no long run since the gradient fixes |

`--fp16_mv` also exists, only to reproduce a negative result: it can make training diverge. Do not use it. See [Memory and Precision](Memory-and-Precision.md).

### Data, logging and checkpoints

| Option | Default | Meaning |
|---|---|---|
| `--data_dir` | `data` | Folder of `.txt` files |
| `--token_file` | none | A binary token file, for streaming large corpora |
| `--checkpoint_dir` | `checkpoints/gpt2_gpu` | Where the tokenizer and checkpoints are written |
| `--resume` | none | A `.npz` checkpoint to continue from |
| `--log_interval` | 10 | Steps between log lines |
| `--eval_interval` | 50 | Steps between validation runs |
| `--save_interval` | 100 | Steps between `step_<n>.npz` checkpoints |

## Reading the log

```text
  Step   100/200 | Loss: 7.0199 (avg: 7.1228) | LR: 2.32e-04 | Grad: 1.27 | 0.03s/step | 35216 tok/s | GPU: 20.0GB free
```

| Field | Meaning |
|---|---|
| `Loss` | Cross-entropy of this step's batch |
| `avg` | Mean loss of the last 20 steps. Watch this one; single steps are noisy |
| `LR` | The learning rate used for this step |
| `Grad` | The global gradient norm before clipping |
| `s/step`, `tok/s` | Time of this step, and `batch_size × max_seq_len / time` |
| `GPU` | Free VRAM as the driver sees it |

```text
  [Eval] Step 100 | Val Loss: 7.0926 | (20 batches, 0.1s)
  New best! Saved to checkpoints/gpt2_gpu/best.npz (0.5s)
```

Validation uses at most 20 batches, so it is a quick estimate, not a full pass.

A healthy run shows `avg` falling and `Grad` settling near 1 after warmup. A `Grad` that keeps climbing is the first sign of divergence.

## The learning-rate schedule

The rate rises linearly from zero to `--learning_rate` over `--warmup_steps`, then follows a cosine curve down to 10% of `--learning_rate` at `--max_iters`.

For the quick start (3e-4, 50 warmup steps, 200 steps): step 10 uses 6.00e-05, step 50 uses 3.00e-04, step 200 uses 3.00e-05.

## Resuming

```bash
python training/train_gpt2_gpu.py --max_iters 1000 --resume checkpoints/gpt2_gpu/final.npz
```

- The checkpoint restores the weights, the optimizer state and the step number.
- Pass the same model options as the first run. The checkpoint is loaded into the model you describe on the command line, and a different shape is an error.
- Keep `--max_iters` at the total you want for the whole run. The schedule is computed from it, so changing it changes the learning rate at every remaining step.

## Stability

Four things keep Medium and Large stable:

- **Version 1.0.1 or later.** Version 1.0.0 computed wrong gradients in four places, and a Large run stalled at about 25,500 steps because of it.
- **A low learning rate and a long warm-up.** 1e-4 for Medium, 6e-5 for Large, with `--warmup_steps 500`. The default 3e-4 is too high for the larger models.
- **`--grad_skip`.** A bad batch can produce a huge gradient. Clipping would still apply it, in a smaller size, and it would still enter Adam's running averages. Skipping drops that step completely: the gradients are zeroed and nothing is updated.
- **A quiet GPU.** Do not run a second GPU job while training. VRAM pressure has caused divergence.

## Gradient accumulation

`--accum_steps K` runs K micro-batches before each optimizer step, so the effective batch is `batch_size × K` at the memory cost of `batch_size`. Use it when the batch you want does not fit.

Since 1.1.0 the accumulated gradient is as accurate as one micro-batch (1.0.1 lost precision here: about 7.6% gradient error at 8,192 tokens per update on Large, now 1.8%). On the default path keep each micro-batch near 2,048 tokens, or add `--carry_grad_scale`, which removes the FP16 underflow in the blocks at 0.6-1.0% step time.

To continue a finished run through unseen text, resume it with a larger `--max_iters` and `--data_skip_tokens N`, where N is the number of training tokens already consumed. Without it the stream starts again at the beginning of the token file.

## Finding a learning rate

```bash
python -m training.lr_finder --d_model 768 --n_heads 12 --n_layers 12
```

The finder raises the learning rate from 1e-7 to 1e-1 over 200 steps, prints the loss at each rate, suggests a value, and writes the table to `lr_finder.txt` in the checkpoint folder. Treat the suggestion as an upper bound: it comes from a short sweep, and the rates that proved stable over long runs are the ones in the recipes above.

## Where next

- [Data and Tokenizer](Data-and-Tokenizer.md) to train on your own text.
- [Lab 4](Practice-Labs.md#lab-4-train-a-small-model) to train a model and read its log.
