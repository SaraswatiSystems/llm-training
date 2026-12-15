# Checkpoints and Generation

[Home](index.md) · Previous: [Data and Tokenizer](Data-and-Tokenizer.md) · Next: [Model Architecture](Model-Architecture.md)

## What the trainer writes

All files go to `--checkpoint_dir` (default `checkpoints/gpt2_gpu`).

| File | Written when |
|---|---|
| `tokenizer.json` | Once, when the tokenizer is first trained |
| `best.npz` | At an evaluation step, when the validation loss is the lowest so far |
| `step_<n>.npz` | Every `--save_interval` steps, except on steps that are also evaluation steps |
| `final.npz` | At the end of the run |

With the defaults (`--eval_interval 50`, `--save_interval 100`) every save step is also an evaluation step, so no `step_<n>.npz` files appear. Choose intervals that do not divide each other, such as `--eval_interval 100 --save_interval 250`, to get them.

## What is inside a checkpoint

A checkpoint is a NumPy `.npz` file:

| Key | Contents |
|---|---|
| `param_0` ... `param_N` | The weights as FP32, in `model.parameters()` order |
| `config` | The model configuration, as JSON bytes |
| `step` | The training step |
| `optimizer_t`, `optimizer_m_i`, `optimizer_v_i` | The AdamW state |

You can read one with NumPy alone, without a GPU:

```python
import json
import numpy as np

with np.load("checkpoints/gpt2_gpu/final.npz") as data:
    config = json.loads(data["config"].tobytes().decode("utf-8"))
    step = int(data["step"][0])
    n_params = sum(data[k].size for k in data.files if k.startswith("param_"))

print(config)
# {'vocab_size': 8192, 'd_model': 768, 'n_heads': 12, 'n_layers': 12, 'd_ff': 3072,
#  'max_seq_len': 256, 'dropout': 0.1, 'recompute': False}
print(step, f"{n_params:,}")
# 200 91,552,256
```

Two things to know:

- **Size.** The file holds the weights and two optimizer arrays per weight, so it is about 12 bytes per parameter: 1.1 GB for Small.
- **Position, not names.** Weights are stored by their position in `model.parameters()`. A checkpoint loads only into a model built with the same configuration. A different shape raises `ValueError`.

## Resuming

```bash
python training/train_gpt2_gpu.py --max_iters 1000 --resume checkpoints/gpt2_gpu/final.npz
```

Pass the same model options as the first run and keep `--max_iters` at the total for the whole run. Details are in [Training Guide](Training-Guide.md#resuming).

## Generating text

```bash
python scripts/generate_gpu.py --checkpoint checkpoints/gpt2_gpu/best.npz --prompt "The "
```

| Option | Default | Meaning |
|---|---|---|
| `--checkpoint` | required | The `.npz` file |
| `--tokenizer` | next to the checkpoint | A `tokenizer.json` |
| `--prompt` | `"The "` | The text to continue |
| `--max_new_tokens` | 50 | Tokens to generate |
| `--temperature` | 0.8 | Above 0. Lower is safer, higher is more varied |
| `--num_samples` | 1 | How many continuations to print |
| `--seed` | none | Makes the sampling repeatable |

The script builds the model from the configuration stored in the checkpoint. You do not repeat `--d_model` and the other size options.

### How sampling works

For each new token the script runs the model on the last `max_seq_len` tokens, takes the scores for the last position, divides them by the temperature, turns them into probabilities, and draws one token. There is no top-k or top-p filter.

Each new token is a full forward pass over the whole context. This is simple and fine for samples; it is not a fast inference path.

### What to expect

Quality follows the validation loss. With an 8192-token vocabulary an untrained model starts at a loss a little above 9. Around 7 the output is frequent words in random order. Real sentences need a long run on a large corpus; the quick start will not get there.

## Generating from Python

```python
import json
import numpy as np

from model.gpt_gpu import GPTGpu
from model.save_load_gpu import load_checkpoint
from tokenizer import BPETokenizer
from training.train_gpt2_gpu import generate_text_gpu

ckpt = "checkpoints/gpt2_gpu/best.npz"
with np.load(ckpt) as data:
    config = json.loads(data["config"].tobytes().decode("utf-8"))

tok = BPETokenizer()
tok.load("checkpoints/gpt2_gpu/tokenizer.json")

model = GPTGpu.from_config(config)
load_checkpoint(model, ckpt)

print(generate_text_gpu(model, tok, "The ", max_tokens=30, temperature=0.8))
```

`load_checkpoint` also refreshes the FP16 shadow copies of the weights. If you ever set weights by hand, call `model.update_fp16_weights()` afterwards, or the model will run with stale copies.

## The other generator

`scripts/generate_text.py` reads the JSON checkpoints of the NumPy reference trainer. For checkpoints from `train_gpt2_gpu.py`, use `generate_gpu.py`.

## Where next

- [Lab 5](Practice-Labs.md#lab-5-open-a-checkpoint) and [Lab 7](Practice-Labs.md#lab-7-ask-the-model-for-the-next-token).
