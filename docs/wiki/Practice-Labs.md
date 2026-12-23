# Practice Labs

[Home](index.md) · [Cheat Sheet](Cheat-Sheet.md)

Nine labs, from beginner to advanced. Each lab has a goal, tasks, a way to check your work, and a hidden solution.

## How to use the labs

1. Build the project first: follow [Getting Started](Getting-Started.md) up to and including "Train your first model".
2. Open a terminal in the repository root. Run every command and every script from there.
3. For a Python lab, make a file such as `lab2.py` in the repository root and run it with `python lab2.py`.
4. Try every task before you open the solution. Use the linked guide and the [Cheat Sheet](Cheat-Sheet.md).
5. Run the "Check yourself" lines. If no `AssertionError` appears, you are right.

Every solution was run against release 1.0.0 on an RTX 3090; they were not re-run for later releases. Each Python solution is a complete program. The labs need under 2 GB of VRAM.

Training is not bit-reproducible, so your loss values will differ a little from the ones shown here.

| Lab | Topic | Level | Guide |
|---|---|---|---|
| 1 | Build and check | Beginner | [Getting Started](Getting-Started.md) |
| 2 | Train a tokenizer | Beginner | [Data and Tokenizer](Data-and-Tokenizer.md) |
| 3 | Your first GPU arrays | Beginner | [Python API](Python-API.md) |
| 4 | Train a small model | Intermediate | [Training Guide](Training-Guide.md) |
| 5 | Open a checkpoint | Intermediate | [Checkpoints and Generation](Checkpoints-and-Generation.md) |
| 6 | Resume a run | Intermediate | [Training Guide](Training-Guide.md#resuming) |
| 7 | Ask the model for the next token | Advanced | [Python API](Python-API.md) |
| 8 | Stream a token file | Advanced | [Data and Tokenizer](Data-and-Tokenizer.md#token-files-and-streaming) |
| 9 | A training loop by hand | Advanced | [Python API](Python-API.md#a-complete-training-step) |

Labs 5 to 8 use the model you train in Lab 4.

---

## Lab 1: Build and check

**Goal:** prove that the kernels are built, and see the trainer refuse a bad model shape.

**Tasks**

1. Run the smoke test.
2. Run the kernel correctness test.
3. Ask the trainer for a model with `--d_model 256 --n_heads 8` and read the error.
4. Work out the right number of heads for `--d_model 256`, and for `--d_model 512`.

**Check yourself**

- Task 1 ends with `PASS`.
- Task 3 ends with a line that starts with `ERROR: d_model / n_heads must be exactly 64`.

<details markdown="1">
<summary>Hint</summary>

The head size is fixed at 64, so `n_heads = d_model / 64`.

</details>

<details markdown="1">
<summary>Solution</summary>

```bash
python tests/test_train_smoke.py
python tests/test_cuda.py
python training/train_gpt2_gpu.py --d_model 256 --n_heads 8
```

```text
ERROR: d_model / n_heads must be exactly 64 (got 256 / 8). For example: --d_model 256 --n_heads 4, or --d_model 768 --n_heads 12.
```

`--d_model 256` needs 4 heads. `--d_model 512` needs 8 heads.

</details>

---

## Lab 2: Train a tokenizer

**Goal:** train a BPE tokenizer, encode a sentence, decode it again.

**Tasks**

1. Read the first 200,000 characters of `data/wikitext-2.txt`.
2. Train a `BPETokenizer` with a vocabulary of 1000.
3. Encode `"The history of the city"`. Print the ids, and the token string of each id.
4. Decode the ids and compare with the sentence.
5. Save the tokenizer, load it into a second object, and check that both encode the sentence the same way.

**Check yourself**

```text
assert len(tok) == 1000
assert tok.decode(ids) == "The history of the city"
assert tok2.encode("The history of the city") == ids
assert (tok.pad_id, tok.bos_id, tok.eos_id) == (0, 2, 3)
```

<details markdown="1">
<summary>Hint</summary>

`tok.vocab` is a dict from id to token string. `load` is a method on an empty tokenizer: `tok2 = BPETokenizer()`, then `tok2.load(path)`.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
from tokenizer import BPETokenizer

text = open("data/wikitext-2.txt", encoding="utf-8").read()[:200_000]

tok = BPETokenizer()
tok.train(text, vocab_size=1000)
print("vocabulary size:", len(tok))

ids = tok.encode("The history of the city")
print(ids)
print([tok.vocab[i] for i in ids])
print(repr(tok.decode(ids)))

tok.save("lab2_tokenizer.json")
tok2 = BPETokenizer()
tok2.load("lab2_tokenizer.json")

assert len(tok) == 1000
assert tok.decode(ids) == "The history of the city"
assert tok2.encode("The history of the city") == ids
assert (tok.pad_id, tok.bos_id, tok.eos_id) == (0, 2, 3)
```

The token strings are:

```text
['The ', 'hi', 'story ', 'of ', 'the ', 'c', 'it', 'y']
```

</details>

**Think about it:** "city" was split into three pieces and "the" was not. Why? Train with a vocabulary of 4000 and look again.

---

## Lab 3: Your first GPU arrays

**Goal:** move data to the GPU, multiply two matrices there, bring the result back.

**Tasks**

1. Make two random float32 NumPy matrices, of shapes `(64, 128)` and `(128, 32)`.
2. Copy both to the GPU.
3. Multiply them with `gpu.matmul`, then call `gpu.sync()`.
4. Copy the result back and print the largest difference from NumPy's `a @ b`.
5. Make a reshaped view of the result and find out which array owns its memory.
6. Free the three arrays.

**Check yourself**

```text
assert gc.shape == (64, 32)
assert np.allclose(c, a @ b, atol=0.05)
assert view._parent is gc
```

<details markdown="1">
<summary>Hint</summary>

`GpuArray.from_numpy(a)` copies to the GPU. `x.to_numpy(np.float32)` copies back. A view made by `reshape` keeps its owner in `_parent`.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
import numpy as np
from gpu_array import GpuArray, gpu, gpu_mem_info

rng = np.random.default_rng(0)
a = rng.standard_normal((64, 128)).astype(np.float32)
b = rng.standard_normal((128, 32)).astype(np.float32)

ga = GpuArray.from_numpy(a)
gb = GpuArray.from_numpy(b)
gc = gpu.matmul(ga, gb)
gpu.sync()

c = gc.to_numpy(np.float32)
print(gc)
print("largest difference from NumPy:", float(np.abs(c - a @ b).max()))

free_gb, total_gb = gpu_mem_info()
print(f"{free_gb:.1f} GB free of {total_gb:.1f} GB")

assert gc.shape == (64, 32)
assert np.allclose(c, a @ b, atol=0.05)

view = gc.reshape(32, 64)
assert view._parent is gc

for x in (ga, gb, gc):
    x.free()
```

</details>

**Think about it:** the difference from NumPy is about 0.01, not 1e-6. Read [Operations](Python-API.md#operations) to see why.

---

## Lab 4: Train a small model

**Goal:** train a 5.3M-parameter model for 300 steps and read the log.

**Setup:** reuse the tokenizer from the quick start, which saves two minutes:

```bash
mkdir -p checkpoints/lab4
cp checkpoints/gpt2_gpu/tokenizer.json checkpoints/lab4/
```

**Tasks**

1. Train a model with `d_model` 256, 4 layers and batch size 16 for 300 steps, evaluating every 100 steps, into `checkpoints/lab4`.
2. From the log, write down the number of parameters, the number of training batches, and the three validation losses.
3. Find the learning rate at step 50 and at step 300. Explain both numbers.
4. List the files in `checkpoints/lab4`. Explain why there is no `step_100.npz`.

**Check yourself**

- The log says `Total parameters: 5,330,432 (5.3M)`.
- The validation loss falls at each evaluation, to about 6.7.
- `checkpoints/lab4` holds `best.npz`, `final.npz` and `tokenizer.json`.

<details markdown="1">
<summary>Hint</summary>

Remember the head rule from Lab 1. The checkpoint folder is `--checkpoint_dir`.

</details>

<details markdown="1">
<summary>Solution</summary>

```bash
python training/train_gpt2_gpu.py --d_model 256 --n_heads 4 --n_layers 4 --batch_size 16 \
    --max_iters 300 --eval_interval 100 --checkpoint_dir checkpoints/lab4
```

```text
  Train batches: 599
  Total parameters: 5,330,432 (5.3M)
  [Eval] Step 100 | Val Loss: 7.0516 | (20 batches, 0.1s)
  [Eval] Step 200 | Val Loss: 6.8234 | (20 batches, 0.1s)
  [Eval] Step 300 | Val Loss: 6.7371 | (20 batches, 0.1s)
```

The learning rate is 3.00e-04 at step 50, the end of the 50-step warmup. It is 3.00e-05 at step 300, the end of the cosine curve, which stops at 10% of the peak.

There is no `step_100.npz` because periodic checkpoints are skipped on steps that are also evaluation steps. With `--save_interval 100` and `--eval_interval 100`, every save step is one.

</details>

---

## Lab 5: Open a checkpoint

**Goal:** read a checkpoint with NumPy alone and understand what it holds.

**Setup:** `checkpoints/lab4/final.npz` from Lab 4.

**Tasks**

1. Open the file with `np.load`.
2. Decode the model configuration and print it.
3. Print the step number.
4. Count the weight arrays, and the total number of parameters in them.
5. Print the shape of `param_0`. Which weight is it?

**Check yourself**

```text
assert step == 300
assert config["d_model"] == 256 and config["n_layers"] == 4
assert shape0 == (config["vocab_size"], config["d_model"])
```

<details markdown="1">
<summary>Hint</summary>

`config` is stored as bytes, so decode it: `data["config"].tobytes().decode("utf-8")`, then `json.loads`. `step` is an array with one element.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
import json
import numpy as np

path = "checkpoints/lab4/final.npz"
with np.load(path) as data:
    config = json.loads(data["config"].tobytes().decode("utf-8"))
    step = int(data["step"][0])
    keys = [k for k in data.files if k.startswith("param_")]
    n_params = sum(data[k].size for k in keys)
    shape0 = data["param_0"].shape

print(config)
print("step:", step)
print("tensors:", len(keys), "parameters:", f"{n_params:,}")
print("param_0 shape:", shape0)

assert step == 300
assert config["d_model"] == 256 and config["n_layers"] == 4
assert shape0 == (config["vocab_size"], config["d_model"])
```

It prints 53 arrays and 5,330,432 parameters, the same number the trainer printed. `param_0` is the token embedding matrix, which is also the output projection.

</details>

**Think about it:** the file is 64 MB, but 5.3M float32 weights are 21 MB. What is the rest?

---

## Lab 6: Resume a run

**Goal:** continue the Lab 4 run to 600 steps, and predict the learning rate before you see it.

**Tasks**

1. With `CosineWarmupScheduler`, compute the learning rate at steps 1, 25, 50, 300 and 600 of a 600-step run with a peak of 3e-4, 50 warmup steps and a minimum of 10% of the peak.
2. Resume from `checkpoints/lab4/final.npz` with a total of 600 steps.
3. Compare the `LR` of the first log line after resuming with your prediction.

**Check yourself**

```text
assert abs(sched.get_lr(25) - 1.5e-4) < 1e-12
assert abs(sched.get_lr(50) - 3e-4) < 1e-12
assert abs(sched.get_lr(600) - 3e-5) < 1e-12
```

The resumed run prints `Starting training for 300 steps (steps 301 to 600)`.

<details markdown="1">
<summary>Hint</summary>

`--max_iters` is the total for the whole run. Repeat the model options of Lab 4.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
from training.scheduler import CosineWarmupScheduler

base = 3e-4
sched = CosineWarmupScheduler(base_lr=base, warmup_steps=50, max_steps=600, min_lr=base * 0.1)
for step in (1, 25, 50, 300, 325, 600):
    print(step, f"{sched.get_lr(step):.2e}")

assert abs(sched.get_lr(25) - 1.5e-4) < 1e-12
assert abs(sched.get_lr(50) - base) < 1e-12
assert abs(sched.get_lr(600) - 3e-5) < 1e-12
```

```bash
python training/train_gpt2_gpu.py --d_model 256 --n_heads 4 --n_layers 4 --batch_size 16 \
    --max_iters 600 --eval_interval 100 --checkpoint_dir checkpoints/lab4 \
    --resume checkpoints/lab4/final.npz
```

```text
  Resumed at step 300 in 0.0s
Starting training for 300 steps (steps 301 to 600)...
  Step   310/600 | Loss: 6.6854 (avg: 6.6756) | LR: 1.77e-04 | ...
  [Eval] Step 600 | Val Loss: 6.4702 | (20 batches, 0.1s)
```

</details>

**Think about it:** Lab 4 ended at a learning rate of 3.00e-05, and the resumed run starts near 1.8e-04. Why did the rate jump up? What would you do differently in Lab 4 if you planned 600 steps from the start?

---

## Lab 7: Ask the model for the next token

**Goal:** load a trained model in Python and read its prediction directly, without sampling.

**Setup:** `checkpoints/lab4/best.npz`.

**Tasks**

1. Read the configuration from the checkpoint and build the model from it.
2. Load the weights and the tokenizer.
3. Encode the prompt `"The city of "` and run one forward pass with `training=False`.
4. Take the scores of the last position and print the five most likely next tokens.

**Check yourself**

```text
assert last.shape == (config["vocab_size"],)
assert np.isfinite(last).all()
```

<details markdown="1">
<summary>Hint</summary>

`model.forward` takes a NumPy integer array of shape `(1, S)` and returns logits of shape `(1, S, V)`. The prediction for the next token is at position `-1`.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
import json
import os
import numpy as np

from model.gpt_gpu import GPTGpu
from model.save_load_gpu import load_checkpoint
from tokenizer import BPETokenizer

ckpt = "checkpoints/lab4/best.npz"
with np.load(ckpt) as data:
    config = json.loads(data["config"].tobytes().decode("utf-8"))

tok = BPETokenizer()
tok.load(os.path.join(os.path.dirname(ckpt), "tokenizer.json"))

model = GPTGpu.from_config(config)
meta = load_checkpoint(model, ckpt)
print("loaded step", meta["step"])

ids = tok.encode("The city of ")
x = np.array([ids], dtype=np.int64)
logits = model.forward(x, training=False)
last = logits.to_numpy(np.float32)[0, -1, :]
logits.free()

top = np.argsort(last)[::-1][:5]
for i in top:
    print(repr(tok.vocab[int(i)]), round(float(last[i]), 2))

assert last.shape == (config["vocab_size"],)
assert np.isfinite(last).all()
```

After 600 steps the output looks like this:

```text
'the ' 10.68
'a ' 8.21
'his ' 7.21
'" ' 6.75
'two ' 6.6
```

</details>

The model has learned which words are frequent. It has not yet learned much about what follows "city of".

---

## Lab 8: Stream a token file

**Goal:** write a binary token file and train from it.

**Setup:** the tokenizer in `checkpoints/lab4`.

**Tasks**

1. Tokenize the first 2,000,000 characters of `data/wikitext-2.txt`.
2. Write the ids to `data/lab8.tokens` in the token-file format.
3. Read the header back with `read_token_file_header` and check the count.
4. Train the Lab 4 model shape from the file for 100 steps.
5. Read the first lines of the log. Is sequence packing on? How many validation batches are there?

**Check yourself**

```text
assert read_token_file_header("data/lab8.tokens") == len(ids)
```

The training log starts with `Streaming mode: data/lab8.tokens`.

<details markdown="1">
<summary>Hint</summary>

The header is `struct.pack("<Q", count)`. The ids are unsigned 32-bit integers: `array.array("I", ids).tofile(f)`.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
import array
import struct

from data.streaming_dataset import read_token_file_header
from tokenizer import BPETokenizer

tok = BPETokenizer()
tok.load("checkpoints/lab4/tokenizer.json")

text = open("data/wikitext-2.txt", encoding="utf-8").read()[:2_000_000]
ids = tok.encode(text)

with open("data/lab8.tokens", "wb") as f:
    f.write(struct.pack("<Q", len(ids)))
    array.array("I", ids).tofile(f)

print(f"{len(ids):,} tokens written")
assert read_token_file_header("data/lab8.tokens") == len(ids)
```

```bash
python training/train_gpt2_gpu.py --d_model 256 --n_heads 4 --n_layers 4 --batch_size 16 \
    --max_iters 100 --checkpoint_dir checkpoints/lab4 --token_file data/lab8.tokens
```

```text
Streaming mode: data/lab8.tokens
  Sequence packing: disabled (no EOS separators)
  Train batches: ~122
  Val batches:   ~0
```

Packing is off because the file has no end-of-document tokens. There are no validation batches because the file, about 500,000 tokens, is too small: see [What changes in streaming mode](Data-and-Tokenizer.md#what-changes-in-streaming-mode).

</details>

---

## Lab 9: A training loop by hand

**Goal:** write the whole training loop yourself, without the trainer script.

**Tasks**

1. Build a model with a vocabulary of 512, `d_model` 256, 4 heads, 2 layers, sequence length 64, and no dropout.
2. Build a `FusedAdamWGpu` optimizer with a learning rate of 3e-3 and no weight decay.
3. Make a batch of 8 "counting" sequences: each token is the previous token plus 1, modulo 512.
4. Run 40 steps: forward, cross-entropy, backward, optimizer step, sync. Free what you allocate.
5. Print the loss and the gradient norm every 10 steps.

**Check yourself**

```text
assert losses[-1] < losses[0] * 0.5
```

<details markdown="1">
<summary>Hint</summary>

Follow [A complete training step](Python-API.md#a-complete-training-step). The gradient returned by `gpu.cross_entropy` is 2-D. Reshape it to `(B, S, V)` for `model.backward`, and free its owner with `(grad._parent or grad).free()`.

</details>

<details markdown="1">
<summary>Solution</summary>

```python
import numpy as np

from gpu_array import GpuArray, gpu
from model.gpt_gpu import GPTGpu
from training.optimizer_gpu import FusedAdamWGpu

V, D, H, L, S, B = 512, 256, 4, 2, 64, 8
model = GPTGpu(V, D, H, L, 4 * D, S, dropout=0.0)
opt = FusedAdamWGpu(model.parameters(), lr=3e-3, weight_decay=0.0, max_norm=1.0,
                    fp16_weights=model.fp16_weight_map())
print(f"{model.count_parameters():,} parameters")

# Counting data: each token is the previous one plus 1.
start = np.random.default_rng(0).integers(0, V, size=(B, 1))
seq = (start + np.arange(S + 1)) % V
x, y = seq[:, :-1], seq[:, 1:]

losses = []
for step in range(40):
    logits = model.forward(x, training=False)
    targets = GpuArray.from_numpy_int32(y.ravel().astype(np.int32))
    loss, grad = gpu.cross_entropy(logits.reshape(B * S, V), targets)
    targets.free()
    model.backward(grad.reshape(B, S, V))
    (grad._parent or grad).free()
    grad_norm = opt.step()
    gpu.sync()
    logits.free()
    losses.append(float(loss))
    if step % 10 == 0 or step == 39:
        print(f"step {step:2d}  loss {losses[-1]:.3f}  grad norm {grad_norm:.2f}")

assert losses[-1] < losses[0] * 0.5
```

```text
1,728,000 parameters
step  0  loss 6.978  grad norm 6.84
step 10  loss 0.012  grad norm 0.05
step 20  loss 0.017  grad norm 0.06
step 30  loss 0.020  grad norm 0.05
step 39  loss 0.007  grad norm 0.01
```

</details>

**Think about it:** the first loss is near 7, and the natural logarithm of 512 is 6.24. Why does a model that knows nothing start close to the logarithm of the vocabulary size?

---

## Clean up

```bash
rm -r checkpoints/lab4
rm data/lab8.tokens
```

## What to try next

- Train GPT-2 Small for a few thousand steps with the recipe in [Training Guide](Training-Guide.md#recipes) and watch the samples change.
- Repeat Lab 4 with `--recompute`, then with `--bf16_mv`, and compare `tok/s` and free VRAM.
- Run the benchmark in [Performance](Performance.md#reproduce-it) and compare with the table.
