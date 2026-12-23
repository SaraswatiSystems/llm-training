# Tests and Troubleshooting

[Home](index.md) · Previous: [Performance](Performance.md) · Next: [Practice Labs](Practice-Labs.md)

## The tests

Each test is a standalone script. Run it from the repository root; it prints its result and exits with an error if something is wrong. There is no test runner to install.

| Command | What it checks | Needs |
|---|---|---|
| `python tests/test_train_smoke.py` | 20 training steps; the loss must fall | The training kernels |
| `python tests/test_cuda.py` | Kernel results against NumPy | The training kernels |
| `python tests/test_flash_attention.py` | The flash-attention kernels | The training kernels |
| `python tests/test_bf16_moments.py` | The BF16 Adam moments | The training kernels |
| `python tests/test_oom_fails_loud.py` | Running out of VRAM raises an error | The training kernels |
| `python tests/test_precision.py` | The number-format library | `make -f cuda/Makefile.cuda tensor_ops_precision.so` |
| `python tests/test_tensor_ops_c.py` | The C/OpenMP helpers | `make` |
| `python tests/test_blas.py` | The OpenBLAS wrapper | A system OpenBLAS |

Run the smoke test after every build and after every change to a kernel or a layer:

```bash
python tests/test_train_smoke.py
```

```text
loss 6.883 → 1.662 over 20 steps (0.1s)
PASS
```

The C sources also have their own small tests: `make test`.

## Why the out-of-memory test exists

An earlier version of the code printed a message when a CUDA call failed and carried on. A run that ran out of VRAM kept printing plausible-looking step lines, with wrong numbers. Now a failed call sets an error flag, and `gpu.sync()` raises at the end of the step. `tests/test_oom_fails_loud.py` protects that behaviour.

The lesson for your own code: call `gpu.sync()` once per step, and trust a run only if it does.

## Common problems

| Symptom | Cause and fix |
|---|---|
| `OSError: ... tensor_ops_cuda.so: cannot open shared object file` | The kernels are not built. Run `make -f cuda/Makefile.cuda tensor_ops_cuda.so` |
| `nvcc: command not found` | Install the CUDA Toolkit and put `nvcc` on your `PATH` |
| `ERROR: no training text found in 'data'` | Run `python scripts/download_data.py`, or point `--data_dir` at a folder of `.txt` files |
| `ERROR: d_model / n_heads must be exactly 64` | Choose `n_heads = d_model / 64` |
| `MemoryError: cudaMalloc(...) failed` | Out of VRAM. Lower `--batch_size`, add `--recompute`, or for Large add `--fp16_cache` |
| `ValueError: Tokenizer not found at ...` | Streaming mode needs `tokenizer.json` in `--checkpoint_dir`. Run a text-folder run first |
| `ValueError: Weight count mismatch` or `Shape mismatch` | The checkpoint was made with other model options. Pass the same `--d_model`, `--n_heads`, `--n_layers`, `--max_seq_len` |
| Tokenizer training takes many minutes | `tokenizer/bpe_fast.so` is missing. Run `make` |
| Loss becomes `nan` or jumps on Medium or Large | Check that you are not on 1.0.0. Use `--learning_rate 1e-4 --warmup_steps 500 --grad_skip 10.0` for Medium and `--learning_rate 6e-5 --warmup_steps 500` for Large, and make sure nothing else is using the GPU |
| The learning rate after `--resume` is not what you expect | `--max_iters` must be the total for the whole run, not the number of extra steps |
| No `[Eval]` lines in streaming mode | The token file is too small to leave validation batches |
| Another process sees the VRAM as full during training | Expected. Freed buffers go back to the trainer's pool, not to the driver |
| Samples are nonsense | The model is undertrained. Check the validation loss, not the samples |

## Diagnosing a run that diverges

1. Look at the `Grad` column. A norm that climbs from about 1 to 10 or more over a few hundred steps comes before the loss jump.
2. Lower the learning rate. Use 1e-4 for Medium and 6e-5 for Large.
3. Add `--grad_skip`, with enough `--warmup_steps` (500 for Medium and Large).
4. Check that no other job is using the GPU.
5. If you changed the model, run `tests/test_train_smoke.py` and check your new gradients against NumPy.

## Diagnosing a slow run

1. Check that `tok/s` matches the table in [Performance](Performance.md) for your model and batch size.
2. Check that nothing else is using the GPU: `nvidia-smi`.
3. Remove `--recompute` and `--fp16_cache` if you do not need the memory.
4. Raise `--batch_size`. Small batches are dominated by launch overhead.

## Reporting a problem

Include the full command, the first 30 lines of the log (they show the model, the data and the free VRAM), the GPU model, and the output of `python tests/test_train_smoke.py`.
