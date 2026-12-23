# Cheat Sheet

[Home](index.md) · [Practice Labs](Practice-Labs.md)

Run everything from the repository root.

## Build and check

```text
python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt
make -f cuda/Makefile.cuda tensor_ops_cuda.so        # training kernels; ARCH=sm_89 etc. for other GPUs
make                                                 # C helpers and the fast tokenizer
python tests/test_train_smoke.py                     # must print PASS
```

## Data

```text
python scripts/download_data.py                      # WikiText-2 into data/
python scripts/download_data.py --list
python scripts/download_wikipedia.py --tokenize      # full English Wikipedia, tens of GB
--data_dir DIR        folder of .txt files over 0.1 MB (default: data)
--token_file FILE     binary token file, streamed
```

## Train

```text
python training/train_gpt2_gpu.py --max_iters 200 --eval_interval 100      # quick start, Small

Small    --d_model 768  --n_heads 12 --n_layers 12 --batch_size 32 --learning_rate 1.5e-4
Medium   --d_model 1024 --n_heads 16 --n_layers 24 --batch_size 8  --learning_rate 1e-4
             --warmup_steps 500 --grad_skip 10.0
Large    --d_model 1280 --n_heads 20 --n_layers 36 --batch_size 8  --learning_rate 6e-5
             --warmup_steps 500 --grad_skip 100 --fp16_cache
Tiny     --d_model 256  --n_heads 4  --n_layers 4  --batch_size 16
```

Rule: `n_heads = d_model / 64`.

## Options

```text
--max_iters N          total steps of the whole run          (500)
--batch_size N                                               (4)
--max_seq_len N                                              (256)
--learning_rate X      peak rate                             (3e-4)
--warmup_steps N       linear warmup                         (50)
--weight_decay X                                             (0.01)
--grad_clip X          clip the global gradient norm         (1.0)
--grad_skip X          skip the update above this norm       (off)
--accum_steps K        effective batch = batch_size × K      (1)
--dropout X                                                  (0.1)
--seed N               fixes init and data order
--log_interval N  --eval_interval N  --save_interval N       (10, 50, 100)
--checkpoint_dir DIR                                         (checkpoints/gpt2_gpu)
--resume FILE.npz      continue; keep --max_iters at the total
```

## Memory

```text
--recompute            less VRAM, about 15-20% slower
--fp16_cache           FP16 activation cache; use for Large
--bf16_mv              BF16 Adam moments; checked over 300 steps only
--fp16_mv              do not use: can diverge
Out of VRAM?           lower --batch_size, then --recompute, then --fp16_cache
```

## The log line

```text
Step 100/200 | Loss: 7.0199 (avg: 7.1228) | LR: 2.32e-04 | Grad: 1.27 | 0.03s/step | 35216 tok/s | GPU: 20.0GB free
               this batch   last 20 steps      this step      norm before clipping                    as the driver sees it
```

## Checkpoints

```text
checkpoints/gpt2_gpu/tokenizer.json     the tokenizer; delete to retrain
checkpoints/gpt2_gpu/best.npz           lowest validation loss
checkpoints/gpt2_gpu/step_<n>.npz       every --save_interval, except on evaluation steps
checkpoints/gpt2_gpu/final.npz          last step
keys: param_0..N   config   step   optimizer_t   optimizer_m_i   optimizer_v_i
```

## Generate

```text
python scripts/generate_gpu.py --checkpoint checkpoints/gpt2_gpu/best.npz --prompt "The "
    --max_new_tokens 50   --temperature 0.8   --num_samples 1   --seed N   --tokenizer FILE
```

## Tools

```text
python -m training.lr_finder --d_model 768 --n_heads 12 --n_layers 12
python benchmarks/benchmark_fair_e2e.py --configs small:4:256 --backends ours --reps 2
python tests/test_cuda.py        python tests/test_flash_attention.py
python tests/test_bf16_moments.py        python tests/test_oom_fails_loud.py
```

## Python

```text
from gpu_array import GpuArray, gpu, gpu_mem_info
g = GpuArray.from_numpy(a)          g = GpuArray.zeros(shape)
a = g.to_numpy(np.float32)          v = g.reshape(...)            g.free()
c = gpu.matmul(ga, gb)              gpu.sync()                    (x._parent or x).free()
free_gb, total_gb = gpu_mem_info()

from model.gpt_gpu import GPTGpu
model = GPTGpu(vocab_size, d_model, n_heads, n_layers, d_ff, max_seq_len, dropout=0.1)
model = GPTGpu.from_config(config)
logits = model.forward(x, training=False)            x: int array (B, S) -> logits (B, S, V)
model.backward(grad)       model.parameters()        model.count_parameters()

from training.optimizer_gpu import FusedAdamWGpu
opt = FusedAdamWGpu(model.parameters(), lr=3e-4, weight_decay=0.01, max_norm=1.0,
                    fp16_weights=model.fp16_weight_map())
loss, grad = gpu.cross_entropy(logits.reshape(B * S, V), targets)
grad_norm = opt.step()     opt.set_lr(lr)

from training.scheduler import CosineWarmupScheduler
sched = CosineWarmupScheduler(base_lr, warmup_steps, max_steps, min_lr);  sched.get_lr(step)

from model.save_load_gpu import save_checkpoint, load_checkpoint
save_checkpoint(model, path, config=config, step=step, optimizer=opt)
meta = load_checkpoint(model, path, optimizer=opt)   -> {'config': ..., 'step': ...}

from tokenizer import BPETokenizer
tok = BPETokenizer();  tok.train(text, vocab_size=8192);  tok.save(path);  tok.load(path)
ids = tok.encode(text);  text = tok.decode(ids);  len(tok)
ids 0-3: <PAD> <UNK> <BOS> <EOS>
```

## Token file format

```text
8 bytes       token count, little-endian uint64        struct.pack("<Q", n)
4 bytes each  token ids, little-endian uint32          array.array("I", ids).tofile(f)
```

## Reference numbers (RTX 3090, S=256)

```text
Small   B=4    27 ms/step   37,596 tok/s    2.7 GB
Small   B=40  172 ms/step   59,398 tok/s   11.2 GB
Medium  B=16  230 ms/step   17,833 tok/s   14.4 GB
Large   B=14  471 ms/step    7,616 tok/s   24.0 GB   (--fp16_cache)
```
