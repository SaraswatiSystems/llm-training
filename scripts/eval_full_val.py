#!/usr/bin/env python3
"""Full-validation evaluation of a from-scratch GPT-2 checkpoint.

The trainer's in-run number is the mean over the FIRST 20 validation batches.
This script reuses the trainer's validation loader (same split, same batch
size, same GPU forward, same loss kernel, performance defaults ON) and reports

  * head20:  mean CE over the first 20 batches (should reproduce the log), and
  * strided: mean CE, standard error over batches and perplexity over every
             k-th batch of the WHOLE validation split (k chosen so that at
             least --min_batches batches are scored; the whole split if it is
             smaller),

plus fixed-prompt greedy and seeded sampled continuations. JSON goes to logs/.

One GPU job at a time: do not run while training is in progress.

  python scripts/eval_full_val.py --preset large
  python scripts/eval_full_val.py --preset medium
  python scripts/eval_full_val.py --preset small_s1024
  python scripts/eval_full_val.py --preset medium_s1024
  python scripts/eval_full_val.py --preset medium_s1024_eval256
  python scripts/eval_full_val.py --preset large_s1024
  python scripts/eval_full_val.py --preset large_s1024_eval256
"""
import argparse
import json
import math
import os
import sys
import time

sys.stdout.reconfigure(line_buffering=True)

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

PRESETS = {
    'large': dict(checkpoint='checkpoints/large_s256_100k/best.npz', d_model=1280, n_heads=20,
                  n_layers=36, max_seq_len=256, batch_size=8, fp16_cache=True,
                  logged_val=3.1147),
    'medium': dict(checkpoint='checkpoints/gpt2_medium_20261218_043914/best.npz', d_model=1024,
                   n_heads=16, n_layers=24, max_seq_len=256, batch_size=8, fp16_cache=False,
                   logged_val=3.1550),
    'small_s1024': dict(checkpoint='checkpoints/small_s1024_10k/best.npz', d_model=768,
                        n_heads=12, n_layers=12, max_seq_len=1024, batch_size=16,
                        fp16_cache=False, logged_val=3.4703),
    # Medium trained at S=1024 (B=4, 100k steps, 2026-12-19).
    'medium_s1024': dict(checkpoint='checkpoints/medium_s1024_100k/best.npz', d_model=1024,
                         n_heads=16, n_layers=24, max_seq_len=1024, batch_size=4,
                         fp16_cache=False, logged_val=2.8203),
    # Same checkpoint scored on S=256 windows at B=8 (the Medium S=256 validation batches).
    # The model keeps its 1024 positions; only the validation window is shorter. There is no
    # logged 20-batch value for this window, so head20 has nothing to reproduce.
    'medium_s1024_eval256': dict(checkpoint='checkpoints/medium_s1024_100k/best.npz',
                                 d_model=1024, n_heads=16, n_layers=24, max_seq_len=1024,
                                 eval_seq_len=256, batch_size=8, fp16_cache=False,
                                 logged_val=None),
    # Large trained at S=1024 (B=2, 200k steps, --fp16_cache, 2026-12-20).
    'large_s1024': dict(checkpoint='checkpoints/large_s1024_200k/best.npz', d_model=1280,
                        n_heads=20, n_layers=36, max_seq_len=1024, batch_size=2,
                        fp16_cache=True, logged_val=2.7263),
    # Same checkpoint scored on S=256 windows at B=8 (the 'large' preset's validation batches).
    # No logged 20-batch value for this window.
    'large_s1024_eval256': dict(checkpoint='checkpoints/large_s1024_200k/best.npz',
                                d_model=1280, n_heads=20, n_layers=36, max_seq_len=1024,
                                eval_seq_len=256, batch_size=8, fp16_cache=True,
                                logged_val=None),
}

PROMPTS = [
    "The history of the city",
    "In mathematics, a prime number is",
    "The river flows through",
    "She was born in 1952 in",
    "The album was released in",
]


def _flatten(rows):
    import array as _arr
    flat = _arr.array('i')
    for row in rows:
        if hasattr(row, 'tobytes'):      # same conversion as the trainer's eval loop
            flat.frombytes(row.tobytes())
        else:
            flat.extend(_arr.array('i', row))
    return flat


def _next_logits(model, ids):
    ctx = ids[-model.max_seq_len:]
    logits = model.forward(np.array([ctx], dtype=np.int64), training=False)
    last = logits.to_numpy(np.float32)[0, -1, :].astype(np.float64)
    (logits._parent or logits).free()
    return last


def generate(model, tokenizer, prompt, max_tokens, mode, temperature, top_k, seed):
    ids = list(tokenizer.encode(prompt)) or [0]
    n_prompt = len(ids)
    rng = np.random.RandomState(seed)
    for _ in range(max_tokens):
        last = _next_logits(model, ids)
        if mode == 'greedy':
            nxt = int(np.argmax(last))
        else:
            last = last / temperature
            if top_k and top_k < last.size:
                kth = np.partition(last, -top_k)[-top_k]
                last = np.where(last < kth, -np.inf, last)
            last = last - last.max()
            p = np.exp(last)
            p /= p.sum()
            nxt = int(rng.choice(p.size, p=p))
        ids.append(nxt)
    return {'text': tokenizer.decode(ids), 'new_token_ids': ids[n_prompt:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preset', choices=sorted(PRESETS), required=True)
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--token_file', default='data/wikipedia/wikipedia_en.tokens')
    ap.add_argument('--min_batches', type=int, default=2000)
    ap.add_argument('--stride', type=int, default=0, help='0 = len(val)//min_batches')
    ap.add_argument('--gen_tokens', type=int, default=60)
    ap.add_argument('--temperature', type=float, default=0.8)
    ap.add_argument('--top_k', type=int, default=40)
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    cfg = dict(PRESETS[args.preset])
    if args.checkpoint:
        cfg['checkpoint'] = args.checkpoint
    ckpt = cfg['checkpoint']
    out = args.out or os.path.join('logs', f'eval_full_val_{args.preset}.json')

    # Imports open the CUDA context; keep them after argument parsing.
    from gpu_array import GpuArray, gpu, gpu_mem_info, set_fp16_matmul  # noqa: F401
    from model.gpt_gpu import GPTGpu
    import model.gpt_gpu as gpt_gpu_mod
    from model.save_load_gpu import load_checkpoint
    from data.streaming_dataset import create_streaming_dataloaders
    from tokenizer import BPETokenizer
    from training.train_gpt2_gpu import compute_loss_and_grad_gpu

    tokenizer = BPETokenizer()
    tokenizer.load(os.path.join(os.path.dirname(ckpt), 'tokenizer.json'))
    S, B = cfg.get('eval_seq_len', cfg['max_seq_len']), cfg['batch_size']
    model_S = cfg['max_seq_len']

    # Same call as the trainer (unpacked validation, chunk_size 500_000).
    _train_loader, val_loader = create_streaming_dataloaders(
        args.token_file, seq_len=S, batch_size=B, chunk_size=500_000)
    n_val = len(val_loader)
    stride = args.stride or max(1, n_val // args.min_batches)
    print(f"[{args.preset}] {ckpt}  B={B} S={S}  val batches ~{n_val}  stride {stride}")

    model = GPTGpu.from_config({
        'vocab_size': len(tokenizer), 'd_model': cfg['d_model'], 'n_heads': cfg['n_heads'],
        'n_layers': cfg['n_layers'], 'd_ff': cfg['d_model'] * 4, 'max_seq_len': model_S,
        'dropout': 0.1, 'recompute': False,
    })
    # Performance defaults, as set by the trainer.
    gpu.create_stream()
    set_fp16_matmul(True)
    gpt_gpu_mod.USE_CUBLAS_ATTENTION = False
    gpt_gpu_mod.USE_FP16_ACTIVATIONS = True
    gpt_gpu_mod.FP16_CACHE = bool(cfg['fp16_cache'])
    meta = load_checkpoint(model, ckpt)
    print(f"  loaded, step {meta.get('step')}, params {model.count_parameters():,}")

    def batch_loss(inp, tgt):
        logits = model.forward(_flatten(inp), training=False, B=len(inp), S=len(inp[0]))
        loss, grad = compute_loss_and_grad_gpu(logits, _flatten(tgt))
        (logits._parent or logits).free()
        (grad._parent or grad).free()
        return float(loss)

    t0 = time.time()
    head, strided, idxs = [], [], []
    for i, (inp, tgt) in enumerate(val_loader):
        in_head = i < 20
        in_stride = i % stride == 0
        if not (in_head or in_stride):
            continue
        loss = batch_loss(inp, tgt)
        if in_head:
            head.append(loss)
        if in_stride:
            strided.append(loss)
            idxs.append(i)
            if len(strided) % 250 == 0:
                print(f"  {len(strided)} batches, running mean {np.mean(strided):.4f}, "
                      f"{time.time() - t0:.0f}s")
    eval_s = time.time() - t0

    a = np.array(strided, dtype=np.float64)
    n = int(a.size)
    mean = float(a.mean())
    se = float(a.std(ddof=1) / math.sqrt(n)) if n > 1 else float('nan')
    r1 = float(np.corrcoef(a[:-1], a[1:])[0, 1]) if n > 2 else float('nan')
    result = {
        'preset': args.preset, 'checkpoint': ckpt, 'checkpoint_step': meta.get('step'),
        'config': {k: cfg[k] for k in ('d_model', 'n_heads', 'n_layers', 'max_seq_len',
                                       'batch_size', 'fp16_cache')},
        'perf_defaults': {'fp16_matmul': True, 'USE_FP16_ACTIVATIONS': True,
                          'USE_CUBLAS_ATTENTION': False, 'FP16_CACHE': bool(cfg['fp16_cache'])},
        'token_file': args.token_file, 'val_batches_total': n_val,
        'logged_val_20_batches': cfg['logged_val'],
        'head20': {'n_batches': len(head), 'mean_ce': float(np.mean(head)),
                   'se': float(np.std(head, ddof=1) / math.sqrt(len(head)))},
        'strided': {
            'stride': stride, 'n_batches': n, 'tokens': n * B * S,
            'first_batch_index': idxs[0], 'last_batch_index': idxs[-1],
            'mean_ce': mean, 'se': se, 'std_over_batches': float(a.std(ddof=1)),
            'min': float(a.min()), 'max': float(a.max()),
            'non_finite': int((~np.isfinite(a)).sum()),
            'lag1_autocorr': r1,
            'perplexity': math.exp(mean),
            'perplexity_95ci': [math.exp(mean - 1.96 * se), math.exp(mean + 1.96 * se)],
        },
        'eval_seconds': eval_s,
    }
    if 'eval_seq_len' in cfg:
        result['config']['eval_seq_len'] = S
    print(f"  head20 {result['head20']['mean_ce']:.4f} (logged {cfg['logged_val']})")
    print(f"  strided n={n} CE {mean:.4f} +- {se:.4f} (SE)  ppl {math.exp(mean):.2f}  "
          f"lag1 r={r1:.3f}  {eval_s:.0f}s")

    samples = []
    for pi, prompt in enumerate(PROMPTS):
        g = generate(model, tokenizer, prompt, args.gen_tokens, 'greedy', 1.0, 0, 0)
        s = generate(model, tokenizer, prompt, args.gen_tokens, 'sample',
                     args.temperature, args.top_k, args.seed + pi)
        samples.append({'prompt': prompt, 'greedy': g['text'], 'sampled': s['text'],
                        'greedy_new_token_ids': g['new_token_ids'],
                        'sampled_new_token_ids': s['new_token_ids']})
        print(f"  [{prompt}] greedy: {g['text'][:160]!r}")
    result['samples'] = {'gen_tokens': args.gen_tokens, 'temperature': args.temperature,
                         'top_k': args.top_k, 'seed_base': args.seed, 'items': samples}

    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    tmp = out + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    os.replace(tmp, out)
    print(f"  wrote {out}")


if __name__ == '__main__':
    main()
