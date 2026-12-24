#!/usr/bin/env python3
"""Downstream evaluation of a from-scratch GPT-2 Wikipedia checkpoint (model-card numbers
beyond validation loss). Everything is measured on the HELD-OUT validation split only: the
token range that data.streaming_dataset.create_streaming_dataloaders gives to the validation
loader (the last ~10% of the token file, split rounded down to a 500,000-token chunk), which
the trainer never reads.

  1. last_word: LAMBADA-style last-word prediction built from our own held-out text (the
     tokenizer is custom, V=8192, and no external dataset is available offline, so this is
     NOT the LAMBADA benchmark and is not comparable with published LAMBADA numbers).
       * "word" = one tokenizer pre-token unit (regex \\S+\\s? in tokenizer/bpe.py; BPE tokens
         never cross a unit, and the unit's trailing whitespace and punctuation are fused into
         its last token). A target is a unit whose text is  [A-Za-z][a-z]{2,} + "." +
         whitespace, i.e. a sentence-final word of >= 3 letters; the word is its letters.
       * context = up to --ctx_tokens tokens before the target, taken from the token file
         as is (no re-encoding), starting at a unit boundary, never crossing a special token.
       * greedy decode of at most len(target tokens) tokens, stopping at the first token
         that ends in whitespace. Correct = the generated text starts with exactly the
         target letters followed by a non-letter (case-sensitive). token_exact (stricter)
         = generated ids equal the target ids, punctuation and whitespace included.
       * passages are not human-filtered for guessability (LAMBADA's are).
       * baselines: most frequent target word (in-sample, so an upper bound for that
         strategy), most frequent context word, and the rate at which the target word
         already occurs in the context (the ceiling of any copy strategy).
  2. next_token: top-1 / top-5 next-token accuracy over the same strided validation batches
     as scripts/eval_full_val.py (same loader, same stride rule), ties broken to the lowest
     token id (as argmax does).
  3. samples: a fixed list of neutral encyclopaedic prompts, greedy and one seeded sample
     each, written to the JSON unselected.

One GPU job at a time: do not run while training is in progress. No network access.

  python scripts/eval_downstream.py --preset small_s1024
  python scripts/eval_downstream.py --preset medium_s1024
  python scripts/eval_downstream.py --preset large_s1024_250k
"""
import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Reused, not copied. Importing eval_full_val does not open the CUDA context.
from eval_full_val import PRESETS as _FULL_VAL_PRESETS, _flatten, _next_logits, generate  # noqa: E402

PRESETS = dict(_FULL_VAL_PRESETS)
# Large S=1024 after the +50k accumulation resume (250K steps; the v1.1.0 release).
PRESETS['large_s1024_250k'] = dict(_FULL_VAL_PRESETS['large_s1024'],
                                   checkpoint='checkpoints/large_s1024_250k_accum4/best.npz',
                                   logged_val=None)

PROMPTS = [
    "The history of the city",
    "In mathematics, a prime number is",
    "The river flows through",
    "She was born in 1952 in",
    "The album was released in",
    "The species is found in",
    "The university was founded in",
    "During the Second World War, the",
]

HEADER_SIZE = 8            # data.streaming_dataset.StreamingDataset.HEADER_SIZE (uint64 count)
CHUNK_SIZE = 500_000       # the trainer's chunk_size; fixes the split point
TARGET_RE = re.compile(r'^([A-Za-z][a-z]{2,})\.\s+$')
WORD_RE = re.compile(r'[A-Za-z]+')
LEAD_WORD_RE = re.compile(r'[A-Za-z]+')


# ----------------------------------------------------------------------------
# Pure-Python / NumPy parts (CPU-testable: tests/test_eval_downstream.py)
# ----------------------------------------------------------------------------

def token_strings(tokenizer, vocab_size):
    """Decoded text of every token id. Special tokens decode to ''."""
    return [tokenizer.decode([i]) for i in range(vocab_size)]


def ends_unit(tok_str):
    """True if this token closes a tokenizer pre-token unit (ends in whitespace)."""
    return bool(tok_str) and tok_str[-1].isspace()


def find_units(ids, tok_strs):
    """Split a token window into complete pre-token units.

    Returns [(start, end)] (end exclusive). Only units whose start is known are returned:
    the tokens before the first unit-closing token are skipped (the window may begin inside
    a unit), and so is an unfinished unit at the end. A special token (empty decode) closes
    nothing and is never part of a returned unit; the unit search restarts after it.
    """
    units = []
    start = None
    for i, t in enumerate(ids):
        s = tok_strs[t]
        if s == '':                # special token: document boundary
            start = i + 1
            continue
        if ends_unit(s):
            if start is not None:
                units.append((start, i + 1))
            start = i + 1
    return units


def target_word(ids, tok_strs):
    """Letters of a qualifying target unit, or None (see module docstring)."""
    m = TARGET_RE.match(''.join(tok_strs[t] for t in ids))
    return m.group(1) if m else None


def select_passage(window, tok_strs, ctx_tokens, min_ctx):
    """First qualifying (context, target) in a token window, or None.

    The target is the first qualifying unit that starts at index >= ctx_tokens. The context
    is the run of complete units ending right before it, at most ctx_tokens tokens, not
    crossing a special token; it must hold at least min_ctx tokens.
    """
    units = find_units(window, tok_strs)
    for ui, (s, e) in enumerate(units):
        if s < ctx_tokens:
            continue
        word = target_word(window[s:e], tok_strs)
        if word is None:
            continue
        c0 = s
        uj = ui - 1
        while uj >= 0 and units[uj][1] == c0 and s - units[uj][0] <= ctx_tokens:
            c0 = units[uj][0]
            uj -= 1
        if s - c0 < min_ctx:
            continue
        return {'context_ids': [int(t) for t in window[c0:s]],
                'target_ids': [int(t) for t in window[s:e]],
                'word': word, 'offset_in_window': int(c0)}
    return None


def val_token_range(token_file, seq_len=1024, train_split=0.9, chunk_size=CHUNK_SIZE):
    """[start, end) token range of the validation split, taken from the trainer's loader."""
    from data.streaming_dataset import create_streaming_dataloaders
    _train, val_loader = create_streaming_dataloaders(
        token_file, seq_len=seq_len, batch_size=1, chunk_size=chunk_size,
        train_split=train_split)
    ds = val_loader.dataset
    return int(ds.start_token), int(ds.end_token)


def sample_passages(token_file, val_start, val_end, tok_strs, n_passages, seed,
                    ctx_tokens=256, min_ctx=None, slack=256):
    """Up to n_passages disjoint passages from tokens [val_start, val_end) of the file.

    The range is cut into consecutive windows of ctx_tokens + slack tokens; windows are
    visited in a seeded random order and each yields at most one passage, so passages never
    overlap and none reads outside the range.
    """
    min_ctx = ctx_tokens // 2 if min_ctx is None else min_ctx
    width = ctx_tokens + slack
    n_slots = (val_end - val_start) // width
    data = np.memmap(token_file, dtype='<u4', mode='r', offset=HEADER_SIZE)
    order = np.random.RandomState(seed).permutation(n_slots)
    passages, tried = [], 0
    for slot in order:
        if len(passages) >= n_passages:
            break
        tried += 1
        a = val_start + int(slot) * width
        p = select_passage(np.asarray(data[a:a + width]), tok_strs, ctx_tokens, min_ctx)
        if p is not None:
            p['file_token_offset'] = a + p.pop('offset_in_window')
            passages.append(p)
    return passages, {'window_tokens': width, 'windows_total': int(n_slots),
                      'windows_tried': tried}


def greedy_word(next_logits_fn, context_ids, n_target_tokens, tok_strs):
    """Greedy-decode at most n_target_tokens tokens; stop when a token closes the unit."""
    ids = list(context_ids)
    new = []
    for _ in range(n_target_tokens):
        nxt = int(np.argmax(next_logits_fn(ids)))
        ids.append(nxt)
        new.append(nxt)
        if ends_unit(tok_strs[nxt]):
            break
    return new


def word_correct(gen_text, word):
    """Generated text starts with exactly `word`, followed by a non-letter."""
    m = LEAD_WORD_RE.match(gen_text)
    return bool(m) and m.group(0) == word and len(gen_text) > len(word)


def binomial(k, n):
    """Accuracy, binomial standard error and normal-approximation 95% interval."""
    if n == 0:
        return {'correct': 0, 'n': 0, 'accuracy': float('nan'), 'se': float('nan'),
                'ci95': [float('nan'), float('nan')]}
    p = k / n
    se = math.sqrt(p * (1.0 - p) / n)
    return {'correct': int(k), 'n': int(n), 'accuracy': p, 'se': se,
            'ci95': [max(0.0, p - 1.96 * se), min(1.0, p + 1.96 * se)]}


def context_words(context_ids, tok_strs):
    return WORD_RE.findall(''.join(tok_strs[t] for t in context_ids))


def baselines(passages, tok_strs):
    """Reference numbers that need no model (case-sensitive, like the model score)."""
    n = len(passages)
    targets = Counter(p['word'] for p in passages)
    top_word, top_count = targets.most_common(1)[0] if targets else (None, 0)
    in_ctx = most_freq_ctx = 0
    for p in passages:
        cw = Counter(context_words(p['context_ids'], tok_strs))
        if p['word'] in cw:
            in_ctx += 1
        if cw:
            best = max(cw.values())
            guess = min(w for w, c in cw.items() if c == best)   # deterministic tie-break
            most_freq_ctx += int(guess == p['word'])
    return {
        'most_frequent_target_word': dict(binomial(top_count, n), word=top_word,
                                          note='in-sample: upper bound for this strategy'),
        'most_frequent_context_word': binomial(most_freq_ctx, n),
        'target_in_context_rate': dict(binomial(in_ctx, n),
                                       note='ceiling of any copy-from-context strategy'),
        'distinct_target_words': len(targets),
    }


def evaluate_last_word(next_logits_fn, passages, tok_strs, n_examples=20):
    """Greedy last-word accuracy over the passages. Returns the result dict."""
    correct = exact = corr_in = n_in = 0
    examples = []
    for i, p in enumerate(passages):
        new = greedy_word(next_logits_fn, p['context_ids'], len(p['target_ids']), tok_strs)
        text = ''.join(tok_strs[t] for t in new)
        ok = word_correct(text, p['word'])
        in_ctx = p['word'] in context_words(p['context_ids'], tok_strs)
        correct += ok
        exact += int(new == p['target_ids'])
        n_in += in_ctx
        corr_in += int(ok and in_ctx)
        if i < n_examples:            # the first passages in sampling order, unselected
            ctx = ''.join(tok_strs[t] for t in p['context_ids'])
            examples.append({'context_tail': ctx[-200:], 'word': p['word'],
                             'generated': text, 'correct': bool(ok)})
    n = len(passages)
    return {
        'accuracy': binomial(correct, n),
        'token_exact': binomial(exact, n),
        'accuracy_target_in_context': binomial(corr_in, n_in),
        'accuracy_target_not_in_context': binomial(correct - corr_in, n - n_in),
        'target_tokens_mean': float(np.mean([len(p['target_ids']) for p in passages])) if n else float('nan'),
        'context_tokens_mean': float(np.mean([len(p['context_ids']) for p in passages])) if n else float('nan'),
        'examples': examples,
    }


def topk_hits(logits, targets, ks=(1, 5), rows_per_block=2048):
    """Hits per k for logits (N, V) against targets (N,).

    rank = number of tokens with a strictly larger logit, plus equal-logit tokens with a
    smaller id (argmax tie-break). A non-finite target logit is a miss.
    Returns ({k: hits}, n_non_finite_targets).
    """
    logits = np.asarray(logits)
    targets = np.asarray(targets, dtype=np.int64)
    n, v = logits.shape
    col = np.arange(v)[None, :]
    hits = {k: 0 for k in ks}
    bad = 0
    for a in range(0, n, rows_per_block):
        blk = logits[a:a + rows_per_block]
        tgt = targets[a:a + rows_per_block]
        t = blk[np.arange(blk.shape[0]), tgt][:, None]
        rank = (blk > t).sum(axis=1) + ((blk == t) & (col < tgt[:, None])).sum(axis=1)
        finite = np.isfinite(t[:, 0])
        bad += int((~finite).sum())
        for k in ks:
            hits[k] += int(((rank < k) & finite).sum())
    return hits, bad


def summarise_topk(per_batch_hits, tokens_per_batch, ks=(1, 5)):
    """Pooled accuracy plus the standard error over batches (as eval_full_val does for CE)."""
    out = {}
    n = len(per_batch_hits)
    for k in ks:
        acc = np.array([h[k] / tokens_per_batch for h in per_batch_hits], dtype=np.float64)
        out[f'top{k}'] = {
            'accuracy': float(acc.mean()) if n else float('nan'),
            'se_over_batches': float(acc.std(ddof=1) / math.sqrt(n)) if n > 1 else float('nan'),
        }
    return out


# ----------------------------------------------------------------------------
# GPU part
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preset', choices=sorted(PRESETS), required=True)
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--n_passages', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--max_batches', type=int, default=0,
                    help='stop next-token accuracy after this many strided batches '
                         '(0 = all of them, the same batches as eval_full_val)')
    ap.add_argument('--min_batches', type=int, default=2000,
                    help='stride = len(val)//min_batches, as in eval_full_val')
    ap.add_argument('--token_file', default='data/wikipedia/wikipedia_en.tokens')
    ap.add_argument('--ctx_tokens', type=int, default=256)
    ap.add_argument('--gen_tokens', type=int, default=60)
    ap.add_argument('--temperature', type=float, default=0.8)
    ap.add_argument('--top_k', type=int, default=40)
    args = ap.parse_args()

    cfg = dict(PRESETS[args.preset])
    if args.checkpoint:
        cfg['checkpoint'] = args.checkpoint
    ckpt = cfg['checkpoint']
    out = args.out or os.path.join('logs', f'eval_downstream_{args.preset}.json')

    # Imports open the CUDA context; keep them after argument parsing.
    from gpu_array import gpu, set_fp16_matmul
    from model.gpt_gpu import GPTGpu
    import model.gpt_gpu as gpt_gpu_mod
    from model.save_load_gpu import load_checkpoint
    from data.streaming_dataset import create_streaming_dataloaders
    from tokenizer import BPETokenizer

    tokenizer = BPETokenizer()
    tokenizer.load(os.path.join(os.path.dirname(ckpt), 'tokenizer.json'))
    V = len(tokenizer)
    S, B = cfg.get('eval_seq_len', cfg['max_seq_len']), cfg['batch_size']
    model_S = cfg['max_seq_len']
    tok_strs = token_strings(tokenizer, V)

    # Same call as the trainer and eval_full_val (unpacked validation, chunk_size 500_000).
    _train_loader, val_loader = create_streaming_dataloaders(
        args.token_file, seq_len=S, batch_size=B, chunk_size=CHUNK_SIZE)
    n_val = len(val_loader)
    stride = max(1, n_val // args.min_batches)
    val_start, val_end = int(val_loader.dataset.start_token), int(val_loader.dataset.end_token)
    print(f"[{args.preset}] {ckpt}  B={B} S={S}  val tokens [{val_start}, {val_end})  "
          f"val batches ~{n_val}  stride {stride}")

    # Model setup as in eval_full_val.main (performance defaults, as set by the trainer).
    model = GPTGpu.from_config({
        'vocab_size': V, 'd_model': cfg['d_model'], 'n_heads': cfg['n_heads'],
        'n_layers': cfg['n_layers'], 'd_ff': cfg['d_model'] * 4, 'max_seq_len': model_S,
        'dropout': 0.1, 'recompute': False,
    })
    gpu.create_stream()
    set_fp16_matmul(True)
    gpt_gpu_mod.USE_CUBLAS_ATTENTION = False
    gpt_gpu_mod.USE_FP16_ACTIVATIONS = True
    gpt_gpu_mod.FP16_CACHE = bool(cfg['fp16_cache'])
    meta = load_checkpoint(model, ckpt)
    print(f"  loaded, step {meta.get('step')}, params {model.count_parameters():,}")

    result = {
        'preset': args.preset, 'checkpoint': ckpt, 'checkpoint_step': meta.get('step'),
        'config': {k: cfg[k] for k in ('d_model', 'n_heads', 'n_layers', 'max_seq_len',
                                       'batch_size', 'fp16_cache')},
        'perf_defaults': {'fp16_matmul': True, 'USE_FP16_ACTIVATIONS': True,
                          'USE_CUBLAS_ATTENTION': False, 'FP16_CACHE': bool(cfg['fp16_cache'])},
        'token_file': args.token_file, 'val_token_range': [val_start, val_end],
        'seed': args.seed,
    }

    # 1. Last-word prediction.
    t0 = time.time()
    passages, sel = sample_passages(args.token_file, val_start, val_end, tok_strs,
                                    args.n_passages, args.seed, ctx_tokens=args.ctx_tokens)
    if len(passages) < args.n_passages:
        print(f"  WARNING: only {len(passages)} of {args.n_passages} passages found")
    lw = evaluate_last_word(lambda ids: _next_logits(model, ids), passages, tok_strs)
    lw.update({
        'definition': 'see scripts/eval_downstream.py docstring; own held-out Wikipedia '
                      'text, NOT the LAMBADA benchmark',
        'target_regex': TARGET_RE.pattern, 'ctx_tokens': args.ctx_tokens,
        'n_requested': args.n_passages, 'selection': sel,
        'baselines': baselines(passages, tok_strs), 'seconds': time.time() - t0,
    })
    result['last_word'] = lw
    a, b = lw['accuracy'], lw['baselines']
    print(f"  last word: {a['accuracy']:.4f} +- {a['se']:.4f} (n={a['n']})  "
          f"most-frequent-word {b['most_frequent_target_word']['accuracy']:.4f}  "
          f"target-in-context {b['target_in_context_rate']['accuracy']:.4f}  "
          f"{lw['seconds']:.0f}s")

    # 2. Next-token top-1 / top-5 over the strided validation batches.
    t0 = time.time()
    per_batch, idxs, bad = [], [], 0
    for i, (inp, tgt) in enumerate(val_loader):
        if i % stride:
            continue
        if args.max_batches and len(per_batch) >= args.max_batches:
            break
        if len(inp) != B or len(inp[0]) != S:
            # The accuracy divides by B*S per batch; the val loader drops short batches today.
            raise ValueError(f"val batch {i} has shape {len(inp)}x{len(inp[0])}, expected {B}x{S}")
        logits = model.forward(_flatten(inp), training=False, B=len(inp), S=len(inp[0]))
        arr = logits.to_numpy(np.float32).reshape(-1, V)
        (logits._parent or logits).free()
        hits, nb = topk_hits(arr, np.asarray(_flatten(tgt), dtype=np.int64))
        del arr
        per_batch.append(hits)
        idxs.append(i)
        bad += nb
        if len(per_batch) % 250 == 0:
            print(f"  {len(per_batch)} batches, top-1 "
                  f"{np.mean([h[1] for h in per_batch]) / (B * S):.4f}, {time.time() - t0:.0f}s")
    nt = summarise_topk(per_batch, B * S)
    nt.update({'stride': stride, 'n_batches': len(per_batch),
               'tokens': len(per_batch) * B * S, 'val_batches_total': n_val,
               'first_batch_index': idxs[0] if idxs else None,
               'last_batch_index': idxs[-1] if idxs else None,
               'max_batches': args.max_batches, 'non_finite_target_logits': bad,
               'seconds': time.time() - t0})
    result['next_token'] = nt
    print(f"  next token n={nt['n_batches']} top-1 {nt['top1']['accuracy']:.4f} +- "
          f"{nt['top1']['se_over_batches']:.4f}  top-5 {nt['top5']['accuracy']:.4f} +- "
          f"{nt['top5']['se_over_batches']:.4f}  {nt['seconds']:.0f}s")

    # 3. Fixed prompts, written unselected.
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
