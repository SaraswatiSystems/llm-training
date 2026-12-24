"""CPU tests for the pure-Python parts of scripts/eval_downstream.py: unit/word alignment,
passage selection, the held-out range, baselines, greedy scoring, accuracy/SE arithmetic and
top-k ranking. A tiny fake tokenizer and a stub next-token function stand in for the model.

No GPU, no gpu_array import. Run:
    CUDA_VISIBLE_DEVICES= python3 tests/test_eval_downstream.py
"""
import array
import math
import os
import struct
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

import eval_downstream as ed  # noqa: E402

assert 'gpu_array' not in sys.modules, "importing eval_downstream must not load the GPU backend"

_passed = 0


def check(cond, msg):
    global _passed
    if not cond:
        raise AssertionError(msg)
    _passed += 1


class FakeTokenizer:
    """Same conventions as tokenizer/bpe.py: specials decode to '', a word's trailing
    whitespace and punctuation live in its last token."""
    TOKENS = ['<PAD>', '<UNK>', '<BOS>', '<EOS>',          # 0-3
              'The ', 'cat ', 'sat ', 'on ', 'the ',       # 4-8
              'mat.\n', 'mat ', 'ma', 't.\n', 'ts.\n',     # 9-13
              'dog ', 'St. ', 'it.\n', 'Paris.\n', 'x',    # 14-18
              'mat, ', 't ']                               # 19-20

    def decode(self, ids):
        return ''.join('' if i < 4 else self.TOKENS[i] for i in ids)

    def __len__(self):
        return len(self.TOKENS)


TOK = FakeTokenizer()
STR = ed.token_strings(TOK, len(TOK))
V = len(TOK)


def one_hot_fn(seq):
    """Stub model: emits the given token ids in order, whatever the context."""
    it = iter(seq)

    def fn(ids):
        lg = np.zeros(V)
        lg[next(it)] = 1.0
        return lg
    return fn


def test_units():
    check(STR[0] == '' and STR[9] == 'mat.\n', "token strings")
    # window starts inside a unit ('t.\n' is a tail): that fragment is skipped
    ids = [12, 4, 5, 11, 12, 6, 18]
    check(ed.find_units(ids, STR) == [(1, 2), (2, 3), (3, 5), (5, 6)], "units")
    # special token restarts the search and is in no unit
    # (the unit at index 0 is dropped: the window may begin inside it)
    ids = [4, 5, 3, 6, 7]
    check(ed.find_units(ids, STR) == [(1, 2), (3, 4), (4, 5)], "units across EOS")
    ids = [4, 5, 11, 3, 12, 6]   # unfinished 'ma' before EOS is in no unit
    check(ed.find_units(ids, STR) == [(1, 2), (4, 5), (5, 6)], "unit after EOS")


def test_target_word():
    check(ed.target_word([9], STR) == 'mat', "single-token target")
    check(ed.target_word([11, 12], STR) == 'mat', "two-token target")
    check(ed.target_word([17], STR) == 'Paris', "capitalised target")
    check(ed.target_word([10], STR) is None, "no full stop")
    check(ed.target_word([19], STR) is None, "comma")
    check(ed.target_word([15], STR) is None, "'St.' too short")
    check(ed.target_word([16], STR) is None, "'it.' too short")


def test_select_passage():
    ctx = [4, 5, 6, 7, 8]                       # 'The cat sat on the '
    w = np.array([14] + ctx + [11, 12] + [4, 5], dtype=np.uint32)
    p = ed.select_passage(w, STR, ctx_tokens=5, min_ctx=3)
    check(p is not None and p['word'] == 'mat', "passage found")
    check(p['context_ids'] == ctx and p['target_ids'] == [11, 12], "context/target alignment")
    check(TOK.decode(p['context_ids']) + TOK.decode(p['target_ids'])
          == 'The cat sat on the mat.\n', "context + target is the original text")
    check(all(isinstance(t, int) for t in p['context_ids'] + p['target_ids']), "JSON-safe ints")
    # an earlier target (index < ctx_tokens) is not used
    w = np.array([14, 4, 9] + ctx + [4, 5], dtype=np.uint32)
    check(ed.select_passage(w, STR, ctx_tokens=5, min_ctx=3) is None, "target too early")
    # context is capped at ctx_tokens and starts on a unit boundary
    w = np.array([4, 5, 6] + ctx + [9], dtype=np.uint32)
    p = ed.select_passage(w, STR, ctx_tokens=5, min_ctx=3)
    check(p['context_ids'] == ctx and p['offset_in_window'] == 3, "context capped")
    # two-token unit at the cap edge is not split: context shrinks to 4 tokens
    w = np.array([4, 11, 20, 6, 7, 8] + [9], dtype=np.uint32)   # 'The ma|t sat on the mat.'
    p = ed.select_passage(w, STR, ctx_tokens=4, min_ctx=3)
    check(p['context_ids'] == [6, 7, 8] and p['target_ids'] == [9], "no split unit in context")
    p = ed.select_passage(w, STR, ctx_tokens=5, min_ctx=3)
    check(p['context_ids'] == [11, 20, 6, 7, 8], "whole two-token unit when it fits")
    # context never crosses a special token; too-short context is rejected
    w = np.array([14, 4, 5, 6, 3, 8] + [9], dtype=np.uint32)
    check(ed.select_passage(w, STR, ctx_tokens=5, min_ctx=3) is None, "EOS shortens context")
    p = ed.select_passage(w, STR, ctx_tokens=5, min_ctx=1)
    check(p['context_ids'] == [8], "context starts after EOS")


def _write_tokens(path, toks):
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(toks)))
        f.write(array.array('I', toks).tobytes())


def test_sampling_and_split():
    sent = [4, 5, 6, 7, 8, 9]                   # 6 tokens, ends in 'mat.\n'
    n_train_marker = 21                         # id outside the vocab: must never be read
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 't.tokens')
        total = 6000
        toks = [n_train_marker] * 5400 + sent * 100
        _write_tokens(path, toks)
        a, b = ed.val_token_range(path, seq_len=8, chunk_size=100)
        check((a, b) == (5400, total), f"val range {a},{b}")
        ps, sel = ed.sample_passages(path, a, b, STR, n_passages=10, seed=7,
                                     ctx_tokens=6, slack=12)
        check(len(ps) == 10 and sel['window_tokens'] == 18, "ten passages")
        spans = sorted((p['file_token_offset'],
                        p['file_token_offset'] + len(p['context_ids']) + len(p['target_ids']))
                       for p in ps)
        check(all(s >= a and e <= b for s, e in spans), "passages inside the held-out range")
        check(all(spans[i][1] <= spans[i + 1][0] for i in range(len(spans) - 1)), "disjoint")
        for p in ps:
            o = p['file_token_offset']
            check(toks[o:o + len(p['context_ids'])] == p['context_ids'], "offset matches file")
            check(p['word'] == 'mat' and n_train_marker not in p['context_ids'], "content")
        ps2, _ = ed.sample_passages(path, a, b, STR, 10, 7, ctx_tokens=6, slack=12)
        check(ps == ps2, "fixed seed is deterministic")
        ps3, _ = ed.sample_passages(path, a, b, STR, 10, 8, ctx_tokens=6, slack=12)
        check([p['file_token_offset'] for p in ps3] != [p['file_token_offset'] for p in ps],
              "another seed gives another sample")
        ps4, sel4 = ed.sample_passages(path, a, b, STR, 10_000, 7, ctx_tokens=6, slack=12)
        check(len(ps4) <= sel4['windows_total'] == 600 // 18 and sel4['windows_tried'] == 33,
              "runs out of windows without error")


def test_greedy_and_scoring():
    check(ed.word_correct('mat.\n', 'mat'), "exact unit")
    check(ed.word_correct('mat ', 'mat') and ed.word_correct('mat, ', 'mat'), "other terminator")
    check(not ed.word_correct('mat', 'mat'), "unterminated word is not a match")
    check(not ed.word_correct('mats.\n', 'mat'), "longer word")
    check(not ed.word_correct('Mat.\n', 'mat'), "case-sensitive")
    check(not ed.word_correct('', 'mat') and not ed.word_correct('.\n', 'mat'), "no letters")
    # stops at the first unit-closing token even with budget left
    check(ed.greedy_word(one_hot_fn([10, 5]), [4], 2, STR) == [10], "early stop")
    # budget = number of target tokens
    check(ed.greedy_word(one_hot_fn([11, 11, 12]), [4], 2, STR) == [11, 11], "budget")
    # the model sees the context plus what it has generated
    seen = []

    def fn(ids):
        seen.append(list(ids))
        lg = np.zeros(V)
        lg[11 if len(ids) == 2 else 12] = 1.0
        return lg
    check(ed.greedy_word(fn, [4, 8], 2, STR) == [11, 12] and seen == [[4, 8], [4, 8, 11]],
          "autoregressive feed")


def _passage(ctx, tgt):
    return {'context_ids': ctx, 'target_ids': tgt, 'word': ed.target_word(tgt, STR)}


def test_evaluate_and_baselines():
    ps = [
        _passage([4, 10, 6, 7, 8], [9]),         # mat, in context
        _passage([4, 5, 6, 7, 8], [11, 12]),     # mat, not in context
        _passage([4, 5, 5, 14], [17]),           # Paris, not in context
        _passage([4, 10, 10, 14], [9]),          # mat, in context, most frequent ctx word
    ]
    # predictions: exact; 'mat ' (word ok, tokens differ); 'mat.\n' (wrong); 'mats.\n' (wrong)
    r = ed.evaluate_last_word(one_hot_fn([9, 10, 9, 11, 13]), ps, STR, n_examples=2)
    check(r['accuracy']['correct'] == 2 and r['accuracy']['n'] == 4, "accuracy count")
    check(abs(r['accuracy']['se'] - math.sqrt(0.5 * 0.5 / 4)) < 1e-12, "binomial SE")
    check(r['token_exact']['correct'] == 1, "token-exact is stricter")
    check(r['accuracy_target_in_context'] == ed.binomial(1, 2), "in-context split")
    check(r['accuracy_target_not_in_context'] == ed.binomial(1, 2), "not-in-context split")
    check(abs(r['target_tokens_mean'] - 1.25) < 1e-12, "mean target tokens")
    check(len(r['examples']) == 2 and r['examples'][0]['generated'] == 'mat.\n'
          and r['examples'][0]['correct'] is True, "examples are the first passages")
    b = ed.baselines(ps, STR)
    check(b['most_frequent_target_word']['word'] == 'mat'
          and b['most_frequent_target_word']['accuracy'] == 0.75, "most frequent target word")
    check(b['target_in_context_rate']['correct'] == 2, "target-in-context rate")
    check(b['most_frequent_context_word']['correct'] == 1, "most frequent context word")
    check(b['distinct_target_words'] == 2, "distinct targets")
    check('mat' in ed.context_words([4, 19], STR), "context word before a comma counts")

    x = ed.binomial(30, 100)
    check(x['accuracy'] == 0.3 and abs(x['se'] - math.sqrt(0.3 * 0.7 / 100)) < 1e-15, "SE")
    check(abs(x['ci95'][0] - (0.3 - 1.96 * x['se'])) < 1e-15, "CI")
    check(ed.binomial(0, 10)['se'] == 0.0 and ed.binomial(10, 10)['ci95'] == [1.0, 1.0], "edges")
    check(math.isnan(ed.binomial(0, 0)['accuracy']), "n = 0")


def test_topk():
    lg = np.array([
        [0.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.5],    # target 1: rank 0
        [0.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.5],    # target 4: rank 3
        [0.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.5],    # target 6: rank 5 -> not in top 5
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],    # all tied, target 0: rank 0 (argmax)
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],    # all tied, target 5: rank 5
        [np.nan] * 7,                            # non-finite: miss
    ], dtype=np.float32)
    tg = [1, 4, 6, 0, 5, 2]
    hits, bad = ed.topk_hits(lg, tg)
    check(hits == {1: 2, 5: 3} and bad == 1, f"top-k hits {hits} bad {bad}")
    check(ed.topk_hits(lg, tg, rows_per_block=2) == (hits, bad), "blocking does not matter")
    rs = np.random.RandomState(0)
    big = rs.randn(500, 50).astype(np.float32)
    tgt = rs.randint(0, 50, 500)
    h, _ = ed.topk_hits(big, tgt, rows_per_block=64)
    order = np.argsort(-big, axis=1, kind='stable')
    check(h[1] == int((order[:, 0] == tgt).sum()), "top-1 equals argmax")
    check(h[5] == int((order[:, :5] == tgt[:, None]).any(axis=1).sum()), "top-5 vs argsort")
    s = ed.summarise_topk([{1: 2, 5: 4}, {1: 4, 5: 8}], 8)
    check(abs(s['top1']['accuracy'] - 0.375) < 1e-12 and abs(s['top5']['accuracy'] - 0.75) < 1e-12,
          "pooled accuracy")
    check(abs(s['top1']['se_over_batches'] - np.std([0.25, 0.5], ddof=1) / math.sqrt(2)) < 1e-12,
          "SE over batches")


def test_presets_and_prompts():
    for name in ('small_s1024', 'medium_s1024', 'large_s1024', 'large_s1024_250k'):
        check(name in ed.PRESETS and ed.PRESETS[name]['max_seq_len'] == 1024, name)
    check(ed.PRESETS['large_s1024_250k']['checkpoint'].startswith('checkpoints/large_s1024_250k'),
          "250k checkpoint")
    import eval_full_val
    check('large_s1024_250k' not in eval_full_val.PRESETS, "eval_full_val presets untouched")
    check(len(ed.PROMPTS) == 8 and len(set(ed.PROMPTS)) == 8, "eight prompts")


if __name__ == '__main__':
    for fn in (test_units, test_target_word, test_select_passage, test_sampling_and_split,
               test_greedy_and_scoring, test_evaluate_and_baselines, test_topk,
               test_presets_and_prompts):
        fn()
        print(f"  ok {fn.__name__}")
    print(f"PASS: {_passed} checks")
