"""CPU tests for DocPackedStreamingDataLoader.

No GPU, no gpu_array import. Run:
    CUDA_VISIBLE_DEVICES= python3 tests/test_doc_packing_loader.py
"""
import array
import os
import random
import struct
import subprocess
import sys
import tempfile
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data import streaming_dataset as sd  # noqa: E402

EOS = 3
BASE_SHA = "725dc35"   # commit the default-path comparison is made against
POOL_BASE_SHA = "v1.1.1"   # last release before the row shuffle pool (contiguous batches)
REAL_TOKENS = os.path.join(ROOT, "data", "wikipedia", "wikipedia_en.tokens")

_passed = 0
_failed = 0


def check(cond, name):
    global _passed, _failed
    if cond:
        _passed += 1
    else:
        _failed += 1
        print("FAIL:", name)


def write_tokens(path, toks):
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(toks)))
        f.write(array.array('I', toks).tobytes())


def make_stream(doc_lens, first=10):
    """Documents of the given lengths (EOS included); every non-EOS token unique."""
    toks, nxt = [], first
    for n in doc_lens:
        toks.extend(range(nxt, nxt + n - 1))
        nxt += n - 1
        toks.append(EOS)
    return toks


def loader_for(tmp, toks, S, B=1, chunk=1000, shuffle=False, seed=None, name="t.tokens",
               pool=0, model_inputs=False):
    """pool = shuffle_batches; 0 (contiguous batches) unless a test asks for the pool."""
    path = os.path.join(tmp, name)
    write_tokens(path, toks)
    ds = sd._OffsetStreamingDataset(path, S, min(chunk, len(toks)), 0, len(toks))
    return sd.DocPackedStreamingDataLoader(ds, B, S, shuffle=shuffle, seed=seed,
                                           shuffle_batches=pool, model_inputs=model_inputs)


def rows(loader):
    out = []
    for inp, tgt, dids, meta in loader.iter_with_meta():
        for b in range(len(inp)):
            out.append((list(inp[b]), list(tgt[b]), list(dids[b]),
                        list(meta["doc_starts"][b]), meta["continues"][b],
                        list(meta["pos_ids"][b]), list(meta["target_mask"][b])))
    return out


def ref_docs_row(S, starts):
    """Same construction as _docs() in tests/test_flash_attention_packed_docs.py."""
    d = [0] * S
    for k, st in enumerate(sorted(starts)):
        for j in range(st, S):
            d[j] = k + 1
    return d


def check_row_invariants(r, S, tag):
    inp, tgt, dids, starts, cont, pos, mask = r
    check(len(inp) == S and len(tgt) == S and len(dids) == S and len(pos) == S
          and len(mask) == S, tag + " lengths")
    check(dids == ref_docs_row(S, starts), tag + " doc_ids match reference _docs")
    # A document start is exactly the position after an EOS (unique-token streams).
    exp_starts = [j for j in range(1, S) if inp[j - 1] == EOS]
    check(starts == exp_starts, tag + " starts follow EOS")
    exp_pos, p = [], 0
    for j in range(S):
        if j in starts:
            p = 0
        exp_pos.append(p)
        p += 1
    check(pos == exp_pos, tag + " pos_ids")
    check(mask == [0 if inp[j] == EOS else 1 for j in range(S)], tag + " target_mask")


def test_no_loss_no_dup(tmp):
    rng = random.Random(1)
    for S, chunk in ((64, 1000), (64, 97), (256, 500), (65, 64), (7, 5)):
        lens = [rng.choice([1, 2, 3, 30, 63, 64, 65, 200, 700]) for _ in range(60)]
        toks = make_stream(lens)
        got = rows(loader_for(tmp, toks, S, chunk=chunk))
        n = len(got)
        tag = "S=%d chunk=%d" % (S, chunk)
        check(n == (len(toks) - 1) // S, tag + " row count")
        flat_in = [t for r in got for t in r[0]]
        flat_tg = [t for r in got for t in r[1]]
        check(flat_in == toks[:n * S], tag + " inputs are the stream, in order, once")
        check(flat_tg == toks[1:n * S + 1], tag + " targets are inputs shifted by one")
        check(len(toks) - n * S <= S, tag + " at most S tokens dropped at the end")
        for i, r in enumerate(got):
            check_row_invariants(r, S, "%s row %d" % (tag, i))
            check(r[4] == (i > 0 and toks[i * S - 1] != EOS), "%s row %d continues" % (tag, i))


def test_boundaries(tmp):
    S = 128
    for st in (1, 63, 64, 65, 127):
        # doc A of length st, doc B fills the rest of row 0 and beyond.
        toks = make_stream([st, 300, 40])
        got = rows(loader_for(tmp, toks, S))
        r0 = got[0]
        tag = "start=%d" % st
        check(r0[3] == [st], tag + " doc_starts")
        check(r0[2] == [0] * st + [1] * (S - st), tag + " doc_ids")
        check(r0[5] == list(range(st)) + list(range(S - st)), tag + " pos_ids")
        check(r0[6] == [1] * (st - 1) + [0] + [1] * (S - st), tag + " mask")
        check(r0[0][st - 1] == EOS and r0[1][st - 1] == r0[0][st], tag + " EOS kept")
        check(got[1][4] is True and got[1][2][0] == 0, tag + " next row continues doc")
        check_row_invariants(r0, S, tag)
    # Three starts in one row, each side of the 64 tile edge.
    toks = make_stream([63, 1, 1, 400])
    r0 = rows(loader_for(tmp, toks, S))[0]
    check(r0[3] == [63, 64, 65], "starts 63/64/65 together")
    check(r0[2] == [0] * 63 + [1, 2] + [3] * 63, "doc_ids 63/64/65 together")
    check(r0[6][62:65] == [0, 0, 0] and r0[6][65] == 1, "mask 63/64/65 together")
    # Document ends exactly at the sequence end: EOS at S-1, next row starts a document.
    toks = make_stream([S, 50, 300])
    got = rows(loader_for(tmp, toks, S))
    check(got[0][3] == [] and got[0][2] == [0] * S, "doc fills row: one document")
    check(got[0][0][S - 1] == EOS and got[0][6][S - 1] == 0, "EOS at S-1 masked target")
    check(got[0][6][:S - 1] == [1] * (S - 1), "doc fills row: rest unmasked")
    check(got[1][4] is False and got[1][3] == [50], "row after full doc starts fresh")
    # Document ends at S-2: a new document starts at the last position S-1.
    toks = make_stream([S - 1, 300])
    got = rows(loader_for(tmp, toks, S))
    check(got[0][3] == [S - 1] and got[0][2][S - 1] == 1 and got[0][2][S - 2] == 0,
          "start at S-1")
    check(got[0][6][S - 2] == 0 and got[0][6][S - 1] == 1, "mask around start at S-1")
    check(got[1][4] is True, "row after start at S-1 continues")
    # Document ends at S (EOS is the first token of row 1).
    toks = make_stream([S + 1, 300])
    got = rows(loader_for(tmp, toks, S))
    check(got[0][3] == [] and got[0][6] == [1] * S, "EOS at S: row 0 unmasked")
    check(got[1][0][0] == EOS and got[1][3] == [1] and got[1][4] is True
          and got[1][6][0] == 0, "EOS at S: row 1 starts with the EOS")
    # Consecutive EOS (1-token documents) are kept.
    toks = [3, 3, 3] + make_stream([20])
    got = rows(loader_for(tmp, toks, 8))
    check(got[0][0][:3] == [3, 3, 3] and got[0][3] == [1, 2, 3], "1-token documents kept")


def test_chunk_carry(tmp):
    # A document crossing a chunk edge stays ONE document; a chunk without EOS is passed on.
    toks = make_stream([150, 90, 5, 260, 30])
    for chunk in (100, 64, 33, 7):
        ld = loader_for(tmp, toks, 16, chunk=chunk)
        pieces = list(ld.iter_docs())
        docs, cur = [], None
        for t, is_start in pieces:
            if is_start:
                if cur is not None:
                    docs.append(cur)
                cur = list(t)
            else:
                cur.extend(t)
        docs.append(cur)
        check([len(d) for d in docs] == [150, 90, 5, 260, 30], "chunk=%d docs whole" % chunk)
        check([t for d in docs for t in d] == toks, "chunk=%d stream exact" % chunk)
        for i, r in enumerate(rows(ld)):
            check_row_invariants(r, 16, "chunk=%d row %d" % (chunk, i))
    # Stream that does not end with EOS and one with no EOS at all.
    toks = make_stream([40, 40]) + list(range(5000, 5050))
    got = rows(loader_for(tmp, toks, 16, chunk=30))
    check([t for r in got for t in r[0]] == toks[:len(got) * 16], "no trailing EOS")
    toks = list(range(100, 300))
    got = rows(loader_for(tmp, toks, 16, chunk=30))
    check(len(got) == 12 and all(r[3] == [] and r[2] == [0] * 16 for r in got), "no EOS at all")
    check([r[4] for r in got] == [False] + [True] * 11, "no EOS: continues flags")


def test_shuffle_determinism(tmp):
    rng = random.Random(7)
    lens = [rng.randint(1, 90) for _ in range(400)]
    toks = make_stream(lens)
    S = 64

    def run(seed, shuffle=True, chunk=1500):
        ld = loader_for(tmp, toks, S, B=4, chunk=chunk, shuffle=shuffle, seed=seed)
        return [(tuple(map(tuple, a)), tuple(map(tuple, b)), tuple(map(tuple, c)))
                for a, b, c in ld]

    a, b, c = run(11), run(11), run(12)
    check(len(a) > 10, "shuffle: batches produced")
    check(a == b, "same seed -> identical batches")
    check(a != c, "different seed -> different order")
    check(a != run(None, shuffle=False), "shuffle changes order")
    # Seeded loader neither reads nor advances the global RNG.
    random.seed(99)
    before = random.getstate()
    d = run(11)
    check(random.getstate() == before and d == a, "seeded loader leaves global RNG alone")
    # seed=None falls back to the global RNG (trainer --seed seeds it).
    random.seed(5)
    e = run(None)
    random.seed(5)
    check(e == run(None), "seed=None follows the global RNG")
    # Shuffling permutes whole documents: nothing lost, nothing duplicated.
    ld = loader_for(tmp, toks, S, chunk=1500, shuffle=True, seed=3)
    docs = [list(t) for t, s in ld.iter_docs()]
    check(all(s for _t, s in loader_for(tmp, toks, S, chunk=1500, shuffle=True,
                                        seed=3).iter_docs()), "all pieces are whole docs")
    check(sorted(t for d in docs for t in d if t != EOS) == sorted(t for t in toks if t != EOS)
          and sum(len(d) for d in docs) == len(toks), "shuffle keeps the token multiset")
    check(all(d[-1] == EOS and d.count(EOS) == 1 for d in docs), "each doc ends with its EOS")
    ld = loader_for(tmp, toks, S, chunk=1500, shuffle=True, seed=3)
    stream = [t for d in docs for t in d]
    got = rows(ld)
    check([t for r in got for t in r[0]] == stream[:len(got) * S],
          "packed rows are the shuffled doc stream")
    for i, r in enumerate(got):
        check_row_invariants(r, S, "shuffled row %d" % i)
    # Batch shape and tuple arity the trainer relies on.
    ld = loader_for(tmp, toks, S, B=4, shuffle=True, seed=3)
    batch = next(iter(ld))
    check(len(batch) == 3 and all(len(x) == 4 for x in batch), "3-tuple of B rows")
    check(all(isinstance(r, array.array) and r.typecode == 'i' and len(r) == S
              for x in batch for r in x), "rows are array('i', S)")
    check(max(max(r) for r in batch[2]) < S and min(min(r) for r in batch[2]) == 0,
          "doc_ids are row-local")


def test_factory(tmp):
    rng = random.Random(3)
    toks = make_stream([rng.randint(1, 120) for _ in range(900)])
    path = os.path.join(tmp, "f.tokens")
    write_tokens(path, toks)
    for chunk in (4096, 10 ** 6):
        tr, va = sd.create_doc_packed_streaming_dataloaders(path, 64, 4, chunk_size=chunk, seed=1)
        ptr, pva = sd.create_streaming_dataloaders(path, 64, 4, chunk_size=chunk)
        check(isinstance(tr, sd.DocPackedStreamingDataLoader), "factory train type")
        check(type(va) is sd.StreamingDataLoader, "factory val is the unpacked loader")
        check((tr.dataset.start_token, tr.dataset.end_token)
              == (ptr.dataset.start_token, ptr.dataset.end_token), "train range = unpacked")
        check((va.dataset.start_token, va.dataset.end_token)
              == (pva.dataset.start_token, pva.dataset.end_token), "val range = unpacked")
        f = lambda ld: [(list(map(list, b[0])), list(map(list, b[1]))) for b in ld]
        check(f(va) == f(pva) and len(f(va)) > 0, "val batches identical to unpacked val")
        end = tr.dataset.end_token
        seen = sorted(t for b in tr for r in b[0] for t in r if t != EOS)
        allt = sorted(t for t in toks[:end] if t != EOS)
        check(len(seen) == len(set(seen)) and set(seen) <= set(allt), "train: no dup, no leak")
        check(len(allt) - len(seen) < 64 * 4 + 64 + 1, "train: only the epoch tail is dropped")
        _t, pv = sd.create_doc_packed_streaming_dataloaders(path, 64, 4, chunk_size=chunk,
                                                            pack_val=True)
        check(isinstance(pv, sd.DocPackedStreamingDataLoader) and not pv.shuffle, "pack_val")


def test_default_path_unchanged(tmp):
    """Loaders that existed at BASE_SHA give identical batches on a fixed seed."""
    try:
        old_src = subprocess.run(["git", "-C", ROOT, "show", BASE_SHA + ":data/streaming_dataset.py"],
                                 capture_output=True, check=True, text=True).stdout
    except Exception as e:   # no git / shallow clone
        print("SKIP default-path comparison:", e)
        return
    old = types.ModuleType("old_streaming_dataset")
    exec(compile(old_src, "old_streaming_dataset.py", "exec"), old.__dict__)
    new_src = open(os.path.join(ROOT, "data", "streaming_dataset.py")).read()
    marker = "# Document packing v2"
    i = new_src.index("# " + "=" * 60 + "\n" + marker)
    j = new_src.index("# " + "=" * 60 + "\n# Blob-backed streaming")
    check(new_src[:i] + new_src[j:] == old_src, "streaming_dataset.py: pure insertion vs " + BASE_SHA)

    rng = random.Random(21)
    toks = make_stream([rng.randint(2, 150) for _ in range(1200)])
    path = os.path.join(tmp, "d.tokens")
    write_tokens(path, toks)

    def dump(loaders):
        out = []
        for ld in loaders:
            for _epoch in range(2):
                out.append([tuple(tuple(r) for r in part) for b in ld for part in b])
        return out

    for fn in ("create_streaming_dataloaders", "create_packed_streaming_dataloaders"):
        for chunk in (5000, 10 ** 6):
            random.seed(1234)
            a = dump(getattr(old, fn)(path, 64, 4, chunk_size=chunk))
            sa = random.getstate()
            random.seed(1234)
            b = dump(getattr(sd, fn)(path, 64, 4, chunk_size=chunk))
            check(a == b and len(a[0]) > 0, "%s chunk=%d identical to %s" % (fn, chunk, BASE_SHA))
            check(random.getstate() == sa, "%s chunk=%d same RNG consumption" % (fn, chunk))

    # Trainer: without --pack_docs the old statements are all still there, in order.
    old_tr = subprocess.run(["git", "-C", ROOT, "show", BASE_SHA + ":training/train_gpt2_gpu.py"],
                            capture_output=True, check=True, text=True).stdout.splitlines()
    new_tr = open(os.path.join(ROOT, "training", "train_gpt2_gpu.py")).read().splitlines()
    import difflib
    removed, added = [], []
    for line in difflib.unified_diff(old_tr, new_tr, lineterm="", n=0):
        if line.startswith("---") or line.startswith("+++"):
            continue
        if line.startswith("-"):
            removed.append(line[1:].strip())
        elif line.startswith("+"):
            added.append(line[1:].strip())
    # 2026-12-22: four more lines were replaced,
    # each by the same call with an argument that is None / absent without --pack_docs
    # (n_valid for the loss, pos_ids for the model).
    expected_removed = [
        "def compute_loss_and_grad_gpu(logits_gpu, targets):",
        "loss, grad_2d = gpu.cross_entropy(logits_2d, targets_gpu)",
        "if use_packing:",
        "grad_scale = 1.0 / accum_steps if accum_steps > 1 else 1.0",
        "# grad_logits is multiplied by grad_scale below; the LM-head backward's",
        "# FP16 cast scale has to include it (model/gpt_gpu.py _lm_head_grad_scale).",
        "model.grad_accum_steps = accum_steps",
        "doc_ids=doc_ids_gpu)",
        "loss, grad_logits = compute_loss_and_grad_gpu(logits, flat_target)",
        "",
        "# Scale gradients for accumulation (average over micro-batches)",
        "if accum_steps > 1:",
        "gpu.scale(grad_logits, grad_scale)",
    ]
    # Compared as sorted lists (2026-12-23): difflib pairs the removed blank line with
    # whichever blank line is nearest, so its position in the list moves when unrelated
    # lines are added close by. The set of removed lines is what is pinned.
    check(sorted(removed) == sorted(expected_removed),
          "trainer: only the pinned lines changed (%r)" % removed)
    for repl in ("def compute_loss_and_grad_gpu(logits_gpu, targets, n_valid=None):",
                 "loss, grad_2d = gpu.cross_entropy(logits_2d, targets_gpu, n_valid=n_valid)",
                 "doc_ids=doc_ids_gpu, pos_ids=pos_ids_gpu)",
                 "loss, grad_logits = compute_loss_and_grad_gpu(logits, flat_target, n_valid)"):
        check(repl in added, "trainer: replacement line present: " + repl)
    check("elif use_packing:" in added and "if args.pack_docs:" in added, "trainer: opt-in branch")
    check(any('"--pack_docs", action="store_true"' in a for a in added), "trainer: flag default off")


def _old_module(sha):
    src = subprocess.run(["git", "-C", ROOT, "show", sha + ":data/streaming_dataset.py"],
                         capture_output=True, check=True, text=True).stdout
    mod = types.ModuleType("old_streaming_dataset_" + sha)
    exec(compile(src, "old_streaming_dataset_%s.py" % sha, "exec"), mod.__dict__)
    return mod


def _dump5(ld):
    """Every batch of a model_inputs loader as plain python values."""
    return [(tuple(map(tuple, b[0])), tuple(map(tuple, b[1])), tuple(map(tuple, b[2])),
             tuple(map(tuple, b[3])), b[4]) for b in ld]


def _row_key(r):
    return tuple(r[0])


def test_row_pool(tmp):
    """Row shuffle pool."""
    rng = random.Random(31)
    S = 32
    for B, K, n_docs, chunk in ((4, 8, 900, 3000), (4, 2, 900, 3000), (3, 5, 700, 997),
                                (16, 64, 300, 3000), (4, 64, 2500, 5000), (1, 4, 200, 500),
                                (5, 3, 40, 3000)):
        tag = "pool B=%d K=%d" % (B, K)
        toks = make_stream([rng.choice([1, 2, 5, 20, 31, 32, 33, 70, 150]) for _ in range(n_docs)])
        mk = lambda pool, seed=4, mi=True: loader_for(
            tmp, toks, S, B=B, chunk=chunk, shuffle=True, seed=seed, pool=pool, model_inputs=mi)
        # Reference: the contiguous rows, with their metadata, keyed by the input row
        # (every non-EOS token is unique and no row here is all EOS, so keys are unique).
        ref_batches = list(mk(0).iter_with_meta())
        ref = {}
        for inp, tgt, dids, meta in ref_batches:
            for b in range(B):
                ref[tuple(inp[b])] = (list(tgt[b]), list(dids[b]), list(meta["doc_starts"][b]),
                                      meta["continues"][b], list(meta["pos_ids"][b]),
                                      list(meta["target_mask"][b]))
        check(len(ref) == len(ref_batches) * B, tag + " reference row keys unique")
        got_batches = list(mk(K).iter_with_meta())
        check(len(got_batches) == len(ref_batches), tag + " same number of batches")
        seen = []
        for inp, tgt, dids, meta in got_batches:
            check(len(inp) == B and len(tgt) == B and len(dids) == B
                  and all(len(meta[k]) == B for k in
                          ("doc_starts", "continues", "pos_ids", "target_mask")),
                  tag + " batch has B rows of everything")
            nv = 0
            for b in range(B):
                k = tuple(inp[b])
                seen.append(k)
                r = ref.get(k)
                if r is None:
                    check(False, tag + " row not in the contiguous pass")
                    continue
                check((list(tgt[b]), list(dids[b]), list(meta["doc_starts"][b]),
                       meta["continues"][b], list(meta["pos_ids"][b]),
                       list(meta["target_mask"][b])) == r, tag + " metadata travels with its row")
                # Independent of the reference: targets are -1 exactly where the mask is 0.
                check([t < 0 for t in tgt[b]] == [m == 0 for m in meta["target_mask"][b]],
                      tag + " -1 targets match the row's mask")
                check(all(isinstance(x, array.array) and x.typecode == 'i' and len(x) == S
                          for x in (inp[b], tgt[b], dids[b], meta["pos_ids"][b])),
                      tag + " rows are array('i', S)")
                nv += sum(1 for t in tgt[b] if t >= 0)
            check(meta["n_valid"] == nv, tag + " n_valid recomputed for the assembled batch")
        check(len(seen) == len(set(seen)), tag + " no row twice")
        check(set(seen) == set(ref), tag + " every row exactly once (same dropped tail)")
        if len(ref_batches) > 2:
            check([tuple(r) for b in got_batches for r in b[0]]
                  != [tuple(r) for b in ref_batches for r in b[0]], tag + " order differs")
        # Determinism, and the 5-tuple the trainer reads.
        a = _dump5(mk(K))
        check(a == _dump5(mk(K)) and len(a) == len(ref_batches), tag + " same seed -> identical")
        check([(x[0], x[1], x[2], x[3]) for x in a]
              == [(tuple(map(tuple, i)), tuple(map(tuple, t)), tuple(map(tuple, d)),
                   tuple(map(tuple, m["pos_ids"]))) for i, t, d, m in got_batches]
              and [x[4] for x in a] == [m["n_valid"] for _i, _t, _d, m in got_batches],
              tag + " __iter__ = iter_with_meta")
        if len(ref_batches) > 2:
            check(a != _dump5(mk(K, seed=5)), tag + " other seed -> other order")
        # 3-tuple mode (model_inputs=False): targets untouched, rows still aligned.
        plain = list(mk(K, mi=False))
        check(all(len(b) == 3 for b in plain), tag + " 3-tuple without model_inputs")
        flat = {tuple(i): tuple(t) for b in plain for i, t in zip(b[0], b[1])}
        pos_of = {}
        n_rows = len(ref)
        for i_rows, t_rows, _d, _m in mk(0, mi=False).iter_with_meta():
            for i, t in zip(i_rows, t_rows):
                pos_of[tuple(i)] = tuple(t)
        check(flat == pos_of and len(flat) == n_rows, tag + " plain targets stay with their row")

    # Pool 0 and 1, and shuffle=False with any pool, are the contiguous order.
    toks = make_stream([rng.randint(1, 90) for _ in range(600)])
    base = _dump5(loader_for(tmp, toks, S, B=4, chunk=2000, shuffle=True, seed=9, pool=0,
                             model_inputs=True))
    check(base == _dump5(loader_for(tmp, toks, S, B=4, chunk=2000, shuffle=True, seed=9, pool=1,
                                    model_inputs=True)), "pool 1 = pool 0")
    ns = _dump5(loader_for(tmp, toks, S, B=4, chunk=2000, shuffle=False, pool=64,
                           model_inputs=True))
    check(ns == _dump5(loader_for(tmp, toks, S, B=4, chunk=2000, shuffle=False, pool=0,
                                  model_inputs=True))
          and [t for b in ns for r in b[0] for t in r] == toks[:len(ns) * 4 * S],
          "shuffle=False: pool ignored, rows in file order (packed validation)")
    # Constructor default is the pool; a negative pool is refused.
    path = os.path.join(tmp, "t.tokens")
    ds = sd._OffsetStreamingDataset(path, S, 2000, 0, len(toks))
    check(sd.DocPackedStreamingDataLoader(ds, 4, S).shuffle_batches == 64, "default pool 64")
    try:
        sd.DocPackedStreamingDataLoader(ds, 4, S, shuffle_batches=-1)
        check(False, "negative pool refused")
    except ValueError:
        check(True, "negative pool refused")

    # Seeded loader: private RNGs only; second pass differs, new loader repeats pass 1.
    random.seed(77)
    before = random.getstate()
    ld = loader_for(tmp, toks, S, B=4, chunk=2000, shuffle=True, seed=9, pool=8, model_inputs=True)
    p1, p2 = _dump5(ld), _dump5(ld)
    check(random.getstate() == before, "seeded pool leaves the global RNG alone")
    check(p1 != p2 and len(p1) == len(p2), "second pass: another order, same batch count")
    check(sorted(r for b in p2 for r in b[0]) != [] and len({r for b in p2 for r in b[0]})
          == len(p2) * 4, "second pass: no row twice")
    ld2 = loader_for(tmp, toks, S, B=4, chunk=2000, shuffle=True, seed=9, pool=8,
                     model_inputs=True)
    check(_dump5(ld2) == p1, "new loader, same seed (a --resume process): pass 1 again")
    # An abandoned pass leaves nothing behind: the next iter() is a whole pass.
    ld3 = loader_for(tmp, toks, S, B=4, chunk=2000, shuffle=True, seed=9, pool=8,
                     model_inputs=True)
    it = iter(ld3)
    next(it); next(it)
    full = _dump5(ld3)
    check(len(full) == len(p1) and len({r for b in full for r in b[0]}) == len(p1) * 4,
          "pass after an abandoned pass is complete")
    # seed=None: follows the global RNG (what the trainer's --seed seeds).
    def run_none():
        random.seed(5)
        return _dump5(loader_for(tmp, toks, S, B=4, chunk=2000, shuffle=True, seed=None, pool=8,
                                 model_inputs=True))
    e = run_none()
    check(e == run_none() and len(e) == len(p1), "seed=None pool follows the global RNG")
    check(len({r for b in e for r in b[0]}) == len(e) * 4, "seed=None pool: no row twice")
    # Memory bound: the pool never holds more than K*B rows.
    K, B = 8, 4
    ld4 = loader_for(tmp, toks, S, B=B, chunk=2000, shuffle=True, seed=9, pool=K,
                     model_inputs=True)
    produced = [0]
    orig_rows = ld4._iter_rows
    def counting():
        for r in orig_rows():
            produced[0] += 1
            yield r
    ld4._iter_rows = counting
    worst = 0
    for n_out, _b in enumerate(ld4.iter_with_meta(), 1):
        worst = max(worst, produced[0] - (n_out - 1) * B)
    check(0 < worst <= K * B, "pool holds at most K*B rows (max %d)" % worst)


def test_pool_vs_previous_commit(tmp):
    """Against the loader file of POOL_BASE_SHA (a release tag; skipped if the tag is absent): shuffle_batches=0 reproduces the packed
    train order exactly, and the unpacked / auto-packed / validation loaders are
    byte-identical (they are not touched by the pool)."""
    try:
        old = _old_module(POOL_BASE_SHA)
    except Exception as e:   # no git / shallow clone
        print("SKIP comparison with %s: %s" % (POOL_BASE_SHA, e))
        return
    rng = random.Random(41)
    toks = make_stream([rng.randint(1, 200) for _ in range(1500)])
    path = os.path.join(tmp, "pb.tokens")
    write_tokens(path, toks)

    def raw(loaders, passes=2):
        """Bytes of every row of every batch (ints kept as they are)."""
        out = []
        for ld in loaders:
            for _ in range(passes):
                for b in ld:
                    out.append(tuple(
                        part if isinstance(part, int) else
                        tuple(r.tobytes() if hasattr(r, "tobytes") else
                              array.array('q', r).tobytes() for r in part)
                        for part in b))
        return out

    for chunk in (5000, 10 ** 6):
        for fn in ("create_streaming_dataloaders", "create_packed_streaming_dataloaders"):
            random.seed(4321)
            a = raw(getattr(old, fn)(path, 64, 4, chunk_size=chunk))
            sa = random.getstate()
            random.seed(4321)
            b = raw(getattr(sd, fn)(path, 64, 4, chunk_size=chunk))
            check(a == b and len(a) > 0,
                  "%s chunk=%d byte-identical to %s" % (fn, chunk, POOL_BASE_SHA))
            check(random.getstate() == sa, "%s chunk=%d same RNG use" % (fn, chunk))
        # --data_skip_tokens path (unpacked only).
        random.seed(99)
        otr, _ = old.create_streaming_dataloaders(path, 64, 4, chunk_size=5000)
        a = raw([old.skipped_stream_loader(otr, 3)], passes=1)
        random.seed(99)
        ntr, _ = sd.create_streaming_dataloaders(path, 64, 4, chunk_size=5000)
        check(a == raw([sd.skipped_stream_loader(ntr, 3)], passes=1) and len(a) > 0,
              "skipped_stream_loader byte-identical to " + POOL_BASE_SHA)
        for mi in (False, True):
            for seed in (1, None):
                for pack_val in (False, True):
                    tag = "doc-packed chunk=%d model_inputs=%s seed=%s pack_val=%s" % (
                        chunk, mi, seed, pack_val)
                    random.seed(8)
                    a = raw(old.create_doc_packed_streaming_dataloaders(
                        path, 64, 4, chunk_size=chunk, seed=seed, pack_val=pack_val,
                        model_inputs=mi))
                    sa = random.getstate()
                    random.seed(8)
                    b = raw(sd.create_doc_packed_streaming_dataloaders(
                        path, 64, 4, chunk_size=chunk, seed=seed, pack_val=pack_val,
                        model_inputs=mi, shuffle_batches=0))
                    check(a == b and len(a) > 0, tag + ": pool 0 = old order, byte for byte")
                    check(random.getstate() == sa, tag + ": pool 0 same RNG use")
                    # Default pool: the VALIDATION loader is still byte-identical.
                    random.seed(8)
                    ov = raw([old.create_doc_packed_streaming_dataloaders(
                        path, 64, 4, chunk_size=chunk, seed=seed, pack_val=pack_val,
                        model_inputs=mi)[1]])
                    random.seed(8)
                    nv = raw([sd.create_doc_packed_streaming_dataloaders(
                        path, 64, 4, chunk_size=chunk, seed=seed, pack_val=pack_val,
                        model_inputs=mi)[1]])
                    check(ov == nv and len(ov) > 0, tag + ": val loader untouched by the pool")
    tr, _ = sd.create_doc_packed_streaming_dataloaders(path, 64, 4, seed=1)
    check(tr.shuffle_batches == 64 and tr.shuffle, "factory default pool 64 on the train loader")
    _t, pv = sd.create_doc_packed_streaming_dataloaders(path, 64, 4, seed=1, pack_val=True)
    check(not pv.shuffle, "packed val loader is not shuffled")

    # Trainer: the pool is wired by added lines only; training-step code is untouched.
    old_tr = subprocess.run(["git", "-C", ROOT, "show", POOL_BASE_SHA + ":training/train_gpt2_gpu.py"],
                            capture_output=True, check=True, text=True).stdout.splitlines()
    new_tr = open(os.path.join(ROOT, "training", "train_gpt2_gpu.py")).read().splitlines()
    import difflib
    removed = [l for l in difflib.unified_diff(old_tr, new_tr, lineterm="", n=0)
               if l.startswith("-") and not l.startswith("---")]
    added = [l[1:].strip() for l in difflib.unified_diff(old_tr, new_tr, lineterm="", n=0)
             if l.startswith("+") and not l.startswith("+++")]
    check(removed == [], "trainer: no line removed since %s (%r)" % (POOL_BASE_SHA, removed))
    check(all("pack_shuffle_batches" in a or "Packed row shuffle" in a or "sys.exit(2)" in a
              or a.startswith(('"', 'f"', 'help="')) for a in added) and len(added) > 0,
          "trainer: added lines are the flag, its check, its wiring and its print (%r)" % added)
    check('parser.add_argument("--pack_shuffle_batches", type=int, default=64,' in added
          and "shuffle_batches=args.pack_shuffle_batches," in added, "trainer: flag default 64, wired")


def docs_per_batch(pool, n_batches, S=1024, B=16, seed=1):
    """Distinct documents per batch on the real token file (trainer settings).
    Returns None if the file is absent."""
    if not os.path.exists(REAL_TOKENS):
        return None
    tr, _ = sd.create_doc_packed_streaming_dataloaders(
        REAL_TOKENS, seq_len=S, batch_size=B, chunk_size=500_000, seed=seed,
        model_inputs=True, shuffle_batches=pool)
    # Global document index of every row: wrap the row generator (stream order).
    gid = {}
    orig_rows = tr._iter_rows
    def tagging():
        doc = -1
        for r in orig_rows():
            first = doc if r[4] else doc + 1          # r[4] = continues
            doc = first + len(r[3])                   # r[3] = starts inside the row
            gid[id(r[0])] = (first, doc)
            yield r
    tr._iter_rows = tagging
    counts = []
    keep = []                       # keeps rows alive so id() stays unique
    for inp, _t, _d, _m in tr.iter_with_meta():
        keep.append(inp)
        docs = set()
        for row in inp:
            a, b = gid[id(row)]
            docs.update(range(a, b + 1))
        counts.append(len(docs))
        if len(counts) == n_batches:
            break
    return counts


def test_real_file_diversity(tmp):
    n = int(os.environ.get("PACK_DIVERSITY_BATCHES", "200"))
    before = docs_per_batch(0, n)
    if before is None:
        print("SKIP document diversity: %s not found" % REAL_TOKENS)
        return
    after = docs_per_batch(64, n)
    med = lambda c: sorted(c)[len(c) // 2]
    frac2 = lambda c: sum(1 for x in c if x <= 2) / len(c)
    print("documents per batch, S=1024 B=16, %d batches, seed 1: contiguous median %d "
          "(min %d, <=2 docs in %.0f%% of batches); pool 64 median %d (min %d, <=2 docs in "
          "%.0f%%)" % (n, med(before), min(before), 100 * frac2(before),
                       med(after), min(after), 100 * frac2(after)))
    check(len(before) == n and len(after) == n, "diversity: batches read")
    check(med(after) >= 16, "pool 64: median documents per batch >= B (got %d)" % med(after))
    check(med(after) >= 2 * med(before), "pool 64 at least doubles the median (%d -> %d)"
          % (med(before), med(after)))
    check(min(after) > 2, "pool 64: no batch of <= 2 documents (min %d)" % min(after))


def main():
    with tempfile.TemporaryDirectory() as tmp:
        for t in (test_no_loss_no_dup, test_boundaries, test_chunk_carry,
                  test_shuffle_determinism, test_factory, test_default_path_unchanged,
                  test_row_pool, test_pool_vs_previous_commit, test_real_file_diversity):
            t(tmp)
    print("doc packing loader: %d passed, %d failed" % (_passed, _failed))
    return 1 if _failed else 0


if __name__ == "__main__":
    sys.exit(main())
