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


def loader_for(tmp, toks, S, B=1, chunk=1000, shuffle=False, seed=None, name="t.tokens"):
    path = os.path.join(tmp, name)
    write_tokens(path, toks)
    ds = sd._OffsetStreamingDataset(path, S, min(chunk, len(toks)), 0, len(toks))
    return sd.DocPackedStreamingDataLoader(ds, B, S, shuffle=shuffle, seed=seed)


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


def main():
    with tempfile.TemporaryDirectory() as tmp:
        for t in (test_no_loss_no_dup, test_boundaries, test_chunk_carry,
                  test_shuffle_determinism, test_factory, test_default_path_unchanged):
            t(tmp)
    print("doc packing loader: %d passed, %d failed" % (_passed, _failed))
    return 1 if _failed else 0


if __name__ == "__main__":
    sys.exit(main())
