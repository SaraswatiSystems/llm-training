"""CPU tests for --data_skip_tokens (training/train_gpt2_gpu.py) and the loader
support behind it (data/streaming_dataset.py: resolve_data_skip, skipped_stream_loader).

Loader semantics under test: the unpacked StreamingDataLoader reads the training
split in chunks of chunk_size tokens in FILE ORDER and shuffles the sample order
only INSIDE a chunk. A skip is therefore a whole number of chunks: N is rounded
down to a chunk boundary.

  (a) default path bit-identical to the v1.0.1 loader (300 train batches, two batch sizes)
  (b) skip: chunk-level equivalence with the unskipped stream (exact batch-for-batch
      with shuffle off; same sample set per chunk with shuffle on); wrap-around
  (c) validation batches identical with and without skip, and vs v1.0.1
  (d) error cases (helper + the real trainer main() with GPU modules stubbed)

No GPU, no gpu_array import. Run:
    CUDA_VISIBLE_DEVICES= venv/bin/python3 tests/test_data_skip_tokens.py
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

BASE_SHA = "v1.0.1"        # release the default-path comparison is made against
CHUNK = 500_000            # the trainer's chunk_size
N_TOKENS = 2_600_000       # -> training split 2,000,000 tokens (4 chunks), val 600,000
FIRST = 10                 # token at file position i is i + FIRST (unique, never EOS=3)
TRAINER = os.path.join(ROOT, "training", "train_gpt2_gpu.py")
STOP = 77
WIRE = 78                  # child exit code of the wiring test (first training iteration)

_passed = 0
_failed = 0


def check(cond, name, detail=""):
    global _passed, _failed
    if cond:
        _passed += 1
        print("PASS:", name, detail)
    else:
        _failed += 1
        print("FAIL:", name, detail)


def write_tokens(path, toks):
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(toks)))
        f.write(array.array('I', toks).tobytes())


def load_base_module():
    src = subprocess.run(["git", "show", f"{BASE_SHA}:data/streaming_dataset.py"],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout
    mod = types.ModuleType("streaming_dataset_base")
    exec(compile(src, "streaming_dataset_base.py", "exec"), mod.__dict__)
    return mod


def take(it, n):
    out = []
    for b in it:
        out.append(tuple(tuple(list(x) for x in part) for part in b))
        if len(out) == n:
            break
    return out


def starts(batches):
    """File positions (within the whole file) of the first input token of every sample."""
    return [seq[0] - FIRST for b in batches for seq in b[0]]


# ---------------------------------------------------------------- (a) + (c)
def test_default_identical_to_head(path, base):
    for B, S in ((2, 1024), (8, 256)):
        random.seed(1)
        tl_old, vl_old = base.create_streaming_dataloaders(path, S, B, chunk_size=CHUNK)
        old = take(iter(tl_old), 300)
        old_val = take(iter(vl_old), 300)
        random.seed(1)
        tl_new, vl_new = sd.create_streaming_dataloaders(path, S, B, chunk_size=CHUNK)
        new = take(iter(tl_new), 300)
        new_val = take(iter(vl_new), 300)
        check(len(old) == 300 and old == new,
              f"(a) default train stream == {BASE_SHA}, 300 batches, B={B} S={S}")
        check(len(old_val) > 0 and old_val == new_val,
              f"(c) val stream == {BASE_SHA}, B={B} S={S}", f"({len(old_val)} batches)")
        check(len(tl_old) == len(tl_new) and len(vl_old) == len(vl_new),
              f"(a) loader lengths unchanged, B={B} S={S}")


# ---------------------------------------------------------------- (b)
def test_skip_equivalence(path):
    for B, S, N in ((2, 1024, 1_200_000), (8, 256, 1_000_000), (2, 1024, 1_999_999),
                    (2, 1024, 499_999)):
        tl, vl = sd.create_streaming_dataloaders(path, S, B, chunk_size=CHUNK)
        k, eff, nb = sd.resolve_data_skip(tl, N)
        check(k == N // CHUNK and eff == k * CHUNK and eff <= N,
              f"(b) N={N} rounds down to chunk {k}, effective {eff}")
        per_chunk = ((CHUNK - 1) // S) // B
        check(nb == k * per_chunk, f"(b) batches skipped {nb} == {k} x {per_chunk}")

        # Shuffle off: skipped batch j == unskipped batch j + nb, to the end of the split.
        tl.shuffle = False
        full = take(iter(tl), 10 ** 9)
        skipped = take(iter(sd.skipped_stream_loader(tl, k)), 10 ** 9)
        check(len(full) == 4 * per_chunk and skipped == full[nb:],
              f"(b) shuffle off: skipped batch j == unskipped batch j+{nb} "
              f"(B={B} S={S} N={N})", f"({len(skipped)} batches)")

        # Shuffle on (as in training): per chunk the same set of samples, and nothing
        # from before the effective offset.
        tl.shuffle = True
        random.seed(7)
        full = take(iter(tl), 10 ** 9)
        random.seed(8)
        skipped = take(iter(sd.skipped_stream_loader(tl, k)), 10 ** 9)
        ok = len(skipped) == len(full) - nb and min(starts(skipped), default=eff) >= eff
        for c in range(k, 4):
            a = starts(full[c * per_chunk:(c + 1) * per_chunk])
            b = starts(skipped[(c - k) * per_chunk:(c - k + 1) * per_chunk])
            # A chunk holds per_chunk*B + (maybe some) samples; the dropped remainder
            # differs by shuffle, so compare against the chunk's range, not exact sets.
            ok = ok and len(a) == len(b) == len(set(b)) \
                and all(c * CHUNK <= p < (c + 1) * CHUNK and (p - c * CHUNK) % S == 0 for p in b) \
                and all(c * CHUNK <= p < (c + 1) * CHUNK for p in a)
        check(ok, f"(b) shuffle on: skipped stream covers chunks {k}..3 in order, "
                  f"nothing below token {eff} (B={B} S={S} N={N})")

        # Same RNG state at the chunk boundary -> bit-identical batches.
        random.seed(7)
        it = iter(tl)
        head = take(it, nb) if nb else []
        # The generator has not yet shuffled chunk k (it is suspended at the last yield
        # of chunk k-1 unless that chunk has a dropped remainder to walk first, which
        # draws no random numbers), so the RNG state here is the one chunk k will see.
        state = random.getstate()
        rest = take(it, 50)
        random.setstate(state)
        again = take(iter(sd.skipped_stream_loader(tl, k)), 50)
        check(len(head) == nb and len(rest) == 50 and rest == again,
              f"(b) same RNG state: 50 skipped batches == unskipped batches {nb}..{nb + 49} "
              f"(B={B} S={S})")

    # Wrap-around: after the skipped pass ends, a fresh iter() starts at chunk 0.
    tl, _ = sd.create_streaming_dataloaders(path, 1024, 2, chunk_size=CHUNK)
    it = iter(sd.skipped_stream_loader(tl, 3))
    n = len(take(it, 10 ** 9))
    ended = next(it, None) is None
    first = take(iter(tl), 5)
    check(n == 244 and ended and max(starts(first)) < CHUNK,
          "(b) wrap-around: skipped pass ends after the last chunk, next pass starts at chunk 0",
          f"({n} batches in the last chunk)")
    check(sd.resolve_data_skip(tl, 0) == (0, 0, 0), "(b) N=0 resolves to chunk 0")


# ---------------------------------------------------------------- (c)
def test_val_untouched(path):
    for B, S in ((2, 1024), (8, 256)):
        tl0, vl0 = sd.create_streaming_dataloaders(path, S, B, chunk_size=CHUNK)
        ref = take(iter(vl0), 10 ** 9)
        tl1, vl1 = sd.create_streaming_dataloaders(path, S, B, chunk_size=CHUNK)
        k, _, _ = sd.resolve_data_skip(tl1, 1_500_000)
        it = iter(sd.skipped_stream_loader(tl1, k))
        take(it, 20)
        mid = take(iter(vl1), 10 ** 9)        # an eval in the middle of skipped training
        take(it, 20)
        check(len(ref) > 0 and ref == mid and min(starts(ref)) >= 2_000_000,
              f"(c) val batches identical with and without skip, B={B} S={S}",
              f"({len(ref)} batches)")


# ---------------------------------------------------------------- (d)
CHILD = r'''
import builtins, os, sys
from unittest import mock
root, source = sys.argv[1], sys.argv[2]
sys.path.insert(0, root)
for name in ("gpu_array", "model.gpt_gpu", "model.save_load_gpu", "training.optimizer_gpu"):
    sys.modules[name] = mock.MagicMock(name=name)
src = open(source).read()
ns = {"__name__": "trainer_under_test", "__file__": os.path.join(root, "training", "train_gpt2_gpu.py")}
exec(compile(src, source, "exec"), ns)
ns["gpu_mem_info"] = lambda: (1.0, 1.0)
_wire = os.environ.get("DATASKIP_WIRE") == "1"
if _wire:
    # Run on past the data loading with a mocked tokenizer and model, and stop at the
    # first loader the trainer takes a batch from, reporting where that loader starts in the file.
    ns["BPETokenizer"] = mock.MagicMock(name="BPETokenizer")
    ns["GPTGpu"].from_config.return_value.count_parameters.return_value = 1000
    ns["resolve_best_on_resume"] = lambda *a, **k: (float("inf"), a[1], [])
    from data import streaming_dataset as _sd
    def _iter(self):
        builtins.print("WIRE start_token=%%d shuffle=%%s" %% (self.dataset.start_token, self.shuffle))
        sys.stdout.flush()
        os._exit(%d)
        yield        # a generator, like the real __iter__: fires on the first batch asked for
    _sd.StreamingDataLoader.__iter__ = _iter
_print = builtins.print
def _p(*a, **k):
    _print(*a, **k)
    if not _wire and a and isinstance(a[0], str) and "Val batches:" in a[0]:
        sys.stdout.flush()
        os._exit(%d)          # data loaded; stop before the tokenizer / model
builtins.print = _p
sys.argv = ["train_gpt2_gpu.py"] + sys.argv[3:]
ns["main"]()
''' % (WIRE, STOP)


def run_trainer(args, wire=False):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", DATASKIP_WIRE="1" if wire else "0")
    return subprocess.run([sys.executable, "-c", CHILD, ROOT, TRAINER] + args,
                          capture_output=True, text=True, timeout=300, env=env, cwd=ROOT)


def cli_error(name, args, needle):
    r = run_trainer(args)
    lines = [l for l in r.stdout.splitlines() if l.startswith("ERROR:")]
    ok = (r.returncode == 2 and len(lines) == 1 and needle in lines[0]
          and "Traceback" not in r.stderr)
    check(ok, f"(d) CLI: {name}", f"exit {r.returncode}, ERROR lines {len(lines)}"
          + ("" if ok else f" stdout {r.stdout[-300:]!r} stderr {r.stderr[-300:]!r}"))


def test_errors(path, tmp):
    tl, _ = sd.create_streaming_dataloaders(path, 256, 8, chunk_size=CHUNK)
    for bad in (2_000_000, 2_600_000, 10 ** 12, -1):
        try:
            sd.resolve_data_skip(tl, bad)
            check(False, f"(d) resolve_data_skip({bad}) raises ValueError")
        except ValueError as e:
            check("\n" not in str(e), f"(d) resolve_data_skip({bad}) raises ValueError")
    check(sd.resolve_data_skip(tl, 1_999_999)[0] == 3, "(d) last token of the split is accepted")

    eos = os.path.join(tmp, "eos.tokens")
    write_tokens(eos, [3 if i % 50 == 0 else 10 + i for i in range(700_000)])
    n = [0]

    def ck():
        n[0] += 1
        return ["--checkpoint_dir", os.path.join(tmp, f"dataskip_ck{n[0]}")]

    base = ["--token_file", path, "--max_seq_len", "256", "--batch_size", "8"]
    cli_error("N beyond the training split", base + ["--data_skip_tokens", "2000000"] + ck(),
              "beyond the training split")
    cli_error("N negative", base + ["--data_skip_tokens", "-5"] + ck(), "negative")
    cli_error("N without --token_file", ["--data_skip_tokens", "500000"] + ck(),
              "needs --token_file")
    cli_error("N with --pack_docs", base + ["--pack_docs", "--data_skip_tokens", "500000"] + ck(),
              "--pack_docs")
    cli_error("N with an EOS-separated (auto-packed) token file",
              ["--token_file", eos, "--max_seq_len", "256", "--batch_size", "8",
               "--data_skip_tokens", "500000"] + ck(), "sequence packing")

    r = run_trainer(base + ["--data_skip_tokens", "1200000", "--accum_steps", "2"] + ck())
    lines = [l for l in r.stdout.splitlines() if "Data skip:" in l]
    ok = (r.returncode == STOP and len(lines) == 1 and "chunk 2," in lines[0]
          and "token 1000000 " in lines[0] and "ERROR:" not in r.stdout)
    check(ok, "(d) CLI: valid skip prints one 'Data skip:' line with the effective value",
          (lines[0].strip() if lines else f"exit {r.returncode} {r.stderr[-300:]!r}"))
    r = run_trainer(base + ck())
    check(r.returncode == STOP and "Data skip" not in r.stdout,
          "(d) CLI: default prints no 'Data skip' line", f"exit {r.returncode}")

    # (e) wiring: the loader the trainer iterates first starts where the skip says.
    # Catches a trainer that resolves and prints the skip but still iterates train_loader.
    def first_iter(extra):
        c = ck()
        os.makedirs(c[1], exist_ok=True)
        open(os.path.join(c[1], "tokenizer.json"), "w").close()    # mocked tokenizer "loads" it
        r = run_trainer(base + extra + c, wire=True)
        lines = [l for l in r.stdout.splitlines() if l.startswith("WIRE ")]
        return r, (lines[0] if lines else "")
    for skip, want in ((1_200_000, 1_000_000), (500_000, 500_000), (0, 0), (499_999, 0)):
        r, line = first_iter(["--data_skip_tokens", str(skip)] if skip else [])
        check(r.returncode == WIRE and line == f"WIRE start_token={want} shuffle=True",
              f"(e) wiring: --data_skip_tokens {skip} -> first iterated loader starts at token {want}",
              line or f"exit {r.returncode} {r.stderr[-400:]!r}")
    r = run_trainer(base + ["--data_skip_tokens", "1200000"] + ck())
    tb = [l.strip() for l in r.stdout.splitlines() if "Train batches:" in l or "First pass:" in l]
    tl2, _ = sd.create_streaming_dataloaders(path, 256, 8, chunk_size=CHUNK)
    n_first = len(sd.skipped_stream_loader(tl2, 2))
    check(tb == [f"Train batches: ~{len(tl2)}", f"First pass:    ~{n_first} batches (after the data skip)"]
          and 0 < n_first < len(tl2),
          "(e) a 'First pass' line gives the shorter first pass after a skip", " | ".join(tb))
    r = run_trainer(base + ck())
    tb = [l.strip() for l in r.stdout.splitlines() if "Train batches:" in l or "First pass:" in l]
    check(tb == [f"Train batches: ~{len(tl2)}"], "(e) no 'First pass' line without a skip",
          " | ".join(tb))

    src = open(TRAINER).read()
    check("train_iter_fn = iter(train_loader)\n    if first_pass_loader is not None:" in src
          and "    first_pass_loader = None" in src,
          "(d) trainer keeps iter(train_loader) on the default path")


def main():
    if subprocess.run(["git", "rev-parse", "--verify", "-q", BASE_SHA + "^{commit}"], cwd=ROOT,
                      capture_output=True).returncode != 0:
        print(f"SKIP: needs a git checkout that has the {BASE_SHA} tag")
        sys.exit(0)
    base = load_base_module()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "plain.tokens")
        write_tokens(path, range(FIRST, FIRST + N_TOKENS))
        test_default_identical_to_head(path, base)
        test_skip_equivalence(path)
        test_val_untouched(path)
        test_errors(path, tmp)
    print(f"\n{_passed} passed, {_failed} failed")
    sys.exit(1 if _failed else 0)


if __name__ == "__main__":
    main()
