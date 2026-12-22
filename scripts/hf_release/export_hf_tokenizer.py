"""
export_hf_tokenizer.py -- the project's BPE file (tokenizer/bpe.py format: vocab,
merges, special_tokens) -> a Hugging Face `tokenizers` tokenizer.json, plus
tokenizer_config.json and special_tokens_map.json, written into a release directory.
CPU only. Needs the `tokenizers` package.

  CUDA_VISIBLE_DEVICES= python3 scripts/hf_release/export_hf_tokenizer.py \
      --tokenizer checkpoints/gpt2_gpu/tokenizer.json --out release/gpt2-large-wiki \
      --verify data/wikitext-2_test.txt --lines 2000

How the custom encoder maps onto `tokenizers`:
  words      re.findall(r"\\S+\\s?", text)  -> pre-tokenizer Split(invert=True, "removed");
             the whitespace class is spelled out because Python's \\s also matches
             U+001C..U+001F, which the Rust regex \\s does not
  merges     lowest learned rank first      -> models.BPE(vocab, merges), no prefix/suffix
  unknowns   one <UNK> per unknown char     -> unk_token="<UNK>", fuse_unk=False
  decode     "".join(tokens), specials dropped -> decoders.Fuse(), skip_special_tokens
No normalizer. Both encoders drop leading whitespace and every whitespace character
after the first in a run (that is how the model was trained).

ONE intended difference: <PAD> <UNK> <BOS> <EOS> are registered as special tokens, so
those literal strings in the input text become the special ids. The custom encoder
splits them into characters. `--verify` skips lines containing them and counts them.
"""

import argparse
import json
import os
import re
import sys

# Python's str \s: every character for which str.isspace() is true.
PY_SPACE = (r"\t\n\x0B\x0C\r\x1C-\x1F \x{85}\x{A0}\x{1680}\x{2000}-\x{200A}"
            r"\x{2028}\x{2029}\x{202F}\x{205F}\x{3000}")
WORD_PATTERN = f"[^{PY_SPACE}]+[{PY_SPACE}]?"
SPECIALS = ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]
FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")


def build(bpe_path):
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
    with open(bpe_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    vocab = {tok: int(i) for i, tok in data["vocab"].items()}
    if len(vocab) != len(data["vocab"]):
        raise SystemExit("two ids share one token string; cannot export")
    merges = [tuple(p) for p in data["merges"]]
    for a, b in merges:
        if a + b not in vocab:
            raise SystemExit(f"merge {a!r}+{b!r} has no vocabulary entry")
    if list(data["special_tokens"]) != SPECIALS:
        raise SystemExit(f"unexpected special tokens {data['special_tokens']}")
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token="<UNK>", fuse_unk=False))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex(WORD_PATTERN), behavior="removed", invert=True)
    tok.decoder = decoders.Fuse()
    tok.add_special_tokens([AddedToken(s, normalized=False, special=True) for s in SPECIALS])
    if tok.get_vocab_size() != len(vocab):
        raise SystemExit("special tokens were added as new ids")
    return tok


def export(bpe_path, out_dir, model_max_length):
    tok = build(bpe_path)
    tok.save(os.path.join(out_dir, "tokenizer.json"))
    names = {"pad_token": "<PAD>", "unk_token": "<UNK>", "bos_token": "<BOS>", "eos_token": "<EOS>"}
    cfg = dict(names, tokenizer_class="PreTrainedTokenizerFast",
               model_max_length=model_max_length, clean_up_tokenization_spaces=False)
    for name, obj in (("tokenizer_config.json", cfg), ("special_tokens_map.json", names)):
        with open(os.path.join(out_dir, name), "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
            f.write("\n")
    return tok


def sample_lines(path, n, seed=0):
    """n non-empty lines spread over the file (seek to a random byte, take the next line)."""
    import random
    rng = random.Random(seed)
    size = os.path.getsize(path)
    out, seen, tries = [], set(), 0
    with open(path, "rb") as f:
        while len(out) < n and tries < 50 * n:
            tries += 1
            f.seek(rng.randrange(size))
            f.readline()
            pos = f.tell()
            line = f.readline().decode("utf-8", errors="replace").rstrip("\n")
            if line.strip() and pos not in seen:
                seen.add(pos)
                out.append(line)
    return out


def verify(tok, bpe_path, lines):
    """Returns (compared, mismatches, skipped): ids and decoded text vs WikiBPETokenizer."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gpt2_wiki import WikiBPETokenizer
    ours = WikiBPETokenizer(bpe_path)
    has_special = re.compile("|".join(re.escape(s) for s in SPECIALS))
    compared = bad = skipped = n_ids = 0
    for line in lines:
        if has_special.search(line):
            skipped += 1
            continue
        want = ours.encode(line)
        got = tok.encode(line, add_special_tokens=False).ids
        compared += 1
        n_ids += len(want)
        if got != want or tok.decode(got) != ours.decode(want):
            bad += 1
            if bad <= 5:
                print(f"  MISMATCH {line[:80]!r}\n    ours {want[:20]}\n    hf   {got[:20]}")
    return compared, bad, skipped, n_ids


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tokenizer", default="checkpoints/gpt2_gpu/tokenizer.json")
    ap.add_argument("--out", required=True, help="existing release directory")
    ap.add_argument("--verify", action="append", default=[], help="text file(s) to compare on")
    ap.add_argument("--lines", type=int, default=2000, help="lines sampled per --verify file")
    args = ap.parse_args()
    if not os.path.isfile(os.path.join(args.out, "config.json")):
        raise SystemExit(f"{args.out} has no config.json; run convert_gpt2.py first")
    with open(os.path.join(args.out, "config.json")) as f:
        n_pos = json.load(f)["n_positions"]
    tok = export(args.tokenizer, args.out, n_pos)
    print(f"wrote {', '.join(FILES)} to {args.out} (model_max_length {n_pos})")
    fail = 0
    for path in args.verify:
        compared, bad, skipped, n_ids = verify(tok, args.tokenizer, sample_lines(path, args.lines))
        print(f"verify {path}: {compared} lines, {n_ids} ids, {bad} mismatches, "
              f"{skipped} skipped (literal special-token text)")
        fail += bad
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
