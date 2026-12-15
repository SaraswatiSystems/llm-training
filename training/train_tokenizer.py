"""
Train BPE tokenizer on WikiText-2 and save it.

Usage:
  python3 training/train_tokenizer.py
  python3 training/train_tokenizer.py --vocab_size 1024 --sample_mb 2
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tokenizer import BPETokenizer


def main():
    parser = argparse.ArgumentParser(description="Train BPE tokenizer")
    parser.add_argument("--data", type=str, default="data/wikitext-2.txt")
    parser.add_argument("--vocab_size", type=int, default=1024)
    parser.add_argument("--sample_mb", type=float, default=2.0,
                        help="MB of text to use for training (0 = all)")
    parser.add_argument("--output", type=str, default="checkpoints/tokenizer_wiki.json")
    args = parser.parse_args()

    print("=" * 60)
    print("  BPE Tokenizer Training")
    print("=" * 60)

    # Load text (only read what we need for large files)
    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.data)
    print(f"\nLoading: {data_path}")
    file_size = os.path.getsize(data_path)
    print(f"  Total size: {file_size / 1024 / 1024:.2f} MB")

    if args.sample_mb > 0:
        sample_chars = int(args.sample_mb * 1024 * 1024)
        with open(data_path, "r", encoding="utf-8") as f:
            text = f.read(sample_chars)
        train_text = text
        print(f"  Using first {args.sample_mb} MB for BPE training")
    else:
        with open(data_path, "r", encoding="utf-8") as f:
            text = f.read()
        train_text = text
        print(f"  Using full text for BPE training")

    # Train tokenizer
    print(f"\nTraining BPE (vocab_size={args.vocab_size})...")
    tokenizer = BPETokenizer()
    t0 = time.time()
    tokenizer.train(train_text, vocab_size=args.vocab_size)
    t1 = time.time()
    print(f"  Done in {t1 - t0:.1f}s")
    print(f"  Final vocab size: {len(tokenizer)}")

    # Save
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.output)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tokenizer.save(out_path)
    print(f"  Saved to: {out_path}")

    # Test encoding on a small sample
    print(f"\nEncoding test (first 10KB)...")
    t0 = time.time()
    sample = text[:10000]
    ids = tokenizer.encode(sample)
    t1 = time.time()
    print(f"  10KB → {len(ids)} tokens in {t1 - t0:.1f}s")
    print(f"  Compression ratio: {len(sample) / len(ids):.1f} chars/token")

    # Decode test
    decoded = tokenizer.decode(ids)
    match = decoded[:100] == sample[:100]
    print(f"  Decode matches: {match}")

    # Estimate full encoding time
    chars_per_sec = len(sample) / (t1 - t0) if (t1 - t0) > 0 else float('inf')
    full_time = file_size / chars_per_sec
    print(f"\n  Estimated full encode time: {full_time:.0f}s ({full_time/60:.1f} min)")
    print(f"  Estimated total tokens: ~{int(file_size / (len(sample) / len(ids))):,}")

    # Show some vocab samples
    print(f"\nSample vocabulary (top merged tokens):")
    n_special = len(tokenizer.special_tokens)
    n_chars = len([v for v in tokenizer.vocab.values()
                   if len(v) == 1 and v not in tokenizer.special_tokens])
    n_merged = len(tokenizer) - n_special - n_chars
    print(f"  Special tokens: {n_special}")
    print(f"  Character tokens: {n_chars}")
    print(f"  Merged tokens: {n_merged}")

    # Show last 20 merged tokens (most complex)
    all_tokens = list(tokenizer.vocab.values())
    merged = [t for t in all_tokens if len(t) > 1 and t not in tokenizer.special_tokens]
    if merged:
        print(f"\n  Last 20 merges (most complex tokens):")
        for t in merged[-20:]:
            print(f"    '{t}'")

    print(f"\n{'=' * 60}")
    print(f"  Tokenizer ready: {out_path}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
