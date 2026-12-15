"""
download_wikipedia.py — Download and preprocess English Wikipedia for LLM training.

Downloads the latest English Wikipedia dump, extracts article text using
wikiextractor, and optionally tokenizes into a binary .tokens file for
streaming training.

Steps:
  1. Download enwiki-latest-pages-articles.xml.bz2 (~22 GB compressed)
  2. Extract with wikiextractor → plain text files (~20 GB extracted)
  3. Concatenate into a single training file
  4. Optionally tokenize into binary .tokens format for streaming

Usage:
  python scripts/download_wikipedia.py                      # download + extract
  python scripts/download_wikipedia.py --tokenize           # also create .tokens file
  python scripts/download_wikipedia.py --skip_download       # extract only (if already downloaded)
  python scripts/download_wikipedia.py --max_articles 100000 # limit article count
"""

import argparse
import os
import sys
import time
import subprocess
import struct
import glob

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def download_wiki_dump(output_dir):
    """Download the latest English Wikipedia dump."""
    url = "https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles.xml.bz2"
    dump_path = os.path.join(output_dir, "enwiki-latest-pages-articles.xml.bz2")

    if os.path.exists(dump_path):
        size_gb = os.path.getsize(dump_path) / (1024**3)
        print(f"  Dump already exists: {dump_path} ({size_gb:.1f} GB)")
        return dump_path

    print(f"  Downloading from: {url}")
    print(f"  This is ~22 GB and will take a while...")

    # Use wget with progress bar
    try:
        subprocess.run(
            ["wget", "-c", "--progress=bar:force", "-O", dump_path, url],
            check=True,
        )
    except FileNotFoundError:
        # Fallback to curl
        subprocess.run(
            ["curl", "-L", "-C", "-", "-o", dump_path, url],
            check=True,
        )

    size_gb = os.path.getsize(dump_path) / (1024**3)
    print(f"  Downloaded: {size_gb:.1f} GB")
    return dump_path


def extract_wiki_text(dump_path, output_dir, processes=4):
    """Extract text from Wikipedia dump using wikiextractor."""
    extract_dir = os.path.join(output_dir, "extracted")

    if os.path.exists(extract_dir) and len(os.listdir(extract_dir)) > 0:
        # Count existing files
        txt_files = glob.glob(os.path.join(extract_dir, "**", "wiki_*"), recursive=True)
        print(f"  Extraction directory exists with {len(txt_files)} files")
        return extract_dir

    print(f"  Extracting with wikiextractor ({processes} processes)...")
    print(f"  Output: {extract_dir}")

    t0 = time.time()
    subprocess.run(
        [
            sys.executable, "-m", "wikiextractor.WikiExtractor",
            dump_path,
            "--output", extract_dir,
            "--processes", str(processes),
            "--no-templates",
        ],
        check=True,
    )
    elapsed = time.time() - t0
    print(f"  Extraction complete in {elapsed/60:.1f} min")
    return extract_dir


def concatenate_wiki_text(extract_dir, output_path, max_articles=None):
    """Concatenate extracted wiki articles into a single text file."""
    if os.path.exists(output_path):
        size_gb = os.path.getsize(output_path) / (1024**3)
        print(f"  Output file exists: {output_path} ({size_gb:.2f} GB)")
        return output_path

    print(f"  Concatenating articles → {output_path}")

    # Find all wiki_* files
    wiki_files = sorted(glob.glob(
        os.path.join(extract_dir, "**", "wiki_*"), recursive=True
    ))
    print(f"  Found {len(wiki_files)} extracted files")

    total_chars = 0
    article_count = 0
    t0 = time.time()

    with open(output_path, "w", encoding="utf-8") as out_f:
        for fpath in wiki_files:
            with open(fpath, "r", encoding="utf-8") as in_f:
                content = in_f.read()

            # wikiextractor format: <doc id=... title=...>text</doc>
            # Split by doc tags and extract text
            import re
            docs = re.findall(r'<doc[^>]*>(.*?)</doc>', content, re.DOTALL)

            for doc_text in docs:
                text = doc_text.strip()
                if len(text) < 50:
                    continue

                out_f.write(text)
                out_f.write("\n\n")
                total_chars += len(text) + 2
                article_count += 1

                if max_articles and article_count >= max_articles:
                    break

            if max_articles and article_count >= max_articles:
                break

            if article_count % 100000 == 0 and article_count > 0:
                elapsed = time.time() - t0
                print(f"    {article_count:,} articles, "
                      f"{total_chars/1e9:.2f} GB, "
                      f"{elapsed:.0f}s")

    elapsed = time.time() - t0
    size_gb = total_chars / (1024**3)
    print(f"  Done: {article_count:,} articles, {size_gb:.2f} GB, {elapsed:.0f}s")
    return output_path


def _tokenize_batch(args):
    """Worker function for parallel tokenization. Tokenizes a list of articles."""
    articles, tokenizer_path = args
    from tokenizer import BPETokenizer
    import array as _arr
    tok = BPETokenizer()
    tok.load(tokenizer_path)
    EOS_ID = 3
    result = _arr.array('I')
    count = 0
    for text in articles:
        text = text.strip()
        if len(text) < 50:
            continue
        tokens = tok.encode(text)
        result.extend(tokens)
        result.append(EOS_ID)
        count += 1
    return result, count


def tokenize_to_binary(text_path, tokens_path, tokenizer_path, vocab_size=8192,
                        processes=4):
    """Tokenize text file and write binary .tokens format for streaming.

    Inserts EOS token (id=3) between articles (separated by blank lines).
    This enables sequence packing with block-diagonal attention masking.
    Uses multiprocessing for parallel encoding.
    """
    if os.path.exists(tokens_path):
        # Read header to check
        with open(tokens_path, "rb") as f:
            total = struct.unpack("<Q", f.read(8))[0]
        if total > 0:
            print(f"  Token file exists: {tokens_path} ({total:,} tokens)")
            return tokens_path

    import array as _arr
    from tokenizer import BPETokenizer
    from multiprocessing import Pool

    tokenizer = BPETokenizer()
    if os.path.exists(tokenizer_path):
        print(f"  Loading tokenizer from {tokenizer_path}")
        tokenizer.load(tokenizer_path)
    else:
        # Train on a sample of the text
        print(f"  Training tokenizer (vocab_size={vocab_size})...")
        with open(text_path, "r", encoding="utf-8") as f:
            sample = f.read(100 * 1024 * 1024)
        t0 = time.time()
        tokenizer.train(sample, vocab_size=vocab_size)
        print(f"  Tokenizer trained in {time.time()-t0:.1f}s")
        tokenizer.save(tokenizer_path)
        print(f"  Saved to {tokenizer_path}")
        del sample

    EOS_ID = 3
    print(f"  Tokenizing {text_path} → {tokens_path}")
    print(f"  Inserting EOS (id={EOS_ID}) between articles for sequence packing")
    print(f"  Using {processes} parallel workers")
    CHUNK_SIZE = 10 * 1024 * 1024  # 10 MB read chunks
    BATCH_ARTICLES = 500  # articles per worker batch

    t0 = time.time()
    total_tokens = 0
    article_count = 0

    with open(tokens_path, "wb") as out_f:
        out_f.write(struct.pack("<Q", 0))  # placeholder header

        pool = Pool(processes)
        partial_article = ""
        pending_articles = []

        def flush_articles(articles_list, force=False):
            nonlocal total_tokens, article_count
            if not articles_list:
                return
            # Split into chunks for parallel processing
            batches = []
            for i in range(0, len(articles_list), BATCH_ARTICLES):
                batch = articles_list[i:i + BATCH_ARTICLES]
                batches.append((batch, tokenizer_path))

            results = pool.map(_tokenize_batch, batches)
            for result_arr, count in results:
                if len(result_arr) > 0:
                    out_f.write(result_arr.tobytes())
                    total_tokens += len(result_arr)
                    article_count += count

        with open(text_path, "r", encoding="utf-8") as in_f:
            while True:
                chunk = in_f.read(CHUNK_SIZE)
                if not chunk:
                    if partial_article.strip():
                        pending_articles.append(partial_article)
                    flush_articles(pending_articles)
                    break

                text = partial_article + chunk
                parts = text.split("\n\n")
                partial_article = parts[-1]

                for article_text in parts[:-1]:
                    pending_articles.append(article_text)

                # Flush when we have enough articles
                if len(pending_articles) >= BATCH_ARTICLES * processes:
                    flush_articles(pending_articles)
                    pending_articles = []

                    elapsed = time.time() - t0
                    mb_done = in_f.tell() / 1e6
                    tok_per_sec = total_tokens / max(elapsed, 0.1)
                    mb_per_sec = mb_done / max(elapsed, 0.1)
                    print(f"    {mb_done:.0f} MB processed, "
                          f"{article_count:,} articles, "
                          f"{total_tokens:,} tokens, "
                          f"{tok_per_sec:.0f} tok/s, "
                          f"{mb_per_sec:.2f} MB/s")

        pool.close()
        pool.join()

        # Update header with final token count
        out_f.seek(0)
        out_f.write(struct.pack("<Q", total_tokens))

    elapsed = time.time() - t0
    file_size = os.path.getsize(tokens_path) / (1024**3)
    print(f"  Done: {article_count:,} articles, {total_tokens:,} tokens, "
          f"{file_size:.2f} GB, {elapsed:.0f}s")
    return tokens_path


def main():
    parser = argparse.ArgumentParser(description="Download & preprocess Wikipedia")
    parser.add_argument("--output_dir", type=str, default="data/wikipedia")
    parser.add_argument("--skip_download", action="store_true")
    parser.add_argument("--skip_extract", action="store_true")
    parser.add_argument("--tokenize", action="store_true",
                        help="Also create binary .tokens file for streaming training")
    parser.add_argument("--max_articles", type=int, default=None,
                        help="Limit number of articles (for testing)")
    parser.add_argument("--vocab_size", type=int, default=8192)
    parser.add_argument("--tokenizer_path", type=str,
                        default="checkpoints/gpt2_gpu/tokenizer.json")
    parser.add_argument("--processes", type=int, default=4,
                        help="Parallel processes for wikiextractor")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    dump_path = os.path.join(args.output_dir, "enwiki-latest-pages-articles.xml.bz2")
    text_path = os.path.join(args.output_dir, "wikipedia_en.txt")
    tokens_path = os.path.join(args.output_dir, "wikipedia_en.tokens")

    print("=" * 60)
    print("  Wikipedia Download & Preprocessing")
    print("=" * 60)

    # Step 1: Download
    if not args.skip_download:
        print("\n[1/3] Downloading Wikipedia dump...")
        download_wiki_dump(args.output_dir)
    else:
        print("\n[1/3] Skipping download")

    # Step 2: Extract
    if not args.skip_extract:
        if not os.path.exists(dump_path):
            print("  ERROR: Dump file not found. Run without --skip_download first.")
            sys.exit(1)
        print("\n[2/3] Extracting article text...")
        extract_dir = extract_wiki_text(dump_path, args.output_dir,
                                         processes=args.processes)

        print("\n[3/3] Concatenating articles...")
        concatenate_wiki_text(extract_dir, text_path,
                              max_articles=args.max_articles)
    else:
        print("\n[2/3] Skipping extraction")
        print("[3/3] Skipping concatenation")

    # Step 4: Optional tokenization
    if args.tokenize:
        if not os.path.exists(text_path):
            print("  ERROR: Text file not found. Run extraction first.")
            sys.exit(1)
        print("\n[4/4] Tokenizing to binary format...")
        tokenize_to_binary(text_path, tokens_path,
                           args.tokenizer_path, args.vocab_size,
                           processes=args.processes)

    # Summary
    print("\n" + "=" * 60)
    print("  Summary")
    print("=" * 60)
    if os.path.exists(dump_path):
        print(f"  Dump:    {dump_path} ({os.path.getsize(dump_path)/1e9:.1f} GB)")
    if os.path.exists(text_path):
        print(f"  Text:    {text_path} ({os.path.getsize(text_path)/1e9:.1f} GB)")
    if os.path.exists(tokens_path):
        with open(tokens_path, "rb") as f:
            total = struct.unpack("<Q", f.read(8))[0]
        print(f"  Tokens:  {tokens_path} ({total:,} tokens, "
              f"{os.path.getsize(tokens_path)/1e9:.1f} GB)")

    print(f"\nTo train with Wikipedia:")
    print(f"  python training/train_gpt2_gpu.py --token_file {tokens_path}")


if __name__ == "__main__":
    main()
