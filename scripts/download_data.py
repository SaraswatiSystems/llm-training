"""
download_data.py — Download training datasets from the web.

Uses only Python's standard library (urllib, zipfile) — no pip installs needed.

Available datasets:
  wikitext-2   : ~2MB of clean Wikipedia articles (default, good starting point)
  wikitext-103 : ~500MB of Wikipedia articles (large, will be slow in pure Python)
  tiny-shakespeare : ~1MB of Shakespeare plays (small, fast to train)

Usage:
  python3 scripts/download_data.py                          # Download WikiText-2 (default)
  python3 scripts/download_data.py --dataset tiny-shakespeare
  python3 scripts/download_data.py --dataset wikitext-2 --insert  # Download + insert into DB

Full workflow:
  Step 1: python3 scripts/download_data.py --dataset wikitext-2 --insert
  Step 2: python3 training/train.py --db_path /path/to/universal-database \\
            --db_data_dir ./db_data --use_blob
"""

import argparse
import os
import sys
import urllib.request
import zipfile
import io

DB_PATH = os.environ.get("UDB_PATH", "./database")  # path to a universal-database checkout

DATASETS = {
    "wikitext-2": {
        "url": "https://cosmo.zip/pub/datasets/wikitext-2-raw/wiki.train.raw",
        "description": "WikiText-2 — ~2MB of clean Wikipedia articles",
        "single_file": True,
        "extra_files": {
            "val": "https://cosmo.zip/pub/datasets/wikitext-2-raw/wiki.valid.raw",
            "test": "https://cosmo.zip/pub/datasets/wikitext-2-raw/wiki.test.raw",
        },
    },
    "tiny-shakespeare": {
        "url": "https://huggingface.co/datasets/Trelis/tiny-shakespeare/resolve/main/input.txt",
        "description": "Tiny Shakespeare — ~1MB of Shakespeare plays",
        "single_file": True,
    },
}


def download_file(url, dest_path):
    """Download a file with progress reporting (follows redirects)."""
    print(f"  Downloading from: {url}")

    # Follow redirects manually
    max_redirects = 5
    for _ in range(max_redirects):
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            response = urllib.request.urlopen(req)
            break
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308):
                url = e.headers.get("Location", url)
                print(f"  Redirected to: {url}")
                continue
            raise
    else:
        raise RuntimeError(f"Too many redirects for {url}")

    total_size = response.headers.get("Content-Length")
    if total_size:
        total_size = int(total_size)
        print(f"  File size: {total_size / (1024*1024):.1f} MB")

    downloaded = 0
    chunk_size = 64 * 1024  # 64KB chunks

    with open(dest_path, "wb") as f:
        while True:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            f.write(chunk)
            downloaded += len(chunk)

            if total_size:
                pct = downloaded / total_size * 100
                mb = downloaded / (1024 * 1024)
                print(f"\r  Downloaded: {mb:.1f} MB ({pct:.0f}%)", end="", flush=True)
            else:
                mb = downloaded / (1024 * 1024)
                print(f"\r  Downloaded: {mb:.1f} MB", end="", flush=True)

    print()
    return dest_path


def extract_zip(zip_path, extract_to):
    """Extract a zip file."""
    print(f"  Extracting: {zip_path}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)
    print(f"  Extracted to: {extract_to}")


def download_dataset(dataset_name, output_dir):
    """Download and extract a dataset, return path to train file."""
    if dataset_name not in DATASETS:
        print(f"  Unknown dataset: {dataset_name}")
        print(f"  Available: {', '.join(DATASETS.keys())}")
        sys.exit(1)

    info = DATASETS[dataset_name]
    print(f"\n  Dataset: {info['description']}")

    os.makedirs(output_dir, exist_ok=True)

    out_path = os.path.join(output_dir, f"{dataset_name}.txt")
    if os.path.exists(out_path):
        print(f"  Already downloaded: {out_path}")
    else:
        download_file(info["url"], out_path)

    file_size = os.path.getsize(out_path)
    print(f"  Saved: {out_path} ({file_size / 1024:.0f} KB)")

    # Download extra files (val, test) if available
    for label, extra_url in info.get("extra_files", {}).items():
        extra_path = os.path.join(output_dir, f"{dataset_name}_{label}.txt")
        if not os.path.exists(extra_path):
            print(f"\n  Downloading {label} split...")
            download_file(extra_url, extra_path)
            extra_size = os.path.getsize(extra_path)
            print(f"  Saved: {extra_path} ({extra_size / 1024:.0f} KB)")

    return out_path


def insert_into_db(filepath, table_name, db_data_dir, split_mode="paragraph",
                   min_length=10, clear=True):
    """Insert downloaded text file into the database."""
    print(f"\n  Inserting into database...")
    print(f"  File:  {filepath}")
    print(f"  Table: {table_name}")

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from prepare_data import get_db, create_table, insert_from_file

    db, data_dir = get_db(data_dir=db_data_dir)

    if clear:
        try:
            db.drop_table(table_name)
            print(f"  Dropped existing table '{table_name}'")
        except Exception:
            pass

    create_table(db, table_name)

    count = insert_from_file(
        db, table_name, filepath,
        split_mode=split_mode,
        min_length=min_length,
    )

    # Verify
    final_count = db.execute_sql(
        f"SELECT COUNT(*) as cnt FROM {table_name}"
    )
    if final_count and isinstance(final_count[0], dict):
        total_rows = final_count[0].get('cnt', '?')
    else:
        total_rows = '?'

    print(f"\n  Total rows in '{table_name}': {total_rows}")
    return count


def main():
    parser = argparse.ArgumentParser(
        description="Download training datasets from the web"
    )
    parser.add_argument(
        "--dataset", type=str, default="wikitext-2",
        choices=list(DATASETS.keys()),
        help="Which dataset to download (default: wikitext-2)",
    )
    parser.add_argument(
        "--output_dir", type=str, default="data",
        help="Directory to save downloaded data (default: data/)",
    )
    parser.add_argument(
        "--insert", action="store_true",
        help="Also insert into database after downloading",
    )
    parser.add_argument(
        "--table", type=str, default="training_data",
        help="Database table name (default: training_data)",
    )
    parser.add_argument(
        "--split", type=str, default="paragraph",
        choices=["paragraph", "line", "chunk"],
        help="How to split text into rows (default: paragraph)",
    )
    parser.add_argument(
        "--db_data_dir", type=str, default=None,
        help="Database data directory",
    )
    parser.add_argument(
        "--no_clear", action="store_true",
        help="Don't clear existing table before inserting",
    )
    parser.add_argument(
        "--list", action="store_true",
        help="List available datasets and exit",
    )

    args = parser.parse_args()

    if args.list:
        print("\nAvailable datasets:")
        for name, info in DATASETS.items():
            print(f"  {name:20s} — {info['description']}")
        print()
        return

    print("=" * 60)
    print("  Download Training Data")
    print("=" * 60)

    # Download
    train_file = download_dataset(args.dataset, args.output_dir)

    # Optionally insert into DB
    if args.insert:
        db_data_dir = args.db_data_dir or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "db_data"
        )
        insert_into_db(
            train_file,
            table_name=args.table,
            db_data_dir=db_data_dir,
            split_mode=args.split,
            min_length=10,
            clear=not args.no_clear,
        )

    print(f"\n{'=' * 60}")
    print(f"  Data ready: {train_file}")
    if not args.insert:
        print(f"\n  To insert into DB and train:")
        print(f"    python3 scripts/download_data.py --dataset {args.dataset} --insert")
        print(f"    python3 training/train.py \\")
        print(f"      --db_path {DB_PATH} \\")
        print(f"      --db_data_dir ./db_data \\")
        print(f"      --use_blob")
    else:
        print(f"\n  Next step — train:")
        print(f"    python3 training/train.py \\")
        print(f"      --db_path {DB_PATH} \\")
        print(f"      --db_data_dir {args.db_data_dir or './db_data'} \\")
        print(f"      --use_blob")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
