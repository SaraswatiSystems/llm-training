"""
prepare_data.py — Insert training data into the database.

This is the FIRST step before training. It reads text from a file
and inserts it into the database as rows, so the training pipeline
can stream from it.

Full workflow:
  Step 1: python3 scripts/prepare_data.py --input data.txt
  Step 2: python3 training/train.py --db_path /path/to/universal-database

What this script does:

  ┌──────────────┐     ┌────────────────┐     ┌──────────────┐
  │  Text file   │────▶│  Split into    │────▶│  Database    │
  │  (any size)  │     │  chunks/lines  │     │  (rows)      │
  │  data.txt    │     │  1 row per     │     │  table:      │
  │              │     │  paragraph or  │     │  training_   │
  │              │     │  N lines       │     │  data        │
  └──────────────┘     └────────────────┘     └──────────────┘
     read in              never holds           INSERT one
     chunks               whole file            row at a time

Splitting strategies:
  --split paragraph  : Split on blank lines (default, good for articles/books)
  --split line       : One database row per line (good for sentence data)
  --split chunk      : Fixed character chunks (good for raw text dumps)

Usage:
  # Insert from a text file (split by paragraphs)
  python3 scripts/prepare_data.py --input mydata.txt

  # Insert line-by-line
  python3 scripts/prepare_data.py --input sentences.txt --split line

  # Insert from multiple files
  python3 scripts/prepare_data.py --input file1.txt file2.txt file3.txt

  # Custom table name and chunk size
  python3 scripts/prepare_data.py --input data.txt --table my_corpus --chunk_chars 2000

  # Use built-in sample data (for testing)
  python3 scripts/prepare_data.py --sample

  # Then train:
  python3 training/train.py --db_path /path/to/universal-database --db_data_dir ./db_data
"""

import argparse
import os
import sys

DB_PATH = os.environ.get("UDB_PATH", "./database")  # path to a universal-database checkout


def get_db(storage_type="file", data_dir=None):
    """Connect to the database."""
    sys.path.insert(0, DB_PATH)
    from engine.database_engine import DatabaseEngine

    if data_dir is None:
        data_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "db_data"
        )
    os.makedirs(data_dir, exist_ok=True)
    return DatabaseEngine(storage_type=storage_type, data_dir=data_dir), data_dir


def create_table(db, table_name):
    """Create the training data table if it doesn't exist."""
    try:
        db.create_table(table_name, {"id": int, "text": str})
        print(f"  Created table '{table_name}'")
    except Exception:
        # Table already exists
        print(f"  Table '{table_name}' already exists")


def read_file_in_chunks(filepath, read_size=1024 * 1024):
    """Generator that reads a file in chunks (default 1MB at a time)."""
    with open(filepath, "r", encoding="utf-8") as f:
        while True:
            chunk = f.read(read_size)
            if not chunk:
                break
            yield chunk


def split_paragraphs_streaming(filepath):
    """
    Yield paragraphs from a file without loading it all into memory.
    A paragraph = text between blank lines.
    """
    current_paragraph = []

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped == "":
                if current_paragraph:
                    yield " ".join(current_paragraph)
                    current_paragraph = []
            else:
                current_paragraph.append(stripped)

    if current_paragraph:
        yield " ".join(current_paragraph)


def split_lines_streaming(filepath):
    """Yield non-empty lines from a file."""
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                yield stripped


def split_chunks_streaming(filepath, chunk_chars=1000):
    """Yield fixed-size character chunks from a file."""
    buffer = ""
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            buffer += line
            while len(buffer) >= chunk_chars:
                yield buffer[:chunk_chars]
                buffer = buffer[chunk_chars:]
    if buffer.strip():
        yield buffer


def insert_from_file(db, table_name, filepath, split_mode="paragraph",
                     chunk_chars=1000, min_length=10):
    """
    Read a text file and insert rows into the database.

    Args:
        db:          DatabaseEngine instance
        table_name:  Target table
        filepath:    Path to text file
        split_mode:  'paragraph', 'line', or 'chunk'
        chunk_chars: Characters per chunk (for 'chunk' mode)
        min_length:  Skip texts shorter than this
    """
    print(f"\n  Inserting from: {filepath}")
    print(f"  Split mode: {split_mode}")

    if split_mode == "paragraph":
        text_iter = split_paragraphs_streaming(filepath)
    elif split_mode == "line":
        text_iter = split_lines_streaming(filepath)
    elif split_mode == "chunk":
        text_iter = split_chunks_streaming(filepath, chunk_chars)
    else:
        raise ValueError(f"Unknown split mode: {split_mode}")

    row_id = 0
    # Get current max ID to avoid collisions
    try:
        existing = db.execute_sql(f"SELECT COUNT(*) as cnt FROM {table_name}")
        if existing and isinstance(existing[0], dict):
            row_id = existing[0].get('cnt', 0)
    except Exception:
        pass

    inserted = 0
    total_chars = 0

    for text in text_iter:
        if len(text) < min_length:
            continue
        db.insert(table_name, {"id": row_id, "text": text})
        row_id += 1
        inserted += 1
        total_chars += len(text)

        if inserted % 500 == 0:
            print(f"    Inserted {inserted} rows ({total_chars:,} chars)...")

    print(f"  Done: {inserted} rows, {total_chars:,} characters")
    return inserted


SAMPLE_TEXTS = [
    "The quick brown fox jumps over the lazy dog. The dog barked at the fox. They chased each other around the yard until they were both tired.",
    "Once upon a time, there was a small village at the edge of a great forest. The villagers lived peacefully, tending their gardens and raising their animals.",
    "Every morning, the sun would rise over the mountains and cast golden light across the valley. The children would play in the fields while their parents worked.",
    "In the evening, they would gather around the fire and tell stories of adventures and distant lands. The wise old woman of the village knew many tales.",
    "She would speak of heroes and dragons, of magic and mystery. She would speak of a time when the world was young and full of wonder.",
    "The children listened with wide eyes, dreaming of the day they too would have their own adventures. And so life went on in the village.",
    "Season after season, year after year. The trees grew tall, the rivers flowed, and the people lived their lives with joy and purpose.",
    "Sometimes a traveler would pass through, bringing news of the wider world. The villagers would welcome them warmly, offering food and shelter.",
    "In return, the travelers would share their stories and experiences. This was the way of things in the village, a place of kindness and community.",
    "Everyone looked after one another and the simple pleasures of life were cherished above all else. Knowledge was passed from generation to generation.",
    "The blacksmith forged tools and weapons. The baker made bread and pastries. The farmer grew crops and raised livestock. Each person had a role.",
    "When winter came, the village would huddle together for warmth. Stories were told, songs were sung, and the bonds of community grew ever stronger.",
    "Spring brought new life and new hope. The fields were plowed, seeds were planted, and the cycle of life continued as it always had.",
    "The river that ran through the village provided water for drinking, washing, and irrigation. Fish were caught and shared among the families.",
    "At the heart of the village stood an ancient oak tree. It was said to be as old as the village itself, a living monument to the passage of time.",
]


def main():
    parser = argparse.ArgumentParser(
        description="Insert training data into database"
    )
    parser.add_argument("--input", type=str, nargs="+", default=None,
                        help="Text file(s) to insert")
    parser.add_argument("--sample", action="store_true",
                        help="Use built-in sample data (for testing)")
    parser.add_argument("--table", type=str, default="training_data",
                        help="Database table name (default: training_data)")
    parser.add_argument("--split", type=str, default="paragraph",
                        choices=["paragraph", "line", "chunk"],
                        help="How to split text into rows")
    parser.add_argument("--chunk_chars", type=int, default=1000,
                        help="Characters per chunk (for --split chunk)")
    parser.add_argument("--min_length", type=int, default=10,
                        help="Skip texts shorter than this")
    parser.add_argument("--db_data_dir", type=str, default=None,
                        help="Database data directory")
    parser.add_argument("--clear", action="store_true",
                        help="Drop and recreate the table before inserting")

    args = parser.parse_args()

    if not args.input and not args.sample:
        parser.error("Provide --input FILE(s) or --sample")

    print("=" * 60)
    print("  Prepare Training Data — Insert into Database")
    print("=" * 60)

    db, data_dir = get_db(data_dir=args.db_data_dir)
    print(f"\n  Database: {DB_PATH}")
    print(f"  Data dir: {data_dir}")
    print(f"  Table:    {args.table}")

    # Clear table if requested
    if args.clear:
        try:
            db.drop_table(args.table)
            print(f"  Dropped existing table '{args.table}'")
        except Exception:
            pass

    create_table(db, args.table)

    total_inserted = 0

    if args.sample:
        # Insert built-in sample data
        print("\n  Using built-in sample data...")
        row_id = 0
        for text in SAMPLE_TEXTS:
            db.insert(args.table, {"id": row_id, "text": text})
            row_id += 1
        total_inserted = len(SAMPLE_TEXTS)
        print(f"  Inserted {total_inserted} sample rows")

    else:
        # Insert from files
        for filepath in args.input:
            if not os.path.exists(filepath):
                print(f"  WARNING: File not found: {filepath}, skipping")
                continue
            count = insert_from_file(
                db, args.table, filepath,
                split_mode=args.split,
                chunk_chars=args.chunk_chars,
                min_length=args.min_length,
            )
            total_inserted += count

    # Verify
    final_count = db.execute_sql(
        f"SELECT COUNT(*) as cnt FROM {args.table}"
    )
    if final_count and isinstance(final_count[0], dict):
        total_rows = final_count[0].get('cnt', '?')
    else:
        total_rows = '?'

    print(f"\n{'=' * 60}")
    print(f"  Total rows in '{args.table}': {total_rows}")
    print(f"  Data dir: {data_dir}")
    print(f"\n  Next step — train from this data:")
    print(f"    python3 training/train.py \\")
    print(f"      --db_path {DB_PATH} \\")
    print(f"      --db_table {args.table} \\")
    print(f"      --db_data_dir {data_dir}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
