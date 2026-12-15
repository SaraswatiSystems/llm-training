"""
Database Loader — reads text from the custom database in chunks,
tokenizes it, and writes a binary token file for streaming training.

This solves the large-dataset problem:

  Problem:
    text = open("10GB.txt").read()     ← blows up RAM
    tokens = tokenizer.encode(text)    ← 10x worse (Python list overhead)

  Solution (two-phase):
    Phase 1 (this file — run once):
      DB → fetch 1000 rows → tokenize → write tokens to binary file
         → fetch next 1000 rows → tokenize → append to binary file
         → ... until all rows processed

    Phase 2 (streaming_dataset.py — run every training):
      Binary file → read chunk of 100K tokens → yield batches
                  → read next chunk → yield batches
                  → ... (constant memory, regardless of dataset size)

Binary token file format (.tokens):
  Header:  8 bytes = total token count (uint64, little-endian)
  Body:    N × 4 bytes = token IDs (uint32, little-endian)

Usage:
  from data.db_loader import DatabaseLoader

  loader = DatabaseLoader(
      db_path="/path/to/universal-database",
      table="training_data",
      text_column="text",
  )

  # Phase 1: preprocess DB → binary token file
  loader.preprocess(
      tokenizer=tokenizer,
      output_path="data/tokens.bin",
      chunk_size=1000,         # rows per DB fetch
  )

  # Or train tokenizer from DB too:
  loader.train_tokenizer_from_db(
      tokenizer=tokenizer,
      vocab_size=512,
      sample_rows=5000,        # don't need all rows to learn merges
  )
"""

import struct
import sys
import os


def _import_database_engine(db_path):
    """Import DatabaseEngine from the custom database project."""
    sys.path.insert(0, db_path)
    from engine.database_engine import DatabaseEngine
    return DatabaseEngine


class DatabaseLoader:
    def __init__(self, db_path, table, text_column="text",
                 storage_type="file", data_dir=None):
        """
        Args:
            db_path:      Path to the database project directory
                          (e.g., /path/to/universal-database)
            table:        Table name containing text data
            text_column:  Column name that holds the text
            storage_type: 'memory' or 'file'
            data_dir:     Data directory for file-backed storage
                          (defaults to db_path/data)
        """
        self.db_path = db_path
        self.table = table
        self.text_column = text_column

        DatabaseEngine = _import_database_engine(db_path)

        if data_dir is None:
            data_dir = os.path.join(db_path, "data")

        self.db = DatabaseEngine(
            storage_type=storage_type,
            data_dir=data_dir,
        )

    def count_rows(self):
        """Count total rows in the table."""
        results = self.db.execute_sql(
            f"SELECT COUNT(*) as cnt FROM {self.table}"
        )
        if results and len(results) > 0:
            row = results[0]
            if isinstance(row, dict):
                return row.get('cnt', row.get('COUNT(*)', 0))
            return row[0]
        return 0

    def fetch_chunk(self, offset, limit):
        """
        Fetch a chunk of text rows from the database.

        Args:
            offset: Row offset (skip first N rows)
            limit:  Max rows to fetch

        Returns:
            list of str — text values from the specified column
        """
        query = (
            f"SELECT {self.text_column} FROM {self.table} "
            f"LIMIT {limit} OFFSET {offset}"
        )
        results = self.db.execute_sql(query)

        texts = []
        for row in results:
            if isinstance(row, dict):
                val = row.get(self.text_column, "")
            elif isinstance(row, (list, tuple)):
                val = row[0]
            else:
                val = str(row)
            if val:
                texts.append(str(val))
        return texts

    def fetch_all_text_chunked(self, chunk_size=1000):
        """
        Generator that yields text strings from the DB in chunks.
        Never loads more than chunk_size rows into memory at once.

        Yields:
            str — one text value at a time
        """
        offset = 0
        while True:
            texts = self.fetch_chunk(offset, chunk_size)
            if not texts:
                break
            for text in texts:
                yield text
            if len(texts) < chunk_size:
                break
            offset += chunk_size

    def train_tokenizer_from_db(self, tokenizer, vocab_size=512,
                                 sample_rows=5000, chunk_size=1000):
        """
        Train BPE tokenizer by sampling text from the database.

        For large datasets, we don't need all rows to learn good merges —
        a representative sample is sufficient.

        Args:
            tokenizer:    BPETokenizer instance
            vocab_size:   Target vocabulary size
            sample_rows:  Max rows to use for training
            chunk_size:   Rows per DB fetch
        """
        print(f"  Sampling up to {sample_rows} rows for tokenizer training...")
        sample_text = []
        count = 0
        for text in self.fetch_all_text_chunked(chunk_size):
            sample_text.append(text)
            count += 1
            if count >= sample_rows:
                break

        combined = " ".join(sample_text)
        print(f"  Sampled {count} rows, {len(combined):,} characters")
        tokenizer.train(combined, vocab_size=vocab_size)
        print(f"  Tokenizer trained, vocab size: {len(tokenizer)}")

    def preprocess(self, tokenizer, output_path, chunk_size=1000,
                   separator=" "):
        """
        Read all text from DB in chunks, tokenize, and write to binary file.

        This is the key function — it processes the entire dataset with
        constant memory usage:

        Memory at any point:
          - ~chunk_size text strings (temporary)
          - ~chunk_size × avg_tokens_per_row token IDs (temporary)
          - File write buffer (tiny)

        The output binary file can then be streamed by StreamingDataset.

        Args:
            tokenizer:   Trained BPETokenizer
            output_path: Where to write the .tokens binary file
            chunk_size:  Rows to fetch per DB query
            separator:   String inserted between rows (space, newline, etc.)

        Flow:
            ┌──────────┐     ┌───────────┐     ┌──────────┐
            │ Database │────▶│ Tokenizer │────▶│ .tokens  │
            │ (chunks) │     │ (encode)  │     │ (binary) │
            └──────────┘     └───────────┘     └──────────┘
               1000 rows        encode()        append 4-byte ints
               at a time        per chunk       to file
        """
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        # Write header placeholder (8 bytes for total token count)
        # We'll come back and fill this in after processing all data.
        total_tokens = 0

        with open(output_path, "wb") as f:
            # Reserve 8 bytes for token count header
            f.write(struct.pack("<Q", 0))

            offset = 0
            chunk_num = 0

            while True:
                texts = self.fetch_chunk(offset, chunk_size)
                if not texts:
                    break

                # Join chunk texts and tokenize
                chunk_text = separator.join(texts)
                tokens = tokenizer.encode(chunk_text)

                # Write tokens as uint32 little-endian
                for token_id in tokens:
                    f.write(struct.pack("<I", token_id))

                total_tokens += len(tokens)
                chunk_num += 1

                if chunk_num % 10 == 0:
                    print(f"    Processed {chunk_num} chunks, "
                          f"{total_tokens:,} tokens so far...")

                if len(texts) < chunk_size:
                    break
                offset += chunk_size

            # Go back and write the actual token count in the header
            f.seek(0)
            f.write(struct.pack("<Q", total_tokens))

        file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"  Preprocessing complete:")
        print(f"    Total tokens:  {total_tokens:,}")
        print(f"    Binary file:   {output_path} ({file_size_mb:.1f} MB)")
        print(f"    DB chunks:     {chunk_num}")

        return total_tokens

    def preprocess_to_blob(self, tokenizer, blob_id="tokens", chunk_size=1000,
                           separator=" "):
        """
        Read all text from DB in chunks, tokenize, and store as a blob
        in the database instead of writing to a file on disk.

        Uses the database's built-in blob storage with chunked writes.
        The blob has the same binary format as the file-based approach:
          Header:  8 bytes = total token count (uint64, little-endian)
          Body:    N × 4 bytes = token IDs (uint32, little-endian)

        The blob can then be streamed by BlobStreamingDataset using
        byte-range reads.

        Args:
            tokenizer:   Trained BPETokenizer
            blob_id:     Blob identifier in the database (default: 'tokens')
            chunk_size:  Rows to fetch per DB query
            separator:   String inserted between rows

        Flow:
            ┌──────────┐     ┌───────────┐     ┌──────────┐
            │ Database  │────▶│ Tokenizer │────▶│  Blob    │
            │ (table    │     │ (encode)  │     │ (same DB)│
            │  chunks)  │     │           │     │          │
            └──────────┘     └───────────┘     └──────────┘
               1000 rows        encode()        stored as
               at a time        per chunk       binary blob
        """
        # Build the full binary data in memory-efficient way
        # Accumulate token bytes, then store as one blob
        token_bytes = bytearray()
        # Reserve 8 bytes for header (will fill in at the end)
        token_bytes.extend(struct.pack("<Q", 0))

        total_tokens = 0
        offset = 0
        chunk_num = 0

        while True:
            texts = self.fetch_chunk(offset, chunk_size)
            if not texts:
                break

            chunk_text = separator.join(texts)
            tokens = tokenizer.encode(chunk_text)

            for token_id in tokens:
                token_bytes.extend(struct.pack("<I", token_id))

            total_tokens += len(tokens)
            chunk_num += 1

            if chunk_num % 10 == 0:
                print(f"    Processed {chunk_num} chunks, "
                      f"{total_tokens:,} tokens so far...")

            if len(texts) < chunk_size:
                break
            offset += chunk_size

        # Write the actual token count into the header
        struct.pack_into("<Q", token_bytes, 0, total_tokens)

        # Delete old blob if it exists
        try:
            self.db.blob_delete(blob_id)
        except Exception:
            pass

        # Store as blob in the database
        result = self.db.blob_put(
            blob_id, bytes(token_bytes),
            metadata={
                "type": "token_data",
                "total_tokens": total_tokens,
                "format": "uint32_le",
            }
        )

        blob_size_mb = result.get('size', len(token_bytes)) / (1024 * 1024)
        print(f"  Preprocessing complete (blob storage):")
        print(f"    Total tokens:  {total_tokens:,}")
        print(f"    Blob ID:       {blob_id}")
        print(f"    Blob size:     {blob_size_mb:.1f} MB")
        print(f"    Blob chunks:   {result.get('chunks', '?')}")
        print(f"    DB chunks:     {chunk_num}")

        return total_tokens
