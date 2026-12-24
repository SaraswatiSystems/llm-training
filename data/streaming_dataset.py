"""
Streaming Dataset — reads tokenized data from a binary file in chunks.

This is the training-side counterpart to db_loader.py's preprocess step.
It keeps memory constant regardless of dataset size.

How it works:

  ┌────────────────────────────────────────────────────────┐
  │  .tokens binary file (could be 10GB+)                  │
  │  [header: 8 bytes] [token0] [token1] [token2] ...      │
  │                     4 bytes each (uint32)               │
  └─────────────────────────┬──────────────────────────────┘
                            │
                            ▼
  ┌────────────────────────────────────────────────────────┐
  │  StreamingDataset                                       │
  │                                                         │
  │  Reads chunk_size tokens at a time into memory:         │
  │    chunk = [token_345000 ... token_445000]   (100K ids) │
  │                                                         │
  │  Creates (input, target) pairs from current chunk:      │
  │    input  = chunk[i : i+seq_len]                        │
  │    target = chunk[i+1 : i+seq_len+1]                    │
  │                                                         │
  │  When all samples in chunk are exhausted:               │
  │    → read next 100K tokens from file                    │
  │    → repeat                                             │
  └────────────────────────────────────────────────────────┘

Memory usage:
  - chunk_size × 28 bytes (Python int overhead) ≈ 2.8 MB per 100K tokens
  - Plus batch buffers ≈ negligible
  - TOTAL: ~3-5 MB regardless of whether dataset is 1MB or 100GB

Comparison with in-memory dataset.py:
  dataset.py:             StreamingDataset:
    Load ALL tokens          Load 100K tokens at a time
    into RAM at once         from binary file
    ↓                        ↓
    10GB dataset =           10GB dataset =
    ~70GB RAM                ~5MB RAM (constant)
"""

import struct
import random
import array as _arr


def read_token_file_header(path):
    """Read the total token count from a .tokens binary file header."""
    with open(path, "rb") as f:
        data = f.read(8)
        total_tokens = struct.unpack("<Q", data)[0]
    return total_tokens


class StreamingDataset:
    """
    Streams (input, target) pairs from a binary token file.

    Reads only chunk_size tokens into memory at a time.
    When the current chunk is exhausted, loads the next chunk from disk.
    """

    HEADER_SIZE = 8  # 8 bytes for uint64 token count
    TOKEN_SIZE = 4   # 4 bytes per uint32 token

    def __init__(self, path, seq_len, chunk_size=100_000):
        """
        Args:
            path:       Path to .tokens binary file (from db_loader.preprocess)
            seq_len:    Sequence length for training
            chunk_size: How many tokens to load per chunk (controls memory)
        """
        self.path = path
        self.seq_len = seq_len
        self.chunk_size = chunk_size

        self.total_tokens = read_token_file_header(path)
        self.total_samples = max(0, (self.total_tokens - 1) // seq_len)

        # How many chunks in the file
        self.num_chunks = max(1, (self.total_tokens + chunk_size - 1) // chunk_size)

        # Current state
        self._chunk_idx = 0
        self._chunk_data = _arr.array('I')
        self._chunk_offset = 0  # token offset in file for current chunk

    def __len__(self):
        return self.total_samples

    def _load_chunk(self, chunk_idx):
        """Load a specific chunk from disk into memory as array.array (no Python int objects)."""
        token_offset = chunk_idx * self.chunk_size
        if token_offset >= self.total_tokens:
            return _arr.array('I')

        # How many tokens to read
        remaining = self.total_tokens - token_offset
        n_tokens = min(self.chunk_size, remaining)

        # Seek to position in file (skip header + previous tokens)
        byte_offset = self.HEADER_SIZE + token_offset * self.TOKEN_SIZE
        with open(self.path, "rb") as f:
            f.seek(byte_offset)
            data = f.read(n_tokens * self.TOKEN_SIZE)

        # Load directly into array.array (C-level, avoids Python int objects)
        tokens = _arr.array('I')
        tokens.frombytes(data)
        return tokens

    def _samples_in_chunk(self, chunk_data):
        """How many (input, target) pairs can we get from this chunk."""
        if len(chunk_data) <= self.seq_len:
            return 0
        return (len(chunk_data) - 1) // self.seq_len

    def get_sample(self, idx_in_chunk):
        """Get one (input, target) pair from the current chunk."""
        start = idx_in_chunk * self.seq_len
        end = start + self.seq_len
        input_ids = self._chunk_data[start:end]
        target_ids = self._chunk_data[start + 1:end + 1]
        return input_ids, target_ids

    def iter_chunks(self):
        """
        Generator that yields all chunks in order.
        Each yield provides the chunk data loaded into memory.
        """
        for ci in range(self.num_chunks):
            chunk = self._load_chunk(ci)
            if chunk:
                yield ci, chunk


class StreamingDataLoader:
    """
    Batched data loader that streams from a binary token file.

    Flow per epoch:
      for each chunk in file:
        load chunk (100K tokens) into memory
        create sample indices within chunk
        optionally shuffle indices
        yield batches of (input_ids, target_ids)
        discard chunk, load next

    This means at any point, only ONE chunk is in memory.
    """

    def __init__(self, dataset, batch_size, shuffle=False, drop_last=True):
        """
        Args:
            dataset:    StreamingDataset instance
            batch_size: Number of sequences per batch
            shuffle:    Shuffle sample order within each chunk
            drop_last:  Drop the last incomplete batch
        """
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

    def __len__(self):
        """Approximate number of batches per epoch."""
        total_samples = len(self.dataset)
        if self.drop_last:
            return total_samples // self.batch_size
        return (total_samples + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        """
        Iterate through the entire dataset, one chunk at a time.

        Memory profile:
          ┌──────────────┐
          │ chunk 0      │ ← load 100K tokens
          │ yield batches│
          │ discard      │
          ├──────────────┤
          │ chunk 1      │ ← load next 100K tokens
          │ yield batches│
          │ discard      │
          ├──────────────┤
          │ ...          │
          └──────────────┘
        """
        for chunk_idx, chunk_data in self.dataset.iter_chunks():
            n_samples = self.dataset._samples_in_chunk(chunk_data)
            if n_samples == 0:
                continue

            # Temporarily set chunk data on dataset
            self.dataset._chunk_data = chunk_data

            indices = list(range(n_samples))
            if self.shuffle:
                random.shuffle(indices)

            batch_inputs = []
            batch_targets = []

            for idx in indices:
                inp, tgt = self.dataset.get_sample(idx)
                # Only add complete sequences
                if len(inp) == self.dataset.seq_len and len(tgt) == self.dataset.seq_len:
                    batch_inputs.append(inp)
                    batch_targets.append(tgt)

                if len(batch_inputs) == self.batch_size:
                    yield batch_inputs, batch_targets
                    batch_inputs = []
                    batch_targets = []

            if batch_inputs and not self.drop_last:
                yield batch_inputs, batch_targets

            # Free chunk memory
            self.dataset._chunk_data = _arr.array('I')


def create_streaming_dataloaders(token_file_path, seq_len, batch_size,
                                  chunk_size=100_000, train_split=0.9):
    """
    Create train and val streaming data loaders from a binary token file.

    Instead of splitting the tokens in memory, we split the file by
    byte ranges — train gets the first 90% of chunks, val gets the rest.

    Args:
        token_file_path: Path to .tokens binary file
        seq_len:         Sequence length
        batch_size:      Batch size
        chunk_size:      Tokens per chunk (controls memory)
        train_split:     Fraction for training (default 0.9)

    Returns:
        (train_loader, val_loader)
    """
    total_tokens = read_token_file_header(token_file_path)

    # Cap chunk_size to total tokens for small datasets
    chunk_size = min(chunk_size, total_tokens)

    split_token = int(total_tokens * train_split)

    # For small datasets, don't round to chunk boundary —
    # just use the raw split point
    if total_tokens <= chunk_size:
        split_token = max(split_token, seq_len + 1)
        split_token = min(split_token, total_tokens - seq_len - 1)
        if split_token <= 0:
            split_token = total_tokens  # all for training, no val
    else:
        # Round split to chunk boundary for clean separation
        split_token = (split_token // chunk_size) * chunk_size
        if split_token == 0:
            split_token = chunk_size
        if split_token >= total_tokens:
            split_token = total_tokens

    train_tokens = split_token
    val_tokens = total_tokens - split_token

    # Create separate binary files for train and val
    # (simpler than trying to offset within one file)
    # Actually, we can just use offset-based reading:

    train_dataset = _OffsetStreamingDataset(
        token_file_path, seq_len, chunk_size,
        start_token=0, end_token=train_tokens
    )
    val_dataset = _OffsetStreamingDataset(
        token_file_path, seq_len, chunk_size,
        start_token=train_tokens, end_token=total_tokens
    )

    train_loader = StreamingDataLoader(
        train_dataset, batch_size, shuffle=True, drop_last=True
    )
    val_loader = StreamingDataLoader(
        val_dataset, batch_size, shuffle=False, drop_last=True
    )

    return train_loader, val_loader


class _OffsetStreamingDataset(StreamingDataset):
    """StreamingDataset that reads a sub-range of the token file."""

    def __init__(self, path, seq_len, chunk_size, start_token, end_token):
        self.path = path
        self.seq_len = seq_len
        self.chunk_size = chunk_size

        self.start_token = start_token
        self.end_token = end_token
        self.total_tokens = end_token - start_token
        self.total_samples = max(0, (self.total_tokens - 1) // seq_len)
        self.num_chunks = max(1, (self.total_tokens + chunk_size - 1) // chunk_size)

        self._chunk_data = _arr.array('I')

    def _load_chunk(self, chunk_idx):
        """Load chunk from the sub-range of the file as array.array."""
        token_offset = self.start_token + chunk_idx * self.chunk_size
        if token_offset >= self.end_token:
            return _arr.array('I')

        remaining = self.end_token - token_offset
        n_tokens = min(self.chunk_size, remaining)

        byte_offset = StreamingDataset.HEADER_SIZE + token_offset * StreamingDataset.TOKEN_SIZE
        with open(self.path, "rb") as f:
            f.seek(byte_offset)
            data = f.read(n_tokens * StreamingDataset.TOKEN_SIZE)

        tokens = _arr.array('I')
        tokens.frombytes(data)
        return tokens


# ============================================================
# Packed Streaming — sequence packing for variable-length articles
# ============================================================

class PackedStreamingDataLoader:
    """
    Packs variable-length articles into fixed (B, S) tensors for training.

    Articles in the token stream are separated by EOS tokens (id=3).
    Multiple short articles are packed into a single S-length sequence,
    with doc_ids tracking which article each position belongs to.

    This eliminates padding waste: every position contains real content.
    Effective throughput increases 20-40% compared to fixed-window sampling.

    Each batch yields:
        (batch_inputs, batch_targets, batch_doc_ids)
    where:
        batch_inputs[b]:   array.array('i', S)  — input token IDs
        batch_targets[b]:  array.array('i', S)  — target token IDs
        batch_doc_ids[b]:  array.array('i', S)  — document ID per position

    Attention masking: position i attends to j only if j<=i AND doc_ids[i]==doc_ids[j].
    Loss at document boundaries (~1-2% of positions) is slightly wrong (target from
    next article) but the throughput gain far outweighs this minor noise.
    """

    EOS_ID = 3

    def __init__(self, dataset, batch_size, seq_len, shuffle=False):
        self.dataset = dataset
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.shuffle = shuffle

    def __len__(self):
        total_tokens = self.dataset.total_tokens
        return max(1, total_tokens // (self.batch_size * self.seq_len))

    def __iter__(self):
        S = self.seq_len
        B = self.batch_size

        batch_inputs = []
        batch_targets = []
        batch_doc_ids = []

        # Running buffer for packing across chunks
        buf_tokens = _arr.array('I')  # packed token stream (need S+1 for input/target)
        buf_doc_ids = _arr.array('i')  # doc ID per token
        doc_id = 0

        for chunk_idx, chunk_data in self.dataset.iter_chunks():
            # Split chunk at EOS tokens to find articles
            articles = []
            art_start = 0
            for i in range(len(chunk_data)):
                if chunk_data[i] == self.EOS_ID:
                    if i > art_start:
                        articles.append(chunk_data[art_start:i])
                    art_start = i + 1
            if art_start < len(chunk_data):
                articles.append(chunk_data[art_start:])

            if self.shuffle:
                random.shuffle(articles)

            for article in articles:
                if len(article) < 2:
                    continue

                # Add article to buffer
                buf_tokens.extend(article)
                buf_doc_ids.extend([doc_id] * len(article))
                doc_id += 1

                # Emit complete sequences from buffer
                while len(buf_tokens) >= S + 1:
                    inp = _arr.array('i', (int(buf_tokens[j]) for j in range(S)))
                    tgt = _arr.array('i', (int(buf_tokens[j]) for j in range(1, S + 1)))
                    dids = _arr.array('i', buf_doc_ids[:S])
                    batch_inputs.append(inp)
                    batch_targets.append(tgt)
                    batch_doc_ids.append(dids)

                    if len(batch_inputs) == B:
                        yield batch_inputs, batch_targets, batch_doc_ids
                        batch_inputs = []
                        batch_targets = []
                        batch_doc_ids = []

                    # Remove consumed tokens (keep 1 overlap for next target)
                    buf_tokens = buf_tokens[S:]
                    buf_doc_ids = buf_doc_ids[S:]
                    # Renumber doc_ids to keep them small
                    if len(buf_doc_ids) > 0:
                        min_id = buf_doc_ids[0]
                        if min_id > 0:
                            buf_doc_ids = _arr.array('i', (d - min_id for d in buf_doc_ids))
                            doc_id -= min_id


def create_packed_streaming_dataloaders(token_file_path, seq_len, batch_size,
                                         chunk_size=100_000, train_split=0.9):
    """Create train and val packed streaming data loaders.

    Like create_streaming_dataloaders but uses PackedStreamingDataLoader
    for sequence packing with block-diagonal attention masking.

    Returns:
        (train_loader, val_loader)
    """
    total_tokens = read_token_file_header(token_file_path)
    chunk_size = min(chunk_size, total_tokens)

    split_token = int(total_tokens * train_split)
    if total_tokens <= chunk_size:
        split_token = max(split_token, seq_len + 1)
        split_token = min(split_token, total_tokens - seq_len - 1)
        if split_token <= 0:
            split_token = total_tokens
    else:
        split_token = (split_token // chunk_size) * chunk_size
        if split_token == 0:
            split_token = chunk_size
        if split_token >= total_tokens:
            split_token = total_tokens

    train_dataset = _OffsetStreamingDataset(
        token_file_path, seq_len, chunk_size,
        start_token=0, end_token=split_token
    )
    val_dataset = _OffsetStreamingDataset(
        token_file_path, seq_len, chunk_size,
        start_token=split_token, end_token=total_tokens
    )

    train_loader = PackedStreamingDataLoader(
        train_dataset, batch_size, seq_len, shuffle=True)
    val_loader = PackedStreamingDataLoader(
        val_dataset, batch_size, seq_len, shuffle=False)

    return train_loader, val_loader


# ============================================================
# Document packing v2 (opt-in, trainer flag --pack_docs)
# ============================================================

class DocPackedStreamingDataLoader:
    """
    Packs whole documents into fixed (B, S) rows; opt-in successor of
    PackedStreamingDataLoader (which is left untouched).

    Differences from PackedStreamingDataLoader:
      * EOS is KEPT as the last token of its document (the model learns to end).
      * No token is dropped: 1-token documents are kept and a document that
        spans a chunk boundary is carried over instead of being cut in two.
      * Shuffling uses a private random.Random(seed) when a seed is given.
      * Per-row boundary metadata is available from iter_with_meta().

    The token stream is the documents in (optionally chunk-shuffled) order.
    Row r is stream[r*S : r*S+S], its target is stream[r*S+1 : r*S+S+1], so
    every stream token is an input exactly once. Dropped at the end of an
    epoch only: the tail that cannot fill a row (< S+1 tokens) and the rows
    of an incomplete last batch.

    __iter__ yields (inputs, targets, doc_ids), the 3-tuple the trainer
    already handles; doc_ids[b][s] is 0 for the first document in the row and
    grows by one at each document start, which is what
    gpu.wmma_flash_attention_forward(..., doc_ids=) expects (see `_docs` in
    tests/test_flash_attention_packed_docs.py).

    iter_with_meta() yields (inputs, targets, doc_ids, meta) with
      meta["doc_starts"][b]    positions 1..S-1 where a new document starts
      meta["continues"][b]     True if position 0 continues a document begun
                               in an earlier row (a document longer than S)
      meta["pos_ids"][b]       position inside the row-local document segment
      meta["target_mask"][b]   1 if the target belongs to the same document
                               as the input, 0 for a cross-document target
                               (the position holding an EOS, when one follows)
    With model_inputs=True (what --pack_docs uses for the train loader) the
    two reach the model: every target whose target_mask is 0 is written as
    IGNORE_TARGET (-1, ignored by gpu.cross_entropy), and __iter__ yields the
    5-tuple (inputs, targets, doc_ids, pos_ids, n_valid), n_valid = number of
    targets >= 0 in the batch. iter_with_meta() then also carries the -1
    targets and meta["n_valid"]. Default (False): targets untouched, 3-tuple.

    Row shuffle buffer (2026-12-23).
    Consecutive rows of the stream belong to the same few documents, so a
    batch of B consecutive rows holds few documents (Wikipedia, S=1024, B=16:
    median 4, against 16 for the unpacked loader's shuffled windows) and its
    gradient is correlated. With shuffle=True and shuffle_batches=K >= 2 the
    rows go through a pool: when the pool holds K*B rows it is shuffled and
    batches are cut from it until K//2 batches remain; at the end of the pass
    the rest is shuffled and emitted. Every row keeps its own targets,
    doc_ids, pos_ids, mask and valid-target count; n_valid is summed over the
    rows of the assembled batch.
      * The rows of a pass are exactly the rows of the contiguous order, each
        once: the same number of batches, and the rows dropped from the
        incomplete last batch are the same ones (the last rows of the stream).
      * shuffle_batches 0 or 1, or shuffle=False (validation): no pool, the
        contiguous order of before, batch for batch.
      * Deterministic for a given seed. The pool has its own
        random.Random, so with a seed the document stream is the same for
        every shuffle_batches. With seed=None the pool RNG is seeded by one
        draw from the global RNG at the start of each pass (the trainer's
        --seed seeds the global RNG; that draw moves the document order
        relative to shuffle_batches=0).
      * Memory: at most K*B rows, each 5 int32 arrays of S (inputs, targets,
        doc_ids, pos_ids, mask): K=64, B=16, S=1024 -> 1,048,576 ints per
        array, ~21 MB in total. The first batch of a pass comes after K*B rows
        have been read.
      * A fresh iter() starts a new pass at the start of the split (nothing
        is carried between passes); the RNGs go on, so pass 2 has another
        order. A new process with the same seed repeats pass 1 exactly, which
        is what a --resume run gets: it re-reads the stream from its start,
        it does not continue where the checkpoint stopped.
    """

    IGNORE_TARGET = -1

    EOS_ID = 3

    def __init__(self, dataset, batch_size, seq_len, shuffle=False, seed=None,
                 eos_id=None, model_inputs=False, shuffle_batches=64):
        if shuffle_batches < 0:
            raise ValueError(f"shuffle_batches {shuffle_batches} is negative.")
        self.model_inputs = model_inputs
        self.shuffle_batches = shuffle_batches
        self.dataset = dataset
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.shuffle = shuffle
        self.eos_id = self.EOS_ID if eos_id is None else eos_id
        self._rng = random.Random(seed) if seed is not None else random
        # Row pool RNG: private, so the document stream does not depend on shuffle_batches.
        self._row_rng = (random.Random("pack-rows:%d" % seed)
                         if seed is not None else None)

    def __len__(self):
        total_tokens = self.dataset.total_tokens
        return max(1, total_tokens // (self.batch_size * self.seq_len))

    def iter_docs(self):
        """Yield (tokens, is_doc_start). tokens is array('I'). A document that
        holds no EOS within a whole chunk comes out in pieces: the first with
        is_doc_start=True, the later ones False, never reordered by shuffle."""
        eos = self.eos_id
        carry = _arr.array('I')
        mid_doc = False          # a piece of the current document was already yielded
        for _ci, chunk in self.dataset.iter_chunks():
            docs = []
            start = 0
            while True:
                try:
                    i = chunk.index(eos, start)
                except ValueError:
                    break
                docs.append(chunk[start:i + 1])
                start = i + 1
            tail = chunk[start:]
            if not docs:
                # No EOS in this chunk: emit it as a piece so memory stays bounded.
                piece = carry + tail
                carry = _arr.array('I')
                if len(piece):
                    yield piece, not mid_doc
                    mid_doc = True
                continue
            if len(carry):
                docs[0] = carry + docs[0]
            if mid_doc:
                yield docs[0], False
                docs = docs[1:]
                mid_doc = False
            if self.shuffle:
                self._rng.shuffle(docs)
            for d in docs:
                yield d, True
            carry = tail
        if len(carry):
            yield carry, not mid_doc

    def _iter_rows(self):
        """Yield the rows of the stream in order, one tuple per row:
        (inputs, targets, doc_ids, doc_starts, continues, pos_ids, target_mask,
        n_valid), n_valid = targets >= 0 in the row (0 unless model_inputs)."""
        S = self.seq_len

        buf = _arr.array('i')    # pending token stream
        starts = []              # buffer indices where a document starts (ascending)
        off = 0                  # buffer index of the next row
        si = 0                   # first entry of `starts` that is >= off

        for tokens, is_start in self.iter_docs():
            if is_start:
                starts.append(len(buf))
            buf.frombytes(tokens.tobytes())   # uint32 -> int32, ids are < 2**31

            while len(buf) - off >= S + 1:
                cont = not (si < len(starts) and starts[si] == off)
                if not cont:
                    si += 1
                row_starts = []
                while si < len(starts) and starts[si] < off + S:
                    row_starts.append(starts[si] - off)
                    si += 1
                next_row_starts_doc = si < len(starts) and starts[si] == off + S

                dids = _arr.array('i')
                pos = _arr.array('i')
                mask = _arr.array('i', [1]) * S
                cuts = [0] + row_starts + [S]
                for k in range(len(cuts) - 1):
                    n = cuts[k + 1] - cuts[k]
                    dids.extend(_arr.array('i', [k]) * n)
                    pos.extend(_arr.array('i', range(n)))
                for st in row_starts:
                    mask[st - 1] = 0
                if next_row_starts_doc:
                    mask[S - 1] = 0

                inp = buf[off:off + S]
                tgt = buf[off + 1:off + S + 1]
                n_valid = 0
                if self.model_inputs:
                    n_ignored = 0
                    for st in row_starts:
                        tgt[st - 1] = self.IGNORE_TARGET
                        n_ignored += 1
                    if next_row_starts_doc:
                        tgt[S - 1] = self.IGNORE_TARGET
                        n_ignored += 1
                    n_valid = S - n_ignored
                off += S
                yield (inp, tgt, dids, row_starts, cont, pos, mask, n_valid)

            if off:
                del buf[:off]
                starts = [s - off for s in starts[si:]]
                si = 0
                off = 0

    def _batch(self, rows):
        meta = {"doc_starts": [r[3] for r in rows], "continues": [r[4] for r in rows],
                "pos_ids": [r[5] for r in rows], "target_mask": [r[6] for r in rows]}
        if self.model_inputs:
            meta["n_valid"] = sum(r[7] for r in rows)
        return ([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], meta)

    def iter_with_meta(self):
        B = self.batch_size
        K = self.shuffle_batches
        if not self.shuffle or K < 2:
            # Contiguous order: batch k is rows k*B .. k*B+B-1 of the stream.
            rows = []
            for row in self._iter_rows():
                rows.append(row)
                if len(rows) == B:
                    yield self._batch(rows)
                    rows = []
            return

        rng = self._row_rng
        if rng is None:
            rng = random.Random(self._rng.getrandbits(64))
        keep = (K // 2) * B          # rows left in the pool after a refill is cut
        pool = []
        for row in self._iter_rows():
            pool.append(row)
            if len(pool) == K * B:
                rng.shuffle(pool)
                while len(pool) > keep:
                    yield self._batch(pool[-B:])
                    del pool[-B:]
        # End of the pass. The pool size was a multiple of B after every cut, so
        # the rows of the incomplete last batch are the last len(pool) % B rows
        # appended: drop them, as the contiguous order does.
        tail = len(pool) % B
        if tail:
            del pool[-tail:]
        rng.shuffle(pool)
        while pool:
            yield self._batch(pool[-B:])
            del pool[-B:]

    def __iter__(self):
        for inputs, targets, doc_ids, meta in self.iter_with_meta():
            if self.model_inputs:
                yield inputs, targets, doc_ids, meta["pos_ids"], meta["n_valid"]
            else:
                yield inputs, targets, doc_ids


def create_doc_packed_streaming_dataloaders(token_file_path, seq_len, batch_size,
                                            chunk_size=100_000, train_split=0.9,
                                            seed=None, pack_val=False,
                                            model_inputs=False, shuffle_batches=64):
    """Train loader = DocPackedStreamingDataLoader over exactly the train range
    of create_streaming_dataloaders. Val loader = the UNPACKED loader of
    create_streaming_dataloaders unless pack_val, so validation loss stays
    comparable with unpacked runs (decision 2026-12-17).

    model_inputs=True: the TRAIN loader yields -1 targets across document
    boundaries plus per-document pos_ids and n_valid (see the class). A packed
    val loader stays a plain 3-tuple loader.

    shuffle_batches: row shuffle pool of the TRAIN loader, in batches (see the
    class; 0 or 1 = contiguous batches). A packed val loader is never shuffled.

    Returns:
        (train_loader, val_loader)
    """
    plain_train, plain_val = create_streaming_dataloaders(
        token_file_path, seq_len, batch_size,
        chunk_size=chunk_size, train_split=train_split)
    train_loader = DocPackedStreamingDataLoader(
        plain_train.dataset, batch_size, seq_len, shuffle=True, seed=seed,
        model_inputs=model_inputs, shuffle_batches=shuffle_batches)
    if pack_val:
        val_loader = DocPackedStreamingDataLoader(
            plain_val.dataset, batch_size, seq_len, shuffle=False)
    else:
        val_loader = plain_val
    return train_loader, val_loader


# --- Training-stream skip (--data_skip_tokens) ---------------------------
# Placed here so that everything above stays byte-identical to the loaders
# that existed before it.

def resolve_data_skip(train_loader, skip_tokens):
    """Turn a token offset into the TRAINING split into a start chunk for
    skipped_stream_loader.

    The unpacked StreamingDataLoader reads the split in chunks of
    dataset.chunk_size tokens in file order and shuffles samples only inside
    a chunk, so the stream can honestly be advanced only by whole chunks:
    skip_tokens is rounded DOWN to a chunk boundary. Returns
    (start_chunk, effective_skip_tokens, batches_skipped), where
    batches_skipped is the number of batches a pass from chunk 0 yields
    before reaching start_chunk. Raises ValueError (one-line message) if
    skip_tokens is negative or not inside the training split.
    """
    ds = train_loader.dataset
    if skip_tokens < 0:
        raise ValueError(f"--data_skip_tokens {skip_tokens} is negative.")
    if skip_tokens >= ds.total_tokens:
        raise ValueError(f"--data_skip_tokens {skip_tokens} is beyond the training split "
                         f"({ds.total_tokens} tokens).")
    start_chunk = skip_tokens // ds.chunk_size
    # Every skipped chunk is a full one (only the last chunk of the split can be short).
    per_chunk = ((ds.chunk_size - 1) // ds.seq_len) // train_loader.batch_size
    return start_chunk, start_chunk * ds.chunk_size, start_chunk * per_chunk


def skipped_stream_loader(train_loader, start_chunk):
    """A StreamingDataLoader over chunks start_chunk.. of train_loader's split
    (same chunk boundaries, batch size, shuffle and drop_last). One pass over
    it yields what a pass over train_loader yields from that chunk on; the
    caller goes back to train_loader itself for the wrap-around pass."""
    ds = train_loader.dataset
    view = _OffsetStreamingDataset(
        ds.path, ds.seq_len, ds.chunk_size,
        start_token=ds.start_token + start_chunk * ds.chunk_size,
        end_token=ds.end_token)
    return StreamingDataLoader(view, train_loader.batch_size,
                               shuffle=train_loader.shuffle,
                               drop_last=train_loader.drop_last)


# ============================================================
# Blob-backed streaming (stores tokens in database blob storage)
# ============================================================

class BlobStreamingDataset:
    """
    Streams (input, target) pairs from a blob stored in the database.

    Same binary format as StreamingDataset but reads via db.blob_get()
    with byte-range reads instead of filesystem seeks.

    Flow:
      db.blob_get(blob_id, byte_range=(start, end))
        → returns raw bytes for that range
        → unpack into token IDs
        → yield (input, target) pairs
    """

    HEADER_SIZE = 8
    TOKEN_SIZE = 4

    def __init__(self, db, blob_id, seq_len, chunk_size=100_000):
        """
        Args:
            db:         DatabaseEngine instance (with blob support)
            blob_id:    Blob identifier in the database
            seq_len:    Sequence length for training
            chunk_size: How many tokens to load per chunk
        """
        self.db = db
        self.blob_id = blob_id
        self.seq_len = seq_len
        self.chunk_size = chunk_size

        # Read header (first 8 bytes) to get total token count
        header = self.db.blob_get(blob_id, byte_range=(0, self.HEADER_SIZE))
        self.total_tokens = struct.unpack("<Q", header)[0]
        self.total_samples = max(0, (self.total_tokens - 1) // seq_len)

        self.num_chunks = max(1, (self.total_tokens + chunk_size - 1) // chunk_size)
        self._chunk_data = []

    def __len__(self):
        return self.total_samples

    def _load_chunk(self, chunk_idx):
        """Load a specific chunk from the blob via byte-range read."""
        token_offset = chunk_idx * self.chunk_size
        if token_offset >= self.total_tokens:
            return []

        remaining = self.total_tokens - token_offset
        n_tokens = min(self.chunk_size, remaining)

        byte_start = self.HEADER_SIZE + token_offset * self.TOKEN_SIZE
        byte_end = byte_start + n_tokens * self.TOKEN_SIZE
        data = self.db.blob_get(self.blob_id, byte_range=(byte_start, byte_end))

        tokens = list(struct.unpack(f"<{n_tokens}I", data))
        return tokens

    def _samples_in_chunk(self, chunk_data):
        """How many (input, target) pairs from this chunk."""
        if len(chunk_data) <= self.seq_len:
            return 0
        return (len(chunk_data) - 1) // self.seq_len

    def get_sample(self, idx_in_chunk):
        """Get one (input, target) pair from the current chunk."""
        start = idx_in_chunk * self.seq_len
        end = start + self.seq_len
        input_ids = self._chunk_data[start:end]
        target_ids = self._chunk_data[start + 1:end + 1]
        return input_ids, target_ids

    def iter_chunks(self):
        """Generator that yields all chunks in order."""
        for ci in range(self.num_chunks):
            chunk = self._load_chunk(ci)
            if chunk:
                yield ci, chunk


class _OffsetBlobStreamingDataset(BlobStreamingDataset):
    """BlobStreamingDataset that reads a sub-range of the blob."""

    def __init__(self, db, blob_id, seq_len, chunk_size, start_token, end_token):
        self.db = db
        self.blob_id = blob_id
        self.seq_len = seq_len
        self.chunk_size = chunk_size

        self.start_token = start_token
        self.end_token = end_token
        self.total_tokens = end_token - start_token
        self.total_samples = max(0, (self.total_tokens - 1) // seq_len)
        self.num_chunks = max(1, (self.total_tokens + chunk_size - 1) // chunk_size)
        self._chunk_data = []

    def _load_chunk(self, chunk_idx):
        """Load chunk from the sub-range of the blob."""
        token_offset = self.start_token + chunk_idx * self.chunk_size
        if token_offset >= self.end_token:
            return []

        remaining = self.end_token - token_offset
        n_tokens = min(self.chunk_size, remaining)

        byte_start = BlobStreamingDataset.HEADER_SIZE + token_offset * BlobStreamingDataset.TOKEN_SIZE
        byte_end = byte_start + n_tokens * BlobStreamingDataset.TOKEN_SIZE
        data = self.db.blob_get(self.blob_id, byte_range=(byte_start, byte_end))

        tokens = list(struct.unpack(f"<{n_tokens}I", data))
        return tokens


def create_blob_streaming_dataloaders(db, blob_id, seq_len, batch_size,
                                       chunk_size=100_000, train_split=0.9):
    """
    Create train and val streaming data loaders from a blob in the database.

    Same logic as create_streaming_dataloaders but reads from blob storage
    instead of a file on disk.

    Args:
        db:           DatabaseEngine instance (with blob support)
        blob_id:      Blob identifier containing token data
        seq_len:      Sequence length
        batch_size:   Batch size
        chunk_size:   Tokens per chunk (controls memory)
        train_split:  Fraction for training (default 0.9)

    Returns:
        (train_loader, val_loader)
    """
    header = db.blob_get(blob_id, byte_range=(0, 8))
    total_tokens = struct.unpack("<Q", header)[0]

    chunk_size = min(chunk_size, total_tokens)
    split_token = int(total_tokens * train_split)

    if total_tokens <= chunk_size:
        split_token = max(split_token, seq_len + 1)
        split_token = min(split_token, total_tokens - seq_len - 1)
        if split_token <= 0:
            split_token = total_tokens
    else:
        split_token = (split_token // chunk_size) * chunk_size
        if split_token == 0:
            split_token = chunk_size
        if split_token >= total_tokens:
            split_token = total_tokens

    train_tokens = split_token

    train_dataset = _OffsetBlobStreamingDataset(
        db, blob_id, seq_len, chunk_size,
        start_token=0, end_token=train_tokens
    )
    val_dataset = _OffsetBlobStreamingDataset(
        db, blob_id, seq_len, chunk_size,
        start_token=train_tokens, end_token=total_tokens
    )

    train_loader = StreamingDataLoader(
        train_dataset, batch_size, shuffle=True, drop_last=True
    )
    val_loader = StreamingDataLoader(
        val_dataset, batch_size, shuffle=False, drop_last=True
    )

    return train_loader, val_loader
