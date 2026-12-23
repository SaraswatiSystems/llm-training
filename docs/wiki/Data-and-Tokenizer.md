# Data and Tokenizer

[Home](index.md) · Previous: [Training Guide](Training-Guide.md) · Next: [Checkpoints and Generation](Checkpoints-and-Generation.md)

The trainer reads text in one of two ways: a folder of `.txt` files held in memory, or one binary token file read in chunks.

## Text folders (the default)

```bash
python scripts/download_data.py                       # WikiText-2 into data/
python scripts/download_data.py --dataset tiny-shakespeare
python scripts/download_data.py --list
```

To train on your own text, put `.txt` files in a folder and pass `--data_dir`:

```bash
python training/train_gpt2_gpu.py --data_dir my_text --checkpoint_dir checkpoints/my_run
```

The rules the trainer applies to the folder:

- Every `.txt` file larger than 0.1 MB is loaded and joined into one text.
- Files with `_val` or `_test` in the name are skipped.
- The tokens are split by position: the first 90% for training, the last 10% for validation.
- Sequences are consecutive windows of `--max_seq_len` tokens that do not overlap. The training windows are shuffled each epoch.

If the folder has no usable text, the trainer stops with `ERROR: no training text found`.

Use a new `--checkpoint_dir` for a new corpus. The tokenizer is stored there, and a tokenizer trained on other text will be reused if it is found.

## The tokenizer

The tokenizer is byte-pair encoding (BPE), trained on your corpus. It starts from single characters and repeatedly merges the most frequent pair until the vocabulary reaches `--vocab_size` (default 8192).

Four ids are reserved:

| Id | Token | Use |
|---|---|---|
| 0 | `<PAD>` | Padding |
| 1 | `<UNK>` | Unknown character |
| 2 | `<BOS>` | Start of a document |
| 3 | `<EOS>` | End of a document |

The trainer saves the tokenizer as `tokenizer.json` in the checkpoint folder and reuses it on every later run. Delete that file to train a new one.

### Using it from Python

```python
from tokenizer import BPETokenizer

text = open("data/wikitext-2.txt", encoding="utf-8").read()[:200_000]

tok = BPETokenizer()
tok.train(text, vocab_size=1000)

ids = tok.encode("The history of the city")
print(ids)
# [215, 187, 630, 173, 156, 63, 195, 85]
print([tok.vocab[i] for i in ids])
# ['The ', 'hi', 'story ', 'of ', 'the ', 'c', 'it', 'y']
print(tok.decode(ids))
# The history of the city

tok.save("my_tokenizer.json")
```

Notice that a token can include the space after a word (`'The '`, `'of '`). Frequent words become one token; rare words are built from pieces.

Load a saved tokenizer with `tok = BPETokenizer()` and then `tok.load(path)`. `len(tok)` is the vocabulary size.

### The fast path

Training and encoding use `tokenizer/bpe_fast.so` when it exists and pure Python otherwise. The C path is built by the plain `make`. If tokenizer training takes many minutes, that file is missing.

## Token files and streaming

A corpus that does not fit in memory is tokenized once into a binary file, and the trainer streams it:

```bash
python training/train_gpt2_gpu.py --token_file data/corpus.tokens --batch_size 16 --max_iters 10000
```

### The file format

| Bytes | Contents |
|---|---|
| 8 | The number of tokens, as a little-endian unsigned 64-bit integer |
| 4 per token | Each token id, as a little-endian unsigned 32-bit integer |

Writing one takes a few lines:

```python
import array
import struct

ids = tok.encode(text)                     # a list of token ids
with open("data/corpus.tokens", "wb") as f:
    f.write(struct.pack("<Q", len(ids)))
    array.array("I", ids).tofile(f)
```

### What changes in streaming mode

- The trainer does not train a tokenizer. It expects `tokenizer.json` in `--checkpoint_dir` and stops if it is missing. Run a short text-folder run first, or copy a tokenizer there.
- The file is read 500,000 tokens at a time, so memory use does not depend on the corpus size.
- About the first 90% of the file is training data and the rest is validation. For a file larger than 500,000 tokens the split point is rounded down to a multiple of 500,000, so a small file can be left with few or no validation batches. With none, no `[Eval]` lines appear and no `best.npz` is written.

### Sequence packing

If the file contains end-of-document tokens (id 3), the trainer detects them and turns on sequence packing: several short documents share one sequence, and attention is blocked between documents. The log shows which mode was chosen:

```text
Streaming mode: data/corpus.tokens
  Sequence packing: disabled (no EOS separators)
```

## English Wikipedia

```bash
pip install wikiextractor
python scripts/download_wikipedia.py --tokenize
python training/train_gpt2_gpu.py --token_file data/wikipedia/wikipedia_en.tokens \
    --batch_size 16 --max_iters 10000
```

The script downloads the full English dump (tens of GB), extracts the articles, and tokenizes them with the tokenizer at `checkpoints/gpt2_gpu/tokenizer.json`. Run the quick start once first to create that tokenizer. `--max_articles N` limits the run for a trial.

This script was not re-run for any release since.

## Where next

- [Lab 2](Practice-Labs.md#lab-2-train-a-tokenizer) trains a tokenizer by hand.
- [Lab 8](Practice-Labs.md#lab-8-stream-a-token-file) writes a token file and trains from it.
