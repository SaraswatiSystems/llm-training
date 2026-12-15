"""
Byte-Pair Encoding (BPE) Tokenizer — built from scratch.

BPE is the tokenization algorithm used by GPT-2, GPT-3, and many modern LLMs.
It works by iteratively merging the most frequent pair of adjacent tokens
in the training corpus until the desired vocabulary size is reached.

How it works:
  1. Start with a character-level vocabulary (each unique byte/char is a token).
  2. Count all adjacent pairs of tokens in the corpus.
  3. Find the most frequent pair and merge it into a single new token.
  4. Repeat steps 2-3 until vocab_size is reached.

Encoding (text → token ids):
  - Split text into characters.
  - Apply learned merges in priority order (most frequent first).
  - Map resulting tokens to integer ids.

Decoding (token ids → text):
  - Map integer ids back to token strings.
  - Concatenate them.
"""

import ctypes
import json
import os
import re
from collections import Counter


# ================================================================
# Load C backend (optional — falls back to pure Python)
# ================================================================
_BPE_C_AVAILABLE = False
_bpe_lib = None


def _load_bpe_c():
    so_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bpe_fast.so")
    if not os.path.exists(so_path):
        return None
    try:
        lib = ctypes.CDLL(so_path)

        lib.bpe_best_pair.restype = ctypes.c_int64
        lib.bpe_best_pair.argtypes = [
            ctypes.c_char_p, ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64), ctypes.c_int64,
            ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_int64,
        ]

        lib.bpe_apply_merge.restype = ctypes.c_int64
        lib.bpe_apply_merge.argtypes = [
            ctypes.c_char_p, ctypes.c_int64,
            ctypes.c_char_p, ctypes.c_char_p,
        ]

        lib.bpe_apply_all_merges.restype = ctypes.c_int64
        lib.bpe_apply_all_merges.argtypes = [
            ctypes.c_char_p, ctypes.c_int64,
            ctypes.c_char_p, ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_char_p, ctypes.c_int64,
        ]

        lib.bpe_encode_batch.restype = ctypes.c_int64
        lib.bpe_encode_batch.argtypes = [
            ctypes.c_char_p, ctypes.c_int64,
            ctypes.c_char_p, ctypes.c_int64,
            ctypes.c_char_p, ctypes.c_int64,
        ]

        return lib
    except OSError:
        return None


_bpe_lib = _load_bpe_c()
if _bpe_lib is not None:
    _BPE_C_AVAILABLE = True


class BPETokenizer:
    def __init__(self):
        self.merges: list[tuple[str, str]] = []   # Ordered list of merge rules
        self.vocab: dict[int, str] = {}           # id → token string
        self.token_to_id: dict[str, int] = {}     # token string → id

        # Special tokens
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"
        self.special_tokens = [self.pad_token, self.unk_token,
                               self.bos_token, self.eos_token]

    def train(self, text: str, vocab_size: int) -> None:
        """
        Learn BPE merge rules from a text corpus.

        Steps:
          1. Initialize vocabulary with all unique characters + special tokens.
          2. Represent the corpus as a list of character sequences (words).
          3. Repeatedly find and merge the most frequent adjacent pair
             until we reach the desired vocab_size.

        Args:
            text:       The training corpus as a single string.
            vocab_size: Target vocabulary size (including special tokens).
        """
        # --- Step 1: Build initial character vocabulary ---
        words = re.findall(r'\S+\s?', text)

        word_freqs: dict[tuple[str, ...], int] = Counter()
        for word in words:
            chars = tuple(word)
            word_freqs[chars] += 1

        # Collect all unique characters as the base vocabulary
        chars = set()
        for word_tuple in word_freqs:
            for ch in word_tuple:
                chars.add(ch)

        # Build initial vocab: special tokens first, then sorted characters
        self.vocab = {}
        self.token_to_id = {}
        for i, token in enumerate(self.special_tokens):
            self.vocab[i] = token
            self.token_to_id[token] = i

        idx = len(self.special_tokens)
        for ch in sorted(chars):
            if ch not in self.token_to_id:
                self.vocab[idx] = ch
                self.token_to_id[ch] = idx
                idx += 1

        # --- Step 2-3: Iteratively merge most frequent pairs ---
        self.merges = []
        num_merges = vocab_size - len(self.vocab)

        if _BPE_C_AVAILABLE:
            self._train_c(word_freqs, num_merges, idx)
        else:
            self._train_python(word_freqs, num_merges, idx)

    def _train_c(self, word_freqs, num_merges, idx):
        """C-accelerated training loop."""
        corpus_buf, freq_arr, n_words = self._flatten_word_freqs(word_freqs)

        buf_size = len(corpus_buf) * 2 + 4096
        buf = ctypes.create_string_buffer(corpus_buf, buf_size)
        corpus_len = len(corpus_buf)

        out_left = ctypes.create_string_buffer(4096)
        out_right = ctypes.create_string_buffer(4096)

        for i in range(num_merges):
            best_count = _bpe_lib.bpe_best_pair(
                buf, ctypes.c_int64(corpus_len),
                freq_arr, ctypes.c_int64(n_words),
                out_left, out_right, ctypes.c_int64(4096)
            )
            if best_count <= 0:
                break

            left = out_left.value.decode('utf-8')
            right = out_right.value.decode('utf-8')
            new_token = left + right

            self.vocab[idx] = new_token
            self.token_to_id[new_token] = idx
            idx += 1
            self.merges.append((left, right))

            corpus_len = _bpe_lib.bpe_apply_merge(
                buf, ctypes.c_int64(corpus_len),
                left.encode('utf-8'), right.encode('utf-8')
            )

            if (i + 1) % 100 == 0:
                print(f"    C merge {i + 1}/{num_merges}")

    def _train_python(self, word_freqs, num_merges, idx):
        """Pure Python training loop (fallback)."""
        for i in range(num_merges):
            pair_counts = self._count_pairs(word_freqs)
            if not pair_counts:
                break

            best_pair = max(pair_counts, key=lambda p: (pair_counts[p], tuple(-ord(c) for c in p[0]+p[1])))
            new_token = best_pair[0] + best_pair[1]

            self.vocab[idx] = new_token
            self.token_to_id[new_token] = idx
            idx += 1
            self.merges.append(best_pair)

            word_freqs = self._apply_merge(word_freqs, best_pair)

            if (i + 1) % 100 == 0:
                print(f"    Python merge {i + 1}/{num_merges}")

    def _flatten_word_freqs(self, word_freqs):
        """Convert word_freqs dict to (corpus_bytes, freq_ctypes_array, n_words)."""
        parts = []
        freqs = []
        for word_tokens, freq in word_freqs.items():
            word_part = b'\x00'.join(t.encode('utf-8') for t in word_tokens) + b'\x00'
            parts.append(word_part)
            freqs.append(freq)
        corpus_buf = b'\x01'.join(parts)
        freq_arr = (ctypes.c_int64 * len(freqs))(*freqs)
        return corpus_buf, freq_arr, len(freqs)

    def _count_pairs(self, word_freqs: dict[tuple[str, ...], int]) -> dict[tuple[str, str], int]:
        """
        Count how often each adjacent pair of tokens appears in the corpus.

        For a word ('h','e','l','l','o') with frequency 3, the pairs are:
          ('h','e'), ('e','l'), ('l','l'), ('l','o') — each counted 3 times.
        """
        pair_counts: dict[tuple[str, str], int] = {}
        for word_tokens, freq in word_freqs.items():
            for i in range(len(word_tokens) - 1):
                pair = (word_tokens[i], word_tokens[i + 1])
                pair_counts[pair] = pair_counts.get(pair, 0) + freq
        return pair_counts

    def _apply_merge(
        self,
        word_freqs: dict[tuple[str, ...], int],
        pair: tuple[str, str],
    ) -> dict[tuple[str, ...], int]:
        """
        Merge every occurrence of `pair` in every word of the corpus.

        Example: pair = ('l', 'o'), word = ('h','e','l','l','o')
        Result: ('h','e','l','lo')
        """
        new_word_freqs: dict[tuple[str, ...], int] = {}
        merged_token = pair[0] + pair[1]

        for word_tokens, freq in word_freqs.items():
            new_tokens: list[str] = []
            i = 0
            while i < len(word_tokens):
                if (i < len(word_tokens) - 1
                        and word_tokens[i] == pair[0]
                        and word_tokens[i + 1] == pair[1]):
                    new_tokens.append(merged_token)
                    i += 2
                else:
                    new_tokens.append(word_tokens[i])
                    i += 1

            new_word_freqs[tuple(new_tokens)] = freq

        return new_word_freqs

    def encode(self, text: str) -> list[int]:
        """
        Encode a string into a list of token ids.

        Process:
          1. Split text into characters.
          2. Apply each learned merge rule in order.
          3. Look up the integer id for each resulting token.
        """
        words = re.findall(r'\S+\s?', text)
        if not words:
            return []

        if _BPE_C_AVAILABLE and self.merges:
            return self._encode_c(words)
        return self._encode_python(words)

    def _encode_c(self, words):
        """C-accelerated batch encoding."""
        # Pre-pack all merges into a single buffer
        merges_parts = []
        for left, right in self.merges:
            merges_parts.append(left.encode('utf-8') + b'\x00')
            merges_parts.append(right.encode('utf-8') + b'\x00')
        merges_buf = b''.join(merges_parts)
        n_merges = len(self.merges)

        # Pack all words into one buffer: chars \0-separated, words \x02-separated
        word_parts = []
        for word in words:
            word_parts.append(b'\x00'.join(ch.encode('utf-8') for ch in word) + b'\x00')
        words_buf = b'\x02'.join(word_parts)

        # Allocate output buffer (generous: 2x input + extra)
        out_buf_size = len(words_buf) * 2 + 65536
        out_buf = ctypes.create_string_buffer(out_buf_size)

        out_len = _bpe_lib.bpe_encode_batch(
            words_buf, ctypes.c_int64(len(words_buf)),
            merges_buf, ctypes.c_int64(n_merges),
            out_buf, ctypes.c_int64(out_buf_size)
        )

        # Parse all results
        result = out_buf.raw[:out_len]
        all_ids: list[int] = []
        unk_id = self.token_to_id[self.unk_token]

        for word_result in result.split(b'\x02'):
            if not word_result:
                continue
            tokens = [t.decode('utf-8') for t in word_result.split(b'\x00') if t]
            for token in tokens:
                all_ids.append(self.token_to_id.get(token, unk_id))

        return all_ids

    def _encode_python(self, words):
        """Pure Python encoding (fallback)."""
        all_ids: list[int] = []
        for word in words:
            tokens = list(word)
            for pair in self.merges:
                tokens = self._apply_merge_to_tokens(tokens, pair)
            for token in tokens:
                if token in self.token_to_id:
                    all_ids.append(self.token_to_id[token])
                else:
                    all_ids.append(self.token_to_id[self.unk_token])
        return all_ids

    def _apply_merge_to_tokens(self, tokens: list[str], pair: tuple[str, str]) -> list[str]:
        """Apply a single merge rule to a token list."""
        new_tokens: list[str] = []
        i = 0
        while i < len(tokens):
            if (i < len(tokens) - 1
                    and tokens[i] == pair[0]
                    and tokens[i + 1] == pair[1]):
                new_tokens.append(pair[0] + pair[1])
                i += 2
            else:
                new_tokens.append(tokens[i])
                i += 1
        return new_tokens

    def decode(self, ids: list[int]) -> str:
        """
        Decode a list of token ids back into a string.

        Simply looks up each id in the vocabulary and concatenates.
        """
        tokens = []
        for token_id in ids:
            if token_id in self.vocab:
                token = self.vocab[token_id]
                if token not in self.special_tokens:
                    tokens.append(token)
        return "".join(tokens)

    @property
    def bos_id(self) -> int:
        return self.token_to_id[self.bos_token]

    @property
    def eos_id(self) -> int:
        return self.token_to_id[self.eos_token]

    @property
    def pad_id(self) -> int:
        return self.token_to_id[self.pad_token]

    def save(self, path: str) -> None:
        """Save tokenizer state (vocab + merges) to a JSON file."""
        data = {
            "vocab": {str(k): v for k, v in self.vocab.items()},
            "merges": self.merges,
            "special_tokens": self.special_tokens,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def load(self, path: str) -> None:
        """Load tokenizer state from a JSON file."""
        with open(path, "r") as f:
            data = json.load(f)

        self.vocab = {int(k): v for k, v in data["vocab"].items()}
        self.merges = [tuple(pair) for pair in data["merges"]]
        self.special_tokens = data["special_tokens"]

        # Rebuild reverse mapping
        self.token_to_id = {v: k for k, v in self.vocab.items()}

    def __len__(self) -> int:
        """Return vocabulary size."""
        return len(self.vocab)
