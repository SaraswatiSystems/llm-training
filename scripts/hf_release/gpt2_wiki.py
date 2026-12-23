"""
gpt2_wiki.py -- standalone loader for the from-scratch GPT-2 release directory
written by scripts/hf_release/convert_gpt2.py (copied next to model.safetensors).

Why this file exists: the weights use the stock Hugging Face GPT-2 names and
layouts (Conv1D (in, out) matrices, packed c_attn, gelu_new, LayerNorm eps 1e-5,
tied wte / lm_head), with ONE difference: this model was trained with a bias on
the LM head (`lm_head.bias`, shape (vocab,)). Stock `GPT2LMHeadModel` has no such
parameter and drops it on load, so its logits are short by exactly that bias.
Three ways to load, all CPU-capable:

  load_torch(dir)   -> GPT2LMHeadModelWithBias (exact logits)
  load_stock(dir)   -> (stock GPT2LMHeadModel, bias tensor); add the bias yourself
  load_numpy(dir)   -> NumpyGPT2 (numpy + safetensors only, no torch)

`bpe_tokenizer.json` is the project's own character-level BPE (vocab 8192), read by
WikiBPETokenizer below. A release may also hold `tokenizer.json`, the same tokenizer
exported for the Hugging Face `tokenizers` library (export_hf_tokenizer.py).
Context length is `n_positions` in config.json.

Licence: copyright Saraswati Systems LLP; dual-licensed under the PolyForm Small
Business License 1.0.0 and the PolyForm Noncommercial License 1.0.0. See LICENSE.md,
LICENSE-NONCOMMERCIAL.md and NOTICE next to this file (or at the repository root).

  python gpt2_wiki.py <release_dir> "The city of Paris is"
"""

import json
import math
import os
import re
import sys

import numpy as np

WEIGHTS_NAME = "model.safetensors"
TOKENIZER_NAME = "bpe_tokenizer.json"
LM_BIAS_KEY = "lm_head.bias"


# ---------------------------------------------------------------------------
# Tokenizer (same algorithm as tokenizer/bpe.py, pure Python)
# ---------------------------------------------------------------------------

class WikiBPETokenizer:
    def __init__(self, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.vocab = {int(k): v for k, v in data["vocab"].items()}
        self.merges = [tuple(p) for p in data["merges"]]
        self.special_tokens = list(data["special_tokens"])
        self.token_to_id = {v: k for k, v in self.vocab.items()}
        self.rank = {p: i for i, p in enumerate(self.merges)}
        self.unk_id = self.token_to_id["<UNK>"]
        self.bos_id = self.token_to_id["<BOS>"]
        self.eos_id = self.token_to_id["<EOS>"]
        self.pad_id = self.token_to_id["<PAD>"]

    def _encode_word(self, word):
        # Apply the merges in learned order. Taking the lowest-ranked pair present
        # each round gives the same result as scanning the whole merge list in
        # order: a merge can only create pairs that contain its own (newer) token,
        # and those pairs have a higher rank than the merge that made the token.
        toks = list(word)
        while len(toks) > 1:
            best = min(((self.rank.get((a, b), math.inf), (a, b))
                        for a, b in zip(toks, toks[1:])), key=lambda t: t[0])
            if best[0] == math.inf:
                break
            a, b = best[1]
            out, i = [], 0
            while i < len(toks):
                if i < len(toks) - 1 and toks[i] == a and toks[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(toks[i])
                    i += 1
            toks = out
        return toks

    def encode(self, text):
        ids = []
        for word in re.findall(r"\S+\s?", text):
            ids.extend(self.token_to_id.get(t, self.unk_id) for t in self._encode_word(word))
        return ids

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids
                       if i in self.vocab and self.vocab[i] not in self.special_tokens)


# ---------------------------------------------------------------------------
# numpy forward (no torch)
# ---------------------------------------------------------------------------

def _layer_norm(x, g, b, eps):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * g + b


def _gelu_new(x):
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


class NumpyGPT2:
    """Pre-LN GPT-2 forward in numpy. `weights` maps the names in model.safetensors
    to arrays; `dtype` is the compute precision (float64 for a reference)."""

    def __init__(self, weights, config, dtype=np.float32):
        self.w = {k: np.asarray(v, dtype=dtype) for k, v in weights.items()}
        self.config = config
        self.dtype = dtype

    def forward(self, ids):
        c, w = self.config, self.w
        ids = np.asarray(ids, dtype=np.int64)
        if ids.ndim == 1:
            ids = ids[None]
        B, S = ids.shape
        if S > c["n_positions"]:
            raise ValueError(f"sequence length {S} exceeds n_positions {c['n_positions']}")
        D, H = c["n_embd"], c["n_head"]
        dk = D // H
        eps = c["layer_norm_epsilon"]
        x = w["transformer.wte.weight"][ids] + w["transformer.wpe.weight"][:S]
        blocked = np.triu(np.ones((S, S), dtype=bool), k=1)
        for i in range(c["n_layer"]):
            p = f"transformer.h.{i}."
            h = _layer_norm(x, w[p + "ln_1.weight"], w[p + "ln_1.bias"], eps)
            qkv = h @ w[p + "attn.c_attn.weight"] + w[p + "attn.c_attn.bias"]
            q, k, v = (t.reshape(B, S, H, dk).transpose(0, 2, 1, 3)
                       for t in np.split(qkv, 3, axis=-1))
            s = q @ k.transpose(0, 1, 3, 2) / math.sqrt(dk)
            s = np.where(blocked, -np.inf, s)
            s = s - s.max(axis=-1, keepdims=True)
            a = np.exp(s)
            a = a / a.sum(axis=-1, keepdims=True)
            o = (a @ v).transpose(0, 2, 1, 3).reshape(B, S, D)
            x = x + o @ w[p + "attn.c_proj.weight"] + w[p + "attn.c_proj.bias"]
            h = _layer_norm(x, w[p + "ln_2.weight"], w[p + "ln_2.bias"], eps)
            h = _gelu_new(h @ w[p + "mlp.c_fc.weight"] + w[p + "mlp.c_fc.bias"])
            x = x + h @ w[p + "mlp.c_proj.weight"] + w[p + "mlp.c_proj.bias"]
        x = _layer_norm(x, w["transformer.ln_f.weight"], w["transformer.ln_f.bias"], eps)
        return x @ w["transformer.wte.weight"].T + w[LM_BIAS_KEY]


def load_config(release_dir):
    with open(os.path.join(release_dir, "config.json"), "r") as f:
        return json.load(f)


def load_weights(release_dir):
    from safetensors.numpy import load_file
    return load_file(os.path.join(release_dir, WEIGHTS_NAME))


def load_numpy(release_dir, dtype=np.float32):
    return NumpyGPT2(load_weights(release_dir), load_config(release_dir), dtype=dtype)


# ---------------------------------------------------------------------------
# torch / transformers
# ---------------------------------------------------------------------------

def load_stock(release_dir):
    """Stock GPT2LMHeadModel plus the LM-head bias it cannot hold.
    Exact logits = model(ids).logits + bias."""
    import torch
    from safetensors.torch import load_file
    from transformers import GPT2LMHeadModel
    model = GPT2LMHeadModel.from_pretrained(release_dir).eval()
    bias = load_file(os.path.join(release_dir, WEIGHTS_NAME))[LM_BIAS_KEY].to(torch.float32)
    return model, bias


def load_torch(release_dir):
    """GPT2LMHeadModel subclass whose lm_head has the trained bias (exact logits)."""
    import torch
    from transformers import GPT2LMHeadModel

    class GPT2LMHeadModelWithBias(GPT2LMHeadModel):
        def __init__(self, config):
            super().__init__(config)
            self.lm_head_bias = torch.nn.Parameter(torch.zeros(config.vocab_size))

        def forward(self, *args, **kwargs):
            labels = kwargs.pop("labels", None)
            kwargs["return_dict"] = True
            out = super().forward(*args, **kwargs)
            out.logits = out.logits + self.lm_head_bias
            if labels is not None:
                out.loss = torch.nn.functional.cross_entropy(
                    out.logits[:, :-1].reshape(-1, out.logits.shape[-1]),
                    labels[:, 1:].reshape(-1), ignore_index=-100)
            return out

    stock, bias = load_stock(release_dir)
    model = GPT2LMHeadModelWithBias(stock.config)
    model.transformer = stock.transformer
    model.lm_head = stock.lm_head
    with torch.no_grad():
        model.lm_head_bias.copy_(bias)
    return model.eval()


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    release_dir, prompt = sys.argv[1], sys.argv[2]
    n_new = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    tok = WikiBPETokenizer(os.path.join(release_dir, TOKENIZER_NAME))
    model = load_numpy(release_dir)
    n_pos = model.config["n_positions"]
    ids = tok.encode(prompt)
    for _ in range(n_new):                      # greedy, no KV cache: a smoke demo
        nxt = int(model.forward(ids[-n_pos:])[0, -1].argmax())
        if nxt == tok.eos_id:
            break
        ids.append(nxt)
    print(tok.decode(ids))


if __name__ == "__main__":
    main()
