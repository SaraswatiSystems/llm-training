"""
test_hf_release_gpt2.py -- CPU-only tests for scripts/hf_release/convert_gpt2.py
(.npz training checkpoint -> safetensors + config.json) and the loaders in
scripts/hf_release/gpt2_wiki.py.

Reference = the project's own CPU forward: the classes in model/ (Embedding,
TransformerBlock, LayerNorm; float64 numpy), filled with the checkpoint arrays in
GPT.parameters() order, W_qkv split into W_q | W_k | W_v. NOT compared: the GPU
training forward (model/gpt_gpu.py, FP16 matmuls) -- that needs the GPU.

Synthetic part (always): a random 2-layer checkpoint in the trainer's .npz format.
  - numpy loader, torch subclass, stock GPT2LMHeadModel + bias  == reference
  - stock GPT2LMHeadModel alone is off by exactly lm_head.bias (documented gap)
  - converter refuses: non-empty out dir, a path under checkpoints/, bad shapes
  - WikiBPETokenizer == tokenizer/bpe.py pure-Python encode, and round-trips
Real part (--real DIR, default release/gpt2-large-wiki when it exists, needs
--checkpoint): same parity on Wikipedia validation tokens, plus the mean
cross-entropy there (the trainer logged best val 3.1147 for the Large S=256 100k-step checkpoint).

Usage:
  systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 --quiet timeout 900 \
    env CUDA_VISIBLE_DEVICES= python3 tests/test_hf_release_gpt2.py [--no-real]
(The torch checks need torch >= 2.6 with transformers 5.x. With an older torch they
print SKIP and only the numpy loader runs.)
"""

import argparse
import json
import os
import struct
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # before tensor_ops / torch load

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts", "hf_release"))

import convert_gpt2 as conv          # noqa: E402
import gpt2_wiki as rel              # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}")


# ---------------------------------------------------------------------------
# Reference: model/ classes with checkpoint arrays
# ---------------------------------------------------------------------------

def reference_forward(ckpt_path, ids):
    """Logits (float64) from the model/ CPU classes, eval mode."""
    import tensor_ops as T
    assert not T._TENSOR_CUDA_AVAILABLE, "CUDA backend loaded; this test is CPU only"
    from model.attention import MultiHeadAttention, create_causal_mask
    from model.embedding import Embedding
    from model.feedforward import FeedForward
    from model.normalization import LayerNorm
    from model.transformer_block import TransformerBlock

    def bare(cls, **attrs):                      # no random init of 719M weights
        o = cls.__new__(cls)
        o.__dict__.update(attrs, _cache=None)
        return o

    with np.load(ckpt_path) as data:
        cfg = json.loads(data["config"].tobytes().decode("utf-8"))
        D, H = cfg["d_model"], cfg["n_heads"]
        it = iter(range(10 ** 9))
        nxt = lambda: data[f"param_{next(it)}"]  # noqa: E731

        def norm():
            return bare(LayerNorm, d_model=D, eps=1e-5, gamma=nxt(), beta=nxt())

        emb = bare(Embedding, vocab_size=cfg["vocab_size"], d_model=D,
                   max_seq_len=cfg["max_seq_len"], dropout=0.0,
                   token_weight=nxt(), pos_weight=nxt())
        ids = np.asarray(ids, dtype=np.int64)
        x = emb.forward(ids, training=False)
        mask = create_causal_mask(ids.shape[1])
        for _ in range(cfg["n_layers"]):         # one block in memory at a time
            n1 = norm()
            W_qkv, b_qkv, W_o, b_o = nxt(), nxt(), nxt(), nxt()
            attn = bare(MultiHeadAttention, d_model=D, n_heads=H, d_k=D // H, dropout=0.0,
                        W_q=W_qkv[:, :D], W_k=W_qkv[:, D:2 * D], W_v=W_qkv[:, 2 * D:],
                        b_q=b_qkv[:D], b_k=b_qkv[D:2 * D], b_v=b_qkv[2 * D:], W_o=W_o, b_o=b_o)
            n2 = norm()
            ffn = bare(FeedForward, d_model=D, d_ff=cfg["d_ff"], dropout=0.0,
                       W1=nxt(), b1=nxt(), W2=nxt(), b2=nxt())
            blk = bare(TransformerBlock, norm1=n1, attention=attn, norm2=n2, ffn=ffn)
            x = blk.forward(x, mask=mask, training=False)
        x = norm().forward(x)
        bias = nxt()
        return x @ emb.token_weight.T.astype(np.float64) + bias   # as model/gpt.py GPT.forward


def transformers_usable():
    """False when the installed transformers cannot build torch models (for example
    transformers 5.27.1 wants torch >= 2.6 and torch 2.5.1 is installed)."""
    try:
        from transformers import GPT2LMHeadModel
        GPT2LMHeadModel.from_pretrained
        return True
    except Exception as e:                       # ImportError from requires_backends
        print(f"  [SKIP] torch / transformers checks: {str(e).strip().splitlines()[0]}")
        return False


def ref_cross_entropy(ref, ids):
    z = ref[:, :-1]
    zmax = z.max(-1, keepdims=True)
    lp = z - zmax - np.log(np.exp(z - zmax).sum(-1, keepdims=True))
    return float(-np.take_along_axis(lp, np.asarray(ids)[:, 1:, None], -1).mean())


def parity(tag, ckpt_path, release_dir, ids, tol):
    """Compare every loader with the reference. Returns (logits, cross-entropy)."""
    ref = reference_forward(ckpt_path, ids)
    scale = float(np.abs(ref).max())
    ref_loss = ref_cross_entropy(ref, ids)

    npm = rel.load_numpy(release_dir, dtype=np.float64)
    d = float(np.abs(npm.forward(ids) - ref).max())
    check(f"{tag}: numpy loader (float64) vs model/ forward", d < min(tol, 1e-4),
          f"max abs diff {d:.3e} (max |logit| {scale:.2f})")
    del npm
    if not transformers_usable():
        return ref, ref_loss
    import torch
    torch.set_num_threads(max(1, min(16, os.cpu_count() or 1)))
    t_ids = torch.tensor(np.asarray(ids), dtype=torch.long)

    stock, bias = rel.load_stock(release_dir)
    with torch.no_grad():
        s = stock(t_ids).logits.double().numpy()
    b = bias.double().numpy()
    d_stock_bias = float(np.abs(s + b - ref).max())
    d_stock = float(np.abs(s - ref).max())
    check(f"{tag}: stock GPT2LMHeadModel + lm_head.bias vs model/ forward", d_stock_bias < tol,
          f"max abs diff {d_stock_bias:.3e} (max |logit| {scale:.2f})")
    check(f"{tag}: stock GPT2LMHeadModel ALONE is off by the bias (not a parity)",
          abs(d_stock - float(np.abs(b).max())) < tol,
          f"max abs diff {d_stock:.3e}, max |bias| {np.abs(b).max():.3e}")
    del stock

    m = rel.load_torch(release_dir)
    with torch.no_grad():
        out = m(t_ids, labels=t_ids)
    d = float(np.abs(out.logits.double().numpy() - ref).max())
    check(f"{tag}: GPT2LMHeadModelWithBias vs model/ forward", d < tol, f"max abs diff {d:.3e}")
    check(f"{tag}: subclass loss == reference cross-entropy", abs(float(out.loss) - ref_loss) < 1e-3,
          f"{float(out.loss):.4f} vs {ref_loss:.4f}")
    del m
    return ref, ref_loss


# ---------------------------------------------------------------------------
# Synthetic
# ---------------------------------------------------------------------------

def write_fake_checkpoint(path, cfg, seed=0):
    rng = np.random.default_rng(seed)
    arrays = {}
    for i, shape in enumerate(conv.expected_shapes(cfg)):
        a = rng.standard_normal(shape) * (0.5 if len(shape) == 1 else 0.08)
        if len(shape) == 1 and shape[0] == cfg["d_model"] and i % 2 == 0:
            a = 1.0 + a * 0.2                     # LayerNorm gammas near 1 (cosmetic)
        arrays[f"param_{i}"] = a.astype(np.float32)
        arrays[f"optimizer_m_{i}"] = np.zeros(shape, dtype=np.float32)   # must be ignored
    arrays["config"] = np.frombuffer(json.dumps(cfg).encode(), dtype=np.uint8)
    arrays["step"] = np.array([123], dtype=np.int64)
    arrays["best_val_loss"] = np.array([4.5])
    np.savez(path, **arrays)


def synthetic(tmp):
    print("Synthetic checkpoint (V=96 D=48 H=4 L=2 ctx=24)")
    cfg = {"vocab_size": 96, "d_model": 48, "n_heads": 4, "n_layers": 2, "d_ff": 192,
           "max_seq_len": 24, "dropout": 0.1, "recompute": False}
    ckpt = os.path.join(tmp, "ckpt", "best.npz")
    os.makedirs(os.path.dirname(ckpt))
    write_fake_checkpoint(ckpt, cfg)
    before = open(ckpt, "rb").read()
    out = os.path.join(tmp, "release")
    _, info = conv.convert(ckpt, out)
    check("checkpoint bytes untouched by the conversion", open(ckpt, "rb").read() == before)
    check("release_info: step, best_val_loss, parameter count",
          info["step"] == 123 and info["best_val_loss"] == 4.5
          and info["n_parameters"] == sum(int(np.prod(s)) for s in conv.expected_shapes(cfg)))
    w = rel.load_weights(out)
    check("safetensors: float32, no optimizer state, no lm_head.weight (tied)",
          all(v.dtype == np.float32 for v in w.values()) and "lm_head.weight" not in w
          and len(w) == 2 + 12 * cfg["n_layers"] + 3 and not any("optimizer" in k for k in w))

    ids = np.random.default_rng(1).integers(0, cfg["vocab_size"], size=(3, cfg["max_seq_len"]))
    parity("synthetic", ckpt, out, ids, tol=2e-4)

    # A wrong Q/K/V order must be visible to this test (guards against a vacuous pass).
    npm = rel.load_numpy(out, dtype=np.float64)
    good = npm.forward(ids)
    k = "transformer.h.0.attn.c_attn.weight"
    D = cfg["d_model"]
    npm.w[k] = np.concatenate([npm.w[k][:, D:2 * D], npm.w[k][:, :D], npm.w[k][:, 2 * D:]], axis=1)
    check("swapping Q and K changes the logits (test is sensitive to the packing order)",
          float(np.abs(npm.forward(ids) - good).max()) > 1e-2)

    for name, fn in [
        ("refuses a non-empty output directory without --force", lambda: conv.convert(ckpt, out)),
        ("refuses to write next to the source checkpoint",
         lambda: conv.convert(ckpt, os.path.join(tmp, "ckpt", "rel"))),
        ("refuses a path under the repo's checkpoints/",
         lambda: conv.convert(ckpt, os.path.join(REPO, "checkpoints", "_hf_release_test_never_made"))),
    ]:
        try:
            fn()
            check(name, False, "no error raised")
        except SystemExit:
            check(name, True)
    check("no directory was created under checkpoints/",
          not os.path.exists(os.path.join(REPO, "checkpoints", "_hf_release_test_never_made")))

    bad = os.path.join(tmp, "bad.npz")
    with np.load(ckpt) as d:
        arrs = {k: d[k] for k in d.files}
    arrs["param_4"] = arrs["param_4"].T.copy()
    np.savez(bad, **arrs)
    try:
        conv.read_checkpoint(bad)
        check("rejects a checkpoint whose shapes do not match its config", False)
    except ValueError:
        check("rejects a checkpoint whose shapes do not match its config", True)


def tokenizer_checks(tok_path):
    print("Tokenizer")
    from tokenizer.bpe import BPETokenizer
    ours = BPETokenizer()
    ours.load(tok_path)
    tok = rel.WikiBPETokenizer(tok_path)
    texts = ["The city of Paris is the capital of France.",
             "In 1987, researchers (see refs) found  two   spaces\nand a newline; naïve café.",
             "antidisestablishmentarianism zzzqqq 3.14159 @#$%"]
    same = all(tok.encode(t) == ours._encode_python(__import__("re").findall(r"\S+\s?", t))
               for t in texts)
    check("WikiBPETokenizer.encode == tokenizer/bpe.py pure-Python encode", same)
    check("decode(encode(text)) == BPETokenizer.decode",
          all(tok.decode(tok.encode(t)) == ours.decode(tok.encode(t)) for t in texts))
    check("special ids <PAD>/<BOS>/<EOS> = 0/2/3",
          (tok.pad_id, tok.bos_id, tok.eos_id) == (0, 2, 3))


# ---------------------------------------------------------------------------
# Real checkpoint
# ---------------------------------------------------------------------------

def val_windows(token_file, n, seq_len, train_split=0.9, seed=0):
    """n windows from the validation region of a .tokens file (uint64 count, uint32 ids)."""
    with open(token_file, "rb") as f:
        total = struct.unpack("<Q", f.read(8))[0]
        lo = int(total * train_split) + 200_000
        rng = np.random.default_rng(seed)
        out = []
        for start in rng.integers(lo, total - seq_len - 1, size=n):
            f.seek(8 + 4 * int(start))
            out.append(np.frombuffer(f.read(4 * seq_len), dtype="<u4").astype(np.int64))
    return np.stack(out)


def real(release_dir, ckpt, token_file, n_loss):
    import torch
    print(f"Real release {release_dir} vs {ckpt}")
    cfg = rel.load_config(release_dir)
    S = cfg["n_positions"]
    with np.load(ckpt) as d:
        w = rel.load_weights(release_dir)
        names = conv.hf_names(cfg["n_layer"])
        same = all(np.array_equal(d[f"param_{i}"], w[n]) for i, n in enumerate(names))
    check("every tensor in model.safetensors is bit-identical to its checkpoint array", same,
          f"{len(names)} arrays")
    del w
    have_tokens = os.path.exists(token_file)
    if have_tokens:
        ids = val_windows(token_file, 2, S)
    else:
        ids = np.random.default_rng(0).integers(4, cfg["vocab_size"], size=(2, S))
        print(f"  (no {token_file}: random token ids)")
    _, ref_loss = parity("real", ckpt, release_dir, ids, tol=2e-3)
    if have_tokens and n_loss > 0 and transformers_usable():
        m = rel.load_torch(release_dir)
        losses = []
        with torch.no_grad():
            for i in range(0, n_loss, 8):
                t = torch.tensor(val_windows(token_file, min(8, n_loss - i), S, seed=100 + i))
                losses.append(float(m(t, labels=t).loss))
        mean = float(np.mean(losses))
        # Different windows from the trainer's 20 val batches: a loose band only.
        check("mean cross-entropy on Wikipedia validation windows is near the logged 3.1147",
              2.6 < mean < 3.6, f"{mean:.4f} over {n_loss} x {S} tokens (CPU FP32, own sample)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default=os.path.join(REPO, "release", "gpt2-large-wiki"))
    ap.add_argument("--checkpoint", default=os.path.join(REPO, "checkpoints", "large_s256_100k", "best.npz"))
    ap.add_argument("--tokenizer", default=os.path.join(REPO, "checkpoints", "gpt2_gpu", "tokenizer.json"))
    ap.add_argument("--tokens", default=os.path.join(REPO, "data", "wikipedia", "wikipedia_en.tokens"))
    ap.add_argument("--loss_windows", type=int, default=32)
    ap.add_argument("--no-real", action="store_true")
    ap.add_argument("--tmp", default=None)
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(dir=args.tmp) as tmp:
        synthetic(tmp)
    if os.path.exists(args.tokenizer):
        tokenizer_checks(args.tokenizer)
    else:
        print(f"SKIP tokenizer checks: {args.tokenizer} missing")
    if not args.no_real and os.path.exists(os.path.join(args.real, "model.safetensors")) \
            and os.path.exists(args.checkpoint):
        real(args.real, args.checkpoint, args.tokens, args.loss_windows)
    else:
        print("SKIP real-checkpoint part (no release directory / checkpoint, or --no-real)")

    n_fail = RESULTS.count(False)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
