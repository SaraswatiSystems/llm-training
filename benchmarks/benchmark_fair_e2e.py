#!/usr/bin/env python3
"""
Fair end-to-end training-step benchmark: custom CUDA backend vs PyTorch.

Each (backend, config) runs in its own subprocess, so neither the PyTorch caching
allocator nor our VRAMPool carries state between measurements. Each step is timed
separately with a device sync at the end of the step (gpu.sync() on our side, the same
call the training loop makes; torch.cuda.synchronize() on the PyTorch side). The script
reports the median, min and p90 over >= 30 timed steps after >= 10 warm-up steps.

Parity between the two sides:
  * Same shapes: GPT-2 Small d=768 h=12 L=12 d_ff=3072 / Medium d=1024 h=16 L=24 d_ff=4096,
    V=8192, learned positional embeddings, pre-LN, tied LM head + LM-head bias.
  * Same step: forward, cross-entropy, backward, global grad-norm clip 1.0, AdamW
    (lr 3e-4, betas (0.9, 0.999), eps 1e-8, wd 0.01).
  * Same dropout placement. Our GPTGpu(dropout=p) applies p to the embedding output AND
    twice inside every FFN (after GELU, after W2); attention dropout is stored but never
    applied. --dropout selects the mode:
        emb     : 0.1 on the embeddings only (ours: blocks' ffn.dropout forced to 0)
        trained : 0.1 on embeddings + FFN post-GELU + FFN output (= GPTGpu(dropout=0.1),
                  the training-script default)
        none    : no dropout anywhere
  * Tanh-approximate GELU on both sides (the kernel uses tanhf).
  * Our side uses the documented performance defaults: _fp16_matmul=True,
    USE_FP16_ACTIVATIONS=True, USE_CUBLAS_ATTENTION=False (WMMA flash), FP16_CACHE=False.

PyTorch backends:
  pt_fp32    FP32 eager, manual (materialised) causal attention, default (foreach) AdamW,
             TF32 off (PyTorch default). This reproduces the old 2.0-2.3x baseline.
  pt_amp     autocast FP16 + GradScaler + SDPA + fused AdamW, eager. The minimum fair baseline.
  pt_compile torch.compile(model) + the pt_amp setup. Needs Python.h: if it is not installed,
             extract python3.12-dev locally and set CPATH=<x>/usr/include/python3.12:<x>/usr/include

Usage:
  venv/bin/python3 benchmarks/benchmark_fair_e2e.py                     # default sweep
  venv/bin/python3 benchmarks/benchmark_fair_e2e.py --configs small:4:256 --backends ours,pt_amp --reps 2
  venv/bin/python3 benchmarks/benchmark_fair_e2e.py --worker ours small 4 256   # one measurement
"""
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

MODELS = {
    "small": dict(d=768, h=12, L=12, d_ff=3072),
    "medium": dict(d=1024, h=16, L=24, d_ff=4096),
    "large": dict(d=1280, h=20, L=36, d_ff=5120),
}
VOCAB = 8192
LR, BETAS, EPS, WD, CLIP = 3e-4, (0.9, 0.999), 1e-8, 0.01, 1.0
BACKENDS = ["ours", "pt_fp32", "pt_amp", "pt_compile"]


def dropout_sites(mode):
    """(embedding, ffn_post_gelu, ffn_out) dropout probabilities."""
    return {"emb": (0.1, 0.0, 0.0), "trained": (0.1, 0.1, 0.1), "none": (0.0, 0.0, 0.0)}[mode]


def summarise(times_ms):
    t = sorted(times_ms)
    n = len(t)
    return dict(median=t[n // 2] if n % 2 else 0.5 * (t[n // 2 - 1] + t[n // 2]),
                min=t[0], p90=t[min(n - 1, int(0.9 * n))], mean=sum(t) / n, n=n)


# --------------------------------------------------------------------------- ours
def run_ours(cfg, B, S, drop_mode, warmup, iters):
    import array as _arr
    import numpy as np
    import gpu_array
    from gpu_array import GpuArray, GpuOps as gpu, set_fp16_matmul, gpu_mem_info
    import model.gpt_gpu as gm
    from model.gpt_gpu import GPTGpu
    from training.optimizer_gpu import FusedAdamWGpu
    from training.train_gpt2_gpu import compute_loss_and_grad_gpu

    # Performance defaults, set exactly as training/train_gpt2_gpu.py does.
    gpu.create_stream()
    set_fp16_matmul(True)
    gm.USE_CUBLAS_ATTENTION = False
    gm.USE_FP16_ACTIVATIONS = True
    gm.FP16_CACHE = False
    defaults = dict(_fp16_matmul=gpu_array._fp16_matmul, USE_FP16_ACTIVATIONS=gm.USE_FP16_ACTIVATIONS,
                    USE_CUBLAS_ATTENTION=gm.USE_CUBLAS_ATTENTION, FP16_CACHE=gm.FP16_CACHE)

    p_emb, p_g, p_o = dropout_sites(drop_mode)
    assert p_g == p_o, "our FFN uses one dropout p for both sites"
    model = GPTGpu(VOCAB, cfg["d"], cfg["h"], cfg["L"], cfg["d_ff"], S, dropout=p_emb)
    for blk in model.blocks:          # runtime attribute only; no source change
        blk.ffn.dropout = p_g
        blk.attention.dropout = 0.0   # never applied by the attention code anyway
    optimizer = FusedAdamWGpu(model.parameters(), lr=LR, betas=BETAS, eps=EPS, weight_decay=WD,
                              max_norm=CLIP, fp16_weights=model.fp16_weight_map())
    n_params = sum(w.size for w, _ in model.parameters())

    rng = np.random.default_rng(0)
    batches = []
    for _ in range(8):
        x = rng.integers(0, VOCAB, B * S, dtype=np.int32)
        y = rng.integers(0, VOCAB, B * S, dtype=np.int32)
        batches.append((_arr.array('i', x.tobytes()), _arr.array('i', y.tobytes())))

    losses = []

    def step(i):
        fi, ft = batches[i % len(batches)]
        logits = model.forward(fi, training=True, B=B, S=S)
        loss, grad = compute_loss_and_grad_gpu(logits, ft)
        (logits._parent or logits).free()
        model.backward(grad)
        (grad._parent or grad).free()
        optimizer.step()
        gpu.sync()
        losses.append(loss)

    for i in range(warmup):
        step(i)
    times = []
    for i in range(iters):
        t0 = time.perf_counter()
        step(warmup + i)
        times.append((time.perf_counter() - t0) * 1e3)
    free_gb, total_gb = gpu_mem_info()
    return dict(times=times, params=n_params, free_gb=free_gb, used_gb=total_gb - free_gb,
                defaults=defaults, loss_first=losses[0], loss_last=losses[-1])


# --------------------------------------------------------------------------- PyTorch
def run_torch(backend, cfg, B, S, drop_mode, warmup, iters, amp_dtype):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    dev = torch.device("cuda")
    D, H, L, DFF = cfg["d"], cfg["h"], cfg["L"], cfg["d_ff"]
    DK = D // H
    p_emb, p_g, p_o = dropout_sites(drop_mode)
    use_sdpa = backend in ("pt_amp", "pt_compile")
    amp = backend in ("pt_amp", "pt_compile")
    dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16

    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(D, 3 * D)
            self.proj = nn.Linear(D, D)
            self.register_buffer("mask", torch.triu(torch.ones(S, S, dtype=torch.bool), 1),
                                 persistent=False)

        def forward(self, x):
            b, s, _ = x.shape
            q, k, v = self.qkv(x).view(b, s, 3, H, DK).permute(2, 0, 3, 1, 4)
            if use_sdpa:
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                att = (q @ k.transpose(-2, -1)) * (DK ** -0.5)
                att = att.masked_fill(self.mask[:s, :s], float("-inf")).softmax(-1)
                o = att @ v
            return self.proj(o.transpose(1, 2).reshape(b, s, D))  # no attention/residual dropout

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
            self.attn = Attn()
            self.fc1, self.fc2 = nn.Linear(D, DFF), nn.Linear(DFF, D)
            self.drop_g, self.drop_o = nn.Dropout(p_g), nn.Dropout(p_o)

        def forward(self, x):
            x = x + self.attn(self.ln1(x))
            h = self.drop_g(F.gelu(self.fc1(self.ln2(x)), approximate="tanh"))
            return x + self.drop_o(self.fc2(h))

    class GPT(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok = nn.Embedding(VOCAB, D)
            self.pos = nn.Embedding(S, D)
            self.drop = nn.Dropout(p_emb)
            self.blocks = nn.ModuleList([Block() for _ in range(L)])
            self.lnf = nn.LayerNorm(D)
            self.head = nn.Linear(D, VOCAB, bias=True)
            self.head.weight = self.tok.weight           # weight tying
            for n, p in self.named_parameters():
                if p.dim() == 2:
                    std = 0.02 / (2 * L) ** 0.5 if n.endswith(("proj.weight", "fc2.weight")) else 0.02
                    nn.init.normal_(p, 0.0, std)
                elif n.endswith("bias"):
                    nn.init.zeros_(p)

        def forward(self, idx):
            pos = torch.arange(idx.shape[1], device=idx.device)
            x = self.drop(self.tok(idx) + self.pos(pos))
            for blk in self.blocks:
                x = blk(x)
            return self.head(self.lnf(x))

    torch.manual_seed(0)
    model = GPT().to(dev).train()
    n_params = sum(p.numel() for p in model.parameters())
    fwd = torch.compile(model) if backend == "pt_compile" else model
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=BETAS, eps=EPS, weight_decay=WD,
                            fused=True if amp else None)
    scaler = torch.amp.GradScaler("cuda", enabled=amp and dtype == torch.float16)
    g = torch.Generator(device="cpu").manual_seed(0)
    batches = [(torch.randint(0, VOCAB, (B, S), generator=g).to(dev),
                torch.randint(0, VOCAB, (B, S), generator=g).to(dev)) for _ in range(8)]
    losses = []

    def step(i):
        x, y = batches[i % len(batches)]
        with torch.autocast("cuda", dtype=dtype, enabled=amp):
            logits = fwd(x)
        loss = F.cross_entropy(logits.float().view(-1, VOCAB), y.view(-1))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize()
        losses.append(loss.item())

    t_first = time.perf_counter()
    step(0)
    first_ms = (time.perf_counter() - t_first) * 1e3
    for i in range(1, warmup):
        step(i)
    times = []
    for i in range(iters):
        t0 = time.perf_counter()
        step(warmup + i)
        times.append((time.perf_counter() - t0) * 1e3)
    free, total = torch.cuda.mem_get_info()
    return dict(times=times, params=n_params, peak_alloc_gb=torch.cuda.max_memory_allocated() / 2**30,
                used_gb=(total - free) / 2**30, first_step_ms=first_ms, torch=torch.__version__,
                amp_dtype=amp_dtype if amp else "fp32", loss_first=losses[0], loss_last=losses[-1])


def worker(backend, model_name, B, S, drop_mode, warmup, iters, amp_dtype):
    cfg = MODELS[model_name]
    try:
        if backend == "ours":
            r = run_ours(cfg, B, S, drop_mode, warmup, iters)
        else:
            r = run_torch(backend, cfg, B, S, drop_mode, warmup, iters, amp_dtype)
        r.update(summarise(r["times"]))
        r["status"] = "ok"
    except Exception as e:  # OOM, missing Python.h, compile failure...
        msg = f"{type(e).__name__}: {e}"
        r = dict(status="error", error=msg[:600])
    r.update(backend=backend, model=model_name, B=B, S=S, dropout=drop_mode)
    print("RESULT " + json.dumps(r), flush=True)


def driver(args):
    configs = [c.split(":") for c in args.configs.split(",")]
    backends = args.backends.split(",")
    results = []
    for rep in range(args.reps):
        for model_name, B, S in configs:
            for be in backends:
                cmd = [sys.executable, os.path.abspath(__file__), "--worker", be, model_name, B, S,
                       "--dropout", args.dropout, "--warmup", str(args.warmup),
                       "--iters", str(args.iters), "--amp_dtype", args.amp_dtype]
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
                line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
                if line:
                    r = json.loads(line[-1][7:])
                else:
                    r = dict(status="error", backend=be, model=model_name, B=int(B), S=int(S),
                             error=(p.stderr or p.stdout)[-600:])
                r["rep"] = rep
                results.append(r)
                brief = (f"median {r['median']:.2f} min {r['min']:.2f} p90 {r['p90']:.2f} ms"
                         if r["status"] == "ok" else "ERROR " + r["error"][:200])
                print(f"[rep {rep}] {model_name} B={B} S={S} {be:<10} {brief}", flush=True)
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump([{k: v for k, v in r.items() if k != "times"} | {"times": r.get("times")}
                       for r in results], f, indent=1)

    print(f"\nFull training step, dropout={args.dropout}, median of per-rep medians "
          f"(warm-up {args.warmup}, {args.iters} timed steps per rep, {args.reps} reps)")
    hdr = f"{'config':<22}" + "".join(f"{b:>14}" for b in backends)
    others = [b for b in backends if b != "ours"]
    if "ours" in backends:
        hdr += "".join(f"{'ours vs ' + b[3:]:>16}" for b in others)
    print(hdr)
    for model_name, B, S in configs:
        row = f"{model_name + ' B=' + B + ' S=' + S:<22}"
        med = {}
        for be in backends:
            ms = sorted(r["median"] for r in results if r["status"] == "ok" and r["backend"] == be
                        and r["model"] == model_name and r["B"] == int(B) and r["S"] == int(S))
            med[be] = ms[len(ms) // 2] if ms else None
            row += f"{med[be]:>14.2f}" if ms else f"{'n/a':>14}"
        if "ours" in backends:
            for b in others:
                row += (f"{med[b] / med['ours']:>15.2f}x" if med["ours"] and med[b] else f"{'n/a':>16}")
        print(row)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", nargs=4, metavar=("BACKEND", "MODEL", "B", "S"))
    ap.add_argument("--configs", default="small:4:256,small:8:512,small:16:256,small:40:256,medium:8:256")
    ap.add_argument("--backends", default=",".join(BACKENDS))
    ap.add_argument("--dropout", default="emb", choices=["emb", "trained", "none"])
    ap.add_argument("--amp_dtype", default="fp16", choices=["fp16", "bf16"])
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=1200)
    ap.add_argument("--json_out", default=None)
    args = ap.parse_args()
    if args.worker:
        be, m, B, S = args.worker
        worker(be, m, int(B), int(S), args.dropout, args.warmup, args.iters, args.amp_dtype)
    else:
        driver(args)


if __name__ == "__main__":
    main()
