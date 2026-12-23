"""
Like-for-like check of gradient accumulation (--accum_steps) against the big batch.

The trainer's loop lives inside training/train_gpt2_gpu.py main() and cannot be
imported, so micro_batch() / accumulate() / run_update() below MIRROR it
(flatten rows, model.forward, compute_loss_and_grad_gpu, free logits,
model.backward per micro-batch; then, when accum > 1, the trainer's own
scale_accumulated_grads (parameter gradients x 1/accum, once); then
guarded_optimizer_step once per update).

--loop old keeps the loop as it was before version 1.1.0 as a LABELLED COMPARISON:
gpu.scale(grad_logits, 1/accum) before each backward and
model.grad_accum_steps = accum (the 1/accum then pushes the FP16 block
backward toward underflow: see KNOWN_ISSUES.md).
--loop new (default) is what the trainer does now.

Everything else is the trainer's own
code: compute_loss_and_grad_gpu, guarded_optimizer_step, GradSkipGuard,
FusedAdamWGpu, CosineWarmupScheduler, load_checkpoint, the streaming loaders and
the same global switches (CUDA stream, FP16 matmul, WMMA attention, FP16
activations, optional FP16_CACHE).

Data is fixed (read from the token file's validation range), dropout is 0, or
1e-9 ("dropout path": the model takes its dropout code path -- the one a
dropout-0.1 run uses, non-fused FFN -- with masks that keep everything).

Modes (one GPU process each; never run while a training run is live):
  --mode grad    gradient just before the optimizer step: reference config
                 twice (noise floor), reference with the rows permuted (floor
                 2: summation order), then each accumulation config.
                 Then a high-precision reference (grad_logits x 2^k, gradients
                 / 2^k; see micro_batch) separates two questions: is the
                 accumulation LOGIC right (both at high precision), and how far
                 is each as-trained gradient from the truth (FP16 error; grows
                 as 1/(B*S*accum) shrinks grad_logits). Tolerances were chosen
                 2026-12-22 after seeing the measured floors.
  --mode gain    root-cause test: error vs hi-prec reference as grad_logits is
                 multiplied by 2^k through the whole backward (gradients
                 / 2^k afterwards), in two variants: "full" (the LM-head FP16
                 cast is lifted too) and "body" (the LM-head cast sees exactly
                 the gain-1 values: _lm_head_grad_scale is divided by 2^k on
                 the model INSTANCE, so only the block backward is lifted).
  --mode update  N optimizer steps, big batch vs accumulation, vs same-vs-same.
  --mode skip    forced --grad_skip with accumulation.
  --mode valgap  the 2026-12-22 B=16 vs B=8 x accum 2 comparison redone with
                 both models evaluated on the same validation sequences.
  --mode loader  (CPU) what the seeded train / val loaders yield at B=16 vs B=8.

Usage examples (set TOKEN_FILE=/path/to/tokens if the token file is not at
data/wikipedia/wikipedia_en.tokens):
  venv/bin/python3 tests/test_grad_accum_equivalence.py --mode grad --size small --S 256 --total 16 --configs 16,8,4
  venv/bin/python3 tests/test_grad_accum_equivalence.py --mode grad --ckpt checkpoints/large_s1024_200k/best.npz \
      --S 1024 --total 8 --configs 4,2 --fp16_cache --no_optimizer --probe
"""

import argparse
import array as _arr
import json
import math
import os
import random
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

TOKEN_FILE = os.environ.get("TOKEN_FILE", os.path.join(ROOT, "data", "wikipedia", "wikipedia_en.tokens"))
SIZES = {"small": (768, 12, 12), "medium": (1024, 16, 24), "large": (1280, 20, 36)}

_results = []
LOOP = "new"          # set by --loop; "old" = pre-fix trainer loop (comparison only)
CARRY = False         # set by --carry: as-trained runs use GPTGpu.carry_loss_scale (grad mode)


class _ParamGroups:
    """Stands in for the optimizer when none is allocated (--no_optimizer):
    scale_accumulated_grads only reads .param_groups."""
    def __init__(self, model):
        self.param_groups = model.parameters()


def check_grad_buffers(model, opt):
    """Which buffers hold accumulated gradients, their dtype, and that the list
    the trainer scales (optimizer.param_groups) covers each exactly once."""
    pg = model.parameters()
    kinds = sorted(set(type(g).__name__ for _p, g in pg))
    ptrs = [g.ptr for _p, g in pg]
    named = {"d_token_weight (tied LM head)": model.embedding.d_token_weight.ptr,
             "d_pos_weight": model.embedding.d_pos_weight.ptr,
             "d_lm_head_bias": model.d_lm_head_bias.ptr,
             "final_norm d_gamma": model.final_norm.d_gamma.ptr}
    print("  gradient buffers: %d, classes %s, %d distinct pointers" % (len(pg), kinds, len(set(ptrs))))
    check("every accumulated-gradient buffer is an FP32 GpuArray, listed once", kinds == ["GpuArray"]
          and len(set(ptrs)) == len(ptrs))
    check("embeddings, tied head, LM-head bias, final norm are in the list",
          all(v in ptrs for v in named.values()), str(sorted(named)))
    if opt is not None:
        check("optimizer.param_groups (what scale_accumulated_grads walks) == model.parameters() gradients",
              [g.ptr for _p, g in opt.param_groups] == ptrs)


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print("  [%s] %s %s" % ("PASS" if ok else "FAIL", name, detail))
    return ok


# --------------------------------------------------------------------------
# set-up: same switches as the trainer
# --------------------------------------------------------------------------

def gpu_setup(fp16_cache):
    from gpu_array import gpu, set_fp16_matmul
    import model.gpt_gpu as M
    gpu.create_stream()
    set_fp16_matmul(True)
    M.USE_CUBLAS_ATTENTION = False
    M.USE_FP16_ACTIVATIONS = True
    M.FP16_CACHE = bool(fp16_cache)


def set_dropout(model, p):
    model.embedding.dropout = p
    for blk in model.blocks:
        blk.attention.dropout = p
        blk.ffn.dropout = p


def build_model(size, S, dropout, ckpt, seed=1):
    from model.gpt_gpu import GPTGpu
    from model.save_load_gpu import load_checkpoint
    if ckpt:
        d = np.load(ckpt, allow_pickle=False)
        config = json.loads(bytes(d["config"]).decode())
        del d
    else:
        D, H, L = SIZES[size]
        config = dict(vocab_size=8192, d_model=D, n_heads=H, n_layers=L, d_ff=4 * D,
                      max_seq_len=S, recompute=False)
    config["dropout"] = dropout
    random.seed(seed)
    np.random.seed(seed)
    model = GPTGpu.from_config(config)
    if ckpt:
        meta = load_checkpoint(model, ckpt)
        print("  loaded %s (step %s)" % (ckpt, meta.get("step")))
    print("  model d=%d L=%d H=%d max_seq=%d dropout=%g params=%.1fM" % (
        config["d_model"], config["n_layers"], config["n_heads"], config["max_seq_len"],
        dropout, model.count_parameters() / 1e6))
    return model, config


def make_optimizer(model, lr, weight_decay=0.01, grad_clip=1.0):
    from training.optimizer_gpu import FusedAdamWGpu
    return FusedAdamWGpu(model.parameters(), lr=lr, weight_decay=weight_decay,
                         max_norm=grad_clip, fp16_weights=model.fp16_weight_map())


def read_seqs(n, S, start_frac=0.95, skip=0):
    """n fixed (input, target) rows of length S from the validation range of the
    token file (the same slicing as StreamingDataset.get_sample)."""
    from data.streaming_dataset import read_token_file_header
    total = read_token_file_header(TOKEN_FILE)
    off = int(total * start_frac) + skip * S
    with open(TOKEN_FILE, "rb") as f:
        f.seek(8 + off * 4)
        tok = np.frombuffer(f.read((n * S + 1) * 4), dtype=np.uint32).astype(np.int32)
    ins = [_arr.array("i", tok[i * S:(i + 1) * S].tolist()) for i in range(n)]
    tgs = [_arr.array("i", tok[i * S + 1:(i + 1) * S + 1].tolist()) for i in range(n)]
    return ins, tgs


# --------------------------------------------------------------------------
# the mirrored trainer loop
# --------------------------------------------------------------------------

def _flat(rows):
    out = _arr.array("i")
    for row in rows:
        if hasattr(row, "tobytes"):
            out.frombytes(row.tobytes())
        else:
            out.extend(_arr.array("i", row))
    return out


def micro_batch(model, input_ids, target_ids, accum_steps, probe=None, gain=1.0, body_only=False):
    """One micro-batch exactly as the trainer runs it. Returns the loss.
    (LOOP == "old": the pre-fix loop, grad_logits x 1/accum before backward.)

    body_only (with gain != 1): _lm_head_grad_scale is divided by gain on this
    model instance for this backward, so the LM-head FP16 cast sees
    grad_logits*gain*(s/gain) = exactly the gain-1 values and its GEMM alpha
    gain/s hands dX*gain to the blocks: only the block backward is lifted.

    gain != 1 is NOT the trainer: it multiplies grad_logits by `gain` (the
    caller divides the gradients by it afterwards). The backward is linear in
    grad_logits, and a large power-of-two gain lifts the FP16 gradient casts of
    the block matmuls out of the subnormal range, so gain 1024 gives a
    high-precision reference gradient ."""
    from gpu_array import gpu
    from training.train_gpt2_gpu import compute_loss_and_grad_gpu
    grad_scale = 1.0 / accum_steps if (LOOP == "old" and accum_steps > 1) else 1.0
    B = len(input_ids)
    S = len(input_ids[0])
    flat_input = _flat(input_ids)
    flat_target = _flat(target_ids)
    logits = model.forward(flat_input, training=True, B=B, S=S, doc_ids=None, pos_ids=None)
    loss, grad_logits = compute_loss_and_grad_gpu(logits, flat_target, None)
    (logits._parent or logits).free()
    if grad_scale * gain != 1.0:
        gpu.scale(grad_logits, grad_scale * gain)
    orig_scale = None
    if body_only and gain != 1.0:
        orig_scale = model._lm_head_grad_scale
        model._lm_head_grad_scale = lambda b, s_: orig_scale(b, s_) / gain
    if probe is not None:
        g = grad_logits.to_numpy(np.float32)
        s = model._lm_head_grad_scale(B, S)
        a = np.abs(g) * np.float32(s)
        nz = a > 0
        probe.append(dict(
            B=B, S=S, accum=accum_steps, head_scale=s, loss=loss,
            gl_finite=bool(np.isfinite(g).all()), gl_max=float(np.abs(g).max()),
            scaled_max=float(a.max()),                       # FP16 overflows above 65504
            frac_flush=float((a[nz] < 2.0 ** -25).mean()),   # rounds to 0 in FP16
            frac_subnormal=float((a[nz] < 2.0 ** -14).mean())))
        del g, a, nz
    try:
        model.backward(grad_logits)
    finally:
        if orig_scale is not None:
            del model._lm_head_grad_scale          # back to the class method
    (grad_logits._parent or grad_logits).free()
    return loss


def accumulate(model, ins, tgs, micro_B, probe=None, gain=1.0, opt=None, body_only=False):
    """All micro-batches of one update, up to (not including) the optimizer
    step: with the new loop the gradients are the MEAN when this returns, as
    they are when the trainer calls guarded_optimizer_step. Returns mean loss."""
    from training.train_gpt2_gpu import scale_accumulated_grads
    n = len(ins)
    assert n % micro_B == 0
    accum = n // micro_B
    old = LOOP == "old"
    model.grad_accum_steps = accum if old else 1     # new trainer leaves the default 1
    step_loss = 0.0
    for m in range(accum):
        sl = slice(m * micro_B, (m + 1) * micro_B)
        step_loss += micro_batch(model, ins[sl], tgs[sl], accum, probe, gain, body_only)
    if not old and accum > 1:
        scale_accumulated_grads(opt if opt is not None else _ParamGroups(model), accum)
    return step_loss / accum


def zero_grads(model):
    from gpu_array import gpu
    model.zero_grad()     # also closes the carry-scale accumulation window
    gpu.sync()


def snapshot_grads(model):
    from gpu_array import gpu
    gpu.sync()
    return [g.to_numpy(np.float32) for _p, g in model.parameters()]


def snapshot_params(model):
    from gpu_array import gpu
    gpu.sync()
    return [p.to_numpy(np.float32) for p, _g in model.parameters()]


def compare(a, b):
    """a = reference list, b = other. Global and worst per-parameter numbers."""
    dd = aa = bb = ab = 0.0
    worst_rel, worst_cos, worst_i, worst_ci = 0.0, 1.0, -1, -1
    finite = True
    for i, (x, y) in enumerate(zip(a, b)):
        x64 = x.astype(np.float64).ravel()
        y64 = y.astype(np.float64).ravel()
        if not (np.isfinite(x64).all() and np.isfinite(y64).all()):
            finite = False
        d = float(np.dot(x64 - y64, x64 - y64))
        xx = float(np.dot(x64, x64))
        yy = float(np.dot(y64, y64))
        xy = float(np.dot(x64, y64))
        dd += d; aa += xx; bb += yy; ab += xy
        rel = math.sqrt(d / xx) if xx > 0 else (0.0 if d == 0 else float("inf"))
        cos = xy / math.sqrt(xx * yy) if xx > 0 and yy > 0 else (1.0 if d == 0 else 0.0)
        if rel > worst_rel:
            worst_rel, worst_i = rel, i
        if cos < worst_cos:
            worst_cos, worst_ci = cos, i
    return dict(rel=math.sqrt(dd / aa) if aa > 0 else 0.0,
                cos=ab / math.sqrt(aa * bb) if aa > 0 and bb > 0 else 1.0,
                norm_a=math.sqrt(aa), norm_b=math.sqrt(bb), finite=finite,
                worst_rel=worst_rel, worst_rel_param=worst_i,
                worst_cos=worst_cos, worst_cos_param=worst_ci)


def fmt(c):
    return ("global rel-L2 %.3e cos %.9f | norm %.6f vs %.6f (ratio %.6f) | worst param rel %.3e (#%d) "
            "cos %.7f (#%d) | finite %s" % (
                c["rel"], c["cos"], c["norm_a"], c["norm_b"],
                c["norm_b"] / c["norm_a"] if c["norm_a"] else float("nan"),
                c["worst_rel"], c["worst_rel_param"], c["worst_cos"], c["worst_cos_param"],
                c["finite"]))


# --------------------------------------------------------------------------
# mode grad
# --------------------------------------------------------------------------

def mode_grad(args):
    from gpu_array import gpu, gpu_mem_info
    import gpu_array as GA
    gpu_setup(args.fp16_cache)
    S = args.S
    configs = [int(c) for c in args.configs.split(",")]
    ref_B = configs[0]
    print("== grad [loop=%s]: S=%d total=%d configs (micro-batch sizes) %s, reference = micro-batch %d x accum %d, "
          "fp16_cache=%s dropout=%g" % (LOOP, S, args.total, configs, ref_B, args.total // ref_B,
                                        args.fp16_cache, args.dropout))
    model, _cfg = build_model(args.size, S, args.dropout, args.ckpt)
    opt = None if args.no_optimizer else make_optimizer(model, 1e-4)
    check_grad_buffers(model, opt)
    ins, tgs = read_seqs(args.total, S)
    perm = list(range(args.total))
    random.Random(7).shuffle(perm)
    ins_p = [ins[i] for i in perm]
    tgs_p = [tgs[i] for i in perm]

    dx_stats = []
    orig_mm = gpu.matmul_grad_scaled

    def rec_mm(a, b, scale):
        out = orig_mm(a, b, scale)
        if args.probe:
            o = out.to_numpy(np.float32)
            dx_stats.append(dict(scale=scale, finite=bool(np.isfinite(o).all()),
                                 max=float(np.abs(o).max()), rms=float(np.sqrt((o.astype(np.float64) ** 2).mean()))))
        return out
    gpu.matmul_grad_scaled = rec_mm

    def one(rows_i, rows_t, micro_B, label, gain=1.0):
        zero_grads(model)
        probe = [] if (args.probe and gain == 1.0) else None
        del dx_stats[:]
        # --carry: the as-trained (gain 1) runs keep the pow2 scale through the
        # whole backward, as the trainer does; the hi-prec references (gain != 1)
        # stay on the head-only path so they are independent of it.
        model.carry_loss_scale = CARRY and gain == 1.0
        loss = accumulate(model, rows_i, rows_t, micro_B, probe, gain, opt)
        ls = float(model.loss_scale)
        g = snapshot_grads(model)
        if gain * ls != 1.0:
            for x in g:
                x /= np.float32(gain * ls)
        nrm_np = math.sqrt(sum(float(np.dot(x.astype(np.float64).ravel(), x.astype(np.float64).ravel())) for x in g))
        if opt is not None:
            opt.grad_unscale = 1.0 / ls      # what the trainer sets after backward
        nrm_tr = opt.compute_grad_norm() / gain if opt is not None else float("nan")
        if CARRY and gain == 1.0:
            check("%s: carry_loss_scale left loss_scale = 2^floor(log2(B*S)) = %g" % (label, ls),
                  ls == float(1 << ((micro_B * S).bit_length() - 1)))
            if opt is not None:
                check("%s: compute_grad_norm with grad_unscale matches the numpy norm of the unscaled gradient" % label,
                      abs(nrm_tr - nrm_np) <= 1e-3 * max(nrm_np, 1e-12), "(%.6f vs %.6f)" % (nrm_tr, nrm_np))
        free_gb, _ = gpu_mem_info()
        print("  %-28s loss %.6f | grad norm numpy %.6f trainer(compute_grad_norm) %.6f | GPU free %.1f GB" % (
            label, loss, nrm_np, nrm_tr, free_gb))
        if probe:
            for k, p in enumerate(probe):
                d = dx_stats[k] if k < len(dx_stats) else {}
                print("      micro %d: head_scale %g | grad_logits finite %s max %.3e scaled max %.4f "
                      "(FP16 limit 65504) flush-to-0 %.2f%% subnormal %.2f%% | LM-head dX finite %s max %.3e rms %.3e" % (
                          k, p["head_scale"], p["gl_finite"], p["gl_max"], p["scaled_max"],
                          100 * p["frac_flush"], 100 * p["frac_subnormal"],
                          d.get("finite"), d.get("max", float("nan")), d.get("rms", float("nan"))))
                check("%s micro %d grad_logits/LM-head finite, no FP16 saturation" % (label, k),
                      p["gl_finite"] and p["scaled_max"] <= 65504.0 and d.get("finite", False))
        return g, loss, nrm_np, nrm_tr

    acc_ref = args.total // ref_B
    ref, loss_ref, n_ref, _ = one(ins, tgs, ref_B, "ref %dx%d (run 1)" % (acc_ref, ref_B))
    ref2, _, _, _ = one(ins, tgs, ref_B, "ref %dx%d (run 2)" % (acc_ref, ref_B))
    c_same = compare(ref, ref2)
    del ref2
    print("  FLOOR same-vs-same : " + fmt(c_same))
    refp, _, _, _ = one(ins_p, tgs_p, ref_B, "ref %dx%d (rows permuted)" % (acc_ref, ref_B))
    c_perm = compare(ref, refp)
    del refp
    print("  FLOOR permuted rows: " + fmt(c_perm))
    check("reference gradients finite", c_same["finite"] and c_perm["finite"])
    floor = max(c_same["rel"], c_perm["rel"])
    K = args.ref_gain
    tref, _, _, _ = one(ins, tgs, ref_B, "HI-PREC ref %dx%d (gain %g)" % (acc_ref, ref_B, K), gain=K)
    c_ref = compare(tref, ref)
    print("  FP16 error of the reference config (gain 1 vs hi-prec): " + fmt(c_ref))
    check("hi-prec reference finite", c_ref["finite"])
    # how well is the "truth" itself known: same config at another gain, and the
    # forward differs in FP16 rounding between batch shapes (see loss diff below)
    tref_b, _, _, _ = one(ins, tgs, ref_B, "HI-PREC ref %dx%d (gain %g)" % (acc_ref, ref_B, K / 4), gain=K / 4)
    c_gain = compare(tref, tref_b)
    del tref_b
    print("  FLOOR hi-prec ref at gain %g vs %g: %s" % (K, K / 4, fmt(c_gain)))
    logic_tol = max(1e-3, 3 * c_gain["rel"])
    for mb in configs[1:]:
        acc = args.total // mb
        name = "accum %dx%d" % (acc, mb)
        g, loss, n, _ = one(ins, tgs, mb, name)
        c = compare(ref, g)
        print("  %s vs ref (both as trained, gain 1): %s" % (name, fmt(c)))
        print("      ratio to determinism floor: %.1fx; loss diff %.2e" % (
            c["rel"] / floor if floor > 0 else float("inf"), loss - loss_ref))
        c_t = compare(tref, g)
        del g
        print("  %s FP16 error (gain 1 vs hi-prec ref): %s" % (name, fmt(c_t)))
        tg, _, _, _ = one(ins, tgs, mb, "HI-PREC %s (gain %g)" % (name, K), gain=K)
        c_logic = compare(tref, tg)
        del tg
        print("  %s vs ref, BOTH hi-prec (accumulation logic): %s" % (name, fmt(c_logic)))
        check("%s: accumulation logic exact at high precision (finite, rel <= max(1e-3, 3x gain floor) = %.1e, "
              "cos >= 0.99999, norm ratio within 0.05%%)" % (name, logic_tol),
              c_logic["finite"] and c_logic["rel"] <= logic_tol and c_logic["cos"] >= 0.99999
              and abs(c_logic["norm_b"] / c_logic["norm_a"] - 1) <= 5e-4)
        # 2026-12-23: the slack was a fixed 1e-4. With --carry both errors sit at
        # or below the uncertainty of the hi-prec reference itself (gain floor,
        # 1.8e-3 on Large), so the slack is that floor, as in the absolute check below.
        check("%s: as trained, no further from the truth than the reference config "
              "(FP16 error <= 1.25x reference's + max(1e-4, gain floor); finite)" % name,
              c_t["finite"] and c_t["rel"] <= 1.25 * c_ref["rel"] + max(1e-4, c_gain["rel"]),
              "(%.3e vs %.3e, gain floor %.3e)" % (c_t["rel"], c_ref["rel"], c_gain["rel"]))
        # ABSOLUTE check (added 2026-12-22 after a review found the check
        # above passes the old loop when the reference config is itself
        # accumulated or equally degraded): accumulation must not cost FP16
        # precision. Each micro-batch is run alone at accum 1 (identical in
        # both loops: no 1/accum anywhere) against its own hi-prec gradient;
        # the accumulated gradient's error may not exceed the worst of them by
        # more than 25% plus the uncertainty of the hi-prec reference.
        singles = []
        for m in range(acc):
            sl = slice(m * mb, (m + 1) * mb)
            g1, _, _, _ = one(ins[sl], tgs[sl], mb, "single 1x%d (micro %d)" % (mb, m))
            t1, _, _, _ = one(ins[sl], tgs[sl], mb, "HI-PREC single 1x%d (micro %d)" % (mb, m), gain=K)
            c1 = compare(t1, g1)
            del g1, t1
            singles.append(c1["rel"])
        e1 = max(singles)
        abs_floor = max(1e-4, c_gain["rel"])
        bound = 1.25 * e1 + abs_floor
        print("  %s: FP16 error of each micro-batch alone at accum 1: %s (max %.3e) | accumulated %.3e = %.2fx max | "
              "bound %.3e" % (name, " ".join("%.3e" % x for x in singles), e1, c_t["rel"],
                              c_t["rel"] / e1 if e1 > 0 else float("inf"), bound))
        check("%s: as trained, accumulation costs no FP16 precision (error vs hi-prec <= 1.25x the worst single "
              "micro-batch at accum 1 + max(1e-4, gain floor); finite)" % name,
              c_t["finite"] and all(math.isfinite(x) for x in singles) and c_t["rel"] <= bound,
              "(%.3e vs bound %.3e)" % (c_t["rel"], bound))
    if args.single:
        # the recipe already proven by a long run: micro-batch alone, accum 1 (4x larger grad_logits)
        sb = args.single
        g1, _, _, _ = one(ins[:sb], tgs[:sb], sb, "single 1x%d" % sb)
        t1, _, _, _ = one(ins[:sb], tgs[:sb], sb, "HI-PREC single 1x%d (gain %g)" % (sb, K), gain=K)
        c1 = compare(t1, g1)
        del g1, t1
        print("  INFO FP16 error of B=%d accum 1 (gain 1 vs hi-prec): %s" % (sb, fmt(c1)))
        for gain in [float(x) for x in args.extra_gains.split(",") if x]:
            mb = configs[-1]
            gg, _, _, _ = one(ins, tgs, mb, "accum %dx%d at gain %g" % (args.total // mb, mb, gain), gain=gain)
            cg = compare(tref, gg)
            del gg
            print("  INFO accum %dx%d with grad_logits x%g: error vs hi-prec ref: %s" % (
                args.total // mb, mb, gain, fmt(cg)))
    gpu.matmul_grad_scaled = orig_mm


# --------------------------------------------------------------------------
# mode gain: does lifting the backward out of the FP16 underflow range remove
# the error? (root-cause test of the FP16 block-backward underflow)
# --------------------------------------------------------------------------

def mode_gain(args):
    from gpu_array import gpu, gpu_mem_info
    gpu_setup(args.fp16_cache)
    S = args.S
    mb = int(args.configs.split(",")[0])
    acc = args.total // mb
    K = args.ref_gain
    ks = [int(x) for x in args.ks.split(",")]
    print("== gain [loop=%s]: S=%d, %d x B=%d (%d tokens/update), fp16_cache=%s dropout=%g, reference = full gain %g" % (
        LOOP, S, acc, mb, args.total * S, args.fp16_cache, args.dropout, K))
    model, _cfg = build_model(args.size, S, args.dropout, args.ckpt)
    ins, tgs = read_seqs(args.total, S)
    dx_max = []
    orig_mm = gpu.matmul_grad_scaled

    def rec_mm(a, b, scale):
        out = orig_mm(a, b, scale)
        dx_max.append(float(np.abs(out.to_numpy(np.float32)).max()))
        return out
    gpu.matmul_grad_scaled = rec_mm

    def one(gain, body_only):
        zero_grads(model)
        del dx_max[:]
        probe = []
        accumulate(model, ins, tgs, mb, probe, gain, None, body_only)
        g = snapshot_grads(model)
        gmax = max(float(np.abs(x).max()) for x in g)        # x gain: what the FP32 buffers held
        for x in g:
            x /= np.float32(gain)
        return g, dict(gl_scaled_max=max(p["scaled_max"] for p in probe), dx_max=max(dx_max), grad_max=gmax,
                       flush=max(p["frac_flush"] for p in probe))

    tref, i_ref = one(K, False)
    tref2, _ = one(K / 4, False)
    c = compare(tref, tref2)
    del tref2
    print("  FLOOR reference full gain %g vs %g: %s" % (K, K / 4, fmt(c)))
    print("  reference: head-cast input max %.4f (FP16 limit 65504), LM-head dX max %.3e, max |param grad| x gain %.3e" % (
        i_ref["gl_scaled_max"], i_ref["dx_max"], i_ref["grad_max"]))
    check("reference finite", c["finite"])
    print("  k | gain | variant | rel-L2 error vs ref | cos | worst param rel (#) | head-cast max | head flush-to-0 | dX max (x gain) | max |grad| (x gain)")
    rows = {}
    for variant in ("full", "body"):
        for k in ks:
            if k == 0 and variant == "body":
                rows[(variant, 0)] = rows[("full", 0)]
                continue
            g, info = one(float(2 ** k), variant == "body")
            c = compare(tref, g)
            del g
            rows[(variant, k)] = c["rel"]
            print("  %2d | %6d | %s | %.3e | %.7f | %.3e (#%d) | %.4f | %.2f%% | %.3e | %.3e | finite %s" % (
                k, 2 ** k, variant, c["rel"], c["cos"], c["worst_rel"], c["worst_rel_param"],
                info["gl_scaled_max"], 100 * info["flush"], info["dx_max"], info["grad_max"], c["finite"]))
            check("k=%d %s: finite, head cast below FP16 limit" % (k, variant),
                  c["finite"] and info["gl_scaled_max"] <= 65504.0)
    free_gb, _ = gpu_mem_info()
    print("  SUMMARY error vs k: full %s | body-only %s | GPU free %.1f GB" % (
        " ".join("%d:%.2f%%" % (k, 100 * rows[("full", k)]) for k in ks),
        " ".join("%d:%.2f%%" % (k, 100 * rows[("body", k)]) for k in ks), free_gb))
    gpu.matmul_grad_scaled = orig_mm


# --------------------------------------------------------------------------
# mode update / skip helpers
# --------------------------------------------------------------------------

def reset_state(model, opt, params0):
    from gpu_array import GpuArray, gpu
    for (p, g), src in zip(model.parameters(), params0):
        tmp = GpuArray.from_numpy(src)
        p.copy_from(tmp)
        tmp.free()
        g.zero_()
    model.update_fp16_weights()
    model.end_grad_window()
    for m in opt.m:
        m.zero_()
    for v in opt.v:
        v.zero_()
    opt.t = 0
    gpu.sync()


def run_update(model, opt, ins, tgs, micro_B, step, lr, grad_skip, warmup_steps, guard=None, gain=1.0):
    """One trainer update: LR, accum micro-batches, guarded_optimizer_step, sync.
    gain != 1 is NOT the trainer: high-precision backward (grad_logits x gain),
    parameter gradients / gain in FP32 before the optimizer step."""
    from gpu_array import gpu
    from training.train_gpt2_gpu import guarded_optimizer_step
    opt.set_lr(lr)
    loss = accumulate(model, ins, tgs, micro_B, gain=gain, opt=opt)
    if gain != 1.0:
        for _p, g in opt.param_groups:
            gpu.scale(g, 1.0 / gain)
    grad_norm, skipped, nonfinite = guarded_optimizer_step(opt, step, grad_skip, warmup_steps)
    model.end_grad_window()
    gpu.sync()
    if guard is not None:
        guard.record(step, grad_norm, skipped, nonfinite)
    return loss, grad_norm, skipped


def rel_dist(a, b, base):
    """||a-b|| / ||a-base|| (distance relative to how far the run moved) and ||a-b||/||a||."""
    dd = mv = aa = 0.0
    for x, y, z in zip(a, b, base):
        x = x.astype(np.float64).ravel(); y = y.astype(np.float64).ravel(); z = z.astype(np.float64).ravel()
        dd += float(np.dot(x - y, x - y)); mv += float(np.dot(x - z, x - z)); aa += float(np.dot(x, x))
    return math.sqrt(dd / mv) if mv > 0 else float("nan"), math.sqrt(dd / aa)


def mode_update(args):
    from training.scheduler import CosineWarmupScheduler
    gpu_setup(args.fp16_cache)
    S, N, big = args.S, args.steps, args.total
    micro = [int(c) for c in args.configs.split(",")]
    print("== update [loop=%s]: %d optimizer steps, S=%d, big batch %d vs micro-batches %s, lr %g warm-up %d, dropout %g" % (
        LOOP, N, S, big, micro[1:], args.lr, args.warmup, args.dropout))
    model, _ = build_model(args.size, S, args.dropout, args.ckpt)
    opt = make_optimizer(model, args.lr)
    check_grad_buffers(model, opt)
    params0 = snapshot_params(model)
    ins, tgs = read_seqs(N * big, S)
    sched = CosineWarmupScheduler(base_lr=args.lr, warmup_steps=args.warmup, max_steps=N,
                                  min_lr=args.lr * 0.1)
    rp = random.Random(11)

    def run(micro_B, permute=False, gain=1.0):
        reset_state(model, opt, params0)
        losses, norms = [], []
        for step in range(1, N + 1):
            sl = slice((step - 1) * big, step * big)
            ri, rt = ins[sl], tgs[sl]
            if permute:
                order = list(range(big)); rp.shuffle(order)
                ri = [ri[i] for i in order]; rt = [rt[i] for i in order]
            loss, gn, _ = run_update(model, opt, ri, rt, micro_B, step, sched.get_lr(step), 0.0, args.warmup,
                                      gain=gain)
            losses.append(loss); norms.append(gn)
        return losses, norms, snapshot_params(model)

    la, na, wa = run(big)
    lb, nb, wb = run(big)
    lp, npm, wp = run(big, permute=True)
    d_same = rel_dist(wa, wb, params0)
    d_perm = rel_dist(wa, wp, params0)
    del wb, wp
    ml_same = max(abs(x - y) for x, y in zip(la, lb))
    ml_perm = max(abs(x - y) for x, y in zip(la, lp))
    print("  FLOOR same-vs-same : max |loss diff| %.3e | weight dist / movement %.3e, / ||W|| %.3e" % (ml_same, *d_same))
    print("  FLOOR permuted rows: max |loss diff| %.3e | weight dist / movement %.3e, / ||W|| %.3e" % (ml_perm, *d_perm))
    floor_l = max(ml_same, ml_perm)
    floor_w = max(d_same[0], d_perm[0])
    # High-precision runs (gain K). Adam turns a gradient entry that the FP16
    # backward flushed to exactly 0 into "no move" and a tiny non-zero one into
    # a full lr-sized move, so two as-trained runs with different FP16 error
    # (big batch vs new-loop accumulation) drift apart far faster than their
    # gradient difference suggests. The like-for-like logic check is therefore
    # made at high precision, and each as-trained run is placed against the
    # high-precision big batch.
    K = args.ref_gain
    _lh, _nh, wh = run(big, gain=K)
    _lh2, _nh2, wh2 = run(big, gain=K / 4)
    d_hfloor = rel_dist(wh, wh2, params0)
    del wh2
    d_big_true = rel_dist(wh, wa, params0)
    print("  FLOOR hi-prec big batch, gain %g vs %g: weight dist / movement %.3e, / ||W|| %.3e" % (K, K / 4, *d_hfloor))
    print("  big batch as trained vs hi-prec big batch: weight dist / movement %.3e, / ||W|| %.3e" % d_big_true)
    floor_h = max(floor_w, d_hfloor[0])
    for mb in micro[1:]:
        lc, nc, wc = run(mb)
        d = rel_dist(wa, wc, params0)
        d_true = rel_dist(wh, wc, params0)
        del wc
        ml = max(abs(x - y) for x, y in zip(la, lc))
        mn = max(abs(x / y - 1) for x, y in zip(na, nc))
        print("  accum %dx%d vs big  : max |loss diff| %.3e | weight dist / movement %.3e, / ||W|| %.3e | "
              "max grad-norm ratio dev %.3e" % (big // mb, mb, ml, d[0], d[1], mn))
        print("      step: loss big / accum / diff ; grad norm big / accum")
        for i in range(N):
            print("      %3d: %.5f / %.5f / %+.2e ; %.4f / %.4f" % (i + 1, la[i], lc[i], lc[i] - la[i], na[i], nc[i]))
        _l, _n, wch = run(mb, gain=K)
        d_logic = rel_dist(wh, wch, params0)
        del wch
        print("  accum %dx%d vs big, BOTH hi-prec (logic): weight dist / movement %.3e | accum as trained vs hi-prec big: "
              "%.3e (big batch as trained: %.3e)" % (big // mb, mb, d_logic[0], d_true[0], d_big_true[0]))
        if LOOP == "old":
            check("[old loop] accum %dx%d update == big batch within noise (loss diff <= max(3x floor, 2e-3); "
                  "weight dist/movement <= max(3x floor, 1e-2))" % (big // mb, mb),
                  all(math.isfinite(x) for x in lc) and ml <= max(3 * floor_l, 2e-3)
                  and d[0] <= max(3 * floor_w, 1e-2))
            continue
        check("accum %dx%d: losses finite, loss diff vs big batch <= max(3x floor, 2e-3)" % (big // mb, mb),
              all(math.isfinite(x) for x in lc) and ml <= max(3 * floor_l, 2e-3))
        # Tightened 2026-12-22: both runs are high precision, so the bound is
        # the hi-prec floor (gain K vs K/4), not the as-trained same-vs-same
        # floor (which gave 4.5e-2). Measured: 2.6e-3..2.7e-3, floor 3.9e-3.
        logic_tol = max(3 * d_hfloor[0], 5e-3)
        check("accum %dx%d: update logic == big batch at high precision (weight dist/movement <= "
              "max(3x hi-prec floor, 5e-3) = %.1e)" % (big // mb, mb, logic_tol),
              d_logic[0] <= logic_tol, "(%.3e)" % d_logic[0])
        check("accum %dx%d: as trained, no further from the hi-prec big batch than the big batch itself "
              "(<= 1.25x + floor)" % (big // mb, mb), d_true[0] <= 1.25 * d_big_true[0] + floor_h)


def mode_skip(args):
    from training.train_gpt2_gpu import GradSkipGuard
    gpu_setup(args.fp16_cache)
    S, mb, accum = args.S, 8, 2
    big = mb * accum
    print("== skip [loop=%s]: Small-size updates of %d x B=%d, forced skip at update 3 of 5 (threshold 1e-9; 1e9 elsewhere)" % (LOOP, accum, mb))
    model, _ = build_model(args.size, S, args.dropout, args.ckpt)
    opt = make_optimizer(model, args.lr)
    params0 = snapshot_params(model)
    ins, tgs = read_seqs(5 * big, S)
    data = [(ins[k * big:(k + 1) * big], tgs[k * big:(k + 1) * big]) for k in range(5)]
    BIG, TINY = 1e9, 1e-9

    def run(kind):
        """kind: 'skip' = 5 updates, #3 skipped by the guard; 'never' = update 3's
        data never seen; 'leak' = negative control, #3's gradients NOT zeroed."""
        reset_state(model, opt, params0)
        guard = GradSkipGuard(abort_after=200)
        info = {}
        for u in range(1, 6):
            di, dt = data[u - 1]
            if u == 3 and kind == "never":
                continue
            if u == 3 and kind == "leak":
                accumulate(model, di, dt, mb, opt=opt)
                continue
            if u == 3:
                w_before = snapshot_params(model)
                m_before = [m.to_numpy(np.float32) for m in opt.m]
                v_before = [v.to_numpy(np.float32) for v in opt.v]
                t_before = opt.t
            loss, gn, skipped = run_update(model, opt, di, dt, mb, u, args.lr,
                                           TINY if u == 3 else BIG, 0, guard)
            print("    [%s] update %d loss %.5f grad norm %.4f skipped %s | guard total %d consecutive %d" % (
                kind, u, loss, gn, skipped, guard.total, guard.consecutive))
            if u == 3:
                info["skipped"] = skipped
                info["grads_zero"] = all(float(np.abs(g).max()) == 0.0 for g in snapshot_grads(model))
                info["w_same"] = all(np.array_equal(a, b) for a, b in zip(w_before, snapshot_params(model)))
                info["mv_same"] = (all(np.array_equal(a, m.to_numpy(np.float32)) for a, m in zip(m_before, opt.m))
                                   and all(np.array_equal(a, v.to_numpy(np.float32)) for a, v in zip(v_before, opt.v)))
                info["t_same"] = opt.t == t_before
                info["guard_after"] = (guard.total, guard.consecutive)
                del w_before, m_before, v_before
        info["guard_end"] = (guard.total, guard.consecutive)
        info["t_end"] = opt.t
        return snapshot_params(model), info

    w_skip, i_skip = run("skip")
    w_never, i_never = run("never")
    w_never2, _ = run("never")
    w_leak, _ = run("leak")
    d_floor = rel_dist(w_never, w_never2, params0)
    d_skip = rel_dist(w_never, w_skip, params0)
    d_leak = rel_dist(w_never, w_leak, params0)
    print("  FLOOR never-vs-never        : weight dist / movement %.3e, / ||W|| %.3e" % d_floor)
    print("  skipped vs never-seen       : weight dist / movement %.3e, / ||W|| %.3e" % d_skip)
    print("  NEG. CONTROL leak vs never  : weight dist / movement %.3e, / ||W|| %.3e" % d_leak)
    print("  skip info: %s" % i_skip)
    check("forced skip happened at update 3", i_skip["skipped"] is True)
    check("accumulated gradients exactly zero after the skip", i_skip["grads_zero"])
    check("weights, m, v, t untouched by the skipped update",
          i_skip["w_same"] and i_skip["mv_same"] and i_skip["t_same"])
    check("skip counter counts updates, not micro-batches (total 1, consecutive 1 after; 1 / 0 at end; "
          "optimizer t = 4)", i_skip["guard_after"] == (1, 1) and i_skip["guard_end"] == (1, 0)
          and i_skip["t_end"] == 4, str((i_skip["guard_after"], i_skip["guard_end"], i_skip["t_end"])))
    check("later updates unaffected: skipped run == never-seen run within noise (<= max(3x floor, 1e-3))",
          d_skip[0] <= max(3 * d_floor[0], 1e-3))
    check("negative control is detected (leaked gradients move the weights > 10x the skip distance and > 1e-2)",
          d_leak[0] > 1e-2 and d_leak[0] > 10 * d_skip[0])


# --------------------------------------------------------------------------
# mode loader (CPU) and valgap
# --------------------------------------------------------------------------

def _loaders(S, B, seed):
    from data.streaming_dataset import create_streaming_dataloaders
    random.seed(seed)
    np.random.seed(seed)
    return create_streaming_dataloaders(TOKEN_FILE, seq_len=S, batch_size=B, chunk_size=500_000)


def _take(loader, n_batches):
    rows_i, rows_t = [], []
    for k, (bi, bt) in enumerate(loader):
        if k >= n_batches:
            break
        rows_i.extend(bi); rows_t.extend(bt)
    return rows_i, rows_t


def mode_loader(args):
    S = args.S
    print("== loader (CPU): seeded streaming loaders, S=%d, as the trainer builds them" % S)
    tr16, va16 = _loaders(S, 16, 1)
    a_i, _ = _take(tr16, 300)                 # 4,800 sequences: crosses chunk boundaries (1,952 per chunk)
    tr8, va8 = _loaders(S, 8, 1)
    b_i, _ = _take(tr8, 600)
    same_train = len(a_i) == len(b_i) and all(x == y for x, y in zip(a_i, b_i))
    print("  train: B=16 x 300 batches vs B=8 x 600 batches, same seed: identical sequence order = %s" % same_train)
    v16, _ = _take(va16, 20)
    v8, _ = _take(va8, 20)
    print("  val (trainer evaluates 20 batches): B=16 -> %d sequences, B=8 -> %d sequences; "
          "B=8 set == first half of B=16 set: %s" % (len(v16), len(v8), v8 == v16[:len(v8)]))
    tr8b, _ = _loaders(S, 8, 1)
    it = iter(tr8b)
    first = next(it)[0]
    for _ in range(39):
        next(it)
    again = next(iter(tr8b))[0]                # what a new process without re-seeding position would do
    random.seed(1)
    reseeded = next(iter(tr8b))[0]
    print("  resume: a fresh iter() restarts at chunk 0; with the same --seed the first batch equals the "
          "original run's first batch: %s (without re-seeding: %s)" % (reseeded == first, again == first))
    check("same seed => B=16 and B=8 x 2 see the same training sequences in the same order", same_train)
    check("validation sets differ: 160 sequences (B=8) vs 320 (B=16), first is a prefix of the second",
          len(v8) == 160 and len(v16) == 320 and v8 == v16[:160])
    check("iterator restarts from the start of the stream on a seeded restart", reseeded == first)


def evaluate(model, rows_i, rows_t, B):
    from training.train_gpt2_gpu import compute_loss_and_grad_gpu
    out = []
    for k in range(0, len(rows_i), B):
        bi, bt = rows_i[k:k + B], rows_t[k:k + B]
        logits = model.forward(_flat(bi), training=False, B=len(bi), S=len(bi[0]), doc_ids=None)
        loss, grad = compute_loss_and_grad_gpu(logits, _flat(bt))
        (logits._parent or logits).free()
        (grad._parent or grad).free()
        out.append(loss)
    return out


def mode_valgap(args):
    from training.scheduler import CosineWarmupScheduler
    gpu_setup(False)
    S, N = args.S, args.steps
    print("== valgap: %d updates, B=16 vs B=8 x accum 2, lr %g warm-up 50, dropout %g, seed 1, same init, "
          "trainer's seeded train loader; both evaluated on the SAME validation rows" % (N, args.lr, args.dropout))
    model, _ = build_model("small", S, args.dropout, None)
    opt = make_optimizer(model, args.lr)
    params0 = snapshot_params(model)
    _tr, va = _loaders(S, 16, 1)
    v_i, v_t = _take(va, 20)                   # 320 rows; rows 0..159 = the B=8 trainer's validation set
    sched = CosineWarmupScheduler(base_lr=args.lr, warmup_steps=50, max_steps=N, min_lr=args.lr * 0.1)
    table = {}
    for name, mb in (("B16", 16), ("8x2", 8)):
        reset_state(model, opt, params0)
        tr, _ = _loaders(S, mb, 1)             # re-seeds python/numpy RNG like --seed 1
        it = iter(tr)
        accum = 16 // mb
        for step in range(1, N + 1):
            ri, rt = [], []
            for _ in range(accum):
                bi, bt = next(it)
                ri.extend(bi); rt.extend(bt)
            run_update(model, opt, ri, rt, mb, step, sched.get_lr(step), 0.0, 50)
            if step % args.eval_every == 0:
                per = evaluate(model, v_i, v_t, 16)        # 20 batches of 16
                first160 = sum(per[:10]) / 10
                all320 = sum(per) / 20
                table[(name, step)] = (first160, all320)
    print("  step | B16: val160 val320 | 8x2: val160 val320 | same-set gap(8x2-B16) on 320 / on 160 | "
          "'as logged' gap = 8x2 val160 - B16 val320")
    worst_same = 0.0
    for step in range(args.eval_every, N + 1, args.eval_every):
        a160, a320 = table[("B16", step)]
        b160, b320 = table[("8x2", step)]
        worst_same = max(worst_same, abs(b320 - a320))
        print("  %4d | %.4f %.4f | %.4f %.4f | %+.4f / %+.4f | %+.4f  (val-set offset B16 model: %+.4f)" % (
            step, a160, a320, b160, b320, b320 - a320, b160 - a160, b160 - a320, a160 - a320))
    print("  largest same-set |gap| on 320 rows: %.4f" % worst_same)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["grad", "gain", "update", "skip", "valgap", "loader"])
    ap.add_argument("--loop", default="new", choices=["new", "old"],
                    help="new = the trainer's loop (1/accum on the parameter gradients, once); "
                         "old = pre-fix loop (1/accum on grad_logits), comparison only")
    ap.add_argument("--carry", action="store_true",
                    help="grad mode: as-trained runs use GPTGpu.carry_loss_scale (pow2 scale through the whole backward)")
    ap.add_argument("--ks", default="0,2,4,6,8", help="gain mode: exponents k of the 2^k gains")
    ap.add_argument("--size", default="small", choices=list(SIZES))
    ap.add_argument("--ckpt", default=None, help="load weights (and model config) from this .npz")
    ap.add_argument("--S", type=int, default=256)
    ap.add_argument("--total", type=int, default=16, help="sequences per update")
    ap.add_argument("--configs", default="16,8,4", help="micro-batch sizes; the first is the reference")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--fp16_cache", action="store_true")
    ap.add_argument("--no_optimizer", action="store_true", help="grad mode: do not allocate Adam m/v (Large VRAM)")
    ap.add_argument("--ref_gain", type=float, default=1024.0, help="grad mode: gain of the hi-prec reference")
    ap.add_argument("--single", type=int, default=0,
                    help="grad mode: also measure the FP16 error of this batch size alone at accum 1")
    ap.add_argument("--extra_gains", default="", help="grad mode with --single: e.g. 4 (info only)")
    ap.add_argument("--probe", action="store_true", help="grad mode: grad_logits / LM-head FP16 range checks")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--eval_every", type=int, default=100)
    args = ap.parse_args()
    global LOOP, CARRY
    LOOP = args.loop
    CARRY = args.carry
    {"grad": mode_grad, "gain": mode_gain, "update": mode_update, "skip": mode_skip,
     "valgap": mode_valgap, "loader": mode_loader}[args.mode](args)
    n_fail = _results.count(False)
    print("RESULT: %d checks, %d failed" % (len(_results), n_fail))
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
