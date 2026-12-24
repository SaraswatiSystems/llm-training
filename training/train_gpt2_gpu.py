"""
train_gpt2_gpu.py — Train GPT-2 with persistent GPU buffers.

All model weights, gradients, optimizer state, and activations stay on GPU.
Only loss values and checkpoint data transfer between CPU and GPU.

Features:
  - Binary .npz checkpoints (fast save/load for 86M+ params)
  - Resume from checkpoint with --resume
  - Streaming data support with --token_file for large datasets
  - Generation test after training

Usage (from the repository root):
  python training/train_gpt2_gpu.py
  python training/train_gpt2_gpu.py --max_iters 20 --log_interval 5   # quick test
  python training/train_gpt2_gpu.py --resume checkpoints/gpt2_gpu/best.npz
  python training/train_gpt2_gpu.py --token_file data/corpus.tokens   # streaming mode
"""

import argparse
import os
import sys
import time
import glob
import math
import array as _arr

sys.stdout.reconfigure(line_buffering=True)

import numpy as np  # only for generation + weight init, not training hot path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpu_array import GpuArray, gpu, gpu_mem_info, set_fp16_matmul
from model.gpt_gpu import GPTGpu
import model.gpt_gpu as gpt_gpu_mod
from model.save_load_gpu import (save_checkpoint, load_checkpoint,
                                 clean_stale_checkpoint_tmp, is_checkpoint_tmp)
from training.optimizer_gpu import AdamWGpu, FusedAdamWGpu, PipelinedAdamWGpu
from training.scheduler import CosineWarmupScheduler
from data.dataset import create_dataloaders
from tokenizer import BPETokenizer


def compute_loss_and_grad_gpu(logits_gpu, targets, n_valid=None):
    """Compute cross-entropy loss on GPU. Returns (loss_scalar, grad_logits_gpu).

    targets: flat array.array('i') or list[int] (training path, no numpy),
             or numpy array (generation/eval backward compat).
    n_valid: number of targets >= 0 when some are -1 (ignored, --pack_docs);
             None = no ignored targets.
    """
    B, S, V = logits_gpu.shape
    logits_2d = logits_gpu.reshape(B * S, V)

    if isinstance(targets, np.ndarray):
        targets_gpu = GpuArray.from_numpy_int32(targets.ravel().astype(np.int32))
    else:
        targets_gpu = GpuArray.from_flat_int32(targets)

    loss, grad_2d = gpu.cross_entropy(logits_2d, targets_gpu, n_valid=n_valid)
    targets_gpu.free()
    grad = grad_2d.reshape(B, S, V)
    return loss, grad


def clip_gradients_gpu(model, max_norm):
    """Clip gradient norms on GPU."""
    total_norm_sq = 0.0
    for param, grad in model.parameters():
        total_norm_sq += gpu.sum_squares(grad)
    total_norm = math.sqrt(total_norm_sq)
    if total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-6)
        for param, grad in model.parameters():
            gpu.scale(grad, scale)
    return total_norm


def load_all_text(data_dir):
    """Load and concatenate all .txt files in the datasets directory."""
    text_files = sorted(glob.glob(os.path.join(data_dir, "*.txt")))
    priority = ["wikitext-2.txt", "conv_train.txt"]
    texts = []
    used = set()

    for name in priority:
        path = os.path.join(data_dir, name)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                texts.append(f.read())
            used.add(path)
            print(f"  Loaded {name} ({os.path.getsize(path) / 1e6:.1f} MB)")

    for path in text_files:
        if path not in used and "_test" not in path and "_val" not in path:
            size = os.path.getsize(path) / 1e6
            if size > 0.1:
                with open(path, "r", encoding="utf-8") as f:
                    texts.append(f.read())
                print(f"  Loaded {os.path.basename(path)} ({size:.1f} MB)")

    return "\n\n".join(texts)


def generate_text_gpu(model, tokenizer, prompt, max_tokens=50, temperature=0.8):
    """Generate text using the GPU model."""
    token_ids = tokenizer.encode(prompt)
    if not token_ids:
        token_ids = [0]

    for _ in range(max_tokens):
        # Use last max_seq_len tokens
        context = token_ids[-model.max_seq_len:]
        input_np = np.array([context], dtype=np.int64)

        logits = model.forward(input_np, training=False)
        # Get logits for the last position
        last_logits = logits.to_numpy(np.float32)[0, -1, :]  # (V,)
        logits.free()

        # Temperature sampling
        last_logits /= temperature
        last_logits -= last_logits.max()
        probs = np.exp(last_logits) / np.exp(last_logits).sum()

        next_token = np.random.choice(len(probs), p=probs)
        token_ids.append(int(next_token))

    return tokenizer.decode(token_ids)


# ---------------------------------------------------------------------------
# Trainer guards (2026-12-17). Pure helpers: no GPU, no module-level state.
# tests/test_trainer_guards.py extracts them from this file by name (ast), so
# keep each one self-contained (imports inside the function body).
# ---------------------------------------------------------------------------

class GradSkipGuard:
    """Counts optimizer steps skipped by --grad_skip and detects the trap where
    every step is skipped (a Large run, 2026-12-17: 3,000+ consecutive skips, the
    run silently stopped learning).

    record() returns True when `abort_after` consecutive steps were skipped
    (abort_after <= 0 disables the abort; the counters still run).

    A step with a non-finite grad norm is recorded as skipped too (see
    guarded_optimizer_step). Any finite APPLIED step resets `consecutive`: the
    run is learning again. So NaN on every 3rd step never aborts; it shows in
    `total` / `nonfinite` on the log line instead. `poisoned_at` is the first
    step whose non-finite update could not be withheld (weights corrupted):
    record() then returns True at once, even with abort_after 0.
    """

    def __init__(self, abort_after=200, history=8):
        self.abort_after = int(abort_after)
        self.history = int(history)
        self.consecutive = 0      # skipped steps in the current unbroken run
        self.total = 0            # skipped steps since this process started
        self.first_of_run = None  # step at which the current run of skips began
        self.recent_norms = []    # last `history` (step, grad_norm) of skipped steps
        self.nonfinite = 0        # skipped steps whose grad norm was NaN/Inf
        self.poisoned_at = None   # first step where a non-finite update was APPLIED

    def record(self, step, grad_norm, skipped, applied_nonfinite=False):
        if applied_nonfinite and self.poisoned_at is None:
            self.poisoned_at = step
        if not skipped:
            self.consecutive = 0
            self.first_of_run = None
            return False
        if self.consecutive == 0:
            self.first_of_run = step
        self.consecutive += 1
        self.total += 1
        if grad_norm != grad_norm or grad_norm in (float("inf"), float("-inf")):
            self.nonfinite += 1
        self.recent_norms.append((step, float(grad_norm)))
        if len(self.recent_norms) > self.history:
            self.recent_norms.pop(0)
        if self.poisoned_at is not None:
            return True   # weights already corrupted: abort now, whatever abort_after is
        return self.abort_after > 0 and self.consecutive >= self.abort_after

    def abort_message(self, step, threshold):
        norms = ", ".join(f"{s}:{n:.2f}" for s, n in self.recent_norms)
        return (
            f"  [GradSkip ABORT] Step {step}: {self.consecutive} consecutive optimizer steps "
            f"skipped (steps {self.first_of_run}..{step}; grad norm > --grad_skip {threshold:g} "
            f"or non-finite every time; limit --grad_skip_abort {self.abort_after}). "
            f"{self.total} steps skipped in total this process ({self.nonfinite} non-finite). "
            f"Last grad norms (step:norm): {norms}. "
            + (f"No parameter has changed since step {self.first_of_run - 1}; the run is not learning."
               if self.poisoned_at is None else
               f"A non-finite update was APPLIED at step {self.poisoned_at} (that path has no "
               f"grad norm before the update): the weights are corrupted.")
        )


def guarded_optimizer_step(optimizer, step, grad_skip, warmup_steps):
    """The optimizer step of the training loop. Returns
    (grad_norm, skipped, applied_nonfinite).

    --grad_skip > 0 after warm-up: the norm is read BEFORE the update
    (compute_grad_norm, a blocking D2H read). If it exceeds grad_skip or is
    NaN/Inf, the gradients are zeroed and nothing else changes (skipped).

    Every other path (grad_skip 0, or warm-up): the only norm is the one the
    fused step returns, and by then the update is already applied. No extra
    norm pass is added there (it would cost a kernel pass + a sync per step on
    the default path). A non-finite norm is therefore reported with
    applied_nonfinite=True: the weights are already corrupted, and the guard
    aborts the run on that same step, before any checkpoint can be written.
    """
    import math
    if grad_skip > 0.0 and step > warmup_steps:
        grad_norm = optimizer.compute_grad_norm()
        if grad_norm > grad_skip or not math.isfinite(grad_norm):
            optimizer.zero_grads()
            return grad_norm, True, False
    # Fused: grad clip + AdamW update + zero_grad + FP16 cast (2 kernel launches)
    grad_norm = optimizer.step()
    if math.isfinite(grad_norm):
        return grad_norm, False, False
    return grad_norm, True, True


def scale_accumulated_grads(optimizer, accum_steps):
    """--accum_steps N > 1: turn the summed micro-batch gradients into their
    mean, once per update, before the norm / skip check / clip / step.

    The 1/N used to be applied to grad_logits before each backward. The
    LM-head's pow2 cast scale is divided out again at the head's dX, so the
    whole block backward then ran its FP16 casts on a gradient N times
    smaller and its tail flushed to zero (Large S=1024 4 x B=2: about 7.6%
    gradient error vs 1.8% at accum 1).
    Now every micro-batch backward is exactly an accum-1 backward and the 1/N
    is applied here, in FP32, to the buffers the optimizer reads
    (optimizer.param_groups: the list its gradient pointers were built from,
    so each parameter gradient -- embeddings incl. the tied LM-head weight,
    blocks, final norm, LM-head bias -- is scaled exactly once).
    Never called with accum_steps == 1."""
    inv = 1.0 / accum_steps
    for _p, g in optimizer.param_groups:
        gpu.scale(g, inv)


def should_save_periodic(step, save_interval):
    """True when a periodic step_<N>.npz is due. Depends on save_interval only:
    the old condition also required `step % eval_interval != 0`, which is never
    true when save_interval is a multiple of eval_interval."""
    return save_interval > 0 and step % save_interval == 0


def read_checkpoint_best_val(path):
    """best_val_loss stored in a checkpoint, or None if the file is missing or
    has no such field (every checkpoint written before 2026-12-17). Reads the
    zip directory and one 8-byte member only, never the weights."""
    import os
    import numpy as np
    if not path.endswith('.npz'):
        path = path + '.npz'
    if not os.path.exists(path):
        return None
    with np.load(path, allow_pickle=False) as data:
        if 'best_val_loss' not in data.files:
            return None
        return float(data['best_val_loss'].reshape(-1)[0])


def write_checkpoint_best_val(path, best_val_loss):
    """Append best_val_loss to an .npz written by save_checkpoint (the field is
    one extra zip member, ignored by every loader that looks up
    param_*/optimizer_* by name).

    The append is in place and NOT atomic: a kill inside it leaves `path`
    unreadable. The trainer therefore only calls it on the temp file of an
    atomic save (save_checkpoint(post_write=...)), never on a final name."""
    import zipfile
    import numpy as np
    if not path.endswith('.npz'):
        path = path + '.npz'
    with zipfile.ZipFile(path, mode='a', allowZip64=True) as zf:
        if 'best_val_loss.npy' in zf.namelist():
            raise ValueError(f"{path} already has a best_val_loss field")
        with zf.open('best_val_loss.npy', 'w', force_zip64=True) as f:
            np.lib.format.write_array(f, np.array([best_val_loss], dtype=np.float64),
                                      allow_pickle=False)


def resolve_best_on_resume(resume_path, checkpoint_dir, start_step):
    """Decide, for a --resume run, the starting best_val_loss and the file that
    new best checkpoints go to. Returns (best_val_loss, best_path, messages).

    Rule: an existing best.npz is only ever replaced by a checkpoint that beats
    a best_val_loss we actually know for it.
      - The resumed checkpoint's best_val_loss (if stored) and the one stored in
        <checkpoint_dir>/best.npz (if stored) are combined with min().
      - If <checkpoint_dir>/best.npz exists but stores no best_val_loss (written
        before 2026-12-17), its quality is unknown: it is left untouched and new
        bests go to best_resume_step<start_step>.npz instead.
      - A checkpoint without the field resumes with best_val_loss = +inf.
    """
    import os
    msgs = []
    best_path = os.path.join(checkpoint_dir, "best.npz")
    resumed = read_checkpoint_best_val(resume_path)
    best = float("inf") if resumed is None else resumed
    if resumed is None:
        msgs.append(f"  Resume: {resume_path} stores no best_val_loss (written before "
                    f"2026-12-17); starting from +inf")
    else:
        msgs.append(f"  Resume: best_val_loss {resumed:.4f} restored from {resume_path}")

    n = 1
    while os.path.exists(best_path):
        existing = read_checkpoint_best_val(best_path)
        if existing is not None:
            if existing < best:
                msgs.append(f"  Resume: existing {best_path} has best_val_loss {existing:.4f}; "
                            f"using it as the value to beat")
                best = existing
            break
        # Exists, value unknown: never overwrite it.
        protected = best_path
        suffix = "" if n == 1 else f"_{n}"
        best_path = os.path.join(checkpoint_dir, f"best_resume_step{start_step}{suffix}.npz")
        n += 1
        msgs.append(f"  Resume: WARNING {protected} exists and stores no best_val_loss, so it "
                    f"cannot be compared; it will NOT be overwritten. New best checkpoints "
                    f"of this run go to {best_path}")
    return best, best_path, msgs


def check_fresh_run_dir(checkpoint_dir, resume, overwrite):
    """Guard for a run WITHOUT --resume: it would write best.npz at its first
    improving eval, step_<N>.npz every save_interval and final.npz at the end,
    silently replacing files of an earlier run in the same directory.
    Returns (ok, messages); ok False means the trainer must not start.

      - --resume given: not this function's business (resolve_best_on_resume
        decides what happens to best.npz); always ok, no messages.
      - best.npz, final.npz or any step_<N>.npz present: refuse, unless
        `overwrite` (--overwrite_checkpoints), which turns it into a warning.
      - best_resume_step*.npz / abort_step_*.npz present: warning only (a fresh
        run does not write the former; the latter only on an abort at that step).
    """
    import os
    import re
    if resume:
        return True, []
    try:
        names = sorted(os.listdir(checkpoint_dir))
    except (FileNotFoundError, NotADirectoryError):
        return True, []
    clobber = [n for n in names
               if n in ("best.npz", "final.npz") or re.fullmatch(r"step_\d+\.npz", n)]
    other = [n for n in names
             if re.fullmatch(r"(best_resume_step\d+(_\d+)?|abort_step_\d+)\.npz", n)]

    def _show(lst):
        return ", ".join(lst[:6]) + (f", ... ({len(lst)} files)" if len(lst) > 6 else "")

    msgs = []
    if other:
        msgs.append(f"  WARNING: {checkpoint_dir} holds checkpoints of an earlier run that this "
                    f"run does not replace but will sit next to: {_show(other)}")
    if not clobber:
        return True, msgs
    if overwrite:
        msgs.append(f"  WARNING: --overwrite_checkpoints: this fresh run will overwrite "
                    f"checkpoints of an earlier run in {checkpoint_dir}: {_show(clobber)} "
                    f"(same-named files are replaced as they are written; the others stay, "
                    f"mixed with this run's)")
        return True, msgs
    msgs.append(f"ERROR: {checkpoint_dir} already contains checkpoints of an earlier run: "
                f"{_show(clobber)}.\n"
                f"  A run without --resume would overwrite them (best.npz at its first eval).\n"
                f"  Use a new --checkpoint_dir (copy tokenizer.json into it), continue the old "
                f"run with --resume <file>,\n"
                f"  or pass --overwrite_checkpoints to replace them on purpose.")
    return False, msgs


def main():
    parser = argparse.ArgumentParser(description="Train GPT-2 — Persistent GPU Buffers")

    # GPT-2 Small defaults
    parser.add_argument("--vocab_size", type=int, default=8192)
    parser.add_argument("--d_model", type=int, default=768)
    parser.add_argument("--n_heads", type=int, default=12)
    parser.add_argument("--n_layers", type=int, default=12)
    parser.add_argument("--max_seq_len", type=int, default=256)

    # Training
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_iters", type=int, default=500)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--warmup_steps", type=int, default=50)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--grad_skip", type=float, default=0.0,
                        help="Skip optimizer step when grad norm exceeds this threshold (0=disabled). "
                             "Prevents gradient explosion without updating parameters or optimizer state. "
                             "Recommended: 10.0 for large models like GPT-2 Medium/Large.")
    parser.add_argument("--grad_skip_abort", type=int, default=200,
                        help="Abort (checkpoint to abort_step_<N>.npz, exit code 3) after this many "
                             "CONSECUTIVE steps skipped by --grad_skip: the run has stopped learning "
                             "(0=never abort). No effect without --grad_skip.")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--accum_steps", type=int, default=1,
                        help="Gradient accumulation steps (effective batch = batch_size * accum_steps)")
    parser.add_argument("--recompute", action="store_true",
                        help="Activation recomputation: don't cache FFN activations, recompute in backward "
                             "(less VRAM, about 15-20%% slower)")
    parser.add_argument("--fp16_mv", action="store_true",
                        help="FP16 optimizer states (m, v in half precision). UNSAFE: v underflows and "
                             "training can diverge. Kept only to reproduce that result; use --bf16_mv.")
    parser.add_argument("--bf16_mv", action="store_true",
                        help="BF16 optimizer states with stochastic rounding. Saves ~50%% optimizer "
                             "VRAM. Verified on Small and Medium; not yet measured on Large.")
    parser.add_argument("--fp16_cache", action="store_true",
                        help="Cache activations in FP16 (halves activation VRAM, enables larger batches).")

    # Logging & checkpointing
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--eval_interval", type=int, default=50)
    parser.add_argument("--save_interval", type=int, default=100)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints/gpt2_gpu")
    parser.add_argument("--data_dir", type=str, default="data")

    # Resume & streaming
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to .npz checkpoint to resume from")
    parser.add_argument("--overwrite_checkpoints", action="store_true",
                        help="Allow a run WITHOUT --resume to start in a --checkpoint_dir that "
                             "already holds best.npz / final.npz / step_<N>.npz (they get "
                             "overwritten). Without it such a run refuses to start (exit 2). "
                             "No effect with --resume.")
    parser.add_argument("--token_file", type=str, default=None,
                        help="Binary .tokens file for streaming data (large datasets)")
    parser.add_argument("--pack_docs", action="store_true",
                        help="Opt-in document packing for --token_file training data "
                             "(DocPackedStreamingDataLoader: EOS kept, several documents per "
                             "sequence, per-document attention via doc_ids). Validation stays "
                             "unpacked. Off by default; without it data loading is unchanged.")
    parser.add_argument("--pack_shuffle_batches", type=int, default=64,
                        help="--pack_docs only: packed rows are shuffled across a pool of this "
                             "many batches, so that a batch does not hold consecutive rows of the "
                             "same few documents (pool memory about 20 bytes x batches x "
                             "batch_size x max_seq_len; 21 MB at 64 x 16 x 1024). 0 or 1 = the "
                             "contiguous batches of 1.1.1 and earlier. The order is a function of "
                             "--seed, this value and --batch_size. --resume does not continue the "
                             "packed stream: it restarts at the start of the training split (same "
                             "order as the first run when --seed is the same), and "
                             "--data_skip_tokens stays refused with --pack_docs.")
    parser.add_argument("--carry_grad_scale", action="store_true",
                        help="Keep the power-of-two gradient scale through the whole FP16 backward and divide "
                             "it out in the optimizer. Removes FP16 gradient underflow in the blocks (Large "
                             "S=1024 B=4: gradient error 4.3%% -> 0.1%%) at about 0.6-1.0%% step time. Off by "
                             "default (2026-12-23) until Medium/Large runs have been compared with it.")
    parser.add_argument("--head_only_grad_scale", action="store_true",
                        help="The default gradient path, named explicitly: the scale is divided out at the "
                             "LM head. Cannot be combined with --carry_grad_scale.")
    parser.add_argument("--data_skip_tokens", type=int, default=0,
                        help="Start the --token_file TRAINING stream this many tokens into the "
                             "training split (e.g. on --resume, to continue on tokens the earlier "
                             "run did not read). Rounded DOWN to the loader's 500,000-token chunk; "
                             "the effective value is printed. Validation is unaffected; after the "
                             "end of the split the stream wraps to its start. Unpacked loader "
                             "only (refused with --pack_docs or an EOS-separated token file). "
                             "Default 0 = unchanged.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Seed python/numpy RNGs (weight init + loader shuffle) so two runs "
                             "see identical data order. Needed to compare optimizer variants.")

    args = parser.parse_args()

    # The flash-attention kernel is written for 64-dimensional heads. Any other head
    # size produces NaN losses, so refuse it here instead of training on garbage.
    if args.d_model % args.n_heads != 0 or args.d_model // args.n_heads != 64:
        sys.exit(f"ERROR: d_model / n_heads must be exactly 64 (got {args.d_model} / {args.n_heads}). "
                 f"For example: --d_model 256 --n_heads 4, or --d_model 768 --n_heads 12.")

    if args.pack_shuffle_batches < 0:
        print(f"ERROR: --pack_shuffle_batches {args.pack_shuffle_batches} is negative.")
        sys.exit(2)
    if args.pack_docs and not args.token_file:
        print("ERROR: --pack_docs needs --token_file.")
        sys.exit(2)

    if args.carry_grad_scale and args.head_only_grad_scale:
        print("ERROR: --carry_grad_scale and --head_only_grad_scale are mutually exclusive.")
        sys.exit(2)
    if args.data_skip_tokens < 0:
        print(f"ERROR: --data_skip_tokens {args.data_skip_tokens} is negative.")
        sys.exit(2)
    if args.data_skip_tokens and not args.token_file:
        print("ERROR: --data_skip_tokens needs --token_file.")
        sys.exit(2)
    if args.data_skip_tokens and args.pack_docs:
        print("ERROR: --data_skip_tokens is not supported with --pack_docs.")
        sys.exit(2)

    # Input checks, before the checkpoint directory is touched or any data is loaded.
    if args.token_file:
        if not os.path.isfile(args.token_file):
            print(f"ERROR: --token_file {args.token_file} does not exist or is not a file.")
            sys.exit(2)
        if os.path.getsize(args.token_file) <= 8:
            print(f"ERROR: --token_file {args.token_file} holds no tokens "
                  f"(expected an 8-byte header followed by uint32 tokens).")
            sys.exit(2)
    else:
        if not os.path.isdir(args.data_dir):
            print(f"ERROR: --data_dir {args.data_dir} does not exist or is not a directory.")
            sys.exit(2)
        if not glob.glob(os.path.join(args.data_dir, "*.txt")):
            print(f"ERROR: --data_dir {args.data_dir} holds no .txt files; "
                  f"put training text there or pass --token_file.")
            sys.exit(2)

    # Checkpoint-directory guards, before any data is loaded or the model is built.
    if args.resume and is_checkpoint_tmp(args.resume):
        print(f"ERROR: --resume {args.resume} is the temp file of an interrupted checkpoint "
              f"save, not a checkpoint.")
        sys.exit(2)
    _fresh_ok, _fresh_msgs = check_fresh_run_dir(args.checkpoint_dir, args.resume,
                                                 args.overwrite_checkpoints)
    for _m in _fresh_msgs:
        print(_m)
    if not _fresh_ok:
        sys.exit(2)
    # Temp files of a save that was killed (never checkpoints): removed, with a log line.
    for _m in clean_stale_checkpoint_tmp(args.checkpoint_dir):
        print(_m)

    if args.seed is not None:
        import random as _random
        _random.seed(args.seed)
        np.random.seed(args.seed)

    free_gb, total_gb = gpu_mem_info()
    print("=" * 60)
    print("  GPT-2 Training — Persistent GPU Buffers")
    print("=" * 60)
    print(f"  GPU memory: {free_gb:.1f} GB free / {total_gb:.1f} GB total")
    print()

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # --- Load data ---
    use_packing = False
    data_skip_chunk = 0
    first_pass_loader = None    # --data_skip_tokens: loader for the first pass only
    if args.token_file:
        # Streaming mode for large datasets
        # Check if token file has EOS separators (supports packing)
        from data.streaming_dataset import (create_streaming_dataloaders,
                                             create_packed_streaming_dataloaders,
                                             read_token_file_header)
        print(f"Streaming mode: {args.token_file}")

        # Auto-detect EOS separators: read first chunk and check for EOS tokens
        import array as _detect_arr, struct as _detect_struct
        _total = read_token_file_header(args.token_file)
        _check_n = min(10000, _total)
        with open(args.token_file, "rb") as _f:
            _f.seek(8)
            _check_data = _detect_arr.array('I')
            _check_data.frombytes(_f.read(_check_n * 4))
        _eos_count = sum(1 for t in _check_data if t == 3)
        use_packing = _eos_count > 5  # Has EOS separators → use packing

        if args.pack_docs:
            from data.streaming_dataset import create_doc_packed_streaming_dataloaders
            train_loader, val_loader = create_doc_packed_streaming_dataloaders(
                args.token_file, seq_len=args.max_seq_len,
                batch_size=args.batch_size, chunk_size=500_000, seed=args.seed,
                shuffle_batches=args.pack_shuffle_batches,
                model_inputs=True
            )
            use_packing = True
            print("  Sequence packing: ENABLED by --pack_docs (document packing, EOS kept; "
                  "validation unpacked)")
            print(f"  Packed row shuffle: pool of {args.pack_shuffle_batches} batches "
                  f"(--pack_shuffle_batches; 0 or 1 = contiguous batches)")
        elif use_packing:
            if args.data_skip_tokens:
                print("ERROR: --data_skip_tokens is not supported with sequence packing "
                      "(this token file has EOS separators).")
                sys.exit(2)
            train_loader, val_loader = create_packed_streaming_dataloaders(
                args.token_file, seq_len=args.max_seq_len,
                batch_size=args.batch_size, chunk_size=500_000
            )
            print(f"  Sequence packing: ENABLED (detected {_eos_count} EOS in first {_check_n} tokens)")
        else:
            train_loader, val_loader = create_streaming_dataloaders(
                args.token_file, seq_len=args.max_seq_len,
                batch_size=args.batch_size, chunk_size=500_000
            )
            print(f"  Sequence packing: disabled (no EOS separators)")
            if args.data_skip_tokens:
                from data.streaming_dataset import resolve_data_skip
                try:
                    data_skip_chunk, _skip_eff, _skip_batches = resolve_data_skip(
                        train_loader, args.data_skip_tokens)
                except ValueError as _e:
                    print(f"ERROR: {_e}")
                    sys.exit(2)
                print(f"  Data skip: --data_skip_tokens {args.data_skip_tokens} -> training stream "
                      f"starts at chunk {data_skip_chunk}, token {_skip_eff} of the training split "
                      f"(rounded down to the {train_loader.dataset.chunk_size}-token chunk; "
                      f"{_skip_batches} batches skipped; wraps to chunk 0 at the end of the split)")
        print(f"  Train batches: ~{len(train_loader)}")
        if data_skip_chunk:
            # "Train batches" above is a full pass; the first pass is shorter by the skip.
            from data.streaming_dataset import skipped_stream_loader
            first_pass_loader = skipped_stream_loader(train_loader, data_skip_chunk)
            print(f"  First pass:    ~{len(first_pass_loader)} batches (after the data skip)")
        print(f"  Val batches:   ~{len(val_loader)}")
    else:
        # In-memory mode
        print("Loading training data...")
        text = load_all_text(args.data_dir)
        if not text.strip():
            print(f"ERROR: no training text was loaded from --data_dir {args.data_dir} "
                  f"(.txt files under 0.1 MB and names containing _test or _val are skipped).")
            sys.exit(2)
        print(f"  Total text: {len(text):,} characters ({len(text)/1e6:.1f} MB)")

    # --- Train tokenizer ---
    tok_path = os.path.join(args.checkpoint_dir, "tokenizer.json")
    tokenizer = BPETokenizer()

    if os.path.exists(tok_path):
        print(f"\nLoading existing tokenizer from {tok_path}")
        tokenizer.load(tok_path)
        actual_vocab_size = len(tokenizer)
        print(f"  Vocab size: {actual_vocab_size}")
    else:
        if args.token_file:
            raise ValueError(f"Tokenizer not found at {tok_path}. "
                             "Train a tokenizer first before using streaming mode.")
        print(f"\nTraining BPE tokenizer (vocab_size={args.vocab_size})...")
        t0 = time.time()
        tokenizer.train(text, vocab_size=args.vocab_size)
        actual_vocab_size = len(tokenizer)
        print(f"  Done in {time.time()-t0:.1f}s, vocab size: {actual_vocab_size}")
        tokenizer.save(tok_path)
        print(f"  Saved to {tok_path}")

    # --- Tokenize (in-memory mode only) ---
    if not args.token_file:
        print("\nTokenizing corpus...")
        t0 = time.time()
        token_ids = tokenizer.encode(text)
        print(f"  {len(token_ids):,} tokens in {time.time()-t0:.1f}s")
        print(f"  Compression ratio: {len(text)/len(token_ids):.1f} chars/token")

        print("\nCreating data loaders...")
        train_loader, val_loader = create_dataloaders(
            token_ids, seq_len=args.max_seq_len, batch_size=args.batch_size
        )
        print(f"  Train batches: {len(train_loader)}")
        print(f"  Val batches:   {len(val_loader)}")

    # --- Build model on GPU ---
    config = {
        'vocab_size': actual_vocab_size,
        'd_model': args.d_model,
        'n_heads': args.n_heads,
        'n_layers': args.n_layers,
        'd_ff': args.d_model * 4,
        'max_seq_len': args.max_seq_len,
        'dropout': args.dropout,
        'recompute': args.recompute,
    }

    print(f"\nBuilding GPT-2 model on GPU...")
    t0 = time.time()
    model = GPTGpu.from_config(config)
    build_time = time.time() - t0

    total_params = model.count_parameters()
    print(f"  Total parameters: {total_params:,} ({total_params/1e6:.1f}M)")
    print(f"  Config: d_model={args.d_model}, n_heads={args.n_heads}, "
          f"n_layers={args.n_layers}, d_ff={args.d_model*4}, "
          f"seq_len={args.max_seq_len}")
    print(f"  Model built in {build_time:.1f}s")

    # Memory estimate (float32 on GPU)
    param_mem = total_params * 4 / (1024**3)  # float32
    print(f"  GPU memory: ~{param_mem*3:.1f} GB (weights + grads + optimizer)")

    free_gb, _ = gpu_mem_info()
    print(f"  GPU memory after model: {free_gb:.1f} GB free")

    # --- Enable GPU optimizations ---
    gpu.create_stream()          # Route all kernels through CUDA stream
    set_fp16_matmul(True)        # FP16 tensor-core matmuls
    gpt_gpu_mod.USE_CUBLAS_ATTENTION = False  # WMMA flash attention (tensor cores + SRAM-resident)
    gpt_gpu_mod.USE_FP16_ACTIVATIONS = True  # FP16 LN output → skip cast in matmul
    # Keep the pow2 gradient scale through the whole FP16 backward (see GPTGpu.carry_loss_scale).
    model.carry_loss_scale = bool(args.carry_grad_scale)
    if args.fp16_cache:
        gpt_gpu_mod.FP16_CACHE = True  # Cache activations in FP16 (halves activation VRAM)
    #gpu.enable_autotune()        # cuBLASLt algorithm autotuning (bench top algos per shape)
    print(f"  Optimizations: CUDA stream + FP16 matmul + WMMA flash attention + FP16 activations + fused optimizer")

    # --- Optimizer & scheduler ---
    optimizer = FusedAdamWGpu(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        max_norm=args.grad_clip,
        fp16_weights=model.fp16_weight_map(),
        # FP16 momentum (--fp16_mv) saves 2.8GB VRAM but is UNSAFE: v = (1-b2)*g^2 ~ 1e-11
        # underflows FP16 to 0, so the update becomes lr*m/eps and training diverges
        # (verified 2026-09-15: tiny model loss 1445 -> 3556 with FP16 m/v; learns fine in FP32).
        # Use --bf16_mv instead: BF16 keeps FP32's exponent range and the kernel
        # stochastically rounds the m/v stores, so v still decays (docs/optimisation.md, section 5b).
        fp16_mv=args.fp16_mv,
        bf16_mv=args.bf16_mv,
    )

    if args.fp16_mv:
        print("  WARNING: --fp16_mv FP16 moment buffers underflow and can diverge training (see docs/optimisation.md, section 5b)")
    if args.bf16_mv:
        print("  BF16 optimizer moments (stochastic rounding) — ~50% less optimizer VRAM")

    # --- Resume from checkpoint ---
    start_step = 0
    if args.resume:
        print(f"\nResuming from {args.resume}...")
        t0 = time.time()
        meta = load_checkpoint(model, args.resume, optimizer=optimizer)
        start_step = meta.get('step', 0)
        print(f"  Resumed at step {start_step} in {time.time()-t0:.1f}s")
        if 'config' in meta:
            print(f"  Checkpoint config: {meta['config']}")

    scheduler = CosineWarmupScheduler(
        base_lr=args.learning_rate,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_iters,
        min_lr=args.learning_rate * 0.1,
    )

    free_gb, _ = gpu_mem_info()
    print(f"  GPU memory after optimizer: {free_gb:.1f} GB free")

    # --- Training loop ---
    total_steps = args.max_iters
    remaining = total_steps - start_step
    print(f"\nStarting training for {remaining} steps (steps {start_step+1} to {total_steps})...")
    print(f"  All weights and activations on GPU — no per-op transfers")
    print()

    start_time = time.time()
    best_val_loss = float("inf")
    train_iter_fn = iter(train_loader)
    if first_pass_loader is not None:
        # First pass starts data_skip_chunk chunks in; the wrap-around below uses train_loader.
        train_iter_fn = iter(first_pass_loader)
    tokens_processed = 0
    recent_losses = []

    best_path = os.path.join(args.checkpoint_dir, "best.npz")
    final_path = os.path.join(args.checkpoint_dir, "final.npz")

    # --resume used to restart best_val_loss at +inf, so the first eval after a
    # resume overwrote best.npz even when it was worse. See resolve_best_on_resume.
    if args.resume:
        best_val_loss, best_path, _msgs = resolve_best_on_resume(
            args.resume, args.checkpoint_dir, start_step)
        for _m in _msgs:
            print(_m)
        print()

    def _save_ckpt(path, at_step):
        # Every checkpoint carries the best_val_loss known when it was written.
        # Atomic: weights and the best_val_loss member go to a temp file in the
        # same directory, which is fsynced and renamed onto `path` (needs room
        # for one extra checkpoint while saving; 8.6 GB at Large).
        save_checkpoint(model, path, config=config, step=at_step, optimizer=optimizer,
                        post_write=lambda tmp: write_checkpoint_best_val(tmp, best_val_loss))

    skip_guard = GradSkipGuard(abort_after=args.grad_skip_abort)

    accum_steps = args.accum_steps
    # grad_logits is NOT scaled by 1/accum_steps (see scale_accumulated_grads),
    # so the LM-head FP16 cast scale must not include it either:
    # model.grad_accum_steps stays at its default of 1.
    if accum_steps > 1:
        eff_batch = args.batch_size * accum_steps
        print(f"  Gradient accumulation: {accum_steps} micro-batches, effective batch = {eff_batch}")
        print()

    for step in range(start_step + 1, total_steps + 1):
        step_start = time.time()

        # Update learning rate
        lr = scheduler.get_lr(step)
        optimizer.set_lr(lr)

        step_loss = 0.0
        for micro in range(accum_steps):
            # Get batch (packed: 3-tuple, unpacked: 2-tuple)
            try:
                batch = next(train_iter_fn)
            except StopIteration:
                train_iter_fn = iter(train_loader)
                batch = next(train_iter_fn)

            pos_ids_batch = None
            n_valid = None
            if len(batch) == 5:
                # --pack_docs: targets hold -1 across document boundaries
                pos_ids_batch, n_valid = batch[3], batch[4]
                batch = batch[:3]
            if len(batch) == 3:
                input_ids, target_ids, doc_ids_batch = batch
            else:
                input_ids, target_ids = batch
                doc_ids_batch = None

            # Flatten batch to array.array (no numpy in hot path)
            B = len(input_ids)
            S = len(input_ids[0])
            flat_input = _arr.array('i')
            flat_target = _arr.array('i')
            for row in input_ids:
                if hasattr(row, 'tobytes'):
                    flat_input.frombytes(row.tobytes())
                else:
                    flat_input.extend(_arr.array('i', row))
            for row in target_ids:
                if hasattr(row, 'tobytes'):
                    flat_target.frombytes(row.tobytes())
                else:
                    flat_target.extend(_arr.array('i', row))

            # Upload doc_ids to GPU for packed attention masking
            doc_ids_gpu = None
            if doc_ids_batch is not None:
                flat_doc_ids = _arr.array('i')
                for row in doc_ids_batch:
                    flat_doc_ids.extend(row)
                doc_ids_gpu = GpuArray.from_flat_int32(flat_doc_ids)
            pos_ids_gpu = None
            if pos_ids_batch is not None:
                flat_pos_ids = _arr.array('i')
                for row in pos_ids_batch:
                    flat_pos_ids.extend(row)
                pos_ids_gpu = GpuArray.from_flat_int32(flat_pos_ids)

            batch_tokens = B * S
            tokens_processed += batch_tokens

            # Forward pass (all on GPU, no numpy)
            logits = model.forward(flat_input, training=True, B=B, S=S,
                                    doc_ids=doc_ids_gpu, pos_ids=pos_ids_gpu)

            # Loss (GPU) — only loss scalar comes back to CPU
            loss, grad_logits = compute_loss_and_grad_gpu(logits, flat_target, n_valid)
            # logits/grad are reshape views — free the root allocation
            (logits._parent or logits).free()
            step_loss += loss

            # Backward pass (all on GPU) — gradients accumulate via _acc ops
            model.backward(grad_logits)
            # The gradients carry model.loss_scale (FP16 backward underflow guard);
            # the optimizer divides it out inside its step kernel.
            optimizer.grad_unscale = 1.0 / model.loss_scale
            (grad_logits._parent or grad_logits).free()
            if doc_ids_gpu is not None:
                doc_ids_gpu.free()
            if pos_ids_gpu is not None:
                pos_ids_gpu.free()

        # Average loss across micro-batches
        loss = step_loss / accum_steps
        if accum_steps > 1:
            # Sum of micro-batch gradients -> mean (FP32), before norm/skip/step
            scale_accumulated_grads(optimizer, accum_steps)
        recent_losses.append(loss)
        if len(recent_losses) > 20:
            recent_losses.pop(0)

        step_skipped = False
        # Gradient skip: if norm exceeds threshold, zero grads without updating
        # Only applied POST-WARMUP (gradients naturally high at initialization)
        # Prevents exploding gradients from corrupting optimizer state.
        # A NaN/Inf grad norm is never a normal step: see guarded_optimizer_step.
        grad_norm, step_skipped, nonfinite_applied = guarded_optimizer_step(
            optimizer, step, args.grad_skip, args.warmup_steps)
        # Both outcomes (update applied, or skipped) left the gradients zeroed.
        model.end_grad_window()

        gpu.sync()

        if step_skipped and not math.isfinite(grad_norm):
            print(f"  [NonFinite] step {step} grad norm = {grad_norm} | "
                  + ("update ALREADY APPLIED (no grad norm before the update on this "
                     "path): weights are corrupted" if nonfinite_applied
                     else "update skipped, gradients zeroed"))

        # Grad-skip trap: N consecutive skips means nothing is being learned.
        # An applied non-finite update aborts at once. This check must stay ahead
        # of the eval / periodic saves below so no corrupted checkpoint is written.
        if skip_guard.record(step, grad_norm, step_skipped, nonfinite_applied):
            print()
            print(skip_guard.abort_message(step, args.grad_skip))
            # Safe to save: a skip only zeroes the gradients, so weights and
            # optimizer state are those of the last applied step. Own file name,
            # so best.npz / step_*.npz are never touched by an abort.
            abort_path = os.path.join(args.checkpoint_dir, f"abort_step_{step}.npz")
            try:
                if skip_guard.poisoned_at is not None:
                    raise RuntimeError("not saved: a non-finite update was applied at step "
                                       f"{skip_guard.poisoned_at}, the weights are corrupted")
                _save_ckpt(abort_path, step)
                print(f"  [GradSkip ABORT] State saved to {abort_path} (weights as of the "
                      f"last applied step; resumable with --resume)")
            except Exception as e:  # the abort must happen even if the save fails
                print(f"  [GradSkip ABORT] Checkpoint save failed: {e!r}")
            print("  [GradSkip ABORT] Exiting with code 3.")
            sys.exit(3)

        # Logging
        step_time = time.time() - step_start
        if step % args.log_interval == 0:
            elapsed = time.time() - start_time
            avg_loss = sum(recent_losses) / len(recent_losses)
            tok_per_sec = batch_tokens * accum_steps / step_time if step_time > 0 else 0
            free_gb, _ = gpu_mem_info()
            print(
                f"  Step {step:>5d}/{total_steps} | "
                f"Loss: {loss:.4f} (avg: {avg_loss:.4f}) | "
                f"LR: {lr:.2e} | "
                f"Grad: {grad_norm:.2f} | "
                f"{step_time:.2f}s/step | "
                f"{tok_per_sec:.0f} tok/s | "
                f"GPU: {free_gb:.1f}GB free"
                + (f" | Skipped: {skip_guard.total} (consec {skip_guard.consecutive})"
                   if args.grad_skip > 0.0 or skip_guard.total > 0 else "")
            )

        # Evaluation
        if step % args.eval_interval == 0:
            eval_start = time.time()
            total_val_loss = 0.0
            n_batches = 0
            max_eval_batches = 20

            for val_batch in val_loader:
                if n_batches >= max_eval_batches:
                    break
                if len(val_batch) == 3:
                    val_input, val_target, val_doc_ids_batch = val_batch
                else:
                    val_input, val_target = val_batch
                    val_doc_ids_batch = None
                vB = len(val_input)
                vS = len(val_input[0])
                flat_vi = _arr.array('i')
                flat_vt = _arr.array('i')
                for row in val_input:
                    if hasattr(row, 'tobytes'):
                        flat_vi.frombytes(row.tobytes())
                    else:
                        flat_vi.extend(_arr.array('i', row))
                for row in val_target:
                    if hasattr(row, 'tobytes'):
                        flat_vt.frombytes(row.tobytes())
                    else:
                        flat_vt.extend(_arr.array('i', row))
                val_doc_ids_gpu = None
                if val_doc_ids_batch is not None:
                    flat_vd = _arr.array('i')
                    for row in val_doc_ids_batch:
                        flat_vd.extend(row)
                    val_doc_ids_gpu = GpuArray.from_flat_int32(flat_vd)
                val_logits = model.forward(flat_vi, training=False, B=vB, S=vS,
                                            doc_ids=val_doc_ids_gpu)
                val_loss, val_grad = compute_loss_and_grad_gpu(val_logits, flat_vt)
                (val_logits._parent or val_logits).free()
                (val_grad._parent or val_grad).free()
                if val_doc_ids_gpu is not None:
                    val_doc_ids_gpu.free()
                total_val_loss += val_loss
                n_batches += 1

            if n_batches > 0:
                avg_val_loss = total_val_loss / n_batches
                eval_time = time.time() - eval_start
                print(f"\n  [Eval] Step {step} | Val Loss: {avg_val_loss:.4f} | "
                      f"({n_batches} batches, {eval_time:.1f}s)")
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    # Save best checkpoint (binary)
                    t0 = time.time()
                    _save_ckpt(best_path, step)
                    print(f"  New best! Saved to {best_path} "
                          f"({time.time()-t0:.1f}s)")
                if args.grad_skip > 0.0 or skip_guard.total > 0:
                    print(f"  [GradSkip] Step {step} | skipped total: {skip_guard.total} "
                          f"({skip_guard.nonfinite} non-finite) | "
                          f"consecutive now: {skip_guard.consecutive}")
            print()

        # Periodic checkpoint save: every save_interval steps, eval step or not
        # (one step_<N>.npz per step; best.npz is a separate file).
        if should_save_periodic(step, args.save_interval):
            t0 = time.time()
            ckpt_path = os.path.join(args.checkpoint_dir, f"step_{step}.npz")
            _save_ckpt(ckpt_path, step)
            print(f"  [Save] Step {step} checkpoint → {ckpt_path} "
                  f"({time.time()-t0:.1f}s)")

    # --- Final checkpoint ---
    gpu.sync()
    t0 = time.time()
    _save_ckpt(final_path, total_steps)
    save_time = time.time() - t0

    total_time = time.time() - start_time
    print(f"\nTraining complete!")
    print(f"  Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"  Total tokens: {tokens_processed:,}")
    print(f"  Avg throughput: {tokens_processed/total_time:.0f} tok/s")
    if best_val_loss < float("inf"):
        print(f"  Best validation loss: {best_val_loss:.4f}")
    print(f"  Final checkpoint: {final_path} (saved in {save_time:.1f}s)")

    # --- Generation test ---
    print(f"\n--- Generation Test ---")
    prompts = ["The ", "In the beginning ", "Once upon a "]
    for prompt in prompts:
        generated = generate_text_gpu(model, tokenizer, prompt, max_tokens=40)
        print(f"  Prompt: '{prompt}'")
        print(f"  Generated: '{generated}'")
        print()


if __name__ == "__main__":
    main()
