"""
Learning Rate Finder — GPU implementation.

Runs a short training sweep with exponentially increasing learning rate
to find the optimal range. The ideal LR is where loss decreases fastest
(steepest negative slope), typically 1-10x below the LR where loss explodes.

Algorithm:
  1. Start with a very small LR (e.g. 1e-7)
  2. Train one batch per step, increasing LR by a constant factor each step
  3. Record (lr, loss) pairs
  4. Stop when loss exceeds 4x the minimum observed loss (diverging)
  5. The best LR is where the loss curve has steepest negative slope

Usage:
    python -m training.lr_finder --data_dir data --d_model 768 --n_layers 12
"""

import math
import time
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def find_lr(model, train_loader, compute_loss_fn, clip_grad_fn,
            optimizer_class, optimizer_kwargs,
            start_lr=1e-7, end_lr=10.0, num_steps=200,
            smooth_factor=0.05, diverge_factor=4.0):
    """
    Run LR range test and return (lrs, losses, best_lr).

    Args:
        model:           GPU model with forward/backward/zero_grad/parameters
        train_loader:    Data loader yielding (input_ids, target_ids) batches
        compute_loss_fn: fn(logits_gpu, targets_np) -> (loss_scalar, grad_gpu)
        clip_grad_fn:    fn(model, max_norm) -> grad_norm
        optimizer_class: e.g. AdamWGpu
        optimizer_kwargs: dict of kwargs for optimizer (excluding lr and param_groups)
        start_lr:        Starting learning rate
        end_lr:          Maximum learning rate
        num_steps:       Number of steps in the sweep
        smooth_factor:   Exponential smoothing factor for loss
        diverge_factor:  Stop when loss > diverge_factor * best_loss

    Returns:
        (lrs, losses, smoothed_losses, best_lr)
    """
    from gpu_array import gpu

    # LR schedule: exponential increase from start_lr to end_lr
    lr_factor = (end_lr / start_lr) ** (1.0 / num_steps)

    # Create a fresh optimizer at start_lr
    optimizer = optimizer_class(
        model.parameters(),
        lr=start_lr,
        **optimizer_kwargs,
    )

    train_iter = iter(train_loader)
    lrs = []
    losses = []
    smoothed_losses = []
    best_loss = float('inf')
    smoothed = None
    lr = start_lr

    print(f"\nLR Finder: sweeping {start_lr:.1e} → {end_lr:.1e} over {num_steps} steps")
    print(f"  {'Step':>5s} | {'LR':>10s} | {'Loss':>8s} | {'Smoothed':>8s}")
    print(f"  {'-'*5} | {'-'*10} | {'-'*8} | {'-'*8}")

    t0 = time.time()
    for step in range(1, num_steps + 1):
        # Get batch
        try:
            input_ids, target_ids = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            input_ids, target_ids = next(train_iter)

        input_ids = np.asarray(input_ids, dtype=np.int64)
        target_ids = np.asarray(target_ids, dtype=np.int64)

        # Set learning rate
        optimizer.set_lr(lr)

        # Forward
        logits = model.forward(input_ids, training=True)

        # Loss
        loss, grad_logits = compute_loss_fn(logits, target_ids)
        logits.free()

        # Backward
        model.zero_grad()
        model.backward(grad_logits)
        grad_logits.free()

        # Clip and step
        clip_grad_fn(model, 1.0)
        optimizer.step()
        gpu.sync()

        # Track loss
        if math.isnan(loss) or math.isinf(loss):
            print(f"  Step {step:>5d} | LR {lr:.4e} | Loss diverged (nan/inf), stopping")
            break

        lrs.append(lr)
        losses.append(loss)

        if smoothed is None:
            smoothed = loss
        else:
            smoothed = smooth_factor * loss + (1 - smooth_factor) * smoothed
        smoothed_losses.append(smoothed)

        if smoothed < best_loss:
            best_loss = smoothed

        # Log
        if step % max(1, num_steps // 20) == 0 or step <= 5:
            print(f"  Step {step:>5d} | LR {lr:.4e} | {loss:.4f}  | {smoothed:.4f}")

        # Check for divergence
        if smoothed > diverge_factor * best_loss and step > 10:
            print(f"  Loss diverged at step {step} (smoothed {smoothed:.4f} > "
                  f"{diverge_factor}x best {best_loss:.4f}), stopping")
            break

        # Increase LR
        lr *= lr_factor

    elapsed = time.time() - t0
    print(f"  Sweep complete in {elapsed:.1f}s ({len(lrs)} steps)")

    # Find best LR: steepest negative slope in smoothed loss
    best_lr = _find_steepest_lr(lrs, smoothed_losses)
    print(f"\n  Suggested LR: {best_lr:.4e}")
    print(f"  (Use 0.3x-1x of this value for training)")

    return lrs, losses, smoothed_losses, best_lr


def _find_steepest_lr(lrs, smoothed_losses):
    """Find the LR with steepest negative loss gradient (log scale)."""
    if len(lrs) < 10:
        return lrs[len(lrs) // 2]

    log_lrs = [math.log10(lr) for lr in lrs]

    # Compute gradient of smoothed loss w.r.t. log(lr)
    # Use a window to reduce noise
    window = max(3, len(lrs) // 20)
    gradients = []
    for i in range(window, len(lrs) - window):
        dy = smoothed_losses[i + window] - smoothed_losses[i - window]
        dx = log_lrs[i + window] - log_lrs[i - window]
        if dx != 0:
            gradients.append((i, dy / dx))

    if not gradients:
        return lrs[len(lrs) // 2]

    # Find the point with steepest negative gradient (fastest decreasing loss)
    best_idx, best_grad = min(gradients, key=lambda x: x[1])
    return lrs[best_idx]


def save_lr_plot(lrs, losses, smoothed_losses, best_lr, path):
    """Save LR finder results to a text file (no matplotlib needed)."""
    with open(path, 'w') as f:
        f.write("# LR Finder Results\n")
        f.write(f"# Best LR: {best_lr:.6e}\n")
        f.write(f"# Suggested range: {best_lr*0.3:.6e} to {best_lr:.6e}\n\n")
        f.write(f"{'lr':>12s}  {'loss':>10s}  {'smoothed':>10s}\n")
        f.write(f"{'-'*12}  {'-'*10}  {'-'*10}\n")
        for lr, loss, sm in zip(lrs, losses, smoothed_losses):
            f.write(f"{lr:12.6e}  {loss:10.4f}  {sm:10.4f}\n")
    print(f"  LR finder results saved to {path}")


if __name__ == '__main__':
    import argparse
    import glob

    parser = argparse.ArgumentParser(description="LR Range Test for GPU GPT model")
    parser.add_argument("--vocab_size", type=int, default=8192)
    parser.add_argument("--d_model", type=int, default=768)
    parser.add_argument("--n_heads", type=int, default=12)
    parser.add_argument("--n_layers", type=int, default=12)
    parser.add_argument("--max_seq_len", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--start_lr", type=float, default=1e-7)
    parser.add_argument("--end_lr", type=float, default=1e-1)
    parser.add_argument("--num_steps", type=int, default=200)
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints/gpt2_gpu")
    parser.add_argument("--weight_decay", type=float, default=0.01)
    args = parser.parse_args()

    if args.d_model % args.n_heads != 0 or args.d_model // args.n_heads != 64:
        sys.exit(f"ERROR: d_model / n_heads must be exactly 64 (got {args.d_model} / {args.n_heads}).")

    from gpu_array import GpuArray, gpu, gpu_mem_info
    from model.gpt_gpu import GPTGpu
    from training.optimizer_gpu import AdamWGpu
    from data.dataset import create_dataloaders
    from tokenizer import BPETokenizer

    # Load data
    print("Loading data...")
    text_files = sorted(glob.glob(os.path.join(args.data_dir, "*.txt")))
    texts = []
    for path in text_files:
        if "_test" not in path and "_val" not in path:
            size = os.path.getsize(path) / 1e6
            if size > 0.1:
                with open(path, "r", encoding="utf-8") as f:
                    texts.append(f.read())
                print(f"  Loaded {os.path.basename(path)} ({size:.1f} MB)")
    text = "\n\n".join(texts)

    # Tokenizer
    tok_path = os.path.join(args.checkpoint_dir, "tokenizer.json")
    tokenizer = BPETokenizer()
    if os.path.exists(tok_path):
        tokenizer.load(tok_path)
    else:
        print("Training tokenizer...")
        tokenizer.train(text, vocab_size=args.vocab_size)
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        tokenizer.save(tok_path)

    actual_vocab_size = len(tokenizer)
    token_ids = tokenizer.encode(text)
    train_loader, _ = create_dataloaders(
        token_ids, seq_len=args.max_seq_len, batch_size=args.batch_size
    )

    # Build model
    config = {
        'vocab_size': actual_vocab_size,
        'd_model': args.d_model,
        'n_heads': args.n_heads,
        'n_layers': args.n_layers,
        'd_ff': args.d_model * 4,
        'max_seq_len': args.max_seq_len,
        'dropout': args.dropout,
    }
    print(f"\nBuilding GPT-2 model on GPU...")
    model = GPTGpu.from_config(config)
    print(f"  {model.count_parameters():,} parameters")

    def compute_loss(logits_gpu, targets_np):
        B, S, V = logits_gpu.shape
        logits_2d = logits_gpu.reshape(B * S, V)
        targets_flat = targets_np.ravel().astype(np.int32)
        targets_gpu = GpuArray.from_numpy_int32(targets_flat)
        loss, grad_2d = gpu.cross_entropy(logits_2d, targets_gpu)
        targets_gpu.free()
        grad = grad_2d.reshape(B, S, V)
        return loss, grad

    def clip_grads(model, max_norm):
        total_norm_sq = 0.0
        for param, grad in model.parameters():
            total_norm_sq += gpu.sum_squares(grad)
        total_norm = math.sqrt(total_norm_sq)
        if total_norm > max_norm:
            scale = max_norm / (total_norm + 1e-6)
            for param, grad in model.parameters():
                gpu.scale(grad, scale)
        return total_norm

    # Run LR finder
    lrs, losses, smoothed, best_lr = find_lr(
        model, train_loader, compute_loss, clip_grads,
        optimizer_class=AdamWGpu,
        optimizer_kwargs={'weight_decay': args.weight_decay},
        start_lr=args.start_lr,
        end_lr=args.end_lr,
        num_steps=args.num_steps,
    )

    # Save results
    out_path = os.path.join(args.checkpoint_dir, "lr_finder.txt")
    save_lr_plot(lrs, losses, smoothed, best_lr, out_path)
