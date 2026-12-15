"""
train_gpt2.py — Train GPT-2 Small scale model with CUDA backend.

GPT-2 Small config:
  d_model=768, n_heads=12, n_layers=12, d_ff=3072
  vocab_size=8192 (BPE, sized for our ~35MB corpus)
  max_seq_len=256
  Estimated parameters: ~85M

Usage:
  # Full training (recommended: use venv with numpy)
  python training/train_gpt2.py

  # Quick test (fewer steps)
  python training/train_gpt2.py --max_iters 20 --log_interval 5

  # Resume from checkpoint
  python training/train_gpt2.py --resume checkpoints/gpt2/best_gpt.json

  # Custom config
  python training/train_gpt2.py --d_model 384 --n_layers 6 --n_heads 6
"""

import argparse
import os
import sys
import time
import glob

# Ensure unbuffered output
sys.stdout.reconfigure(line_buffering=True)

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tensor_ops as T
from model.gpt import GPT
from model.save_load import save_model, load_model
from training.optimizer import AdamW
from training.scheduler import CosineWarmupScheduler
from data.dataset import create_dataloaders
from tokenizer import BPETokenizer


def compute_loss_and_grad(logits, targets):
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    B, S, V = logits.shape
    flat_logits = logits.reshape(B * S, V)
    flat_targets = targets.reshape(B * S)
    loss, flat_grad = T.cross_entropy_loss(flat_logits, flat_targets)
    grad = flat_grad.reshape(B, S, V)
    return loss, grad


def clip_gradients(model, max_norm):
    total_norm_sq = 0.0
    for param, grad in model.parameters():
        total_norm_sq += np.sum(grad * grad)
    total_norm = float(np.sqrt(total_norm_sq))
    if total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-6)
        for param, grad in model.parameters():
            grad *= scale
    return total_norm


def load_all_text(data_dir):
    """Load and concatenate all .txt files in the datasets directory."""
    text_files = sorted(glob.glob(os.path.join(data_dir, "*.txt")))
    # Prefer larger files first for training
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
            if size > 0.1:  # skip tiny files
                with open(path, "r", encoding="utf-8") as f:
                    texts.append(f.read())
                print(f"  Loaded {os.path.basename(path)} ({size:.1f} MB)")

    return "\n\n".join(texts)


def main():
    parser = argparse.ArgumentParser(description="Train GPT-2 Small — CUDA Backend")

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
    parser.add_argument("--dropout", type=float, default=0.1)

    # Logging
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--eval_interval", type=int, default=50)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints/gpt2")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--data_dir", type=str, default="data")

    args = parser.parse_args()

    print("=" * 60)
    print("  GPT-2 Small Training")
    print("=" * 60)
    print(f"  Backend: {'CUDA GPU' if T._TENSOR_CUDA_AVAILABLE else 'C+OpenMP' if T._TENSOR_C_AVAILABLE else 'NumPy'}")
    if T._TENSOR_CUDA_AVAILABLE:
        free = T._cuda_lib.cuda_mem_free() / (1024**3)
        total = T._cuda_lib.cuda_mem_total() / (1024**3)
        print(f"  GPU memory: {free:.1f} GB free / {total:.1f} GB total")
    print()

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # --- Load data ---
    print("Loading training data...")
    text = load_all_text(args.data_dir)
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
        print(f"\nTraining BPE tokenizer (vocab_size={args.vocab_size})...")
        t0 = time.time()
        tokenizer.train(text, vocab_size=args.vocab_size)
        actual_vocab_size = len(tokenizer)
        print(f"  Done in {time.time()-t0:.1f}s, vocab size: {actual_vocab_size}")
        tokenizer.save(tok_path)
        print(f"  Saved to {tok_path}")

    # --- Tokenize ---
    print("\nTokenizing corpus...")
    t0 = time.time()
    token_ids = tokenizer.encode(text)
    print(f"  {len(token_ids):,} tokens in {time.time()-t0:.1f}s")
    print(f"  Compression ratio: {len(text)/len(token_ids):.1f} chars/token")

    # --- Data loaders ---
    print("\nCreating data loaders...")
    train_loader, val_loader = create_dataloaders(
        token_ids, seq_len=args.max_seq_len, batch_size=args.batch_size
    )
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches:   {len(val_loader)}")

    # --- Build model ---
    config = {
        'vocab_size': actual_vocab_size,
        'd_model': args.d_model,
        'n_heads': args.n_heads,
        'n_layers': args.n_layers,
        'd_ff': args.d_model * 4,
        'max_seq_len': args.max_seq_len,
        'dropout': args.dropout,
    }

    print(f"\nBuilding GPT-2 model...")
    t0 = time.time()
    model = GPT.from_config(config)
    build_time = time.time() - t0

    start_step = 0
    if args.resume:
        print(f"  Loading checkpoint from: {args.resume}")
        meta = load_model(model, args.resume)
        start_step = meta.get('step', 0)
        print(f"  Resumed from step {start_step}")

    total_params = model.count_parameters()
    print(f"  Total parameters: {total_params:,} ({total_params/1e6:.1f}M)")
    print(f"  Config: d_model={args.d_model}, n_heads={args.n_heads}, "
          f"n_layers={args.n_layers}, d_ff={args.d_model*4}, "
          f"seq_len={args.max_seq_len}")
    print(f"  Model built in {build_time:.1f}s")

    # Estimate memory
    param_mem = total_params * 8 / (1024**3)  # float64
    print(f"  Memory: ~{param_mem*3:.1f} GB (weights + grads + optimizer)")

    # --- Optimizer & scheduler ---
    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = CosineWarmupScheduler(
        base_lr=args.learning_rate,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_iters,
        min_lr=args.learning_rate * 0.1,
    )

    # --- Training loop ---
    total_steps = start_step + args.max_iters
    print(f"\nStarting training for {args.max_iters} steps "
          f"(steps {start_step + 1} to {total_steps})...")
    print()

    start_time = time.time()
    best_val_loss = float("inf")
    train_iter_fn = iter(train_loader)
    tokens_processed = 0
    recent_losses = []

    for step in range(start_step + 1, total_steps + 1):
        step_start = time.time()

        # Get batch
        try:
            input_ids, target_ids = next(train_iter_fn)
        except StopIteration:
            train_iter_fn = iter(train_loader)
            input_ids, target_ids = next(train_iter_fn)

        input_ids = np.asarray(input_ids, dtype=np.int64)
        target_ids = np.asarray(target_ids, dtype=np.int64)
        batch_tokens = input_ids.shape[0] * input_ids.shape[1]
        tokens_processed += batch_tokens

        # Update learning rate
        lr = scheduler.get_lr(step - start_step)
        optimizer.set_lr(lr)

        # Forward pass
        logits = model.forward(input_ids, training=True)

        # Compute loss and gradient
        loss, grad_logits = compute_loss_and_grad(logits, target_ids)
        recent_losses.append(loss)
        if len(recent_losses) > 20:
            recent_losses.pop(0)

        # Backward pass
        model.zero_grad()
        model.backward(grad_logits)

        # Gradient clipping
        grad_norm = clip_gradients(model, args.grad_clip)

        # Optimizer step
        optimizer.step()

        # Logging
        step_time = time.time() - step_start
        if step % args.log_interval == 0:
            elapsed = time.time() - start_time
            avg_loss = sum(recent_losses) / len(recent_losses)
            tok_per_sec = tokens_processed / elapsed
            print(
                f"  Step {step:>5d}/{total_steps} | "
                f"Loss: {loss:.4f} (avg: {avg_loss:.4f}) | "
                f"LR: {lr:.2e} | "
                f"Grad: {grad_norm:.2f} | "
                f"{step_time:.2f}s/step | "
                f"{tok_per_sec:.0f} tok/s"
            )

        # Evaluation
        if step % args.eval_interval == 0:
            eval_start = time.time()
            total_val_loss = 0.0
            n_batches = 0
            max_eval_batches = 20  # cap eval for speed

            for val_input, val_target in val_loader:
                if n_batches >= max_eval_batches:
                    break
                val_input = np.asarray(val_input, dtype=np.int64)
                val_target = np.asarray(val_target, dtype=np.int64)
                val_logits = model.forward(val_input, training=False)
                val_loss, _ = compute_loss_and_grad(val_logits, val_target)
                total_val_loss += val_loss
                n_batches += 1

            if n_batches > 0:
                avg_val_loss = total_val_loss / n_batches
                eval_time = time.time() - eval_start
                print(f"\n  [Eval] Step {step} | Val Loss: {avg_val_loss:.4f} | "
                      f"({n_batches} batches, {eval_time:.1f}s)")
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    best_path = os.path.join(args.checkpoint_dir, "best_gpt.json")
                    save_model(model, best_path, config=config, step=step)
                    print(f"  New best! Saved to {best_path}")
            print()

    # Save final checkpoint
    final_path = os.path.join(args.checkpoint_dir, "final_gpt.json")
    save_model(model, final_path, config=config, step=total_steps)
    print(f"\nFinal checkpoint saved to {final_path}")

    total_time = time.time() - start_time
    print(f"\nTraining complete!")
    print(f"  Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"  Total tokens: {tokens_processed:,}")
    print(f"  Avg throughput: {tokens_processed/total_time:.0f} tok/s")
    if best_val_loss < float("inf"):
        print(f"  Best validation loss: {best_val_loss:.4f}")

    # --- Quick generation test ---
    print("\n--- Generation Test ---")
    prompt = "The "
    prompt_ids = tokenizer.encode(prompt)
    if len(prompt_ids) > 0:
        gen_ids = list(prompt_ids)
        for _ in range(30):
            ctx = gen_ids[-args.max_seq_len:]
            inp = np.array([ctx], dtype=np.int64)
            logits = model.forward(inp, training=False)
            last_logits = logits[0, -1]

            # Temperature sampling
            temp = 0.8
            probs = T.softmax(last_logits / temp)
            probs = np.asarray(probs, dtype=np.float64).ravel()
            probs = probs / probs.sum()
            next_id = int(np.random.choice(len(probs), p=probs))
            gen_ids.append(next_id)

        generated_text = tokenizer.decode(gen_ids)
        print(f"  Prompt: '{prompt}'")
        print(f"  Generated: '{generated_text}'")


if __name__ == "__main__":
    main()
