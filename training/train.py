"""
train.py — GPT training entry point with NumPy backend.

Usage:
  python3 training/train.py                                    # Train from scratch
  python3 training/train.py --d_model 64 --n_heads 4           # Custom config
  python3 training/train.py --resume checkpoints/best_gpt.json # Resume training
"""

import argparse
import os
import sys
import time

import numpy as np

# Ensure imports work regardless of where the script is run from
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tensor_ops as T
from model.gpt import GPT
from model.save_load import save_model, load_model
from training.optimizer import AdamW
from training.scheduler import CosineWarmupScheduler
from data.dataset import create_dataloaders
from data.streaming_dataset import create_streaming_dataloaders, create_blob_streaming_dataloaders
from data.db_loader import DatabaseLoader
from tokenizer import BPETokenizer


SAMPLE_TEXT = """
The quick brown fox jumps over the lazy dog. The dog barked at the fox.
Once upon a time, there was a small village at the edge of a great forest.
The villagers lived peacefully, tending their gardens and raising their animals.
Every morning, the sun would rise over the mountains and cast golden light
across the valley. The children would play in the fields while their parents
worked. In the evening, they would gather around the fire and tell stories
of adventures and distant lands. The wise old woman of the village knew many
tales of heroes and dragons, of magic and mystery. She would speak of a time
when the world was young and full of wonder. The children listened with wide
eyes, dreaming of the day they too would have their own adventures. And so
life went on in the village, season after season, year after year. The trees
grew tall, the rivers flowed, and the people lived their lives with joy and
purpose. Sometimes a traveler would pass through, bringing news of the wider
world. The villagers would welcome them warmly, offering food and shelter.
In return, the travelers would share their stories and experiences. This was
the way of things in the village, a place of kindness and community, where
everyone looked after one another and the simple pleasures of life were
cherished above all else. The end.
"""


def compute_loss_and_grad(logits, targets):
    """
    Compute cross-entropy loss and gradient w.r.t. logits.

    Args:
        logits: (B, S, V) ndarray — raw logits from the model
        targets: (B, S) — integer target token ids

    Returns:
        (loss_scalar, grad_logits (B, S, V))
    """
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    B, S, V = logits.shape

    # Flatten to 2D for cross_entropy_loss
    flat_logits = logits.reshape(B * S, V)
    flat_targets = targets.reshape(B * S)

    loss, flat_grad = T.cross_entropy_loss(flat_logits, flat_targets)

    # Reshape gradient back to (B, S, V)
    grad = flat_grad.reshape(B, S, V)

    return loss, grad


def clip_gradients(model, max_norm):
    """Clip gradient norms to prevent exploding gradients."""
    # Compute total gradient norm
    total_norm_sq = 0.0
    for param, grad in model.parameters():
        total_norm_sq += np.sum(grad * grad)

    total_norm = float(np.sqrt(total_norm_sq))

    if total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-6)
        for param, grad in model.parameters():
            grad *= scale

    return total_norm


def main():
    parser = argparse.ArgumentParser(description="Train GPT — NumPy Backend")
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument("--vocab_size", type=int, default=128)
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--max_seq_len", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_iters", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--eval_interval", type=int, default=50)
    parser.add_argument("--warmup_steps", type=int, default=20)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint JSON to resume training from")

    # Database options
    parser.add_argument("--db_path", type=str, default=None,
                        help="Path to database project directory")
    parser.add_argument("--db_table", type=str, default="training_data",
                        help="Table name containing text data")
    parser.add_argument("--db_column", type=str, default="text",
                        help="Column name with text content")
    parser.add_argument("--db_storage", type=str, default="file",
                        help="Database storage type: 'memory' or 'file'")
    parser.add_argument("--db_data_dir", type=str, default=None,
                        help="Data directory for file-backed DB (default: db_path/data)")
    parser.add_argument("--db_chunk_size", type=int, default=1000,
                        help="Rows per DB fetch during preprocessing")
    parser.add_argument("--token_file", type=str, default=None,
                        help="Path to preprocessed .tokens binary file "
                             "(skip DB reading if already preprocessed)")
    parser.add_argument("--stream_chunk_size", type=int, default=100000,
                        help="Tokens to load per chunk during streaming training")
    parser.add_argument("--use_blob", action="store_true",
                        help="Store/read token data in database blob storage "
                             "instead of a file on disk")
    parser.add_argument("--blob_id", type=str, default="tokens_gpt",
                        help="Blob ID for token data (default: tokens_gpt)")

    args = parser.parse_args()

    print("=" * 60)
    print("  GPT Training — NumPy Backend")
    print("=" * 60)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    use_streaming = args.db_path is not None or args.token_file is not None

    if use_streaming:
        # ============================================================
        # DATABASE / STREAMING PATH (constant memory, handles any size)
        # ============================================================
        token_file = args.token_file or os.path.join(
            args.checkpoint_dir, "tokens.bin"
        )
        tok_path = os.path.join(args.checkpoint_dir, "tokenizer.json")
        tokenizer = BPETokenizer()

        if args.token_file and os.path.exists(args.token_file):
            print(f"\nUsing preprocessed token file: {args.token_file}")
            tokenizer.load(tok_path)
            actual_vocab_size = len(tokenizer)
            print(f"  Tokenizer loaded, vocab size: {actual_vocab_size}")
            db_loader = None
        else:
            print(f"\nConnecting to database: {args.db_path}")
            print(f"  Table: {args.db_table}, Column: {args.db_column}")

            db_loader = DatabaseLoader(
                db_path=args.db_path,
                table=args.db_table,
                text_column=args.db_column,
                storage_type=args.db_storage,
                data_dir=args.db_data_dir,
            )

            row_count = db_loader.count_rows()
            print(f"  Rows in table: {row_count:,}")

            print(f"\nTraining BPE tokenizer (vocab_size={args.vocab_size})...")
            db_loader.train_tokenizer_from_db(
                tokenizer, vocab_size=args.vocab_size,
                sample_rows=min(row_count, 5000),
                chunk_size=args.db_chunk_size,
            )
            actual_vocab_size = len(tokenizer)
            tokenizer.save(tok_path)
            print(f"  Tokenizer saved to {tok_path}")

            if args.use_blob:
                print(f"\nPreprocessing database → blob '{args.blob_id}'")
                db_loader.preprocess_to_blob(
                    tokenizer=tokenizer,
                    blob_id=args.blob_id,
                    chunk_size=args.db_chunk_size,
                )
            else:
                print(f"\nPreprocessing database → {token_file}")
                db_loader.preprocess(
                    tokenizer=tokenizer,
                    output_path=token_file,
                    chunk_size=args.db_chunk_size,
                )

        print("\nCreating streaming data loaders...")
        if args.use_blob and db_loader is not None:
            train_loader, val_loader = create_blob_streaming_dataloaders(
                db_loader.db, args.blob_id,
                seq_len=args.max_seq_len,
                batch_size=args.batch_size,
                chunk_size=args.stream_chunk_size,
            )
            print(f"  Storage: blob '{args.blob_id}' in database")
        else:
            train_loader, val_loader = create_streaming_dataloaders(
                token_file,
                seq_len=args.max_seq_len,
                batch_size=args.batch_size,
                chunk_size=args.stream_chunk_size,
            )
        print(f"  Train batches (approx): {len(train_loader)}")
        print(f"  Val batches (approx):   {len(val_loader)}")

    else:
        # ============================================================
        # IN-MEMORY PATH (existing behavior — for small datasets)
        # ============================================================
        if args.data:
            print(f"\nLoading data from: {args.data}")
            with open(args.data, "r", encoding="utf-8") as f:
                text = f.read()
        else:
            print("\nUsing built-in sample text")
            text = SAMPLE_TEXT

        print(f"  Text length: {len(text):,} characters")

        print(f"\nTraining BPE tokenizer (vocab_size={args.vocab_size})...")
        tokenizer = BPETokenizer()
        tokenizer.train(text, vocab_size=args.vocab_size)
        actual_vocab_size = len(tokenizer)
        print(f"  Final vocabulary size: {actual_vocab_size}")

        tok_path = os.path.join(args.checkpoint_dir, "tokenizer.json")
        tokenizer.save(tok_path)
        print(f"  Tokenizer saved to {tok_path}")

        print("Tokenizing corpus...")
        token_ids = tokenizer.encode(text)
        print(f"  Total tokens: {len(token_ids):,}")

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
    print(f"\nBuilding GPT model...")
    model = GPT.from_config(config)

    # --- Resume from checkpoint if provided ---
    start_step = 0
    if args.resume:
        print(f"  Loading checkpoint from: {args.resume}")
        meta = load_model(model, args.resume)
        start_step = meta.get('step', 0)
        print(f"  Resumed from step {start_step}")

    total_params = model.count_parameters()
    print(f"  Total parameters: {total_params:,}")
    print(f"  Config: d_model={args.d_model}, n_heads={args.n_heads}, "
          f"n_layers={args.n_layers}, d_ff={args.d_model*4}")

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
    print(f"  (NumPy backend — vectorized operations)")
    print()

    start_time = time.time()
    best_val_loss = float("inf")
    train_iter_fn = iter(train_loader)

    for step in range(start_step + 1, total_steps + 1):
        step_start = time.time()

        # Get batch
        try:
            input_ids, target_ids = next(train_iter_fn)
        except StopIteration:
            train_iter_fn = iter(train_loader)
            input_ids, target_ids = next(train_iter_fn)

        # Convert to numpy arrays
        input_ids = np.asarray(input_ids, dtype=np.int64)
        target_ids = np.asarray(target_ids, dtype=np.int64)

        # Update learning rate
        lr = scheduler.get_lr(step - start_step)
        optimizer.set_lr(lr)

        # Forward pass
        logits = model.forward(input_ids, training=True)

        # Compute loss and gradient
        loss, grad_logits = compute_loss_and_grad(logits, target_ids)

        # Backward pass
        model.zero_grad()
        model.backward(grad_logits)

        # Gradient clipping
        grad_norm = clip_gradients(model, args.grad_clip)

        # Optimizer step
        optimizer.step()

        # Logging
        if step % args.log_interval == 0:
            elapsed = time.time() - start_time
            step_time = time.time() - step_start
            print(
                f"  Step {step:>5d}/{total_steps} | "
                f"Loss: {loss:.4f} | "
                f"LR: {lr:.2e} | "
                f"Grad: {grad_norm:.2f} | "
                f"Step: {step_time:.1f}s | "
                f"Total: {elapsed:.1f}s"
            )

        # Evaluation
        if step % args.eval_interval == 0:
            total_val_loss = 0.0
            n_batches = 0
            for val_input, val_target in val_loader:
                val_input = np.asarray(val_input, dtype=np.int64)
                val_target = np.asarray(val_target, dtype=np.int64)
                val_logits = model.forward(val_input, training=False)
                val_loss, _ = compute_loss_and_grad(val_logits, val_target)
                total_val_loss += val_loss
                n_batches += 1

            if n_batches > 0:
                avg_val_loss = total_val_loss / n_batches
                print(f"\n  [Eval] Step {step} | Val Loss: {avg_val_loss:.4f}")
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    best_path = os.path.join(args.checkpoint_dir, "best_gpt.json")
                    save_model(model, best_path, config=config, step=step)
                    print(f"  New best! Saved to {best_path}")
            else:
                print(f"\n  [Eval] Step {step} | No validation batches")
            print()

    # Save final checkpoint
    final_path = os.path.join(args.checkpoint_dir, "final_gpt.json")
    save_model(model, final_path, config=config, step=total_steps)
    print(f"\nFinal checkpoint saved to {final_path}")

    total_time = time.time() - start_time
    print(f"Training complete! Total time: {total_time:.1f}s")
    if best_val_loss < float("inf"):
        print(f"  Best validation loss: {best_val_loss:.4f}")

    # --- Quick generation test ---
    print("\n--- Generation Test ---")
    prompt = "The "
    prompt_ids = tokenizer.encode(prompt)
    if len(prompt_ids) > 0:
        gen_ids = list(prompt_ids)
        for _ in range(20):
            ctx = gen_ids[-args.max_seq_len:]
            inp = np.array([ctx], dtype=np.int64)
            logits = model.forward(inp, training=False)
            last_logits = logits[0, -1]  # (V,)
            best_id = int(np.argmax(last_logits))
            gen_ids.append(best_id)

        generated_text = tokenizer.decode(gen_ids)
        print(f"  Prompt: '{prompt}'")
        print(f"  Generated: '{generated_text}'")


if __name__ == "__main__":
    main()
