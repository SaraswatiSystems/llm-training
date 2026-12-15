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
from model.save_load_gpu import save_checkpoint, load_checkpoint
from training.optimizer_gpu import AdamWGpu, FusedAdamWGpu, PipelinedAdamWGpu
from training.scheduler import CosineWarmupScheduler
from data.dataset import create_dataloaders
from tokenizer import BPETokenizer


def compute_loss_and_grad_gpu(logits_gpu, targets):
    """Compute cross-entropy loss on GPU. Returns (loss_scalar, grad_logits_gpu).

    targets: flat array.array('i') or list[int] (training path, no numpy),
             or numpy array (generation/eval backward compat).
    """
    B, S, V = logits_gpu.shape
    logits_2d = logits_gpu.reshape(B * S, V)

    if isinstance(targets, np.ndarray):
        targets_gpu = GpuArray.from_numpy_int32(targets.ravel().astype(np.int32))
    else:
        targets_gpu = GpuArray.from_flat_int32(targets)

    loss, grad_2d = gpu.cross_entropy(logits_2d, targets_gpu)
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
    parser.add_argument("--token_file", type=str, default=None,
                        help="Binary .tokens file for streaming data (large datasets)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Seed python/numpy RNGs (weight init + loader shuffle) so two runs "
                             "see identical data order. Needed to compare optimizer variants.")

    args = parser.parse_args()

    # The flash-attention kernel is written for 64-dimensional heads. Any other head
    # size produces NaN losses, so refuse it here instead of training on garbage.
    if args.d_model % args.n_heads != 0 or args.d_model // args.n_heads != 64:
        sys.exit(f"ERROR: d_model / n_heads must be exactly 64 (got {args.d_model} / {args.n_heads}). "
                 f"For example: --d_model 256 --n_heads 4, or --d_model 768 --n_heads 12.")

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

        if use_packing:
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
        print(f"  Train batches: ~{len(train_loader)}")
        print(f"  Val batches:   ~{len(val_loader)}")
    else:
        # In-memory mode
        print("Loading training data...")
        text = load_all_text(args.data_dir)
        if not text.strip():
            sys.exit(f"ERROR: no training text found in '{args.data_dir}'. Put .txt files larger than "
                     f"0.1 MB there (for example: python scripts/download_data.py), pass --data_dir, "
                     f"or use --token_file for a pre-tokenized corpus.")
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
    tokens_processed = 0
    recent_losses = []

    best_path = os.path.join(args.checkpoint_dir, "best.npz")
    final_path = os.path.join(args.checkpoint_dir, "final.npz")

    accum_steps = args.accum_steps
    grad_scale = 1.0 / accum_steps if accum_steps > 1 else 1.0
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

            batch_tokens = B * S
            tokens_processed += batch_tokens

            # Forward pass (all on GPU, no numpy)
            logits = model.forward(flat_input, training=True, B=B, S=S,
                                    doc_ids=doc_ids_gpu)

            # Loss (GPU) — only loss scalar comes back to CPU
            loss, grad_logits = compute_loss_and_grad_gpu(logits, flat_target)
            # logits/grad are reshape views — free the root allocation
            (logits._parent or logits).free()
            step_loss += loss

            # Scale gradients for accumulation (average over micro-batches)
            if accum_steps > 1:
                gpu.scale(grad_logits, grad_scale)

            # Backward pass (all on GPU) — gradients accumulate via _acc ops
            model.backward(grad_logits)
            (grad_logits._parent or grad_logits).free()
            if doc_ids_gpu is not None:
                doc_ids_gpu.free()

        # Average loss across micro-batches
        loss = step_loss / accum_steps
        recent_losses.append(loss)
        if len(recent_losses) > 20:
            recent_losses.pop(0)

        # Gradient skip: if norm exceeds threshold, zero grads without updating
        # Only applied POST-WARMUP (gradients naturally high at initialization)
        # Prevents exploding gradients from corrupting optimizer state
        if args.grad_skip > 0.0 and step > args.warmup_steps:
            grad_norm = optimizer.compute_grad_norm()
            if grad_norm > args.grad_skip:
                optimizer.zero_grads()
            else:
                grad_norm = optimizer.step()
        else:
            # Fused: grad clip + AdamW update + zero_grad + FP16 cast (2 kernel launches)
            grad_norm = optimizer.step()

        gpu.sync()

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
                    save_checkpoint(model, best_path, config=config,
                                    step=step, optimizer=optimizer)
                    print(f"  New best! Saved to {best_path} "
                          f"({time.time()-t0:.1f}s)")
            print()

        # Periodic checkpoint save
        if step % args.save_interval == 0 and step % args.eval_interval != 0:
            t0 = time.time()
            ckpt_path = os.path.join(args.checkpoint_dir, f"step_{step}.npz")
            save_checkpoint(model, ckpt_path, config=config,
                            step=step, optimizer=optimizer)
            print(f"  [Save] Step {step} checkpoint → {ckpt_path} "
                  f"({time.time()-t0:.1f}s)")

    # --- Final checkpoint ---
    gpu.sync()
    t0 = time.time()
    save_checkpoint(model, final_path, config=config,
                    step=total_steps, optimizer=optimizer)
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
