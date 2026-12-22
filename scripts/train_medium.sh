#!/bin/bash
# Train GPT-2 Medium (311M params) on a pre-tokenised corpus (100,000 steps).
#
# Config: d_model=1024, n_heads=16, n_layers=24, d_ff=4096
# Batch: B=8, S=256 (2,048 tokens/step)
#
# Measured (2026-03-14; predates the four 2026-12-17 gradient fixes, not re-measured):
# 129 ms/step at B=8 (15,866 tok/s), 9.8 GB VRAM on an RTX 3090.
#
# Recipe = the Medium paired A/B comparison of 2026-12-17: B=8, LR 1e-4, warm-up 500,
# weight decay 0.01 and dropout 0.1 (the trainer defaults, written out here),
# grad_clip 1.0, --max_iters 100000 (also the cosine denominator), --seed 1.
# Differences from the A/B command: --grad_skip 10.0 (A/B: 100; acts only after warm-up),
# eval every 1000 (A/B: 500), save every 10000 (A/B: never). Logs every 10 steps.
# No --fp16_cache, no --bf16_mv (the A/B used neither).
#
# Unpacked (no --pack_docs). The trainer prints "Sequence packing: disabled (no EOS
# separators)" when it finds no EOS in the first 10,000 tokens of the file.
#
# Environment variables:
#   PYTHON          interpreter (default: python3; a venv/ in the repo root is activated if present)
#   TOKEN_FILE      binary token file (default: data/wikipedia/wikipedia_en.tokens)
#   TOKENIZER       tokenizer.json the token file was encoded with (required for a new
#                   checkpoint directory; no default)
#   CHECKPOINT_DIR  output directory (default: a new dated directory under checkpoints/)
#
# Memory: this script sets no cap. On a shared machine launch it capped, e.g.
#   systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 --quiet \
#     timeout 12h scripts/train_medium.sh > train_medium.log 2>&1

set -e
cd "$(dirname "$0")/.."
if [ -f venv/bin/activate ]; then source venv/bin/activate; fi
PYTHON="${PYTHON:-python3}"

# A fresh run refuses (exit 2) to start in a directory that already holds
# best.npz / final.npz / step_<N>.npz, so the default is a new dated directory.
# A relative CHECKPOINT_DIR is taken from the repo root (the script cd's there).
# To resume: CHECKPOINT_DIR=<existing dir> scripts/train_medium.sh --resume <existing dir>/best.npz
CHECKPOINT_DIR="${CHECKPOINT_DIR:-checkpoints/gpt2_medium_$(date -u +%Y%m%d_%H%M%S)}"
TOKEN_FILE="${TOKEN_FILE:-data/wikipedia/wikipedia_en.tokens}"
# No check of TOKEN_FILE here: a caller may pass its own --token_file after the
# defaults, and the trainer itself exits 2 with a one-line error if the file is missing.
# The token file was encoded with this tokenizer (V=8192). With --token_file the
# trainer needs tokenizer.json inside the checkpoint directory and stops if it is
# missing, so a new directory gets a copy. An existing one is never replaced.
TOKENIZER="${TOKENIZER:-}"
if [ ! -e "$CHECKPOINT_DIR/tokenizer.json" ]; then
    if [ -z "$TOKENIZER" ]; then
        echo "ERROR: no tokenizer. Set TOKENIZER=<path to the tokenizer.json that encoded $TOKEN_FILE>," >&2
        echo "       or put tokenizer.json into CHECKPOINT_DIR ($CHECKPOINT_DIR)." >&2
        echo "       training/train_tokenizer.py trains one." >&2
        exit 2
    fi
    if [ ! -f "$TOKENIZER" ]; then
        echo "ERROR: tokenizer not found at $TOKENIZER" >&2
        exit 2
    fi
    mkdir -p "$CHECKPOINT_DIR"
    cp "$TOKENIZER" "$CHECKPOINT_DIR/tokenizer.json"
fi

# Total steps: 100,000 x 8 x 256 = 204.8M tokens (B=8, S=256)
# Later arguments win in argparse, so a flag given on the command line ("$@") overrides
# the value below.
"$PYTHON" training/train_gpt2_gpu.py \
    --d_model 1024 \
    --n_heads 16 \
    --n_layers 24 \
    --max_seq_len 256 \
    --vocab_size 8192 \
    --batch_size 8 \
    --learning_rate 1e-4 \
    --warmup_steps 500 \
    --weight_decay 0.01 \
    --grad_clip 1.0 \
    --grad_skip 10.0 \
    --grad_skip_abort 200 \
    --dropout 0.1 \
    --max_iters 100000 \
    --log_interval 10 \
    --eval_interval 1000 \
    --save_interval 10000 \
    --seed 1 \
    --checkpoint_dir "$CHECKPOINT_DIR" \
    --token_file "$TOKEN_FILE" \
    "$@"
