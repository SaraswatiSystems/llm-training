"""
generate_gpu.py — Generate text from a checkpoint written by training/train_gpt2_gpu.py.

The model shape is read from the checkpoint, so only the checkpoint path is needed.
The tokenizer is taken from the checkpoint's directory unless --tokenizer is given.

Usage (from the repository root):
  python scripts/generate_gpu.py --checkpoint checkpoints/gpt2_gpu/best.npz --prompt "The "
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.gpt_gpu import GPTGpu                         # noqa: E402
from model.save_load_gpu import load_checkpoint          # noqa: E402
from tokenizer import BPETokenizer                       # noqa: E402
from training.train_gpt2_gpu import generate_text_gpu    # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Generate text from a GPU checkpoint (.npz)")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, default=None,
                        help="tokenizer.json (default: next to the checkpoint)")
    parser.add_argument("--prompt", type=str, default="The ")
    parser.add_argument("--max_new_tokens", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.temperature <= 0:
        sys.exit("ERROR: --temperature must be greater than 0.")
    if not os.path.exists(args.checkpoint):
        sys.exit(f"ERROR: checkpoint not found: {args.checkpoint}")
    tok_path = args.tokenizer or os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)),
                                              "tokenizer.json")
    if not os.path.exists(tok_path):
        sys.exit(f"ERROR: tokenizer not found: {tok_path} (pass --tokenizer)")

    with np.load(args.checkpoint) as data:
        if "config" not in data.files:
            sys.exit("ERROR: this checkpoint has no saved model config; "
                     "it was not written by training/train_gpt2_gpu.py.")
        config = json.loads(data["config"].tobytes().decode("utf-8"))

    if args.seed is not None:
        np.random.seed(args.seed)

    tokenizer = BPETokenizer()
    tokenizer.load(tok_path)
    model = GPTGpu.from_config(config)
    load_checkpoint(model, args.checkpoint)

    for _ in range(args.num_samples):
        print(generate_text_gpu(model, tokenizer, args.prompt,
                                max_tokens=args.max_new_tokens, temperature=args.temperature))


if __name__ == "__main__":
    main()
