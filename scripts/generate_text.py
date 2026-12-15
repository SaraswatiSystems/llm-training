"""
generate_text.py — GPT text generation with NumPy backend.

Supports:
  - Greedy decoding (temperature=0)
  - Temperature scaling
  - Top-k sampling
  - Top-p (nucleus) sampling

Usage:
  python3 scripts/generate_text.py --checkpoint checkpoints/best_gpt.json --prompt "The "
  python3 scripts/generate_text.py --checkpoint checkpoints/best_gpt.json --prompt "Once upon" --temperature 0.8 --top_k 10
  python3 scripts/generate_text.py --checkpoint checkpoints/best_gpt.json --prompt "The village" --top_p 0.9
"""

import argparse
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tensor_ops as T
from model.gpt import GPT
from model.save_load import load_model
from tokenizer import BPETokenizer


def sample_from_logits(logits_1d, temperature=1.0, top_k=0, top_p=0.0):
    """
    Sample a token index from logits with temperature, top-k, and top-p.

    Args:
        logits_1d: 1D ndarray of floats (vocab_size,)
        temperature: Scaling factor (0 = greedy, >1 = more random)
        top_k: If > 0, only sample from top-k tokens
        top_p: If > 0, use nucleus sampling

    Returns:
        int: sampled token index
    """
    logits_1d = np.asarray(logits_1d, dtype=np.float64)
    V = len(logits_1d)

    # Greedy
    if temperature == 0.0:
        return int(np.argmax(logits_1d))

    # Temperature scaling
    scaled = logits_1d / temperature

    # Softmax
    probs = T._softmax_1d(scaled)

    # Top-k filtering
    if top_k > 0 and top_k < V:
        top_indices = set(T.top_k_indices(probs, top_k))
        mask = np.zeros(V, dtype=np.float64)
        for i in top_indices:
            mask[i] = 1.0
        probs = probs * mask

    # Top-p (nucleus) filtering
    if top_p > 0.0 and top_p < 1.0:
        mask = T.top_p_mask(probs, top_p)
        probs = probs * mask.astype(np.float64)

    # Re-normalize
    total = float(probs.sum())
    if total <= 0:
        return int(np.argmax(logits_1d))
    probs = probs / total

    # Weighted random sampling
    r = random.random()
    cumsum = 0.0
    for i in range(V):
        cumsum += probs[i]
        if cumsum >= r:
            return i
    return V - 1


def generate(model, prompt_ids, max_new_tokens, max_seq_len,
             temperature=1.0, top_k=0, top_p=0.0):
    """
    Autoregressive text generation.

    Args:
        model: GPT model
        prompt_ids: list of int (prompt token ids)
        max_new_tokens: how many tokens to generate
        max_seq_len: model's max context length
        temperature, top_k, top_p: sampling parameters

    Returns:
        list of int: full sequence (prompt + generated)
    """
    gen_ids = list(prompt_ids)

    for _ in range(max_new_tokens):
        # Take last max_seq_len tokens as context
        ctx = gen_ids[-max_seq_len:]
        inp = np.array([ctx], dtype=np.int64)

        logits = model.forward(inp, training=False)
        last_logits = logits[0, -1]  # (V,)

        next_id = sample_from_logits(
            last_logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        gen_ids.append(next_id)

    return gen_ids


def main():
    parser = argparse.ArgumentParser(description="Generate text with GPT — NumPy Backend")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint JSON")
    parser.add_argument("--tokenizer", type=str, default=None,
                        help="Path to tokenizer JSON (default: checkpoints/tokenizer.json)")
    parser.add_argument("--prompt", type=str, default="The ",
                        help="Text prompt to start generation")
    parser.add_argument("--max_new_tokens", type=int, default=50,
                        help="Number of tokens to generate")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Sampling temperature (0=greedy)")
    parser.add_argument("--top_k", type=int, default=0,
                        help="Top-k sampling (0=disabled)")
    parser.add_argument("--top_p", type=float, default=0.0,
                        help="Top-p nucleus sampling (0=disabled)")
    parser.add_argument("--num_samples", type=int, default=1,
                        help="Number of samples to generate")

    args = parser.parse_args()

    # Load tokenizer
    tok_path = args.tokenizer or os.path.join(
        os.path.dirname(args.checkpoint), "tokenizer.json"
    )
    print(f"Loading tokenizer from: {tok_path}")
    tokenizer = BPETokenizer()
    tokenizer.load(tok_path)
    print(f"  Vocabulary size: {len(tokenizer)}")

    # Load checkpoint to get config
    print(f"Loading checkpoint from: {args.checkpoint}")
    with open(args.checkpoint, 'r') as f:
        data = json.load(f)
    config = data['config']
    step = data.get('step', '?')
    print(f"  Config: d_model={config['d_model']}, n_heads={config['n_heads']}, "
          f"n_layers={config['n_layers']}, step={step}")

    # Build and load model
    model = GPT.from_config(config)
    load_model(model, args.checkpoint)
    print(f"  Parameters: {model.count_parameters():,}")

    # Encode prompt
    prompt_ids = tokenizer.encode(args.prompt)
    print(f"\nPrompt: '{args.prompt}'")
    print(f"  Token IDs: {prompt_ids}")
    print(f"  Sampling: temperature={args.temperature}, "
          f"top_k={args.top_k}, top_p={args.top_p}")
    print()

    # Generate
    for i in range(args.num_samples):
        gen_ids = generate(
            model, prompt_ids,
            max_new_tokens=args.max_new_tokens,
            max_seq_len=config['max_seq_len'],
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )
        text = tokenizer.decode(gen_ids)
        if args.num_samples > 1:
            print(f"  [{i+1}] {text}")
        else:
            print(f"  {text}")


if __name__ == "__main__":
    main()
