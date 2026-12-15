"""
GPT Model — NumPy backend decoder-only transformer with manual backpropagation.

Architecture:
  Input token ids
      |
  Token Embedding + Positional Embedding
      |
  N x Transformer Block (attention + FFN + norm + residuals)
      |
  Final Layer Norm
      |
  Linear projection to vocab logits (weight-tied with token embedding)
      |
  Output: logits over vocabulary
"""

import numpy as np
import sys
sys.path.insert(0, __file__.rsplit("/", 2)[0])

from .embedding import Embedding
from .transformer_block import TransformerBlock
from .normalization import LayerNorm
from .attention import create_causal_mask


class GPT:
    def __init__(self, vocab_size, d_model, n_heads, n_layers, d_ff,
                 max_seq_len, dropout=0.1):
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.vocab_size = vocab_size

        # Embedding
        self.embedding = Embedding(vocab_size, d_model, max_seq_len, dropout)

        # Transformer blocks
        self.blocks = [
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ]

        # Final layer norm
        self.final_norm = LayerNorm(d_model)

        # LM head bias (weight is tied with token embedding)
        self.lm_head_bias = np.zeros(vocab_size, dtype=np.float64)
        self.d_lm_head_bias = np.zeros(vocab_size, dtype=np.float64)

        self._cache = None

    def parameters(self):
        """Return list of (param, grad) tuples for all trainable parameters."""
        params = []
        params.extend(self.embedding.parameters())
        for block in self.blocks:
            params.extend(block.parameters())
        params.extend(self.final_norm.parameters())
        params.append((self.lm_head_bias, self.d_lm_head_bias))
        return params

    def forward(self, token_ids, training=True):
        """
        Args:
            token_ids: 2D array of ints (B, S)
            training: whether to apply dropout

        Returns:
            logits: 3D ndarray (B, S, vocab_size)
        """
        token_ids = np.asarray(token_ids, dtype=np.int64)
        B, S = token_ids.shape
        assert S <= self.max_seq_len

        # Step 1: Embed
        x = self.embedding.forward(token_ids, training=training)

        # Step 2: Causal mask
        mask = create_causal_mask(S)

        # Step 3: Transformer blocks
        for block in self.blocks:
            x = block.forward(x, mask=mask, training=training)

        # Step 4: Final norm
        x = self.final_norm.forward(x)

        # Step 5: Project to vocab (weight-tied)
        # logits = x @ token_weight^T + lm_head_bias
        # x: (B, S, D), token_weight: (V, D)
        logits = x @ self.embedding.token_weight.T + self.lm_head_bias

        self._cache = (token_ids, x)
        return logits

    def backward(self, grad_logits):
        """
        Args:
            grad_logits: 3D ndarray (B, S, vocab_size) — dL/dlogits

        Populates gradients on all parameters.
        """
        token_ids, x_final = self._cache
        grad_logits = np.asarray(grad_logits, dtype=np.float64)

        # --- d lm_head: logits = x @ token_weight^T + bias ---
        self.d_lm_head_bias += grad_logits.sum(axis=(0, 1))

        # d_x_final = grad_logits @ token_weight  (B,S,V) @ (V,D) -> (B,S,D)
        d_x = grad_logits @ self.embedding.token_weight

        # d_token_weight (via weight tying) = grad_logits^T @ x_final
        # (B,S,V)^T @ (B,S,D) -> sum over batch -> (V,D)
        self.embedding.d_token_weight += np.einsum('bsv,bsd->vd', grad_logits, x_final)

        # --- d final norm ---
        d_x = self.final_norm.backward(d_x)

        # --- d transformer blocks (reverse order) ---
        for block in reversed(self.blocks):
            d_x = block.backward(d_x)

        # --- d embedding ---
        self.embedding.backward(d_x)

    def zero_grad(self):
        """Zero all gradients."""
        for param, grad in self.parameters():
            grad[:] = 0.0

    def count_parameters(self):
        """Count total trainable parameters."""
        total = 0
        for param, grad in self.parameters():
            total += param.size
        return total

    @classmethod
    def from_config(cls, config):
        return cls(
            vocab_size=config['vocab_size'],
            d_model=config['d_model'],
            n_heads=config['n_heads'],
            n_layers=config['n_layers'],
            d_ff=config['d_ff'],
            max_seq_len=config['max_seq_len'],
            dropout=config.get('dropout', 0.1),
        )
