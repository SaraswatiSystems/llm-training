"""
Transformer Block — NumPy backend with manual backpropagation.

Pre-norm architecture:
  x = x + Attention(LayerNorm(x))
  x = x + FFN(LayerNorm(x))
"""

import numpy as np
import sys
sys.path.insert(0, __file__.rsplit("/", 2)[0])

from .normalization import LayerNorm
from .attention import MultiHeadAttention
from .feedforward import FeedForward


class TransformerBlock:
    def __init__(self, d_model, n_heads, d_ff, dropout=0.0):
        self.norm1 = LayerNorm(d_model)
        self.attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm2 = LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self._cache = None

    def parameters(self):
        params = []
        params.extend(self.norm1.parameters())
        params.extend(self.attention.parameters())
        params.extend(self.norm2.parameters())
        params.extend(self.ffn.parameters())
        return params

    def forward(self, x, mask=None, training=True):
        """
        Args:
            x: (B, S, D)
            mask: (S, S) causal mask
            training: whether to apply dropout
        Returns:
            output: (B, S, D)
        """
        x = np.asarray(x, dtype=np.float64)

        # --- Sub-layer 1: Attention with residual ---
        normed1 = self.norm1.forward(x)
        attn_out = self.attention.forward(normed1, mask=mask, training=training)
        x1 = x + attn_out

        # --- Sub-layer 2: FFN with residual ---
        normed2 = self.norm2.forward(x1)
        ffn_out = self.ffn.forward(normed2, training=training)
        x2 = x1 + ffn_out

        self._cache = (x, x1, normed1, normed2)
        return x2

    def backward(self, grad_out):
        """
        Args:
            grad_out: (B, S, D) — dL/dx2
        Returns:
            grad_x: (B, S, D) — dL/dx
        """
        x, x1, normed1, normed2 = self._cache

        # --- d sub-layer 2: x2 = x1 + ffn_out ---
        d_ffn_out = grad_out
        d_normed2 = self.ffn.backward(d_ffn_out)
        d_x1 = grad_out + self.norm2.backward(d_normed2)

        # --- d sub-layer 1: x1 = x + attn_out ---
        d_attn_out = d_x1
        d_normed1 = self.attention.backward(d_attn_out)
        d_x = d_x1 + self.norm1.backward(d_normed1)

        return d_x
