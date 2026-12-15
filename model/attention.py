"""
Multi-Head Self-Attention — NumPy backend with manual backpropagation.

Forward:
  Q, K, V = x @ W_q + b_q, x @ W_k + b_k, x @ W_v + b_v
  Split into heads: (B, S, D) -> (B, H, S, d_k)
  scores = Q @ K^T / sqrt(d_k)
  if mask: scores[masked] = -inf
  attn_weights = softmax(scores)
  attn_out = attn_weights @ V
  Concat heads: (B, H, S, d_k) -> (B, S, D)
  output = attn_out @ W_o + b_o

Backward:
  Reverse each step, computing gradients for all weights.
"""

import math
import numpy as np
import sys
sys.path.insert(0, __file__.rsplit("/", 2)[0])
import tensor_ops as T


def create_causal_mask(seq_len):
    """
    Create causal mask: True = blocked.
    Shape: (seq_len, seq_len)
    mask[i][j] = True if j > i (can't attend to future)
    """
    return np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)


class MultiHeadAttention:
    def __init__(self, d_model, n_heads, dropout=0.0):
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.dropout = dropout

        # Projection weights
        self.W_q = T.xavier_uniform([d_model, d_model])
        self.W_k = T.xavier_uniform([d_model, d_model])
        self.W_v = T.xavier_uniform([d_model, d_model])
        self.W_o = T.xavier_uniform([d_model, d_model])

        # Biases
        self.b_q = np.zeros(d_model, dtype=np.float64)
        self.b_k = np.zeros(d_model, dtype=np.float64)
        self.b_v = np.zeros(d_model, dtype=np.float64)
        self.b_o = np.zeros(d_model, dtype=np.float64)

        # Gradients
        self.dW_q = T.zeros([d_model, d_model])
        self.dW_k = T.zeros([d_model, d_model])
        self.dW_v = T.zeros([d_model, d_model])
        self.dW_o = T.zeros([d_model, d_model])
        self.db_q = np.zeros(d_model, dtype=np.float64)
        self.db_k = np.zeros(d_model, dtype=np.float64)
        self.db_v = np.zeros(d_model, dtype=np.float64)
        self.db_o = np.zeros(d_model, dtype=np.float64)

        self._cache = None

    def parameters(self):
        return [
            (self.W_q, self.dW_q), (self.b_q, self.db_q),
            (self.W_k, self.dW_k), (self.b_k, self.db_k),
            (self.W_v, self.dW_v), (self.b_v, self.db_v),
            (self.W_o, self.dW_o), (self.b_o, self.db_o),
        ]

    def forward(self, x, mask=None, training=True):
        """
        Args:
            x: (B, S, D)
            mask: (S, S) boolean — True means blocked
            training: whether to apply dropout
        Returns:
            output: (B, S, D)
        """
        x = np.asarray(x, dtype=np.float64)
        B, S, D = x.shape
        H = self.n_heads
        dk = self.d_k

        # --- Project Q, K, V: (B,S,D) @ (D,D) + bias -> (B,S,D) ---
        Q = x @ self.W_q + self.b_q
        K = x @ self.W_k + self.b_k
        V = x @ self.W_v + self.b_v

        # --- Reshape to multi-head: (B,S,D) -> (B,H,S,dk) ---
        Q_heads = Q.reshape(B, S, H, dk).transpose(0, 2, 1, 3)
        K_heads = K.reshape(B, S, H, dk).transpose(0, 2, 1, 3)
        V_heads = V.reshape(B, S, H, dk).transpose(0, 2, 1, 3)

        # --- Scaled dot-product attention per head ---
        scale = 1.0 / math.sqrt(dk)

        # scores: (B,H,S,S) = Q_heads @ K_heads^T
        scores = np.matmul(Q_heads, K_heads.transpose(0, 1, 3, 2)) * scale

        # Apply mask
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            scores = np.where(mask, -1e9, scores)

        # Softmax along last dim
        attn_weights = T.softmax(scores)  # (B,H,S,S)

        # Dropout on attention weights
        drop_mask = None
        if training and self.dropout > 0:
            drop_mask = (np.random.random((B, H, S, S)) >= self.dropout).astype(np.float64)
            scale_drop = 1.0 / (1.0 - self.dropout)
            drop_mask *= scale_drop
            attn_weights = attn_weights * drop_mask

        # attn_out: (B,H,S,dk) = attn_weights @ V_heads
        attn_out = np.matmul(attn_weights, V_heads)

        # --- Merge heads: (B,H,S,dk) -> (B,S,D) ---
        merged = attn_out.transpose(0, 2, 1, 3).reshape(B, S, D)

        # --- Output projection: (B,S,D) @ (D,D) + bias ---
        output = merged @ self.W_o + self.b_o

        self._cache = (x, Q_heads, K_heads, V_heads,
                       scores, attn_weights, merged,
                       mask, drop_mask, training)
        return output

    def backward(self, grad_out):
        """
        Args:
            grad_out: (B, S, D)
        Returns:
            grad_x: (B, S, D)
        """
        (x, Q_heads, K_heads, V_heads,
         scores, attn_weights, merged,
         mask, drop_mask, training) = self._cache

        grad_out = np.asarray(grad_out, dtype=np.float64)
        B, S, D = x.shape
        H = self.n_heads
        dk = self.d_k
        scale = 1.0 / math.sqrt(dk)

        # --- d output projection: output = merged @ W_o + b_o ---
        self.dW_o += np.einsum('bsi,bsj->ij', merged, grad_out)
        self.db_o += grad_out.sum(axis=(0, 1))

        # d_merged = grad_out @ W_o^T
        d_merged = grad_out @ self.W_o.T  # (B, S, D)

        # --- d merge heads: (B,S,D) -> (B,H,S,dk) ---
        d_attn_out = d_merged.reshape(B, S, H, dk).transpose(0, 2, 1, 3)

        # --- d attn_out = attn_weights @ V_heads ---
        d_attn_weights = np.matmul(d_attn_out, V_heads.transpose(0, 1, 3, 2))
        d_V_heads = np.matmul(attn_weights.transpose(0, 1, 3, 2), d_attn_out)

        # --- d dropout on attn_weights ---
        if training and self.dropout > 0 and drop_mask is not None:
            d_attn_weights = d_attn_weights * drop_mask

        # --- d softmax ---
        dot = (d_attn_weights * attn_weights).sum(axis=-1, keepdims=True)
        d_scores = attn_weights * (d_attn_weights - dot)

        # --- d scaling ---
        d_scores = d_scores * scale

        # --- d matmul: scores_raw = Q_heads @ K_heads^T ---
        d_Q_heads = np.matmul(d_scores, K_heads)
        d_K_heads = np.matmul(d_scores.transpose(0, 1, 3, 2), Q_heads)

        # --- d split heads: (B,H,S,dk) -> (B,S,D) ---
        dQ = d_Q_heads.transpose(0, 2, 1, 3).reshape(B, S, D)
        dK = d_K_heads.transpose(0, 2, 1, 3).reshape(B, S, D)
        dV = d_V_heads.transpose(0, 2, 1, 3).reshape(B, S, D)

        # --- d projections: Q = x @ W_q + b_q ---
        grad_x = np.zeros_like(x)

        for dProj, W, dW, db in [
            (dQ, self.W_q, self.dW_q, self.db_q),
            (dK, self.W_k, self.dW_k, self.db_k),
            (dV, self.W_v, self.dW_v, self.db_v),
        ]:
            dW += np.einsum('bsi,bsj->ij', x, dProj)
            db += dProj.sum(axis=(0, 1))
            grad_x += dProj @ W.T

        return grad_x
