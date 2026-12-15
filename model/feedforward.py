"""
Position-wise Feed-Forward Network — NumPy backend with manual backpropagation.

Forward:
  hidden = GELU(x @ W1 + b1)
  output = hidden @ W2 + b2

Backward:
  Reverse through linear layers and GELU activation.
"""

import numpy as np
import sys
sys.path.insert(0, __file__.rsplit("/", 2)[0])
import tensor_ops as T


class FeedForward:
    def __init__(self, d_model, d_ff, dropout=0.0):
        self.d_model = d_model
        self.d_ff = d_ff
        self.dropout = dropout

        # Weights
        self.W1 = T.xavier_uniform([d_model, d_ff])
        self.b1 = np.zeros(d_ff, dtype=np.float64)
        self.W2 = T.xavier_uniform([d_ff, d_model])
        self.b2 = np.zeros(d_model, dtype=np.float64)

        # Gradients
        self.dW1 = T.zeros([d_model, d_ff])
        self.db1 = np.zeros(d_ff, dtype=np.float64)
        self.dW2 = T.zeros([d_ff, d_model])
        self.db2 = np.zeros(d_model, dtype=np.float64)

        self._cache = None

    def parameters(self):
        return [
            (self.W1, self.dW1), (self.b1, self.db1),
            (self.W2, self.dW2), (self.b2, self.db2),
        ]

    def forward(self, x, training=True):
        """
        Args:
            x: (B, S, d_model)
        Returns:
            output: (B, S, d_model)
        """
        x = np.asarray(x, dtype=np.float64)

        # hidden_pre = x @ W1 + b1  -> (B, S, d_ff)
        hidden_pre = x @ self.W1 + self.b1

        # hidden = GELU(hidden_pre)
        hidden = T.gelu(hidden_pre)

        # Dropout after activation
        drop_mask1 = None
        if training and self.dropout > 0:
            hidden, drop_mask1 = _apply_dropout(hidden, self.dropout)

        # output_pre = hidden @ W2 + b2  -> (B, S, d_model)
        output = hidden @ self.W2 + self.b2

        # Dropout after second linear
        drop_mask2 = None
        if training and self.dropout > 0:
            output, drop_mask2 = _apply_dropout(output, self.dropout)

        self._cache = (x, hidden_pre, hidden, drop_mask1, drop_mask2, training)
        return output

    def backward(self, grad_out):
        """
        Args:
            grad_out: (B, S, d_model)
        Returns:
            grad_x: (B, S, d_model)
        """
        x, hidden_pre, hidden, drop_mask1, drop_mask2, training = self._cache
        grad_out = np.asarray(grad_out, dtype=np.float64)

        # d dropout2
        if training and self.dropout > 0 and drop_mask2 is not None:
            grad_out = grad_out * drop_mask2

        # d output = hidden @ W2 + b2
        self.dW2 += np.einsum('bsi,bsj->ij', hidden, grad_out)
        self.db2 += grad_out.sum(axis=(0, 1))

        d_hidden = grad_out @ self.W2.T  # (B, S, d_ff)

        # d dropout1
        if training and self.dropout > 0 and drop_mask1 is not None:
            d_hidden = d_hidden * drop_mask1

        # d GELU
        d_hidden_pre = T.gelu_backward(hidden_pre, d_hidden)

        # d hidden_pre = x @ W1 + b1
        self.dW1 += np.einsum('bsi,bsj->ij', x, d_hidden_pre)
        self.db1 += d_hidden_pre.sum(axis=(0, 1))

        grad_x = d_hidden_pre @ self.W1.T  # (B, S, d_model)

        return grad_x


def _apply_dropout(x, rate):
    """Apply inverted dropout, return (output, mask_scales)."""
    mask = (np.random.random(x.shape) >= rate).astype(np.float64)
    scale = 1.0 / (1.0 - rate)
    mask *= scale
    return x * mask, mask
