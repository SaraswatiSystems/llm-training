"""
Token and Positional Embeddings — NumPy backend with manual backpropagation.

Forward:
  output = token_embed[token_ids] + pos_embed[0:seq_len]

Backward:
  Gradients are scattered back to the embedding rows that were looked up.
"""

import numpy as np
import sys
sys.path.insert(0, __file__.rsplit("/", 2)[0])
import tensor_ops as T


class Embedding:
    def __init__(self, vocab_size, d_model, max_seq_len, dropout=0.1):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.dropout = dropout

        # Token embedding: (vocab_size, d_model)
        std = d_model ** -0.5
        self.token_weight = T.randn([vocab_size, d_model], std=std)

        # Positional embedding: (max_seq_len, d_model)
        self.pos_weight = T.randn([max_seq_len, d_model], std=0.02)

        # Gradients
        self.d_token_weight = T.zeros([vocab_size, d_model])
        self.d_pos_weight = T.zeros([max_seq_len, d_model])

        # Cache
        self._cache = None

    def parameters(self):
        return [
            (self.token_weight, self.d_token_weight),
            (self.pos_weight, self.d_pos_weight),
        ]

    def forward(self, token_ids, training=True):
        """
        Args:
            token_ids: 2D array of ints (B, S)
            training: whether to apply dropout

        Returns:
            output: 3D ndarray (B, S, D)
        """
        token_ids = np.asarray(token_ids, dtype=np.int64)
        B, S = token_ids.shape

        # Fancy indexing: (B, S, D)
        output = self.token_weight[token_ids] + self.pos_weight[:S]

        # Dropout during training
        if training and self.dropout > 0:
            mask = (np.random.random((B, S, self.d_model)) >= self.dropout).astype(np.float64)
            scale = 1.0 / (1.0 - self.dropout)
            output = output * mask * scale

        self._cache = (token_ids, B, S)
        return output

    def backward(self, grad_out):
        """
        Args:
            grad_out: 3D ndarray (B, S, D)

        Returns:
            None (embeddings are the first layer, no upstream gradient needed)
        """
        token_ids, B, S = self._cache
        grad_out = np.asarray(grad_out, dtype=np.float64)

        # Scatter gradient to the token embedding rows
        np.add.at(self.d_token_weight, token_ids, grad_out)

        # Scatter gradient to the positional embedding rows
        # grad_out is (B, S, D), sum over batch -> (S, D)
        self.d_pos_weight[:S] += grad_out.sum(axis=0)
