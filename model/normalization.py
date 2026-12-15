"""
Layer Normalization — NumPy backend with manual backpropagation.

Forward:
  mean = (1/d) * sum(x_i)
  var  = (1/d) * sum((x_i - mean)^2)
  x_norm = (x - mean) / sqrt(var + eps)
  output = gamma * x_norm + beta

Backward:
  Given dL/dout, compute dL/dgamma, dL/dbeta, dL/dx.
"""

import numpy as np
import sys
sys.path.insert(0, __file__.rsplit("/", 2)[0])
import tensor_ops as T


class LayerNorm:
    def __init__(self, d_model, eps=1e-5):
        self.d_model = d_model
        self.eps = eps
        self.gamma = np.ones(d_model, dtype=np.float64)
        self.beta = np.zeros(d_model, dtype=np.float64)

        # Gradients
        self.d_gamma = np.zeros(d_model, dtype=np.float64)
        self.d_beta = np.zeros(d_model, dtype=np.float64)

        # Cache for backward
        self._cache = None

    def parameters(self):
        return [(self.gamma, self.d_gamma), (self.beta, self.d_beta)]

    def forward(self, x):
        """
        Args:
            x: 3D ndarray (B, S, D)
        Returns:
            output: 3D ndarray (B, S, D)
        """
        x = np.asarray(x, dtype=np.float64)

        # Mean and variance along last dim
        mean = x.mean(axis=-1, keepdims=True)       # (B, S, 1)
        var = x.var(axis=-1, keepdims=True)          # (B, S, 1)
        inv_std = 1.0 / np.sqrt(var + self.eps)      # (B, S, 1)

        x_hat = (x - mean) * inv_std                  # (B, S, D)
        output = self.gamma * x_hat + self.beta        # (B, S, D)

        self._cache = (x, mean, inv_std, x_hat)
        return output

    def backward(self, grad_out):
        """
        Args:
            grad_out: 3D ndarray (B, S, D) — dL/doutput

        Returns:
            grad_x: 3D ndarray (B, S, D) — dL/dx
        """
        x, mean, inv_std, x_hat = self._cache
        grad_out = np.asarray(grad_out, dtype=np.float64)
        D = self.d_model

        # dL/dgamma, dL/dbeta — sum over (B, S)
        self.d_gamma += (grad_out * x_hat).sum(axis=(0, 1))
        self.d_beta += grad_out.sum(axis=(0, 1))

        # dL/dx_hat = grad_out * gamma
        dx_hat = grad_out * self.gamma  # (B, S, D)

        # dL/dx through layer norm
        # dx = inv_std/D * (D*dx_hat - sum(dx_hat) - x_hat*sum(dx_hat*x_hat))
        sum_dxhat = dx_hat.sum(axis=-1, keepdims=True)           # (B, S, 1)
        sum_dxhat_xhat = (dx_hat * x_hat).sum(axis=-1, keepdims=True)  # (B, S, 1)

        grad_x = inv_std / D * (D * dx_hat - sum_dxhat - x_hat * sum_dxhat_xhat)

        return grad_x
