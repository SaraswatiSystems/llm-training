"""
AdamW Optimizer — NumPy backend.

For each parameter and its gradient at step t:
  m = beta1 * m + (1-beta1) * grad
  v = beta2 * v + (1-beta2) * grad^2
  m_hat = m / (1 - beta1^t)
  v_hat = v / (1 - beta2^t)
  param -= lr * m_hat / (sqrt(v_hat) + eps)
  param -= lr * weight_decay * param   (decoupled weight decay)
"""

import numpy as np


class AdamW:
    def __init__(self, param_groups, lr=1e-3, betas=(0.9, 0.999),
                 eps=1e-8, weight_decay=0.01):
        """
        Args:
            param_groups: list of (param, grad) tuples from model.parameters()
            lr: learning rate
            betas: (beta1, beta2)
            eps: numerical stability
            weight_decay: decoupled weight decay
        """
        self.param_groups = param_groups
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0

        # Initialize moment estimates (same shape as each param)
        self.m = []
        self.v = []
        for param, grad in self.param_groups:
            self.m.append(np.zeros_like(param, dtype=np.float64))
            self.v.append(np.zeros_like(param, dtype=np.float64))

    def step(self):
        """Perform one optimization step."""
        self.t += 1
        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t

        for idx, (param, grad) in enumerate(self.param_groups):
            g = np.asarray(grad, dtype=np.float64)

            # Update moments
            self.m[idx] = self.beta1 * self.m[idx] + (1.0 - self.beta1) * g
            self.v[idx] = self.beta2 * self.v[idx] + (1.0 - self.beta2) * g * g

            # Bias-corrected moments
            m_hat = self.m[idx] / bc1
            v_hat = self.v[idx] / bc2

            # Adam update
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

            # Weight decay
            if self.weight_decay > 0:
                param -= self.lr * self.weight_decay * param

    def set_lr(self, lr):
        self.lr = lr
