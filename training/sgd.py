"""
SGD Optimizer with Momentum — NumPy backend.

For each parameter at step t:
  velocity = momentum * velocity + grad
  param -= lr * velocity

With weight_decay (L2 regularization):
  param -= lr * weight_decay * param
"""

import numpy as np


class SGD:
    def __init__(self, param_groups, lr=0.01, momentum=0.0, weight_decay=0.0):
        """
        Args:
            param_groups: list of (param, grad) tuples from model.parameters()
            lr: learning rate
            momentum: momentum factor (0 = vanilla SGD)
            weight_decay: L2 weight decay
        """
        self.param_groups = param_groups
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay

        # Initialize velocity buffers
        self.velocities = []
        for param, grad in self.param_groups:
            self.velocities.append(np.zeros_like(param, dtype=np.float64))

    def step(self):
        """Perform one optimization step."""
        for idx, (param, grad) in enumerate(self.param_groups):
            g = np.asarray(grad, dtype=np.float64)

            if self.momentum > 0:
                self.velocities[idx] = self.momentum * self.velocities[idx] + g
                param -= self.lr * self.velocities[idx]
            else:
                param -= self.lr * g

            if self.weight_decay > 0:
                param -= self.lr * self.weight_decay * param

    def set_lr(self, lr):
        self.lr = lr
