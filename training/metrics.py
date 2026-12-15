"""
Training Metrics Tracker — pure Python.

Tracks loss history, computes perplexity, and provides summaries.
"""

import math
import json


class MetricsTracker:
    def __init__(self):
        self.train_losses = []
        self.val_losses = []
        self.learning_rates = []
        self.grad_norms = []
        self.steps = []

    def log_train(self, step, loss, lr=None, grad_norm=None):
        """Log a training step."""
        self.steps.append(step)
        self.train_losses.append(loss)
        if lr is not None:
            self.learning_rates.append(lr)
        if grad_norm is not None:
            self.grad_norms.append(grad_norm)

    def log_val(self, step, loss):
        """Log a validation result."""
        self.val_losses.append((step, loss))

    @staticmethod
    def perplexity(loss):
        """Compute perplexity from cross-entropy loss."""
        try:
            return math.exp(loss)
        except OverflowError:
            return float('inf')

    def avg_loss(self, last_n=10):
        """Average training loss over the last n steps."""
        if not self.train_losses:
            return 0.0
        window = self.train_losses[-last_n:]
        return sum(window) / len(window)

    def best_val_loss(self):
        """Return the best (lowest) validation loss seen."""
        if not self.val_losses:
            return float('inf')
        return min(loss for _, loss in self.val_losses)

    def summary(self):
        """Return a summary string of training progress."""
        lines = []
        if self.train_losses:
            lines.append(f"Train loss (latest):  {self.train_losses[-1]:.4f}")
            lines.append(f"Train loss (avg 10):  {self.avg_loss(10):.4f}")
            lines.append(f"Train perplexity:     {self.perplexity(self.train_losses[-1]):.2f}")
        if self.val_losses:
            best_step, best_loss = min(self.val_losses, key=lambda x: x[1])
            lines.append(f"Best val loss:        {best_loss:.4f} (step {best_step})")
            lines.append(f"Best val perplexity:  {self.perplexity(best_loss):.2f}")
        if self.steps:
            lines.append(f"Total steps logged:   {len(self.steps)}")
        return "\n".join(lines)

    def save(self, path):
        """Save metrics to a JSON file."""
        data = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'learning_rates': self.learning_rates,
            'grad_norms': self.grad_norms,
            'steps': self.steps,
        }
        with open(path, 'w') as f:
            json.dump(data, f)

    def load(self, path):
        """Load metrics from a JSON file."""
        with open(path, 'r') as f:
            data = json.load(f)
        self.train_losses = data.get('train_losses', [])
        self.val_losses = data.get('val_losses', [])
        self.learning_rates = data.get('learning_rates', [])
        self.grad_norms = data.get('grad_norms', [])
        self.steps = data.get('steps', [])
