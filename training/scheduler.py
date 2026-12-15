"""
Cosine Warmup Learning Rate Scheduler — pure Python.

Phase 1 (warmup):  lr = base_lr * (step / warmup_steps)
Phase 2 (cosine):  lr = min_lr + 0.5 * (base_lr - min_lr) * (1 + cos(pi * progress))
"""

import math


class CosineWarmupScheduler:
    def __init__(self, base_lr, warmup_steps, max_steps, min_lr=0.0):
        self.base_lr = base_lr
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.min_lr = min_lr

    def get_lr(self, step):
        if step < self.warmup_steps:
            return self.base_lr * (step / max(1, self.warmup_steps))
        elif step >= self.max_steps:
            return self.min_lr
        else:
            progress = (step - self.warmup_steps) / max(1, self.max_steps - self.warmup_steps)
            cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
            return self.min_lr + (self.base_lr - self.min_lr) * cosine_factor
