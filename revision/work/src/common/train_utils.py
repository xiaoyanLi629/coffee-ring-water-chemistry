"""Shared training utilities used by every trainer in the new pipeline."""
import copy
import random

import numpy as np
import torch


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_optimizer(params, lr=1e-4, wd=1e-4):
    return torch.optim.AdamW(params, lr=lr, weight_decay=wd)


def build_scheduler(opt, total_epochs: int):
    """Cosine annealing over the TOTAL number of epochs.

    The legacy Step-3 script rebuilt the scheduler after unfreezing with
    T_max = remaining epochs, which made its learning-rate decay faster than
    the baselines'. Every trainer now uses this single helper.
    """
    return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_epochs)


class EMA:
    """Exponential moving average of model weights (used for the CFM model).

    With `warmup=True` the effective decay ramps as min(decay, (1 + n) / (10 + n)),
    so the shadow tracks the model closely during the first few hundred updates
    instead of staying a mixture with the random initialisation.
    """

    def __init__(self, model, decay=0.999, warmup=True):
        self.decay = decay
        self.warmup = warmup
        self.n = 0
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n)) if self.warmup else self.decay
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(d).add_(p.detach(), alpha=1 - d)
        for s, b in zip(self.shadow.buffers(), model.buffers()):
            s.copy_(b)


class EarlyStopper:
    """Tracks a value to minimise; `step` returns True on improvement."""

    def __init__(self, patience: int):
        self.patience = patience
        self.best = float('inf')
        self.bad = 0

    def step(self, value: float) -> bool:
        if value < self.best:
            self.best, self.bad = value, 0
            return True
        self.bad += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.bad >= self.patience
