"""8-fold dihedral test-time augmentation of the SEM-only baselines.

Same transforms, in the same order, as evaluate(tta=True) in src/e2e/train.py: rot90 by k = 0..3, then an optional
flip of the last axis; (k = 0, no flip) is the plain forward pass. The outputs are averaged in the standardised
concentration space.
"""
import torch

DIHEDRAL = [(k, fl) for k in range(4) for fl in (False, True)]   # the identity comes first


def dihedral(x, k, fl):
    x = torch.rot90(x, k, (-2, -1))
    return torch.flip(x, (-1,)) if fl else x


def predict(model, x, tta):
    """x (B,3,H,W) -> (plain, out): the plain forward pass and, if tta, the mean over the 8 transforms (else plain)."""
    plain = model(x).float()
    if not tta:
        return plain, plain
    return plain, torch.stack([plain] + [model(dihedral(x, k, fl)).float() for k, fl in DIHEDRAL[1:]]).mean(0)
