"""Photometric augmentation of the SEM input (training only, SEM only; shared by the model and the baselines).

photo_aug(sem) takes an ImageNet-normalised [3,H,W] tensor and returns one. The operations act on grey levels in
[0,1] with the same random parameters for the three channels (the SEM images are grey), in this order:
  gamma       p = 0.5   x ** g, g log-uniform in [0.7, 1/0.7]
  contrast    p = 0.8   (x - image mean) * c + image mean, c uniform in [0.7, 1.3]
  brightness  p = 0.8   x + b, b uniform in [-0.15, 0.15]
  blur        p = 0.3   Gaussian, sigma uniform in [0.3, 1.5] px at 448 px (scaled with the image height)
  noise       p = 0.5   additive Gaussian, one field for all channels, std uniform in [0.01, 0.05]
and the result is clipped to [0,1]. Random numbers come from torch (seeded per DataLoader worker).
"""
import math

import torch

from data.constants import IMAGENET_MEAN, IMAGENET_STD
from common.smooth import gblur

GAMMA, CONTRAST, BRIGHTNESS, BLUR_SIGMA, NOISE_STD = (0.7, 1 / 0.7), (0.7, 1.3), (-0.15, 0.15), (0.3, 1.5), (0.01, 0.05)
P_GAMMA, P_CONTRAST, P_BRIGHTNESS, P_BLUR, P_NOISE = 0.5, 0.8, 0.8, 0.3, 0.5


def _u(lo, hi):
    return lo + (hi - lo) * float(torch.rand(()))


def photo_aug(sem: torch.Tensor) -> torch.Tensor:
    assert sem.dim() == 3 and sem.shape[0] == 3, sem.shape
    mean = torch.tensor(IMAGENET_MEAN, dtype=sem.dtype, device=sem.device)[:, None, None]
    std = torch.tensor(IMAGENET_STD, dtype=sem.dtype, device=sem.device)[:, None, None]
    x = (sem * std + mean).clamp(0, 1)
    if torch.rand(()) < P_GAMMA:
        x = x ** math.exp(_u(math.log(GAMMA[0]), math.log(GAMMA[1])))
    if torch.rand(()) < P_CONTRAST:
        m = x.mean()
        x = (x - m) * _u(*CONTRAST) + m
    if torch.rand(()) < P_BRIGHTNESS:
        x = x + _u(*BRIGHTNESS)
    if torch.rand(()) < P_BLUR:
        x = gblur(x, _u(*BLUR_SIGMA) * x.shape[-2] / 448.0)
    if torch.rand(()) < P_NOISE:
        x = x + torch.randn((1,) + x.shape[-2:], dtype=x.dtype, device=x.device) * _u(*NOISE_STD)
    return (x.clamp(0, 1) - mean) / std
