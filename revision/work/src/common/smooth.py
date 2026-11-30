"""Gaussian smoothing and per-image correlation for element maps.

Raw EDS maps are low-count photon images: most pixel-to-pixel variation is
shot noise that no model can predict. Maps are therefore compared after a
light Gaussian smoothing (sigma in pixels at 224x224), and the headline
number is the per-image, per-element Pearson r between smoothed maps.
"""
import math

import torch
import torch.nn.functional as F


def _kernel(sigma, device, dtype):
    r = max(1, int(math.ceil(3 * sigma)))
    x = torch.arange(-r, r + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum(), r


def gblur(x, sigma):
    """x (..., H, W) -> Gaussian-smoothed, reflect padding. sigma<=0: identity."""
    if sigma is None or sigma <= 0:
        return x
    shp = x.shape
    y = x.reshape(-1, 1, shp[-2], shp[-1])
    k, r = _kernel(sigma, x.device, x.dtype)
    y = F.pad(y, (r, r, 0, 0), mode='reflect')
    y = F.conv2d(y, k.view(1, 1, 1, -1))
    y = F.pad(y, (0, 0, r, r), mode='reflect')
    y = F.conv2d(y, k.view(1, 1, -1, 1))
    return y.reshape(shp)


def per_image_pearson(pred, target, eps=1e-8):
    """pred, target (N, E, H, W) -> r (N, E): Pearson over pixels of each image/element."""
    p = pred.flatten(2).float()
    t = target.flatten(2).float()
    p = p - p.mean(-1, keepdim=True)
    t = t - t.mean(-1, keepdim=True)
    num = (p * t).sum(-1)
    den = (p.pow(2).sum(-1) * t.pow(2).sum(-1)).sqrt()
    r = num / (den + eps)
    return torch.where(den > eps, r, torch.zeros_like(r))


def image_r_summary(pred, target, sigmas=(0, 2, 4)):
    """Mean per-image r (overall and per element) at several smoothing levels."""
    from data.constants import ELEMENTS
    out = {}
    for s in sigmas:
        r = per_image_pearson(gblur(pred, s), gblur(target, s))
        out[f'img_r_s{s}'] = float(r.mean())
        out[f'img_r_s{s}_per_element'] = {e: float(r[:, i].mean()) for i, e in enumerate(ELEMENTS)}
        out[f'img_r_s{s}_min_element'] = float(r.mean(0).min())
    return out
