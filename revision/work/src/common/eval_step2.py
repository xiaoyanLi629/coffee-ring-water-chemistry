"""Unified Step-2 scoring for deterministic and generative models.

Binary metrics (mIoU, F1 at threshold 0.1) come from `utils.unified_metrics`;
continuous Pearson r per element is added, and when a per-pixel std map is
supplied the Spearman correlation between per-image uncertainty and per-image
error is reported (positive = uncertainty is informative).
"""
import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

from utils.unified_metrics import step2_metrics, ELEMENT_NAMES


def _np(x):
    return x.detach().cpu().float().numpy() if torch.is_tensor(x) else np.asarray(x, dtype=np.float32)


def score_step2(pred_mean, target, pred_std=None) -> dict:
    out = step2_metrics(pred_mean, target)
    p, t = _np(pred_mean), _np(target)
    rs = []
    for e, name in enumerate(ELEMENT_NAMES):
        pe, te = p[:, e].ravel(), t[:, e].ravel()
        r = float(pearsonr(pe, te)[0]) if pe.std() > 0 and te.std() > 0 else 0.0
        out[f'{name}_pearson'] = r
        rs.append(r)
    out['mean_pearson'] = float(np.mean(rs))
    if pred_std is not None:
        s = _np(pred_std).reshape(p.shape[0], -1).mean(1)
        err = np.abs(p - t).reshape(p.shape[0], -1).mean(1)
        out['uncertainty_error_spearman'] = float(spearmanr(s, err)[0]) if len(s) > 2 else 0.0
        out['mean_pred_std'] = float(s.mean())
    return out
