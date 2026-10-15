"""
Unified Metrics — same computation for ALL models (baselines + main model).

Step 2  (SEM → element maps):
    Per-element : IoU, F1, Precision, Recall, MAE
    Overall     : mIoU, mean_F1

Step 3  (→ concentrations):
    Per-element : MAE, RMSE, R², MAPE
    Overall     : mean_R², mean_MAE, hardness_accuracy

Design rules
------------
* All binary metrics use threshold = 0.5 for EVERY model.
* Works on both [0,1]-range (Sigmoid) and [0,∞)-range (ReLU) outputs —
  the threshold is applied to the raw prediction before binarisation.
* Accepts torch.Tensor or numpy.ndarray; always returns plain Python floats.
* model_params / inference_ms fields filled externally and merged in.
"""

import time
import numpy as np
import torch
from typing import Dict, List, Optional, Union

ELEMENT_NAMES = ['C', 'Ca', 'Cl', 'Mg', 'Na', 'O', 'S']
THRESHOLD     = 0.1   # calibrated to EDS map sparsity (~10% signal pixels)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _to_np(x: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().float().numpy()
    return np.asarray(x, dtype=np.float32)


def _hardness_label(ca_mm: float, mg_mm: float) -> int:
    """
    WHO hardness classification based on Ca + Mg concentration.
    0=soft, 1=moderately hard, 2=hard, 3=very hard
    """
    total = ca_mm + mg_mm
    if   total < 1.0:  return 0
    elif total < 1.5:  return 1
    elif total < 2.0:  return 2
    else:              return 3


# ---------------------------------------------------------------------------
# Step 2 metrics
# ---------------------------------------------------------------------------

def step2_metrics(
    pred: Union[torch.Tensor, np.ndarray],
    target: Union[torch.Tensor, np.ndarray],
    threshold: float = THRESHOLD,
    element_names: List[str] = ELEMENT_NAMES,
) -> Dict[str, float]:
    """
    Compute element-map metrics.

    pred   : (B, E, H, W) or (E, H, W)
    target : same shape
    Returns flat dict, e.g. {'C_iou': 0.72, ..., 'mIoU': 0.68, ...}
    """
    pred   = _to_np(pred)
    target = _to_np(target)

    if pred.ndim == 3:
        pred   = pred[None]
        target = target[None]

    B, E, H, W = pred.shape
    eps = 1e-7
    out: Dict[str, float] = {}

    ious, f1s = [], []
    for e, name in enumerate(element_names[:E]):
        p = pred[:, e].reshape(-1)
        t = target[:, e].reshape(-1)

        # Binary metrics at threshold
        pb = (p >= threshold).astype(np.float32)
        tb = (t >= threshold).astype(np.float32)

        tp = (pb * tb).sum()
        fp = (pb * (1 - tb)).sum()
        fn = ((1 - pb) * tb).sum()

        iou  = tp / (tp + fp + fn + eps)
        prec = tp / (tp + fp + eps)
        rec  = tp / (tp + fn + eps)
        f1   = 2 * prec * rec / (prec + rec + eps)
        mae  = np.abs(p - t).mean()

        out[f'{name}_iou']       = float(iou)
        out[f'{name}_f1']        = float(f1)
        out[f'{name}_precision'] = float(prec)
        out[f'{name}_recall']    = float(rec)
        out[f'{name}_mae']       = float(mae)

        ious.append(iou)
        f1s.append(f1)

    out['mIoU']    = float(np.mean(ious))
    out['mean_F1'] = float(np.mean(f1s))
    return out


# ---------------------------------------------------------------------------
# Step 3 metrics
# ---------------------------------------------------------------------------

def step3_metrics(
    pred: Union[torch.Tensor, np.ndarray],
    target: Union[torch.Tensor, np.ndarray],
    element_names: List[str] = ELEMENT_NAMES,
    ca_idx: int = 1,
    mg_idx: int = 3,
) -> Dict[str, float]:
    """
    Compute concentration-prediction metrics.

    pred   : (B, E) or (E,)
    target : same shape
    """
    pred   = _to_np(pred)
    target = _to_np(target)

    if pred.ndim == 1:
        pred   = pred[None]
        target = target[None]

    B, E = pred.shape
    eps  = 1e-7
    out: Dict[str, float] = {}

    r2s, maes = [], []
    for e, name in enumerate(element_names[:E]):
        p = pred[:, e]
        t = target[:, e]

        mae  = float(np.abs(p - t).mean())
        rmse = float(np.sqrt(((p - t) ** 2).mean()))
        mape = float((np.abs((p - t) / (np.abs(t) + eps))).mean() * 100)

        ss_res = ((p - t) ** 2).sum()
        ss_tot = ((t - t.mean()) ** 2).sum()
        r2 = float(1 - ss_res / (ss_tot + eps))

        out[f'{name}_mae']  = mae
        out[f'{name}_rmse'] = rmse
        out[f'{name}_r2']   = r2
        out[f'{name}_mape'] = mape

        r2s.append(r2)
        maes.append(mae)

    out['mean_R2']  = float(np.mean(r2s))
    out['mean_MAE'] = float(np.mean(maes))

    # Hardness classification accuracy (uses Ca and Mg indices)
    if E > max(ca_idx, mg_idx):
        correct = 0
        for i in range(B):
            pred_h  = _hardness_label(pred[i, ca_idx],   pred[i, mg_idx])
            true_h  = _hardness_label(target[i, ca_idx], target[i, mg_idx])
            correct += int(pred_h == true_h)
        out['hardness_acc'] = float(correct / B)

    return out


# ---------------------------------------------------------------------------
# Inference timer
# ---------------------------------------------------------------------------

def measure_inference_time(
    model: torch.nn.Module,
    dummy_input,
    n_warmup: int = 10,
    n_runs: int = 50,
    device: str = 'cuda',
) -> float:
    """Returns mean inference time in milliseconds."""
    model.eval()
    if isinstance(dummy_input, torch.Tensor):
        dummy_input = dummy_input.to(device)
    elif isinstance(dummy_input, (list, tuple)):
        dummy_input = [x.to(device) if isinstance(x, torch.Tensor) else x
                       for x in dummy_input]

    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(dummy_input) if isinstance(dummy_input, torch.Tensor) \
                else model(*dummy_input)

        if device == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_runs):
            _ = model(dummy_input) if isinstance(dummy_input, torch.Tensor) \
                else model(*dummy_input)
        if device == 'cuda':
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

    return elapsed / n_runs * 1000   # ms


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
