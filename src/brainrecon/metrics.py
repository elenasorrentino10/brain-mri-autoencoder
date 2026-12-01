"""Reconstruction metrics, computed with NumPy only.

* mse / psnr: pixel error (lower / higher is better).
* ssim: structural similarity on grey-scale images, global (one window).
* identification: the standard check in brain-decoding papers. For every
  reconstruction, compare its pixel correlation with the true image against
  its correlation with each other test image; the score is the fraction of
  comparisons it wins. 0.5 is chance, 1.0 is perfect.
"""

from __future__ import annotations

import numpy as np


def mse(true: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean((true - pred) ** 2))


def psnr(true: np.ndarray, pred: np.ndarray, data_range: float = 1.0) -> float:
    err = mse(true, pred)
    return float("inf") if err == 0 else float(10 * np.log10(data_range**2 / err))


def ssim(true: np.ndarray, pred: np.ndarray, data_range: float = 1.0) -> float:
    """Mean global SSIM over a batch of (n, h, w, 3) images."""
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    a = true.mean(axis=-1).reshape(len(true), -1)
    b = pred.mean(axis=-1).reshape(len(pred), -1)
    ma, mb = a.mean(1), b.mean(1)
    va, vb = a.var(1), b.var(1)
    cov = ((a - ma[:, None]) * (b - mb[:, None])).mean(1)
    s = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma**2 + mb**2 + c1) * (va + vb + c2))
    return float(s.mean())


def identification_accuracy(true: np.ndarray, pred: np.ndarray, labels=None) -> float:
    """Pairwise identification accuracy based on pixel correlation.

    ``labels`` (one stimulus name per sample) excludes pairs that show the same
    stimulus, which would otherwise count as unwinnable comparisons.
    """
    n = len(true)
    t = true.reshape(n, -1)
    p = pred.reshape(n, -1)
    t = (t - t.mean(1, keepdims=True)) / (t.std(1, keepdims=True) + 1e-8)
    p = (p - p.mean(1, keepdims=True)) / (p.std(1, keepdims=True) + 1e-8)
    corr = p @ t.T / t.shape[1]           # corr[i, j] = corr(pred_i, true_j)
    own = np.diag(corr)[:, None]
    if labels is None:
        valid = ~np.eye(n, dtype=bool)
    else:
        lab = np.asarray(labels)
        valid = lab[:, None] != lab[None, :]
    if not valid.any():
        raise ValueError("need at least two different stimuli")
    return float(((own > corr) & valid).sum() / valid.sum())


def report(true: np.ndarray, pred: np.ndarray, labels=None) -> dict[str, float]:
    return {
        "mse": mse(true, pred),
        "psnr": psnr(true, pred),
        "ssim": ssim(true, pred),
        "identification": identification_accuracy(true, pred, labels),
    }
