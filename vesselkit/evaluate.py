"""Evaluation helpers: threshold-free AUC and best-threshold Dice."""
import numpy as np


def roc_auc(score, gt):
    """ROC AUC via the rank-sum (Mann-Whitney) formula, no sklearn needed."""
    score = np.asarray(score, dtype=float).ravel()
    gt = np.asarray(gt, dtype=bool).ravel()
    n_pos, n_neg = gt.sum(), (~gt).sum()
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ground truth must contain both classes")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, score.size + 1)
    # average ranks for ties
    _, inv, counts = np.unique(score, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / counts)[inv]
    return float((ranks[gt].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def best_dice_threshold(score, gt, n_thresholds=101):
    """Return (best_dice, threshold) scanning thresholds in [0, 1]."""
    gt = np.asarray(gt, dtype=bool)
    best = (0.0, 0.0)
    for t in np.linspace(0, 1, n_thresholds):
        pred = score >= t
        denom = pred.sum() + gt.sum()
        dice = 2 * np.logical_and(pred, gt).sum() / denom if denom else 1.0
        if dice > best[0]:
            best = (float(dice), float(t))
    return best
