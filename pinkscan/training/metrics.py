"""Screening metrics with uncertainty, and the validation-only threshold rule."""

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from pinkscan.core.inference import apply_threshold


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if total == 0:
        return (float("nan"), float("nan"))
    p = successes / total
    denom = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denom
    half = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denom
    # Clip: rounding can push the bounds a hair outside [0, 1] when p is 0 or 1.
    return (float(max(centre - half, 0.0)), float(min(centre + half, 1.0)))


def bootstrap_auc_interval(
    y_true: np.ndarray, scores: np.ndarray, groups: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95% percentile interval for ROC AUC, resampling whole groups (lesions), not images."""
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in unique_groups]
    aucs = []
    for _ in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        if len(np.unique(y_true[idx])) == 2:
            aucs.append(roc_auc_score(y_true[idx], scores[idx]))
    low, high = np.percentile(aucs, [2.5, 97.5])
    return (float(low), float(high))


def _rate(successes: int, total: int) -> dict:
    """A proportion with its Wilson interval and the raw counts behind it."""
    return {
        "value": successes / total if total else float("nan"),
        "ci95": wilson_interval(successes, total),
        "k": successes,
        "n": total,
    }


def screening_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """Confusion matrix, sensitivity, specificity, PPV and NPV at ``threshold``."""
    y_true = np.asarray(y_true).astype(bool)
    y_pred = apply_threshold(scores, threshold)
    tp = int(np.sum(y_pred & y_true))
    fn = int(np.sum(~y_pred & y_true))
    fp = int(np.sum(y_pred & ~y_true))
    tn = int(np.sum(~y_pred & ~y_true))
    return {
        "threshold": threshold,
        "confusion": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
        "sensitivity": _rate(tp, tp + fn),
        "specificity": _rate(tn, tn + fp),
        "ppv": _rate(tp, tp + fp),
        "npv": _rate(tn, tn + fn),
    }


def roc_summary(y_true: np.ndarray, scores: np.ndarray, groups: np.ndarray) -> dict:
    """ROC AUC with a lesion-level bootstrap interval, plus the curve points."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    return {
        "auc": {
            "value": float(roc_auc_score(y_true, scores)),
            "ci95": bootstrap_auc_interval(y_true, scores, groups),
        },
        "fpr": fpr.round(4).tolist(),
        "tpr": tpr.round(4).tolist(),
    }


def select_threshold(y_true: np.ndarray, scores: np.ndarray, min_sensitivity: float) -> float:
    """Highest threshold whose sensitivity is at least ``min_sensitivity``.

    Specificity can only increase with the threshold, so this maximises
    specificity under the sensitivity constraint. Call it on validation data only.
    """
    y_true = np.asarray(y_true).astype(bool)
    for threshold in np.unique(scores)[::-1]:
        sensitivity = np.mean(apply_threshold(scores[y_true], threshold))
        if sensitivity >= min_sensitivity:
            return float(threshold)
    return float(np.min(scores))
