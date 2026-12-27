"""Metrics, probability calibration and the cost-based decision threshold."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

GRID = np.round(np.arange(0.02, 0.91, 0.01), 2)


def rank_metrics(y, score) -> dict:
    fpr, tpr, _ = roc_curve(y, score)
    return {
        "roc_auc": roc_auc_score(y, score),
        "pr_auc": average_precision_score(y, score),
        "ks": float(np.max(tpr - fpr)),
    }


def threshold_metrics(y, prob, threshold: float) -> dict:
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, prob >= threshold).ravel())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn)
    return {
        "threshold": float(threshold), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if tp else 0.0,
        "accuracy": (tp + tn) / len(y),
        "flagged": (tp + fp) / len(y),
    }


def cheapest_threshold(y, prob, cost_ratio: float) -> float:
    """Threshold with the lowest total cost when a missed default costs `cost_ratio` alarms."""
    rows = [threshold_metrics(y, prob, t) for t in GRID]
    return float(GRID[np.argmin([r["fp"] + cost_ratio * r["fn"] for r in rows])])


def fit_platt(y, margin) -> tuple[float, float]:
    """Slope and intercept mapping a raw score to calibrated log-odds.

    A straight line keeps the ranking intact and keeps SHAP values additive.
    """
    fit = LogisticRegression(C=1e6).fit(np.asarray(margin).reshape(-1, 1), y)
    return round(float(fit.coef_[0, 0]), 8), round(float(fit.intercept_[0]), 8)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.asarray(x, dtype=float)))


def reliability(y, prob, bins: int = 10) -> list[dict]:
    """Predicted against observed default rate in equal-sized groups."""
    order = np.argsort(prob)
    y, prob = np.asarray(y)[order], np.asarray(prob)[order]
    return [
        {"predicted": float(p.mean()), "observed": float(t.mean()), "n": len(p)}
        for p, t in zip(np.array_split(prob, bins), np.array_split(y, bins), strict=True)
    ]


def bootstrap_ci(y, score, n: int = 500, seed: int = 0) -> dict:
    """95% interval of the ranking metrics from resampling the test clients."""
    rng = np.random.default_rng(seed)
    y, score = np.asarray(y), np.asarray(score)
    draws = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        draws.append(rank_metrics(y[idx], score[idx]))
    return {k: [float(q) for q in np.percentile([d[k] for d in draws], [2.5, 97.5])]
            for k in draws[0]}


def brier(y, prob) -> float:
    return float(brier_score_loss(y, prob))
