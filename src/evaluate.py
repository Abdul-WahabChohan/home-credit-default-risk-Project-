"""Threshold choice, metrics, bootstrap intervals and decision bands."""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, log_loss,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)

from .data import RANDOM_STATE


def best_f1_threshold(y, p) -> float:
    """The probability cut-off with the highest F1 for class 1. Use it on validation data only."""
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def at_threshold(y, p, threshold: float) -> dict:
    pred = (p >= threshold).astype(int)
    return {"precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred)}


def leaderboard_row(y, p, threshold: float) -> dict:
    """All test metrics of one model, at the default and at the tuned threshold."""
    half, tuned = at_threshold(y, p, 0.5), at_threshold(y, p, threshold)
    return {
        "ROC-AUC Test": roc_auc_score(y, p),
        "PR-AUC Test": average_precision_score(y, p),
        "Precision@0.5": half["precision"], "Recall@0.5": half["recall"], "F1@0.5": half["f1"],
        "Tuned threshold": threshold,
        "Precision@tuned": tuned["precision"], "Recall@tuned": tuned["recall"], "F1@tuned": tuned["f1"],
        "Log-Loss": log_loss(y, p), "Brier": brier_score_loss(y, p),
    }


def bootstrap_auc(y, scores: dict, reference: str, n=500) -> pd.DataFrame:
    """95% intervals for each AUC, and for its difference from the reference model.

    Every model is scored on the same resampled applicants, so the differences are paired.
    """
    y = np.asarray(y)
    rng = np.random.default_rng(RANDOM_STATE)
    draws = {k: np.empty(n) for k in scores}
    for i in range(n):
        idx = rng.integers(0, len(y), len(y))
        for k, p in scores.items():
            draws[k][i] = roc_auc_score(y[idx], p[idx])
    rows = {}
    for k in scores:
        low, high = np.percentile(draws[k], [2.5, 97.5])
        d_low, d_high = np.percentile(draws[k] - draws[reference], [2.5, 97.5])
        rows[k] = {"auc": roc_auc_score(y, scores[k]), "ci_low": low, "ci_high": high,
                   "diff_low": d_low, "diff_high": d_high}
    return pd.DataFrame(rows).T


def bands(p, approve_below: float, reject_from: float) -> np.ndarray:
    """Approve / Review / Reject from a calibrated probability of default."""
    return np.select([p < approve_below, p >= reject_from], ["Approve", "Reject"], "Review")


def band_table(y, p, approve_below: float, reject_from: float) -> pd.DataFrame:
    y = np.asarray(y)
    df = pd.DataFrame({"band": bands(p, approve_below, reject_from), "y": y, "p": p})
    t = df.groupby("band").agg(applicants=("y", "size"), defaults=("y", "sum"),
                               default_rate=("y", "mean"), mean_predicted=("p", "mean"))
    t = t.reindex(["Approve", "Review", "Reject"])
    t["share_of_applicants"] = t["applicants"] / len(y)
    t["share_of_all_defaults"] = t["defaults"] / y.sum()
    return t
