"""Model pipelines, the in-fold resampler and cross-validation."""
import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from .data import RANDOM_STATE
from .features import make_preprocessor

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
SCORING = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "precision": "precision",
           "recall": "recall", "f1": "f1", "log_loss": "neg_log_loss", "brier": "neg_brier_score"}


class ResampledClassifier(ClassifierMixin, BaseEstimator):
    """Resample the rows inside ``fit`` only.

    Cross-validation calls ``fit`` with the training folds, so the validation fold always keeps
    its real 8% default rate. Resampling before the split would put copies of the same
    applicant in both parts.
    """

    def __init__(self, estimator, strategy="under", random_state=RANDOM_STATE):
        self.estimator = estimator
        self.strategy = strategy
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        rare, common = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        if self.strategy == "under":
            common = rng.choice(common, size=len(rare), replace=False)
        else:
            rare = rng.choice(rare, size=len(common), replace=True)
        rows = rng.permutation(np.concatenate([rare, common]))
        self.estimator_ = clone(self.estimator).fit(X[rows], y[rows])
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        return self.estimator_.predict(X)


def build(X: pd.DataFrame, model, kind: str, **prep) -> Pipeline:
    """Full pipeline: raw cleaned table in, default probability out."""
    return Pipeline([("prep", make_preprocessor(X, kind, **prep)), ("model", model)])


def cv_scores(pipe, X, y, cv=CV, n_jobs=1) -> dict:
    """Mean and std over the folds, with positive signs for log-loss and Brier."""
    start = time.time()
    res = cross_validate(pipe, X, y, cv=cv, scoring=SCORING, n_jobs=n_jobs, error_score="raise")
    out = {}
    for name in SCORING:
        values = np.abs(res[f"test_{name}"])
        out[name], out[f"{name}_std"] = values.mean(), values.std()
    out["fit_seconds"] = res["fit_time"].mean()
    out["cv_seconds"] = time.time() - start
    return out
