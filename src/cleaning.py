"""Phase 1 cleaning rules as one transformer.

Everything that has to be *learned* (columns to drop, modes, rare levels) is learned in
``fit`` on the training split only. Numeric gaps are left as NaN on purpose: the median
imputer lives inside the model pipelines, so it is refitted in every CV fold.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .data import TARGET

EMPLOYED_SENTINEL = 365_243
DAYS_PER_YEAR = 365.25
DAY_COLUMNS = {
    "DAYS_BIRTH": "AGE_YEARS",
    "DAYS_EMPLOYED": "YEARS_EMPLOYED",
    "DAYS_REGISTRATION": "YEARS_REGISTRATION",
    "DAYS_ID_PUBLISH": "YEARS_ID_PUBLISH",
    "DAYS_LAST_PHONE_CHANGE": "YEARS_LAST_PHONE_CHANGE",
}


def building_columns(columns) -> list[str]:
    """The housing block (_AVG, _MODE and _MEDI columns)."""
    return [c for c in columns if c.endswith(("_AVG", "_MODE", "_MEDI"))]


class ApplicationCleaner(BaseEstimator, TransformerMixin):
    def __init__(self, drop_threshold=0.60, keep=("OWN_CAR_AGE",), min_level_count=100,
                 mode_below=0.05):
        self.drop_threshold = drop_threshold
        self.keep = keep
        self.min_level_count = min_level_count
        self.mode_below = mode_below

    def fit(self, X: pd.DataFrame, y=None):
        missing = X.isna().mean()
        self.dropped_ = [c for c in X.columns
                         if missing[c] > self.drop_threshold and c not in self.keep]
        self.modes_, self.levels_ = {}, {}
        for col in X.select_dtypes(exclude="number").columns.difference(self.dropped_):
            values = self._fix_placeholders(X[col])
            counts = values.value_counts()
            self.levels_[col] = set(counts[counts >= self.min_level_count].index)
            # Almost complete columns get the mode, the others get a "Missing" level.
            rate = values.isna().mean()
            self.modes_[col] = counts.index[0] if rate < self.mode_below else "Missing"
        return self

    @staticmethod
    def _fix_placeholders(s: pd.Series) -> pd.Series:
        """Turn the text placeholders used by the bank into real information."""
        if s.name == "ORGANIZATION_TYPE":
            return s.replace("XNA", "Not employed")
        return s.replace({"XNA": np.nan, "Unknown": np.nan})

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        raw = X
        X = raw.drop(columns=self.dropped_).copy()

        # 1. Missingness flags, created before anything is filled in
        inputs = raw.drop(columns=[TARGET], errors="ignore")
        X["MISSING_COUNT"] = inputs.isna().sum(axis=1).astype("int16")
        X["BUILDING_INFO_MISSING"] = raw[building_columns(raw.columns)].isna().all(axis=1).astype("int8")
        X["BUREAU_MISSING"] = raw["AMT_REQ_CREDIT_BUREAU_YEAR"].isna().astype("int8")
        X["EXT_SOURCE_1_MISSING"] = raw["EXT_SOURCE_1"].isna().astype("int8")
        X["EXT_SOURCE_3_MISSING"] = raw["EXT_SOURCE_3"].isna().astype("int8")

        # 2. DAYS_EMPLOYED code, then day counts into positive years
        is_code = raw["DAYS_EMPLOYED"] == EMPLOYED_SENTINEL
        X["DAYS_EMPLOYED_ANOM"] = is_code.astype("int8")
        X["DAYS_EMPLOYED"] = X["DAYS_EMPLOYED"].where(~is_code)
        for old, new in DAY_COLUMNS.items():
            X[new] = (X[old] / DAYS_PER_YEAR).abs().astype("float32")
        X = X.drop(columns=list(DAY_COLUMNS))

        # 3. Text columns: placeholders, gaps, rare levels
        for col, levels in self.levels_.items():
            s = self._fix_placeholders(X[col])
            s = s.where(s.isna() | s.isin(levels), "Rare")
            X[col] = s.fillna(self.modes_[col])
        return X
