"""Feature engineering and preprocessing building blocks."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler, TargetEncoder
from sklearn.utils.validation import check_is_fitted, validate_data

from .data import RANDOM_STATE


class Winsorizer(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Cap each column at two percentiles that are learned in ``fit``. NaNs stay NaN."""

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = validate_data(self, X, dtype="float32", ensure_all_finite="allow-nan")
        self.low_, self.high_ = np.nanquantile(X, [self.lower, self.upper], axis=0)
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, dtype="float32", ensure_all_finite="allow-nan", reset=False)
        return np.clip(X, self.low_, self.high_).astype("float32")


class FrequencyEncoder(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Replace a category with its share of the training rows. It never looks at the target."""

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.maps_ = {c: X[c].value_counts(normalize=True) for c in X.columns}
        return self

    def transform(self, X: pd.DataFrame):
        check_is_fitted(self)
        return np.column_stack([X[c].map(self.maps_[c]).fillna(0.0) for c in X.columns]).astype("float32")


# --------------------------------------------------------------------------- features
EXT = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
ENGINEERED = [
    "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "CREDIT_TERM", "CREDIT_GOODS_RATIO",
    "EMPLOYED_AGE_RATIO", "INCOME_PER_PERSON", "EXT_SOURCE_MEAN", "EXT_SOURCE_STD",
    "EXT_SOURCE_PROD", "DOCUMENT_COUNT",
]


class FeatureBuilder(TransformerMixin, BaseEstimator):
    """Add the domain features. Stateless: each row only uses its own values, so it cannot leak."""

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    def __sklearn_is_fitted__(self):
        return True

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["CREDIT_INCOME_RATIO"] = X["AMT_CREDIT"] / X["AMT_INCOME_TOTAL"]
        X["ANNUITY_INCOME_RATIO"] = X["AMT_ANNUITY"] / X["AMT_INCOME_TOTAL"]
        X["CREDIT_TERM"] = X["AMT_ANNUITY"] / X["AMT_CREDIT"]
        X["CREDIT_GOODS_RATIO"] = X["AMT_CREDIT"] / X["AMT_GOODS_PRICE"]
        X["EMPLOYED_AGE_RATIO"] = X["YEARS_EMPLOYED"] / X["AGE_YEARS"]
        X["INCOME_PER_PERSON"] = X["AMT_INCOME_TOTAL"] / X["CNT_FAM_MEMBERS"]
        ext = X[EXT]
        n_scores = ext.notna().sum(axis=1)
        X["EXT_SOURCE_MEAN"] = ext.mean(axis=1)
        X["EXT_SOURCE_STD"] = ext.std(axis=1)
        # Most applicants miss at least one score. The product of the available scores is
        # brought back to the scale of three scores, so that rows stay comparable.
        product = ext.prod(axis=1, min_count=1)
        X["EXT_SOURCE_PROD"] = product.pow(3 / n_scores.where(n_scores > 0))
        X["DOCUMENT_COUNT"] = X.filter(like="FLAG_DOCUMENT_").sum(axis=1)
        X[ENGINEERED] = X[ENGINEERED].astype("float32")
        return X


# ---------------------------------------------------------------------- column groups
# Columns left out of every model. Reasons come from Phase 2 (training split only).
DUPLICATES = [  # |r| > 0.8 with a column that we keep
    "AMT_GOODS_PRICE", "REGION_RATING_CLIENT", "CNT_CHILDREN", "FLAG_EMP_PHONE",
    "OBS_60_CNT_SOCIAL_CIRCLE", "DEF_60_CNT_SOCIAL_CIRCLE", "LIVE_REGION_NOT_WORK_REGION",
    "LIVE_CITY_NOT_WORK_CITY", "LIVINGAREA_AVG", "BUILDING_INFO_MISSING",
]
NEAR_CONSTANT = ["FLAG_MOBIL"] + [f"FLAG_DOCUMENT_{i}" for i in (2, 4, 7, 10, 12, 17, 19, 20, 21)]
HIGH_CARDINALITY = ["ORGANIZATION_TYPE", "OCCUPATION_TYPE"]
LOG_AMOUNTS = ["AMT_CREDIT", "AMT_INCOME_TOTAL", "AMT_ANNUITY", "INCOME_PER_PERSON",
               "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO"]


def column_groups(X: pd.DataFrame, engineered: bool = True) -> dict[str, list[str]]:
    """Sort the columns of a cleaned table into the groups used by the preprocessors."""
    built = FeatureBuilder().transform(X.head(50))
    copies = [c for c in built if c.endswith(("_MODE", "_MEDI")) and c != "TOTALAREA_MODE"
              and pd.api.types.is_numeric_dtype(built[c])]
    skip = set(DUPLICATES + NEAR_CONSTANT + copies + ([] if engineered else ENGINEERED))
    use = [c for c in built if c not in skip]
    numeric = [c for c in use if pd.api.types.is_numeric_dtype(built[c])]
    flags = [c for c in numeric if c.startswith(("FLAG_", "REG_", "LIVE_")) or c.endswith("_MISSING")
             or c == "DAYS_EMPLOYED_ANOM"]
    counts = [c for c in numeric if c.startswith(("CNT_", "OBS_", "DEF_", "AMT_REQ_"))]
    amounts = [c for c in numeric if c in LOG_AMOUNTS]
    return {
        "amounts": amounts, "counts": counts, "flags": flags,
        "continuous": [c for c in numeric if c not in set(flags + counts + amounts)],
        "low_card": [c for c in use if c not in numeric and c not in HIGH_CARDINALITY],
        "high_card": HIGH_CARDINALITY,
    }


def _to_float32(X):
    return np.asarray(X, dtype="float32")


def make_preprocessor(X: pd.DataFrame, kind: str = "linear", engineered: bool = True,
                      high_card: str = "target") -> Pipeline:
    """FeatureBuilder + ColumnTransformer.

    kind: 'linear' (impute, winsorize, log1p, scale), 'tree' (impute only) or
          'boosting' (gaps are left as NaN, because the model handles them itself).
    high_card: 'target' (cross-fitted target encoding) or 'frequency'.
    """
    g = column_groups(X, engineered)
    encoder = (TargetEncoder(target_type="binary", cv=5, random_state=RANDOM_STATE)
               if high_card == "target" else FrequencyEncoder())
    median = SimpleImputer(strategy="median")

    if kind == "linear":
        log = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
        one_hot = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False, dtype="float32")
        parts = [
            ("amounts", make_pipeline(median, Winsorizer(), log, StandardScaler()), g["amounts"]),
            ("counts", make_pipeline(median, log, StandardScaler()), g["counts"]),
            ("continuous", make_pipeline(median, Winsorizer(), StandardScaler()), g["continuous"]),
            ("flags", "passthrough", g["flags"]),
            ("onehot", one_hot, g["low_card"]),
            ("encoded", make_pipeline(encoder, StandardScaler()), g["high_card"]),
        ]
    else:
        numeric = g["amounts"] + g["counts"] + g["continuous"]
        one_hot = OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False, dtype="float32")
        parts = [
            ("numeric", median if kind == "tree" else "passthrough", numeric),
            ("flags", "passthrough", g["flags"]),
            ("onehot", one_hot, g["low_card"]),
            ("encoded", encoder, g["high_card"]),
        ]
    return Pipeline([
        ("features", FeatureBuilder()),
        ("columns", ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=False)),
        ("float32", FunctionTransformer(_to_float32, feature_names_out="one-to-one")),
    ])


def feature_names(preprocessor: Pipeline) -> list[str]:
    """Output names of a fitted preprocessor."""
    return list(preprocessor.named_steps["columns"].get_feature_names_out())
