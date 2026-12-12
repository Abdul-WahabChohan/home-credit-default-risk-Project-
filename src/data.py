"""Loading, verifying and splitting the raw Home Credit data.

Run ``python -m src.data`` to verify that the raw files are in place.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TARGET = "TARGET"
ID = "SK_ID_CURR"

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
FIGURES = ROOT / "reports" / "figures"
TABLES = ROOT / "reports" / "tables"
MODELS = ROOT / "models"

EXPECTED_SHAPES = {
    "application_train.csv": (307_511, 122),
    "application_test.csv": (48_744, 121),
}

for _folder in (PROCESSED, FIGURES, TABLES, MODELS):
    _folder.mkdir(parents=True, exist_ok=True)


def downcast(df: pd.DataFrame) -> pd.DataFrame:
    """Use float32 / small integers. SK_ID_CURR stays an integer, so it is exact."""
    df = df.copy()
    for col in df.select_dtypes("float"):
        df[col] = df[col].astype("float32")
    for col in df.select_dtypes("integer"):
        df[col] = pd.to_numeric(df[col], downcast="integer")
    return df


def load_raw(name: str = "application_train.csv") -> pd.DataFrame:
    return downcast(pd.read_csv(DATA / name))


def load_dictionary() -> pd.DataFrame:
    """Data dictionary rows that describe the application table."""
    d = pd.read_csv(DATA / "HomeCredit_columns_description.csv", encoding="latin-1")
    d = d[d["Table"].str.startswith("application")]
    return d[["Row", "Description", "Special"]].reset_index(drop=True)


def stratified_split(df: pd.DataFrame, val: float = 0.15, test: float = 0.15):
    """70 / 15 / 15 split that keeps the TARGET ratio equal in every part."""
    train, rest = train_test_split(
        df, test_size=val + test, stratify=df[TARGET], random_state=RANDOM_STATE
    )
    valid, hold = train_test_split(
        rest, test_size=test / (val + test), stratify=rest[TARGET],
        random_state=RANDOM_STATE,
    )
    return train, valid, hold


def load_split(name: str) -> tuple[pd.DataFrame, pd.Series]:
    """Load a cleaned split ('train', 'valid' or 'test') as (X, y)."""
    df = pd.read_parquet(PROCESSED / f"{name}.parquet")
    return df.drop(columns=[TARGET, ID]), df[TARGET].astype(int)


def stratified_sample(X, y, n: int):
    """A stratified subset of n rows, used only for hyperparameter search."""
    if n >= len(y):
        return X, y
    Xs, _, ys, _ = train_test_split(
        X, y, train_size=n, stratify=y, random_state=RANDOM_STATE
    )
    return Xs, ys


def verify_raw() -> pd.DataFrame:
    """Compare the received files with the shapes given in the brief."""
    rows = []
    for name, expected in EXPECTED_SHAPES.items():
        shape = pd.read_csv(DATA / name).shape
        rows.append({
            "file": name, "rows": shape[0], "columns": shape[1],
            "expected": f"{expected[0]} x {expected[1]}", "match": shape == expected,
        })
    d = pd.read_csv(DATA / "HomeCredit_columns_description.csv", encoding="latin-1")
    rows.append({"file": "HomeCredit_columns_description.csv", "rows": d.shape[0],
                 "columns": d.shape[1], "expected": "data dictionary", "match": True})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    report = verify_raw()
    report.to_csv(TABLES / "00_received_files.csv", index=False)
    print(report.to_string(index=False))
    if not report["match"].all():
        raise SystemExit("Shapes differ from the brief - check the download.")
