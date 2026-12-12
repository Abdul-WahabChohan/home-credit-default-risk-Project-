# Home Credit Default Risk

Data science course project (group of two). We predict whether a loan applicant will
have payment difficulties (`TARGET = 1`) or repay on time (`TARGET = 0`), using only
the information available on the application form.

## Team

| Member | Roll number | Phases |
|---|---|---|
| Abdul Wahab | 22F-8770 | 0 to 2: setup, cleaning, EDA |
| Muhammad Ahmed | 22F-3866 | 3 to 5: features, models, evaluation |

Phase 6 (documentation) was done together.

## Dataset

The files come from **Google Classroom**. Download them and put them in `data/`.
Raw files are never committed (`data/` is in `.gitignore`).

| File received | Rows | Columns | Matches the brief |
|---|---|---|---|
| `application_train.csv` | 307,511 | 122 | yes |
| `application_test.csv` (no `TARGET`) | 48,744 | 121 | yes |
| `HomeCredit_columns_description.csv` (data dictionary, `latin-1`) | 219 | 5 | yes |

## Setup (Windows, PowerShell, Python 3.12)

```powershell
# download or clone this repository, then open PowerShell in its folder
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# put the three CSV files in data\ and then check them:
python -m src.data
```

If PowerShell blocks the activation script, run
`Set-ExecutionPolicy -Scope Process RemoteSigned` first.

## How to reproduce

Run the notebooks **in this order**. Each one needs the files made by the one before it.

| Order | Notebook | What it does | Time* |
|---|---|---|---|
| 1 | `notebooks/01_cleaning.ipynb` | Audit, split, missing values, anomalies. Writes `data/processed/` | 1 min |
| 2 | `notebooks/02_eda.ipynb` | Charts and statistical tests | 1 min |
| 3 | `notebooks/03_features.ipynb` | Features, encoding and imbalance study | 8 min |
| 4 | `notebooks/04_modeling.ipynb` | Trains and tunes all models. Writes `models/` | 70 min |
| 5 | `notebooks/05_evaluation.ipynb` | Thresholds, test results, explanations | 11 min |

*On a 4-core laptop with 8 GB of RAM.

Open them in VS Code with the `.venv` kernel and choose *Run All*, or run everything from PowerShell:

```powershell
foreach ($n in "01_cleaning","02_eda","03_features","04_modeling","05_evaluation") {
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "notebooks/$n.ipynb"
}
```

All random steps use `random_state = 42` and the package versions are pinned.

## Key findings

1. **Gradient boosting is the best model**: ROC-AUC 0.770 on a test set that we kept for the final evaluation. Logistic regression reaches 0.755.
2. **The external credit scores are the strongest signal.** Applicants in the lowest tenth of `EXT_SOURCE_3` default six times as
   often as those in the highest tenth.
3. **Missing information is a warning sign.** No credit bureau record goes with 42% higher odds of default.
4. **Class weights do not improve the ranking and they break the probabilities.** We tune the threshold instead.
5. **Credit decision:** approve 67% of the applicants (3.6% default), review 28% (14.2%), reject 5% (33.8%).
6. **Gender is not needed**: without it the validation AUC falls by only 0.0007.

![ROC and precision-recall curves](reports/figures/05_roc_pr_curves.png)

## Documents

| File | Content |
|---|---|
| [reports/report.md](reports/report.md) | Full project report, starts with the work distribution |
| `reports/report.pdf` | PDF version of the report. Create it again with `python reports/make_pdf.py` |
| [slides/outline.md](slides/outline.md) | Outline of the viva slides |
| [reports/viva_prep.md](reports/viva_prep.md) | 25 likely viva questions with answers |

## Repository structure

```
data/               raw CSVs and processed splits (not committed)
notebooks/          01 cleaning, 02 EDA, 03 features, 04 modeling, 05 evaluation
src/                reusable code imported by the notebooks
reports/figures/    figures, numbered by phase
reports/tables/     result tables (CSV)
slides/             viva slide outline
models/             fitted pipelines (not committed, recreated by notebook 04)
```

## Final leaderboard

Results on the test set (46,127 applicants, 8.07% default), sorted by ROC-AUC. Precision, recall and F1 are for class 1.

<!-- LEADERBOARD -->
| Model Name | ROC-AUC CV (mean ± std) | ROC-AUC Test | Precision@0.5 | Recall@0.5 | F1@0.5 | Tuned threshold | Precision@tuned | Recall@tuned | F1@tuned | Log-Loss | Brier |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Gradient Boosting** (no weighting, min\_samples\_leaf=300, max\_leaf\_nodes=31, max\_features=0.3, learning\_rate=0.03, l2\_regularization=10) | 0.7642 ± 0.0062 | 0.7698 | 0.561 | 0.018 | 0.036 | 0.161 | 0.258 | 0.410 | 0.317 | 0.2430 | 0.0673 |
| **Gradient Boosting (balanced)** (class\_weight=balanced, min\_samples\_leaf=300, max\_leaf\_nodes=31, max\_features=0.3, learning\_rate=0.03, l2\_regularization=10) | 0.7634 ± 0.0066 | 0.7689 | 0.175 | 0.684 | 0.279 | 0.669 | 0.253 | 0.430 | 0.319 | 0.5557 | 0.1879 |
| **Random Forest** (balanced\_subsample, max\_depth=20, max\_features=0.2, min\_samples\_leaf=40, n\_estimators=300) | 0.7504 ± 0.0063 | 0.7550 | 0.216 | 0.497 | 0.301 | 0.559 | 0.242 | 0.403 | 0.302 | 0.4474 | 0.1410 |
| **Logistic Regression (L2, balanced)** (L2, C=0.1, class\_weight=balanced) | 0.7514 ± 0.0066 | 0.7548 | 0.164 | 0.692 | 0.265 | 0.662 | 0.229 | 0.420 | 0.296 | 0.5882 | 0.2013 |
| **Logistic Regression (vanilla)** (no penalty, no weighting) | 0.7511 ± 0.0063 | 0.7541 | 0.437 | 0.008 | 0.016 | 0.149 | 0.231 | 0.415 | 0.296 | 0.2476 | 0.0682 |
| **Logistic Regression (L2)** (L2, C=0.1, no weighting) | 0.7512 ± 0.0064 | 0.7541 | 0.446 | 0.008 | 0.015 | 0.148 | 0.230 | 0.415 | 0.296 | 0.2476 | 0.0682 |
| **Logistic Regression (L1)** (L1, C=0.03, no weighting) | 0.7507 ± 0.0063 | 0.7533 | 0.472 | 0.007 | 0.013 | 0.152 | 0.234 | 0.402 | 0.295 | 0.2478 | 0.0682 |
| **Decision Tree** (balanced, max\_depth=7, min\_samples\_leaf=500) | 0.7258 ± 0.0061 | 0.7287 | 0.153 | 0.657 | 0.249 | 0.661 | 0.216 | 0.420 | 0.285 | 0.5998 | 0.2070 |
<!-- END -->

Full table with PR-AUC: [reports/tables/leaderboard.csv](reports/tables/leaderboard.csv).
