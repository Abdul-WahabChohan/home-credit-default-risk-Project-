# Home Credit Default Risk: Project Report

## Work Distribution

| Member | Name | Roll number | Phases owned |
|---|---|---|---|
| **Member 1** | Abdul Wahab | 22F-8770 | Phase 0 (setup), Phase 1 (cleaning), Phase 2 (EDA and statistical tests), half of Phase 6 |
| **Member 2** | Muhammad Ahmed | 22F-3866 | Phase 3 (features and imbalance), Phase 4 (models), Phase 5 (evaluation), half of Phase 6 |

| Phase | Main output | Owner |
|---|---|---|
| 0. Setup | Repository, environment, file checks | Member 1 |
| 1. Cleaning | `notebooks/01_cleaning.ipynb`, `src/data.py`, `src/cleaning.py` | Member 1 |
| 2. EDA | `notebooks/02_eda.ipynb`, `src/plotting.py` | Member 1 |
| 3. Features | `notebooks/03_features.ipynb`, `src/features.py` | Member 2 |
| 4. Modeling | `notebooks/04_modeling.ipynb`, `src/models.py` | Member 2 |
| 5. Evaluation | `notebooks/05_evaluation.ipynb`, `src/evaluate.py` | Member 2 |
| 6. Documentation | Report, README, slides, viva preparation | Both |


<div style="page-break-after: always;"></div>

## 1. Introduction

Home Credit lends money to people who often have little or no credit history. Two mistakes are possible:
approving a person who cannot repay, or rejecting a person who would have repaid. We predict whether an
applicant will have **payment difficulties** (`TARGET = 1`), using only the main application table.

**Main results**
- The best model is **gradient boosting**, with a ROC-AUC of **0.770** on a test set that we kept for the final evaluation.
- **Logistic regression** reaches 0.755 and is easier to explain.
- With three decision bands, **67% of the applicants can be approved automatically**. This group has a default rate of 3.6%,
  against 8.1% for all applicants.

**Our main rule: no data leakage.** We split the data before learning anything from it. Every imputer, cap,
scaler and encoder is fitted on training data only.

## 2. Dataset

| File received | Rows | Columns | Content |
|---|---|---|---|
| `application_train.csv` | 307,511 | 122 | One row per applicant, with `TARGET` |
| `application_test.csv` | 48,744 | 121 | Same columns, without `TARGET` |
| `HomeCredit_columns_description.csv` | 219 | 5 | Data dictionary |

All shapes match the project brief. There are no duplicate rows, and no applicant is in both files.

`application_test.csv` has no answers, so it cannot measure a model. **In this report "test set" always means our own
15% hold-out** from `application_train.csv`.

| Split | Rows | Default rate | Used for |
|---|---|---|---|
| Train (70%) | 215,257 | 8.07% | Cleaning rules, fitting, cross-validation |
| Validation (15%) | 46,127 | 8.07% | Thresholds, error analysis |
| Test (15%) | 46,127 | 8.07% | One final evaluation |

## 3. Phase 1: Data cleaning

**Missing values.** 67 of the 120 features have gaps, mostly in the block that describes the applicant's building.

![Missing values](figures/01_missing_top40.png)

The reason for a gap decides the treatment:

| Type | Example | Treatment |
|---|---|---|
| Structural (the value cannot exist) | `OWN_CAR_AGE` of a person without a car | Keep; the car flag explains it |
| MAR (depends on other columns) | Bureau enquiries: 10.5% default if missing, 7.7% if present | Median and a "missing" flag |
| MCAR (no pattern found) | `EXT_SOURCE_2` (0.2% missing) | Median |

We dropped 16 columns that are more than 60% empty and have almost no relation with default.

**The strange value `DAYS_EMPLOYED = 365243`.** It means "starts work in 1,000 years", so it is a code and not a number.
In the full data it marks 55,374 applicants (18%) who do not work, mostly pensioners. They default *less* often (5.4% vs 8.7%).
We replaced the number with a gap and kept the information in a flag.

![DAYS_EMPLOYED anomaly](figures/01_days_employed_anomaly.png)

**Outliers.** One applicant reports an income of 117 million. We cannot prove that it is an error, so we kept the row. For the linear
models we cap the amounts at the 1st and 99th percentiles and take the logarithm. Trees do not need this.

## 4. Phase 2: Exploratory analysis

**The classes are very unbalanced.** Only 8.07% default. A "model" that approves everybody is 91.9% accurate and
catches nobody, so we do not use accuracy.

![Target imbalance](figures/02_target_imbalance.png)

**The external scores are the strongest signal.** Applicants in the lowest tenth of `EXT_SOURCE_3` default in 19.8% of cases, against 3.3%
in the highest tenth. Risk also falls with age, from 11.7% to 4.9%.

![Default rate by decile](figures/02_default_rate_by_decile.png)

**Social and regional patterns**
- Low-skill laborers: 17.9%. Accountants: 4.6%.
- Secondary education: 8.9%. Higher education: 5.4%.
- Worst region rating: 11.0%. Best region rating: 4.7%.
- Men: 10.1%. Women: 7.0%.

**Statistical tests.** We ran 111 tests (chi-square for categories, Mann-Whitney U for numbers). 82 stay significant after the
Bonferroni correction. With 215,000 rows even tiny effects are significant, so we also report the effect size. The largest Cramér's V
is only 0.08. No single feature is enough; a model has to combine many weak signals.

**Collinearity.** 72 pairs of features have |r| > 0.8, and 63 of them are in the housing block. After we remove the copies, every VIF
falls from as high as 127 to 2.5 or less.

![Correlation heatmap](figures/02_heatmap.png)

## 5. Phase 3: Features, encoding and imbalance

**Financial features.** We built 10 features, such as credit / income, annuity / income, and credit / goods price.

![Engineered features](figures/03_engineered_default_rates.png)

- The mean of the external scores is the best single feature in the project (AUC 0.717 alone).
- The new features raise the cross-validated AUC from 0.746 to 0.751 (logistic regression) and from 0.752 to 0.761
  (boosting), and they win in all five folds.
- `CREDIT_INCOME_RATIO` is almost useless *alone* (AUC 0.502). We say so openly, and keep it because it can help in combination.

**Target encoding without leakage.** The simple version of target encoding uses an applicant's own answer. We tested it with a random code that has no
meaning: it looked excellent in training (AUC 0.88) and was worthless on new data (0.50). We therefore use a cross-fitted encoder.

**Class imbalance.** We compared no weighting, class weights, undersampling and oversampling.

![Imbalance options](figures/03_imbalance_effect.png)

The ROC-AUC is 0.751 in all four cases. Weighting only moves the probabilities up: the average predicted risk becomes 42%, while the truth is 8%.
**We keep the real probabilities and move the decision threshold instead.**

## 6. Phase 4: Models

### 6.1 Why not linear regression?

1. **Impossible results.** 9.2% of the applicants get a negative probability.
2. **Uneven errors.** The Breusch-Pagan test rejects constant variance (p < 0.001).
3. **Sensitive to outliers.** When we remove *one* applicant out of 215,257, the effect of income changes from significant (p = 0.003) to not
   significant (p = 0.80).

![OLS predictions](figures/04_ols_predictions.png)

Logistic regression solves the first two problems with the sigmoid function and the log-loss. We control outliers by capping the inputs.

### 6.2 Logistic regression

| Version | Setting | CV ROC-AUC |
|---|---|---|
| Vanilla | No penalty | 0.7511 ± 0.0063 |
| L2 (Ridge) | C = 0.1 | 0.7512 ± 0.0064 |
| L2, balanced | C = 0.1 | 0.7514 ± 0.0066 |
| L1 (Lasso) | C = 0.03 | 0.7507 ± 0.0063 |

The penalty changes almost nothing, because we have far more rows than features. L1 is still useful: it sets **42 of 114 coefficients
to exactly zero** and loses only 0.0005 AUC against its best setting.

![L2 coefficient paths](figures/04_l2_coefficient_paths.png)

The plot shows the problem of collinear features. Credit, annuity and loan term say nearly the same thing, so with a weak penalty they get
large weights with opposite signs. Such weights must not be interpreted one by one.

### 6.3 Tree models

- **Decision tree (0.726).** Without limits it reaches a training AUC of 0.97 and a CV AUC of 0.54: it memorises. Limits on depth and leaf size repair this.
- **Random forest (0.750).** The average of 300 trees, much better than one tree.
- **Gradient boosting (0.764).** Small trees that correct each other. The best model.

![Cross-validation comparison](figures/04_cv_comparison.png)

## 7. Phase 5: Evaluation

### 7.1 Threshold

We chose, on the validation set, the threshold with the highest F1 for class 1. For gradient boosting it is **0.161**.

![Threshold tuning](figures/05_threshold_tuning.png)

### 7.2 ROC, precision-recall and calibration

![ROC and PR curves](figures/05_roc_pr_curves.png)

The advantage of boosting over the best logistic regression is between 0.012 and 0.018 AUC (95% paired bootstrap interval), so it is not luck. Random forest and
logistic regression are tied.

![Confusion matrices](figures/05_confusion_matrices.png)

At its threshold, boosting catches 1,527 of 3,724 defaulters (41%) and wrongly flags 10% of the good clients.

![Calibration](figures/05_calibration.png)

The unweighted models are well calibrated: when gradient boosting says 28%, about 28% default. The balanced models promise far too much risk.

### 7.3 What drives the risk?

![Odds ratios](figures/05_odds_ratios.png)

In plain words, if everything else stays the same:
- one standard deviation better `EXT_SOURCE_3` lowers the odds of default by 39%;
- no credit bureau record raises the odds by 42%;
- higher education and owning a car each lower the odds by 23%;
- borrowing more than the price of the goods raises the odds by 18% per standard deviation.

These are associations, not causes. Permutation importance for gradient boosting gives a similar picture: external scores first, then the size and structure of the loan.

![Permutation importance](figures/05_permutation_importance.png)

### 7.4 Where does the model fail?

- **Missed defaulters look like good clients:** median age 42, better scores, and a mean predicted risk of 8%. Their problems probably started after the
  loan was given.
- **Weak segments:** it catches only 11% of the defaulters above 60, 17% of the pensioners and 17% for revolving loans.
- **Little information:** with only one external score the AUC falls from 0.772 to 0.722.
- **Gender:** without gender the AUC falls by only 0.0007. We recommend not using it. A smaller gap between men and women remains, because
  other features are related to gender.

### 7.5 From probability to decision

![Decision bands](figures/05_decision_bands.png)

| Band | Predicted risk | Applicants | Real default rate (test) | Action |
|---|---|---|---|---|
| Approve | below 8% | 67.2% | 3.6% | Automatic approval |
| Review | 8% to 25% | 27.6% | 14.2% | A credit officer checks the file |
| Reject | 25% or more | 5.2% | 33.8% | Decline, or ask for a guarantor |

## 8. Final Leaderboard

Sorted by ROC-AUC on the test set. Precision, recall and F1 are for class 1 (default).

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

CV = 5-fold cross-validation on the training split. The full table, with the configuration of each model and the PR-AUC, is in
`reports/tables/leaderboard.csv`.

**Why is F1@0.5 so low for some models?** Honest probabilities are almost never above 50% when only 8% default. The models are fine; 0.5 is the wrong threshold.

## 9. Conclusions

1. **Gradient boosting is the best model** (test ROC-AUC 0.770), and its probabilities can be trusted.
2. **Logistic regression is a strong and explainable alternative** (0.755). If the rules require a reason for every rejection, it is a sensible choice.
3. **The external scores matter most**, followed by the loan structure, missing credit history, age, job and education.
4. **Missing values carry information.** No bureau record and a missing external score both go with higher risk, so we keep them as flags.
5. **Class imbalance is a threshold problem**, not a training problem.
6. **The model should support credit officers, not replace them.**

## 10. Limitations and Future Work

**Limitations**
- We use only the application table. The other Home Credit tables (bureau history, previous loans, payments) are not part of this project.
- At the best-F1 threshold we miss 59% of the defaulters, and 74% of the flagged applicants are good clients.
- The data contains only people who **received** a loan. We do not know how rejected people would have behaved (selection bias).
- There are no dates, so we cannot test whether the model stays good over time. `application_test.csv` has far fewer revolving
  loans (0.9% vs 9.4%), which shows that the applicants can change.
- The three external scores are black boxes. We do not know how they are calculated.
- The drop list, the modes and the rare categories were learned once on the whole training split, and not inside each CV fold. They never use
  `TARGET`, so the effect on the CV scores is negligible. The validation and test sets are not affected.
- The costs of a missed defaulter and of a rejected good client are unknown, so we used F1.

**Future work**
- Add the bureau and previous-loan tables. This should bring the largest improvement.
- Choose the threshold from real profit and loss numbers.
- Remove gender, and test other fairness measures.
- Explain single decisions, for example with SHAP values.
- Check data drift and calibration regularly after the model goes live.
