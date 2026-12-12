# Viva slides: outline (12 slides, about 12 to 15 minutes)

Each slide has a short text for the screen and a note with what to say. Figures are in `reports/figures/`.

## 1. Title and team
- Home Credit Default Risk: who will have trouble repaying?
- Abdul Wahab (22F-8770): Phases 0 to 2. Muhammad Ahmed (22F-3866): Phases 3 to 5. Phase 6 together

**Say:** "We predict payment difficulties from the application form, and turn the prediction into a credit decision."

## 2. Problem and data
- 307,511 applicants, 122 columns, **8.07% default**
- Two possible mistakes: lose money, or reject a good client
- "Test set" = our own 15% hold-out (the given test file has no answers)

**Figure:** `02_target_imbalance.png`
**Say:** "Approving everybody is 92% accurate and catches nobody. That is why we do not use accuracy."

## 3. Our rule: no leakage
- Split first: 70 / 15 / 15, stratified
- Everything is learned on train only, inside pipelines
- Threshold on validation; test opened once

**Say:** "If the test rows influence the cleaning, the score is too good to be true."

## 4. Cleaning discoveries
- `DAYS_EMPLOYED = 365243` is a code for "not working" (18% of applicants)
- Gaps carry information: no bureau data = 10.5% default, against 7.7%
- 16 columns dropped, 117 million income capped

**Figure:** `01_days_employed_anomaly.png`

## 5. What the data says
- Lowest tenth of `EXT_SOURCE_3`: 19.8% default. Highest tenth: 3.3%
- Younger clients and unstable jobs are riskier
- Many significant tests, but every single effect is weak (Cramér's V at most 0.08)

**Figure:** `02_default_rate_by_decile.png`

## 6. Features and encoding
- 10 financial features: credit / income, credit / goods price, mean score
- AUC 0.746 → 0.751 (logistic), 0.752 → 0.761 (boosting)
- A random code with naive target encoding: 0.88 in training, 0.50 in reality

**Figure:** `03_engineered_default_rates.png`

## 7. Why linear regression fails
- 9.2% negative probabilities
- Error variance is not constant (Breusch-Pagan)
- One applicant changes the conclusion about income

**Figure:** `04_ols_predictions.png`
**Say:** "The sigmoid keeps the output between 0 and 1. The log-loss is the correct loss for a yes/no outcome."

## 8. Models
- Logistic: vanilla, L2, L1. All about 0.751; L1 removes 42 of 114 features
- Tree 0.726 → forest 0.750 → boosting 0.764

**Figure:** `04_cv_comparison.png`

## 9. Final leaderboard (test set)

| Model | ROC-AUC | F1 (tuned) | Brier |
|---|---|---|---|
| Gradient Boosting | **0.770** | 0.317 | **0.067** |
| Random Forest | 0.755 | 0.302 | 0.141 |
| Logistic (L2, balanced) | 0.755 | 0.296 | 0.201 |
| Logistic (vanilla) | 0.754 | 0.296 | 0.068 |
| Decision Tree | 0.729 | 0.285 | 0.207 |

**Figure:** `05_roc_pr_curves.png`
**Say:** "Boosting is better than logistic regression by 0.012 to 0.018. This interval does not contain zero."

## 10. Honest probabilities
- Unweighted models follow the diagonal
- Class weights keep the ranking but break the probabilities
- We move the threshold (0.161) instead

**Figure:** `05_calibration.png`

## 11. What drives risk, and where we fail
- Better external score: odds −39% per standard deviation. No bureau record: odds +42%
- We miss defaulters who look safe: older clients, pensioners, revolving loans
- Gender is not needed (AUC −0.0007)

**Figure:** `05_odds_ratios.png`

## 12. Credit decision and limits
- Approve 67% (3.6% default), review 28% (14.2%), reject 5% (33.8%)
- Limits: one table only, no rejected applicants in the data, no dates
- Next: bureau and previous-loan tables, real costs

**Figure:** `05_decision_bands.png`
**Say:** "The model supports the credit officer. It does not replace them."
