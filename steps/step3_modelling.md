# Step 3 – Modelling & evaluation

**Input:** `data_processed/epl_step2.csv` (step-1 data + imputations; has a `Split` column)
**Feature lists:** `src/feature_sets.py` (import it, don't retype the lists)

---

## Question
Can pre-kick-off information predict an EPL result (**1X2 = H / D / A**), and **does adding bookmaker (market) information improve prediction** over non-market features alone?

## Data split (by season; already in the `Split` column)
| Split | Seasons | Matches | H / D / A |
|---|---|---|---|
| train | 2005/06–2022/23 | 6,840 | 46.0 / 24.3 / 29.7 % |
| val | 2023/24 | 380 | 46.1 / 21.6 / 32.4 % |
| **test** | **2024/25 + 2025/26** | **760** | 41.7 / 25.9 / 32.4 % |

The test matches were held out for final evaluation. The share of home wins is lower in the test seasons than in training.

## Feature sets (change from Step 2)
In Step 2 we ended with **A = 9 non-market** and **AM = 11** (A without `EloDiff`, plus 3 market features). **We have now added `EloDiff` back into the combined set**, which gives three sets:

| Set | n | Features |
|---|---|---|
| `non_market` | 9 | AwayElo, EloDiff, Form5Diff, Home_Avg5_ShotsFor, Home_Avg5_ShotsAgainst, Home_Avg5_TargetFor, Away_Avg5_ShotsFor, Away_Avg5_ShotsAgainst, Home_H2H_GDPG |
| `market` | 3 | ProbHome, ProbDraw, MaxOver25 |
| `combined` | 12 | non_market + market |

- **Why add EloDiff back:** the combined set should be exactly *non-market + market*. That way, comparing `combined` with `market` answers "do our features add anything beyond the bookmaker?" without a confound.
- **Consequence:** in `combined`, `EloDiff` and `ProbHome` are collinear (ρ = 0.94, VIF ≈ 12). Random forest doesn't mind. For logistic regression, use L2 regularisation (sklearn's default) and **interpret its coefficients with care**: this collinearity only affects coefficient stability, not predictive performance. Mention it in the report.

## Models: 3 models × 3 feature sets = 9, plus 2 baselines

| | `non_market` | `market` | `combined` |
|---|---|---|---|
| Logistic regression | LR-N | LR-M | LR-C |
| Random forest | RF-N | RF-M | RF-C |
| K-nearest neighbours | KNN-N | KNN-M | KNN-C |
| Baseline: Always-Home | — | — | — |
| Baseline: Bookmaker (ProbHome/Draw/Away, margin removed) | — | — | — |

Notes per model:
- **LR:** multinomial, features **standardised** (scaler fitted on the training data only, inside a `Pipeline`). Tune `C`.
- **RF:** use 300 trees. Tune `max_depth`, `min_samples_leaf`, `max_features`, and `class_weight`.
- **KNN:** standardise (distance-based). Tune `k` and the weights.
- **Draws:** Step 2 showed draws sit "in the middle" of every feature. Expect low draw recall. Macro F1 will expose this, so report the confusion matrix too.

## Protocol (same for everyone, so results are comparable)
1. **Train** each candidate hyperparameter setting on *train* (2005/06–2022/23).
2. **Choose** the setting with the best **log loss on val** (2023/24). We care about probabilities, not just the predicted class.
3. **Evaluate once on test** (2024/25 + 2025/26) with **that same model**, trained on train only. **No refit on train + val** (decided 2026-11-17). No going back to tune after looking at test.
4. Fix `random_state = 42` wherever randomness is involved.

> In short: **train = learn, val = pick settings, test = final score (used once).**

## Metrics (fixed definitions, class order `["H","D","A"]`)
| Metric | Definition | Better |
|---|---|---|
| Accuracy | argmax of predicted probabilities vs true result | ↑ |
| Macro F1 | F1 per class (H, D, A), unweighted mean | ↑ |
| Log loss | mean of −ln(p of the actual result), natural log | ↓ |
| Multiclass Brier | mean over matches of Σ_k (p_k − y_k)², **range 0–2** (sum over classes, not divided by 3) | ↓ |
| ROC-AUC | one-vs-rest, **macro** average (mean of the 3 binary AUCs: H vs rest, D vs rest, A vs rest) | ↑ |

The shared `proba_hda()` helper reads the estimator's class order and puts its output in H, D, A order. The shared `metrics()` helper checks log loss and ROC-AUC against scikit-learn using its expected alphabetical order.

Always-Home uses the training class frequencies (H .460 / D .243 / A .297) for every match, so H is always the most likely outcome and ROC-AUC is 0.5. Bookmaker uses `ProbHome`, `ProbDraw`, and `ProbAway` and predicts the most likely outcome.

## Recording results
Each script updates its test results by `model` and `feature_set`.

`results/test_metrics.csv` contains the model, feature set, five metrics, selected hyperparameters, and expected-points champions. Expected points are `3 × P(win) + P(draw)` per match, summed by team and season.

The fitted models save per-match test probabilities in `results/preds_<model>_<feature_set>.csv`, with match ID, season, team names, actual outcome, and probabilities in H, D, A order. These files support the betting and per-season analyses.

Run `python src/step3_lr_rf.py`, `python src/step3_baselines.py`, and `python src/step3_knn.py` from the repo root. `python src/step3_knn_baselines.py` runs the last two together.

## Logistic regression and random forest

The LR/RF script writes six test rows and prediction files. It also saves the validation scores, chosen settings, and test diagnostics in `logs/step3_lr_rf_tuning.csv` and `logs/step3_lr_rf_run_log.md`.

## KNN and baselines
- [x] KNN-N · KNN-M · KNN-C: `StandardScaler` + `KNeighborsClassifier` in a pipeline (scaler fitted on train only), fit on train → pick settings on val → test metrics
  - Grid: `n_neighbors` ∈ {5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500} × `weights` ∈ {uniform, distance} (24 per set). Selected by val log loss.
  - Chosen: non_market **k = 200**, market **k = 100**, combined **k = 75**, all `uniform`. A small k gives 0 % probabilities, which log loss punishes heavily (`figures/step3/knn_k_tuning.png`).
- [x] **Always-Home:** predicts H for every match. Probabilities = **train class frequencies** (H .460 / D .243 / A .297) for every match, so log loss and Brier are finite and ROC-AUC = 0.5 by construction. No champion (every team gets identical expected points).
- [x] **Bookmaker:** `ProbHome/ProbDraw/ProbAway` (Bet365, margin removed; checked rows sum to 1); prediction = argmax.
- [x] Write five rows to `results/test_metrics.csv`, three KNN prediction files, and `results/league_tables_knn.csv`.
  - No preds files for the baselines: `step3_betting.py` would treat them as models, and it already has its own bookmaker / always-home benchmarks.
- [x] Record all candidate validation scores in `logs/step3_knn_tuning.csv`. The earlier combined run is recorded in `logs/step3_knn_baselines_run_log.md`.
- [x] Re-ran `src/step3_betting.py` so `results/betting_results.csv` includes KNN

**Test results** (2024/25 + 2025/26, 760 matches):

| Model | Accuracy | Macro F1 | Log loss | Brier | ROC-AUC |
|---|---|---|---|---|---|
| Always-Home | 0.417 | 0.196 | 1.084 | 0.657 | 0.500 |
| **Bookmaker** | 0.516 | 0.386 | **0.995** | **0.595** | 0.648 |
| KNN non_market | 0.484 | 0.362 | 1.028 | 0.617 | 0.614 |
| KNN market | 0.504 | 0.393 | 1.006 | 0.602 | 0.653 |
| KNN combined | 0.501 | 0.388 | 1.019 | 0.611 | 0.634 |

- **The Bookmaker has the best log loss and Brier of all 11 rows.** No model beats it on the probability metrics; LR-market comes closest (1.000).
- **KNN ranks market < combined < non_market on log loss, the same order as LR** (RF has combined marginally ahead of market, 1.004 vs 1.007). Adding the 9 non-market features to the market set makes KNN *worse* (1.006 → 1.019). The change is consistent with the extra features making the distance less informative.
- **Validation looked better than test for every model,** e.g. KNN-market: val log loss 0.904 vs test 1.006, and the Bookmaker itself 0.909 vs 0.995. So 2024–26 was simply a harder, less home-friendly period (home wins 41.7 % vs 46 % in train), not KNN overfitting.
- **Draws:** KNN-N predicts none. KNN-M predicts 25 draws (5 correct) and KNN-C 14 (4 correct), out of 197 actual draws.

## Notes for the report
- **EloDiff and ProbHome are collinear in the `combined` set** (Spearman ρ = 0.94, VIF ≈ 12). That's why Step 2's VIF step had removed EloDiff, and we deliberately added it back so that `combined` = `non_market` + `market` exactly.
  - **Random forest:** unaffected. Trees just pick one of the two at each split. Feature importance gets *shared* between them, so neither looks as important as it really is.
  - **Logistic regression:** predictions, and therefore all our metrics, are fine. The **individual coefficients** of EloDiff and ProbHome are unstable and can't be read as "the effect of EloDiff holding ProbHome fixed". Tuning chose `C = 100`, but val log loss is flat for every C ≥ 1 (differences < 0.0001), so in practice LR is **unregularised**. Regularisation neither helps nor hurts here.
  - **In the report:** state this caveat, and don't draw conclusions from LR-C coefficients or RF-C importances for these two features. Compare *performance* across feature sets instead.
- **Elo difference ≈ the odds** (ρ = 0.94) is itself a talking point: much of what the market knows is team strength.

The per-match prediction files in `results/` also support comparisons of accuracy between the two test seasons.

## Extra: betting simulation (`src/step3_betting.py`)
Run this after the models have written their prediction CSVs. It reads `results/preds_*.csv` and simulates flat £1 stakes. The favourite strategy backs the most likely outcome. The value strategy backs an outcome if model probability × odds > 1. It compares against backing the bookmaker favourite and backing home, using Bet365 and best-available odds. It saves ROI and bootstrap intervals by season and overall in `results/betting_results.csv`.
