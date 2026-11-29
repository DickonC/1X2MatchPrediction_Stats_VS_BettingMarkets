# Project notes

The group repo predicts pre-kick-off Premier League H/D/A outcome probabilities. Step 1 builds chronological match features and assigns season splits. Step 2 fits feature selection and imputation on train. `src/feature_sets.py` defines the three feature sets used by the final models. Use the checked-in Step 2 CSV as the reference input for reproducing the submitted scores.

Run `src/step3_baselines.py` and `src/step3_knn.py` directly. Run all scoring scripts sequentially to populate the shared metrics file. Rows are keyed by `model` and `feature_set`. The betting and plot scripts use the existing output filenames and schemas. Keep metadata separate from predictors and put probabilities in H, D, A order using the shared scoring module. Fit on train, select by validation log loss, and use the selected train-fitted model for test predictions.

Compare the 11 metrics rows, selected parameters, and league champions with the checked-in results when editing Step 3. Each fitted model writes 760 test predictions with the original match IDs. Check that independent reruns preserve other models' rows and that the tuning plot reflects the saved scores. Keep submission files free of group member names. Update README.md and codex.md with material changes.
