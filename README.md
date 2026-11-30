# Premier League match outcome prediction

This project predicts home wins, draws, and away wins from information available before kick-off. Logistic regression, random forest, and k-nearest neighbours (KNN) each use three feature sets: non-market, market, and combined. The Always-Home and bookmaker baselines provide reference scores.

## Reproduce the model results

Run these commands from the repository root. The reproduction uses Python 3.9.6 and the package versions below.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

mkdir -p logs results figures/step3

python src/step3_baselines.py
python src/step3_knn.py
python src/step3_lr.py
python src/step3_rf.py
python src/step3_betting.py
python src/step3_figures.py
```

Use the checked-in `data_processed/epl_step2.csv` to reproduce the report results. Its SHA-256 is `998cb95d46afe4b4b7010189ea76aac8f2b85b7a44f144ba313b997266fc4af2`. Baselines and KNN can run independently. When reproducing the full set of results, run the scripts in sequence because they update a shared results file. The random forest grid is the slowest step.

The CSV has 6,840 training matches (2005/06–2022/23), 380 validation matches (2023/24), and 760 test matches (2024/25–2025/26). The scripts fit on train, select by validation log loss, and evaluate that trained model on test. The five metrics are accuracy, macro F1, log loss, multiclass Brier score, and macro one-vs-rest ROC-AUC. See [Step 3](steps/step3_modelling.md) for definitions and the full protocol.

## Check the outputs

- `results/test_metrics.csv` contains 11 rows after all models and baselines run. Reruns replace the corresponding model and feature-set rows. KNN should choose uniform weighting with `k` of 200, 100, and 75 for non-market, market, and combined, with test log losses of about 1.028, 1.006, and 1.019. The Always-Home and bookmaker log losses are about 1.084 and 0.995.
- `results/preds_*.csv` contains each model's test probabilities in H, D, A order. The league tables in `results/` include expected points, and `betting_results.csv` contains the simulation results.
- `logs/step3_knn_tuning.csv` contains 72 validation rows. `figures/step3/knn_k_tuning.png` shows the tuning curves, and `figures/step3/test_log_loss.png` shows the repository's test summary. Compare the selected settings and scores at the report's precision. Detailed random forest probabilities and plot rendering can vary between environments.

If a model or figure fails because an input is missing, check that you are running from the group repo and that `data_processed/epl_step2.csv` is present. The `mkdir` command above creates the output folders required when starting from a minimal submission. Run all three scoring commands before the betting and summary figure commands. For numerical differences, check the data checksum and Python package versions first. Boruta is only needed to rebuild Step 2. Its original version was not recorded and it is not pinned in the requirements file.

To rebuild the inputs from raw data, initialise `data_raw` with `git submodule update --init`, and run `python src/step1_prepare.py` followed by `python src/step2_refine.py`. Rebuilding Step 2 also requires the `logs` directory created above. See [data preparation](steps/step1_data_prep.md) and [feature selection](steps/step2_variable_refinement.md). This is a local coursework project with no deployment or database migrations.
