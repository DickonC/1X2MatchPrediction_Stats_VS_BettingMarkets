# Premier League match prediction

Predicts home wins, draws and away wins using pre-match data. Logistic regression, random forest and KNN are compared with home-win and bookmaker baselines.

## Setup

Use Python 3.9.6 and install the dependencies from the project folder:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

The model scripts use `data_processed/epl_step2.csv`. From the project folder, run:

```sh
mkdir -p logs results figures/step3
python src/step3_baselines.py
python src/step3_knn.py
python src/step3_lr.py
python src/step3_rf.py
python src/step3_betting.py
python src/step3_figures.py
```

Scores, predictions and league tables are saved in `results/`. The KNN tuning plot and test log-loss comparison are saved in `figures/step3/`. The test results should be close to those in the submitted report.

The report source, bibliography, LaTeX styles and report figures are in `report/`. Compile `template.tex` from that folder with a LaTeX installation and BibTeX.

To rebuild the processed data, run `git submodule update --init`, then `python src/step1_prepare.py` and `python src/step2_refine.py`. Boruta is needed for Step 2; its original version was not recorded. The raw data comes from [Club Football Match Data](https://github.com/xgabora/Club-Football-Match-Data).

If a script cannot find its input, check that `data_processed/epl_step2.csv` exists and that the commands are run from the project folder. Run the model scripts before the betting and figure scripts. For differing results, check the Python and package versions in `requirements.txt`.
