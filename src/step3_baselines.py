"""Score the baselines. Run with `python src/step3_baselines.py`."""

import pandas as pd

from feature_sets import BOOKMAKER_PROBS, TARGET
from step3_common import (
    bookmaker_probabilities,
    champions,
    home_probabilities,
    load_splits,
    metrics,
    season_points,
    write_metrics,
)


def main():
    train, _, test = load_splits(BOOKMAKER_PROBS)
    home = home_probabilities(train, test)
    bookmaker = bookmaker_probabilities(test)

    rows = [
        {"model": "AlwaysHome", "feature_set": "none", **metrics(test[TARGET], home)},
        {"model": "Bookmaker", "feature_set": "bet365", **metrics(test[TARGET], bookmaker)},
    ]
    rows[1].update(champions(season_points(test, bookmaker)))
    for row in rows:
        for metric in ("accuracy", "macro_f1", "log_loss", "brier", "roc_auc"):
            row[metric] = round(row[metric], 4)
        row["best_params"] = ""
    write_metrics(rows)
    print(pd.DataFrame(rows).drop(columns="best_params").to_string(index=False))


if __name__ == "__main__":
    main()
