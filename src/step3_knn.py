"""Choose KNN settings on validation log loss and score on test."""

import json
from itertools import product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from feature_sets import BOOKMAKER_PROBS, CLASSES, FEATURE_SETS, TARGET
from step3_common import (
    ROOT, RESULTS, bookmaker_probabilities, champions, home_probabilities,
    load_splits, metrics, proba_hda, season_points, write_metrics,
)

K_VALUES = (5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500)


def main():
    columns = sorted({f for features in FEATURE_SETS.values() for f in features} | set(BOOKMAKER_PROBS))
    train, val, test = load_splits(columns)
    actual = (test[TARGET].to_numpy()[:, None] == np.array(CLASSES)).astype(float)
    tables = {"actual_pts": season_points(test, actual),
              "xPts_Bookmaker_bet365": season_points(test, bookmaker_probabilities(test))}
    RESULTS.mkdir(exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "figures" / "step3").mkdir(parents=True, exist_ok=True)
    rows, tuning = [], []
    fig, ax = plt.subplots(figsize=(7, 4.5))

    for name, features in FEATURE_SETS.items():
        best_loss = float("inf")
        trials = []
        for weights, k in product(("uniform", "distance"), K_VALUES):
            params = {"n_neighbors": k, "weights": weights}
            model = make_pipeline(StandardScaler(), KNeighborsClassifier(**params))
            model.fit(train[features], train[TARGET])
            scores = metrics(val[TARGET], proba_hda(model, val[features]))
            trials.append({"model": "KNN", "feature_set": name, "params": json.dumps(params),
                           **params, **{f"val_{key}": value for key, value in scores.items()}})
            if scores["log_loss"] < best_loss:
                best_loss, best_model, best_params = scores["log_loss"], model, params

        probabilities = proba_hda(best_model, test[features])
        points = tables[f"xPts_KNN_{name}"] = season_points(test, probabilities)
        scores = metrics(test[TARGET], probabilities)
        rows.append({"model": "KNN", "feature_set": name, **{key: round(value, 4) for key, value in scores.items()},
                     "best_params": json.dumps(best_params), **champions(points)})
        predictions = test[["match_id", "Season", "HomeTeam", "AwayTeam", TARGET]].copy()
        predictions[["pH", "pD", "pA"]] = probabilities
        predictions.to_csv(RESULTS / f"preds_KNN_{name}.csv", index=False)

        tuning.extend(trials)
        curve = [trial["val_log_loss"] for trial in trials if trial["weights"] == best_params["weights"]]
        best_k = best_params["n_neighbors"]
        line, = ax.plot(K_VALUES, curve, marker="o", label=f"{name} (chosen k = {best_k})")
        ax.scatter(best_k, best_loss, s=120, color=line.get_color(), edgecolor="black", zorder=3)

    pd.DataFrame(tuning).to_csv(ROOT / "logs" / "step3_knn_tuning.csv", index=False)
    write_metrics(rows)
    league = pd.DataFrame(tables).round(1).reset_index()
    for column in tables:
        rank = "actual_rank" if column == "actual_pts" else column.replace("xPts", "rank")
        league[rank] = league.groupby("Season")[column].rank(ascending=False, method="min").astype(int)
    league.sort_values(["Season", "actual_rank"]).to_csv(RESULTS / "league_tables_knn.csv", index=False)

    ax.axhline(metrics(val[TARGET], bookmaker_probabilities(val))["log_loss"], color="grey", linestyle="--", label="Bookmaker")
    ax.axhline(metrics(val[TARGET], home_probabilities(train, val))["log_loss"], color="grey", linestyle=":", label="Always-Home")
    ax.set_xscale("log")
    ticks = [5, 10, 20, 50, 100, 200, 500]
    ax.set_xticks(ticks, labels=ticks)
    ax.set(ylim=(0.89, 1.08), xlabel="k (number of neighbours)", ylabel="Validation log loss",
           title="KNN: choosing k on validation (losses above 1.08 clipped)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "step3" / "knn_k_tuning.png", dpi=200)
    plt.close(fig)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
