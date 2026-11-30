"""Tune and score logistic regression."""

import json
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from feature_sets import CLASSES, FEATURE_SETS, TARGET
from step3_common import ROOT, champions, load_splits, metrics, proba_hda, season_label, season_points, write_metrics

LR_GRID = [{"C": c} for c in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 100)]

def make_model(params):
    return make_pipeline(StandardScaler(), LogisticRegression(C=params["C"], max_iter=5000))


all_features = sorted({f for fs in FEATURE_SETS.values() for f in fs})
splits = dict(zip(("train", "val", "test"), load_splits(all_features)))

(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "logs").mkdir(exist_ok=True)

log_lines = []


def log(s=""):
    print(s)
    log_lines.append(s)


log("# Logistic regression\n")
log("Rows: " + ", ".join(f"{s} {len(d)}" for s, d in splits.items()))
log(f"Classes order: {CLASSES}. Selection metric: val log loss. Test evaluated once, no refit.\n")

test_onehot = (splits["test"][TARGET].values[:, None] == np.array(CLASSES)[None, :]).astype(float)
league_tables = {"actual_pts": season_points(splits["test"], test_onehot)}

tuning_rows, result_rows = [], []
for fs_name, feats in FEATURE_SETS.items():
    model_name = "LR"
    tag = f"{model_name}-{fs_name}"
    Xtr, ytr = splits["train"][feats], splits["train"][TARGET]
    Xva, yva = splits["val"][feats], splits["val"][TARGET]
    Xte, yte = splits["test"][feats], splits["test"][TARGET]

    t0 = time.time()
    best = None
    seen = set()
    for params in LR_GRID:
        seen.add(json.dumps(params, sort_keys=True))
        m = make_model(params).fit(Xtr, ytr)
        val = metrics(yva, proba_hda(m, Xva))
        tuning_rows.append({"model": model_name, "feature_set": fs_name, "params": json.dumps(params),
                            **{f"val_{k}": v for k, v in val.items()}})
        if best is None or val["log_loss"] < best[1]["log_loss"]:
            best = (params, val, m)

    params, val, m = best
    P_test = proba_hda(m, Xte)
    test = metrics(yte, P_test)

    xpts = season_points(splits["test"], P_test)
    league_tables[f"xPts_{model_name}_{fs_name}"] = xpts
    result_rows.append({"model": model_name, "feature_set": fs_name,
                        **{k: round(v, 4) for k, v in test.items()}, "best_params": json.dumps(params), **champions(xpts)})
    pd.DataFrame({"match_id": splits["test"]["match_id"], "Season": splits["test"]["Season"],
                  "HomeTeam": splits["test"]["HomeTeam"], "AwayTeam": splits["test"]["AwayTeam"],
                  "FTResult": yte, "pH": P_test[:, 0], "pD": P_test[:, 1], "pA": P_test[:, 2]}
                 ).to_csv(ROOT / "results" / f"preds_{model_name}_{fs_name}.csv", index=False)

    cm = pd.DataFrame(confusion_matrix(yte, np.array(CLASSES)[P_test.argmax(1)], labels=CLASSES),
                      index=[f"true {c}" for c in CLASSES], columns=[f"pred {c}" for c in CLASSES])
    log(f"## {tag}  ({len(seen)} candidates, {time.time() - t0:.0f}s)")
    log(f"best params: {params}")
    log("val : " + "  ".join(f"{k} {v:.4f}" for k, v in val.items()))
    log("test: " + "  ".join(f"{k} {v:.4f}" for k, v in test.items()))
    log("test confusion matrix:\n```\n" + cm.to_string() + "\n```")
    coef = pd.DataFrame(m[-1].coef_, index=m[-1].classes_, columns=feats).loc[CLASSES].T.round(3)
    log("LR coefficients (standardised features; interpret collinear features with care):\n```\n"
        + coef.to_string() + "\n```")
    log()

pd.DataFrame(tuning_rows).to_csv(ROOT / "logs" / "step3_lr_tuning.csv", index=False)

write_metrics(result_rows)

tables = pd.DataFrame(league_tables).round(1).reset_index()
for col in [c for c in tables.columns if c.endswith("pts") or c.startswith("xPts")]:
    rank_col = "actual_rank" if col == "actual_pts" else col.replace("xPts", "rank")
    tables[rank_col] = tables.groupby("Season")[col].rank(ascending=False, method="min").astype(int)
tables = tables.sort_values(["Season", "actual_rank"])
tables.to_csv(ROOT / "results" / "league_tables_lr.csv", index=False)

actual_champs = {f"champion_{season_label(s)}": g.loc[g["actual_rank"] == 1, "Team"].iloc[0]
                 for s, g in tables.groupby("Season")}
log("## Predicted champions (most expected points over the season)")
log("Actual: " + ", ".join(f"{k[9:]} {v}" for k, v in actual_champs.items()))
log("```\n" + pd.DataFrame(result_rows)[["model", "feature_set", *actual_champs]].to_string(index=False) + "\n```\n")

log("## Test summary\n```\n" + pd.DataFrame(result_rows).drop(columns="best_params").to_string(index=False) + "\n```")
(ROOT / "logs" / "step3_lr_run_log.md").write_text("\n".join(log_lines), encoding="utf-8")
