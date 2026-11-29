"""Shared scoring and data handling for Step 3."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score

from feature_sets import BOOKMAKER_PROBS, CLASSES, TARGET

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load_splits(required):
    matches = pd.read_csv(ROOT / "data_processed" / "epl_step2.csv")
    splits = tuple(matches[matches["Split"] == label].reset_index(drop=True)
                   for label in ("train", "val", "test"))
    for split in splits:
        assert not split.empty and split[required].notna().all().all()
    dates = [pd.to_datetime(split["MatchDate"]) for split in splits]
    assert dates[0].max() < dates[1].min() and dates[1].max() < dates[2].min()
    return splits


def home_probabilities(train, matches):
    freq = train[TARGET].value_counts(normalize=True).reindex(CLASSES).to_numpy()
    assert np.isfinite(freq).all() and freq.argmax() == CLASSES.index("H")
    return np.tile(freq, (len(matches), 1))


def bookmaker_probabilities(matches):
    probabilities = matches[BOOKMAKER_PROBS].to_numpy()
    assert (probabilities >= 0).all() and np.allclose(probabilities.sum(axis=1), 1)
    return probabilities


def proba_hda(model, X):
    """predict_proba with columns reordered to CLASSES = [H, D, A] (sklearn sorts them A, D, H)."""
    P = model.predict_proba(X)
    order = [list(model.classes_).index(c) for c in CLASSES]
    return P[:, order]


def metrics(y, P):
    y = np.asarray(y)
    pred = np.array(CLASSES)[P.argmax(axis=1)]
    onehot = (y[:, None] == np.array(CLASSES)[None, :]).astype(float)
    # NB: sklearn's log_loss / roc_auc_score assume probability columns in SORTED label order (A, D, H),
    # so with our H, D, A columns we compute them explicitly instead.
    p_true = np.clip(P[onehot == 1], np.finfo(float).eps, 1)  # same clipping as sklearn (a 0% prob for the actual result)
    srt = np.argsort(CLASSES)  # cross-check against sklearn with columns in its expected (sorted) order
    assert np.isclose(-np.mean(np.log(p_true)), log_loss(y, P[:, srt], labels=sorted(CLASSES)))
    assert np.isclose(np.mean([roc_auc_score(onehot[:, k], P[:, k]) for k in range(len(CLASSES))]),
                      roc_auc_score(y, P[:, srt], multi_class="ovr", average="macro", labels=sorted(CLASSES)))
    return {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, labels=CLASSES, average="macro"),
        "log_loss": float(-np.mean(np.log(p_true))),                     # natural log
        "brier": float(np.mean(np.sum((P - onehot) ** 2, axis=1))),     # sum over classes, range 0-2
        "roc_auc": float(np.mean([roc_auc_score(onehot[:, k], P[:, k])  # one-vs-rest, macro
                                  for k in range(len(CLASSES))])),
    }


def season_points(matches, P):
    """Points per (Season, Team). With P = [pH, pD, pA] these are EXPECTED points (3*P(win) + 1*P(draw));
    with P = one-hot actual results they are the real league points."""
    home = pd.DataFrame({"Season": matches["Season"], "Team": matches["HomeTeam"], "pts": 3 * P[:, 0] + P[:, 1]})
    away = pd.DataFrame({"Season": matches["Season"], "Team": matches["AwayTeam"], "pts": 3 * P[:, 2] + P[:, 1]})
    return pd.concat([home, away]).groupby(["Season", "Team"])["pts"].sum()


def season_label(start_year):
    return f"{start_year}_{(start_year + 1) % 100:02d}"  # 2024 -> "2024_25"


def champions(points):
    return {f"champion_{season_label(season)}": teams.idxmax()[1]
            for season, teams in points.groupby(level="Season")}


def write_metrics(rows):
    new = pd.DataFrame(rows)
    path = RESULTS / "test_metrics.csv"
    RESULTS.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_csv(path).drop(columns="owner", errors="ignore")
        new = pd.concat([old, new], ignore_index=True)
    new = new.drop_duplicates(["model", "feature_set"], keep="last")
    with NamedTemporaryFile(dir=RESULTS, delete=False) as file:
        temporary = Path(file.name)
    try:
        new.to_csv(temporary, index=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
