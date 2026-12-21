"""Model selection, evaluation and prediction.

Workflow
1. Tuning:      train on 2022-23 + 2023-24, pick the model on 2024-25
2. Evaluation:  retrain the chosen model on 2022-23 to 2024-25, test on 2025-26
3. Final model: retrain on every match played so far (including 2026-27)

Models are chosen by log-loss, which scores the predicted probabilities,
not just the single most likely outcome.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURE_COLUMNS, MARKET_COLUMNS

LABELS = ["H", "D", "A"]
LABEL_NAMES = {"H": "Home Win", "D": "Draw", "A": "Away Win"}

TUNE_TRAIN_SEASONS = ["2022-23", "2023-24"]
VALIDATION_SEASON = "2024-25"
EVAL_TRAIN_SEASONS = ["2022-23", "2023-24", "2024-25"]
TEST_SEASON = "2025-26"

# Ratings and form need a few rounds to mean anything, so the first
# matches of the data set are left out of training and evaluation.
WARMUP_MATCHES = 100

RANDOM_STATE = 42


# --------------------------------------------------------------------------
# Candidate models
# --------------------------------------------------------------------------
@dataclass
class Candidate:
    name: str
    estimator: object
    param_grid: dict
    features: list = field(default_factory=lambda: list(FEATURE_COLUMNS))

    @property
    def needs_odds(self):
        return any(f in MARKET_COLUMNS for f in self.features)

    def build(self, params):
        return clone(self.estimator).set_params(**params)


def candidates(include_market=False):
    """Stats-only models; with include_market, only the stats + market model."""
    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    c_values = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
    # scikit-learn 1.10 replaced C with alpha (alpha = 1 / C, same results)
    if "alpha" in LogisticRegression().get_params():
        strength = {"logisticregression__alpha": [1 / c for c in c_values]}
    else:
        strength = {"logisticregression__C": c_values}

    if include_market:
        return [Candidate(
            name="Logistic regression (Elo + market)",
            estimator=logistic,
            param_grid=strength,
            features=["elo_difference", "market_home", "market_away"],
        )]

    return [
        Candidate(
            name="Logistic regression (Elo only)",
            estimator=logistic,
            param_grid=strength,
            features=["elo_difference"],
        ),
        Candidate(
            name="Logistic regression",
            estimator=logistic,
            param_grid=strength,
        ),
        Candidate(
            name="Random forest",
            estimator=RandomForestClassifier(
                n_estimators=300, max_features="sqrt",
                random_state=RANDOM_STATE, n_jobs=-1,
            ),
            # Bigger leaves give smoother, better-calibrated probabilities
            param_grid={
                "max_depth": [4, 6, 8, None],
                "min_samples_leaf": [5, 20, 50],
            },
        ),
    ]


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def ordered_proba(model, X):
    """Predicted probabilities with columns in H, D, A order."""
    proba = model.predict_proba(X)
    order = [list(model.classes_).index(label) for label in LABELS]
    return proba[:, order]


def per_match_log_loss(y, proba):
    idx = np.array([LABELS.index(label) for label in y])
    p = np.clip(proba[np.arange(len(idx)), idx], 1e-15, 1)
    return -np.log(p)


def score(y, proba):
    y = np.asarray(y)
    predictions = np.array(LABELS)[proba.argmax(axis=1)]
    onehot = (y[:, None] == np.array(LABELS)[None, :]).astype(float)
    cm = confusion_matrix(y, predictions, labels=LABELS)
    draw_total = cm[1].sum()

    return {
        "accuracy": accuracy_score(y, predictions),
        # Computed directly: sklearn's log_loss expects alphabetical
        # column order (A, D, H), but these columns are H, D, A.
        "log_loss": float(per_match_log_loss(y, proba).mean()),
        "brier": float(((proba - onehot) ** 2).sum(axis=1).mean()),
        "draw_recall": cm[1, 1] / draw_total if draw_total else 0.0,
        "confusion_matrix": cm,
        "predictions": predictions,
    }


def baseline_proba(y_train, n):
    """Always predict how often each result happened in training."""
    freq = pd.Series(y_train).value_counts(normalize=True)
    row = np.array([freq.get(label, 0.0) for label in LABELS])
    return np.tile(row, (n, 1))


def bootstrap_difference(model_values, baseline_values, n_boot=2000, seed=RANDOM_STATE):
    """95% interval for mean(model - baseline) by resampling test matches."""
    diff = np.asarray(model_values, float) - np.asarray(baseline_values, float)
    rng = np.random.default_rng(seed)
    samples = rng.choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
    return float(diff.mean()), float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


# --------------------------------------------------------------------------
# Workflow
# --------------------------------------------------------------------------
def split(data, seasons):
    if isinstance(seasons, str):
        seasons = [seasons]
    return data[data["season"].isin(seasons)]


def with_odds(data):
    """Only the matches that have bookmaker odds."""
    if not set(MARKET_COLUMNS) <= set(data.columns):
        return data.iloc[0:0]
    return data.dropna(subset=MARKET_COLUMNS)


def tune(data, include_market=False):
    """Try every candidate configuration and keep the best validation log-loss."""
    if include_market:
        data = with_odds(data)
    train = split(data, TUNE_TRAIN_SEASONS)
    val = split(data, VALIDATION_SEASON)
    if len(train) == 0 or len(val) == 0:
        raise RuntimeError("Not enough seasons loaded for tuning.")

    results = []
    for cand in candidates(include_market):
        for params in ParameterGrid(cand.param_grid):
            model = cand.build(params).fit(train[cand.features], train["result"])
            metrics = score(val["result"], ordered_proba(model, val[cand.features]))
            results.append({
                "model": cand.name,
                "params": params,
                "log_loss": metrics["log_loss"],
                "accuracy": metrics["accuracy"],
                "candidate": cand,
            })

    results = pd.DataFrame(results).sort_values("log_loss").reset_index(drop=True)
    return results


@dataclass
class MarketComparison:
    """How the models compare with the bookmakers on test matches with odds."""
    n_matches: int
    metrics: dict             # name -> score() result, all on the same matches
    combined: Candidate       # the stats + market model
    combined_params: dict
    stats_vs_market: tuple    # log-loss gain of stats model over market (CI)
    combined_vs_market: tuple # log-loss gain of stats + market over market (CI)


@dataclass
class Evaluation:
    candidate: Candidate
    params: dict
    tuning_results: pd.DataFrame
    test_metrics: dict
    baseline_metrics: dict
    family_test_metrics: dict
    accuracy_gain: tuple
    log_loss_gain: tuple
    importance: pd.DataFrame
    n_train: int
    n_test: int
    market: MarketComparison = None


def evaluate(data):
    """Tune on 2024-25, then measure the chosen model once on 2025-26."""
    data = data.iloc[WARMUP_MATCHES:]
    tuning = tune(data)
    best = tuning.iloc[0]
    cand, params = best["candidate"], best["params"]

    train = split(data, EVAL_TRAIN_SEASONS)
    test = split(data, TEST_SEASON)
    if len(test) == 0:
        raise RuntimeError(f"No {TEST_SEASON} matches loaded for testing.")
    y_test = test["result"].to_numpy()

    model = cand.build(params).fit(train[cand.features], train["result"])
    proba = ordered_proba(model, test[cand.features])
    test_metrics = score(y_test, proba)

    base = baseline_proba(train["result"], len(test))
    baseline_metrics = score(y_test, base)

    # Best configuration of each model family on the test season, for the
    # comparison chart. (The pick above was made on validation only.)
    family_test_metrics = {"Baseline (result frequencies)": baseline_metrics}
    for name, group in tuning.groupby("model", sort=False):
        row = group.iloc[0]
        fam = row["candidate"]
        fam_model = fam.build(row["params"]).fit(train[fam.features], train["result"])
        family_test_metrics[name] = score(y_test, ordered_proba(fam_model, test[fam.features]))

    accuracy_gain = bootstrap_difference(
        test_metrics["predictions"] == y_test,
        baseline_metrics["predictions"] == y_test,
    )
    # Positive = model has lower (better) log-loss than the baseline
    log_loss_gain = bootstrap_difference(
        per_match_log_loss(y_test, base), per_match_log_loss(y_test, proba)
    )

    perm = permutation_importance(
        model, test[cand.features], y_test, scoring="neg_log_loss",
        n_repeats=20, random_state=RANDOM_STATE,
    )
    importance = pd.DataFrame({
        "feature": cand.features,
        "importance": perm.importances_mean,
        "std": perm.importances_std,
    }).sort_values("importance", ascending=False)

    market = compare_with_market(data, model, cand)

    return Evaluation(
        market=market,
        candidate=cand, params=params, tuning_results=tuning,
        test_metrics=test_metrics, baseline_metrics=baseline_metrics,
        family_test_metrics=family_test_metrics,
        accuracy_gain=accuracy_gain, log_loss_gain=log_loss_gain,
        importance=importance, n_train=len(train), n_test=len(test),
    )


def compare_with_market(data, stats_model, stats_candidate):
    """Score the bookmakers, the stats model and a stats + market model on the
    same test matches. Returns None if there are no odds in the data."""
    odds_data = with_odds(data)
    test = split(odds_data, TEST_SEASON)
    if len(test) == 0 or len(split(odds_data, VALIDATION_SEASON)) == 0:
        return None
    y = test["result"].to_numpy()

    market_proba = test[MARKET_COLUMNS].to_numpy()
    stats_proba = ordered_proba(stats_model, test[stats_candidate.features])

    best = tune(odds_data, include_market=True).iloc[0]
    combined, params = best["candidate"], best["params"]
    train = split(odds_data, EVAL_TRAIN_SEASONS)
    combined_model = combined.build(params).fit(train[combined.features], train["result"])
    combined_proba = ordered_proba(combined_model, test[combined.features])

    market_loss = per_match_log_loss(y, market_proba)
    return MarketComparison(
        n_matches=len(test),
        metrics={
            "Bookmakers (market average odds)": score(y, market_proba),
            f"{stats_candidate.name} [stats only]": score(y, stats_proba),
            combined.name: score(y, combined_proba),
        },
        combined=combined,
        combined_params=params,
        stats_vs_market=bootstrap_difference(market_loss, per_match_log_loss(y, stats_proba)),
        combined_vs_market=bootstrap_difference(market_loss, per_match_log_loss(y, combined_proba)),
    )


def train_final(data, candidate, params):
    """Retrain the chosen model on every match played so far."""
    data = data.iloc[WARMUP_MATCHES:]
    if candidate.needs_odds:
        data = with_odds(data)
    return candidate.build(params).fit(data[candidate.features], data["result"])


def predict(model, candidate, features_row):
    """Return {'H': p, 'D': p, 'A': p} for one upcoming match."""
    proba = ordered_proba(model, features_row[candidate.features])[0]
    return dict(zip(LABELS, proba))
