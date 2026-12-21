import numpy as np
import pytest

from conftest import make_league
from features import build_features, match_features
from model import (
    LABELS, baseline_proba, bootstrap_difference, evaluate, predict, score, train_final,
)


@pytest.fixture(scope="module")
def evaluated():
    data, tracker = build_features(make_league(seed=1))
    return data, tracker, evaluate(data)


def test_score_perfect_predictions():
    y = np.array(["H", "D", "A"])
    m = score(y, np.eye(3))
    assert m["accuracy"] == 1.0
    assert m["draw_recall"] == 1.0
    assert m["log_loss"] == pytest.approx(0, abs=1e-9)
    assert m["brier"] == pytest.approx(0)


def test_baseline_uses_training_frequencies():
    proba = baseline_proba(["H", "H", "D", "A"], 2)
    assert proba.shape == (2, 3)
    assert proba[0].tolist() == [0.5, 0.25, 0.25]


def test_bootstrap_interval_contains_mean():
    mean, low, high = bootstrap_difference([1, 0, 1, 1], [0, 0, 1, 0])
    assert low <= mean <= high
    assert mean == pytest.approx(0.5)


def test_evaluation_runs_and_beats_baseline(evaluated):
    _, _, ev = evaluated
    assert ev.n_test == 380
    # The fake league has real strength differences, so a model should
    # have lower log-loss than just guessing result frequencies.
    assert ev.test_metrics["log_loss"] < ev.baseline_metrics["log_loss"]
    assert set(ev.importance["feature"]) == set(ev.candidate.features)


def test_prediction_probabilities_sum_to_one(evaluated):
    data, tracker, ev = evaluated
    model = train_final(data, ev.candidate, ev.params)
    probs = predict(model, ev.candidate, match_features(tracker, "Team 01", "Team 02"))
    assert list(probs) == LABELS
    assert sum(probs.values()) == pytest.approx(1.0)


def test_market_comparison(evaluated):
    _, _, ev = evaluated
    mk = ev.market
    assert mk is not None and mk.n_matches == 380
    assert mk.combined.needs_odds
    market = mk.metrics["Bookmakers (market average odds)"]
    # Fake bookmakers know the true strengths, so they beat the baseline
    assert market["log_loss"] < ev.baseline_metrics["log_loss"]
    mean, low, high = mk.stats_vs_market
    assert low <= mean <= high


def test_market_comparison_skipped_without_odds():
    league = make_league(seed=1).drop(columns=["odds_home", "odds_draw", "odds_away"])
    data, _ = build_features(league)
    assert evaluate(data).market is None


def test_combined_model_predicts_with_odds(evaluated):
    data, tracker, ev = evaluated
    mk = ev.market
    model = train_final(data, mk.combined, mk.combined_params)
    row = match_features(tracker, "Team 01", "Team 02", odds=(2.0, 3.4, 3.8))
    assert sum(predict(model, mk.combined, row).values()) == pytest.approx(1.0)
