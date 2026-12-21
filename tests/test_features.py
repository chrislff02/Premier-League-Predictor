import pandas as pd
import pytest

from conftest import make_league
from features import (
    FEATURE_COLUMNS, MARKET_COLUMNS, START_ELO, TeamTracker, build_features,
    implied_probabilities, match_features, resolve_team,
)


def test_no_future_information(league):
    """Changing a result must not change the features of any earlier match."""
    original, _ = build_features(league)

    cut = 900
    changed = league.copy()
    changed.loc[cut:, "home_goals"] = 9
    changed.loc[cut:, "away_goals"] = 0
    changed.loc[cut:, "result"] = "H"
    altered, _ = build_features(changed)

    pd.testing.assert_frame_equal(
        original.loc[:cut, FEATURE_COLUMNS], altered.loc[:cut, FEATURE_COLUMNS]
    )
    # Sanity check: later matches really did change
    assert not original.loc[cut + 1:, FEATURE_COLUMNS].equals(
        altered.loc[cut + 1:, FEATURE_COLUMNS]
    )


def test_first_match_uses_defaults(league):
    data, _ = build_features(league)
    first = data.iloc[0]
    assert first["home_elo"] == START_ELO
    assert first["elo_difference"] == 0


def test_elo_is_zero_sum():
    tracker = TeamTracker()
    tracker.update("A", "B", 3, 0)
    tracker.update("B", "C", 1, 1)
    total = sum(t.elo for t in tracker.teams.values())
    assert total == pytest.approx(3 * START_ELO)


def test_form_is_points_per_game():
    tracker = TeamTracker()
    tracker.update("A", "B", 2, 0)   # A win
    tracker.update("A", "C", 1, 1)   # A draw
    assert tracker.state("A").form == pytest.approx(2.0)
    assert tracker.state("A").goals_for == pytest.approx(1.5)


def test_promoted_teams_start_at_relegated_average():
    league = make_league(seasons=("2022-23", "2023-24"), n_promoted=3)
    first = set(league.loc[league.season == "2022-23", "home_team"])
    second = set(league.loc[league.season == "2023-24", "home_team"])
    relegated, promoted = first - second, second - first
    assert len(promoted) == 3

    tracker = TeamTracker()
    for m in league[league.season == "2022-23"].itertuples():
        tracker.update(m.home_team, m.away_team, m.home_goals, m.away_goals)
    tracker.new_season(relegated)

    expected = sum(tracker.teams[t].elo for t in relegated) / 3
    assert expected < START_ELO
    for team in promoted:
        assert tracker.state(team).elo == pytest.approx(expected)


def test_requires_sorted_dates(league):
    with pytest.raises(ValueError, match="sorted"):
        build_features(league.iloc[::-1])


def test_match_features_shape(league):
    _, tracker = build_features(league)
    row = match_features(tracker, "Team 01", "Team 02")
    assert list(row.columns) == FEATURE_COLUMNS
    assert len(row) == 1


@pytest.mark.parametrize("typed, expected", [
    ("Arsenal", "Arsenal"),
    ("arsenal", "Arsenal"),
    ("Man Utd", "Man United"),
    ("Nottingham Forest", "Nott'm Forest"),
])
def test_resolve_team(typed, expected):
    known = {"Arsenal", "Man United", "Nott'm Forest", "Liverpool"}
    assert resolve_team(typed, known) == expected


def test_resolve_team_suggests_close_names():
    with pytest.raises(ValueError, match="Did you mean: Liverpool"):
        resolve_team("Liverpol", {"Arsenal", "Liverpool"})


def test_implied_probabilities_remove_margin():
    probs = implied_probabilities(2.0, 3.5, 4.0)
    assert sum(probs) == pytest.approx(1.0)
    # Order is kept: the shortest price is the most likely result
    assert probs[0] > probs[2] > probs[1] or probs[0] > probs[1] > probs[2]
    assert probs[0] == pytest.approx((1 / 2.0) / (1 / 2.0 + 1 / 3.5 + 1 / 4.0))


def test_market_columns_added_when_odds_present(league):
    data, tracker = build_features(league)
    assert data[MARKET_COLUMNS].sum(axis=1).round(9).eq(1).all()
    row = match_features(tracker, "Team 01", "Team 02", odds=(2.0, 3.5, 4.0))
    assert list(row.columns) == FEATURE_COLUMNS + MARKET_COLUMNS
    assert "market_home" not in match_features(tracker, "Team 01", "Team 02").columns
