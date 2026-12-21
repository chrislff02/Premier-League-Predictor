"""Shared test helpers: a small fake league so tests never need the internet."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Let tests import the project modules from the repository root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def bookmaker_odds(home_rate, away_rate, rng, margin=0.05, noise=0.15):
    """Fake bookmaker odds: true outcome chances, blurred a bit, plus a margin."""
    goals = np.arange(11)
    log_fact = np.cumsum(np.log(np.maximum(goals, 1)))
    ph = np.exp(goals * np.log(home_rate) - home_rate - log_fact)
    pa = np.exp(goals * np.log(away_rate) - away_rate - log_fact)
    grid = np.outer(ph, pa)
    probs = np.array([np.tril(grid, -1).sum(), np.trace(grid), np.triu(grid, 1).sum()])
    probs = probs * np.exp(rng.normal(0, noise, 3))
    probs = probs / probs.sum() * (1 + margin)
    return np.round(1 / probs, 2)


def make_league(seasons=("2022-23", "2023-24", "2024-25", "2025-26"),
                n_teams=20, n_promoted=3, seed=0):
    """Generate a fake league with hidden team strengths and Poisson goals.

    Each season every team plays every other team home and away. The weakest
    teams are swapped for new ones between seasons, like promotion/relegation.
    """
    rng = np.random.default_rng(seed)
    strengths = {f"Team {i:02d}": rng.normal(0, 0.35) for i in range(n_teams)}
    next_id = n_teams
    rows = []

    for s, season in enumerate(seasons):
        if s > 0:
            weakest = sorted(strengths, key=strengths.get)[:n_promoted]
            for team in weakest:
                del strengths[team]
                strengths[f"Team {next_id:02d}"] = rng.normal(-0.25, 0.15)
                next_id += 1

        teams = list(strengths)
        fixtures = [(h, a) for h in teams for a in teams if h != a]
        rng.shuffle(fixtures)
        # One "matchday" of 10 games per week
        matchdays = pd.date_range(f"{2022 + s}-08-10", periods=len(fixtures) // 10 + 1, freq="7D")

        for i, (home, away) in enumerate(fixtures):
            home_rate = np.exp(0.30 + strengths[home] - strengths[away])
            away_rate = np.exp(0.05 + strengths[away] - strengths[home])
            hg, ag = rng.poisson(home_rate), rng.poisson(away_rate)
            odds = bookmaker_odds(home_rate, away_rate, rng)
            rows.append({
                "season": season,
                "date": matchdays[i // 10],
                "home_team": home,
                "away_team": away,
                "home_goals": int(hg),
                "away_goals": int(ag),
                "result": "H" if hg > ag else ("A" if ag > hg else "D"),
                "odds_home": odds[0],
                "odds_draw": odds[1],
                "odds_away": odds[2],
            })

    return pd.DataFrame(rows).sort_values("date", kind="stable").reset_index(drop=True)


@pytest.fixture
def league():
    return make_league()
