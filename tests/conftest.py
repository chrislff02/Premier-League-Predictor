"""Shared test helpers: a small fake league so tests never need the internet."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Let tests import the project modules from the repository root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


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
        start = pd.Timestamp(f"{2022 + s}-08-10")

        for i, (home, away) in enumerate(fixtures):
            home_rate = np.exp(0.30 + strengths[home] - strengths[away])
            away_rate = np.exp(0.05 + strengths[away] - strengths[home])
            hg, ag = rng.poisson(home_rate), rng.poisson(away_rate)
            rows.append({
                "season": season,
                "date": start + pd.Timedelta(days=i // 10 * 7),
                "home_team": home,
                "away_team": away,
                "home_goals": int(hg),
                "away_goals": int(ag),
                "result": "H" if hg > ag else ("A" if ag > hg else "D"),
            })

    return pd.DataFrame(rows).sort_values("date", kind="stable").reset_index(drop=True)


@pytest.fixture
def league():
    return make_league()
