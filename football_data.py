"""Download, cache and clean Premier League results from football-data.co.uk."""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parent / "data"
URL = "https://www.football-data.co.uk/mmz4281/{code}/E0.csv"

# "complete" seasons are downloaded once and cached forever.
# The in-progress season is re-downloaded when the cached copy is old.
SEASONS = {
    "2022-23": {"code": "2223", "complete": True},
    "2023-24": {"code": "2324", "complete": True},
    "2024-25": {"code": "2425", "complete": True},
    "2025-26": {"code": "2526", "complete": True},
    "2026-27": {"code": "2627", "complete": False},
}

CURRENT_SEASON_MAX_AGE_HOURS = 24
REQUIRED_COLUMNS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]

# Pre-match decimal odds, best source first. "Avg" is the average across
# bookmakers, collected before kickoff (the closing odds are the "AvgC" columns,
# which aren't used). Missing values fall back to the next source.
ODDS_SOURCES = [("AvgH", "AvgD", "AvgA"), ("B365H", "B365D", "B365A"), ("PSH", "PSD", "PSA")]
ODDS_COLUMNS = ["odds_home", "odds_draw", "odds_away"]
FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
FIXTURES_MAX_AGE_HOURS = 6


def extract_odds(raw):
    """Decimal home/draw/away odds for each row, NaN where none are given."""
    odds = pd.DataFrame(np.nan, index=raw.index, columns=ODDS_COLUMNS)
    for source in ODDS_SOURCES:
        if not all(col in raw.columns for col in source):
            continue
        values = raw[list(source)].apply(pd.to_numeric, errors="coerce")
        values.columns = ODDS_COLUMNS
        # Odds of 1.0 or less are not real prices
        values = values.where(values > 1.0)
        complete = values.notna().all(axis=1)
        fill = odds.isna().any(axis=1) & complete
        odds.loc[fill] = values.loc[fill]
    return odds


def clean_season(raw, season):
    """Turn a raw football-data CSV into a tidy match table."""
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"{season}: CSV is missing columns {missing}")

    df = raw[REQUIRED_COLUMNS].copy()
    df.columns = ["date", "home_team", "away_team", "home_goals", "away_goals"]

    df["date"] = pd.to_datetime(
        df["date"], dayfirst=True, errors="coerce", format="mixed"
    )
    df["home_goals"] = pd.to_numeric(df["home_goals"], errors="coerce")
    df["away_goals"] = pd.to_numeric(df["away_goals"], errors="coerce")

    # Drops blank rows and fixtures that haven't been played yet
    played = df.notna().all(axis=1)
    df = pd.concat([df, extract_odds(raw)], axis=1)[played].copy()

    df["home_team"] = df["home_team"].astype(str).str.strip()
    df["away_team"] = df["away_team"].astype(str).str.strip()
    df["home_goals"] = df["home_goals"].astype(int)
    df["away_goals"] = df["away_goals"].astype(int)

    df["result"] = np.select(
        [df["home_goals"] > df["away_goals"], df["home_goals"] < df["away_goals"]],
        ["H", "A"],
        default="D",
    )
    df.insert(0, "season", season)
    return df.reset_index(drop=True)


def _age_hours(path):
    modified = datetime.fromtimestamp(path.stat().st_mtime)
    return (datetime.now() - modified).total_seconds() / 3600


def load_season(season, refresh=False, data_dir=DATA_DIR):
    """Load one season from the local cache, downloading it if needed.

    Returns None if the season can't be loaded at all.
    """
    info = SEASONS[season]
    path = Path(data_dir) / f"E0_{info['code']}.csv"

    needs_download = (
        refresh
        or not path.exists()
        or (not info["complete"] and _age_hours(path) > CURRENT_SEASON_MAX_AGE_HOURS)
    )

    if needs_download:
        try:
            print(f"  Downloading {season}...")
            response = requests.get(URL.format(code=info["code"]), timeout=15)
            response.raise_for_status()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(response.text, encoding="utf-8")
        except requests.RequestException as error:
            if not path.exists():
                print(f"  Couldn't get {season}: {error}")
                return None
            print(f"  Couldn't refresh {season} ({error}); using cached copy")
    else:
        print(f"  Using cached {season}")

    return clean_season(pd.read_csv(path, encoding="utf-8-sig"), season)


def load_fixture_odds(home, away, data_dir=DATA_DIR):
    """Odds for an upcoming Premier League match from football-data's weekly
    fixtures list, as (home, draw, away) decimal odds. None if not listed."""
    path = Path(data_dir) / "fixtures.csv"
    try:
        if not path.exists() or _age_hours(path) > FIXTURES_MAX_AGE_HOURS:
            response = requests.get(FIXTURES_URL, timeout=15)
            response.raise_for_status()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(response.text, encoding="utf-8")
        raw = pd.read_csv(path, encoding="utf-8-sig")
    except (requests.RequestException, OSError, pd.errors.ParserError):
        return None

    if not {"Div", "HomeTeam", "AwayTeam"} <= set(raw.columns):
        return None
    raw = raw[raw["Div"] == "E0"]
    match = raw[
        (raw["HomeTeam"].astype(str).str.strip() == home)
        & (raw["AwayTeam"].astype(str).str.strip() == away)
    ]
    if match.empty:
        return None
    odds = extract_odds(match).iloc[0]
    return None if odds.isna().any() else tuple(float(x) for x in odds)


def load_matches(refresh=False, data_dir=DATA_DIR):
    """Load every season into one chronologically sorted DataFrame."""
    print("Loading Premier League data...")
    frames = []
    for season in SEASONS:
        season_data = load_season(season, refresh=refresh, data_dir=data_dir)
        if season_data is not None and len(season_data) > 0:
            print(f"    {season}: {len(season_data)} matches")
            frames.append(season_data)

    if not frames:
        raise RuntimeError("No match data could be loaded.")

    matches = pd.concat(frames, ignore_index=True)

    # Stable sort keeps the CSV order for matches played on the same day
    matches = matches.sort_values("date", kind="stable").reset_index(drop=True)
    print(f"Total matches loaded: {len(matches)}")
    return matches
