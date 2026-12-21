import pandas as pd
import pytest
import requests

import football_data
from football_data import clean_season, load_season

RAW_CSV = """Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR
E0,05/08/2022,20:00,Crystal Palace,Arsenal,0,2,A
E0,06/08/22,12:30,Fulham,Liverpool,2,2,D
E0,06/08/2022,15:00, Bournemouth ,Aston Villa,2,0,H
E0,20/05/2023,15:00,Brentford,Man City,,,
,,,,,,,
"""


def write_raw(path):
    path.write_text(RAW_CSV, encoding="utf-8")
    return path


def test_clean_season_parses_rows(tmp_path):
    raw = pd.read_csv(write_raw(tmp_path / "raw.csv"))
    df = clean_season(raw, "2022-23")

    # Unplayed fixture and blank row are dropped
    assert len(df) == 3
    assert list(df["result"]) == ["A", "D", "H"]
    assert (df["season"] == "2022-23").all()
    # Both 4-digit and 2-digit years are read day-first
    assert df["date"].tolist() == [
        pd.Timestamp("2022-08-05"), pd.Timestamp("2022-08-06"), pd.Timestamp("2022-08-06")
    ]
    # Stray spaces in team names are removed
    assert df.loc[2, "home_team"] == "Bournemouth"
    assert df["home_goals"].dtype.kind == "i"


def test_clean_season_rejects_wrong_file():
    with pytest.raises(ValueError, match="missing columns"):
        clean_season(pd.DataFrame({"foo": [1]}), "2022-23")


def test_cached_season_needs_no_network(tmp_path, monkeypatch):
    write_raw(tmp_path / "E0_2223.csv")

    def no_network(*args, **kwargs):
        raise AssertionError("should not download a cached complete season")

    monkeypatch.setattr(football_data.requests, "get", no_network)
    df = load_season("2022-23", data_dir=tmp_path)
    assert len(df) == 3


def test_failed_refresh_falls_back_to_cache(tmp_path, monkeypatch):
    write_raw(tmp_path / "E0_2223.csv")

    def offline(*args, **kwargs):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(football_data.requests, "get", offline)
    df = load_season("2022-23", refresh=True, data_dir=tmp_path)
    assert len(df) == 3


def test_missing_season_without_network_returns_none(tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(football_data.requests, "get", offline)
    assert load_season("2022-23", data_dir=tmp_path) is None


ODDS_CSV = """Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,B365H,B365D,B365A,AvgH,AvgD,AvgA
E0,05/08/2022,Crystal Palace,Arsenal,0,2,4.2,3.6,1.9,4.39,3.59,1.88
E0,06/08/2022,Fulham,Liverpool,2,2,7.0,4.5,1.45,,,
E0,06/08/2022,Bournemouth,Aston Villa,2,0,,,,,,
"""


def test_odds_use_average_then_fall_back(tmp_path):
    path = tmp_path / "odds.csv"
    path.write_text(ODDS_CSV)
    df = clean_season(pd.read_csv(path), "2022-23")

    assert df.loc[0, ["odds_home", "odds_draw", "odds_away"]].tolist() == [4.39, 3.59, 1.88]
    # No market average -> Bet365
    assert df.loc[1, ["odds_home", "odds_draw", "odds_away"]].tolist() == [7.0, 4.5, 1.45]
    # No odds at all -> row is kept with NaN odds
    assert len(df) == 3
    assert df.loc[2, ["odds_home", "odds_draw", "odds_away"]].isna().all()


def test_fixture_odds_lookup(tmp_path, monkeypatch):
    (tmp_path / "fixtures.csv").write_text(
        "Div,Date,HomeTeam,AwayTeam,AvgH,AvgD,AvgA\n"
        "E1,26/12/2026,Leeds,Hull,2.0,3.4,3.9\n"
        "E0,26/12/2026,Arsenal,Liverpool,1.9,3.8,4.1\n"
    )
    monkeypatch.setattr(football_data.requests, "get", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("fresh cache should not download")))
    assert football_data.load_fixture_odds("Arsenal", "Liverpool", tmp_path) == (1.9, 3.8, 4.1)
    assert football_data.load_fixture_odds("Liverpool", "Arsenal", tmp_path) is None
