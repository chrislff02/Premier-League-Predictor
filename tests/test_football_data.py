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
