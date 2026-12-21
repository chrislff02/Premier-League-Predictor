"""Pre-match features built only from information available before kickoff.

Matches are processed in date order. For every match the features are read
from the current team ratings FIRST, and only then are the ratings updated
with the result. That is what keeps future information out of the features.
"""

import difflib
from collections import deque
from dataclasses import dataclass, field

import pandas as pd

FORM_WINDOW = 5            # recent matches used for form / goals averages
START_ELO = 1500.0
ELO_K = 20.0               # how far one result moves a rating
ELO_HOME_ADVANTAGE = 60.0  # rating points added to the home side's expectation
ELO_SEASON_REGRESSION = 0.25  # each new season, ratings move 25% back to 1500

# Used when a team has no history yet
DEFAULT_PPG = 1.4
DEFAULT_GOALS = 1.4

FEATURE_COLUMNS = [
    "home_elo",
    "away_elo",
    "home_form",
    "away_form",
    "home_goals_avg",
    "away_goals_avg",
    "home_conceded_avg",
    "away_conceded_avg",
    "elo_difference",
    "form_difference",
    "goals_avg_difference",
    "conceded_difference",
]

# Bookmaker probabilities, from the pre-match odds (not used by the
# stats-only models, which work for any matchup without odds)
MARKET_COLUMNS = ["market_home", "market_draw", "market_away"]

TEAM_ALIASES = {
    "manchester united": "Man United",
    "man utd": "Man United",
    "manchester city": "Man City",
    "tottenham hotspur": "Tottenham",
    "spurs": "Tottenham",
    "newcastle united": "Newcastle",
    "nottingham forest": "Nott'm Forest",
    "nottm forest": "Nott'm Forest",
    "leeds united": "Leeds",
    "wolverhampton": "Wolves",
    "wolverhampton wanderers": "Wolves",
    "west ham united": "West Ham",
    "brighton and hove albion": "Brighton",
}


def match_points(goals_for, goals_against):
    if goals_for > goals_against:
        return 3
    if goals_for == goals_against:
        return 1
    return 0


@dataclass
class TeamState:
    elo: float = START_ELO
    recent: deque = field(default_factory=lambda: deque(maxlen=FORM_WINDOW))
    last_played: pd.Timestamp = None

    def _average(self, index, default):
        if not self.recent:
            return default
        return sum(game[index] for game in self.recent) / len(self.recent)

    @property
    def form(self):
        """Average points per game over the last few matches."""
        return self._average(0, DEFAULT_PPG)

    @property
    def goals_for(self):
        return self._average(1, DEFAULT_GOALS)

    @property
    def goals_against(self):
        return self._average(2, DEFAULT_GOALS)


class TeamTracker:
    """Keeps a rating and recent-form record for every team."""

    def __init__(self):
        self.teams = {}
        # Rating given to a team the first time it appears. After the first
        # season this becomes the average rating of the relegated teams,
        # because promoted sides are usually about that strong.
        self.newcomer_elo = START_ELO

    def state(self, team):
        if team not in self.teams:
            self.teams[team] = TeamState(elo=self.newcomer_elo)
        return self.teams[team]

    def features(self, home, away):
        h, a = self.state(home), self.state(away)
        return {
            "home_elo": h.elo,
            "away_elo": a.elo,
            "home_form": h.form,
            "away_form": a.form,
            "home_goals_avg": h.goals_for,
            "away_goals_avg": a.goals_for,
            "home_conceded_avg": h.goals_against,
            "away_conceded_avg": a.goals_against,
            "elo_difference": h.elo - a.elo,
            "form_difference": h.form - a.form,
            "goals_avg_difference": h.goals_for - a.goals_for,
            "conceded_difference": h.goals_against - a.goals_against,
        }

    def update(self, home, away, home_goals, away_goals, date=None):
        h, a = self.state(home), self.state(away)

        expected_home = 1 / (
            1 + 10 ** (-(h.elo + ELO_HOME_ADVANTAGE - a.elo) / 400)
        )
        if home_goals > away_goals:
            actual_home = 1.0
        elif home_goals == away_goals:
            actual_home = 0.5
        else:
            actual_home = 0.0

        change = ELO_K * (actual_home - expected_home)
        h.elo += change
        a.elo -= change

        h.recent.append(
            (match_points(home_goals, away_goals), home_goals, away_goals)
        )
        a.recent.append(
            (match_points(away_goals, home_goals), away_goals, home_goals)
        )
        h.last_played = a.last_played = date

    def new_season(self, relegated=()):
        """Start a new season.

        Ratings are pulled part of the way back to average, and promoted
        teams will start at the average rating of the relegated teams.
        """
        for state in self.teams.values():
            state.elo = START_ELO + (state.elo - START_ELO) * (
                1 - ELO_SEASON_REGRESSION
            )

        relegated_elos = [self.teams[t].elo for t in relegated if t in self.teams]
        if relegated_elos:
            self.newcomer_elo = sum(relegated_elos) / len(relegated_elos)


def implied_probabilities(odds_home, odds_draw, odds_away):
    """Turn decimal odds into probabilities that sum to 1.

    1 / odds adds up to a bit more than 1 because of the bookmaker's margin,
    so each value is divided by the total (proportional margin removal).
    Works on single numbers or pandas Series.
    """
    inverse = [1 / odds_home, 1 / odds_draw, 1 / odds_away]
    total = inverse[0] + inverse[1] + inverse[2]
    return [value / total for value in inverse]


def build_features(matches):
    """Add pre-match features to every row of a chronologically sorted table.

    Returns (matches_with_features, tracker). The tracker holds each team's
    rating and form after the last match, so it can be used to predict
    upcoming fixtures.
    """
    if not matches["date"].is_monotonic_increasing:
        raise ValueError("matches must be sorted by date")

    season_teams = {
        season: set(group["home_team"]) | set(group["away_team"])
        for season, group in matches.groupby("season", sort=False)
    }

    tracker = TeamTracker()
    rows = []
    current_season = None

    for m in matches.itertuples(index=False):
        if current_season is not None and m.season != current_season:
            relegated = season_teams[current_season] - season_teams[m.season]
            tracker.new_season(relegated)
        current_season = m.season

        rows.append(tracker.features(m.home_team, m.away_team))
        tracker.update(
            m.home_team, m.away_team, m.home_goals, m.away_goals, m.date
        )

    feature_table = pd.DataFrame(rows, columns=FEATURE_COLUMNS, index=matches.index)

    if {"odds_home", "odds_draw", "odds_away"} <= set(matches.columns):
        probs = implied_probabilities(
            matches["odds_home"], matches["odds_draw"], matches["odds_away"]
        )
        for column, values in zip(MARKET_COLUMNS, probs):
            feature_table[column] = values

    return pd.concat([matches, feature_table], axis=1), tracker


def match_features(tracker, home, away, odds=None):
    """One-row DataFrame of features for an upcoming match.

    odds: optional (home, draw, away) decimal odds to add market columns.
    """
    row = tracker.features(home, away)
    columns = list(FEATURE_COLUMNS)
    if odds is not None:
        row.update(zip(MARKET_COLUMNS, implied_probabilities(*odds)))
        columns += MARKET_COLUMNS
    return pd.DataFrame([row], columns=columns)


def resolve_team(name, known_teams):
    """Map user input to the exact team name used in the data."""
    known = sorted(known_teams)
    if name in known:
        return name

    lowered = {team.lower(): team for team in known}
    if name.lower() in lowered:
        return lowered[name.lower()]

    alias = TEAM_ALIASES.get(name.lower())
    if alias in known:
        return alias

    suggestions = difflib.get_close_matches(name, known, n=3, cutoff=0.5)
    hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
    raise ValueError(f"Unknown team '{name}'.{hint}")
