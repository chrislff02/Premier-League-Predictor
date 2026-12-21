# Premier League Match Predictor

Predicts Premier League results (home win, draw or away win) with
probabilities. It uses an Elo rating system and recent form, both built only
from matches played *before* kickoff. The models are compared honestly
against a simple baseline.

## How it works

1. **Data** (`football_data.py`): downloads results from
   [Football-Data.co.uk](https://www.football-data.co.uk/) for 2022–23
   onwards and caches them in `data/`. Completed seasons are downloaded once.
   The current season is refreshed at most once a day.
2. **Features** (`features.py`): walks through every match in date order. For
   each match it records both teams' ratings first, and only then updates
   them with the result, so no future information leaks into training.
   - **Elo rating**: updated after every match, with a home-advantage
     adjustment. Ratings move 25% back toward average each summer, and
     promoted teams start at the average rating of the teams they replace.
   - **Form**: points per game, goals scored and goals conceded over the last
     5 matches.
   - Home-minus-away differences for each of these.
3. **Model** (`model.py`): compares three model types:
   - logistic regression on Elo alone
   - logistic regression on all features
   - a random forest

   Each is chosen and tuned by **log-loss**, which scores the probabilities
   and not just the single predicted result.

| Stage | Train | Evaluate on |
|---|---|---|
| Model selection | 2022–23, 2023–24 | 2024–25 |
| Final test (run once) | 2022–23 to 2024–25 | 2025–26 |
| Predictions | every match played so far, including 2026–27 | upcoming matches |

The first 100 matches are used only to warm up the ratings.

## Results (2025–26 test season)

The model was trained on 2022–23 to 2024–25 and tested once on the unseen
2025–26 season (380 matches).

| | Model | Baseline |
|---|---|---|
| Accuracy | **48.4%** | 42.6% |
| Log-loss | **1.035** | 1.086 |
| Brier score | **0.623** | 0.657 |

- **The gain is real, not noise.** Accuracy is up 5.8 points (bootstrap 95%
  CI: +1.1 to +10.8). Log-loss is 0.051 lower (95% CI: +0.018 to +0.086).
  Neither interval includes zero.
- **Elo alone was the best model.** On the 2024–25 validation season,
  logistic regression on just the Elo difference beat both logistic
  regression with all 12 features and the random forest. Recent form and
  goal averages add nothing that the rating doesn't already capture.
- **The baseline** always predicts how often each result happened in
  training. Here that means it always picks a home win.

**Limitations:** draws are never the single most likely outcome, so draw
recall is 0%. That's normal for football models, and the draw probabilities
still count toward log-loss and Brier score. The model doesn't know about
injuries, transfers or managers. Football is noisy: even bookmakers pick
only about half of results correctly.

## Running it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python pl_predictor.py                                  # Arsenal vs Liverpool
python pl_predictor.py --home "Man City" --away Chelsea
python pl_predictor.py --list-teams                     # valid team names
python pl_predictor.py --refresh --show                 # re-download, open charts
```

Team names are matched forgivingly: `"man utd"`, `"Nottingham Forest"` and
`"spurs"` all work. Charts are saved to `outputs/` as interactive HTML:

- model comparison
- confusion matrix
- feature importance
- current Elo ratings
- the match prediction

Metrics are saved to `outputs/metrics.json`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests run on a generated fake league, so they need no internet. They
check:

- the data cleaning
- caching and offline fallback
- that features never use future results
- the Elo maths
- team-name matching
- the full evaluation pipeline

## Project structure

```
football_data.py   download, cache, clean
features.py        Elo + form features, team-name matching
model.py           model selection, evaluation, prediction
plots.py           Plotly charts
pl_predictor.py    command-line entry point
tests/             pytest suite
legacy/            the original single-file version
```

## Tech

Python · pandas · scikit-learn · Plotly · pytest
