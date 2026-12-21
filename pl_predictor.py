"""Premier League match predictor.

Usage:
    python pl_predictor.py                              # Arsenal vs Liverpool
    python pl_predictor.py --home "Man City" --away Chelsea
    python pl_predictor.py --list-teams
    python pl_predictor.py --refresh --show             # re-download, open charts
    python pl_predictor.py --odds 2.10 3.40 3.60        # compare with these odds
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

import plots
from features import build_features, match_features, resolve_team
from features import implied_probabilities
from football_data import load_fixture_odds, load_matches
from model import (
    LABEL_NAMES, TEST_SEASON, VALIDATION_SEASON, WARMUP_MATCHES, evaluate, predict,
    train_final,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def parse_args():
    parser = argparse.ArgumentParser(description="Predict a Premier League match.")
    parser.add_argument("--home", default="Arsenal", help="home team")
    parser.add_argument("--away", default="Liverpool", help="away team")
    parser.add_argument("--refresh", action="store_true",
                        help="re-download every season instead of using the cache")
    parser.add_argument("--show", action="store_true",
                        help="open the charts in your browser")
    parser.add_argument("--odds", nargs=3, type=float, metavar=("HOME", "DRAW", "AWAY"),
                        help="decimal odds for this match (otherwise looked up "
                             "in football-data's upcoming fixtures)")
    parser.add_argument("--list-teams", action="store_true",
                        help="print the teams in the latest season and exit")
    return parser.parse_args()


def print_evaluation(ev):
    t, b = ev.test_metrics, ev.baseline_metrics
    print("\nMODEL SELECTION (validated on %s)" % VALIDATION_SEASON)
    print("=" * 60)
    best_per_family = ev.tuning_results.groupby("model", sort=False).head(1)
    for row in best_per_family.itertuples():
        print(f"  {row.model:<32} log-loss {row.log_loss:.4f}  accuracy {row.accuracy:.1%}")
    params = ", ".join(
        f"{k.split('__')[-1]}={v:.4g}" if isinstance(v, float) else f"{k.split('__')[-1]}={v}"
        for k, v in ev.params.items()
    )
    print(f"Chosen: {ev.candidate.name} ({params})")

    print(f"\nTEST SEASON {TEST_SEASON} ({ev.n_test} matches, trained on {ev.n_train})")
    print("=" * 60)
    print(f"{'':<12}{'model':>10}{'baseline':>10}")
    print(f"{'Accuracy':<12}{t['accuracy']:>10.1%}{b['accuracy']:>10.1%}")
    print(f"{'Log-loss':<12}{t['log_loss']:>10.4f}{b['log_loss']:>10.4f}")
    print(f"{'Brier':<12}{t['brier']:>10.4f}{b['brier']:>10.4f}")
    print(f"{'Draw recall':<12}{t['draw_recall']:>10.1%}{b['draw_recall']:>10.1%}")

    mean, low, high = ev.accuracy_gain
    print(f"\nAccuracy gain vs baseline: {mean:+.1%} (95% CI {low:+.1%} to {high:+.1%})")
    mean, low, high = ev.log_loss_gain
    print(f"Log-loss improvement:      {mean:+.4f} (95% CI {low:+.4f} to {high:+.4f})")
    if low <= 0:
        print("  -> the interval includes 0, so the gain may be noise")

    if ev.market is not None:
        mk = ev.market
        print(f"\nVS THE BOOKMAKERS ({mk.n_matches} test matches with odds)")
        print("=" * 60)
        for name, m in mk.metrics.items():
            print(f"  {name:<46} log-loss {m['log_loss']:.4f}  accuracy {m['accuracy']:.1%}")
        for label, (mean, low, high) in [
            ("Stats model vs bookmakers:  ", mk.stats_vs_market),
            ("Stats + market vs bookmakers:", mk.combined_vs_market),
        ]:
            verdict = "better" if low > 0 else ("worse" if high < 0 else "no clear difference")
            print(f"{label} {mean:+.4f} log-loss (95% CI {low:+.4f} to {high:+.4f}) -> {verdict}")

    cm = pd.DataFrame(
        t["confusion_matrix"],
        index=[f"Actual {LABEL_NAMES[l]}" for l in "HDA"],
        columns=[f"Pred {LABEL_NAMES[l]}" for l in "HDA"],
    )
    print(f"\n{cm}")


def save_metrics(ev, path):
    def clean(m):
        return {k: float(m[k]) for k in ("accuracy", "log_loss", "brier", "draw_recall")}

    report = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "test_season": TEST_SEASON,
        "model": ev.candidate.name,
        "params": ev.params,
        "test": clean(ev.test_metrics),
        "baseline": clean(ev.baseline_metrics),
        "accuracy_gain_ci95": list(ev.accuracy_gain),
        "log_loss_gain_ci95": list(ev.log_loss_gain),
        "all_models": {k: clean(v) for k, v in ev.family_test_metrics.items()},
    }
    if ev.market is not None:
        report["vs_bookmakers"] = {
            "matches": ev.market.n_matches,
            "models": {k: clean(v) for k, v in ev.market.metrics.items()},
            "stats_vs_market_log_loss_gain_ci95": list(ev.market.stats_vs_market),
            "combined_vs_market_log_loss_gain_ci95": list(ev.market.combined_vs_market),
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))


def main():
    args = parse_args()

    matches = load_matches(refresh=args.refresh)
    data, tracker = build_features(matches)

    latest = matches["season"].iloc[-1]
    current_teams = sorted(
        set(matches.loc[matches.season == latest, "home_team"])
        | set(matches.loc[matches.season == latest, "away_team"])
    )
    if args.list_teams:
        print(f"\nTeams in {latest}:")
        for team in current_teams:
            print(f"  {team}")
        return

    try:
        home = resolve_team(args.home, current_teams)
        away = resolve_team(args.away, current_teams)
    except ValueError as error:
        raise SystemExit(f"{error}\nRun with --list-teams to see valid names.")
    if home == away:
        raise SystemExit("Home and away team must be different.")

    ev = evaluate(data)
    print_evaluation(ev)

    model = train_final(data, ev.candidate, ev.params)
    print(f"\nFinal model trained on {len(data) - WARMUP_MATCHES} matches through "
          f"{matches['date'].max():%d %b %Y}")

    sources = {"Your model": predict(model, ev.candidate, match_features(tracker, home, away))}

    odds = tuple(args.odds) if args.odds else load_fixture_odds(home, away)
    if odds is not None:
        sources["Bookmakers"] = dict(zip("HDA", implied_probabilities(*odds)))
        if ev.market is not None:
            mk = ev.market
            combined_model = train_final(data, mk.combined, mk.combined_params)
            sources["Elo + market"] = predict(
                combined_model, mk.combined, match_features(tracker, home, away, odds)
            )

    print(f"\nPREDICTION: {home} (home) vs {away} (away)")
    print("=" * 60)
    if odds is not None:
        source = "your --odds" if args.odds else "football-data's upcoming fixtures"
        print(f"Odds {odds[0]:.2f} / {odds[1]:.2f} / {odds[2]:.2f} from {source}")
    else:
        print("(no odds for this match; pass --odds HOME DRAW AWAY to compare)")
    names = {"H": f"{home} win", "D": "Draw", "A": f"{away} win"}
    print(f"  {'':<28}" + "".join(f"{name:>14}" for name in sources))
    for label in "HDA":
        print(f"  {names[label]:<28}" + "".join(f"{p[label]:>14.1%}" for p in sources.values()))

    ratings = pd.DataFrame(
        [(t, tracker.state(t).elo) for t in current_teams], columns=["team", "elo"]
    ).sort_values("elo", ascending=False)

    comparison = dict(ev.family_test_metrics)
    if ev.market is not None and ev.market.n_matches == ev.n_test:
        # Same 380 matches, so the bookmakers can go on the same chart
        for name, metrics in ev.market.metrics.items():
            if "[stats only]" not in name:
                comparison[name] = metrics
    plots.save(plots.model_comparison(comparison, TEST_SEASON),
               OUTPUT_DIR / "model_comparison.html", args.show)
    plots.save(plots.confusion_matrix(ev.test_metrics["confusion_matrix"], TEST_SEASON,
                                      ev.candidate.name),
               OUTPUT_DIR / "confusion_matrix.html", args.show)
    plots.save(plots.feature_importance(ev.importance, ev.candidate.name),
               OUTPUT_DIR / "feature_importance.html", args.show)
    plots.save(plots.elo_ratings(ratings), OUTPUT_DIR / "elo_ratings.html", args.show)
    plots.save(plots.prediction(sources, home, away),
               OUTPUT_DIR / "prediction.html", args.show)
    save_metrics(ev, OUTPUT_DIR / "metrics.json")
    print(f"\nCharts and metrics saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
