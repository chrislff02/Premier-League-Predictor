"""Interactive Plotly charts, saved as standalone HTML files."""

import plotly.express as px
import plotly.graph_objects as go

from model import LABEL_NAMES, LABELS

TEMPLATE = "plotly_white"


def model_comparison(family_metrics, season, baseline_name="Baseline (result frequencies)"):
    """How much each model lowers log-loss compared with the baseline."""
    base = family_metrics[baseline_name]
    names = [n for n in family_metrics if n != baseline_name]
    gains = [base["log_loss"] - family_metrics[n]["log_loss"] for n in names]
    fig = go.Figure(go.Bar(
        x=gains, y=names, orientation="h",
        text=[
            f"{g:+.3f} · {family_metrics[n]['accuracy']:.1%} accuracy"
            for g, n in zip(gains, names)
        ],
        textposition="outside",
    ))
    fig.update_layout(
        title=(
            f"Improvement over baseline on {season} "
            f"(baseline: {base['log_loss']:.3f} log-loss, {base['accuracy']:.1%} accuracy)"
        ),
        xaxis=dict(title="Log-loss reduction (higher is better)",
                   range=[min(0, min(gains)) * 1.2, max(gains) * 1.35]),
        yaxis=dict(autorange="reversed"),
        template=TEMPLATE,
    )
    return fig


def confusion_matrix(cm, season, model_name):
    names = [LABEL_NAMES[l] for l in LABELS]
    fig = go.Figure(go.Heatmap(
        z=cm, x=names, y=names, text=cm, texttemplate="%{text}",
        colorscale="Blues", showscale=False,
        hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Matches: %{z}<extra></extra>",
    ))
    fig.update_layout(
        title=f"Confusion matrix – {season} ({model_name})",
        xaxis_title="Predicted result", yaxis_title="Actual result",
        yaxis=dict(autorange="reversed"), template=TEMPLATE,
    )
    return fig


def feature_importance(importance, model_name):
    fig = px.bar(
        importance, x="importance", y="feature", error_x="std", orientation="h",
        title=f"Permutation importance on the test season ({model_name})",
        labels={"importance": "Increase in log-loss when shuffled", "feature": ""},
    )
    fig.update_layout(yaxis=dict(autorange="reversed"), template=TEMPLATE)
    return fig


def elo_ratings(ratings):
    """ratings: DataFrame with columns team, elo (sorted high to low)."""
    fig = px.bar(ratings, x="elo", y="team", orientation="h",
                 title="Current Elo ratings", labels={"elo": "Elo", "team": ""})
    fig.update_layout(
        yaxis=dict(autorange="reversed"), template=TEMPLATE,
        xaxis=dict(range=[ratings["elo"].min() - 30, ratings["elo"].max() + 30]),
        height=max(400, 28 * len(ratings)),
    )
    return fig


def prediction(sources, home, away):
    """sources: {"Your model": {"H": p, "D": p, "A": p}, "Bookmakers": {...}, ...}"""
    names = {"H": f"{home} win", "D": "Draw", "A": f"{away} win"}
    fig = go.Figure([
        go.Bar(
            name=source,
            x=[names[l] for l in LABELS], y=[probs[l] for l in LABELS],
            text=[f"{probs[l]:.1%}" for l in LABELS], textposition="outside",
        )
        for source, probs in sources.items()
    ])
    fig.update_layout(
        title=f"Prediction: {home} (home) vs {away} (away)",
        yaxis=dict(title="Probability", tickformat=".0%", range=[0, 1]),
        barmode="group", showlegend=len(sources) > 1, template=TEMPLATE,
    )
    return fig


def save(fig, path, show=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(path, include_plotlyjs="cdn")
    if show:
        fig.show()
