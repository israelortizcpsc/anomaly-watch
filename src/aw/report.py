"""Run the full pipeline and write ``report.md`` with **real** metrics.

Pipeline: load (or simulate) labeled data -> score with both detectors ->
evaluate against labels -> render assets -> write a markdown report that names
the honest winner and lists the top alerts with a short "why flagged" note each.

Nothing in here invents numbers: every figure in the report is computed from the
detector outputs on the seeded dataset.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import pandas as pd

from . import LABEL_COL, SERIES_COL, baseline, iforest
from .baseline import per_column_z
from .evaluate import DEFAULT_KS, DetectorResult, comparison_frame, evaluate, pick_winner
from .plots import plot_precision_at_k_table, plot_series_with_anomalies

PRIMARY_K = 20  # alerts a planner can realistically triage per cycle


def load_data(data_path: Path) -> pd.DataFrame:
    """Load the simulated CSV, or generate it in-memory if absent."""
    if data_path.exists():
        df = pd.read_csv(data_path, parse_dates=["date"])
    else:
        from data.simulate import simulate  # local import to avoid hard dep at import time

        df = simulate()
    return df.sort_values([SERIES_COL, "date"]).reset_index(drop=True)


def explain_alert(row: pd.Series, z_row: pd.Series) -> str:
    """One-line, human-readable reason a point was flagged.

    Uses the signed robust-z per column plus the labeled type (when known) to
    say *what* looked wrong, in plain language a planner can act on.
    """
    zo, zr = float(z_row["z_orders"]), float(z_row["z_returns"])
    bits = []
    if abs(zo) >= abs(zr):
        direction = "spike" if zo > 0 else "drop"
        if row["orders"] < 0:
            bits.append("orders are **negative** (impossible — likely a data-entry error)")
        else:
            bits.append(f"orders {direction} ~{abs(zo):.1f}σ above local normal")
    if abs(zr) >= 2.0:
        bits.append(f"returns surge ~{abs(zr):.1f}σ (return-rate blowout)")
    if not bits:
        bits.append("mild multivariate deviation picked up by the forest")
    return "; ".join(bits)


def _alerts_table(df: pd.DataFrame, scores: pd.Series, z: pd.DataFrame, top_n: int) -> str:
    """Markdown table of the top-N alerts with why-flagged notes."""
    top = scores.sort_values(ascending=False).head(top_n).index
    lines = [
        "| rank | series | date | orders | returns | true? | type | why flagged |",
        "|---:|---|---|---:|---:|:---:|---|---|",
    ]
    for rank, idx in enumerate(top, start=1):
        r = df.loc[idx]
        hit = "✅" if bool(r[LABEL_COL]) else "—"
        atype = r["anomaly_type"] if bool(r[LABEL_COL]) else ""
        why = explain_alert(r, z.loc[idx])
        date = pd.to_datetime(r["date"]).date()
        lines.append(
            f"| {rank} | {r[SERIES_COL]} | {date} | {r['orders']:.0f} | "
            f"{r['returns']:.0f} | {hit} | {atype} | {why} |"
        )
    return "\n".join(lines)


def compute(df: pd.DataFrame, primary_k: int = PRIMARY_K) -> dict:
    """Score both detectors and evaluate them — the shared core behind every
    output format (markdown, HTML, the Streamlit view).

    Returns everything the renderers need so they never recompute or diverge.
    """
    labels = df[LABEL_COL].to_numpy().astype(int)

    base_scores = baseline.score(df)
    if_scores = iforest.score(df)

    base_res = evaluate("robust-z baseline", labels, base_scores.to_numpy(), DEFAULT_KS)
    if_res = evaluate("IsolationForest", labels, if_scores.to_numpy(), DEFAULT_KS)
    results = [base_res, if_res]
    winner = pick_winner(results, primary_k=primary_k)
    loser = if_res if winner is base_res else base_res
    winner_scores = base_scores if winner is base_res else if_scores

    # Showcase the series with the most injected anomalies in the time-series plot.
    showcase_series = df[df[LABEL_COL]].groupby(SERIES_COL).size().idxmax()
    n_anom = int(labels.sum())

    return {
        "df": df,
        "results": results,
        "winner": winner,
        "loser": loser,
        "winner_scores": winner_scores,
        "showcase_series": showcase_series,
        "z": per_column_z(df),
        "cmp_df": comparison_frame(results),
        "n_anom": n_anom,
        "base_rate": 100 * n_anom / len(df),
        "primary_k": primary_k,
    }


def render_assets(comp: dict, assets_dir: Path) -> tuple[Path, Path]:
    """Render the two real PNG plots into ``assets_dir`` and return their paths."""
    anomalies_png = assets_dir / "screen-anomalies.png"
    metrics_png = assets_dir / "screen-metrics.png"
    plot_series_with_anomalies(
        comp["df"], comp["winner_scores"], comp["showcase_series"], anomalies_png
    )
    plot_precision_at_k_table(comp["results"], metrics_png)
    return anomalies_png, metrics_png


def build_report(
    data_path: Path,
    out_path: Path,
    assets_dir: Path,
    primary_k: int = PRIMARY_K,
) -> dict:
    """Execute the pipeline and write the markdown report + assets. Returns a small
    summary dict (useful for tests)."""
    df = load_data(data_path)
    comp = compute(df, primary_k=primary_k)
    anomalies_png, metrics_png = render_assets(comp, assets_dir)

    md = _render_markdown(
        df=df,
        results=comp["results"],
        winner=comp["winner"],
        loser=comp["loser"],
        primary_k=primary_k,
        cmp_df=comp["cmp_df"],
        n_anom=comp["n_anom"],
        base_rate=comp["base_rate"],
        anomalies_png=anomalies_png,
        metrics_png=metrics_png,
        alerts_md=_alerts_table(df, comp["winner_scores"], comp["z"], top_n=primary_k),
        showcase_series=comp["showcase_series"],
    )
    out_path.write_text(md)

    return {
        "winner": comp["winner"].name,
        "results": {r.name: r for r in comp["results"]},
        "report_path": str(out_path),
        "n_anomalies": comp["n_anom"],
    }


def _render_markdown(**ctx) -> str:
    results: list[DetectorResult] = ctx["results"]
    winner: DetectorResult = ctx["winner"]
    loser: DetectorResult = ctx["loser"]
    k = ctx["primary_k"]
    cmp_df: pd.DataFrame = ctx["cmp_df"]

    win_pk = winner.precision_at_k[k]
    lose_pk = loser.precision_at_k[k]
    margin = win_pk - lose_pk

    if abs(margin) < 1e-9:
        verdict = (
            f"**It's a tie at P@{k} ({win_pk:.2f}).** "
            f"With the simpler, fully-explainable model matching the forest, the "
            f"**{winner.name}** is the honest pick — fewer moving parts, every alert defensible."
        )
    else:
        verdict = (
            f"**The honest winner is the {winner.name}** on the operational metric: "
            f"P@{k} = {win_pk:.2f} vs {lose_pk:.2f} for the {loser.name} "
            f"(+{margin:.2f}). "
        )
        if winner.name.startswith("robust-z"):
            verdict += (
                "The simple baseline wins — and that's the point. These anomalies are "
                "sharp, local deviations, exactly what a rolling robust z-score is built to "
                "catch, and it does so with a fully explainable score."
            )
        else:
            verdict += (
                "IsolationForest's multivariate view (return-rate + day-over-day change) "
                "edges out the univariate baseline on the top alerts."
            )

    generated = dt.date.today().isoformat()
    df = ctx["df"]
    types = (
        df[df[LABEL_COL]]["anomaly_type"].value_counts().to_dict() if df[LABEL_COL].any() else {}
    )
    types_str = ", ".join(f"{v}× {kk}" for kk, v in types.items())

    metric_block = []
    for r in results:
        pk_line = " · ".join(f"P@{kk}={v:.2f}" for kk, v in r.precision_at_k.items())
        metric_block.append(
            f"- **{r.name}** — avg precision {r.average_precision:.3f}; "
            f"best-F1 {r.best_f1:.3f} (precision {r.precision_at_best_f1:.2f}, "
            f"recall {r.recall_at_best_f1:.2f}); {pk_line}"
        )

    return f"""# Anomaly Watch — Results Report

_Generated {generated} from seeded synthetic data ({len(df):,} points across
{df[SERIES_COL].nunique()} series). All metrics are measured against injected
ground-truth labels — nothing here is eyeballed._

## TL;DR — the honest winner

{verdict}

Why precision@k and not raw recall? A planner can only chase the top few alerts
each cycle. **P@{k} answers the only question that matters operationally: of the
{k} alerts I'll actually look at, how many are real?** Recall rewards burying a
true positive at rank 900; nobody scrolls that far. Alert fatigue is the enemy.

## Dataset

- **{ctx["n_anom"]}** injected anomalies out of **{len(df):,}** points
  (**{ctx["base_rate"]:.2f}%** base rate — deliberately rare).
- Injection mix: {types_str}.
- Two years of daily `orders` and `returns` per series; weekly seasonality, slow
  trend, ~8% multiplicative noise. Fully reproducible from seed 42.

## Metrics (measured vs. labels)

{chr(10).join(metric_block)}

### Comparison table

{cmp_df.to_markdown(index=False)}

![Precision@k comparison]({ctx["metrics_png"].as_posix().replace("assets/", "assets/")})

## Flagged points, with a "why" — top {k} alerts ({winner.name})

Showcase series for the plot below: **{ctx["showcase_series"]}** (most injected
anomalies). Circles = the detector's top flagged points; red ×  = ground truth.

![Time series with flagged anomalies]({ctx["anomalies_png"].as_posix()})

{ctx["alerts_md"]}

## Defend-it notes

- **Why labeled injected anomalies?** They turn "looks about right" into measured
  precision/recall. Without labels you can't tell a good detector from a confident one.
- **When does the z-score beat IsolationForest?** When anomalies are sharp, local,
  univariate deviations (spikes, fat-fingers). The forest earns its keep when the
  signal is multivariate — e.g. a return-rate blowout with flat orders.
- **Why P@{k} over recall?** Operations are top-k bounded. Precision at the triage
  budget is the metric that maps to a planner's actual day.
- **Toward "self-healing".** Next steps: route alerts by `anomaly_type`, add
  suppression rules for known recurring events (promotions), and auto-close
  data-entry errors that fail a plausibility check (e.g. negative counts).

_Synthetic data, reproducible. Portfolio project; not affiliated with any company._
"""


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate the Anomaly Watch report.")
    parser.add_argument("--data", type=Path, default=Path("data/orders.csv"))
    parser.add_argument("--out", type=Path, default=Path("report.md"))
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    args = parser.parse_args(argv)

    summary = build_report(args.data, args.out, args.assets)
    print(f"Wrote {summary['report_path']}  (winner: {summary['winner']})")


if __name__ == "__main__":
    main()
