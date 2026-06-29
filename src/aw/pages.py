"""Export the report as a self-contained static HTML page for GitHub Pages.

GitHub Pages can't run Python, but it can serve a static export of the report
(HTML + the rendered plots) with no live compute — which is exactly what this
builds. It reuses :func:`aw.report.compute` so the numbers on the page are the
same real metrics as ``report.md``; nothing here is recomputed differently or
hand-typed.

Output layout (published from ``main`` / ``docs``)::

    docs/
    ├── index.html
    ├── .nojekyll          # serve files as-is; skip Jekyll processing
    └── assets/
        ├── screen-anomalies.png
        └── screen-metrics.png
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import re
from pathlib import Path

import pandas as pd

from . import LABEL_COL, SERIES_COL
from .report import PRIMARY_K, compute, load_data, render_assets

_BOLD = re.compile(r"\*\*(.+?)\*\*")


def _md_bold_to_html(text: str) -> str:
    """Escape HTML, then turn ``**x**`` into ``<strong>x</strong>``."""
    escaped = html.escape(text)
    return _BOLD.sub(r"<strong>\1</strong>", escaped)


def _alerts_html(comp: dict, top_n: int) -> str:
    from .report import explain_alert  # local import avoids a cycle at module load

    df = comp["df"]
    scores = comp["winner_scores"]
    z = comp["z"]
    top = scores.sort_values(ascending=False).head(top_n).index

    rows = []
    for rank, idx in enumerate(top, start=1):
        r = df.loc[idx]
        hit = "✅" if bool(r[LABEL_COL]) else "—"
        atype = html.escape(str(r["anomaly_type"])) if bool(r[LABEL_COL]) else ""
        why = _md_bold_to_html(explain_alert(r, z.loc[idx]))
        date = pd.to_datetime(r["date"]).date()
        rows.append(
            f"<tr><td class='num'>{rank}</td><td>{html.escape(str(r[SERIES_COL]))}</td>"
            f"<td>{date}</td><td class='num'>{r['orders']:.0f}</td>"
            f"<td class='num'>{r['returns']:.0f}</td><td class='ctr'>{hit}</td>"
            f"<td>{atype}</td><td>{why}</td></tr>"
        )
    head = (
        "<tr><th>rank</th><th>series</th><th>date</th><th>orders</th>"
        "<th>returns</th><th>true?</th><th>type</th><th>why flagged</th></tr>"
    )
    return f"<table class='alerts'><thead>{head}</thead><tbody>{''.join(rows)}</tbody></table>"


def render_html(comp: dict) -> str:
    df = comp["df"]
    results = comp["results"]
    winner = comp["winner"]
    loser = comp["loser"]
    k = comp["primary_k"]

    win_pk = winner.precision_at_k[k]
    lose_pk = loser.precision_at_k[k]
    if abs(win_pk - lose_pk) < 1e-9:
        verdict = (
            f"<strong>It's a tie at P@{k} ({win_pk:.2f}).</strong> With the simpler, "
            f"fully-explainable model matching the forest, the <strong>{html.escape(winner.name)}"
            f"</strong> is the honest pick — fewer moving parts, every alert defensible."
        )
    else:
        verdict = (
            f"<strong>The honest winner is the {html.escape(winner.name)}</strong> on the "
            f"operational metric: P@{k} = {win_pk:.2f} vs {lose_pk:.2f} for the "
            f"{html.escape(loser.name)} (+{win_pk - lose_pk:.2f})."
        )

    types = (
        df[df[LABEL_COL]]["anomaly_type"].value_counts().to_dict() if df[LABEL_COL].any() else {}
    )
    types_str = ", ".join(f"{v}× {kk}" for kk, v in types.items())

    cmp_html = comp["cmp_df"].to_html(index=False, classes="metrics", border=0)
    generated = dt.date.today().isoformat()

    metric_items = "".join(
        f"<li><strong>{html.escape(r.name)}</strong> — avg precision {r.average_precision:.3f}; "
        f"best-F1 {r.best_f1:.3f} (precision {r.precision_at_best_f1:.2f}, "
        f"recall {r.recall_at_best_f1:.2f}); "
        + " · ".join(f"P@{kk}={v:.2f}" for kk, v in r.precision_at_k.items())
        + "</li>"
        for r in results
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Order-Pattern Anomaly Watch — Results Report</title>
<style>
  :root {{ --fg:#1b2733; --muted:#5b6b7b; --bg:#ffffff; --card:#f6f8fa;
          --accent:#2c6fbb; --line:#e1e6eb; --good:#d8f0d8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font:16px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
          color:var(--fg); background:var(--bg); }}
  .wrap {{ max-width:960px; margin:0 auto; padding:2.5rem 1.25rem 4rem; }}
  header h1 {{ margin:0 0 .25rem; font-size:2rem; }}
  .sub {{ color:var(--muted); margin:0 0 2rem; }}
  h2 {{ margin-top:2.5rem; border-bottom:1px solid var(--line); padding-bottom:.35rem; }}
  .verdict {{ background:var(--card); border-left:4px solid var(--accent); border-radius:6px;
              padding:1rem 1.25rem; margin:1rem 0; }}
  figure {{ margin:1.5rem 0; }}
  img {{ max-width:100%; height:auto; border:1px solid var(--line); border-radius:8px; }}
  figcaption {{ color:var(--muted); font-size:.9rem; margin-top:.5rem; }}
  table {{ border-collapse:collapse; width:100%; font-size:.92rem; margin:1rem 0; }}
  th,td {{ border:1px solid var(--line); padding:.45rem .6rem; text-align:left; }}
  thead th {{ background:#2c3e50; color:#fff; }}
  table.metrics tbody tr:nth-child(even) {{ background:var(--card); }}
  table.alerts td.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  table.alerts td.ctr {{ text-align:center; }}
  ul {{ padding-left:1.2rem; }}
  code {{ background:var(--card); padding:.1rem .35rem; border-radius:4px; font-size:.9em; }}
  footer {{ margin-top:3rem; color:var(--muted); font-size:.9rem; border-top:1px solid var(--line);
            padding-top:1rem; }}
  a {{ color:var(--accent); }}
</style>
</head>
<body>
<div class="wrap">
<header>
  <h1>📦 Order-Pattern Anomaly Watch</h1>
  <p class="sub">Unsupervised anomaly detection on retail order/return time series,
  measured against injected labels. Generated {generated} from seeded synthetic data
  ({len(df):,} points across {df[SERIES_COL].nunique()} series) —
  <a href="https://github.com/israelortizcpsc/anomaly-watch">source on GitHub</a>.</p>
</header>

<h2>TL;DR — the honest winner</h2>
<div class="verdict">{verdict}</div>
<p>Why precision@k and not raw recall? A planner can only chase the top few alerts each
cycle. <strong>P@{k} answers the only question that matters operationally: of the {k}
alerts I'll actually look at, how many are real?</strong> Recall rewards burying a true
positive at rank 900; nobody scrolls that far. Alert fatigue is the enemy.</p>

<h2>Dataset</h2>
<ul>
  <li><strong>{comp["n_anom"]}</strong> injected anomalies out of <strong>{len(df):,}</strong>
      points (<strong>{comp["base_rate"]:.2f}%</strong> base rate — deliberately rare).</li>
  <li>Injection mix: {types_str}.</li>
  <li>Two years of daily <code>orders</code> and <code>returns</code> per series; weekly
      seasonality, slow trend, ~8% multiplicative noise. Fully reproducible from seed 42.</li>
</ul>

<h2>Metrics (measured vs. labels)</h2>
<ul>{metric_items}</ul>
{cmp_html}
<figure>
  <img src="assets/screen-metrics.png" alt="Precision@k comparison table">
  <figcaption>Precision@k comparison — green marks the best detector in each column.</figcaption>
</figure>

<h2>Flagged points, with a "why" — top {k} alerts ({html.escape(winner.name)})</h2>
<p>Showcase series below: <strong>{html.escape(str(comp["showcase_series"]))}</strong>
(most injected anomalies). Circles = the detector's top flagged points; red × = ground truth.</p>
<figure>
  <img src="assets/screen-anomalies.png" alt="Time series with flagged anomalies">
</figure>
{_alerts_html(comp, k)}

<h2>Defend-it notes</h2>
<ul>
  <li><strong>Why labeled injected anomalies?</strong> They turn "looks about right" into
      measured precision/recall. Without labels you can't tell a good detector from a confident one.</li>
  <li><strong>When does the z-score beat IsolationForest?</strong> When anomalies are sharp,
      local, univariate deviations (spikes, fat-fingers). The forest earns its keep when the
      signal is multivariate — e.g. a return-rate blowout with flat orders.</li>
  <li><strong>Why P@{k} over recall?</strong> Operations are top-k bounded. Precision at the
      triage budget is the metric that maps to a planner's actual day.</li>
  <li><strong>Toward "self-healing".</strong> Route alerts by <code>anomaly_type</code>, add
      suppression rules for recurring events (promotions), and auto-close data-entry errors
      that fail a plausibility check (e.g. negative counts).</li>
</ul>

<footer>Synthetic data, reproducible. Portfolio project; not affiliated with any company.</footer>
</div>
</body>
</html>
"""


def build_pages(
    data_path: Path,
    docs_dir: Path,
    primary_k: int = PRIMARY_K,
) -> dict:
    """Write ``docs/index.html`` + ``docs/assets`` + ``.nojekyll`` for GitHub Pages."""
    df = load_data(data_path)
    comp = compute(df, primary_k=primary_k)

    docs_dir.mkdir(parents=True, exist_ok=True)
    render_assets(comp, docs_dir / "assets")
    (docs_dir / ".nojekyll").write_text("")
    index = docs_dir / "index.html"
    index.write_text(render_html(comp))

    return {"winner": comp["winner"].name, "index": str(index)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export the report as static HTML for Pages.")
    parser.add_argument("--data", type=Path, default=Path("data/orders.csv"))
    parser.add_argument("--docs", type=Path, default=Path("docs"))
    args = parser.parse_args(argv)

    summary = build_pages(args.data, args.docs)
    print(f"Wrote {summary['index']}  (winner: {summary['winner']})")


if __name__ == "__main__":
    main()
