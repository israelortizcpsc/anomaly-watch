"""Matplotlib figures for the report assets. Real output only — every figure is
rendered from the actual simulated data and detector scores.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: no display needed in CI / on a server
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .evaluate import DetectorResult  # noqa: E402


def plot_series_with_anomalies(
    df: pd.DataFrame,
    scores: pd.Series,
    series_id: str,
    out_path: Path,
    top_n: int = 8,
) -> Path:
    """Time series for one series with true anomalies and top flagged points.

    Shows orders (left axis) and returns (right axis), marks the ground-truth
    injected anomalies, and circles the detector's top-``top_n`` highest-scored
    points so the reader can see hits vs. misses at a glance.
    """
    grp = df[df["series_id"] == series_id].copy()
    grp_scores = scores.loc[grp.index]
    flagged = grp_scores.sort_values(ascending=False).head(top_n).index

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(grp["date"], grp["orders"], color="#2c6fbb", lw=1.1, label="orders")
    ax.set_ylabel("orders", color="#2c6fbb")
    ax.tick_params(axis="y", labelcolor="#2c6fbb")

    ax2 = ax.twinx()
    ax2.plot(grp["date"], grp["returns"], color="#c97b1e", lw=1.0, alpha=0.8, label="returns")
    ax2.set_ylabel("returns", color="#c97b1e")
    ax2.tick_params(axis="y", labelcolor="#c97b1e")

    truth = grp[grp["is_anomaly"]]
    ax.scatter(
        truth["date"],
        truth["orders"],
        marker="x",
        s=70,
        color="#d62728",
        zorder=5,
        label="true anomaly",
    )
    ax.scatter(
        grp.loc[flagged, "date"],
        grp.loc[flagged, "orders"],
        marker="o",
        s=130,
        facecolors="none",
        edgecolors="#111111",
        linewidths=1.4,
        zorder=4,
        label=f"top-{top_n} flagged",
    )

    ax.set_title(f"Order/return series with flagged anomalies — {series_id}")
    ax.set_xlabel("date")
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, loc="upper left", fontsize=8, framealpha=0.9)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def plot_precision_at_k_table(
    results: list[DetectorResult],
    out_path: Path,
) -> Path:
    """Render the precision@k comparison as an image table for the README."""
    ks = sorted(next(iter(results)).precision_at_k.keys())
    col_labels = ["detector", "avg precision", "best F1"] + [f"P@{k}" for k in ks]

    cell_text = []
    best_per_col = {}
    # Precompute the best (max) value per metric column to highlight winners.
    for k in ks:
        best_per_col[("pk", k)] = max(r.precision_at_k[k] for r in results)
    best_per_col["ap"] = max(r.average_precision for r in results)
    best_per_col["f1"] = max(r.best_f1 for r in results)

    for r in results:
        row = [
            r.name,
            f"{r.average_precision:.3f}",
            f"{r.best_f1:.3f}",
        ] + [f"{r.precision_at_k[k]:.3f}" for k in ks]
        cell_text.append(row)

    fig, ax = plt.subplots(figsize=(1.6 + 1.25 * len(col_labels), 1.0 + 0.5 * len(results)))
    ax.axis("off")
    table = ax.table(cellText=cell_text, colLabels=col_labels, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.6)

    # Header styling.
    for j in range(len(col_labels)):
        cell = table[0, j]
        cell.set_facecolor("#2c3e50")
        cell.set_text_props(color="white", fontweight="bold")

    # Highlight the best value in each metric column.
    for i, r in enumerate(results, start=1):
        if abs(r.average_precision - best_per_col["ap"]) < 1e-9:
            table[i, 1].set_facecolor("#d8f0d8")
        if abs(r.best_f1 - best_per_col["f1"]) < 1e-9:
            table[i, 2].set_facecolor("#d8f0d8")
        for j, k in enumerate(ks, start=3):
            if abs(r.precision_at_k[k] - best_per_col[("pk", k)]) < 1e-9:
                table[i, j].set_facecolor("#d8f0d8")

    ax.set_title("Precision@k comparison (green = best in column)", pad=14, fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path
