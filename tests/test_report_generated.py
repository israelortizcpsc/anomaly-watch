"""Acceptance: the report is generated and contains *real* metrics + a named winner."""

from __future__ import annotations

import re
from pathlib import Path

from aw.report import build_report


def test_report_generated_with_real_metrics(tmp_path: Path):
    out = tmp_path / "report.md"
    assets = tmp_path / "assets"
    summary = build_report(
        data_path=tmp_path / "missing.csv",  # forces in-memory simulate
        out_path=out,
        assets_dir=assets,
    )

    assert out.exists()
    text = out.read_text()

    # A winner is named and is one of the two detectors.
    assert summary["winner"] in {"robust-z baseline", "IsolationForest"}
    assert summary["winner"] in text
    assert "honest winner" in text.lower() or "honest pick" in text.lower()

    # Assets were rendered from real output.
    assert (assets / "screen-anomalies.png").exists()
    assert (assets / "screen-metrics.png").exists()

    # Real numbers: precision@k floats and an avg-precision value appear.
    assert re.search(r"P@20=\d\.\d\d", text)
    assert re.search(r"avg precision \d\.\d\d\d", text)

    # The metrics must match the computed results, not be placeholders.
    res = summary["results"][summary["winner"]]
    assert f"{res.precision_at_k[20]:.2f}" in text
    assert 0.0 <= res.average_precision <= 1.0


def test_report_metrics_are_consistent(tmp_path: Path):
    """Winner really is the best on the operational metric (P@20)."""
    summary = build_report(
        data_path=tmp_path / "missing.csv",
        out_path=tmp_path / "report.md",
        assets_dir=tmp_path / "assets",
    )
    results = summary["results"]
    winner = results[summary["winner"]]
    for name, r in results.items():
        if name != summary["winner"]:
            assert winner.precision_at_k[20] >= r.precision_at_k[20]
