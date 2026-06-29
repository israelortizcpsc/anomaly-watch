"""Acceptance: both detectors produce one finite per-point score, and beat random."""

from __future__ import annotations

import numpy as np

from aw import baseline, iforest
from aw.evaluate import DEFAULT_KS, evaluate


def _check_scores(scores, df):
    assert len(scores) == len(df)
    assert scores.index.equals(df.index)
    vals = scores.to_numpy()
    assert np.all(np.isfinite(vals)), "scores must be finite"


def test_baseline_scores(df):
    scores = baseline.score(df)
    _check_scores(scores, df)


def test_iforest_scores(df):
    scores = iforest.score(df)
    _check_scores(scores, df)


def test_detectors_beat_random(df):
    """Both detectors should rank true anomalies well above the base rate.

    Average precision at the base rate is what a random scorer gets; a useful
    detector must clear it by a wide margin.
    """
    labels = df["is_anomaly"].to_numpy().astype(int)
    base_rate = labels.mean()
    for name, scorer in [("baseline", baseline.score), ("iforest", iforest.score)]:
        res = evaluate(name, labels, scorer(df).to_numpy(), DEFAULT_KS)
        assert res.average_precision > 5 * base_rate, name
        # Top alerts should be mostly real.
        assert res.precision_at_k[10] >= 0.5, name
