"""Acceptance: everything is reproducible from the fixed seed."""

from __future__ import annotations

import pandas as pd
from data.simulate import simulate

from aw import baseline, iforest


def test_simulation_is_reproducible():
    a = simulate(seed=42)
    b = simulate(seed=42)
    pd.testing.assert_frame_equal(a, b)


def test_different_seed_differs():
    a = simulate(seed=42)
    b = simulate(seed=7)
    # Same shape, different content.
    assert a.shape == b.shape
    assert not a["orders"].equals(b["orders"])


def test_detectors_are_deterministic(df):
    pd.testing.assert_series_equal(baseline.score(df), baseline.score(df))
    pd.testing.assert_series_equal(iforest.score(df), iforest.score(df))
