"""Acceptance: the simulator produces labeled anomalies that are recoverable."""

from __future__ import annotations

import numpy as np

from aw import baseline


def test_labels_present(df):
    # Both classes exist, and anomalies are rare (a believable base rate).
    assert df["is_anomaly"].dtype == bool
    n_anom = int(df["is_anomaly"].sum())
    assert n_anom > 0
    assert (~df["is_anomaly"]).sum() > 0
    rate = n_anom / len(df)
    assert 0.0 < rate < 0.10, f"base rate {rate:.3f} should be small"


def test_all_injected_types_present(df):
    types = set(df.loc[df["is_anomaly"], "anomaly_type"].unique())
    assert {"demand_spike", "return_surge", "data_entry"} <= types
    # Normal points are labeled "none", never a real anomaly type.
    assert (df.loc[~df["is_anomaly"], "anomaly_type"] == "none").all()


def test_labels_are_recoverable(df):
    """An injected anomaly should be far more extreme than a normal point.

    Sanity check that the labels actually correspond to detectable signal: the
    baseline's robust-z score on anomaly points should dominate normal points.
    """
    scores = baseline.score(df)
    anom = scores[df["is_anomaly"].to_numpy()]
    norm = scores[~df["is_anomaly"].to_numpy()]
    # Median anomaly score should clearly exceed the 99th percentile of normals.
    assert np.median(anom) > np.percentile(norm, 99)
