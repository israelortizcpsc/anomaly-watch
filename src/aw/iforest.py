"""IsolationForest detector.

IsolationForest isolates points by randomly partitioning feature space; points
that are easy to isolate (short average path length in the trees) are scored as
anomalies. It's a strong, popular off-the-shelf unsupervised detector, which
makes it the natural foil for the robust-z baseline.

Feature engineering is what makes or breaks it here. Raw ``orders``/``returns``
levels differ wildly across series, so feeding them directly would just teach the
forest "wholesale electronics is big". Instead we hand it *locally-normalized*
features that are comparable across series:

* ``z_orders`` / ``z_returns`` — the same rolling robust z as the baseline, so
  the forest sees deviations-from-local-normal rather than absolute levels.
* ``ret_rate`` — returns / orders, a unit-free ratio that exposes return surges.
* ``orders_pct`` / ``returns_pct`` — day-over-day percentage change, which makes
  sharp single-day data-entry errors pop.
* ``dow`` — day of week, so the forest can learn the weekly rhythm.

The forest is fit on the whole (multi-series) feature matrix with a fixed
``random_state`` so scores are deterministic. The per-point **score** is the
negated ``score_samples`` output, so higher = more anomalous (matching
:mod:`aw.baseline`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from . import SCORE_COL, SERIES_COL
from .baseline import per_column_z

RANDOM_STATE = 42
DEFAULT_N_ESTIMATORS = 300
# Expected anomaly base rate. Only affects the ``predict`` decision boundary, not
# the continuous ``score_samples`` ranking we actually evaluate on; set near the
# true injected rate for sensible default labels.
DEFAULT_CONTAMINATION = 0.01

FEATURE_COLS = [
    "z_orders",
    "z_returns",
    "ret_rate",
    "orders_pct",
    "returns_pct",
    "dow",
]


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the locally-normalized feature matrix used by the forest.

    Features are computed per ``series_id`` so nothing leaks across series, then
    reassembled on the original row index.
    """
    feats = per_column_z(df)  # z_orders, z_returns (already per-series)

    # Return rate is naturally cross-series comparable.
    feats["ret_rate"] = df["returns"] / df["orders"].abs().clip(lower=1.0)

    # Day-over-day percentage change, per series.
    orders_pct = pd.Series(0.0, index=df.index)
    returns_pct = pd.Series(0.0, index=df.index)
    for _, grp in df.groupby(SERIES_COL, sort=False):
        orders_pct.loc[grp.index] = grp["orders"].pct_change()
        returns_pct.loc[grp.index] = grp["returns"].pct_change()
    feats["orders_pct"] = orders_pct
    feats["returns_pct"] = returns_pct

    feats["dow"] = pd.to_datetime(df["date"]).dt.dayofweek.to_numpy()

    # First-row pct_change / early z values are NaN; zero-fill (no information =
    # "looks normal") and guard against inf from divisions.
    feats = feats.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return feats[FEATURE_COLS]


def fit_predict_scores(
    df: pd.DataFrame,
    n_estimators: int = DEFAULT_N_ESTIMATORS,
    contamination: float = DEFAULT_CONTAMINATION,
    random_state: int = RANDOM_STATE,
) -> pd.Series:
    """Fit IsolationForest and return per-point anomaly scores (higher = worse)."""
    X = make_features(df).to_numpy()
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        n_jobs=1,  # single-threaded keeps scores bit-for-bit reproducible
    )
    model.fit(X)
    # score_samples: higher = more normal. Negate so higher = more anomalous.
    scores = -model.score_samples(X)
    return pd.Series(scores, index=df.index, name=SCORE_COL)


# Convenience alias mirroring the baseline API.
def score(df: pd.DataFrame, **kwargs) -> pd.Series:
    return fit_predict_scores(df, **kwargs)
