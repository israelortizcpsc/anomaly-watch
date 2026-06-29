"""Explainable baseline detector: rolling **robust z-score**.

This is the "simple thing that might just win" against IsolationForest. For each
series and each target column (``orders``, ``returns``) we compute a rolling
*robust* z-score using the median and the Median Absolute Deviation (MAD) rather
than mean/std — because mean and std are themselves wrecked by the very spikes we
are trying to find.

For a point ``x_t`` with a trailing window ``W`` (excluding ``x_t`` itself so an
anomaly doesn't mask itself)::

    median_t = median(W)
    mad_t    = median(|W - median_t|)
    z_t      = (x_t - median_t) / (1.4826 * mad_t)

The constant ``1.4826`` makes MAD a consistent estimator of the standard
deviation for normally distributed data, so the resulting ``z`` is comparable to
an ordinary z-score. The per-point anomaly **score** is ``max`` of the absolute
robust z over the target columns, so a blowout in *either* orders or returns is
caught. This is the closest robust cousin of an STL-residual detector without
pulling in a seasonal-decomposition dependency; weekly seasonality is handled
implicitly because the trailing-window median tracks the local level.

Higher score = more anomalous (consistent with :mod:`aw.iforest`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import SCORE_COL, SERIES_COL, TARGET_COLS

# Default trailing window. ~4 weeks of history gives the median enough to span a
# few weekly cycles while still adapting to slow trend.
DEFAULT_WINDOW = 28
DEFAULT_MIN_PERIODS = 14
_MAD_TO_STD = 1.4826


def robust_z(values: pd.Series, window: int, min_periods: int) -> pd.Series:
    """Trailing rolling robust z-score for a single 1-D series.

    The window is *trailing and exclusive of the current point* (``shift(1)``) so
    a spike is measured against its own clean history, not against itself.
    """
    hist = values.shift(1)  # exclude the current point from its own baseline
    roll = hist.rolling(window=window, min_periods=min_periods)

    median = roll.median()
    # MAD = median(|x - median|). The trailing window contains a leading NaN from
    # shift(1), so use nan-aware medians — otherwise MAD is NaN for the first
    # ~min_periods points and the eps fallback below would mint absurd z-scores.
    mad = roll.apply(lambda w: np.nanmedian(np.abs(w - np.nanmedian(w))), raw=True)

    scale = _MAD_TO_STD * mad
    # Only where the history is *present but perfectly flat* (mad == 0) do we fall
    # back to a tiny epsilon, so a genuine jump still registers instead of
    # dividing by zero. Where history is insufficient, both median and mad are
    # NaN, so z stays NaN and is zeroed downstream (we can't judge those points).
    eps = float(np.nanmedian(scale[scale > 0])) * 1e-3
    eps = eps if np.isfinite(eps) and eps > 0 else 1e-6
    scale = scale.mask(scale == 0.0, eps)

    z = (values - median) / scale
    return z


def score(
    df: pd.DataFrame,
    cols: tuple[str, ...] = TARGET_COLS,
    window: int = DEFAULT_WINDOW,
    min_periods: int = DEFAULT_MIN_PERIODS,
) -> pd.Series:
    """Per-point anomaly score aligned to ``df`` rows.

    Computed independently within each ``series_id`` group (no leakage across
    series), then combined across target columns by taking the max absolute
    robust z. Early points without enough history get a score of 0 (we can't
    judge them) rather than ``NaN``, so downstream ranking is well-defined.
    """
    out = pd.Series(0.0, index=df.index, name=SCORE_COL)

    for _, grp in df.groupby(SERIES_COL, sort=False):
        per_col = []
        for col in cols:
            z = robust_z(grp[col], window=window, min_periods=min_periods)
            per_col.append(z.abs())
        combined = pd.concat(per_col, axis=1).max(axis=1)
        out.loc[grp.index] = combined.fillna(0.0)

    return out


def per_column_z(
    df: pd.DataFrame,
    cols: tuple[str, ...] = TARGET_COLS,
    window: int = DEFAULT_WINDOW,
    min_periods: int = DEFAULT_MIN_PERIODS,
) -> pd.DataFrame:
    """Signed robust z per target column — used to explain *why* a point flagged."""
    frames = {}
    for col in cols:
        z = pd.Series(0.0, index=df.index)
        for _, grp in df.groupby(SERIES_COL, sort=False):
            z.loc[grp.index] = robust_z(grp[col], window=window, min_periods=min_periods).fillna(
                0.0
            )
        frames[f"z_{col}"] = z
    return pd.DataFrame(frames, index=df.index)
