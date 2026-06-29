"""Simulate daily order/return time series with injected, *labeled* anomalies.

Why synthetic + labeled?
------------------------
The whole point of this project is to *measure* detector quality. Real retail
data rarely ships with trustworthy anomaly labels, so we generate the data
ourselves: a believable "normal" process plus a known set of injected anomalies.
Because we control the injection, every flagged point can be scored against
ground truth (precision / recall / precision@k) instead of being eyeballed.

The "normal" process per series
-------------------------------
For each series (a channel x SKU-family combination) we build a daily ``orders``
series as::

    orders = level * trend * weekly_seasonality * (1 + noise)

and a ``returns`` series that is a noisy, lagged fraction of recent orders
(people return things a week or two after buying them). Everything is driven by
a single seeded :class:`numpy.random.Generator`, so the dataset is byte-for-byte
reproducible.

Injected anomaly types (the labels)
-----------------------------------
* ``demand_spike``  — a short burst where orders jump well above trend.
* ``return_surge``  — returns spike (e.g. a defective batch) without a matching
  rise in orders, so the return *rate* blows out.
* ``data_entry``    — a single-day data-entry error: an implausible value such as
  a 10x fat-finger or a negative count. These are sharp, isolated, and extreme.

Every injected point is tagged in ``is_anomaly`` (bool) and ``anomaly_type``
(str, ``"none"`` for normal points). The first ``WARMUP_DAYS`` of each series are
never injected so detectors have clean history to learn from.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# --- Reproducibility & shape -------------------------------------------------
SEED = 42
N_SERIES = 6
DAYS = 730  # two years of daily data
START = "2023-01-01"
WARMUP_DAYS = 30  # leave early history clean so rolling baselines have context

# Channel/SKU labels for the simulated series (purely cosmetic, but make the
# report and plots readable).
SERIES_CATALOG = [
    ("web", "apparel"),
    ("web", "electronics"),
    ("retail", "apparel"),
    ("retail", "home"),
    ("wholesale", "electronics"),
    ("wholesale", "home"),
]

# Target share of injected anomaly points, per type, per series. Kept deliberately
# rare — anomalies that aren't rare aren't anomalies, and a realistic base rate is
# what makes precision@k the interesting metric.
N_DEMAND_SPIKES = 3
N_RETURN_SURGES = 3
N_DATA_ENTRY = 2

ANOMALY_NONE = "none"


def _weekly_seasonality(day_of_week: np.ndarray) -> np.ndarray:
    """Multiplicative weekly pattern: busy midweek, quiet weekends."""
    # Indexed by Monday=0 .. Sunday=6.
    weekly = np.array([1.05, 1.10, 1.12, 1.08, 1.20, 0.80, 0.70])
    return weekly[day_of_week]


def _simulate_one(
    rng: np.random.Generator,
    channel: str,
    sku: str,
    dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Build one normal series, then inject and label anomalies into it."""
    n = len(dates)
    dow = dates.dayofweek.to_numpy()

    # --- Normal "orders" process --------------------------------------------
    level = rng.uniform(80, 400)
    # Slow multiplicative trend (growth or decline) across the window.
    trend = np.linspace(1.0, rng.uniform(0.8, 1.4), n)
    season = _weekly_seasonality(dow)
    noise = rng.normal(0.0, 0.08, n)  # ~8% day-to-day multiplicative noise
    orders = level * trend * season * (1.0 + noise)
    orders = np.clip(orders, 1.0, None)

    # --- Normal "returns" process -------------------------------------------
    # Returns are a small, noisy fraction of orders ~10 days earlier.
    return_rate = rng.uniform(0.04, 0.10)
    lag = 10
    lagged_orders = np.concatenate([np.full(lag, orders[0]), orders[:-lag]])
    returns = lagged_orders * return_rate * (1.0 + rng.normal(0.0, 0.20, n))
    returns = np.clip(returns, 0.0, None)

    is_anomaly = np.zeros(n, dtype=bool)
    anomaly_type = np.full(n, ANOMALY_NONE, dtype=object)

    # Candidate days for injection: after warmup, leaving a margin at the end so
    # multi-day spikes fit inside the window.
    candidates = np.arange(WARMUP_DAYS, n - 5)

    def _pick(num: int) -> np.ndarray:
        # Pick injection start days that don't collide with already-injected ones.
        free = candidates[~is_anomaly[candidates]]
        return rng.choice(free, size=num, replace=False)

    # --- Inject: demand spikes (orders jump for 1-3 days) -------------------
    for start in _pick(N_DEMAND_SPIKES):
        span = int(rng.integers(1, 4))
        mult = rng.uniform(2.2, 3.5)
        idx = np.arange(start, min(start + span, n))
        orders[idx] *= mult
        is_anomaly[idx] = True
        anomaly_type[idx] = "demand_spike"

    # --- Inject: return surges (returns spike, orders unchanged) ------------
    for start in _pick(N_RETURN_SURGES):
        span = int(rng.integers(1, 3))
        mult = rng.uniform(3.0, 6.0)
        idx = np.arange(start, min(start + span, n))
        returns[idx] *= mult
        is_anomaly[idx] = True
        anomaly_type[idx] = "return_surge"

    # --- Inject: data-entry errors (single-day, extreme/implausible) --------
    for start in _pick(N_DATA_ENTRY):
        if rng.random() < 0.5:
            orders[start] *= rng.uniform(8.0, 12.0)  # fat-finger 10x
        else:
            orders[start] = -abs(orders[start])  # impossible negative count
        is_anomaly[start] = True
        anomaly_type[start] = "data_entry"

    return pd.DataFrame(
        {
            "date": dates,
            "series_id": f"{channel}:{sku}",
            "channel": channel,
            "sku": sku,
            "orders": np.round(orders, 2),
            "returns": np.round(returns, 2),
            "is_anomaly": is_anomaly,
            "anomaly_type": anomaly_type,
        }
    )


def simulate(
    seed: int = SEED,
    n_series: int = N_SERIES,
    days: int = DAYS,
    start: str = START,
) -> pd.DataFrame:
    """Return a tidy, labeled multi-series dataset.

    One row per (series_id, date). Columns:
    ``date, series_id, channel, sku, orders, returns, is_anomaly, anomaly_type``.

    The result is fully determined by ``seed`` (plus shape args), so calling this
    twice with the same arguments yields an identical frame.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start, periods=days, freq="D")
    catalog = SERIES_CATALOG[:n_series]

    frames = [_simulate_one(rng, channel, sku, dates) for channel, sku in catalog]
    df = pd.concat(frames, ignore_index=True)
    # Stable ordering is part of the reproducibility contract and lets detectors
    # assume rows are grouped by series and sorted in time.
    df = df.sort_values(["series_id", "date"]).reset_index(drop=True)
    return df


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Simulate labeled order/return data.")
    parser.add_argument("--out", type=Path, default=Path("data/orders.csv"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--days", type=int, default=DAYS)
    parser.add_argument("--n-series", type=int, default=N_SERIES)
    args = parser.parse_args(argv)

    df = simulate(seed=args.seed, n_series=args.n_series, days=args.days)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    n_anom = int(df["is_anomaly"].sum())
    print(
        f"Wrote {len(df):,} rows ({df['series_id'].nunique()} series x {args.days} days) "
        f"to {args.out}\n"
        f"Injected anomalies: {n_anom} "
        f"({100 * n_anom / len(df):.2f}% base rate)"
    )
    print(df[df["is_anomaly"]]["anomaly_type"].value_counts().to_string())


if __name__ == "__main__":
    main()
