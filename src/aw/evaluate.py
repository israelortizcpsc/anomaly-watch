"""Evaluate detector scores against the injected labels.

Metrics, and why these ones:

* **precision / recall** at a chosen operating point — the textbook pair. We pick
  the threshold that maximizes F1 so the comparison isn't rigged by an arbitrary
  cutoff, and report the full **average precision** (area under the PR curve) as a
  threshold-free summary.
* **precision@k** — *the* operational metric here. A planner can only chase the
  top few alerts a day, so what matters is: of the k highest-scored points, how
  many are real? High recall is worthless if the top of the list is noise. This
  is where alert fatigue lives, so it gets its own table.

Everything is computed against ``is_anomaly`` ground truth, so the numbers are
real, not eyeballed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

DEFAULT_KS = (10, 20, 50, 100)


@dataclass
class DetectorResult:
    """Evaluation summary for a single detector."""

    name: str
    average_precision: float
    best_f1: float
    precision_at_best_f1: float
    recall_at_best_f1: float
    threshold_at_best_f1: float
    precision_at_k: dict[int, float]


def precision_at_k(labels: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Fraction of the top-``k`` highest-scored points that are truly anomalous."""
    k = min(k, len(scores))
    if k == 0:
        return float("nan")
    # argsort descending; ties broken arbitrarily but deterministically.
    top = np.argsort(-scores, kind="stable")[:k]
    return float(labels[top].sum() / k)


def best_f1_operating_point(
    labels: np.ndarray, scores: np.ndarray
) -> tuple[float, float, float, float]:
    """Return (best_f1, precision, recall, threshold) over the PR curve."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    # precision_recall_curve returns one more precision/recall point than
    # thresholds (the final point is recall=0); align by dropping it.
    precision, recall = precision[:-1], recall[:-1]
    denom = precision + recall
    f1 = np.zeros_like(denom)
    nz = denom > 0
    f1[nz] = 2 * precision[nz] * recall[nz] / denom[nz]
    if len(f1) == 0:
        return 0.0, 0.0, 0.0, float("nan")
    i = int(np.argmax(f1))
    return float(f1[i]), float(precision[i]), float(recall[i]), float(thresholds[i])


def evaluate(
    name: str,
    labels: np.ndarray,
    scores: np.ndarray,
    ks: tuple[int, ...] = DEFAULT_KS,
) -> DetectorResult:
    """Compute the full metric bundle for one detector."""
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=float)

    ap = float(average_precision_score(labels, scores))
    best_f1, prec, rec, thr = best_f1_operating_point(labels, scores)
    p_at_k = {k: precision_at_k(labels, scores, k) for k in ks}

    return DetectorResult(
        name=name,
        average_precision=ap,
        best_f1=best_f1,
        precision_at_best_f1=prec,
        recall_at_best_f1=rec,
        threshold_at_best_f1=thr,
        precision_at_k=p_at_k,
    )


def comparison_frame(results: list[DetectorResult]) -> pd.DataFrame:
    """Tidy table comparing detectors across the headline metrics."""
    rows = []
    for r in results:
        row = {
            "detector": r.name,
            "avg_precision": round(r.average_precision, 3),
            "best_f1": round(r.best_f1, 3),
            "precision@bestF1": round(r.precision_at_best_f1, 3),
            "recall@bestF1": round(r.recall_at_best_f1, 3),
        }
        for k, v in r.precision_at_k.items():
            row[f"P@{k}"] = round(v, 3)
        rows.append(row)
    return pd.DataFrame(rows)


def pick_winner(results: list[DetectorResult], primary_k: int = 20) -> DetectorResult:
    """The honest winner: best precision@k (operational metric), AP as tiebreak.

    ``primary_k`` reflects how many alerts a planner can realistically triage.
    """

    def key(r: DetectorResult) -> tuple[float, float]:
        return (r.precision_at_k.get(primary_k, float("nan")), r.average_precision)

    return max(results, key=key)
