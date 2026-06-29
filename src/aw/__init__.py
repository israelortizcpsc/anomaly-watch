"""Anomaly Watch — detectors and evaluation for retail order/return series."""

__version__ = "0.1.0"

# Canonical names used across detectors, evaluation, and the report.
SCORE_COL = "score"
TARGET_COLS = ("orders", "returns")
SERIES_COL = "series_id"
LABEL_COL = "is_anomaly"
