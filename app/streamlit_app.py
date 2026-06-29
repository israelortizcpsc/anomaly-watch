"""Optional Streamlit view: pick a series, see the time series with flagged
points, and read the "why flagged" note for each top alert.

Run with ``make app`` (or ``streamlit run app/streamlit_app.py``). This is a thin
visualization layer over the same detectors used in the report — no new logic.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Make ``aw`` and ``data`` importable when run via `streamlit run` (which doesn't
# put the project on sys.path the way `python -m` does).
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from aw import LABEL_COL, SERIES_COL, baseline, iforest  # noqa: E402
from aw.baseline import per_column_z  # noqa: E402
from aw.evaluate import DEFAULT_KS, evaluate  # noqa: E402
from aw.report import explain_alert  # noqa: E402


@st.cache_data
def get_data() -> pd.DataFrame:
    data_path = ROOT / "data" / "orders.csv"
    if data_path.exists():
        df = pd.read_csv(data_path, parse_dates=["date"])
    else:
        from data.simulate import simulate

        df = simulate()
    return df.sort_values([SERIES_COL, "date"]).reset_index(drop=True)


@st.cache_data
def get_scores(detector: str) -> pd.Series:
    df = get_data()
    return baseline.score(df) if detector == "robust-z baseline" else iforest.score(df)


st.set_page_config(page_title="Anomaly Watch", layout="wide")
st.title("📦 Order-Pattern Anomaly Watch")
st.caption(
    "Unsupervised anomaly detection on retail order/return series, scored against "
    "injected labels. Synthetic data, reproducible."
)

df = get_data()

col1, col2, col3 = st.columns(3)
detector = col1.selectbox("Detector", ["robust-z baseline", "IsolationForest"])
series_id = col2.selectbox("Series", sorted(df[SERIES_COL].unique()))
top_n = col3.slider("Top-k alerts", 5, 50, 20, step=5)

scores = get_scores(detector)
labels = df[LABEL_COL].to_numpy().astype(int)
res = evaluate(detector, labels, scores.to_numpy(), DEFAULT_KS)

m = st.columns(len(DEFAULT_KS) + 1)
m[0].metric("avg precision", f"{res.average_precision:.3f}")
for i, k in enumerate(DEFAULT_KS, start=1):
    m[i].metric(f"P@{k}", f"{res.precision_at_k[k]:.2f}")

# --- Time series chart ------------------------------------------------------
grp = df[df[SERIES_COL] == series_id].copy()
grp_scores = scores.loc[grp.index]
flagged_idx = grp_scores.sort_values(ascending=False).head(top_n).index

chart_df = grp.set_index("date")[["orders", "returns"]]
st.line_chart(chart_df, height=320)

st.subheader(f"Top {top_n} alerts — {detector}")
z = per_column_z(df)
top = scores.sort_values(ascending=False).head(top_n).index
rows = []
for rank, idx in enumerate(top, start=1):
    r = df.loc[idx]
    rows.append(
        {
            "rank": rank,
            "series": r[SERIES_COL],
            "date": pd.to_datetime(r["date"]).date(),
            "orders": round(float(r["orders"]), 1),
            "returns": round(float(r["returns"]), 1),
            "true?": "✅" if bool(r[LABEL_COL]) else "—",
            "type": r["anomaly_type"] if bool(r[LABEL_COL]) else "",
            "why flagged": explain_alert(r, z.loc[idx]),
        }
    )
st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
