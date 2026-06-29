# Order-Pattern Anomaly Watch — BUILD.md

A complete, self-contained build spec. Build the whole project end to end, then explain what you did at the end as normal. Don't pause for approval between steps.

**One-liner:** Unsupervised detection of anomalous order/return patterns in retail time series — with an **honest precision/recall and precision@k** writeup, because planners can only chase the top few alerts.

## Non-negotiables
No fabricated metrics — measure against injected labels and report real numbers; reproducible from a fixed seed; clear, well-commented, defensible code; if the simple baseline beats the fancy model, say so. Commit after each step.

## Stack
Python 3.11 · pandas · scikit-learn (IsolationForest + a robust z-score / STL-residual baseline) · matplotlib/plotly · optional Streamlit · `pyproject.toml`, `ruff`, `pytest`, `Makefile`, GitHub Actions CI.

## Repo structure
```
anomaly-watch/
├── README.md                 # verbatim (Files section)
├── BUILD.md
├── .gitignore pyproject.toml Makefile
├── assets/                   # screen-anomalies.png, screen-metrics.png
├── data/simulate.py          # daily orders/returns + INJECTED LABELED anomalies (seeded)
├── src/aw/
│   ├── baseline.py           # rolling robust z-score / STL residual
│   ├── iforest.py            # IsolationForest detector
│   └── evaluate.py           # precision / recall / precision@k vs labels
├── report.md                 # generated, real metrics
├── app/streamlit_app.py      # optional
└── tests/
```

## Build steps (run all, in order)
1. **Scaffold** — tooling, CI, `.gitignore`. *Acceptance:* `make setup && make test && make lint` green.
2. **Simulate labeled data** — `data/simulate.py`: daily order/return series per SKU or channel with injected, labeled anomalies (demand spikes, return surges, data-entry errors); document the injection. *Acceptance:* `make data`; a test confirms labels exist and are recoverable.
3. **Baseline detector** — `baseline.py`: rolling robust z-score / STL residual. *Acceptance:* produces per-point scores.
4. **IsolationForest** — `iforest.py`. *Acceptance:* produces per-point scores on the same data.
5. **Evaluate** — `evaluate.py`: precision, recall, precision@k vs labels; `make report` writes `report.md` with real numbers and a baseline-vs-IForest comparison. *Acceptance:* report exists; metrics are real; the honest winner is named.
6. **(Optional) app** — time series with flagged points + a "why flagged" note per alert.

## Acceptance tests
`test_labels_present` · `test_detectors_score` · `test_report_generated_with_real_metrics` · `test_reproducible`.

---

## Files to create verbatim

### ── BEGIN FILE: README.md ──
# Order-Pattern Anomaly Watch

Unsupervised detection of anomalous order and return patterns in retail time series — with an **honest precision/recall and precision@k** writeup, because planners can only chase the top few alerts.

🔗 **Report:** [link to report.md or a Pages case-study page]

![Time series with flagged anomalies](assets/screen-anomalies.png)

## What it does
- Simulates daily order/return data with **injected, labeled anomalies** so detection can be *measured*
- Two detectors compared: an explainable **rolling robust z-score / STL-residual** baseline and **IsolationForest**
- Evaluates against the labels: precision, recall, and a **precision@k** table; each alert carries a short "why flagged" note

![Precision@k comparison table](assets/screen-metrics.png)

## Why it's built this way
Injected labels let me report real numbers instead of eyeballing. Sometimes the simple baseline wins — the writeup says so. The operational metric is **precision@k** (alert fatigue is the real enemy).

## Run it
```bash
make setup
make data      # simulate labeled data (seeded)
make report    # writes report.md with real metrics
make app       # optional Streamlit view
```

## Defend-it notes
Why labeled injected anomalies enable measurement · when a z-score beats IsolationForest · why precision@k over raw recall · the path toward "self-healing" (alert routing, suppression rules).

*Synthetic data, reproducible. Portfolio project; not affiliated with any company.*
### ── END FILE: README.md ──

### ── BEGIN FILE: .gitignore ──
__pycache__/
*.py[cod]
.venv/
.env
.env.*
!.env.example
.pytest_cache/
.ruff_cache/
.DS_Store
### ── END FILE: .gitignore ──

---

## After the build
- **Assets:** screenshots `screen-anomalies.png` (time series with flagged points) and `screen-metrics.png` (the precision@k table). Real output only.
- **Deploy / Pages:** this one *can* use GitHub Pages if published as a static exported report (HTML with the plots) — no live compute. If you build the live Streamlit view instead, host it on Streamlit Community Cloud / HF Spaces / Render (Pages can't run Python). Add an MIT LICENSE and repo topics.
