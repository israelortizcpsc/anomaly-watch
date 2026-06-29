# Order-Pattern Anomaly Watch

Unsupervised detection of anomalous order and return patterns in retail time series — with an **honest precision/recall and precision@k** writeup, because planners can only chase the top few alerts.

🔗 **Live report:** https://israelortizcpsc.github.io/anomaly-watch/ · also as markdown: [report.md](report.md)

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
make pages     # export the static HTML report to docs/ (GitHub Pages)
make app       # optional Streamlit view
```

## Defend-it notes
Why labeled injected anomalies enable measurement · when a z-score beats IsolationForest · why precision@k over raw recall · the path toward "self-healing" (alert routing, suppression rules).

*Synthetic data, reproducible. Portfolio project; not affiliated with any company.*
