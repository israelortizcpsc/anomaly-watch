# Anomaly Watch — Results Report

_Generated 2026-06-29 from seeded synthetic data (4,380 points across
6 series). All metrics are measured against injected
ground-truth labels — nothing here is eyeballed._

## TL;DR — the honest winner

**It's a tie at P@20 (1.00).** With the simpler, fully-explainable model matching the forest, the **robust-z baseline** is the honest pick — fewer moving parts, every alert defensible.

Why precision@k and not raw recall? A planner can only chase the top few alerts
each cycle. **P@20 answers the only question that matters operationally: of the
20 alerts I'll actually look at, how many are real?** Recall rewards burying a
true positive at rank 900; nobody scrolls that far. Alert fatigue is the enemy.

## Dataset

- **77** injected anomalies out of **4,380** points
  (**1.76%** base rate — deliberately rare).
- Injection mix: 39× demand_spike, 26× return_surge, 12× data_entry.
- Two years of daily `orders` and `returns` per series; weekly seasonality, slow
  trend, ~8% multiplicative noise. Fully reproducible from seed 42.

## Metrics (measured vs. labels)

- **robust-z baseline** — avg precision 0.983; best-F1 0.954 (precision 0.97, recall 0.94); P@10=1.00 · P@20=1.00 · P@50=1.00 · P@100=0.75
- **IsolationForest** — avg precision 0.842; best-F1 0.767 (precision 0.81, recall 0.73); P@10=1.00 · P@20=1.00 · P@50=0.86 · P@100=0.64

### Comparison table

| detector          |   avg_precision |   best_f1 |   precision@bestF1 |   recall@bestF1 |   P@10 |   P@20 |   P@50 |   P@100 |
|:------------------|----------------:|----------:|-------------------:|----------------:|-------:|-------:|-------:|--------:|
| robust-z baseline |           0.983 |     0.954 |              0.973 |           0.935 |      1 |      1 |   1    |    0.75 |
| IsolationForest   |           0.842 |     0.767 |              0.812 |           0.727 |      1 |      1 |   0.86 |    0.64 |

![Precision@k comparison](assets/screen-metrics.png)

## Flagged points, with a "why" — top 20 alerts (robust-z baseline)

Showcase series for the plot below: **retail:home** (most injected
anomalies). Circles = the detector's top flagged points; red ×  = ground truth.

![Time series with flagged anomalies](assets/screen-anomalies.png)

| rank | series | date | orders | returns | true? | type | why flagged |
|---:|---|---|---:|---:|:---:|---|---|
| 1 | wholesale:home | 2024-11-04 | 2206 | 25 | ✅ | data_entry | orders spike ~61.5σ above local normal |
| 2 | retail:apparel | 2023-11-15 | 2434 | 8 | ✅ | data_entry | orders spike ~59.0σ above local normal |
| 3 | retail:home | 2023-08-16 | 1738 | 5 | ✅ | data_entry | orders spike ~42.8σ above local normal |
| 4 | web:apparel | 2023-04-09 | 2056 | 21 | ✅ | data_entry | orders spike ~32.7σ above local normal |
| 5 | retail:home | 2023-10-12 | 194 | 66 | ✅ | return_surge | returns surge ~22.5σ (return-rate blowout) |
| 6 | retail:home | 2023-10-13 | 205 | 64 | ✅ | return_surge | returns surge ~21.9σ (return-rate blowout) |
| 7 | wholesale:electronics | 2024-06-09 | 167 | 109 | ✅ | return_surge | returns surge ~20.0σ (return-rate blowout) |
| 8 | wholesale:electronics | 2024-06-10 | 242 | 100 | ✅ | return_surge | returns surge ~18.3σ (return-rate blowout) |
| 9 | web:electronics | 2023-05-19 | 1511 | 32 | ✅ | demand_spike | orders spike ~18.2σ above local normal |
| 10 | retail:home | 2023-08-04 | 630 | 13 | ✅ | demand_spike | orders spike ~17.8σ above local normal |
| 11 | web:electronics | 2024-01-05 | 1359 | 32 | ✅ | demand_spike | orders spike ~17.5σ above local normal |
| 12 | wholesale:electronics | 2023-02-12 | 163 | 88 | ✅ | return_surge | returns surge ~17.4σ (return-rate blowout) |
| 13 | wholesale:home | 2024-02-02 | -265 | 20 | ✅ | data_entry | orders are **negative** (impossible — likely a data-entry error) |
| 14 | retail:home | 2023-08-03 | 583 | 9 | ✅ | demand_spike | orders spike ~15.5σ above local normal |
| 15 | web:electronics | 2023-04-04 | 446 | 132 | ✅ | return_surge | returns surge ~15.1σ (return-rate blowout) |
| 16 | web:apparel | 2023-11-22 | 1185 | 10 | ✅ | demand_spike | orders spike ~14.5σ above local normal |
| 17 | wholesale:home | 2023-10-10 | 255 | 90 | ✅ | return_surge | returns surge ~14.4σ (return-rate blowout) |
| 18 | wholesale:home | 2023-10-02 | 517 | 29 | ✅ | demand_spike | orders spike ~14.0σ above local normal |
| 19 | wholesale:electronics | 2024-03-29 | 940 | 19 | ✅ | demand_spike | orders spike ~13.9σ above local normal |
| 20 | web:apparel | 2024-11-25 | -297 | 22 | ✅ | data_entry | orders are **negative** (impossible — likely a data-entry error) |

## Defend-it notes

- **Why labeled injected anomalies?** They turn "looks about right" into measured
  precision/recall. Without labels you can't tell a good detector from a confident one.
- **When does the z-score beat IsolationForest?** When anomalies are sharp, local,
  univariate deviations (spikes, fat-fingers). The forest earns its keep when the
  signal is multivariate — e.g. a return-rate blowout with flat orders.
- **Why P@20 over recall?** Operations are top-k bounded. Precision at the triage
  budget is the metric that maps to a planner's actual day.
- **Toward "self-healing".** Next steps: route alerts by `anomaly_type`, add
  suppression rules for known recurring events (promotions), and auto-close
  data-entry errors that fail a plausibility check (e.g. negative counts).

_Synthetic data, reproducible. Portfolio project; not affiliated with any company._
