# LSTM results (test 2025-01 to 2026-10, 22 months)

| Model | Window (months) | Val MAE (pp) | Test MAE (pp) | Test MSE (pp²) |
|---|---:|---:|---:|---:|
| LSTM [tuik_only] | 2 | 1.8560 | 1.2009 | 2.7407 |
| LSTM [tuik_web] | 2 | 1.9461 | 1.1172 | 2.5942 |
| LSTM [tuik_only_3m] | 3 | 1.9479 | 1.1060 | 2.4850 |
| LSTM [tuik_only_4m] | 4 | 1.9269 | 1.0450 | 2.2932 |
| Naive (last month) | 1 | — | 1.2411 | 2.9275 |
| Mean of last 2 months | 2 | — | 1.1743 | 2.3640 |
