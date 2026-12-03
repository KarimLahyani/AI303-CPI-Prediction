# LSTM

Predicts next month's headline CPI change (TÜİK, monthly %) from the previous two months, using `data/dataset.csv`. Two variants:

- `tuik_only` — headline CPI and the 13 TÜİK expenditure groups only.
- `tuik_web` — the same TÜİK features, plus the web-scraped categories with a usable 2-month history (`01`, `03`, `04`, `05`, `13`). `web_08`/`web_11` are dropped: they have no `_2m_before` column, so they can't form a 2-step sequence (main README: "drop those two... first"). The web data is mostly missing (real coverage only starts in 2025), so each web value is filled with 0 and paired with a mask column marking whether it was actually present (main README's option (b)).

Two extra variants use a longer lookback: `tuik_only_3m` (`data/dataset_3m.csv`, 3-step sequence from the 1-3 previous months) and `tuik_only_4m` (`data/dataset_4m.csv`, 4-step sequence from the 1-4 previous months). Same TÜİK-only features as `tuik_only`; steps go earliest to latest (e.g. `_4m_before`, `_3m_before`, `_2m_before`, `_1m_before`), matching the main README's note on reading these files for an LSTM. Both are trained the same way as `tuik_only`.

Every design choice below is either stated directly in the main README or is its answer to something flagged in the "Limitations" section.

## Run

From the repo root:

```bash
pip install torch pandas numpy matplotlib
python LSTM/lstm.py
```

The script prints the test MAE of each model and saves:

- `LSTM/results.csv` and `LSTM/results.md` (same table; the .md shows as a table on GitHub) — the results table below (validation MAE, test MAE and test MSE).
- `LSTM/test_predictions_2m.png`, `_3m.png`, `_4m.png` — one plot per window, in the same style as the CNN's: actual vs the LSTM(s) for that window vs the naive baseline.

## Model

Each month is a sequence of 2 steps: step 1 is 2 months before, step 2 is 1 month before, each with one value per input channel (14 channels for `tuik_only`, 24 for `tuik_web`: 14 TÜİK + 5 web categories × (value, mask)). A single-layer `LSTM` (hidden size 16) reads the sequence, and a linear layer turns its final hidden state into the prediction.

**Scaling.** The main README flags that 2022 has extreme CPI values (up to +13.6% in a month) and suggests "consider scaling the inputs." Inputs are standardized with training-year mean/std per channel, per step. Web channels have zero variance in the training years (no web data before 2025), so their training std is 0; those channels are left unscaled (divided by 1) to avoid a divide-by-zero.

**Split.** Time-ordered, no shuffling, per the main README's suggestion: train up to and including 2022, validation 2023-2024, test 2025-2026. All four variants use this same split.

**Training.** MAE loss (`L1Loss`) and Adam (lr 0.001) for 300 fixed epochs, single run (seed 42) — no early stopping, no regularization, no ensembling beyond what the main README asks for.

**Baselines.** The main README states the target is noisy and "a model should at least beat these baselines": predicting the same value as last month, and the mean of the last 2 months.

## Results (test 2025-01 to 2026-10, 22 months)

| Model | Window | Val MAE (pp) | Test MAE (pp) | Test MSE (pp²) |
|---|---:|---:|---:|---:|
| LSTM [tuik_only] | 2 | 1.8560 | 1.2009 | 2.7407 |
| LSTM [tuik_web] | 2 | 1.9461 | 1.1172 | 2.5942 |
| LSTM [tuik_only_3m] | 3 | 1.9479 | 1.1060 | 2.4850 |
| LSTM [tuik_only_4m] | 4 | 1.9269 | 1.0450 | 2.2932 |
| Naive (last month) | 1 | — | 1.2411 | 2.9275 |
| Mean of last 2 months | 2 | — | 1.1743 | 2.3640 |

The same table is saved as `LSTM/results.csv` and `LSTM/results.md`.

`tuik_web`, `tuik_only_3m` and `tuik_only_4m` beat both baselines. `tuik_only` beats the naive baseline but not the mean of the last 2 months. This run uses a single seed (no ensembling), so — as the main README notes about this dataset's noise — don't read the small gaps between variants as real differences. The `tuik_web` result in particular should not be read as "the web data helps": those channels are constant (0, mask off) for the entire training and validation period (web data starts in 2025, which falls inside the test window here), so the model could not have learned anything from them during training. Test MAE drops as the lookback grows (2m 1.2009 → 3m 1.1060 → 4m 1.0450), and `tuik_only_4m` gets the best test MAE of all variants here, but validation MAE doesn't follow the same pattern, so again with a single seed this should be read as "a longer lookback didn't hurt," not as a confirmed improvement.

![Test predictions, 2-month window](test_predictions_2m.png)

![Test predictions, 3-month window](test_predictions_3m.png)

![Test predictions, 4-month window](test_predictions_4m.png)
