# LSTM

Predicts next month's headline CPI change (TÜİK, monthly %) from the previous two months, using `data/dataset.csv`. Two variants:

- `tuik_only` — headline CPI and the 13 TÜİK expenditure groups only.
- `tuik_web` — the same TÜİK features, plus the web-scraped categories with a usable 2-month history (`01`, `03`, `04`, `05`, `13`). `web_08`/`web_11` are dropped: they have no `_2m_before` column, so they can't form a 2-step sequence (main README: "drop those two... first"). The web data is mostly missing (real coverage only starts in 2025), so each web value is filled with 0 and paired with a mask column marking whether it was actually present (main README's option (b)).

A third variant, `tuik_only_4m`, uses `data/dataset_4m.csv` instead: same TÜİK-only features, but a 4-step sequence built from the 1-4 previous months instead of just the previous 2 (step order earliest to latest: `_4m_before`, `_3m_before`, `_2m_before`, `_1m_before`, matching the main README's note on reading these files for an LSTM). It's trained the same way as `tuik_only`.

Every design choice below is either stated directly in the main README or is its answer to something flagged in the "Limitations" section.

## Run

From the repo root:

```bash
pip install torch pandas numpy
python LSTM/lstm.py
```

The script prints the validation and test MAE of all three LSTM variants, the test MAE of two simple baselines, and saves `LSTM/test_predictions.png`.

## Model

Each month is a sequence of 2 steps: step 1 is 2 months before, step 2 is 1 month before, each with one value per input channel (14 channels for `tuik_only`, 24 for `tuik_web`: 14 TÜİK + 5 web categories × (value, mask)). A single-layer `LSTM` (hidden size 16) reads the sequence, and a linear layer turns its final hidden state into the prediction.

**Scaling.** The main README flags that 2022 has extreme CPI values (up to +13.6% in a month) and suggests "consider scaling the inputs." Inputs are standardized with training-year mean/std per channel, per step. Web channels have zero variance in the training years (no web data before 2025), so their training std is 0; those channels are left unscaled (divided by 1) to avoid a divide-by-zero.

**Split.** Time-ordered, no shuffling, per the main README's suggestion: train up to and including 2022, validation 2023-2024, test 2025-2026. All three variants use this same split.

**Training.** MAE loss (`L1Loss`) and Adam (lr 0.001) for 300 fixed epochs, single run (seed 42) — no early stopping, no regularization, no ensembling beyond what the main README asks for.

**Baselines.** The main README states the target is noisy and "a model should at least beat these baselines": predicting the same value as last month, and the mean of the last 2 months.

## Results (test, 22 months)

| Model | Val MAE (pp) | Test MAE (pp) |
|---|---|---|
| LSTM [tuik_only] | 1.8560 | 1.2009 |
| LSTM [tuik_web] | 1.9461 | 1.1172 |
| LSTM [tuik_only_4m], 1-4 months before | 1.9269 | 1.0450 |
| Naive (last month) | — | 1.2411 |
| Mean of last 2 months | — | 1.1743 |

`tuik_web` and `tuik_only_4m` beat both baselines. `tuik_only` beats the naive baseline but not the mean of the last 2 months. This run uses a single seed (no ensembling), so — as the main README notes about this dataset's noise — don't read the small gaps between variants as real differences. The `tuik_web` result in particular should not be read as "the web data helps": those channels are constant (0, mask off) for the entire training and validation period (web data starts in 2025, which falls inside the test window here), so the model could not have learned anything from them during training. `tuik_only_4m` gets the best test MAE of all variants here, but again with a single seed this should be read as "a longer lookback didn't hurt," not as a confirmed improvement.

![Test predictions](test_predictions.png)
