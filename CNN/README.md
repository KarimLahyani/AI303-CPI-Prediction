<img
  src="https://github.com/batukoray/assets_of_mine/blob/main/ozu_logo.png?raw=true"
  alt="Main Banner"
  height="100"
/>

# CNN

Predicts next month's headline CPI change (TÜİK, monthly %) from the previous two months of TÜİK data: headline CPI and the 13 expenditure groups, all taken from `data/dataset.csv`. The web columns are not used because they are mostly empty.

## Run

From the repo root:

```bash
pip install torch pandas numpy matplotlib
python CNN/cnn.py
```

The script runs the 2-, 3- and 4-month windows in turn (`data/dataset.csv`, `data/dataset_3m.csv`, `data/dataset_4m.csv`). For each window it reports the validation MAE, then the test MAE, MSE and MAPE and a 95% confidence interval for the MAE, and saves `CNN/test_predictions_2m.png` (`_3m.png`, `_4m.png`), which plots the ensemble prediction. At the end it writes the test MAE, MSE and MAPE of the three ensembles and the two baselines to `CNN/results.csv` and `CNN/results.md`.

## Model

For target month `t`, each input is a 14 x 2 grid: one row per TÜİK series, with columns ordered as `t-2`, then `t-1`. The batch dimension `N` counts target months.

```text
Input:                       [N, 1, 14, 2]
Conv2d(1, 8, kernel=(1, 2)):  [N, 8, 14, 1]
ReLU + flatten:              [N, 112]
Linear(112, 1) + squeeze:    [N]
```

Each of the eight filters reads both months of one series at a time, and the same filters are applied to all 14 series. Because the input has only two time steps, the kernel has one temporal position. The convolution itself is equivalent to applying a shared `Linear(2, 8)` independently to every series; ReLU then acts on its outputs. Its weight sharing is across series.

The final linear layer gives separate weights to each series' eight activations and sums their contributions. The model can learn nonlinear relationships between the two lags within a series, but its output is additive across series: it cannot directly learn nonlinear interactions between different series. It has **137 trainable parameters**: `8 * (2 + 1) = 24` in the convolution and `112 + 1 = 113` in the output layer.

### 3- and 4-month windows

With the 3- and 4-month windows the input becomes a 14 x 3 or 14 x 4 grid (`t-3` or `t-4` to `t-1`). The same 1 x 2 kernel now has two or three temporal positions, so it slides over time as well as across series.

| Window | Conv output | Output layer | Parameters |
|---|---|---|---:|
| 3 months | `[N, 8, 14, 2]` | `Linear(224, 1)` | 249 |
| 4 months | `[N, 8, 14, 3]` | `Linear(336, 1)` | 361 |

## Training and evaluation

Each series-lag input is standardized using its training-set mean and standard deviation. The current dataset is split chronologically:

| Split | Target months | Count |
|---|---|---|
| Training | 2005-04 to 2022-12 | 213 |
| Validation | 2023-01 to 2024-12 | 24 |
| Test | 2025-01 to 2026-10 | 22 |

The 3- and 4-month datasets start one and two months later, so they have 212 and 211 training months.

Training uses full-batch MSE loss and Adam (`lr=0.001`). For each seed (`0` through `4`), the script runs all **300 epochs** and retains the test predictions from the epoch with the lowest validation MSE. This is best-validation-epoch selection; there is no patience-based early exit. Only predictions are retained, and no fitted model or preprocessing checkpoint is saved. Test targets are used only for evaluation and plotting.

The test evaluates successive one-month forecasts with fixed fitted weights. Each target month receives the observed values from its previous two months, including earlier test-period observations when applicable.

## Results (2025-01 to 2026-10, 22 months)

| Model | MAE (pp) | 95% CI for MAE (pp) |
|---|---:|---:|
| CNN, mean ± std across 5 seeds | 1.07 ± 0.07 | [0.65, 1.53] |
| CNN ensemble (average prediction) | 1.03 | [0.61, 1.50] |
| Naive (last month) | 1.24 | [0.75, 1.75] |
| Mean of last 2 months | 1.17 | [0.81, 1.55] |

MAE is measured in percentage points (pp). The first row reports the mean and standard deviation of the five individual MAEs on the same 22 test months. For the ensemble row, the script averages the five predictions for each month and then scores the resulting series. That is the prediction plotted below.

The approximate 95% intervals use the 2.5th and 97.5th percentiles of 10,000 bootstrap MAEs. Each resample uses blocks of three consecutive test months, wrapping around the end of the test window. The first row averages the five seeds' absolute errors within each month before resampling. The intervals describe variability across test months with the fitted models held fixed. Their interpretation is limited by the 22-month test window.

As described in the [main README](../README.md#sources-and-method), the dataset uses retrospectively recalculated TÜİK history downloaded in 2026. These results are a retrospective evaluation on that dataset. The experiment does not verify that every historical input matches the data available at the original forecast date.

![Test predictions](test_predictions_2m.png)

### 2, 3 and 4-month windows

| Window | Validation MAE, 5 seeds | Test MAE, 5 seeds | Test MAE, ensemble | 95% CI, ensemble |
|---|---:|---:|---:|---:|
| 2 months | 1.70 ± 0.03 | 1.07 ± 0.07 | 1.03 | [0.61, 1.50] |
| 3 months | 1.89 ± 0.12 | 1.13 ± 0.08 | 1.07 | [0.68, 1.49] |
| 4 months | 1.92 ± 0.10 | 1.02 ± 0.10 | 0.97 | [0.64, 1.31] |

The window is chosen on validation, where 2 months is clearly better, so the 2-month model stays the main result. The 3-month model is worse on validation and slightly worse on test. The 4-month model scores slightly lower on test, but the intervals overlap almost completely and the two splits disagree, so a longer window does not reliably help. Both longer windows still miss the January jumps, since no window tells the model which month it is predicting.

### MAE, MSE and MAPE

| Model | Window | Test MAE (pp) | Test MSE (pp²) | Test MAPE (%) |
|---|---:|---:|---:|---:|
| CNN ensemble | 2 | 1.03 | 2.36 | 37.5 |
| CNN ensemble | 3 | 1.07 | 2.23 | 45.2 |
| CNN ensemble | 4 | 0.97 | 1.74 | 48.8 |
| Naive (last month) | 1 | 1.24 | 2.93 | 53.4 |
| Mean of last 2 months | 2 | 1.17 | 2.36 | 59.5 |

The 2-month CNN beats both baselines on MAE and MAPE and ties the mean of the last 2 months on MSE. The metrics disagree on the window. MSE squares the errors, so it rewards the 4-month model's smaller misses in the two Januaries. MAPE divides each error by the actual change, so those high-inflation months count for less and it prefers 2 months. Every test month has a positive CPI change (the lowest is 0.87%), so MAPE is well defined here; it would not be on the full series, which has negative months.

![Test predictions, 3-month window](test_predictions_3m.png)

![Test predictions, 4-month window](test_predictions_4m.png)
