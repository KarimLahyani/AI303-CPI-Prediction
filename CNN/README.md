# CNN

Predicts next month's headline CPI change (TÜİK, monthly %) from the previous two months of TÜİK data: headline CPI and the 13 expenditure groups, all taken from `data/dataset.csv`. The web columns are not used because they are mostly empty.

## Run

From the repo root:

```bash
pip install torch pandas numpy matplotlib
python CNN/cnn.py
```

The script reports test MAE and a 95% confidence interval for each row below. It saves `CNN/test_predictions.png`, which plots the ensemble prediction.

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

## Training and evaluation

Each series-lag input is standardized using its training-set mean and standard deviation. The current dataset is split chronologically:

| Split | Target months | Count |
|---|---|---|
| Training | 2005-04 to 2022-12 | 213 |
| Validation | 2023-01 to 2024-12 | 24 |
| Test | 2025-01 to 2026-10 | 22 |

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

![Test predictions](test_predictions.png)
