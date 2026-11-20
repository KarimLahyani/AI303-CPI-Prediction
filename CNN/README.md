# CNN

Predicts next month's headline CPI change (TÜİK, monthly %) from the previous two months of TÜİK data: headline CPI and the 13 expenditure groups, all taken from `data/dataset.csv`. The web columns are not used because they are mostly empty.

## Run

From the repo root:

```bash
pip install torch pandas numpy matplotlib
python CNN/cnn.py
```

The script prints the mean and standard deviation of the five individual CNNs' test MAEs, plus the MAEs of two simple baselines. It saves `CNN/test_predictions.png`, which plots the average prediction across the five CNNs.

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

| Model | MAE (pp) |
|---|---|
| CNN, mean ± std of individual MAEs over 5 seeds | 1.07 ± 0.07 |
| CNN ensemble, MAE of the average prediction | 1.03 |
| Naive (last month) | 1.24 |
| Mean of last 2 months | 1.17 |

MAE is measured in percentage points (pp). The ensemble row evaluates the prediction plotted below: average the five predictions for each month, then compute MAE. Averaging predictions and averaging individual MAEs are different operations. The script prints the individual-MAE summary; the ensemble score was computed from the same run as `np.abs(preds.mean(axis=0) - y[test]).mean()`.

The ± value is the standard deviation across five seeds on the same 22 test months. It measures initialization variability, not uncertainty about future performance. The CNN has lower observed test MAE than these two baselines, but this single short test period does not establish reliable superiority; no statistical significance analysis is reported.

As described in the [main README](../README.md#sources-and-method), the dataset uses retrospectively recalculated TÜİK history downloaded in 2026. These results are a retrospective evaluation on that dataset. The experiment does not verify that every historical input matches the data available at the original forecast date.

![Test predictions](test_predictions.png)
