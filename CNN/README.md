# CNN

Predicts next month's headline CPI change (TÜİK, monthly %) from the previous two months of TÜİK data: headline CPI and the 13 expenditure groups, all taken from `data/dataset.csv`. The web columns are not used because they are mostly empty.

## Run

From the repo root:

```bash
pip install torch pandas numpy matplotlib
python CNN/cnn.py
```

The script prints the test MAE of the CNN and of two simple baselines, and saves `CNN/test_predictions.png`.

## Model

Each month is a 14 x 2 grid: one row per TÜİK series, one column per previous month. A `Conv2d` layer with 8 filters of size 1 x 2 reads the two months of one series at a time and slides down all 14 rows, so every group shares the same filters. After a ReLU, a linear layer turns the 8 x 14 feature map into the prediction.

We did not slide the kernel over time. With only two time steps, a size-2 kernel has a single position and becomes a plain dense layer.

Inputs are standardized with training-year statistics. Training uses MSE loss and Adam (lr 0.001) for up to 300 epochs and keeps the epoch with the lowest validation loss. The split follows the main README: train up to 2022, validation 2023-2024, test 2025-2026. With 213 training months the result depends on the random initialization, so the model is trained with 5 seeds and the MAE is averaged.

## Results (test, 22 months)

| Model | MAE (pp) |
|---|---|
| CNN, mean ± std over 5 seeds | 1.07 ± 0.07 |
| Naive (last month) | 1.24 |
| Mean of last 2 months | 1.17 |

22 months is too few to call gaps of this size a real difference, so the CNN is roughly on par with the baselines.

![Test predictions](test_predictions.png)
