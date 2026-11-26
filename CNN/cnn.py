import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

# Window length in months: `python CNN/cnn.py 4` uses the previous 4 months instead of 2.
N_MONTHS = int(sys.argv[1]) if len(sys.argv) > 1 else 2
DATA_FILES = {2: "data/dataset.csv", 3: "data/dataset_3m.csv", 4: "data/dataset_4m.csv"}

df = pd.read_csv(DATA_FILES[N_MONTHS])
series = ["cpi"] + [f"{i:02d}" for i in range(1, 14)]
cols = [f"tuik_{s}_change_{m}m_before" for s in series for m in range(N_MONTHS, 0, -1)]
assert not df[cols].isna().any().any(), "missing TÜİK values"

# Each month becomes a 14 x N_MONTHS grid: rows are the 14 TÜİK series, columns are the previous months, oldest first.
X = df[cols].to_numpy().reshape(-1, 1, 14, N_MONTHS)
y = df["target_tuik_cpi_change"].to_numpy()
year = df["month"].str[:4].astype(int).to_numpy()

train = year <= 2022
val = (year >= 2023) & (year <= 2024)
test = year >= 2025

# Scale with training years only, so validation and test stay unseen.
X_t = torch.tensor((X - X[train].mean(axis=0)) / X[train].std(axis=0), dtype=torch.float32)
y_t = torch.tensor(y, dtype=torch.float32)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        # A 1x2 kernel reads two consecutive months of one series and slides over all 14 series
        # (and over time when the window is longer than 2 months).
        self.conv = nn.Conv2d(1, 8, kernel_size=(1, 2))
        self.fc = nn.Linear(8 * 14 * (N_MONTHS - 1), 1)

    def forward(self, x):
        x = torch.relu(self.conv(x))
        return self.fc(x.flatten(1)).squeeze(1)


def train_and_predict(seed, epochs=300):
    torch.manual_seed(seed)
    model = CNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    best_val_loss = float("inf")

    for epoch in range(epochs):
        optimizer.zero_grad()
        loss = loss_fn(model(X_t[train]), y_t[train])
        loss.backward()
        optimizer.step()

        # Early stopping: keep the predictions from the epoch with the lowest validation loss.
        with torch.no_grad():
            pred = model(X_t)
            val_loss = loss_fn(pred[val], y_t[val]).item()
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_pred = pred.numpy()
    return best_pred


def regression_scores(actual, predictions):
    predictions = np.asarray(predictions, dtype=np.float64)
    errors = predictions - actual
    mae = np.abs(errors).mean(axis=-1)
    mse = np.square(errors).mean(axis=-1)

    actual_centered = actual - actual.mean()
    predictions_centered = predictions - predictions.mean(axis=-1, keepdims=True)
    cross_product = (predictions_centered * actual_centered).sum(axis=-1)
    sum_of_squares_product = (np.square(actual_centered).sum()
                              * np.square(predictions_centered).sum(axis=-1))
    variable_series = (np.ptp(actual) > 0) & (np.ptp(predictions, axis=-1) > 0)
    pearson_r2 = np.divide(np.square(cross_product), sum_of_squares_product,
                           out=np.full_like(mse, np.nan), where=variable_series)
    return mae, mse, pearson_r2


def mae_confidence_intervals(monthly_absolute_errors):
    """Approximate 95% MAE intervals using the same circular blocks for each model."""
    n_months = monthly_absolute_errors.shape[-1]
    block_length = 3
    n_blocks = (n_months + block_length - 1) // block_length
    n_resamples = 10_000
    rng = np.random.default_rng(0)
    starts = rng.integers(0, n_months, size=(n_resamples, n_blocks, 1))
    blocks = (starts + np.arange(block_length)) % n_months
    indices = blocks.reshape(n_resamples, -1)[:, :n_months]
    bootstrap_mae = monthly_absolute_errors[:, indices].mean(axis=-1)
    return np.quantile(bootstrap_mae, [0.025, 0.975], axis=-1).T


all_preds = np.array([train_and_predict(seed) for seed in range(5)])
preds = all_preds[:, test]
val_mae = np.abs(all_preds[:, val] - y[val]).mean(axis=1)
y_test = y[test]
ensemble = preds.mean(axis=0)
last_month = X[test, 0, 0, -1]
mean_2_months = X[test, 0, 0, -2:].mean(axis=1)

cnn_mae, cnn_mse, cnn_pearson_r2 = regression_scores(y_test, preds)
ensemble_mae, ensemble_mse, ensemble_pearson_r2 = regression_scores(y_test, ensemble)
last_mae, last_mse, last_pearson_r2 = regression_scores(y_test, last_month)
mean_mae, mean_mse, mean_pearson_r2 = regression_scores(y_test, mean_2_months)

monthly_absolute_errors = np.stack([
    np.abs(preds - y_test).mean(axis=0),
    np.abs(ensemble - y_test),
    np.abs(last_month - y_test),
    np.abs(mean_2_months - y_test),
])
cnn_ci, ensemble_ci, last_ci, mean_ci = mae_confidence_intervals(monthly_absolute_errors)

print(f"Window: {N_MONTHS} months, test months (2025-2026): {test.sum()}")
print(f"CNN validation MAE (2023-2024, used to compare windows): {val_mae.mean():.2f} ± {val_mae.std():.2f}")
print(f"CNN MAE: {cnn_mae.mean():.2f} ± {cnn_mae.std():.2f}, "
      f"MSE: {cnn_mse.mean():.3f} ± {cnn_mse.std():.3f}, "
      f"Pearson r²: {cnn_pearson_r2.mean():.5f} ± {cnn_pearson_r2.std():.5f} (5 seeds), "
      f"95% MAE CI: [{cnn_ci[0]:.2f}, {cnn_ci[1]:.2f}] pp")
print(f"CNN ensemble MAE: {ensemble_mae:.2f}, MSE: {ensemble_mse:.3f}, "
      f"Pearson r²: {ensemble_pearson_r2:.5f}, 95% MAE CI: [{ensemble_ci[0]:.2f}, {ensemble_ci[1]:.2f}] pp")
print(f"Naive (last month) MAE: {last_mae:.2f}, MSE: {last_mse:.3f}, "
      f"Pearson r²: {last_pearson_r2:.5f}, 95% MAE CI: [{last_ci[0]:.2f}, {last_ci[1]:.2f}] pp")
print(f"Mean of last 2 months MAE: {mean_mae:.2f}, MSE: {mean_mse:.3f}, "
      f"Pearson r²: {mean_pearson_r2:.5f}, 95% MAE CI: [{mean_ci[0]:.2f}, {mean_ci[1]:.2f}] pp")

months = df["month"][test]
plt.figure(figsize=(9, 4))
plt.plot(months, y_test, color="#0b0b0b", marker="o", linewidth=2, label="Actual")
plt.plot(months, ensemble, color="#2a78d6", marker="o", linewidth=2, label="CNN (mean of 5 seeds)")
plt.plot(months, last_month, color="#eb6834", linestyle="--", linewidth=2, label="Naive (last month)")
plt.title(f"Test period: actual vs predicted monthly CPI change ({N_MONTHS}-month window)")
plt.ylabel("Monthly CPI change (%)")
plt.xticks(rotation=45)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(f"CNN/test_predictions_{N_MONTHS}m.png", dpi=150)
