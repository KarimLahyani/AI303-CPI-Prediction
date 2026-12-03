import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

DATA_FILES = {2: "data/dataset.csv", 3: "data/dataset_3m.csv", 4: "data/dataset_4m.csv"}
SERIES = ["cpi"] + [f"{i:02d}" for i in range(1, 14)]


class CNN(nn.Module):
    def __init__(self, n_months):
        super().__init__()
        # A 1x2 kernel reads two consecutive months of one series and slides over all 14 series
        # (and over time when the window is longer than 2 months).
        self.conv = nn.Conv2d(1, 8, kernel_size=(1, 2))
        self.fc = nn.Linear(8 * 14 * (n_months - 1), 1)

    def forward(self, x):
        x = torch.relu(self.conv(x))
        return self.fc(x.flatten(1)).squeeze(1)


def train_and_predict(X_t, y_t, train, val, seed, epochs=300):
    torch.manual_seed(seed)
    model = CNN(X_t.shape[-1])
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
    # Safe here because every test month has a positive CPI change.
    mape = (np.abs(errors) / np.abs(actual)).mean(axis=-1) * 100

    actual_centered = actual - actual.mean()
    predictions_centered = predictions - predictions.mean(axis=-1, keepdims=True)
    cross_product = (predictions_centered * actual_centered).sum(axis=-1)
    sum_of_squares_product = (np.square(actual_centered).sum()
                              * np.square(predictions_centered).sum(axis=-1))
    variable_series = (np.ptp(actual) > 0) & (np.ptp(predictions, axis=-1) > 0)
    pearson_r2 = np.divide(np.square(cross_product), sum_of_squares_product,
                           out=np.full_like(mse, np.nan), where=variable_series)
    return mae, mse, mape, pearson_r2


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


rows = []
for n_months in (2, 3, 4):
    df = pd.read_csv(DATA_FILES[n_months])
    cols = [f"tuik_{s}_change_{m}m_before" for s in SERIES for m in range(n_months, 0, -1)]
    assert not df[cols].isna().any().any(), "missing TÜİK values"

    # Each month becomes a 14 x n_months grid: rows are the 14 TÜİK series, columns are the previous months, oldest first.
    X = df[cols].to_numpy().reshape(-1, 1, 14, n_months)
    y = df["target_tuik_cpi_change"].to_numpy()
    year = df["month"].str[:4].astype(int).to_numpy()

    train = year <= 2022
    val = (year >= 2023) & (year <= 2024)
    test = year >= 2025

    # Scale with training years only, so validation and test stay unseen.
    X_t = torch.tensor((X - X[train].mean(axis=0)) / X[train].std(axis=0), dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32)

    all_preds = np.array([train_and_predict(X_t, y_t, train, val, seed) for seed in range(5)])
    preds = all_preds[:, test]
    val_mae = np.abs(all_preds[:, val] - y[val]).mean(axis=1)
    y_test = y[test]
    ensemble = preds.mean(axis=0)
    last_month = X[test, 0, 0, -1]
    mean_2_months = X[test, 0, 0, -2:].mean(axis=1)

    cnn_mae, cnn_mse, cnn_mape, cnn_pearson_r2 = regression_scores(y_test, preds)
    ensemble_mae, ensemble_mse, ensemble_mape, ensemble_pearson_r2 = regression_scores(y_test, ensemble)
    last_mae, last_mse, last_mape, last_pearson_r2 = regression_scores(y_test, last_month)
    mean_mae, mean_mse, mean_mape, mean_pearson_r2 = regression_scores(y_test, mean_2_months)

    monthly_absolute_errors = np.stack([
        np.abs(preds - y_test).mean(axis=0),
        np.abs(ensemble - y_test),
        np.abs(last_month - y_test),
        np.abs(mean_2_months - y_test),
    ])
    cnn_ci, ensemble_ci, last_ci, mean_ci = mae_confidence_intervals(monthly_absolute_errors)

    print(f"Window: {n_months} months, test months (2025-2026): {test.sum()}")
    print(f"CNN validation MAE (2023-2024, used to compare windows): {val_mae.mean():.2f} ± {val_mae.std():.2f}")
    print(f"CNN MAE: {cnn_mae.mean():.2f} ± {cnn_mae.std():.2f}, "
          f"MSE: {cnn_mse.mean():.3f} ± {cnn_mse.std():.3f}, "
          f"MAPE: {cnn_mape.mean():.1f}% ± {cnn_mape.std():.1f}, "
          f"Pearson r²: {cnn_pearson_r2.mean():.5f} ± {cnn_pearson_r2.std():.5f} (5 seeds), "
          f"95% MAE CI: [{cnn_ci[0]:.2f}, {cnn_ci[1]:.2f}] pp")
    print(f"CNN ensemble MAE: {ensemble_mae:.2f}, MSE: {ensemble_mse:.3f}, MAPE: {ensemble_mape:.1f}%, "
          f"Pearson r²: {ensemble_pearson_r2:.5f}, 95% MAE CI: [{ensemble_ci[0]:.2f}, {ensemble_ci[1]:.2f}] pp")
    print(f"Naive (last month) MAE: {last_mae:.2f}, MSE: {last_mse:.3f}, MAPE: {last_mape:.1f}%, "
          f"Pearson r²: {last_pearson_r2:.5f}, 95% MAE CI: [{last_ci[0]:.2f}, {last_ci[1]:.2f}] pp")
    print(f"Mean of last 2 months MAE: {mean_mae:.2f}, MSE: {mean_mse:.3f}, MAPE: {mean_mape:.1f}%, "
          f"Pearson r²: {mean_pearson_r2:.5f}, 95% MAE CI: [{mean_ci[0]:.2f}, {mean_ci[1]:.2f}] pp")
    print()

    rows.append(("CNN (5-seed ensemble)", n_months, ensemble_mae, ensemble_mse, ensemble_mape))

    months = df["month"][test]
    plt.figure(figsize=(9, 4))
    plt.plot(months, y_test, color="#0b0b0b", marker="o", linewidth=2, label="Actual")
    plt.plot(months, ensemble, color="#2a78d6", marker="o", linewidth=2, label="CNN (mean of 5 seeds)")
    plt.plot(months, last_month, color="#eb6834", linestyle="--", linewidth=2, label="Naive (last month)")
    plt.title(f"Test period: actual vs predicted monthly CPI change ({n_months}-month window)")
    plt.ylabel("Monthly CPI change (%)")
    plt.xticks(rotation=45)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"CNN/test_predictions_{n_months}m.png", dpi=150)
    plt.close()

# Every window has the same test months, so the baselines from the last window apply to all of them.
rows += [("Naive (last month)", 1, last_mae, last_mse, last_mape),
         ("Mean of last 2 months", 2, mean_mae, mean_mse, mean_mape)]
results = pd.DataFrame(rows, columns=["model", "window_months", "test_mae", "test_mse", "test_mape"]).round(4)
results.to_csv("CNN/results.csv", index=False)

lines = ["# CNN results (test 2025-01 to 2026-10, 22 months)", "",
         "| Model | Window (months) | Test MAE (pp) | Test MSE (pp²) | Test MAPE (%) |",
         "|---|---:|---:|---:|---:|"]
lines += [f"| {r.model} | {r.window_months} | {r.test_mae:.4f} | {r.test_mse:.4f} | {r.test_mape:.2f} |"
          for r in results.itertuples()]
with open("CNN/results.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
