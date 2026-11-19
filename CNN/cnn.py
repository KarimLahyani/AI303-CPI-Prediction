import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

df = pd.read_csv("data/dataset.csv")
series = ["cpi"] + [f"{i:02d}" for i in range(1, 14)]
cols = [f"tuik_{s}_change_{m}m_before" for s in series for m in (2, 1)]
assert not df[cols].isna().any().any(), "missing TÜİK values"

# Each month becomes a 14 x 2 grid: rows are the 14 TÜİK series, columns are the 2 previous months.
X = df[cols].to_numpy().reshape(-1, 1, 14, 2)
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
        # A 1x2 kernel reads both months of one series and slides over all 14 series.
        self.conv = nn.Conv2d(1, 8, kernel_size=(1, 2))
        self.fc = nn.Linear(8 * 14, 1)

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
            best_pred = pred[test].numpy()
    return best_pred


preds = np.array([train_and_predict(seed) for seed in range(5)])
cnn_mae = np.abs(preds - y[test]).mean(axis=1)
last_month = X[test, 0, 0, 1]
mean_2_months = X[test, 0, 0, :].mean(axis=1)

print(f"Test months (2025-2026): {test.sum()}")
print(f"CNN MAE: {cnn_mae.mean():.2f} ± {cnn_mae.std():.2f} (5 seeds)")
print(f"Naive (last month) MAE: {np.abs(last_month - y[test]).mean():.2f}")
print(f"Mean of last 2 months MAE: {np.abs(mean_2_months - y[test]).mean():.2f}")

months = df["month"][test]
plt.figure(figsize=(9, 4))
plt.plot(months, y[test], color="#0b0b0b", marker="o", linewidth=2, label="Actual")
plt.plot(months, preds.mean(axis=0), color="#2a78d6", marker="o", linewidth=2, label="CNN (mean of 5 seeds)")
plt.plot(months, last_month, color="#eb6834", linestyle="--", linewidth=2, label="Naive (last month)")
plt.title("Test period: actual vs predicted monthly CPI change")
plt.ylabel("Monthly CPI change (%)")
plt.xticks(rotation=45)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("CNN/test_predictions.png", dpi=150)
