import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

df = pd.read_csv("data/dataset.csv")
series = ["cpi"] + [f"{i:02d}" for i in range(1, 14)]
tuik_2m = [f"tuik_{s}_change_2m_before" for s in series]
tuik_1m = [f"tuik_{s}_change_1m_before" for s in series]
assert not df[tuik_2m + tuik_1m].isna().any().any(), "missing TÜİK values"

web_series = ["01", "03", "04", "05", "13"]  # 08, 11 dropped: no 2m_before column

y = df["target_tuik_cpi_change"].to_numpy()
year = df["month"].str[:4].astype(int).to_numpy()
train = year <= 2022
train_no_2022 = train & (year != 2022)
val = (year >= 2023) & (year <= 2024)
test = year >= 2025


def build_inputs(include_web, train_mask):
    step2 = [df[tuik_2m].to_numpy()]
    step1 = [df[tuik_1m].to_numpy()]
    if include_web:
        for s in web_series:
            v2 = df[f"web_{s}_change_2m_before"].to_numpy()
            v1 = df[f"web_{s}_change_1m_before"].to_numpy()
            step2 += [np.nan_to_num(v2).reshape(-1, 1), (~np.isnan(v2)).astype(float).reshape(-1, 1)]
            step1 += [np.nan_to_num(v1).reshape(-1, 1), (~np.isnan(v1)).astype(float).reshape(-1, 1)]
    X = np.stack([np.hstack(step2), np.hstack(step1)], axis=1)

    mean, std = X[train_mask].mean(axis=0), X[train_mask].std(axis=0)
    std[std == 0] = 1.0
    return torch.tensor((X - mean) / std, dtype=torch.float32)


y_t = torch.tensor(y, dtype=torch.float32)


class LSTM(nn.Module):
    def __init__(self, n_channels, hidden=16):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_channels, hidden_size=hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.fc(h[-1]).squeeze(1)


def train_model(X_t, train_mask, y_t=y_t, epochs=300):
    torch.manual_seed(42)
    model = LSTM(n_channels=X_t.shape[2])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.L1Loss()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = loss_fn(model(X_t[train_mask]), y_t[train_mask])
        loss.backward()
        optimizer.step()
    return model


def mae(pred, mask, y=y):
    return np.abs(pred - y[mask]).mean()


last_month = df.loc[test, "tuik_cpi_change_1m_before"].to_numpy()
mean_2_months = df.loc[test, ["tuik_cpi_change_1m_before", "tuik_cpi_change_2m_before"]].mean(axis=1).to_numpy()
print(f"Test months (2025-2026): {test.sum()}")
print(f"Naive (last month) MAE: {np.abs(last_month - y[test]).mean():.4f}")
print(f"Mean of last 2 months MAE: {np.abs(mean_2_months - y[test]).mean():.4f}")

def run(name, include_web, train_mask, verbose=True):
    X_t = build_inputs(include_web, train_mask)
    model = train_model(X_t, train_mask)
    with torch.no_grad():
        pred_val = model(X_t[val]).numpy()
        pred_test = model(X_t[test]).numpy()
    if verbose:
        print(f"LSTM [{name}] val MAE: {mae(pred_val, val):.4f}, test MAE: {mae(pred_test, test):.4f}")
    return pred_test


main_preds = {}
main_preds["tuik_only"] = run("tuik_only", False, train_no_2022)  # main result: 2022's extreme values are in TÜİK, not web
main_preds["tuik_web"] = run("tuik_web", True, train)  # web has no 2022 data at all, so always trained inclusive

# print("\ntuik_only, 2022 included in training, for reference:")
run("tuik_only", False, train, verbose=False)

# --- extra: predict from 1, 2, 3 and 4 months before (data/dataset_4m.csv), TÜİK only ---
df4 = pd.read_csv("data/dataset_4m.csv")
steps_4m = [[f"tuik_{s}_change_{k}m_before" for s in series] for k in range(4, 0, -1)]  # earliest (4m) step first
assert not df4[[c for cols in steps_4m for c in cols]].isna().any().any(), "missing TÜİK values (4m)"

y4 = df4["target_tuik_cpi_change"].to_numpy()
y4_t = torch.tensor(y4, dtype=torch.float32)
year4 = df4["month"].str[:4].astype(int).to_numpy()
train4_no_2022 = (year4 <= 2022) & (year4 != 2022)
val4 = (year4 >= 2023) & (year4 <= 2024)
test4 = year4 >= 2025
assert (df4["month"][test4].to_numpy() == df["month"][test].to_numpy()).all(), "test months don't line up between dataset.csv and dataset_4m.csv"

X4 = np.stack([df4[cols].to_numpy() for cols in steps_4m], axis=1)  # (rows, 4 steps, 14 channels)
mean4, std4 = X4[train4_no_2022].mean(axis=0), X4[train4_no_2022].std(axis=0)
std4[std4 == 0] = 1.0
X4_t = torch.tensor((X4 - mean4) / std4, dtype=torch.float32)

model_4m = train_model(X4_t, train4_no_2022, y_t=y4_t)
with torch.no_grad():
    pred_val_4m = model_4m(X4_t[val4]).numpy()
    pred_test_4m = model_4m(X4_t[test4]).numpy()
# print(f"\nLSTM [tuik_only_4m] "
#       f"val MAE: {mae(pred_val_4m, val4, y4):.4f}, test MAE: {mae(pred_test_4m, test4, y4):.4f}")

months = df["month"][test]
plt.figure(figsize=(9, 4))
plt.plot(months, y[test], color="#0b0b0b", marker="o", linewidth=2, label="Actual")
plt.plot(months, last_month, color="#eb6834", linestyle="--", linewidth=2, label="Naive (last month)")
for name, color in [("tuik_only", "#2a78d6"), ("tuik_web", "#2ab06a")]:
    plt.plot(months, main_preds[name], color=color, marker="o", linewidth=2, label=f"LSTM [{name}]")
plt.plot(months, pred_test_4m, color="#9b59b6", marker="o", linewidth=2, label="LSTM [tuik_only_4m]")
plt.title("Test period: actual vs predicted monthly CPI change")
plt.ylabel("Monthly CPI change (%)")
plt.xticks(rotation=45)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("LSTM/test_predictions.png", dpi=150)
