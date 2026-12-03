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

def run(name, include_web, train_mask):
    X_t = build_inputs(include_web, train_mask)
    model = train_model(X_t, train_mask)
    with torch.no_grad():
        pred_val = model(X_t[val]).numpy()
        pred_test = model(X_t[test]).numpy()
    return mae(pred_val, val), pred_test


results = {}  # name -> (window in months, val MAE, test predictions)
for name, include_web in [("tuik_only", False), ("tuik_web", True)]:
    results[name] = (2, *run(name, include_web, train))


# extra: predict from the 3 or 4 previous months
def run_lookback(n):
    dfn = pd.read_csv(f"data/dataset_{n}m.csv")
    steps = [[f"tuik_{s}_change_{k}m_before" for s in series] for k in range(n, 0, -1)]  # earliest step first
    assert not dfn[[c for cols in steps for c in cols]].isna().any().any(), f"missing TÜİK values ({n}m)"

    yn = dfn["target_tuik_cpi_change"].to_numpy()
    yearn = dfn["month"].str[:4].astype(int).to_numpy()
    trainn = yearn <= 2022
    valn = (yearn >= 2023) & (yearn <= 2024)
    testn = yearn >= 2025
    assert (dfn["month"][testn].to_numpy() == df["month"][test].to_numpy()).all(), f"test months don't line up between dataset.csv and dataset_{n}m.csv"

    X = np.stack([dfn[cols].to_numpy() for cols in steps], axis=1)  # (rows, n steps, 14 channels)
    mean, std = X[trainn].mean(axis=0), X[trainn].std(axis=0)
    std[std == 0] = 1.0
    X_t = torch.tensor((X - mean) / std, dtype=torch.float32)

    model = train_model(X_t, trainn, y_t=torch.tensor(yn, dtype=torch.float32))
    with torch.no_grad():
        pred_val = model(X_t[valn]).numpy()
        pred_test = model(X_t[testn]).numpy()
    return mae(pred_val, valn, yn), pred_test


for n in (3, 4):
    results[f"tuik_only_{n}m"] = (n, *run_lookback(n))

# results table: validation MAE, test MAE and test MSE
y_test = y[test]
rows = [(f"LSTM [{name}]", window, val_mae, pred) for name, (window, val_mae, pred) in results.items()]
rows += [("Naive (last month)", 1, np.nan, last_month), ("Mean of last 2 months", 2, np.nan, mean_2_months)]
table = []
for model_name, window, val_mae, pred in rows:
    table.append({
        "model": model_name,
        "window_months": window,
        "val_mae": round(val_mae, 4),
        "test_mae": round(np.abs(pred - y_test).mean(), 4),
        "test_mse": round(np.square(pred - y_test).mean(), 4),
    })
table = pd.DataFrame(table)
table.to_csv("LSTM/results.csv", index=False)

md = ["| Model | Window (months) | Val MAE (pp) | Test MAE (pp) | Test MSE (pp²) |",
      "|---|---:|---:|---:|---:|"]
for r in table.itertuples():
    val_str = "—" if np.isnan(r.val_mae) else f"{r.val_mae:.4f}"
    md.append(f"| {r.model} | {r.window_months} | {val_str} | {r.test_mae:.4f} | {r.test_mse:.4f} |")
with open("LSTM/results.md", "w", encoding="utf-8") as f:
    f.write("# LSTM results (test 2025-01 to 2026-10, 22 months)\n\n" + "\n".join(md) + "\n")


months = df["month"][test]
plots = {
    2: [("tuik_only", "#e6194b"), ("tuik_web", "#9b30d9")],
    3: [("tuik_only_3m", "#e6194b")],
    4: [("tuik_only_4m", "#e6194b")],
}
for window, models in plots.items():
    plt.figure(figsize=(9, 4))
    plt.plot(months, y_test, color="#000000", marker="o", linewidth=2, label="Actual")
    for name, color in models:
        plt.plot(months, results[name][2], color=color, marker="o", linewidth=2, label=f"LSTM [{name}]")
    plt.plot(months, last_month, color="#00a6b4", linestyle="--", linewidth=2, label="Naive (last month)")
    plt.title(f"Test period: actual vs predicted monthly CPI change ({window}-month window)")
    plt.ylabel("Monthly CPI change (%)")
    plt.xticks(rotation=45)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"LSTM/test_predictions_{window}m.png", dpi=150)

#  short summary in the terminal
print("Test MAE (2025-01 to 2026-10, 22 months):")
for r in table.itertuples():
    print(f"  {r.model:<22} {r.test_mae:.4f}")
