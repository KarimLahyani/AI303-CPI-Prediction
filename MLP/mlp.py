import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn


MODEL_DIR = Path(__file__).resolve().parent
DATA_FILES = {2: 'dataset.csv', 3: 'dataset_3m.csv', 4: 'dataset_4m.csv'}
# Chosen on the expanding validation folds in validate.py, using the two-month window.
VARIANTS = {'prices_only': ('compact', False, 20), 'prices_calendar': ('pca', True, 50)}


def load_data(window, end_month=None):
    df = pd.read_csv(MODEL_DIR.parent / 'data' / DATA_FILES[window]).sort_values('month')
    if end_month is not None:
        df = df.loc[df['month'] <= end_month]
    dates = pd.PeriodIndex(df['month'], freq='M')
    series = ['cpi'] + [f'{i:02d}' for i in range(1, 14)]
    prices = np.stack([df[[f'tuik_{s}_change_{lag}m_before' for s in series]].to_numpy()
                       for lag in range(window, 0, -1)], axis=1)
    actual = df['target_tuik_cpi_change'].to_numpy()
    if not (np.isfinite(prices).all() and np.isfinite(actual).all()):
        raise ValueError('Missing or non-finite TÜİK data')
    if not dates.equals(pd.period_range(dates[0], dates[-1], freq='M')):
        raise ValueError('Expected one row per consecutive month')
    return dates, prices, actual


def standardize(x, history):
    mean, std = history.mean(axis=0), history.std(axis=0)
    return np.clip((x - mean) / np.where(std > 0, std, 1), -5, 5)


def make_inputs(prices, train, features):
    groups = prices[:, :, 1:]
    median = np.median(groups, axis=2)
    if features == 'quartiles':
        quartiles = np.quantile(groups, [0.25, 0.5, 0.75], axis=2).transpose(1, 2, 0)
        values = np.concatenate([prices[:, :, :1], quartiles], axis=2)
    else:
        spread = np.median(np.abs(groups - median[:, :, None]), axis=2)
        values = np.stack([prices[:, :, 0], median, spread], axis=2)
        if features == 'pca':
            # Two principal components retain information about which groups moved together.
            z = standardize(groups, groups[train].reshape(-1, groups.shape[-1]))
            center = z[train].reshape(-1, groups.shape[-1]).mean(axis=0)
            _, _, vt = np.linalg.svd((z[train] - center).reshape(-1, groups.shape[-1]), full_matrices=False)
            directions = vt[:2].copy()
            # Make the sign of each component reproducible across SVD implementations.
            largest = np.abs(directions).argmax(axis=1)
            directions *= np.sign(directions[np.arange(2), largest])[:, None]
            components = (z - center) @ directions.T
            values = np.concatenate([values, components], axis=2)
    flat = values.reshape(len(values), -1)
    return torch.tensor(standardize(flat, flat[train]), dtype=torch.float32)


def base_forecast(prices, months, train, y_train, calendar):
    # For each lag, take the median across 13 groups. Average the two most recent lags.
    base = np.median(prices[:, -2:, 1:], axis=2).mean(axis=1)
    if calendar:
        residual = y_train - base[train]
        monthly_offset = np.array([np.median(residual[months[train] == m]) for m in range(1, 13)])
        base = base + monthly_offset[months - 1]
    return base


def fit_ensemble(x, base, train, forecast, y_train, checkpoints, official_width=None):
    x_train, x_forecast = x[train], x[forecast]
    b_train = torch.tensor(base[train], dtype=torch.float32)
    b_forecast = torch.tensor(base[forecast], dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)
    predictions = {epoch: [] for epoch in checkpoints}
    loss_fn = nn.SmoothL1Loss(beta=0.5)
    for seed in range(5):
        torch.manual_seed(seed)
        width = x.shape[1] if official_width is None else official_width
        model = nn.Sequential(nn.Linear(width, 12), nn.Tanh(), nn.Linear(12, 1))
        if width < x.shape[1]:
            # Pair the official-feature initialization with the no-web model.
            # Unobserved web features must not acquire arbitrary test-time effects.
            first = nn.Linear(x.shape[1], 12)
            with torch.no_grad():
                first.weight.zero_()
                first.weight[:, :width].copy_(model[0].weight)
                first.bias.copy_(model[0].bias)
            model[0] = first
        nn.init.zeros_(model[-1].weight)
        nn.init.zeros_(model[-1].bias)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.01)
        for epoch in range(1, max(checkpoints) + 1):
            optimizer.zero_grad()
            loss = loss_fn(b_train + model(x_train).squeeze(1), y_train)
            loss.backward()
            optimizer.step()
            if epoch in predictions:
                with torch.no_grad():
                    predictions[epoch].append((b_forecast + model(x_forecast).squeeze(1)).numpy())
    return {epoch: np.mean(values, axis=0) for epoch, values in predictions.items()}


def run(window):
    dates, prices, actual = load_data(window)
    train = dates.year <= 2022
    test = dates.year >= 2025
    output = pd.DataFrame({'month': dates[test].astype(str), 'actual': actual[test],
                           'last_month': prices[test, -1, 0], 'mean_last_two': prices[test, -2:, 0].mean(axis=1)})
    for name, (features, calendar, epochs) in VARIANTS.items():
        x = make_inputs(prices, train, features)
        base = base_forecast(prices, dates.month, train, actual[train], calendar)
        output[f'base_{name}'] = base[test]
        output[name] = fit_ensemble(x, base, train, test, actual[train], [epochs])[epochs]

    for name in output.columns[2:]:
        error = (output[name] - output['actual']).to_numpy()
        print(f'{name:22s}  MAE {np.abs(error).mean():.4f} pp  MSE {(error ** 2).mean():.4f}')
    output.to_csv(MODEL_DIR / f'test_predictions_{window}m.csv', index=False, float_format='%.8f')

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(output.month, output.actual, 'o-', color='#141414', label='Actual', linewidth=2)
    ax.plot(output.month, output.prices_only, 'o-', color='#2675b5', label='MLP · prices only')
    ax.plot(output.month, output.prices_calendar, 'o-', color='#11826b', label='MLP · prices + calendar')
    ax.plot(output.month, output.mean_last_two, '--', color='#9a5829', label='Mean of last 2 months')
    ax.set(title=f'Monthly CPI change ({window}-month window)', ylabel='Monthly change (%)')
    ax.tick_params(axis='x', labelrotation=45)
    ax.grid(alpha=0.22)
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(MODEL_DIR / f'test_predictions_{window}m.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Predict monthly CPI change with a residual MLP.')
    parser.add_argument('months', type=int, nargs='?', choices=DATA_FILES, default=2)
    torch.set_num_threads(1)
    run(parser.parse_args().months)
