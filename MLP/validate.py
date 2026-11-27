"""Compare the shortlisted feature sets and epoch counts using only pre-2025 data."""
import numpy as np
import pandas as pd
import torch

from mlp import base_forecast, fit_ensemble, load_data, make_inputs


def main():
    dates, prices, actual = load_data(2, end_month='2024-12')
    checkpoints = [20, 50, 100, 150]
    rows = []
    for start in [2019, 2021, 2023]:
        train = dates.year < start
        val = (dates.year >= start) & (dates.year < start + 2)
        for features in ['compact', 'quartiles', 'pca']:
            x = make_inputs(prices, train, features)
            for calendar in [False, True]:
                base = base_forecast(prices, dates.month, train, actual[train], calendar)
                preds = fit_ensemble(x, base, train, val, actual[train], checkpoints)
                for epoch, pred in preds.items():
                    mae = np.abs(pred - actual[val]).mean()
                    rows.append((start, calendar, features, epoch, mae))
    scores = pd.DataFrame(rows, columns=['start', 'calendar', 'features', 'epochs', 'mae'])
    table = scores.pivot(index=['calendar', 'features', 'epochs'], columns='start', values='mae')
    table['mean'] = table.mean(axis=1)
    print(table.reset_index().sort_values(['calendar', 'mean']).to_string(index=False, float_format='%.4f'))


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
