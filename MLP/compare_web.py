"""Evaluate paired MLPs with and without web features on three lookback windows."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from mlp import (DATA_FILES, MODEL_DIR, VARIANTS, base_forecast, fit_ensemble,
                 load_data, make_inputs, standardize)

WEB_SERIES = ['01', '03', '04', '05', '13']  # same complete-lag categories as LSTM
WALK_START = '2026-05'  # first forecast after a non-housing web category enters training


def load_web(window, dates):
    df = pd.read_csv(MODEL_DIR.parent / 'data' / DATA_FILES[window]).sort_values('month')
    assert pd.PeriodIndex(df.month, freq='M').equals(dates)
    cols = [f'web_{s}_change_{lag}m_before'
            for lag in range(window, 0, -1) for s in WEB_SERIES]
    return df[cols].to_numpy(dtype=float)


def web_inputs(web, train):
    present = np.isfinite(web)
    values = np.where(present, web, 0.0)
    flat = np.stack([values, present.astype(float)], axis=2).reshape(len(web), -1)
    return torch.tensor(standardize(flat, flat[train]), dtype=torch.float32)


def score(actual, pred):
    error = pred - actual
    return dict(test_mae=np.abs(error).mean(), test_mse=np.square(error).mean(),
                test_mape=100 * np.mean(np.abs(error / actual)))


def paired_predictions(dates, prices, actual, web, train, test, variant):
    features, calendar, epochs = VARIANTS[variant]
    x = make_inputs(prices, train, features)
    base = base_forecast(prices, dates.month, train, actual[train], calendar)
    x_web = torch.cat([x, web_inputs(web, train)], dim=1)
    no_web = fit_ensemble(x, base, train, test, actual[train], [epochs])[epochs]
    with_web = fit_ensemble(x_web, base, train, test, actual[train], [epochs],
                            official_width=x.shape[1])[epochs]
    return no_web, with_web


def evaluate():
    rows, predictions = [], []
    for window in DATA_FILES:
        dates, prices, actual = load_data(window)
        web = load_web(window, dates)
        train = dates.year <= 2022
        fixed_test = dates.year >= 2025
        walk_test = dates >= pd.Period(WALK_START, freq='M')
        assert not np.isfinite(web[dates.year <= 2024]).any()
        assert np.all(actual[fixed_test] > 0)  # MAPE is defined on these dates
        for variant in VARIANTS:
            _, calendar, epochs = VARIANTS[variant]
            fixed_pair = paired_predictions(dates, prices, actual, web, train, fixed_test, variant)
            # No web feature has training support; paired predictions should coincide.
            np.testing.assert_allclose(fixed_pair[0], fixed_pair[1], atol=2e-6, rtol=0)
            walk_pair = [[], []]
            walk_counts, walk_cells, walk_train_sizes = [], [], []
            for date in dates[walk_test]:
                earlier = dates < date
                target = dates == date
                assert earlier.sum() > 0 and not np.any(earlier & target)
                pair = paired_predictions(dates, prices, actual, web, earlier, target, variant)
                for i, pred in enumerate(pair):
                    walk_pair[i].append(float(pred[0]))
                walk_counts.append(int(np.isfinite(web[earlier]).any(axis=1).sum()))
                walk_cells.append(int(np.isfinite(web[earlier]).sum()))
                walk_train_sizes.append(int(earlier.sum()))
            for protocol, test, pair, counts, cells, sizes in [
                ('fixed_split', fixed_test, fixed_pair, [0] * fixed_test.sum(),
                 [0] * fixed_test.sum(), [int(train.sum())] * fixed_test.sum()),
                ('walk_forward', walk_test, walk_pair, walk_counts, walk_cells, walk_train_sizes),
            ]:
                for include_web, pred in zip([False, True], pair):
                    pred = np.asarray(pred)
                    label = 'MLP [' + ('tuik_web' if include_web else 'tuik_only')
                    label += ('_calendar]' if calendar else ']')
                    rows.append(dict(model=label, window_months=window, **score(actual[test], pred),
                                     protocol=protocol, include_web=include_web, calendar=calendar,
                                     epochs=epochs, seeds=5, test_start=str(dates[test][0]),
                                     test_end=str(dates[test][-1]), n_test=int(test.sum()),
                                     train_end='2022-12' if protocol == 'fixed_split' else 'month_before_target',
                                     train_n_min=min(sizes), train_n_max=max(sizes),
                                     train_web_rows_min=min(counts), train_web_rows_max=max(counts),
                                     train_web_cells_min=min(cells), train_web_cells_max=max(cells)))
                    for date, y, p, count, n_cells, size, w in zip(dates[test], actual[test], pred, counts, cells, sizes, web[test]):
                        predictions.append(dict(protocol=protocol, model=label, window_months=window,
                                                include_web=include_web, calendar=calendar, month=str(date),
                                                actual=y, prediction=p, error=p-y, absolute_error=abs(p-y),
                                                train_rows=size, train_web_rows=count, train_web_cells=n_cells,
                                                test_web_cells=int(np.isfinite(w).sum())))
    results = pd.DataFrame(rows).sort_values(['protocol', 'calendar', 'window_months', 'include_web'])
    pred_df = pd.DataFrame(predictions).sort_values(['protocol', 'calendar', 'window_months', 'include_web', 'month'])
    return results, pred_df


def write_tables(results, predictions):
    fixed = results[results.protocol == 'fixed_split']
    fixed[['model', 'window_months', 'test_mae', 'test_mse', 'test_mape']].to_csv(
        MODEL_DIR / 'results.csv', index=False, float_format='%.4f')
    results.to_csv(MODEL_DIR / 'all_results.csv', index=False, float_format='%.4f')
    predictions.to_csv(MODEL_DIR / 'all_predictions.csv', index=False, float_format='%.8f')
    md = ['# MLP results', '',
          'MAE is in percentage points (pp), MSE in pp², MAPE in %. Lower is better.', '',
          'The fixed-split results use the same train and test dates as the existing MLP and CNN. ',
          'There are no observed web inputs in the training or validation years, so the zero-initialized ',
          'web weights stay zero. The fixed-split pairs are identical to numerical precision.', '']
    for protocol, title in [('fixed_split', 'Fixed split: 2025-01 to 2026-10 (22 months)'),
                            ('walk_forward', 'Exploratory walk-forward: 2026-05 to 2026-10 (6 months)')]:
        md.extend([f'## {title}', '',
                   '| Variant | Window | Web | MAE | MSE | MAPE |',
                   '|---|---:|---|---:|---:|---:|'])
        for r in results[results.protocol == protocol].itertuples():
            md.append(f"| {'Prices + calendar' if r.calendar else 'Prices only'} | {r.window_months} | "
                      f"{'Yes' if r.include_web else 'No'} | {r.test_mae:.4f} | {r.test_mse:.4f} | {r.test_mape:.4f} |")
        md.append('')
    md.extend(['The walk-forward models are refitted before each forecast using only earlier target months. ',
               'Both members of each pair use the same training dates and fixed hyperparameters. ',
               'The six-month walk-forward results are exploratory and must not be compared directly ',
               'with the 22-month fixed-split benchmark. Web availability is sparse; no reliable ',
               'conclusion about the incremental value of web data can be drawn.', ''])
    (MODEL_DIR / 'results.md').write_text('\n'.join(md), encoding='utf-8')


def plot_results(results, predictions):
    # One metrics figure per protocol. All values are calculated from ensemble predictions.
    for protocol, filename, title in [
        ('fixed_split', 'web_comparison_mae.png', 'Test MAE by lookback window (2025-01 to 2026-10)'),
        ('walk_forward', 'walk_forward_mae.png', 'Exploratory walk-forward: test MAE (6 months)'),
    ]:
        subset = results[results.protocol == protocol]
        fig, ax = plt.subplots(figsize=(9, 4.6))
        positions = np.arange(3)
        width = 0.18
        for i, (calendar, include_web, color, label) in enumerate([
            (False, False, '#2675b5', 'Prices only · no web'),
            (False, True, '#8ebde0', 'Prices only · web'),
            (True, False, '#11826b', 'Prices + calendar · no web'),
            (True, True, '#8ac7b8', 'Prices + calendar · web'),
        ]):
            values = subset[(subset.calendar == calendar) & (subset.include_web == include_web)].sort_values('window_months').test_mae
            bars = ax.bar(positions + (i - 1.5) * width, values, width=width, color=color, label=label)
            ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=8)
        ax.set(xticks=positions, xticklabels=['2 months', '3 months', '4 months'], ylabel='MAE (percentage points)', title=title)
        ax.set_ylim(0, subset.test_mae.max() * 1.3)
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
        ax.legend(ncol=2, fontsize=9, loc='upper center')
        if protocol == 'fixed_split':
            fig.text(.5, .012, 'No observed web inputs in the training period.', ha='center', fontsize=9)
        fig.tight_layout(rect=[0, .045, 1, 1] if protocol == 'fixed_split' else None)
        fig.savefig(MODEL_DIR / filename, dpi=150)
        plt.close(fig)
    # Fixed-split predictions coincide for each with/without-web pair.
    # Plot each pair once, with the naive baseline used by CNN and LSTM.
    for window in DATA_FILES:
        part = predictions[(predictions.protocol == 'fixed_split') &
                           (predictions.window_months == window)]
        actual = part[~part.calendar & ~part.include_web]
        dates, prices, _ = load_data(window)
        last_month = prices[dates.year >= 2025, -1, 0]
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.plot(actual.month, actual.actual, 'o-', color='#141414', linewidth=2, label='Actual')
        for calendar, color, name in [(False, '#2675b5', 'MLP (prices only)'),
                                      (True, '#11826b', 'MLP (prices + calendar)')]:
            d = part[(part.calendar == calendar) & ~part.include_web]
            ax.plot(d.month, d.prediction, 'o-', color=color, linewidth=2,
                    label=f'{name}, both web settings')
        ax.plot(actual.month, last_month, '--', color='#eb6834', linewidth=1.8,
                label='Naive (last month)')
        ax.set(title=f'Test period: actual vs predicted CPI change ({window}-month window)',
               ylabel='Monthly CPI change (%)')
        ax.tick_params(axis='x', labelrotation=45, labelsize=8)
        ax.grid(alpha=.3)
        ax.legend(ncol=2, fontsize=8)
        fig.text(.5, .012, 'With and without web predictions coincide; no web data in training.',
                 ha='center', fontsize=9)
        fig.tight_layout(rect=[0, .045, 1, 1])
        fig.savefig(MODEL_DIR / f'web_comparison_{window}m.png', dpi=150)
        plt.close(fig)


if __name__ == '__main__':
    torch.set_num_threads(1)
    results, predictions = evaluate()
    write_tables(results, predictions)
    plot_results(results, predictions)
    print(results[['protocol', 'model', 'window_months', 'test_mae', 'test_mse', 'test_mape']].to_string(index=False, float_format='%.4f'))
