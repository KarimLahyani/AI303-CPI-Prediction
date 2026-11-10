"""Sanity check: our headline monthly % change vs the rates TÜİK publishes (rounded to 2 dp).

Compares data/monthly_panel.csv tuik_cpi_change with the 'Monthly rate of change (%)' block of
  data/raw/tuik/cpi_index_and_rates_2025base.xls  (2005-2026, new series)
  data/raw/tuik/cpi_index_and_rates_2003base.xls  (2005-2025, old 2003=100 series)
Usage: python scripts/check_against_tuik.py
"""
import pandas as pd


def published_monthly(path):
    d = pd.read_excel(path, header=None)
    label = (d[0].astype(str) + d[1].astype(str)).str.contains("Monthly rate of change")
    start = d.index[label][0] + 1
    rows = []
    for _, r in d.iloc[start:].iterrows():
        if not str(r[0]).strip().isdigit():
            if rows:
                break
            continue  # month-name header rows between label and data
        for m in range(12):
            if pd.notna(r[m + 1]):
                rows.append((pd.Period(f"{int(r[0])}-{m + 1:02d}", "M"), float(r[m + 1])))
    return pd.Series(dict(rows))


ours = pd.read_csv("data/monthly_panel.csv", index_col="month")["tuik_cpi_change"]
ours.index = pd.PeriodIndex(ours.index, freq="M")
for name in ["2025base", "2003base"]:
    pub = published_monthly(f"data/raw/tuik/cpi_index_and_rates_{name}.xls")
    diff = (ours.reindex(pub.index) - pub).abs().dropna()
    print(f"{name}: {len(diff)} months compared, max |diff| = {diff.max():.3f} pp, "
          f"months with |diff| > 0.01 pp: {int((diff > 0.01).sum())}")
