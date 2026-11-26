"""Build the monthly panel and the 2/3/4-previous-months datasets.

Inputs
  data/raw/tuik/cpi_by_expenditure_groups_2025base.xls  (TÜİK, sheet 'Düzey 2': CPI + 13 COICOP-2018 groups, 2005-01 onward)
  data/web_monthly.csv                                   (from build_web_index.py)
Outputs
  data/monthly_panel.csv  one row per month: TÜİK index levels, % changes, web % changes
  data/dataset.csv        one row per target month: target_tuik_cpi_change = headline CPI % change that month,
                          inputs = every % change one and two months before
  data/dataset_3m.csv     same, inputs = every % change 1..3 months before
  data/dataset_4m.csv     same, inputs = every % change 1..4 months before

All "change" values are % change vs the previous month (1.84 = +1.84 %).
Usage: python scripts/build_dataset.py
"""
import numpy as np
import pandas as pd

RAW = "data/raw/tuik/cpi_by_expenditure_groups_2025base.xls"
WEB = "data/web_monthly.csv"
MIN_STORES = 3          # web month built from fewer stores -> NaN (too noisy)
# window length -> output file; 2 = professor's spec (predict a month from the two months before it)
WINDOWS = {2: "data/dataset.csv", 3: "data/dataset_3m.csv", 4: "data/dataset_4m.csv"}
MONTHS_EN = ["January", "February", "March", "April", "May", "June", "July",
             "August", "September", "October", "November", "December"]
# COICOP-2018 main group codes (same codes as the repo's category folders); "0" = headline CPI
CODES = ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12", "13"]
GROUPS = {"0": "cpi", **{c: c for c in CODES}}


def read_tuik():
    d = pd.read_excel(RAW, sheet_name="Düzey 2", header=None)
    names = ["tuik_" + GROUPS[str(c).strip()] for c in d.iloc[4, 3:]]
    body = d[pd.to_numeric(d[0], errors="coerce").notna() & d[2].isin(MONTHS_EN)]
    month = pd.PeriodIndex([pd.Period(f"{int(y)}-{MONTHS_EN.index(m) + 1:02d}", "M")
                            for y, m in zip(body[0], body[2])])
    level = body.iloc[:, 3:].apply(pd.to_numeric, errors="coerce")
    level.columns, level.index = names, month
    level = level.dropna(how="all")
    change = level.pct_change() * 100
    # pairs per variable: tuik_cpi_index, tuik_cpi_change, tuik_01_index, tuik_01_change, ...
    out = pd.concat([level.add_suffix("_index"), change.add_suffix("_change")], axis=1)
    return out[[f"{n}_{k}" for n in names for k in ("index", "change")]]


def read_web():
    w = pd.read_csv(WEB)
    w.loc[w["stores_used"] < MIN_STORES, "change"] = np.nan
    w["col"] = "web_" + w["category"].str[:2] + "_change"   # 01_Food -> web_01_change
    p = w.pivot(index="month", columns="col", values="change")
    p.index = pd.PeriodIndex(p.index, freq="M")
    order = [f"web_{c}_change" for c in CODES]
    return p[[c for c in order if c in p.columns]]


def main():
    panel = read_tuik().join(read_web(), how="left")
    panel.index.name = "month"
    panel.round(4).to_csv("data/monthly_panel.csv")

    inputs = [c for c in panel.columns if c.endswith("_change")]
    print(f"panel {panel.index.min()}..{panel.index.max()} ({len(panel)} months)")
    for n, path in WINDOWS.items():
        ds = build_window(panel, inputs, n)
        ds.round(4).to_csv(path)
        print(f"{path}: {len(ds)} rows ({ds.index.min()}..{ds.index.max()}) x {ds.shape[1] - 1} inputs")


def build_window(panel, inputs, n):
    months_before = range(1, n + 1)
    ds = pd.DataFrame({"target_tuik_cpi_change": panel["tuik_cpi_change"]})
    for col in inputs:                       # each variable's n previous months side by side
        for k in months_before:
            ds[f"{col}_{k}m_before"] = panel[col].shift(k)
    ds = ds.dropna(subset=["target_tuik_cpi_change"] +
                   [f"tuik_cpi_change_{k}m_before" for k in months_before])
    ds = ds.dropna(axis=1, how="all")        # web columns with no month >= MIN_STORES
    ds.index.name = "month"
    return ds

if __name__ == "__main__":
    main()
