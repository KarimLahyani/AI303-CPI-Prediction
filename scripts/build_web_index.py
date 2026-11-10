"""Monthly web price indices per COICOP category from the group repo's daily scrapes.

Input : the InflationResearchStudy repo, either the downloaded ZIP or an extracted folder
        (only InflationItems/Datas/<category>/<store>/*_YYYY-MM-DD.csv is used).
Output: data/web_monthly.csv        (month, category, change, stores_used, chained_index)
        data/web_store_monthly.csv  (month, category, store, change)
        change = % price change vs the previous month

Method (simple, documented in README):
  1. Per store and month: average price of each product_name over the days it was seen.
     A store-month counts only if the store has >= MIN_DAYS daily files that month.
  2. Store month-over-month change: geometric mean of price ratios for products present in
     both months (matched sample, Jevons), ratios outside [0.5, 2] dropped as outliers.
     Needs >= MIN_MATCHED matched products.
  3. Category change: median across stores (equal store weights, robust to one bad store).
  4. Category index = chained monthly changes, first available month = 100.
The current (incomplete) month is excluded.

Usage: python scripts/build_web_index.py <repo.zip | repo_folder> [--out data/web_monthly.csv]
"""
import argparse, io, re, zipfile
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

MIN_DAYS = 5
MIN_MATCHED = 3
RATIO_BOUNDS = (0.5, 2.0)
DATE_RX = re.compile(r"(\d{4}-\d{2}-\d{2})\.csv$")


def list_files(src):
    """Yield (category, store, day, opener) for every daily CSV."""
    src = Path(src)
    if src.suffix == ".zip":
        z = zipfile.ZipFile(src)
        names = z.namelist()
        opener = lambda n: io.BytesIO(z.read(n))
    else:
        names = [str(p.relative_to(src.parent)).replace("\\", "/") for p in src.rglob("*.csv")]
        opener = lambda n: open(src.parent / n, "rb")
    for n in names:
        parts = n.split("/")
        if len(parts) < 6 or parts[1:3] != ["InflationItems", "Datas"]:
            continue
        m = DATE_RX.search(parts[-1])
        if not m:
            continue
        cat, store = parts[3], "/".join(parts[4:-1])
        yield cat, store, m.group(1), (lambda n=n: opener(n))


def parse_price(s):
    """'1.234,56 TL' / '1234.56' / 1234.56 -> float; NaN if unparsable."""
    s = s.astype(str).str.replace(r"[^\d,.]", "", regex=True)
    tr = s.str.contains(",") & (s.str.rfind(",") > s.str.rfind("."))  # Turkish decimal comma
    s = s.where(~tr, s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False))
    s = s.str.replace(",", "", regex=False)
    return pd.to_numeric(s, errors="coerce")


def read_day(opener):
    try:
        df = pd.read_csv(opener(), encoding="utf-8-sig", usecols=["product_name", "price"],
                         dtype=str, on_bad_lines="skip")
    except Exception:
        return None
    df["price"] = parse_price(df["price"])
    df = df.dropna()
    return df[df["price"] > 0]


def store_monthly_prices(files):
    """files: list of (day, opener) for one store -> {month: Series(product -> mean price)}."""
    by_month = defaultdict(list)
    for day, opener in files:
        by_month[day[:7]].append(opener)
    out = {}
    for month, openers in by_month.items():
        if len(openers) < MIN_DAYS:
            continue
        frames = [d for d in (read_day(o) for o in openers) if d is not None and len(d)]
        if frames:
            out[month] = pd.concat(frames).groupby("product_name")["price"].mean()
    return out


def jevons_change(prev, cur):
    both = prev.index.intersection(cur.index)
    r = (cur[both] / prev[both]).to_numpy()
    r = r[(r >= RATIO_BOUNDS[0]) & (r <= RATIO_BOUNDS[1])]
    if len(r) < MIN_MATCHED:
        return np.nan
    return float(np.exp(np.log(r).mean()) - 1) * 100


def next_month(m):
    y, mo = map(int, m.split("-"))
    return f"{y + mo // 12}-{mo % 12 + 1:02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--out", default="data/web_monthly.csv")
    ap.add_argument("--only", help="comma-separated category folders, e.g. 01_Food,03_Clothing")
    a = ap.parse_args()
    only = set(a.only.split(",")) if a.only else None

    current = date.today().strftime("%Y-%m")
    stores = defaultdict(list)
    for cat, store, day, opener in list_files(a.src):
        if day[:7] < current and (only is None or cat in only):
            stores[(cat, store)].append((day, opener))

    rows = []  # (category, store, month, mom_pct)
    for (cat, store), files in sorted(stores.items()):
        prices = store_monthly_prices(files)
        for m in sorted(prices):
            nm = next_month(m)
            if nm in prices:
                rows.append((cat, store, nm, jevons_change(prices[m], prices[nm])))
        print(f"{cat}/{store}: {len(prices)} months")

    st = pd.DataFrame(rows, columns=["category", "store", "month", "change"]).dropna()
    cat = (st.groupby(["category", "month"])["change"]
             .agg(change="median", stores_used="count").reset_index())
    cat["chained_index"] = cat.groupby("category")["change"].transform(
        lambda x: 100 * (1 + x / 100).cumprod())
    cat = cat[["month", "category", "change", "stores_used", "chained_index"]]
    st = st[["month", "category", "store", "change"]]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cat.round(4).to_csv(a.out, index=False)
    st.round(4).to_csv(Path(a.out).with_name("web_store_monthly.csv"), index=False)
    print(f"wrote {a.out}: {len(cat)} rows")


if __name__ == "__main__":
    main()
