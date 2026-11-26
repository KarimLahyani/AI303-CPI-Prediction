# AI 303 – Monthly CPI prediction (Group 2): data

**Task (from the professor):** predict next month's Turkish headline CPI inflation (TÜİK, monthly % change) from the **two previous months**, using TÜİK data and the group's web-scraped prices ([InflationResearchStudy](https://github.com/urazkagangunes/InflationResearchStudy), private). The goal is to explore architectures (MLP, LSTM, CNN) on a new dataset, not to get robust forecasts.

This repo covers the **data part**: ready-to-use CSVs and the scripts that rebuild them.

## Files

| File | What it is |
|---|---|
| `data/dataset.csv` | **Use this for modelling.** One row per month being predicted (2005-04 … 2026-10, 259 rows). |
| `data/dataset_3m.csv` | Same as `dataset.csv` but inputs from the **3** previous months (`_1m_before` … `_3m_before`). 2005-05 … 2026-10, 258 rows. |
| `data/dataset_4m.csv` | Same, inputs from the **4** previous months (`_1m_before` … `_4m_before`). 2005-06 … 2026-10, 257 rows. |
| `data/monthly_panel.csv` | One row per calendar month (2005-01 … 2026-10), nothing shifted. Use it if you want a different window length. |
| `data/web_monthly.csv` | Web price change per category and month. |
| `data/web_store_monthly.csv` | Same, per store (before taking the median across stores). |
| `data/raw/tuik/` | Original TÜİK tables (downloaded 2026-11-10 from veriportali.tuik.gov.tr). |
| `scripts/` | Code that builds everything above (see *Rebuild*). |

## How to read the column names

**`change` always means: % change compared with the previous month** (1.84 = prices +1.84 % vs last month).

| Part of the name | Meaning |
|---|---|
| `tuik_` | Official TÜİK data |
| `web_` | Computed from the group's scraped prices (same groups as TÜİK) |
| `cpi` | Headline CPI (TÜFE), all items |
| `01` … `13` | Main expenditure group (table below) |
| `_index` | Price level, base 2025 = 100 (2025 average = 100) |
| `_change` | % change vs the previous month |
| `_1m_before` … `_4m_before` | Value from 1, 2, 3 or 4 months before the row's month (`dataset.csv` has 1–2, `dataset_3m.csv` 1–3, `dataset_4m.csv` 1–4) |
| `target_tuik_cpi_change` | What we predict: headline CPI % change in the row's month |

Example: in the row `2026-10`, `tuik_01_change_2m_before` = TÜİK food price change in August 2026.

**Groups** (TÜİK's COICOP 2018 main groups; the number is also the repo's category folder number, e.g. `01_Food`):

| Code | Group | Code | Group |
|---|---|---|---|
| 01 | Food & non-alcoholic beverages | 08 | Information & communication |
| 02 | Alcoholic beverages & tobacco | 09 | Recreation, sport & culture |
| 03 | Clothing & footwear | 10 | Education services |
| 04 | Housing, water, electricity, gas & other fuels | 11 | Restaurants & accommodation services |
| 05 | Furnishings, household equipment & maintenance | 12 | Insurance & financial services |
| 06 | Health | 13 | Personal care, social protection & misc. |
| 07 | Transport | | |

**Column order.** `dataset.csv`: `month`, `target_tuik_cpi_change`, then each input with its two months side by side (`…_1m_before`, `…_2m_before`) in the order TÜİK CPI → TÜİK 01→13 → web groups. `monthly_panel.csv`: `month`, then `_index` and `_change` pairs (TÜİK CPI, 01→13), then web groups.
For an LSTM with 2 time steps: take the `_2m_before` columns as step 1 and the `_1m_before` columns as step 2. They come in the same order, except that `web_08` and `web_11` only have a `_1m_before` column (their only valid month is Sep 2026), so drop those two, or all web columns, first. The 3- and 4-month files work the same way (`_3m_before`/`_4m_before` = earliest step), with the same `web_08`/`web_11` caveat.

**Web files.** `web_monthly.csv`: `month`, `category` (repo folder name), `change` (median across stores), `stores_used` (how many stores contributed; < 3 = unreliable), `chained_index` (changes multiplied up from 100, for plotting only). `web_store_monthly.csv`: `month`, `category`, `store`, `change` for a single store.

## Sources and method

**TÜİK.** TÜİK switched CPI to a new base (2025=100, COICOP 2018) in January 2026 and recalculated the whole history back to 2005. So there's no break to fix: the 2025=100 table "Consumer price index by expenditure groups" (sheet *Düzey 2*) gives one consistent series for headline CPI and the 13 groups from 2005-01. Monthly % changes come from the index levels.
*Check:* `scripts/check_against_tuik.py` compares our headline monthly changes with the rates TÜİK publishes. Max difference is 0.005 pp (rounding) against both the new series (261 months) and the old 2003=100 series (251 months, 2005–2025).

**Web data** (`scripts/build_web_index.py`, reads the repo ZIP directly):
1. For each store and month, average each product's price over the days it was scraped. A store-month counts only if there are ≥ 5 daily files.
2. A store's monthly change is the geometric mean of price ratios for products present in both months (matched-sample Jevons). Ratios outside [0.5, 2] are dropped as outliers, and at least 3 matched products are required.
3. A category's change is the median across stores (equal store weights).
4. In the dataset, a web value is set to empty (NaN) when fewer than **3 stores** contributed. Web categories with no such month at all are dropped.

## Limitations (read before modelling)

- **Web data is very short.** Food starts in Feb 2026, most other categories between Mar and Oct 2026, and only Housing (utility tariffs) goes back to Jan 2025. June–August 2026 has only 1–2 stores in most categories, so those months are NaN. In `dataset.csv` the web columns are mostly NaN: e.g. `web_01_change_1m_before` has only 4 non-empty rows. They cannot be used to train on 2005–2024. Options: (a) train on TÜİK features only and use the web features only for an illustrative comparison on 2026; (b) fill NaN with 0 and add a mask column; (c) skip them.
- **Housing web index** is mostly 0 %, because utility tariffs change in steps and the median across utilities is usually 0.
- Web indices come from a non-representative sample of online stores with equal store weights. They are not TÜİK's methodology.
- 2022 has extreme values (up to +13.6 % in a month). Consider scaling the inputs, or check how much these months affect the training loss.
- The target is noisy at this horizon. For reference, on 2025-01 … 2026-10 (22 months): predicting "same as last month" gives MAE 1.24 pp, and "mean of the last two months" gives MAE 1.17 pp. A model should at least beat these baselines.
- Use a **time-ordered split** (no shuffling), e.g. train ≤ 2022, validation 2023–2024, test 2025–2026. This is a suggestion, not decided by the group.

## Rebuild

```bash
pip install -r requirements.txt
# 1) web indices (needs the InflationResearchStudy ZIP from GitHub: Code → Download ZIP)
python scripts/build_web_index.py path/to/InflationResearchStudy-master.zip
# 2) panel + datasets (inputs from the 2, 3 and 4 previous months)
python scripts/build_dataset.py
# 3) optional check vs TÜİK published rates
python scripts/check_against_tuik.py
```
`build_web_index.py` excludes the current, incomplete month, so rerunning it later adds new months. To update TÜİK, replace the files in `data/raw/tuik/` with newer downloads (use the ↓ icon on veriportali.tuik.gov.tr → Price Statistics → CPI → Tables and Graphics).
