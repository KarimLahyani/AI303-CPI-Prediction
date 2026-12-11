# MLP for monthly CPI change

The main task is to forecast Turkey's headline CPI change one month ahead using two observed months of TÜİK price changes. `prices_only` uses those prices. `prices_calendar` also uses the calendar month being forecast, which is known in advance. The web-price columns have no observations in the original training or validation periods. See the paired web comparison below.

## Run

From the repository root, install the dependencies and run the main experiment.

```bash
pip install torch pandas numpy matplotlib
python MLP/mlp.py       # two-month assignment window
python MLP/validate.py  # reproduce the two-month validation table
```

`python MLP/mlp.py 3` and `python MLP/mlp.py 4` run the optional longer windows. Each run saves the 22 monthly predictions and their plot in `MLP/test_predictions_<window>m.csv` and `.png`. The two `base_` CSV columns give the forecasts before the neural network's correction. MAE is measured in percentage points (pp).

## Model

For each observed month, take the median price change across the 13 expenditure groups. The base forecast is the average of the two most recent medians. The network learns a correction to that forecast. Its output layer starts at zero, so its initial prediction is the base itself.

| Variant | Inputs for each observed month | Base forecast | Architecture for 2 months |
|---|---|---|---|
| Prices only | Headline CPI, group median, median absolute deviation across groups | Two-month average of group medians | 6 → 12 tanh → 1 |
| Prices + calendar | The same three values and the first two principal components of group changes | Same base plus the historical median forecast error for the target calendar month | 10 → 12 tanh → 1 |

The calendar correction for January, for example, uses the training Januaries only. PCA, column means and standard deviations are also fitted on training dates only. Standardized inputs are clipped at ±5. We use full-batch AdamW (learning rate 0.005, weight decay 0.01) and smooth L1 loss (threshold 0.5 pp) to limit the influence of large monthly shocks. Reported MLP forecasts average five initializations (seeds 0–4).

## Validation

Each validation block is forecast using weights fitted on all preceding years. For each variant, we chose the smallest mean validation MAE across three feature sets (compact summaries, quartiles, summaries plus PCA) and four training budgets (20, 50, 100, 150 epochs). These were the final shortlisted configurations after exploring raw sector inputs and different base forecasts on pre-2025 data.

| Selected two-month model | Epochs | 2019–20 MAE | 2021–22 MAE | 2023–24 MAE | Mean |
|---|---:|---:|---:|---:|---:|
| Prices only | 20 | 0.5497 | 1.6526 | 1.6967 | 1.2997 |
| Prices + calendar | 50 | 0.4329 | 1.4480 | 1.6079 | 1.1629 |

Keeping the compact inputs and 20 epochs fixed, adding the calendar correction lowered mean validation MAE from 1.2997 to 1.1807 pp. The selected settings above were fixed before scoring this revision on 2025–26. The team had already evaluated the earlier models on that period.

## Test results

For comparison with the CNN, final training ends in December 2022 (213 months for the two-month input). All models forecast January 2025 through October 2026, using the actual observed lags at each forecast date. The 2023–24 observations are validation data. They do not enter the final training set. The project uses the retrospectively revised TÜİK series.

| Two-month forecast | Test MAE (pp) |
|---|---:|
| Repeat last month's headline CPI change | 1.2411 |
| Mean of the last two headline CPI changes | 1.1743 |
| Previous MLP (16 ReLU units, MSE training) | 1.3157 |
| Group-median base | 1.0955 |
| **MLP, prices only** | **1.0099** |
| Group-median base with calendar correction | 0.9560 |
| **MLP, prices + calendar** | **0.9054** |

The corresponding test MSEs are 1.9186 for prices only and 1.5088 for prices + calendar (pp²). The calendar base alone has MSE 1.4570, so the neural correction improves its MAE while increasing its MSE slightly. The largest remaining error for the calendar MLP is January 2025. It predicted 1.96% against an observed 5.03%.

On the same test dates, the two-month CNN ensemble in the current repository gets MAE 1.0289 pp and the TÜİK-only LSTM gets 1.2009 pp (see their respective results.csv files). Both train through 2022. The price-only MLP is the closer input comparison for both, although feature representations and training procedures differ. Differences on these 22 months are descriptive.

| Input window | Prices only MAE | Prices + calendar MAE |
|---|---:|---:|
| 2 months (assignment) | 1.0099 | 0.9054 |
| 3 months | 1.0321 | 0.9001 |
| 4 months | 1.0038 | 0.8777 |

The longer-window runs reuse the two-month settings. All windows forecast one month ahead. The selected calendar variant also uses PCA features and a different epoch budget, so the comparison between the two selected variants does not isolate the effect of calendar information.

![Two-month MLP predictions for the test period](test_predictions_2m.png)


## Paired web-data comparison

```bash
python MLP/compare_web.py
```

This experiment uses the same three lookback windows and both existing variants. It preserves the original 12-unit residual MLP, the fixed 20/50-epoch budgets, and seeds 0–4. It adds web changes from categories 01, 03, 04, 05 and 13, with one availability mask per value (matching the LSTM's complete-lag category selection). Missing values are filled with zero. The input scaling is fitted only on the corresponding training dates, with the original clipping at ±5. The paired models start with identical official-feature weights; additional web-feature weights start at zero. This prevents unobserved features from having random effects at test time.

**Fixed split (main group benchmark).** Train through 2022-12, validation 2023–2024, test 2025-01–2026-10. There are no observed web inputs in either training or validation, for any lookback window. Consequently, web weights cannot learn and predictions coincide to numerical precision. This is a limitation of the data, not evidence that web data are intrinsically unhelpful. The without-web predictions reproduce the earlier MLP runs. The paired comparison can be run directly from the datasets; it does not require the earlier prediction files.

**Exploratory walk-forward.** To allow learning from actual web observations without using future targets, we separately forecast 2026-05 through 2026-10. May is the first target after an observed non-housing category enters the training rows. Before forecasting each month, both models are refitted from scratch using all earlier target months, with training-only preprocessing and the same fixed hyperparameters. Only 14–19 training rows contain any observed web input at these forecast dates, mostly housing. Web inputs increased MAE in all six paired comparisons. The short, sparse evaluation is not enough to establish a general effect, and its scores must not be mixed with the fixed-split results. Like the rest of the project, this uses retrospectively revised TÜİK data, not real-time historical vintages.

### Output files

| File | Description |
|---|---|
| `results.csv` | 12 fixed-split rows (6 price-only and 6 calendar-enhanced), with the same columns as CNN. Use this file for the group benchmark; the model name identifies the web setting. |
| `all_results.csv` | All 24 results with protocol, test dates, web/calendar flags, sample sizes and web availability. Do not merge both protocols into one benchmark. |
| `all_predictions.csv` | 336 individual ensemble forecasts and errors for both protocols. |
| `results.md` | Both results tables in readable Markdown. |
| `web_comparison_mae.png` | Fixed-split MAE by window and variant. |
| `web_comparison_2m.png`, `_3m.png`, `_4m.png` | Actual CPI, paired MLP predictions and the naive baseline. Each identical web/no-web pair is plotted once. |
| `walk_forward_mae.png` | Exploratory walk-forward MAE by window and variant. |

All metrics are calculated on the ensemble predictions (not the mean of per-seed metrics). The group already reports the naive baselines, so they are not duplicated in the MLP results CSV. `train_web_rows` and `train_web_cells` count available observations in the source data, even for the no-web comparator. They do not imply that the no-web model consumes those inputs. MAPE is defined on these test months because the observed monthly CPI changes are positive. The original scripts and prediction outputs remain available.

![Fixed-split MAE comparison](web_comparison_mae.png)

Prediction plots: [2 months](web_comparison_2m.png) · [3 months](web_comparison_3m.png) · [4 months](web_comparison_4m.png).

![Exploratory walk-forward MAE comparison](walk_forward_mae.png)
