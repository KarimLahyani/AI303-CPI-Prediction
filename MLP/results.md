# MLP results

MAE is in percentage points (pp), MSE in pp², MAPE in %. Lower is better.

The fixed-split results use the same train and test dates as the existing MLP and CNN. 
There are no observed web inputs in the training or validation years, so the zero-initialized 
web weights stay zero. The fixed-split pairs are identical to numerical precision.

## Fixed split: 2025-01 to 2026-10 (22 months)

| Variant | Window | Web | MAE | MSE | MAPE |
|---|---:|---|---:|---:|---:|
| Prices only | 2 | No | 1.0099 | 1.9186 | 40.9979 |
| Prices only | 2 | Yes | 1.0099 | 1.9186 | 40.9979 |
| Prices only | 3 | No | 1.0321 | 1.9218 | 42.5837 |
| Prices only | 3 | Yes | 1.0321 | 1.9218 | 42.5837 |
| Prices only | 4 | No | 1.0038 | 1.9332 | 40.0361 |
| Prices only | 4 | Yes | 1.0038 | 1.9332 | 40.0361 |
| Prices + calendar | 2 | No | 0.9054 | 1.5088 | 37.8760 |
| Prices + calendar | 2 | Yes | 0.9054 | 1.5088 | 37.8760 |
| Prices + calendar | 3 | No | 0.9001 | 1.5283 | 37.2958 |
| Prices + calendar | 3 | Yes | 0.9001 | 1.5283 | 37.2958 |
| Prices + calendar | 4 | No | 0.8777 | 1.4177 | 36.3592 |
| Prices + calendar | 4 | Yes | 0.8777 | 1.4177 | 36.3592 |

## Exploratory walk-forward: 2026-05 to 2026-10 (6 months)

| Variant | Window | Web | MAE | MSE | MAPE |
|---|---:|---|---:|---:|---:|
| Prices only | 2 | No | 0.5504 | 0.3880 | 35.1588 |
| Prices only | 2 | Yes | 0.7805 | 0.9545 | 43.1415 |
| Prices only | 3 | No | 0.5646 | 0.4283 | 35.7506 |
| Prices only | 3 | Yes | 0.9093 | 1.0410 | 48.9650 |
| Prices only | 4 | No | 0.5705 | 0.3893 | 35.7053 |
| Prices only | 4 | Yes | 0.9032 | 1.0627 | 49.0560 |
| Prices + calendar | 2 | No | 0.5125 | 0.3882 | 29.1697 |
| Prices + calendar | 2 | Yes | 1.1006 | 1.9558 | 60.8936 |
| Prices + calendar | 3 | No | 0.4835 | 0.3647 | 29.0428 |
| Prices + calendar | 3 | Yes | 0.9395 | 1.5441 | 50.5921 |
| Prices + calendar | 4 | No | 0.4325 | 0.2986 | 25.7419 |
| Prices + calendar | 4 | Yes | 0.9816 | 1.7671 | 53.8075 |

The walk-forward models are refitted before each forecast using only earlier target months. 
Both members of each pair use the same training dates and fixed hyperparameters. 
The six-month walk-forward results are exploratory and must not be compared directly 
with the 22-month fixed-split benchmark. Web availability is sparse; no reliable 
conclusion about the incremental value of web data can be drawn.
