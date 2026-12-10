# Training-window study

Snapshot `2026-12-10` (prices from 2000). Walk-forward refits every January, 2019-2026. Pooled HAR and the main XGBoost model (stock + STI + US features; tuned settings held fixed). The window is chosen on **2019-2024**; **2025-2026 is a holdout** reported after the choice.

Rolling windows keep only the last N years of training rows. Expanding windows keep everything since 2008 or 2000. Pre-2008 SGX data is coarser: the large banks have no price change on 17-22% of days in 2000-2007 against 3-5% since 2008.

## XGBoost

Selection: 42972 stock-days; holdout: 13166 stock-days. Lower QLIKE is better.

| Window | QLIKE 2019-24 (selection) | QLIKE 2025-26 (holdout) | Holdout DM: since_2008 vs window |
|---|---:|---:|---:|
| **since_2008** | 0.3406 | 0.3322 | — |
| since_2000 | 0.3423 | 0.3437 | -0.91 (p 0.361) |
| 10y | 0.3564 | 0.3364 | -0.59 (p 0.552) |
| 5y | 0.3891 | 0.3489 | -1.50 (p 0.133) |
| 3y | 0.4041 | 0.3558 | -1.77 (p 0.077) |

QLIKE by forecast year (xgboost):

| Year | 3y | 5y | 10y | since_2008 | since_2000 |
|---|---:|---:|---:|---:|---:|
| 2019 | 0.288 | 0.278 | 0.272 | 0.272 | 0.273 |
| 2020 | 1.022 | 1.055 | 0.886 | 0.821 | 0.805 |
| 2021 | 0.283 | 0.282 | 0.274 | 0.270 | 0.286 |
| 2022 | 0.333 | 0.292 | 0.289 | 0.262 | 0.251 |
| 2023 | 0.278 | 0.198 | 0.188 | 0.187 | 0.194 |
| 2024 | 0.231 | 0.243 | 0.241 | 0.242 | 0.254 |
| 2025 | 0.409 | 0.425 | 0.406 | 0.406 | 0.427 |
| 2026 | 0.290 | 0.255 | 0.249 | 0.241 | 0.240 |

## Pooled HAR

Selection: 42972 stock-days; holdout: 13166 stock-days. Lower QLIKE is better.

| Window | QLIKE 2019-24 (selection) | QLIKE 2025-26 (holdout) | Holdout DM: since_2000 vs window |
|---|---:|---:|---:|
| **since_2000** | 0.3566 | 0.3485 | — |
| since_2008 | 0.3787 | 0.3672 | -0.91 (p 0.364) |
| 10y | 0.4017 | 0.3688 | -0.95 (p 0.341) |
| 5y | 0.4019 | 0.3670 | -1.37 (p 0.171) |
| 3y | 0.4116 | 0.3725 | -1.12 (p 0.261) |

QLIKE by forecast year (har):

| Year | 3y | 5y | 10y | since_2008 | since_2000 |
|---|---:|---:|---:|---:|---:|
| 2019 | 0.333 | 0.339 | 0.330 | 0.328 | 0.333 |
| 2020 | 1.077 | 1.036 | 1.027 | 0.917 | 0.744 |
| 2021 | 0.289 | 0.275 | 0.273 | 0.270 | 0.296 |
| 2022 | 0.279 | 0.289 | 0.306 | 0.289 | 0.274 |
| 2023 | 0.223 | 0.210 | 0.208 | 0.204 | 0.221 |
| 2024 | 0.281 | 0.275 | 0.279 | 0.275 | 0.280 |
| 2025 | 0.417 | 0.407 | 0.418 | 0.417 | 0.401 |
| 2026 | 0.317 | 0.317 | 0.307 | 0.305 | 0.283 |

**Chosen windows (on 2019-2024 only): XGBoost `since_2008`, HAR `since_2000`.** DM statistic < 0 on the holdout means the chosen window still has lower loss than the alternative (Newey-West, 20 lags).

## Holdout 2025-2026 in the C++ engine

Prediction market: one agent per model and window, trading the same binary contracts as the main run. P&L is zero-sum between these ten agents.

| Agent | P&L ($) | Brier | Learned error sigma |
|---|---:|---:|---:|
| xgboost_10y | +1961 | 0.2119 | 0.367 |
| xgboost_5y | +1674 | 0.2125 | 0.362 |
| xgboost_since_2008 | +1356 | 0.2141 | 0.374 |
| xgboost_3y | +792 | 0.2275 | 0.393 |
| xgboost_since_2000 | +707 | 0.2289 | 0.415 |
| har_since_2008 | -610 | 0.2315 | 0.407 |
| har_10y | -728 | 0.2325 | 0.403 |
| har_3y | -1474 | 0.2353 | 0.406 |
| har_since_2000 | -1722 | 0.2415 | 0.428 |
| har_5y | -1956 | 0.2367 | 0.408 |

Backtest, proposal rule (21-session rebalance, 0.1% cost):

| Strategy | Total return | Sharpe | Max drawdown |
|---|---:|---:|---:|
| buy_and_hold | 35.6% | 1.46 | 12.2% |
| har_since_2008 | 29.9% | 1.43 | 10.9% |
| har_10y | 30.4% | 1.43 | 11.0% |
| har_3y | 30.7% | 1.43 | 11.1% |
| har_since_2000 | 28.4% | 1.42 | 10.4% |
| xgboost_3y | 29.7% | 1.42 | 10.9% |
| har_5y | 29.5% | 1.40 | 10.7% |
| xgboost_5y | 27.3% | 1.40 | 9.1% |
| xgboost_10y | 27.4% | 1.40 | 9.9% |
| xgboost_since_2008 | 27.0% | 1.39 | 9.6% |
| xgboost_since_2000 | 24.4% | 1.34 | 9.2% |
