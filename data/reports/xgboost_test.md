# XGBoost volatility forecasts: test results

Snapshot: `2026-12-05`. 29 stocks, 13,166 forecasts, 454 distinct dates: 02 Jan 2025 to 21 Oct 2026.

Models were fitted on training history through 2022. XGBoost settings and tree counts were selected using validation through 2024. The test run only loads exported models; it does not fit, tune, or select them. GARCH parameters remain fixed while observed returns update its variance state.

## Overall performance

Lower is better. RMSE is in volatility percentage points.

| Model | QLIKE | RMSE |
|---|---:|---:|
| GARCH(1,1) | 0.328812 | 9.480378 |
| XGBoost (stock) | 0.337449 | 9.139363 |
| XGBoost (all features) | 0.340447 | 9.926442 |
| XGBoost (stock + STI) | 0.346222 | 9.997713 |
| HAR (pooled) | 0.366577 | 9.436082 |

![Test QLIKE by model](xgboost_test/qlike_by_model.png)

## Coverage

All headline scores use the same positive, finite stock-date rows.

| Model | Saved rows | Scored rows | Excluded rows |
|---|---:|---:|---:|
| XGBoost (all features) | 13166 | 13166 | 0 |
| XGBoost (stock + STI) | 13166 | 13166 | 0 |
| XGBoost (stock) | 13166 | 13166 | 0 |
| GARCH(1,1) | 13166 | 13166 | 0 |
| HAR (pooled) | 13166 | 13166 | 0 |

## Calm and stressed dates

Classification uses VIX available at the forecast date: stressed above 25, calm at or below it. Missing VIX remains in overall scores but in neither regime.

| Regime | Stock-date rows | Distinct dates |
|---|---:|---:|
| Calm | 11861 | 409 |
| Stressed | 986 | 34 |
| Missing VIX | 319 | 11 |

| Model | Calm QLIKE | Stressed QLIKE | Calm RMSE | Stressed RMSE |
|---|---:|---:|---:|---:|
| XGBoost (all features) | 0.334853 | 0.423633 | 8.840459 | 18.873066 |
| XGBoost (stock + STI) | 0.334356 | 0.511851 | 8.833376 | 19.421469 |
| XGBoost (stock) | 0.337486 | 0.357608 | 8.961953 | 11.418028 |
| GARCH(1,1) | 0.326803 | 0.367989 | 9.266346 | 12.125803 |
| HAR (pooled) | 0.366463 | 0.398223 | 9.254564 | 11.879713 |

![Feature-group comparison](xgboost_test/feature_groups.png)

## Diebold-Mariano comparisons

QLIKE loss differences are averaged across stocks each date, with Newey-West adjustment over 20 lags. Negative differences favour XGBoost. These are nominal two-sided p-values, without adjustment for the six comparisons.

| Comparison | Mean difference | DM statistic | p-value |
|---|---:|---:|---:|
| XGBoost (all features) vs HAR (pooled) | -0.026130 | -1.775 | 0.076 |
| XGBoost (stock + STI) vs HAR (pooled) | -0.020355 | -1.378 | 0.168 |
| XGBoost (stock) vs HAR (pooled) | -0.029128 | -2.545 | 0.011 |
| XGBoost (all features) vs GARCH(1,1) | +0.011635 | 0.651 | 0.515 |
| XGBoost (stock + STI) vs GARCH(1,1) | +0.017410 | 0.773 | 0.440 |
| XGBoost (stock) vs GARCH(1,1) | +0.008637 | 0.552 | 0.581 |

![Significance comparisons](xgboost_test/significance.png)

## Results by stock

![Stock-level comparison](xgboost_test/qlike_by_stock.png)

| Stock | XGBoost (all features) | XGBoost (stock + STI) | XGBoost (stock) | GARCH(1,1) | HAR (pooled) |
|---|---:|---:|---:|---:|---:|
| 5E2.SI | 0.424808 | 0.437760 | 0.420261 | 0.355451 | 0.533839 |
| 9CI.SI | 0.231316 | 0.238771 | 0.239956 | 0.365495 | 0.232374 |
| A17U.SI | 0.250003 | 0.259373 | 0.256402 | 0.247083 | 0.267329 |
| AJBU.SI | 0.222542 | 0.209566 | 0.225450 | 0.255814 | 0.247661 |
| BN4.SI | 0.537141 | 0.581614 | 0.547541 | 0.318293 | 0.469334 |
| BS6.SI | 0.282791 | 0.303430 | 0.299423 | 0.203101 | 0.389279 |
| BUOU.SI | 0.270744 | 0.262076 | 0.254672 | 0.279048 | 0.226432 |
| C09.SI | 0.273554 | 0.275581 | 0.257801 | 0.225165 | 0.319338 |
| C38U.SI | 0.201893 | 0.200320 | 0.208344 | 0.169449 | 0.187393 |
| C6L.SI | 0.529555 | 0.560892 | 0.511020 | 0.542037 | 0.507101 |
| D01.SI | 0.274608 | 0.262284 | 0.269334 | 0.326698 | 0.356579 |
| D05.SI | 0.454821 | 0.459767 | 0.432466 | 0.337032 | 0.375395 |
| F34.SI | 0.260579 | 0.267584 | 0.285410 | 0.263155 | 0.302639 |
| G13.SI | 0.556476 | 0.581080 | 0.575064 | 0.505123 | 0.692247 |
| H78.SI | 0.181870 | 0.175415 | 0.172176 | 0.203417 | 0.249475 |
| J36.SI | 0.218107 | 0.211738 | 0.210636 | 0.230857 | 0.309186 |
| J69U.SI | 0.230120 | 0.220618 | 0.214936 | 0.201677 | 0.243649 |
| M44U.SI | 0.387430 | 0.390580 | 0.366109 | 0.366379 | 0.360519 |
| ME8U.SI | 0.362008 | 0.362142 | 0.365894 | 0.375857 | 0.387745 |
| N2IU.SI | 0.278945 | 0.269734 | 0.316469 | 0.212039 | 0.224785 |
| O39.SI | 0.444357 | 0.458913 | 0.393058 | 0.450790 | 0.440735 |
| S58.SI | 0.437392 | 0.468622 | 0.434457 | 0.476413 | 0.604183 |
| S63.SI | 0.266484 | 0.277809 | 0.289888 | 0.374846 | 0.336066 |
| S68.SI | 0.326176 | 0.327309 | 0.308796 | 0.345491 | 0.339512 |
| U11.SI | 0.560701 | 0.573839 | 0.553396 | 0.502651 | 0.490425 |
| U14.SI | 0.273113 | 0.258636 | 0.306448 | 0.265641 | 0.282106 |
| U96.SI | 0.477914 | 0.474649 | 0.444064 | 0.446382 | 0.483763 |
| V03.SI | 0.451715 | 0.466450 | 0.415106 | 0.454720 | 0.549636 |
| Z74.SI | 0.205800 | 0.203881 | 0.211447 | 0.235433 | 0.222011 |

## Forecasts over time

![Forecast versus realised](xgboost_test/forecast_vs_realized.png)

## Training feature importance

Gain describes the saved main model's training splits, not a causal effect or a test-set ablation.

![Training feature importance](xgboost_test/feature_importance.png)

## Loss functions

![Loss functions](xgboost_test/loss_functions.png)

## Saved XGBoost models

| Model | Trees |
|---|---:|
| XGBoost (all features) | 476 |
| XGBoost (stock + STI) | 279 |
| XGBoost (stock) | 933 |
