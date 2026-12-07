# XGBoost volatility forecasts: validation results

Forecasts of each stock's volatility over the next 21 trading days for 29 STI stocks, 3 Jan 2023 to 29 Nov 2024 (data snapshot 2026-12-05). The test period (2025 onward) is kept for the final evaluation.

## Summary

The main XGBoost model has a validation QLIKE of 0.212, against 0.240 for pooled HAR and 0.214 for GARCH(1,1). The difference from HAR is statistically significant (p-value < 0.001), and the difference from GARCH is not statistically significant (p-value 0.853). XGBoost has the lower QLIKE for 18 of 29 stocks against HAR and for 13 against GARCH.

On stressed days (174 forecasts) XGBoost scores 0.335, against 0.211 for HAR and 0.190 for GARCH. XGBoost's settings and number of trees were chosen on this validation period, so its scores here are slightly optimistic.

| Validation | XGBoost (all features) | HAR (pooled) | GARCH(1,1) |
|---|---:|---:|---:|
| QLIKE, all days | 0.212 | 0.240 | 0.214 |
| QLIKE, calm days | 0.210 | 0.241 | 0.214 |
| QLIKE, stressed days | 0.335 | 0.211 | 0.190 |
| RMSE (volatility points) | 7.29 | 7.77 | 7.77 |

Lower is better. Stressed days follow a VIX close above 25 (174 of 13,920 forecasts) and calm days a close at or below 25. All models are scored on the same forecasts.

## Metrics

Each forecast $\hat{\sigma}_i$ is compared with the realized volatility $\sigma_i$ over the next 21 trading days, both annualised in percent. For a forecast made on day $t$, with daily log returns $r$:

$$\sigma_t = 100\sqrt{\frac{252}{21}\sum_{k=1}^{21} r_{t+k}^{2}}$$

Over $N$ forecasts:

$$\mathrm{QLIKE} = \frac{1}{N}\sum_{i=1}^{N}\left(\frac{\sigma_i^{2}}{\hat{\sigma}_i^{2}} - \ln\frac{\sigma_i^{2}}{\hat{\sigma}_i^{2}} - 1\right)$$

$$\mathrm{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^{N}\left(\sigma_i - \hat{\sigma}_i\right)^{2}}$$

QLIKE is zero for a perfect forecast and penalises forecasts that are too low more than forecasts that are too high (panel a). Squared error, the basis of RMSE, is symmetric (panel b).

![QLIKE and squared-error loss](xgboost/loss_functions.png)

## Results by model

![Validation QLIKE by model](xgboost/qlike_by_model.png)

| Model | QLIKE | Calm days | Stressed days | RMSE |
|---|---:|---:|---:|---:|
| **XGBoost (all features)** | 0.212 | 0.210 | 0.335 | 7.29 |
| XGBoost (stock + STI) | 0.212 | 0.212 | 0.265 | 7.32 |
| GARCH(1,1) | 0.214 | 0.214 | 0.190 | 7.77 |
| XGBoost (stock) | 0.215 | 0.215 | 0.215 | 7.46 |
| HAR (pooled) | 0.240 | 0.241 | 0.211 | 7.77 |

Each XGBoost model adds one feature group to the one before. The figure below follows XGBoost's QLIKE as each group is added, on calm and on stressed days, with the two baselines for reference.

![QLIKE as feature groups are added](xgboost/feature_groups.png)

## Significance

A Diebold-Mariano test checks whether XGBoost's lower QLIKE could be due to chance. For each day $t$, the QLIKE loss is averaged across stocks, and $d_t$ is XGBoost's average loss minus the baseline's. With $T$ days and $\hat{\gamma}_k$ the autocovariance of $d_t$ at lag $k$:

$$\mathrm{DM} = \frac{\bar{d}}{\sqrt{\hat{V}/T}}, \qquad \hat{V} = \hat{\gamma}_0 + 2\sum_{k=1}^{20}\left(1 - \frac{k}{21}\right)\hat{\gamma}_k$$

The Newey-West weights allow for the 21-day targets overlapping. A negative statistic favours XGBoost, and |DM| above 1.96 is significant at the 5% level.

![QLIKE difference with 95% confidence intervals](xgboost/significance.png)

| Comparison | Mean daily QLIKE difference | DM statistic | p-value |
|---|---:|---:|---:|
| XGBoost (all features) vs HAR (pooled) | -0.0285 | -4.23 | < 0.001 |
| XGBoost (stock + STI) vs HAR (pooled) | -0.0281 | -3.74 | < 0.001 |
| XGBoost (stock) vs HAR (pooled) | -0.0251 | -3.18 | 0.001 |
| XGBoost (all features) vs GARCH(1,1) | -0.0018 | -0.18 | 0.853 |
| XGBoost (stock + STI) vs GARCH(1,1) | -0.0014 | -0.14 | 0.888 |
| XGBoost (stock) vs GARCH(1,1) | +0.0016 | 0.16 | 0.875 |

## Results by stock

Each point is one stock. Points below the diagonal are stocks where XGBoost has the lower QLIKE.

![QLIKE by stock against each baseline](xgboost/qlike_by_stock.png)

| Stock | XGBoost (all features) | HAR (pooled) | GARCH(1,1) | Change vs HAR |
|---|---:|---:|---:|---:|
| S63.SI | 0.116 | 0.155 | 0.146 | -25% |
| 9CI.SI | 0.126 | 0.145 | 0.118 | -13% |
| N2IU.SI | 0.136 | 0.142 | 0.159 | -4% |
| A17U.SI | 0.138 | 0.132 | 0.117 | +4% |
| J36.SI | 0.139 | 0.137 | 0.145 | +2% |
| BUOU.SI | 0.147 | 0.118 | 0.111 | +25% |
| C38U.SI | 0.150 | 0.117 | 0.112 | +29% |
| Z74.SI | 0.152 | 0.140 | 0.140 | +8% |
| C09.SI | 0.154 | 0.146 | 0.243 | +5% |
| M44U.SI | 0.155 | 0.142 | 0.138 | +9% |
| U96.SI | 0.155 | 0.214 | 0.176 | -27% |
| ME8U.SI | 0.163 | 0.164 | 0.142 | -1% |
| O39.SI | 0.174 | 0.214 | 0.198 | -19% |
| H78.SI | 0.175 | 0.169 | 0.164 | +4% |
| J69U.SI | 0.187 | 0.189 | 0.157 | -1% |
| D05.SI | 0.194 | 0.223 | 0.225 | -13% |
| S68.SI | 0.198 | 0.224 | 0.175 | -11% |
| U14.SI | 0.201 | 0.180 | 0.214 | +12% |
| AJBU.SI | 0.210 | 0.228 | 0.241 | -8% |
| D01.SI | 0.227 | 0.434 | 0.360 | -48% |
| V03.SI | 0.230 | 0.271 | 0.224 | -15% |
| F34.SI | 0.236 | 0.238 | 0.239 | -1% |
| BS6.SI | 0.256 | 0.426 | 0.222 | -40% |
| S58.SI | 0.288 | 0.344 | 0.287 | -16% |
| G13.SI | 0.293 | 0.367 | 0.326 | -20% |
| U11.SI | 0.320 | 0.370 | 0.325 | -14% |
| BN4.SI | 0.358 | 0.319 | 0.326 | +12% |
| 5E2.SI | 0.376 | 0.541 | 0.288 | -30% |
| C6L.SI | 0.487 | 0.480 | 0.474 | +1% |

## Forecasts over time

![Forecast and realized volatility](xgboost/forecast_vs_realized.png)

| Series | Mean (%) | Standard deviation | Correlation with realized |
|---|---:|---:|---:|
| Realized volatility | 20.1 | 9.0 |  |
| XGBoost (all features) | 21.7 | 5.8 | 0.61 |
| HAR (pooled) | 21.0 | 5.6 | 0.52 |
| GARCH(1,1) | 22.4 | 7.1 | 0.59 |

## Feature importance

![Feature importance](xgboost/feature_importance.png)

| Feature | Group | Share of gain |
|---|---|---:|
| Range volatility (21-day) | Stock history | 44.1% |
| RV (21-day) | Stock history | 12.5% |
| RV (63-day) | Stock history | 10.4% |
| Downside volatility (21-day) | Stock history | 6.6% |
| VIX | US market | 5.6% |
| Drawdown (252-day) | Stock history | 4.2% |
| RV (5-day) | Stock history | 3.7% |
| STI RV (21-day) | Singapore market (STI) | 3.4% |
| STI drawdown (252-day) | Singapore market (STI) | 2.3% |
| STI RV (5-day) | Singapore market (STI) | 2.1% |
| S&P 500 return (1-day) | US market | 1.3% |
| Return (21-day) | Stock history | 1.3% |
| Return (5-day) | Stock history | 1.2% |
| Fear premium | US market | 0.9% |
| Volume ratio (21-day) | Stock history | 0.2% |
| RV (1-day) | Stock history | 0.1% |
