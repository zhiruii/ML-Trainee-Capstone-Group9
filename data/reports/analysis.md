# Time-series analysis, model comparison and external-factor validation

Snapshot `2026-12-05`. Thai Beverage excluded. Crypto data: Binance BTCUSDT/ETHUSDT daily candles (from Aug 2017) and Hyperliquid BTC/ETH hourly funding (from May 2023), joined to the latest UTC day strictly before each Singapore date.

## 1. Time-series diagnostics (training period)

28 stocks. ADF uses log 21-day RV sampled every 21 sessions (non-overlapping). ACF is of log daily absolute-return volatility (`rv_1`). The ARCH test is Ljung-Box on squared returns, 10 lags.

- Log RV is stationary (ADF p < 0.05) for **26 of 28** stocks: volatility mean-reverts, which justifies forecasting it.
- Median autocorrelation of log daily volatility: lag 1 = 0.22, lag 5 = 0.16, lag 21 = 0.11, lag 63 = 0.09. It decays slowly (long memory), which is the case for HAR's 1/5/21-day structure.
- Volatility clustering (ARCH effects, p < 0.05) in **28 of 28** stocks.

| Ticker | ADF p | ACF 1 | ACF 5 | ACF 21 | ACF 63 | ARCH p |
|---|---:|---:|---:|---:|---:|---:|
| 5E2.SI | < 0.001 | 0.29 | 0.25 | 0.23 | 0.15 | < 0.001 |
| A17U.SI | 0.002 | 0.32 | 0.30 | 0.25 | 0.20 | < 0.001 |
| AJBU.SI | 0.270 | 0.20 | 0.15 | 0.06 | 0.06 | < 0.001 |
| BN4.SI | < 0.001 | 0.23 | 0.20 | 0.11 | 0.09 | < 0.001 |
| BS6.SI | < 0.001 | 0.25 | 0.16 | 0.11 | 0.06 | < 0.001 |
| BUOU.SI | < 0.001 | 0.37 | 0.25 | 0.15 | 0.07 | < 0.001 |
| C09.SI | < 0.001 | 0.16 | 0.13 | 0.12 | 0.08 | < 0.001 |
| C38U.SI | 0.001 | 0.30 | 0.23 | 0.21 | 0.13 | < 0.001 |
| C6L.SI | 0.004 | 0.21 | 0.16 | 0.14 | 0.11 | < 0.001 |
| D01.SI | 0.001 | 0.24 | 0.13 | 0.06 | 0.06 | < 0.001 |
| D05.SI | < 0.001 | 0.21 | 0.15 | 0.12 | 0.08 | < 0.001 |
| F34.SI | 0.010 | 0.23 | 0.16 | 0.14 | 0.13 | < 0.001 |
| G13.SI | < 0.001 | 0.21 | 0.16 | 0.10 | 0.10 | < 0.001 |
| H78.SI | < 0.001 | 0.22 | 0.16 | 0.12 | 0.08 | < 0.001 |
| J36.SI | < 0.001 | 0.14 | 0.04 | 0.07 | 0.04 | < 0.001 |
| J69U.SI | 0.012 | 0.33 | 0.27 | 0.22 | 0.15 | < 0.001 |
| M44U.SI | < 0.001 | 0.32 | 0.22 | 0.19 | 0.18 | < 0.001 |
| ME8U.SI | < 0.001 | 0.19 | 0.16 | 0.09 | 0.06 | < 0.001 |
| N2IU.SI | < 0.001 | 0.23 | 0.13 | 0.11 | 0.10 | < 0.001 |
| O39.SI | < 0.001 | 0.17 | 0.13 | 0.07 | 0.06 | < 0.001 |
| S58.SI | < 0.001 | 0.21 | 0.15 | 0.10 | 0.07 | < 0.001 |
| S63.SI | 0.001 | 0.20 | 0.16 | 0.07 | 0.13 | < 0.001 |
| S68.SI | 0.003 | 0.24 | 0.17 | 0.16 | 0.11 | < 0.001 |
| U11.SI | < 0.001 | 0.18 | 0.12 | 0.09 | 0.05 | < 0.001 |
| U14.SI | 0.029 | 0.19 | 0.16 | 0.11 | 0.10 | < 0.001 |
| U96.SI | < 0.001 | 0.20 | 0.16 | 0.16 | 0.10 | < 0.001 |
| V03.SI | 0.202 | 0.22 | 0.15 | 0.12 | 0.12 | < 0.001 |
| Z74.SI | 0.005 | 0.15 | 0.13 | 0.11 | 0.09 | < 0.001 |

## 2. Test-set comparison of all models

13166 shared stock-days, 454 dates (02 Jan 2025 to 21 Oct 2026). DM statistic < 0 means the model has lower QLIKE than the reference (Newey-West, 20 lags). MZ regresses the cross-stock daily mean target on the mean forecast (HAC); the Wald p-value tests unbiasedness (a = 0, b = 1).

| Model | QLIKE | RMSE | DM vs GARCH | p | DM vs HAR | p | MZ a | MZ b | MZ R² | Wald p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GARCH(1,1) | 0.3288 | 9.480 | — | — | -2.27 | 0.023 | 13.61 | 0.32 | 0.02 | < 0.001 |
| XGBoost (stock), walk-forward | 0.3309 | 8.971 | 0.14 | 0.891 | -3.23 | 0.001 | 12.91 | 0.36 | 0.03 | < 0.001 |
| XGBoost (stock + STI + US), walk-forward from 2008 | 0.3322 | 9.481 | 0.19 | 0.853 | -2.60 | 0.009 | 16.74 | 0.18 | 0.03 | < 0.001 |
| XGBoost (stock) | 0.3374 | 9.139 | 0.55 | 0.581 | -2.54 | 0.011 | 13.69 | 0.32 | 0.03 | < 0.001 |
| XGBoost (stock + STI + US) | 0.3404 | 9.926 | 0.65 | 0.515 | -1.78 | 0.076 | 17.54 | 0.15 | 0.02 | < 0.001 |
| XGBoost (stock + STI) | 0.3462 | 9.998 | 0.77 | 0.440 | -1.38 | 0.168 | 17.75 | 0.14 | 0.02 | < 0.001 |
| HAR (pooled), walk-forward from 2000 | 0.3485 | 9.397 | 2.14 | 0.032 | -0.89 | 0.371 | 12.89 | 0.35 | 0.03 | < 0.001 |
| HAR (per stock) | 0.3496 | 9.190 | 0.98 | 0.326 | -1.63 | 0.104 | 14.38 | 0.30 | 0.03 | < 0.001 |
| HAR (pooled) | 0.3666 | 9.436 | 2.27 | 0.023 | — | — | 15.01 | 0.27 | 0.03 | < 0.001 |
| XGBoost (stock + STI + US + crypto) | 0.3680 | 10.409 | 2.35 | 0.019 | 0.09 | 0.931 | 18.77 | 0.09 | 0.01 | < 0.001 |
| HAR (pooled), walk-forward | 0.3680 | 9.412 | 2.25 | 0.025 | 1.42 | 0.155 | 15.05 | 0.27 | 0.03 | < 0.001 |
| Historical average | 0.3919 | 10.482 | 1.90 | 0.058 | 0.53 | 0.598 | — | — | — | — |
| EWMA (λ = 0.94) | 0.4606 | 10.189 | 2.59 | 0.010 | 2.49 | 0.013 | 18.59 | 0.10 | 0.01 | < 0.001 |
| Last month repeats | 0.5793 | 11.082 | 4.08 | 0.000 | 4.52 | 0.000 | 18.41 | 0.11 | 0.01 | < 0.001 |

## 3. Validating volatility against external factors

Two questions, answered on validation + test rows (2023 onward), with daily cross-stock averages so correlated stocks are not counted as independent, and Newey-West (21 lags) standard errors for the overlapping 21-day targets.

**(a) Does each factor move with future realised volatility?** Correlation of log mean target with the factor.
**(b) Does it explain what GARCH misses?** Regress the log forecast error log(target / GARCH) on the standardised factor. A significant slope means the factor carries information beyond the stock's own price history.

| Factor | Days | Corr with log RV | Slope on GARCH error | p |
|---|---:|---:|---:|---:|
| vix | 909 | +0.26 | +0.0032 | 0.886 |
| fear_premium | 909 | +0.09 | +0.0414 | 0.004 |
| spx_ret_1 | 934 | -0.09 | -0.0183 | < 0.001 |
| sti_rv_21 | 934 | +0.08 | -0.0422 | < 0.001 |
| sti_drawdown_252 | 934 | -0.14 | +0.0059 | 0.780 |
| btc_ret_1 | 934 | -0.04 | -0.0121 | 0.047 |
| btc_rv_7 | 934 | +0.15 | +0.0101 | 0.545 |
| btc_rv_21 | 934 | +0.23 | +0.0236 | 0.378 |
| eth_rv_21 | 934 | +0.06 | -0.0082 | 0.799 |
| crypto_rv_gap | 934 | -0.02 | -0.0096 | 0.485 |
| btc_funding_7d | 840 | -0.09 | -0.0210 | 0.102 |
| eth_funding_7d | 840 | -0.09 | -0.0155 | 0.249 |

Joint regression on 909 days, R² = 0.162:

| Factor | Slope | p |
|---|---:|---:|
| vix | +0.0491 | 0.271 |
| fear_premium | -0.0013 | 0.974 |
| spx_ret_1 | -0.0053 | 0.380 |
| sti_rv_21 | -0.0700 | 0.191 |
| sti_drawdown_252 | +0.0172 | 0.423 |
| btc_ret_1 | -0.0080 | 0.141 |
| btc_rv_7 | -0.0185 | 0.219 |
| btc_rv_21 | +0.0839 | 0.030 |
| eth_rv_21 | -0.0530 | 0.047 |

Factors with a significant individual slope (p < 0.05): fear_premium, spx_ret_1, sti_rv_21, btc_ret_1. Slopes are in log-volatility units per one standard deviation of the factor (0.05 is roughly a 5% under-forecast by GARCH). These are in-sample associations, not out-of-sample gains; section 2's `XGBoost (stock + STI + US + crypto)` row is the out-of-sample test for the Binance features.
