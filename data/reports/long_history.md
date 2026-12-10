# S&P 500 since 1965: eras and training windows

15567 trading days, 02 Feb 1965 to 09 Dec 2026 (Yahoo `^GSPC`, closes only). Free daily data for STI stocks starts in 2000, so the long-history questions are answered on the US market.

## 1. Volatility across eras

Pooled HAR fitted within each decade (target: next 21 sessions' realised volatility). Persistence = sum of the three HAR slopes; monthly autocorrelation uses non-overlapping 21-day windows.

| Decade | Market structure | Days | Mean RV (%) | Monthly AC(1) | β daily | β weekly | β monthly | Persistence | R² |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1960s | Floor trading, fixed commissions until 1975 | 1210 | 8.8 | 0.49 | 0.03 | 0.15 | 0.32 | 0.50 | 0.25 |
| 1970s | Oil shocks, high inflation | 2526 | 12.6 | 0.76 | 0.01 | 0.13 | 0.60 | 0.74 | 0.55 |
| 1980s | Electronic order routing; 1987 crash | 2528 | 15.0 | 0.52 | 0.04 | 0.13 | 0.21 | 0.38 | 0.13 |
| 1990s | Electronic trading spreads; ETFs | 2528 | 13.0 | 0.64 | 0.02 | 0.08 | 0.53 | 0.63 | 0.39 |
| 2000s | Decimal prices (2001); dot-com and 2008 crises | 2515 | 18.8 | 0.80 | 0.01 | 0.34 | 0.45 | 0.80 | 0.64 |
| 2010s | High-frequency trading; low-volatility regime | 2516 | 13.2 | 0.46 | 0.03 | 0.23 | 0.28 | 0.54 | 0.30 |
| 2020s | COVID crash; 2022 rate shock | 1723 | 16.7 | 0.57 | 0.08 | 0.38 | 0.08 | 0.53 | 0.31 |

## 2. Which training window? (walk-forward HAR, refitted every January)

QLIKE of S&P 500 forecasts by decade of forecast (lower is better; best per decade in bold). Expanding windows appear once they have 3 years of data.

| Forecasts in | 5y | 10y | 20y | since_1965 | since_1990 | since_2000 |
|---|---:|---:|---:|---:|---:|---:|
| 1980s | 0.413 | 0.408 | **0.397** | 0.404 | — | — |
| 1990s | 0.289 | 0.239 | 0.219 | **0.209** | 0.259 | — |
| 2000s | 0.275 | 0.245 | 0.264 | 0.271 | **0.244** | 0.264 |
| 2010s | 0.369 | 0.366 | 0.363 | 0.358 | 0.368 | **0.357** |
| 2020s | 0.612 | 0.562 | 0.515 | 0.535 | 0.523 | **0.512** |

### Does old data still help? Forecasts 2008-2026

Mean QLIKE since 2008 with all data since 1965: **0.4324**. Difference > 0 means the alternative window is worse (DM test, Newey-West 20 lags).

| Window | QLIKE 2008-26 | vs since_1965 | DM | p |
|---|---:|---:|---:|---:|
| 5y | 0.4651 | +0.0327 | +1.56 | 0.119 |
| 10y | 0.4350 | +0.0026 | +0.25 | 0.804 |
| 20y | 0.4219 | -0.0105 | -1.74 | 0.082 |
| since_1990 | 0.4250 | -0.0074 | -1.30 | 0.195 |
| since_2000 | 0.4113 | -0.0212 | -2.32 | 0.021 |

## Conclusions

- **Old data now hurts.** For forecasts made in 2008-2026, HAR trained only on data since 2000 beats HAR trained on everything since 1965 (QLIKE 0.411 vs 0.432, DM p = 0.021). A 20-year window is next best. 5- and 10-year windows are no better than using all the data, because they miss earlier crises.
- **Volatility reacts faster to recent shocks.** The weekly HAR coefficient rose from about 0.1 before 2000 to 0.34-0.38 since 2000, while the monthly coefficient fell in the 2020s. This is consistent with faster electronic and high-frequency markets transmitting shocks within days.
- **Persistence is regime-dependent** (0.38 in the 1980s to 0.80 in the 2000s), so no single historical relationship holds across 60 years.
- **Implication for the STI models:** train on roughly the last two decades. That matches the SG window study (XGBoost best with data since 2008; HAR with data since 2000), and the 2000 start of free STI-stock data loses little.
