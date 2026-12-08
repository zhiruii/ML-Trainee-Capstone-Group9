# Economic comparison of volatility forecasts

Snapshot: `2026-12-05`. Fixed annual volatility reference: 18.28%.

All five models use the same rule: start with $1,000 per stock and invest min(100%, 18.28 / predicted volatility) at the next session's open. Keep the rest as cash for that stock. No trading fees or cash interest. Buy-and-hold invests once and holds.

Metrics: total return, maximum drawdown (largest fall from a peak), and profitable days (percentage of days with gains).

Follow-up simulation using the previously inspected test period; no retraining.

## Test results

29 stocks, 454 sessions, 02 Jan 2025 to 21 Oct 2026.

| Strategy | Total return (%) | Maximum drawdown (%) | Profitable days (%) |
|---|---:|---:|---:|
| XGBoost (all features) | 27.913 | 7.923 | 56.291 |
| XGBoost (stock + STI) | 26.220 | 8.593 | 56.733 |
| XGBoost (stock) | 29.831 | 8.928 | 56.071 |
| GARCH(1,1) | 27.796 | 9.057 | 57.174 |
| HAR (pooled) | 28.185 | 9.672 | 56.071 |
| Buy and hold | 35.357 | 12.195 | 56.291 |

## Account values

![Account values](economic_test/account_value.png)
