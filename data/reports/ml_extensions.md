# ML extensions: z-scores, time-series regression, tree classifiers, Monte Carlo and RL

Snapshot `2026-12-05`, Thai Beverage excluded. The contract question is the C++ engine's: *will the next 21 sessions' realised volatility exceed the stock's normal level K* (median training-period rv_21)? Fitting uses 2008-2022, settings are chosen by CV inside that period, the RL agent learns on 2023-24 contracts, and all scores are on the engine's 2025-26 contracts.

## 1. Z-scores: outliers and volatility regimes

A z-score measures how many standard deviations a value sits from its recent mean. All five z-score features use only data up to the row's date:

| Feature | Definition |
|---|---|
| `rv21_z` | log rv_21 vs the stock's trailing 252 sessions |
| `rv_shock_z` | log(rv_5 / rv_63) vs its trailing 252 sessions: a sudden volatility jump |
| `ret21_z` | 21-day return / (rv_63 scaled to 21 days) |
| `xs_rv21_z` | log rv_21 vs the other 28 stocks on the same date |
| `vix_z` | log VIX vs its trailing 252 values |

**Outliers (training returns).** Return z-score = today's return / yesterday's rv_63 as a daily standard deviation. A normal distribution puts 0.27% of days beyond |z| > 3; the median stock has **1.57%** (range 1.06% to 2.51%), and 0.21% beyond |z| > 5 (normal: 0.00006%). Median excess kurtosis 4.3. Returns are fat-tailed, which is why the Monte Carlo below resamples real standardised residuals instead of drawing normal shocks. Outliers are kept, not capped: they are the volatility being forecast.

**Regimes.** Training rows grouped by `rv21_z`: when a stock's volatility is unusually high for it, the next month is far more likely to stay above normal (volatility clustering), but the median target falls back towards K (mean reversion).

| rv21_z | Rows | P(next RV > K) | Median next RV |
|---|---:|---:|---:|
| (-inf, -2.0] | 3373 | 32.6% | 16.0 |
| (-2.0, -1.0] | 15669 | 36.2% | 16.8 |
| (-1.0, 0.0] | 29222 | 42.4% | 17.6 |
| (0.0, 1.0] | 25686 | 52.2% | 19.5 |
| (1.0, 2.0] | 12181 | 64.8% | 21.5 |
| (2.0, inf] | 4341 | 76.2% | 26.1 |

## 2. Time-series regression: ridge log-HAR with z-scores

Regresses log future volatility on log rv_5 / rv_21 / rv_63 / range volatility (the HAR cascade in logs, which makes the skewed volatility closer to normal) plus the five z-scores. Inputs are standardised (z-scored) so the ridge penalty treats them equally. The penalty is chosen by **purged expanding-window CV** inside the training period (score years 2016, 2018, 2020, 2022; each fold fits only rows whose 21-day target ended before the scored year). The forecast is exp(prediction + s²/2), the lognormal mean.

| Ridge alpha | Mean CV QLIKE |
|---|---:|
| 1 | 0.4028 |
| 100 | 0.4028 |
| 10000 | 0.4015 |
| 100000 | 0.4147 |
| 1e+06 | 0.5630 |

Chosen alpha = 10000. Standardised coefficients (log-volatility per one standard deviation):

| Feature | Coefficient |
|---|---:|
| log_rv_5 | +0.083 |
| log_rv_21 | +0.098 |
| log_rv_63 | +0.071 |
| log_range_21 | +0.124 |
| rv21_z | -0.069 |
| rv_shock_z | -0.018 |
| ret21_z | -0.024 |
| xs_rv21_z | -0.003 |
| vix_z | +0.058 |

Test rows shared with the reference models: 13152. DM < 0 means ridge has the lower QLIKE.

| Model | QLIKE | RMSE | DM (ridge vs model) | p |
|---|---:|---:|---:|---:|
| ridge_loghar | 0.3295 | 8.728 | — | — |
| garch | 0.3279 | 9.474 | +0.10 | 0.921 |
| har | 0.3659 | 9.433 | -2.91 | 0.004 |
| xgboost_stock | 0.3371 | 9.136 | -0.69 | 0.492 |
| walkforward_xgboost_best | 0.3317 | 9.478 | -0.15 | 0.877 |

## 3. Decision tree, random forest and logistic regression on the contract

Each model predicts P(RV > K) directly from the stock, STI, US and z-score features plus `log_moneyness` = log(rv_21 / K). They are fitted on every training day (2008-2022) and settings are chosen by purged expanding-window CV log loss. The decision-tree column shows the bias-variance trade-off: shallow trees underfit, deep trees overfit.

**Logistic regression** (`C`; chosen 0.1)

| C | CV log loss |
|---|---:|
| 0.01 | 0.5979 |
| 0.1 | 0.5979 |
| 1.0 | 0.5979 |

**Decision tree** (`max_depth`; chosen 4)

| max_depth | CV log loss |
|---|---:|
| 2 | 0.6540 |
| 3 | 0.6423 |
| 4 | 0.6254 |
| 6 | 0.6443 |
| 8 | 0.6746 |
| 12 | 0.6809 |

**Random forest** (`min_samples_leaf`; chosen 50)

| min_samples_leaf | CV log loss |
|---|---:|
| 50 | 0.5974 |
| 200 | 0.5992 |
| 800 | 0.6034 |

A depth-3 tree, for reading (missing values shown as -999; `class` 1 = above K):

```text
|--- log_moneyness <= 0.125
|   |--- vix <= 19.045
|   |   |--- log_moneyness <= -0.248
|   |   |   |--- class: 0
|   |   |--- log_moneyness >  -0.248
|   |   |   |--- class: 0
|   |--- vix >  19.045
|   |   |--- drawdown_252 <= -0.097
|   |   |   |--- class: 1
|   |   |--- drawdown_252 >  -0.097
|   |   |   |--- class: 0
|--- log_moneyness >  0.125
|   |--- log_moneyness <= 0.467
|   |   |--- drawdown_252 <= -0.178
|   |   |   |--- class: 1
|   |   |--- drawdown_252 >  -0.178
|   |   |   |--- class: 1
|   |--- log_moneyness >  0.467
|   |   |--- drawdown_252 <= -0.184
|   |   |   |--- class: 1
|   |   |--- drawdown_252 >  -0.184
|   |   |   |--- class: 1
```

Random-forest impurity importance, top 10:

| Feature | Importance |
|---|---:|
| log_moneyness | 0.182 |
| vix | 0.097 |
| rv_21 | 0.092 |
| range_vol_21 | 0.090 |
| rv_63 | 0.077 |
| down_vol_21 | 0.076 |
| drawdown_252 | 0.058 |
| sti_rv_21 | 0.054 |
| sti_drawdown_252 | 0.037 |
| rv_5 | 0.034 |

## 4. Monte Carlo simulation

For every contract, 5,000 21-session return paths are simulated from the stock's GARCH(1,1) (parameters fitted to training data and kept fixed; today's variance filtered from observed returns). Shocks are drawn with replacement from the stock's own standardised training residuals (filtered historical simulation). P(RV > K) is the share of simulated paths above K. **MC + XGBoost** keeps the simulated distribution's shape but rescales it to the stock-only XGBoost forecast, combining the ML point forecast with the simulated uncertainty.

Calibration of the simulated 90% interval on test contracts: realised volatility fell inside **83.9%** of the time (below 5%: 8.8%, above 95%: 7.4%).

### Probability accuracy on the engine's test contracts

638 contracts, 22 listing dates, base rate 44.8%. Lower Brier / log loss is better. For reference, the best engine agent (`walkforward_xgboost_best`) scored Brier 0.2141. The proxy market, used as the price on validation contracts, correlates 0.95 with the engine's test prices.

| Probability | Brier | Log loss |
|---|---:|---:|
| Market price (engine consensus) | 0.2199 | 0.6297 |
| Proxy market (median agent) | 0.2248 | 0.6466 |
| Logistic regression | 0.2111 | 0.6119 |
| Decision tree | 0.2315 | 0.6618 |
| Random forest | 0.2209 | 0.6334 |
| Monte Carlo (GARCH-FHS) | 0.2263 | 0.6442 |
| Monte Carlo + XGBoost | 0.2261 | 0.6514 |

## 5. Q-learning trading agent

State: the MC + XGBoost edge over the price (5 bins), the random forest's edge (3 bins) and the volatility regime `rv21_z` (3 bins) = 45 states. Actions: sell, skip or buy one lot of 10 contracts. Reward: lot x (outcome - price), minus a 0.02 half spread per contract traded. Trained by epsilon-greedy Q-learning for 300 passes over the 667 validation contracts (2023-24, priced by the proxy market), then frozen and run on the test contracts at the engine's prices. Because each contract settles on its own, the Q-target is the reward itself (Monte Carlo control); states with fewer than 15 training contracts, or with no positive value, are skipped.

Baselines trade whenever a model's probability differs from the price by more than 5 points. All agents take the market price and do not move it (a simplification against the engine, where every trade moves the book). The t-statistic uses P&L summed per listing date.

| Agent | Trades | P&L ($) | $ per trade | Hit rate | t (by date) |
|---|---:|---:|---:|---:|---:|
| Q-learning agent | 366 | +189.2 | +0.517 | 49.2% | +1.51 |
| Threshold: Logistic regression | 466 | +426.8 | +0.916 | 60.7% | +2.55 |
| Threshold: Decision tree | 502 | +137.5 | +0.274 | 51.6% | +0.74 |
| Threshold: Random forest | 472 | +309.5 | +0.656 | 50.8% | +1.98 |
| Threshold: Monte Carlo (GARCH-FHS) | 463 | +125.7 | +0.271 | 48.6% | +0.78 |
| Threshold: Monte Carlo + XGBoost | 419 | +105.5 | +0.252 | 61.3% | +1.09 |

Learned policy, states where the agent trades (edges in probability points):

| MC edge | Forest edge | rv21_z | Action | Training contracts |
|---|---|---|---|---:|
| < -15 | < -5 | -1..1 | sell | 23 |
| < -15 | < -5 | > 1 | sell | 18 |
| -15..-5 | < -5 | -1..1 | sell | 84 |
| -15..-5 | < -5 | > 1 | sell | 23 |
| -5..5 | < -5 | -1..1 | sell | 108 |
| -5..5 | < -5 | > 1 | sell | 35 |
| -5..5 | -5..5 | < -1 | buy | 27 |
| -5..5 | -5..5 | -1..1 | buy | 41 |
| -5..5 | > 5 | -1..1 | buy | 20 |
| 5..15 | < -5 | -1..1 | sell | 56 |
| > 15 | < -5 | -1..1 | sell | 21 |

## Caveats

- Test contracts are few (about 22 listing dates) and correlated across stocks on the same date, so P&L differences are noisy; check the t-statistics before drawing conclusions.
- The RL agent learned from 2023-24 prices produced by the proxy market, not the engine. Its prices are close but not identical.
- GARCH parameters are fixed at the 2022 fit; the Monte Carlo inherits any parameter drift.
- Impurity importance favours continuous features with many split points; treat it as a ranking hint.
