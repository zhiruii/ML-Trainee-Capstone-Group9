# A VIX for Singapore Stocks

**Live dashboard: https://sti-volatility.vercel.app** · updated after every SGX close.

We predict individual Singapore stocks' next 21-trading-day volatility.
The pipeline covers 30 stocks; modelling uses 29, excluding Thai Beverage.
HAR, GARCH, three XGBoost variants, test evaluation and an economic simulation
are implemented.

## Known data limitations (reviewed 5 December 2026)

- **Thai Beverage (`Y92.SI`): unresolved adjusted-price discrepancy.** The saved
  `close` values are adjusted prices (`auto_adjust=True`). On 4 May 2009, the
  downloaded adjusted close increased approximately 1,800% while the unadjusted
  close stayed at SGD 0.19. On 3 February 2023, the adjusted series increased
  approximately 172.55%. Dividend adjustments can explain differences between
  adjusted and unadjusted returns, but these magnitudes remain unresolved.
  Repeated jumps coincide with dividend dates and can distort return-based
  features and forward volatility targets. **Thai Beverage stays in the data
  but is excluded from modelling.**
  **Our feature calculations use the adjusted `close`, not the unadjusted close.**
  Unadjusted closes were inspected only for comparison during the investigation;
  they are not used as feature inputs. The comparison is recorded here as an
  unresolved data discrepancy; no price correction has been applied.

- **Pre-2008 SGX data is coarser.** The 10 December 2026 snapshot starts in 2000. Yahoo has stock
  history from 2000 for 15 stocks; the rest start between 2004 and 2021 (CapitaLand Investment: 2021).
  In 2000-2007 the large banks (DBS, OCBC, UOB) show no price change on 17-22% of days, against 3-5%
  since 2008, consistent with larger tick sizes and thinner trading. This lowers measured volatility in
  that era; the training-window study tests whether the extra years help. Free daily data for STI
  stocks before 2000 is not available (STI index: from December 1987; VIX: from 1990).

- **CapitaLand Investment (`9CI.SI`): limited training history.** Available
  downloaded history starts on 20 September 2021. Complete feature-and-target
  rows start on 19 September 2022. With the revised training period ending in
  2022 and boundary exclusions applied, the 5 December 2026 snapshot has only
  **51 complete training rows**, plus 466 validation and 443 test rows.
  Another 42 complete rows are labelled `gap`. **CapitaLand Investment remains
  included; the pooled model can also learn from other stocks' longer histories.**

## Current tickers

The 30 STI stocks selected on 5 December 2026:

```text
D05.SI O39.SI U11.SI Z74.SI A17U.SI C38U.SI 9CI.SI C09.SI D01.SI
J69U.SI BUOU.SI G13.SI H78.SI J36.SI AJBU.SI BN4.SI ME8U.SI M44U.SI
N2IU.SI S58.SI 5E2.SI U96.SI C6L.SI S68.SI S63.SI Y92.SI U14.SI
V03.SI F34.SI BS6.SI
```

Market inputs: `^STI` (Singapore market), `^VIX` (US implied volatility), and
`^GSPC` (S&P 500). Only stocks receive prediction targets. D01.SI, H78.SI, and
J36.SI are USD-quoted; returns use each stock's quoted currency. Using current
constituents throughout history introduces survivorship bias.

## What the scripts do

**`download.py` collects and saves the source data.** It downloads daily OHLC
(open, high, low, close) and volume from Yahoo Finance through yfinance, including
VIX. Prices are adjusted by yfinance for corporate actions. The requested history
starts on `2000-01-01` (it was `2008-01-01` up to the 5 December 2026 snapshot) and excludes the current Singapore date; each ticker returns
the observations available for that period.

A successful run saves these files in `data/raw/YYYY-MM-DD/`:

| File | Contents |
|---|---|
| `prices.parquet` | All tickers' downloaded daily OHLC and volume |
| `actions.parquet` | Nonzero dividends and stock splits supplied by Yahoo |
| `vix_history.csv` | Official historical VIX data downloaded from Cboe |
| `download_info.json` | Download settings, coverage, and any failures |

Parquet is a file format for saving tables. Pandas reads these files back into
DataFrames. Raw files preserve the downloaded values before cleaning.

The downloader retries each Yahoo ticker up to three times. A failed ticker or
Cboe download makes the snapshot incomplete. It stops if today's folder already
exists, rather than overwriting it.

**`clean.py` reads a saved snapshot and checks the data.** It reads
`prices.parquet` and `vix_history.csv`, works offline, and saves:

- `data/cleaned/YYYY-MM-DD/prices.parquet`: prices with usability flags.
- `data/cleaned/YYYY-MM-DD/issues.csv`: date, ticker, issue, and explanation.
- `data/reports/data_quality.md`: cleaning decisions, coverage, and issue counts.

Rerunning cleaning replaces these outputs. It leaves the raw files unchanged.
The cleaner does not currently use `actions.parquet` or `download_info.json`.

## Why download another VIX file?

Yahoo supplies the VIX values in our price table. Cboe's CSV supplies the
**reference dates used to check those VIX rows**.

The CSV contains `DATE`, `OPEN`, `HIGH`, `LOW`, and `CLOSE`. Cleaning uses its
`DATE` column; it does not replace or compare Yahoo's prices with Cboe's prices.
The saved CSV is required for cleaning.

Each instrument is checked against its own reference dates:

| Instrument | Reference |
|---|---|
| Singapore stocks and STI | Singapore exchange calendar (`XSES`) |
| S&P 500 | NYSE calendar (`XNYS`) |
| VIX | Observation dates in the saved Cboe CSV |

## Cleaning decisions

- **Duplicates:** keep one copy of identical rows. If rows for the same ticker
  and date disagree, drop all competing rows.
- **Missing trading dates:** add an empty row within each ticker's first and last
  downloaded dates. Leave prices missing so later calculations can see the gap.
- **Unexpected dates:** keep the row, record the issue, and mark its prices
  unusable. VIX follows its Cboe reference dates without an exception.
- **Impossible prices:** replace zero, negative, or infinite prices with missing
  values. Replace negative or infinite volume with missing; keep zero volume.
- **Missing values:** leave them missing. Do not fill prices from another day.

Flat prices and large price moves are kept. We do not check consistency between
open, high, low, and close. Thin-trading, long-gap, and corporate-action matching
checks are not implemented.

## How to read the cleaned price table

**One row represents one ticker on one date.** All stocks and indices are stacked
in the same table. There is at most one row per ticker/date, sorted by ticker
and then date. A row can contain a downloaded observation or an empty placeholder
for a missing trading day.

| Column | Meaning |
|---|---|
| `date` | Instrument's local date, without timezone information |
| `ticker` | Stock or index identifier, such as `D05.SI` or `^VIX` |
| `open` | Adjusted opening price or index level |
| `high` | Adjusted highest price or index level that day |
| `low` | Adjusted lowest price or index level that day |
| `close` | Adjusted closing price or index level |
| `volume` | Yahoo's reported volume; stock volume is shares traded. Index volume can be zero or unavailable. |
| `is_observed` | `True` = this row came from the downloaded data. `False` = cleaning added an empty row for a missing trading day. A downloaded row (`True`) can still contain missing or invalid values; check `valid_close` for its close and `valid_volume` for its volume. |
| `is_session` | `True` = this date belongs to the stock or index's reference trading dates, even if its prices are missing. `False` = the downloaded row has an unexpected date, so its prices are marked unusable. This checks trading dates, not whether the date falls between our requested start and end dates. |
| `valid_close` | `True` if the close is positive, finite, and on a reference date |
| `valid_volume` | `True` if volume is present, finite, zero or greater, and on a reference date. `False` if volume is missing or invalid, or the date is unexpected. |

For example, if DBS has Monday and Wednesday prices but Tuesday is a missing
trading day, cleaning inserts Tuesday with missing prices, `is_observed=False`,
`is_session=True`, `valid_close=False`, and `valid_volume=False`.

This cleaned table is **not the feature table**. Singapore and US instruments keep their own
dates; they do not get a shared row for every calendar day. Later calculations
must respect missing trading days and the relevant validity flags.

## What to add later

1. Review data gaps and the limitations above.
2. Re-estimate GARCH parameters in walk-forward fashion so the Monte Carlo intervals stay calibrated.
3. Add the logistic-regression contract probabilities as an agent in the C++ prediction market.

## Run locally (PowerShell)

**Flow: Download -> Clean -> Features + target -> Split labels -> `panel.parquet`.**
Run `download.py`, `clean.py`, `target.py`, then `splits.py` in that order.
`target.py` calls `features.py` automatically; do not run `features.py` separately.

Create the environment once:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Download, clean, build features and target, then label splits. Replace the example date with
your download folder's date. Skip downloading to reuse an existing snapshot:

```powershell
.\.venv\Scripts\python.exe download.py
.\.venv\Scripts\python.exe clean.py data/raw/2026-12-05
.\.venv\Scripts\python.exe target.py data/cleaned/2026-12-05
.\.venv\Scripts\python.exe splits.py data/processed/2026-12-05
```

Change `TICKERS` and `START_DATE` at the top of `download.py` when needed.

## Features and target

Execution starts at the bottom of `target.py`. It reads the cleaned prices,
calls `build_features()` in `features.py`, then calls `add_target()` and saves
`data/processed/YYYY-MM-DD/features_and_target.parquet`.

One output row represents one Singapore stock on one reference trading day.
The original cleaned columns are kept, with these additions:

| Column | Meaning |
|---|---|
| `daily_return` | Log of today's usable close divided by the previous trading day's usable close |
| `rv_1`, `rv_5`, `rv_21`, `rv_63` | Realised volatility over the latest 1, 5, 21, or 63 trading-day returns, including today |
| `range_vol_21` | Parkinson volatility from the latest 21 daily high-low ranges |
| `down_vol_21` | Volatility from negative returns over the latest 21 sessions; gains contribute zero |
| `ret_5`, `ret_21` | Log return between today's close and the close 5 or 21 sessions earlier |
| `drawdown_252` | Close / highest close over the latest 252 sessions - 1 |
| `vol_ratio_21` | Optional: today's volume / latest 21-session mean volume, including today |
| `sti_rv_5`, `sti_rv_21`, `sti_drawdown_252` | Equivalent market features calculated on STI sessions, joined by date |
| `vix` | Latest prior-date VIX close |
| `spx_ret_1`, `spx_rv_21` | Latest available S&P daily log return and 21-session realised volatility |
| `fear_premium` | `vix - spx_rv_21`, in percentage points |
| `vix_date`, `spx_date` | US source dates for verification; not model inputs |
| `target` | Realised volatility over the next 21 trading-day returns, excluding today |

RV uses squared log returns without mean subtraction:
`RV_w = 100 * sqrt((252 / w) * sum(r^2))`. Volatilities and target are annualised
percentages: `20` means 20%. Returns and drawdowns are decimals; volume ratio
is unitless. `target = rv_21.shift(-21)` within each stock; it is the answer key,
never a model input.

The output contains only `.SI` stock rows, with market features attached.
US quantities are calculated on their own session calendars, then matched
separately to the latest US date strictly before each Singapore date using
backward `merge_asof` with `allow_exact_matches=False`. Same-day STI values are
used. Missing matched observations are not replaced with older usable values.

Unexpected dates are excluded before calculations. Missing sessions stay in
place, so daily returns cannot bridge gaps. Multi-day returns use their two
endpoint closes. All rolling windows require complete data; zero average volume
produces a missing volume ratio.

Each volatility calculation needs a full window of usable returns. Incomplete
windows stay missing, including the final 21 rows' targets for each stock.
Rows are retained for inspection; each model selects its required inputs.
Feature, target, and split scripts work offline and do not train models.

The 5 December 2026 output has 133,705 stock-date rows, including 80,088 with all
features and target finite (including optional volume). Under the revised split,
78,828 of these are labelled train, validation, or test; 1,260 are labelled gap.
These counts include Thai Beverage and do not resolve its data issue.

## Time splits

`splits.py` reads the full `features_and_target.parquet`, calls `add_splits()`,
and saves `panel.parquet` beside it. All original columns and rows are retained;
only the `split` column is added. Run before filtering any missing features or
targets, so the next 21 stock sessions can be identified correctly.

| Label | Rule | All rows | All features + target finite |
|---|---|---:|---:|
| `train` | Through 2022, with target ending before 2023 | 100,557 | 51,558 |
| `validation` | 2023-2024, with target ending before 2025 | 14,400 | 13,980 |
| `test` | 2025 onward, with a target | 13,620 | 13,290 |
| `gap` | Target extends into the next split | 1,260 | 1,260 |
| `no_target` | Target is missing, regardless of date | 3,868 | 0 |

Counts are for the 5 December 2026 snapshot. Each model selects its required
finite inputs within a split; missing unused features do not disqualify a row.
Exclude `gap` and `no_target` from fitting and scoring. Fit on training data,
choose settings on validation data, and reserve testing for final evaluation.

## Pooled HAR baseline

```powershell
.\.venv\Scripts\python.exe -m models.har data/processed/2026-12-05
```

Reads `panel.parquet`, excludes Thai Beverage, and fits one scikit-learn `LinearRegression`
using `rv_1`, `rv_5`, and `rv_21` on complete training rows only. Other missing
features do not exclude a row. CapitaLand remains included. Saves validation
forecasts to `data/predictions/2026-12-05/har.parquet` with date, ticker, split,
target, model, and prediction. Predictions are annualised percentages with a
minimum of `0.000001`; test forecasts and scores are not generated.

## XGBoost

```powershell
.\.venv\Scripts\python.exe -m models.xgb data/processed/2026-12-05
.\.venv\Scripts\python.exe -m models.xgb_report data/processed/2026-12-05
```

`models.xgb` reads `panel.parquet` and fits three pooled XGBoost models on the
same rows as pooled HAR: Thai Beverage excluded, and `rv_1`, `rv_5`, `rv_21` and
`target` finite. Other missing features stay missing; XGBoost handles them. Each
model adds one feature group, so comparing them shows what the STI and the US
market data add:

| Model | Adds | Validation forecasts |
|---|---|---|
| `xgboost_stock` | Stock history: `rv_1`, `rv_5`, `rv_21`, `rv_63`, `range_vol_21`, `down_vol_21`, `ret_5`, `ret_21`, `drawdown_252`, `vol_ratio_21` | `xgboost_stock.parquet` |
| `xgboost_stock_sti` | STI: `sti_rv_5`, `sti_rv_21`, `sti_drawdown_252` | `xgboost_stock_sti.parquet` |
| `xgboost` (main) | US market: `vix`, `fear_premium`, `spx_ret_1` | `xgboost.parquet` |

Each model is fitted to variance (`target` squared) with XGBoost's gamma
objective, whose loss equals QLIKE. Tree depth (2, 3 or 4) and minimum leaf
weight (20 or 100) are chosen by validation QLIKE, with early stopping on
validation after 200 rounds without improvement. Deeper trees (6 or 8) improved
validation QLIKE by only about 1%, so the proposal's shallow trees were kept.

Training scripts save validation forecasts to `data/predictions/2026-12-05/`.
All three XGBoost models are saved as JSON files in `data/models/2026-12-05/`.
HAR is saved as `har.joblib`; `garch.joblib` contains the 29 stock models.
Training XGBoost takes about three minutes.

Running `evaluate.py` prints validation QLIKE and RMSE for HAR and GARCH only.
Its metric functions are also reused by XGBoost training and validation reporting.
Run `models.xgb_report` after the three training scripts to compare all five
models on shared validation rows, including calm/stressed days and DM tests.
It writes `data/reports/xgboost.md` and graphs in `data/reports/xgboost/`.

## Test performance

Models are fitted on training data through 2022. XGBoost settings are selected
using validation data from 2023-2024; validation is not added to fitting.
`models.test_forecasts` loads the five saved models without retraining and saves
their test predictions as Parquet files. `models.test_report` reads those files
and compares predictions with the actual targets using QLIKE and RMSE, plus
calm/stressed results and DM tests. GARCH updates its running volatility estimate
using observed returns, while its fitted parameters stay fixed.

All five models use the same 13,166 test rows: 29 stocks over 454 dates,
2 January 2025 to 21 October 2026. Lower QLIKE and RMSE are better;
RMSE is in annualised volatility percentage points.

| Model | QLIKE | RMSE |
|---|---:|---:|
| GARCH | **0.328812** | 9.480 |
| XGBoost: stock only | 0.337449 | **9.139** |
| XGBoost: stock + STI | 0.346222 | 9.998 |
| XGBoost: all features | 0.340447 | 9.926 |
| HAR | 0.366577 | 9.436 |

GARCH has the best QLIKE; stock-only XGBoost has the best RMSE. No XGBoost
variant shows a statistically significant QLIKE improvement over GARCH.
Stock-only XGBoost improves QLIKE over HAR with nominal DM p = 0.011
(before adjusting for the six comparisons). Adding market features does not
improve overall test scores over stock-only XGBoost.

```powershell
.\.venv\Scripts\python.exe -m models.test_forecasts data/processed/2026-12-05
.\.venv\Scripts\python.exe -m models.test_report data/processed/2026-12-05
```

Predictions: `data/predictions/2026-12-05/test/`.
[Full report](data/reports/xgboost_test.md), including calm/stressed results and
DM tests. Graphs: `data/reports/xgboost_test/`.

## Economic test

All five models follow one rule: start with $1,000 per stock ($29,000 total),
and invest `min(1, 18.28 / predicted volatility)` in that stock. Predictions use
annualised percentage units. The 18.28% reference comes from the median across
stocks of their median training-period `rv_21`. Trade at the next session's open;
keep remaining cash with its ticker. No borrowing, trading fees or cash interest.
Fractional shares are allowed. Buy-and-hold buys once and keeps the shares.

Use the combined daily account values to calculate:

- **Total return:** percentage gain or loss over the test period.
- **Maximum drawdown:** largest percentage fall from an earlier account peak.
- **Profitable days:** percentage of daily changes that are positive; flat days
  remain in the denominator.

| Strategy | Total return | Maximum drawdown | Profitable days |
|---|---:|---:|---:|
| XGBoost: all features | 27.91% | **7.92%** | 56.29% |
| XGBoost: stock + STI | 26.22% | 8.59% | 56.73% |
| XGBoost: stock only | 29.83% | 8.93% | 56.07% |
| GARCH | 27.80% | 9.06% | **57.17%** |
| HAR | 28.18% | 9.67% | 56.07% |
| Buy-and-hold | **35.36%** | 12.20% | 56.29% |

Buy-and-hold earns more, but every model-based strategy has a smaller drawdown.
Holding cash also reduces risk, so this alone does not prove better forecasting.
This is a follow-up simulation designed after inspecting the test results,
without trading costs; it does not establish real-world profitability.
The USD-quoted stocks use their own quoted returns, without SGD currency conversion.

```powershell
.\.venv\Scripts\python.exe -m models.economic_test data/processed/2026-12-05
```

[Economic report](data/reports/economic_test.md) and
[account-value graph](data/reports/economic_test/account_value.png).

## Existing tests

Run the offline tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The download tests count symbols from `download.TICKERS`, so they follow the ticker list.
The C++ engine has its own tests (`engine/build/engine_tests`).

## Proposal baselines, time-series analysis and crypto factors

Commands below use macOS/Linux paths (`.venv/bin/python`); on Windows use `.\.venv\Scripts\python.exe`.

```bash
.venv/bin/python -m models.baselines data/processed/2026-12-05      # historical average, last month, EWMA, per-stock HAR
.venv/bin/python crypto.py download                                  # Binance BTC/ETH daily + Hyperliquid funding
.venv/bin/python crypto.py join data/processed/2026-12-05 data/raw_crypto/2026-12-10
.venv/bin/python -m models.analysis data/processed/2026-12-05        # writes data/reports/analysis.md
```

- **Baselines 1-3 and 5 from the proposal** (`models/baselines.py`): historical average (training-period
  mean variance), last month repeats (`rv_21`), EWMA with lambda = 0.94, and HAR fitted per stock.
- **Crypto as an external factor** (`crypto.py`): BTC return and 7/21-day realised volatility, ETH 21-day
  volatility (Binance, from Aug 2017) and 7-day average BTC/ETH funding (Hyperliquid, from May 2023,
  annualised %). Each Singapore date takes the latest UTC day strictly before it; that day closes at
  08:00 SGT, before the SGX open. Funding has no training-period data, so it is only used in the factor
  regressions, not as a model input.
- **`models/analysis.py`** writes [the analysis report](data/reports/analysis.md):
  1. Time-series diagnostics: ADF stationarity, autocorrelation decay and ARCH tests per stock.
  2. All 12 forecasts on the same 13,166 test rows: QLIKE, RMSE, DM tests against GARCH and pooled HAR,
     and Mincer-Zarnowitz calibration. Includes XGBoost + crypto features and **walk-forward refits**
     (pooled HAR and stock-only XGBoost refitted every January on all targets that ended earlier).
  3. External-factor validation: does each factor (VIX, fear premium, S&P return, STI, Binance,
     Hyperliquid) explain the part of realised volatility that GARCH misses?

Headline findings: GARCH still has the lowest test QLIKE. Every simple baseline (historical average,
EWMA, last month) is significantly worse than GARCH. Adding the Binance features to XGBoost makes
test QLIKE worse (0.368 vs 0.340), even though BTC 21-day volatility correlates +0.23 with future SG
volatility, because that signal is already captured by VIX and STI. Walk-forward refitting is the
best XGBoost variant: stock-only XGBoost refitted every January reaches QLIKE 0.331 (GARCH 0.329, no
significant difference) with the lowest RMSE of any model (8.97), and beats pooled HAR (DM p = 0.001).

## ML extensions: z-scores, tree classifiers, Monte Carlo and an RL trader

```bash
.venv/bin/python -m models.ml_extensions data/processed/2026-12-05   # needs models.analysis and the engine run first
```

`models/ml_extensions.py` applies the ML-training concepts to the prediction-market question
(*will 21-day volatility exceed the stock's normal level K?*). [Full report](data/reports/ml_extensions.md).

- **Z-scores** (backward-looking only): `rv21_z` (volatility vs the stock's last year), `rv_shock_z`,
  `ret21_z`, `xs_rv21_z` (vs other stocks that day) and `vix_z`. Return z-scores show fat tails: the median
  stock has 1.6% of days beyond |z| > 3 against 0.27% for a normal distribution. When `rv21_z` > 2, the next
  month exceeds K 76% of the time against 33% when `rv21_z` < -2.
- **Ridge log-HAR** with z-score terms, penalty chosen by purged expanding-window time-series CV:
  test QLIKE 0.330 (GARCH 0.328, not significantly different) with the lowest RMSE of any model (8.73);
  significantly better than pooled HAR (DM p = 0.004).
- **Logistic regression, decision tree and random forest** predict P(RV > K) directly. On the engine's
  638 test contracts, logistic regression has the best Brier score (0.211), beating the market consensus
  (0.220) and the best engine agent (0.214). The single tree is worst (0.232).
- **Monte Carlo**: GARCH(1,1) filtered historical simulation (5,000 paths per contract, resampled
  standardised residuals), alone and recentred on the XGBoost forecast. Its 90% interval covers 84% of
  test outcomes: fixed 2022 parameters understate uncertainty.
- **Q-learning agent** trained on 2023-24 contracts trades on the Monte Carlo edge, the random forest's
  edge and the volatility regime. It is profitable on test (+$189, t = 1.5) but does not beat a simple
  rule that trades the logistic regression's edge (+$427, t = 2.6). Only 22 listing dates: treat P&L as indicative.

The run also writes `web/public/ml_results.json`, which the dashboard's **ML lab** tab reads directly (a static
research snapshot, so no Supabase table is needed). Rerun the module and redeploy the web app to refresh it.
Test a local build's UI with `E2E_SITE=http://localhost:5173 .venv/bin/python e2e/run_e2e.py --only ui`.

## Training-window study

```bash
.venv/bin/python -m models.window_study data/processed/2026-12-10
cd engine && ./build/volengine all data_windows out_windows && cd ..
.venv/bin/python -m models.window_study data/processed/2026-12-10 --skip-fit   # adds engine results
```

Pooled HAR and the main XGBoost model are refitted every January from 2019 to 2026 with five training
windows: the last 3, 5 or 10 years, everything since 2008, or everything since 2000. The window is
chosen on 2019-2024 forecasts; 2025-2026 is a holdout. [Full report](data/reports/window_study.md).

| Window | XGBoost QLIKE 2019-24 | XGBoost 2025-26 | HAR 2019-24 | HAR 2025-26 |
|---|---:|---:|---:|---:|
| 3 years | 0.404 | 0.356 | 0.412 | 0.373 |
| 5 years | 0.389 | 0.349 | 0.402 | 0.367 |
| 10 years | 0.356 | 0.336 | 0.402 | 0.369 |
| Since 2008 | **0.341** | **0.332** | 0.379 | 0.367 |
| Since 2000 | 0.342 | 0.344 | **0.357** | **0.349** |

Longer windows win. Short rolling windows forecast worst, mainly in 2020, because they had not seen a
crisis. XGBoost does best with data since 2008; adding the coarser 2000-2007 data slightly hurts it.
The simpler HAR benefits from the extra crisis history. None of the holdout differences is
statistically significant. In the prediction market every XGBoost window profits and every HAR window
loses (10-year XGBoost earns the most).

## S&P 500 since 1965: market eras and training windows

```bash
.venv/bin/python -m models.long_history data/raw_long/sp500_1965.parquet
```

Free daily data for STI stocks starts in 2000, so the 60-year questions use the S&P 500 (from 1965).
[Report](data/reports/long_history.md). For forecasts made in 2008-2026, HAR trained only on data since
2000 beats HAR trained on everything since 1965 (QLIKE 0.411 vs 0.432, DM p = 0.021): pre-2000 data now
hurts. Volatility also reacts faster to recent shocks than it used to (weekly HAR coefficient about 0.1
before 2000, 0.34-0.38 since), consistent with electronic and high-frequency trading. The STI models
should therefore train on roughly the last two decades, which matches the SG window study.

## Production models (retrained with the best windows)

```bash
.venv/bin/python -m models.production data/processed/2026-12-10
```

Following the window studies, the deployed XGBoost is trained on all rows since 2008 and the pooled HAR
on all rows since 2000, each up to the last 21-session target that has ended (20 November 2026). They are
saved in `data/models/2026-12-10/` (`production.json` records the windows and row counts) and used by
`pipeline/daily.py`. The best walk-forward versions also join the test comparison and the prediction
market: XGBoost walk-forward since 2008 has QLIKE 0.332 and the best Brier score in the market (0.214).
HAR since 2000 improves from 0.367 to 0.349.

The daily job never rewrites a logged forecast. Stored rows keep their prediction and model version and
only gain realised volatility and QLIKE, so the live record stays honest across model changes.

## C++ engine: backtester and volatility prediction market

```bash
cmake -S engine -B engine/build && cmake --build engine/build -j
./engine/build/engine_tests
cd engine && ./build/volengine all data out     # inputs come from models.analysis
```

- **Backtester** (`engine/src/backtest.cpp`): the proposal's economic test. Hold the full amount when a
  stock's forecast is at or below its normal (median training) volatility, otherwise scale to
  normal / forecast. Rebalance every 21 sessions, pay 0.1% on traded notional, and trade at the next
  open using the previous close's forecast. Also runs the existing daily `min(1, 18.28 / forecast)` rule
  with costs, and buy-and-hold. Reports return, annual volatility, Sharpe, maximum drawdown and turnover.
- **Prediction market** (`engine/src/market.cpp`, `orderbook.cpp`): every 21 sessions each stock lists a
  binary contract, *"will realised 21-day volatility exceed this stock's normal level?"* Each model is a
  trading agent: it turns its forecast into a probability with a lognormal error whose width it learns
  only from settled contracts, then quotes in a price-time priority order book. Contracts settle on the
  realised target. Agent P&L (zero-sum) and Brier scores show which forecasts carry information that
  the market consensus lacks. In the test period, walk-forward stock-only XGBoost earned the most and
  the historical average lost the most.

Outputs: `engine/out/backtest_summary.csv`, `backtest_values.csv`, `market_agents.csv`, `market_contracts.csv`.

## Deployment: Supabase, GitHub Actions and Vercel

- `supabase/migrations/20261210000000_init.sql`: tables `forecasts`, `pipeline_runs`, `model_metrics`,
  `backtests`, `backtest_values` and `market_agents`, plus the views `latest_forecasts` and `live_accuracy`.
  Row-level security allows public reads only; writes need the secret key.
- `pipeline/daily.py`: the daily job (`.github/workflows/daily.yml`, 18:00 SGT on weekdays). It downloads,
  validates (rejects incomplete or stale data), cleans, builds features, forecasts with the saved XGBoost
  and HAR models, and upserts the last 60 sessions. Older forecasts pick up their realised volatility
  and QLIKE automatically, which gives the live record. `--dry-run` skips the database.
  It treats a Singapore "session" with no usable SG closes at all as a holiday (e.g. 23 Nov 2026, listed
  by the XSES calendar). The research snapshot still contains that empty session.
- `pipeline/upload_results.py`: uploads test metrics, backtests and market results for the dashboard.
- `web/`: Vercel project, deployed at https://sti-volatility.vercel.app. A React + TypeScript dashboard
  (Vite, Tailwind, Recharts) with forecasts, model accuracy, backtest and prediction-market tabs, and
  the API `/api/forecasts/latest`, `/api/forecast/{ticker}`, `/api/history/{ticker}`, `/api/research` and
  `/api/backtest-values`. Vercel only reads Supabase. Run locally with `cd web && npm install && npm run dev`.

One-time setup:

```bash
supabase login
supabase link --project-ref schzsapprnhfqagkxoty    # asks for the database password
supabase db push                                    # applies the migration
# put SUPABASE_SECRET_KEY in .env (see .env.example), then:
.venv/bin/python -m pipeline.daily
.venv/bin/python -m pipeline.upload_results data/processed/2026-12-05
cd web && vercel login && vercel link
vercel env add SUPABASE_URL && vercel env add SUPABASE_PUBLISHABLE_KEY
vercel --prod
```

GitHub repository secrets for the workflow: `SUPABASE_URL` and `SUPABASE_SECRET_KEY`.

## End-to-end tests

```bash
.venv/bin/python e2e/run_e2e.py              # all stages (needs network, Chrome and .env)
.venv/bin/python e2e/run_e2e.py --skip live  # pipeline and C++ engine only
```

The suite checks every stage in the order data flows through the system:
- **pipeline:** a fresh download, cleaning, features and production-model forecasts.
- **engine:** the C++ build, unit tests, backtests and a zero-sum prediction market.
- **database:** Supabase completeness and integrity.
- **api:** every deployed endpoint, including rejection of bad input.
- **ui:** each dashboard tab rendered in headless Chrome, in light and dark mode.

It prints PASS or FAIL per check and exits with the number of failures.

## When can we use a row's prices?

For calculations using closing prices, require `valid_close=True`. If it is
`False`, the close is missing, zero, negative, or infinite, or its date is outside
the reference trading dates. It already requires `is_session=True`, so that
does not need to be checked separately.

For calculations using volume, require `valid_volume=True`. If it is `False`,
volume is missing, negative, or infinite, or its date is outside the reference
trading dates. Zero volume passes this check; it does not prove that an index
has meaningful trading volume. Volume comes from `prices.parquet`, not
`actions.parquet`.

The two flags are independent: a row can have a usable close but missing volume,
or usable volume but a missing close. A calculation needing both must require
both `valid_close=True` and `valid_volume=True`.

`is_observed` explains where the row came from. If it is `False`, the row was
added with missing prices and volume, so both validity flags are `False`. If it
is `True`, still check the relevant validity flag: a downloaded row can contain
bad or missing values.

Neither validity flag checks open, high, or low. Range volatility separately
requires finite, positive high and low with high >= low.

For returns, both the current and previous expected trading day's closes must
be usable. Keep missing trading-day rows visible so a calculation does not
mistake a move across several trading days for a one-day return.
