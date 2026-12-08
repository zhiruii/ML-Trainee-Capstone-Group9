# A VIX for Singapore Stocks

We are preparing historical data to predict individual Singapore stocks'
future 21-trading-day volatility. Downloading, cleaning, all three feature groups,
the target, and time split labels are implemented for 30 stocks. Pooled HAR is
implemented; GARCH and evaluation come next.

## Known data limitations (reviewed 5 December 2026)

- **Thai Beverage (`Y92.SI`): unresolved adjusted-price discrepancy.** The saved
  `close` values are adjusted prices (`auto_adjust=True`). On 4 May 2009, the
  downloaded adjusted close increased approximately 1,800% while the unadjusted
  close stayed at SGD 0.19. On 3 February 2023, the adjusted series increased
  approximately 172.55%. Dividend adjustments can explain differences between
  adjusted and unadjusted returns, but these magnitudes remain unresolved.
  Repeated jumps coincide with dividend dates and can distort return-based
  features and forward volatility targets. **Thai Beverage remains included by
 for now.**
  **Our feature calculations use the adjusted `close`, not the unadjusted close.**
  Unadjusted closes were inspected only for comparison during the investigation;
  they are not used as feature inputs. The comparison is recorded here as an
  unresolved data discrepancy, and no exclusion or correction has been applied.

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
starts on `2008-01-01` and excludes the current Singapore date; each ticker returns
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
2. Train baselines and compare models with and without market features.
3. Add Supabase, serving, and the economic backtest later.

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
Rows are retained for inspection; model-specific feature selection is not yet
implemented. Feature, target, and split scripts work offline and do not train models.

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

Forecasts are annualised percentages, saved to `data/predictions/2026-12-05/` in
the same format as `har.parquet`, so `evaluate.py` can score them. The main model
is saved to `data/models/2026-12-05/xgboost.json`. Test forecasts and scores are
not generated. Training takes about three minutes.

Run `models.xgb_report` after `models.har`, `models.garch` and `models.xgb`. It
scores every model with `evaluate.py` on the forecasts they all share, reports
calm and stressed days (VIX above 25) separately, and runs a Diebold-Mariano test
of XGBoost against each baseline. It writes the tables to `data/reports/xgboost.md`
and the figures to `data/reports/xgboost/`.

## Existing tests

Run the offline tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Two existing download tests still hard-code the former seven-symbol total and
need updating for the expanded 33-symbol list.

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
