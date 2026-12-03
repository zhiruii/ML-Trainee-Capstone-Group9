# A VIX for Singapore Stocks

We are preparing historical data to predict individual Singapore stocks'
future volatility. Downloading and cleaning are implemented. Features, targets,
and models come next.

## Current tickers

| Ticker | What it represents | Purpose |
|---|---|---|
| `D05.SI` | DBS | Stock whose volatility we want to predict |
| `O39.SI` | OCBC | Stock whose volatility we want to predict |
| `U11.SI` | UOB | Stock whose volatility we want to predict |
| `Z74.SI` | Singtel | Stock whose volatility we want to predict |
| `^STI` | Straits Times Index | Singapore market context |
| `^VIX` | Cboe Volatility Index | US expected volatility input |
| `^GSPC` | S&P 500 Index | US stock market context |

These are four starter stocks, not the full STI stock list. The three indices
provide potential inputs; we are predicting volatility for the individual stocks.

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

This is **not yet a feature table**. Singapore and US instruments keep their own
dates; they do not get a shared row for every calendar day. Later calculations
must respect missing trading days and the relevant validity flags.

## What to add later

1. Confirm the stock universe and add the remaining 26 STI stock tickers if we
   use all 30 constituents. Decide how historical membership will be handled.
2. Compute returns and the proposed 1-, 5-, 21-, and 63-day volatility features,
   plus the next-21-trading-day volatility target.
3. Match US inputs to Singapore prediction dates using only information available
   at prediction time, then train and compare baseline models.
4. Store the agreed historical data and predictions in Supabase when needed.
5. Add the economic backtest after the modelling pipeline works.

## Run locally (PowerShell)

Create the environment once:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Download, then clean the chosen snapshot. Replace the example date with your
download folder's date:

```powershell
.\.venv\Scripts\python.exe download.py
.\.venv\Scripts\python.exe clean.py data/raw/2026-12-03
```

Change `TICKERS` and `START_DATE` at the top of `download.py` when needed.
Run the offline tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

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

Neither validity flag checks open, high, or low. Later features using those
fields will need checks for the specific values they use.

For returns, both the current and previous expected trading day's closes must
be usable. Keep missing trading-day rows visible so a calculation does not
mistake a move across several trading days for a one-day return.
