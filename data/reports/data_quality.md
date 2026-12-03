# Data quality

Snapshot: `2026-12-03`

## Cleaning decisions

- Keep one copy of exact duplicates. Drop all conflicting rows for the same ticker and date.
- Add empty rows for missing trading sessions. Do not fill missing prices.
- Replace zero, negative, or infinite prices and negative/infinite volumes with missing. Keep zero volume.
- valid_volume is true when volume is present, finite, nonnegative, and on a reference date. It is independent of valid_close.
- Keep dates outside the reference dates, but mark them unusable. VIX uses dates published in Cboe's saved history.

## Data coverage

| Ticker | Rows | Usable closes |
|---|---:|---:|
| D05.SI | 4758 | 4743 |
| O39.SI | 4758 | 4743 |
| U11.SI | 4758 | 4743 |
| Z74.SI | 4758 | 4743 |
| ^GSPC | 4760 | 4760 |
| ^STI | 4758 | 4727 |
| ^VIX | 4936 | 4763 |

## Issues

| Issue | Count | Explanation |
|---|---:|---|
| missing_price | 199 | Retained source row has missing OHLC values; left missing. |
| calendar_mismatch | 182 | Date outside reference dates; retained, but marked unusable. |
| missing_session | 30 | Expected trading day had no retained row; added an empty row. |

Check valid_close for closes and valid_volume for volume. Review issues.csv before modelling. Raw files are unchanged.
Issue counts can overlap. VIX date matching does not verify Yahoo's prices against Cboe's prices.
