# Data quality

Snapshot: `2026-12-10`

## Cleaning decisions

- Keep one copy of exact duplicates. Drop all conflicting rows for the same ticker and date.
- Add empty rows for missing trading sessions. Do not fill missing prices.
- Replace zero, negative, or infinite prices and negative/infinite volumes with missing. Keep zero volume.
- valid_volume is true when volume is present, finite, nonnegative, and on a reference date. It is independent of valid_close.
- Keep dates outside the reference dates, but mark them unusable. VIX uses dates published in Cboe's saved history.

## Data coverage

| Ticker | Rows | Usable closes |
|---|---:|---:|
| 5E2.SI | 5336 | 5312 |
| 9CI.SI | 1313 | 1312 |
| A17U.SI | 5335 | 5311 |
| AJBU.SI | 3012 | 3007 |
| BN4.SI | 4932 | 4917 |
| BS6.SI | 4941 | 4926 |
| BUOU.SI | 2633 | 2629 |
| C09.SI | 6827 | 6755 |
| C38U.SI | 4801 | 4786 |
| C6L.SI | 6827 | 6755 |
| D01.SI | 6827 | 6755 |
| D05.SI | 6827 | 6755 |
| F34.SI | 5132 | 5115 |
| G13.SI | 6827 | 6755 |
| H78.SI | 6827 | 6755 |
| J36.SI | 6827 | 6755 |
| J69U.SI | 4800 | 4785 |
| M44U.SI | 4800 | 4785 |
| ME8U.SI | 4054 | 4046 |
| N2IU.SI | 3925 | 3917 |
| O39.SI | 6827 | 6755 |
| S58.SI | 6827 | 6755 |
| S63.SI | 6827 | 6755 |
| S68.SI | 6594 | 6529 |
| U11.SI | 6827 | 6755 |
| U14.SI | 6827 | 6755 |
| U96.SI | 6827 | 6755 |
| V03.SI | 6827 | 6755 |
| Y92.SI | 5166 | 5149 |
| Z74.SI | 5563 | 5537 |
| ^GSPC | 6775 | 6775 |
| ^STI | 6827 | 6739 |
| ^VIX | 7028 | 6778 |

## Issues

| Issue | Count | Explanation |
|---|---:|---|
| calendar_mismatch | 1381 | Date outside reference dates; retained, but marked unusable. |
| missing_price | 374 | Retained source row has missing OHLC values; left missing. |
| missing_session | 160 | Expected trading day had no retained row; added an empty row. |

Check valid_close for closes and valid_volume for volume. Review issues.csv before modelling. Raw files are unchanged.
Issue counts can overlap. VIX date matching does not verify Yahoo's prices against Cboe's prices.
