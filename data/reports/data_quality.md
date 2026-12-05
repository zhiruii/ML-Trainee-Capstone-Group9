# Data quality

Snapshot: `2026-12-05`

## Cleaning decisions

- Keep one copy of exact duplicates. Drop all conflicting rows for the same ticker and date.
- Add empty rows for missing trading sessions. Do not fill missing prices.
- Replace zero, negative, or infinite prices and negative/infinite volumes with missing. Keep zero volume.
- valid_volume is true when volume is present, finite, nonnegative, and on a reference date. It is independent of valid_close.
- Keep dates outside the reference dates, but mark them unusable. VIX uses dates published in Cboe's saved history.

## Data coverage

| Ticker | Rows | Usable closes |
|---|---:|---:|
| 5E2.SI | 4760 | 4745 |
| 9CI.SI | 1310 | 1309 |
| A17U.SI | 4760 | 4745 |
| AJBU.SI | 3009 | 3004 |
| BN4.SI | 4760 | 4745 |
| BS6.SI | 4760 | 4745 |
| BUOU.SI | 2630 | 2626 |
| C09.SI | 4760 | 4745 |
| C38U.SI | 4760 | 4745 |
| C6L.SI | 4760 | 4745 |
| D01.SI | 4760 | 4745 |
| D05.SI | 4760 | 4745 |
| F34.SI | 4760 | 4745 |
| G13.SI | 4760 | 4745 |
| H78.SI | 4760 | 4745 |
| J36.SI | 4760 | 4745 |
| J69U.SI | 4760 | 4745 |
| M44U.SI | 4760 | 4745 |
| ME8U.SI | 4051 | 4043 |
| N2IU.SI | 3922 | 3914 |
| O39.SI | 4760 | 4745 |
| S58.SI | 4760 | 4745 |
| S63.SI | 4760 | 4745 |
| S68.SI | 4760 | 4745 |
| U11.SI | 4760 | 4745 |
| U14.SI | 4760 | 4745 |
| U96.SI | 4760 | 4745 |
| V03.SI | 4760 | 4745 |
| Y92.SI | 4760 | 4745 |
| Z74.SI | 4760 | 4745 |
| ^GSPC | 4762 | 4762 |
| ^STI | 4760 | 4729 |
| ^VIX | 4938 | 4765 |

## Issues

| Issue | Count | Explanation |
|---|---:|---|
| calendar_mismatch | 367 | Date outside reference dates; retained, but marked unusable. |
| missing_price | 225 | Retained source row has missing OHLC values; left missing. |
| missing_session | 160 | Expected trading day had no retained row; added an empty row. |

Check valid_close for closes and valid_volume for volume. Review issues.csv before modelling. Raw files are unchanged.
Issue counts can overlap. VIX date matching does not verify Yahoo's prices against Cboe's prices.
