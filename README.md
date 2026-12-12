# A VIX for Singapore Stocks

Forecasts of how volatile each Straits Times Index stock will be over the next 21 trading days.

**[Live dashboard](https://sti-volatility.vercel.app)** (updated after every SGX close) ·
**[Research paper](docs/paper.pdf)** · **[Setup guide](docs/setup.md)**

## Results

Tested on 13,166 stock-days, January 2025 to October 2026. Lower is better.

| Model | QLIKE | RMSE |
|---|---:|---:|
| GARCH(1,1) | **0.329** | 9.48 |
| XGBoost, stock history, refitted yearly | 0.331 | **8.97** |
| XGBoost, all features | 0.340 | 9.93 |
| HAR, pooled | 0.367 | 9.44 |
| Last month repeats | 0.579 | 11.08 |

- **Accuracy:** GARCH and yearly-refitted XGBoost are statistically tied. STI, US and crypto features did not help.
- **Portfolio:** scaling positions by forecast volatility reduced drawdowns, but also returns.
- **Probabilities:** logistic regression best predicted whether a stock's volatility would exceed its normal level.

## Quick start

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests       # offline tests
.venv/bin/python -m pipeline.daily --dry-run         # today's forecasts, without the database
```

On Windows, use `.\.venv\Scripts\python.exe`. The [setup guide](docs/setup.md) covers reproducing the research and deploying.

## Repository

| Path | Purpose |
|---|---|
| `download.py` → `clean.py` → `target.py` → `splits.py` | Build the dataset, in that order |
| `models/` | Forecasting models, evaluation and studies |
| `engine/` | C++ backtester and volatility prediction market |
| `pipeline/`, `supabase/` | Daily forecast job and database |
| `web/` | React dashboard and API |
| `data/reports/` | Generated results |
| `docs/` | Paper, its source and the setup guide |

## Known limitations

- Thai Beverage (`Y92.SI`) is excluded from modelling because of unresolved jumps in its adjusted prices.
- Using today's index members throughout history introduces survivorship bias.
- The test period is short, so trading results are indicative only. This is not investment advice.
