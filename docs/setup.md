# Setup and operations

Commands use macOS/Linux paths. On Windows, replace `.venv/bin/python` with `.\.venv\Scripts\python.exe`.
Run everything from the repository root.

## Install

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cmake -S engine -B engine/build && cmake --build engine/build -j
```

## Build a dataset

```bash
.venv/bin/python download.py                          # data/raw/<today>/; stops if the folder exists
.venv/bin/python clean.py data/raw/2026-12-10         # data/cleaned/ and data/reports/data_quality.md
.venv/bin/python target.py data/cleaned/2026-12-10    # features + target (calls features.py)
.venv/bin/python splits.py data/processed/2026-12-10  # panel.parquet with split labels
```

Use your own download date. Skip the download to reuse a saved snapshot. Tickers and the start date are set at the
top of `download.py`. Only the download needs a network connection. If any ticker or the Cboe file fails, the snapshot
is marked incomplete in `download_info.json`.

## Reproduce the research

Order matters: later steps read earlier outputs.

```bash
S=data/processed/2026-12-05     # main comparison
W=data/processed/2026-12-10     # history from 2000

# Core models, validation and test
.venv/bin/python -m models.garch $S
.venv/bin/python -m models.har $S
.venv/bin/python -m models.xgb $S                     # about three minutes
.venv/bin/python -m models.xgb_report $S
.venv/bin/python -m models.test_forecasts $S
.venv/bin/python -m models.test_report $S
.venv/bin/python -m models.economic_test $S
.venv/bin/python -m models.baselines $S

# Training windows and production models
.venv/bin/python -m models.window_study $W
(cd engine && ./build/volengine all data_windows out_windows)
.venv/bin/python -m models.window_study $W --skip-fit # adds the engine results
.venv/bin/python -m models.long_history data/raw_long/sp500_1965.parquet
.venv/bin/python -m models.production $W

# Crypto factors, full comparison, C++ engine and ML extensions
.venv/bin/python crypto.py download
.venv/bin/python crypto.py join $S data/raw_crypto/2026-12-10
.venv/bin/python -m models.analysis $S                # also writes engine/data/
(cd engine && ./build/volengine all data out)
.venv/bin/python -m models.ml_extensions $S           # also writes web/public/ml_results.json
```

Reports are written to `data/reports/`, forecasts to `data/predictions/` and models to `data/models/`.

## Deploy

One-time setup:

```bash
supabase login
supabase link --project-ref schzsapprnhfqagkxoty    # asks for the database password
supabase db push
# copy .env.example to .env and fill it in, then:
.venv/bin/python -m pipeline.daily                  # --dry-run skips the database
.venv/bin/python -m pipeline.upload_results data/processed/2026-12-05
cd web && vercel login && vercel link
vercel env add SUPABASE_URL && vercel env add SUPABASE_PUBLISHABLE_KEY
vercel --prod
```

Add `SUPABASE_URL` and `SUPABASE_SECRET_KEY` as GitHub repository secrets. The workflow in
`.github/workflows/daily.yml` then runs `pipeline.daily` at 18:00 SGT on weekdays and tests every pull request.

- **Database:** tables `forecasts`, `pipeline_runs`, `model_metrics`, `backtests`, `backtest_values` and
  `market_agents`; views `latest_forecasts` and `live_accuracy`. Public access is read-only.
- **API:** `/api/forecasts/latest`, `/api/forecast/{ticker}`, `/api/history/{ticker}`, `/api/research` and
  `/api/backtest-values`.
- **Daily job:** updates the latest 60 sessions. Dates on which no Singapore stock traded are treated as holidays.
- **ML lab tab:** reads `web/public/ml_results.json`, so redeploy the site after rerunning `models.ml_extensions`.

Run the dashboard locally with `cd web && npm install && npm run dev`.

## Test

```bash
.venv/bin/python -m unittest discover -s tests -v    # offline unit tests
./engine/build/engine_tests                          # C++ engine
.venv/bin/python e2e/run_e2e.py                      # every stage; needs network, Chrome and .env
.venv/bin/python e2e/run_e2e.py --skip live          # pipeline and engine only
E2E_SITE=http://localhost:5173 .venv/bin/python e2e/run_e2e.py --only ui    # local dashboard
```
