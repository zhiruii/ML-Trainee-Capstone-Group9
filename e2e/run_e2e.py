"""End-to-end checks across the whole system, in the order data flows through it.

    .venv/bin/python e2e/run_e2e.py              # all stages
    .venv/bin/python e2e/run_e2e.py --skip live  # offline stages only

Stages
  pipeline  Download fresh prices, clean, build features, forecast with the production models (dry run).
  engine    Build the C++ engine, run its unit tests, run the backtester and prediction market on the
            exported test data, and check the outputs are well formed and consistent.
  database  Supabase: tables populated, one row per stock per model per session, logged forecasts intact.
  api       The deployed Vercel API: every endpoint returns the expected shape; bad input is rejected.
  ui        The deployed dashboard rendered in headless Chrome: each tab shows its data.

Each check prints PASS or FAIL; the exit code is the number of failures.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SITE = os.environ.get("E2E_SITE", "https://sti-volatility.vercel.app")  # e.g. http://localhost:5173 to test a local build
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
EXPECTED_STOCKS = 29
failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{f'  ({detail})' if detail else ''}")
    if not ok:
        failures.append(name)


def get(path: str):
    try:
        with urllib.request.urlopen(f"{SITE}{path}", timeout=60) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, None


# ------------------------------------------------------------------------------------------ stages
def stage_pipeline() -> None:
    print("\n[pipeline] download → clean → features → production models (dry run)")
    import numpy as np
    from pipeline.daily import build_forecasts
    with tempfile.TemporaryDirectory() as tmp:
        f = build_forecasts(Path(tmp))
    latest = f["date"].max()
    today = f.loc[f["date"].eq(latest)]
    check("forecasts for every stock and model on the latest session",
          today.groupby("model")["ticker"].nunique().eq(EXPECTED_STOCKS).all() and set(today["model"]) == {"xgboost", "har"},
          f"latest {latest:%Y-%m-%d}")
    check("forecasts are finite and positive", bool(np.isfinite(f["prediction"]).all() and f["prediction"].gt(0).all()))
    check("forecasts are in a plausible range (3%-150% annualised)",
          bool(f["prediction"].between(3, 150).all()), f"{f['prediction'].min():.1f}-{f['prediction'].max():.1f}")


def stage_engine() -> None:
    print("\n[engine] C++ build, unit tests, backtester and prediction market")
    build = ROOT / "engine" / "build"
    r = subprocess.run(f'cmake -S "{ROOT/"engine"}" -B "{build}" -DCMAKE_BUILD_TYPE=Release && cmake --build "{build}" -j',
                       shell=True, capture_output=True, text=True)
    check("engine builds", r.returncode == 0, r.stderr[-200:] if r.returncode else "")
    r = subprocess.run([str(build / "engine_tests")], capture_output=True, text=True)
    check("engine unit tests", r.returncode == 0, (r.stdout + r.stderr).strip()[-120:])
    with tempfile.TemporaryDirectory() as out:
        r = subprocess.run([str(build / "volengine"), "all", str(ROOT / "engine" / "data"), out], capture_output=True, text=True)
        check("volengine runs", r.returncode == 0, r.stderr[-200:])
        agents = list(csv.DictReader(open(Path(out) / "market_agents.csv")))
        summary = list(csv.DictReader(open(Path(out) / "backtest_summary.csv")))
        contracts = list(csv.DictReader(open(Path(out) / "market_contracts.csv")))
    models = {row["model"] for row in csv.DictReader(open(ROOT / "engine" / "data" / "forecasts.csv"))}
    check("one market agent per model", {a["model"] for a in agents} == models, f"{len(agents)} agents")
    pnl = sum(float(a["pnl"]) for a in agents)
    check("market is zero-sum", abs(pnl) < 0.01, f"total P&L {pnl:+.4f}")
    check("contracts settle to 0 or 1 with probabilities in (0, 1)",
          all(c["outcome"] in ("0", "1") and 0 < float(c["market_prob"]) < 1 for c in contracts), f"{len(contracts)} contracts")
    check("every model backtested under both rules, plus buy and hold",
          len(summary) == 2 * len(models) + 1, f"{len(summary)} rows")
    check("backtest metrics are sane",
          all(0 <= float(s["max_drawdown"]) < 1 and float(s["annual_vol"]) > 0 for s in summary))


def stage_database() -> None:
    print("\n[database] Supabase contents")
    from collections import Counter
    from pipeline.supabase_client import Supabase
    db = Supabase()
    rows = db.select_all("forecasts?select=forecast_date,ticker,model,prediction,model_version,realised,qlike")
    per = Counter((r["forecast_date"], r["model"]) for r in rows)
    check("29 stocks per session and model", set(per.values()) == {EXPECTED_STOCKS}, f"{len(rows)} rows, {len(per)} groups")
    check("no duplicate forecasts", len({(r["forecast_date"], r["ticker"], r["model"]) for r in rows}) == len(rows))
    scored = [r for r in rows if r["realised"] is not None]
    check("scored forecasts have QLIKE", all(r["qlike"] is not None and r["qlike"] >= 0 for r in scored), f"{len(scored)} scored")
    runs = db.select_all("pipeline_runs?select=status&order=id.desc&limit=1")
    check("latest pipeline run succeeded", bool(runs) and runs[0]["status"] == "success")
    for table, minimum in [("model_metrics", 10), ("backtests", 20), ("market_agents", 10)]:
        n = len(db.select_all(f"{table}?select=*"))
        check(f"{table} populated", n >= minimum, f"{n} rows")


def stage_api() -> None:
    print(f"\n[api] {SITE}/api")
    s, d = get("/api/forecasts/latest")
    check("/api/forecasts/latest", s == 200 and d["latest_session"] and len(d["forecasts"]) == 2 * EXPECTED_STOCKS,
          f"{s}, {len(d['forecasts']) if d else 0} forecasts")
    s, d = get("/api/forecast/D05.SI")
    check("/api/forecast/{ticker}", s == 200 and {r["model"] for r in d} == {"xgboost", "har"})
    s, d = get("/api/history/D05.SI?days=30")
    check("/api/history/{ticker}", s == 200 and 0 < len(d) <= 60 and all("prediction" in r for r in d), f"{len(d) if d else 0} rows")
    s, d = get("/api/research")
    check("/api/research", s == 200 and all(k in d for k in ("metrics", "backtests", "market", "live")))
    s, d = get("/api/backtest-values")
    check("/api/backtest-values returns all rows (past the 1,000-row page)", s == 200 and len(d) > 1000, f"{len(d) if d else 0} rows")
    for bad in ["/api/forecast/XYZ", "/api/history/D05.SI%3Bdrop"]:
        s, _ = get(bad)
        check(f"rejects {bad}", s == 400, str(s))


def stage_ui() -> None:
    print(f"\n[ui] {SITE} in headless Chrome")
    expectations = {
        "forecasts": ["STI Volatility Outlook", "Data Pulled", "Next-month volatility by stock", "Seatrium"],
        "models": ["QLIKE on unseen test data", "GARCH(1,1)", "Live track record"],
        "backtest": ["Account value", "Buy and hold", "Strategy comparison"],
        "market": ["How the market works", "Agent leaderboard", "XGBoost (stock), walk-forward"],
        "ml": ["Volatility regimes by z-score", "Contract probability accuracy", "Monte Carlo simulation", "Q-learning agent", "Decision tree depth"],
    }
    for theme in ["light", "dark"]:
        for tab, words in expectations.items():
            r = subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--virtual-time-budget=15000", "--dump-dom",
                                f"{SITE}/?theme={theme}#{tab}"], capture_output=True, text=True, timeout=120)
            dom = r.stdout
            missing = [w for w in words if w.replace("&", "&amp;") not in dom and w not in dom]
            dark_ok = ('class="dark"' in dom) == (theme == "dark")
            check(f"{tab} tab ({theme})", not missing and dark_ok and "Could not load" not in dom,
                  f"missing {missing}" if missing else ("theme class wrong" if not dark_ok else ""))


STAGES = {"pipeline": stage_pipeline, "engine": stage_engine, "database": stage_database,
          "api": stage_api, "ui": stage_ui}
LIVE = {"database", "api", "ui"}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", choices=STAGES)
    parser.add_argument("--skip", nargs="*", default=[], help="stage names, or 'live' for database/api/ui")
    args = parser.parse_args()
    skip = set(args.skip) | (LIVE if "live" in args.skip else set())
    for name, stage in STAGES.items():
        if (args.only and name not in args.only) or name in skip:
            continue
        try:
            stage()
        except Exception as e:  # a crashed stage is one failure, the rest still run
            check(f"{name} stage ran", False, f"{type(e).__name__}: {e}")
    print(f"\n{'All checks passed' if not failures else f'{len(failures)} failed: ' + ', '.join(failures)}")
    sys.exit(len(failures))
