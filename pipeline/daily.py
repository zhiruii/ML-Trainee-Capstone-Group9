"""Daily forecast job (proposal section VI). Runs after SGX close in GitHub Actions.

1. Download fresh prices (Yahoo) and Cboe VIX dates, with the existing retries.
2. Validate: reject incomplete, empty or stale downloads.
3. Clean and compute features as of each day's close.
4. Load the saved XGBoost (main) and pooled HAR models and forecast every stock.
5. Upsert the latest LOOKBACK sessions of forecasts into Supabase. Forecasts made 21+ sessions ago
   now have a realised target, so re-upserting them scores the live record automatically.

    python -m pipeline.daily [--dry-run]
"""

import argparse
import json
import tempfile
import traceback
from datetime import datetime, time, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from clean import clean_snapshot
from download import SG_TIME, download_snapshot
from models.har import FEATURES as HAR_FEATURES, predict_har
from models.xgb import predict_xgboost
from target import add_target
from features import build_features

PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_SNAPSHOT = "2026-12-10"  # trained by models.production (XGBoost since 2008, HAR since 2000)
EXCLUDED = "Y92.SI"
LOOKBACK_SESSIONS = 60
MAX_STALENESS_DAYS = 5
# SGX closes at 17:00 SGT (closing routine to about 17:06). After this time today's daily bar is final.
SESSION_FINAL_AFTER = time(17, 30)


def model_version(model: str) -> str:
    return f"{model}-{MODEL_SNAPSHOT}"


def download_end(now: datetime) -> str:
    """Exclusive end date for the download, in Singapore time.

    After SESSION_FINAL_AFTER, today's session is complete, so the end is tomorrow. Earlier in the day
    (a catch-up run the next morning, or during trading) today is excluded, so a partial bar is never used.
    """
    local = now.astimezone(SG_TIME)
    today = local.date()
    return (today + timedelta(days=1) if local.time() >= SESSION_FINAL_AFTER else today).isoformat()


def drop_unlisted_holidays(cleaned: pd.DataFrame) -> pd.DataFrame:
    """Drop Singapore 'sessions' on which no SG stock traded at all (e.g. 23 Nov 2026).

    The XSES calendar occasionally lists a holiday as a session; the empty row would break every
    rolling window for 21 sessions. Only whole-market gaps are dropped; single-stock gaps stay missing.
    """
    sg = cleaned["ticker"].str.endswith(".SI") | cleaned["ticker"].eq("^STI")
    observed = cleaned.loc[cleaned["ticker"].str.endswith(".SI")].groupby("date")["valid_close"].any()
    holidays = observed.index[~observed]
    if len(holidays):
        print(f"Treating as holidays (no SG stock traded): {[d.strftime('%Y-%m-%d') for d in holidays]}")
    return cleaned.loc[~(sg & cleaned["date"].isin(holidays))].reset_index(drop=True)


def build_forecasts(tmp: Path) -> pd.DataFrame:
    end = download_end(datetime.now(SG_TIME))
    raw = download_snapshot(tmp / "raw", end)
    info = json.loads((raw / "download_info.json").read_text())
    if info["status"] != "complete":
        raise RuntimeError(f"Incomplete download: {info.get('failed_tickers')}")
    cleaned_dir = clean_snapshot(raw, tmp / "cleaned", tmp / "data_quality.md")
    panel = add_target(build_features(drop_unlisted_holidays(pd.read_parquet(cleaned_dir / "prices.parquet"))))
    panel = panel.loc[panel["ticker"].ne(EXCLUDED) & panel["is_session"]]

    latest = panel.loc[np.isfinite(panel["rv_21"]), "date"].max()
    if pd.isna(latest) or (pd.Timestamp(end) - latest).days > MAX_STALENESS_DAYS:
        raise RuntimeError(f"Stale data: latest usable session {latest}")

    dates = np.sort(panel["date"].unique())[-LOOKBACK_SESSIONS:]
    rows = panel.loc[panel["date"].isin(dates) & np.isfinite(panel[HAR_FEATURES]).all(axis=1)].copy()
    model_dir = PROJECT_DIR / "data" / "models" / MODEL_SNAPSHOT
    booster = xgb.Booster()
    booster.load_model(model_dir / "xgboost.json")
    har = joblib.load(model_dir / "har.joblib")
    rows["xgboost"] = predict_xgboost(booster, rows)
    rows["har"] = predict_har(rows, har)
    long = rows.melt(id_vars=["date", "ticker", "target", "rv_21", "vix"], value_vars=["xgboost", "har"],
                     var_name="model", value_name="prediction")
    return long


def keep_logged_forecasts(records: list[dict], stored: list[dict]) -> list[dict]:
    """Never rewrite a forecast that is already logged: keep its prediction and model version.

    Only realised volatility and QLIKE (known after 21 sessions) are added to stored rows, so the live
    record stays a record of forecasts made before the outcome, even after a model change.
    """
    logged = {(r["forecast_date"], r["ticker"], r["model"]): r for r in stored}
    out = []
    for r in records:
        old = logged.get((r["forecast_date"], r["ticker"], r["model"]))
        if old is not None:
            r = {**r, "prediction": old["prediction"], "model_version": old["model_version"],
                 "rv_21": old.get("rv_21", r["rv_21"]), "vix": old.get("vix", r["vix"])}
            if r["realised"] is not None and r["prediction"] > 0:
                ratio = (r["realised"] / r["prediction"]) ** 2
                r["qlike"] = float(ratio - np.log(ratio) - 1)
        out.append(r)
    return out


def to_records(forecasts: pd.DataFrame) -> list[dict]:
    now = datetime.now(timezone.utc).isoformat()
    records = []
    for r in forecasts.itertuples():
        realised = r.target if np.isfinite(r.target) else None
        qlike = None
        if realised and r.prediction > 0:
            ratio = (realised / r.prediction) ** 2
            qlike = float(ratio - np.log(ratio) - 1)
        records.append({"forecast_date": r.date.date().isoformat(), "ticker": r.ticker, "model": r.model,
                        "model_version": model_version(r.model), "prediction": float(r.prediction),
                        "rv_21": float(r.rv_21), "vix": None if not np.isfinite(r.vix) else float(r.vix),
                        "realised": realised, "qlike": qlike, "updated_at": now})
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="compute forecasts but do not write to Supabase")
    args = parser.parse_args()

    db = None
    run = {}
    if not args.dry_run:
        from pipeline.supabase_client import Supabase
        db = Supabase()
        run = db.insert("pipeline_runs", {"status": "running", "model_version": f"models-{MODEL_SNAPSHOT}"})
    try:
        with tempfile.TemporaryDirectory() as tmp:
            forecasts = build_forecasts(Path(tmp))
        records = to_records(forecasts)
        latest = forecasts["date"].max()
        print(f"{len(records)} forecasts; latest session {latest:%Y-%m-%d}")
        print(forecasts.loc[forecasts["date"].eq(latest) & forecasts["model"].eq("xgboost"),
                            ["ticker", "prediction"]].round(2).to_string(index=False))
        if db:
            start = min(r["forecast_date"] for r in records)
            stored = db.select_all(f"forecasts?forecast_date=gte.{start}"
                                   "&select=forecast_date,ticker,model,prediction,model_version,rv_21,vix")
            records = keep_logged_forecasts(records, stored)
            db.upsert("forecasts", records, on_conflict="forecast_date,ticker,model")
            db.update("pipeline_runs", f"id=eq.{run['id']}", {
                "status": "success", "rows_written": len(records), "latest_session": latest.date().isoformat(),
                "finished_at": datetime.now(timezone.utc).isoformat()})
    except Exception as error:
        if db and run:
            db.update("pipeline_runs", f"id=eq.{run['id']}", {
                "status": "failed", "message": f"{error}\n{traceback.format_exc()[-1500:]}",
                "finished_at": datetime.now(timezone.utc).isoformat()})
        raise
