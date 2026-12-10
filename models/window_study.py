"""Which training window forecasts best? Walk-forward refits with rolling and expanding windows.

Every January from 2019 to 2026, pooled HAR and the main XGBoost model are refitted on rows whose
21-session target ended before that January, using one of these windows:

    3y, 5y, 10y     rolling: only the last N years of rows
    since_2008      expanding from 2008 (the original download start)
    since_2000      expanding from 2000 (the extended download)

The window is chosen on 2019-2024 forecasts (selection period). 2025-2026 is reported separately as a
holdout that played no part in the choice. XGBoost uses the saved main model's tuned depth, leaf weight
and number of trees, so only the training rows change.

    python -m models.window_study data/processed/2026-12-10

Writes data/reports/window_study.md, data/predictions/<snapshot>/window_study.parquet and
engine/data_windows/ (holdout forecasts for the C++ backtester and prediction market).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from models.analysis import qlike_values, saved_settings, fit_fixed
from models.har import FEATURES as HAR_FEATURES
from models.xgb import MODELS, predict_xgboost
from models.xgb_report import diebold_mariano, format_p, markdown_table

PROJECT_DIR = Path(__file__).resolve().parents[1]
EXCLUDED = "Y92.SI"
TUNED_MODEL = PROJECT_DIR / "data" / "models" / "2026-12-05" / "xgboost.json"
WINDOWS = {"3y": 3, "5y": 5, "10y": 10, "since_2008": "2008-01-01", "since_2000": "2000-01-01"}
YEARS = range(2019, 2027)
SELECTION = range(2019, 2025)
FEATURES = MODELS["xgboost"]


def window_start(window, cutoff: pd.Timestamp) -> pd.Timestamp:
    spec = WINDOWS[window]
    return cutoff - pd.DateOffset(years=spec) if isinstance(spec, int) else pd.Timestamp(spec)


def run(panel: pd.DataFrame) -> pd.DataFrame:
    stocks = panel.loc[panel["ticker"].ne(EXCLUDED)].sort_values(["ticker", "date"]).copy()
    stocks["target_end"] = stocks.groupby("ticker")["date"].shift(-21)
    usable = np.isfinite(stocks[HAR_FEATURES]).all(axis=1)
    fit_rows = stocks.loc[usable & np.isfinite(stocks["target"]) & stocks["target"].gt(0)]
    settings, rounds = saved_settings(TUNED_MODEL)
    print(f"XGBoost settings {settings}, {rounds} trees")

    tables = []
    for year in YEARS:
        cutoff = pd.Timestamp(year=year, month=1, day=1)
        rows = stocks.loc[usable & stocks["date"].dt.year.eq(year)]
        rows = rows.loc[np.isfinite(rows["target"]) & rows["target"].gt(0)]
        for window in WINDOWS:
            train = fit_rows.loc[(fit_rows["target_end"] < cutoff) & (fit_rows["date"] >= window_start(window, cutoff))]
            har = sm.OLS(train["target"], sm.add_constant(train[HAR_FEATURES])).fit()
            har_pred = np.clip(har.predict(sm.add_constant(rows[HAR_FEATURES], has_constant="add")), 1e-6, None)
            booster = fit_fixed(train, FEATURES, settings, rounds)
            base = rows[["date", "ticker", "target", "vix"]].assign(year=year, window=window, train_rows=len(train))
            tables.append(base.assign(model="har", prediction=har_pred.to_numpy()))
            tables.append(base.assign(model="xgboost", prediction=predict_xgboost(booster, rows)))
            print(f"{year} {window:>10}: {len(train):>7} training rows from {train['date'].min():%Y-%m-%d}")
    return pd.concat(tables, ignore_index=True)


def wide(results: pd.DataFrame, model: str, years) -> pd.DataFrame:
    """One column per window, on stock-days every window covers."""
    sub = results.loc[results["model"].eq(model) & results["year"].isin(years)]
    table = sub.pivot_table(index=["date", "ticker"], columns="window", values="prediction").dropna()
    target = sub.drop_duplicates(["date", "ticker"]).set_index(["date", "ticker"])["target"]
    return table.join(target).reset_index()


def report(results: pd.DataFrame, snapshot: str) -> tuple[list, str]:
    lines = ["# Training-window study", "",
             f"Snapshot `{snapshot}` (prices from 2000). Walk-forward refits every January, 2019-2026. "
             "Pooled HAR and the main XGBoost model (stock + STI + US features; tuned settings held fixed). "
             "The window is chosen on **2019-2024**; **2025-2026 is a holdout** reported after the choice.", "",
             "Rolling windows keep only the last N years of training rows. Expanding windows keep everything "
             "since 2008 or 2000. Pre-2008 SGX data is coarser: the large banks have no price change on "
             "17-22% of days in 2000-2007 against 3-5% since 2008.", ""]
    choice = {}
    for model in ["xgboost", "har"]:
        sel = wide(results, model, SELECTION)
        hold = wide(results, model, [2025, 2026])
        scores = []
        for w in WINDOWS:
            scores.append([w, qlike_values(sel["target"], sel[w]).mean(), qlike_values(hold["target"], hold[w]).mean()])
        scores.sort(key=lambda r: r[1])
        best = scores[0][0]
        choice[model] = best
        lines += [f"## {'XGBoost' if model == 'xgboost' else 'Pooled HAR'}", "",
                  f"Selection: {len(sel)} stock-days; holdout: {len(hold)} stock-days. Lower QLIKE is better.", ""]
        rows = []
        for w, q_sel, q_hold in scores:
            if w == best:
                dm = "—"
            else:
                _, stat, p = diebold_mariano(hold.rename(columns={best: "best", w: "other"}), "best", "other")
                dm = f"{stat:+.2f} (p {format_p(p)})"
            rows.append([f"**{w}**" if w == best else w, f"{q_sel:.4f}", f"{q_hold:.4f}", dm])
        lines += markdown_table(["Window", "QLIKE 2019-24 (selection)", "QLIKE 2025-26 (holdout)",
                                 f"Holdout DM: {best} vs window"], rows)
        by_year = results.loc[results["model"].eq(model)].groupby(["year", "window"]).apply(
            lambda d: qlike_values(d["target"], d["prediction"]).mean()).unstack()[list(WINDOWS)]
        lines += [f"QLIKE by forecast year ({model}):", ""]
        lines += markdown_table(["Year"] + list(WINDOWS),
                                [[y] + [f"{v:.3f}" for v in r] for y, r in by_year.iterrows()])
    lines += [f"**Chosen windows (on 2019-2024 only): XGBoost `{choice['xgboost']}`, HAR `{choice['har']}`.** "
              "DM statistic < 0 on the holdout means the chosen window still has lower loss than the alternative "
              "(Newey-West, 20 lags).", ""]
    return lines, choice["xgboost"]


def export_for_engine(results: pd.DataFrame, panel: pd.DataFrame, out: Path) -> None:
    """Holdout forecasts, one model column per window, for backtests and the prediction market."""
    out.mkdir(parents=True, exist_ok=True)
    hold = results.loc[results["year"].isin([2025, 2026])].copy()
    hold["model"] = hold["model"] + "_" + hold["window"]
    keep = hold.pivot_table(index=["date", "ticker"], columns="model", values="prediction").dropna().index
    hold = hold.set_index(["date", "ticker"]).loc[keep].reset_index()
    hold[["date", "ticker", "target", "model", "prediction"]].to_csv(out / "forecasts.csv", index=False, date_format="%Y-%m-%d")
    tickers = sorted(hold["ticker"].unique())
    prices = panel.loc[panel["ticker"].isin(tickers) & panel["is_session"]
                       & panel["date"].between(hold["date"].min(), hold["date"].max()), ["date", "ticker", "open", "close"]]
    prices.to_csv(out / "prices.csv", index=False, date_format="%Y-%m-%d", na_rep="nan")
    # Same "normal volatility" reference as the main engine run (2008-2022 training medians).
    train = panel.loc[panel["split"].eq("train") & panel["date"].ge("2008-01-01") & panel["ticker"].isin(tickers)]
    train.groupby("ticker")["rv_21"].median().rename("median_rv").to_csv(out / "normal_vol.csv")


def engine_section() -> list:
    """Holdout backtest and prediction-market results from `volengine all data_windows out_windows`."""
    out = PROJECT_DIR / "engine" / "out_windows"
    if not (out / "market_agents.csv").exists():
        return ["Run `cd engine && ./build/volengine all data_windows out_windows`, then rerun with --skip-fit, "
                "to add backtest and prediction-market results.", ""]
    agents = pd.read_csv(out / "market_agents.csv").sort_values("pnl", ascending=False)
    bt = pd.read_csv(out / "backtest_summary.csv")
    bt = bt.loc[bt["rule"].isin(["proposal", "buy_and_hold"])].sort_values("sharpe", ascending=False)
    lines = ["## Holdout 2025-2026 in the C++ engine", "",
             "Prediction market: one agent per model and window, trading the same binary contracts as the main run. "
             "P&L is zero-sum between these ten agents.", ""]
    lines += markdown_table(["Agent", "P&L ($)", "Brier", "Learned error sigma"],
                            [[a.model, f"{a.pnl:+.0f}", f"{a.brier:.4f}", f"{a.final_sigma:.3f}"] for a in agents.itertuples()])
    lines += ["Backtest, proposal rule (21-session rebalance, 0.1% cost):", ""]
    lines += markdown_table(["Strategy", "Total return", "Sharpe", "Max drawdown"],
                            [[b.strategy, f"{100 * b.total_return:.1f}%", f"{b.sharpe:.2f}", f"{100 * b.max_drawdown:.1f}%"]
                             for b in bt.itertuples()])
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--skip-fit", action="store_true")
    args = parser.parse_args()

    panel = pd.read_parquet(args.snapshot / "panel.parquet")
    saved = PROJECT_DIR / "data" / "predictions" / args.snapshot.name / "window_study.parquet"
    if args.skip_fit:
        results = pd.read_parquet(saved)
    else:
        results = run(panel)
        saved.parent.mkdir(parents=True, exist_ok=True)
        results.to_parquet(saved, index=False)
    lines, best = report(results, args.snapshot.name)
    lines += engine_section()
    (PROJECT_DIR / "data" / "reports" / "window_study.md").write_text("\n".join(lines), encoding="utf-8")
    export_for_engine(results, panel, PROJECT_DIR / "engine" / "data_windows")
    print("\n".join(lines[-2:]))
