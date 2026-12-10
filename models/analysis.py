"""Time-series diagnostics, full model comparison, external-factor validation and walk-forward refits.

Needs: panel_crypto.parquet (crypto.py join), saved test forecasts for all models
(models.test_forecasts and models.baselines) and the saved XGBoost models.

    python -m models.analysis data/processed/2026-12-05

Writes data/reports/analysis.md, data/predictions/<snapshot>/test/{xgboost_crypto,walkforward_*}.parquet
and CSV exports for the C++ engine in engine/data/.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb
from scipy.stats import chi2
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf, adfuller

from crypto import CRYPTO_FEATURES, FUNDING_FEATURES
from models.har import FEATURES as HAR_FEATURES
from models.xgb import MODELS, PARAMS, STOCK_FEATURES, model_rows, predict_xgboost
from models.xgb_report import diebold_mariano, format_p, markdown_table


PROJECT_DIR = Path(__file__).resolve().parents[1]
EXCLUDED = "Y92.SI"
ALL_MODELS = {
    "hist_avg": "Historical average",
    "last_month": "Last month repeats",
    "ewma": "EWMA (λ = 0.94)",
    "garch": "GARCH(1,1)",
    "har_stock": "HAR (per stock)",
    "har": "HAR (pooled)",
    "xgboost_stock": "XGBoost (stock)",
    "xgboost_stock_sti": "XGBoost (stock + STI)",
    "xgboost": "XGBoost (stock + STI + US)",
    "xgboost_crypto": "XGBoost (stock + STI + US + crypto)",
    "walkforward_har": "HAR (pooled), walk-forward",
    "walkforward_xgboost_stock": "XGBoost (stock), walk-forward",
    "walkforward_xgboost_best": "XGBoost (stock + STI + US), walk-forward from 2008",
    "walkforward_har_best": "HAR (pooled), walk-forward from 2000",
}
EXTERNAL_FACTORS = ["vix", "fear_premium", "spx_ret_1", "sti_rv_21", "sti_drawdown_252"] + CRYPTO_FEATURES


def qlike_values(target, prediction):
    ratio = (target / prediction) ** 2
    return ratio - np.log(ratio) - 1


# ---------------------------------------------------------------- 1. time-series diagnostics
def diagnostics(panel: pd.DataFrame) -> list:
    stocks = panel.loc[panel["ticker"].ne(EXCLUDED) & panel["split"].eq("train")]
    rows = []
    for ticker, s in stocks.groupby("ticker"):
        rv = np.log(s["rv_21"].dropna().iloc[::21])  # non-overlapping monthly samples
        returns = s["daily_return"].dropna()
        if len(rv) < 24 or len(returns) < 300:
            continue
        adf_p = adfuller(rv, autolag="AIC")[1]
        daily_rv = np.log(s["rv_1"].replace(0, np.nan).dropna())
        auto = acf(daily_rv, nlags=63, missing="drop")
        arch_p = acorr_ljungbox(returns ** 2, lags=[10])["lb_pvalue"].iloc[0]
        rows.append({"ticker": ticker, "adf_p": adf_p, "acf1": auto[1], "acf5": auto[5],
                     "acf21": auto[21], "acf63": auto[63], "arch_p": arch_p})
    d = pd.DataFrame(rows)
    lines = ["## 1. Time-series diagnostics (training period)", "",
             f"{len(d)} stocks. ADF uses log 21-day RV sampled every 21 sessions (non-overlapping). "
             "ACF is of log daily absolute-return volatility (`rv_1`). The ARCH test is Ljung-Box on squared returns, 10 lags.", "",
             f"- Log RV is stationary (ADF p < 0.05) for **{(d.adf_p < .05).sum()} of {len(d)}** stocks: "
             "volatility mean-reverts, which justifies forecasting it.",
             f"- Median autocorrelation of log daily volatility: lag 1 = {d.acf1.median():.2f}, lag 5 = {d.acf5.median():.2f}, "
             f"lag 21 = {d.acf21.median():.2f}, lag 63 = {d.acf63.median():.2f}. It decays slowly (long memory), "
             "which is the case for HAR's 1/5/21-day structure.",
             f"- Volatility clustering (ARCH effects, p < 0.05) in **{(d.arch_p < .05).sum()} of {len(d)}** stocks.", ""]
    lines += markdown_table(["Ticker", "ADF p", "ACF 1", "ACF 5", "ACF 21", "ACF 63", "ARCH p"], [
        [r.ticker, format_p(r.adf_p), f"{r.acf1:.2f}", f"{r.acf5:.2f}", f"{r.acf21:.2f}", f"{r.acf63:.2f}",
         format_p(r.arch_p)] for r in d.itertuples()])
    return lines


# ---------------------------------------------------------------- 2. XGBoost with crypto features
def saved_settings(path: Path) -> tuple:
    """Tuned depth and leaf weight (from xgboost_settings.json) and the saved model's tree count.

    A saved XGBoost model does not keep its training parameters (save_config() returns library
    defaults), so models.xgb's grid choice is recorded separately in xgboost_settings.json.
    """
    booster = xgb.Booster()
    booster.load_model(path)
    tuned = json.loads((path.parent / "xgboost_settings.json").read_text())[path.stem]
    return {"max_depth": int(tuned["max_depth"]), "min_child_weight": float(tuned["min_child_weight"])}, \
        booster.num_boosted_rounds()


def fit_fixed(rows: pd.DataFrame, features: list, settings: dict, rounds: int) -> xgb.Booster:
    data = xgb.DMatrix(rows[features], label=rows["target"] ** 2)
    return xgb.train({**PARAMS, **settings}, data, num_boost_round=rounds)


def xgboost_crypto(panel: pd.DataFrame, model_dir: Path, out_dir: Path) -> None:
    """Main XGBoost features + Binance crypto features, tuned like models.xgb (funding: none in training)."""
    from models.xgb import fit_xgboost
    training, validation = model_rows(panel)
    features = MODELS["xgboost"] + CRYPTO_FEATURES
    qlike, settings, model = fit_xgboost(training, validation, features)
    model.save_model(model_dir / "xgboost_crypto.json")
    test = panel.loc[panel["split"].eq("test") & panel["ticker"].ne(EXCLUDED)]
    test = test.loc[np.isfinite(test[HAR_FEATURES]).all(axis=1)]
    table = test[["date", "ticker", "split", "target"]].assign(model="xgboost_crypto",
                                                              prediction=predict_xgboost(model, test))
    table.to_parquet(out_dir / "xgboost_crypto.parquet", index=False)
    print(f"xgboost_crypto: validation QLIKE {qlike:.4f}, {settings}")


# ---------------------------------------------------------------- 3. walk-forward refits
def walk_forward(panel: pd.DataFrame, model_dir: Path, out_dir: Path) -> None:
    """Refit every January on all rows whose target ended before that January (expanding window)."""
    stocks = panel.loc[panel["ticker"].ne(EXCLUDED)].sort_values(["ticker", "date"]).copy()
    stocks["target_end"] = stocks.groupby("ticker")["date"].shift(-21)
    usable = np.isfinite(stocks[HAR_FEATURES]).all(axis=1)
    fit_rows = usable & np.isfinite(stocks["target"]) & stocks["target"].gt(0)
    settings, rounds = saved_settings(model_dir / "xgboost_stock.json")
    har_tables, xgb_tables = [], []
    for year in sorted(stocks.loc[stocks["split"].eq("test"), "date"].dt.year.unique()):
        cutoff = pd.Timestamp(year=year, month=1, day=1)
        train = stocks.loc[fit_rows & (stocks["target_end"] < cutoff)]
        rows = stocks.loc[usable & stocks["split"].eq("test") & stocks["date"].dt.year.eq(year)]
        har = sm.OLS(train["target"], sm.add_constant(train[HAR_FEATURES])).fit()
        har_pred = np.clip(har.predict(sm.add_constant(rows[HAR_FEATURES], has_constant="add")), 1e-6, None)
        booster = fit_fixed(train, STOCK_FEATURES, settings, rounds)
        base = rows[["date", "ticker", "split", "target"]]
        har_tables.append(base.assign(model="walkforward_har", prediction=har_pred.to_numpy()))
        xgb_tables.append(base.assign(model="walkforward_xgboost_stock", prediction=predict_xgboost(booster, rows)))
        print(f"walk-forward {year}: trained on {len(train)} rows through {train['target_end'].max():%Y-%m-%d}")
    pd.concat(har_tables).to_parquet(out_dir / "walkforward_har.parquet", index=False)
    pd.concat(xgb_tables).to_parquet(out_dir / "walkforward_xgboost_stock.parquet", index=False)


# ---------------------------------------------------------------- 4. comparison and calibration
def load_table(panel: pd.DataFrame, pred_dir: Path) -> pd.DataFrame:
    table = panel[["date", "ticker", "target"] + EXTERNAL_FACTORS + FUNDING_FEATURES]
    for name in ALL_MODELS:
        f = pd.read_parquet(pred_dir / f"{name}.parquet")[["date", "ticker", "prediction"]]
        table = table.merge(f.rename(columns={"prediction": name}), on=["date", "ticker"])
    values = table[["target"] + list(ALL_MODELS)]
    return table.loc[np.isfinite(values).all(axis=1) & values.gt(0).all(axis=1)].reset_index(drop=True)


def comparison(table: pd.DataFrame) -> list:
    rows = []
    for name, label in ALL_MODELS.items():
        q = qlike_values(table["target"], table[name]).mean()
        rmse = np.sqrt(((table["target"] - table[name]) ** 2).mean())
        _, s_g, p_g = diebold_mariano(table, name, "garch") if name != "garch" else (0, np.nan, np.nan)
        _, s_h, p_h = diebold_mariano(table, name, "har") if name != "har" else (0, np.nan, np.nan)
        # Mincer-Zarnowitz: target = a + b * forecast; a good forecast has a = 0, b = 1.
        daily = table.groupby("date")[["target", name]].mean()
        if daily[name].std() < 1e-6:  # a constant forecast (historical average across stocks) has no MZ slope
            a = b = r2 = wald = np.nan
        else:
            mz = sm.OLS(daily["target"], sm.add_constant(daily[name], has_constant="add")).fit(
                cov_type="HAC", cov_kwds={"maxlags": 20})
            gap = mz.params.to_numpy() - np.array([0.0, 1.0])
            wald = float(chi2.sf(gap @ np.linalg.solve(mz.cov_params().to_numpy(), gap), df=2))
            a, b, r2 = mz.params.iloc[0], mz.params.iloc[1], mz.rsquared
        rows.append([label, q, rmse, s_g, p_g, s_h, p_h, a, b, r2, wald])
    rows.sort(key=lambda r: r[1])
    fmt = lambda v, f: "—" if not np.isfinite(v) else format(v, f)
    lines = ["## 2. Test-set comparison of all models", "",
             f"{len(table)} shared stock-days, {table['date'].nunique()} dates "
             f"({table['date'].min():%d %b %Y} to {table['date'].max():%d %b %Y}). "
             "DM statistic < 0 means the model has lower QLIKE than the reference (Newey-West, 20 lags). "
             "MZ regresses the cross-stock daily mean target on the mean forecast (HAC); "
             "the Wald p-value tests unbiasedness (a = 0, b = 1).", ""]
    lines += markdown_table(["Model", "QLIKE", "RMSE", "DM vs GARCH", "p", "DM vs HAR", "p", "MZ a", "MZ b", "MZ R²", "Wald p"],
                            [[r[0], f"{r[1]:.4f}", f"{r[2]:.3f}", fmt(r[3], ".2f"), fmt(r[4], ".3f"), fmt(r[5], ".2f"),
                              fmt(r[6], ".3f"), fmt(r[7], ".2f"), fmt(r[8], ".2f"), fmt(r[9], ".2f"), "—" if not np.isfinite(r[10]) else format_p(r[10])] for r in rows])
    return lines


# ---------------------------------------------------------------- 5. external-factor validation
def factor_validation(panel: pd.DataFrame, table: pd.DataFrame) -> list:
    lines = ["## 3. Validating volatility against external factors", "",
             "Two questions, answered on validation + test rows (2023 onward), with daily cross-stock averages "
             "so correlated stocks are not counted as independent, and Newey-West (21 lags) standard errors "
             "for the overlapping 21-day targets.", "",
             "**(a) Does each factor move with future realised volatility?** Correlation of log mean target with the factor.",
             "**(b) Does it explain what GARCH misses?** Regress the log forecast error log(target / GARCH) on the "
             "standardised factor. A significant slope means the factor carries information beyond the stock's own price history.", ""]
    later = panel.loc[panel["split"].isin(["validation", "test"]) & panel["ticker"].ne(EXCLUDED)]
    garch = pd.concat([pd.read_parquet(p) for p in table.attrs["garch_paths"]])[["date", "ticker", "prediction"]]
    rows = later.merge(garch, on=["date", "ticker"])
    rows = rows.loc[np.isfinite(rows[["target", "prediction"]]).all(axis=1) & rows["target"].gt(0)]
    rows["log_error"] = np.log(rows["target"] / rows["prediction"])
    rows["log_target"] = np.log(rows["target"])
    factors = EXTERNAL_FACTORS + FUNDING_FEATURES
    daily = rows.groupby("date")[["log_target", "log_error"] + factors].mean()
    results = []
    for f in factors:
        d = daily[["log_target", "log_error", f]].dropna()
        z = (d[f] - d[f].mean()) / d[f].std()
        fit = sm.OLS(d["log_error"], sm.add_constant(z)).fit(cov_type="HAC", cov_kwds={"maxlags": 21})
        results.append([f, len(d), d["log_target"].corr(d[f]), fit.params.iloc[1], fit.pvalues.iloc[1]])
    lines += markdown_table(["Factor", "Days", "Corr with log RV", "Slope on GARCH error", "p"], [
        [r[0], r[1], f"{r[2]:+.2f}", f"{r[3]:+.4f}", format_p(r[4])] for r in results])
    # Joint regression with every factor that has full coverage.
    # crypto_rv_gap = btc_rv_7 - btc_rv_21 exactly, so it is left out of the joint fit.
    joint_f = [f for f in factors if daily[f].notna().mean() > 0.95 and f != "crypto_rv_gap"]
    d = daily[["log_error"] + joint_f].dropna()
    z = (d[joint_f] - d[joint_f].mean()) / d[joint_f].std()
    fit = sm.OLS(d["log_error"], sm.add_constant(z)).fit(cov_type="HAC", cov_kwds={"maxlags": 21})
    lines += [f"Joint regression on {len(d)} days, R² = {fit.rsquared:.3f}:", ""]
    lines += markdown_table(["Factor", "Slope", "p"], [[f, f"{fit.params[f]:+.4f}", format_p(fit.pvalues[f])] for f in joint_f])
    sig = [r[0] for r in results if r[4] < 0.05]
    lines += [f"Factors with a significant individual slope (p < 0.05): {', '.join(sig) if sig else 'none'}. "
              "Slopes are in log-volatility units per one standard deviation of the factor "
              "(0.05 is roughly a 5% under-forecast by GARCH). These are in-sample associations, not out-of-sample gains; "
              "section 2's `XGBoost (stock + STI + US + crypto)` row is the out-of-sample test for the Binance features.", ""]
    return lines


def export_for_engine(panel: pd.DataFrame, table: pd.DataFrame, engine_dir: Path) -> None:
    engine_dir.mkdir(parents=True, exist_ok=True)
    tickers = sorted(table["ticker"].unique())
    dates = table["date"]
    prices = panel.loc[panel["ticker"].isin(tickers) & panel["is_session"] & panel["date"].between(dates.min(), dates.max()),
                       ["date", "ticker", "open", "close"]]
    prices.to_csv(engine_dir / "prices.csv", index=False, date_format="%Y-%m-%d", na_rep="nan")
    long = table.melt(id_vars=["date", "ticker", "target"], value_vars=list(ALL_MODELS),
                      var_name="model", value_name="prediction")
    long.to_csv(engine_dir / "forecasts.csv", index=False, date_format="%Y-%m-%d")
    train = panel.loc[panel["split"].eq("train") & panel["ticker"].isin(tickers)]
    train.groupby("ticker")["rv_21"].median().rename("median_rv").to_csv(engine_dir / "normal_vol.csv")
    print(f"Engine inputs: {engine_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--skip-fit", action="store_true", help="reuse saved crypto and walk-forward forecasts")
    args = parser.parse_args()

    panel = pd.read_parquet(args.snapshot / "panel_crypto.parquet")
    model_dir = PROJECT_DIR / "data" / "models" / args.snapshot.name
    pred_dir = PROJECT_DIR / "data" / "predictions" / args.snapshot.name / "test"
    if not args.skip_fit:
        xgboost_crypto(panel, model_dir, pred_dir)
        walk_forward(panel, model_dir, pred_dir)

    table = load_table(panel, pred_dir)
    table.attrs["garch_paths"] = [pred_dir.parent / "garch.parquet", pred_dir / "garch.parquet"]
    lines = ["# Time-series analysis, model comparison and external-factor validation", "",
             f"Snapshot `{args.snapshot.name}`. Thai Beverage excluded. Crypto data: Binance BTCUSDT/ETHUSDT daily "
             "candles (from Aug 2017) and Hyperliquid BTC/ETH hourly funding (from May 2023), joined to the latest "
             "UTC day strictly before each Singapore date.", ""]
    lines += diagnostics(panel) + comparison(table) + factor_validation(panel, table)
    report = PROJECT_DIR / "data" / "reports" / "analysis.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    export_for_engine(panel, table, PROJECT_DIR / "engine" / "data")
    print(f"Report: {report}")
