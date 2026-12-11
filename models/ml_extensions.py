"""ML extensions: z-scores, regularised time-series regression, tree classifiers, Monte Carlo and an RL trader.

Everything here targets the prediction-market question the C++ engine lists every 21 sessions:
"will this stock's realised volatility over the next 21 sessions exceed its normal level K?"
(K = the stock's median training-period rv_21).

1. Z-score features and outliers (Week 5: outliers, feature transformation, standardisation).
2. Time-series regression: ridge log-HAR with z-score terms; alpha chosen by purged, expanding-window
   time-series cross-validation (Weeks 4 and 6: CV, linear regression, regularisation).
3. Contract classifiers: logistic regression, decision tree and random forest predict P(RV > K)
   directly (Week 5 and the random-forest session: trees, bagging, bias-variance).
4. Monte Carlo: GARCH(1,1) filtered historical simulation of 21-day paths gives the probability
   and a 90% interval for realised volatility; a hybrid recentres the simulated distribution on
   the XGBoost forecast.
5. RL agent (Week 7: Q-learning): learns on 2023-24 contracts when to buy, sell or skip, from the
   Monte Carlo edge over the market price, the random forest's view and the volatility regime.
   Each contract settles on its own, so an episode is one step and the Q-target is the reward.

Fitting uses training rows (through 2022); settings are chosen by CV inside training; the RL agent
learns on validation contracts (2023-24); everything is scored on the engine's 2025-26 test contracts.

    python -m models.ml_extensions data/processed/2026-12-05

Needs panel_crypto.parquet, saved GARCH models and forecasts, and engine/out/market_contracts.csv.
Writes data/reports/ml_extensions.md and data/predictions/<snapshot>/{test/ridge_loghar,ml_contracts}.parquet.
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from scipy.stats import norm

from models.xgb import HAR_FEATURES, STI_FEATURES, STOCK_FEATURES, US_FEATURES
from models.xgb_report import diebold_mariano, format_p, markdown_table
from splits import VALIDATION_START


PROJECT_DIR = Path(__file__).resolve().parents[1]
EXCLUDED = "Y92.SI"
HORIZON = 21
SEED = 42
N_PATHS = 5000
CV_YEARS = [2016, 2018, 2020, 2022]  # purged expanding-window folds inside the training period

Z_FEATURES = ["rv21_z", "rv_shock_z", "ret21_z", "xs_rv21_z", "vix_z"]
CLF_FEATURES = STOCK_FEATURES + STI_FEATURES + US_FEATURES + Z_FEATURES + ["log_moneyness"]
RIDGE_FEATURES = ["log_rv_5", "log_rv_21", "log_rv_63", "log_range_21"] + Z_FEATURES
# Forecasts that exist for both validation and test; their consensus stands in for the market price
# on validation contracts, where the engine was not run.
PROXY_MODELS = ["garch", "har", "har_stock", "ewma", "hist_avg", "last_month",
                "xgboost", "xgboost_stock", "xgboost_stock_sti"]


# ---------------------------------------------------------------- 1. z-score features
def rolling_z(series: pd.Series, window: int = 252, min_periods: int = 126) -> pd.Series:
    """(x - trailing mean) / trailing std, using only observations up to and including today."""
    mean = series.rolling(window, min_periods=min_periods).mean()
    std = series.rolling(window, min_periods=min_periods).std()
    return (series - mean) / std.where(std > 0)


def add_zscore_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Add backward-looking z-scores; none uses information after the row's date.

    rv21_z      log rv_21 against the stock's own last year: is volatility unusually high for this stock?
    rv_shock_z  log(rv_5 / rv_63) against its last year: a sudden short-term jump in volatility.
    ret21_z     21-day return in units of its expected spread (rv_63 scaled to 21 days).
    xs_rv21_z   log rv_21 against all other stocks on the same date (cross-sectional).
    vix_z       log VIX against its last 252 values.
    """
    p = panel.sort_values(["ticker", "date"]).copy()
    positive = lambda c: np.log(p[c].where(p[c] > 0))
    log_rv21 = positive("rv_21")
    p["rv21_z"] = log_rv21.groupby(p["ticker"]).transform(rolling_z)
    spread = positive("rv_5") - positive("rv_63")
    p["rv_shock_z"] = spread.groupby(p["ticker"]).transform(rolling_z)
    p["ret21_z"] = p["ret_21"] / (p["rv_63"] / 100 * np.sqrt(HORIZON / 252)).where(p["rv_63"] > 0)
    in_cross_section = log_rv21.where(p["ticker"].ne(EXCLUDED))
    grouped = in_cross_section.groupby(p["date"])
    p["xs_rv21_z"] = (in_cross_section - grouped.transform("mean")) / grouped.transform("std")
    vix = p[["date", "vix"]].drop_duplicates("date").sort_values("date")
    vix["vix_z"] = rolling_z(np.log(vix["vix"].where(vix["vix"] > 0)).reset_index(drop=True)).to_numpy()
    p = p.merge(vix[["date", "vix_z"]], on="date", how="left")
    # Logs for the ridge regression (the course's "log-transform skewed data").
    for name, column in [("log_rv_5", "rv_5"), ("log_rv_21", "rv_21"), ("log_rv_63", "rv_63"),
                         ("log_range_21", "range_vol_21")]:
        p[name] = np.log(p[column].where(p[column] > 0))
    p["target_end"] = p.groupby("ticker")["date"].shift(-HORIZON)
    return p


def return_outliers(panel: pd.DataFrame) -> pd.DataFrame:
    """Per stock, share of training days whose return z-score |r / sigma_prev| exceeds 3.

    sigma_prev is yesterday's rv_63 as a daily standard deviation, so today's return is not in it.
    Under a normal distribution 0.27% of days would exceed 3.
    """
    p = panel.loc[panel["split"].eq("train") & panel["ticker"].ne(EXCLUDED)].sort_values(["ticker", "date"])
    sigma_prev = p.groupby("ticker")["rv_63"].shift(1) / 100 / np.sqrt(252)
    z = p["daily_return"] / sigma_prev.where(sigma_prev > 0)
    d = pd.DataFrame({"ticker": p["ticker"], "z": z}).dropna()
    return d.groupby("ticker")["z"].agg(days="size", over_3=lambda s: (s.abs() > 3).mean(),
                                        over_5=lambda s: (s.abs() > 5).mean(), kurtosis=lambda s: s.kurt())


# ---------------------------------------------------------------- shared data
def strikes(panel: pd.DataFrame) -> pd.Series:
    """K per stock: median training-period rv_21, as in the engine's normal_vol.csv."""
    train = panel.loc[panel["split"].eq("train") & panel["ticker"].ne(EXCLUDED)]
    return train.groupby("ticker")["rv_21"].median().rename("strike")


def modelling_rows(panel: pd.DataFrame, k: pd.Series) -> pd.DataFrame:
    rows = panel.loc[panel["ticker"].ne(EXCLUDED) & panel["split"].isin(["train", "validation", "test"])]
    rows = rows.loc[np.isfinite(rows[HAR_FEATURES + ["target"]]).all(axis=1) & rows["target"].gt(0)].copy()
    rows["strike"] = rows["ticker"].map(k)
    rows["log_moneyness"] = np.log(rows["rv_21"] / rows["strike"]).where(rows["rv_21"] > 0)
    rows["label"] = (rows["target"] > rows["strike"]).astype(int)
    return rows


def purged_folds(train: pd.DataFrame, years=CV_YEARS):
    """Expanding-window folds: fit on rows whose target ended before 1 Jan of `year`, score on `year`.

    Targets overlap for 21 sessions, so an ordinary shuffled K-fold would leak future volatility
    into the fitted rows. Dropping rows whose target crosses the fold start is the purge.
    """
    for year in years:
        start, end = pd.Timestamp(year=year, month=1, day=1), pd.Timestamp(year=year + 1, month=1, day=1)
        fit = train.loc[train["target_end"] < start]
        score = train.loc[(train["date"] >= start) & (train["target_end"] < end)]
        if len(fit) and len(score):
            yield year, fit, score


def qlike(target, prediction) -> np.ndarray:
    ratio = (np.asarray(target) / np.asarray(prediction)) ** 2
    return ratio - np.log(ratio) - 1


# ---------------------------------------------------------------- 2. ridge log-HAR (time-series regression)
def ridge_pipeline(alpha: float):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha))


def fit_ridge(train: pd.DataFrame, alpha: float):
    rows = train.loc[np.isfinite(train[["log_rv_5", "log_rv_21"]]).all(axis=1)]
    model = ridge_pipeline(alpha).fit(rows[RIDGE_FEATURES], np.log(rows["target"]))
    residual_var = np.var(np.log(rows["target"]) - model.predict(rows[RIDGE_FEATURES]))
    return model, residual_var


def predict_ridge(model, residual_var: float, rows: pd.DataFrame) -> np.ndarray:
    # exp(E[log RV] + s^2 / 2) is the lognormal mean, so the forecast is not biased low.
    return np.exp(model.predict(rows[RIDGE_FEATURES]) + residual_var / 2)


def ridge_section(rows: pd.DataFrame, test_dir: Path) -> tuple[list, pd.DataFrame]:
    train = rows.loc[rows["split"].eq("train")]
    usable = lambda r: r.loc[np.isfinite(r[["log_rv_5", "log_rv_21"]]).all(axis=1)]
    cv = []
    for alpha in [1, 100, 1e4, 1e5, 1e6]:
        scores = [qlike(s["target"], predict_ridge(*fit_ridge(f, alpha), usable(s))).mean()
                  for _, f, s in purged_folds(usable(train))]
        cv.append((alpha, float(np.mean(scores))))
    alpha = min(cv, key=lambda c: c[1])[0]
    model, residual_var = fit_ridge(train, alpha)

    test = usable(rows.loc[rows["split"].eq("test")])
    table = test[["date", "ticker", "split", "target"]].assign(
        model="ridge_loghar", prediction=predict_ridge(model, residual_var, test))
    table.to_parquet(test_dir / "ridge_loghar.parquet", index=False)

    compare = table[["date", "ticker", "target", "prediction"]].rename(columns={"prediction": "ridge_loghar"})
    for name in ["garch", "har", "xgboost_stock", "walkforward_xgboost_best"]:
        f = pd.read_parquet(test_dir / f"{name}.parquet")[["date", "ticker", "prediction"]]
        compare = compare.merge(f.rename(columns={"prediction": name}), on=["date", "ticker"])
    compare = compare.loc[np.isfinite(compare.drop(columns=["date", "ticker"])).all(axis=1)]

    coefs = pd.Series(model[-1].coef_, index=RIDGE_FEATURES)
    lines = ["## 2. Time-series regression: ridge log-HAR with z-scores", "",
             "Regresses log future volatility on log rv_5 / rv_21 / rv_63 / range volatility (the HAR cascade "
             "in logs, which makes the skewed volatility closer to normal) plus the five z-scores. Inputs are "
             "standardised (z-scored) so the ridge penalty treats them equally. The penalty is chosen by "
             f"**purged expanding-window CV** inside the training period (score years {', '.join(map(str, CV_YEARS))}; "
             "each fold fits only rows whose 21-day target ended before the scored year). The forecast is "
             "exp(prediction + s²/2), the lognormal mean.", ""]
    lines += markdown_table(["Ridge alpha", "Mean CV QLIKE"], [[f"{a:g}", f"{q:.4f}"] for a, q in cv])
    lines += [f"Chosen alpha = {alpha:g}. Standardised coefficients (log-volatility per one standard deviation):", ""]
    lines += markdown_table(["Feature", "Coefficient"], [[f, f"{c:+.3f}"] for f, c in coefs.items()])
    result, ridge_rows = [], []
    for name in ["ridge_loghar", "garch", "har", "xgboost_stock", "walkforward_xgboost_best"]:
        q = qlike(compare["target"], compare[name]).mean()
        rmse = np.sqrt(((compare["target"] - compare[name]) ** 2).mean())
        dm = diebold_mariano(compare, "ridge_loghar", name) if name != "ridge_loghar" else (0, np.nan, np.nan)
        ridge_rows.append({"model": name, "qlike": float(q), "rmse": float(rmse),
                           "dm": None if np.isnan(dm[1]) else float(dm[1]), "p": None if np.isnan(dm[2]) else float(dm[2])})
        result.append([name, f"{q:.4f}", f"{rmse:.3f}",
                       "—" if np.isnan(dm[1]) else f"{dm[1]:+.2f}", "—" if np.isnan(dm[2]) else format_p(dm[2])])
    lines += [f"Test rows shared with the reference models: {len(compare)}. DM < 0 means ridge has the lower QLIKE.", ""]
    lines += markdown_table(["Model", "QLIKE", "RMSE", "DM (ridge vs model)", "p"], result)
    dash = {"alpha": alpha, "cv": [{"alpha": a, "qlike": q} for a, q in cv], "rows": len(compare),
            "models": ridge_rows, "coefficients": [{"feature": f, "coef": float(c)} for f, c in coefs.items()]}
    return lines, dash


# ---------------------------------------------------------------- 3. contract classifiers
def classifier_specs():
    """Each model with its CV grid. Trees handle missing values natively; logistic regression imputes."""
    logistic = lambda c: make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                                       LogisticRegression(C=c, max_iter=2000))
    tree = lambda d: DecisionTreeClassifier(max_depth=d, min_samples_leaf=200, random_state=SEED)
    forest = lambda leaf: RandomForestClassifier(n_estimators=200, min_samples_leaf=leaf, max_features="sqrt",
                                                 max_samples=0.5, n_jobs=-1, random_state=SEED)
    return {
        "logistic": ("Logistic regression", "C", [0.01, 0.1, 1.0], logistic),
        "tree": ("Decision tree", "max_depth", [2, 3, 4, 6, 8, 12], tree),
        "forest": ("Random forest", "min_samples_leaf", [50, 200, 800], forest),
    }


def proba(model, rows: pd.DataFrame) -> np.ndarray:
    return np.clip(model.predict_proba(rows[CLF_FEATURES])[:, 1], 0.01, 0.99)


def fit_classifiers(rows: pd.DataFrame) -> tuple[dict, dict]:
    """Choose each model's setting by purged CV log loss on training rows, then refit on all training rows."""
    train = rows.loc[rows["split"].eq("train")]
    fitted, cv_tables = {}, {}
    for key, (label, param, grid, make) in classifier_specs().items():
        scores = []
        for value in grid:
            fold_losses = [log_loss(s["label"], proba(make(value).fit(f[CLF_FEATURES], f["label"]), s), labels=[0, 1])
                           for _, f, s in purged_folds(train)]
            scores.append((value, float(np.mean(fold_losses))))
            print(f"  {label} {param}={value}: CV log loss {scores[-1][1]:.4f}")
        best = min(scores, key=lambda s: s[1])[0]
        fitted[key] = make(best).fit(train[CLF_FEATURES], train["label"])
        cv_tables[key] = (label, param, scores, best)
    return fitted, cv_tables


# ---------------------------------------------------------------- 4. Monte Carlo (GARCH filtered historical simulation)
def garch_next_variance(stock: pd.DataFrame, fitted) -> pd.Series:
    """Tomorrow's GARCH variance (percent^2) after observing each day's return, from validation start.

    Same recursion as models.garch.predict_garch: parameters stay fixed at the training fit.
    """
    omega, alpha, beta = (fitted.params[k] for k in ["omega", "alpha[1]", "beta[1]"])
    variance = float(fitted.conditional_volatility.iloc[-1] ** 2)
    previous_sq = float(fitted.resid.iloc[-1]) ** 2
    out = []
    for r in stock["daily_return"]:
        variance = omega + alpha * previous_sq + beta * variance
        previous_sq = variance if not np.isfinite(r) else (100 * r) ** 2
        out.append(omega + alpha * previous_sq + beta * variance)
    return pd.Series(out, index=stock.index)


def simulate_rv(h_next: float, params: tuple, shocks: np.ndarray, rng: np.random.Generator,
                n_paths: int = N_PATHS, horizon: int = HORIZON) -> np.ndarray:
    """Simulate `n_paths` future 21-session realised volatilities (annualised %).

    Each day's return is sqrt(h) * z, with z drawn with replacement from the stock's own standardised
    training residuals (fat tails kept), and h updated by the GARCH recursion along the path.
    """
    omega, alpha, beta = params
    z = rng.choice(shocks, size=(n_paths, horizon))
    h = np.full(n_paths, h_next)
    total = np.zeros(n_paths)
    for k in range(horizon):
        r = np.sqrt(h) * z[:, k]
        total += r ** 2
        h = omega + alpha * r ** 2 + beta * h
    return np.sqrt((252 / horizon) * total)


def monte_carlo(panel: pd.DataFrame, contracts: pd.DataFrame, garch_models: dict) -> pd.DataFrame:
    """Add MC probability, mean and 5/95% quantiles for each contract; and the XGBoost-centred hybrid."""
    rng = np.random.default_rng(SEED)
    stocks = panel.loc[panel["date"] >= VALIDATION_START].sort_values(["ticker", "date"])
    results = []
    for ticker, group in contracts.groupby("ticker"):
        fitted = garch_models[ticker]
        params = tuple(fitted.params[k] for k in ["omega", "alpha[1]", "beta[1]"])
        shocks = fitted.std_resid.dropna().to_numpy()
        shocks = (shocks - shocks.mean()) / shocks.std()  # unit variance, so h stays the variance
        stock = stocks.loc[stocks["ticker"].eq(ticker)]
        h_next = garch_next_variance(stock, fitted)
        h_by_date = pd.Series(h_next.to_numpy(), index=stock["date"].to_numpy())
        for row in group.itertuples():
            rv = simulate_rv(h_by_date[row.date], params, shocks, rng)
            hybrid = rv * (row.xgb_forecast / rv.mean())
            results.append({"date": row.date, "ticker": ticker, "p_mc": float(np.mean(rv > row.strike)),
                            "mc_mean": rv.mean(), "mc_q05": np.quantile(rv, 0.05), "mc_q95": np.quantile(rv, 0.95),
                            "p_mc_xgb": float(np.mean(hybrid > row.strike))})
    mc = pd.DataFrame(results)
    for c in ["p_mc", "p_mc_xgb"]:
        mc[c] = mc[c].clip(0.01, 0.99)
    return contracts.merge(mc, on=["date", "ticker"])


def mc_example(panel: pd.DataFrame, test: pd.DataFrame, garch_models: dict, ticker: str = "D05.SI") -> dict:
    """Histogram of one contract's simulated volatility (the stock's last test listing), for the dashboard."""
    row = test.loc[test["ticker"].eq(ticker)].sort_values("date").iloc[-1]
    fitted = garch_models[ticker]
    stock = panel.loc[panel["ticker"].eq(ticker) & (panel["date"] >= VALIDATION_START)].sort_values("date")
    h = pd.Series(garch_next_variance(stock, fitted).to_numpy(), index=stock["date"].to_numpy())[row["date"]]
    shocks = fitted.std_resid.dropna().to_numpy()
    shocks = (shocks - shocks.mean()) / shocks.std()
    rv = simulate_rv(h, tuple(fitted.params[k] for k in ["omega", "alpha[1]", "beta[1]"]), shocks,
                     np.random.default_rng(SEED))
    counts, edges = np.histogram(rv, bins=np.linspace(np.quantile(rv, 0.001), np.quantile(rv, 0.995), 31))
    return {"ticker": ticker, "date": row["date"].strftime("%Y-%m-%d"), "strike": float(row["strike"]),
            "realised": float(row["target"]), "p_above": float(np.mean(rv > row["strike"])),
            "q05": float(np.quantile(rv, 0.05)), "q95": float(np.quantile(rv, 0.95)), "mean": float(rv.mean()),
            "histogram": [{"rv": round(float((lo + hi) / 2), 2), "share": float(n / len(rv))}
                          for lo, hi, n in zip(edges[:-1], edges[1:], counts)]}


# ---------------------------------------------------------------- contracts and market price
def lognormal_prob(forecast, strike, sigma):
    """The engine's agent rule: log(target) ~ N(log(forecast) - sigma^2/2, sigma^2)."""
    return norm.cdf((np.log(forecast) - 0.5 * sigma ** 2 - np.log(strike)) / sigma)


def proxy_market(contracts: pd.DataFrame, forecasts: dict, prior_sigma=0.30, prior_weight=20) -> pd.Series:
    """Median of the engine agents' probabilities, each with an error width learned from settled contracts.

    Mirrors engine/src/market.cpp's agents; used as the price for validation contracts, where no
    engine run exists. Contracts are 21 sessions apart, so each listing's target is known by the next.
    """
    sum_sq = {m: 0.0 for m in forecasts}
    settled = 0
    prices = pd.Series(np.nan, index=contracts.index)
    for _, day in contracts.groupby("date", sort=True):
        probs, errors = [], {m: [] for m in forecasts}
        for m, f in forecasts.items():
            fc = day[["date", "ticker"]].merge(f, on=["date", "ticker"], how="left")["prediction"].to_numpy()
            sigma = np.sqrt((prior_sigma ** 2 * prior_weight + sum_sq[m]) / (prior_weight + settled))
            probs.append(np.clip(lognormal_prob(fc, day["strike"].to_numpy(), sigma), 0.01, 0.99))
            errors[m] = np.log(day["target"].to_numpy() / fc)
        prices.loc[day.index] = np.nanmedian(np.vstack(probs), axis=0)
        # Engine agents learn per contract; per-date averaging is close enough for a proxy.
        for m in forecasts:
            e = errors[m][np.isfinite(errors[m])]
            sum_sq[m] += float(np.mean(e ** 2)) if len(e) else 0.0
        settled += 1
    return prices.clip(0.01, 0.99)


def build_contracts(rows: pd.DataFrame, contracts_csv: Path, pred_dir: Path) -> pd.DataFrame:
    """Validation contracts every 21 sessions from 2 Jan 2023; test contracts exactly as the engine listed them."""
    val_rows = rows.loc[rows["split"].eq("validation")]
    dates = np.sort(val_rows["date"].unique())[::HORIZON]
    validation = val_rows.loc[val_rows["date"].isin(dates)].copy()
    validation_fc = {m: pd.read_parquet(pred_dir / f"{m}.parquet")[["date", "ticker", "prediction"]] for m in PROXY_MODELS}
    validation["price"] = proxy_market(validation, validation_fc)

    engine = pd.read_csv(contracts_csv, parse_dates=["date"])
    test = rows.loc[rows["split"].eq("test")].merge(
        engine[["date", "ticker", "market_prob", "outcome"]], on=["date", "ticker"])
    test_fc = {m: pd.read_parquet(pred_dir / "test" / f"{m}.parquet")[["date", "ticker", "prediction"]] for m in PROXY_MODELS}
    test["proxy_price"] = proxy_market(test, test_fc)
    test["price"] = test["market_prob"]
    contracts = pd.concat([validation, test], ignore_index=True)

    xgb = pd.concat([pd.read_parquet(pred_dir / "xgboost_stock.parquet"),
                     pd.read_parquet(pred_dir / "test" / "xgboost_stock.parquet")])[["date", "ticker", "prediction"]]
    contracts = contracts.merge(xgb.rename(columns={"prediction": "xgb_forecast"}), on=["date", "ticker"])
    return contracts.sort_values(["date", "ticker"]).reset_index(drop=True)


# ---------------------------------------------------------------- 5. Q-learning agent
ACTIONS = np.array([-1, 0, 1])  # sell, skip, buy (one lot)
LOT = 10
HALF_SPREAD = 0.02  # a taker crosses the engine's two-tick half spread
EDGE_BINS = [-0.15, -0.05, 0.05, 0.15]
FOREST_BINS = [-0.05, 0.05]
REGIME_BINS = [-1.0, 1.0]


def rl_state(c: pd.DataFrame) -> np.ndarray:
    """Discrete state: MC-hybrid edge (5 bins) x random-forest edge (3) x volatility regime rv21_z (3) = 45."""
    edge = np.digitize(c["p_mc_xgb"] - c["price"], EDGE_BINS)
    forest = np.digitize(c["p_forest"] - c["price"], FOREST_BINS)
    regime = np.digitize(c["rv21_z"].fillna(0), REGIME_BINS)
    return edge * 9 + forest * 3 + regime


def reward(action: np.ndarray, outcome: np.ndarray, price: np.ndarray) -> np.ndarray:
    """Dollars per lot (a contract pays $1): position x (outcome - price), minus the half spread when trading."""
    return LOT * (action * (outcome - price) - HALF_SPREAD * np.abs(action))


class QLearningTrader:
    """Tabular Q-learning with epsilon-greedy exploration.

    Contracts settle independently, so each is a one-step episode and the TD target is just the reward
    (gamma = 0). With a 1/N learning rate the update is the running average of observed rewards, which
    is every-visit Monte Carlo control. States with fewer than `min_visits` distinct training contracts
    default to skipping, so a handful of lucky contracts cannot set a trading rule.
    """

    def __init__(self, n_states=45, epochs=300, epsilon=0.3, min_visits=15, seed=SEED):
        self.q = np.zeros((n_states, len(ACTIONS)))
        self.n = np.zeros((n_states, len(ACTIONS)))
        self.epochs, self.epsilon, self.min_visits = epochs, epsilon, min_visits
        self.rng = np.random.default_rng(seed)

    def fit(self, states, outcomes, prices):
        self.contracts = np.bincount(states, minlength=len(self.q))
        for epoch in range(self.epochs):
            eps = self.epsilon * (1 - epoch / self.epochs) + 0.01
            for i in self.rng.permutation(len(states)):
                s = states[i]
                a = self.rng.integers(len(ACTIONS)) if self.rng.random() < eps else int(np.argmax(self.q[s]))
                r = reward(ACTIONS[a], outcomes[i], prices[i])
                self.n[s, a] += 1
                self.q[s, a] += (r - self.q[s, a]) / self.n[s, a]
        return self

    def act(self, states) -> np.ndarray:
        best = np.argmax(self.q[states], axis=1)
        trusted = (self.contracts[states] >= self.min_visits) & (self.q[states, best] > 0)
        return np.where(trusted, ACTIONS[best], 0)


def threshold_actions(p, price, edge=0.05) -> np.ndarray:
    return np.where(p - price > edge, 1, np.where(price - p > edge, -1, 0))


def agent_stats(actions, c: pd.DataFrame) -> dict:
    r = reward(actions, c["outcome"].to_numpy(), c["price"].to_numpy())
    daily = pd.Series(r).groupby(c["date"].to_numpy()).sum()
    t = daily.mean() / (daily.std() / np.sqrt(len(daily))) if daily.std() > 0 else np.nan
    trades = int((actions != 0).sum())
    hits = (np.sign(actions) * (c["outcome"].to_numpy() - c["price"].to_numpy()) > 0)[actions != 0]
    return {"trades": trades, "pnl": float(r.sum()), "per_trade": float(r.sum() / max(trades, 1)),
            "hit_rate": float(hits.mean()) if trades else None, "t": None if np.isnan(t) else float(t),
            "cumulative": daily.cumsum()}


def pnl_summary(name, actions, c: pd.DataFrame) -> list:
    s = agent_stats(actions, c)
    return [name, s["trades"], f"{s['pnl']:+.1f}", f"{s['per_trade']:+.3f}",
            "—" if s["hit_rate"] is None else f"{s['hit_rate']:.1%}", "—" if s["t"] is None else f"{s['t']:+.2f}"]


def round_floats(value, digits=6):
    """Trim float noise from the dashboard JSON (6 decimals: two beyond the 4 shown, so display rounding is unaffected)."""
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, dict):
        return {k: round_floats(v, digits) for k, v in value.items()}
    if isinstance(value, list):
        return [round_floats(v, digits) for v in value]
    return value


# ---------------------------------------------------------------- report
def main(snapshot: Path, contracts_csv: Path) -> None:
    panel = add_zscore_features(pd.read_parquet(snapshot / "panel_crypto.parquet"))
    k = strikes(panel)
    rows = modelling_rows(panel, k)
    pred_dir = PROJECT_DIR / "data" / "predictions" / snapshot.name
    model_dir = PROJECT_DIR / "data" / "models" / snapshot.name
    lines = ["# ML extensions: z-scores, time-series regression, tree classifiers, Monte Carlo and RL", "",
             f"Snapshot `{snapshot.name}`, Thai Beverage excluded. The contract question is the C++ engine's: "
             "*will the next 21 sessions' realised volatility exceed the stock's normal level K* "
             "(median training-period rv_21)? Fitting uses 2008-2022, settings are chosen by CV inside that period, "
             "the RL agent learns on 2023-24 contracts, and all scores are on the engine's 2025-26 contracts.", ""]

    # 1. z-scores
    outliers = return_outliers(panel)
    train = rows.loc[rows["split"].eq("train")]
    bucket = pd.cut(train["rv21_z"], [-np.inf, -2, -1, 0, 1, 2, np.inf])
    by_bucket = train.groupby(bucket, observed=True).agg(rows=("label", "size"), above_k=("label", "mean"),
                                                         target=("target", "median"))
    lines += ["## 1. Z-scores: outliers and volatility regimes", "",
              "A z-score measures how many standard deviations a value sits from its recent mean. "
              "All five z-score features use only data up to the row's date:", "",
              "| Feature | Definition |", "|---|---|",
              "| `rv21_z` | log rv_21 vs the stock's trailing 252 sessions |",
              "| `rv_shock_z` | log(rv_5 / rv_63) vs its trailing 252 sessions: a sudden volatility jump |",
              "| `ret21_z` | 21-day return / (rv_63 scaled to 21 days) |",
              "| `xs_rv21_z` | log rv_21 vs the other 28 stocks on the same date |",
              "| `vix_z` | log VIX vs its trailing 252 values |", "",
              f"**Outliers (training returns).** Return z-score = today's return / yesterday's rv_63 as a daily standard "
              f"deviation. A normal distribution puts 0.27% of days beyond |z| > 3; the median stock has "
              f"**{outliers['over_3'].median():.2%}** (range {outliers['over_3'].min():.2%} to {outliers['over_3'].max():.2%}), "
              f"and {outliers['over_5'].median():.2%} beyond |z| > 5 (normal: 0.00006%). Median excess kurtosis "
              f"{outliers['kurtosis'].median():.1f}. Returns are fat-tailed, which is why the Monte Carlo below resamples "
              "real standardised residuals instead of drawing normal shocks. Outliers are kept, not capped: they are "
              "the volatility being forecast.", "",
              "**Regimes.** Training rows grouped by `rv21_z`: when a stock's volatility is unusually high for it, the "
              "next month is far more likely to stay above normal (volatility clustering), but the median target falls "
              "back towards K (mean reversion).", ""]
    lines += markdown_table(["rv21_z", "Rows", "P(next RV > K)", "Median next RV"],
                            [[str(i), int(r.rows), f"{r.above_k:.1%}", f"{r.target:.1f}"] for i, r in by_bucket.iterrows()])

    # 2. ridge
    ridge_lines, ridge_dash = ridge_section(rows, pred_dir / "test")
    lines += ridge_lines

    # 3-4. contracts, classifiers, Monte Carlo
    print("Classifiers (purged CV on training rows):")
    classifiers, cv_tables = fit_classifiers(rows)
    contracts = build_contracts(rows, contracts_csv, pred_dir)
    for key, model in classifiers.items():
        contracts[f"p_{key}"] = proba(model, contracts)
    print("Monte Carlo simulation ...")
    contracts = monte_carlo(panel, contracts, joblib.load(model_dir / "garch.joblib"))
    contracts.to_parquet(pred_dir / "ml_contracts.parquet", index=False)
    val, test = contracts.loc[contracts["split"].eq("validation")], contracts.loc[contracts["split"].eq("test")]

    lines += ["## 3. Decision tree, random forest and logistic regression on the contract", "",
              "Each model predicts P(RV > K) directly from the stock, STI, US and z-score features plus "
              "`log_moneyness` = log(rv_21 / K). They are fitted on every training day (2008-2022) and "
              "settings are chosen by purged expanding-window CV log loss. The decision-tree column shows "
              "the bias-variance trade-off: shallow trees underfit, deep trees overfit.", ""]
    for key, (label, param, scores, best) in cv_tables.items():
        lines += [f"**{label}** (`{param}`; chosen {best})", ""]
        lines += markdown_table([param, "CV log loss"], [[v, f"{s:.4f}"] for v, s in scores])
    small_tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=200, random_state=SEED).fit(
        train[CLF_FEATURES].fillna(-999), train["label"])
    lines += ["A depth-3 tree, for reading (missing values shown as -999; `class` 1 = above K):", "", "```text",
              export_text(small_tree, feature_names=CLF_FEATURES, decimals=3, show_weights=False).rstrip(), "```", ""]
    importance = pd.Series(classifiers["forest"].feature_importances_, index=CLF_FEATURES).nlargest(10)
    lines += ["Random-forest impurity importance, top 10:", ""]
    lines += markdown_table(["Feature", "Importance"], [[f, f"{v:.3f}"] for f, v in importance.items()])

    lines += ["## 4. Monte Carlo simulation", "",
              f"For every contract, {N_PATHS:,} 21-session return paths are simulated from the stock's GARCH(1,1) "
              "(parameters fitted to training data and kept fixed; today's variance filtered from observed returns). "
              "Shocks are drawn with replacement from the stock's own standardised training residuals "
              "(filtered historical simulation). P(RV > K) is the share of simulated paths above K. "
              "**MC + XGBoost** keeps the simulated distribution's shape but rescales it to the stock-only XGBoost "
              "forecast, combining the ML point forecast with the simulated uncertainty.", ""]
    inside = ((test["target"] >= test["mc_q05"]) & (test["target"] <= test["mc_q95"])).mean()
    lines += [f"Calibration of the simulated 90% interval on test contracts: realised volatility fell inside "
              f"**{inside:.1%}** of the time (below 5%: {(test['target'] < test['mc_q05']).mean():.1%}, "
              f"above 95%: {(test['target'] > test['mc_q95']).mean():.1%}).", ""]

    # probability scores
    best_engine = pd.read_csv(contracts_csv.parent / "market_agents.csv").sort_values("brier").iloc[0]
    scored = [("Market price (engine consensus)", "price"), ("Proxy market (median agent)", "proxy_price"),
              ("Logistic regression", "p_logistic"), ("Decision tree", "p_tree"), ("Random forest", "p_forest"),
              ("Monte Carlo (GARCH-FHS)", "p_mc"), ("Monte Carlo + XGBoost", "p_mc_xgb")]
    y = test["outcome"]
    lines += ["### Probability accuracy on the engine's test contracts", "",
              f"{len(test)} contracts, {test['date'].nunique()} listing dates, base rate {y.mean():.1%}. "
              f"Lower Brier / log loss is better. For reference, the best engine agent "
              f"(`{best_engine['model']}`) scored Brier {best_engine['brier']:.4f}. The proxy market, used as the "
              f"price on validation contracts, correlates {test['proxy_price'].corr(test['price']):.2f} with the engine's "
              "test prices.", ""]
    lines += markdown_table(["Probability", "Brier", "Log loss"],
                            [[n, f"{brier_score_loss(y, test[c]):.4f}", f"{log_loss(y, test[c], labels=[0, 1]):.4f}"]
                             for n, c in scored])

    # 5. RL
    agent = QLearningTrader().fit(rl_state(val), val["label"].to_numpy(), val["price"].to_numpy())
    rl_actions = agent.act(rl_state(test))
    lines += ["## 5. Q-learning trading agent", "",
              f"State: the MC + XGBoost edge over the price (5 bins), the random forest's edge (3 bins) and the "
              f"volatility regime `rv21_z` (3 bins) = 45 states. Actions: sell, skip or buy one lot of {LOT} contracts. "
              f"Reward: lot x (outcome - price), minus a {HALF_SPREAD:.2f} half spread per contract traded. "
              f"Trained by epsilon-greedy Q-learning for {agent.epochs} passes over the {len(val)} validation "
              "contracts (2023-24, priced by the proxy market), then frozen and run on the test contracts at the "
              "engine's prices. Because each contract settles on its own, the Q-target is the reward itself "
              "(Monte Carlo control); states with fewer than 15 training contracts, or with no positive value, are skipped.", "",
              "Baselines trade whenever a model's probability differs from the price by more than 5 points. "
              "All agents take the market price and do not move it (a simplification against the engine, "
              "where every trade moves the book). The t-statistic uses P&L summed per listing date.", ""]
    agents = [("Q-learning agent", rl_actions)] + [
        (f"Threshold: {n}", threshold_actions(test[c].to_numpy(), test["price"].to_numpy()))
        for n, c in scored[2:]]
    lines += markdown_table(["Agent", "Trades", "P&L ($)", "$ per trade", "Hit rate", "t (by date)"],
                            [pnl_summary(n, a, test) for n, a in agents])
    policy = pd.DataFrame({"state": range(45), "edge": np.arange(45) // 9, "forest": np.arange(45) // 3 % 3,
                           "regime": np.arange(45) % 3, "action": agent.act(np.arange(45)),
                           "visits": agent.contracts})
    active = policy.loc[policy["action"] != 0]
    edge_names = ["< -15", "-15..-5", "-5..5", "5..15", "> 15"]
    lines += ["Learned policy, states where the agent trades (edges in probability points):", ""]
    lines += markdown_table(["MC edge", "Forest edge", "rv21_z", "Action", "Training contracts"],
                            [[edge_names[r.edge], ["< -5", "-5..5", "> 5"][r.forest], ["< -1", "-1..1", "> 1"][r.regime],
                              "buy" if r.action > 0 else "sell", r.visits] for r in active.itertuples()], numeric_from=4)
    lines += ["## Caveats", "",
              "- Test contracts are few (about 22 listing dates) and correlated across stocks on the same date, so "
              "P&L differences are noisy; check the t-statistics before drawing conclusions.",
              "- The RL agent learned from 2023-24 prices produced by the proxy market, not the engine. Its "
              "prices are close but not identical.",
              "- GARCH parameters are fixed at the 2022 fit; the Monte Carlo inherits any parameter drift.",
              "- Impurity importance favours continuous features with many split points; treat it as a ranking hint.", ""]

    stats = {n: agent_stats(a, test) for n, a in agents}
    curve = pd.DataFrame({n: s["cumulative"] for n, s in stats.items()})
    dash = {
        "snapshot": snapshot.name,
        "outliers": {"median_over_3": float(outliers["over_3"].median()), "normal_over_3": 0.0027,
                     "median_kurtosis": float(outliers["kurtosis"].median())},
        "regimes": [{"bucket": str(i), "rows": int(r.rows), "p_above": float(r.above_k), "median_target": float(r.target)}
                    for i, r in by_bucket.iterrows()],
        "ridge": ridge_dash,
        "classifiers_cv": {key: {"label": label, "param": param, "best": best,
                                 "scores": [{"value": v, "log_loss": s} for v, s in scores]}
                           for key, (label, param, scores, best) in cv_tables.items()},
        "importance": [{"feature": f, "importance": float(v)} for f, v in importance.items()],
        "monte_carlo": {"paths": N_PATHS, "coverage": float(inside),
                        "below": float((test["target"] < test["mc_q05"]).mean()),
                        "above": float((test["target"] > test["mc_q95"]).mean())},
        "probabilities": {"contracts": len(test), "dates": int(test["date"].nunique()), "base_rate": float(y.mean()),
                          "best_engine": {"model": best_engine["model"], "brier": float(best_engine["brier"])},
                          "rows": [{"name": n, "brier": float(brier_score_loss(y, test[c])),
                                    "log_loss": float(log_loss(y, test[c], labels=[0, 1]))} for n, c in scored]},
        "agents": [{"name": n, **{k: v for k, v in s.items() if k != "cumulative"}} for n, s in stats.items()],
        "pnl_curve": [{"date": d.strftime("%Y-%m-%d"), **{n: round(float(v), 2) for n, v in r.items()}}
                      for d, r in curve.iterrows()],
        "policy": [{"edge": edge_names[r.edge], "forest": ["< -5", "-5..5", "> 5"][r.forest],
                    "regime": ["< -1", "-1..1", "> 1"][r.regime], "action": "buy" if r.action > 0 else "sell",
                    "contracts": int(r.visits)} for r in active.itertuples()],
    }
    dash["monte_carlo"]["example"] = mc_example(panel, test, joblib.load(model_dir / "garch.joblib"))
    web_json = PROJECT_DIR / "web" / "public" / "ml_results.json"
    web_json.parent.mkdir(parents=True, exist_ok=True)
    web_json.write_text(json.dumps(round_floats(dash), separators=(",", ":"), default=float), encoding="utf-8")
    print(f"Dashboard data: {web_json}")

    report = PROJECT_DIR / "data" / "reports" / "ml_extensions.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report: {report}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("snapshot", type=Path, help="Processed folder, e.g. data/processed/2026-12-05")
    parser.add_argument("--contracts", type=Path, default=PROJECT_DIR / "engine" / "out" / "market_contracts.csv")
    args = parser.parse_args()
    main(args.snapshot, args.contracts)
