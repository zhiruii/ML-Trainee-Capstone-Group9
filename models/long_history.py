"""S&P 500 since 1965: has volatility behaviour changed across market eras, and which training window works?

STI stocks have no free daily data before 2000, so this uses the S&P 500 (Yahoo, from 1965) to ask the
long-history questions the SG data cannot answer:

1. Eras. Per decade: average volatility, persistence of monthly volatility, and the pooled HAR
   coefficients. Market structure changed a lot (electronic trading from the 1980s-90s, decimal prices
   in 2001, high-frequency trading from the late 2000s); stable coefficients mean old data is still useful.
2. Windows. Walk-forward HAR refits every January from 1980 to 2026, trained on the last 5, 10 or 20
   years, or on everything since 1965, 1990 or 2000 (where available). QLIKE by decade of forecasts.

    python -m models.long_history data/raw_long/sp500_1965.parquet

Writes data/reports/long_history.md.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from models.analysis import qlike_values
from models.xgb_report import format_p, markdown_table

PROJECT_DIR = Path(__file__).resolve().parents[1]
HAR = ["rv_1", "rv_5", "rv_21"]
ROLLING = {"5y": 5, "10y": 10, "20y": 20}
EXPANDING = {"since_1965": "1965-01-01", "since_1990": "1990-01-01", "since_2000": "2000-01-01"}
ERA_NOTES = {
    1960: "Floor trading, fixed commissions until 1975",
    1970: "Oil shocks, high inflation",
    1980: "Electronic order routing; 1987 crash",
    1990: "Electronic trading spreads; ETFs",
    2000: "Decimal prices (2001); dot-com and 2008 crises",
    2010: "High-frequency trading; low-volatility regime",
    2020: "COVID crash; 2022 rate shock",
}


def build(prices: pd.DataFrame) -> pd.DataFrame:
    """Same definitions as features.py: log returns, RV = 100 * sqrt(252 / w * sum r^2)."""
    d = prices.sort_values("date").reset_index(drop=True)
    r = np.log(d["close"] / d["close"].shift(1))
    for w in (1, 5, 21):
        d[f"rv_{w}"] = 100 * np.sqrt((252 / w) * (r ** 2).rolling(w).sum())
    d["target"] = d["rv_21"].shift(-21)
    d["target_end"] = d["date"].shift(-21)
    return d.dropna(subset=HAR).reset_index(drop=True)


def eras(d: pd.DataFrame) -> list:
    rows = []
    for decade, g in d.groupby(d["date"].dt.year // 10 * 10):
        g = g.dropna(subset=["target"])
        monthly = np.log(g["rv_21"].iloc[::21])
        fit = sm.OLS(g["target"], sm.add_constant(g[HAR])).fit(cov_type="HAC", cov_kwds={"maxlags": 21})
        rows.append([f"{decade}s", ERA_NOTES.get(decade, ""), len(g), g["rv_21"].mean(), monthly.autocorr(1),
                     fit.params["rv_1"], fit.params["rv_5"], fit.params["rv_21"],
                     fit.params[HAR].sum(), fit.rsquared])
    lines = ["## 1. Volatility across eras", "",
             "Pooled HAR fitted within each decade (target: next 21 sessions' realised volatility). "
             "Persistence = sum of the three HAR slopes; monthly autocorrelation uses non-overlapping 21-day windows.", ""]
    lines += markdown_table(
        ["Decade", "Market structure", "Days", "Mean RV (%)", "Monthly AC(1)", "β daily", "β weekly", "β monthly",
         "Persistence", "R²"],
        [[r[0], r[1], r[2], f"{r[3]:.1f}", f"{r[4]:.2f}", f"{r[5]:.2f}", f"{r[6]:.2f}", f"{r[7]:.2f}",
          f"{r[8]:.2f}", f"{r[9]:.2f}"] for r in rows], numeric_from=2)
    return lines


def walk_forward(d: pd.DataFrame) -> pd.DataFrame:
    fit_rows = d.dropna(subset=["target"])
    windows = {**ROLLING, **EXPANDING}
    out = []
    for year in range(1980, 2027):
        cutoff = pd.Timestamp(year=year, month=1, day=1)
        rows = d.loc[d["date"].dt.year.eq(year)].dropna(subset=["target"])
        if rows.empty:
            continue
        for name, spec in windows.items():
            start = cutoff - pd.DateOffset(years=spec) if isinstance(spec, int) else pd.Timestamp(spec)
            if start >= cutoff - pd.DateOffset(years=3):  # expanding window not yet 3 years old
                continue
            train = fit_rows.loc[(fit_rows["target_end"] < cutoff) & (fit_rows["date"] >= start)]
            model = sm.OLS(train["target"], sm.add_constant(train[HAR])).fit()
            pred = np.clip(model.predict(sm.add_constant(rows[HAR], has_constant="add")), 1e-6, None)
            out.append(rows[["date", "target"]].assign(year=year, window=name, prediction=pred.to_numpy()))
    return pd.concat(out, ignore_index=True)


def window_report(results: pd.DataFrame) -> list:
    results["decade"] = results["year"] // 10 * 10
    q = results.assign(loss=qlike_values(results["target"], results["prediction"]))
    table = q.pivot_table(index="decade", columns="window", values="loss", aggfunc="mean")
    order = [w for w in [*ROLLING, *EXPANDING] if w in table.columns]
    table = table[order]
    lines = ["## 2. Which training window? (walk-forward HAR, refitted every January)", "",
             "QLIKE of S&P 500 forecasts by decade of forecast (lower is better; best per decade in bold). "
             "Expanding windows appear once they have 3 years of data.", ""]
    rows = []
    for decade, r in table.iterrows():
        best = r.idxmin()
        rows.append([f"{decade}s"] + ["—" if pd.isna(v) else (f"**{v:.3f}**" if w == best else f"{v:.3f}")
                                      for w, v in r.items()])
    lines += markdown_table(["Forecasts in"] + order, rows)

    # The "technology" question on the SG test era: does pre-1990 / pre-2000 data help after 2008?
    recent = q.loc[q["year"] >= 2008]
    wide = recent.pivot_table(index="date", columns="window", values="loss")
    lines += ["### Does old data still help? Forecasts 2008-2026", ""]
    comp = []
    base = "since_1965"
    for w in order:
        if w == base:
            continue
        diff = (wide[w] - wide[base]).dropna()
        n = len(diff)
        c = (diff - diff.mean()).to_numpy()
        var = c @ c / n
        for k in range(1, 21):
            var += 2 * (1 - k / 21) * (c[k:] @ c[:-k]) / n
        stat = diff.mean() / np.sqrt(var / n)
        from math import erfc, sqrt
        comp.append([w, f"{wide[w].mean():.4f}", f"{diff.mean():+.4f}", f"{stat:+.2f}", format_p(erfc(abs(stat) / sqrt(2)))])
    lines += [f"Mean QLIKE since 2008 with all data since 1965: **{wide[base].mean():.4f}**. "
              "Difference > 0 means the alternative window is worse (DM test, Newey-West 20 lags).", ""]
    lines += markdown_table(["Window", "QLIKE 2008-26", "vs since_1965", "DM", "p"], comp)
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prices", type=Path)
    args = parser.parse_args()
    data = build(pd.read_parquet(args.prices))
    lines = ["# S&P 500 since 1965: eras and training windows", "",
             f"{len(data)} trading days, {data['date'].min():%d %b %Y} to {data['date'].max():%d %b %Y} "
             "(Yahoo `^GSPC`, closes only). Free daily data for STI stocks starts in 2000, so the long-history "
             "questions are answered on the US market.", ""]
    lines += eras(data)
    lines += window_report(walk_forward(data))
    report = PROJECT_DIR / "data" / "reports" / "long_history.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
