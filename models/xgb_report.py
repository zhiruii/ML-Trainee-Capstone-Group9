"""Compare XGBoost's validation forecasts with the baselines and write a report with figures."""

import argparse
import math
from pathlib import Path

import matplotlib
import matplotlib.dates as mdates
import matplotlib.font_manager
import numpy as np
import pandas as pd
import xgboost as xgb
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from evaluate import evaluate_qlike, evaluate_rmse
from models.xgb import FEATURE_GROUPS, MAIN_MODEL


PROJECT_DIR = Path(__file__).resolve().parents[1]
STRESS_VIX = 25  # forecasts made after a VIX close above 25 count as stressed

NAMES = {
    "xgboost": "XGBoost (all features)",
    "xgboost_stock_sti": "XGBoost (stock + STI)",
    "xgboost_stock": "XGBoost (stock)",
    "garch": "GARCH(1,1)",
    "har": "HAR (pooled)",
}
XGBOOST_MODELS = ["xgboost", "xgboost_stock_sti", "xgboost_stock"]
GROUP_NAMES = {"stock": "Stock history", "sti": "Singapore market (STI)", "us": "US market"}
FEATURE_NAMES = {
    "rv_1": "RV (1-day)",
    "rv_5": "RV (5-day)",
    "rv_21": "RV (21-day)",
    "rv_63": "RV (63-day)",
    "range_vol_21": "Range volatility (21-day)",
    "down_vol_21": "Downside volatility (21-day)",
    "ret_5": "Return (5-day)",
    "ret_21": "Return (21-day)",
    "drawdown_252": "Drawdown (252-day)",
    "vol_ratio_21": "Volume ratio (21-day)",
    "sti_rv_5": "STI RV (5-day)",
    "sti_rv_21": "STI RV (21-day)",
    "sti_drawdown_252": "STI drawdown (252-day)",
    "vix": "VIX",
    "fear_premium": "Fear premium",
    "spx_ret_1": "S&P 500 return (1-day)",
}

# NUS blue and orange, matching the paper, with Okabe-Ito green so colour-blind readers can
# still tell the series apart. XGBoost is blue in every figure.
COLOURS = {
    "xgboost": "#003D7C",
    "xgboost_stock_sti": "#4A7DB8",
    "xgboost_stock": "#9DB9DC",
    "har": "#EF7C00",
    "garch": "#009E73",
}
RED = "#D55E00"
DARK = "#1F242E"
GREY = "#7A828E"
LIGHT_GREY = "#E3E8EF"

# Use the paper's Carlito font when it is available, so figures match the text.
for font_file in (PROJECT_DIR / "docs" / "fonts").glob("Carlito-*.ttf"):
    matplotlib.font_manager.fontManager.addfont(str(font_file))

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Carlito", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "axes.titlesize": 11,
    "axes.titlelocation": "left",
    "axes.edgecolor": DARK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "xtick.color": DARK,
    "ytick.color": DARK,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "grid.color": "#DDDDDD",
    "grid.linewidth": 0.6,
}


def load_forecasts(panel: pd.DataFrame, prediction_dir: Path) -> pd.DataFrame:
    """Put every model's forecasts side by side on the stock-days that all of them cover."""
    table = panel[["date", "ticker", "split", "target", "vix"]]
    for name in NAMES:
        forecasts = pd.read_parquet(prediction_dir / f"{name}.parquet")
        forecasts = forecasts[["date", "ticker", "prediction"]].rename(columns={"prediction": name})
        table = table.merge(forecasts, on=["date", "ticker"])
    # GARCH has no forecast for a day with a missing return, and QLIKE needs positive values.
    values = table[["target"] + list(NAMES)]
    return table.loc[np.isfinite(values).all(axis=1) & values.gt(0).all(axis=1)].reset_index(drop=True)


def qlike(rows: pd.DataFrame, model: str) -> float:
    """QLIKE of one model's forecasts, scored with evaluate.py."""
    return evaluate_qlike(rows.assign(prediction=rows[model]))[0]


def diebold_mariano(table: pd.DataFrame, model: str, baseline: str, lags: int = 20) -> tuple:
    """Diebold-Mariano test on QLIKE loss. A negative statistic means `model` has the lower loss.

    The loss difference is averaged across stocks each day, because stocks move together.
    Targets overlap for 21 days, so the variance uses Newey-West weights over 20 lags.
    Returns the mean daily loss difference, the statistic and a two-sided p-value.
    """
    def loss(column):
        ratio = (table["target"] / table[column]) ** 2
        return ratio - np.log(ratio) - 1

    d = (loss(model) - loss(baseline)).groupby(table["date"]).mean().to_numpy()
    n = len(d)
    centred = d - d.mean()
    variance = centred @ centred / n
    for k in range(1, lags + 1):
        variance += 2 * (1 - k / (lags + 1)) * (centred[k:] @ centred[:-k]) / n
    statistic = d.mean() / math.sqrt(variance / n)
    p_value = math.erfc(abs(statistic) / math.sqrt(2))
    return d.mean(), statistic, p_value


def write_report(panel: pd.DataFrame, prediction_dir: Path, booster: xgb.Booster,
                 report_path: Path, snapshot: str) -> None:
    """Score every model on the same forecasts, then write the report and its figures."""
    table = load_forecasts(panel, prediction_dir)
    calm = table["vix"] <= STRESS_VIX
    stressed = table["vix"] > STRESS_VIX

    scores = pd.DataFrame(index=list(NAMES), columns=["qlike", "calm", "stressed", "rmse"], dtype=float)
    for name in NAMES:
        rmse, _ = evaluate_rmse(table.assign(prediction=table[name]))
        scores.loc[name] = [qlike(table, name), qlike(table[calm], name), qlike(table[stressed], name), rmse]

    by_stock = {}
    for ticker, rows in table.groupby("ticker"):
        by_stock[ticker] = {name: qlike(rows, name) for name in NAMES}
    by_stock = pd.DataFrame.from_dict(by_stock, orient="index")

    tests = {}
    for baseline in ["har", "garch"]:
        for name in XGBOOST_MODELS:
            tests[name, baseline] = diebold_mariano(table, name, baseline)

    gain = pd.Series(booster.get_score(importance_type="total_gain"), dtype=float)
    shares = (gain / gain.sum()).reindex(booster.feature_names, fill_value=0.0)

    figure_dir = report_path.with_suffix("")
    figure_dir.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context(STYLE):
        figures = {
            "loss_functions": plot_loss_functions(),
            "qlike_by_model": plot_qlike_by_model(scores),
            "significance": plot_significance(tests),
            "feature_groups": plot_feature_groups(scores),
            "qlike_by_stock": plot_qlike_by_stock(by_stock),
            "forecast_vs_realized": plot_forecasts(table),
            "feature_importance": plot_feature_importance(shares),
        }
        for name, figure in figures.items():
            figure.savefig(figure_dir / f"{name}.png", dpi=200, bbox_inches="tight")

    text = report_text(table, scores, by_stock, tests, shares, figure_dir.name, snapshot)
    report_path.write_text(text, encoding="utf-8")


def report_text(table, scores, by_stock, tests, shares, folder, snapshot) -> str:
    main, har, garch = scores.loc[MAIN_MODEL], scores.loc["har"], scores.loc["garch"]
    n_stocks = len(by_stock)
    beats_har = (by_stock[MAIN_MODEL] < by_stock["har"]).sum()
    beats_garch = (by_stock[MAIN_MODEL] < by_stock["garch"]).sum()
    n_stressed = (table["vix"] > STRESS_VIX).sum()
    start, end = table["date"].min(), table["date"].max()

    lines = [
        "# XGBoost volatility forecasts: validation results",
        "",
        f"Forecasts of each stock's volatility over the next 21 trading days for {n_stocks} STI stocks, "
        f"{start.day} {start:%b %Y} to {end.day} {end:%b %Y} (data snapshot {snapshot}). The test period "
        "(2025 onward) is kept for the final evaluation.",
        "",
        "## Summary",
        "",
        f"The main XGBoost model has a validation QLIKE of {main['qlike']:.3f}, against {har['qlike']:.3f} for "
        f"pooled HAR and {garch['qlike']:.3f} for GARCH(1,1). The difference from HAR is "
        f"{significance(tests[MAIN_MODEL, 'har'][2])}, and the difference from GARCH is "
        f"{significance(tests[MAIN_MODEL, 'garch'][2])}. "
        f"XGBoost has the lower QLIKE for {beats_har} of {n_stocks} stocks against HAR and for {beats_garch} "
        "against GARCH.",
        "",
        f"On stressed days ({n_stressed} forecasts) XGBoost scores {main['stressed']:.3f}, against "
        f"{har['stressed']:.3f} for HAR and {garch['stressed']:.3f} for GARCH. XGBoost's settings and number of "
        "trees were chosen on this validation period, so its scores here are slightly optimistic.",
        "",
    ]
    lines += markdown_table(
        ["Validation", NAMES[MAIN_MODEL], NAMES["har"], NAMES["garch"]],
        [
            ["QLIKE, all days"] + [f"{s['qlike']:.3f}" for s in (main, har, garch)],
            ["QLIKE, calm days"] + [f"{s['calm']:.3f}" for s in (main, har, garch)],
            ["QLIKE, stressed days"] + [f"{s['stressed']:.3f}" for s in (main, har, garch)],
            ["RMSE (volatility points)"] + [f"{s['rmse']:.2f}" for s in (main, har, garch)],
        ],
    )
    lines += [
        f"Lower is better. Stressed days follow a VIX close above {STRESS_VIX} ({n_stressed} of {len(table):,} "
        f"forecasts) and calm days a close at or below {STRESS_VIX}. All models are scored on the same forecasts.",
        "",
        "## Metrics",
        "",
        r"Each forecast $\hat{\sigma}_i$ is compared with the realized volatility $\sigma_i$ over the next 21 "
        r"trading days, both annualised in percent. For a forecast made on day $t$, with daily log returns $r$:",
        "",
        r"$$\sigma_t = 100\sqrt{\frac{252}{21}\sum_{k=1}^{21} r_{t+k}^{2}}$$",
        "",
        r"Over $N$ forecasts:",
        "",
        r"$$\mathrm{QLIKE} = \frac{1}{N}\sum_{i=1}^{N}\left(\frac{\sigma_i^{2}}{\hat{\sigma}_i^{2}}"
        r" - \ln\frac{\sigma_i^{2}}{\hat{\sigma}_i^{2}} - 1\right)$$",
        "",
        r"$$\mathrm{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^{N}\left(\sigma_i - \hat{\sigma}_i\right)^{2}}$$",
        "",
        "QLIKE is zero for a perfect forecast and penalises forecasts that are too low more than forecasts "
        "that are too high (panel a). Squared error, the basis of RMSE, is symmetric (panel b).",
        "",
        f"![QLIKE and squared-error loss]({folder}/loss_functions.png)",
        "",
        "## Results by model",
        "",
        f"![Validation QLIKE by model]({folder}/qlike_by_model.png)",
        "",
    ]
    rows = []
    for name, row in scores.sort_values("qlike").iterrows():
        label = f"**{NAMES[name]}**" if name == MAIN_MODEL else NAMES[name]
        rows.append([label, f"{row['qlike']:.3f}", f"{row['calm']:.3f}", f"{row['stressed']:.3f}",
                     f"{row['rmse']:.2f}"])
    lines += markdown_table(["Model", "QLIKE", "Calm days", "Stressed days", "RMSE"], rows)
    lines += [
        "Each XGBoost model adds one feature group to the one before. The figure below follows XGBoost's QLIKE "
        "as each group is added, on calm and on stressed days, with the two baselines for reference.",
        "",
        f"![QLIKE as feature groups are added]({folder}/feature_groups.png)",
        "",
        "## Significance",
        "",
        "A Diebold-Mariano test checks whether XGBoost's lower QLIKE could be due to chance. For each day $t$, "
        "the QLIKE loss is averaged across stocks, and $d_t$ is XGBoost's average loss minus the baseline's. "
        r"With $T$ days and $\hat{\gamma}_k$ the autocovariance of $d_t$ at lag $k$:",
        "",
        r"$$\mathrm{DM} = \frac{\bar{d}}{\sqrt{\hat{V}/T}}, \qquad "
        r"\hat{V} = \hat{\gamma}_0 + 2\sum_{k=1}^{20}\left(1 - \frac{k}{21}\right)\hat{\gamma}_k$$",
        "",
        "The Newey-West weights allow for the 21-day targets overlapping. A negative statistic favours "
        "XGBoost, and |DM| above 1.96 is significant at the 5% level.",
        "",
        f"![QLIKE difference with 95% confidence intervals]({folder}/significance.png)",
        "",
    ]
    rows = []
    for (name, baseline), (gap, statistic, p_value) in tests.items():
        rows.append([f"{NAMES[name]} vs {NAMES[baseline]}", f"{gap:+.4f}", f"{statistic:.2f}", format_p(p_value)])
    lines += markdown_table(["Comparison", "Mean daily QLIKE difference", "DM statistic", "p-value"], rows)

    lines += [
        "## Results by stock",
        "",
        "Each point is one stock. Points below the diagonal are stocks where XGBoost has the lower QLIKE.",
        "",
        f"![QLIKE by stock against each baseline]({folder}/qlike_by_stock.png)",
        "",
    ]
    rows = []
    for ticker, row in by_stock.sort_values(MAIN_MODEL).iterrows():
        change = (row[MAIN_MODEL] - row["har"]) / row["har"]
        rows.append([ticker, f"{row[MAIN_MODEL]:.3f}", f"{row['har']:.3f}", f"{row['garch']:.3f}", f"{change:+.0%}"])
    lines += markdown_table(["Stock", NAMES[MAIN_MODEL], NAMES["har"], NAMES["garch"], "Change vs HAR"], rows)

    realized = table["target"]
    rows = [["Realized volatility", f"{realized.mean():.1f}", f"{realized.std(ddof=0):.1f}", ""]]
    for name in (MAIN_MODEL, "har", "garch"):
        rows.append([NAMES[name], f"{table[name].mean():.1f}", f"{table[name].std(ddof=0):.1f}",
                     f"{np.corrcoef(table[name], realized)[0, 1]:.2f}"])
    lines += [
        "## Forecasts over time",
        "",
        f"![Forecast and realized volatility]({folder}/forecast_vs_realized.png)",
        "",
    ]
    lines += markdown_table(["Series", "Mean (%)", "Standard deviation", "Correlation with realized"], rows)

    group_of = {feature: group for group, features in FEATURE_GROUPS.items() for feature in features}
    rows = []
    for feature, share in shares.sort_values(ascending=False).items():
        if share == 0:
            share_text = "not used"
        elif share < 0.0005:
            share_text = "<0.1%"
        else:
            share_text = f"{share:.1%}"
        rows.append([FEATURE_NAMES[feature], GROUP_NAMES[group_of[feature]], share_text])
    lines += ["## Feature importance", "", f"![Feature importance]({folder}/feature_importance.png)", ""]
    lines += markdown_table(["Feature", "Group", "Share of gain"], rows, numeric_from=2)
    return "\n".join(lines).rstrip() + "\n"


def plot_loss_functions() -> Figure:
    """QLIKE and squared-error loss for one example realized volatility."""
    sigma = 20.0
    forecast = np.linspace(5, 35, 500)
    ratio = (sigma / forecast) ** 2
    panels = [
        ("(a) QLIKE", ratio - np.log(ratio) - 1, COLOURS[MAIN_MODEL], 3.0,
         r"$L = \dfrac{\sigma^2}{\hat{\sigma}^2} - \ln\dfrac{\sigma^2}{\hat{\sigma}^2} - 1$"),
        ("(b) Squared error", (sigma - forecast) ** 2, DARK, 240.0, r"$L = (\sigma - \hat{\sigma})^2$"),
    ]

    fig = Figure(figsize=(7.2, 3.0))
    for ax, (title, loss, colour, top, formula) in zip(fig.subplots(1, 2), panels):
        ax.plot(forecast, loss, color=colour, linewidth=1.6)
        ax.axvline(sigma, color=GREY, linestyle="--", linewidth=0.8)
        ax.text(sigma + 0.6, top * 0.92, r"$\sigma = 20\%$", color=GREY, fontsize=9)
        ax.text(0.56, 0.72, formula, transform=ax.transAxes, fontsize=11)
        ax.set(xlim=(5, 35), ylim=(0, top), title=title, ylabel="Loss",
               xlabel=r"Forecast volatility, $\hat{\sigma}$ (%)")
        ax.grid(axis="y")
    fig.tight_layout(w_pad=2.5)
    return fig


def plot_qlike_by_model(scores: pd.DataFrame) -> Figure:
    """Validation QLIKE per model on all days, calm days and stressed days."""
    scores = scores.sort_values("qlike", ascending=False)  # barh draws from the bottom, so the best ends on top
    y = np.arange(len(scores))
    xmax = scores[["qlike", "calm", "stressed"]].max().max() * 1.25
    panels = [("qlike", "(a) All days"), ("calm", "(b) Calm days"), ("stressed", f"(c) VIX > {STRESS_VIX}")]

    fig = Figure(figsize=(8.0, 0.4 * len(scores) + 1.1))
    axes = fig.subplots(1, 3, sharey=True)
    for ax, (column, title) in zip(axes, panels):
        ax.barh(y, scores[column], height=0.6, color=[COLOURS[name] for name in scores.index])
        for position, value in zip(y, scores[column]):
            ax.text(value + xmax * 0.015, position, f"{value:.3f}", va="center", fontsize=8.5)
        ax.set(xlim=(0, xmax), xlabel="QLIKE", title=title)
        ax.grid(axis="x")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, [NAMES[name] for name in scores.index])
    fig.tight_layout(w_pad=1.5)
    return fig


def plot_significance(tests: dict) -> Figure:
    """Each XGBoost model's QLIKE difference from each baseline, with a 95% confidence interval."""
    y = np.arange(len(XGBOOST_MODELS))[::-1]
    # The standard error is gap / statistic, so 1.96 of them gives the 95% interval.
    widest = max(abs(gap) + 1.96 * abs(gap / statistic) for gap, statistic, _ in tests.values())

    fig = Figure(figsize=(7.2, 0.45 * len(XGBOOST_MODELS) + 1.6))
    axes = fig.subplots(1, 2, sharey=True)
    for ax, (letter, baseline) in zip(axes, [("a", "har"), ("b", "garch")]):
        ax.axvline(0, color=DARK, linewidth=0.8)
        for position, name in zip(y, XGBOOST_MODELS):
            gap, statistic, p_value = tests[name, baseline]
            ax.errorbar(gap, position, xerr=1.96 * abs(gap / statistic), fmt="o", color=COLOURS[name],
                        markersize=6, capsize=3, linewidth=1.4, markeredgecolor="white", markeredgewidth=0.8)
            label = "p < 0.001" if p_value < 0.001 else f"p = {p_value:.3f}"
            # x in axes units, y in data units, so the p-values line up on the right.
            ax.text(0.98, position, label, transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=8.5)
        ax.set(xlim=(-1.25 * widest, 1.25 * widest), ylim=(-0.6, len(XGBOOST_MODELS) - 0.4),
               title=f"({letter}) Against {NAMES[baseline]}", xlabel="QLIKE difference (negative: XGBoost better)")
        ax.grid(axis="x")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, [NAMES[name] for name in XGBOOST_MODELS])
    fig.tight_layout(w_pad=2.0)
    return fig


def plot_feature_groups(scores: pd.DataFrame) -> Figure:
    """XGBoost's QLIKE as feature groups are added, on calm and stressed days, against the baselines."""
    steps = ["xgboost_stock", "xgboost_stock_sti", "xgboost"]
    x = np.arange(len(steps))

    fig = Figure(figsize=(7.2, 3.2))
    axes = fig.subplots(1, 2)
    for ax, (column, title) in zip(axes, [("calm", "(a) Calm days"), ("stressed", f"(b) VIX > {STRESS_VIX}")]):
        values = scores.loc[steps, column]
        baselines = scores.loc[["har", "garch"], column]
        ax.plot(x, values, color=COLOURS[MAIN_MODEL], marker="o", markersize=6, linewidth=1.6,
                markeredgecolor="white", markeredgewidth=0.8, label="XGBoost")
        for baseline, level in baselines.items():
            ax.axhline(level, color=COLOURS[baseline], linestyle="--", linewidth=1.2, label=NAMES[baseline])
        for position, value in zip(x, values):
            # Put the label on the side away from the nearest baseline so the two don't overlap.
            nearest = baselines.iloc[(baselines - value).abs().argmin()]
            offset = -14 if nearest > value else 7
            ax.annotate(f"{value:.3f}", (position, value), xytext=(0, offset), textcoords="offset points",
                        ha="center", fontsize=8.5)

        levels = list(values) + list(baselines)
        pad = 0.25 * (max(levels) - min(levels))
        ax.set_ylim(min(levels) - pad, max(levels) + pad)
        ax.set_xlim(-0.4, len(steps) - 0.6)
        ax.set_xticks(x, ["Stock history", "+ STI", "+ US market"])
        ax.set(title=title, ylabel="QLIKE")
        ax.grid(axis="y")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    fig.tight_layout(w_pad=2.5)
    return fig


def plot_qlike_by_stock(by_stock: pd.DataFrame) -> Figure:
    """Each stock's XGBoost QLIKE against its QLIKE under each baseline."""
    values = by_stock[[MAIN_MODEL, "har", "garch"]]
    low, high = 0.9 * values.min().min(), 1.05 * values.max().max()

    fig = Figure(figsize=(7.2, 3.8))
    axes = fig.subplots(1, 2, sharey=True)
    for ax, (letter, baseline) in zip(axes, [("a", "har"), ("b", "garch")]):
        x, y = by_stock[baseline], by_stock[MAIN_MODEL]
        better = y < x
        ax.plot([low, high], [low, high], color=GREY, linestyle="--", linewidth=0.8)
        ax.scatter(x[better], y[better], s=28, color=COLOURS[MAIN_MODEL], edgecolor="white", linewidth=0.6,
                   label=f"XGBoost lower ({better.sum()} stocks)")
        ax.scatter(x[~better], y[~better], s=28, color=RED, edgecolor="white", linewidth=0.6,
                   label=f"XGBoost higher ({(~better).sum()} stocks)")
        ax.set(xlim=(low, high), ylim=(low, high), title=f"({letter}) Against {NAMES[baseline]}",
               xlabel=f"{NAMES[baseline]} QLIKE")
        ax.set_aspect("equal")
        ax.grid(True)
        ax.legend(loc="upper left", handletextpad=0.3)
    axes[0].set_ylabel(f"{NAMES[MAIN_MODEL]} QLIKE")
    fig.tight_layout(w_pad=2.0)
    return fig


def plot_forecasts(table: pd.DataFrame) -> Figure:
    """The average XGBoost forecast across stocks against the realized volatility that followed."""
    daily = table.groupby("date")[["target", MAIN_MODEL, "vix"]].mean()
    peak = daily[MAIN_MODEL].idxmax()

    fig = Figure(figsize=(7.2, 3.3))
    ax = fig.subplots()
    for day in daily.index[daily["vix"] > STRESS_VIX]:
        ax.axvspan(day - pd.Timedelta(days=1), day + pd.Timedelta(days=1), color=LIGHT_GREY, linewidth=0)
    ax.plot(daily.index, daily["target"], color=GREY, linewidth=1.0, label="Realised volatility (next 21 days)")
    ax.plot(daily.index, daily[MAIN_MODEL], color=COLOURS[MAIN_MODEL], linewidth=1.6, label="XGBoost forecast")
    ax.annotate(f"{peak.day} {peak:%b %Y}", xy=(peak, daily.loc[peak, MAIN_MODEL]), xytext=(-36, 0),
                textcoords="offset points", ha="right", va="center", fontsize=8.5,
                arrowprops={"arrowstyle": "-", "color": DARK, "linewidth": 0.6})

    ax.set_xlim(daily.index.min(), daily.index.max())
    ax.set_ylim(0, daily[["target", MAIN_MODEL]].max().max() * 1.1)
    ax.set(xlabel="Forecast date", ylabel="Annualised volatility (%)")
    ax.set_title("Average forecast and realised volatility across stocks", pad=24)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.grid(axis="y")
    handles, _ = ax.get_legend_handles_labels()
    handles.append(Patch(color=LIGHT_GREY, label=f"VIX > {STRESS_VIX}"))
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, borderaxespad=0.2)
    fig.tight_layout()
    return fig


def plot_feature_importance(shares: pd.Series) -> Figure:
    """The main model's share of total gain per feature, grouped by feature group."""
    labels, values = [], []
    for group, features in FEATURE_GROUPS.items():
        group_shares = shares[features].sort_values(ascending=False)
        # Each group starts with a heading row that has no bar.
        labels.append(f"{GROUP_NAMES[group]} ({group_shares.sum():.0%})")
        values.append(None)
        for feature, share in group_shares.items():
            labels.append(FEATURE_NAMES[feature])
            values.append(100 * share)
    top = max(value for value in values if value is not None)
    y = np.arange(len(labels))[::-1]

    fig = Figure(figsize=(6.4, 0.24 * len(labels) + 1.0))
    ax = fig.subplots()
    for position, value in zip(y, values):
        if value is None:
            continue
        ax.barh(position, value, height=0.6, color=COLOURS[MAIN_MODEL])
        if value == 0:
            ax.text(top * 0.01, position, "not used", va="center", fontsize=8, color=GREY)
        else:
            ax.text(value + top * 0.01, position, f"{value:.1f}" if value >= 0.05 else "<0.1",
                    va="center", fontsize=8)
    ax.set_yticks(y, labels)
    for label, value in zip(ax.get_yticklabels(), values):
        if value is None:
            label.set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.set(xlim=(0, top * 1.12), xlabel="Share of total gain (%)",
           title=f"Feature importance, {NAMES[MAIN_MODEL]}")
    ax.grid(axis="x")
    fig.tight_layout()
    return fig


def markdown_table(header: list, rows: list, numeric_from: int = 1) -> list:
    """Return the lines of a markdown table, right-aligning columns from `numeric_from` on."""
    align = ["---" if i < numeric_from else "---:" for i in range(len(header))]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return lines + [""]


def format_p(p_value: float) -> str:
    return "< 0.001" if p_value < 0.001 else f"{p_value:.3f}"


def significance(p_value: float) -> str:
    word = "statistically significant" if p_value < 0.05 else "not statistically significant"
    return f"{word} (p-value {format_p(p_value)})"


# Start here: load the panel, the saved forecasts and the main model, then write the report.
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="Processed folder, e.g. data/processed/2026-12-05")
    args = parser.parse_args()

    booster = xgb.Booster()
    booster.load_model(PROJECT_DIR / "data" / "models" / args.snapshot.name / "xgboost.json")
    panel = pd.read_parquet(args.snapshot / "panel.parquet")
    report_path = PROJECT_DIR / "data" / "reports" / "xgboost.md"
    write_report(panel, PROJECT_DIR / "data" / "predictions" / args.snapshot.name, booster, report_path,
                 args.snapshot.name)
    print(f"Report: {report_path}")
