"""Write a test-only report, reusing the validation report's plotting style."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import xgboost as xgb

from models.xgb import MAIN_MODEL
from models.xgb_report import (
    NAMES, STRESS_VIX, STYLE, XGBOOST_MODELS, diebold_mariano, format_p,
    markdown_table, plot_feature_groups, plot_feature_importance, plot_forecasts,
    plot_loss_functions, plot_qlike_by_model, plot_qlike_by_stock, plot_significance,
)


PROJECT_DIR = Path(__file__).resolve().parents[1]


def qlike_loss(rows: pd.DataFrame, model: str) -> pd.Series:
    """Return per-row test losses without evaluate.py's validation-only filter."""
    ratio = (rows["target"] / rows[model]) ** 2
    return ratio - np.log(ratio) - 1


def rmse(rows: pd.DataFrame, model: str) -> float:
    """Return RMSE in annualised volatility percentage points."""
    return float(np.sqrt(((rows[model] - rows["target"]) ** 2).mean()))


def load_test_forecasts(panel: pd.DataFrame, prediction_dir: Path) -> tuple:
    """Return matching usable test rows and original forecast counts per model."""
    table = panel.loc[panel["split"].eq("test"), ["date", "ticker", "split", "target", "vix"]]
    counts = {}
    for name in NAMES:
        forecasts = pd.read_parquet(prediction_dir / f"{name}.parquet")
        if not forecasts["split"].eq("test").all():
            raise ValueError(f"{name} contains forecasts outside the test split")
        counts[name] = len(forecasts)
        forecasts = forecasts[["date", "ticker", "prediction"]].rename(columns={"prediction": name})
        table = table.merge(forecasts, on=["date", "ticker"], validate="one_to_one")
    values = table[["target"] + list(NAMES)]
    table = table.loc[np.isfinite(values).all(axis=1) & values.gt(0).all(axis=1)]
    if table.empty:
        raise ValueError("No matching usable test forecasts to report")
    return table.sort_values(["date", "ticker"]).reset_index(drop=True), counts


def write_test_report(snapshot: Path) -> Path:
    """Score test forecasts and save a separate Markdown report and seven figures."""
    panel = pd.read_parquet(snapshot / "panel.parquet")
    prediction_dir = PROJECT_DIR / "data" / "predictions" / snapshot.name / "test"
    table, counts = load_test_forecasts(panel, prediction_dir)
    calm = table["vix"] <= STRESS_VIX
    stressed = table["vix"] > STRESS_VIX

    # All models use the same test rows; VIX is needed only for regime classification.
    scores = pd.DataFrame(index=list(NAMES), columns=[
        "qlike", "rmse", "calm", "stressed", "calm_rmse", "stressed_rmse",
    ], dtype=float)
    for name in NAMES:
        scores.loc[name] = [
            qlike_loss(table, name).mean(), rmse(table, name),
            qlike_loss(table.loc[calm], name).mean(), qlike_loss(table.loc[stressed], name).mean(),
            rmse(table.loc[calm], name), rmse(table.loc[stressed], name),
        ]
    losses = pd.DataFrame({name: qlike_loss(table, name) for name in NAMES})
    by_stock = losses.groupby(table["ticker"]).mean()
    tests = {(name, baseline): diebold_mariano(table, name, baseline)
             for baseline in ["har", "garch"] for name in XGBOOST_MODELS}

    model_dir = PROJECT_DIR / "data" / "models" / snapshot.name
    booster = xgb.Booster()
    booster.load_model(model_dir / f"{MAIN_MODEL}.json")
    gain = pd.Series(booster.get_score(importance_type="total_gain"), dtype=float)
    shares = (gain / gain.sum()).reindex(booster.feature_names, fill_value=0.0)
    model_trees = {}
    for name in XGBOOST_MODELS:
        model = xgb.Booster()
        model.load_model(model_dir / f"{name}.json")
        model_trees[name] = model.num_boosted_rounds()

    report_path = PROJECT_DIR / "data" / "reports" / "xgboost_test.md"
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

    lines = [
        "# XGBoost volatility forecasts: test results", "",
        f"Snapshot: `{snapshot.name}`. {table['ticker'].nunique()} stocks, {len(table):,} forecasts, "
        f"{table['date'].nunique()} distinct dates: {table['date'].min():%d %b %Y} to "
        f"{table['date'].max():%d %b %Y}.", "",
        "Models were fitted on training history through 2022. XGBoost settings and tree counts "
        "were selected using validation through 2024. "
        "The test run only loads exported models; it does not fit, tune, or select them. "
        "GARCH parameters remain fixed while observed returns update its variance state.", "",
        "## Overall performance", "", "Lower is better. RMSE is in volatility percentage points.", "",
    ]
    lines += markdown_table(["Model", "QLIKE", "RMSE"], [
        [NAMES[name], f"{row.qlike:.6f}", f"{row.rmse:.6f}"]
        for name, row in scores.sort_values("qlike").iterrows()
    ])
    lines += [f"![Test QLIKE by model]({figure_dir.name}/qlike_by_model.png)", "",
              "## Coverage", "", "All headline scores use the same positive, finite stock-date rows.", ""]
    lines += markdown_table(["Model", "Saved rows", "Scored rows", "Excluded rows"], [
        [NAMES[name], counts[name], len(table), counts[name] - len(table)] for name in NAMES
    ])
    lines += ["## Calm and stressed dates", "",
              f"Classification uses VIX available at the forecast date: stressed above {STRESS_VIX}, "
              "calm at or below it. Missing VIX remains in overall scores but in neither regime.", ""]
    lines += markdown_table(["Regime", "Stock-date rows", "Distinct dates"], [
        [label, int(mask.sum()), table.loc[mask, "date"].nunique()]
        for label, mask in [("Calm", calm), ("Stressed", stressed), ("Missing VIX", table["vix"].isna())]
    ])
    lines += markdown_table(["Model", "Calm QLIKE", "Stressed QLIKE", "Calm RMSE", "Stressed RMSE"], [
        [NAMES[name], f"{row.calm:.6f}", f"{row.stressed:.6f}",
         f"{row.calm_rmse:.6f}", f"{row.stressed_rmse:.6f}"] for name, row in scores.iterrows()
    ])
    lines += [f"![Feature-group comparison]({figure_dir.name}/feature_groups.png)", "",
              "## Diebold-Mariano comparisons", "",
              "QLIKE loss differences are averaged across stocks each date, with Newey-West adjustment "
              "over 20 lags. Negative differences favour XGBoost. These are nominal two-sided p-values, "
              "without adjustment for the six comparisons.", ""]
    lines += markdown_table(["Comparison", "Mean difference", "DM statistic", "p-value"], [
        [f"{NAMES[name]} vs {NAMES[baseline]}", f"{gap:+.6f}", f"{statistic:.3f}", format_p(p_value)]
        for (name, baseline), (gap, statistic, p_value) in tests.items()
    ])
    lines += [f"![Significance comparisons]({figure_dir.name}/significance.png)", "",
              "## Results by stock", "",
              f"![Stock-level comparison]({figure_dir.name}/qlike_by_stock.png)", ""]
    lines += markdown_table(["Stock"] + [NAMES[name] for name in NAMES], [
        [ticker] + [f"{row[name]:.6f}" for name in NAMES] for ticker, row in by_stock.iterrows()
    ])
    lines += ["## Forecasts over time", "",
              f"![Forecast versus realised]({figure_dir.name}/forecast_vs_realized.png)", "",
              "## Training feature importance", "",
              "Gain describes the saved main model's training splits, not a causal effect or a test-set ablation.", "",
              f"![Training feature importance]({figure_dir.name}/feature_importance.png)", "",
              "## Loss functions", "",
              f"![Loss functions]({figure_dir.name}/loss_functions.png)", "",
              "## Saved XGBoost models", ""]
    lines += markdown_table(["Model", "Trees"], [
        [NAMES[name], trees] for name, trees in model_trees.items()
    ], numeric_from=1)
    report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(scores[["qlike", "rmse"]].to_string())
    return report_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="Processed folder, e.g. data/processed/2026-12-05")
    args = parser.parse_args()
    print(f"Test report: {write_test_report(args.snapshot)}")
