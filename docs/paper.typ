// Build from the repository root:
//   typst compile --root . --font-path docs/fonts docs/paper.typ
#import "template.typ": *

#show: paper.with(
  title: "A VIX for Singapore Stocks",
  eyebrow: "Research paper  ·  Volatility forecasting",
  organisation: "NUS Fintech Society",
  context-label: "ML Trainee Capstone",
  footer: "Group 9  ·  A VIX for Singapore Stocks",
  meta: (
    ("Authors", "ML Trainee Capstone, Group 9"),
    ("Data", "30 Straits Times Index stocks, daily, to 10 December 2026"),
    ("Dashboard", link("https://sti-volatility.vercel.app")),
  ),
  abstract: [
    Individual Singapore stocks have no widely published volatility index. We forecast the next 21 trading days' realised volatility for 29 Straits Times Index (STI) constituents and compare fourteen forecasts, from a historical average to walk-forward gradient boosting, on 13,166 unseen stock-days from January 2025 to October 2026. GARCH(1,1) has the lowest QLIKE loss (0.329). XGBoost refitted every January on stock history alone is statistically indistinguishable from it (0.331) and has a lower RMSE (8.97 against 9.48 volatility points). Adding STI, US and crypto features does not improve test accuracy. In a portfolio test, volatility scaling cuts the maximum drawdown but also the return, leaving risk-adjusted performance close to buy-and-hold. The forecasts are published daily on a public dashboard.
  ],
)

= Introduction

The VIX summarises how much the US market expects to move over the next month. Investors in individual Singapore stocks have no widely published equivalent. This paper asks three questions:

+ How accurately can a stock's next-month volatility be forecast from free daily data?
+ Do machine learning and outside information (the STI, US markets, crypto) beat standard econometric models?
+ Are the forecasts useful, either for sizing positions or for pricing the probability of a volatile month?

Volatility is forecastable because it clusters and mean-reverts. In our training data, squared returns are autocorrelated in all 28 stocks with enough history, and log 21-day volatility is stationary in 26 of them (@diagnostics).

= Data

== Sources and universe

Daily prices and volume come from Yahoo Finance for the 30 STI constituents selected on 5 December 2026, the STI, the S&P 500 and the VIX. Cboe's published VIX history supplies the reference dates for checking VIX rows. Bitcoin and Ether prices come from Binance (from August 2017) and perpetual funding rates from Hyperliquid (from May 2023).

Two snapshots are used. The *5 December 2026* snapshot starts in 2008 and supports the main model comparison. The *10 December 2026* snapshot extends history to 2000 and supports the training-window study and the production models.

== Cleaning

Each instrument is checked against its own trading calendar: XSES for Singapore, XNYS for the S&P 500, and Cboe's dates for the VIX. Missing sessions are inserted as empty rows so that a return never spans a gap. Impossible prices become missing, exact duplicates are collapsed, conflicting duplicates are dropped, and nothing is forward-filled. Large moves are kept. Every row carries validity flags (@dictionary).

== Known limitations <limits>

#table(
  columns: (92pt, 1fr),
  table.header([Issue], [Detail and treatment]),
  [*Thai Beverage* \ `Y92.SI`], [Adjusted closes jump by about 1,800% on 4 May 2009 and 173% on 3 February 2023 while the unadjusted price barely moves. Jumps coincide with dividend dates. Unresolved, so the stock is *excluded from modelling*, leaving 29.],
  [*CapitaLand Investment* \ `9CI.SI`], [Listed in September 2021, giving only 51 complete training rows. Kept, because pooled models can learn from other stocks.],
  [*Pre-2008 prices*], [The three large banks show no price change on 17–22% of days in 2000–2007, against 3–5% since 2008, which depresses measured volatility.],
  [*Survivorship bias*], [Today's constituents are used throughout history.],
  [*Currency*], [`D01.SI`, `H78.SI` and `J36.SI` are quoted in USD. Returns use the quoted currency.],
)

= Target and features

For daily log returns $r_t$, realised volatility over $w$ sessions is annualised and expressed in percent:

$ "RV"_(w,t) = 100 sqrt(252/w sum_(k=0)^(w-1) r_(t-k)^2), quad quad y_t = "RV"_(21,t+21). $ <rv>

The target $y_t$ covers sessions $t+1$ to $t+21$ only. A window with any missing return is left missing.

#figure(
  table(
    columns: (78pt, 1fr),
    table.header([Group], [Features known at the forecast date]),
    [Stock history], [RV over 1, 5, 21 and 63 days; 21-day Parkinson range volatility @parkinson1980; 21-day downside volatility; 5- and 21-day returns; 252-day drawdown; 21-day volume ratio],
    [Singapore market], [STI 5- and 21-day RV; STI 252-day drawdown],
    [US market], [VIX; fear premium (VIX minus S&P 500 21-day RV); S&P 500 1-day return],
    [Crypto], [Bitcoin 1-day return and 7- and 21-day RV; Ether 21-day RV; gap between Bitcoin 7- and 21-day RV],
  ),
  caption: [Model features. Each XGBoost variant adds one group to the one above it.],
) <features>

*Avoiding look-ahead.* US values come from the latest US session strictly before the Singapore date. Crypto values use the latest complete UTC day, which ends at 08:00 Singapore time, before the market opens.

= Models

*Simple baselines.* The historical average (training-period mean variance), last month repeated ($"RV"_21$), and an exponentially weighted average with $lambda = 0.94$.

*GARCH(1,1)* @engle1982 @bollerslev1986. One zero-mean model per stock. Parameters are fixed on training data, while the variance state is updated with each observed return. The forecast aggregates the 21 expected daily variances:

$ sigma_(t+1)^2 = omega + alpha r_t^2 + beta sigma_t^2, quad quad hat(y)_t = sqrt(252/21 sum_(k=1)^21 EE_t [sigma_(t+k)^2]). $

*HAR* @corsi2009. A linear regression on daily, weekly and monthly volatility, fitted pooled across stocks and separately per stock:

$ hat(y)_t = beta_0 + beta_1 "RV"_(1,t) + beta_2 "RV"_(5,t) + beta_3 "RV"_(21,t). $

*XGBoost* @chen2016. Pooled trees fitted to $y_t^2$ with a gamma objective, whose loss is equivalent to QLIKE. Depth (2, 3 or 4) and minimum leaf weight (20 or 100) are chosen on validation data with early stopping. Trees stay shallow because overlapping targets and correlated stocks leave far fewer independent samples than rows; depths of 6 or 8 improved validation QLIKE by only about 1%.

*Walk-forward versions.* HAR and XGBoost are refitted every January on all targets that had already ended, keeping tuned settings fixed.

*Ridge log-HAR.* A ridge regression of log volatility on log RV terms, log range volatility and five backward-looking z-scores. The penalty is chosen by purged expanding-window cross-validation inside the training period.

= Evaluation design

#figure(
  table(
    columns: (auto, 1fr, auto, auto),
    align: (x, _) => if x < 2 { left } else { right },
    table.header([Split], [Rule], [All rows], [Complete rows]),
    [Train], [Up to 2022, target ending before 2023], [100,557], [51,558],
    [Validation], [2023–2024, target ending before 2025], [14,400], [13,980],
    [Test], [2025 onward, with a target], [13,620], [13,290],
    [Gap], [Target crosses into the next split; never used], [1,260], [1,260],
    [No target], [Target missing], [3,868], [0],
  ),
  caption: [Time splits, 5 December 2026 snapshot, including Thai Beverage. Complete rows have every feature and the target. Each model needs only its own inputs.],
)

After excluding Thai Beverage, every model is scored on the same *13,166 test stock-days*: 29 stocks over 454 dates, 2 January 2025 to 21 October 2026. The main loss is QLIKE, which is robust to noisy volatility proxies @patton2011 and penalises under-forecasting more heavily:

$ "QLIKE" = 1/N sum_(i=1)^N (y_i^2 / hat(y)_i^2 - ln y_i^2 / hat(y)_i^2 - 1). $

RMSE, in volatility points, is reported alongside. Significance uses Diebold-Mariano (DM) tests @diebold1995 on daily cross-stock average losses, with Newey-West errors @newey1987 over 20 lags to allow for overlapping targets. The p-values are nominal and not adjusted for multiple comparisons.

= Forecasting results

== Test accuracy

#figure(
  report-table("/data/reports/analysis.md", after: "## 2. Test-set", cols: (0, 1, 2, 3, 4, 5, 6),
    header: ([Model], [QLIKE], [RMSE], [DM vs GARCH], [p], [DM vs HAR], [p])),
  caption: [Test performance, best QLIKE first. A negative DM statistic favours the row's model over the reference.],
) <main>

- *GARCH is hard to beat.* It has the lowest QLIKE, and no model improves on it significantly.
- *Walk-forward XGBoost matches it.* Trained on stock history alone, it trails by 0.002 (p = 0.891), has the lowest RMSE in @main and beats pooled HAR (p = 0.001).
- *Simple rules mostly lose.* EWMA and last-month-repeats are significantly worse than GARCH. The historical average is also worse, but narrowly misses the 5% level (p = 0.058).
- *More features do not help.* The STI and US groups leave XGBoost slightly worse than stock history alone, despite helping a little on validation data.

Forecasts are also imperfectly calibrated. In Mincer-Zarnowitz regressions @mincer1969 of mean realised volatility on the mean forecast, slopes are between 0.09 and 0.36, where an unbiased forecast has a slope of one. Unbiasedness is rejected for every model tested. @timeline shows why: volatility shocks arrive before the models react, and forecasts then stay high after the shock has passed.

#figure(
  image("/data/reports/xgboost_test/forecast_vs_realized.png", width: 92%),
  caption: [Average XGBoost (all features) forecast and realised volatility across stocks, test period.],
) <timeline>

== Calm and stressed markets

#figure(
  report-table("/data/reports/xgboost_test.md", after: "| Regime", cols: (0, 1, 2),
    header: ([Regime], [Stock-days], [Dates])),
  caption: [Regimes by the VIX known at the forecast date. Stressed means above 25.],
)

Every model is less accurate on stressed dates. XGBoost on stock history degrades least among the boosted models (QLIKE 0.337 calm, 0.358 stressed), while the version with all features reaches 0.424. With only 34 stressed dates, this is indicative.

== External factors

We regress GARCH's log forecast error on each standardised factor, using daily cross-stock averages from 2023 onward. A significant slope means the factor carries information that GARCH misses.

#figure(
  report-table("/data/reports/analysis.md", after: "**(a)",
    header: ([Factor], [Days], [Correlation with log RV], [Slope on GARCH error], [p])),
  caption: [External factors, one at a time. Names are defined in @dictionary.],
) <factors>

The fear premium, the S&P 500 return, STI volatility and the Bitcoin return are individually significant. Bitcoin's 21-day volatility has no significant slope alone (p = 0.378) but does in the joint regression (p = 0.030). These in-sample links do not carry over to forecasting: adding the Binance features raises XGBoost's test QLIKE from 0.340 to 0.368.

== Ridge log-HAR

On the 13,152 test rows where its z-scores are available, ridge log-HAR scores QLIKE 0.330 against GARCH's 0.328 (p = 0.921) with an RMSE of 8.73, the lowest of any model tested on those rows. It beats pooled HAR significantly (p = 0.004). A regularised linear model is therefore competitive with boosted trees.

= How much history to train on

Pooled HAR and XGBoost with all features are refitted every January from 2019 to 2026 on five training windows. The window is chosen on 2019–2024, and 2025–2026 is a holdout.

#figure(
  table(
    columns: (1fr, auto, auto, auto, auto),
    align: (x, _) => if x == 0 { left } else { right },
    table.header([Window], [XGBoost 2019–24], [XGBoost 2025–26], [HAR 2019–24], [HAR 2025–26]),
    [3 years], [0.404], [0.356], [0.412], [0.373],
    [5 years], [0.389], [0.349], [0.402], [0.367],
    [10 years], [0.356], [0.336], [0.402], [0.369],
    [Since 2008], [*0.341*], [*0.332*], [0.379], [0.367],
    [Since 2000], [0.342], [0.344], [*0.357*], [*0.349*],
  ),
  caption: [QLIKE by training window; best in each column in bold.],
)

Longer windows win, mainly because short windows had not seen a crisis before 2020. XGBoost does best from 2008, and the simpler HAR gains from the extra history since 2000. None of the holdout differences is statistically significant.

*Is even older data useful?* Free STI-stock data starts in 2000, so we test this on the S&P 500 from 1965. For forecasts made in 2008–2026, HAR trained since 2000 beats HAR trained since 1965 (QLIKE 0.411 against 0.432, p = 0.021). The weekly HAR coefficient is also higher in recent decades, at 0.23–0.38 since 2000 against 0.08–0.15 before. Both results support training on roughly the last two decades.

= Economic value

== Volatility-scaled portfolio

Following the idea of volatility-managed portfolios @moreira2017, each stock starts with \$1,000. The account is fully invested when the forecast is at or below the stock's normal volatility $K$ (its median training-period $"RV"_21$), and otherwise holds a fraction $K \/ hat(y)_t$. It rebalances every 21 sessions at the next open and pays 0.1% on traded value. The risk-free rate is taken as zero.

#let backtest = csv("/engine/out/backtest_summary.csv", row-type: dictionary)
#let shown = backtest.filter(r => r.rule in ("proposal", "buy_and_hold")).sorted(key: r => -float(r.sharpe))
#figure(
  result-table(
    ([Strategy], [Return], [Volatility], [Sharpe], [Max. drawdown], [Turnover]),
    shown.map(r => (
      model-names.at(r.strategy), fixed(100 * float(r.total_return), 1) + "%", fixed(100 * float(r.annual_vol), 1) + "%",
      fixed(float(r.sharpe), 2), fixed(100 * float(r.max_drawdown), 1) + "%", fixed(float(r.turnover), 1) + "×")),
    bold: (shown.position(r => r.strategy == "buy_and_hold"),),
  ),
  caption: [Backtest after costs, January 2025 to October 2026, sorted by Sharpe ratio.],
) <backtest>

Every strategy has a smaller drawdown than buy-and-hold (9.0–11.1% against 12.2%) and a lower return (26.0–29.9% against 35.6%). Sharpe ratios range from 1.39 to 1.47, against 1.46 for buy-and-hold. Scaling therefore reduces risk mostly by holding cash, and the more accurate forecasts do not produce clearly better portfolios.

A simpler daily rule without costs, $min(1, 18.28 \/ hat(y)_t)$, gives the same picture: returns of 26.2–29.8% with drawdowns of 7.9–9.7%, against 35.4% and 12.2% for buy-and-hold (@equity). This test was designed after the forecast results were known, so it is not evidence of real-world profitability.

#figure(
  image("/data/reports/economic_test/account_value.png", width: 88%),
  caption: [Account value under the daily rule, before costs.],
) <equity>

== A prediction market for volatility

Accuracy scores do not show which forecasts add information beyond the others. We therefore built a market in C++. Every 21 sessions, each stock lists a contract that pays \$1 if its realised volatility over the next 21 sessions exceeds $K$. Each model is a trading agent that converts its forecast into a probability,

$ P(y_t > K) = Phi((ln hat(y)_t - s^2\/2 - ln K) / s), $

where $s$ is the width of its log forecast error, learned only from settled contracts. Agents quote two ticks either side of fair value in a price-time priority order book, with a limit of 50 contracts each. Profit and loss is zero-sum.

#let agents = csv("/engine/out/market_agents.csv", row-type: dictionary)
#figure(
  result-table(
    ([Agent], [Profit (\$)], [Brier score], [Log loss], [Error width]),
    agents.map(r => (
      model-names.at(r.model), fixed(float(r.pnl), 0), fixed(float(r.brier), 3),
      fixed(float(r.log_loss), 3), fixed(float(r.final_sigma), 2))),
  ),
  caption: [Prediction market, 638 contracts over 22 listing dates. Lower Brier and log loss are better.],
)

The two walk-forward XGBoost agents earn the most and have the best Brier scores of any agent. GARCH roughly breaks even despite its low QLIKE. In a second market between training windows, every XGBoost window profits and every HAR window loses.

== Modelling the probability directly

Classifiers can predict $P(y_t > K)$ without a volatility forecast. We add backward-looking z-scores as features. They are informative: when a stock's volatility is more than two standard deviations above its own one-year average, the next month exceeds $K$ 76% of the time, against 33% when it is two below.

We also simulate 5,000 paths per contract from each stock's GARCH model, resampling its own standardised residuals @barone1999. This suits the fat tails in the data, where the median stock has 1.6% of days beyond three standard deviations, against 0.27% under a normal distribution.

#figure(
  report-table("/data/reports/ml_extensions.md", after: "### Probability accuracy",
    header: ([Probability source], [Brier score], [Log loss])),
  caption: [Accuracy on the same 638 test contracts.],
)

Logistic regression is the most accurate (0.211), ahead of the market consensus (0.220) and the best agent (0.214). The single decision tree is the worst. The simulated 90% interval contains 84% of outcomes, so parameters fixed in 2022 understate uncertainty.

Finally, we train a Q-learning agent on 667 contracts from 2023–2024 to trade on these signals, and compare it with rules that trade whenever a model disagrees with the price by more than five points.

#figure(
  report-table("/data/reports/ml_extensions.md", after: "| Agent | Trades", cols: (0, 1, 2, 4, 5),
    header: ([Agent], [Trades], [Profit (\$)], [Hit rate], [t-statistic])),
  caption: [Trading results on test contracts, net of a two-cent half-spread.],
)

The Q-learning agent is profitable but not significantly so, and earns less than simply trading the logistic regression's edge. With 22 listing dates, all of these profits are indicative only.

= Production system

The deployed models use the windows chosen above: XGBoost with all features trained since 2008 (122,905 rows) and pooled HAR trained since 2000 (155,022 rows), with targets ending by 20 November 2026.

+ *Forecast.* GitHub Actions runs each weekday at 18:00 Singapore time. It downloads fresh data, rejects incomplete or stale downloads, and forecasts every modelled stock.
+ *Store.* Forecasts go to Supabase. The public can read but not write.
+ *Score.* Once 21 sessions have passed, the realised volatility and QLIKE are added. A logged forecast is never rewritten, so the live record stays honest when models change.
+ *Display.* A React dashboard on Vercel shows forecasts, accuracy, backtests and the prediction market.

An end-to-end suite checks the pipeline, C++ engine, database, API and user interface. Commands are in `docs/setup.md`.

= Conclusion

Free daily data is enough to forecast Singapore stock volatility usefully, but sophistication adds little. GARCH, walk-forward XGBoost and ridge log-HAR are statistically tied, and a longer training history helped more consistently than extra features. The forecasts do carry information about the chance of a volatile month, where a logistic regression scores better than the market consensus. They do not, in this period, improve risk-adjusted returns over buy-and-hold.

*Limitations.* The test covers 22 months with few shocks, the largest in April 2025. Stocks are correlated and targets overlap, so independent evidence is far smaller than the row count. Many comparisons share one test set, without adjustment. The data issues in @limits also apply.

*Next steps.* Re-estimate GARCH parameters in walk-forward fashion to restore interval coverage, add the logistic regression as a market agent, and resolve the Thai Beverage price discrepancy.

#bibliography("references.bib")

#counter(heading).update(0)
#set heading(numbering: "A.1", supplement: [Appendix])

= Data dictionary <dictionary>

== Cleaned prices

One row is one instrument on one date. Use `valid_close` for any calculation on closes and `valid_volume` for volume; the two are independent. Neither checks open, high or low.

#table(
  columns: (92pt, 1fr),
  table.header([Column], [Meaning]),
  [`date`, `ticker`], [Local trading date and instrument identifier],
  [`open`, `high`, `low`, `close`], [Prices adjusted for dividends and splits, or index levels],
  [`volume`], [Reported volume; can be zero or unavailable for indices],
  [`is_observed`], [False if cleaning inserted the row for a missing session],
  [`is_session`], [True if the date is in the instrument's reference calendar],
  [`valid_close`], [Close is positive, finite and on a reference date],
  [`valid_volume`], [Volume is finite, non-negative and on a reference date],
)

== Features and target

Volatilities are annualised percentages. Returns and drawdowns are decimals.

#table(
  columns: (118pt, 1fr),
  table.header([Column], [Meaning]),
  [`daily_return`], [Log return between consecutive usable closes],
  [`rv_1`, `rv_5`, `rv_21`, `rv_63`], [Realised volatility over the latest 1, 5, 21 or 63 sessions, including today],
  [`range_vol_21`], [Parkinson volatility from 21 daily high-low ranges],
  [`down_vol_21`], [Volatility from negative returns only; gains count as zero],
  [`ret_5`, `ret_21`], [Log return over 5 or 21 sessions],
  [`drawdown_252`], [Close relative to its 252-session high, minus one],
  [`vol_ratio_21`], [Volume relative to its 21-session mean; optional],
  [`sti_rv_5`, `sti_rv_21`, `sti_drawdown_252`], [The same measures for the STI on the same date],
  [`vix`, `spx_ret_1`, `spx_rv_21`], [Latest US values strictly before the Singapore date],
  [`fear_premium`], [`vix` minus `spx_rv_21`],
  [`vix_date`, `spx_date`], [Source dates for checking; not model inputs],
  [`target`], [Realised volatility over the next 21 sessions, excluding today],
  [`btc_ret_1`, `btc_rv_7`, `btc_rv_21`, `eth_rv_21`], [Bitcoin and Ether returns and volatility, annualised over 365 days],
  [`crypto_rv_gap`], [`btc_rv_7` minus `btc_rv_21`],
  [`btc_funding_7d`, `eth_funding_7d`], [7-day average funding rate, annualised percent; used only in @factors because it has no training-period data],
  [`split`], [`train`, `validation`, `test`, `gap` or `no_target`],
)

= Time-series diagnostics <diagnostics>

#figure(
  report-table("/data/reports/analysis.md", after: "## 1. Time-series", widths: (auto,) + (1fr,) * 6),
  caption: [Training-period diagnostics by stock. ADF tests log 21-day RV sampled every 21 sessions. ACF is the autocorrelation of log daily volatility. ARCH is a Ljung-Box test on squared returns with 10 lags. CapitaLand Investment is omitted for lack of history.],
)

= Test QLIKE by stock

#figure(
  report-table("/data/reports/xgboost_test.md", after: "## Results by stock",
    digits: 3, widths: (auto,) + (1fr,) * 5,
    header: ([Stock], [XGBoost (all)], [XGBoost (stock + STI)], [XGBoost (stock)], [GARCH], [HAR])),
  caption: [Test QLIKE by stock for the five core models.],
)
