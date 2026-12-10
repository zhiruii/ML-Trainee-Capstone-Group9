// Volatility-managed portfolio backtester.
#pragma once

#include <string>
#include <vector>

#include "data.hpp"

namespace vol {

enum class Rule {
    // Proposal section V: hold the full amount when the forecast is at or below the stock's normal
    // (median training) volatility, otherwise scale down to normal / forecast.
    Proposal,
    // Existing Python economic test: weight = min(1, reference / forecast) with one fixed reference.
    Target,
    BuyAndHold,
};

struct BacktestConfig {
    Rule rule = Rule::Proposal;
    int rebalance_every = 21;    // sessions between rebalances (1 = daily)
    double cost_rate = 0.001;    // fraction of traded notional (0.1%)
    double reference_vol = 18.28;  // used by Rule::Target
    double capital_per_stock = 1000.0;
};

struct BacktestResult {
    std::string name;
    std::vector<double> values;  // account value after each session's close
    double total_return = 0, annual_return = 0, annual_vol = 0, sharpe = 0, max_drawdown = 0;
    double profitable_days = 0, turnover = 0, costs = 0;
};

BacktestResult run_backtest(const Dataset& data, const std::string& model, const BacktestConfig& config);

}  // namespace vol
