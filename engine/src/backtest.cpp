#include "backtest.hpp"

#include <algorithm>
#include <cmath>
#include <map>

namespace vol {

namespace {

double desired_weight(const BacktestConfig& c, double forecast, double normal) {
    if (!std::isfinite(forecast) || forecast <= 0) return NAN;
    if (c.rule == Rule::Target) return std::min(1.0, c.reference_vol / forecast);
    if (!std::isfinite(normal) || normal <= 0) return NAN;
    return forecast <= normal ? 1.0 : normal / forecast;
}

void summarise(BacktestResult& r, double start_value) {
    const auto& v = r.values;
    if (v.size() < 2) return;
    std::vector<double> rets;
    double peak = start_value, prev = start_value;
    int wins = 0;
    for (double x : v) {
        rets.push_back(x / prev - 1);
        if (x / prev - 1 > 1e-12) ++wins;
        prev = x;
        peak = std::max(peak, x);
        r.max_drawdown = std::max(r.max_drawdown, 1 - x / peak);
    }
    double mean = 0, var = 0;
    for (double x : rets) mean += x;
    mean /= rets.size();
    for (double x : rets) var += (x - mean) * (x - mean);
    var /= (rets.size() - 1);
    double years = rets.size() / 252.0;
    r.total_return = v.back() / start_value - 1;
    r.annual_return = std::pow(v.back() / start_value, 1 / years) - 1;
    r.annual_vol = std::sqrt(var * 252);
    r.sharpe = r.annual_vol > 0 ? mean * 252 / r.annual_vol : 0;  // risk-free rate taken as 0
    r.profitable_days = double(wins) / rets.size();
}

}  // namespace

BacktestResult run_backtest(const Dataset& data, const std::string& model, const BacktestConfig& c) {
    BacktestResult r;
    r.name = c.rule == Rule::BuyAndHold ? "buy_and_hold" : model;
    std::map<std::string, double> shares, cash, last_price;
    for (auto& t : data.tickers) cash[t] = c.capital_per_stock;
    const double start = c.capital_per_stock * data.tickers.size();
    const auto* fc = c.rule == Rule::BuyAndHold ? nullptr : &data.forecasts.at(model);
    double traded = 0;

    for (size_t i = 0; i < data.dates.size(); ++i) {
        const auto& day = data.dates[i];
        const auto& bars = data.prices.at(day);
        // A rebalance on day i uses the forecast made at the previous session's close.
        bool rebalance = i > 0 && ((i - 1) % c.rebalance_every == 0);
        for (auto& t : data.tickers) {
            auto bar = bars.find(t);
            double open = bar == bars.end() ? NAN : bar->second.open;
            if (!std::isfinite(open) || open <= 0) continue;
            double w = NAN;
            if (c.rule == Rule::BuyAndHold) {
                if (shares[t] == 0) w = 1.0;
            } else if (rebalance) {
                auto prev = fc->find(data.dates[i - 1]);
                if (prev != fc->end()) {
                    auto f = prev->second.find(t);
                    if (f != prev->second.end()) {
                        auto nv = data.normal_vol.find(t);
                        w = desired_weight(c, f->second.prediction, nv == data.normal_vol.end() ? NAN : nv->second);
                    }
                }
            }
            if (!std::isfinite(w)) continue;
            double pot = cash[t] + shares[t] * open;
            double trade = std::abs(pot * w - shares[t] * open);
            double fee = trade * c.cost_rate;
            pot -= fee;
            r.costs += fee;
            traded += trade;
            shares[t] = pot * w / open;
            cash[t] = pot - pot * w;
        }
        double value = 0;
        for (auto& t : data.tickers) {
            auto bar = bars.find(t);
            if (bar != bars.end()) {
                if (std::isfinite(bar->second.close) && bar->second.close > 0) last_price[t] = bar->second.close;
                else if (std::isfinite(bar->second.open) && bar->second.open > 0) last_price[t] = bar->second.open;
            }
            value += cash[t] + shares[t] * (last_price.count(t) ? last_price[t] : 0.0);
        }
        r.values.push_back(value);
    }
    r.turnover = traded / start;
    summarise(r, start);
    return r;
}

}  // namespace vol
