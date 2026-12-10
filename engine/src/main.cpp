// volengine: C++ backtester and volatility prediction market for the STI forecasts.
//
//   volengine backtest [data_dir] [out_dir]   proposal rule + existing rule, with costs, for every model
//   volengine market   [data_dir] [out_dir]   prediction market with one trading agent per model
//   volengine all      [data_dir] [out_dir]
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#include "backtest.hpp"
#include "market.hpp"

using namespace vol;

static void write_backtests(const Dataset& data, const std::string& out) {
    std::ofstream summary(out + "/backtest_summary.csv");
    summary << "rule,strategy,rebalance_every,cost_rate,total_return,annual_return,annual_vol,sharpe,"
               "max_drawdown,profitable_days,turnover,costs\n";
    std::ofstream curve(out + "/backtest_values.csv");
    curve << "rule,strategy,date,value\n";

    struct Setup { const char* label; BacktestConfig config; };
    BacktestConfig proposal;  // 21-session rebalance, 0.1% cost
    BacktestConfig daily_target;
    daily_target.rule = Rule::Target;
    daily_target.rebalance_every = 1;
    daily_target.cost_rate = 0.001;
    BacktestConfig hold;
    hold.rule = Rule::BuyAndHold;
    Setup setups[] = {{"proposal", proposal}, {"target_daily", daily_target}};

    std::printf("\n%-14s %-28s %9s %9s %8s %9s %9s\n", "rule", "strategy", "return", "ann.vol", "sharpe",
                "max.dd", "turnover");
    auto emit = [&](const char* label, const BacktestConfig& c, const BacktestResult& r) {
        summary << label << ',' << r.name << ',' << c.rebalance_every << ',' << c.cost_rate << ','
                << r.total_return << ',' << r.annual_return << ',' << r.annual_vol << ',' << r.sharpe << ','
                << r.max_drawdown << ',' << r.profitable_days << ',' << r.turnover << ',' << r.costs << '\n';
        for (size_t i = 0; i < r.values.size(); ++i)
            curve << label << ',' << r.name << ',' << data.dates[i] << ',' << r.values[i] << '\n';
        std::printf("%-14s %-28s %8.2f%% %8.2f%% %8.2f %8.2f%% %8.2fx\n", label, r.name.c_str(),
                    100 * r.total_return, 100 * r.annual_vol, r.sharpe, 100 * r.max_drawdown, r.turnover);
    };
    for (auto& s : setups)
        for (auto& m : data.models) emit(s.label, s.config, run_backtest(data, m, s.config));
    emit("buy_and_hold", hold, run_backtest(data, "", hold));
}

static void write_market(const Dataset& data, const std::string& out) {
    MarketResult r = run_market(data, data.models, MarketConfig{});
    std::sort(r.agents.begin(), r.agents.end(), [](auto& a, auto& b) { return a.pnl > b.pnl; });
    std::ofstream agents(out + "/market_agents.csv");
    agents << "model,pnl,brier,log_loss,final_sigma,volume\n";
    std::printf("\nPrediction market: %zu contracts, YES rate %.1f%%. Market Brier %.4f, log loss %.4f\n",
                r.contracts.size(), 100 * r.base_rate, r.market_brier, r.market_log_loss);
    std::printf("%-28s %10s %8s %9s %7s %8s\n", "agent", "P&L ($)", "Brier", "log loss", "sigma", "volume");
    for (auto& a : r.agents) {
        agents << a.model << ',' << a.pnl << ',' << a.brier << ',' << a.log_loss << ',' << a.final_sigma << ','
               << a.volume << '\n';
        std::printf("%-28s %10.2f %8.4f %9.4f %7.3f %8ld\n", a.model.c_str(), a.pnl, a.brier, a.log_loss,
                    a.final_sigma, a.volume);
    }
    std::ofstream contracts(out + "/market_contracts.csv");
    contracts << "date,ticker,strike,realised,market_prob,outcome,volume\n";
    for (auto& c : r.contracts)
        contracts << c.date << ',' << c.ticker << ',' << c.strike << ',' << c.realised << ',' << c.market_prob << ','
                  << c.outcome << ',' << c.volume << '\n';
}

int main(int argc, char** argv) {
    std::string command = argc > 1 ? argv[1] : "all";
    std::string data_dir = argc > 2 ? argv[2] : "data";
    std::string out_dir = argc > 3 ? argv[3] : "out";
    if (command != "backtest" && command != "market" && command != "all") {
        std::cerr << "usage: volengine [backtest|market|all] [data_dir] [out_dir]\n";
        return 2;
    }
    try {
        std::filesystem::create_directories(out_dir);
        Dataset data = load_dataset(data_dir);
        std::printf("Loaded %zu dates, %zu tickers, %zu models\n", data.dates.size(), data.tickers.size(),
                    data.models.size());
        if (command != "market") write_backtests(data, out_dir);
        if (command != "backtest") write_market(data, out_dir);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
