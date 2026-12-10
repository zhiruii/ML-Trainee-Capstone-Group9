// Volatility prediction market.
//
// Every `spacing` sessions, each stock lists one binary contract:
//   "Will this stock's realised volatility over the next 21 sessions exceed its normal level K?"
// K is the stock's median training-period 21-day volatility. A contract pays 100 if YES, 0 if NO.
// Each forecasting model is a trading agent. It turns its forecast into a probability with a
// lognormal error whose width it learns only from contracts that have already settled, then
// quotes around that probability in a shared order book. The last trade price is the market's
// consensus probability. Settlement uses the realised target.
#pragma once

#include <string>
#include <vector>

#include "data.hpp"

namespace vol {

struct MarketConfig {
    int spacing = 21;        // sessions between listings: non-overlapping contracts
    int rounds = 5;          // quoting rounds per contract
    int half_spread = 2;     // ticks either side of fair value
    int order_size = 10;
    int position_limit = 50;
    double prior_sigma = 0.30;  // starting width of each agent's log forecast error
    double prior_weight = 20;   // pseudo-observations behind the prior
    unsigned seed = 42;
};

struct AgentResult {
    std::string model;
    double pnl = 0;          // dollars: one contract pays $1
    double brier = 0;        // of the agent's own probability
    double log_loss = 0;
    double final_sigma = 0;
    long volume = 0;
};

struct ContractRecord {
    std::string date, ticker;
    double strike, realised, market_prob;
    int outcome;
    long volume;
};

struct MarketResult {
    std::vector<AgentResult> agents;
    std::vector<ContractRecord> contracts;
    double market_brier = 0, market_log_loss = 0, base_rate = 0;
};

MarketResult run_market(const Dataset& data, const std::vector<std::string>& models, const MarketConfig& config);

}  // namespace vol
