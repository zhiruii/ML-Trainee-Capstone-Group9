#include "market.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

#include "orderbook.hpp"

namespace vol {

namespace {

double normal_cdf(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }

// log(target) ~ Normal(log(forecast) - sigma^2 / 2, sigma^2), so the forecast is the mean.
double prob_above(double forecast, double strike, double sigma) {
    return normal_cdf((std::log(forecast) - 0.5 * sigma * sigma - std::log(strike)) / sigma);
}

double clip_prob(double p) { return std::clamp(p, 0.01, 0.99); }

struct Agent {
    std::string model;
    double sum_sq = 0;  // squared log errors of settled forecasts
    int settled = 0;
    double cash = 0;
    AgentResult result;
};

}  // namespace

MarketResult run_market(const Dataset& data, const std::vector<std::string>& models, const MarketConfig& c) {
    MarketResult out;
    std::vector<Agent> agents;
    for (auto& m : models) agents.push_back(Agent{m, 0, 0, 0, AgentResult{m}});
    std::mt19937 rng(c.seed);
    double sum_brier = 0, sum_log = 0, yes = 0;

    for (size_t i = 0; i < data.dates.size(); i += c.spacing) {
        const auto& day = data.dates[i];
        for (auto& ticker : data.tickers) {
            auto nv = data.normal_vol.find(ticker);
            if (nv == data.normal_vol.end()) continue;
            const double strike = nv->second;

            // Every agent needs a forecast for this stock-day; the target is shared.
            std::vector<double> fair(agents.size());
            std::vector<double> forecast(agents.size());
            double target = NAN;
            bool complete = true;
            for (size_t a = 0; a < agents.size() && complete; ++a) {
                auto& by_date = data.forecasts.at(agents[a].model);
                auto d = by_date.find(day);
                if (d == by_date.end() || !d->second.count(ticker)) { complete = false; break; }
                const Forecast& f = d->second.at(ticker);
                if (!std::isfinite(f.prediction) || f.prediction <= 0 || !std::isfinite(f.target)) {
                    complete = false;
                    break;
                }
                target = f.target;
                forecast[a] = f.prediction;
                Agent& ag = agents[a];
                double sigma = std::sqrt((c.prior_sigma * c.prior_sigma * c.prior_weight + ag.sum_sq) /
                                         (c.prior_weight + ag.settled));
                fair[a] = clip_prob(prob_above(f.prediction, strike, sigma));
            }
            if (!complete) continue;

            OrderBook book;
            std::vector<int> position(agents.size(), 0);
            std::vector<int> order(agents.size());
            std::iota(order.begin(), order.end(), 0);
            int last_price = -1;
            long volume = 0;
            for (int round = 0; round < c.rounds; ++round) {
                std::shuffle(order.begin(), order.end(), rng);
                for (int a : order) {
                    book.cancel_all(a);
                    int mid = int(std::lround(100 * fair[a]));
                    auto settle = [&](const std::vector<Trade>& trades) {
                        for (auto& t : trades) {
                            position[t.buyer] += t.quantity;
                            position[t.seller] -= t.quantity;
                            agents[t.buyer].cash -= t.price * t.quantity / 100.0;
                            agents[t.seller].cash += t.price * t.quantity / 100.0;
                            agents[t.buyer].result.volume += t.quantity;
                            agents[t.seller].result.volume += t.quantity;
                            volume += t.quantity;
                            last_price = t.price;
                        }
                    };
                    int buy_q = std::min(c.order_size, c.position_limit - position[a]);
                    if (buy_q > 0) settle(book.submit(a, Side::Buy, mid - c.half_spread, buy_q));
                    int sell_q = std::min(c.order_size, c.position_limit + position[a]);
                    if (sell_q > 0) settle(book.submit(a, Side::Sell, mid + c.half_spread, sell_q));
                }
            }

            // Settle: YES pays $1 per contract held.
            int outcome = target > strike ? 1 : 0;
            double market_prob = last_price > 0 ? last_price / 100.0
                                                : clip_prob((book.best_bid() + book.best_ask()) / 200.0);
            for (size_t a = 0; a < agents.size(); ++a) {
                agents[a].cash += position[a] * outcome;
                double p = fair[a];
                agents[a].result.brier += (p - outcome) * (p - outcome);
                agents[a].result.log_loss -= outcome ? std::log(p) : std::log(1 - p);
                double e = std::log(target / forecast[a]);
                agents[a].sum_sq += e * e;
                agents[a].settled += 1;
            }
            sum_brier += (market_prob - outcome) * (market_prob - outcome);
            sum_log -= outcome ? std::log(clip_prob(market_prob)) : std::log(1 - clip_prob(market_prob));
            yes += outcome;
            out.contracts.push_back({day, ticker, strike, target, market_prob, outcome, volume});
        }
    }

    double n = std::max<size_t>(out.contracts.size(), 1);
    for (auto& a : agents) {
        a.result.pnl = a.cash;
        a.result.brier /= n;
        a.result.log_loss /= n;
        a.result.final_sigma = std::sqrt((c.prior_sigma * c.prior_sigma * c.prior_weight + a.sum_sq) /
                                         (c.prior_weight + a.settled));
        out.agents.push_back(a.result);
    }
    out.market_brier = sum_brier / n;
    out.market_log_loss = sum_log / n;
    out.base_rate = yes / n;
    return out;
}

}  // namespace vol
