// Minimal assertion tests for the order book and backtester (no external framework).
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "backtest.hpp"
#include "orderbook.hpp"

using namespace vol;

static int failures = 0;
#define CHECK(cond)                                                    \
    do {                                                               \
        if (!(cond)) {                                                 \
            std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                \
        }                                                              \
    } while (0)

static void test_price_time_priority() {
    OrderBook book;
    book.submit(1, Side::Sell, 55, 5);
    book.submit(2, Side::Sell, 55, 5);  // same price, later
    book.submit(3, Side::Sell, 54, 5);  // better price
    auto trades = book.submit(4, Side::Buy, 55, 8);
    CHECK(trades.size() == 2);
    CHECK(trades[0].seller == 3 && trades[0].price == 54 && trades[0].quantity == 5);
    CHECK(trades[1].seller == 1 && trades[1].price == 55 && trades[1].quantity == 3);
    CHECK(book.best_ask() == 55);
}

static void test_no_cross_rests() {
    OrderBook book;
    book.submit(1, Side::Buy, 40, 10);
    auto trades = book.submit(2, Side::Sell, 45, 10);
    CHECK(trades.empty());
    CHECK(book.best_bid() == 40 && book.best_ask() == 45);
    book.cancel_all(1);
    CHECK(book.best_bid() == 0);
}

static void test_no_self_trade() {
    OrderBook book;
    book.submit(1, Side::Sell, 50, 10);
    auto trades = book.submit(1, Side::Buy, 60, 10);
    CHECK(trades.empty());
    CHECK(book.best_bid() == 60);
}

static Dataset toy() {
    Dataset d;
    d.dates = {"2025-01-01", "2025-01-02", "2025-01-03"};
    d.tickers = {"A"};
    d.models = {"m"};
    d.normal_vol["A"] = 20;
    double px[] = {10, 11, 12};
    for (int i = 0; i < 3; ++i) {
        d.prices[d.dates[i]]["A"] = Bar{px[i], px[i]};
        d.forecasts["m"][d.dates[i]]["A"] = Forecast{20, 40};  // forecast is double normal -> half weight
    }
    return d;
}

static void test_backtest_weights_and_costs() {
    Dataset d = toy();
    BacktestConfig c;
    c.rebalance_every = 1;
    c.cost_rate = 0;
    auto r = run_backtest(d, "m", c);
    // Day 2: invest 50% of 1000 at 11 -> 45.4545 shares; day 3 value = 500 + 45.4545 * 12
    CHECK(std::fabs(r.values[2] - (500 + 500.0 / 11 * 12)) < 1e-9);
    c.cost_rate = 0.001;
    c.rebalance_every = 21;  // only the first rebalance trades
    auto with_cost = run_backtest(d, "m", c);
    CHECK(with_cost.values[2] < r.values[2]);
    CHECK(std::fabs(with_cost.costs - 0.5) < 1e-9);  // 0.1% of the $500 traded
    BacktestConfig hold;
    hold.rule = Rule::BuyAndHold;
    hold.cost_rate = 0;
    auto h = run_backtest(d, "", hold);
    CHECK(std::fabs(h.total_return - 0.2) < 1e-9);  // bought at the first open of 10, ends at 12
}

int main() {
    test_price_time_priority();
    test_no_cross_rests();
    test_no_self_trade();
    test_backtest_weights_and_costs();
    if (failures) return EXIT_FAILURE;
    std::puts("engine tests passed");
    return 0;
}
