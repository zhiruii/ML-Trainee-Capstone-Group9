#include "orderbook.hpp"

#include <algorithm>

namespace vol {

std::vector<Trade> OrderBook::submit(int trader, Side side, int price, int quantity) {
    std::vector<Trade> trades;
    price = std::clamp(price, 1, 99);
    auto crosses = [&](int resting) { return side == Side::Buy ? resting <= price : resting >= price; };

    while (quantity > 0) {
        bool buy = side == Side::Buy;
        if (buy ? asks_.empty() : bids_.empty()) break;
        auto level = buy ? asks_.begin() : std::prev(bids_.end());
        if (!crosses(level->first)) break;
        auto& queue = level->second;
        while (quantity > 0 && !queue.empty()) {
            Order& resting = queue.front();
            if (resting.trader == trader) {  // never trade with yourself: drop your stale order
                queue.pop_front();
                continue;
            }
            int q = std::min(quantity, resting.quantity);
            trades.push_back(buy ? Trade{trader, resting.trader, level->first, q}
                                 : Trade{resting.trader, trader, level->first, q});
            quantity -= q;
            resting.quantity -= q;
            if (resting.quantity == 0) queue.pop_front();
        }
        if (queue.empty()) {
            if (buy) asks_.erase(level);
            else bids_.erase(level);
        }
    }
    if (quantity > 0) {
        auto& book = side == Side::Buy ? bids_ : asks_;
        book[price].push_back(Order{next_id_++, trader, side, price, quantity});
    }
    return trades;
}

void OrderBook::cancel_all(int trader) {
    for (auto* book : {&bids_, &asks_}) {
        for (auto it = book->begin(); it != book->end();) {
            auto& q = it->second;
            q.erase(std::remove_if(q.begin(), q.end(), [&](const Order& o) { return o.trader == trader; }), q.end());
            it = q.empty() ? book->erase(it) : std::next(it);
        }
    }
}

void OrderBook::clear() {
    bids_.clear();
    asks_.clear();
}

}  // namespace vol
