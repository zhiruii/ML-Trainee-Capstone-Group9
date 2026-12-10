// Price-time priority limit order book for one binary contract.
// Prices are integer ticks from 1 to 99: the price in cents of a contract paying 100 if it settles YES.
#pragma once

#include <cstdint>
#include <deque>
#include <map>
#include <vector>

namespace vol {

enum class Side { Buy, Sell };

struct Order {
    uint64_t id;
    int trader;
    Side side;
    int price;
    int quantity;
};

struct Trade {
    int buyer;
    int seller;
    int price;
    int quantity;
};

class OrderBook {
public:
    // Matches against resting orders at the resting price; any remainder rests on the book.
    std::vector<Trade> submit(int trader, Side side, int price, int quantity);
    void cancel_all(int trader);
    int best_bid() const { return bids_.empty() ? 0 : bids_.rbegin()->first; }
    int best_ask() const { return asks_.empty() ? 100 : asks_.begin()->first; }
    void clear();

private:
    std::map<int, std::deque<Order>> bids_;  // highest price is best
    std::map<int, std::deque<Order>> asks_;  // lowest price is best
    uint64_t next_id_ = 1;
};

}  // namespace vol
