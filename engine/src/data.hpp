// Loading the CSV exports written by `python -m models.analysis`.
#pragma once

#include <cmath>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace vol {

struct Bar {
    double open = NAN;
    double close = NAN;
};

struct Forecast {
    double target = NAN;      // realised 21-day volatility, annualised %
    double prediction = NAN;  // model forecast, annualised %
};

// Dates are ISO strings, so lexical order is time order.
struct Dataset {
    std::vector<std::string> dates;
    std::vector<std::string> tickers;
    std::map<std::string, std::map<std::string, Bar>> prices;  // date -> ticker -> bar
    // model -> date -> ticker -> forecast
    std::map<std::string, std::map<std::string, std::map<std::string, Forecast>>> forecasts;
    std::map<std::string, double> normal_vol;  // ticker -> median training rv_21
    std::vector<std::string> models;
};

inline std::vector<std::string> split_csv(const std::string& line) {
    std::vector<std::string> out;
    std::stringstream ss(line);
    std::string cell;
    while (std::getline(ss, cell, ',')) out.push_back(cell);
    return out;
}

inline double to_double(const std::string& s) {
    if (s.empty() || s == "nan" || s == "NaN") return NAN;
    return std::stod(s);
}

inline std::vector<std::vector<std::string>> read_csv(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::string line;
    std::getline(in, line);  // header
    std::vector<std::vector<std::string>> rows;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) rows.push_back(split_csv(line));
    }
    return rows;
}

inline Dataset load_dataset(const std::string& dir) {
    Dataset d;
    std::set<std::string> dates, tickers, models;
    for (auto& r : read_csv(dir + "/prices.csv")) {
        d.prices[r[0]][r[1]] = Bar{to_double(r[2]), to_double(r[3])};
        dates.insert(r[0]);
        tickers.insert(r[1]);
    }
    for (auto& r : read_csv(dir + "/forecasts.csv")) {
        d.forecasts[r[3]][r[0]][r[1]] = Forecast{to_double(r[2]), to_double(r[4])};
        models.insert(r[3]);
    }
    for (auto& r : read_csv(dir + "/normal_vol.csv")) d.normal_vol[r[0]] = to_double(r[1]);
    d.dates.assign(dates.begin(), dates.end());
    d.tickers.assign(tickers.begin(), tickers.end());
    d.models.assign(models.begin(), models.end());
    return d;
}

}  // namespace vol
