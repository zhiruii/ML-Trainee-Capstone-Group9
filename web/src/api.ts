export interface Forecast {
  forecast_date: string;
  ticker: string;
  model: string;
  model_version: string;
  prediction: number;
  rv_21: number | null;
  vix: number | null;
}
export interface LatestResponse { last_updated: string | null; latest_session: string | null; forecasts: Forecast[] }
export interface HistoryPoint { forecast_date: string; model: string; prediction: number; realised: number | null; qlike: number | null }
export interface Metric { model: string; label: string | null; split: string; rows: number; qlike: number; rmse: number }
export interface Backtest {
  rule: string; strategy: string; rebalance_every: number; cost_rate: number; total_return: number;
  annual_return: number; annual_vol: number; sharpe: number; max_drawdown: number; profitable_days: number;
  turnover: number; costs: number;
}
export interface Agent { model: string; pnl: number; brier: number; log_loss: number; final_sigma: number; volume: number }
export interface Live { model: string; scored: number; qlike: number | null; last_scored_date: string | null }
export interface Research { metrics: Metric[]; backtests: Backtest[]; market: Agent[]; live: Live[] }
export interface BacktestValue { strategy: string; date: string; value: number }
export interface MLAgent { name: string; trades: number; pnl: number; per_trade: number; hit_rate: number | null; t: number | null }
export interface MLResults {
  snapshot: string;
  outliers: { median_over_3: number; normal_over_3: number; median_kurtosis: number };
  regimes: { bucket: string; rows: number; p_above: number; median_target: number }[];
  ridge: { alpha: number; rows: number; models: { model: string; qlike: number; rmse: number; dm: number | null; p: number | null }[] };
  classifiers_cv: Record<string, { label: string; param: string; best: number; scores: { value: number; log_loss: number }[] }>;
  importance: { feature: string; importance: number }[];
  monte_carlo: { paths: number; coverage: number; below: number; above: number;
    example: { ticker: string; date: string; strike: number; realised: number; p_above: number; q05: number; q95: number;
      mean: number; histogram: { rv: number; share: number }[] } };
  probabilities: { contracts: number; dates: number; base_rate: number; best_engine: { model: string; brier: number };
    rows: { name: string; brier: number; log_loss: number }[] };
  agents: MLAgent[];
  pnl_curve: ({ date: string } & Record<string, number | string>)[];
}

async function get<T>(path: string): Promise<T> {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path} returned ${res.status}`);
  return res.json() as Promise<T>;
}

export const api = {
  latest: () => get<LatestResponse>("/api/forecasts/latest"),
  history: (ticker: string, days = 250) => get<HistoryPoint[]>(`/api/history/${ticker}?days=${days}`),
  research: () => get<Research>("/api/research"),
  backtestValues: () => get<BacktestValue[]>("/api/backtest-values"),
  // Static research snapshot written by models/ml_extensions.py into web/public/.
  ml: () => get<MLResults>("/ml_results.json"),
};

export const STOCK_NAMES: Record<string, string> = {
  "D05.SI": "DBS", "O39.SI": "OCBC", "U11.SI": "UOB", "Z74.SI": "Singtel", "A17U.SI": "CapitaLand Ascendas REIT",
  "C38U.SI": "CapitaLand Integrated Commercial Trust", "9CI.SI": "CapitaLand Investment", "C09.SI": "City Developments",
  "D01.SI": "DFI Retail Group", "J69U.SI": "Frasers Centrepoint Trust", "BUOU.SI": "Frasers Logistics & Commercial Trust",
  "G13.SI": "Genting Singapore", "H78.SI": "Hongkong Land", "J36.SI": "Jardine Matheson", "AJBU.SI": "Keppel DC REIT",
  "BN4.SI": "Keppel", "ME8U.SI": "Mapletree Industrial Trust", "M44U.SI": "Mapletree Logistics Trust",
  "N2IU.SI": "Mapletree Pan Asia Commercial Trust", "S58.SI": "SATS", "5E2.SI": "Seatrium", "U96.SI": "Sembcorp Industries",
  "C6L.SI": "Singapore Airlines", "S68.SI": "Singapore Exchange", "S63.SI": "ST Engineering", "Y92.SI": "Thai Beverage",
  "U14.SI": "UOL Group", "V03.SI": "Venture Corporation", "F34.SI": "Wilmar International", "BS6.SI": "Yangzijiang Shipbuilding",
};

export const MODEL_LABELS: Record<string, string> = {
  hist_avg: "Historical average",
  last_month: "Last month repeats",
  ewma: "EWMA (λ = 0.94)",
  garch: "GARCH(1,1)",
  har_stock: "HAR (per stock)",
  har: "HAR (pooled)",
  xgboost_stock: "XGBoost (stock)",
  xgboost_stock_sti: "XGBoost (stock + STI)",
  xgboost: "XGBoost (stock + STI + US)",
  xgboost_crypto: "XGBoost (stock + STI + US + crypto)",
  walkforward_har: "HAR (pooled), walk-forward",
  walkforward_xgboost_stock: "XGBoost (stock), walk-forward",
  walkforward_xgboost_best: "XGBoost (stock + STI + US), walk-forward from 2008",
  walkforward_har_best: "HAR (pooled), walk-forward from 2000",
  buy_and_hold: "Buy and hold",
};

export const label = (model: string) => MODEL_LABELS[model] ?? model;

// Annualised volatility bands used across the dashboard.
export function riskBand(vol: number): { label: string; tone: "green" | "amber" | "rose" } {
  if (vol < 20) return { label: "Calm", tone: "green" };
  if (vol < 30) return { label: "Elevated", tone: "amber" };
  return { label: "High", tone: "rose" };
}

export const pct = (x: number | null | undefined, digits = 1) => (x == null ? "—" : `${(x * 100).toFixed(digits)}%`);
export const fmt = (x: number | null | undefined, digits = 2) => (x == null ? "—" : x.toFixed(digits));
/** Axis ticks: "Oct 2026". */
export const axisDate = (iso: string) =>
  new Date(iso + "T00:00:00").toLocaleDateString("en-SG", { month: "short", year: "numeric" });
/** Short-range axis ticks: "9 Oct". */
export const dayMonth = (iso: string) =>
  new Date(iso + "T00:00:00").toLocaleDateString("en-SG", { day: "numeric", month: "short" });
/** Labels and tooltips: "9 Dec 2026". */
export const shortDate = (iso: string) =>
  new Date(iso + "T00:00:00").toLocaleDateString("en-SG", { day: "numeric", month: "short", year: "numeric" });
/** Timestamps in Singapore time: "10 Dec, 3:20 pm SGT". */
export const sgTime = (d: Date) =>
  `${d.toLocaleString("en-SG", { timeZone: "Asia/Singapore", day: "numeric", month: "short", hour: "numeric", minute: "2-digit" })} SGT`;
