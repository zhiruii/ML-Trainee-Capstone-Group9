// GET /api/backtest-values  -> daily account values for the proposal-rule backtests and buy-and-hold
import { queryAll, send } from "./_supabase.js";

export default function handler(req, res) {
  return send(res, () => queryAll("backtest_values?select=strategy,date,value&order=date,strategy"));
}
