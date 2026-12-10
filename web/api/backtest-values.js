// GET /api/backtest-values  -> daily account values for the proposal-rule backtests and buy-and-hold
import { query, send } from "./_supabase.js";

export default function handler(req, res) {
  return send(res, () => query("backtest_values?select=strategy,date,value&order=date&limit=10000"));
}
