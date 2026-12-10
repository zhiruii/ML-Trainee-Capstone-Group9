// GET /api/research  -> test-set metrics, backtests, prediction-market results and live accuracy
import { query, send } from "./_supabase.js";

export default function handler(req, res) {
  return send(res, async () => {
    const [metrics, backtests, market, live] = await Promise.all([
      query("model_metrics?select=*&order=qlike"),
      query("backtests?select=*&order=sharpe.desc"),
      query("market_agents?select=*&order=pnl.desc"),
      query("live_accuracy?select=*"),
    ]);
    return { metrics, backtests, market, live };
  });
}
