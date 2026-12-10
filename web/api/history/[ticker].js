// GET /api/history/{ticker}?days=120  -> forecast vs realised history for one stock
import { queryAll, send, validTicker } from "../_supabase.js";

export default function handler(req, res) {
  const { ticker } = req.query;
  if (!validTicker(ticker)) return res.status(400).json({ error: "ticker must look like D05.SI" });
  const days = Math.min(Math.max(parseInt(req.query.days, 10) || 120, 1), 1000);
  return send(res, () =>
    queryAll(`forecasts?ticker=eq.${encodeURIComponent(ticker)}&select=forecast_date,model,prediction,realised,qlike` +
          `&order=forecast_date.desc&limit=${days * 2}`));
}
