// GET /api/forecast/{ticker}  -> latest forecast for one stock, all models
import { query, send, validTicker } from "../_supabase.js";

export default function handler(req, res) {
  const { ticker } = req.query;
  if (!validTicker(ticker)) return res.status(400).json({ error: "ticker must look like D05.SI" });
  return send(res, () =>
    query(`latest_forecasts?ticker=eq.${encodeURIComponent(ticker)}&select=forecast_date,model,prediction,rv_21,vix`));
}
