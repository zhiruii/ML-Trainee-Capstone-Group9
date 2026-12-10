// GET /api/forecasts/latest  -> latest forecast for every stock (main model) plus pipeline status
import { query, send } from "../_supabase.js";

export default function handler(req, res) {
  return send(res, async () => {
    const [forecasts, runs] = await Promise.all([
      query("latest_forecasts?select=forecast_date,ticker,model,model_version,prediction,rv_21,vix&order=ticker"),
      query("pipeline_runs?select=status,finished_at,latest_session&status=eq.success&order=id.desc&limit=1"),
    ]);
    return { last_updated: runs[0]?.finished_at ?? null, latest_session: runs[0]?.latest_session ?? null, forecasts };
  });
}
