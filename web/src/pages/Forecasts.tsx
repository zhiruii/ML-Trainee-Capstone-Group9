import { useMemo, useState } from "react";
import {
  Area, Bar, BarChart, CartesianGrid, Cell, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Scatter,
  Tooltip, XAxis, YAxis,
} from "recharts";
import { Activity, Flame, Gauge, Globe2, Search } from "lucide-react";
import { Card } from "../components/Card";
import { StatCard } from "../components/StatCard";
import { ChartTooltip } from "../components/ChartTooltip";
import { ErrorNote, Skeleton } from "../components/Skeleton";
import { api, dayMonth, fmt, LatestResponse, riskBand, shortDate, STOCK_NAMES } from "../api";
import { useAsync, useThemeColors } from "../hooks";

export default function Forecasts({ latest }: { latest: { data?: LatestResponse; error?: string; loading: boolean } }) {
  const c = useThemeColors();
  const [selected, setSelected] = useState<string | null>(null);
  const [query, setQuery] = useState("");

  const rows = useMemo(() => {
    const all = latest.data?.forecasts ?? [];
    const har = new Map(all.filter((f) => f.model === "har").map((f) => [f.ticker, f.prediction]));
    return all
      .filter((f) => f.model === "xgboost")
      .map((f) => ({ ...f, name: STOCK_NAMES[f.ticker] ?? f.ticker, har: har.get(f.ticker) ?? null,
                     change: f.rv_21 != null ? f.prediction - f.rv_21 : null }))
      .sort((a, b) => b.prediction - a.prediction);
  }, [latest.data]);

  const ticker = selected ?? rows[0]?.ticker ?? null;
  const history = useAsync(() => (ticker ? api.history(ticker, 250) : Promise.resolve([])), [ticker]);

  const chart = useMemo(() => {
    const byDate = new Map<string, { date: string; xgboost?: number; har?: number; realised?: number }>();
    for (const p of history.data ?? []) {
      const row = byDate.get(p.forecast_date) ?? { date: p.forecast_date };
      if (p.model === "xgboost") {
        row.xgboost = p.prediction;
        if (p.realised != null) row.realised = p.realised;
      } else if (p.model === "har") row.har = p.prediction;
      byDate.set(p.forecast_date, row);
    }
    return [...byDate.values()].sort((a, b) => a.date.localeCompare(b.date));
  }, [history.data]);

  if (latest.error) return <ErrorNote message={`Could not load forecasts: ${latest.error}`} />;
  if (latest.loading) return <div className="grid grid-cols-1 gap-6 sm:grid-cols-4">{[0, 1, 2, 3].map((i) => <Skeleton key={i} className="h-32" />)}</div>;

  const avg = rows.reduce((s, r) => s + r.prediction, 0) / Math.max(rows.length, 1);
  const top = rows[0];
  const elevated = rows.filter((r) => r.prediction >= 20).length;
  const vix = rows.find((r) => r.vix != null)?.vix ?? null;
  const filtered = rows.filter((r) => `${r.ticker} ${r.name}`.toLowerCase().includes(query.toLowerCase()));
  const sel = rows.find((r) => r.ticker === ticker);
  const toneColor = { green: c.emerald, amber: c.amber, rose: c.rose };

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-6 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard label="STI average forecast" value={`${avg.toFixed(1)}%`} accent="brown" icon={<Gauge className="w-4 h-4" />}
                  badge={<span className={`pill pill-${riskBand(avg).tone}`}>{riskBand(avg).label}</span>}
                  sub="Mean next-21-day volatility across 29 stocks" />
        <StatCard label="Highest forecast" value={top ? `${top.prediction.toFixed(1)}%` : "—"} accent="rose" icon={<Flame className="w-4 h-4" />}
                  sub={top ? `${top.name} (${top.ticker})` : ""} />
        <StatCard label="Elevated or high" value={`${elevated} / ${rows.length}`} accent="amber" icon={<Activity className="w-4 h-4" />}
                  sub="Stocks forecast at 20% annualised or above" />
        <StatCard label="US VIX (prior close)" value={fmt(vix, 1)} accent="blue" icon={<Globe2 className="w-4 h-4" />}
                  sub="Forward-looking US fear, used as a model input" />
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-5">
        <Card className="xl:col-span-3" title="Next-month volatility by stock"
              subtitle="XGBoost 21-day forecast (bar) vs trailing 21-day realised volatility (dot), annualised %.">
          <ResponsiveContainer width="100%" height={Math.max(rows.length * 30, 420)}>
            <ComposedChart data={rows} layout="vertical" margin={{ left: 8, right: 16 }}>
              <CartesianGrid horizontal={false} stroke={c.grid} />
              <XAxis type="number" tickFormatter={(v) => `${v}%`} stroke={c.border} />
              <YAxis type="category" dataKey="ticker" width={70} stroke={c.border} interval={0} />
              <Tooltip cursor={{ fill: c.grid, opacity: 0.4 }}
                       content={<ChartTooltip format={(v) => `${v.toFixed(1)}%`}
                                              labelFormat={(t) => `${STOCK_NAMES[t] ?? t} · ${t}`} />} />
              <ReferenceLine x={20} stroke={c.amber} strokeDasharray="4 4" />
              <ReferenceLine x={30} stroke={c.rose} strokeDasharray="4 4" />
              <Bar isAnimationActive={false} dataKey="prediction" name="Forecast" radius={[0, 6, 6, 0]} barSize={18}
                   onClick={(d: { ticker?: string }) => d.ticker && setSelected(d.ticker)} cursor="pointer">
                {rows.map((r) => (
                  <Cell key={r.ticker} fill={toneColor[riskBand(r.prediction).tone]}
                        fillOpacity={r.ticker === ticker ? 1 : 0.72} />
                ))}
              </Bar>
              <Scatter isAnimationActive={false} dataKey="rv_21" name="Last 21 days" fill={c.ink} shape={(p: { cx?: number; cy?: number }) => <circle cx={p.cx} cy={p.cy} r={4.5} fill={c.ink} stroke={c.panel} strokeWidth={1.5} />} />
            </ComposedChart>
          </ResponsiveContainer>
          <div className="flex flex-wrap gap-2 mt-4">
            <span className="pill pill-green">Calm &lt; 20%</span>
            <span className="pill pill-amber">Elevated 20–30%</span>
            <span className="pill pill-rose">High ≥ 30%</span>
          </div>
        </Card>

        <div className="xl:col-span-2 flex flex-col gap-6">
          <Card title={sel ? sel.name : "History"} subtitle={sel ? `${sel.ticker} · forecast vs realised volatility` : undefined}
                badge={sel && <span className={`pill pill-${riskBand(sel.prediction).tone}`}>{sel.prediction.toFixed(1)}%</span>}>
            {history.loading ? <Skeleton className="h-64" /> : history.error ? <ErrorNote message={history.error} /> : (
              <ResponsiveContainer width="100%" height={400}>
                <ComposedChart data={chart} margin={{ left: -10, right: 8 }}>
                  <defs>
                    <linearGradient id="realisedFill" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor={c.brown} stopOpacity={0.35} />
                      <stop offset="100%" stopColor={c.brown} stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid vertical={false} stroke={c.grid} />
                  <XAxis dataKey="date" tickFormatter={dayMonth} stroke={c.border} minTickGap={50} />
                  <YAxis tickFormatter={(v) => `${v}%`} stroke={c.border} domain={["auto", "auto"]} width={48} />
                  <Tooltip content={<ChartTooltip format={(v) => `${v.toFixed(1)}%`} labelFormat={shortDate} />} />
                  <Area isAnimationActive={false} dataKey="realised" name="Realised" stroke={c.brown} fill="url(#realisedFill)" strokeWidth={2} connectNulls />
                  <Line isAnimationActive={false} dataKey="xgboost" name="XGBoost" stroke={c.blue} strokeWidth={2.2} dot={false} />
                  <Line isAnimationActive={false} dataKey="har" name="HAR" stroke={c.muted} strokeDasharray="5 4" strokeWidth={1.6} dot={false} />
                </ComposedChart>
              </ResponsiveContainer>
            )}
            <p className="text-xs text-[var(--ink-muted)] font-medium mt-3">
              Realised volatility appears once each forecast's 21-session window has passed.
            </p>
          </Card>

          <Card className="flex-1 flex flex-col" title="Forecast change" subtitle="Forecast minus trailing 21-day realised volatility, in vol points.">
            <div className="flex-1 min-h-[300px] relative"><div className="absolute inset-0"><ResponsiveContainer width="100%" height="100%">
              <BarChart data={[...rows].sort((a, b) => (b.change ?? 0) - (a.change ?? 0))} margin={{ left: -18 }}>
                <CartesianGrid vertical={false} stroke={c.grid} />
                <XAxis dataKey="ticker" hide />
                <YAxis stroke={c.border} />
                <ReferenceLine y={0} stroke={c.faint} />
                <Tooltip cursor={{ fill: c.grid, opacity: 0.4 }}
                         content={<ChartTooltip format={(v) => `${v > 0 ? "+" : ""}${v.toFixed(1)} pts`} labelFormat={(t) => `${STOCK_NAMES[t] ?? t} · ${t}`} />} />
                <Bar isAnimationActive={false} dataKey="change" name="Change" radius={[3, 3, 0, 0]}>
                  {[...rows].sort((a, b) => (b.change ?? 0) - (a.change ?? 0)).map((r) => (
                    <Cell key={r.ticker} fill={(r.change ?? 0) >= 0 ? c.rose : c.emerald} fillOpacity={0.75} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
            </div></div>
          </Card>
        </div>
      </div>

      <Card title="All stocks" subtitle="Select a row to view its forecast history."
            actions={
              <label className="relative">
                <Search className="w-4 h-4 absolute left-2.5 top-1/2 -translate-y-1/2 text-[var(--ink-muted)]" />
                <input className="stock-input" style={{ paddingLeft: "2rem" }} placeholder="Search stock" value={query} onChange={(e) => setQuery(e.target.value)} />
              </label>
            }>
        <div className="table-wrap">
          <table className="data-table min-w-[560px]">
            <thead><tr><th>Stock</th><th>Band</th><th>XGBoost</th><th>HAR</th><th>Last 21 days</th><th>Change</th></tr></thead>
            <tbody>
              {filtered.map((r) => {
                const band = riskBand(r.prediction);
                return (
                  <tr key={r.ticker} onClick={() => setSelected(r.ticker)}
                      className={`cursor-pointer ${r.ticker === ticker ? "row-selected" : ""}`}>
                    <td><div className="font-bold">{r.name}</div><div className="text-xs text-[var(--ink-muted)]">{r.ticker}</div></td>
                    <td><span className={`pill pill-${band.tone}`}><span className={`dot dot-${band.tone === "green" ? "green" : band.tone}`} />{band.label}</span></td>
                    <td className="font-extrabold">{r.prediction.toFixed(1)}%</td>
                    <td>{fmt(r.har, 1)}%</td>
                    <td>{fmt(r.rv_21, 1)}%</td>
                    <td className={(r.change ?? 0) >= 0 ? "text-[var(--rose)]" : "text-[var(--emerald)]"}>
                      {r.change == null ? "—" : `${r.change > 0 ? "+" : ""}${r.change.toFixed(1)}`}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
