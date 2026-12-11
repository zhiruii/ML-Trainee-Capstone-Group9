import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Award, Target, TrendingDown } from "lucide-react";
import { Card } from "../components/Card";
import { StatCard } from "../components/StatCard";
import { AxisLabel, ChartTooltip } from "../components/ChartTooltip";
import { ErrorNote, Skeleton } from "../components/Skeleton";
import { fmt, label, Research, shortDate } from "../api";
import { useNarrow, useThemeColors } from "../hooks";

const FAMILY = (m: string) => (m.includes("xgboost") ? "ml" : m === "garch" || m.includes("har") ? "stat" : "simple");

export default function Models({ research }: { research: { data?: Research; error?: string; loading: boolean } }) {
  const c = useThemeColors();
  const narrow = useNarrow();
  if (research.error) return <ErrorNote message={research.error} />;
  if (research.loading || !research.data) return <Skeleton className="h-96" />;
  const metrics = [...research.data.metrics].sort((a, b) => a.qlike - b.qlike);
  const bestQ = metrics[0];
  const bestR = [...metrics].sort((a, b) => a.rmse - b.rmse)[0];
  const garch = metrics.find((m) => m.model === "garch");
  const xgb = metrics.find((m) => m.model === "xgboost");
  const colour = { ml: c.blue, stat: c.brown, simple: c.faint };
  const chartData = metrics.map((m) => ({ ...m, name: label(m.model) }));

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-6 sm:grid-cols-3">
        <StatCard label="Lowest QLIKE" value={fmt(bestQ.qlike, 3)} accent="brown" icon={<Award className="w-4 h-4" />}
                  sub={`${label(bestQ.model)} · primary metric`} />
        <StatCard label="Lowest RMSE" value={`${fmt(bestR.rmse, 2)} pts`} accent="blue" icon={<Target className="w-4 h-4" />}
                  sub={label(bestR.model)} />
        <StatCard label="Main XGBoost vs GARCH" value={garch && xgb ? `${(((xgb.qlike - garch.qlike) / garch.qlike) * 100).toFixed(1)}%` : "—"}
                  accent="amber" icon={<TrendingDown className="w-4 h-4" />}
                  sub="QLIKE difference (+ = worse); not significant (DM test)" />
      </div>

      <div className="grid grid-cols-1 gap-6 2xl:grid-cols-2">
        <Card className="flex flex-col" title="QLIKE on unseen test data" subtitle="Test period Jan 2025 – Oct 2026, 13,166 stock-days; lower is better.">
          <div className="flex-1 min-h-[520px] relative"><div className="absolute inset-0">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} layout="vertical" margin={{ left: 12, right: 24 }}>
              <CartesianGrid horizontal={false} stroke={c.grid} />
              <XAxis type="number" domain={[0, "auto"]} stroke={c.border} />
              <YAxis type="category" dataKey="name" width={narrow ? 190 : 330} stroke={c.border} interval={0} tick={<AxisLabel fill={c.muted} fontSize={narrow ? 10 : 11.5} />} />
              <Tooltip cursor={{ fill: c.grid, opacity: 0.4 }} content={<ChartTooltip format={(v) => v.toFixed(4)} />} />
              <Bar isAnimationActive={false} dataKey="qlike" name="QLIKE" radius={[0, 6, 6, 0]} barSize={24}>
                {chartData.map((m) => <Cell key={m.model} fill={colour[FAMILY(m.model)]} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
          </div></div>
          <div className="flex flex-wrap gap-2 mt-4">
            <span className="pill pill-blue">Machine learning</span>
            <span className="pill pill-brown">Statistical (GARCH, HAR)</span>
            <span className="pill pill-neutral">Simple baselines</span>
          </div>
        </Card>

        <Card title="Accuracy table" subtitle="QLIKE and RMSE (annualised vol points) on the test set.">
          <div className="table-wrap"><table className="data-table min-w-[480px]">
            <thead><tr><th>Model</th><th>QLIKE</th><th>RMSE</th><th>Stock-days</th></tr></thead>
            <tbody>
              {metrics.map((m, i) => (
                <tr key={m.model}>
                  <td>
                    <span className="inline-flex items-center gap-2">
                      {i === 0 && <span className="pill pill-green">Best</span>}{label(m.model)}
                    </span>
                  </td>
                  <td className={i === 0 ? "font-extrabold text-[var(--emerald)]" : ""}>{fmt(m.qlike, 4)}</td>
                  <td className={m.model === bestR.model ? "font-extrabold text-[var(--emerald)]" : ""}>{fmt(m.rmse, 2)}</td>
                  <td>{m.rows.toLocaleString()}</td>
                </tr>
              ))}
            </tbody>
          </table></div>
        </Card>
      </div>

      <Card title="Live track record" subtitle="Forecasts logged before outcomes are known, scored once their 21-day window closes."
            badge={<span className="pill pill-amber"><span className="dot dot-amber animate-pulse-soft" />Live</span>}>
        <div className="table-wrap"><table className="data-table">
          <thead><tr><th>Model</th><th>Scored forecasts</th><th>Live QLIKE</th><th>Last scored</th></tr></thead>
          <tbody>
            {research.data.live.map((l) => (
              <tr key={l.model}>
                <td>{label(l.model)}</td>
                <td>{l.scored.toLocaleString()}</td>
                <td>{fmt(l.qlike, 4)}</td>
                <td>{l.last_scored_date ? shortDate(l.last_scored_date) : "Pending"}</td>
              </tr>
            ))}
          </tbody>
        </table></div>
      </Card>
    </div>
  );
}
