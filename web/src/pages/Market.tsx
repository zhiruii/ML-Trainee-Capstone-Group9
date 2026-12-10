import { Bar, BarChart, CartesianGrid, Cell, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from "recharts";
import { Coins, Scale, Trophy } from "lucide-react";
import { Card } from "../components/Card";
import { StatCard } from "../components/StatCard";
import { AxisLabel, ChartTooltip } from "../components/ChartTooltip";
import { ErrorNote, Skeleton } from "../components/Skeleton";
import { fmt, label, Research } from "../api";
import { useNarrow, useThemeColors } from "../hooks";

export default function Market({ research }: { research: { data?: Research; error?: string; loading: boolean } }) {
  const c = useThemeColors();
  const narrow = useNarrow();
  if (research.error) return <ErrorNote message={research.error} />;
  if (research.loading || !research.data) return <Skeleton className="h-96" />;
  const agents = [...research.data.market].sort((a, b) => b.pnl - a.pnl).map((a) => ({ ...a, name: label(a.model) }));
  const winner = agents[0];
  const loser = agents[agents.length - 1];
  const bestBrier = [...agents].sort((a, b) => a.brier - b.brier)[0];
  const volume = agents.reduce((s, a) => s + a.volume, 0) / 2;

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-6 sm:grid-cols-3">
        <StatCard label="Top trader" value={`+$${winner.pnl.toFixed(0)}`} accent="emerald" icon={<Trophy className="w-4 h-4" />}
                  sub={winner.name} />
        <StatCard label="Best calibrated" value={fmt(bestBrier.brier, 4)} accent="blue" icon={<Scale className="w-4 h-4" />}
                  sub={`Brier score · ${bestBrier.name}`} />
        <StatCard label="Contracts traded" value={volume.toLocaleString()} accent="brown" icon={<Coins className="w-4 h-4" />}
                  sub={`Biggest loser: ${loser.name} (−$${Math.abs(loser.pnl).toFixed(0)})`} />
      </div>

      <Card title="How the market works"
            subtitle="Every 21 sessions each stock lists a binary contract: “Will realised 21-day volatility exceed this stock's normal level?” It pays $1 if yes. Each model is a trading agent that prices the contract from its own forecast and quotes in a C++ price-time priority order book. P&L is zero-sum, so profit means a model's forecasts carried information the others lacked.">
        <div className="grid grid-cols-1 gap-6 2xl:grid-cols-2">
          <div className="chart-panel">
            <h3 className="chart-panel-title">Agent P&amp;L ($)</h3>
            <ResponsiveContainer width="100%" height={narrow ? agents.length * 46 + 40 : 480}>
              <BarChart data={agents} layout="vertical" margin={{ left: 12, right: 24 }}>
                <CartesianGrid horizontal={false} stroke={c.grid} />
                <XAxis type="number" stroke={c.border} />
                <YAxis type="category" dataKey="name" width={narrow ? 190 : 330} stroke={c.border} interval={0} tick={<AxisLabel fill={c.muted} fontSize={narrow ? 10 : 11.5} />} />
                <ReferenceLine x={0} stroke={c.faint} />
                <Tooltip cursor={{ fill: c.grid, opacity: 0.4 }} content={<ChartTooltip format={(v) => `$${v.toFixed(2)}`} />} />
                <Bar isAnimationActive={false} dataKey="pnl" name="P&L" radius={4} barSize={24}>
                  {agents.map((a) => <Cell key={a.model} fill={a.pnl >= 0 ? c.emerald : c.rose} fillOpacity={0.8} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="chart-panel">
            <h3 className="chart-panel-title">Calibration vs profit</h3>
            <ResponsiveContainer width="100%" height={480}>
              <ScatterChart margin={{ left: 0, right: 16, top: 8, bottom: 24 }}>
                <CartesianGrid stroke={c.grid} />
                <XAxis type="number" dataKey="brier" name="Brier" domain={["auto", "auto"]} stroke={c.border}
                       tickFormatter={(v) => v.toFixed(3)} label={{ value: "Brier score (lower is better)", position: "insideBottom", offset: -16, fill: c.muted, fontSize: 11 }} />
                <YAxis type="number" dataKey="pnl" name="P&L" stroke={c.border} />
                <ZAxis type="number" dataKey="volume" range={[60, 260]} />
                <ReferenceLine y={0} stroke={c.faint} />
                <Tooltip content={({ active, payload }) => {
                  const p = payload?.[0]?.payload as (typeof agents)[number] | undefined;
                  return active && p ? (
                    <div className="panel-card !rounded-xl px-3 py-2 text-[13px] font-semibold">
                      <div className="font-extrabold">{p.name}</div>
                      <div>P&amp;L ${p.pnl.toFixed(2)} · Brier {p.brier.toFixed(4)}</div>
                    </div>
                  ) : null;
                }} />
                <Scatter isAnimationActive={false} data={agents}>
                  {agents.map((a) => <Cell key={a.model} fill={a.pnl >= 0 ? c.emerald : c.rose} />)}
                </Scatter>
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>
      </Card>

      <Card title="Agent leaderboard">
        <div className="table-wrap">
        <table className="data-table min-w-[640px]">
          <thead><tr><th className="col-rank">#</th><th className="!text-left">Agent</th><th>P&amp;L</th><th>Brier</th><th>Log loss</th><th>Learned error σ</th><th>Volume</th></tr></thead>
          <tbody>
            {agents.map((a, i) => (
              <tr key={a.model}>
                <td className="col-rank">{i + 1}</td>
                <td className="!text-left font-bold">{a.name}</td>
                <td className={a.pnl >= 0 ? "text-[var(--emerald)] font-extrabold" : "text-[var(--rose)] font-extrabold"}>
                  {a.pnl >= 0 ? "+" : "−"}${Math.abs(a.pnl).toFixed(2)}
                </td>
                <td>{fmt(a.brier, 4)}</td>
                <td>{fmt(a.log_loss, 4)}</td>
                <td>{fmt(a.final_sigma, 3)}</td>
                <td>{a.volume.toLocaleString()}</td>
              </tr>
            ))}
          </tbody>
        </table>
        </div>
      </Card>
    </div>
  );
}
