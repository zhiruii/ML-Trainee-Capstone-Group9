import { useMemo, useState } from "react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { ShieldCheck, TrendingUp, Wallet } from "lucide-react";
import { Card } from "../components/Card";
import { StatCard } from "../components/StatCard";
import { ChartTooltip } from "../components/ChartTooltip";
import { ErrorNote, Skeleton } from "../components/Skeleton";
import { api, axisDate, fmt, label, pct, Research, shortDate } from "../api";
import { useAsync, useThemeColors } from "../hooks";

const HIGHLIGHT = ["buy_and_hold", "garch", "xgboost", "xgboost_stock", "walkforward_xgboost_stock", "har"];

export default function Backtest({ research }: { research: { data?: Research; error?: string; loading: boolean } }) {
  const c = useThemeColors();
  const values = useAsync(() => api.backtestValues(), []);
  const [shown, setShown] = useState<string[]>(["buy_and_hold", "garch", "xgboost_stock", "walkforward_xgboost_stock"]);
  const palette: Record<string, string> = {
    buy_and_hold: c.ink, garch: c.brown, xgboost: c.blue, xgboost_stock: c.emerald,
    walkforward_xgboost_stock: c.amber, har: c.rose,
  };

  const curves = useMemo(() => {
    const byDate = new Map<string, Record<string, number | string>>();
    for (const v of values.data ?? []) {
      const row = byDate.get(v.date) ?? { date: v.date };
      row[v.strategy] = v.value;
      byDate.set(v.date, row);
    }
    return [...byDate.values()].sort((a, b) => String(a.date).localeCompare(String(b.date)));
  }, [values.data]);

  if (research.error) return <ErrorNote message={research.error} />;
  if (research.loading || !research.data) return <Skeleton className="h-96" />;
  const proposal = research.data.backtests.filter((b) => b.rule === "proposal" || b.rule === "buy_and_hold")
    .sort((a, b) => b.sharpe - a.sharpe);
  const hold = proposal.find((b) => b.strategy === "buy_and_hold");
  const best = proposal.find((b) => b.strategy !== "buy_and_hold");
  const lowestDd = [...proposal].sort((a, b) => a.max_drawdown - b.max_drawdown)[0];

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <StatCard label="Best Sharpe (model)" value={fmt(best?.sharpe)} accent="emerald" icon={<TrendingUp className="w-4 h-4" />}
                  sub={best ? `${label(best.strategy)} · ${pct(best.total_return)} total return` : ""} />
        <StatCard label="Buy and hold" value={pct(hold?.total_return)} accent="brown" icon={<Wallet className="w-4 h-4" />}
                  sub={hold ? `Sharpe ${fmt(hold.sharpe)} · max drawdown ${pct(hold.max_drawdown)}` : ""} />
        <StatCard label="Smallest drawdown" value={pct(lowestDd?.max_drawdown)} accent="blue" icon={<ShieldCheck className="w-4 h-4" />}
                  sub={lowestDd ? label(lowestDd.strategy) : ""} />
      </div>

      <Card title="Account value, $29,000 start" subtitle="Proposal rule: full position when forecast ≤ the stock's normal volatility, otherwise scaled down. Rebalanced every 21 sessions, 0.1% cost. Simulated in the C++ engine."
            actions={
              <div className="flex flex-wrap gap-1.5 justify-end">
                {HIGHLIGHT.map((s) => (
                  <button key={s} type="button" onClick={() => setShown((x) => (x.includes(s) ? x.filter((y) => y !== s) : [...x, s]))}
                          className={`pill ${shown.includes(s) ? "pill-brown" : "pill-neutral opacity-60"} cursor-pointer`}>
                    <span className="w-2.5 h-2.5 rounded-sm" style={{ background: palette[s] }} />{label(s)}
                  </button>
                ))}
              </div>
            }>
        {values.loading ? <Skeleton className="h-80" /> : values.error ? <ErrorNote message={values.error} /> : (
          <ResponsiveContainer width="100%" height={520}>
            <LineChart data={curves} margin={{ left: 4, right: 12 }}>
              <CartesianGrid vertical={false} stroke={c.grid} />
              <XAxis dataKey="date" tickFormatter={axisDate} stroke={c.border} minTickGap={60} />
              <YAxis tickFormatter={(v) => `$${(v / 1000).toFixed(1)}k`} width={56} stroke={c.border} domain={["auto", "auto"]} />
              <Tooltip content={<ChartTooltip format={(v) => `$${v.toLocaleString(undefined, { maximumFractionDigits: 0 })}`} labelFormat={shortDate} />} />
              {shown.map((s) => (
                <Line isAnimationActive={false} key={s} dataKey={s} name={label(s)} stroke={palette[s]} dot={false}
                      strokeWidth={s === "buy_and_hold" ? 1.8 : 2.2} strokeDasharray={s === "buy_and_hold" ? "6 4" : undefined} />
              ))}
            </LineChart>
          </ResponsiveContainer>
        )}
      </Card>

      <Card title="Strategy comparison" subtitle="Sorted by Sharpe ratio (risk-free rate taken as zero).">
        <div className="overflow-x-auto">
          <table className="data-table">
            <thead><tr><th>Strategy</th><th>Total return</th><th>Annual vol</th><th>Sharpe</th><th>Max drawdown</th><th>Turnover</th><th>Costs</th></tr></thead>
            <tbody>
              {proposal.map((b) => (
                <tr key={b.strategy}>
                  <td className="font-bold">{label(b.strategy)}</td>
                  <td>{pct(b.total_return)}</td>
                  <td>{pct(b.annual_vol)}</td>
                  <td className="font-extrabold">{fmt(b.sharpe)}</td>
                  <td className={b.max_drawdown <= (hold?.max_drawdown ?? 1) ? "text-[var(--emerald)]" : "text-[var(--rose)]"}>{pct(b.max_drawdown)}</td>
                  <td>{fmt(b.turnover, 1)}×</td>
                  <td>${fmt(b.costs, 0)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
