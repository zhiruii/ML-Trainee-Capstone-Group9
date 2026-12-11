import { Area, Bar, BarChart, CartesianGrid, Cell, ComposedChart, Legend, Line, LineChart, ReferenceArea, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Bot, Dice5, Sigma, Target } from "lucide-react";
import { Card } from "../components/Card";
import { StatCard } from "../components/StatCard";
import { ChartTooltip } from "../components/ChartTooltip";
import { ErrorNote, Skeleton } from "../components/Skeleton";
import { axisDate, fmt, label, MLResults, shortDate, STOCK_NAMES } from "../api";
import { useThemeColors } from "../hooks";

const pct = (x: number | null | undefined, d = 1) => (x == null ? "—" : `${(100 * x).toFixed(d)}%`);
const signed = (x: number, d = 0) => `${x >= 0 ? "+" : "−"}$${Math.abs(x).toFixed(d)}`;
const BUCKETS: Record<string, string> = {
  "(-inf, -2.0]": "< −2", "(-2.0, -1.0]": "−2 to −1", "(-1.0, 0.0]": "−1 to 0",
  "(0.0, 1.0]": "0 to 1", "(1.0, 2.0]": "1 to 2", "(2.0, inf]": "> 2",
};

export default function MLLab({ ml }: { ml: { data?: MLResults; error?: string; loading: boolean } }) {
  const c = useThemeColors();
  if (ml.error) return <ErrorNote message={ml.error} />;
  if (ml.loading || !ml.data) return <Skeleton className="h-96" />;
  const d = ml.data;
  const probs = [...d.probabilities.rows].sort((a, b) => a.brier - b.brier);
  const market = d.probabilities.rows.find((r) => r.name.startsWith("Market price"))!;
  const best = probs[0];
  const ridge = d.ridge.models.find((m) => m.model === "ridge_loghar")!;
  const rl = d.agents.find((a) => a.name === "Q-learning agent")!;
  const agents = [...d.agents].sort((a, b) => b.pnl - a.pnl);
  const curveKeys = ["Q-learning agent", "Threshold: Logistic regression", "Threshold: Random forest", "Threshold: Monte Carlo + XGBoost"];
  const curveColors = [c.brown, c.emerald, c.blue, c.amber];
  const tree = d.classifiers_cv.tree;
  const regimes = d.regimes.map((r) => ({ ...r, bucket: BUCKETS[r.bucket] ?? r.bucket }));
  const ex = d.monte_carlo.example;
  const calibration = [
    { name: "Below 5%", expected: 0.05, actual: d.monte_carlo.below },
    { name: "Inside band", expected: 0.9, actual: d.monte_carlo.coverage },
    { name: "Above 95%", expected: 0.05, actual: d.monte_carlo.above },
  ];
  const ridgeName = (m: string) => (m === "ridge_loghar" ? "Ridge log-HAR + z-scores" : label(m));

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-6 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard label="Best contract probability" value={fmt(best.brier, 4)} accent="emerald" icon={<Target className="w-4 h-4" />}
                  sub={`Brier · ${best.name} (market ${fmt(market.brier, 4)})`} />
        <StatCard label="Ridge log-HAR RMSE" value={fmt(ridge.rmse, 2)} accent="blue" icon={<Sigma className="w-4 h-4" />}
                  sub={`QLIKE ${fmt(ridge.qlike, 4)} · vol points, test 2025-26`} />
        <StatCard label="Monte Carlo 90% band" value={pct(d.monte_carlo.coverage)} accent="amber" icon={<Dice5 className="w-4 h-4" />}
                  sub={`of outcomes inside · ${d.monte_carlo.paths.toLocaleString()} paths per contract`} />
        <StatCard label="Q-learning agent" value={signed(rl.pnl)} accent={rl.pnl >= 0 ? "emerald" : "rose"} icon={<Bot className="w-4 h-4" />}
                  sub={`${rl.trades} trades · t = ${fmt(rl.t, 2)}`} />
      </div>

      <Card title="Volatility regimes by z-score"
            subtitle={`rv21_z = how unusual a stock's 21-day volatility is against its own last year, in standard deviations. Training rows 2008-2022. Returns are fat-tailed: ${pct(d.outliers.median_over_3, 2)} of days sit beyond 3 standard deviations, against ${pct(d.outliers.normal_over_3, 2)} for a normal distribution.`}>
        <div className="chart-panel">
          <h3 className="chart-panel-title">Chance next month's volatility exceeds normal, by rv21_z</h3>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={regimes} margin={{ left: 0, right: 12 }}>
              <CartesianGrid vertical={false} stroke={c.grid} />
              <XAxis dataKey="bucket" stroke={c.border} tick={{ fill: c.muted, fontSize: 12 }} />
              <YAxis stroke={c.border} tick={{ fill: c.muted, fontSize: 12 }} tickFormatter={(v) => `${Math.round(v * 100)}%`} domain={[0, 1]} />
              <ReferenceLine y={0.5} stroke={c.faint} strokeDasharray="4 4" />
              <Tooltip cursor={{ fill: c.grid, opacity: 0.4 }} content={<ChartTooltip format={(v) => pct(v)} />} />
              <Bar isAnimationActive={false} dataKey="p_above" name="P(next RV > normal)" radius={4} barSize={48}>
                {regimes.map((r) => <Cell key={r.bucket} fill={r.p_above >= 0.5 ? c.rose : c.blue} fillOpacity={0.8} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </Card>

      <div className="grid grid-cols-1 gap-6 2xl:grid-cols-2">
        <Card title="Contract probability accuracy"
              subtitle={`Each model's P(21-day volatility > normal) on the engine's ${d.probabilities.contracts} test contracts (${d.probabilities.dates} listing dates, ${pct(d.probabilities.base_rate)} settled yes). Lower is better. Best engine agent: Brier ${fmt(d.probabilities.best_engine.brier, 4)}.`}>
          <div className="table-wrap"><table className="data-table min-w-[420px]">
            <thead><tr><th>Probability</th><th>Brier</th><th>Log loss</th></tr></thead>
            <tbody>
              {probs.map((r, i) => (
                <tr key={r.name}>
                  <td>{r.name}</td>
                  <td className={i === 0 ? "font-extrabold text-[var(--emerald)]" : ""}>{fmt(r.brier, 4)}</td>
                  <td>{fmt(r.log_loss, 4)}</td>
                </tr>
              ))}
            </tbody>
          </table></div>
        </Card>

        <Card title="Ridge regression vs existing models"
              subtitle={`Ridge regression on log volatility (HAR cascade + z-scores), penalty α = ${d.ridge.alpha.toLocaleString()} chosen by purged time-series cross-validation. ${d.ridge.rows.toLocaleString()} shared test stock-days. DM < 0 means ridge has the lower QLIKE.`}>
          <div className="table-wrap"><table className="data-table min-w-[480px]">
            <thead><tr><th>Model</th><th>QLIKE</th><th>RMSE</th><th>DM</th><th>p</th></tr></thead>
            <tbody>
              {d.ridge.models.map((m) => (
                <tr key={m.model}>
                  <td className={m.model === "ridge_loghar" ? "font-extrabold" : ""}>{ridgeName(m.model)}</td>
                  <td>{fmt(m.qlike, 4)}</td>
                  <td>{fmt(m.rmse, 2)}</td>
                  <td>{m.dm == null ? "—" : fmt(m.dm, 2)}</td>
                  <td>{m.p == null ? "—" : m.p < 0.001 ? "< 0.001" : fmt(m.p, 3)}</td>
                </tr>
              ))}
            </tbody>
          </table></div>
        </Card>
      </div>

      <Card title="Monte Carlo simulation"
            subtitle={`${d.monte_carlo.paths.toLocaleString()} simulated 21-day paths per contract from each stock's GARCH(1,1), drawing on its own past shocks. The share of paths above the normal level is the contract probability; the shaded band holds the middle 90%.`}>
        <div className="grid grid-cols-1 gap-6 2xl:grid-cols-[2fr_1fr]">
          <div className="chart-panel">
            <h3 className="chart-panel-title">
              Example: {STOCK_NAMES[ex.ticker] ?? ex.ticker}, listed {shortDate(ex.date)} · P(above normal) {pct(ex.p_above)}
            </h3>
            <ResponsiveContainer width="100%" height={300}>
              <ComposedChart data={ex.histogram} margin={{ left: 0, right: 16, top: 22, bottom: 16 }}>
                <CartesianGrid vertical={false} stroke={c.grid} />
                <XAxis dataKey="rv" type="number" domain={["dataMin", "dataMax"]} stroke={c.border} tick={{ fill: c.muted, fontSize: 12 }}
                       tickFormatter={(v) => v.toFixed(0)}
                       label={{ value: "simulated 21-day volatility (%)", position: "insideBottom", offset: -8, fill: c.muted, fontSize: 11 }} />
                <YAxis stroke={c.border} tick={{ fill: c.muted, fontSize: 12 }} tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} />
                <ReferenceArea x1={ex.q05} x2={ex.q95} fill={c.blue} fillOpacity={0.07} />
                <Tooltip content={<ChartTooltip format={(v) => pct(v)} labelFormat={(l) => `${Number(l).toFixed(1)}% volatility`} />} />
                <Area isAnimationActive={false} type="monotone" dataKey="share" name="Share of paths" stroke={c.blue} fill={c.blue} fillOpacity={0.25} />
                <ReferenceLine x={ex.strike} stroke={c.brown} strokeWidth={2} label={{ value: `normal ${ex.strike.toFixed(1)}`, fill: c.brown, fontSize: 11, position: "insideTopLeft" }} />
                <ReferenceLine x={ex.realised} stroke={c.rose} strokeDasharray="4 4" strokeWidth={2} label={{ value: `realised ${ex.realised.toFixed(1)}`, fill: c.rose, fontSize: 11, position: "insideTopLeft" }} />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
          <div className="chart-panel">
            <h3 className="chart-panel-title">Is the 90% band calibrated? (test)</h3>
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={calibration} margin={{ left: 0, right: 12 }}>
                <CartesianGrid vertical={false} stroke={c.grid} />
                <XAxis dataKey="name" stroke={c.border} tick={{ fill: c.muted, fontSize: 12 }} />
                <YAxis stroke={c.border} tick={{ fill: c.muted, fontSize: 12 }} tickFormatter={(v) => `${Math.round(v * 100)}%`} domain={[0, 1]} />
                <Tooltip cursor={{ fill: c.grid, opacity: 0.4 }} content={<ChartTooltip format={(v) => pct(v)} />} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar isAnimationActive={false} dataKey="expected" name="Expected" fill={c.faint} radius={4} />
                <Bar isAnimationActive={false} dataKey="actual" name="Actual" fill={c.amber} radius={4} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </Card>

      <Card title="Trading agents on test contracts"
            subtitle="Trained on 2023-24 contracts, then run on 2025-26 at the engine's market prices. The Q-learning agent picks buy, sell or skip from the Monte Carlo edge, the random forest's edge and the volatility regime; threshold agents trade when a model differs from the price by more than 5 points. Each trade is 10 contracts paying $1, minus a 2-cent half spread.">
        <div className="grid grid-cols-1 gap-6 2xl:grid-cols-2">
          <div className="chart-panel">
            <h3 className="chart-panel-title">Cumulative P&amp;L ($)</h3>
            <ResponsiveContainer width="100%" height={340}>
              <LineChart data={d.pnl_curve} margin={{ left: 4, right: 12 }}>
                <CartesianGrid stroke={c.grid} />
                <XAxis dataKey="date" stroke={c.border} tick={{ fill: c.muted, fontSize: 12 }} tickFormatter={axisDate} minTickGap={32} />
                <YAxis stroke={c.border} tick={{ fill: c.muted, fontSize: 12 }} />
                <ReferenceLine y={0} stroke={c.faint} />
                <Tooltip content={<ChartTooltip format={(v) => signed(v, 2)} labelFormat={(l) => shortDate(String(l))} />} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                {curveKeys.map((k, i) => (
                  <Line isAnimationActive={false} key={k} dataKey={k} name={k.replace("Threshold: ", "")} stroke={curveColors[i]}
                        strokeWidth={k === "Q-learning agent" ? 3 : 2} dot={false} />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
          <div className="table-wrap"><table className="data-table min-w-[520px]">
            <thead><tr><th>Agent</th><th>Trades</th><th>P&amp;L</th><th>Hit rate</th><th>t</th></tr></thead>
            <tbody>
              {agents.map((a, i) => (
                <tr key={a.name}>
                  <td className={a.name === "Q-learning agent" ? "font-extrabold" : ""}>{a.name}</td>
                  <td>{a.trades}</td>
                  <td className={i === 0 ? "font-extrabold text-[var(--emerald)]" : a.pnl < 0 ? "text-[var(--rose)]" : ""}>{signed(a.pnl, 1)}</td>
                  <td>{pct(a.hit_rate)}</td>
                  <td>{fmt(a.t, 2)}</td>
                </tr>
              ))}
            </tbody>
          </table></div>
        </div>
      </Card>

      <div className="grid grid-cols-1 gap-6 2xl:grid-cols-2">
        <Card title="Decision tree depth" subtitle={`Too shallow underfits, too deep overfits: depth ${tree.best} has the lowest cross-validated loss.`}>
          <div className="chart-panel">
            <h3 className="chart-panel-title">Cross-validated log loss by max depth</h3>
            <ResponsiveContainer width="100%" height={300}>
              <LineChart data={tree.scores} margin={{ left: 4, right: 12, bottom: 16 }}>
                <CartesianGrid stroke={c.grid} />
                <XAxis dataKey="value" stroke={c.border} tick={{ fill: c.muted, fontSize: 12 }}
                       label={{ value: "max depth", position: "insideBottom", offset: -8, fill: c.muted, fontSize: 11 }} />
                <YAxis stroke={c.border} tick={{ fill: c.muted, fontSize: 12 }} domain={["auto", "auto"]} tickFormatter={(v) => v.toFixed(3)} />
                <Tooltip content={<ChartTooltip format={(v) => v.toFixed(4)} labelFormat={(l) => `Depth ${l}`} />} />
                <Line isAnimationActive={false} dataKey="log_loss" name="CV log loss" stroke={c.brown} strokeWidth={2.5} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card title="Random forest feature importance" subtitle="log_moneyness, today's volatility against the normal level, matters most.">
          <div className="chart-panel">
            <h3 className="chart-panel-title">Impurity importance, top 10</h3>
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={d.importance} layout="vertical" margin={{ left: 8, right: 16 }}>
                <CartesianGrid horizontal={false} stroke={c.grid} />
                <XAxis type="number" stroke={c.border} tick={{ fill: c.muted, fontSize: 12 }} />
                <YAxis type="category" dataKey="feature" width={130} stroke={c.border} interval={0} tick={{ fill: c.muted, fontSize: 11.5 }} />
                <Tooltip cursor={{ fill: c.grid, opacity: 0.4 }} content={<ChartTooltip format={(v) => v.toFixed(3)} />} />
                <Bar isAnimationActive={false} dataKey="importance" name="Importance" fill={c.blue} fillOpacity={0.8} radius={4} barSize={16} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      <p className="text-xs text-[var(--ink-muted)] font-medium">
        <span className="font-bold text-[var(--ink-secondary)]">Note:</span> Research snapshot {d.snapshot}. Test results cover
        only {d.probabilities.dates} listing dates, so P&amp;L gaps are indicative. The Monte Carlo band catches {pct(d.monte_carlo.coverage)} of
        outcomes, not 90%, because GARCH parameters stay fixed at the 2022 fit.
      </p>
    </div>
  );
}
