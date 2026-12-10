import { useEffect, useState } from "react";
import { BarChart3, CandlestickChart, Github, LineChart, Radar } from "lucide-react";
import { Tabs, TabItem } from "./components/Tabs";
import { ThemeToggle } from "./components/ThemeToggle";
import Forecasts from "./pages/Forecasts";
import Models from "./pages/Models";
import Backtest from "./pages/Backtest";
import Market from "./pages/Market";
import { api, sgTime, shortDate } from "./api";
import { useAsync } from "./hooks";

type Tab = "forecasts" | "models" | "backtest" | "market";
const TABS: TabItem<Tab>[] = [
  { id: "forecasts", label: "Forecasts", icon: <Radar /> },
  { id: "models", label: "Model accuracy", icon: <BarChart3 /> },
  { id: "backtest", label: "Backtest", icon: <LineChart /> },
  { id: "market", label: "Prediction market", icon: <CandlestickChart /> },
];

export default function App() {
  const fromHash = () => (TABS.find((t) => `#${t.id}` === window.location.hash)?.id ?? "forecasts");
  const [tab, setTabState] = useState<Tab>(fromHash);
  const setTab = (t: Tab) => { history.replaceState(null, "", `#${t}`); setTabState(t); };
  useEffect(() => {
    const onHash = () => setTabState(fromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  const latest = useAsync(() => api.latest(), []);
  const research = useAsync(() => api.research(), []);
  const updated = latest.data?.last_updated ? new Date(latest.data.last_updated) : null;
  const fresh = updated ? Date.now() - updated.getTime() < 4 * 86_400_000 : false;

  return (
    <div className="min-h-screen">
      <header className="border-b border-[var(--border)] bg-[var(--panel)]/80 backdrop-blur sticky top-0 z-10">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-3.5 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-[var(--brown)] text-white grid place-items-center font-serif font-extrabold text-sm">SV</div>
            <div>
              <div className="font-serif font-extrabold tracking-wide text-[15px] leading-tight">STI VOLATILITY</div>
              <div className="text-xs text-[var(--ink-muted)] font-semibold">A VIX for Singapore stocks · NUS Fintech Society</div>
            </div>
          </div>
          <div className="flex items-center gap-2.5">
            <span className={`pill ${fresh ? "pill-green" : "pill-amber"}`}>
              <span className={`dot ${fresh ? "dot-green" : "dot-amber"} animate-pulse-soft`} />
              {latest.data?.latest_session ? `Market data to ${shortDate(latest.data.latest_session)}` : "Loading"}
            </span>
            {updated && <span className="hidden md:inline text-xs text-[var(--ink-muted)] font-semibold">Last updated {sgTime(updated)}</span>}
            <a className="btn-secondary-inst !p-2" href="https://github.com/zhiruii/ML-Trainee-Capstone-Group9" target="_blank" rel="noreferrer" aria-label="GitHub">
              <Github className="w-4 h-4" />
            </a>
            <ThemeToggle />
          </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 sm:px-6 py-6 space-y-6">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h1 className="text-2xl sm:text-3xl font-black tracking-tight">STI Volatility Outlook</h1>
            <p className="text-sm text-[var(--ink-secondary)] font-medium mt-1 max-w-2xl">
              Expected volatility of each Straits Times Index stock over the next 21 trading days,
              annualised and on the same scale as the VIX. Refreshed after every SGX close.
            </p>
          </div>
          <Tabs tabs={TABS} active={tab} onChange={setTab} />
        </div>

        {tab === "forecasts" && <Forecasts latest={latest} />}
        {tab === "models" && <Models research={research} />}
        {tab === "backtest" && <Backtest research={research} />}
        {tab === "market" && <Market research={research} />}

        <footer className="pt-6 pb-10 text-xs text-[var(--ink-muted)] font-medium border-t border-[var(--border)]">
          Statistical forecasts from public daily data, not option-implied volatility and not investment advice.
          Thai Beverage is excluded from modelling. Backtests ignore taxes and use current STI constituents (survivorship bias).
        </footer>
      </main>
    </div>
  );
}
