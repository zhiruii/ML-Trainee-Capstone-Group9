-- Schema for the STI volatility forecasts (proposal section VI).
-- Public (publishable/anon key) can only read; writes use the secret key from the pipeline.

create table if not exists public.forecasts (
  forecast_date date not null,
  ticker text not null,
  model text not null,
  model_version text not null,
  prediction double precision not null,   -- annualised volatility %, next 21 sessions
  rv_21 double precision,                 -- trailing 21-day realised volatility at forecast time
  vix double precision,
  realised double precision,              -- filled once the 21-session window has passed
  qlike double precision,
  updated_at timestamptz not null default now(),
  primary key (forecast_date, ticker, model)
);
create index if not exists forecasts_ticker_date on public.forecasts (ticker, forecast_date desc);

create table if not exists public.pipeline_runs (
  id bigint generated always as identity primary key,
  started_at timestamptz not null default now(),
  finished_at timestamptz,
  status text not null check (status in ('running', 'success', 'failed')),
  model_version text,
  latest_session date,
  rows_written integer,
  message text
);

create table if not exists public.model_metrics (
  model text not null,
  label text,
  split text not null,
  rows integer,
  qlike double precision,
  rmse double precision,
  primary key (model, split)
);

create table if not exists public.backtests (
  rule text not null,
  strategy text not null,
  rebalance_every integer,
  cost_rate double precision,
  total_return double precision,
  annual_return double precision,
  annual_vol double precision,
  sharpe double precision,
  max_drawdown double precision,
  profitable_days double precision,
  turnover double precision,
  costs double precision,
  primary key (rule, strategy)
);

create table if not exists public.backtest_values (
  rule text not null,
  strategy text not null,
  date date not null,
  value double precision,
  primary key (rule, strategy, date)
);

create table if not exists public.market_agents (
  model text primary key,
  pnl double precision,
  brier double precision,
  log_loss double precision,
  final_sigma double precision,
  volume bigint
);

-- Live accuracy: rolling QLIKE of scored forecasts per model (monitoring vs the HAR baseline).
create or replace view public.live_accuracy as
select model,
       count(*) filter (where qlike is not null) as scored,
       avg(qlike) as qlike,
       max(forecast_date) filter (where qlike is not null) as last_scored_date
from public.forecasts
group by model;

create or replace view public.latest_forecasts as
select f.*
from public.forecasts f
where f.forecast_date = (select max(forecast_date) from public.forecasts);

do $$
declare t text;
begin
  foreach t in array array['forecasts','pipeline_runs','model_metrics','backtests','backtest_values','market_agents']
  loop
    execute format('alter table public.%I enable row level security', t);
    execute format('drop policy if exists "public read" on public.%I', t);
    execute format('create policy "public read" on public.%I for select to anon, authenticated using (true)', t);
  end loop;
end $$;

grant select on public.live_accuracy, public.latest_forecasts to anon, authenticated;
