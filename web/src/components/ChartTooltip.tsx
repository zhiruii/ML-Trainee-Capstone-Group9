import { TooltipProps } from "recharts";

type Formatter = (value: number, name: string) => string;

export function ChartTooltip({ active, payload, label, format, labelFormat }: TooltipProps<number, string> & {
  format?: Formatter;
  labelFormat?: (label: string) => string;
}) {
  if (!active || !payload?.length) return null;
  return (
    <div className="panel-card !rounded-xl px-3 py-2.5 shadow-lg text-[13px] min-w-[160px]">
      <div className="font-extrabold mb-1.5">{labelFormat ? labelFormat(String(label)) : label}</div>
      {payload.filter((p) => p.value != null).map((p) => (
        <div key={String(p.dataKey)} className="flex items-center justify-between gap-4 font-semibold">
          <span className="flex items-center gap-1.5 text-[var(--ink-secondary)]">
            <span className="w-2.5 h-2.5 rounded-sm" style={{ background: p.color }} />
            {p.name}
          </span>
          <span className="tabular-nums">{format ? format(Number(p.value), String(p.name)) : Number(p.value).toFixed(2)}</span>
        </div>
      ))}
    </div>
  );
}

/** Single-line category label for horizontal bar charts (Recharts' default tick wraps long names). */
export function AxisLabel({ x, y, payload, fill, fontSize = 11.5 }: {
  x?: number; y?: number; payload?: { value: string }; fill: string; fontSize?: number;
}) {
  return (
    <text x={x} y={y} dy={4} textAnchor="end" fill={fill} fontSize={fontSize} fontWeight={600}>
      {payload?.value}
    </text>
  );
}
