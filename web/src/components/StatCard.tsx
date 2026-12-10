import { ReactNode } from "react";

const ACCENT = {
  blue: "border-l-[4px] border-l-blue-600 dark:border-l-blue-400",
  emerald: "border-l-[4px] border-l-emerald-600 dark:border-l-emerald-400",
  amber: "border-l-[4px] border-l-amber-500 dark:border-l-amber-400",
  rose: "border-l-[4px] border-l-rose-500 dark:border-l-rose-400",
  brown: "border-l-[4px] border-l-[#a05e2d] dark:border-l-[#e0954f]",
};

export function StatCard({ label, value, sub, icon, accent = "blue", badge }: {
  label: string;
  value: ReactNode;
  sub?: ReactNode;
  icon?: ReactNode;
  accent?: keyof typeof ACCENT;
  badge?: ReactNode;
}) {
  return (
    <div className={`panel-card-hover min-w-0 p-5 sm:p-6 flex flex-col justify-between ${ACCENT[accent]}`}>
      <div>
        <div className="flex items-center justify-between gap-2 mb-2.5">
          <span className="text-xs uppercase tracking-wider text-[var(--ink-muted)] font-extrabold">{label}</span>
          {icon && (
            <div className="w-7 h-7 rounded-lg bg-[var(--bg-subtle)] border border-[var(--border)] flex items-center justify-center text-[var(--ink-secondary)]">
              {icon}
            </div>
          )}
        </div>
        <div className="flex items-center justify-between gap-2 min-h-[2.75rem]">
          <div className="text-2xl sm:text-3xl font-black tracking-tight tabular-nums">{value}</div>
          {badge}
        </div>
      </div>
      {sub && (
        <div className="mt-3 pt-2.5 border-t border-[var(--border-subtle)] text-xs sm:text-[13px] text-[var(--ink-secondary)] font-semibold">
          {sub}
        </div>
      )}
    </div>
  );
}
