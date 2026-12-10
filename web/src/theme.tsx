import { createContext, ReactNode, useCallback, useContext, useState } from "react";

// Chart colours mirror the CSS variables in index.css. Keeping them here means a theme switch is
// one React render, instead of waiting for the class change and re-reading computed styles.
const LIGHT = {
  brown: "#a05e2d", blue: "#1d4ed8", emerald: "#059669", rose: "#dc2626", amber: "#d97706",
  ink: "#1e1b18", muted: "#7c7267", faint: "#b4aa9e", grid: "#efe8dc", border: "#ede8e1", panel: "#ffffff",
};
const DARK: typeof LIGHT = {
  brown: "#e0954f", blue: "#60a5fa", emerald: "#34d399", rose: "#f87171", amber: "#fbbf24",
  ink: "#fdfbf7", muted: "#9c8e80", faint: "#6b5d50", grid: "#2b1f16", border: "#332419", panel: "#1a130e",
};
export type Colors = typeof LIGHT;

const ThemeContext = createContext<{ dark: boolean; colors: Colors; toggle: () => void }>({
  dark: false, colors: LIGHT, toggle: () => {},
});

function applyTheme(dark: boolean) {
  const root = document.documentElement;
  // Suppress every CSS transition for one frame so 100+ elements don't animate their colours.
  root.classList.add("theme-switching");
  root.classList.toggle("dark", dark);
  localStorage.setItem("sti-theme", dark ? "dark" : "light");
  requestAnimationFrame(() => requestAnimationFrame(() => root.classList.remove("theme-switching")));
}

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [dark, setDark] = useState(() => document.documentElement.classList.contains("dark"));
  const toggle = useCallback(() => {
    setDark((d) => {
      applyTheme(!d);
      return !d;
    });
  }, []);
  return <ThemeContext.Provider value={{ dark, colors: dark ? DARK : LIGHT, toggle }}>{children}</ThemeContext.Provider>;
}

export const useTheme = () => useContext(ThemeContext);
export const useThemeColors = () => useContext(ThemeContext).colors;
