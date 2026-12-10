import { useEffect, useState } from "react";
import { Moon, Sun } from "lucide-react";

export function ThemeToggle() {
  const [dark, setDark] = useState(() => localStorage.getItem("sti-theme") === "dark");
  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    localStorage.setItem("sti-theme", dark ? "dark" : "light");
  }, [dark]);
  return (
    <button type="button" onClick={() => setDark((d) => !d)} className="btn-secondary-inst !p-2"
            aria-label="Toggle theme" title={dark ? "Light mode" : "Dark mode"}>
      {dark ? <Sun className="w-4 h-4 text-amber-400" /> : <Moon className="w-4 h-4" />}
    </button>
  );
}
