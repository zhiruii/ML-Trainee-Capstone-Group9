import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import { ThemeProvider } from "./theme";
import "./index.css";

// ?theme=dark|light overrides the saved choice (handy for sharing and screenshots).
const requested = new URLSearchParams(window.location.search).get("theme");
if (requested === "dark" || requested === "light") localStorage.setItem("sti-theme", requested);
if (localStorage.getItem("sti-theme") === "dark") document.documentElement.classList.add("dark");

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <ThemeProvider>
      <App />
    </ThemeProvider>
  </React.StrictMode>,
);
