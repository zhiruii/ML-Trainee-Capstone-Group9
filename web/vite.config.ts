import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// `vercel dev` serves /api locally; plain `vite` proxies it to the live deployment.
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": { target: "https://sti-volatility.vercel.app", changeOrigin: true } } },
});
