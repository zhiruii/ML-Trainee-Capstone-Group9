import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// `vercel dev` serves /api locally; plain `vite` proxies it to the live deployment.
export default defineConfig({
  plugins: [react()],
  // Libraries change less often than our code, so keep them in their own long-cached chunks.
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (!id.includes("node_modules")) return undefined;
          if (/node_modules\/(react|react-dom|scheduler)\//.test(id)) return "react";
          if (/node_modules\/(recharts|d3-|victory-vendor|lodash|recharts-scale|react-smooth|decimal\.js)/.test(id)) return "charts";
          return "vendor";
        },
      },
    },
  },
  server: { proxy: { "/api": { target: "https://sti-volatility.vercel.app", changeOrigin: true } } },
});
