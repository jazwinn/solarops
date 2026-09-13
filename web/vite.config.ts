import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The API runs separately (uvicorn or docker compose). In development the dev server
// proxies /api/* to it, so the browser makes same-origin calls and the backend needs
// no CORS configuration. Override the target with SOLAROPS_API_URL.
const apiTarget = process.env.SOLAROPS_API_URL ?? "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    strictPort: true,
    proxy: {
      "/api": {
        target: apiTarget,
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, ""),
      },
    },
  },
  preview: {
    port: 4173,
    proxy: {
      "/api": { target: apiTarget, changeOrigin: true, rewrite: (path) => path.replace(/^\/api/, "") },
    },
  },
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: ["./src/test-setup.ts"],
    css: false,
  },
});
