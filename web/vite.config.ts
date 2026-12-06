import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// `base: "./"` keeps every asset path relative, so the same build works on
// GitHub Pages (served under /Quatron_Tokenizer/), behind server.py, or anywhere else.
export default defineConfig({
  base: "./",
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    // `python server.py` exposes the real Python/Rust tokenizer at /api.
    proxy: { "/api": "http://127.0.0.1:8765" },
  },
  build: {
    target: "es2022",
    chunkSizeWarningLimit: 1200,
  },
});
