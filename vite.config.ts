import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import path from "path";
import { defineConfig } from "vite";

export default defineConfig(() => {
  return {
    plugins: [react(), tailwindcss()],
    resolve: {
      alias: {
        "@": path.resolve(__dirname, "."),
      },
    },
    server: {
      port: 3000,
      host: "0.0.0.0",
      hmr: process.env.DISABLE_HMR !== "true",
      watch: process.env.DISABLE_HMR === "true" ? null : {},
      proxy: {
        "/upload": { target: "http://127.0.0.1:8001", changeOrigin: true },
        "/documents": { target: "http://127.0.0.1:8001", changeOrigin: true },
        "/ask": { target: "http://127.0.0.1:8001", changeOrigin: true },
      },
    },
  };
});
