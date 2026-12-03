import { fileURLToPath } from "node:url";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

const webRoot = fileURLToPath(new URL(".", import.meta.url));

export default defineConfig({
  root: webRoot,
  plugins: [react()],
  resolve: { alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) } },
  // Inline PostCSS config stops Vite from searching parent directories for one.
  css: { postcss: {} },
  test: { include: ["src/**/*.test.{ts,tsx}"], environment: "node" },
});
