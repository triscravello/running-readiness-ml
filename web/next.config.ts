import path from "node:path";
import { fileURLToPath } from "node:url";
import type { NextConfig } from "next";

// Keep all tooling inside web/. The repository root holds data and model files.
const webRoot = path.dirname(fileURLToPath(import.meta.url));

const nextConfig: NextConfig = {
  turbopack: { root: webRoot },
  outputFileTracingRoot: webRoot,
  poweredByHeader: false,
  // Do not let `next dev` generate agent instruction files.
  agentRules: false,
};

export default nextConfig;
