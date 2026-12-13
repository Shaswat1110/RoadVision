import { cpSync } from "node:fs";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

const API = process.env.ROADVISION_API ?? "http://localhost:8000";

/** Ships Swagger UI with the build, so /api/docs works offline instead of loading a CDN. */
const swagger = {
  name: "copy-swagger-ui",
  closeBundle() {
    for (const file of ["swagger-ui-bundle.js", "swagger-ui.css"]) {
      cpSync(`node_modules/swagger-ui-dist/${file}`, `dist/assets/swagger/${file}`);
    }
  },
};

export default defineConfig({
  plugins: [react(), tailwindcss(), swagger],
  // The page and the API share one origin in development too, so no CORS rules are needed.
  server: { proxy: { "/api": API } },
  test: {
    environment: "jsdom",
    setupFiles: "./src/test/setup.ts",
    include: ["src/**/*.test.{ts,tsx}"],
  },
});
