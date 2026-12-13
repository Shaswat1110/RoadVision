import { existsSync } from "node:fs";
import { defineConfig } from "@playwright/test";

const PORT = 8123;
const windows = process.platform === "win32";
const venv = windows ? "../.venv/Scripts/python.exe" : "../.venv/bin/python";
const python = process.env.PYTHON ?? (existsSync(venv) ? venv : "python");

/** Run `npm run build` first: the tests use the built app, served by the real API. */
export default defineConfig({
  testDir: "e2e",
  timeout: 60_000,
  // One server with one inference lock and one database, so parallel tests would only interfere.
  workers: 1,
  forbidOnly: true,
  use: {
    baseURL: `http://localhost:${PORT}`,
    // Edge ships with Windows, so nothing has to be downloaded there.
    channel: windows ? "msedge" : undefined,
    trace: "retain-on-failure",
  },
  projects: [
    { name: "desktop", use: { viewport: { width: 1440, height: 900 } } },
    {
      name: "mobile",
      testMatch: /pages\.spec/,
      use: { viewport: { width: 390, height: 844 }, hasTouch: true },
    },
  ],
  webServer: {
    command: `"${python}" e2e/serve_fixture.py ${PORT}`,
    url: `http://localhost:${PORT}/api/health/ready`,
    timeout: 300_000,
    reuseExistingServer: false,
    env: { PYTHONUNBUFFERED: "1", PYTHONUTF8: "1" },
  },
});
