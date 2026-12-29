const path = require('path');
const { defineConfig } = require('@playwright/test');

const PORT = 8791;

module.exports = defineConfig({
  testDir: __dirname,
  fullyParallel: true,
  workers: process.env.CI ? 2 : 4,
  // three.js comes from a CDN, so one dropped request should not fail a run.
  retries: process.env.CI ? 1 : 0,
  forbidOnly: !!process.env.CI,
  timeout: 90_000,
  expect: { timeout: 30_000 },
  reporter: process.env.CI ? [['github'], ['list'], ['html', { open: 'never' }]] : 'list',
  use: {
    baseURL: `http://127.0.0.1:${PORT}/`,
    viewport: { width: 1280, height: 800 },
    screenshot: 'only-on-failure',
    launchOptions: {
      // Draw WebGL in software, so a machine without a GPU gives the same
      // result as one with a GPU.
      args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
    },
  },
  webServer: {
    command: `python3 -m http.server ${PORT} --bind 127.0.0.1`,
    cwd: path.join(__dirname, '..'),
    port: PORT,
    stdout: 'ignore',
    stderr: 'ignore',
  },
});
