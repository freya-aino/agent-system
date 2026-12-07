// Two tiers, because they answer different questions.
//
// `mock` runs against the **built** bundle, not the dev server: the artifact under
// test is the one S1 serves from disk, so a rule that holds only under Vite's
// transform pipeline is not a rule this interface keeps. Every response is
// intercepted, which is how a refusal — a 403 a dev binary would never produce
// against a dev token — becomes something a test can assert on.
//
// `live` runs against a real S1 on 8080 and starts no server of its own, because
// a binary with a seeded fixture is CI's to bring up (see tests/README.md).
import { defineConfig } from '@playwright/test'

// `npx playwright install` downloads a generically linked Chromium, which NixOS
// cannot execute. Where the browser comes from the package manager instead, its
// path is passed in rather than guessed at: a config that searched for a browser
// would silently test a different one.
const executablePath = process.env.PLAYWRIGHT_CHROMIUM_PATH || undefined
const launchOptions = executablePath ? { executablePath } : {}

// The preview server belongs to the `mock` project, but Playwright reads
// `webServer` only at the top level, so the `live` script says it does not want one
// rather than the project declaring it. CI starts the binary the `live` tier reads;
// building a bundle it never loads would only slow that down.
const webServer = process.env.PLAYWRIGHT_NO_WEBSERVER
  ? undefined
  : {
      // The build is part of the test: `vite preview` serves `dist/`, and a stale
      // `dist/` would be a pass about a bundle nobody ships. The build uses the
      // project's own config; only the preview server is configured here, because
      // preview inherits the dev proxy and the mocked tier must not forward
      // anything (see tests/support/preview.config.js).
      command: 'npm run build && npx vite preview --config tests/support/preview.config.js',
      url: 'http://127.0.0.1:4173/',
      reuseExistingServer: !process.env.CI,
      timeout: 120_000,
    }

export default defineConfig({
  testDir: 'tests',
  webServer,
  // A test that needs more than this is waiting on something it should have
  // intercepted.
  timeout: 20_000,
  expect: { timeout: 5_000 },
  fullyParallel: true,
  forbidOnly: Boolean(process.env.CI),
  reporter: process.env.CI ? [['github'], ['html', { open: 'never' }]] : [['list']],
  projects: [
    {
      name: 'mock',
      // `@live` tests need the binary; they are the other project's.
      grepInvert: /@live/,
      use: {
        baseURL: 'http://127.0.0.1:4173',
        trace: 'retain-on-failure',
        launchOptions,
      },
    },
    {
      name: 'live',
      grep: /@live/,
      // One retry, and one only: against a real binary a read can race the
      // projection that answers it. A second retry would start hiding a flake
      // that is really a bug.
      retries: 1,
      // Longer than the mocked tier's 20s, because a live read waits on a fold
      // the writer has not published yet and the views poll on a 15s floor. An
      // interception can be instant; a projection cannot, and shortening this
      // would only move the wait into a failure message that named the browser.
      timeout: 40_000,
      use: {
        baseURL: 'http://127.0.0.1:8080',
        trace: 'retain-on-failure',
        launchOptions,
      },
    },
  ],
})
