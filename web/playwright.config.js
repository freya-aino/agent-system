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

import { PREVIEW_ORIGIN, PREVIEW_PORT } from './tests/support/preview-port.js'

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
      // The port is the checkout's, not 4173, because parallel worktrees collided
      // on it; `--port` passes it explicitly so the preview config and this file
      // cannot disagree about which one was meant (see tests/support/preview-port.js).
      command:
        'npm run build && npx vite preview --config tests/support/preview.config.js' +
        ` --port ${PREVIEW_PORT}`,
      url: `${PREVIEW_ORIGIN}/`,
      // Never reused, including locally. Reuse skips the `npm run build` in the
      // command above, so an already-running preview — another worktree's, or one
      // left behind by an interrupted run — turns this tier into a pass about a
      // bundle nobody built. With the port per checkout and `strictPort` in the
      // preview config, a leftover server is now a refusal to start that names the
      // port instead of a green run against the wrong `dist/`.
      reuseExistingServer: false,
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
        baseURL: PREVIEW_ORIGIN,
        trace: 'retain-on-failure',
        launchOptions,
      },
    },
    {
      name: 'live',
      grep: /@live/,
      // Serial, unlike the mocked tier. Six browsers against one dev node is a
      // load test: each holds an `/events/subscribe` connection open while the
      // node is also running a generation every second with four run workers, and
      // what that produced was four tests timing out on a page that had in fact
      // rendered. The mocked tier parallelises because every response there is
      // intercepted and nothing contends.
      fullyParallel: false,
      // One retry, and one only: against a real binary a read can race the
      // projection that answers it. A second retry would start hiding a flake
      // that is really a bug.
      retries: 1,
      // Four and a half times the mocked tier's 20s, and measured rather than
      // guessed: a live read waits on a fold the writer has not published yet, the
      // views poll on a 15s floor, and `Service` is behind one mutex the writer
      // tick holds for a whole turn, so a read queues behind a generation. The
      // slowest page load observed was 36.9s against a node three minutes old, in a
      // run where two trivial assertions cost 2.4s. `GET /archive` has since been
      // measured at a 12.8s maximum over 25 reads of a running node whose median is
      // 1ms, so a single read can spend most of this budget on its own (see
      // tests/README.md). An interception can be instant; a read serialised against
      // a generation cannot, and a shorter timeout would only move that into a
      // failure message that named the browser.
      timeout: 90_000,
      use: {
        baseURL: 'http://127.0.0.1:8080',
        trace: 'retain-on-failure',
        launchOptions,
      },
    },
  ],
})
