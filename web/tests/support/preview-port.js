// The port the mocked tier's preview server binds, and the reason it is not 4173.
//
// `vite preview` served 4173 for every checkout, and several worktrees of this repo
// are built and tested in parallel. With `reuseExistingServer` on, a run attached
// to whatever was already on 4173 and skipped its own `npm run build`, so it
// reported on another worktree's `dist/`: one run read 75 failures off that before
// the cause was found, and another was lost to a preview server left behind by an
// interrupted run. A suite that can pass about a bundle it did not build is worse
// than a slow one.
//
// So the port is a property of the checkout. `PLAYWRIGHT_PREVIEW_PORT` wins where it
// is set, which is how an invocation pins one; in CI the default stays 4173, because
// there is one checkout per runner and a reproducible command line is worth more
// there than isolation nothing needs. Otherwise it is derived from the absolute path
// of this file: the same port for one worktree across runs — so a URL stays
// quotable while a suite is being debugged — and a different one for two worktrees.
//
// The range is 20000-29999: above the registered-service range in practice and below
// the ephemeral floor Linux allocates from (32768), so a derived port is not one the
// kernel may have handed to something else. `strictPort` in the preview config means
// a collision is a refusal to start rather than a server quietly on another port.

const DEFAULT_PORT = 4173
const RANGE_START = 20000
const RANGE_SIZE = 10000

// FNV-1a over the path, because this has to agree between two config files and a
// dependency for a hash would not be worth a line in `web/DEPS.md`.
function hash(text) {
  let h = 0x811c9dc5
  for (let i = 0; i < text.length; i += 1) {
    h ^= text.charCodeAt(i)
    h = Math.imul(h, 0x01000193) >>> 0
  }
  return h
}

export function previewPort() {
  const pinned = process.env.PLAYWRIGHT_PREVIEW_PORT
  if (pinned) {
    const port = Number(pinned)
    if (!Number.isInteger(port) || port < 1024 || port > 65535) {
      throw new Error(`PLAYWRIGHT_PREVIEW_PORT is not a usable port: ${pinned}`)
    }
    return port
  }
  if (process.env.CI) return DEFAULT_PORT
  return RANGE_START + (hash(new URL(import.meta.url).pathname) % RANGE_SIZE)
}

export const PREVIEW_PORT = previewPort()
export const PREVIEW_ORIGIN = `http://127.0.0.1:${PREVIEW_PORT}`
