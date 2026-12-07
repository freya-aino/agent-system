// A preview server for the mocked tier, and nothing else.
//
// `vite preview` inherits `server.proxy` from the project config, and that proxy is
// default-deny on a short list of dev-server paths: everything else, `/assets`
// included, is forwarded to S1 on 8080. That is right for `npm run dev` and fatal
// here — with no S1 running, the built bundle itself 500s and the page never
// mounts. The mocked tier wants the opposite of a proxy: every request stays in the
// browser, where `page.route` can answer it.
//
// So this config declares no proxy at all. It builds nothing and transforms
// nothing; it serves `dist/` as S1 would serve it from disk, which is the whole
// point of testing the built bundle.
import { defineConfig } from 'vite'

import { PREVIEW_PORT } from './preview-port.js'

export default defineConfig({
  root: new URL('../../', import.meta.url).pathname,
  build: { outDir: 'dist' },
  preview: {
    host: '127.0.0.1',
    // Not 4173: parallel worktrees collided on it and tested each other's `dist/`
    // (see preview-port.js). `playwright.config.js` passes the same port on the
    // command line as well, so the two cannot disagree.
    port: PREVIEW_PORT,
    strictPort: true,
  },
})
