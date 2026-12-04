import { defineConfig } from 'vite'
import { svelte } from '@sveltejs/vite-plugin-svelte'

const S1 = 'http://127.0.0.1:8080'

// The paths the dev server itself owns. Everything else is the service's, so the
// proxy is default-deny on this short list rather than default-allow on an
// enumeration of API routes: the route table in `crates/s1/src/api.rs` grows with
// every milestone and a list here would silently fall behind it — which is exactly
// what happened, with `/lineages`, `/units` and `/telemetry` 404ing in dev as
// though the backend were broken. This list, by contrast, changes only when Vite
// changes. `/` is the app shell, and also the path the HMR websocket connects on,
// so it stays with the dev server; the router is hash-based, so `/` is the only
// document path there is and no deep link is swallowed by this.
const DEV_SERVER_PATHS = ['/src', '/@vite', '/@id', '/@fs', '/node_modules']

const PROXY_EVERYTHING_ELSE = `^(?!/$|(?:${DEV_SERVER_PATHS.join('|')})(?:/|$)).`

// The dev server proxies to S1 so the UI is developed against the real API. A mock
// would let the UI drift from the service, and the one thing this interface must
// never do is imply a permission the server would refuse.
export default defineConfig({
  plugins: [svelte()],
  build: {
    outDir: 'dist',
    // S1 serves these from disk; no hashed subdirectories to configure on the
    // server side.
    assetsDir: 'assets',
    sourcemap: true,
  },
  server: {
    port: 5173,
    proxy: {
      [PROXY_EVERYTHING_ELSE]: {
        target: S1,
        changeOrigin: true,
        // `/events/subscribe` is a long-lived `text/event-stream`: the response
        // never ends, so anything that waits for a whole body before forwarding it
        // holds every event until the connection drops, and the feed reads as
        // "connected, nothing happening" — the one failure a feed must not have.
        // Two settings keep it a stream. No timeout on either half of the hop,
        // because a stream that is idle for a minute is not a stalled request. And
        // the upstream request asks for an unencoded body, because a compressed
        // response is buffered until the compressor's window fills, which for an
        // event every few seconds is indistinguishable from a dead feed.
        timeout: 0,
        proxyTimeout: 0,
        configure: (proxy) => {
          proxy.on('proxyReq', (proxyReq) => {
            proxyReq.setHeader('accept-encoding', 'identity')
          })
        },
      },
    },
  },
})
