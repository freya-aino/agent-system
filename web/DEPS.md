# Frontend dependencies

The rule from `docs/stack.md`: npm packages do **not** count against the 30-crate
Rust budget, are kept minimal, and are listed here with a reason. The same
discipline applies — a dependency is justified in one line or it is not added.

| # | Package | Version | Why |
|---|---------|---------|-----|
| 1 | `svelte` | 4.2.19 | The component model. Compiles to plain DOM updates with no runtime framework shipped, which is what keeps the built bundle small enough for S1 to serve from disk without a CDN. |
| 2 | `vite` | 5.4.11 | The build. One config, no plugin stack, and a dev server that proxies to S1 so the UI is developed against the real API rather than a mock. |
| 3 | `@sveltejs/vite-plugin-svelte` | 3.1.2 | Joins the two above. Not optional; not a separate decision. |
| 4 | `svelte-check` | 3.8.6 | Type and template checking in CI. Dev-only, never shipped. |
| 5 | `@playwright/test` | *pending* | The only way to check the rules this interface exists to enforce: that a refusal is *rendered* rather than guessed at, and that no figure appears without its `n`. Dev-only, never shipped. The exact version is filled in when it is installed — this row is the approval, not the install. |

**Runtime dependencies: none.** Every version is exact rather than a range, for the
same reason the Rust manifests pin: a build that resolves differently on another
machine is a different artifact. `package-lock.json` is committed, so CI installs
with `npm ci`.

## Reviewed 2026-12-04

The redesign (`SPEC.md`) needs charts the archive can actually be read from, and deep
links an operator can paste into an incident channel. Two of the exclusions below
were therefore reopened; the decision is that **a router and charting may be added
when one is needed**, and each lands here with its one-line justification like any
other. Runtime dependencies remain **zero** until then.

A charting dependency carries one non-negotiable condition: **it must not be able to
render a figure without its `n`** (`SPEC.md`, rule 1), and it must render a withheld
or unoccupied value as absent rather than as zero (rule 6). A library whose defaults
are the opposite of those — and most are: they will plot a mean over one sample and
draw a zero where a row was suppressed — buys less than it costs, because the work
becomes fighting its defaults. For reference, hand-built in the existing
`Spark`/`Distribution` lineage: an archive cell grid is ~80 lines, a lineage tree
~90, a histogram ~50, a series ~70.

## Deliberately absent

- **No component library.** The views here are tables, a diff and a few charts. A
  component library would be larger than the application.
- **No state-management library.** The API is the state; the UI holds a fetch result,
  a poll interval, and one event-feed store that every view derives from.
- **No generated API client.** `/openapi.json` is generated from S1's `routes()` and
  carries `x-role` and `x-mutating` — no schemas, no request bodies, no responses. A
  generator would emit path constants and `any`. The part worth having is a *test*:
  that every path the client calls appears in the document, and that every documented
  path no module calls is named in an explicit allow-list — which is how "served
  routes no view uses" becomes a CI failure instead of a known gap.
- **No `EventSource`.** It cannot send an `Authorization` header, and
  `/events/subscribe` is a read like any other and needs a token. The feed is read
  with `fetch` and a small frame parser, which also lets the client own its cursor —
  the service resumes from `?since=` and reads no `Last-Event-ID`.
- **No authentication library.** S1 issues the token; the UI holds it in
  `sessionStorage` and sends it as a bearer. There is nothing to decode client-side,
  because every permission decision is the server's.
