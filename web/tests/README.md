# The frontend tests

Two tiers, because they answer different questions. Both are Playwright; the
project names are `mock` and `live`.

```sh
npx playwright install --with-deps chromium
npm run test:e2e          # the mocked tier; builds dist/ and serves it
npm run test:e2e:live     # the @live tier; needs a seeded S1 on 127.0.0.1:8080
```

Two facts about this environment, because both cost an afternoon to find:

- **On NixOS the downloaded browser cannot run.** `playwright install` fetches a
  generically linked Chromium. Pass the one from the package manager instead, and
  the config uses it rather than searching for a browser:
  `nix shell nixpkgs#nodejs_22 nixpkgs#chromium --command bash -c 'PLAYWRIGHT_CHROMIUM_PATH=$(command -v chromium) npm run test:e2e'`.
- **`vite preview` inherits the dev proxy**, which is default-deny on a short list of
  dev-server paths and forwards everything else — `/assets` included — to S1 on
  8080. With no S1 running the bundle itself 500s and the page never mounts, so the
  preview server runs from `support/preview.config.js`, which declares no proxy.
  Nothing in the mocked tier should leave the browser.

## The mocked tier is the bulk of the suite, and that is deliberate

Every test runs against the **built** bundle (`vite preview` on 4173), not the dev
server, so the artifact under test is the one S1 serves from disk.

The rules in `SPEC.md` are mostly about what the service **refuses** and about what
is **absent**. Those are responses: a 403 naming the role it needs, a 429 that says
it is retryable, a gate with `result: null`, a member with no `n`, an `event:
lagged` frame. Intercepting the response is the only way to hand the UI one of those
on purpose, and a running system produces almost none of them on demand.

| Spec | What it holds the UI to |
|---|---|
| `refusal.spec.js` | Rules 3 and 5. For every mutation: the control was enabled before the click, the request was really sent, the refusal is rendered as the service wrote it, and a retry is offered only where the service said `retryable`. |
| `evidence.spec.js` | Rules 1 and 6. No figure without its `n`, a thin `n` marked, a gate with no result still a row, and a withheld value absent rather than `0`. |
| `idempotency.spec.js` | One key per intent, so a double click cannot act twice. |
| `feed.spec.js` | Unnamed frames are received, `lagged` is a boundary and not a gap, a reconnect resumes from the cursor, and the indicator tells a quiet system from a broken feed. |
| `projection.spec.js` | Rule 4. Every panel says it is a fold of the log and when it was read; every bounded window says it is a window. |
| `router.spec.js` | The URL is the saved query. A parameterised route reaches its own route and not a lookalike, a pasted query survives, an unmatched path says the link is bad, and back works. |
| `overview.spec.js` | The landing view. No mutation leaves it, every tile deep-links, one `/deployments` fetch feeds three panels, and an empty read is absent with a reason rather than a zero. |
| `campaigns.spec.js` | Every value figure with its `slices.n`, the baseline comparison absent with the reason nothing appends one, a trained policy never implied, a checkpoint that does not verify as a refusal rather than an absence, and the `unreadable` count on screen. |
| `audit.spec.js` | The URL is the saved query; the window says it is a window and the history carries the log head; `lagged` is a boundary row that stays until acknowledged; `ignored` is named; a filter the ring cannot evaluate points at the route that can. |

Fixtures in `fixtures/*.json` are **golden**: a Rust test generates them from the
service's own types and overwrites them. Any file still carrying a `_note` is a
stand-in waiting for that generator. Nothing here is hand-maintained, because a rich
hand-authored fake drifts from the service and then the tests pass against a shape
nobody serves.

Where the dev binary has nothing to serve — `promotions.json` is honestly empty,
because `--dev` runs no search — the one case the rule is about is composed in
`support/s1.js` out of the golden shape, in one place, so there is one thing to
delete when a seeded fixture binary exists.

A test that records a rule the UI cannot satisfy yet is marked `test.fixme` with one
line naming what is missing. A failing expectation recorded is worth more than a test
quietly not written. As of this writing that is: the `code`, status and `needs` of a
refused **mutation** (`Refusal.svelte` renders all three; no view passes a mutation's
error to it yet), a retry on a retryable mutation, and the "a fold of the log, as of
…" line on the six views still reading through `Fetch.svelte` — the only place that
knows when a load returned, and it does not pass the moment to its slot. Archive,
Overview, Campaigns and Audit read through `stores/resource.js` and
`components/Panel.svelte` instead, and are held to that line as passing tests rather
than recorded ones; the port off `Fetch.svelte` is what the rest are waiting on.

One recorded expectation came off that list: the live window now says it is a
1000-event window before it has fallen behind, which is the only moment saying so is
useful. It is a passing test in `projection.spec.js`.

## What the live tier needs, and why it is not here yet

`agent-s1 --dev <dir>` sets `search: None`. A bare dev binary therefore has **no
population, no archive, no campaign, no promotion queue and no deployments**: the
search is off unless configured, because a generation spends real money. Pointed at
one, a live test can check that a view loads, that `/healthz` answers and that an
unauthenticated read is refused — and nothing else. Every rule worth testing needs
state the dev binary does not have.

`live/smoke.spec.js` holds the tier as four `@live` tests, each `fixme` with the
reason it cannot run yet. The last of them is the one thing the mocked tier cannot
check: a refusal from the **real** authoriser rather than an intercepted 403.

Three things had to exist before the `@live` tier could be more than a smoke test.
**Two of them now do.**

1. ~~A `fixture.toml` with a `[search]` section~~ — `deploy/dev/seeded-s1.sh` renders
   one and starts the binary under it, so the loop runs and produces a population, an
   archive and proposals. See `deploy/dev/README.md`.
2. ~~A seed import~~ — the same script imports `seeds/` first, so the archive and the
   promotion queue fill from a known set rather than from whatever an evolutionary
   loop reached while the test clock ran.
3. **A Rust fixture binary that posts signed telemetry** to `POST /telemetry`, which
   is how members, capacity series and live fitness come to exist at all. **Still
   missing, and still the thing that blocks the tier.** Envelope signing stays in
   Rust: it needs `agent_core::canon::hash(DomainTag::Manifest, …)` plus an HMAC over
   `envelope::signing_bytes`, and `obs/src/sink.rs` checks that `envelope_id` equals
   its own hash, so a JS reimplementation would be a maintenance trap.

A caution for whoever wires the tier up: a config with no `[[connections]]` block
starts cleanly and then fails a generation later, because nothing can dispatch and
every run is unscorable. The script writes the in-process fake connection, which
needs no credentials and reaches no network; a hand-written config is where this
goes wrong.

**Envelope signing stays in Rust.** It is never reimplemented in JS, not even for a
test: a second implementation of the signing rule is a second rule, and the moment
they disagree the test is the thing that is wrong. The fixture binary signs; the
test posts nothing it did not get from the binary.

The four dev tokens are **literals**, not scraped from stdout:

```
dev-viewer-token
dev-operator-token
dev-approver-token
dev-admin-token
```

Which is also why a live run cannot produce a refusal to look at except by holding a
lower role than the route's action requires — useful, and far narrower than what the
mocked tier can ask for.
