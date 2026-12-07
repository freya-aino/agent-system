# The frontend tests

Two tiers, because they answer different questions. Both are Playwright; the
project names are `mock` and `live`.

```sh
npx playwright install --with-deps chromium
npm run test:e2e          # the mocked tier; builds dist/ and serves it
npm run test:e2e:live     # the @live tier; needs a seeded S1 on 127.0.0.1:8080
```

Three facts about this environment, because each one cost an afternoon to find:

- **On NixOS the downloaded browser cannot run.** `playwright install` fetches a
  generically linked Chromium. Pass the one from the package manager instead, and
  the config uses it rather than searching for a browser:
  `nix shell nixpkgs#nodejs_22 nixpkgs#chromium --command bash -c 'PLAYWRIGHT_CHROMIUM_PATH=$(command -v chromium) npm run test:e2e'`.
- **`vite preview` inherits the dev proxy**, which is default-deny on a short list of
  dev-server paths and forwards everything else — `/assets` included — to S1 on
  8080. With no S1 running the bundle itself 500s and the page never mounts, so the
  preview server runs from `support/preview.config.js`, which declares no proxy.
  Nothing in the mocked tier should leave the browser.
- **The preview port belongs to the checkout, not to the repository.** It was 4173
  for everyone, and several worktrees of this repo are built and tested in parallel,
  so with `reuseExistingServer` on a run attached to whatever already held 4173 and
  skipped its own build — reporting on another worktree's `dist/`. One run read 75
  failures off that; another was lost to a preview left behind by an interrupted run.
  `support/preview-port.js` derives the port from the absolute path of the checkout
  (20000-29999, below the ephemeral floor), the same port for one worktree across
  runs. `PLAYWRIGHT_PREVIEW_PORT` pins one, and CI keeps 4173: one checkout per
  runner, and a reproducible command line there is worth more than isolation nothing
  needs. `strictPort` plus no reuse means a port already taken is a refusal to start
  that names it, never a green run against the wrong bundle. Print the port the way
  the suite computes it:
  `nix shell nixpkgs#nodejs_22 --command node -e 'import("./tests/support/preview-port.js").then(m => console.log(m.PREVIEW_ORIGIN))'`.

## The mocked tier is the bulk of the suite, and that is deliberate

Every test runs against the **built** bundle served by `vite preview`, not the dev
server, so the artifact under test is the one S1 serves from disk. The preview
server is never reused: reuse would skip the `npm run build` the tier's premise
rests on.

The rules in `SPEC.md` are mostly about what the service **refuses** and about what
is **absent**. Those are responses: a 403 naming the role it needs, a 429 that says
it is retryable, a gate with `result: null`, a member with no `n`, an `event:
lagged` frame. Intercepting the response is the only way to hand the UI one of those
on purpose, and a running system produces almost none of them on demand.

| Spec | What it holds the UI to |
|---|---|
| `refusal.spec.js` | Rules 3 and 5. For every mutation: the control was enabled before the click, the request was really sent, the refusal is rendered as the service wrote it, and a retry is offered only where the service said `retryable`. **Every row is an assertion**; the `renders` flag and its six `fixme`s are gone with `Fetch.svelte`. |
| `evidence.spec.js` | Rules 1 and 6. No figure without its `n`, a thin `n` marked, a gate with no result still a row, and a withheld value absent rather than `0`. |
| `idempotency.spec.js` | One key per intent, so a double click cannot act twice. |
| `feed.spec.js` | Unnamed frames are received, `lagged` is a boundary and not a gap, a reconnect resumes from the cursor, and the indicator tells a quiet system from a broken feed. |
| `projection.spec.js` | Rule 4. Every panel says it is a fold of the log and when it was read; every bounded window says it is a window. |
| `router.spec.js` | The URL is the saved query. A parameterised route reaches its own route and not a lookalike, a pasted query survives, an unmatched path says the link is bad, and back works. |
| `overview.spec.js` | The landing view. No mutation leaves it, every tile deep-links, one `/deployments` fetch feeds three panels, and an empty read is absent with a reason rather than a zero. |
| `campaigns.spec.js` | Every value figure with its `slices.n`, the baseline comparison absent with the reason nothing appends one, a trained policy never implied, a checkpoint that does not verify as a refusal rather than an absence, and the `unreadable` count on screen. |
| `audit.spec.js` | The URL is the saved query; the window says it is a window and the history carries the log head; `lagged` is a boundary row that stays until acknowledged; `ignored` is named; a filter the ring cannot evaluate points at the route that can. |
| `promotion-detail.spec.js` | The first of the four acts. Live and inbound evidence apart, each statistic with its `n`, a thin `n` marked in a channel that is not hue, `blocked_by` as the service worded it, who proposed it — and the proposer's own Approve still live and still sent. |
| `lineage.spec.js` | Rule 7 upward and downward. The lineage parent is not drawn like a recombination parent, the depth-1 read says it is depth 1, and a childless Unit is absent rather than zero. |
| `unit.spec.js` | Rule 2. No payload view for any role including admin, said rather than omitted, and every hash on the page links on. |
| `experiments.spec.js` | The fourth act. A run can be started from the interface **at all** — `POST /experiments` had no caller — and the four things that must precede the click: the reservation as `replicates × max_cost` rather than the field, the account's headroom with an unbounded dimension absent, whether a soft cap is already crossed, and the two hashes the run is reproducible from. Plus the half-success: an experiment that exists with its jobs refused. |
| `budgets.spec.js` | The three shapes `GET /budgets` has so that a view cannot lie: a cap dimension of `0` is unbounded and its headroom absent, an all-time account's `null` window is not the epoch, and an overrun is published as the overrun rather than clamped. And `settled`/`reserved`/`committed` as three claims, so money in flight does not read as money gone. |
| `safety.spec.js` | The third act. All four scopes reachable — only `global` was — with what is in flight inside the chosen scope as depth **and reserved cost**, a bundle scope absent with its reason rather than zero, the engagement history saying it is the latest per scope, and the release control live for an operator with the admin the service needs named beside it. Also the direction contract's clause as a rendering claim: an unmeasured scope is drawn outside the red/amber/green scale, not as a fourth colour on it. |

Fixtures in `fixtures/*.json` are **golden**: a Rust test generates them from the
service's own types and overwrites them. Any file still carrying a `_note` is a
stand-in waiting for that generator. Nothing here is hand-maintained, because a rich
hand-authored fake drifts from the service and then the tests pass against a shape
nobody serves.

Where the dev binary has nothing to serve — `promotions.json` is honestly empty,
because `--dev` runs no search — the one case the rule is about is composed in
`support/s1.js` out of the golden shape, in one place, so there is one thing to
delete when the generator can produce it. A seeded node does not settle this: the
loop runs, and the deterministic fake still proposes nothing (see the live tier
below), so the promotion queue is empty there too.

A test that records a rule the UI cannot satisfy yet is marked `test.fixme` with one
line naming what is missing. A failing expectation recorded is worth more than a test
quietly not written.

**One is left, and it is the only one.** `projection.spec.js` records that the
promotion queue does not say it is a page of a store: `READ_PAGE = 1000`, and
`Promotions.svelte` presents the queue as everything waiting.

Three came off the list with this change, and all three were the same cause —
`lib/Fetch.svelte`, the one place that knew when a load returned and did not pass the
moment to its slot:

- **The `code`, the status and `needs` of a refused mutation, and a retry on a
  retryable one.** Every control in `refusal.spec.js` hands its error to
  `components/Refusal.svelte` now, so all three assertions are made for every row.
  `Fetch.svelte`'s mutation outcome was one line of text with no control on it, which
  presented a 429 and a 403 identically.
- **The "a fold of the log, as of …" line on every panel.** `Operations.svelte` was
  the last view on `Fetch.svelte`; it is now Experiments, Budgets and Safety, each
  reading through `stores/resource.js` and rendering in `components/Panel.svelte`.
  `Fetch.svelte` is deleted, so no view can be in that position again.
- **`tokens.spec.js`'s exception list.** `views/Promotions.svelte` was excepted from
  the undefined-token sweep while a concurrent worktree ported it; the port landed,
  the list is empty, and the one sweep is the whole test.

Two reads have no golden file and cannot have one yet: `/lineages/{root}` and
`/units/{hash}` are served by the HTTP layer out of C4 rather than by
`Service::handle`, which is the entry the generator drives, so a golden body needs
the binary up against a store holding objects and genealogy edges — the same thing
the `@live` tier is waiting on. `support/s1.js` composes those two from the Rust
types, in one place, and says so.

## The live tier, and what it can actually assert

```sh
deploy/dev/seeded-s1.sh /var/tmp/agent-run --import-only
./target/release/agent-s1 --config /var/tmp/agent-run/s1.toml &
./target/release/agent-s1-telemetry-fixture /var/tmp/agent-run/s1.toml
npm run test:e2e:live
```

`agent-s1 --dev <dir>` sets `search: None`. A bare dev binary therefore has **no
population, no archive, no campaign, no promotion queue and no deployments**: the
search is off unless configured, because a generation spends real money. Pointed at
one, a live test could check that a view loads, that `/healthz` answers and that an
unauthenticated read is refused — and nothing else.

Three things had to exist before the tier could be more than that, and **all three
now do**:

1. A `fixture.toml` with a `[search]` section — `deploy/dev/seeded-s1.sh` renders
   one and starts the binary under it, so the loop runs and produces a population
   and an archive. It also renders the web root, so the node serves the interface
   rather than running headless. See `deploy/dev/README.md`.
2. A seed import — the same script imports `seeds/` first, so the archive fills from
   a known set rather than from whatever an evolutionary loop reached while the test
   clock ran.
3. A Rust fixture binary that posts signed telemetry —
   `agent-s1-telemetry-fixture`, a `[[bin]]` on `agent-s1` behind the `dev-fixture`
   feature so no ordinary build produces it. Members, the capacity series and live
   fitness are a projection of a `TelemetryEnvelope` and of nothing else
   (`crates/s1/src/readmodel.rs`), so no generation and no import makes one exist.

**Envelope signing stays in Rust.** It is never reimplemented in JS, not even for a
test: a second implementation of the signing rule is a second rule, and the moment
they disagree the test is the thing that is wrong. `envelope_id` is
`canon::hash(DomainTag::Manifest, …)` over the envelope without `sig` and without
`envelope_id`, the signature is an HMAC over `envelope::signing_bytes` of the same
view, and `obs/src/sink.rs` re-derives the id and refuses an envelope whose own id
does not match. The fixture binary signs; the tests post nothing.

The fixture takes the instance key, the bind address and the member hashes out of
the config the node was started on, so nothing is passed twice and allowed to
disagree. Its numbers are deterministic in the window index — which is why
the capacity test asserts `1620ms`, the sixth window's observed p99, rather than
only that a series rendered: a series that stopped folding after the first envelope
would pass the weaker assertion.

The four dev tokens are **literals**, not scraped from stdout:

```
dev-viewer-token
dev-operator-token
dev-approver-token
dev-admin-token
```

Which is also how a live run produces a refusal to look at: by holding a lower role
than the route's action requires. A viewer clicking **Drain everything** is refused
by `Principal::authorize` comparing `Role::Viewer` against
`Action::EngageKillSwitch`, and that is the one thing the mocked tier cannot
check — everywhere else a 403 says what the test's author wanted it to say. It also
leaves the node as it found it, because a refused mutation changed nothing.

**Every `goto` here uses the router table's own pattern**, leading slash and all:
`#/members`, `#/experiments`. `#swarms` and `#operations` worked only while the
shell sliced the hash and fell through a `?? views[0]`, so after the table was
adopted two of these tests navigated to `Unrouted` and asserted against a page that
was not the one they named.

**The tier is the only place one class of bug is visible.** The mocked tier answers
by URL pattern and never sends the request, so a path the real service would refuse
passes there. That is how `sha256%3A…` — `routes.js` percent-encodes the hash and
S1 matched the raw request target — went unseen until a live run, and why there is a
test taking a hash off the archive page and following it into the Unit and Lineage
views.

Three things to know before blaming a flake on the tier.

**It runs serially**, unlike the mocked tier. Six browsers against one dev node is
a load test: each holds an `/events/subscribe` connection open while the node runs
a generation every second with four run workers, and what that produced was four
tests timing out on pages that had in fact rendered. Serially the same six pass
with no retry in 1.4 minutes.

**The `live` timeout is 90s**, against the mocked tier's 20s, because a live read
waits on a fold the writer has not published yet and the views poll on a 15s floor.

**The node is slow while it is working**, and the tier is the first thing that
measured it. Loading the page took 36.9s in one serial run — the same run in which
two trivial assertions cost 2.4s — which is request latency, not rendering:
`Service` is behind one mutex and the writer tick holds it for a whole turn, so a
read queues behind whatever generation is running (`docs/roadmap.md`, "State"). The
tier's timeout accommodates that rather than hiding it.

The `GET /archive` figures first reported here — around 10s after a few minutes of
generations, 17s at generation 60 — are **reproduced**, and the way they were nearly
dismissed is worth keeping. Five consecutive reads against the compose node came
back at 7ms and the figure was recorded as unconfirmed on that basis. It is not a
steady cost, so a clean sample proves nothing: over 25 reads of the same node at
generation 2980 the median is **1ms**, the maximum **12.8s**, and **one call in 25**
is over a second. A read that arrives while the writer holds the mutex waits out the
whole turn; a read that arrives between turns is instant. Sampling in a tight loop
lands every call in the same gap.

So: the contention is confirmed and the latency is confirmed. Measure it as a
distribution over a node that is actually running a search, never as a handful of
calls in a row.

A caution for whoever extends the tier: a config with no `[[connections]]` block
starts cleanly and then fails a generation later, because nothing can dispatch and
every run is unscorable. The recipe writes the in-process fake connection, which
needs no credentials and reaches no network; a hand-written config is where this
goes wrong.

### What is still `fixme`, and why

- **A member's live fitness on screen.** The envelope is pushed and folded —
  `GET /deployments/{root}/members` answers it — but the client cannot reach that
  route: `lib/api/routes.js` percent-encodes the bundle hash into the path and S1
  matches the raw request target, so the colon arrives as `%3A` and the hash does
  not parse. `curl` with a literal colon answers 200 and with `%3A` answers 400
  `bad_request`. Every route carrying a hash in its path is affected. The live tier
  found this; the mocked tier cannot, because it intercepts by URL pattern and never
  sends the request.
- **Approving a promotion.** The seeded loop proposes nothing:
  `agent_optimizer::proposal::check` wants a candidate that clears the floor, sits
  on the front, is no worse than the incumbent and has been stable for three
  generations across three swarm variations, and sixty generations of the
  deterministic fake produced none. So the queue is empty and there is no Approve
  button. The refusal *rule* is covered by the kill-switch test; what is uncovered
  is the four-eyes path specifically.
