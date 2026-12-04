# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Four roles, ordered so that a later role holds every earlier role's rights
(`crates/s1/src/auth.rs`): `viewer`, `operator`, `approver`, `admin`. They are an
**operations team** running a system that changes itself, not a single researcher.

The usage scene is confirmed: **a desk, a large monitor, watched for long stretches
while the loop runs.** The reader is settled and close, so density is an asset rather
than a cost. This is not a glanced-at on-call surface and not a wall display.

Three other principals exist in the system and are **not** users of this interface:
workers and plug-ins (short-lived service tokens bound to a shard and a job), and S2
instances (one registered public key, used only to sign telemetry, reaching exactly
one endpoint).

## Product Purpose

`agent-system` is a self-evolving agent framework. Agents are data: hash-addressed
`Unit`s, varied and selected by an evolutionary loop, placed into MAP-Elites archive
cells, proposed for promotion, gated, approved by a human, signed, and pulled by a
deployment service that never mutates.

This interface is the **decision surface over that system's append-only log**. It
exists to turn evidence into four acts, to make each hard to perform wrongly, and to
make it impossible to perform unattributably:

1. **Incorporate a candidate** (approver)
2. **Issue an allocation policy** (admin)
3. **Stop the system** (operator engages, admin releases)
4. **Spend money** (operator)

Success is an operator who can see the trade-offs the system is making **without
them being flattened into a score**.

## Positioning

The mechanism a neighbouring tool could not truthfully copy: **the log is the only
source of truth, and every number on every screen is a declared fold of it.** The
service is built so that read models are rebuildable projections, never authoritative
— so the interface can state what each figure is, how it was derived, and how stale
it is, rather than presenting a dashboard number as a fact.

Two consequences competitors generally invert:

- **Evidence travels with every figure.** A fitness number without its `n` is not
  rendered at all. A mean over three runs and a mean over three hundred are different
  claims.
- **Permissions are never guessed.** The interface does not hide a control by role;
  it sends the request and renders the service's refusal, because the refusal names
  the role it would need.

## Operating Context

- **Two services.** S1 evolves, archives, gates and serves this interface's API plus
  the static assets, on one port. S2 serves approved agents over MCP, A2A and an
  OpenAI-compatible HTTP surface, is headless, and has no admin API by design.
- **No inbound control path into a deployment.** Nothing here calls S2. Every action
  changes S1 state or produces a signed artefact a deployment *pulls*. S2 reaches S1
  on exactly one endpoint: `POST /telemetry`.
- **The transport is JSON over HTTP plus an SSE event feed**, bearer-token
  authenticated, with a uniform error body `{error:{code, detail, retryable}}` and an
  idempotency key required on every mutation.
- **`four_eyes` is on by default**, and self-approval is refused by comparing the
  decider against the proposal's provenance.
- The search is **off unless configured**, because a generation spends real money.

## Capabilities and Constraints

- **The archive is four-dimensional.** The default L2 descriptor is
  `num_nodes`(6 bins) × `cost_p50`(5) × `task_class_region`(8) ×
  `failure_mode_class`(8) = **1920 cells**. Bins are deliberately non-uniform:
  Fibonacci-ish for counts, logarithmic for cost, one class per bin for class axes.
  It cannot be drawn as a flat heatmap, and its cells are not rectangles of equal
  meaning.
- **Bounded windows everywhere**, each of which must be presented as a window and
  never as the history: 1000 events in the feed ring, 240 capacity samples, 8 elites
  of cell history, 1000 records per store page.
- **Production keeps no payloads and no traces.** There is nothing to show, for any
  role including admin. This is a fact about the system, not a permission.
- **Suppression is real.** Aggregates withhold rows under a k-anonymity floor;
  withheld rows are *absent*, not zero.
- **Known gaps the interface must not paper over**: the archive view is not rebuilt
  at start-up, because nothing persists the record a replay would need — so coverage
  is "since this writer started", not lifetime. `Projections::set_surface` has no
  caller outside a test, so the served-surface data is empty in every running S1. A
  campaign naming the `rl` method is refused at start-up because no trained policy is
  restored.

## Brand Commitments

**The house voice is binding.** The codebase, commit messages and docs share an
unmistakable register: declarative, plain, unhedged, and it explains its own
reasoning rather than asserting a rule. It names what went wrong and why rather than
summarising it away. Representative, all from the shipped source:

- "a figure with no n is not a measurement"
- "Twenty lines against a charting dependency."
- "A feed that quietly skipped events would make the one thing a dashboard is for —
  noticing — unreliable."
- "No bare numbers." / "No permission is guessed."

UI copy, labels, empty states and refusals inherit this register. Tightened where a
label cannot afford a sentence, but never replaced with conventional console
boilerplate — it is the product's strongest identity asset and it costs nothing to
keep.

Name: `agent-system`. No logo, no wordmark, no colour commitments exist.

**The visual direction is the category standard, chosen deliberately (2026-12-05).**
A direction round ran across seven grounded worlds and six dealt challengers; the
owner took the standing exit. Convention is therefore the commitment, executed at
full fidelity — no irony, no smuggled quirk, and no distinctive world layered over
a conventional skeleton.

**The craft bar is Grafana / Honeycomb / Datadog and Temporal / Prefect.** Both sets
are subject-adjacent rather than aspirational: the first for density, time-series,
units and windows, and for saying what a figure rests on; the second for a loop that
executes and leaves a history you inspect afterwards. "As good as the best thing in
this category" is the standard the build is audited against — not "distinctive".

This does not relax the seven rules in `web/SPEC.md`. The category's *defaults*
contradict two of them — a sequential colour ramp makes an unreached cell and a bad
one the same pixel (rule 6), and most dashboards will render a mean over one sample
without saying so (rule 1). Meeting the craft bar means solving both inside the
conventional idiom, which is ordinary good practice in this category rather than a
departure from it.

## Evidence on Hand

- **A real archive fixture**, generated from the running system's own spec rather
  than invented: `crates/archive/examples/fixture.rs` emits the true axes, bin edges,
  cell-key format and cell count. 620 of 1920 cells occupied (32.29% coverage), 127
  of them with `n < 20`, across 3 islands. Occupancy is a plausible fill and is
  labelled as the one invented part.
- **The spec**: `web/SPEC.md` — the four acts, seven rules as acceptance criteria,
  and the view inventory.
- **A running service**: `agent-s1 --dev <dir>` serves the full API with no external
  services and four fixed dev tokens, one per role.
- **Existing interface**: six Svelte views, zero runtime dependencies. Its charts
  (`Spark.svelte`, `Distribution.svelte`) encode the rules and are design-system
  seeds rather than legacy to discard.
- **Absences future work must not fabricate**: no customers, no benchmarks, no
  pricing, no testimonials, no deployment claims. The system has not been run against
  a real workload at scale.

## Product Principles

1. **The log is the truth; everything shown is a fold of it, and says so.**
2. **No figure without its evidence.** `n` travels with every number, thin samples
   are marked, and a figure that cannot carry its `n` is not shown.
3. **Absent, not zero.** An unoccupied cell, a withheld row, an unrun gate and an
   unmeasured member each render as absent with a reason. Zero is a measurement.
4. **Never guess a permission.** Send the request; render the refusal, which names
   what it needs.
5. **Always show why.** The controller's reason, the gate's blocker, the refusal's
   code. A number without its cause invites the opposite action half the time.

## Accessibility & Inclusion

No formal standard is required; this is an internal operations tool. Apply careful
defaults rather than letting a standard drive decisions — and note that one of them
is load-bearing here regardless: with 1920 cells, **occupancy and thin-`n` cannot be
distinguished by hue alone**, so they carry a redundant channel (value, shape or
texture). Keyboard reach and visible focus are expected of an operator tool used
all day; reduced-motion is respected wherever motion is used.
