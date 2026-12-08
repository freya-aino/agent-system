# Roadmap and build order

One list, replacing the earlier `17-roadmap.md` and `implementation-plan.md`. Rule throughout: **each milestone
ends green with tests, and produces something runnable.** Every crate depends on `contracts` and on `core`, and
on nothing else except where the component spec says so.

## Workspace
```
crates/
  contracts/      the types from crates/contracts/specs/ (serde types, canonical encoding trait)  — no deps
  core/           C0: canonical encoding + SHA-256, JSON-Schema subset + Subsumes, guard DSL, seeded RNG, stats
  library/        C1: primitives, Node, Agent, graph validate/compile, slot fit, standalone runner
  runtime/        C2: scheduler, limits, trace emission, Driver trait + process driver, provider client
  driver-fc/      the Firecracker driver (jailer, snapshot/restore, vsock), Linux only
  store/          C4: S3 (SigV4), Postgres log/leases/queue, local-disk backend for tests
  metrics/        C3: metric library, fitness records, paired comparison, Pareto, calibration, audit
  archive/        C5: MAP-Elites archive, pools, GraphIndex (Postgres CTEs) + VectorIndex (Qdrant, in-process fallback)
  optimizer/      C6: funnel, operators, selection, racing
  meta-optimizer/ C7: MCMC baseline first; GA/QD, RL later
  router/         C8: descriptor, priors, bandit, planner
  promotion/      C9: gates, approvals, export policy, bundle build and signing
  swarm/          C13: Swarm hosting, workload generator, simulated connectors
  obs/            C12: envelopes, scrubbing, drift, revocation feed, OTel export
  s1/             C10 binary: API, shard coordinator, workers, telemetry sink, serves web/ assets
  s2/             C11 binary: bundle pull, router serving, adapters (MCP, A2A), driver host
  seeds/          the seed set (several dedicated Agents) + importer
web/              Svelte + Vite dashboard (S1 only)
docker-compose.yml  the stack (S1, S2, Garage, Postgres, Qdrant); at the root so it needs no -f
Dockerfile          one image, two entrypoints: S1 and S2 share the workspace
deploy/compose/     the stack's own s1.toml and s2.toml, validated by a test
garage.toml         the compose Garage's configuration, mounted into the container
garage-init.sh      one-shot layout, bucket and development access key for that Garage
store-schema.sql    the store's DDL, embedded by the Postgres backend and applicable with psql
```

## State

Every milestone through **M8** is implemented and green **as a library of state
machines**. The gap that remains is that **the binaries do not fully compose it**.
The design in C10 is deliberate — the components are pure state machines over a
clock they are given, with the backends behind seams, which is what keeps the tests
free of a database (`crates/s1/src/lib.rs`) — and the work in progress is
constructing things behind those seams in `agent-s1`.

**The loop runs, and it is reproducible.** It used to be "verified by hand" with an
`s1.toml` nobody committed, which is the same as not verified: the `[search]`
section needs ten hashes out of `seeds/`, and two of the objects it names — the
Evaluation and the price table — carry no `kind` field, so finding them by eye was a
guess that happened to work. The recipe is committed now:

```text
deploy/dev/seeded-s1.sh <data-dir>
  → agent-seeds verify seeds
  → agent-seeds import seeds <data-dir>     33 objects put, 3 seeds committed
  → agent-seeds recipe seeds <data-dir>     writes <data-dir>/s1.toml
  → agent-s1 --config <data-dir>/s1.toml
```

`agent-seeds recipe` derives every hash from the set rather than being told it:
the seed Units and the Evaluation are read off the manifest, which names them, and
the Swarms, the price table and the gate policy are found by their verified domain
tag with the count checked — two candidates for one role is a refusal, not a choice
of the first. No absolute path, no credential, and the only provider is the
in-process deterministic fake, so a generation reaches no network and spends
nothing. The frontend's `@live` tier names "a `fixture.toml` with a `[search]`
section" and "a seed import" as two of its three missing prerequisites
(`web/tests/README.md`); this is both of them. The third, a Rust binary that posts
signed telemetry, is still absent.

**What one run demonstrated**, on the config the recipe writes, over 36
generations: the search ran, the archive held three cells, `unscored` and
`without_fitness` were both 0, and no candidate was refused from the archive. All
three elites were offspring rather than seeds — the loop replaced what it started
with. `GET /promotions` served one pending proposal, judged under the gate policy
the config names, blocked by exactly two things it should be blocked by: the
stability gate at 1 of the 3 generations the policy asks for, and 0 of 1 human
approvals of `cohort_admission`. That is the gate policy object earning its keep;
under a placeholder the proposal is refused before it is queued, because a
candidate's `gate_policy` must equal the one in force.

**What it does not demonstrate.** Nothing was promoted, and nothing could be: the
stability window had not closed and a human approval is required by design.
Coverage was 3 of 1920 cells, which is what 36 generations of four offspring over a
6×5×8×8 descriptor space comes to and is not a claim about search quality — the
three metrics are completion, cost and size, every seed completes, and no quality
metric exists to compare against because no hand-labelled corpus does. And the
three seeds are not three searchable lineages: only the assistant has Swarms,
because the research seed needs a live pinned connector and the document seed needs
documents.

That run was taken on a working tree that also carried concurrent, uncommitted
changes to C3's comparison and C5's view, so the archive numbers above are an
observation of this recipe's config and not a claim about either change.

**One failure mode, recorded because it is silent.** With no `[[connections]]` entry
the node still starts, and then every run is an `infra_error`: 180 unscored runs per
generation, no metric with a single sample, and every candidate refused from the
archive with "has no sample for … the metric this archive selects on", every one of
them reporting `incumbent none: the cell was empty`. Coverage never moves, through
as many generations as it is given. The recipe configures the fake connection the seeds' own model primitive
pins by name, which is why the run above has nothing unscored. A hand-written config
that omits the section gets a search that looks busy and measures nothing.

**The restart is the other part that matters:** a generation count and a member list
are **folded from the log**, not read from config and not carried in memory
(`crates/s1/tests/search_tick.rs`).

**A second silent failure mode, and it is the one that cost a session.**
`[search].budget_cost` is the cost ceiling for the **whole population**, and the
spend is folded back out of the log at start-up so a restart does not hand the
population its budget again. Once the two meet, `agent_optimizer::step` breaks out
of every offspring slot on `PopulationState::exhausted`: the generation varies
nothing, evaluates nothing, commits nothing and places nothing in the archive — for
ever. Until this was fixed the writer ran that empty generation anyway and appended
a `generation` event with three zeroes in it every tick, so a finished search was
indistinguishable from a dead one: the feed read `live`, the counter climbed, and
`GET /archive` served `occupied: 0`. On the compose stack it was reached at
generation 1013 with `cost: 5.011` against a configured `5.0`, and the only visible
symptom was an empty archive after a restart — which looked like the replay gap
below and was not. The writer now stops starting generations, says so once on
stderr, and publishes the figure as `search` on `GET /healthz`; the shell renders
it. The compose ceiling was `5` and is `500`, because the fake provider prices a run
at a fraction of a cent and five dollars is about a thousand generations.

### The archive replay fold

**The other cause of the empty archive, and the one that was real.** C5's
`rebuild::replay` reconstructs a view from the log, and its input is not an `Event`:
a placement needs the Unit's body *and* the `Evaluated` record its cell was decided
on. The log carried only the `evaluation` *hash* — which names the evaluation
**spec**, the same hash for every member of the population — and nothing stored the
record behind it. So `SearchSnapshot::rebuilt` was hardcoded `false`, a restarted
writer started from an empty view, and `GET /archive`'s coverage could only ever mean
"since this writer started". A restarted thousand-generation population and a search
that started a minute ago served the same body.

Two things close it, and neither puts a payload in the log.

- **The record is an object.** An `Evaluated` goes into the store under
  `DomainTag::Evaluation`, addressed by the hash of its own bytes. Its own tag, for
  the reason `Policy` has one: a `MetricDef`'s bytes and a measurement under that
  definition must not be readable as each other. The whole `Evaluated` and not the
  `FitnessRecord` with its samples in a blob, which is what `Evaluated`'s own doc
  suggested: a blob is expirable (`blob_expired` is a tombstone) and a paired
  dominance test cannot be recomputed from summary statistics, so an expiry would
  silently make a cell unreplayable.
- **The log says what the archive was shown.** `archive_recorded` is one event per
  archive commit — the `(unit, record)` pairs it applied, in the order it applied
  them, under the spec they were applied to. Not derivable from `elite_replaced`,
  which names only the cells that *changed* while a view is every entry ever
  registered; not derivable from `committed` either, because which members a
  generation had measured evidence for is not in the log, and a replay that guessed
  would disagree with `archive_commit` — the one thing `rebuild::apply` being the
  shared path exists to prevent. The event is appended even when nothing was shown,
  because it is also the generation boundary and dwell is counted in boundaries.

The ordering is the writer's: `persist_records` stores the record objects **before**
`archive_commit` runs, and a store failure skips the commit rather than dropping its
events — the view is already mutated by the time a draft exists, so dropping drafts
would leave the process holding cells the log cannot name.

**`rebuilt` means one thing and `rebuild` is the evidence for it.** The boolean
answers "is `coverage` lifetime coverage"; beside it, `rebuild.state` is `rebuilt`,
`partial` or `empty` with the counts behind it — `named`, `shown`, `missing`,
`refused`, `under_other_spec`, `through_seq`. A single flag had to stand for three
situations, and `partial` is the one that matters: a record the store cannot produce
is a placement this view does not make, and rounding that up to `rebuilt` would put a
coverage figure on a sheet the log contradicts. `under_other_spec` is what tells
"empty because the descriptor changed" from "empty because nothing has happened".

**An old log still opens.** A log written before this change names no record, so the
fold finds nothing, the archive starts empty, the start-up line says so and
`rebuild.state` is `empty` with `through_seq` proving the log was not. Refusing to
start over one would have been a migration nobody asked for. **Backfilling is not
done and does not fall out for free:** the records are gone — they were never
stored — and reconstructing them would mean re-evaluating every historical member
against the suite, which is spend, not a fold.

`crates/s1/tests/archive_replay.rs` is the claim: a writer takes cells over two
generations, is dropped, and is rebuilt from its own log alone with the same occupied
cells, the same elites and the same `since` — equality against the pre-restart
snapshot, not a coverage count that happens to agree.

### `[search]`'s two mandatory hashes, and what the set ships for them

`config_ref` and `gate_policy` are mandatory and the seed set used to ship neither,
so the only way past them was a placeholder. They are not the same kind of field and
the answers differ.

**`gate_policy` is dereferenced, so the set ships the object.** S1 fetches it from
the store at start-up; when the fetch fails it says so and falls back to C9's
`GatePolicy::default()` — a *different* policy with a different hash — so every
proposal naming the configured one is refused from then on. A placeholder there does
not postpone promotion, it disables it quietly. `agent-seeds` now ships
`GatePolicy::default()` as an object under the id C9's gates name it by, and the
recipe configures that id. Two encodings had to agree and only one combination does:
the store addresses by `sha256(object_bytes(tag, value))` and a policy's identity is
the digest of its content with `id` excluded under the `manifest` tag, so the stored
value is the `id`-less projection. `crates/seeds/src/recipe.rs` loads it back the way
S1's start-up does, so a wrong projection fails in that crate's tests rather than as
"nothing can be promoted" in a deployment's log.

**`config_ref` stays a placeholder, and the recipe says so in the file.** The field
is "the hashed Optimizer Unit configuring this population" and nothing dereferences
it: the settings a generation runs under are built in Rust by
`loops::search_settings`, from `offspring`, `budget_cost` and `gate_policy` plus
`OptimizerSettings::default()`. An object minted to fill the field would be a digest
asserting "this is the algorithm that ran" over content that holds almost none of it:
a false provenance record rather than a missing one, and worse than an obvious
placeholder because it would look checkable. So the recipe emits the recognisable
`sha256:0404…04`, names it as a placeholder in the emitted config, and prints why on
stderr every time. What would resolve it: an Optimizer Unit whose members carry
`OptimizerSettings` as hashed hyperparameters (`specs/unit.md`, "L4/L5
conventions") and a C6 reader that builds the settings *from* that Unit. That is
optimizer and S1 work, not seed work.

### The data directory is not an object root

`[store].root` is `<data-dir>/store`, not `<data-dir>`, and the layout is not a bug
to fix: one disk backend rooted at `R` holds objects under `R/objects/` and logs
under `R/log/`, a node opens two of them — objects at `<data-dir>/store` and the log
at `<data-dir>/log` — and that is exactly what `Config::dev` does and exactly what
`agent-seeds import` writes. What was wrong was that nothing said so, and the
failure was illegible: a node pointed at the data directory opens an *empty* object
space, starts cleanly, and then refuses every dereference with "object … is not
present in this zone", a long way from the mistake. Three things now close that gap.
`agent-seeds import` prints the two config lines its layout implies. It refuses a
directory that holds `objects/` at its top level, because that is a backend root
being passed where a data directory belongs. And `agent-seeds recipe` writes both
lines, so the choice is not made by hand at all.

**Closed so far:** S1 opens a real store and writes a real event log, and a restarted
service rebuilds its read models and its populations from it; it drives C6's
selection step under the shard's fence; **all six plug-in points are reachable from
the binary**, so a campaign runs and the archive takes cells; a candidate is
proposed, gated, served and decided, and the promotion queue is itself a fold of the
log; a trained RL policy survives a restart as a checkpoint object the log names;
the adoption rule runs on campaigns that happened; a seed set can be imported and is
runnable; the management UI builds, and its event feed now reaches a client and only
an admitted one; there is CI and a committed devenv.

**Still open:** selection evaluating inside the writer rather than through the queue
it now has, and a campaign step running every slice under one claim — the same
decision twice, and both are design decisions rather than refactors; `build_bundle`,
which needs a router seed no seed set ships;
M7's last boot blocker, which is an approval; Swarms for the research and document
seeds, and the quality metric that telling two search methods apart would need.

Recorded here rather than in a commit message nobody will find again, and stated as
the code is rather than as the design intends:

### What the running binaries can reach

| Component | Library | Reachable from a binary |
|---|---|---|
| C0 hashing, schemas, guard DSL | yes | yes |
| C1 Node/Agent/graph, runner | yes | S2 only — S1 declares `agent-library` and never imports it |
| C2 runtime, process driver, traces | yes | S2 only |
| driver-fc Firecracker | yes (54/55 tests run anywhere) | linked and checked at start-up; cannot boot without a vsock guest |
| C4 store: disk/S3/Postgres, log, leases, genealogy | yes | **yes** (S1; Postgres/S3 behind cargo features) |
| C3 metrics, paired statistics, calibration | yes | partly |
| C5 archive / MAP-Elites | yes | **yes** (`plugins::Archive`, `[search.archive]`); the view is folded from the log at start-up (`archive::replay_input`, `Loops::rebuild_archive`) and served by `GET /archive` |
| C6 optimizer: funnel, operators, racing | yes | **yes** (`s1::loops`) |
| C7 meta-optimizer: MCMC, QD, RL | yes | **yes** (`plugins::MetaOptimizer`, `[search.campaign]`); RL runs under a policy restored from the log, and is refused without one |
| C13 swarm | yes | **yes** (the evaluation environment) |
| C8 router | yes | yes |
| C9 promotion, gates, bundle signing | yes | **propose, gate, serve, approve** — all of it, folded from the log; a bundle build needs a router seed |
| C12 observability, scrubbing, drift | yes | **yes**, OTLP export included |
| C10 S1 service | yes | store, log, search and run workers |
| C11 S2 service | yes | yes |

### S1 persists, as of this work — what it took, and what is still missing

**Closed.** `agent-s1` now opens the store its config names (`s1::backends`),
appends every draft its handlers produce to C4's log under the store's own fence
(`s1::storelog`), and folds its read models from that log at start-up. The lease is
the real one — a compare-and-set on the control log that raises the epoch, which
`Store::append_batch` then verifies — rather than the in-process `MemoryLeases` the
binary used to construct, which could not fence anything because the epoch it
handed out was never shown to a log.

Four things this uncovered, each a defect rather than a missing feature:

- **`Backend` is not dyn-compatible** (RPITIT), so a run-time backend choice cannot
  be boxed. `store::backend::any` is the enum dispatch, composed through the
  existing `Split` so the variant count stays linear in the number of backends
  rather than quadratic in their pairs.
- **A shard id is also a log name.** C4's file-backed backends make it a path
  component restricted to `[A-Za-z0-9_.+-]`, and S1's `pop-1:0` convention appended
  happily to a memory log and was refused by every durable one. The dev shard is
  now `pop-1-0`. Nothing noticed while the binary appended to no log at all.
- **`control.backend = "sqlite"` named a store that does not exist.** There is no
  SQLite in this workspace and there never was; the value is now `disk`, which is
  what the dev profile actually runs.
- **The feed had two folds that disagreed.** `Service::appended` built a line from a
  *draft*, rendering the actor unprefixed and stamping the tick's clock, while
  `Line: From<&Event>` prefixes the actor and uses the event's own `ts` — so a
  restart changed the feed's contents. The writer now reads its own batch back and
  folds it through `Service::replay`, so there is one projection and it is the
  log's; `appended` is gone.

**Still open here:** the queue is still in process (`QueueBackend::{Redis,Sqs}` have
no code and `Queue` has no trait seam at all), the vector index is still the
in-process one, `AuthMode::Oidc` is unimplemented, and the idempotency ledger is
still an unbounded in-process map. `backends::unbindable` reports per *build* what a
binary can honour — so a build without `--features postgres` refuses a Postgres
config rather than starting and quietly being something else.

### The management interface could not see anything (M8d)

**Found while specifying the frontend redesign, and fixed.** The event feed was
built, tested, routed and documented, and had never reached a browser. Three
defects, each invisible from inside its own layer:

- **Every frame was named after its kind.** `feed::sse_frame` emitted
  `event: <kind>`, and `web/src/lib/api.js` read the stream with
  `EventSource.onmessage`, which fires only for an *unnamed* frame. So the
  dashboard's event strip received nothing for as long as it existed, and its
  emptiness was indistinguishable from a quiet system. The kind was already inside
  `data`; naming the frame after it also made the event name an open set, obliging
  every client to register one listener per kind from a registry that grows whenever
  a component emits a new one. Data frames are now unnamed, and `lagged` — a closed
  set of exactly one — stays named.
- **The stream was readable with no credential.** `serve` intercepted
  `Route::SubscribeEvents` before the dispatcher, because a handler that returns a
  body cannot hold a connection open — and then reached `stream_events` without
  calling `admit_read`, which the `/lineages` and `/units` interceptions beside it do
  call. The route is not public; `api::routes` gives it `Action::Read`. So the whole
  ring — every kind, subject, actor and `data` object in it — was served to anyone
  who could reach the port. Being served outside the dispatcher is a statement about
  who holds the socket, never about who may read. `service::tests` now pins all three
  outside-the-dispatcher routes as admitted.
- **No query string ever reached a handler.** `serve` built its path from
  `uri().path()`, which drops the query. `Route::parse` strips the query itself and
  `Service::handle` reads it back off the same string, so handlers are *designed* to
  be given the whole thing — and were given a path without one. Every filter in the
  event grammar was accepted and then ignored: `?kind=committed` answered with every
  kind, `?since=` never advanced, and the SSE stream resumed from zero whatever
  cursor a client sent. Nothing tested this above `filter_from_query`, because
  nothing tested `handle` with a query at all.

The first two are why the strip was empty; the third is why fixing them was not
enough on its own. A client must now carry a bearer token on the stream, so the UI
reads it with `fetch` and a frame parser rather than `EventSource`, which cannot set
a header — and owns its own cursor, since `request_cursor` reads `since` and has
never read the `Last-Event-ID` its doc comment claimed.

**Settled since, by cutting the view rather than the dead end's symptom.**
`Projections::set_surface` still has no caller outside a test and
`GET /deployments/{root}/functions` still answers `{"functions": []}` in every running
S1 — and it cannot answer anything else. A served surface may only be derived from a
bundle the system published: no running S1 holds one, because `Loops::build_bundle`
refuses every build for want of a router Unit and a default generalist that no seed
set ships, no route accepts a bundle, and S1 has no registry reader. The feed that
*does* fill `/deployments` is `POST /telemetry`, and a `TelemetryEnvelope` carries
`bundle`, `adapter` and `isolation_level` but no `FunctionDescriptor`. Four of
`ServedFunction`'s fields — `adapter`, `adapter_version`, `auth_mode`,
`quota_per_caller` — have no producer anywhere in the workspace, which is the same
fact from the other end. So the **Served surface** view is withdrawn (`web/SPEC.md`),
`set_surface` stays as the one place a manifest-derived surface lands, and
`readmodel.rs` carries an `#[ignore]`d test naming what would have to exist: a bundle
built through `promotion::build::build` and its manifest kept where the fold can read
it. Filling the view from a candidate Unit's own `functions`, or from config, would
advertise a surface the outside world cannot reach.

**Still open here:** the error body carries the role a refusal needs only inside
`detail` prose, and `code` is `unauthorized` for both 401 and 403, so a client
honouring "always show why" must read the status and the prose rather than a field.

### Identity and storage did not agree (C0/C4)

**Found while building the store-to-registry bridge, and fixed.** A store is
content-addressed by `sha256(bytes)`, while a Unit's or a Primitive's identity is
the tagged canonical hash of a *projection* that strips `labels`, `hash` and each
graph node's `label`. Those two are only the same byte string for one encoding, and
nothing in the workspace produced it:

- `Store::put` of a Unit's own serialised JSON lands the object under a hash **no
  component looks it up by**, so a later `get` by the compile hash fails.
- `Store::put_verified`'s doc claimed the paths "agree by construction". They agree
  only through `canon::object_bytes`, which did not exist.
- The stored bytes carry the domain-tag prefix, because the prefix is part of what
  the id hashes — so they are **not** parseable JSON, and no reader stripped it.
- The seed set's on-disk format strips that prefix to keep a file readable, which
  means **a seed file's bytes do not hash to the id in its own name**.
  `seeds::format::verify` never compared them — it recomputes the id from the
  parsed value — so the mismatch was invisible, and the importer's only `Sink` is
  in memory, so it was never exercised against a store.

`canon::object_bytes` and `canon::parse_object` are now the only correct producer
and reader, `hash_unit_value` shares their projection so the two cannot drift, and
`crates/core/src/canon.rs` pins the invariant directly. **Still open:** the seed
importer must convert to `object_bytes` at put time before it can load a seed set
into a store (see "The seed set cannot be loaded into a service").

### The evolution half, as of this work

**Closed: the service runs its own search.** The writer tick takes the shard's
lease, claims `WriterLoop::Selection` through `Coordinator::begin` (which is the
check and the claim in one step, so it cannot be bypassed), runs a generation,
stores the objects it minted **before** the events that name them, and appends
those events through the one path that appends. `Coordinator::may_run` now honours
its `WriterLoop` argument — it used to discard it, so the exclusion the enum exists
for was unimplemented — and `loops::replay_state` folds `committed`, `retired`,
`quarantined` and `generation` over the seed set, so a restarted writer resumes at
the generation the log reached instead of selecting over the seeds again
(`crates/s1/tests/search_tick.rs`). A `[search]` section is **off unless
configured**, because a generation spends real money, and a misconfigured one fails
the start rather than the first generation an hour later — verified by hand: the
binary exits 2 naming the object it could not find.

S1 drives C6: `s1::evaluate` implements C6's
`Evaluator` over C13's Swarms and C3's metrics, and `s1::loops` implements
`plugins::{Selection, Metrics}` and runs `step` under the shard's fence
(`crates/s1/tests/search.rs` runs a generation; `crates/s1/tests/evaluate.rs`
evaluates a candidate read entirely out of the store). `agent-archive`,
`agent-optimizer`, `agent-meta-optimizer` and `agent-swarm` are linked by a binary
for the first time.

How the pieces meet, since the seams are deliberately sync and the store is not:

- **The environment is a Swarm, and a Swarm is a Unit in the store.** C13 puts the
  workload dataset in the `workload` slot and the metric refs in `unit.metrics`, so
  `Environment::load` reads one hash and everything else follows. Nothing about the
  environment is invented by the service.
- **`s1::closure` is the store-to-registry bridge.** C6's `Evaluator`, C1's
  `compile` and C2's `Closure::load` all take a sync `Resolver` over objects already
  in memory; one async walk per candidate crosses that, and then nothing downstream
  touches the store.
- **A loop produces events, it does not append them.** C6 is given a `Recorder`,
  which collects; the writer appends what it collected under the fence. A loop that
  wrote would be a second writer, and would have to be async.
- **Minted objects are reported, not stored.** `Loops::new_objects` hands the
  caller the Units and Primitives a generation created so they can be `put` *before*
  the events that name them, because an event referencing an object the store does
  not hold is a dangling reference.
- **Objectives are each metric's own declared direction.** A metric that knew
  whether more of it was better and then had that overridden by a service would be
  two claims under one hash.

Two defects this uncovered:

- **`Draft` could not carry evidence.** C6 names the objects a decision rested on
  (`journal::Append.evidence`) and C4 stores them (`EventDraft.evidence`); S1 sat
  between the two with no field for it, so every approval and every selection would
  have been appended with its evidence dropped — making "why was this promoted" a
  search through payloads rather than a read. `Draft` now carries it end to end.
- **C13's `LocalHost` hard-coded `NoSecrets`**, so a hosted Swarm could only reach
  endpoints needing no credential. Any candidate pinned to a real authenticated
  provider failed at its first call. It now takes a resolver, with `NoSecrets` as
  the default so a simulation still says out loud that it has none.

**Still open here:**

- **Closed: `PromotionGate`.** `s1::promote` assembles C9's `Evidence` from what
  the service has — the candidate and its closure from the store, the inbound
  numbers from the evaluation cache, the zone-cleanliness facts computed where the
  closure is resolved — and runs the gates. Three things worth knowing about it:

  * **Absent evidence is `inconclusive`, never `fail`.** C9 is explicit that "a
    gate with too little evidence has not refused the candidate, it has not
    finished judging it", so a candidate nothing has served yet is not rejected.
    The verdict is the *weakest* of the required gates, so one inconclusive gate
    makes the judgement inconclusive rather than letting a candidate through on
    the gates that happened to have evidence.
  * **"Nothing to serve" is a real failure**, and a different answer. A bundle
    advertises functions, and C9 fails a candidate with none rather than passing it
    by default. Both verdicts are pinned by `crates/s1/tests/search_tick.rs`,
    because the distinction is the whole reason the verdict has three values.
  * **The observed p99 is read off the evidence's own distributions**, not computed
    from their means — a percentile of averages is a percentile of nothing a client
    experienced — and the worst window is taken rather than the average of them.

  Still missing from the evidence: the baseline's own numbers, the adversarial
  cohort, the router's evidence, and the live windows (those arrive by telemetry and
  belong to the sink, not to a population's loops). Each absent piece makes its
  gates inconclusive, which is why the verdict for a fresh candidate is
  inconclusive rather than a pass.

- **`BuildBundle` refuses, and the reason is not missing code.** C9's
  `BuildRequest` needs a **router Unit** and a default generalist for cold starts,
  and no seed set ships either. A bundle built without a router is a deployment with
  nothing to route with, so it names what is absent.
- **Closed: `plugins::{MetaOptimizer, Archive}` are reachable from the binary**, so
  a campaign runs and an archive commit places candidates — see "The archive and the
  campaign, as of this work".
- **Closed: `Promotions::enqueue` and `record_gate` have callers**, the queue is a
  fold of the log, and `GET /promotions` serves what the gates judged — see "The
  promotion loop, as of this work".
- **Closed: queued jobs run.** `s1::worker` claims a job, evaluates the unit over
  the environment's workload at the job's one seed, stores the Traces and reports a
  typed `JobResult`; the writer applies it and the outcome reaches the log. Four
  workers run as tasks in the binary, and results travel to the writer over a
  channel because only the lease holder appends — a remote worker would POST them,
  and `apply_result` deduplicates on `(job, attempt)` either way rather than
  trusting a sender. `crates/s1/tests/jobs.rs`, and verified by hand: `POST
  /experiments` queued 3 jobs, 4 workers ran them, the writer applied 3 results, the
  queue drained and `experiment_outcome` is in the log.
- **`POST /experiments` enqueued nothing.** It registered an experiment and queued
  no work, so the API accepted work nothing would ever do and `enqueue_job` had no
  caller outside the tests. It now queues `INITIAL_REPLICATES` (three — one run is
  not a measurement), and `Submission` carries `max_cost`: what a replicate may
  *spend* is the submitter's decision, where a Unit's `policy` caps what it may
  *consume*, so neither number is derived from the other.
- **Selection still evaluates *inside* the writer rather than dispatching to the
  queue**, and closing that is a design decision rather than a refactor. Both specs
  are explicit that it should: C10 has "run workers, stateless; claim jobs… return
  `Trace` plus the `Outcome`", and C6 says "evaluation fans out to stateless run
  workers; results return as Traces and are appended by the shard writer".
  Selection running in the writer is correct — C10 lists it among the loops that
  need single-writer semantics — but its *evaluations* should not.

  What makes it more than a refactor: C6's `step` takes a **synchronous**
  `&mut dyn Evaluator` and uses each result immediately to race, screen and select.
  Dispatching means splitting it into phases across ticks — propose and enqueue,
  then select once results arrive — which needs decisions nothing currently fixes:
  where a generation's partial results live between ticks, what happens when a
  replicate never returns, and how a budget slice spans a generation that is no
  longer one call. That is a change to a normative component with 62 tests, so it is
  recorded here rather than made unilaterally.
- One more defect this uncovered: the writer took the **store's** lease but
  `Coordinator::begin` checked the coordinator's own, which nothing had acquired —
  so a correctly configured search silently never ran a generation. The store's
  control log is the authority and `Coordinator::adopt` now mirrors it, leaving the
  coordinator with the one job a single process still needs: per-loop exclusion.
- `ServiceEvaluator::evaluate_node` returns `None` for every Node: the cheap stage
  needs a minimal-IO dataset per function group and C5 does not build them, so the
  funnel's cheapest gate is a `skip` rather than a screen.
- A suite's **constraints are empty**, so a quality floor cannot be expressed. A
  floor is a property of an experiment and there is nowhere to declare one yet.

### The genealogy was never written

**Found by serving `/lineages/{root}`, and fixed.** C6 records a `Link` per child —
"one `link(child, parents, Provenance, fence)` per child", which is how a lineage
exists at all — and `s1::loops` collected them from the `Recorder` and dropped
them. Only the *events* were persisted.

The consequence was invisible until the route existed to ask: every candidate the
search produced was its own lineage root with no ancestors, so no genealogy query
could have answered anything, and C5's subtree credit would have had nothing to
walk. `Loops::take_links` now reports the edges and the writer persists them —
after the objects, because C4 refuses a link for a child it does not hold, and
before the events, so nothing names a child whose lineage is not yet written.

A failure to link is reported and not fatal, because the edges can be rebuilt from
the `Provenance` the events cite. A missing *object* is different: that is a
dangling reference with nothing to rebuild from.

### No Trace could be stored (C0/C2)

**Found by running a job, and fixed.** C0's canonical encoder refuses an integer
above 2^53 — `hash.md` requires one to be a decimal string — and C2 derived a
span's seed as a full 64-bit SHA-256 digest. So `$.spans[0].seed` was unencodable
and **no Trace containing a span could be stored at all**, which is every Trace.

Nothing had noticed because nothing had ever stored an inbound Trace, even though
the design says one is "traced, scored, stored and available for resampling" and
`JobResult.traces` is specified as "Traces already `put` by the worker".
`s2::runtime` masked its own run seeds to 48 bits for exactly this reason — the same
rule, applied one call site at a time.

`rng::derive` now masks to `SEED_BITS` (48), so every derived seed is recordable by
construction rather than by each caller remembering. Its golden-value test changed
once, deliberately, and a new test pins the property that matters: every derived
seed canonically encodes.

### M8f's wiring, as of this work

**All three joins are wired.** `s1::wiring` held `priors_from_archive`, `react` and
`export`, each exercised only by its own inline tests.

- **Export** runs on the telemetry path, and there is now a sink to run it into:
  `s1::otel` POSTs OTLP to a collector named by an `[otel]` section. "Off" is still
  the absence of a sink rather than a flag. Buffered and **dropping** when the queue
  is full, loudly and counted — a collector being down must not fail an S2
  instance's ingest, and the store is the source of truth. `https` is *refused*
  rather than downgraded, because sending telemetry in clear over a link configured
  for TLS is the one failure here that matters.
- **Drift** is detected per envelope, keyed by the reporting instance and the model:
  a content-free span carries no connection name, which is correct — telemetry says
  nothing about how a deployment is wired — so the instance is the finest scope the
  evidence supports. A critical drift pauses and **recommends** nothing wider.
- **Archive priors** translate C5's elites into C8's observations. A descriptor cell
  and a task-class region are **different spaces**, so the mapping needs a region
  map fitted under an encoder; a population without one yields no priors, which is
  correct and is why C8 ships a cold-start generalist. A guessed mapping would be
  worse than none — the router would act on it at once.

### RL and the LLM proposer, as of this work

This file used to say these were "off by default… the design, not an omission".
That was wrong — they were off *and* had no path to being on — and both now have
one.

**`MethodRef::Rl` has an execution path.** `Campaign.method` was read exactly once,
to copy into a `campaign_started` event, so MCMC was the only method
`run_campaign` could run and the `Chooser` enum named a decision nothing made.
`campaign::Method` is the seam a method dispatches on — a method's whole influence
on a slice is the mix of operators it asks for — and `rl::Learned` implements it
from the policy's own probabilities, learning from each slice's `pareto_advance`.
Two deliberate refusals: a campaign naming `rl` **without** a trained policy is
refused rather than quietly running the bandit and reporting the result under a
method that did not produce it; and every other method *is* the bandit, which is
the design rather than a stub — MCMC, GA, QD, MCTS and GEPA differ in how they
propose, which is C6's operator set, not in how a slice's mix is weighted.

**There is a real proposer.** The only `Proposer` was `ScriptedProposer`, which
replays a fixed list, so `LlmProposed` was in no operator set. `s1::proposer`
asks a pinned model, using C6's own `render_prompt` so the vocabulary and rules
stay C6's. It lives in S1 because C6 holds no provider — "the runtime is a black
box" to it — which is the same reason the evaluator lives there. A malformed answer
is a **refused proposal**: prose, an empty edit list, or an edit outside the closed
vocabulary costs the arm one call and produces nothing, where guessing at an intent
would let a model edit a workflow in a way nobody wrote down.

Both gaps this section used to end on — the policy's `logits` living only in memory,
and `baseline::adopt` fed by literals rather than by campaigns — are closed in the
two sections that follow.

### The RL policy's memory, as of this work

**Closed: a trained policy survives a restart.** It used to live only in the
`Loops` that held it — `rl::Learned` learned from every slice's `pareto_advance`
and nothing ever wrote the weights anywhere, so a restart started the next
campaign uniform and threw away whatever the deployment had paid to learn.

The weights are now a **checkpoint object named by an event**, which is the shape
the rest of the service uses: `rl::Checkpoint` goes in through
`canon::object_bytes` and `put_verified` under its own domain tag (`policy`), and
an `rl_policy_checkpoint` event whose **subject is that object's hash** says which
checkpoint is current. A restart is therefore a fold: `s1::rl::restore` pages the
shard's log, keeps the last checkpoint it names, fetches those bytes, and
validates them. Nothing is read from config and nothing is carried across in
memory — `crates/s1/tests/rl_restart.rs` opens a second `Store` and a second
`StoreLog` over the same directory, so if the preference arrives it came off the
disk.

Both halves are needed and neither is enough. An object store has no order and no
fence, so *which* policy is current is a decision and a decision is an event,
appended by the lease holder under the shard's epoch like every other. And an
event cannot carry the weights: the table grows with the states the policy has
visited, events are immutable, so inlining it would put every intermediate copy of
the table in the log and make "the current policy" something a reader
reconstructs by replaying arithmetic rather than a hash it can fetch and verify.

Four things this uncovered, each a defect rather than a missing feature:

- **`campaign::method_for` consumed the policy.** A method that owns the policy
  drops it when the campaign ends — so even within one process, what a campaign
  learned was discarded the moment it finished. It now borrows, and `Method` is
  implemented for `&mut Learned`. This, not the absence of a store write, is why
  the logits were in memory: there was nothing left to write.
- **Serde runs no constructor.** `Policy::new` refuses no arms and a learning rate
  outside (0, 1], and a deserialised policy had been through none of it. A
  truncated logit row, a `NaN` weight, a `wins` above `campaigns` or a counter C0
  cannot encode would all have loaded silently and then chosen arms.
  `Checkpoint::validate` re-checks the invariants on the way in **and** out, and
  every failure is a refusal.
- **A checkpoint has to be encodable to exist.** C0 refuses an integer above 2^53,
  so a counter past it is a policy that cannot be stored at all. It is refused
  where the checkpoint is built rather than at the put, and a test pins the
  property for a long-trained policy with many visited states — the same property
  C0 pins for every derived seed.
- **Absent and corrupt are the same answer: refused.** A campaign naming `rl`
  without a trained policy is already refused rather than quietly running the
  bandit, and that refusal is only honest if loading cannot substitute a fresh
  uniform policy for the trained one. A log that names no checkpoint restores
  `None`, which `method_for` refuses; bytes that do not parse, do not validate, or
  re-encode to a different hash than the one that named them are an error. None of
  them is a zeroed policy.

A loop reports and the writer persists, as everywhere else: `Loops::take_checkpoint`
hands over the object the way `new_objects` hands over a generation's Units, and
the caller `put`s it **before** appending the event that names it — an event naming
a checkpoint the store does not hold would be a dangling reference, and the restart
that followed it would refuse the campaign it was told to run. Only a campaign that
actually ran under the policy checkpoints it, so an MCMC campaign writes no object
and no event saying nothing new.

**Closed: the policy the log names is a route.** `GET /rl` folds the shard's log for
the last `rl_policy_checkpoint`, fetches those bytes and re-derives the id against
the hash that named them, and serves the counters — arms, visited states, slices and
slices advancing, campaigns and campaigns won, and `Policy::adopted`. The weights
stay in the object; the question a reader asks is whether the policy has earned the
right to replace the bandit, and that is each figure beside the count it is out of.

The two refusals are the route's point rather than noise it smooths away. **No
checkpoint is `checkpoint: null`** with `checkpoint_absent` saying which absence it
is, never a zeroed policy — the `rl` refusal is only honest if nothing substitutes a
uniform policy for a trained one, a read route included. **A checkpoint that does
not verify is an error**: bytes the store does not hold, bytes that do not parse, a
policy that fails `validate`, or bytes that re-encode to another hash all come back
as the uniform refusal body. A log naming a policy whose bytes are not that policy is
a broken deployment, and serving it as "no policy yet" would hide it behind a state
that resolves on its own.

`restored` is a **separate field from `checkpoint`, and it is `false`** on every node
this binary runs: one field for "the log holds a trained policy" and one for "this
node runs under it", so nothing lets a reader infer the second from the first. The
paged fold `restore` did inline is now `rl::current`, shared with the route, so
"which checkpoint is current" has one definition rather than two that a page boundary
could separate.

**Still open: `rl` is not reachable from a binary**, and the reason is one missing
call rather than a missing feature. `[search.campaign]` now drives a campaign from
the tick, and `agent-s1 --config` with `method = "rl"` **refuses to start**, naming
why: `a campaign naming 'rl' needs a trained policy`. That refusal is honest and it
is also unconditional, because `rl::restore` and `Loops::with_policy` have no caller
in `crates/s1/src` — only in the tests. So `method_for` is always handed `None`.
What blocks the call is the `Features` the policy is consulted about: they are a
property of where the population stands now rather than of what was learned, and a
start-up that derived "how far from the lineage root" and "did the last evaluation
improve" from nothing would be inventing the state the policy keys on. That is a
decision, not a wiring task.

The write side is wired anyway, because the combination made it a trap:
`meta_optimizer_step` appends an `rl_policy_checkpoint` naming an object and the
binary's `persist_objects` never took it, so the first deployment to wire `restore`
would have appended an event naming an object nothing stored. `rl::put` is now
called where every other minted object is stored, before the events are queued.
It is **unexercised**: the only path that reaches it is an `rl` campaign, which is
the path above, so it is correct by the same rule as its neighbours rather than by a
test or a hand run. A campaign needs a method, a budget and a stop policy
nobody has written down, and a `Campaign` is also not yet an object a config can
name by hash. Restoring also needs the `Features` the policy is consulted about,
which are a property of where the population stands now rather than of what was
learned, so they are passed in: a start-up that derived "how far from the lineage
root" and "did the last evaluation improve" from nothing would be inventing the
state the policy keys on.

### The adoption rule, run on campaigns that happened

**Closed, and the answer is "not yet".** `baseline::adopt` had only ever been fed
hand-written `MethodResult` literals, because nothing could build one from a
campaign: there was no constructor at all. `baseline::result_of` is it — the spend
is what the slices actually cost, the value is the best candidate's own reward, the
seeds are the campaign's own — and `Loops::take_method_result` reports it, so the
comparison now runs on measured outcomes. `crates/s1/tests/campaign_baseline.rs`
runs ten campaigns, five pairs, each pair the *same* campaign spent by `rl` and by
`mcmc` over the same starting population, every evaluation a real run against the
testkit's Swarm.

Two things it establishes, and one of them is a limit:

- **The pairs are comparable.** C7 refuses a comparison whose two halves did not
  spend the same amount, and two methods given one campaign's budget do land within
  its 1% tolerance — because a slice stops on its budget rather than on a generation
  count. A pairing is on seeds, datasets and budget, and all three are the
  campaign's, which is why a pair shares a campaign id and differs only in `method`.
- **It cannot tell the two methods apart, and says so.** Every campaign's value is
  identical, because the only metric this environment ships is `completion_rate` —
  programmatic, payload-blind and *saturated*: every candidate finishes. So every
  pair is a tie, the sign test conditions on the decided pairs and there are none,
  and no method is adopted. That is a statement about the evidence rather than about
  the methods, and it is the same gap recorded under the seed set: telling two
  search methods apart needs a metric with spread, which means a quality metric,
  which needs a hand-labelled corpus to calibrate against. None exists.

**Still open here:** nothing persists a `MethodResult` or appends C7's
`baseline_result` event, so the five campaigns an adoption needs cannot yet
accumulate across restarts the way the policy now does — the comparison runs
inside one process or not at all. And `m5.rs`'s literals stay, because they are
what pins the arithmetic itself: a rule that can only be exercised on evidence
that happens to be decisive is a rule nobody has tested.

### M7, as of this work — three of four blockers closed

Coverage was never the problem: **54 of driver-fc's 55 tests run on any host**, and
the decision layer is thorough. What was missing was the things needed to boot.

**Closed:**

- **Nothing staged the kernel and rootfs into the jail.** `boot()` handed
  Firecracker the in-chroot paths `/srv/vmlinux` and `/srv/rootfs.ext4` and trusted
  something had put them there, while `jailer::chroot_files` and `required_paths`
  were called from no non-test code — so every live boot would have failed on a
  missing kernel. `FirecrackerDriver::stage_chroot` now builds the chroot before the
  jailer runs, hard-linking where it can and copying across filesystems, and
  `crates/driver-fc/tests/m7.rs` checks the jail holds exactly those two files.
- **`agent-driver-fc` was linked by no crate**, so S2 reported its *configured*
  isolation level while the process driver served every run — `microvm` in a config
  file was the one claim a reader could not verify. S2 now links it and **refuses to
  start** when the level is `microvm` and the host cannot provide it, naming what is
  missing. The config gained the image paths, because a deployment claiming microvm
  without saying what it would boot was claiming something nothing could check.
- **There was no rootfs build tooling.** `build-rootfs.sh` builds a bootable image,
  with what it does and does not install stated in the script.

**Still open, and it needs a decision:** there is **no guest program that speaks
vsock**. `agent-sandbox-host` speaks the sandbox protocol over stdin/stdout, and
inside a VM the host reaches the guest over `AF_VSOCK`. The protocol itself is
already transport-agnostic — `read_frame`/`write_frame` are generic over
`Read`/`Write` — so the guest loop would be reused as-is. What blocks it is that
`AF_VSOCK` needs a third-party crate (`libc` or `vsock`), and `docs/stack.md` says
adding one "needs a spec change; exceeding 30 needs owner approval first, never
silently". The budget has headroom (24 of 30), so this is an approval and not a
refusal — but it is the owner's to give.

Until then `build-rootfs.sh` produces an image whose init reports and halts, which
verifies the boot path, the jailer, the chroot staging and snapshot restore. The
vsock handshake stays unverified.

### The seed set, as of this work

**Closed: a seed set can be imported.** `agent-seeds import <dir> <store-dir>`
loads a verified set into a local-disk store, idempotently, and
`crates/seeds/tests/seeds.rs` imports the shipped set and reads every seed Unit
back out under the hash the manifest names. Verified by hand too: 21 objects put,
3 seeds committed, a second import a no-op.

What it took, and why it had never worked:

- **`Sink` was sync**, so the only thing that could satisfy it was `MemorySink` —
  the importer had never run against a store. It now returns boxed futures, like
  the writer's log seam, for the same reason.
- **The bytes were wrong.** `Sink::put` took raw bytes and the importer passed the
  object's *file* bytes, which are the canonical encoding with its domain-tag prefix
  stripped so a seed file is readable JSON. Those bytes hash to something that is
  not the id in the file's own name. `put` now takes the whole `Object` and converts
  with `canon::object_bytes` where the store is, and uses `put_verified` so the
  digest is checked a third time rather than assumed.
- **A commit is a fenced write.** Appending `committed` makes a seed a member of a
  population, so the importer takes the shard's lease like any other writer.

**Closed: the set is runnable.** It used to ship three Agents and nothing to
evaluate them in. It now also ships, as objects with their own hashes:

- a **Swarm** for the assistant seed — the level-3 environment, carrying the
  workload slot and the metric ref, so one hash fixes what "evaluated" means;
- a **workload** of four smoke tasks, inputs only;
- the **`completion_rate` metric definition**, which is programmatic and
  payload-blind: it asks whether a run finished, so it needs no labels and no judge.
  That is the only honest metric to ship — a *quality* metric needs a hand-labelled
  corpus to calibrate against, and none exists, so shipping one would be shipping a
  number nobody had earned;
- a **price table**, because C3 refuses a comparison spanning two and the table has
  to be a thing both sides name;
- the **starting `Evaluation`**, which until now was the hash of an inline blob the
  set never shipped — a dangling reference every `committed` event cited.

**Still open:** only the assistant seed has a Swarm. The research seed's retrieval
node needs a live pinned connector and the document seed needs documents; neither
can be evaluated offline without inventing a corpus, so shipping environments for
them would ship two nobody can run. The router, judge and comparator seeds named
under **Seeds** below are still absent, and the judge still cannot be calibrated.

### CI and the devenv, as of this work

**Closed.** `.github/workflows/ci.yml` runs `cargo fmt --check`, `cargo clippy`
and `cargo test --workspace` on every push, plus a job that brings up Postgres,
Garage and Qdrant and runs C4's `--ignored` tests against them, plus the SPA build.
`devenv.nix` supplies the toolchain `rust-toolchain.toml` pins (verified: 1.98.1),
node for the UI and `psql`; `AGENT_DEVENV_MICROVM=1` adds `firecracker` and
`mkfs.ext4` for M7, kept opt-in because that build is often uncached and nothing
before M7 needs it. `web/package-lock.json` is committed, so `npm ci` works.

Before this there was no `.github/`, no `devenv.nix` and no lockfile, while
`stack.md` named devenv as the toolchain source and this file said the scrubber
corpus "gates every release". Nothing gated anything.

### The SPA, as of this work

**It had never compiled.** This file used to say the UI was merely "unbuilt in CI";
in fact `npm run build` failed, because `Allocation.svelte` bound an `<input>` to a
variable declared with `{@const}`, which Svelte refuses. No amount of running the
build would have produced `web/dist`, so S1's "the web interface is not built" page
was the only page the service could ever have served.

Fixed, along with the two defects behind it: the view now binds to the module-level
draft, falls back to `CapacityPolicy`'s own defaults when no policy has been issued
(it previously threw on `capacity.slo.target_p99` for every fresh deployment), and
deep-copies `capacity` so editing the SLO target no longer mutates the polled read
model and lose the edit on the next poll. `npm run check` is also clean now — eight
type errors across `api.js`, `Distribution.svelte` and `Spark.svelte`, including
three properties stapled onto a bare `Error` that are now an `ApiError` class.

**Still open:** `GET /promotions` omits `effect` and `blocked_by`, so the Promotions
view's effect panel and "blocked by" line still cannot render; the Approve/Reject
buttons still surface a 503 with a retry that cannot succeed; nine served routes no
view uses, `POST /experiments` among them, so the UI cannot submit an experiment;
and there are no tests in `web/`.

### The archive and the campaign, as of this work

**Closed: candidates are placed in the archive, and a campaign runs.** The last two
plug-in points had implementations and no way to reach them — `Loops::with_archive`
and `Loops::with_campaign` had no callers and no config section named either — so
"two of the six plug-in points, so no campaign and no archive commit" was true of a
running binary even though the trait impls were there to read. Verified by hand on
the shipped seed set, with the disk store and the disk log:

```text
agent-s1 --config s1.toml      archive sha256:8af7e688… over 1920 cell(s) of descriptor space
                               search ready for population pop-1 over 3 swarm variation(s)
                               stored 2 new object(s) … linked 2 child(ren)
                               the archive took 2 cell(s) this turn
                               appended 11 event(s) to pop-1-0, head 11
<with [search.campaign]>       campaign sha256:5a5a… under Mcmc, budget 0.05
                               C7 drives C6 for pop-1: the writer runs campaign
                               slices, not bare generations
                               appended 27 event(s) to pop-1-0, head 27
```

The log of the second run holds `campaign_started` 7, `campaign_stopped` 7,
`generation` 25, `committed` 18, `elite_replaced` 3 — the decisions and the work
they caused, in one shard's log, appended by the one path that appends.

**What the archive commit took.** Three things were wrong, and none of them was
missing code:

- **Registration places nothing.** `View::register` puts a Unit in a cell as
  `unscored`, and an unscored entry can never hold one. The commit called it and
  stopped, so C5's dominance test — statistical, at the spec's margin, after a
  minimum dwell — never ran and **nothing ever became an elite**. The commit now
  goes through C5's own `rebuild::apply`, which is the path a replay takes: live
  registration and replay through one function is the only way the two can be
  guaranteed to agree.
- **The event was not C5's.** It appended `elite_replaced` carrying an
  `ArchiveEntry` — a kind the store knows under a payload it does not — and filed
  it under the Unit rather than under the archive, which is the field `events.md`
  indexes that kind by. A reader asking "what happened in this archive" would have
  found nothing. The events are now the ones C5 returns, and `archive::draft_of`
  files each under its own indexed field, refusing a kind whose subject is a *name*
  rather than a hash (a pool is named) instead of inventing one.
- **The metric is the suite's.** C5 never picks one; neither does this. It is the
  suite's declared quality floor, and the environment's quality metric where the
  suite declares none — the same number the non-inferiority gate judges on, so a
  cell and a promotion are decided on one metric rather than two.

`[search.archive]` names the hashed `ArchiveSpec` the store holds, or nothing, in
which case C5's `default_spec` for the population's level is used — whose id is
still the hash of its content, so neither path lets the service invent a
descriptor. Islands are one per seed lineage, derived from `seeds` rather than
configured beside it and then disagreeing with it. The commit is its own
single-writer claim (`WriterLoop::ArchiveCommit`), and it runs after the minted
objects are stored and after the events that commit them are queued, so an
`elite_replaced` never names a Unit a reader cannot resolve.

**What the campaign took.** `meta_optimizer_step` called `run_campaign`, which runs
C6's bandit for **every** method including `rl` — the one way a campaign can report
a result under a method that did not produce it, and exactly what `method_for`
exists to refuse. It now dispatches through `run_campaign_with(method_for(..))`, with the
policy restored from the log borrowed into the method — so `rl` runs under what it
learned, and a campaign naming `rl` with no checkpoint behind it is refused by name
rather than quietly served by the bandit. It also cut the plan to a constant three-slice window while the
stop test applied the campaign's own `plateau.window`, so a plan watched for a
plateau over a different number of slices than the policy tested for.

`[search.campaign]` declares only what the search does not already pin — the goal,
the L5 Meta-Optimizer Unit, the method and the budget. The rest is derived: the
price table is the search's, because a campaign is the unit of comparison and C3
refuses one spanning two tables; the optimizer template is `config_ref`, which *is*
the L4 Unit the population runs under; the populations are this node's one, because
a campaign spanning several needs each one's writer and one writer holds one fence.
A zero budget is refused rather than run unbounded — C7 reads a zero limit as no
limit, so the hard stop that exists for when the value model is wrong about itself
would never fire. The campaign's id is **declared, not derived**: a campaign is not
a stored object in this workspace (there is no `DomainTag` for one, so nothing can
content-address it), and an id minted at start-up would make two runs of the same
campaign impossible to correlate in the log.

The writer tick is now one `search_turn` for both paths, because a campaign's
slices *are* generations and what happens after them must not differ. Which loop
runs is chosen there rather than claimed twice: `Coordinator::begin` excludes a
loop from a second copy of itself, not from the loop that drives it, so a selection
running beside a campaign step would be two selections over one population.

**Still open here:**

- **Closed: the archive is a projection, and it is rebuilt.** See *The archive
  replay fold* in the State section above. What is left of it is backfilling —
  a log written before `archive_recorded` names no record, so the generations it
  holds cannot be replayed and a restart over one starts empty and says so.
- **An archive that holds nothing does not say why.** Since C6's funnel refuses a
  candidate that measured nothing, selection never commits it and the archive is
  never offered it, so a broken environment now reads `held: 0, unscored: []` — the
  same view as a population that has not run a generation yet. The reason is in the
  log, as `experiment_outcome` with `infra_error` and its unscored counts, and in
  `/healthz`'s `search`; it is not in the archive view, which "absent, not zero"
  says it should be. What that needs is the view carrying the generation's refused
  candidates and their reason, which it has no field for.
- **`archive_view` has no route.** It is implemented and tested as the read it is,
  and no HTTP handler serves it, so the dashboard still cannot show coverage or the
  occupied cells.

**Closed: the campaign is a route, and it is a fold of the log.** `GET /campaigns`
and `GET /campaigns/{id}` serve two claims, kept apart because they are not the
same claim. `campaign::fold` is the history — every `campaign_started`,
`campaign_stopped`, slice and `baseline_result` this shard's log holds, folded
through `Service::replay`, which is the one call the start-up page fold and the
writer's read-back of its own batch both go through. So a campaign survives a
restart, and `rebuilt` is `true` here where the archive's is `false`. And
`campaign_running`, published by the writer tick, is the campaign this node drives
now: the `Campaign` and the policy it runs under live in the `Loops` inside that
task, and a synchronous read that locked them would contend with the campaign step
for the lock a slice needs — the same seam as `search_snapshot` and
`search_status`.

Two things the fold had to get right to be worth having. A **slice rides on the
`generation` kind** (C7's `MetaEvent::SliceRun` is a fact about a campaign and
`generation` is the kind indexed by population), and the only field that tells it
from C6's own generation is `value`, which `GenerationEvent` has none of — a fold
that counted every `generation` would report a bare search's generations as a
campaign's spend. And `budget_exhausted` is folded **only in the campaign scope**:
the writer appends the same kind for a refused job reservation, whose `ref` is a
ledger account's name, and folding that in would mint a campaign out of a budget
refusal.

`method = "rl"` is still refused at start-up, so the running snapshot carries
`policy_absent` beside its method: a reader must not take `method: "mcmc"` beside
an absent policy as a method this deployment chose over `rl`.
- **A campaign step runs the whole campaign in one claim** — every slice, every
  generation — holding the service lock for the duration. Splitting it across ticks
  is the same decision already recorded for dispatching selection's evaluations to
  the queue, and it is not a refactor.
- **`with_regions` still has no caller**, so `router_priors` yields nothing: a
  descriptor cell and a task-class region are different spaces, and nothing fits
  the map between them. That is the state the "Archive priors" note already
  describes, now reachable from a running binary rather than only from a test.
- **Observed in the hand run, and not in these seams:** a generation occasionally
  produces a genealogy edge whose child *is* its parent, and C4 refuses it —
  `a generation's genealogy could not be written: parent sha256:69c67ee5… of
  sha256:69c67ee5… is not present`. It is reported and not fatal, as a link failure
  is, but it means an operator that returned an identical Unit was recorded as its
  own ancestor's child. Whether C6 should emit that edge at all is C6's call.

### Budget spent on nothing, and a log that said it 3,331 times

The two decisions the archive-placement investigation left open, settled.

**A record with no sample is not an evaluation.** C6's funnel reported
`FunnelResult::Evaluated` for a candidate whose record carried no sample for any
metric the suite names: budget spent, a record stored, `metrics` empty, and the
caller told the candidate had been evaluated. `Evaluated::samples` returns
`Some(&[])` rather than `None` for a metric no trace could be scored for — the
present-but-empty vector C3's `NoSamples` guard was taught to catch and C5's
`Unmeasured` refusal fires on — so the funnel never looked. Stage 3 now returns a
typed failure, with the kind read off the unscored reasons rather than off the shape
of the record: `infra_error` when every reason is one that says nothing about the
candidate (`infra_error`, `preempted`, or no trace at all), `run_error` when any of
them does. The reason the budget bought nothing travels on the outcome's own
`result` — `unscored.n` with its reason histogram and an `na` verdict per metric —
and the `funnel_stage` records `fail` with `threshold: 1` against `observed: 0`,
which is the one sample the stage needs and the none it got. `Unscorable::reason` is
lossy, so `metrics::reason_counts_against_candidate` inverts it beside the mapping
rather than as a string match in C6.

Two consequences, both deliberate. C6's bandit no longer counts an `infra_error`
against the operator arm that happened to be chosen while the environment was down —
`OutcomeKind::counts_against_fitness` is the same test C3 uses, and charging the arm
would retire operators for a reason that has nothing to do with variation. And the
guard that stood in stage 3 before this was **dead**: it read
`unscored.reason["limit_exhausted"]`, a key `metrics::extract::Unscorable::reason`
never emits (it emits `no_verdict`, `no_sample`, `judge_unparsed`, `preempted` and
`infra_error`), so a limit-exhausted run arrives as `no_verdict`. It is gone, which
means **the funnel no longer produces `OutcomeKind::LimitExhausted` at all** and
`step`'s quarantine-after-three-breaches is unreachable until a limit breach has an
unscorable reason of its own. It was unreachable before too; it is now visibly so.

**One cause, one line.** `archive_commit`'s refusal already named both records, which
fixed what a line said and not how many there were: the decision is per candidate, so
a population whose descriptors are all outside the spec's space, or one evaluated
while the environment was down, still put one line per candidate per generation on
stderr. Refusals are now grouped by `(cell, incumbent, cause)`, where the cause is
the whole refusal with the candidate's own hash substituted out — not a summary of
it, because C5's `Unmeasured` leads with the challenger's hash and ends with that
candidate's unscored counts, so grouping on the message as it stands groups nothing
while grouping on the error's variant would drop the metric and the detail. What
collapses is therefore exactly the lines that were identical. Nothing is dropped: the
line carries the count and then every candidate in the group, because a candidate an
operator cannot name is one they cannot look up.

### Incorporating a candidate, as of this work

**Closed: the first of `web/SPEC.md`'s four acts has a page, and the evidence the
act requires is on it before the click.** `GET /promotions/{id}` was served and
`getPromotion` was written and no view called either, so approve and reject were
clicked **from the queue** — a row holding three gate counts and a "blocked by"
line. Everything the spec names as a precondition for that click lives on the detail
route and not on the list: one row per gate the change class requires including the
ones nothing has run, each statistic with its `n`, live and inbound evidence kept
apart, and who proposed it. `views/PromotionDetail.svelte` reads it; the queue is
triage now and mutates nothing.

`Service::promotion` served `four_eyes` **without the record it is compared
against**. `approval::check` refuses an approval whose actor appears in the
proposal's `Provenance`, so an approver could read "four eyes: on", click, and learn
from the refusal that they were the proposer. The route now serves `provenance`,
`baseline`, `exposure`, `created`, `functions` and `build_requested` alongside it.
The comparison stays the service's: the page annotates from `/me` and the provenance,
and both controls are sent whatever role the session holds — rule 3 forbids guessing
a permission, and the refusal names what it would need.

**Rule 7 was false for every hash in the application.** `/lineages/{root}` and
`/units/{hash}` were served, `getLineage` and `getUnit` were written, and nothing
called either, so a candidate on the queue, an archive cell's elite and a gate's
evidence all ended at a ten-character prefix. `views/Lineage.svelte` and
`views/Unit.svelte` close that, and three of `Unrouted.svelte`'s cases go away with
them.

Two decisions rather than discoveries, both for the operator reading these pages:

- **The downward read stays at depth 1.** `lineage_of` passes
  `store.children(zone, &id, 1)`. A deeper tree means widening that argument or
  walking it in the client, and both are unbounded — the subtree of an early seed is
  most of the population, the route has no page size, and a client-side walk is one
  authenticated request per node from a surface someone leaves open at a desk. So the
  bound is kept, it is stated as a bound, and every child links to its own lineage.
  A paged descendants route would settle it; a larger number would not.
- **A primitive's `body` is not rendered.** It is the declaration the hash covers
  rather than run data, so rule 2 does not reach it — and a free-form object dumped
  into an operations surface is the payload view by shape. The page says so and links
  the `body_schema`. A reader for one primitive kind would settle it.

**Still open:** there is no golden fixture for `/lineages/{root}` or
`/units/{hash}`. Both are served by the HTTP layer out of C4 rather than by
`Service::handle`, which is the entry `crates/s1/tests/web_fixtures.rs` drives, so a
golden body needs the binary up against a store holding objects and genealogy edges
— the same thing blocking the `@live` tier. `web/tests/support/s1.js` composes those
two from the Rust types, in one place, and says that it does.

### The promotion loop, as of this work

**Closed: a candidate is proposed, gated, served and decided.** Every piece of this
existed and none of them were joined. C6 appended `promotion_proposed`, C9's gates
were complete and tested, `Promotions::enqueue` and `record_gate` compiled — and
`GET /promotions` returned `{"pending": []}` in every deployment, while `decide` and
`explain` were called by nothing at all. The forty lines that would have joined them
lived inside the binary's writer tick, which is the one part of the service no test
can reach, so none of it had ever run.

`promote::queue_proposals` is that block, in the library: proposals go on the queue
by their own id, the gates judge each one, every verdict is recorded against the
proposal *and* returned as a `gate_result` draft for the writer to append under the
fence — a loop produces events, it does not append them.
`crates/s1/tests/promotions.rs` drives the chain against a real store, a real Swarm
and the HTTP handler: one proposal queued, four gate results in the log,
`GET /promotions` serving the class, the per-gate effect and the "blocked by" line,
an approval answering 200, and the `approved{actor, scope, evidence}` event it
leaves in the outbox.

**The verdict for a fresh candidate is `inconclusive`, and the queue serves it
anyway.** Nothing has served the candidate, so the live gates have not finished
judging it. A human may still decide — the decision is recorded — and the build
stays blocked, with `blocked_by` naming the gates that have not finished and the
approvals that are missing. That is what the third verdict is for, and
`crates/s1/tests/search_tick.rs` still pins it against the other answer: a candidate
advertising no function *fails*, because there would be nothing to serve.

**Closed: the gate policy in force is folded from the log.** Every event in the
chain names the policy it was judged under — `promotion_proposed.gate_policy`, a
`gate_result.policy`, a decision's `policy_hash` — so `loops::fold_policy_ref` reads
the hash out of the log and `promote::policy_of` reads the bytes out of the store,
verifying the digest against the address it was fetched by. `[search].gate_policy` is
only a bootstrap: C6 copies it into the first proposal, and from then on the log is
the authority. The service and the loops are handed the same policy, because the
loops gate a candidate and the handler approves it, and a proposal naming a policy
this shard does not judge under is refused rather than judged against thresholds
nobody can show. A policy the store does not hold is not fatal and not silent: C9's
default stands, which has a different hash, so every proposal is blocked on the
mismatch and the start-up line says why.

**Closed: the queue is a fold of the log.** `Promotions` lived only in the memory of
whichever process had run the generation, so a restart served an empty queue over a
log holding every proposal, every verdict and every decision — it was the one read
model here that was not a projection. `promote::replay_queue` folds it in the order
the live path runs, and an `approved` event is **restored rather than re-decided**:
the human clicked once and the log has it. The binary folds it at start-up after the
search is open, because rebuilding a proposal needs the candidate's Unit and the
registry that holds one belongs to the search — so a node that runs no search serves
no queue, which is honest, since it is not the node that judged them.

Seven defects this uncovered, each of them a claim stronger than the log supports:

- **A gate policy could not be stored at its own address.** A store is
  content-addressed by `sha256(bytes)` and a policy's identity is `policy_ref`, the
  digest of its content *without* `id` — a value cannot contain its own digest. The
  two agree only for the `id`-less encoding and nothing produced it, so a policy put
  in a store landed under a hash no gate result names. `promote::policy_bytes` is now
  the only producer and `policy_of` the only reader.
- **`fold_standing` counted the Optimizer's own approvals** towards the record that
  lets the Optimizer approve. Twenty self-approvals would have qualified a class.
- **It counted a promotion the moment it was approved**, where C9's `is_clean`
  requires it to have survived `DEMOTION_WINDOW_MS` without a demotion — so a
  deployment could have qualified a class in an afternoon.
- **It read the change class from a `class` field**, and the event C9 defines has no
  such field: the class is `scope`. So no approval this service appends was ever
  counted at all, which is what hid the other two.
- **An `approved` event could not be read back as a decision.** The payload was five
  of `Decided`'s fields copied out by hand and `decision` was not among them, so the
  only thing saying whether an event was an approval or a rejection was its *kind*.
  The payload is the whole `Decided` now, with the evidence flattened to the same
  list the draft's own `evidence` carries rather than a list of lists.
- **A `gate_result` named the candidate in the field called `proposal`**, because the
  plug-in point is keyed by candidate hash alone and the gates cannot know a
  proposal's id. `queue_proposals` holds both and is the one place that can say it
  correctly; without it a verdict in the log cannot be attached back to the entry it
  judged.
- **The effect panel could not have rendered.** The API serves `effect` as one row
  per gate and the view passed that list to a component wanting a single
  `{mean, n}`, so it said "no evidence" for every proposal however much there was;
  and the approve path read `result.build`, which no response carries, so an approval
  that queued a build reported itself as blocked by an empty list. The panel is a
  table now, one row per gate the class requires — **including the gates nothing has
  run**, which `list_promotions` used to drop and which are exactly the reason a
  candidate is blocked.

**Still open here:**

- **`build_bundle` still refuses**, so an approval that satisfies every gate and
  every approver queues nothing. The reason is unchanged and is not missing code:
  C9's `BuildRequest` needs a router Unit and a default generalist, and no seed set
  ships either. The end of this loop is therefore an `approved` event in the log, and
  `build_requested` is deliberately not restored on replay — no event says a build
  happened, and deriving one from the approvals would assert a build that did not.
- **No seed set ships a gate policy object**, so a deployment that configures a
  search has to put one in the store by hand (`promote::policy_bytes` is what writes
  the right bytes). Until it does, its proposals are blocked on the policy mismatch.
- **The Optimizer can never approve anything**, and that is correct rather than a
  gap: `OptimizerStanding::check` also wants 95% agreement between its shadow
  recommendations and the human decisions, and nothing here produces a shadow
  recommendation. The standing is folded at start-up only, so an approval that
  crosses its thirty-day mark while the process runs is not counted until the next
  restart.
- **A `demoted` event names a deployment and no class.** Deriving the class needs a
  bundle-to-proposal map, which cannot exist while no bundle can be built, so a
  demotion restarts every class's count and revokes only a class the event names.
- **The live half of the evidence is still absent.** The baseline's own numbers, the
  adversarial cohort, the router's evidence and the live windows arrive by telemetry
  and belong to the sink, so every `gate_result` in the log so far is an inbound one.
  Each absent piece makes its gates inconclusive, which is why a fresh candidate's
  verdict is inconclusive and not a pass.
- **Nothing proposes a candidate on its own merits yet.** A proposal needs three
  Swarm variations and three stable generations (C6), and only the assistant seed has
  one Swarm — so the join is tested end to end but the running service's queue fills
  only once a population has several environments.
- One smaller thing in the view: the note field is a single variable shared by every
  proposal on the page, so typing a note against one shows it against all of them.

### Routes and smaller defects

- **Closed: `/lineages/{root}` and `/units/{hash}` are served**, from C4 by the
  HTTP layer, which is the only part of the service holding a store — the handler
  is sync and the store is not. `Service::admit_read` keeps them under the same
  route table, token table and roles rather than a second copy of those rules.
  Verified by hand against an imported seed set: a candidate's lineage root is the
  seed it descends from, one hop up.
- **Closed: `GET /events/history` answers the query the window cannot.**
  `feed::WINDOW` is 1000 events, and once the feed reported `unhonoured` there was no
  route to take the deeper question to — `service.rs` said "a filter this window
  cannot honour is a query for the store" and nothing acted on it, so Audit could
  only ever show the window. The route is `Store::query` over the shard's own
  indexes, paged on the opaque cursor C4 issues, in an `Order`.

  **A separate route rather than a flag on `/events`, and that is a decision for the
  client.** The window is a `VecDeque` read under a lock the API already holds; this
  is an index scan plus a store read per surviving event. The window pages on the
  feed's monotonic `since`, which spans shards and is one process's numbering; the
  store pages on its own cursor inside one shard. And `/events` says it is a window —
  `lagged`, `oldest`, `WINDOW` — which rule 4 asks of every bounded window, and a
  flag would make that sentence true of half the requests to one path.

  **The filter grammar is `feed::filter_from_query` unchanged**, so a saved Audit
  query means the same thing on both routes: the store evaluates the same predicates
  through `matches_data_predicate`, which is the function the window already calls,
  and its actor strings come from the same `From<Actor> for String` a `Line` uses.
  Two keys the reuse exposed are reported rather than swallowed: `since` is the
  window's cursor and nothing here, and an unrecognised `order` is named instead of
  becoming a direction nobody asked for. `head` is the shard's log head, which is how
  a reader sees the answer is not a window.
- **`POST /deployments/{root}/drain` can never succeed** — routed, authorized,
  tested as mutating, handler returns 503.
- **Closed: `GET /budgets` serves the accounts, so a spend can be checked before
  it is made.** The route served `{entries, alerts}` — the ledger's settled lines
  and the accounts over a soft cap — and the ledger's own state reached no reader:
  not the caps, not `committed`, not the outstanding reservations, not the
  reconciliation that pauses a scope on a discrepancy. An account under which
  nothing had finished was therefore invisible on the one route about money, which
  is the whole of what `web/SPEC.md`'s fourth act requires on screen *before* the
  click, and why the Budgets view was unbuildable as specced. It now serves
  `accounts`: per account the id, scope, subject, parent and chain, the state, the
  caps, `settled`, `reserved`, `committed` and the headroom under each cap.
  `settled` and `reserved` are published apart because they are different claims —
  one is money spent, the other money about to be — while `committed` is their sum
  and is the figure `Ledger::reserve` actually checks a cap against. Two rules
  decided the shape rather than taste: **absent is not zero**, so a missing soft
  cap is `null` and a dimension whose cap is 0 (which `exceeds` reads as
  unbounded) has `null` headroom rather than 0, which would say "nothing left"
  about the account that can spend without limit; and **a figure travels with what
  it is a figure of**, so every account carries the window its totals are over,
  with an absent `from` for an all-time cap. An overrun is published as a negative
  headroom rather than clamped, because settlement charges what a run spent and
  `Ledger::settle` then marks the account exhausted. `entries` and `alerts` are
  unchanged, so a caller that read them still reads them.
- **Closed: issuing an allocation policy appends an event.** `issue_policy` signed
  a policy, stored it, returned it and appended nothing, so who issued which
  version was answerable only from the policy currently in force — which the next
  issuance overwrites and which a restart reads back from nowhere. An admin action
  with no event is the one gap this system cannot have, and `web/SPEC.md`'s second
  act is about reading it afterwards. `policy_issued` is a new kind, registered in
  `events.md`, in the store's indexed-field table (on `policy`) and in the typed
  registry in the same change as its emitter, and appended through the one path
  that appends. It names the actor, the version, the policy id and the signing
  key's id; the signature's bytes and the policy body stay out, because S2 pulls
  the policy and a copy in the log would be a second source of truth for what is in
  force. `POST /policy/auto-incorporate` was not in the same position — it did
  append — but it appended as `approved`, C9's decision on a promotion proposal,
  with no `proposal`: the field the store indexes `approved` on, so the event was
  unfindable by the only index its kind declares, and it sat in the set
  `loops::fold_standing` reads for clean human promotions, escaping that count only
  because `class_of` reads `scope` and `class` while the class is in
  `change_class`. It is now `auto_incorporate_set`, registered the same way. Both
  kinds joined `obs::feed::AUDIT_KINDS`, whose doc comment already claimed to cover
  configuration changes and covered none.
- **Closed: the OpenAPI document covers exactly the routes the router serves.** The
  colon forms and the three omitted routes were already gone — the table had been
  rewritten and the test that pinned `:approve` with it — but only one direction was
  checked: every documented path parsed to the route it claimed, and nothing could
  notice a route served and left unadvertised, which is how `GET /openapi.json`, the
  drain route and `POST /policy/auto-incorporate` went missing in the first place.
  `Route::parse` is a pure function of the method and the path's segments, so the
  other direction is now a test rather than a review: it takes every
  segment-shaped string literal in `api.rs` — which is where a route's literal
  segments are written, so a new route brings its own vocabulary — crosses it with
  the methods and depths the router matches on, collects the routes that come back,
  and asserts the table covers exactly that set. Removing one entry fails it by
  name.
- **Closed: the projections are folded on the path a running service takes.**
  `Projections::apply_event` has had a production caller since the service composed
  the system: the writer reads its own appended batch back and folds *that* through
  `Service::replay`, which is the same call start-up makes, so `kind_counts()` and
  `operator_failure_rate()` are populated in a running service and a restarted one
  identically. What was missing was a test over that path — the counters were only
  ever asserted by calling the fold directly — so there is now one that appends
  through the writer, reads the batch back as the tick does, and asks the counters.
- **Closed: a crossed soft budget cap is an event.** `soft_alerts` was recomputed on
  every settled result and the answer dropped on the floor, so the only place a
  crossed soft cap was ever visible was `/healthz` recomputing it live: nothing in
  the log, nothing a dashboard could show after a restart, nothing a replay could
  reproduce. The writer now appends `budget_alert` through the one path that
  appends, once per crossing, re-armed when the spend falls back under the cap — a
  rolling window's does. It is its own kind rather than a flag on
  `budget_exhausted` because it stops nothing: dispatch continues, which the test
  asserts. Registered in the store's kind table (indexed on `scope`, like
  `budget_exhausted`), in `events.md` and in the typed registry. Its subject is the
  experiment or lineage the budget is about, where the account names one.
- **Closed, three of four: `/events` honours `seq`, `ts` and `data`.** All three
  were reported unhonoured and all three are predicates over fields a feed line
  already carries, so a caller who filtered by them got the unfiltered window back
  with a note. The window now evaluates them: `seq` over the event's own shard
  sequence — not the feed cursor, which spans shards and is what `since` pages by —
  `ts` over the event's stamp, and `data` through C4's own `matches_data_predicate`,
  made public so that what a `data` predicate means has one definition instead of
  one per reader. A path the kind never declared indexed therefore matches nothing
  here either, which is the store's rule and not a second one. The query string
  gained `seq=from..to`, `ts=from..to` (either end may be empty) and a repeatable,
  conjunctive `data=path:op:value` with `eq|in|gte|lte`; a malformed one is reported
  in `ignored` rather than read as unbounded.
- **`lineage_of` is still unhonoured, and still says so.** It expands to the
  genealogy closure of a Unit, a recursive read of C4's graph index; the handler
  that serves `/events` is sync and holds no store, which is the same reason
  `/lineages/{root}` is served by the HTTP layer. A subject set guessed from the
  window would be a subtly wrong lineage, which is worse than a dashboard told to
  ask the store. Closing it means either moving the route into the HTTP layer beside
  the two store-served reads, or giving the handler an async seam — a design
  decision, not a loose end.
- **A read queues behind whatever generation is running.** `Service` sits behind one
  `tokio::sync::Mutex` in `crates/s1/src/bin/s1.rs`, `Service::handle` takes `&mut
  self`, and the writer tick holds that guard for the whole of a turn — the queue
  reclaim, the results it applies, the search step, the outbox append and the
  read-back fold. Every HTTP handler takes the same lock, so a read is serialised
  against a generation rather than against other reads. The locking is unchanged
  here; this is the record of it.

  **What it cost: the `@live` Playwright tier is serial, and that is why.** Six
  browsers against one dev node is a load test — each holds an
  `/events/subscribe` connection open while the node runs a generation every second
  with four run workers — and it timed out four of six tests on pages the traces
  show had already rendered. Serially the same six pass with no retry in 1.4
  minutes. The tier's timeout is 90 s against the mocked tier's 20 s for the same
  reason. The measurement that stands is a page load of **36.9 s** in a serial run
  in which two trivial assertions cost **2.4 s**; that is request latency and not
  rendering.

  **Both confirmed, and the near-miss is the instructive part.** The contention is
  in the lock's own shape and the serial tier is the cost of it. The latency figure
  was recorded here as unreproduced, on the strength of five consecutive reads of
  the compose node that all came back at 7 ms. That was the wrong measurement:
  nothing about this is steady, so a clean sample proves nothing. Over **25** reads
  of the same node at generation 2980 the median is **1 ms**, the maximum
  **12.8 s**, and **one call in 25** exceeds a second; a separate first-call
  measurement after a restart was **16.7 s** followed immediately by 3 ms and 2 ms.
  A read arriving while the writer holds the mutex waits out the whole turn, and a
  tight loop lands every call in the gap between turns.

  The two diagnoses are therefore not alternatives: the mutex is what makes a read
  wait, and the archive commit's per-member record write (~394 objects a generation,
  §the archive replay) is part of what it waits for. The same term dominates
  start-up, where the replay of 47,561 records over 241 generations took **61 s of a
  67 s** boot.

  **Closed, for the start-up half: the port opens before the replay.** The same
  compose node at generation 3242 — 996 archive commits — took **19 minutes** to
  boot, and for all 19 it had no socket open at all: `TcpListener::bind` was the tail
  of `main` and the replay ran above it, so `http://127.0.0.1:58080/` answered with
  an empty TCP reply rather than a refusal. The management interface whose purpose is
  to say what a node is doing was the one thing that could not load while it was
  doing it, and `docker compose up` read as a stack that builds no UI. The bind now
  sits immediately after the store opens and the dashboard projections are folded,
  and the folds the search needs run behind it under `Service::startup`
  (`crates/s1/src/startup.rs`): `/healthz` carries the phase, and `/archive`,
  `/promotions` and `/campaigns` name the phase they are waiting on instead of
  serving a part-built projection as a finished one. The replay is **two** phases
  with a fraction each, which is what the first measurement of it got wrong: the
  dereference (`replay_input`, a store read per pair the log named) and the apply
  (`Loops::rebuild_archive`, synchronous arithmetic over the pairs that
  dereferenced). On the node above the second is the longer, and a single figure
  would have sat at "done" through all of it. Their denominators differ by
  `rebuild.missing`, so they are published per phase rather than merged. The replay is not faster — that is the per-member record write above,
  and it is the same term — but it is now something an operator can watch rather than
  a dead port. The *read* half stands as described: a request that arrives while the
  writer holds the mutex still waits out the turn.

  **What settling it would involve, and it is a design decision rather than a
  patch.** The read models are folds and the writer is the only mutator, so the
  shape available without a crate is a published snapshot: the tick builds an
  immutable `Arc<Snapshot>` at the end of its turn and swaps the pointer, handlers
  read the snapshot and never the live struct, and a read model's `as_of` becomes
  the snapshot's rather than the moment of the read. That is not a local change:
  `Service::handle` is one entry for reads and mutations both, the mutating handlers
  need the write side (the outbox, the idempotency keys, the promotion queue), and
  rule 4 — a projection says it is one and when it was read — would then be a claim
  about the snapshot, which is a stronger and more honest statement but a different
  one from what every view prints today. Splitting the entry into a read path over
  a snapshot and a write path under the mutex is the decision; the measurement that
  would justify sizing it is the per-route timing above.
- **Closed: two log lines that named the wrong condition.** `s1: a generation's
  genealogy could not be written: parent X of X is not present` read as a Unit named
  as its own parent; `Store::link` answers a real self-parent with `Cycle`, and that
  message was `UnknownParent { child, parent: child }` standing in for an absent
  *child* object. It is `UnknownChild` with its own sentence now. `s1: append to
  pop-1-0 failed: fenced out of shard pop-1-0: epoch 0 is stale` never carried an
  epoch at all: `storelog::map` sees only the error and filled `epoch: 0`, so every
  lost lease read as a writer appending under the placeholder fence `bin/s1.rs`
  builds before its first lease. `map_fenced` names the epoch the refused write
  carried, and the two reported lines were a lapsed 30 s test lease and a generation
  whose child object was not stored.
- SSE is a 30 s bounded 500 ms poll of the in-memory feed, not log-driven.
- `QueueBackend::{Redis,Sqs}`, `ControlBackend::Postgres` and `AuthMode::Oidc` are
  config names with no code behind them; `Queue` is a concrete struct with no trait
  seam at all.

## Milestones

| M | Delivers | Specs |
|---|----------|-------|
| **M0 Foundations** | contracts crate; canonical encoding, hashing, schema subset + `Subsumes`, guard DSL, seeded RNG, statistics. Property tests: same value ⇒ same hash, `role` in the hash, `labels` not, `Subsumes` sound against a value generator | contracts, C0 |
| **M1 Library** | primitives with capabilities, Node/Agent declaration, the full static check list, slot fit, standalone runner over a fake provider; the seed importer loads one seed | C1 |
| **M2 Runtime and traces** | causal-frontier scheduler, limits with reserve/settle, derived cost, spans with `happens_before`, process driver, broker with fair-share rate limiting, replay from a trace | C2 |
| **M3 Store** | local-disk then S3 + Postgres backends; event chain, leases with fencing, blobs with retention classes, resharding by split; `GraphIndex` on recursive CTEs; compose stack up | C4 |
| **M4 Metrics and the Optimizer** | programmatic metrics, checkers, paired comparison with the fixed alpha budget, funnel, racing, NSGA-style selection over several seed lineages against the fake provider; **no Meta-Optimizer** | C3, C6, C13 (minimal Swarm) |
| **M5 Meta-Optimizer and archive** | pseudo-marginal MCMC with diagnostics, QD archive and pools, minimal-IO datasets, subtree credit, campaign events, the baseline harness; `VectorIndex` on Qdrant plus the in-process fallback, with a rebuild test against both | C5, C7 |
| **M6 Promotion, bundle and S2** | gates, human approval, signed bundle via the signing service, S2 pulls and verifies, router serves select-only, MCP, A2A and OpenAI-compatible over HTTP, telemetry out, revocation feed; **run classes with preemption and the capacity controller**; **live evaluation in memory with nothing stored**; the signed `DeploymentPolicy` S2 pulls; export policy present but off by default | C8, C9, C11, C12, C2 |
| **M7 Firecracker** | rootfs build, jailer, snapshot restore, egress proxy with credential injection, hardening, the prod profile refusing weaker isolation | driver-fc, C2, C11 |
| **M8 Web interface and the rest** | the management UI — served-surface view (MCP tools, A2A skills, OpenAI routes), live swarm and member management, the proposal-incorporation workflow, allocation and capacity editing with policy signing, capacity/latency panels — the **internal-cohort promotion loop** end to end, LLM-proposed mutations (GEPA-style), RL Meta-Optimizer, router priors from the archive, sentinels and drift, OTel export | C10, C7, C8, C12, C9 |

Dependencies: `M0 → M1 → M2 → M3 → M4 → M5 → M6 → M7 → M8`, with C13's minimal Swarm landing inside M4 and the
dashboard's read models trailing each milestone that produces events.

## Minimal vertical slice (the first end-to-end proof, inside M4–M6)
One full cycle on one function:
1. **Subject** — an integration Agent: reformat query → call a pinned read-only tool → reformat result
   (2 Nodes, 1 function), built from the seed set.
2. **Judge** — harness-first: schema and checker evaluation, plus one model-bound scoring Node for free text,
   calibrated against a hand-labelled set before it may gate.
3. **Swarm** — inbound, with a seeded workload generator and live read-only connectors.
4. **Optimizer without a Meta-Optimizer** — operators for prompt edit, model swap, hyperparameters and
   add/remove Node; the staged funnel; selection by quality floor then size and cost.
5. **Success criterion** — the Optimizer produces a variant that is non-inferior in quality to the seed
   (margin 0.02, paired, `ci_lo > -margin`) and measurably smaller or cheaper, reproducibly from hashes.
6. **Deploy** — promote it by human approval into a locked bundle behind an MCP front, run shadow at 5% and
   canary, and demonstrate rollback.
7. **Close the loop in production** — ship the next candidate as an `internal` cohort member of that bundle, let
   the live system evaluate it under load (front-facing latency unaffected, nothing stored), and incorporate it
   into service from the web interface on the live evidence. This is the proof that the system optimises itself
   while deployed without production ever mutating itself.

## Seeds
A **dedicated agent** is an Agent built for one purpose, which evolves from there. The initial seeding contains
several, one per purpose, so the starting population is broad: each seed founds its own lineage and island.
Seeds enter the store like any Unit with `Provenance.source: authored` and have no special status afterwards.

First batch: a general-purpose assistant workflow; a research-agent workflow (plan, search and read via
read-only connectors, synthesise, cite); and a document-processing workflow (ingest, extract, transform,
validate against a schema). The router, judge and comparator seeds follow once these run end to end. A seed set
is a first-class input: a directory of Unit definitions plus a manifest naming each seed's purpose, advertised
functions and starting `Evaluation` (`SeedSet` in `contracts/events.md`).

On-disk format (what `seeds/` ships and the importer reads): a directory containing `manifest.json` — the
`SeedSet` in canonical JSON (hash.md encoding, so its hash is its id) — plus one file per object it references,
named `objects/<algo>-<hex>.json`, each a Unit, Primitive, schema document, `Evaluation`, metric definition,
price table or gate policy in canonical JSON. The importer verifies every file's hash against its name, `put`s
objects in dependency order, appends the `committed` events with each seed's starting evaluation, and is
idempotent: re-importing an already-present seed set is a no-op.

The set ships what makes it **runnable** and not merely importable: three Swarms (the environment, one per
workload variation, because a promotion needs evidence from three), the metric definitions those Swarms name,
the price table runs are costed against, the starting `Evaluation`, and C9's default gate policy. `agent-seeds
recipe <dir> <data-dir>` sorts those into the `[search]` section that searches over them and writes the whole
`s1.toml`; `deploy/dev/seeded-s1.sh` is verify, import, recipe and start in one step.

## Testing and simulation
- A **fake provider** — deterministic, seeded, with configurable latency, failure rate and drift — is an
  ordinary OpenAI-compatible connection, so the whole loop runs reproducibly offline and in compose, and real
  providers need no separate code path.
- **Load tests are a correctness test here, not a benchmark.** From M6 the suite includes a saturation run that
  holds front-facing p99 against the SLO while the internal cohort is running, and asserts that internal runs are
  preempted, that `overloaded` is returned only when front-facing demand alone exceeds capacity, and that no
  Trace or payload from any class was written anywhere.
- Per milestone: unit and property tests, a golden-trace replay test, an archive-rebuild test (rebuild from the
  log and compare), and from M3 an end-to-end compose test.
- The scrubber conformance corpus (C12) is in the suite as `crates/obs/tests/conformance.rs` and runs
  on every push (`.github/workflows/ci.yml`), so it gates a merge. It does not yet gate a *release*,
  because nothing in this repository cuts one.

## Risks to watch
- Noisy fitness with few replicates — racing and paired seeds are the mitigation, and they are in from M4.
- Evaluator gaming — held-out and perturbed variants from M4, `audit_metric` before any metric may gate.
- Dependency cap — tracked in `deps.md`; notify the owner before exceeding 30.
- Firecracker needs Linux with KVM; everything before M7 runs on the process driver.
