# Adaptations the harness survey forces

`docs/harness-survey.md` applied one test to every harness: can this system build it? Sixteen
times the answer was no. Each of those is a defect in the baseline data model, and each is
written up here as a concrete delta against `crates/contracts/specs/` and the component specs —
not as a wish.

## The rules every adaptation obeyed

An adaptation that broke one of these would not be an adaptation, it would be a different
system. They are the pre-established structure, and they constrained every delta below.

1. **Code is data.** Anything behavioural lands in a hashed description. A new capability is a
   new declared field in a Primitive or Unit, never a runtime flag.
2. **Content-addressed and immutable.** No new mutable object. Where a harness needs mutable
   state, the *policy* is hashed and the *content* is not, and the content never enters a hash.
3. **The log is the only source of truth.** Every new behaviour that can be observed emits a
   registered `Event.kind` with a `data` schema in `events.md`. Read models stay projections.
4. **Statistics are not optional.** A new state that correlates replicates must say so, through
   `Distribution.effective_n` or a new field on `Evaluation`. A new cost must enter `Budget`,
   because equal-budget comparison is the only basis on which any method is adopted.
5. **Zones are enforced.** Nothing below creates an inbound→outbound write path. The only
   crossing stays `publish`.
6. **No silent widening of the sandbox.** `Capability` stays a closed set. A new capability is
   added to the set explicitly, with the surface it grants named, or it does not exist.
7. **Reconfiguration is a new hash.** No adaptation introduces an in-place edit of an Optimizer,
   Meta-Optimizer, ArchiveSpec, metric or Unit.

Two of the rules themselves have to move, and that is stated where it happens: **G4 changes the
replicate-independence methodology** and **G9 changes what "equal budget" counts**. Nothing else
touches the methodology.

## The gaps, in dependency order

| # | Gap | Forced by | Breaks today |
|---|---|---|---|
| G1 | a writable, run-scoped workspace and command execution | every coding harness, SWE-bench, Harbor, τ-bench, WebArena, SkyRL | `Capability` is read-only by construction; `tool.read_only` is fixed |
| G2 | effect receipts on a span | turnstone `EffectStatus`, t3code outbox, OpenHands action/observation | nothing records whether an interrupted effect happened |
| G3 | bounded delegation to a sub-agent | Claude Agent SDK, hermes `delegate_task`, turnstone `spawn_workstream`, t3code, AutoGen, CrewAI | `unit.md`: "No nesting"; Swarm slots are fixed at hash time |
| G4 | durable memory beyond the task | Letta, mem0, Zep, hermes, every framework in §B | `MemoryPolicy` is discarded at task end, by invariant |
| G5 | a pinned tool catalogue instead of a pinned tool list | MCP dynamic discovery, turnstone's deferred tools, t3code's per-thread MCP server | connectors and tools are individually hashed and static |
| G6 | a run that waits for a decision | A2A `input-required`, LangGraph `interrupt`, every approval gate in the survey | `completion` has no such value; no inbound mid-run channel |
| G7 | a hashed gate around a tool call | t3code permission modes, hermes hardline floor, turnstone intent judge, Claude SDK hooks | there is nothing between a declared capability and an unchecked call |
| G8 | leak discipline for the proposer | turnstone's holdout exclusion, the harness-evolution literature | `held_out` exists; no rule keeps it from the proposer |
| G9 | weights we own, and a compute term in `Budget` | verl, Agent Lightning, SkyRL, ART, LEGO-RL | `ModelRef` names a provider id; `Budget` has no compute |
| G10 | context as a budgeted, evolvable object | hermes `ContextEngine`, turnstone compaction, Strands, Letta | there is no context window in the model at all |
| G11 | non-OpenAI provider protocols | turnstone, hermes, t3code | C2: one OpenAI-compatible client for every connection |
| G12 | an external agent as a member | t3code, Diagrid Catalyst, ACP, A2A-as-client | a Node calls a model; an opaque agent is unexpressible |
| G13 | coverage and retry class on a result | rea's `Evidence`, `coverage.status`, `retry_class` | `Span` has errors but no coverage; errors carry a boolean |
| G14 | phase gates with bounded rounds and a route | impeccable's gates and verdict pass | the funnel retries per `Limits.retry` and has no route |
| G15 | notifications, leases and declared protocol extensions | MCP Events, MCP Tasks extension, A2A push, AG-UI | the front has no server-initiated channel |
| G16 | a principal dimension | t3code environments, turnstone RBAC, hermes profiles | `primitive.md`: "There is no tenant dimension" — deliberate |

---

## G1 — a writable, run-scoped workspace and command execution

**What refuses it.** `primitive.md` closes `Capability` to four read-only grants and states "There
is no network, filesystem, clock-write, subprocess or store-write capability." `tool`'s
`read_only: true` is fixed, "a write tool cannot be expressed". `unit.md` invariants: "No
external writes exist in the model." C2 repeats it.

**Why the refusal is wrong as written.** It conflates two different things: *writing to the
outside world*, which must stay impossible, and *writing to a run-scoped copy of a pinned input*,
which is how every coding and terminal benchmark in the field defines its task. The second is
already half-modelled: `BlobClass` contains `workspace` and `diff`, `Trace` carries a
`workspace_ref`, and `Provenance` carries a `diff_ref`. The model anticipated the write and then
forbade it.

**The adaptation.**

```
Capability += "workspace:write"            // write into the run's own overlay, never the base
            | "exec:" ToolName             // run a declared command set inside the sandbox
Primitive(tool).body += effect: "read_only" | "workspace" | "exec"      // default read_only
Unit.workspace: WorkspacePolicy?           // HASHED
WorkspacePolicy { base: HashId?,           // a pinned `workspace` blob; none = empty
                  mode: "none" | "overlay",
                  max_bytes: int, max_files: int,
                  export: "diff" | "none" } // what may leave the run
```

Rules, in the register of the existing invariants:

- The base snapshot is pinned and content-addressed, so a replicate sees identical external
  state exactly as a connector does. A different base is a different Unit.
- The overlay is created per run and destroyed with the Instance. **The only thing that leaves is
  a `diff` blob**, under the run's `no_sample` and retention rules.
- `exec:` grants a *declared command set*, not a shell. The set is in the hash. An undeclared
  command is a `guard_error`, exactly as an undeclared capability is today.
- `Limits` gains `max_processes` and `max_workspace_bytes`; both inherit and may not exceed a
  parent's, per C1 check 2.
- The invariant in `unit.md` is rewritten, not deleted: *the writable surfaces are the task
  memory buffer and the run-scoped workspace overlay, both discarded at task end; the only
  durable product of a write is a content-addressed diff.*

**Components.** C1 validates the new capabilities and the command set closure. C2 implements the
overlay and counts its bytes against `Limits`. `driver.md` gains `EgressPolicy`-sibling
`FsPolicy { base, overlay_bytes, readonly_paths }`; the process driver uses an overlay directory,
the container driver a bind mount with an upper layer, the microVM driver a block overlay. C3
gains checkers that read a diff (`signature: "(task, input, output, trace, diff) -> Verdict"`).
C4 already has the blob classes.

**What this buys.** SWE-bench, Terminal-Bench/Harbor, τ-bench, WebArena, every coding harness in
§B, and — the point — the ability for C6 to *evolve* one, which is what DGM does and we cannot.

## G2 — effect receipts on a span

**What refuses it.** Nothing records whether a tool call's effect happened. Today it cannot,
because no call has an effect. After G1, it can, and the gap turns into a correctness bug:
C2 "retries the node once on a fresh sandbox (every node is read-only and therefore idempotent)".
That sentence stops being true the moment G1 lands.

**The adaptation.**

```
Span.effect: Effect?
Effect { kind: "workspace" | "exec" | "connector",
         status: "none" | "committed" | "partial" | "unknown" | "rolled_back",
         receipt_ref: BlobRef? }
```

- A node whose `effect.status` is `unknown` is **never retried**; the run ends with a typed
  failure and the candidate's metric records it as `unscored` with that reason, the same treatment
  `preempted` gets. An unknown effect says nothing about the candidate and must not be scored as
  if it did.
- `partial` is a result, not an error: it is reported and scored, because a half-applied patch is
  a real behaviour of the candidate.
- C2's idempotence sentence is replaced: *a node with `effect: read_only` is idempotent and is
  retried; a node with any other effect is retried only if its declared `effect` is `none` or its
  receipt proves `rolled_back`.*

**Components.** C2, `trace-event.md`, C3 (the `unscored` reason), and a registered
`effect_unknown` event so the operator can see it in the ledger.

## G3 — bounded delegation to a sub-agent

**What refuses it.** `unit.md`: "No nesting. An Agent's graph contains only Nodes; an Agent can
never be a node of another Agent. Agents interact only inside a Swarm (L3)." A Swarm's members
are fixed in its hash and its macro graph is static, so a *data-dependent* decision to spawn a
sub-agent with its own budget has no representation at any level.

**Why the no-nesting rule is right and still insufficient.** The rule exists so that the hash of
an Agent bounds its closure and so that state isolation has one owner. Delegation does not need
nesting to be hashable — it needs the *set of delegable members* to be declared. That is a Swarm
property, and the Swarm already declares it.

**The adaptation.** A new L2 node kind and an L3 reserved edge:

```
kind += "node/delegate"
GraphNode(node/delegate).ports += { slot_ref: Slot }    // a slot of the HOSTING Swarm
Edge.carries += "delegate"                              // only from a node/delegate
Limits += { max_depth: int, delegate_budget: "share" | { cost: number, tokens: int } }
```

- A `node/delegate` names a **slot**, not a Unit. The slot is resolved by the hosting Swarm's
  member map at run time. An Agent therefore still contains no Agent: its hash contains a slot
  name, and the Swarm's hash contains what fills it. No nesting, and the closure is still bounded
  at the level that owns it.
- The callee's budget is **carved out of the caller's remaining budget** before dispatch and
  settled after, exactly as token reservation already works in C2. A delegation can never raise
  the total.
- `max_depth` is mandatory wherever a `node/delegate` appears, for the same reason every cycle
  needs a `loop_bound`.
- Delegation emits a Span with `happens_before` linking caller to callee, so a delegated run is
  one causal DAG and not two traces someone has to join.
- An Agent run outside a Swarm with a `node/delegate` node fails at preflight with `E_CLOSURE`.
  Delegation is a Swarm-level capability, which is exactly what the no-nesting rule was
  protecting.

**Components.** `unit.md`, C1 (closure check across slot refs), C2 (budget carve-out, depth
counting, causal links), C13 (slot resolution and the role rules a delegate target must satisfy),
C6 (a `delegate` operator: add, remove or retarget a delegation — which is how a *topology* of
agents becomes searchable).

**What this buys.** The dominant 2026 shape — a coordinator with sub-agents — becomes a thing
this system can both serve and evolve, with a real cost bound instead of a prayer.

## G4 — durable memory beyond the task

**What refuses it.** `MemoryPolicy` is `none | window | task_buffer`; `unit.md` and C13 both say
state is discarded at the invocation or session boundary. Every memory system in §G and every
framework in §B of the survey is therefore unexpressible, and so is the thing we would most want
to evolve: a memory policy.

**The adaptation.**

```
MemoryPolicy += { kind: "durable",
                  binding: HashId,          // a `memory_store` connector_binding primitive
                  schema: SchemaRef,
                  scope: "function" | "principal" | "swarm",
                  max_bytes: int,
                  retention: { ttl_ms: int?, max_records: int },
                  reset: "never" }
Capability += "memory:durable"
BlobClass += memory
Evaluation += memory_reset: "per_task" | "per_suite" | "carried"      // MANDATORY when any
                                                                      // member declares durable memory
```

Rules:

- **The policy is hashed; the contents never are.** Same discipline as a connector: the binding,
  the schema, the scope and the bounds are behavioural; the records are deployment state.
- Durable memory lives in the store under its own blob class and **never crosses a zone**. A
  bundle carries the policy, not the memory. An S2 deployment's memory stays in S2 and leaves, if
  at all, as a count in telemetry.
- Writes are **append-with-supersede**, Zep-style: a superseded record keeps its interval and is
  marked, never overwritten. "Absent, not zero" applies to memory too — a forgotten fact and a
  fact that was never learned are different claims.
- **The methodology change.** Two replicates sharing a memory state are not independent. When
  `memory_reset: carried`, every `Distribution` computed over those replicates must set
  `effective_n` by the correlation the shared state induces, and a `PairedComparison` across
  candidates with different carried states is refused with `metric_version_mismatch`'s sibling,
  `memory_state_mismatch`. A number from a carried-memory campaign is a different claim from a
  number from a reset one and is never pooled with it.
- `ArchiveSpec` L2 descriptor gains an optional axis `memory_class`, because a stateful agent and
  a stateless one occupy genuinely different niches and should not evict each other.

**Components.** `unit.md`, `primitive.md`, `store.md`, `types.md` (`Evaluation`), C3 (effective_n
under carried state), C5 (the axis), C13 (who enforces scope), C11 (the deployment's own store,
and the rule that it never leaves).

## G5 — a pinned tool catalogue instead of a pinned tool list

**What refuses it.** `connectors` and `tool` primitives are individually hashed and pinned.
Runtime discovery — MCP's `tools/list`, turnstone's deferred expansion above twenty tools,
t3code's per-thread injected MCP server — cannot be hashed, so a harness whose tool set is
discovered cannot exist here.

**The adaptation.** Pin the *catalogue*, not the list.

```
ConnectorBinding.kind += "catalog"
CatalogBinding { name, version, snapshot: HashId,     // content-addressed tool list, in the store
                 selection: HashId,                   // a `guard`-like policy primitive
                 max_tools: int }
Event += catalog_drift { connector, expected: HashId, observed: HashId, added: int, removed: int }
```

- A run resolves tools against `snapshot`, never against the live server. The snapshot is fetched
  and `put` once, by a `build`-kind job, and is part of the Unit's hash through the binding.
- A live server whose tool list no longer matches the snapshot raises `catalog_drift` and the
  run **fails at preflight**, like a connector version mismatch, rather than silently running
  against a different tool set. Drift detection is C12's, exactly as provider drift is.
- `selection` is a hashed, pure policy that picks a subset of the snapshot for a given input:
  that is the deferred-tool-loading behaviour, made deterministic and evolvable. Its output is
  recorded on the Span.

**Components.** `unit.md`, `primitive.md`, `events.md`, C1 (closure over a snapshot), C2
(preflight check), C12 (drift).

## G6 — a run that waits for a decision

**What refuses it.** `TaskResult.completion` is `output | error | limit_exhausted | refused`.
There is no inbound channel into a running run, no mid-run state a client can resolve, and
`front.md` maps A2A's lifecycle without its `input-required` state. Every approval gate in the
survey, LangGraph's `interrupt`, and half of τ-bench are therefore unexpressible.

**The adaptation.**

```
completion += "input_required"
TaskResult.pending: PendingDecision?
PendingDecision { cycle_id, node_id, question: SchemaRef, options: [string]?, deadline_ms }
TaskRequest.resume: { session, cycle_id, decision }?
kind += "node/decision"
GraphNode(node/decision) = { question: SchemaRef, approver: "external" | HashId }
Event += decision_requested { run_id, cycle_id, node_run, question }
       | decision_resolved  { run_id, cycle_id, decision, actor, idempotency_key }
```

- A `node/decision` suspends the run at a step boundary by taking the **existing `Checkpoint`**,
  emits `decision_requested`, and returns `input_required` with its `PendingDecision`. The run
  resumes from the checkpoint when a `resume` arrives, which appends `decision_resolved` first.
  Both events carry an actor, so a decision inside a run is as attributable as an approval in the
  management UI.
- A decision deadline is a `Limits` quantity, not a timer: exceeding it ends the run
  `limit_exhausted`, the same way a session TTL does in C13.
- **Offline evaluation needs a simulated approver.** `approver: HashId` names a Unit with a new
  `role: approver`, which — like `judge` and `adversary` — may be assigned **only in inbound
  Swarms** and is never in a bundle closure. An approval-bearing Agent is therefore evaluable
  inbound without a human in the loop, and the approver's identity is part of the Swarm hash, so
  "which approver policy produced this number" is an identity rather than a log line.
- Streaming is unaffected: `StageEvent` already exists, and `input_required` is a completion, not
  a stream event.

**Components.** `front.md`, `types.md` (`ErrorCode` untouched; `completion` extended),
`unit.md`, `events.md`, C2 (suspend/resume at a decision node), C13 (the approver role), C10 (the
operator surface for pending decisions — which is a fifth act and should be weighed against
PRODUCT.md's four).

## G7 — a hashed gate around a tool call

**What refuses it.** We have declared capabilities and `Limits`, and nothing in between. A
capability says *may this ever happen*; a gate says *may this happen now, with these arguments*.
t3code's four modes, hermes' hardline blocklist, turnstone's two-tier intent judge and Claude
Code's hooks are all the second thing.

**The adaptation.**

```
Primitive(policy).body += gate: GateSpec?
GateSpec { floor: [DenyRule],                 // unconditional; no mode, flag or judge lifts it
           rules: [{ match: GuardRef, risk: "low"|"medium"|"high"|"critical",
                     action: "allow" | "review" | "deny" }],
           judge: HashId?,                    // a `judge`-role Unit, inbound only
           merge: "max_risk_union_flags",     // fixed
           default: { risk: "medium", action: "review" },
           fail: "closed" }                   // fixed
Event += gate_decision { run_id, node_run, rule, risk, action, tier, judge?, confidence? }
```

Rules taken from the field and worth taking verbatim:

- **The floor sits below everything.** It is checked first and no configuration reaches it
  (hermes).
- **Risk merges as a maximum and flags as a union**, so a model judge can raise a finding the
  rule table missed and can never clear one it found (turnstone).
- **Fail closed, and batch-atomically**: a parallel fan-out is allowed only if every call in it
  passed. Partial qualification falls back to `review`.
- **Never emulate a gate the substrate does not enforce** (t3code). A `GateSpec` whose
  `floor` cannot be enforced by the driver in use is a preflight failure, not a best effort.
- The gate is in the Unit's hash, so "what was allowed" is part of the candidate's identity, and
  C6 can evolve it — a tighter gate that costs no quality is a strictly better candidate under
  our existing parsimony objectives.

**Components.** `primitive.md`, `events.md`, C0 (the match evaluator is the existing guard DSL),
C2 (enforcement point, before the broker), C9 (a bundle's gate floor is evidence).

## G8 — leak discipline for the proposer

**What refuses it.** Nothing, which is the problem. `VariantRef.kind` already has `held_out`,
`perturbed` and `adversarial`, and C7 already separates training from held-out adversaries. But
no rule says the `llm_proposed` operator may not see held-out traces, and nothing checks it. A
self-modifying harness that reads its own held-out failures has no held-out set, and the
harness-evolution literature exists because this is the standard failure.

**The adaptation.** An invariant and a check, not a type:

- In C6, under "Programmatic and LLM-proposed operators": *a proposer's context may contain
  traces, checker messages and outcomes from `train` variants only. A proposal whose context
  references a task id from a `held_out`, `canary` or `adversarial` variant is an
  `operator_error` and the child is discarded.*
- `Provenance` gains `context_task_ids: [TaskId]` for `llm_proposed` children, so the check is
  mechanical and auditable after the fact rather than a promise.
- A detected violation appends `leak_detected { operator, variant, tasks }` and quarantines the
  operator arm, not just the child.
- The matching relaxation, from GEPA: C6's "programmatic trace feedback" is replaced with
  *programmatic fields plus checker-authored failure messages from `train` tasks* — because a
  checker's message is already a hashed, deterministic artifact of our own code, and withholding
  it throws away the signal GEPA's results rest on. Model-authored free text from the candidate's
  own run stays forbidden.

**Components.** C6, `store.md` (`Provenance`), `events.md`.

## G9 — weights we own, and a compute term in `Budget`

**What refuses it.** `ModelRef` pins a `connection` and a provider `model_id` and rejects
aliases. There is no trained artifact we own, no reward attributed to spans, and `Budget` is
`{tokens, cost, wall_ms, runs}` — so an RL method and a prompt method cannot be compared at equal
budget, which is the only basis on which this system adopts anything.

**This is the one adaptation that changes the methodology.** It is also the one with a scope
decision attached, so it is stated as two options.

**Option A — adopt weight training (recommended if the roadmap wants parity with §F).**

```
Budget += { compute_ms: int }              // accelerator-milliseconds, metered by the trainer
PriceTable.entries += { connection, accelerator, per_compute_hour }
Primitive(model).body(ModelRef) += { weights: BlobRef?, trainable: bool, base: HashId? }
MethodRef += "grpo" | "ppo_weights" | "sft"
TrainingRun { campaign: HashId, base: HashId, method: MethodRef, dataset: HashId,
              trajectories: BlobRef, spent: Budget, produced: HashId,  // a model_state blob
              eval: HashId, hash_spec: int }
Event += training_started | training_finished | weights_published
Trace.export: export_trajectories(filter) -> BlobRef    // C12
```

- A trained model is a `model_state` blob — **the class already exists** — served through a
  connection like any other, so nothing downstream learns a new code path. The broker stays the
  single metering and credential point, which is precisely what verl, Agent Lightning and rLLM
  each build for themselves.
- **Reward attribution is ours already**: a `Trace` is a causal DAG with per-span cost and a
  `FitnessRecord` per Unit. Attribution is a declared, hashed reducer over spans, not a new
  concept — and it must be hashed, because a different credit assignment is a different method.
- `Budget.compute_ms` is mandatory in any comparison that includes a training method, and the
  equal-budget rule becomes: *equal `Budget` across **every** component under one `PriceTable`
  hash.* A method that trains weights and a method that edits prompts then compete honestly,
  which is the entire reason this system insists on equal budget.
- A trained model is subject to the same promotion path as anything else: it is in a closure, it
  is signed, and it is pulled. A weight blob that is not in a verified bundle closure never runs
  in outbound.
- Components: C2 (connection to a served checkpoint), C7 (the methods and `TrainingRun`), C12
  (trajectory export with the scrubber rules intact), and **one new component, C14 `trainer`**,
  because a GPU training loop is not an Optimizer and pretending otherwise would put a job
  scheduler inside C6. C14 owns `TrainingRun`, consumes trajectory blobs, produces
  `model_state`, and has **no write path to outbound** and no promotion authority, exactly like
  C6 and C7.

**Option B — declare it out of scope.** Then `00-overview.md` must say so explicitly: *this
system optimises descriptions, not weights; a model is an external, pinned, priced service.* The
cost of Option B is that every §F harness is permanently unbuildable, the system cannot close
the loop on the one parameter set with the most leverage, and `BlobClass::model_state` and
`ValueModel.kind: "nn"` are dead letters that should be removed rather than left as hints.

Either is defensible. Leaving it undecided is not: the data model currently gestures at both.

## G10 — context as a budgeted, evolvable object

**What refuses it.** There is no context window in the model. A Node takes an input and returns
an output; `MemoryPolicy.window` bounds a buffer, not a prompt. So the single behaviour that
most determines a long-horizon agent's quality and cost — what it keeps in context, and when it
compacts — is not describable, not measurable, and not searchable.

**The adaptation.**

```
Primitive(memory_policy).body += compaction: CompactionSpec?
CompactionSpec { trigger: { tokens: int?, ratio: number?, hops: int? },
                 strategy: "evict_oldest" | "evict_lru" | "summarise" | HashId,
                 summariser: HashId?,          // a Unit or prompt primitive; its cost is charged
                 keep: { head: int, tail: int, pinned: [Slot] },
                 record: "link" }              // fixed: a compaction links, never overwrites
Event += compacted { run_id, node_run, from_tokens, to_tokens, strategy, parent_state }
MetricDef.kind += context
```

- **A compaction is a Span.** It costs tokens, it is budgeted, it appears in the Trace, and it is
  charged to the run that performed it. A summarising compaction that the metric ignores is a
  free lunch the optimizer will happily exploit.
- **A compaction links its parent state** (hermes' session lineage, applied inside a run): the
  pre-compaction state is referenced, never replaced. This is our genealogy rule at a smaller
  scale, and it is what makes a compaction auditable.
- `MetricDef.kind: context` admits the measurements this makes possible — tokens carried per
  hop, compaction count, recall after compaction — and those become legitimate objectives, which
  under principle 9 ("right-sized by selection") is where they belong.
- `ArchiveSpec` L2 axes gain `context_class`, so an agent that wins by keeping everything and one
  that wins by compacting aggressively occupy different cells instead of evicting each other.

**Components.** `primitive.md`, `metric.md`, `events.md`, C2 (compaction as a step), C3 (the new
kind), C5 (the axis), C6 (compaction-policy operators — which makes "evolve the context policy"
a first-class search, and is the highest-value new operator on this list).

## G11 — non-OpenAI provider protocols

**What refuses it.** C2 owns "one OpenAI-compatible HTTP client. Every connection in the
deployment's registry … is reached through it."

**The adaptation.** One enum, and nothing else moves:

```
connection.protocol: "openai-compatible" | "anthropic-messages" | "responses"
                   | "acp" | "a2a" | "deterministic-fake"
```

- The protocol name is part of the connection registry, which is deployment configuration, and
  the `connection` *name* is already hashed — so a Unit stays portable and a protocol swap is a
  configuration change that shows up in the record.
- `ProviderMeta`, the price table and the span fields do not change. Cross-provider comparability
  stays a property of the pinned `PriceTable`, which is the existing decision and the right one.
- A protocol that cannot report tokens reports `tokens_in/out: null` and its spans are
  **excluded from cost-based objectives** rather than counted as zero. Absent, not zero.

**Components.** C2 and `primitive.md`'s connection-registry paragraph.

## G12 — an external agent as a member

**What refuses it.** A `tool` reaches a connector; a Node calls a model. An entire opaque
agent — Claude Code driven over ACP, an A2A peer, a Catalyst-wrapped framework — has no
representation, and that is the dominant integration shape of 2026.

**The adaptation.** Treat it as what it is: a connector with a protocol, an unverifiable cost and
an effect.

```
ConnectorBinding.kind += "agent"
AgentBinding { name, protocol: "acp" | "a2a" | "openai-compatible",
               card: HashId,                 // pinned agent card / capability descriptor snapshot
               version: Version,
               effect: "read_only" | "workspace",
               cost: "metered" | "reported" | "unknown" }
Span.external_cost: { reported: Budget?, verified: false }?
```

- The **card is pinned and hashed**, like a tool catalogue (G5): a peer whose advertised skills
  changed raises `catalog_drift` and fails preflight. "I will call whatever that agent now is" is
  not a description.
- Its cost is **reported and marked unverified**, following the existing rule that
  provider-reported cost "is recorded in `ProviderMeta` and never used for budgeting". A
  candidate whose cost is dominated by an unverifiable peer **cannot enter a cost objective or a
  `quality_floor`**, and C9 must refuse to promote it on cost grounds. We do not get to claim a
  number we cannot derive.
- With `effect: workspace` it needs G1 and G2; its receipt is the diff it returns.

**Components.** `unit.md`, `primitive.md`, C2, C9 (the promotion refusal), C12 (drift).

## G13 — coverage and retry class on a result

**What refuses it.** A `Span` records errors and retries. It does not record whether the result
was *complete*. rea's discipline — `coverage.status: complete | unknown`, per-facet availability
with a reason, `residual_unknowns`, and a `retry_class` instead of a boolean — is the same
principle as our "absent, not zero", applied one level down, and we do not have it.

**The adaptation.**

```
Span.coverage: { status: "complete" | "partial" | "unknown", reason: string? }?
ErrorCode -> retry_class(code) = "same_call" | "change_first" | "never" | "unknown_outcome"
            // a total function over the existing closed taxonomy; replaces the `retryable` bool
            // in the error body, which is derived as (retry_class == "same_call")
Checker.requires_coverage: bool            // default true
```

- A checker with `requires_coverage: true` returns `na` when its span's coverage is not
  `complete`, and the metric reports it under `unscored.reason`. **A conclusion is not drawn from
  a partial observation.** That is rea's refusal to conclude equality on incomplete coverage,
  stated in our vocabulary.
- `retry_class` is a function of the existing `ErrorCode` taxonomy, so it adds no code and
  removes a judgement call from every retry site. `unknown_outcome` is the G2 case, and it means
  "reconcile before you decide", not "try again".
- The uniform error body in C10 keeps `retryable` as a derived field, so no client changes.

**Components.** `trace-event.md`, `types.md`, `metric.md`, C3, C10.

## G14 — phase gates with bounded rounds and a route

**What refuses it.** C6's funnel has three stages and retries per `Limits.retry`; C9 has gates.
Neither has impeccable's two useful properties: a **route named on repeated failure** instead of
an unbounded retry, and a **verdict pass restricted to the prior fix list** so review cost
cannot grow.

**The adaptation.**

```
funnel_stage event += { attempt: int, route: string? }
OptimizerConfig += stage_policy: { max_attempts: map<stage, int>,     // default 3
                                   route: map<stage, "escalate" | "abandon" | "reparent"> }
PromotionProposal.evidence += disposition: "ship" | "fix" | "rebuild" | "recapture"
ReviewRound { proposal: HashId, round: int, fixes: [HashId],
              verdicts: map<HashId, "resolved" | "partial" | "unresolved">,
              regressions: [HashId], scope: "prior_fixes_only" }
```

- **A stage that fails `max_attempts` times names its route** and stops: `escalate` to the next
  cheapest decisive stage, `abandon` with a typed outcome, or `reparent` and try a different
  parent. Unbounded retry on a candidate that keeps failing the same stage is budget spent on a
  conclusion already reached.
- **`recapture` is the evidence gate.** impeccable's check 0 — malformed evidence returns
  `recapture` and no judgement is made — is our own "a figure with no `n` is not a measurement"
  applied to review. A gate whose inputs are incomplete emits `recapture`, not `fail`: the
  candidate was not judged, and the record must not suggest it was.
- **A review round scores only its own fix list** and names at most a small, fixed number of
  regressions. No new hunt. This is what keeps the human cost of four-eyes approval bounded as
  candidate volume grows.

**Components.** C6 (`stage_policy`), C9 (dispositions and review rounds), `events.md`, C10 (the
operator sees a round, not an endless list).

## G15 — notifications, leases and declared protocol extensions

**What refuses it.** `front.md` has `StageEvent` for streaming and nothing server-initiated.
Async is "only A2A's task lifecycle", MCP is declared synchronous — and MCP has since moved
Tasks into an extension and added an Events extension with webhooks, hour-long leases and a
bounded milestone buffer.

**The adaptation.**

```
Notification { request_id, session?, kind, seq: int, data }
NotificationChannel { transport: "sse" | "webhook", lease_ms: int, buffer: int,
                      delivery: "at_least_once" }
Bundle.manifest.functions[].extensions: map<Name, Version>     // which protocol extensions an
                                                               // adapter version implements
Event += notification_dropped { request_id, from_seq, to_seq, reason }
```

- A bounded buffer is **presented as a buffer**: a dropped notification appends
  `notification_dropped` with the range it lost. A feed that quietly skipped notifications would
  break the one thing a notification is for.
- Leases are renewed or they expire; an expired lease is a delivery failure, not silence.
- `extensions` in the manifest exists because "MCP" is no longer one surface. A deployment that
  advertises Tasks must say which version, and S2's verification checks it the same way it checks
  `hash_spec`.

**Components.** `front.md`, `bundle.md`, `events.md`, C11, C12.

## G16 — a principal dimension

**What refuses it.** `primitive.md`, deliberately: "There is no tenant dimension: a deployment is
the unit of isolation." t3code's `Environment`, turnstone's projects and RBAC, and hermes'
profiles all contradict it, and the whole control-plane category is therefore out of reach.

**This one is a decision, not a defect — and the recommendation is to keep the refusal.** A fleet
control plane is a different product with a different threat model, and bolting a tenant
dimension onto a content-addressed store with per-shard single writers would touch every contract
in the set for a capability PRODUCT.md does not claim.

What the refusal costs, stated plainly so nobody discovers it later: this system cannot be the
thing that runs *other people's* agents, cannot offer per-principal credentials or per-principal
memory scope, and cannot serve a team whose members must not see each other's runs beyond what
role-based suppression already provides.

If that changes, the minimal shape is: a `principal` component on store zone namespaces, a
`Caller.principal` that survives into `Trace` (today only a salted `id_hash` does), and
`MemoryPolicy.scope: principal` from G4 — and nothing else, because anything more becomes a
second product.

---

# Ordering

Dependencies first, leverage second, and nothing adopted that cannot be tested.

| Order | Adaptations | Why here |
|---|---|---|
| 1 | **G13**, **G8**, **G11** | no new behaviour, no new surface: a coverage field, an invariant with an audit trail, one enum. They make everything after them honest |
| 2 | **G1** + **G2** together | the precondition for most of the survey. Never G1 alone: a writable workspace without effect receipts makes C2's retry rule silently wrong |
| 3 | **G7** | once writes exist, a gate is not optional. Its floor is what makes a weaker driver survivable |
| 4 | **G6** | unlocks approval-gated harnesses and τ-bench-shaped evaluation; reuses `Checkpoint`, which already exists and is under-used |
| 5 | **G10** | the highest-leverage *new search axis* on the list: context policy is what long-horizon quality and cost actually turn on |
| 6 | **G3** | delegation, with real budget carve-out. Needs G1/G2 to be worth anything and G7 to be safe |
| 7 | **G4** | durable memory, and the replicate-independence methodology change it drags in. Last of the big ones because it is the one that can quietly invalidate a statistic |
| 8 | **G5**, **G12**, **G15** | integration surfaces. Each is small; each is pointless before the capability it carries |
| 9 | **G9** | decide Option A or Option B. If A, it is a component (C14) and a quarter's work. If B, delete the dead hints |
| — | **G16** | refused, with the cost recorded above |

## What must not be copied

The survey also found three things to leave alone, recorded so they are not adopted by accident:

1. **A bounded replay window as the only history** (t3code). Convenient, and it makes projections
   unrebuildable. Our log keeps events forever precisely so that no figure becomes
   unrecomputable.
2. **An LLM judge as the gate** (several). Ours are flagged, calibrated, expire, and may never
   decide a floor alone. The field is moving the other way; `metric.md`'s rule is better and
   should not be relaxed for reward either (G9).
3. **Mutable in-place memory** (mem0-style). An overwritten memory is a fold nobody can undo. G4
   takes the temporal-edge form instead.
