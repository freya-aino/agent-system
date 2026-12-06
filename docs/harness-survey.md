# Harness survey — structural inspiration for agent primitives

A read of the 2026 harness landscape against **this** data model, done for one reason: to find
the places where our primitives cannot express a thing that works in the field. The test is
stated once and applied to every entry.

> **The test.** Take the harness's behaviour as given. Can it be written down as Units,
> primitives, connectors, `Limits`, metrics, events and bundles as the contracts define them
> today? If it cannot, the baseline data model is wrong at that point, not the harness.

Three verdicts, and nothing in between:

| Verdict | Meaning |
|---|---|
| **buildable** | expressible in today's contracts, without a new type and without weakening an invariant |
| **needs G*n*** | expressible only after the adaptation of that number in `docs/harness-adaptations.md` |
| **refused** | we decline to express it, and the decision is recorded with what it costs |

"needs G*n*" is not a complaint about the harness. It is a defect report against
`crates/contracts/specs/`.

## The axes

Every entry is read on the same six axes, because the comparison is worthless if each entry is
described on its own terms.

1. **Surface** — what it exposes and to whom: OpenAI-compatible HTTP, MCP (client or server),
   A2A, ACP, CLI, SSE, webhooks, agent-to-agent messaging.
2. **Loop** — what makes it better over time, and *what the signal is*: human approval, a
   deterministic scorer, an LLM judge, a paired comparison, a tree search over prompts, a
   gradient, a reward.
3. **State** — what it manages and for how long: conversation rows, compaction, vector or graph
   memory, persistent notes, checkpoints, workspaces, durable workflow history.
4. **Isolation** — where code runs and what stops it: subprocess, container, microVM, approval
   gates, denylists, capability declarations.
5. **Primitives** — the named objects of its data model, verbatim, and how they compose.
6. **Take** — the one structural idea worth copying, or the one that must not be copied.

The five repositories in section A were read directly (READMEs and docs, 2026-12-06). The rest
are read from their own documentation and from the literature, cited at the end. Where a
harness's docs do not answer an axis, the axis says "not stated" rather than being filled in by
inference.

---

# Part 1 — the list

## A. The five read directly

### turnstone (turnstonelabs/turnstone) — self-hosted orchestration for tool-using agents, with a formal loop
- **Surface.** Eight console entry points (`turnstone`, `-server`, `-console`, `-channel`,
  `-admin`, `-eval`, `-optimizer`, `-doctor`). All HTTP under `/v1/`; an SSE feed per workstream
  with `Last-Event-ID` resume and a named event vocabulary (`state_change`, `approve_request`,
  `intent_verdict`, `compaction`, `history_resync`, `replay_truncated`). MCP **client** only; no
  OpenAI-compatible server surface; no A2A. Child workstreams give agent-to-agent
  (`spawn_workstream`, `spawn_batch`, `send_to_workstream`, `wait_for_workstream`).
- **Loop.** Two, kept one-way apart. `turnstone-eval` measures: test cases score a tool-call
  sequence against `expected_actions` under a match mode (`exact`, `ordered_subset`, `subset`,
  `contains_any`), plus `forbidden_actions` and `holdout`. `turnstone-optimizer` modifies: UCB1
  tree search (`R̄ + C·sqrt(ln N / v)`) over an evolution tree of `EvolutionNode`s, where the
  action is an LLM rewriting the developer prompt or the **tool descriptions**, with an observer
  tuning the optimizer's own prompt every third iteration. The signal is the deterministic
  scorer's delta against the parent node. Holdout cases are excluded from optimizer feedback.
- **State.** `ChatSession` per workstream, conversation as database rows (SQLite or Postgres),
  compaction written back as a `role: "system", source: "compaction"` row. Structured `memory`
  entries in the database with `type` and `scope`, indexed body-free into the system prefix.
  `recall` is FTS5 over history. A per-workstream SSE ring with monotonic ids and a
  `handoff_token` binding a rendered transcript to a live cursor.
- **Isolation.** `bash` is a subprocess with a timeout, a blocklist, scrubbed secret-shaped env
  vars and a 256KB output cap — not a sandbox, and the docs do not claim one. The real boundary
  is the **intent judge**: a 36-rule heuristic table, then an optional LLM judge producing an
  `IntentVerdict` (`risk_level`, `confidence`, `recommendation`, `evidence`, `tier`,
  `judge_model`, `latency_ms`), persisted to `intent_verdicts`. Smart Approvals auto-approve a
  parallel batch only if *every* call in it has a completed LLM `approve` at or above 0.95 —
  batch-atomic and fail-closed.
- **Primitives.** `Workstream` / `ChatSession` / `HeadlessSession`, `Node` (placed by rendezvous
  HRW hashing over `(ws_id, live_nodes)`, computed statelessly), `Console`, `task_agent`,
  `ApprovalCycle`, `Tool` (JSON schema plus metadata keys `task_agent`, `coordinator`,
  `auto_approve`, `primary_key`), `Fork`, `Persona`, `Skill`, `Project`, `EvolutionNode`.
- **Verdict.** needs G1, G3, G6, G7, G10.
- **Take.** Three. **The judge merges by `max` and union**, so an LLM reviewer can raise a
  finding a deterministic rule missed but can never hide one it found. **The eval→optimizer
  dependency is one-way** and holdout cases never reach the optimizer. **Effect receipts**
  (`EffectStatus`: none/unknown/partial/rolled_back) record whether an interrupted call's effect
  was observed — we have no field for that at all.

### impeccable (pbakaus/impeccable) — a design vocabulary with gates, run as a skill plus a deterministic engine
- **Surface.** A Claude Code plugin/skill bundle, an npm CLI (`npx impeccable detect src/`, exit
  2 on findings), a per-edit hook that scans every UI file an agent touches before it can call
  the work done, and a browser overlay (`/impeccable live`) that hot-swaps variants and writes
  accepted edits back to source. No MCP, no HTTP API.
- **Loop.** The most explicit staged gate in the survey. A direction round (cards with
  `kind: assigned | dealt | challenger`) → a six-block **direction contract** (THESIS, OWN-WORLD,
  STORY, FIRST VIEWPORT, FORM, FINISH) → comps, one marked `"approved": true` → a measured spec
  → plates → **human component review** ("no page code is written before they accept it") → a
  hero gate at **0.72 overall with no hard veto** → sections, motion, responsive → a
  deterministic detector → a fresh `impeccable-finish-reviewer` returning a `disposition` of
  `recapture | rebuild | fix | ship` → a fix batch → a **verdict pass by the same reviewer that
  scores only the prior fixes** (resolved/partial/unresolved) and names at most three
  regressions, "no new hunt" → documenter → `build-phase finish`. Gates stop after three
  attempts and **name a route** rather than retrying. Check 0 is an evidence gate: malformed
  evidence returns `recapture` and stops, because a matrix built on bad evidence is worse than
  no matrix.
- **State.** Committed: `config.json`, `design.json`, `surfaces/*.md`, PRODUCT.md, DESIGN.md.
  Per-run and gitignored: `review/` captures, `build/state.json`, `spec.json`, `mocks/`,
  `live/manual-edit-events.jsonl`. Handoff between agents is **files on disk and JSON packets,
  not a shared transcript** — the finish reviewer runs with no forked conversation history.
- **Isolation.** None of its own; it runs inside the host agent. Its own README warns that
  installed command hooks run even when the model's own commands are denied.
- **Primitives.** The direction card, the surface brief (with `seed: <16 hex>`),
  `build/state.json` phases (comps, spec, plates, hero, sections, motion, responsive, review)
  with states `closed | skipped | forced`, `spec.json` regions (`plate | image | texture | text
  | control | chrome`), `design.json` schemaVersion 2 with `extensions`, `components[]`,
  `narrative.rules[]`, `seededFrom`, and five named subagents carrying `disallowed-tools` and
  `max-turns`.
- **Verdict.** needs G1, G6, G14. The loop maps cleanly onto C6's funnel; what does not map is
  that a *single candidate* advances through ordered phase gates with bounded correction rounds,
  and that a human acceptance sits inside the pipeline rather than after it.
- **Take.** **A gate that names a route after three failures** instead of retrying, and **a
  verdict pass restricted to the prior fix list**. Both bound review cost structurally. Also:
  the documenter derives the design system from the shipped artifact rather than from
  intentions, which is our "the log is the truth" rule applied to documentation.

### rea (morluto/rea) — reverse engineering as ~100 MCP tools over an evidence ledger
- **Surface.** MCP over stdio by default (`rea mcp`), MCP over Streamable HTTP at `/mcp`
  (`--http`, Host and Origin checked, 403 on mismatch, one client at a time), an environment
  server exposing `/.well-known/agent-env.json`, and 100+ CLI commands with `--json` /
  `--format jsonl`. No OpenAI-compatible surface, no A2A.
- **Loop.** None. There is no learned loop and the docs claim none. Its substitute is
  verification: every conclusion ships with its evidence and its limitations, and
  `compare_functions` / `find_changed_behavior` compare observations rather than scores.
- **State.** A per-connection session with a provider bound until an explicit switch
  (`open_binary`, `close_binary`, `reset_investigation`). An **evidence ledger**: every
  evidence-producing tool returns a canonical record with `evidence_id`, `provenance`,
  `source_closure`, `parent_evidence_id`, `normalized_result` and `raw_result`, exportable and
  importable as a bundle. An **unknowns ledger** of stored open questions with revision history,
  failing stale writes with `revision_conflict`. Snapshots, and an `--snapshot` cache keyed on
  target, operation, parameters, provider and settings all matching.
- **Isolation.** Local-first, user permissions, no sandbox claimed. Static tools state that they
  read without executing; dynamic tools (gdb, Frida, process capture) do run the target.
- **Primitives.** `Evidence` and its fields above, plus `coverage.scope` / `coverage.status`
  (`complete | unknown`), `facet_availability` entries of `{available: true}` or
  `{available: false, reason}`, `residual_unknowns`, `Unknown` with `scope_digest` and
  `expected_revision`, and an error contract carrying `retry_class` ∈ `same_call |
  change_first | never | unknown_outcome`.
- **Verdict.** buildable, read-only and all — **except** that we have nowhere to put its result
  discipline: needs G13.
- **Take.** The strongest external match to our own "absent, not zero". It **refuses to conclude
  equality on incomplete coverage**, distinguishes observed-absent from not-recorded from
  unknown per facet, and tells the caller *how* to retry with `retry_class` instead of a
  `retryable` boolean. Also: oversized results stay server-side as retained evidence and the
  caller gets a bounded summary plus a ready-to-call continuation — a window presented as a
  window.

### hermes-agent (NousResearch) — a general agent whose selling point is a built-in learning loop
- **Surface.** CLI and TUI (`hermes`, `/compress`, `/insights`, `/skills`, `/yolo`), an API
  server naming `/v1/runs`, streaming chat completions and `POST /v1/runs/{id}/approval`; three
  model-side API modes — `chat_completions`, `codex_responses`, `anthropic_messages`; MCP
  **client** (`discover_mcp_tools()`); an **ACP adapter** exposing Hermes as an editor agent over
  stdio/JSON-RPC; messaging gateways (Telegram, Discord, Slack, WhatsApp, Signal); cron.
- **Loop.** Two things called one. At runtime: skills are created from experience and improved
  during use, and the agent writes its own memory through a `memory` agent-loop tool — prompt
  and state changes, not weight changes. For training: **trajectory collection, not training.**
  `batch_runner.py` emits ShareGPT JSONL (`trajectory_samples.jsonl`,
  `failed_trajectories.jsonl`) with keys `conversations`, `completed`, `partial`, `api_calls`,
  `toolsets_used`, `tool_stats`, `tool_error_counts`. The only per-entry quality signals are
  `completed`, `partial` and tool success counts. No reward field, and no trainer in the repo as
  surveyed.
- **State.** `ContextEngine` is an ABC with a default lossy summarising compressor, plus
  Anthropic cache breakpoints; the system prompt is deliberately never mutated mid-conversation,
  to protect the provider's prompt cache. Memory is `MEMORY.md` and `USER.md` behind a pluggable
  provider ABC. Sessions in SQLite with FTS5, and **parent/child session lineage across
  compressions** — a compression links rather than overwrites. Profile isolation via
  `HERMES_HOME`.
- **Isolation.** Six terminal backends (local, docker, ssh, modal, daytona, vercel_sandbox). An
  approval gate with `approvals.mode: smart | manual | off`, fail-closed at 300 s, and
  **per-context unattended defaults** — cron, one-shot and API each default to `deny`, so a
  headless run never hangs on a prompt. Beneath that a **hardline blocklist with no override
  flag**, checked before the approval layer, which `--yolo` cannot reach. Dangerous-command
  checks are skipped entirely under container backends, because there the container is the
  boundary.
- **Primitives.** `AIAgent`, `ToolRegistry` / `ToolEntry` (name, toolset, schema, handler,
  `check_fn`, `requires_env`, is_async), `SessionStore`, `MessageEvent`, `PluginManager`,
  `TodoStore`, `MemoryStore`; agent-loop tools intercepted before registry dispatch
  (`todo_list`, `memory`, `session_search`, `delegate_task`).
- **Verdict.** needs G1, G3, G4, G9, G10.
- **Take.** **Session lineage across compaction** is our genealogy applied to context: a
  compaction is a new state with a parent, not an edit. **`check_fn` gating** drops a tool from
  the advertised schema when its precondition fails, which is the honest version of a tool that
  would error. And the **hardline floor below the approval layer** is exactly the shape G7
  needs: a denial no mode can lift.

### t3code (pingdotgg/t3code) — a control plane that drives other harnesses
- **Surface.** Drives Claude Code, Codex, OpenCode, Grok Build, Antigravity, Kiro, Pi and "any
  ACP agent", through a shared ACP adapter held strictly to the spec with no per-agent branches.
  Exposes **an MCP server** at `/mcp` with OAuth (`t3_thread_launch`, `t3_thread_wait`,
  `t3_thread_read`, `t3_thread_list`), plus MCP Events with HTTPS webhooks, leases up to an hour
  and the latest 1,000 milestones buffered. CLI (`t3 thread start/send --wait`, exit 1 on
  failure, 2 on waiting-for-input), desktop, web and mobile clients over authenticated RPC. It
  does not resell tokens: it drives agents the user is already signed in to.
- **Loop.** None learned. An `evals/` directory exists; the documented discipline is **replay
  fixtures recorded from the real provider and replayed through the real orchestrator, adapter
  and projections**, with hand-written protocol frames discouraged.
- **State.** Event-sourced: commands decide events; an `EventSink` commits events, projections,
  command receipts and outbox effects **in one database transaction**, and effects run after the
  commit through an `EffectWorker`. External I/O is banned from command decisions. The event log
  keeps a bounded replay window, so projections are explicitly *not* rebuildable from zero.
  `Thread` is durable conversation and work history surviving provider process exits; `Session`
  is the attachable, stoppable provider runtime. Checkpoints are **hidden Git refs**, never
  commits on the user's branch, and a revert is refused before touching files if the provider
  cannot roll its own conversation back.
- **Isolation.** Execution stays in the environment that owns the workspace; remote clients may
  not substitute their filesystem or credentials. Four permission modes per thread (Supervised,
  Auto-accept edits, Auto, Full access; new threads default to Full access) with a managed-policy
  cap — and the rule that **T3 never emulates a mode the provider does not enforce natively**; an
  unsupported stored mode falls back to Supervised. Per-instance credentials, with ambient
  credentials the instance did not configure stripped.
- **Primitives.** `Environment` → `Project` → `Thread` → `Turn` → `Run`, with `Worktree`,
  `Session`, `Checkpoint`, `Command`, `Event`, `Command receipt`, `Outbox effect`, `Projection`,
  `Provider` / `Driver` / `Provider instance` / `Adapter`, and `Runtime mode` (permissions) kept
  separate from `Interaction mode` (e.g. planning).
- **Verdict.** needs G1, G3, G6, G7, G11, G12, and G16 if the fleet dimension is wanted.
- **Take.** **Commit-then-effect**: an acknowledgement means intent committed, not work
  finished, and no external I/O happens inside the transaction. **Capability-driven
  orchestration**: clients and orchestration read declared capabilities and never provider
  names, and a provider must turn a capability off rather than fake it. Both are rules we
  already half-hold and should hold explicitly.

## B. Coding harnesses shipped as SDKs

The 2026 shift the source-code study of eleven coding agents names: the harness and the
framework are the same artifact now, and it ships as an importable SDK rather than as a CLI you
drive. Every entry here is defined by writing to a workspace and running a shell, which is the
single thing our model forbids outright.

### Claude Agent SDK — the Claude Code loop as a library
- **Surface.** TypeScript and Python SDK, CLI, MCP client and server, hooks on tool calls and
  prompts, subagents, skills as loadable instruction bundles, a permission mode per session.
- **Loop.** None internal. Improvement is the human's: hooks, skills, CLAUDE.md, and an eval
  suite outside the loop. Compaction and todo state are context engineering, not learning.
- **State.** A session transcript with automatic compaction, a per-project memory file, a todo
  list, a filesystem workspace, git as the checkpoint substrate.
- **Isolation.** The host machine by default, with permission modes and hook-level denial; a
  sandbox is the deployment's job, not the SDK's.
- **Primitives.** Session, turn, tool, subagent, skill, hook, permission mode.
- **Verdict.** needs G1, G3, G6, G7, G10.
- **Take.** **Skills as hashable instruction bundles that expand to their dependencies** is
  already our `skill` primitive (`{instructions, tools, code}`), and it is the right shape.
  Hooks are the part we lack: a deterministic rule that runs *around* a tool call and can refuse
  it is G7.

### OpenHands SDK — an agent server with tracing, MIT
- **Surface.** SDK plus an agent server over HTTP, OpenTelemetry tracing, MCP, container
  runtimes.
- **Loop.** Benchmark-driven, outside the agent: SWE-bench-style scoring of produced patches.
- **State.** Conversation state, an event stream, a workspace in a container, per-conversation
  persistence.
- **Isolation.** Container-per-conversation is the design centre, with a remote runtime option.
- **Primitives.** Agent, conversation, event, action/observation pair, runtime, workspace.
- **Verdict.** needs G1, G2, G12.
- **Take.** **The action/observation pair as the atomic record** is a better trace primitive
  than a tool call for anything effectful: it pairs what was attempted with what was observed,
  which is what G2 needs on a `Span`.

### Pydantic AI — typed agents with four durable-execution backends
- **Surface.** Python SDK, MCP client and server, A2A, AG-UI, an OpenAI-compatible model layer
  across providers.
- **Loop.** None internal; GEPA is integrated as an optimizer over its prompts.
- **State.** Message history with typed dependencies, plus durable execution delegated to
  Temporal, DBOS, Prefect or Restate — the framework declines to own durability.
- **Isolation.** Process-level; sandboxing is the caller's.
- **Primitives.** `Agent`, `RunContext`, a deps type, an output type, toolsets, `ModelRetry`.
- **Verdict.** buildable for the typed-IO core — its output schema is our `SchemaRef` — needs
  G11 for the provider spread and G1 for effectful tools.
- **Take.** **Durability is a seam, not a feature.** Four backends behind one interface is the
  same decision our `Driver` makes for isolation. Our `Checkpoint` is the equivalent seam and it
  is under-used: nothing but preemption calls it.

### LangChain Deep Agents / LangGraph — a graph with a checkpointer
- **Surface.** Python and JS, a server (LangGraph Platform), streaming, MCP adapters, A2A
  through adapters.
- **Loop.** Human-in-the-loop interrupts and an offline eval product; no automatic optimization
  of the graph.
- **State.** The reason it is in this list: **checkpoints at superstep boundaries**, a thread id,
  a store for long-term memory, time travel to a prior checkpoint, interrupt-and-resume.
- **Isolation.** None of its own.
- **Primitives.** `StateGraph`, node, edge, conditional edge, `Command`, checkpointer, store,
  `interrupt`.
- **Verdict.** buildable for the graph — ours is stricter and better specified, with guards,
  reducers, channels, `loop_bound` and happens-before. needs G6 for `interrupt`.
- **Take.** `interrupt` as a first-class graph primitive. A run that **stops and waits for a
  human decision, durably**, is the one control-flow shape our `Graph` cannot express, and the
  gap is not cosmetic: every approval-gated harness in this survey needs it.

### AutoGen / AG2, CrewAI, Microsoft Agent Framework, Google ADK, Strands, Mastra, Vercel AI SDK
One row each; they differ less than their marketing does.

| Harness | Surface | Loop | State | Verdict |
|---|---|---|---|---|
| AutoGen / AG2 | Python/.NET, group chat, nested chats, MCP | none internal; a human-feedback agent | conversation per chat, nested chat stacks | needs G3 — nesting is its core |
| CrewAI | Python, hierarchical and sequential crews, MCP | none internal | task outputs, shared short-term memory, optional long-term memory | needs G3, G4 |
| Microsoft Agent Framework | .NET/Python, A2A, MCP, durability via Dapr | an eval product beside it | thread store, checkpointed workflows | needs G3, G6 |
| Google ADK | Python/Java, A2A-native, MCP, Vertex deployment | eval sets with trajectory matching | session service, memory service, artifact service | needs G4; its trajectory eval is close to our paired comparison but unpaired |
| AWS Strands | Python, Bedrock-first, MCP, A2A | none internal | session repository, conversation manager with sliding-window and summarising strategies | needs G10 |
| Mastra | TS, workflows with suspend/resume, MCP, A2A | evals and scorers in-framework | working memory, semantic recall, suspendable workflow snapshots | needs G4, G6 |
| Vercel AI SDK | TS, provider-agnostic, a tool loop, streaming UI | none | message history; state is the app's | buildable as an adapter shape only |

**Take, collectively.** Every one of them names a **memory service separate from the
conversation** and a **session store separate from the run**. We have neither: our `MemoryPolicy`
dies with the task, by invariant. That is G4, and it is the most-replicated structure in the
field.

## C. Durable execution runtimes

These are not agent frameworks. They are the answer to "what happens when the process dies
mid-run", and in 2026 every serious framework has conceded the question to them.

### Temporal — event-history replay as the execution model
- **Surface.** SDKs in seven languages, a server, and an OpenAI Agents SDK integration GA since
  2026-03-23.
- **Loop.** None. It is a substrate.
- **State.** A full event history per workflow; execution is *replayed* from it after a crash, so
  the code is the state machine and determinism is enforced on the workflow body. Signals and
  queries reach a running workflow from outside; timers survive restarts.
- **Isolation.** Workers are the unit; activities are the effectful parts, retried with
  idempotency left to the author.
- **Primitives.** Workflow, activity, signal, query, update, task queue, event history.
- **Verdict.** buildable in part and **already built in part**: C4's per-shard, gapless,
  hash-chained log with fencing is a stronger substrate than most agent frameworks have. What we
  lack is **a signal into a running run** (G6), and the discipline that a run's code is
  replayable against its own history — our `replay(trace)` only serves recorded provider
  responses.
- **Take.** **The workflow/activity split**: the deterministic part and the effectful part are
  different kinds of object with different retry semantics. Our Node is one kind for both, which
  is exactly why G1 and G2 have to be designed together.

### DBOS, Restate, Inngest, Prefect, Cloudflare Workflows and Durable Objects, Diagrid Catalyst
| Runtime | Shape | Why it is here |
|---|---|---|
| DBOS | durable steps on the Postgres you already run | durability without a second cluster; a drop-in Temporal-Python replacement as of 2026-07 |
| Restate | durable functions plus stateful services, smaller footprint | keyed state per virtual object — a durable identity the agent *is*, not a workflow it runs |
| Inngest | steps as replayable units over events | the event-driven framing matches our log |
| Prefect | task orchestration with caching and retries | result caching keyed on inputs — our `EvalCache` under another name |
| Cloudflare Workflows / Durable Objects | a step-replay engine, and a single-threaded stateful object per id | the Durable Object is the cleanest model of "one agent, one durable identity, one writer" — our shard lease, at agent granularity |
| Diagrid Catalyst 2.0 (2026-07) | durable execution and attestation across ten frameworks | the harness-of-harnesses pattern again; see G12 |

- **Verdict.** buildable as a backend seam; the *pattern* needs G6, and for Durable Objects also
  G4.
- **Take.** **Single-writer-per-identity** is the invariant all of them converge on, and it is
  already ours (`lease` → `Fence`, one writer per shard). Our granularity is the population; a
  long-lived agent with durable memory wants it per agent. That is the natural resharding axis
  when G4 lands.

## D. Protocol surfaces

### MCP, specification 2026-07-28
- **What changed.** The initialize handshake is gone; every request carries its own protocol
  version and client capabilities. Protocol-level sessions and the `Mcp-Session-Id` header are
  removed from Streamable HTTP. Routing headers (`Mcp-Method`, `Mcp-Name`) let a gateway route
  without reading the body. Authorization is aligned to OAuth 2.1 and OIDC. **Tasks moved into
  an extension**, with a poll-based `get` and an `update` method. Roots, Sampling, Logging,
  HTTP+SSE and Dynamic Client Registration are deprecated, with at least twelve months before
  removal. Extensions as of December 2026: MCP Apps stable; Tasks, Events, Skills and Server
  Cards beta or draft.
- **Verdict for us.** `front.md` maps `FunctionDescriptor` → one MCP tool and calls MCP
  synchronous with a deadline. That is now **wrong in two ways**: statelessness leaves our
  `session` mapping with no protocol anchor, and Tasks-as-an-extension is exactly the async path
  we said we would not support on MCP. needs G15.
- **Take.** **Stateless by default, with state as an explicit extension**, is the same decision
  our `FunctionDescriptor.scope: invocation | session` makes. The bundle manifest should name
  which MCP extensions an adapter version implements, because "MCP" is no longer one surface.

### A2A v1.0 (Linux Foundation, April 2026) and ACP
- **A2A.** Agent cards, skills, a task lifecycle (submit → working → input-required →
  completed/failed), artifacts, push notifications; 150+ supporting organisations, under the
  Agentic AI Foundation alongside MCP since December 2025.
- **ACP.** The editor-agent protocol over stdio/JSON-RPC that both t3code and hermes speak; it is
  how one harness drives another's agent as a component.
- **Verdict.** A2A's `input-required` state has **no representation in our `TaskResult`**:
  `completion` is `output | error | limit_exhausted | refused`. needs G6. ACP needs G12.
- **Take.** `input-required` is a *completion value*, not an error. That is the right modelling,
  and it is one enum entry away.

### OpenAI Responses / Conversations, AgentKit, AG-UI, OTel GenAI semantic conventions
| Surface | Structure | For us |
|---|---|---|
| Responses API | server-held conversation state via `previous_response_id`, server-side tools | our `session` mapping already names it; server-held state is G4 at the provider's end |
| AgentKit | a visual builder plus a runtime and evals | the builder is a UI over a graph; our `Graph` is the stricter version |
| AG-UI | a protocol for streaming agent state to a UI | our `StageEvent` is the same object with fewer event kinds; see G15 |
| OTel GenAI semconv | span attribute names for model calls | C12 should emit our `Span` fields under these names rather than inventing a second vocabulary |

## E. Optimizer harnesses — the direct competition to C6/C7

### DSPy + GEPA (Genetic-Pareto; ICLR 2026 oral)
- **Loop.** Reflective prompt evolution: run, read the *textual* feedback of failures, propose a
  mutation, keep a Pareto front across instances rather than a single best, select parents per
  instance. `optimize_anything` generalises the target from a prompt to any text artifact.
  Integrated into MLflow, Opik, Pydantic AI and Google ADK.
- **State.** A candidate pool with per-instance scores, and a reflective trace of what failed.
- **Verdict.** **buildable, and built**: this is C6's `llm_proposed` operator with
  `Provenance.diff_ref`, budgeted by C7. Two gaps remain. Our proposer receives *programmatic*
  trace feedback only, by invariant — and GEPA's whole claim is that the natural-language failure
  text is the signal. And `optimize_anything` optimises artifacts that are not Units, while ours
  must be a Unit to be hashed, varied and scored.
- **Take.** Per-instance Pareto parent selection, which we have in C5's niche caps but do not use
  for proposer parent choice. And the honest reading of the first gap: the invariant is not
  wrong, but it must say *which* text a proposer may see rather than "programmatic only" — a
  checker's failure message is text, and is already allowed.

### AFlow (MCTS over workflows) and ADAS (automated design of agentic systems)
- **Loop.** Tree search over graph edits with UCT selection, scored by an evaluator; ADAS has a
  meta agent write new agent code into an archive.
- **Verdict.** buildable. AFlow is already named in C7's portfolio as a benchmark baseline; ADAS
  is C6's variation operators with an LLM in the write seat.
- **Take.** Nothing we lack. Recorded here so neither is re-invented.

### AlphaEvolve and OpenEvolve
- **Loop.** An LLM writes code, an automated evaluator scores it, evolutionary search runs over a
  program database with island populations and MAP-Elites-style diversity.
- **Verdict.** buildable, and the closest structural sibling to this whole system: a `code`
  primitive is a member, so evolving raw code is evolving a Unit.
- **Take.** Confirmation that archive-plus-islands is the right substrate. Nothing to change.

### Darwin Gödel Machine, Huxley-Gödel Machine, and the 2026 self-improvement literature
- **Loop.** DGM rewrites its own coding-agent code and validates each change on coding
  benchmarks, keeping an archive instead of requiring a proof of improvement. The Huxley-Gödel
  Machine replaces the per-candidate score with a **clade-level productivity metric**. RRSI adds
  regularisation to stop the harness drifting. A 2026 survey formalises the loop as: evaluate on
  benchmarks → promote the best agent to meta-agent → an archive-analysis sub-agent proposes an
  improvement → verify independently.
- **Verdict.** **buildable — this is us.** `SubtreeStats` (`n_descendants`,
  `improvement_over_u`, `discounted_sum`, `shrinkage_n0`) with inverse-propensity weighting *is*
  clade productivity, and C7's adoption rule — five campaigns, paired, Holm-corrected — is the
  independent verification the survey asks for and most systems skip.
- **Take.** We are ahead on the statistics and behind on the subject: DGM edits a coding agent
  that writes files and runs tests, and we cannot express a coding agent at all (G1). The
  harness-evolution benchmark literature exists precisely because self-modifying harnesses
  overfit their own benchmark; our `held_out` and `adversarial` `VariantRef` kinds answer it — as
  long as G8's leak rule is enforced.

## F. RL training harnesses — where the loop reaches the weights

| Harness | Structure | What it forces on us |
|---|---|---|
| verl | HybridFlow controller, 3D-HybridEngine moving weights between training and generation | a `Budget` with no compute term cannot compare a training method against a prompt method at equal cost |
| Agent Lightning v1.0 | decouples agent execution from training behind an **LLM endpoint proxy**; LightningRL does hierarchical credit assignment over multi-turn traces; ~3,500 lines | the proxy is our broker. Our traces are richer than the trajectories it consumes. We have the harder half already |
| SkyRL / SkyRL-Agent | long-horizon agent RL with bash and SQL tools in containers | the environment is a container with write access — G1 again, as the precondition of training |
| ART + RULER | an agent RL trainer with an LLM-judge relative reward | a judge-derived reward; our `judge_units` are flagged and may never gate alone, which is the right rule and should extend to reward |
| rLLM, AReaL 2.0, VerlTool, QwenGyre, LEGO-RL | async OpenAI-compatible rollout engines, tool-use RL, elastic long-horizon training, harness-native RL | all adopt the endpoint-proxy pattern; LEGO-RL trains *the harness's* policy rather than a bare model |
| TRL (GRPO/PPO) | the reference implementations | the method names that belong in `MethodRef` if weight training is adopted |

- **Verdict.** needs G9 — the one adaptation that may enlarge the component set rather than
  extend a contract.
- **Take.** Three things are already in place and should be said out loud: `BlobClass` already
  contains `model_state`; `ValueModel.kind` already contains `"nn"`; and every model call already
  goes through a broker, which is the interception point each of these frameworks builds for
  itself. What is missing is a `ModelRef` that can name a checkpoint we own, a reward attributed
  to spans, and a compute term in `Budget`.

## G. Memory and state systems

| System | Model | Verdict |
|---|---|---|
| Letta (ex-MemGPT) | tiered memory the agent edits itself, with archival storage; adopting it means adopting its runtime | needs G4 — and, since "the agent manages its own memory" is a write tool, G1-shaped too |
| mem0 | extracted facts as vector memories, updated in place | needs G4 |
| Zep / Graphiti | a temporal knowledge graph: facts are time-bounded relationships, not overwrites | needs G4; the temporal-edge model is the one that preserves "absent, not zero" |
| Cognee, LangMem | pipeline-built graphs, and prompt-level memory | needs G4 |
| AWS AgentCore Memory and other provider-managed stores | server-held memory behind an API | needs G4 and G11 |
| Honcho | dialectic user modelling, as used by hermes | needs G4 |

- **The shared structure.** All of them separate **what happened** (the transcript) from **what is
  remembered** (a derived, mutable store), and all make the remembered part durable beyond any
  run.
- **Take, and the trap.** Durable memory destroys replicate independence. Two runs of one Unit
  sharing a memory state are not two samples; `Distribution.effective_n` exists for exactly this
  kind of correlation, and `Evaluation` must say whether memory is reset per task, per suite or
  carried. Zep's time-bounded facts are the right default over mem0's in-place update, because an
  overwritten memory is an unrecoverable fold.

## H. Evaluation harnesses

| Harness | Structure | Verdict |
|---|---|---|
| Inspect AI (UK AISI) and its sandboxing toolkit | the harness runs *outside* the sandbox and sends commands in; sandbox providers are plugins (Docker, Modal, Daytona); adopted by CAISI, METR and Apollo | buildable, and **this is our architecture**: C2 outside, the driver inside, `call_node` across the boundary |
| Harbor, the official Terminal-Bench 2.0 harness (89 tasks) | Docker locally, the same command against a cloud provider | needs G1: the task *is* a terminal with writes |
| SWE-bench and SWE-bench Pro | a patch is submitted and graded by running tests | needs G1, G2; the patch is a `BlobClass::diff`, which we already have |
| τ-bench and its successors | dual-control conversations against a simulated user and a database with write effects | needs G1, G6 |
| WebArena / BrowserGym | stateful websites, success measured by the resulting state | needs G1 |
| GAIA, AgentCompass, Harness-Bench | capability suites and harness-level comparison; Harness-Bench compares harnesses on tool orchestration, state management and recovery | buildable; Harness-Bench is the comparison C7's adoption rule wants, and belongs in a `Dataset` |
| promptfoo, Braintrust, Langfuse, Phoenix | eval and tracing products | buildable; C12's territory |

- **Take.** The finding that matters more than any single harness: in a 2026 investment-banking
  benchmark the choice of harness moved *runtime and cost substantially and quality modestly*,
  and no harness won across both models. That is a direct argument for our parsimony objectives
  and against a single-score leaderboard — and the argument that `size_metrics` and the cost
  objectives are not a nicety.

## I. Sandbox substrates

| Substrate | Boundary | For us |
|---|---|---|
| E2B, Modal Sandboxes, Daytona, Vercel Sandbox | hosted microVMs or containers, provisioned per rollout | the `Driver` contract's `prepare`/`start`/`kill` already *is* this interface; each is a driver |
| Firecracker | a microVM with snapshot-restore | our production driver as specified; still blocked on a guest that speaks vsock |
| gVisor | syscall interception | a weaker-than-microvm driver, needing `allow_weaker_isolation` |

- **Verdict.** buildable. The `Driver` contract needs no change for any of them. It needs G1's
  capability set, so that a sandbox with a writable workspace is expressible at all.
- **Take.** Fresh provisioning per rollout is what every RL paper does, and `restore` from a warm
  snapshot is the cheaper form of the same guarantee. Nothing to change.

---

# What the survey confirms we already have

Listed because a gap list read alone would be misleading. On these points the contracts are at
or ahead of the field:

1. **Event-sourced truth with per-shard gapless ordering, hash chaining and fencing.** t3code is
   the only harness here with the same discipline, and its log keeps only a bounded replay
   window, so its projections cannot be rebuilt from zero. Ours can.
2. **Content addressing of everything behavioural.** No surveyed harness can tell you that two
   agents are the same agent.
3. **Paired statistics as a precondition for a claim.** Most harnesses compare two means.
   `PairedComparison`, `effective_n`, Holm correction and alpha spent across funnel stages have
   no counterpart in the field outside the eval literature.
4. **Subtree credit with inverse-propensity weighting.** The Huxley-Gödel Machine's 2026
   contribution, already specified in `archive.md`.
5. **A quality-diversity archive with non-uniform bins and statistical cell replacement.**
   AlphaEvolve-shaped, with dominance judged on distributions rather than point estimates.
6. **Equal-budget comparison under one pinned price table.** The rule that makes a method claim
   mean anything. Absent everywhere else, and the reason G9 must add a compute term rather than
   hand-wave training cost.
7. **Run classes with strict priority and preemption-with-checkpoint.** No agent harness surveyed
   distinguishes a client's run from the system measuring itself.
8. **Zone separation, with a signed and pulled bundle as the only crossing.** The control-plane
   harnesses all have an inbound write path into production.
9. **Declared, closed capabilities.** t3code arrives at the same rule from the other direction —
   "never fake a capability the provider does not enforce" — and it is worth adopting verbatim.

The adaptations are in `docs/harness-adaptations.md`. They are ordered, and each one names the
contract it changes and the invariant it must not break.

---

# Sources

Read directly, 2026-12-06: the READMEs and docs of
[turnstone](https://github.com/turnstonelabs/turnstone),
[impeccable](https://github.com/pbakaus/impeccable),
[rea](https://github.com/morluto/rea),
[hermes-agent](https://github.com/NousResearch/hermes-agent) (plus its docs site) and
[t3code](https://github.com/pingdotgg/t3code).

Landscape and protocol:
[Harness Engineering: a source-code study of eleven coding agents](https://arxiv.org/pdf/2609.00006),
[Harness-Bench](https://arxiv.org/pdf/2605.27922),
[Work Agents: Systems, Capabilities, and Optimization](https://arxiv.org/pdf/2610.35845),
[BankerToolBench](https://arxiv.org/pdf/2604.11304),
[Best Python agent harnesses in 2026 (Pydantic)](https://pydantic.dev/articles/best-python-agent-harnesses),
[the MCP 2026-07-28 specification](https://blog.modelcontextprotocol.io/posts/2026-07-28/),
[what it changes](https://aaif.io/blog/mcp-2026-07-28-whats-changing-and-how-to-migrate),
[the MCP extension map, December 2026](https://dev.to/agentiknet/the-real-map-of-mcp-extensions-4-december-2026-5agd),
[A2A at the Linux Foundation](https://www.linuxfoundation.org/press/linux-foundation-launches-the-agent2agent-protocol-project-to-enable-secure-intelligent-communication-between-ai-agents),
[A2A's first year and v1.0](https://www.linuxfoundation.org/press/a2a-protocol-surpasses-150-organizations-lands-in-major-cloud-platforms-and-sees-enterprise-production-use-in-first-year),
[governance gaps in MCP, A2A and ACP](https://arxiv.org/pdf/2606.31498).

Optimization and self-improvement:
[GEPA](https://arxiv.org/pdf/2507.19457v2),
[dspy.GEPA](https://dspy.ai/api/optimizers/GEPA/overview/),
[the gepa engine and optimize_anything](https://github.com/gepa-ai/gepa),
[Darwin Gödel Machine](https://arxiv.org/abs/2505.22954),
[Self-Improvements in Modern Agentic Systems: a survey](https://arxiv.org/pdf/2607.13104),
[Hierarchical Self-Improvement: task-specific evolvable agent harnesses](https://arxiv.org/pdf/2608.08466),
[RRSI](https://arxiv.org/pdf/2609.24972),
[Rethinking the evaluation of harness evolution](https://arxiv.org/pdf/2607.12227),
[Safety must survive self-improvement](https://arxiv.org/pdf/2610.01073).

RL:
[Agent Lightning](https://arxiv.org/pdf/2508.03680),
[Agent Lightning v1.0](https://huggingface.co/papers/2608.17528),
[LEGO-RL](https://arxiv.org/pdf/2608.17393),
[QwenGyre](https://arxiv.org/pdf/2609.33848),
[VerlTool](https://arxiv.org/pdf/2509.01055),
[the landscape of agentic RL: a survey](https://arxiv.org/pdf/2509.02547).

Durability, memory, evaluation and sandboxes:
[durable execution compared](https://hackernoon.com/durable-execution-for-ai-agents-langgraph-dbos-inngest-and-temporal-compared),
[Pydantic AI durable execution](https://pydantic.dev/docs/ai/capabilities/durable_execution/overview/index.md),
[Diagrid Catalyst 2.0](https://siliconangle.com/2026/07/28/diagrid-catalyst-2-0-adds-durable-execution-10-agent-frameworks/),
[ignoring durability in agent workflows (Thoughtworks Radar)](https://www.thoughtworks.com/radar/techniques/ignoring-durability-in-agent-workflows),
[agent memory frameworks compared](https://machinelearningmastery.com/the-6-best-ai-agent-memory-frameworks-you-should-try-in-2026/),
[Letta vs Zep/Graphiti vs mem0](https://dev.to/agdex_ai/letta-vs-zepgraphiti-vs-mem0-choosing-an-ai-agent-memory-architecture-155a),
[the Inspect sandboxing toolkit](https://aisi.gov.uk/blog/the-inspect-sandboxing-toolkit-scalable-and-secure-ai-agent-evaluations),
[inspect_evals](https://github.com/UKGovernmentBEIS/inspect_evals/wiki),
[Harbor](https://github.com/harbor-framework/harbor).

Vendor roundups were used for names only and were not relied on for structure.
