# The management interface: what it is for

> A feed that quietly skipped events would make the one thing a dashboard is for —
> **noticing** — unreliable.
>
> — `crates/s1/src/feed.rs`

S1 evolves agents, archives them, proposes changes, gates them and records every
step in an append-only, hash-chained log. S2 serves what was approved and mutates
nothing. This interface is the **decision surface over that log**: it exists to turn
evidence into four acts, to make each act hard to perform wrongly, and to make it
impossible to perform unattributably.

It is an operations surface for a system that **spends real money to change
itself**. Its job is to show the trade-offs the system is making *without
flattening them into a score*.

S2 has no UI. Nothing here calls a deployment: every action changes S1 state or
produces a signed artefact a deployment pulls.

## The four acts

| Act | Role | What must be on screen before the click |
|---|---|---|
| **Incorporate a candidate** | approver | Every gate the change class requires, *including the ones nothing has run* (`result: null`) — those are precisely why a verdict is inconclusive. Each statistic with its `n`. Live and inbound evidence kept apart, because a gate judged on production evidence and one judged on inbound evaluation are different claims. `blocked_by`. Who proposed it, because `four_eyes` is on by default and self-approval is refused by comparing the decider against the proposal's provenance. |
| **Issue an allocation policy** | admin | The **diff** against what is in force, not the new value alone. Who signs. Which instances have picked up which version — adoption lag is how you learn a policy did not land. And that S2 *pulls*: there is no inbound control path into a deployment. |
| **Stop the system** | operator (engage), admin (release) | The scope — global, experiment, lineage or bundle, not merely global. What is in flight inside that scope right now: queue depth **with reserved cost**, because jobs differ by orders of magnitude in spend and depth alone says nothing about what is about to be spent. The engagement history, so a second switch is not stacked by accident. |
| **Spend money** | operator | Reserved cost *before* dispatch, not spend after. The budget's remaining headroom and whether a soft cap is already crossed. The lineage root and config hash the run will be reproducible from. |

## The three states of knowledge

- **Now** — what is serving, what is breaching, what is stuck, what is engaged.
- **Why this object is as it is** — per-subject history: this Unit's lineage, this
  proposal's gates, this deployment's rollout, this cell's elite succession.
  Reachable from every hash on every page.
- **Who decided, and under what** — the four-eyes record: approvals, rejections,
  kill switches and policy issuance, filtered by actor over a time range. This is
  what an operations team is audited on.

---

## The rules

These are not style. They are the product, and they are enforced in the service as
well as here. Each is stated as an acceptance criterion.

### 1. No bare numbers
A mean over three runs and a mean over three hundred are different claims.

- A fitness figure renders **only** with its `n`. `lib/Distribution.svelte` refuses
  to render without one — that refusal is the point, because it makes an
  under-evidenced comparison impossible to show by accident.
- `n` below 20 is marked, so the reader's confidence tracks the evidence rather than
  the rendering.
- **No chart may render a figure without `n`.** A charting component that can draw a
  confident-looking mark over one sample is not admissible here, whatever its other
  merits.

### 2. No payload view
Live evaluation keeps no data. There is no payload to leak because S1 never receives
one.

- The event surfaces show kinds, subjects, sequences and the small `data` objects the
  event kinds define.
- A `no_sample` run shows content-free fields only — **for every role, including
  admin**, because the payload does not exist. This is never presented as a
  permission the viewer lacks.

### 3. No permission is guessed
- Controls are **never** hidden or disabled by role. The request is sent and the
  service's refusal is rendered, because the refusal names the role it would need
  and is more informative than a greyed-out button.
- A UI that guessed would eventually guess differently from the service, and the
  disagreement would be invisible.
- Role information is used for **annotation only** — "approve · needs approver; you
  are operator" — derived from the service's own answer, never from a table here.
  The button stays live.

### 4. Projections are never truth
The log is the source of truth; every read model is a fold of it.

- Every panel states what it is and when it was read: *"a fold of the log, as of
  &lt;t&gt;"*.
- Every bounded window says it is a window, never implying it is the history:
  `feed::WINDOW = 1000` events, `CAPACITY_WINDOW = 240` samples, `CELL_HISTORY = 8`
  elites, `READ_PAGE = 1000`.
- `lagged` renders an explicit boundary — never a silent gap. `unhonoured` is the cue
  that a filter needs the store rather than the window. `ignored` says which keys the
  service did not understand.

### 5. Always show why
- The capacity controller's `reason`. A low internal share because the SLO is tight
  and a low one because the ceiling is binding call for **opposite actions**.
- The gate's `blocked_by`, and the gates with no result.
- The refusal's `code`, its HTTP status, and the role it needs.
- A retry button appears only where the service said `retryable`: "overloaded, try
  again" and "forbidden" are different situations, and one "something went wrong"
  would hide which this is.

### 6. Absent, not zero
A generalisation of rule 1, matching `obs::scrub`'s suppression semantics: an
unoccupied archive cell, a row withheld under the k-anonymity floor, a gate with no
result, a member with no `n` — each renders as **absent, with its reason**. Never as
`0`, which is a measurement.

### 7. No view is a dead end
Every hash, proposal id, shard, actor and event kind links into the view that
explains it.

---

## Views

| View | Question it answers | Roles | Reads | Mutations |
|---|---|---|---|---|
| **Overview** | What needs me, right now? | all | `/healthz`, `/promotions`, `/killswitch`, `/budgets`, `/jobs`, `/policy`, `/deployments` | none — every tile deep-links |
| ~~**Served surface**~~ | *Withdrawn: nothing in this system can answer it. See below.* | — | — | — |
| **Live members** | Who is serving, which candidates are being measured on the live system, and what is each one's fitness with `n`? | viewer, operator | `/deployments`, `/deployments/{root}/members` | drain |
| **Archive** | How much of the descriptor space have we reached, and who holds each cell? | viewer | archive view | none |
| **Campaigns** | What is the meta-optimizer spending, under which method, and is it plateauing against its baseline? | viewer | campaign + RL state | none |
| **Promotions** | What is waiting to be incorporated, on what evidence, and what still blocks it? | viewer, approver | `/promotions` | — |
| **Promotion detail** | Should I incorporate *this one*? | approver | `/promotions/{id}` | approve, reject |
| **Allocation** | What shares and bounds are in force, what would change, who signed it, and which instances have picked it up? | viewer, admin | `/policy` | issue, auto-incorporate |
| **Capacity** | Is front-facing p99 under target, how much capacity is internal work getting, and **why** did the controller settle there? | viewer | `/deployments[].capacity` | none |
| **Experiments** | What is running, what is queued, what did it cost — and start one | operator | `/experiments`, `/jobs`, `/budgets` | submit, pause, resume, cancel |
| **Budgets** | Where is the money going, and what caps are in force? | operator | `/budgets` | set budget |
| **Safety** | What is stopped, by whom, and what is drifting? | operator, admin | `/killswitch`, `/healthz`, `/jobs`, `/experiments` | engage (full scope picker), release |
| **Audit** | What happened; what happened to *this*; who decided? | all | `/events` (the window) + `/events/history` (the log) + the live feed | none |
| **Lineage & Unit** | Where did this come from, what came of it, and what *is* it? | viewer | `/lineages/{root}`, `/units/{hash}` | none |

### Two views read more than they own, because the act requires it

`Experiments` reads `/budgets` and `Safety` reads `/jobs` and `/experiments`, and
neither read belongs to the view's own question. Both are there because the act's
own checklist is above:

- **Spend money** requires the budget's remaining headroom and whether a soft cap is
  already crossed, *before* the dispatch. A submit form that sent the reader to
  Budgets in another tab to find the headroom would be the act without the evidence
  the act is defined by.
- **Stop the system** requires what is in flight inside the scope, as queue depth
  with reserved cost. `/jobs` publishes depth per **shard** and carries no
  experiment, lineage or bundle dimension, so an experiment or lineage scope's figure
  is the depth of the shard its experiments own — an **upper bound**, labelled as
  one — and a bundle scope has no figure at all. That last one is absent with its
  reason and never a zero: a bundle switch revokes a published bundle in the
  registry, and a queue of nothing is a different claim from a quantity this node
  does not hold.

A third reading would settle the second honestly: a per-scope depth on `/jobs`. Until
then the upper bound is on screen as an upper bound, which is the rule-6 shape for a
figure that is known to be imprecise rather than absent.

### The Served surface view is withdrawn

**A decision, for whoever picks the view back up, not a discovery about the UI.**
"What can the outside world actually call" has no answer in this system, and the view
rendered its absence as though a deployment would eventually fill it.

A served surface may only be derived from a bundle the system actually published —
never from config, never from a candidate's own `functions`, because a candidate
serves nobody. No running S1 holds a published bundle: `Loops::build_bundle` refuses
every build for want of a router Unit and a default generalist that no seed set ships
(`crates/s1/src/promote.rs`, `build_unavailable`), no route accepts a bundle, and S1
has no registry reader. `Projections::set_surface` therefore has no caller outside a
test, `GET /deployments/{root}/functions` answers `{"functions": []}` in every running
S1, and `/deployments` — which *is* fed, from `POST /telemetry` — carries `bundle`,
`adapter` and `isolation_level` and no `FunctionDescriptor`. Four of the row's own
fields (`adapter`, `adapter_version`, `auth_mode`, `quota_per_caller`) have no
producer anywhere in the workspace.

What would restore it is in `crates/s1/src/readmodel.rs`, on `set_surface` and on the
`#[ignore]`d `the_served_surface_comes_from_a_bundle_the_system_published`. Until
then the question belongs to `docs/roadmap.md`, not to a tab.

**Removed**: `web/src/views/Served.svelte`, its `served` entry in
`web/src/lib/router.js` and `web/src/App.svelte`, its row in `web/README.md`'s view
table, the `['served', 'Served surface']` case in `web/tests/e2e/shell.spec.js` — and
the Served surface panel on `web/src/views/Overview.svelte`, which the list above
missed. That panel counted `functions` across the fleet and said in prose that
`set_surface` has no caller, which is accurate and still spent a tile on the triage
view for a question nothing can answer. `GET
/deployments/{root}/functions` stays routed: the route table is pinned by
`the_document_covers_exactly_the_routes_the_router_serves`, and removing a route is a
separate change in `crates/s1/src/api.rs`.

### The live feed's place

Not a sidebar strip. Three placements:

1. **A header indicator** — connected / reconnecting, the current cursor, and
   `lagged`. The one always-visible artefact, because "am I seeing events at all" is
   the only question a strip answered usefully.
2. **Audit**, full width, as a query over the real grammar: `kind`, `subject`,
   `actor`, `experiment`, `seq=from..to`, `ts=from..to`, and repeated
   `data=<path>:<op>:<value>` — over two sources that serve one row shape: the live
   window, which says it is `feed::WINDOW = 1000` events, and `/events/history`,
   which carries the shard's log `head` and is the evidence that it is not a window.

**The tail drawer was built and then withdrawn** (2026-12-07). It was twelve lines
of a thousand, openable from the indicator, and it answered "why did the number just
change" only for a reader who already knew which number. Audit answers that question
with the filter in the URL, so the drawer's cost — a fifth of a dense screen, a
second place the lines are rendered, and a second thing to keep honest about `lagged`
— bought a weaker version of a surface that now exists. The indicator stays, and it
is a link to Audit.

The feed is also the **invalidation signal**: a view declares an interest set of
kinds, and an arriving event of that kind refetches it. That gives "nothing is
cached across a mutation" an enforcement independent of polling cadence.

A saved query is a URL, which is also how an operator pastes one into an incident
channel. There is no saved-query storage.

## Roles

`viewer < operator < approver < admin`, ordered: a later role has every earlier
role's rights (`crates/s1/src/auth.rs`). The service authorises from the route's own
declared action. This interface never reimplements that table.

Only `/healthz`, `/openapi.json` and the static assets are public. **Everything else
needs a token, the event stream included** — it is a read like any other, and being
served outside the dispatcher is a statement about who holds the connection, never
about who may read.
