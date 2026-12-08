// The mocked S1.
//
// The point of intercepting rather than running the binary: the rules this
// interface exists to enforce are mostly about what the *service refuses*, and a
// dev binary with the four fixed dev tokens never refuses anything. A 403 naming
// the role it needs, a 429 that says it is retryable, a `lagged` frame, a gate with
// no result — each is a response, and a response is the one thing a test can hand
// the UI directly.
//
// Every body is a golden fixture generated from Rust (`tests/fixtures/*.json`), so
// the shapes here cannot drift from the shapes S1 serves.
//
// Two bodies are composed from the Rust *types* instead, and they are the only two:
// `/lineages/{root}` and `/units/{hash}` are served by the HTTP layer out of C4,
// not by `Service::handle`, which is the entry the golden generator drives. A golden
// file for either needs the binary up against a store holding objects and genealogy
// edges, which is the same thing the `@live` tier is waiting on. Until then
// `lineageOf` and `unitAt` are hand-written against `LineageEdge` and
// `agent_contracts::unit::Unit`, and they are the one place to delete when that
// exists.
import { readFileSync } from 'node:fs'

/** The four dev tokens are literals, not secrets (`crates/s1/src/bin/s1.rs`). */
export const TOKENS = {
  viewer: 'dev-viewer-token',
  operator: 'dev-operator-token',
  approver: 'dev-approver-token',
  admin: 'dev-admin-token',
}

/** A golden fixture. `_note` marks a file the generator has not written yet; it is
 * for the reader and never for the UI, so it is dropped here. */
export function fixture(name) {
  const url = new URL(`../fixtures/${name}.json`, import.meta.url)
  const parsed = JSON.parse(readFileSync(url, 'utf8'))
  delete parsed._note
  return parsed
}

// A pending proposal, composed rather than golden.
//
// `agent-s1 --dev` sets `search: None`, so the binary the generator runs against
// has no promotion queue and `promotions.json` is honestly empty. The incorporate
// workflow is the main thing this interface is for, so the queue is composed here
// from the shape `/promotions` serves — and only here, so there is one place to fix
// when a seeded fixture binary exists (see tests/README.md).
const COMPOSED_PROPOSAL = {
  candidate: 'sha256:0101010101010101010101010101010101010101010101010101010101010101',
  proposal: 'sha256:0505050505050505050505050505050505050505050505050505050505050505',
  class: 'behaviour',
  inbound_gates: 3,
  live_gates: 1,
  decisions: 0,
  effect: [],
  blocked_by: [],
}

/** The promotion queue, with one gate that passed, one nothing has run, and one
 * judged on seven samples. Those three are the cases rules 1, 5 and 6 are about. */
export function promotionsWithGates() {
  const golden = fixture('promotions')
  const template = golden.pending[0] ?? COMPOSED_PROPOSAL
  return {
    ...golden,
    pending: [
      {
        ...template,
        effect: [
          { gate: 'regression', result: 'pass', statistic: 0.82, threshold: 0.75, n: 120 },
          // The gate the class requires and nothing has run. It is why the verdict
          // is inconclusive, so it is listed rather than omitted.
          { gate: 'cost', result: null, statistic: null, threshold: null, n: null },
          { gate: 'latency', result: 'inconclusive', statistic: 0.41, threshold: 0.5, n: 7 },
        ],
        blocked_by: ['cost: no result'],
      },
      {
        ...template,
        candidate: 'sha256:0202020202020202020202020202020202020202020202020202020202020202',
        proposal: 'sha256:0606060606060606060606060606060606060606060606060606060606060606',
        effect: [
          { gate: 'regression', result: 'pass', statistic: 0.9, threshold: 0.75, n: 120 },
        ],
        blocked_by: [],
      },
    ],
  }
}

/**
 * One promotion, whole, under the id that was asked for.
 *
 * `promotion.json` is golden: a proposal put on the queue through `Promotions`'
 * own API and then read over HTTP, so every field is the service's. The one thing
 * substituted here is `proposal`, which has to echo the id in the URL — the detail
 * view compares the two and refuses to draw one proposal's gates under another's
 * hash, which is the misreading the whole route exists to prevent.
 */
export function promotionDetail(id, overrides = {}) {
  return { ...fixture('promotion'), proposal: id, ...overrides }
}

/**
 * A genealogy, composed.
 *
 * There is no golden file for this one and there cannot be yet: `/lineages/{root}`
 * and `/units/{hash}` are served by the HTTP layer out of C4, not by
 * `Service::handle`, which is the entry `crates/s1/tests/web_fixtures.rs` drives.
 * A golden file would need the binary up against a store holding objects and edges.
 * The shapes are `LineageEdge` (`crates/store/src/graph.rs`) and the body
 * `lineage_of` builds (`crates/s1/src/bin/s1.rs`); nothing else is invented.
 *
 * `index: 0` is the lineage parent and a higher index is a recombination parent,
 * which is genealogy and not lineage. Both are here because the view draws them
 * differently.
 */
export function lineageOf(root, overrides = {}) {
  const other = 'sha256:0707070707070707070707070707070707070707070707070707070707070707'
  const seed = 'sha256:0303030303030303030303030303030303030303030303030303030303030303'
  const parent = 'sha256:0404040404040404040404040404040404040404040404040404040404040404'
  const child = 'sha256:0808080808080808080808080808080808080808080808080808080808080808'
  const provenance = 'sha256:0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a'
  return {
    unit: root,
    lineage_root: seed,
    ancestors: [
      { child: root, parent, index: 0, provenance, hop: 1 },
      { child: root, parent: other, index: 1, provenance, hop: 1 },
      { child: parent, parent: seed, index: 0, provenance, hop: 2 },
    ],
    children: [{ child, parent: root, index: 0, provenance, hop: 1 }],
    ...overrides,
  }
}

/**
 * One Unit, composed from `agent_contracts::unit::Unit` for the same reason
 * `lineageOf` is. `hash` is filled in from the address, which is what `unit_of`
 * does — an object's identity is not a field inside it.
 */
export function unitAt(hash, overrides = {}) {
  const schema = 'sha256:00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff'
  const member = 'sha256:0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b'
  const metric = 'sha256:0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c'
  return {
    kind: 'unit',
    object: {
      level: 2,
      kind: 'agent',
      role: 'subject',
      functions: [
        {
          name: 'answer',
          description: 'one turn, one answer',
          input: schema,
          output: schema,
          completion: 'output',
          scope: 'invocation',
        },
      ],
      members: { subject: member },
      interface: { inputs: [{ name: 'prompt', schema }], outputs: [{ name: 'answer', schema }] },
      memory: { kind: 'none' },
      policy: { max_tokens: 4096, max_cost: 0.02 },
      metrics: [metric],
      labels: ['seeded'],
      hash,
      ...(overrides.object ?? {}),
    },
    ...(({ object, ...rest }) => rest)(overrides),
  }
}

/**
 * The experiment list with one of each state the UI offers a control for. Both of
 * the generator's experiments are `queued`, so nothing there is resumable and the
 * pause and resume controls could not both be on screen at once.
 *
 * **Only `state` and `detail` are changed.** Each experiment keeps its own shard,
 * because Safety derives what is in flight inside an experiment's scope from the
 * shard that experiment owns, and two experiments rewritten onto one shard would
 * make the scope's depth and the node's depth the same number — a fixture that
 * cannot tell a correct derivation from a wrong one.
 */
export function experimentsInEveryState() {
  const golden = fixture('experiments')
  const [first, second] = golden.experiments
  if (!first) return golden
  return {
    ...golden,
    experiments: [
      { ...first, state: 'running' },
      ...(second ? [{ ...second, state: 'paused', detail: 'held by an operator' }] : []),
    ],
  }
}

/**
 * The golden fleet, with `change` applied to each member of each deployment.
 *
 * Live members and Capacity read **one** resource: `GET /deployments` answers full
 * `DeploymentView`s, members included
 * (`crates/s1/src/readmodel.rs`). So a case about a member is composed here, in the
 * deployment that holds it — overriding `/deployments/{root}/members` would compose
 * a case against a route no view calls any more, and the test would pass while the
 * page showed the golden figures.
 *
 * @param {(member: any) => any} change
 * @param {{bundle?: string}} [over] Fields to replace on each deployment.
 */
export function fleetWithMembers(change, over = {}) {
  const golden = fixture('deployments')
  return {
    deployments: golden.deployments.map((deployment) => ({
      ...deployment,
      ...over,
      members: deployment.members.map((member) => ({ ...member, ...change(member) })),
    })),
  }
}

/** The service's uniform error body. `retryable` is the service's word, not ours. */
export function refusal(code, detail, retryable, needs) {
  const error = { code, detail, retryable }
  if (needs) error.needs = needs
  return { error }
}

/** SSE frames as the wire carries them.
 *
 * Written out by hand on purpose. A helper that named every frame after its kind
 * is exactly the bug `feed.spec.js` guards against: `onmessage` only fires for an
 * unnamed frame, so a feed where every frame had `event: <kind>` delivered nothing
 * and the strip was permanently empty while the connection looked healthy.
 */
export function sse(frames) {
  return (
    frames
      .map((frame) => {
        const lines = []
        if (frame.comment) lines.push(`: ${frame.comment}`)
        if (frame.id != null) lines.push(`id: ${frame.id}`)
        if (frame.event) lines.push(`event: ${frame.event}`)
        if (frame.data !== undefined) {
          const body = typeof frame.data === 'string' ? frame.data : JSON.stringify(frame.data)
          lines.push(`data: ${body}`)
        }
        return `${lines.join('\n')}\n\n`
      })
      .join('') || ': heartbeat\n\n'
  )
}

const json = (body, status = 200) => ({
  status,
  contentType: 'application/json',
  body: JSON.stringify(body),
})

/** Install the whole read surface, plus mutations that succeed.
 *
 * A test that wants a refusal registers its own route afterwards: Playwright gives
 * the last matching handler the request, so an override needs no teardown.
 */
export async function mockS1(page, options = {}) {
  // `token: null` is a session that holds none — the state a person is actually in
  // the first time they open the interface, and the one every other test hides by
  // seeding storage before the page loads.
  const token = options.token === null ? null : (options.token ?? TOKENS.operator)
  if (token !== null) {
    await page.addInitScript((value) => {
      try {
        sessionStorage.setItem('agent-s1-token', value)
      } catch {
        /* a context with storage blocked: the UI copes, and so does the test */
      }
    }, token)
  }

  const reads = {
    '**/healthz': 'healthz',
    '**/deployments': 'deployments',
    '**/deployments/*/members': 'members',
    '**/deployments/*/functions': 'functions',
    '**/promotions': 'promotions',
    '**/policy': 'policy',
    '**/budgets': 'budgets',
    '**/jobs': 'jobs',
    '**/experiments': 'experiments',
    '**/killswitch': 'killswitch',
    // The three routes the generator grew with them. Until it did, the browser tier
    // had no mock for any of them at all: the fixture test lists its fixtures and
    // does not enumerate `routes()`, so three routes landed with no body here and
    // nothing failed.
    '**/campaigns': 'campaigns',
    '**/rl': 'rl',
    // With a query, because this is the one read that is paged and filtered: the
    // glob has to match `?kind=…&limit=…&cursor=…`.
    '**/events/history*': 'events_history',
  }
  // Two reads are served from a case composed out of the golden shape, because the
  // dev binary the generator runs against has no promotion queue and only one
  // queued experiment. Everything else is golden as generated.
  const composed = {
    promotions: promotionsWithGates,
    experiments: experimentsInEveryState,
  }
  for (const [pattern, name] of Object.entries(reads)) {
    const body = options[name] ?? (composed[name] ? composed[name]() : fixture(name))
    await page.route(pattern, async (route) => {
      // `/policy` and `/killswitch` are a read and a mutation on one path; the
      // method decides which, exactly as the service's router does.
      if (route.request().method() !== 'GET') return route.fallback()
      // **An override may be a function, answered per call.** Every other read here
      // is a fixed body, which is right for a view that reads once; the shell polls
      // `/healthz` while a node is still starting, and a test about a banner that
      // clears itself needs the second answer to differ from the first. A function
      // is how it says so, and nothing else in this file changes.
      await route.fulfill(json(typeof body === 'function' ? body() : body))
    })
  }

  // The three per-subject reads. Each one answers *for the id in the URL*, because
  // all three views compare the body against the address they asked for and refuse
  // to draw one subject's answer under another's hash. A fixed body would make that
  // comparison untestable and the views permanently blank.
  //
  // `**/promotions` above has no wildcard, so it does not match these; the approve
  // and reject routes below carry a further segment, which `*` does not cross.
  /** The id in the path, `n` segments from the end. */
  const subject = (url, from = 1) =>
    decodeURIComponent(new URL(url).pathname.split('/').at(-from))
  await page.route('**/promotions/*', async (route) => {
    if (route.request().method() !== 'GET') return route.fallback()
    const id = subject(route.request().url())
    await route.fulfill(json(promotionDetail(id, options.promotion ?? {})))
  })
  await page.route('**/me', (route) =>
    route.fulfill(json(options.me ?? { id: 'dev-operator', role: 'operator', actions: [] })),
  )
  await page.route('**/lineages/*', async (route) => {
    const root = subject(route.request().url())
    await route.fulfill(json(lineageOf(root, options.lineage ?? {})))
  })
  await page.route('**/units/*', async (route) => {
    const hash = subject(route.request().url())
    await route.fulfill(json(unitAt(hash, options.unit ?? {})))
  })

  // Mutations that succeed, so a test about a refusal is the only test that sees
  // one. Each answer is the shape the matching handler returns.
  // The shape `decide_promotion` answers with: the decision it recorded, whether a
  // build was asked for, and what is still missing when one was not. An approval
  // that silently did nothing would be the worst of both.
  await page.route('**/promotions/*/approve', (route) =>
    route.fulfill(
      json(
        options.approved ?? {
          proposal: subject(route.request().url(), 2),
          decision: 'approved',
          build_requested: true,
          blocked_by: [],
        },
      ),
    ),
  )
  await page.route('**/promotions/*/reject', (route) =>
    route.fulfill(
      json(options.rejected ?? { decision: 'rejected', build_requested: false, blocked_by: [] }),
    ),
  )
  await page.route('**/policy', async (route) => {
    if (route.request().method() === 'GET') return route.fallback()
    await route.fulfill(
      json({
        policy: { version: 4, signature: { key_id: 'ed25519:kid-a' } },
        delivery: 'each instance pulls it on its next feed interval',
      }),
    )
  })
  // Drain edits the policy *draft* and answers it back with the diff, which is why
  // the UI can say the edit is not in force. The shape is `drain_member`'s
  // (`crates/s1/src/service.rs`).
  await page.route('**/deployments/*/drain', (route) =>
    route.fulfill(
      json({
        draft: null,
        diff: [],
        next: 'issue the policy with POST /policy; S2 pulls it on its next feed interval',
      }),
    ),
  )
  await page.route('**/policy/auto-incorporate', (route) =>
    route.fulfill(json({ change_class: 'cohort_admission', enabled: true })),
  )
  // `engage_kill_switch`'s own shape: the engagement, the revocation entry — which
  // only a bundle scope produces — and how it is delivered. This answered
  // `{id: 'ks-b'}`, which no handler sends, so a view reading the engagement back
  // was tested against a body the service does not serve. Composed out of the
  // golden fixture rather than written, so the engagement cannot drift from it.
  await page.route('**/killswitch', async (route) => {
    if (route.request().method() === 'GET') return route.fallback()
    const engaged = fixture('killswitch').live[0]
    await route.fulfill(
      json(
        options.engaged ?? {
          engagement: engaged,
          revocation: engaged.entry == null ? null : { bundle: { id: engaged.scope.bundle } },
          delivery: 'picked up from the revocation feed S2 already pulls',
        },
      ),
    )
  })
  // Releasing answers the engagement it released, with `released_by` and
  // `released_at` set — `KillSwitches::release`'s own return.
  await page.route('**/killswitch/*', (route) =>
    route.fulfill(
      json(
        options.released ?? {
          ...fixture('killswitch').live[0],
          released_by: 'dev-admin',
          released_at: 1700000009000,
        },
      ),
    ),
  )
  // `submit_experiment`: the experiment, plus `queued` naming the jobs it enqueued.
  // `not_queued` is absent here and is the half-success a test composes for itself,
  // because the ordinary answer is that the work was queued.
  await page.route('**/experiments', async (route) => {
    if (route.request().method() === 'GET') return route.fallback()
    const template = fixture('experiments').experiments[0]
    await route.fulfill(
      json(
        options.submitted ?? {
          ...template,
          id: 'exp-000009',
          state: 'queued',
          queued: ['job-000001', 'job-000002', 'job-000003'],
        },
      ),
    )
  })
  // `set_budget` answers the `BudgetAccount` it opened — the stored account, not
  // the `AccountView` the read serves, so the eight fields it carries are the eight
  // the ledger holds.
  await page.route('**/budgets/*', async (route) => {
    if (route.request().method() === 'GET') return route.fallback()
    const account = fixture('budgets').accounts[0]
    await route.fulfill(
      json(
        options.budgetSet ?? {
          id: decodeURIComponent(new URL(route.request().url()).pathname.split('/').at(-1)),
          scope: account.scope,
          subject: account.subject,
          cap: account.cap,
          soft_cap: account.soft_cap,
          parent: account.parent,
          state: account.state,
          window_ms: account.window.window_ms,
        },
      ),
    )
  })
  // The three state moves on a running experiment, each answering the experiment
  // the service moved.
  for (const move of ['pause', 'resume', 'cancel']) {
    await page.route(`**/experiments/*/${move}`, (route) =>
      route.fulfill(
        json({
          ...fixture('experiments').experiments[0],
          id: decodeURIComponent(new URL(route.request().url()).pathname.split('/').at(-2)),
          state: move === 'pause' ? 'paused' : move === 'resume' ? 'running' : 'killed',
        }),
      ),
    )
  }

  // The feed: one body of events, then a connection that stays open and says
  // nothing. A quiet feed is a state the header has to be able to show.
  // The golden `/events` read is a page of the log; the feed carries the same
  // records one frame at a time, unnamed, with the sequence as the frame id.
  const frames =
    options.frames ?? fixture('events').lines.map((line) => ({ id: line.seq, data: line }))
  let polls = 0
  await page.route('**/events/subscribe*', async (route) => {
    polls += 1
    const body = polls === 1 ? sse(frames) : sse([{ comment: 'heartbeat' }])
    if (polls > 1) await new Promise((resume) => setTimeout(resume, 1000))
    try {
      await route.fulfill({ status: 200, contentType: 'text/event-stream', body })
    } catch {
      // The test ended while a poll was in flight. The reader's own backoff is
      // what the UI does about this; here there is nothing to do.
    }
  })
}

/**
 * Go to the lines.
 *
 * The feed has been three things: a permanent column, then a drawer of twelve
 * lines, and now Audit — a filterable surface over the whole query grammar, which
 * is what the inventory asks of it. The shell keeps the indicator, because that is
 * what an operator needs at rest, and the indicator is a link to here. What the
 * tests assert about the feed did not change; `FEED` is where they read it.
 *
 * The indicator is followed rather than navigated past, so a test that passes is
 * also evidence that the link from the shell reaches the lines.
 */
export async function openFeed(page) {
  const indicator = page.locator('header .feedstate')
  await indicator.waitFor()
  await indicator.click()
  await page.locator(FEED).waitFor()
}

/** Where the live window's rows and its boundaries are read. */
export const FEED = 'section.pane'

/** Open a view directly. The hash is the route, which is also how an operator
 * pastes a view into an incident channel. */

export async function openView(page, view) {
  await page.goto(`/#${view}`)
  await page.waitForSelector('main')
}
