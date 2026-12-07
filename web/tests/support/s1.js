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
// the shapes here cannot drift from the shapes S1 serves. Nothing in this file
// invents a field.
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

/** The experiment list with one of each state the UI offers a control for. The dev
 * binary's single experiment is queued, so nothing there is resumable. */
export function experimentsInEveryState() {
  const golden = fixture('experiments')
  const template = golden.experiments[0]
  if (!template) return golden
  return {
    ...golden,
    experiments: [
      { ...template, id: 'exp-000001', state: 'running' },
      { ...template, id: 'exp-000002', state: 'paused', detail: 'held by an operator' },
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
      await route.fulfill(json(body))
    })
  }

  // Mutations that succeed, so a test about a refusal is the only test that sees
  // one. Each answer is the shape the matching handler returns.
  await page.route('**/promotions/*/approve', (route) =>
    route.fulfill(json({ build_requested: true, blocked_by: [] })),
  )
  await page.route('**/promotions/*/reject', (route) => route.fulfill(json({ ok: true })))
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
  await page.route('**/killswitch', async (route) => {
    if (route.request().method() === 'GET') return route.fallback()
    await route.fulfill(json({ id: 'ks-b' }))
  })
  await page.route('**/killswitch/*', (route) => route.fulfill(json({ ok: true })))
  await page.route('**/experiments/*/pause', (route) => route.fulfill(json({ ok: true })))
  await page.route('**/experiments/*/resume', (route) => route.fulfill(json({ ok: true })))
  await page.route('**/experiments/*/cancel', (route) => route.fulfill(json({ ok: true })))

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
