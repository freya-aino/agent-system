// The live tier: the same browser against a real S1, and nothing intercepted.
//
// These run against the node `deploy/dev/seeded-s1.sh` brings up on 8080 — a seed
// import, a `[search]` section, a web root, and `agent-s1-telemetry-fixture` having
// pushed its windows. What each test asserts is therefore the *service's* answer:
// its own 401, its own authoriser's 403, its own event stream, and the numbers the
// fixture signed and the projection folded.
//
// **Nothing here posts telemetry.** An envelope's id is a hash of its own content
// and its signature is an HMAC over the same canonical view, both checked at the
// sink (`crates/obs/src/sink.rs`). A JavaScript implementation of that rule would be
// a second rule, and on the day the two disagreed this file would be the thing that
// is wrong. The fixture binary signs; these tests read what it pushed.
//
// **The four dev tokens are literals.** The binary prints them at start-up, and a
// test that scraped them from stdout would be a test that could not run against a
// node somebody else started.
import { expect, test } from '@playwright/test'

const VIEWER = 'dev-viewer-token'
const OPERATOR = 'dev-operator-token'

/** Put a token in `sessionStorage` before the bundle runs, which is where the
 *  client reads it from (`lib/api/http.js`). */
const as = (page, value) =>
  page.addInitScript((token) => sessionStorage.setItem('agent-s1-token', token), value)

test('@live the shell mounts against a real S1 and reports the profile', async ({ page }) => {
  await as(page, OPERATOR)
  await page.goto('/')
  await expect(page.locator('header .brand')).toHaveText('agent-system')
  // From `/healthz`, which is public, so this is the node's own answer about what
  // it is: the dev profile, needing nothing external.
  await expect(page.locator('header .profile')).toContainText('dev')
  await expect(page.locator('header .profile')).toContainText('self-contained')
})

test('@live a read without a token is refused, and the refusal is rendered', async ({ page }) => {
  // No token at all, and the view under test is one whose first read is
  // authenticated: `/healthz` is public and answers first, so asserting on the
  // page as a whole would be asserting on which of the two landed first. The
  // refusal rendered here is the one `Fetch.svelte` was handed by `/deployments`.
  await page.goto('/#swarms')
  const refusal = page.locator('main p.error').first()
  await expect(refusal).toContainText('this route needs a token')
  // The status, as the service set it. A 401 is not retryable and no retry is
  // offered, which is rule 3's other half.
  await expect(refusal).toContainText('401')
  await expect(page.locator('main p.error button')).toHaveCount(0)
})

test('@live the live feed delivers the events the seeded node wrote', async ({ page }) => {
  await as(page, OPERATOR)
  await page.goto('/')
  // Connected and at a cursor: the indicator distinguishes a quiet system from a
  // broken feed, and against a running search neither "live" nor a cursor can be
  // faked by an empty list.
  //
  // A longer wait than the 5s `expect` default, named rather than inherited: the
  // reader backs off and doubles on a failed connect (`lib/api/feed.js`), so a
  // first attempt that lost a race with the node's own generation loop shows
  // "reconnecting" for a backoff before it shows "live". Observed once in a serial
  // run, which is why it is a timeout and not a retry.
  const indicator = page.locator('header .feedstate.live')
  await expect(indicator).toBeVisible({ timeout: 30_000 })
  await expect(indicator).toContainText(/live · \d+/)
  await indicator.click()
  // The drawer holds the tail. `/events/subscribe` replays the ring the node folded
  // from the log at start-up, so the seed import's events and the search's are both
  // there before any new one arrives.
  await expect(page.locator('aside li code').first()).toBeVisible()
})

test('@live the archive is a fold of the log, and every figure carries its n', async ({
  page,
}) => {
  await as(page, OPERATOR)
  await page.goto('/#archive')
  // Rule 4, against a projection that really is one: the panel says what it is a
  // fold of and when it was read, and the service's own `rebuilt` flag decides
  // whether it also says it is a window.
  const projection = page.locator('p.projection').first()
  await expect(projection).toContainText('a fold of')
  await expect(projection).toContainText('as of')
  // Rule 6: an unreached cell is ground, not a low value, and the sheet counts it
  // as its own thing rather than folding it into zero.
  await expect(page.getByText('unreached — ground, not a low value')).toBeVisible()
  // Rule 1, on numbers the seeded search measured rather than a fixture's: pick a
  // cell that holds an elite and the figure on screen travels with its `n`.
  // A generous wait, once: the archive is committed by the writer tick and the
  // view polls on a 15s floor, so a page opened before the first commit shows
  // "no cell holds an elite yet" until the next poll. That is the view being
  // honest, not slow.
  const held = page.locator('button.c.held').first()
  await expect(held).toBeVisible({ timeout: 20_000 })
  await held.click()
  await expect(page.locator('aside.detail .n')).toHaveText(/^n=\d+$/)
})

test('@live the capacity series is the windows the fixture pushed, against its target', async ({
  page,
}) => {
  await as(page, OPERATOR)
  await page.goto('/#capacity')
  // The number is the fixture's last window — `900 + 6 * 120` ms — on purpose: a
  // test that only checked "a series rendered" would pass against a projection
  // that had stopped folding after the first envelope. The coupling is to a binary
  // in this repository, and it is what makes this an assertion about the fold.
  await expect(page.locator('.spark .last').first()).toHaveText('1620ms')
  // The target is drawn rather than described, so the reader's question — is the
  // line under it — is answerable at a glance.
  await expect(page.locator('svg line.target').first()).toBeAttached()
  // Always show why: the share the controller settled on travels with its reason.
  await expect(page.getByText('slo_margin').first()).toBeVisible()
})

test.fixme(
  '@live a member and a candidate are shown with their n, and a thin n is marked',
  async ({ page }) => {
    // Missing: a reachable route. `GET /deployments/{root}/members` answers 400
    // when the client calls it, because `lib/api/routes.js` percent-encodes the
    // bundle hash into the path and S1 matches the raw request target, so the
    // colon arrives as `%3A` and the hash does not parse:
    //
    //     curl .../deployments/sha256:fefe…fe/members    -> 200
    //     curl .../deployments/sha256%3Afefe…fe/members  -> 400 bad_request
    //                                                       "bad request at hash"
    //
    // This tier found it, which is what it is for: the mocked tier intercepts by
    // URL pattern and never sends the request, so an encoding the service refuses
    // is invisible there. Every route with a hash in its path is affected — a
    // deployment's members and functions, a lineage, a Unit, a promotion — so most
    // of the interface cannot reach the service it is served by.
    //
    // Whose fix it is, is the open question: one side must percent-decode a path
    // segment, and neither `web/src/` nor `crates/s1/src/api.rs` is this change's
    // ground. Recorded here rather than worked around, because a test that called
    // the route with an unencoded hash would pass against a client nobody uses.
    //
    // The envelope this asserts on is already pushed and already folded — the
    // capacity test above reads the same windows — so this test turns green on the
    // decoding fix alone.
    await as(page, OPERATOR)
    await page.goto('/#swarms')
    await expect(page.locator('.dist .n', { hasText: 'n=120' }).first()).toBeVisible()
    const thin = page.locator('.dist .n.thin')
    await expect(thin.first()).toHaveText('n=12')
    await expect(page.getByRole('heading', { name: 'Serving' })).toBeVisible()
    await expect(page.getByRole('heading', { name: 'Internal cohort' })).toBeVisible()
  },
)

test('@live the real authoriser refuses an act above the caller role, and it is rendered', async ({
  page,
}) => {
  // The one thing the mocked tier cannot check. Everywhere else a 403 is an
  // intercepted response that says what this test's author wanted it to say; here
  // it is C10's `Principal::authorize` comparing a viewer against
  // `Action::EngageKillSwitch`, which needs an operator.
  //
  // Engaging a kill switch rather than approving a promotion because this needs no
  // state: there is nothing to seed, and the refusal means nothing is engaged
  // either, so the test leaves the node exactly as it found it.
  await as(page, VIEWER)
  await page.goto('/#operations')
  const drain = page.getByRole('button', { name: 'Drain everything' })
  // Enabled before the click, because no permission is guessed client-side: the
  // request is sent and the refusal is rendered. A control greyed out by role would
  // make this assertion impossible and the refusal invisible.
  await expect(drain).toBeEnabled()
  const refused = page.waitForResponse(
    (response) => response.url().endsWith('/killswitch') && response.request().method() === 'POST',
  )
  await drain.click()
  const response = await refused
  expect(response.status()).toBe(403)
  // The service names the role it needs, in a field, rather than leaving the UI to
  // parse it out of prose.
  expect((await response.json()).error.needs).toBe('operator')
  // And what is on screen is what the service wrote, not a rephrasing of it.
  await expect(page.locator('main p.error').first()).toContainText('needs operator')
})

test.fixme(
  '@live an operator approving a promotion is refused and told it needs approver',
  async ({ page }) => {
    // Missing: a proposal. The seeded node runs the full loop against the
    // deterministic fake and still proposes nothing, because
    // `agent_optimizer::proposal::check` requires a candidate that clears the
    // floor, sits on the front, is no worse than the incumbent and has been stable
    // for 3 generations across 3 swarm variations. Sixty generations of the fake
    // produced no candidate that is all four, so `GET /promotions` answers
    // `{"pending": []}` and there is no Approve button to click.
    //
    // The refusal *rule* is covered by the kill-switch test above, which reaches
    // the same authoriser with no state to seed. What is still uncovered is the
    // four-eyes path specifically: `IncorporateProposal` needs an approver, and a
    // schema-changing class needs two distinct ones. Settling it needs either a
    // seed set whose lineage the fake can measurably improve, or a dev-only way to
    // enqueue a proposal — and the second would be a fixture standing in for the
    // thing under test, which is why this is recorded rather than faked.
    await as(page, OPERATOR)
    await page.goto('/#promotions')
    const approve = page.getByRole('button', { name: 'Approve', exact: true }).first()
    await expect(approve).toBeEnabled()
    await approve.click()
    await expect(page.locator('main p.error')).toContainText('needs approver')
  },
)
