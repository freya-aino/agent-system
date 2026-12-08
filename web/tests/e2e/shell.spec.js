// Every view, in one page session, with the error console as the assertion.
//
// This spec exists because of a defect the whole rest of the suite could not see.
// `Allocation` seeded its draft from a function called inside a `<Fetch>` slot
// expression; Svelte hands slot content a *copy* of the parent's context, so the
// assignment never reached the `{#each}` that read it and `null.deployments` threw
// during create. A throw in create aborts the render of the one root component
// this SPA has — so the page did not show an error, it stopped responding, and
// every nav click after it did nothing.
//
// Two properties follow from that, and both are pinned here:
//
//  - **One session, clicks, not `goto`.** The routing is hash-based, so a fresh
//    `goto('/#capacity')` after a crash never reloads the document and reports the
//    dead page as if it were the view's own failure. A visit order is what an
//    operator does and the only thing that catches a view killing its neighbours.
//  - **Empty read models.** A node that has issued no policy serves
//    `{in_force: null, draft: null, diff: null, adoption: null}`, which is the
//    shape a first run has and the shape the golden fixtures do not carry. Half of
//    this file runs against the empty set for that reason.
import { expect, test } from '@playwright/test'
import { fixture, mockS1, TOKENS } from '../support/s1.js'

/** The rail entries that lead to a view, in the order the rail lists them, with the
 *  hash each one is expected to produce. The hashes are the router table's paths
 *  (`lib/router.js`), which is also what an operator pastes into a channel. */
const VIEWS = [
  ['#/', 'Overview'],
  ['#/members', 'Live members'],
  ['#/archive', 'Archive'],
  ['#/campaigns', 'Campaigns'],
  ['#/promotions', 'Promotions'],
  ['#/allocation', 'Allocation'],
  ['#/capacity', 'Capacity'],
  ['#/experiments', 'Experiments'],
  ['#/budgets', 'Budgets'],
  ['#/safety', 'Safety'],
  ['#/audit', 'Audit'],
]

/** What a node that has never issued a policy or registered a deployment serves. */
const EMPTY = {
  policy: { adoption: null, diff: null, draft: null, in_force: null },
  deployments: { deployments: [] },
  experiments: { experiments: [] },
  jobs: { shards: {} },
  budgets: { alerts: [], entries: [] },
  killswitch: { history: [], live: [] },
  members: { serving: [], internal: [] },
  functions: { functions: [] },
  promotions: { pending: [], decided: [] },
  // A node that declares no campaign, which is every node running `--dev`: the
  // route says so with a reason rather than serving an empty campaign, and this is
  // the generated body it says it with.
  campaigns: fixture('campaigns_empty'),
}

/** The nav rail. Scoped, because Overview's tiles deep-link into the same views
 *  and an unscoped link lookup would find two of them. */
const rail = (page) => page.locator('nav[aria-label="views"]')

/** Collect anything the page throws. One uncaught error is the failure. */
function watch(page) {
  /** @type {string[]} */
  const errors = []
  page.on('pageerror', (error) => errors.push(String(error.stack || error)))
  return errors
}

for (const empty of [false, true]) {
  const name = empty ? 'over empty read models' : 'over the golden fixtures'

  test(`every view in the rail renders, one after another, ${name}`, async ({ page }) => {
    const errors = watch(page)
    await mockS1(page, { token: TOKENS.admin, ...(empty ? EMPTY : {}) })
    await page.goto('/')
    await page.waitForSelector('main')

    for (const [hash, label] of VIEWS) {
      await rail(page).getByRole('link', { name: label, exact: true }).click()
      await expect(page).toHaveURL(new RegExp(`${hash.replace('/', '\\/')}$`))
      // A heading of its own, so "rendered" means the view ran and not merely that
      // the shell survived. `h1` or `h2`: Archive titles itself as the page and the
      // rest as sections, which is the right outline and not a thing to normalise
      // for a test's convenience.
      await expect(page.locator('main h1, main h2').first()).toBeVisible()
      expect(errors, `${hash} threw`).toEqual([])
    }

    // And the rail still works after the last one: the failure mode this spec is
    // about is a view that kills the ones after it.
    await rail(page).getByRole('link', { name: 'Archive', exact: true }).click()
    await expect(page.locator('main h1')).toBeVisible()
    expect(errors).toEqual([])
  })
}

test('the allocation form seeds its draft from what is in force', async ({ page }) => {
  const errors = watch(page)
  await mockS1(page, { token: TOKENS.admin })
  await page.goto('/#allocation')
  // The bounds are the part that cannot render at all unless the draft exists.
  await expect(page.getByLabel('SLO target p99 (ms)')).toHaveValue('2000')
  expect(errors).toEqual([])
})

test('a node with no deployment says so rather than drawing an empty table', async ({ page }) => {
  const errors = watch(page)
  await mockS1(page, { token: TOKENS.admin, ...EMPTY })
  await page.goto('/#allocation')
  await expect(page.getByText('No policy has been issued')).toBeVisible()
  await expect(page.getByText('No deployment is registered')).toBeVisible()
  // Absent, not zero: no share row claims a deployment that is not there.
  await expect(page.locator('main table')).toHaveCount(0)
  expect(errors).toEqual([])
})

// A finished search, and a running one.
//
// A population that has spent `[search].budget_cost` stops varying: every later
// generation evaluates nothing and the archive takes no new cell. For a whole
// session that was indistinguishable from a broken loop — the feed read `live`,
// the generation counter climbed, and Archive was empty with nothing anywhere
// saying why. The shell now says it, and these pin both halves: it appears with
// its two figures when the ceiling is met, and it is silent when it is not.
const EXHAUSTED = {
  ceiling: { cost: 5.0, runs: 0, tokens: 0, wall_ms: 0 },
  exhausted: true,
  generation: 1019,
  members: 394,
  spent: { cost: 5.01105, runs: 35160, tokens: 1548300, wall_ms: 21709 },
}

test('a search that has spent its ceiling says so, with both figures', async ({ page }) => {
  const errors = watch(page)
  await mockS1(page, {
    token: TOKENS.viewer,
    healthz: { ...fixture('healthz'), search: EXHAUSTED },
  })
  await page.goto('/#archive')
  const said = page.getByText('The search has spent its budget')
  await expect(said).toBeVisible()
  // Rule 1: the verdict never travels without the figures it rests on. Both the
  // spend and the ceiling, or a reader cannot tell a ceiling that was met by a
  // hair from one that was configured at nothing.
  await expect(page.locator('.finished')).toContainText('$5.0111')
  await expect(page.locator('.finished')).toContainText('$5.0000')
  await expect(page.locator('.finished')).toContainText('1019')
  expect(errors).toEqual([])
})

test('a search still inside its budget says nothing about it', async ({ page }) => {
  await mockS1(page, {
    token: TOKENS.viewer,
    healthz: { ...fixture('healthz'), search: { ...EXHAUSTED, exhausted: false } },
  })
  await page.goto('/#archive')
  await page.waitForSelector('main')
  await expect(page.locator('.finished')).toHaveCount(0)
})

test('a node with no search is silent rather than reporting a spent nothing', async ({ page }) => {
  await mockS1(page, { token: TOKENS.viewer, healthz: { ...fixture('healthz'), search: null } })
  await page.goto('/#archive')
  await page.waitForSelector('main')
  await expect(page.locator('.finished')).toHaveCount(0)
})

// The start-up banner.
//
// S1 binds its port before the archive replay, which is minutes on a shard with a
// thousand archive commits. Before it did, this page was the one thing that could
// not load while the node was starting — not a refusal, an empty TCP reply — so the
// interface whose purpose is to say what a node is doing was silent for exactly as
// long as it was doing it. These pin the sentence that replaced that silence.
const STARTING = {
  archive_named: 519937,
  archive_resolved: 57360,
  phase: 'folding_archive',
  said:
    "this node is still starting: the archive is being folded back out of the shard's " +
    'log, which is a store read per record the log named (57360 of 519937 record(s) ' +
    'read). It resolves on its own; nothing here is a fault.',
  waiting: ['/archive'],
}

test('a node that is still starting says which fold it is running', async ({ page }) => {
  const errors = watch(page)
  await mockS1(page, {
    token: TOKENS.viewer,
    healthz: { ...fixture('healthz'), startup: STARTING },
  })
  await page.goto('/#archive')
  const banner = page.locator('.starting')
  await expect(banner).toBeVisible()
  await expect(banner).toContainText('still starting')
  // Rule 1 again: a fraction with both its terms. A spinner would say the same
  // thing as the empty TCP reply did — something is happening, nobody can tell
  // what or how far.
  await expect(banner.locator('progress')).toHaveAttribute('value', '57360')
  await expect(banner.locator('progress')).toHaveAttribute('max', '519937')
  // And which panels the phase accounts for, because the reader is looking at one
  // of them wondering whether it is empty or unread.
  await expect(banner).toContainText('/archive')
  expect(errors).toEqual([])
})

// The replay's second half, which on a real shard is the longer of the two. Its own
// denominator, because the apply only sees the pairs that dereferenced — so the
// banner must not be drawing one phase's numerator against the other's total.
test('the second half of the replay is its own fraction', async ({ page }) => {
  await mockS1(page, {
    token: TOKENS.viewer,
    healthz: {
      ...fixture('healthz'),
      startup: {
        archive_named: 518140,
        archive_resolved: 140002,
        phase: 'replaying_archive',
        said:
          'this node is still starting: the records that fold read are being shown to ' +
          'the archive, one placement at a time (140002 of 518140 record(s) read). It ' +
          'resolves on its own; nothing here is a fault.',
        waiting: ['/archive'],
      },
    },
  })
  await page.goto('/#archive')
  const banner = page.locator('.starting')
  await expect(banner).toContainText('shown to the archive')
  await expect(banner.locator('progress')).toHaveAttribute('max', '518140')
  await expect(banner.locator('progress')).toHaveAttribute('value', '140002')
})

test('a started node says nothing about starting', async ({ page }) => {
  await mockS1(page, {
    token: TOKENS.viewer,
    healthz: { ...fixture('healthz'), startup: null },
  })
  await page.goto('/#archive')
  await page.waitForSelector('main')
  await expect(page.locator('.starting')).toHaveCount(0)
})

// The banner clears itself. It reports a fold with a progress figure, so a shell
// that read health once would leave a stale fraction on screen for the rest of the
// session and never say the node had finished — which is a worse claim than the
// empty page, because it is a wrong one that looks live.
test('the banner polls while it is up and goes away when the fold lands', async ({ page }) => {
  let reads = 0
  await mockS1(page, {
    token: TOKENS.viewer,
    // The first two reads are mid-fold; after that the node has started. The
    // handler counts rather than being swapped out, so what is asserted is that the
    // shell read `/healthz` again at all.
    healthz: () => {
      reads += 1
      return { ...fixture('healthz'), startup: reads <= 2 ? STARTING : null }
    },
  })
  await page.goto('/#archive')
  await expect(page.locator('.starting')).toBeVisible()
  await expect(page.locator('.starting')).toHaveCount(0, { timeout: 15000 })
  expect(reads).toBeGreaterThan(1)
})
