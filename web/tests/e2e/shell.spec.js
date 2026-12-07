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
import { mockS1, TOKENS } from '../support/s1.js'

/** The nav, in the order the rail lists it. */
const VIEWS = [
  ['archive', 'Archive'],
  ['served', 'Served surface'],
  ['swarms', 'Swarms'],
  ['promotions', 'Promotions'],
  ['allocation', 'Allocation'],
  ['capacity', 'Capacity'],
  ['operations', 'Operations'],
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
}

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

    for (const [route, label] of VIEWS) {
      await page.getByRole('link', { name: label, exact: true }).click()
      await expect(page).toHaveURL(new RegExp(`#${route}$`))
      // A heading of its own, so "rendered" means the view ran and not merely that
      // the shell survived. `h1` or `h2`: Archive titles itself as the page and the
      // rest as sections, which is the right outline and not a thing to normalise
      // for a test's convenience.
      await expect(page.locator('main h1, main h2').first()).toBeVisible()
      expect(errors, `${route} threw`).toEqual([])
    }

    // And the rail still works after the last one: the failure mode this spec is
    // about is a view that kills the ones after it.
    await page.getByRole('link', { name: 'Archive', exact: true }).click()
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
