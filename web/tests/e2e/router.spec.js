// The URL is the saved query, so these are tests about a URL.
//
// There is no saved-query storage in this product: an operator pastes a hash into
// an incident channel and the person who opens it has to see what the sender saw.
// Before the shell used `lib/router.js` that was false for every URL carrying a
// parameter or a query. `App.svelte` sliced the hash and looked the result up in a
// seven-entry list, so `#/promotions/<id>`, `#/units/<hash>` and
// `#/audit?kind=approved` all missed and fell through a `?? views[0]` onto Archive
// — a real page, answering a different question, with nothing saying the link had
// not worked.
//
// Each test below fails on the parent commit: the first four because the page
// rendered Archive, the rest because the rail built its own hashes.
import { expect, test } from '@playwright/test'
import { mockS1, TOKENS } from '../support/s1.js'

const rail = (page) => page.locator('nav[aria-label="views"]')

test('the landing route is Overview', async ({ page }) => {
  await mockS1(page, { token: TOKENS.admin })
  await page.goto('/')
  await expect(page.locator('main h1')).toHaveText('Overview')
  await expect(rail(page).getByRole('link', { name: 'Overview', exact: true })).toHaveAttribute(
    'aria-current',
    'page',
  )
})

test('a deep link to a parameterised route reaches that route and not a lookalike', async ({
  page,
}) => {
  await mockS1(page, { token: TOKENS.admin })
  await page.goto('/#/promotions/sha256:0505')
  // The route matched. There is no promotion-detail view yet, and saying that is
  // the whole point: the previous shell showed Archive, which is a page.
  await expect(page.locator('main h1')).toHaveText('Not built yet')
  await expect(page.locator('main')).toContainText('#/promotions/sha256:0505')
  // And the rail still knows which section this is, because `promotion` belongs to
  // Promotions.
  await expect(rail(page).getByRole('link', { name: 'Promotions', exact: true })).toHaveAttribute(
    'aria-current',
    'page',
  )
})

test('a lineage and a unit are routes, not a silent landing on Archive', async ({ page }) => {
  await mockS1(page, { token: TOKENS.admin })
  for (const path of ['/#/lineages/sha256:0909', '/#/units/sha256:0101']) {
    await page.goto(path)
    await expect(page.locator('main h1')).toHaveText('Not built yet')
    await expect(page.locator('main h1')).not.toHaveText('Archive')
  }
})

test('an unmatched path says the link is bad and offers the way back', async ({ page }) => {
  await mockS1(page, { token: TOKENS.admin })
  await page.goto('/#/swarms')
  await expect(page.locator('main h1')).toHaveText('No view answers this URL')
  await expect(page.locator('main')).toContainText('matches nothing in the route table')
  // Rule 7: not a dead end. The way out is on screen and it is a real anchor.
  const back = page.locator('main nav[aria-label="views that exist"]')
  await expect(back.getByRole('link', { name: 'Overview' })).toHaveAttribute('href', '#/')
  await back.getByRole('link', { name: 'Archive' }).click()
  await expect(page.locator('main h1')).toHaveText('Archive')
})

test('a query survives the route it was pasted with', async ({ page }) => {
  // `#/audit?kind=approved&ts=1700000000000..1700000009000` is the whole of the
  // saved-query feature: what this pins is that the parameters reached the view
  // rather than being dropped on the way. Audit answers the route now and shows the
  // query it is filtering under, which is the artefact an operator pastes.
  await mockS1(page, { token: TOKENS.admin })
  await page.goto('/#/audit?kind=approved&ts=1700000000000..1700000009000')
  await expect(page.locator('main')).toContainText('kind=approved')
  await expect(page.locator('main')).toContainText('ts=1700000000000..1700000009000')
})

test('every rail entry leads to the view it names, and none is marked unbuilt', async ({
  page,
}) => {
  // Campaigns and Audit were in the inventory, listed in the rail and marked as
  // having no view — listed rather than hidden, because a rail that omitted them
  // would make "there is no audit view" indistinguishable from "I cannot find the
  // audit view". Both are built now, so nothing in the rail carries the marker and
  // every entry is a link that answers its own question. The mechanism stays: it
  // reads the view table, so the next inventory entry to be listed before it is
  // written is marked without anything being added here.
  await mockS1(page, { token: TOKENS.admin })
  await page.goto('/')
  await expect(rail(page).locator('a.unbuilt')).toHaveCount(0)
  const campaigns = rail(page).getByRole('link', { name: 'Campaigns', exact: true })
  await expect(campaigns).toHaveAttribute('href', '#/campaigns')
  await campaigns.click()
  await expect(page.locator('main h1')).toHaveText('Campaigns')
  const audit = rail(page).getByRole('link', { name: 'Audit', exact: true })
  await expect(audit).toHaveAttribute('href', '#/audit')
  await audit.click()
  await expect(page.locator('main h1')).toHaveText('Audit')
})

test('back and forward work, because a route is a hash and nothing else', async ({ page }) => {
  await mockS1(page, { token: TOKENS.admin })
  await page.goto('/')
  await rail(page).getByRole('link', { name: 'Archive', exact: true }).click()
  await expect(page).toHaveURL(/#\/archive$/)
  await rail(page).getByRole('link', { name: 'Capacity', exact: true }).click()
  await expect(page).toHaveURL(/#\/capacity$/)
  await page.goBack()
  await expect(page).toHaveURL(/#\/archive$/)
  await expect(page.locator('main h1')).toHaveText('Archive')
  await page.goForward()
  await expect(page).toHaveURL(/#\/capacity$/)
})

test('the hash a view was reached by is the hash the rail offers', async ({ page }) => {
  // One way to build a URL. The rail is plain anchors and the content uses
  // `Link.svelte`, and both go through the router's `href()` — so a link copied out
  // of the rail and a link copied out of a tile are the same link.
  await mockS1(page, { token: TOKENS.admin })
  await page.goto('/')
  const fromRail = await rail(page)
    .getByRole('link', { name: 'Capacity', exact: true })
    .getAttribute('href')
  const fromTile = await page
    .locator('main')
    .getByRole('link', { name: /^Capacity —/ })
    .getAttribute('href')
  expect(fromTile).toBe(fromRail)
  expect(fromRail).toBe('#/capacity')
})
