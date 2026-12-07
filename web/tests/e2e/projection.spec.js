// Rule 4: projections are never truth.
//
// The log is the source of truth and every panel on every page is a fold of it,
// read at some moment and already stale. Saying so is not a disclaimer: an operator
// who cannot tell a figure's age cannot tell a stuck projection from a quiet
// system. And every bounded window has to say it is a window, because a list that
// ends is read as a history that ended.
//
// Most of this is recorded rather than passing. The UI states neither what a panel
// is nor when it was read, and the windows are named only in the source. Each
// `fixme` names the one thing that is missing.
import { expect, test } from '@playwright/test'
import { FEED, fixture, mockS1, openView, openFeed } from '../support/s1.js'

// Every panel a view renders, with the heading that identifies it.
const PANELS = [
  { view: 'served', heading: 'Served surface' },
  { view: 'members', heading: 'Serving' },
  { view: 'members', heading: 'Internal cohort' },
  { view: 'promotions', heading: 'Promotion queue' },
  { view: 'allocation', heading: 'In force' },
  { view: 'capacity', heading: 'Capacity and latency' },
  { view: 'experiments', heading: 'Queue' },
  { view: 'experiments', heading: 'Budgets' },
]

for (const panel of PANELS) {
  test.fixme(
    `the ${panel.view} · ${panel.heading} panel says it is a fold of the log and when it was read`,
    async ({ page }) => {
      // Missing: no view renders the read model's age.
      // `lib/components/Projection.svelte` says exactly this sentence and takes a
      // `loadedAt`; no view imports it, and `Fetch.svelte` — the only place that
      // knows when a load returned — does not pass the moment to its slot.
      await mockS1(page)
      await openView(page, panel.view)
      const section = page
        .locator('main section, main')
        .filter({ hasText: panel.heading })
        .first()
      await expect(section).toContainText(/a fold of the log, as of /)
    },
  )
}

test('the capacity series says it is a 240-sample window', async ({ page }) => {
  // `CAPACITY_WINDOW = 240`. The chart drew whatever the response held, which is
  // the ring's contents and read as the deployment's whole life.
  await mockS1(page)
  await openView(page, 'capacity')
  await expect(page.locator('main')).toContainText(/the last 240 samples/)
  // And how much of the window it has: the golden fixture carries one sample, and a
  // series of one drawn without that count is the same picture as a series of 240.
  await expect(page.locator('main')).toContainText(/1 of the last 240 samples/)
})

test('the live window says it is a 1000-event window, before it falls behind', async ({
  page,
}) => {
  // This was `fixme`: `feed::WINDOW = 1000`, and the strip said so only once it had
  // already fallen behind — the one moment it is too late to be useful. Audit says
  // it at the head of the rows, whatever state the ring is in.
  await mockS1(page)
  await openView(page, '/')
  await openFeed(page)
  await expect(page.locator(FEED)).toContainText(/the last 1000 events/)
})

test('the two event sources say which they are, and the deep one carries the log head', async ({
  page,
}) => {
  // Rule 4's hardest case on this surface: the same row shape is served by a
  // bounded ring and by an index over the whole log, so the only thing that tells
  // the reader which they are looking at is the band above the rows. The window
  // names its bound; the history names `head`, the shard's log head, which is the
  // evidence that it is not a window.
  await mockS1(page)
  await openView(page, 'audit')
  await expect(page.locator(FEED)).toContainText(/a window, not the history|the last 1000 events/)
  await openView(page, 'audit?source=history')
  const head = fixture('events_history').head
  await expect(page.locator(FEED)).toContainText(`log head ${head}`)
  await expect(page.locator(FEED)).toContainText(/a page of the log, not a window/)
  await expect(page.locator(FEED)).toContainText(/a fold of the log, through C4's own indexes/)
})

test.fixme('the promotion queue says the queue is a page of a store', async ({ page }) => {
  // Missing: `READ_PAGE = 1000`. The queue is presented as everything waiting.
  await mockS1(page)
  await openView(page, 'promotions')
  await expect(page.locator('main')).toContainText(/a page of/)
})

// What the interface does get right today, and the shape the rest should take: when
// the window's edge is reached, the boundary is explicit and it says whose question
// the rest is.
test('the window announces its own edge rather than ending quietly', async ({ page }) => {
  await mockS1(page, {
    frames: [
      { id: 4, data: { seq: 4, shard: 'shard-0', kind: 'generation_started', data: {} } },
      { event: 'lagged', data: { oldest: 1004 } },
    ],
  })
  await openView(page, 'promotions')
  await openFeed(page)

  const strip = page.locator(FEED)
  await expect(strip.getByText(/Fell behind the window/)).toBeVisible()
  await expect(strip.getByText(/came before is the store's to answer/)).toBeVisible()
})

test('the promotion queue distinguishes an empty queue from a stopped search', async ({
  page,
}) => {
  // A projection's emptiness is itself a claim, and this one is stated: nothing is
  // waiting *and* the search is still running. "No results" would conflate an empty
  // fold with a system that has stopped folding.
  await mockS1(page, { promotions: fixture('promotions') })
  await openView(page, 'promotions')

  await expect(page.getByText(/Nothing is waiting\. The search keeps running regardless\./)).toBeVisible()
})
