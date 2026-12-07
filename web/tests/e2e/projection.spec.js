// Rule 4: projections are never truth.
//
// The log is the source of truth and every panel on every page is a fold of it,
// read at some moment and already stale. Saying so is not a disclaimer: an operator
// who cannot tell a figure's age cannot tell a stuck projection from a quiet
// system. And every bounded window has to say it is a window, because a list that
// ends is read as a history that ended.
//
// Three of the seven panels below pass now. `views/Swarms.svelte`,
// `views/Capacity.svelte` and `views/Allocation.svelte` are on
// `lib/stores/resource.js` and `lib/components/Panel.svelte`, which renders
// `Projection` after every panel body — so a view cannot show a figure without
// showing what the figure is. The four that remain belong to Promotions and
// Operations, which are still on `Fetch.svelte`; that component knows when a load
// returned and does not say.
//
// The sentence is `lib/components/Projection.svelte`'s, and the assertion is the one
// `overview.spec.js` makes: "a fold of <source> · as of <t>". `SPEC.md` quotes it
// with a comma where the component separates with a middot; that difference is worth
// settling in the one place the sentence is written rather than in two regexes.
import { expect, test } from '@playwright/test'
import { FEED, fixture, mockS1, openView, openFeed } from '../support/s1.js'

// Every panel a view renders, with the heading that identifies it. `folds` marks
// the ones whose view reads through `stores/resource.js` and renders
// `lib/components/Projection.svelte`; the rest are still on `Fetch.svelte`, the one
// place that knows when a load returned and does not pass the moment to its slot.
//
// A view still on `Fetch.svelte` gets its test anyway, and the `fixme` names what
// is in the way: a recorded failing expectation is worth more than one not written.
const PANELS = [
  { view: 'members', heading: 'Serving', folds: true },
  { view: 'members', heading: 'Internal cohort', folds: true },
  { view: 'promotions', heading: 'Waiting on a decision', folds: true },
  { view: `/promotions/${fixture('promotion').proposal}`, heading: 'Every gate the class requires', folds: true },
  { view: 'allocation', heading: 'In force', folds: true },
  { view: 'capacity', heading: 'Capacity and latency', folds: true },
  { view: 'experiments', heading: 'Queue' },
  { view: 'experiments', heading: 'Budgets' },
]

for (const panel of PANELS) {
  ;(panel.folds ? test : test.fixme)(
    `the ${panel.view} · ${panel.heading} panel says it is a fold of the log and when it was read`,
    async ({ page }) => {
      // Missing, where this is a `fixme`: `views/Operations.svelte` is on
      // `Fetch.svelte`, which does not pass the moment a load returned to its
      // slot, so the view cannot state the age.
      await mockS1(page)
      await openView(page, panel.view)
      const section = page
        .locator('main section, main')
        .filter({ hasText: panel.heading })
        .first()
      // The wording `Projection.svelte` renders. The clause order is the
      // component's: what the fold is of, then when it was read.
      await expect(section).toContainText(/a fold of .*· as of /)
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

  await expect(page.getByText(/Nothing is waiting\. The search keeps running regardless/)).toBeVisible()
})
