// Rule 4: projections are never truth.
//
// The log is the source of truth and every panel on every page is a fold of it,
// read at some moment and already stale. Saying so is not a disclaimer: an operator
// who cannot tell a figure's age cannot tell a stuck projection from a quiet
// system. And every bounded window has to say it is a window, because a list that
// ends is read as a history that ended.
//
// **Every panel below passes.** `Fetch.svelte` is deleted: it was the one place
// that knew when a load returned and did not pass the moment to its slot, and the
// last view on it — `Operations.svelte` — is now Experiments, Budgets and Safety,
// each reading through `lib/stores/resource.js` and rendering in
// `lib/components/Panel.svelte`. `Panel` renders `Projection` after every body, so a
// view cannot show a figure without showing what the figure is.
//
// One panel on this list is deliberately not a `Panel`: Safety's **Engage a switch**
// shows no folded figure of its own — it is a form over the two reads whose panels
// are on the same page — and wrapping it in one would have made the kill switch
// disappear whenever `/jobs` refused. It is absent from the table for that reason
// rather than missing from it.
//
// The sentence is `lib/components/Projection.svelte`'s, and the assertion is the one
// `overview.spec.js` makes: "a fold of <source> · as of <t>". `SPEC.md` quotes it
// with a comma where the component separates with a middot; that difference is worth
// settling in the one place the sentence is written rather than in two regexes.
import { expect, test } from '@playwright/test'
import { FEED, fixture, mockS1, openView, openFeed } from '../support/s1.js'

// Every panel a view renders, by the heading that identifies it.
//
// Two things this table has to be honest about, and the old one was not:
//
// - **The heading is matched as a heading**, not with `hasText`. A text filter
//   matched any section whose *prose* contained the words — "Queue" is inside
//   "Running and queued", and "Every gate the class requires" is a sentence in a
//   neighbouring panel — and the old locator was `'main section, main'`, whose first
//   match in document order is `main` itself. So every row was really asserting that
//   the line appeared *somewhere on the page*, which is true of any page holding one
//   panel.
// - **`scope` says where the sentence belongs.** A `Panel` renders `Projection`
//   after its own body, so a panel-based view states it per panel. `Promotions` and
//   `PromotionDetail` render one `Projection` above their sections instead: there,
//   the age is a statement about the view, because both read one resource and every
//   section on the page is a fold of that one read at that one moment. Rule 4 is
//   satisfied either way and the two are not the same assertion, so the table says
//   which it is making rather than weakening both to the looser one.
const PANELS = [
  { view: 'members', heading: 'Serving' },
  { view: 'members', heading: 'Internal cohort' },
  { view: 'promotions', heading: 'Waiting on a decision', scope: 'view' },
  {
    view: `/promotions/${fixture('promotion').proposal}`,
    heading: 'Every gate the class requires',
    scope: 'view',
  },
  { view: 'allocation', heading: 'In force' },
  // Capacity titles each plate with the bundle it is about, so the heading is this
  // text and then a hash.
  { view: 'capacity', heading: /^Capacity and latency/ },
  // The three views `Operations.svelte` became. Each panel reads one resource and
  // renders `Projection` under its body, which is what the port bought.
  { view: 'experiments', heading: 'Start a run' },
  { view: 'experiments', heading: 'Running and queued' },
  { view: 'experiments', heading: 'Queue' },
  { view: 'budgets', heading: 'Accounts, caps and headroom' },
  { view: 'budgets', heading: 'Settled runs' },
  { view: 'safety', heading: 'Engaged now' },
  { view: 'safety', heading: 'Engagement history' },
  { view: 'safety', heading: 'Standing conditions' },
]

for (const panel of PANELS) {
  const named = typeof panel.heading === 'string' ? `"${panel.heading}"` : String(panel.heading)
  test(
    `the ${panel.view} · ${named} panel says it is a fold of the log and when it was read`,
    async ({ page }) => {
      await mockS1(page)
      await openView(page, panel.view)
      const heading = page.getByRole('heading', {
        name: panel.heading,
        exact: typeof panel.heading === 'string',
      })
      await expect(heading.first()).toBeVisible()
      // The outermost section holding that heading, or the view where the sentence
      // is the view's.
      const where =
        panel.scope === 'view'
          ? page.locator('main')
          : page.locator('main section').filter({ has: heading }).first()
      // The wording `Projection.svelte` renders. The clause order is the
      // component's: what the fold is of, then when it was read.
      await expect(where).toContainText(/a fold of .*· as of /)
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
