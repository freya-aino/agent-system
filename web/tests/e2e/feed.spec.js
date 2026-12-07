// The live feed: the one always-visible artefact, and the one that must not lie.
//
// "A feed that quietly skipped events would make the one thing a dashboard is for —
// noticing — unreliable." Each test here is a way the feed could look healthy and
// deliver nothing, which is the failure mode that hides itself.
import { expect, test } from '@playwright/test'
import { FEED, mockS1, openView, sse, openFeed } from '../support/s1.js'

const EVENT = (seq, kind) => ({
  seq,
  shard: 'shard-0',
  kind,
  subject: 'blake3:aabbccddeeffaabb',
  ts: '2026-12-04T22:00:00Z',
  data: {},
})

/** Serve `bodies` in order, one per poll, then hold the connection quiet. */
async function serveFeed(page, bodies) {
  const requests = []
  await page.route('**/events/subscribe*', async (route) => {
    const index = requests.length
    requests.push(route.request().url())
    const body = bodies[index] ?? sse([{ comment: 'heartbeat' }])
    if (index >= bodies.length) await new Promise((resume) => setTimeout(resume, 1000))
    try {
      await route.fulfill({ status: 200, contentType: 'text/event-stream', body })
    } catch {
      /* the test ended with a poll in flight */
    }
  })
  return requests
}

test('a frame with no event field is received, because onmessage only fires for one', async ({
  page,
}) => {
  // A regression test. Every frame used to be named after its kind — `event:
  // generation_started` — so an unnamed-frame handler never fired, the strip stayed
  // permanently empty, and the indicator said "live" the whole time. An empty list
  // and a feed that delivers nothing must not look the same.
  await mockS1(page)
  await serveFeed(page, [
    sse([
      { id: 6, data: EVENT(6, 'generation_started') },
      { id: 7, data: EVENT(7, 'proposal_recorded') },
    ]),
  ])
  await openView(page, 'promotions')
  await openFeed(page)

  const strip = page.locator(FEED)
  await expect(strip.getByText('generation_started')).toBeVisible()
  await expect(strip.getByText('proposal_recorded')).toBeVisible()
  await expect(strip.getByText('Nothing yet.')).toHaveCount(0)
})

test('an event: lagged frame renders a boundary, never a silent gap', async ({ page }) => {
  await mockS1(page)
  await serveFeed(page, [
    sse([
      { id: 5, data: EVENT(5, 'generation_started') },
      { id: null, event: 'lagged', data: { oldest: 120 } },
    ]),
  ])
  await openView(page, 'promotions')
  await openFeed(page)

  const strip = page.locator(FEED)
  // Told, not guessed: the ring moved past us, and the boundary says who can answer
  // for what came before. A list that simply resumed would read as continuous.
  await expect(strip.getByText(/Fell behind the window/)).toBeVisible()
  await expect(strip.getByText(/oldest 120/)).toBeVisible()
  await expect(strip.getByText(/the store's to answer, not this feed's/)).toBeVisible()
})

test('a reconnect resumes from the cursor, not from zero', async ({ page }) => {
  await mockS1(page)
  const requests = await serveFeed(page, [
    sse([{ id: 6, data: EVENT(6, 'generation_started') }, { id: 7, data: EVENT(7, 'proposal_recorded') }]),
  ])
  await openView(page, 'promotions')
  await openFeed(page)

  await expect.poll(() => requests.length).toBeGreaterThan(1)
  expect(new URL(requests[0]).searchParams.get('since')).toBe('0')
  // The client owns the cursor: the service resumes from `?since=` and reads no
  // `Last-Event-ID`, so a reconnect that asked from zero would replay the ring.
  expect(new URL(requests[1]).searchParams.get('since')).toBe('7')
})

test('a quiet system says it is live, and says the list is empty', async ({ page }) => {
  await mockS1(page)
  await serveFeed(page, [sse([{ comment: 'heartbeat' }])])
  await openView(page, 'promotions')
  await openFeed(page)

  const strip = page.locator(FEED)
  // The indicator lives in the header now, always visible; the lines live in the
  // drawer. Both halves of "live, and nothing has happened" still have to be here.
  await expect(page.locator('header .feedstate.live')).toContainText('live')
  await expect(strip.getByText('Nothing yet.')).toBeVisible()
})

test('a broken feed says it is reconnecting, and says what the service answered', async ({
  page,
}) => {
  await mockS1(page)
  await page.route('**/events/subscribe*', (route) =>
    route.fulfill({
      status: 503,
      contentType: 'application/json',
      body: JSON.stringify({
        error: { code: 'unavailable', detail: 'the feed is not accepting readers', retryable: true },
      }),
    }),
  )
  await openView(page, 'promotions')
  await openFeed(page)

  const strip = page.locator(FEED)
  // The distinction the indicator exists for: "nothing is happening" and "you are
  // seeing nothing" are the same list and opposite situations.
  await expect(page.locator('header .feedstate')).toContainText('reconnecting')
  await expect(page.locator('header .feedstate.live')).toHaveCount(0)
  await expect(strip.getByText(/the feed is not accepting readers/)).toBeVisible()
})

test('the feed indicator is in the header, visible from every view', async ({ page }) => {
  // This was `fixme`: the indicator used to sit inside the events aside, so it was
  // only visible while a fifth of the screen was spent on twelve lines. SPEC.md
  // places it in the header as the one always-visible artefact, because "am I
  // seeing events at all" is the only question a strip answered usefully, and the
  // lines themselves are what a denser view wants to collapse.
  await mockS1(page)
  await openView(page, 'capacity')
  await expect(page.locator('header .feedstate')).toContainText('live')
  // And no view but Audit spends space on the lines. The indicator is a link to
  // them, so the shortest path from "something moved" to the events is one click
  // and the reader does not lose the view they were reading.
  await expect(page.locator(FEED)).toHaveCount(0)
  await expect(page.locator('header .feedstate')).toHaveAttribute('href', '#/audit')
})
