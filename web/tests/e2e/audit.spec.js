// What happened; what happened to this; who decided.
//
// Audit is the surface someone stares at during an incident, and the failure mode
// it has to be held to is the one that hides itself: a list that is quietly missing
// rows. So these tests are mostly about what the view says it is **not** showing —
// the window's bound, the gap the ring left, the filter the route did not honour,
// the key it ignored.
//
// The other half is the saved query. There is no saved-query storage in this
// product: the URL is the whole of the feature, because an operator pastes it into
// an incident channel and the person who opens it has to see what the sender saw.
import { expect, test } from '@playwright/test'
import { FEED, fixture, mockS1, openView } from '../support/s1.js'

/** The live frames `mockS1` serves by default are the golden `/events` lines. */
const windowLines = () => fixture('events').lines
const historyPage = () => fixture('events_history')

test('a filter typed into the view goes into the URL and nowhere else', async ({ page }) => {
  await mockS1(page)
  await openView(page, 'audit')
  await page.getByLabel('kind').fill('kill_switch')
  await page.getByLabel('kind').blur()

  // The hash is the state. A control bound to component state with the URL updated
  // afterwards would be two truths, and the pasted link would carry whichever lost.
  await expect(page).toHaveURL(/#\/audit\?kind=kill_switch$/)
  await expect(page.locator('main .saved')).toContainText('kind=kill_switch')
  // And the rows follow it: the two kinds in the window's own fixture are
  // `experiment_outcome` and `kill_switch`.
  const kinds = await page.locator('main tbody tr td:nth-child(3)').allInnerTexts()
  expect(kinds.length).toBeGreaterThan(0)
  expect(new Set(kinds)).toEqual(new Set(['kill_switch']))
})

test('a cleared filter leaves the URL rather than sitting in it empty', async ({ page }) => {
  await mockS1(page)
  await openView(page, 'audit?kind=kill_switch')
  await page.getByLabel('kind').fill('')
  await page.getByLabel('kind').blur()
  // `href()` drops empties, which is what keeps a shared link readable.
  await expect(page).toHaveURL(/#\/audit$/)
  const kinds = new Set(await page.locator('main tbody tr td:nth-child(3)').allInnerTexts())
  expect(kinds.size).toBeGreaterThan(1)
})

test('a pasted query renders under that query and says which one it is', async ({ page }) => {
  await mockS1(page)
  await openView(page, 'audit?kind=approved&ts=1700000000000..1700000009000')
  // The filter reached the view and the view says so. Before the shell routed from
  // the table this URL rendered Archive, so the reader saw a real page answering a
  // different question with nothing saying the link had not worked.
  await expect(page.locator('main .saved')).toContainText('kind=approved')
  await expect(page.locator('main .saved')).toContainText('ts=1700000000000..1700000009000')
  await expect(page.getByLabel('kind')).toHaveValue('approved')
  await expect(page.getByLabel('ts')).toHaveValue('1700000000000..1700000009000')
})

test('the live window says it is a window, and the history says it is not', async ({ page }) => {
  await mockS1(page)
  await openView(page, 'audit')
  // `feed::WINDOW = 1000`. Rule 4: a bounded window says it is one, never implying
  // it is the history.
  await expect(page.locator(FEED)).toContainText('the newest of the last 1000 events')

  await openView(page, 'audit?source=history')
  // And the deep query carries `head`, the shard's log head, which is the evidence
  // that this answer is not a window. The row shape is the same `Line` on purpose,
  // so the band is the only thing that distinguishes them.
  await expect(page.locator(FEED)).toContainText(`log head ${historyPage().head}`)
  await expect(page.locator(FEED)).toContainText('not a window')
  await expect(page.locator('main tbody tr')).toHaveCount(historyPage().lines.length)
})

test('a key the route did not honour is named, not swallowed', async ({ page }) => {
  // `since` is the live window's cursor and is nothing on the history route. A
  // caller that sent one and got page one back would believe it had paged, so the
  // route reports it in `ignored` — and a view that dropped the field would put the
  // reader in exactly the position the field exists to prevent.
  await mockS1(page, { events_history: fixture('events_history_ignored') })
  await openView(page, 'audit?source=history&since=4')
  expect(fixture('events_history_ignored').ignored).toContain('since')
  await expect(page.locator(FEED)).toContainText('sent and not honoured')
  await expect(page.locator(FEED)).toContainText("is the live window's cursor")
})

test('a filter the window cannot evaluate points at the route that can', async ({ page }) => {
  // A `data` predicate is matched against C4's indexes through the store's own
  // function, so there is one definition of what one means. This pane holds the
  // ring's lines and will not approximate it: it shows nothing and offers the deep
  // query, rather than a window filtered by a weaker rule than the URL states.
  await mockS1(page)
  await openView(page, 'audit?data=scope:eq:global')
  await expect(page.locator(FEED)).toContainText("the store's to evaluate")
  await expect(page.locator('main tbody tr')).toHaveCount(0)
  // Two of them, by design: one in the band and one in the sentence that explains
  // why the rows are empty. Both are the same link.
  await page
    .locator(FEED)
    .getByRole('link', { name: /the same query over the whole log/ })
    .first()
    .click()
  await expect(page).toHaveURL(/source=history/)
  // And the predicate survived the move, because a filter dropped on the way to the
  // route that can answer it is a filter the reader thinks they applied.
  await expect(page).toHaveURL(/data=scope%3Aeq%3Aglobal/)
})

test('a gap in the ring is a row where the gap is, and stays until acknowledged', async ({
  page,
}) => {
  await mockS1(page, {
    frames: [
      { id: 5, data: { ...windowLines()[0], seq: 5 } },
      { id: null, event: 'lagged', data: { oldest: 120 } },
    ],
  })
  await openView(page, 'audit')

  // Told, not guessed. A list that simply resumed would read as continuous, and the
  // events between are the store's to answer.
  await expect(page.locator(FEED)).toContainText(/Fell behind the window \(oldest 120\)/)
  await expect(page.locator('main tbody tr.boundary')).toContainText('events were evicted here')

  // Sticky: the operator decides when they have seen it. What was missed does not
  // become un-missed by being noticed, so the row stays when the flag is lowered.
  await page.locator(FEED).getByRole('button', { name: 'acknowledge' }).click()
  await expect(page.locator(FEED)).not.toContainText('Fell behind the window')
  await expect(page.locator('main tbody tr.boundary')).toHaveCount(1)
})

test('a boundary survives a filter that matches nothing around it', async ({ page }) => {
  // The gap is not a line the filter is about. A boundary dropped because the
  // events on either side of it did not match would be the silent truncation this
  // whole surface exists to refuse.
  await mockS1(page, {
    frames: [
      { id: 5, data: { ...windowLines()[0], seq: 5, kind: 'experiment_outcome' } },
      { id: null, event: 'lagged', data: { oldest: 7 } },
    ],
  })
  await openView(page, 'audit?kind=nothing_matches_this')
  await expect(page.locator('main tbody tr.boundary')).toHaveCount(1)
  await expect(page.locator('main tbody tr:not(.boundary)')).toHaveCount(0)
})

test('a row carries content-free fields only, for every role including admin', async ({ page }) => {
  // Rule 2. Production keeps no payloads and no traces: there is nothing to show,
  // and this is never presented as a permission the viewer lacks. A `no_sample` run
  // has kinds, subjects, sequences and the small `data` object its kind defines.
  await mockS1(page, {
    frames: [
      {
        id: 9,
        data: {
          seq: 9,
          shard: 'pop-1-0',
          kind: 'experiment_outcome',
          actor: 'system:s1-dev',
          subject: 'sha256:0101010101010101010101010101010101010101010101010101010101010101',
          ts: 1700000000000,
          data: { class: 'no_sample', n: 0, samples_ref: null },
        },
      },
    ],
  })
  await openView(page, 'audit')
  const row = page.locator('main tbody tr').first()
  await expect(row).toContainText('no_sample')
  // `samples_ref` is absent, and absent is not zero: it renders as the dash the
  // formatters use everywhere rather than as a reference to nothing.
  await expect(row.locator('.pair.absent')).toContainText('samples_ref')
  await expect(page.locator('main')).not.toContainText('permission')
})

test('a refused deep query renders the refusal the service wrote', async ({ page }) => {
  await mockS1(page)
  await page.route('**/events/history*', (route) =>
    route.fulfill({
      status: 403,
      contentType: 'application/json',
      body: JSON.stringify({
        error: {
          code: 'unauthorized',
          detail: 'this read needs a session',
          retryable: false,
          needs: 'viewer',
        },
      }),
    }),
  )
  await openView(page, 'audit?source=history')
  // Rules 3 and 5: nothing was hidden by role, the request was sent, and the
  // refusal names what it would need.
  const refusal = page.locator('main .refusal')
  await expect(refusal).toContainText('unauthorized')
  await expect(refusal).toContainText('HTTP 403')
  await expect(refusal).toContainText('viewer')
  await expect(refusal).toContainText('Not retryable')
})

test('every kind, actor and subject is a link into the query that explains it', async ({
  page,
}) => {
  // Rule 7: no view is a dead end. On this surface the view that explains a kind or
  // an actor is this surface under that filter, and the view that explains a hash is
  // the Unit it names.
  await mockS1(page)
  await openView(page, 'audit')
  const row = page.locator('main tbody tr').first()
  await row.locator('a.facet').first().click()
  await expect(page).toHaveURL(/#\/audit\?kind=/)
  await expect(page.locator('main .saved')).toContainText('kind=')
})

test('a quiet feed and a broken one are different sentences', async ({ page }) => {
  await mockS1(page, { frames: [] })
  await openView(page, 'audit')
  // The distinction the indicator exists for, said again where the rows are: a list
  // that is merely empty cannot tell them apart.
  await expect(page.locator(FEED)).toContainText('Nothing yet.')
  await expect(page.locator(FEED)).toContainText('connected')
})

test('nothing on this view mutates anything', async ({ page }) => {
  const sent = []
  await mockS1(page)
  await page.route('**/*', (route) => {
    if (route.request().method() !== 'GET') sent.push(route.request().url())
    return route.fallback()
  })
  await openView(page, 'audit')
  await expect(page.locator('main tbody tr').first()).toBeVisible()
  expect(sent).toEqual([])
})
