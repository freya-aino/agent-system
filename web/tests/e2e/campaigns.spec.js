// What the meta-optimizer is spending, under which method, and against what.
//
// Every test here is a way this view could flatten a trade-off into a score, which
// is the one thing `PRODUCT.md` says success is the absence of. The responses are
// the golden fixtures, so the shapes are the service's: `/campaigns` is a fold of
// the log plus the writer's published snapshot, and `/rl` is the policy that log
// names.
//
// Three of them pin an **absence**. `campaigns.json` carries `baseline: null`
// because nothing in this workspace appends C7's `baseline_result`, and `rl.json`
// carries `checkpoint: null` and `restored: false` because the only thing that
// writes a checkpoint is a campaign naming `rl`, which is refused for want of one.
// A view that drew `0.0000` or an empty cell for either would read as a campaign
// that tied, or as a policy that is in force and has learned nothing.
import { expect, test } from '@playwright/test'
import { fixture, mockS1, openView } from '../support/s1.js'

const golden = () => fixture('campaigns')

test('every value figure carries the number of slices it was measured over', async ({ page }) => {
  await mockS1(page)
  await openView(page, 'campaigns')
  const record = golden().campaigns[0]
  const row = page.locator('main tbody tr').first()

  await expect(row).toContainText(record.slices.last_value.toFixed(4))
  await expect(row).toContainText(record.slices.best_value.toFixed(4))
  // Rule 1: a best value over one slice and one over forty are different claims, so
  // the `n` travels with each figure and not once for the row — the last value, the
  // best value, the stop's value and the slice count itself.
  const marks = await row.locator(`.n:text-is("n=${record.slices.n}")`).count()
  expect(marks, 'every value figure in the row carries its own n').toBeGreaterThanOrEqual(3)
  // And rule 1's second half: `n` below 20 is marked, so the reader's confidence
  // tracks the evidence rather than the rendering.
  expect(record.slices.n).toBeLessThan(20)
  await expect(row.locator('.n.thin').first()).toBeVisible()
})

test('the baseline comparison says why it is not there, where it would be', async ({ page }) => {
  await mockS1(page)
  await openView(page, 'campaigns')
  expect(golden().campaigns[0].baseline).toBeNull()
  // Absent with its reason, in the column the comparison belongs in. "Not a tie and
  // not a loss" is the distinction: a blank cell in a comparison column is read as
  // a result.
  await expect(page.locator('main tbody tr').first()).toContainText(
    /nothing appends .*baseline_result.* yet/,
  )
  await expect(page.locator('main')).not.toContainText('0.0000')
})

test('a trained policy is never implied: the absence and its reason are on screen', async ({
  page,
}) => {
  await mockS1(page)
  await openView(page, 'campaigns')
  const state = fixture('rl')
  expect(state.restored).toBe(false)
  expect(state.checkpoint).toBeNull()

  // `/rl` is folded into this view rather than given a rail entry: the checkpoint
  // is a fact about the campaign's method, and two pages would let a reader answer
  // "which method" without answering "is a policy in force".
  const policy = page.locator('main section.panel').filter({ hasText: 'Trained policy' })
  await expect(policy).toContainText('no policy in force')
  // Both of the route's refusals, kept apart: this node runs under none, and the
  // log names none. One sentence for both would let a reader take the second as the
  // whole story and wait for it to resolve.
  await expect(policy).toContainText(state.restored_absent)
  await expect(policy).toContainText(state.checkpoint_absent)
  // And the method beside them is not evidence that it was chosen over `rl`.
  await expect(page.locator('main')).toContainText(golden().running.policy_absent)
})

test('a checkpoint that does not verify is a refusal, not an absence', async ({ page }) => {
  // The one failure the route must not flatten: bytes that re-encode to a hash
  // other than the one the log named are a broken deployment, and "no policy yet"
  // is a state that resolves on its own. `rl::load` returns the error; the view
  // renders it as the service wrote it.
  await mockS1(page)
  await page.route('**/rl', (route) =>
    route.fulfill({
      status: 400,
      contentType: 'application/json',
      body: JSON.stringify({
        error: {
          code: 'bad_request',
          detail: 'checkpoint: the object at sha256:0202 re-encodes as sha256:0303',
          retryable: false,
        },
      }),
    }),
  )
  await openView(page, 'campaigns')
  const policy = page.locator('main section.panel').filter({ hasText: 'Trained policy' })
  await expect(policy.locator('.refusal')).toBeVisible()
  await expect(policy).toContainText('re-encodes as')
  await expect(policy).not.toContainText('nothing has trained a policy here')
})

test('the unreadable count is on screen, whatever it is', async ({ page }) => {
  await mockS1(page)
  await openView(page, 'campaigns')
  // A fold cannot refuse — it is handed the log — so an event of a campaign kind
  // whose `data` did not decode is counted rather than skipped. A dashboard that
  // dropped them silently would make noticing unreliable, which is the one thing it
  // is for.
  await expect(page.locator('main .unreadable')).toContainText('0 unreadable')

  await page.route('**/campaigns', (route) =>
    route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ ...golden(), unreadable: 3 }),
    }),
  )
  await page.reload()
  await expect(page.locator('main .unreadable')).toContainText('3 unreadable')
  await expect(page.locator('main .unreadable.warn')).toBeVisible()
})

test('a node that drives no campaign says so, and does not draw an empty one', async ({ page }) => {
  await mockS1(page, { campaigns: fixture('campaigns_empty') })
  await openView(page, 'campaigns')
  const none = fixture('campaigns_empty')
  // `[search.campaign]` declaring none is a legal state: the writer runs C6's
  // selection step directly, which is the shape M4 fixes. It is not a campaign
  // spending zero and not a fault.
  await expect(page.locator('main')).toContainText(none.running_absent)
  await expect(page.locator('main table')).toHaveCount(0)
})

test('nothing on this view mutates anything', async ({ page }) => {
  // A viewer surface: `GET` is the only verb the service serves on a campaign,
  // because a campaign is the writer's to run and not a caller's.
  const sent = []
  await mockS1(page)
  await page.route('**/*', (route) => {
    if (route.request().method() !== 'GET') sent.push(route.request().url())
    return route.fallback()
  })
  await openView(page, 'campaigns')
  await expect(page.locator('main tbody tr').first()).toBeVisible()
  expect(sent).toEqual([])
})
