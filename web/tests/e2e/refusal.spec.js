// Rule 3 and rule 5, as executable assertions.
//
// This is the spec the interface is most answerable to. The claim is not "the UI
// handles errors"; it is three separate, checkable facts about every mutation on
// every page:
//
// 1. The control was **live before the click**. Nothing is hidden or disabled by
//    role, because a UI that guessed would eventually guess differently from the
//    service and the disagreement would be invisible.
// 2. The request was **actually sent**. A control that looks live and quietly does
//    nothing is worse than a disabled one.
// 3. The refusal is **rendered as the service wrote it** — its code, its status and
//    the role it needs — and a retry appears only where the service said
//    `retryable`. "Overloaded, try again" and "forbidden" call for opposite
//    actions, and one "something went wrong" would hide which this is.
import { expect, test } from '@playwright/test'
import { fixture, mockS1, openView, refusal } from '../support/s1.js'

// Approve and reject are on the promotion's own page, not on the queue: the
// evidence `SPEC.md` requires before the click is `GET /promotions/{id}`'s, and the
// queue serves counts. So the two decisions are reached by the proposal's URL.
const PROMOTION = `/promotions/${fixture('promotion').proposal}`

// Every mutation the UI offers today. A control missing from this table is a
// mutation whose refusal nobody checks, so the table is the inventory.
//
// **Every control here hands its error to `lib/components/Refusal.svelte`.** The
// table used to carry a `renders` flag and six `fixme`s: the views on
// `Fetch.svelte` printed `error.message` as one line of text with no control on it,
// so a 429 and a 403 were presented identically. `Fetch.svelte` is deleted and
// `Operations.svelte` is now Experiments, Budgets and Safety, so the three
// assertions below are assertions for every row.
const MUTATIONS = [
  {
    view: PROMOTION,
    control: 'Approve',
    path: '**/promotions/*/approve',
    method: 'POST',
  },
  {
    view: PROMOTION,
    control: 'Reject',
    path: '**/promotions/*/reject',
    method: 'POST',
  },
  {
    view: 'members',
    control: 'Drain this deployment',
    path: '**/deployments/*/drain',
    method: 'POST',
  },
  {
    view: 'allocation',
    control: 'Sign and publish',
    path: '**/policy',
    method: 'POST',
  },
  {
    view: 'allocation',
    control: 'Turn auto-incorporate on',
    path: '**/policy/auto-incorporate',
    method: 'POST',
  },
  // The fourth act, which had no control at all until Experiments was written:
  // `POST /experiments` was served, authorised and documented and reachable from
  // nothing, so the one mutation this system exists for had no refusal to check.
  {
    view: 'experiments',
    control: 'Submit this run',
    path: '**/experiments',
    method: 'POST',
  },
  { view: 'experiments', control: 'pause', path: '**/experiments/*/pause', method: 'POST' },
  { view: 'experiments', control: 'resume', path: '**/experiments/*/resume', method: 'POST' },
  { view: 'experiments', control: 'cancel', path: '**/experiments/*/cancel', method: 'POST' },
  { view: 'budgets', control: 'Set this cap', path: '**/budgets/*', method: 'POST' },
  // The third act, both halves. Engaging is an operator's and releasing is an
  // admin's, and neither control is hidden or disabled by the role this session
  // holds — which is what makes the asymmetry something the service states rather
  // than something the UI implements.
  {
    view: 'safety',
    control: 'Engage this kill switch',
    path: '**/killswitch',
    method: 'POST',
  },
  {
    view: 'safety',
    control: 'Release this switch',
    path: '**/killswitch/*',
    method: 'DELETE',
  },
]

const FORBIDDEN = refusal(
  'unauthorized',
  'forbidden: approving a promotion (needs approver)',
  false,
  'approver',
)
const OVERLOADED = refusal('overloaded', 'the queue is saturated; try again', true)

/** Serve `body` with `status` for this mutation, and report what was sent. */
async function refuseWith(page, mutation, status, body) {
  const sent = []
  await page.route(mutation.path, async (route) => {
    if (route.request().method() !== mutation.method) return route.fallback()
    sent.push(route.request())
    await route.fulfill({
      status,
      contentType: 'application/json',
      body: JSON.stringify(body),
    })
  })
  return sent
}

function control(page, mutation) {
  return page.getByRole('button', { name: mutation.control, exact: true }).first()
}

for (const mutation of MUTATIONS) {
  const name = `${mutation.view} · ${mutation.control}`

  test(`${name} is live before the click and renders what the service refused`, async ({
    page,
  }) => {
    await mockS1(page)
    await openView(page, mutation.view)
    const sent = await refuseWith(page, mutation, 403, FORBIDDEN)

    const button = control(page, mutation)
    // Rule 3, checked before anything is clicked: the control is not disabled and
    // not absent, whatever role the session holds.
    await expect(button).toBeVisible()
    await expect(button).toBeEnabled()

    await button.click()

    // Rule 3's other half: the request reached the service. The refusal on screen
    // is the service's answer and not a local guess about it.
    await expect.poll(() => sent.length).toBeGreaterThan(0)
    await expect(page.getByText(FORBIDDEN.error.detail, { exact: false })).toBeVisible()

    // Rule 5: a refusal that is not retryable offers no retry, because offering one
    // would invite an operator to click until the permission appeared.
    await expect(page.getByRole('button', { name: /retry/i })).toHaveCount(0)
  })

  // The `code`, the HTTP status and `needs`: all three are on `ApiError`, and all
  // three were dropped by the views that printed `error.message`. Nothing prints
  // `error.message` any more.
  test(
    `${name} names the refusal's code and the role it needs`,
    async ({ page }) => {
      await mockS1(page)
      await openView(page, mutation.view)
      await refuseWith(page, mutation, 403, FORBIDDEN)
      await control(page, mutation).click()

      await expect(page.locator('.refusal .code')).toHaveText('unauthorized')
      await expect(page.locator('.refusal .status')).toHaveText('HTTP 403')
      await expect(page.locator('.refusal .needs')).toContainText('approver')
    },
  )

  // A retry of a refused mutation re-sends it under the *same* idempotency key —
  // `api/http.js` releases a key only on success — so the service answers it once
  // however many times the button is pressed.
  test(
    `${name} offers a retry when the service said the refusal was retryable`,
    async ({ page }) => {
      await mockS1(page)
      await openView(page, mutation.view)
      const sent = await refuseWith(page, mutation, 429, OVERLOADED)
      await control(page, mutation).click()
      await expect.poll(() => sent.length).toBe(1)

      const retry = page.getByRole('button', { name: /retry/i })
      await expect(retry).toBeVisible()
      await retry.click()
      await expect.poll(() => sent.length).toBe(2)
    },
  )
}

// A read, held to the same three facts. Reads and mutations now render the same
// component, which is the point of there being one.
test('a refused read is rendered with its status and offers no retry', async ({ page }) => {
  await mockS1(page)
  await page.route('**/promotions', (route) =>
    route.fulfill({
      status: 403,
      contentType: 'application/json',
      body: JSON.stringify(
        refusal('unauthorized', 'forbidden: reading the promotion queue (needs viewer)', false, 'viewer'),
      ),
    }),
  )
  await openView(page, 'promotions')

  await expect(page.getByText(/forbidden: reading the promotion queue/)).toBeVisible()
  // `Refusal.svelte`'s four fields: the code, the status — necessary while
  // `unauthorized` covers both 401 and 403 — the detail, and what it would need.
  await expect(page.locator('.refusal .code')).toHaveText('unauthorized')
  await expect(page.locator('.refusal .status')).toHaveText('HTTP 403')
  await expect(page.locator('.refusal .needs')).toContainText('viewer')
  await expect(page.getByRole('button', { name: /retry/i })).toHaveCount(0)
})

test('a retryable read offers a retry, and the retry sends the request again', async ({
  page,
}) => {
  await mockS1(page)
  let attempts = 0
  await page.route('**/promotions', (route) => {
    attempts += 1
    route.fulfill({
      status: 429,
      contentType: 'application/json',
      body: JSON.stringify(OVERLOADED),
    })
  })
  await openView(page, 'promotions')

  await expect(page.getByText(/the queue is saturated/)).toBeVisible()
  const before = attempts
  await page.getByRole('button', { name: /retry/i }).click()
  await expect.poll(() => attempts).toBeGreaterThan(before)
})
