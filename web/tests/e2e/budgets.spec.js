// Where is the money going, and what caps are in force?
//
// `GET /budgets` served the settled ledger lines and the soft-cap alerts and nothing
// else, so an account with no finished run said nothing at all and the headroom
// `SPEC.md`'s fourth act requires before a dispatch was on no response in the
// system. The route now serves `accounts`, and **three things in that response are
// shaped the way they are so that a view cannot lie.** Each one is a case where
// drawing a `0` inverts the claim, and each one is a test here:
//
// - `headroom` is a per-dimension object of **nullable** numbers. `exceeds` reads a
//   cap dimension of `0` as unbounded, so a `0` in a headroom column would say
//   "nothing left" about exactly the account that may spend without limit.
// - `soft_cap` and `soft_headroom` are `null` where there is no soft cap, and
//   `window.window_ms` and `window.from` are `null` for an all-time account — never
//   `0`, which reads as the epoch.
// - Headroom is **signed**, and an overrun is published as the overrun. Settlement
//   charges what a run actually spent, so the overshoot is real money.
//
// And `settled`, `reserved` and `committed` are all three served on purpose: money
// spent, money about to be, and the sum the caps are actually checked against. A
// budget held entirely by jobs in flight must not read as one already spent.
import { expect, test } from '@playwright/test'
import { fixture, mockS1, openView } from '../support/s1.js'

/** The golden account, by the case it carries. */
const account = (id) => fixture('budgets').accounts.find((a) => a.id === id)

/**
 * The `<section class="account">` one account is drawn in.
 *
 * Found by its own heading, not by `hasText`: `b-held` names `b-overrun` in its
 * chain and in its `blocked_by`, so a text filter matches two cards and the first
 * in the document is the wrong one. That is the bug this helper exists to not have.
 */
const card = (page, id) =>
  page
    .locator('section.account')
    .filter({ has: page.getByRole('heading', { name: id, exact: true }) })

/** One dimension's row inside an account's table. */
const row = (page, id, dimension) =>
  card(page, id).locator('tbody tr').filter({ hasText: dimension }).first()

test('a cap dimension of zero is unbounded, and its headroom is absent rather than zero', async ({
  page,
}) => {
  // The central case. `b-cost-only` caps money and nothing else, so three of its
  // four dimensions have no ceiling — and `headroom` carries `null` for each.
  await mockS1(page)
  await openView(page, 'budgets')
  const golden = account('b-cost-only')
  expect(golden.headroom.tokens, 'the fixture carries the case').toBeNull()

  await expect(row(page, 'b-cost-only', 'cost')).toContainText('$40.0000')
  for (const dimension of ['tokens', 'wall', 'runs']) {
    const cells = row(page, 'b-cost-only', dimension)
    // The cap says it is not a ceiling, and the headroom says it is not a figure.
    await expect(cells).toContainText('no ceiling')
    await expect(cells).toContainText('unbounded')
  }
})

test('an all-time account says all time rather than drawing the epoch', async ({ page }) => {
  // `window.window_ms` and `window.from` are `null` for an account with no rolling
  // window. A `0` in either reads as the epoch, which is why they are not `0`, and
  // the view has to draw the absence rather than the number.
  await mockS1(page)
  await openView(page, 'budgets')
  expect(account('b-cost-only').window.window_ms, 'the fixture carries the case').toBeNull()

  await expect(card(page, 'b-cost-only')).toContainText('all time')
  await expect(card(page, 'b-cost-only')).toContainText('no rolling window')
  // And a rolling one says what span its totals are a total over, because the same
  // number under an all-time cap is a different claim.
  await expect(card(page, 'b-web')).toContainText('rolling')
  await expect(card(page, 'b-web')).toContainText('1d 0h')
  // Nowhere on the page is 1970 drawn as a window's start.
  await expect(page.locator('main')).not.toContainText('1970')
})

test('headroom past a cap is published as the overrun and is not clamped at zero', async ({
  page,
}) => {
  // `b-overrun` reserved at its cap and settled above it. `Ledger::settle` charges
  // what the run actually spent and marks the account exhausted afterwards rather
  // than refusing the charge, so the overshoot happened and is the figure an
  // operator needs.
  await mockS1(page)
  await openView(page, 'budgets')
  expect(account('b-overrun').headroom.cost, 'the fixture carries the case').toBeLessThan(0)

  await expect(row(page, 'b-overrun', 'cost')).toContainText('over by $0.5000')
  await expect(card(page, 'b-overrun')).toContainText('exhausted')
})

test('the account that refuses a dispatch is named, even when it is not the one being read', async ({
  page,
}) => {
  // Rule 5. `b-held` is open and `dispatchable: false`, because its parent is
  // exhausted — and `dispatchable` alone does not say which ceiling refused, which
  // is the difference between raising this cap and raising the one above it.
  await mockS1(page)
  await openView(page, 'budgets')
  expect(account('b-held').blocked_by, 'the fixture carries the case').toBe('b-overrun')

  const held = card(page, 'b-held')
  await expect(held).toContainText('open')
  await expect(held).toContainText('nothing dispatches here')
  await expect(held).toContainText('b-overrun')
  // And the chain is links, because rule 7 says an id reaches the view that
  // explains it.
  await expect(held.getByRole('link', { name: 'b-overrun' }).first()).toHaveAttribute(
    'href',
    '#/budgets?account=b-overrun',
  )
})

test('a budget held entirely by jobs in flight does not read as one already spent', async ({
  page,
}) => {
  // `settled`, `reserved` and `committed` are three figures and three claims.
  // `b-lineage` has settled nothing and reserved $3: publishing only the sum would
  // make money about to be spent indistinguishable from money gone.
  await mockS1(page)
  await openView(page, 'budgets')
  const golden = account('b-lineage')
  expect(golden.settled.cost, 'the fixture carries the case').toBe(0)
  expect(golden.reserved.cost).toBeGreaterThan(0)

  const cells = row(page, 'b-lineage', 'cost').locator('td')
  // cap, settled, reserved, committed, headroom, soft cap, soft headroom.
  await expect(cells.nth(1)).toHaveText('$0.0000')
  await expect(cells.nth(2)).toHaveText('$3.0000')
  await expect(cells.nth(3)).toHaveText('$3.0000')
  // And nothing has settled against it, said as an absence rather than as a zero.
  await expect(card(page, 'b-lineage')).toContainText('no run has settled against this account')
})

test('an account with no soft cap has none, and a crossed soft cap is a decision not a stop', async ({
  page,
}) => {
  await mockS1(page)
  await openView(page, 'budgets')
  expect(account('b-overrun').soft_cap, 'the fixture carries the case').toBeNull()

  // Absent means there is no soft cap. It does not mean a soft cap of 0.
  await expect(row(page, 'b-overrun', 'cost')).toContainText('none')
  // And where there is one and it is crossed, the sentence says the cap is soft.
  await expect(card(page, 'b-lineage')).toContainText('The soft cap is crossed')
  await expect(card(page, 'b-lineage')).toContainText('dispatch continues')
  await expect(row(page, 'b-lineage', 'cost')).toContainText('over by $1.0000')
  // The alert list the service publishes, as the service publishes it.
  await expect(page.getByText('soft cap crossed: b-lineage', { exact: false })).toBeVisible()
})

test('the set-a-cap form says that a zero is unbounded, because it reads both ways', async ({
  page,
}) => {
  // An operator typing `0` means either "no ceiling" or "spend nothing", and the
  // service implements the first. This is the one thing on the form that could be
  // read backwards, so it is said in as many words and it names what is unbounded
  // as typed.
  await mockS1(page)
  await openView(page, 'budgets')

  const form = page.locator('section.panel').filter({
    has: page.getByRole('heading', { name: 'Set a cap', exact: true }),
  })
  await expect(form).toContainText('unbounded, not a ceiling of nothing')
  await expect(form).toContainText('every dimension is unbounded')

  // With no soft cap ticked, the absence is stated rather than left as empty inputs
  // a reader would fill with zeroes.
  await expect(form).toContainText('no threshold to cross, which is not a threshold of zero')
})

test('a cap is sent as the service wants it, and the refusal would be the service own', async ({
  page,
}) => {
  await mockS1(page)
  await openView(page, 'budgets')

  const sent = []
  await page.route('**/budgets/*', async (route) => {
    if (route.request().method() !== 'POST') return route.fallback()
    sent.push({ url: route.request().url(), body: route.request().postDataJSON() })
    await route.fallback()
  })

  await page.getByLabel('account id', { exact: true }).fill('b-new')
  await page.getByLabel('cost', { exact: true }).fill('12.5')
  await page.getByRole('button', { name: 'Set this cap' }).click()

  await expect.poll(() => sent.length).toBe(1)
  expect(sent[0].url).toMatch(/\/budgets\/b-new$/)
  expect(sent[0].body.cap).toEqual({ cost: 12.5, tokens: 0, wall_ms: 0, runs: 0 })
  // No soft cap is `null` and not a `Budget` of zeroes, which the service holds as
  // `Option<Budget>` for exactly that reason.
  expect(sent[0].body.soft_cap).toBeNull()
  expect(sent[0].body.idempotency_key).toMatch(/^budget:b-new:/)
})

test('an empty ledger is an absence of finished runs and not a spend of zero', async ({
  page,
}) => {
  await mockS1(page, { budgets: { accounts: [], entries: [], alerts: [], as_of: 1700000009000 } })
  await openView(page, 'budgets')

  await expect(
    page.getByText('absence of finished runs and not a spend of zero'),
  ).toBeVisible()
  await expect(page.getByText('absence of accounts and not a cap of zero')).toBeVisible()
  await expect(page.locator('main')).not.toContainText('$0.0000')
})

test('the ledger says a nested charge is several lines of one charge', async ({ page }) => {
  // A run settles once against **every** account in its chain, so the `cost` column
  // sums to more than the money spent. Summing it without saying so would be a
  // figure a review would quote.
  await mockS1(page)
  await openView(page, 'budgets')

  const settled = page.locator('section.panel').filter({
    has: page.getByRole('heading', { name: 'Settled runs', exact: true }),
  })
  await expect(settled).toContainText("one line per account in each run's chain")
  // Both lines of the one charge, against the two accounts in the chain.
  await expect(settled.locator('tbody tr')).toHaveCount(fixture('budgets').entries.length)
  await expect(settled.locator('tbody tr').filter({ hasText: 'b-overrun' })).toHaveCount(1)
  await expect(settled.locator('tbody tr').filter({ hasText: 'b-web' })).toHaveCount(1)
})

test('a pasted account URL marks the account it names', async ({ page }) => {
  // The URL is the saved query. There is no saved-query storage, so an operator
  // pastes `#/budgets?account=b-overrun` into an incident channel and the person
  // who opens it is looking at the account that was being talked about.
  await mockS1(page)
  await openView(page, 'budgets?account=b-overrun')

  await expect(card(page, 'b-overrun')).toHaveClass(/picked/)
  await expect(card(page, 'b-web')).not.toHaveClass(/picked/)
})
