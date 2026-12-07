// The first of the four acts: incorporate a candidate.
//
// `SPEC.md` names what must be on screen before the click, and this is the surface
// that spends the system's credibility, so each clause is a test:
//
// - every gate the change class requires, **including the ones nothing has run**
// - each statistic with its `n`, and an `n` below 20 marked
// - live and inbound evidence kept apart
// - `blocked_by`
// - who proposed it, because `four_eyes` is on by default and self-approval is
//   refused by comparing the decider against the proposal's provenance
//
// And rule 3 over the top of all of it: the controls are sent whatever role the
// session holds, including the proposer's own, because the refusal names what it
// would need and a greyed-out button does not.
//
// Every test here fails on the parent commit, where `#/promotions/<id>` rendered
// `Unrouted` and the two controls were on the queue.
import { expect, test } from '@playwright/test'
import { fixture, mockS1, promotionDetail, TOKENS } from '../support/s1.js'

const golden = fixture('promotion')
/** The id the view is opened at. The body answers for whatever is in the URL. */
const ID = golden.proposal
const open = (page) => page.goto(`/#/promotions/${ID}`)

/** The row for one gate, by the gate's own name in the first cell. */
const gateRow = (page, gate) =>
  page.locator('tbody tr').filter({ has: page.locator(`td code:text-is("${gate}")`) })

// The two tests that hold the gate table to rules 1 and 6 — a gate with no result
// is a row, and it shows no statistic rather than a zero — live in
// `evidence.spec.js`, with the rest of those two rules.
test('live and inbound evidence are kept apart, with the n under each', async ({ page }) => {
  await mockS1(page, { token: TOKENS.approver })
  await open(page)

  // The golden proposal carries one inbound result and no live one. A gate judged
  // on production evidence and one judged on inbound evaluation are different
  // claims, so the figure appears under the side it was measured on and the other
  // side says it has none.
  const judged = golden.inbound[0]
  const row = gateRow(page, judged.gate)
  await expect(row.locator('td').nth(2)).toHaveText(judged.statistic.toFixed(3))
  await expect(row.locator('td').nth(3)).toHaveText(judged.threshold.toFixed(3))
  await expect(row.locator('td').nth(4)).toContainText(String(judged.n))
  // The live half of that same row: absent, with its reason.
  await expect(row.getByText('no result on this evidence')).toHaveCount(1)

  await expect(
    page.getByRole('columnheader', { name: 'judged on inbound evaluation' }),
  ).toBeVisible()
  await expect(
    page.getByRole('columnheader', { name: 'judged on live production evidence' }),
  ).toBeVisible()
})

test('an n below twenty is marked twice, and colour is not the only channel', async ({
  page,
}) => {
  // `n = 7` must *look* thin. The direction contract asks thin evidence to carry a
  // channel that is not hue, because at this table's density a warm colour on a
  // two-digit number is a glance away from invisible.
  const thin = {
    effect: golden.effect.map((gate, i) => (i === 0 ? { ...gate, n: 7, statistic: 0.41 } : gate)),
    inbound: golden.inbound.map((result) => ({ ...result, n: 7, statistic: 0.41 })),
  }
  await mockS1(page, { token: TOKENS.approver, promotion: thin })
  await open(page)

  const row = gateRow(page, golden.inbound[0].gate)
  await expect(row.locator('.n.thin')).toHaveText('7')
  await expect(row.locator('.thinword')).toHaveText('thin')
})

test('a well-evidenced n is not marked, because a marker on everything marks nothing', async ({
  page,
}) => {
  await mockS1(page, { token: TOKENS.approver })
  await open(page)

  const row = gateRow(page, golden.inbound[0].gate)
  expect(golden.inbound[0].n).toBeGreaterThanOrEqual(20)
  await expect(row.locator('.n.thin')).toHaveCount(0)
  await expect(row.locator('.thinword')).toHaveCount(0)
})

test('blocked_by is on screen, as the service worded it', async ({ page }) => {
  await mockS1(page, { token: TOKENS.approver })
  await open(page)

  expect(golden.blocked_by.length).toBeGreaterThan(0)
  await expect(page.getByRole('heading', { name: 'Not buildable' })).toBeVisible()
  for (const reason of golden.blocked_by) {
    await expect(page.locator('.verdict')).toContainText(reason)
  }
})

test('who proposed it is on screen beside the four-eyes flag', async ({ page }) => {
  await mockS1(page, { token: TOKENS.approver })
  await open(page)

  // The record `four_eyes` is compared against. The route served the flag without
  // it, so an approver could read "four eyes: on" with nothing saying whether they
  // were the proposer.
  const rail = page.locator('.decide')
  await expect(rail).toContainText(golden.provenance.produced_by)
  for (const actor of golden.provenance.gated_by) {
    await expect(rail).toContainText(actor)
  }
  await expect(rail).toContainText('on for this class')
})

test('the proposer is warned and the button still sends — no permission is guessed', async ({
  page,
}) => {
  // Rule 3, at the one place it costs something. `/me` says who this session is and
  // the provenance says who proposed; the page may annotate, and it may not disable.
  await mockS1(page, {
    token: TOKENS.approver,
    me: { id: 'o-1', role: 'approver', actions: [] },
    promotion: { provenance: { produced_by: 'human:o-1', gated_by: [] } },
  })
  await open(page)

  const approve = page.getByRole('button', { name: 'Approve' })
  await expect(page.locator('.whoami.warn')).toContainText('will refuse your approval')
  await expect(approve).toBeEnabled()

  // And it really is sent: the refusal comes back from the service and is rendered
  // with its code, its status and the role it would need.
  await page.route('**/promotions/*/approve', (route) =>
    route.fulfill({
      status: 403,
      contentType: 'application/json',
      body: JSON.stringify({
        error: {
          code: 'forbidden',
          detail: 'human:o-1 produced this candidate; four eyes requires another approver',
          retryable: false,
          needs: 'a second approver',
        },
      }),
    }),
  )
  await approve.click()
  const refusal = page.locator('.refusal')
  await expect(refusal).toContainText('forbidden')
  await expect(refusal).toContainText('HTTP 403')
  await expect(refusal).toContainText('a second approver')
  // Not retryable: the service will answer the same way until something changes, so
  // no retry is offered.
  await expect(refusal.getByRole('button', { name: 'retry' })).toHaveCount(0)
})

test('with four eyes off, the page says the comparison is not made', async ({ page }) => {
  await mockS1(page, { token: TOKENS.approver, promotion: { four_eyes: false } })
  await open(page)
  await expect(page.locator('.decide')).toContainText('off for this class')
  await expect(page.locator('.decide')).toContainText('can incorporate it alone')
})

test('an approval reports what the service did, not what the click intended', async ({
  page,
}) => {
  await mockS1(page, { token: TOKENS.approver })
  await open(page)

  await page.getByRole('button', { name: 'Approve' }).click()
  // `build_requested` is the field the service answers with. Reading a field no
  // response carries is how every approval — including one that queued a build —
  // once reported itself as still blocked by an empty list.
  await expect(page.locator('.outcome')).toContainText('A build has been queued')
  await expect(page.locator('.outcome')).toContainText('S2 pulls')
})

test('an approval that queued no build says what is still missing', async ({ page }) => {
  await mockS1(page, {
    token: TOKENS.approver,
    approved: {
      decision: 'approved',
      build_requested: false,
      blocked_by: ['0 human approval(s) of schema_change; the policy asks for 2'],
    },
  })
  await open(page)

  await page.getByRole('button', { name: 'Approve' }).click()
  await expect(page.locator('.outcome')).toContainText('the policy asks for 2')
  await expect(page.locator('.outcome')).not.toContainText('A build has been queued')
})

test('the hashes on this page are not dead ends', async ({ page }) => {
  await mockS1(page, { token: TOKENS.approver })
  await open(page)

  // Rule 7, on the surface that had the most of them: the candidate, the baseline,
  // the gate policy and every evidence hash link into the view that explains them.
  await expect(page.locator(`main a[href="#/units/${golden.candidate}"]`).first()).toBeVisible()
  await expect(page.locator(`main a[href="#/units/${golden.baseline}"]`)).toBeVisible()
  await expect(page.locator(`main a[href="#/units/${golden.gate_policy.id}"]`)).toBeVisible()
  await expect(page.locator(`main a[href="#/lineages/${golden.candidate}"]`)).toBeVisible()

  await page.locator(`main a[href="#/lineages/${golden.candidate}"]`).click()
  await expect(page.locator('main h1')).toHaveText('Lineage')
})

test('a decision taken under another policy says it is not counted', async ({ page }) => {
  // `approval::check` skips a decision whose `policy_hash` is not the one in force.
  // A decision on screen that the count ignored has to say so, or the reader cannot
  // reconcile "one approval" with "0 human approvals".
  await mockS1(page, {
    token: TOKENS.approver,
    promotion: {
      decisions: [
        {
          proposal: ID,
          actor: 'human:a-1',
          reason: 'reads fine',
          scope: 'schema_change',
          decision: 'approve',
          policy_hash: 'sha256:00000000000000000000000000000000000000000000000000000000000000ff',
        },
      ],
    },
  })
  await open(page)

  const decisions = page.locator('.decisions li').first()
  await expect(decisions).toContainText('human:a-1')
  await expect(decisions).toContainText('is not the one in force')
})

test('a URL for another promotion does not render this one under its hash', async ({ page }) => {
  // The failure `router.spec.js` is about, one level in: the shell does not remount
  // the view on a hashchange, so a reload for a second id leaves the first body in
  // the store. Drawing it would put one candidate's gates under another's heading.
  const other = 'sha256:0606060606060606060606060606060606060606060606060606060606060606'
  await mockS1(page, { token: TOKENS.approver })
  await open(page)
  await expect(page.locator('.gates tbody tr').first()).toBeVisible()

  let answer = null
  await page.route('**/promotions/*', async (route) => {
    if (route.request().method() !== 'GET') return route.fallback()
    // Deliberately wrong: the service's answer is for a different proposal.
    answer = promotionDetail(ID)
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify(answer),
    })
  })
  await page.goto(`/#/promotions/${other}`)
  await expect(page.locator('main')).toContainText('Reading the proposal…')
  await expect(page.locator('.gates')).toHaveCount(0)
})

test('it says it is a fold of the log, and when it was read', async ({ page }) => {
  await mockS1(page, { token: TOKENS.approver })
  await open(page)
  // Rule 4. The gates are C9's own explanation over the log, not a second opinion
  // computed here, and the line says which.
  await expect(page.locator('main .projection')).toContainText("C9's own explanation")
  await expect(page.locator('main .projection time')).toBeVisible()
})
