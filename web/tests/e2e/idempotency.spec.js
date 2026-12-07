// An idempotency key on every mutation, and the same key for the same intent.
//
// The transport requires the key (`PRODUCT.md`: "an idempotency key required on
// every mutation"), and the reason is the double click: a second request carrying
// the first one's key returns the first answer instead of doing the work again. A
// key minted per *call* satisfies the schema and defeats the mechanism, because the
// service has no way to tell a retry from a second decision.
import { expect, test } from '@playwright/test'
import { fixture, mockS1, openView } from '../support/s1.js'

// The two decisions are on the promotion's own page, which is where the evidence
// they require is served.
const PROMOTION = `/promotions/${fixture('promotion').proposal}`

/** Record the bodies of every mutation sent to `pattern`. */
async function record(page, pattern, { method = 'POST', delay = 0 } = {}) {
  const bodies = []
  await page.route(pattern, async (route) => {
    if (route.request().method() !== method) return route.fallback()
    bodies.push(route.request().postDataJSON())
    if (delay) await new Promise((resume) => setTimeout(resume, delay))
    try {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ ok: true, build_requested: true, blocked_by: [] }),
      })
    } catch {
      /* the test ended with a request in flight */
    }
  })
  return bodies
}

test('every mutation carries an idempotency key', async ({ page }) => {
  await mockS1(page)
  await openView(page, PROMOTION)
  const approvals = await record(page, '**/promotions/*/approve')

  await page.getByRole('button', { name: 'Approve', exact: true }).first().click()
  await expect.poll(() => approvals.length).toBe(1)
  expect(approvals[0].idempotency_key).toBeTruthy()
})

test('a different intent carries a different key', async ({ page }) => {
  await mockS1(page)
  await openView(page, PROMOTION)
  const approvals = await record(page, '**/promotions/*/approve')
  const rejections = await record(page, '**/promotions/*/reject')

  await page.getByRole('button', { name: 'Approve', exact: true }).first().click()
  await expect.poll(() => approvals.length).toBe(1)
  await page.getByRole('button', { name: 'Reject', exact: true }).last().click()
  await expect.poll(() => rejections.length).toBe(1)

  // Two decisions, two keys: approving one candidate must never be answered with
  // the stored result of rejecting another.
  expect(rejections[0].idempotency_key).not.toBe(approvals[0].idempotency_key)
  // And the key names its intent, which is what makes a replayed answer legible in
  // the log rather than an opaque UUID.
  expect(approvals[0].idempotency_key).toMatch(/^approve:/)
  expect(rejections[0].idempotency_key).toMatch(/^reject:/)
})

test(
  'a double-clicked mutation sends the same key twice, so it cannot act twice',
  async ({ page }) => {
    // This was `fixme`, and the reason was a real defect: `idempotencyKey()` minted
    // a fresh `randomUUID()` on every call, so the second click was a second intent
    // as far as the service could tell — two approvals on a queue whose whole
    // purpose is that incorporating a candidate is a deliberate, attributable act.
    // The key is now held per intent until the mutation settles.
    //
    // The kill switch is the clearest case, and deliberately so: it is the one
    // control in the interface whose effect is that the system stops, and it is
    // never disabled while a request is in flight — on that control a button that
    // stops taking clicks is the wrong failure, and the key is the mechanism rather
    // than a second guard that hides whether the first works.
    await mockS1(page)
    await openView(page, 'safety')
    const engagements = await record(page, '**/killswitch', { delay: 400 })

    await page.getByRole('button', { name: 'Engage this kill switch' }).dblclick()

    await expect.poll(() => engagements.length).toBe(2)
    expect(engagements[1].idempotency_key).toBe(engagements[0].idempotency_key)
  },
)
