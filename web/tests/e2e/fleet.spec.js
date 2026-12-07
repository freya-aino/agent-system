// One resource, read three ways — and one act that says what it actually did.
//
// `GET /deployments` answers full `DeploymentView`s: instances, members, functions
// and the 240-sample capacity ring (`crates/s1/src/readmodel.rs`). Served surface,
// Live members and Capacity are therefore three readings of **one** fold, not three
// polls of the same bytes. Each of those views used to fetch `/deployments` for the
// bundle list and then a second route for the thing it was actually showing, which
// bought a second `as of` time for an answer the first request already held — and
// two panels disagreeing about one deployment is exactly what rule 4's sentence is
// supposed to make impossible.
//
// `overview.spec.js` pins the same property for Overview's three panels. This file
// pins it per view, and pins the one mutation on Live members: drain edits the
// **draft** policy and nothing more, so the page says so rather than claiming an
// effect S1 cannot have. S2 pulls.
import { expect, test } from '@playwright/test'
import { mockS1, openView, refusal } from '../support/s1.js'

/** Count the GETs that reach each pattern. */
async function count(page, patterns) {
  /** @type {Record<string, number>} */
  const reads = {}
  for (const pattern of patterns) {
    reads[pattern] = 0
    await page.route(pattern, async (route) => {
      if (route.request().method() === 'GET') reads[pattern] += 1
      await route.fallback()
    })
  }
  return reads
}

const ONE_FOLD = [
  {
    view: 'served',
    // The panel has rendered, so the read has landed: without something to wait on,
    // a count of one is also what a page that fetched nothing scores.
    shows: 'Advertised functions',
    second: '**/deployments/*/functions',
  },
  { view: 'members', shows: 'Internal cohort', second: '**/deployments/*/members' },
  { view: 'capacity', shows: 'Capacity and latency', second: '**/deployments/*/members' },
]

for (const subject of ONE_FOLD) {
  test(`${subject.view} reads /deployments once and nothing else`, async ({ page }) => {
    await mockS1(page)
    const reads = await count(page, ['**/deployments', subject.second])
    await openView(page, subject.view)
    await expect(page.getByRole('heading', { name: subject.shows }).first()).toBeVisible()
    await expect(page.locator('main .projection').first()).toContainText(/as of /)

    expect(reads['**/deployments']).toBe(1)
    expect(reads[subject.second]).toBe(0)
  })
}

test('a drain says it edited the draft, and hands off to the page that signs', async ({
  page,
}) => {
  // `drain_member` (`crates/s1/src/service.rs`) sets the deployment's *draft* state
  // to `draining` and its share to zero. Nothing is in force until an admin signs
  // the policy and each instance pulls it, so a control that reported "drained"
  // would be claiming an effect S1 does not have.
  await mockS1(page)
  await openView(page, 'members')

  await page.getByRole('button', { name: 'Drain this deployment', exact: true }).click()
  await expect(page.getByText(/issue the policy with POST \/policy/)).toBeVisible()
  await expect(
    page.getByRole('link', { name: /Allocation — the diff against what is in force/ }),
  ).toHaveAttribute('href', '#/allocation')
})

test('a drain is offered to every role, and the refusal names the role it needs', async ({
  page,
}) => {
  // Rule 3 as it applies to the one mutation on this view: the session here holds a
  // viewer token, which cannot drain. The button is live anyway and the service's
  // answer is what the reader sees.
  await mockS1(page, { token: 'dev-viewer-token' })
  await openView(page, 'members')

  const button = page.getByRole('button', { name: 'Drain this deployment', exact: true })
  await expect(button).toBeEnabled()
  await page.route('**/deployments/*/drain', (route) =>
    route.fulfill({
      status: 403,
      contentType: 'application/json',
      body: JSON.stringify(
        refusal('unauthorized', 'forbidden: draining a member (needs operator)', false, 'operator'),
      ),
    }),
  )
  await button.click()

  const shown = page.locator('.refusal')
  await expect(shown).toContainText('unauthorized')
  await expect(shown).toContainText('HTTP 403')
  await expect(shown).toContainText('needs')
  await expect(shown).toContainText('operator')
  // Not retryable: the service will answer the same way until the role changes.
  await expect(page.getByRole('button', { name: /retry/i })).toHaveCount(0)
})

test('the capacity window is stated per deployment, with how much of it there is', async ({
  page,
}) => {
  // Rule 4's second half, on the view the ring belongs to. The golden fixture holds
  // one sample of the 240 the read model keeps, and one sample drawn without that
  // count is the same picture as 240.
  await mockS1(page)
  await openView(page, 'capacity')
  const window = page.locator('main .projection').first()
  await expect(window).toContainText('1 of the last 240 samples the read model keeps')
  await expect(window).toContainText('a window, not the history')
})

test('a deployment with no capacity report says so rather than drawing an empty ring', async ({
  page,
}) => {
  // Absent, not zero. A registered deployment that has signed no telemetry has no
  // p99 and no share; a series of zeros would be a measurement of a system nobody
  // measured.
  await mockS1(page, {
    deployments: {
      deployments: [
        {
          bundle: 'sha256:' + 'a'.repeat(64),
          instances: [],
          members: [],
          functions: [],
          capacity: [],
          last_seq: 0,
          last_seen: 0,
        },
      ],
    },
  })
  await openView(page, 'capacity')
  await expect(page.getByText(/No capacity report yet/)).toBeVisible()
  // And no window caveat, because there is no window to caveat.
  await expect(page.locator('main')).not.toContainText('of the last 240 samples')
})
