// Rule 7, upward and downward: where did this come from, and what came of it?
//
// Every test here fails on the parent commit, where `#/lineages/<root>` matched the
// route table and rendered `Unrouted`: the route was served, `getLineage` was
// written, and nothing called either.
import { expect, test } from '@playwright/test'
import { lineageOf, mockS1, TOKENS } from '../support/s1.js'

const ROOT = 'sha256:0202020202020202020202020202020202020202020202020202020202020202'
const body = lineageOf(ROOT)
const open = (page, root = ROOT) => page.goto(`/#/lineages/${root}`)

test('the lineage parent and a recombination parent are not drawn the same', async ({
  page,
}) => {
  await mockS1(page, { token: TOKENS.viewer })
  await open(page)

  // `parents[0]` is the lineage parent and a higher index is a recombination
  // parent, which is genealogy and not lineage. Every committed Unit belongs to
  // exactly one lineage, and `lineage_root` follows index 0 only — so a view that
  // drew all parents alike would make the root unexplainable.
  const lineage = body.ancestors.filter((edge) => edge.index === 0)
  const recombination = body.ancestors.filter((edge) => edge.index !== 0)
  expect(recombination.length).toBeGreaterThan(0)
  await expect(page.locator('.up .lineage')).toHaveCount(lineage.length)
  await expect(page.locator('.up').getByText('recombination · index 1')).toBeVisible()
})

test('ancestors are grouped by hop, because a hop is the distance', async ({ page }) => {
  await mockS1(page, { token: TOKENS.viewer })
  await open(page)

  const hops = new Set(body.ancestors.map((edge) => edge.hop))
  for (const hop of hops) {
    await expect(page.getByRole('heading', { name: new RegExp(`^hop ${hop}`) })).toBeVisible()
  }
})

test('the downward read says it is one hop and not the subtree', async ({ page }) => {
  await mockS1(page, { token: TOKENS.viewer })
  await open(page)

  // Rule 4: a bounded window says it is a window. `lineage_of` asks C4 for depth 1,
  // so the children on screen are the direct children and nothing deeper. Saying so
  // is the difference between "this branch stopped" and "this read stopped".
  await expect(page.locator('main .projection')).toContainText('descendants to 1 hop')
  await expect(page.locator('main')).toContainText('This is a bound and not the subtree')
})

test('a lineage with no children says none yet, never zero', async ({ page }) => {
  await mockS1(page, { token: TOKENS.viewer, lineage: { children: [] } })
  await open(page)
  // Rule 6. A Unit the search has not varied has not been judged, which is a
  // different claim from a Unit whose descendants all failed.
  // The field says what is absent and why. Not a `0`, which is a measurement, and
  // not an em dash either — the reason is the whole of the claim.
  const children = page.locator('.root .facts div').filter({ hasText: 'direct children' })
  await expect(children.locator('dd')).toHaveText(
    'none yet — nothing has descended from it',
  )
})

test('a seed says it is the root rather than showing an empty parent', async ({ page }) => {
  await mockS1(page, {
    token: TOKENS.viewer,
    lineage: { lineage_root: ROOT, ancestors: [] },
  })
  await open(page)
  await expect(page.locator('main')).toContainText('this unit is the lineage root')
  await expect(page.locator('main')).toContainText('No edge upward')
})

test('every hash here links on, and a child reaches its own lineage', async ({ page }) => {
  await mockS1(page, { token: TOKENS.viewer })
  await open(page)

  const child = body.children[0].child
  await expect(page.locator(`main a[href="#/units/${ROOT}"]`).first()).toBeVisible()
  await expect(
    page.locator(`main a[href="#/lineages/${body.lineage_root}"]`).first(),
  ).toBeVisible()
  await expect(page.locator(`main a[href="#/units/${child}"]`).first()).toBeVisible()

  // The tree is walked by navigation, one deliberate hop at a time, which is what
  // the depth-1 bound makes the reader do on purpose.
  await page.locator(`main a[href="#/lineages/${child}"]`).click()
  await expect(page.locator('main h1')).toHaveText('Lineage')
  await expect(page.locator('main .subject')).toContainText(child.split(':')[1].slice(0, 10))
})

test('the lineage root is named as the island, with the caveat that is the spec’s', async ({
  page,
}) => {
  await mockS1(page, { token: TOKENS.viewer })
  await open(page)
  // `Held{entry, record, root}`: the seed lineage is also the island *where the spec
  // assigns `by_seed_lineage`*. This read cannot confirm the assignment, so it says
  // which it is and hands off to Archive rather than asserting it.
  await expect(page.locator('main')).toContainText('by_seed_lineage')
  await expect(page.locator('main a[href="#/archive"]')).toBeVisible()
})

test('a refusal is rendered as the service wrote it', async ({ page }) => {
  await mockS1(page, { token: TOKENS.viewer })
  await page.route('**/lineages/*', (route) =>
    route.fulfill({
      status: 503,
      contentType: 'application/json',
      body: JSON.stringify({
        error: { code: 'unavailable', detail: 'the store lease expired', retryable: true },
      }),
    }),
  )
  await open(page)
  const refusal = page.locator('.refusal')
  await expect(refusal).toContainText('unavailable')
  await expect(refusal).toContainText('the store lease expired')
  // Retryable, so the retry is offered: "overloaded, try again" and "forbidden" are
  // different situations.
  await expect(refusal.getByRole('button', { name: 'retry' })).toBeVisible()
})
