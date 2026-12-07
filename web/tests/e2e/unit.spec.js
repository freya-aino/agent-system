// Rule 2 and the far end of rule 7: what *is* this hash?
//
// Rule 2 is the one that is easiest to satisfy by accident and easiest to break by
// accident, because the thing it forbids is the thing a debugging session wants. So
// it is tested as an absence with a reason rather than as a missing element: live
// evaluation keeps no data, the envelope is content-free, `samples_ref` is always
// absent — there is nothing to show, for any role including admin, and the page has
// to say that rather than leave the reader wondering what they are not seeing.
//
// Every test here fails on the parent commit, where `#/units/<hash>` rendered
// `Unrouted`.
import { expect, test } from '@playwright/test'
import { mockS1, TOKENS, unitAt } from '../support/s1.js'

const HASH = 'sha256:0202020202020202020202020202020202020202020202020202020202020202'
const body = unitAt(HASH)
const open = (page, hash = HASH) => page.goto(`/#/units/${hash}`)

test('there is no payload view, and the page says so rather than omitting it', async ({
  page,
}) => {
  // Admin, deliberately: rule 2 is not a permission, and a page that showed an
  // admin something extra here would have made it one.
  await mockS1(page, { token: TOKENS.admin })
  await open(page)

  const said = page.locator('.rule2')
  await expect(said).toContainText('for any role including admin')
  await expect(said).toContainText('samples_ref')
  await expect(said).toContainText('Nothing is being withheld from this session')
  // Not drawn in the refusal colour: "there is no payload" must not read as "you
  // are not allowed to see the payload".
  await expect(page.locator('.rule2.refusal')).toHaveCount(0)
})

test('a Unit is its structure, its provenance and its hashes', async ({ page }) => {
  await mockS1(page, { token: TOKENS.viewer })
  await open(page)

  const object = body.object
  await expect(page.locator('main')).toContainText(`L${object.level}`)
  await expect(page.locator('main')).toContainText(object.kind)
  await expect(page.locator('main')).toContainText(object.role)
  // The advertised function, with the schemas it validates under on either side.
  await expect(page.locator('main')).toContainText(object.functions[0].name)
  await expect(page.locator('main')).toContainText(object.interface.inputs[0].name)
  // And the address, said to be the address rather than a field inside the object.
  await expect(page.locator('.hash code')).toHaveText(HASH)
  await expect(page.locator('.hash')).toContainText('not a field inside it')
})

test('every hash on the page links to the view that explains it', async ({ page }) => {
  await mockS1(page, { token: TOKENS.viewer })
  await open(page)

  const object = body.object
  const schema = object.interface.inputs[0].schema
  await expect(page.locator(`main a[href="#/units/${schema}"]`).first()).toBeVisible()
  await expect(page.locator(`main a[href="#/units/${object.members.subject}"]`)).toBeVisible()
  await expect(page.locator(`main a[href="#/units/${object.metrics[0]}"]`)).toBeVisible()
  // And back out to where it came from, which is the other half of rule 7.
  await page.locator(`main a[href="#/lineages/${HASH}"]`).click()
  await expect(page.locator('main h1')).toHaveText('Lineage')
})

test('a limit that is not set is an absent ceiling, not a ceiling of zero', async ({ page }) => {
  await mockS1(page, { token: TOKENS.viewer, unit: { object: { ...body.object, policy: {} } } })
  await open(page)
  // Rule 6, at the place it would be most expensive to get wrong: `max_cost: 0`
  // admits nothing and no `max_cost` admits anything the budget allows.
  await expect(page.locator('main')).toContainText('absence of a ceiling and not a ceiling of zero')
})

test('a primitive shows its capabilities and its deps, and not its body', async ({ page }) => {
  const schema = 'sha256:00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff'
  const dep = 'sha256:0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d'
  await mockS1(page, {
    token: TOKENS.admin,
    unit: {
      kind: 'primitive',
      object: {
        kind: 'prompt',
        name: 'answer-v1',
        version: '1.0.0',
        body: { text: 'this must not be on the page' },
        body_schema: schema,
        deps: [dep],
        capabilities: ['connector:read'],
        hash: HASH,
      },
    },
  })
  await open(page)

  await expect(page.locator('main')).toContainText('answer-v1')
  await expect(page.locator('main')).toContainText('connector:read')
  await expect(page.locator(`main a[href="#/units/${dep}"]`)).toBeVisible()
  // The body is the declaration this hash covers rather than run data, so rule 2
  // does not reach it — and it is still not rendered, because a free-form object
  // dumped into an operations surface is the payload view by shape. That is this
  // page's decision and it is stated as one.
  await expect(page.locator('main')).not.toContainText('this must not be on the page')
  await expect(page.locator('main')).toContainText('not rendered')
  await expect(page.locator(`main a[href="#/units/${schema}"]`).first()).toBeVisible()
})

test('a hash that is in the store and is neither renders the refusal the service wrote', async ({
  page,
}) => {
  await mockS1(page, { token: TOKENS.viewer })
  await page.route('**/units/*', (route) =>
    route.fulfill({
      status: 400,
      contentType: 'application/json',
      body: JSON.stringify({
        error: {
          code: 'bad_request',
          detail: `${HASH} is in the store but is not a Unit or a Primitive`,
          retryable: false,
        },
      }),
    }),
  )
  await open(page)
  // Said plainly, rather than rendered as an object of the wrong kind. A Trace, a
  // dataset and a price table all land here.
  await expect(page.locator('.refusal')).toContainText('is not a Unit or a Primitive')
  await expect(page.locator('.refusal')).toContainText('Not retryable')
})

test('a second hash in the URL does not render the first object under it', async ({ page }) => {
  const other = 'sha256:0909090909090909090909090909090909090909090909090909090909090909'
  await mockS1(page, { token: TOKENS.viewer })
  await open(page)
  await expect(page.locator('.hash code')).toHaveText(HASH)

  // The object echoes the address it was fetched from, so the view can compare —
  // and must, because the shell does not remount on a hashchange and showing one
  // Unit's structure under another's address is a lie the reader cannot detect.
  await page.route('**/units/*', (route) =>
    route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify(unitAt(HASH)),
    }),
  )
  await open(page, other)
  await expect(page.locator('main')).toContainText('Reading the object…')
  await expect(page.locator('.hash')).toHaveCount(0)
})
