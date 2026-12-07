// Overview: what needs me, right now?
//
// `SPEC.md` lists it first and gives it one constraint that is not about layout:
// **no mutations — every tile deep-links.** A control on a summary is a control
// used without the evidence the act requires, and each of the four acts has a page
// that shows that evidence. So the tests here are mostly about what the view does
// not do, and about the rules it has to carry anyway: a figure with its `n`, an
// absence drawn as an absence, and every panel saying what it is and when it was
// read.
import { expect, test } from '@playwright/test'
import { fixture, mockS1, TOKENS } from '../support/s1.js'

/** The nine panels, by the heading each one answers under. */
const PANELS = [
  'Stopped',
  'Waiting on a decision',
  'Spend',
  'Queue',
  'Capacity',
  'Live members',
  'Served surface',
  'Allocation',
  'This node',
]

/** One panel, by its heading rather than by its text: two panels can mention the
 *  same deployment and only one is titled after it. */
function panel(page, title) {
  return page
    .locator('section.panel')
    .filter({ has: page.getByRole('heading', { level: 2, name: title, exact: true }) })
}

/** What a node that has never issued a policy or registered a deployment serves. */
const EMPTY = {
  policy: { adoption: null, diff: null, draft: null, in_force: null },
  deployments: { deployments: [] },
  jobs: { shards: {} },
  budgets: { alerts: [], entries: [] },
  killswitch: { history: [], live: [] },
  promotions: { pending: [], decided: [] },
}

async function overview(page, options = {}) {
  await mockS1(page, { token: TOKENS.admin, ...options })
  await page.goto('/')
  await page.waitForSelector('main h1')
}

for (const title of PANELS) {
  test(`the ${title} panel says it is a fold of the log and when it was read`, async ({
    page,
  }) => {
    // Rule 4. A figure on screen is a derivation with a time attached, and an
    // operator who cannot tell a figure's age cannot tell a stuck projection from a
    // quiet system.
    await overview(page)
    await expect(panel(page, title)).toContainText(/a fold of .*· as of /)
  })

  test(`the ${title} panel links to the view that explains it`, async ({ page }) => {
    // Rule 7, and the one thing SPEC.md says about this view's controls: every tile
    // deep-links. A real anchor, so middle-click and copy-link work.
    await overview(page)
    const link = panel(page, title).locator('a[href^="#/"]').first()
    await expect(link).toBeVisible()
  })
}

test('the view sends no mutation at all', async ({ page }) => {
  // Not "has no visible button": the rule is about requests. A tile that refetched
  // through a POST, or a stray control, would show up here and nowhere else.
  const sent = []
  await mockS1(page, { token: TOKENS.admin })
  await page.route('**/*', async (route) => {
    const request = route.request()
    if (request.method() !== 'GET' && request.url().includes('127.0.0.1')) {
      sent.push(`${request.method()} ${request.url()}`)
    }
    await route.fallback()
  })
  await page.goto('/')
  await expect(panel(page, 'This node')).toContainText('dev')
  expect(sent).toEqual([])
})

test('Served, Live members and Capacity are three readings of one /deployments fetch', async ({
  page,
}) => {
  // `GET /deployments` answers full `DeploymentView`s — members, functions and the
  // capacity ring. Three polls of the same bytes would buy three different `as of`
  // times for one answer, and the panels would disagree about the same deployment.
  let reads = 0
  await mockS1(page, { token: TOKENS.admin })
  await page.route('**/deployments', async (route) => {
    if (route.request().method() === 'GET') reads += 1
    await route.fallback()
  })
  await page.goto('/')
  await expect(panel(page, 'Capacity')).toContainText('p99')
  await expect(panel(page, 'Live members')).toContainText('serving')
  await expect(panel(page, 'Served surface')).toBeVisible()
  expect(reads).toBe(1)
})

test('a member figure carries its n, a thin one is marked, and one with no n is absent', async ({
  page,
}) => {
  // Rules 1 and 6 on the one panel of this view that shows a statistic. The golden
  // deployment carries two measured members; the third here has no fitness at all,
  // which is the case that must not render as `0.000`.
  const golden = fixture('deployments')
  const [deployment] = golden.deployments
  const [front, internal] = deployment.members
  const thin = {
    ...internal,
    member: 'sha256:0303030303030303030303030303030303030303030303030303030303030303',
    fitness: [
      {
        ...internal.fitness[0],
        n: 7,
        distribution: { ...internal.fitness[0].distribution, n: 7 },
      },
    ],
  }
  const unmeasured = {
    ...internal,
    member: 'sha256:0404040404040404040404040404040404040404040404040404040404040404',
    fitness: [],
  }
  await overview(page, {
    deployments: { deployments: [{ ...deployment, members: [front, thin, unmeasured] }] },
  })

  const members = panel(page, 'Live members')
  await expect(members).toContainText('n=120')
  await expect(members).toContainText('n=7')
  await expect(members.locator('.n.thin')).toHaveCount(1)
  // Absent with a reason, never a zero: a member with no `n` has no figure to
  // compare, and `0.000` would be a measurement.
  await expect(members).toContainText('no n yet')
  await expect(members).not.toContainText('0.000')
})

test('a count of nothing is drawn as absent with its reason, never as zero', async ({ page }) => {
  // Rule 6, across the four panels whose read comes back empty on a first run.
  await overview(page, EMPTY)

  await expect(panel(page, 'Spend')).toContainText(
    'absence of settled runs and not a spend of zero',
  )
  await expect(panel(page, 'Spend')).not.toContainText('$0.0000')
  await expect(panel(page, 'Queue')).toContainText('no shard is registered')
  await expect(panel(page, 'Capacity')).toContainText('no deployment is reporting')
  await expect(panel(page, 'Allocation')).toContainText('no policy has been issued')
  await expect(panel(page, 'Allocation')).toContainText('not one allocating zero')
})

test('a gate nothing has run is counted, because it is why the verdict is inconclusive', async ({
  page,
}) => {
  // The composed queue carries one proposal with a `result: null` gate. A pending
  // count that left it out would read as a proposal that merely failed.
  await overview(page)
  const waiting = panel(page, 'Waiting on a decision')
  await expect(waiting).toContainText('1 of 3 gates have no result')
  await expect(waiting).toContainText('blocked by cost: no result')
})

test('the capacity reading says which window it came out of, and how much of it', async ({
  page,
}) => {
  // Rule 4's other half. The golden fixture holds one sample of the 240 the read
  // model keeps, and one sample drawn without that count is the same picture as 240.
  await overview(page)
  await expect(panel(page, 'Capacity')).toContainText('1 of the last 240 samples')
  await expect(panel(page, 'Capacity')).toContainText('because slo_margin')
})

test('a refused read is rendered in its own panel and the others still answer', async ({
  page,
}) => {
  // Rules 3 and 5. One read refusing is not the page failing, and the refusal names
  // its code and the role it would need rather than being flattened into an empty
  // tile.
  await overview(page)
  await page.route('**/killswitch', async (route) => {
    if (route.request().method() !== 'GET') return route.fallback()
    await route.fulfill({
      status: 403,
      contentType: 'application/json',
      body: JSON.stringify({
        error: { code: 'unauthorized', detail: 'operator or above', retryable: false },
      }),
    })
  })
  await page.reload()

  const stopped = panel(page, 'Stopped')
  await expect(stopped.locator('.refusal')).toContainText('unauthorized')
  await expect(stopped.locator('.refusal')).toContainText('HTTP 403')
  await expect(stopped.locator('.refusal')).toContainText('read /killswitch')
  // Not retryable, so no retry is offered: "forbidden" and "overloaded" are
  // different situations.
  await expect(stopped.getByRole('button', { name: 'retry' })).toHaveCount(0)
  // And the rest of the page is unaffected.
  await expect(panel(page, 'This node')).toContainText('dev')
})

test('a search that has spent its budget is said once, by the shell and not by a tile', async ({
  page,
}) => {
  // The shell carries it because it is true of the node and it explains Campaigns
  // and Promotions standing still too. A second copy on the landing page would make
  // one fact read as two.
  await overview(page, {
    healthz: {
      ...fixture('healthz'),
      search: {
        ceiling: { cost: 5.0, runs: 0, tokens: 0, wall_ms: 0 },
        exhausted: true,
        generation: 1019,
        members: 394,
        spent: { cost: 5.01105, runs: 35160, tokens: 1548300, wall_ms: 21709 },
      },
    },
  })
  await expect(page.locator('.finished')).toHaveCount(1)
  await expect(page.locator('main')).not.toContainText('spent its budget')
})
