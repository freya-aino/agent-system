// The fourth act: spend money.
//
// `POST /experiments` was served, authorised and documented from the beginning and
// reachable from **no control in the application**: `submitExperiment` sat in
// `lib/api/routes.js` with no caller, so the one thing this system exists to do
// could be read about and not done. The first test is that gap, stated as an
// assertion — the control exists, it is live, and the request reaches the service.
//
// The rest is `SPEC.md`'s own checklist for the act, which names four things that
// must be on screen **before** the click: reserved cost rather than spend after, the
// budget's remaining headroom, whether a soft cap is already crossed, and the
// lineage root and config hash the run will be reproducible from. Each is a test,
// because each is a thing an operator would otherwise have to hold in their head
// while deciding to spend money.
import { expect, test } from '@playwright/test'
import { fixture, mockS1, openView } from '../support/s1.js'

/** The golden account ids, so a test names the case and not a literal. */
const GLOBAL = 'b-web'
/** A cap on money and nothing else: three dimensions unbounded. */
const COST_ONLY = 'b-cost-only'
/** Spend held entirely by a reservation, with its soft cap crossed by it. */
const IN_FLIGHT = 'b-lineage'
/** Settled past its own cap. */
const OVERRUN = 'b-overrun'
/** Open, and refused by its parent. */
const HELD = 'b-held'

/** Fill the submit form. Every field, because a partly-filled form is its own test. */
async function fill(page, over = {}) {
  const { budget = GLOBAL, ...text } = over
  const golden = fixture('experiments').experiments[0]
  const fields = {
    'lineage root': golden.lineage_root,
    'config hash': golden.config_ref,
    shard: 'pop-1-0',
    'max cost per run': '0.75',
    ...text,
  }
  for (const [label, value] of Object.entries(fields)) {
    await page.getByLabel(label, { exact: true }).fill(String(value))
  }
  await page.getByLabel('budget', { exact: true }).selectOption(budget)
}

const submit = (page) => page.getByRole('button', { name: 'Submit this run' })

test('a run can be started from the interface at all, and the request reaches the service', async ({
  page,
}) => {
  // The headline gap. This fails on the parent commit because there is no such
  // control: `Operations.svelte` offered pause, resume, cancel and the kill switch,
  // and nothing that submitted.
  await mockS1(page)
  await openView(page, 'experiments')

  const sent = []
  await page.route('**/experiments', async (route) => {
    if (route.request().method() !== 'POST') return route.fallback()
    sent.push(route.request().postDataJSON())
    await route.fallback()
  })

  await fill(page)
  await expect(submit(page)).toBeEnabled()
  await submit(page).click()

  await expect.poll(() => sent.length).toBe(1)
  // The body is the `Submission` the service deserialises, and the idempotency key
  // every mutation carries.
  expect(sent[0].budget_id).toBe(GLOBAL)
  expect(sent[0].shard).toBe('pop-1-0')
  expect(sent[0].max_cost).toBe(0.75)
  expect(sent[0].idempotency_key).toMatch(/^experiment:/)
  // And the answer is read back, so "submitted" is the service's word.
  await expect(page.getByText('exp-000009 is queued')).toBeVisible()
})

test('what is reserved before dispatch is the replicate count times the cost, not the cost', async ({
  page,
}) => {
  // Rule: reserved cost *before* dispatch, not spend after. A submission queues
  // `INITIAL_REPLICATES = 3` evaluation jobs and each reserves `max_cost`, so a
  // form that echoed the field would understate the decision by a factor of three.
  await mockS1(page)
  await openView(page, 'experiments')
  await fill(page, { 'max cost per run': '2.50' })

  const before = page.locator('.before').filter({ hasText: 'reserved before dispatch' })
  await expect(before).toContainText('$7.5000')
  await expect(before).toContainText('$2.5000 × 3 replicates')
  // And it says reserved rather than spent, because settlement charges what the
  // runs actually consumed.
  await expect(before).toContainText('Reserved, not spent')
})

test('an unbounded cap dimension is absent with its reason and never a headroom of zero', async ({
  page,
}) => {
  // Rule 6, in the one place where a `0` would invert the claim. `exceeds` reads a
  // cap dimension of 0 as **unbounded**, so a `0` drawn in a headroom column would
  // say "nothing left" about exactly the account that may spend without limit.
  await mockS1(page)
  await openView(page, 'experiments')
  await fill(page, { budget: COST_ONLY })

  const headroom = page.locator('.before > div').filter({ hasText: 'headroom on that budget' })
  // Money is capped and reads as a figure.
  await expect(headroom).toContainText('$40.0000')
  // The other three are not, and they say so rather than reading 0.
  await expect(headroom.locator('.dim', { hasText: 'tokens' })).toContainText('no ceiling')
  await expect(headroom.locator('.dim', { hasText: 'runs' })).toContainText('no ceiling')
  await expect(headroom.locator('.dim', { hasText: 'wall' })).toContainText('no ceiling')
  // Three of the four, so the absence is the normal case here rather than an
  // exception the reader has to notice.
  await expect(headroom.locator('.dim .none')).toHaveCount(3)
})

test('an account with no soft cap says it has none, and a crossed one says it is crossed', async ({
  page,
}) => {
  // Two different claims, and `soft_cap: null` is the first: there is no threshold
  // to cross, which is not a threshold of zero.
  await mockS1(page)
  await openView(page, 'experiments')

  await fill(page, { budget: COST_ONLY })
  const soft = page.locator('.before > div').filter({ hasText: /^soft cap/ })
  await expect(soft).toContainText('this account has none')

  await page.getByLabel('budget', { exact: true }).selectOption(IN_FLIGHT)
  await expect(soft).toContainText('already crossed')
  // The cap is soft, so the sentence is about a decision rather than a stop.
  await expect(soft).toContainText('dispatch continues')
})

test('an overrun is published as the overrun, and the chain names which account refuses', async ({
  page,
}) => {
  // Headroom is signed and is not clamped here either: settlement charges what a
  // run actually spent, so the overshoot is real money. And rule 5 — the account
  // that refuses is named, because it is not always the one being read.
  await mockS1(page)
  await openView(page, 'experiments')

  await fill(page, { budget: OVERRUN })
  const headroom = page.locator('.before > div').filter({ hasText: 'headroom on that budget' })
  await expect(headroom).toContainText('over by $0.5000')

  await page.getByLabel('budget', { exact: true }).selectOption(HELD)
  const chain = page.locator('.before > div').filter({ hasText: 'chain that must let it through' })
  // `b-held` is itself open; what refuses is its parent, and the reader is told so.
  await expect(chain).toContainText('blocked by b-overrun')
  await expect(chain).toContainText('b-held')
  await expect(chain).toContainText('b-web')
})

test('the lineage root and the config hash are echoed as links, not as typed text', async ({
  page,
}) => {
  // The act requires the two hashes a run will be reproducible from. A hash typed
  // into a field is not evidence until the page says which object it names, and
  // rule 7 says every hash links into the view that explains it.
  await mockS1(page)
  await openView(page, 'experiments')
  const golden = fixture('experiments').experiments[0]
  await fill(page)

  const from = page.locator('.before > div').filter({ hasText: 'reproducible from' })
  await expect(from.getByRole('link').first()).toHaveAttribute(
    'href',
    `#/lineages/${golden.lineage_root}`,
  )
  await expect(from.getByRole('link').nth(1)).toHaveAttribute('href', `#/units/${golden.config_ref}`)
})

test('an experiment that exists with its jobs refused says so rather than reading as submitted', async ({
  page,
}) => {
  // `submit_experiment` registers the experiment and then enqueues its replicates;
  // a queue that refuses leaves the experiment existing with `not_queued` naming the
  // refusal, because failing the call would lose the experiment too. An operator
  // told only "submitted" would wait on work nothing is going to do.
  await mockS1(page, {
    submitted: {
      ...fixture('experiments').experiments[0],
      id: 'exp-000009',
      queued: [],
      not_queued: 'budget b-web is exhausted for an experiment',
    },
  })
  await openView(page, 'experiments')
  await fill(page)
  await submit(page).click()

  await expect(page.getByText('its jobs were refused')).toBeVisible()
  await expect(page.getByText('b-web is exhausted')).toBeVisible()
  await expect(page.getByText('Nothing will run under it')).toBeVisible()
})

test('the queue shows reserved cost beside depth, and the total across the shards', async ({
  page,
}) => {
  // The whole reason the column exists: jobs differ by orders of magnitude in
  // spend, so a shard holding three jobs at a cent and one holding three at ten
  // dollars have the same depth and nothing in common.
  await mockS1(page)
  await openView(page, 'experiments')

  const queue = page.locator('section.panel').filter({
    has: page.getByRole('heading', { name: 'Queue', exact: true }),
  })
  const golden = fixture('jobs').shards
  for (const [shard, depth] of Object.entries(golden)) {
    const row = queue.locator('tbody tr').filter({ hasText: shard })
    await expect(row).toContainText(String(depth.ready))
    await expect(row).toContainText(`$${depth.reserved_cost.toFixed(4)}`)
  }
  // And the sum, because the decision "is this node about to spend too much" is not
  // a per-shard one.
  const total = Object.values(golden).reduce((sum, depth) => sum + depth.reserved_cost, 0)
  await expect(queue.locator('tfoot')).toContainText(`$${total.toFixed(4)}`)
})

test('a node with nothing submitted says so rather than drawing a queue of zero', async ({
  page,
}) => {
  // Absent, not zero. An experiment is an operator's submission, so an empty list
  // is "nobody has started one" — a different claim from a search that has stopped,
  // and a different claim again from a queue that is empty.
  await mockS1(page, { experiments: { experiments: [] }, jobs: { shards: {} } })
  await openView(page, 'experiments')

  await expect(page.getByText('absence of submissions and not a run of zero cost')).toBeVisible()
  await expect(page.getByText('an absent queue and not an empty one')).toBeVisible()
  // No table of zeroes anywhere on the page.
  await expect(page.locator('main table')).toHaveCount(0)
})

test('a terminal experiment offers no pause and no resume, and says why', async ({ page }) => {
  // `Experiments::cancel` is terminal: a cancelled experiment is never resumed,
  // because resuming it would make the audit trail say something that did not
  // happen. A control that was there and refused would be the wrong story.
  const golden = fixture('experiments').experiments[0]
  await mockS1(page, {
    experiments: {
      experiments: [{ ...golden, state: 'killed', detail: 'stopped by a kill switch' }],
    },
  })
  await openView(page, 'experiments')

  const row = page.locator('tbody tr').filter({ hasText: golden.id })
  await expect(row).toContainText('terminal — nothing to pause or resume')
  await expect(row).toContainText('stopped by a kill switch')
  await expect(row.getByRole('button')).toHaveCount(0)
})
