// The third act: stop the system.
//
// **Engaging is an operator's and releasing is an admin's** — stopping the system is
// urgent and reversible, and restarting it is a decision. Neither control is hidden
// or disabled by role, which is what makes that asymmetry something the service
// states rather than something this interface implements; `refusal.spec.js` holds
// both controls to that, and what is here is the evidence `SPEC.md` requires
// **before** the click:
//
// - **The scope** — global, experiment, lineage or bundle, not merely global. Only a
//   global switch could be engaged from the interface before this view existed, so
//   an operator who needed to stop one lineage had to stop the node.
// - **What is in flight inside that scope**, as queue depth **with reserved cost**,
//   because jobs differ by orders of magnitude in spend and depth alone says nothing
//   about what is about to be spent.
// - **The engagement history**, so a second switch is not stacked onto a first by
//   accident — `KillSwitches::engage` is idempotent per scope and returns the switch
//   in force, so a second click changes nothing and an operator who did not know
//   that would believe it had.
//
// And one rule the archive surface's direction contract states and this page is the
// other place it bites: **absence is outside the state scale, never a fourth state
// colour.** A scope nothing has measured is not a fourth value on red/amber/green.
import { expect, test } from '@playwright/test'
import { fixture, mockS1, openView } from '../support/s1.js'

const engage = (page) => page.getByRole('button', { name: 'Engage this kill switch' })
const block = (page, heading) => page.locator('.before > div').filter({ hasText: heading })

/**
 * One radio in the scope or the mode picker, by the value it sends.
 *
 * By value and not by label text: the global scope's own sentence names every other
 * scope — "every shard, every experiment and every lineage on this node" — so a text
 * filter for `experiment` matches global first and the test would set the wrong
 * scope and still pass.
 */
const choose = (page, value) => page.locator(`input[type="radio"][value="${value}"]`)
const choice = (page, value) =>
  page.locator('label.choice').filter({ has: choose(page, value) })

/** The depth and reserved cost the golden `/jobs` holds, per shard and in total. */
const JOBS = fixture('jobs').shards
const TOTAL = Object.values(JOBS).reduce(
  (sum, depth) => ({
    ready: sum.ready + depth.ready,
    reserved: sum.reserved + depth.reserved_cost,
  }),
  { ready: 0, reserved: 0 },
)

test('all four scopes can be engaged, and each says what it covers', async ({ page }) => {
  // The gap this view closed. `Scope` has carried four variants since the switch was
  // written and the interface offered one, so three of them were unreachable.
  await mockS1(page)
  await openView(page, 'safety')

  for (const [scope, covers] of [
    ['global', 'every shard'],
    ['experiment', 'one experiment'],
    ['lineage', 'every experiment on one lineage root'],
    ['bundle', 'a published bundle'],
  ]) {
    await expect(choose(page, scope)).toBeEnabled()
    // Not a bare word: the picker is the one control here whose options are not
    // interchangeable, and a choice made without the fact it turns on is the thing
    // the picker exists to prevent.
    await expect(choice(page, scope)).toContainText(covers)
  }
})

test('a global scope shows the depth and the reserved cost across every shard', async ({
  page,
}) => {
  // Reserved cost beside depth. The golden fixture holds two shards with different
  // reservations against the same depth, which is exactly the case depth alone
  // cannot tell apart.
  await mockS1(page)
  await openView(page, 'safety')
  expect(Object.keys(JOBS).length, 'the fixture holds more than one shard').toBeGreaterThan(1)

  const flight = block(page, 'in flight inside it')
  await expect(flight).toContainText(`${TOTAL.ready} ready`)
  await expect(flight).toContainText(`$${TOTAL.reserved.toFixed(4)} reserved`)
  // Exact, because a global switch covers every shard there is.
  await expect(flight).not.toContainText('an upper bound')
})

test("an experiment scope shows its own shard's depth, not the node's", async ({ page }) => {
  // The derivation, which is the thing a one-shard fixture cannot check: `/jobs`
  // publishes depth per shard, and the scope's figure is the shard the experiment
  // owns — strictly less than the node's whenever another shard holds work.
  await mockS1(page)
  await openView(page, 'safety')

  const experiment = fixture('experiments').experiments[0]
  const own = JOBS[experiment.shard]
  await choose(page, 'experiment').check()
  await page.getByLabel('experiment', { exact: true }).selectOption(experiment.id)

  const flight = block(page, 'in flight inside it')
  await expect(flight).toContainText(`${own.ready} ready`)
  await expect(flight).toContainText(`$${own.reserved_cost.toFixed(4)} reserved`)
  await expect(flight).toContainText(experiment.shard)
  // And it is not the node's figure, which is what a wrong derivation would show.
  expect(own.reserved_cost).not.toBe(TOTAL.reserved)
})

test('a bundle scope has no in-flight figure, and says so rather than showing zero', async ({
  page,
}) => {
  // Absent with a reason. A bundle switch revokes a published bundle in the
  // registry and `/jobs` carries no bundle dimension, so what is in flight inside
  // that scope is not something this node measures — which is a different claim
  // from a queue of nothing, and the one the operator has to be told.
  await mockS1(page)
  await openView(page, 'safety')
  await choose(page, 'bundle').check()

  const flight = block(page, 'in flight inside it')
  await expect(flight).toContainText('not measured')
  await expect(flight).toContainText('carries no bundle dimension')
  await expect(flight).toContainText('not a queue of nothing')
  await expect(flight).not.toContainText('$0.0000')
  await expect(flight).not.toContainText('0 ready')
})

test('an unmeasured scope is drawn outside the state scale, not as a fourth state colour', async ({
  page,
}) => {
  // The direction contract's clause, as a rendering claim. Red, amber and green each
  // own exactly one meaning on this page, and a thing nothing measured is not a
  // fourth one — so the absence carries the recessive surface colour and italic,
  // which is how every other absence in this interface is drawn.
  await mockS1(page)
  await openView(page, 'safety')
  await choose(page, 'bundle').check()

  const absence = block(page, 'in flight inside it').locator('.none')
  const style = await absence.evaluate((node) => {
    const computed = getComputedStyle(node)
    const root = getComputedStyle(document.documentElement)
    return {
      colour: computed.color,
      style: computed.fontStyle,
      states: ['--bad', '--warn', '--ok'].map((name) => root.getPropertyValue(name).trim()),
      recessive: root.getPropertyValue('--fg-3').trim(),
    }
  })
  const rgb = (hex) => {
    const n = parseInt(hex.slice(1), 16)
    return `rgb(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255})`
  }
  expect(style.colour).toBe(rgb(style.recessive))
  for (const state of style.states) expect(style.colour).not.toBe(rgb(state))
  // The redundant channel, so the absence survives being read at a glance rather
  // than resting on hue alone.
  expect(style.style).toBe('italic')
})

test('a scope that already holds a switch says a second engage would change nothing', async ({
  page,
}) => {
  // `KillSwitches::engage` is idempotent per scope: a second engage of a live scope
  // returns the one in force rather than stacking. So the click is a no-op, and an
  // operator who did not know that would believe they had changed the mode.
  const live = fixture('killswitch').live[0]
  await mockS1(page)
  await openView(page, 'safety')
  await choose(page, 'bundle').check()
  await page.getByLabel('bundle', { exact: true }).fill(live.scope.bundle)

  const already = block(page, 'already engaged here')
  await expect(already).toContainText(live.id)
  await expect(already).toContainText('is already live here')
  await expect(already).toContainText('returns the switch in force')
  // And a scope with nothing in it says that instead.
  await choose(page, 'global').check()
  await expect(already).toContainText('nothing is engaged in this exact scope')
})

test('the engagement history says it is the latest per scope and not the whole log', async ({
  page,
}) => {
  // Rule 4. `KillSwitches` is keyed by scope, so re-engaging a scope replaces the
  // row and this list is not the history it looks like. The log holds every
  // engagement as a `kill_switch` event, and the view points at it.
  await mockS1(page)
  await openView(page, 'safety')

  const history = page.locator('section.panel').filter({
    has: page.getByRole('heading', { name: 'Engagement history', exact: true }),
  })
  await expect(history).toContainText('latest engagement per scope')
  await expect(history).toContainText('a window, not the history')
  await expect(history.getByRole('link', { name: /the whole history is there/ })).toHaveAttribute(
    'href',
    '#/audit?kind=kill_switch',
  )
  // Both halves of the golden fixture: one released, one still engaged, and the
  // released one naming who released it.
  await expect(history.locator('tbody tr')).toHaveCount(fixture('killswitch').history.length)
  await expect(history.locator('tbody tr').filter({ hasText: 'still engaged' })).toHaveCount(1)
  await expect(history).toContainText('dev-admin')
})

test('engaging names the scope and the mode in its idempotency key', async ({ page }) => {
  // A key is held per intent until the service answers it, so one key for every
  // engage would let a drain of one lineage be answered with the stored result of a
  // stop of everything. Stopping one scope and stopping another are two decisions.
  await mockS1(page)
  await openView(page, 'safety')

  const sent = []
  await page.route('**/killswitch', async (route) => {
    if (route.request().method() !== 'POST') return route.fallback()
    sent.push(route.request().postDataJSON())
    await route.fallback()
  })

  await choose(page, 'drain').check()
  await page.getByLabel('reason', { exact: true }).fill('a provider is flapping')
  await engage(page).click()
  await expect.poll(() => sent.length).toBe(1)
  expect(sent[0]).toMatchObject({ scope: 'global', mode: 'drain', reason: 'a provider is flapping' })
  expect(sent[0].idempotency_key).toMatch(/^killswitch:drain:global:/)

  // A different scope is a different intent and therefore a different key.
  await choose(page, 'lineage').check()
  await page.getByLabel('lineage', { exact: true }).fill('sha256:beef')
  await engage(page).click()
  await expect.poll(() => sent.length).toBe(2)
  expect(sent[1].idempotency_key).not.toBe(sent[0].idempotency_key)
})

test('the release control is live, and it says the service needs an admin', async ({ page }) => {
  // Rule 3. The control is not greyed out for an operator: the request is sent and
  // the refusal names the role, which is more informative than a disabled button —
  // and the annotation comes from the asymmetry the service declares, never from a
  // role table in this interface.
  await mockS1(page)
  await openView(page, 'safety')

  const release = page.getByRole('button', { name: 'Release this switch' })
  await expect(release).toBeEnabled()
  const row = page.locator('.rows li').filter({ has: release })
  await expect(row).toContainText('needs admin')
  await expect(row).toContainText('Engaging is urgent')
  await expect(row).toContainText('releasing is a decision')
})

test('a bundle switch says whether anything was published for a deployment to pull', async ({
  page,
}) => {
  // The one-way rule, on the most urgent action in the system: a bundle-scoped
  // engage appends a revocation entry that S2 picks up from the feed it already
  // pulls, and nothing is ever written into a deployment. An engagement whose
  // `entry` is absent reached no deployment, which a reader must not have to infer.
  await mockS1(page)
  await openView(page, 'safety')

  const live = fixture('killswitch').live[0]
  expect(live.entry, 'the fixture carries a bundle engagement with an entry').not.toBeNull()
  const row = page.locator('.rows li').filter({ hasText: live.id })
  await expect(row).toContainText(`revocation entry ${live.entry}`)
  await expect(row).toContainText('Nothing was written into S2')
})

test('a node with nothing engaged says dispatch is running, and that a restart does not clear it', async ({
  page,
}) => {
  // An empty list is a claim, and this one is stated: nothing is engaged, and a
  // switch is never cleared by a restart — the state is in the control DB and
  // mirrored as an event, so "none engaged" is a fact about the deployment and not
  // about this process. A switch a reboot cleared would be worse than no switch.
  await mockS1(page, { killswitch: { live: [], history: [] } })
  await openView(page, 'safety')

  await expect(page.getByText('Dispatch is running in every scope')).toBeVisible()
  await expect(page.getByText('never cleared by a restart', { exact: false })).toBeVisible()
  await expect(page.getByText('an absence of engagements, not a count of zero stops')).toBeVisible()
})

test('the standing conditions name drift as absent from this read rather than as none', async ({
  page,
}) => {
  // `/healthz` carries `scrub_violations`, `budget_alerts` and `four_eyes` and no
  // drift field. Drawing drift as "none" would be a measurement of something
  // nothing here measured; the log holds the detections and the view points at it.
  await mockS1(page)
  await openView(page, 'safety')

  const conditions = page.locator('.conditions > div').filter({ hasText: 'drift' })
  await expect(conditions).toContainText('not on this read')
  await expect(conditions.getByRole('link', { name: 'every detection' })).toHaveAttribute(
    'href',
    '#/audit?kind=drift_detected',
  )
  // And the alert the golden `/healthz` does carry, as a link to the account it is
  // about rather than as a count.
  const alerts = page.locator('.conditions > div').filter({ hasText: 'budget alerts' })
  await expect(alerts.getByRole('link', { name: 'b-lineage' })).toHaveAttribute(
    'href',
    '#/budgets?account=b-lineage',
  )
})

test('four eyes off is drawn as the thing the queue exists to prevent', async ({ page }) => {
  // Not a figure to flatten: with four-eyes off one approver incorporates their own
  // proposal. It is a configuration and not an event, so nothing in the feed will
  // report it changing, which is why it is read from `/healthz` and said here.
  await mockS1(page, { healthz: { ...fixture('healthz'), four_eyes: false } })
  await openView(page, 'safety')

  const eyes = page.locator('.conditions > div').filter({ hasText: 'four eyes' })
  await expect(eyes).toContainText('off')
  await expect(eyes).toContainText('incorporate their own proposal')
  await expect(eyes).toContainText('nothing in the feed will report it changing')
})
