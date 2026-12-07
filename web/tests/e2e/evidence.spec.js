// Rule 1 (no bare numbers) and rule 6 (absent, not zero).
//
// A mean over three runs and a mean over three hundred are different claims, so a
// figure without its `n` is not a measurement and is not rendered as one. And an
// unoccupied cell, a withheld row, a gate nothing has run and a member with no `n`
// are all *absent*. Zero is a measurement; printing it where there is no
// measurement is the one mistake that cannot be noticed from the screen.
//
// The golden fixtures are the schema; each case below is composed out of one, since
// a well-evidenced dev fixture has none of these absences in it. The shapes are the
// service's, the absences are the test's.
//
// The cases are composed into `/deployments` and not into
// `/deployments/{root}/members`, because that is the resource Live members reads: one
// `GET /deployments` answers the members along with the functions and the capacity
// ring. A case built against the other route would leave the page on the golden
// figures and the test would pass anyway.
import { expect, test } from '@playwright/test'
import { fixture, fleetWithMembers, mockS1, openView } from '../support/s1.js'

const golden = fixture('deployments').deployments[0].members
const FRONT = golden.find((m) => m.exposure === 'front').member
const INTERNAL = golden.find((m) => m.exposure !== 'front').member

/** The golden fleet, with `change` applied to the internal cohort's member. */
const members = (change) =>
  fleetWithMembers((member) => (member.exposure === 'front' ? {} : change(member)))

/** The table row for one member, found by the full hash in its title. */
function memberRow(page, hash) {
  return page.locator('tr').filter({ has: page.locator(`code[title="${hash}"]`) })
}

test('a live fitness with no n renders "no evidence", never a number', async ({ page }) => {
  // The member is being measured; nothing has come back yet. `n` is absent, and so
  // the mean is not a mean of anything.
  const noEvidence = members((member) => ({
    fitness: member.fitness.map((record) => ({ ...record, n: null, distribution: null })),
  }))
  await mockS1(page, { deployments: noEvidence })
  await openView(page, 'members')

  const row = memberRow(page, INTERNAL)
  await expect(row).toBeVisible()
  await expect(row.getByText('no evidence')).toHaveCount(1)
  // `Distribution.svelte` refuses to draw it, and says why rather than drawing a
  // zero or an em dash that could be read as "nothing happened".
  await expect(row.locator('.missing')).toHaveAttribute(
    'title',
    'a figure with no n is not a measurement',
  )
  await expect(row.locator('.dist')).toHaveCount(0)
})

test('a figure with its n renders both, and the interval travels with the mean', async ({
  page,
}) => {
  await mockS1(page)
  await openView(page, 'members')

  const row = memberRow(page, FRONT)
  await expect(row.locator('.dist strong')).toHaveText('0.820')
  await expect(row.locator('.dist .n')).toHaveText('n=120')
  // The interval is the part that says what the mean is worth.
  await expect(row.locator('.dist .ci')).toHaveText('[0.800, 0.840]')
})

test('an n below twenty is marked, so confidence tracks the evidence', async ({ page }) => {
  const thin = members((member) => ({
    fitness: member.fitness.map((record) => ({
      ...record,
      n: 7,
      distribution: { ...record.distribution, n: 7 },
    })),
  }))
  await mockS1(page, { deployments: thin })
  await openView(page, 'members')

  await expect(memberRow(page, INTERNAL).locator('.dist .n.thin')).toHaveText('n=7')
  // And the well-evidenced one is not marked: a marker on everything marks nothing.
  await expect(memberRow(page, FRONT).locator('.dist .n.thin')).toHaveCount(0)
})

// The gate table is on the promotion's own page now, not on the queue. The queue
// route serves counts and the detail route serves the gates, and the two controls
// that incorporate a candidate moved to the page that holds the evidence — so these
// two read `#/promotions/<id>` rather than the list.
const promotion = fixture('promotion')

test('a gate with no result is a row, not a vanishing', async ({ page }) => {
  await mockS1(page)
  await openView(page, `/promotions/${promotion.proposal}`)

  const gates = page.locator('.gates tbody tr')
  // One row per gate the class requires. A panel showing only the gates that
  // answered would show a pass beside a "blocked by" line nobody could reconcile
  // with it — and the gates with no result are precisely why the verdict is
  // inconclusive.
  await expect(gates).toHaveCount(promotion.effect.length)
  const unrun = promotion.effect.filter((gate) => gate.result == null)
  expect(unrun.length).toBeGreaterThan(0)
  for (const gate of unrun) {
    const row = gates.filter({ has: page.locator(`td code:text-is("${gate.gate}")`) })
    await expect(row).toHaveCount(1)
    await expect(row).toContainText('nothing has run')
  }
  for (const reason of promotion.blocked_by) {
    await expect(page.locator('.verdict')).toContainText(reason)
  }
})

test('a gate with no result shows no statistic and no threshold, not zeros', async ({
  page,
}) => {
  await mockS1(page)
  await openView(page, `/promotions/${promotion.proposal}`)

  const unrun = promotion.effect.find((gate) => gate.result == null)
  const row = page
    .locator('.gates tbody tr')
    .filter({ has: page.locator(`td code:text-is("${unrun.gate}")`) })
  // Both evidence sides: absent with a reason, and nowhere a 0.000 that would read
  // as a measured statistic of nothing.
  await expect(row.getByText('no result on this evidence')).toHaveCount(2)
  expect(await row.innerText()).not.toMatch(/\b0(\.0+)?\b/)
})

test('a withheld share and an unoccupied slot render absent, never as 0%', async ({
  page,
}) => {
  // A row withheld under the k-anonymity floor arrives with its figures missing,
  // which is `obs::scrub`'s suppression semantics. Zero per cent of traffic and
  // "we are not telling you" are different facts about a member.
  const withheld = fleetWithMembers(() => ({ slot: null, share: null }))
  await mockS1(page, { deployments: withheld })
  await openView(page, 'members')

  const row = memberRow(page, FRONT)
  await expect(row.locator('td').nth(1)).toHaveText('—')
  await expect(row.locator('td').nth(2)).toHaveText('—')
})

test('with every numeric field nulled, no bare numeral is rendered anywhere', async ({
  page,
}) => {
  // The strongest form of rules 1 and 6: a read model that measured nothing must
  // produce a page with nothing numeric on it. A single digit means some component
  // substituted a default for an absence.
  //
  // The hashes here are the only departure from the golden fixture, and they are
  // digit-free on purpose: an identifier is not a figure, and a test that could not
  // tell them apart would prove nothing.
  const hash = (letter) => `sha256:${letter.repeat(64)}`
  let next = 0
  const nulled = fleetWithMembers(
    (member) => ({
      member: hash(next++ === 0 ? 'a' : 'b'),
      slot: null,
      share: null,
      requests_by_class: {},
      preempted: null,
      fitness: member.fitness.map(() => ({
        metric: hash('c'),
        n: null,
        distribution: null,
      })),
    }),
    { bundle: hash('d') },
  )
  await mockS1(page, { deployments: nulled })
  await openView(page, 'members')

  await expect(page.locator('main .missing').first()).toBeVisible()
  // Scoped to `main`, and with the projection line taken out of it: the feed
  // indicator reports the log cursor and every panel reports when it was read, and
  // neither is a measurement of the subject. Rule 4 requires that timestamp; rule 1
  // is about the figures beside it.
  const rendered = await page.locator('main').evaluate((main) => {
    const copy = main.cloneNode(true)
    for (const line of copy.querySelectorAll('.projection')) line.remove()
    return copy.innerText
  })
  expect(rendered).not.toMatch(/[0-9]/)
})
