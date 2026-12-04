// The live tier: what it will assert, and why it cannot yet.
//
// These run against a real S1 on 8080 that CI starts — never a mock. They are
// recorded here rather than written later because the shape of the tier is already
// decided, and because the reason each one is blocked is the honest constraint this
// directory's README states: `agent-s1 --dev <dir>` sets `search: None`, so the
// binary has no population, no archive, no campaign, no promotion queue and no
// deployments. A test that passed against that would be asserting nothing.
//
// Each needs the seeded fixture from tests/README.md: a `fixture.toml` with a
// `[search]` section, a seed import, and a Rust fixture binary that posts signed
// telemetry. Envelope signing stays in Rust; nothing here reimplements it.
import { expect, test } from '@playwright/test'

const TOKEN = 'dev-operator-token'

test.fixme('@live the shell mounts against a real S1 and reports the profile', async ({
  page,
}) => {
  // Missing: nothing, once CI starts the binary — this is the one test a bare
  // `--dev` instance could satisfy. It is held with the rest so the tier lands as
  // one piece rather than as a smoke test that outlives its usefulness.
  await page.addInitScript((value) => sessionStorage.setItem('agent-s1-token', value), TOKEN)
  await page.goto('/')
  await expect(page.locator('header')).toContainText('agent-system')
  await expect(page.locator('header .ok')).toContainText('dev')
})

test.fixme('@live a read without a token is refused, and the refusal is rendered', async ({
  page,
}) => {
  // Missing: a run without a token in `sessionStorage` currently cannot reach a
  // view's read before the shell's own `/healthz` — which is public — has answered,
  // so what the page shows is timing rather than the service's refusal. The tier
  // needs a view whose first read is the thing under test.
  await page.goto('/#promotions')
  await expect(page.getByText(/unauthorized/)).toBeVisible()
  await expect(page.getByText(/HTTP 401/)).toBeVisible()
})

test.fixme('@live the live feed delivers the events the seed import wrote', async ({ page }) => {
  // Missing: the seed import. The feed itself works against a dev binary, but a
  // binary that runs no search writes no events, so "the strip filled" and "the
  // strip is broken" are the same screen.
  await page.addInitScript((value) => sessionStorage.setItem('agent-s1-token', value), TOKEN)
  await page.goto('/')
  await expect(page.locator('aside .feed.live')).toBeVisible()
  await expect(page.locator('aside li code').first()).toBeVisible()
})

test.fixme('@live an operator approving a promotion is refused and told it needs approver', async ({
  page,
}) => {
  // Missing: a promotion queue. This is the rule-3 assertion against the real
  // authoriser rather than a mocked 403 — the one thing the mocked tier cannot
  // check, because it is the service's own answer that matters. It needs the seed
  // import and the signed-telemetry fixture binary before there is a proposal to
  // approve.
  await page.addInitScript((value) => sessionStorage.setItem('agent-s1-token', value), TOKEN)
  await page.goto('/#promotions')
  const approve = page.getByRole('button', { name: 'Approve', exact: true }).first()
  await expect(approve).toBeEnabled()
  await approve.click()
  await expect(page.getByText(/needs/)).toContainText('approver')
})
