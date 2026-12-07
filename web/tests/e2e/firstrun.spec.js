// The first time someone opens this interface.
//
// Every route but `/healthz`, `/openapi.json` and the assets is an authenticated
// read, so a session holding no token loads the shell and then refuses every panel
// in it. That is the correct behaviour and it is unreadable on its own: the tokens
// are printed on the service's stderr, which is not where anyone looks when a page
// is empty. These tests pin the hint that closes that gap, and — the half that
// matters more — pin that it stays shut on a profile where a token is a real
// credential.
import { expect, test } from '@playwright/test'
import { mockS1, openView } from '../support/s1.js'

test('a dev node with no session says which tokens it prints', async ({ page }) => {
  await mockS1(page, { token: null })
  await openView(page, 'archive')

  const hint = page.locator('.firstrun')
  await expect(hint).toBeVisible()
  await expect(hint).toContainText('authenticated read')
  // Named, because they are fixed literals this profile prints in the clear.
  for (const role of ['viewer', 'operator', 'approver', 'admin']) {
    await expect(hint.getByRole('button', { name: role, exact: true })).toBeVisible()
  }
})

test('choosing a role starts the session and the hint goes away', async ({ page }) => {
  await mockS1(page, { token: null })
  await openView(page, 'archive')

  await page.locator('.firstrun').getByRole('button', { name: 'viewer', exact: true }).click()

  await expect(page.locator('.firstrun')).toHaveCount(0)
  // And the token is the one the service prints, not something the UI invented.
  const held = await page.evaluate(() => sessionStorage.getItem('agent-s1-token'))
  expect(held).toBe('dev-viewer-token')
})

test('a session that already holds a token is not told how to get one', async ({ page }) => {
  await mockS1(page)
  await openView(page, 'archive')
  await expect(page.locator('.firstrun')).toHaveCount(0)
})

test('a node that is not the dev profile names no tokens at all', async ({ page }) => {
  // The half that matters. On any other profile a token is a real credential, and
  // an interface guessing at one would be worse than an empty page — so the hint
  // is silent even though the session holds nothing and every panel will refuse.
  await mockS1(page, {
    token: null,
    healthz: { ok: true, node: 's1-prod', profile: 'prod', needs_external_services: true, kill_switches: 0 },
  })
  await openView(page, 'archive')

  await expect(page.locator('.firstrun')).toHaveCount(0)
  const body = await page.locator('body').innerText()
  expect(body).not.toContain('dev-viewer-token')
})
