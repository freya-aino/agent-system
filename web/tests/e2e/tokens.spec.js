// The design tokens, as a rendering claim rather than a naming convention.
//
// `color: var(--muted)` where `--muted` is not defined is **invalid at
// computed-value time**: the declaration is not dropped, the property falls back to
// `inherit`. So every component that asked for `--muted` did not render a slightly
// wrong grey — it rendered at the inherited value, which for text is the full
// `--fg` the figure itself uses, and for an SVG `stroke` is the initial `black`.
//
// That cost two specific things this interface exists to do:
//
//   - `Distribution.svelte`'s `n` and interval are the annotation on a figure. At
//     `--fg` strength they read as part of the measurement.
//   - `Spark.svelte` **draws** the target line rather than describing it, because
//     the question is always whether the series is under it. `stroke`'s initial
//     value is `none`, so the invalid declaration inherited down to `none` and the
//     line was not drawn at all. The component's comment said it was.
//
// Both assertions below fail on the parent commit and pass on this one. The sweep
// is the generalisation: a name that is not in `tokens.css` is this defect waiting,
// and it is silent at every other stage — the build does not warn and the component
// still renders.
import { readFileSync, readdirSync } from 'node:fs'
import { expect, test } from '@playwright/test'
import { fixture, mockS1, openView } from '../support/s1.js'

const SRC = new URL('../../src/', import.meta.url)

/** Every custom property `tokens.css` defines, at any of its three roots. */
function defined() {
  const css = readFileSync(new URL('lib/tokens.css', SRC), 'utf8')
  return new Set(Array.from(css.matchAll(/^\s*(--[a-z0-9-]+)\s*:/gm), (m) => m[1]))
}

/** Every `.svelte` and `.css` file under `src/`, as paths relative to it. */
function sources(dir = '') {
  return readdirSync(new URL(dir, SRC), { withFileTypes: true }).flatMap((entry) =>
    entry.isDirectory()
      ? sources(`${dir}${entry.name}/`)
      : /\.(svelte|css)$/.test(entry.name)
        ? [`${dir}${entry.name}`]
        : [],
  )
}

// Properties a component sets on itself, through a `style` attribute, and reads
// back in its own stylesheet. They are local by design and `tokens.css` is not
// where they belong: `Archive.svelte` sizes its facet plates with them.
const LOCAL = new Set(['--cols', '--px', '--py'])

// The same defect, in a file this change does not own. `views/Promotions.svelte` is
// being ported in a concurrent worktree and its `--muted` and `--chip` are that
// port's to fix; naming it here is how the exception stays an exception.
const NOT_OURS = ['views/Promotions.svelte']

/** The undefined names one file asks for. */
function undefinedTokens(file, known) {
  const text = readFileSync(new URL(file, SRC), 'utf8')
  const asked = Array.from(text.matchAll(/var\((--[a-z0-9-]+)/g), (m) => m[1])
  return asked.filter((name) => !known.has(name) && !LOCAL.has(name))
}

test('every token a component asks for is one tokens.css defines', () => {
  const known = defined()
  /** @type {Record<string, string[]>} */
  const missing = {}
  for (const file of sources()) {
    if (NOT_OURS.includes(file)) continue
    const absent = undefinedTokens(file, known)
    if (absent.length) missing[file] = Array.from(new Set(absent))
  }
  expect(missing).toEqual({})
})

test.fixme('and no file is excepted from that sweep', () => {
  // Missing: `views/Promotions.svelte` still asks for `--muted` and `--chip`. When
  // that port lands, `NOT_OURS` empties and this replaces the test above.
  const known = defined()
  for (const file of NOT_OURS) expect(undefinedTokens(file, known)).toEqual([])
})

test('a distribution annotates its figure rather than repeating its weight', async ({
  page,
}) => {
  await mockS1(page)
  await openView(page, 'members')

  const figure = page.locator('.dist strong').first()
  const count = page.locator('.dist .n').first()
  const interval = page.locator('.dist .ci').first()
  await expect(figure).toBeVisible()

  const colour = (locator) => locator.evaluate((node) => getComputedStyle(node).color)
  const mean = await colour(figure)
  // The whole job of these two is to be quieter than the mean they qualify. At the
  // inherited `--fg` they were the same colour, which is the rendering the
  // undefined property produced.
  expect(await colour(count)).not.toBe(mean)
  expect(await colour(interval)).not.toBe(mean)
})

test('a thin n is marked in colour and in weight, so it survives a small cell', async ({
  page,
}) => {
  // Rule 1: `n < 20` is marked, and the mark is not hue alone — a 6px cell and a
  // reader who does not separate red from amber both need the second channel.
  const golden = fixture('members')
  const thin = {
    members: golden.members.map((member) => ({
      ...member,
      fitness: member.fitness.map((record) => ({
        ...record,
        n: 7,
        distribution: { ...record.distribution, n: 7 },
      })),
    })),
  }
  await mockS1(page, { members: thin })
  await openView(page, 'members')

  const marked = page.locator('.dist .n.thin').first()
  await expect(marked).toHaveText('n=7')
  const style = await marked.evaluate((node) => {
    const computed = getComputedStyle(node)
    return { color: computed.color, weight: computed.fontWeight }
  })
  expect(Number(style.weight)).toBeGreaterThan(400)
  expect(style.color).not.toBe(
    await page.locator('.dist strong').first().evaluate((node) => getComputedStyle(node).color),
  )
})

test('the capacity target line is drawn in a colour the dark ground shows', async ({
  page,
}) => {
  await mockS1(page)
  await openView(page, 'capacity')

  const target = page.locator('.spark line.target').first()
  await expect(target).toBeAttached()
  const stroke = await target.evaluate((node) => getComputedStyle(node).stroke)
  // `none` is what the invalid declaration inherited down to, and it is what the
  // line had: the element was in the DOM and painted nothing. The series is read
  // against this line, so without it the chart is a number with a shape.
  expect(stroke).not.toBe('none')
  const last = await page
    .locator('.spark .last')
    .first()
    .evaluate((node) => getComputedStyle(node).color)
  expect(stroke).toBe(last)
})
