// Hash routing, hand-written.
//
// **Hash, not history.** S1 serves the assets with a fallback — every unmatched GET
// is `Route::Asset(path)` — and a path-based router would need that fallback to
// return `index.html` for `/promotions/abc`, which is a change to the service's
// route table for the sake of the URL bar. The fragment never reaches the service.
//
// **The URL is the saved query.** `#/audit?kind=approved&ts=1700..1800` is the
// whole of the saved-query feature: an operator pastes it into an incident channel
// and the person who opens it sees what they saw. There is no saved-query storage,
// so the link has to carry the state, and every parameter a view filters on belongs
// in it.
//
// No dependency. A route table, a parse, and a navigate.

import { readable } from 'svelte/store'

/** The table. Each pattern's `:name` segments become `params`. */
export const routes = [
  { name: 'overview', pattern: '/' },
  { name: 'served', pattern: '/served' },
  { name: 'members', pattern: '/members' },
  { name: 'archive', pattern: '/archive' },
  { name: 'campaigns', pattern: '/campaigns' },
  { name: 'promotions', pattern: '/promotions' },
  { name: 'promotion', pattern: '/promotions/:id' },
  { name: 'allocation', pattern: '/allocation' },
  { name: 'capacity', pattern: '/capacity' },
  { name: 'experiments', pattern: '/experiments' },
  { name: 'budgets', pattern: '/budgets' },
  { name: 'safety', pattern: '/safety' },
  { name: 'audit', pattern: '/audit' },
  { name: 'lineage', pattern: '/lineages/:root' },
  { name: 'unit', pattern: '/units/:hash' },
]

/**
 * @typedef {{name: string, path: string, params: Record<string, string>,
 *            query: URLSearchParams, hash: string}} Match
 */

/** Parse one hash. An unmatched path is `name: 'unknown'` — named, not redirected,
 *  because silently landing somewhere else hides a bad link in a shared URL. */
export function match(hash = location.hash) {
  const fragment = (hash || '').replace(/^#/, '') || '/'
  const [path, search = ''] = fragment.split('?')
  const parts = path.split('/').filter(Boolean)
  for (const route of routes) {
    const expected = route.pattern.split('/').filter(Boolean)
    if (expected.length !== parts.length) continue
    /** @type {Record<string, string>} */
    const params = {}
    let fits = true
    for (let i = 0; i < expected.length; i += 1) {
      if (expected[i].startsWith(':')) params[expected[i].slice(1)] = decodeURIComponent(parts[i])
      else if (expected[i] !== parts[i]) fits = false
    }
    if (fits) {
      return { name: route.name, path, params, query: new URLSearchParams(search), hash: fragment }
    }
  }
  return { name: 'unknown', path, params: {}, query: new URLSearchParams(search), hash: fragment }
}

/** The current route. */
export const route = readable(match(), (set) => {
  const update = () => set(match())
  window.addEventListener('hashchange', update)
  update()
  return () => window.removeEventListener('hashchange', update)
})

/**
 * Build a hash from a path and a query. Empty values are dropped, so a cleared
 * filter leaves the URL rather than sitting in it as `kind=`.
 *
 * @param {string} path
 * @param {Record<string, string | number | null | undefined>} [query]
 */
export function href(path, query) {
  const params = new URLSearchParams()
  for (const [key, value] of Object.entries(query ?? {})) {
    if (value != null && value !== '') params.append(key, String(value))
  }
  const search = params.toString()
  return `#${path}${search ? `?${search}` : ''}`
}

/** Go there. Assigning the hash, so back and forward work for free. */
export function navigate(path, query) {
  location.hash = href(path, query)
}
