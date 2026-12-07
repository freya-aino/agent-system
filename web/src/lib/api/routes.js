// One function per route S1 serves, named after the `Route` variant it calls.
//
// The naming is not decoration. `crates/s1/src/api.rs` holds the whole route table
// as one enum, and the service's own permission check reads it — so a client whose
// functions are a one-to-one image of that enum can be *compared* against it.
// `/openapi.json` is generated from the same `routes()`, which is what lets a test
// say "every path this module calls is served, and every served path no module
// calls is named in an allow-list" instead of leaving served-but-unused routes as a
// gap nobody counts.
//
// Several routes here have no caller in `views/` yet. They are present anyway,
// because a route the client cannot reach is indistinguishable from a route the
// service does not serve, and the first is a gap while the second is a decision.

import { get, mutate, del } from './http.js'

const seg = encodeURIComponent

// --- Reads ---------------------------------------------------------------------

export const health = () => get('/healthz')
/** The published route table, with `x-role` and `x-mutating` per path. */
export const openApi = () => get('/openapi.json')

export const listExperiments = () => get('/experiments')
export const getExperiment = (id) => get(`/experiments/${seg(id)}`)

/** This root's ancestry and what came of it. Rule 7: no view is a dead end. */
export const getLineage = (root) => get(`/lineages/${seg(root)}`)
/** What a hash actually *is*. Reachable from every hash on every page. */
export const getUnit = (hash) => get(`/units/${seg(hash)}`)

export const listJobs = () => get('/jobs')
export const listBudgets = () => get('/budgets')

export const listPromotions = () => get('/promotions')
/**
 * One proposal, with its gates — including the ones nothing has run. Added ahead of
 * the service: until `GET /promotions/{id}` lands this answers 404, which is a
 * refusal like any other and renders as one.
 */
export const getPromotion = (id) => get(`/promotions/${seg(id)}`)

export const listDeployments = () => get('/deployments')
export const deploymentMembers = (root) => get(`/deployments/${seg(root)}/members`)
export const deploymentFunctions = (root) => get(`/deployments/${seg(root)}/functions`)

export const getPolicy = () => get('/policy')
export const listKillSwitches = () => get('/killswitch')

/**
 * Who the token says I am. Annotation only — "approve · needs approver; you are
 * operator" — never a reason to hide a control. Added ahead of the service, same as
 * `getPromotion`.
 */
export const me = () => get('/me')

/**
 * The archive: coverage, and the cells that hold an elite.
 *
 * Only occupied cells come back. An unreached cell is absent from the array rather
 * than a row of zeros, because "never reached" and "reached and scored badly" are
 * different claims and the view has to be able to draw them differently.
 */
export const archive = () => get('/archive')

/**
 * The recent window, queried. The grammar is the service's: `kind`, `subject`,
 * `actor`, `experiment`, `seq=from..to`, `ts=from..to`, repeated
 * `data=<path>:<op>:<value>`, plus `since` and `limit`.
 *
 * The answer carries `lagged`, `oldest`, `unhonoured` and `ignored`, and all four
 * are for rendering: `unhonoured` is the cue that a filter needs the store rather
 * than this window, and `ignored` says which keys the service did not understand.
 *
 * @param {Record<string, string | number> | URLSearchParams} [params]
 */
export function queryEvents(params) {
  const query = new URLSearchParams()
  if (params instanceof URLSearchParams) {
    for (const [key, value] of params) query.append(key, value)
  } else {
    for (const [key, value] of Object.entries(params ?? {})) {
      if (value != null && value !== '') query.append(key, String(value))
    }
  }
  const search = query.toString()
  return get(search ? `/events?${search}` : '/events')
}

// --- Mutations -----------------------------------------------------------------
//
// Every one of these goes through `mutate`, so every one carries an idempotency
// key, and the UI sends them whatever role the viewer holds: the service's refusal
// names what it would need, and a greyed-out button does not.

export const submitExperiment = (spec) => mutate('/experiments', 'experiment', spec)
export const pauseExperiment = (id) => mutate(`/experiments/${seg(id)}/pause`, `pause:${id}`)
export const resumeExperiment = (id) => mutate(`/experiments/${seg(id)}/resume`, `resume:${id}`)
export const cancelExperiment = (id, reason) =>
  mutate(`/experiments/${seg(id)}/cancel`, `cancel:${id}`, { reason })

export const setBudget = (id, limits) => mutate(`/budgets/${seg(id)}`, `budget:${id}`, limits)

export const approvePromotion = (id, note) =>
  mutate(`/promotions/${seg(id)}/approve`, `approve:${id}`, { note })
export const rejectPromotion = (id, note) =>
  mutate(`/promotions/${seg(id)}/reject`, `reject:${id}`, { note })

/** Take a member out of rotation. S2 pulls; this changes S1 state and nothing else. */
export const drainMember = (root, body = {}) =>
  mutate(`/deployments/${seg(root)}/drain`, `drain:${root}`, body)

export const putPolicy = (deployments, capacity) =>
  mutate('/policy', 'policy', { deployments, capacity })
/**
 * Whether an approved proposal incorporates itself. An admin act, logged as one.
 *
 * The switch is **per change class**: `set_auto_incorporate`
 * (`crates/s1/src/service.rs`) refuses a body without `change_class` with a 400, so
 * this took an argument it could not satisfy for as long as nothing called it. The
 * intent carries the class too — turning it on for `cohort_admission` and for
 * `router_replacement` are two decisions, and one idempotency key would let the
 * second be answered with the first's stored result.
 */
export const setAutoIncorporate = (changeClass, enabled) =>
  mutate('/policy/auto-incorporate', `auto-incorporate:${changeClass}`, {
    change_class: changeClass,
    enabled,
  })

export const engageKillSwitch = (scope, mode, reason) =>
  mutate('/killswitch', 'killswitch', { ...scope, mode, reason })
export const releaseKillSwitch = (id) => del(`/killswitch/${seg(id)}`, `release:${id}`)
