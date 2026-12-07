// The S1 transport.
//
// Three rules the whole UI depends on:
//
// 1. **Every permission decision is the server's.** This module never hides a
//    control because of a role; it sends the request and renders the refusal. A UI
//    that guessed would eventually guess differently from the service, and the
//    disagreement would be invisible.
// 2. **Every mutation carries an idempotency key.** A double-clicked button must
//    not approve twice, and the key makes the second request return the first
//    answer rather than doing the work again.
// 3. **Nothing is cached across a mutation.** The views re-fetch, because the read
//    models are projections and the projection is what the operator must see.
//
// Rule 3 is enforced here rather than remembered: `mutate` is the only POST path,
// and every mutation it sends is announced on the `mutations` channel below, which
// every resource store subscribes to. A view cannot opt out of invalidation by
// forgetting to call something.

const TOKEN_KEY = 'agent-s1-token'

export function token() {
  try {
    return sessionStorage.getItem(TOKEN_KEY) || ''
  } catch {
    // A private window with storage blocked: the session is this page load.
    return ''
  }
}

export function setToken(value) {
  try {
    if (value) sessionStorage.setItem(TOKEN_KEY, value)
    else sessionStorage.removeItem(TOKEN_KEY)
  } catch {
    /* ignored: the token lives for this page load only */
  }
}

/**
 * The keys currently held, by intent.
 *
 * **A key is minted once per intent and reused until the service has answered it.**
 * That is the whole mechanism: a double-clicked button must send the *same* key
 * twice so the second request returns the first answer instead of doing the work
 * again. This minted a fresh UUID on every call, which made every click its own
 * intent — so two clicks on Approve were two approvals, on a queue whose entire
 * purpose is that incorporating a candidate is a deliberate, attributable act.
 *
 * Released on success only. A refusal or a timeout keeps the key, because a retry
 * of a mutation that may or may not have landed is exactly the case the key exists
 * for; S1 stores an answer against a key only for a 2xx, so reusing one after a
 * failure costs nothing and reusing one after a success is the point.
 */
const held = new Map()

/** A key that is stable for one intent and different for the next. */
export function idempotencyKey(intent) {
  const open = held.get(intent)
  if (open) return open
  const random =
    globalThis.crypto && globalThis.crypto.randomUUID
      ? globalThis.crypto.randomUUID()
      : `${Date.now()}-${Math.random().toString(16).slice(2)}`
  const key = `${intent}:${random}`
  held.set(intent, key)
  return key
}

/// The service's error shape, as a type rather than three properties stapled onto
/// an `Error`: every handler answers with `{code, detail, retryable}`, and the UI
/// repeats `retryable` rather than deciding for itself whether a retry can help.
export class ApiError extends Error {
  /**
   * @param {string} method
   * @param {string} path
   * @param {number} status
   * @param {any} parsed
   */
  constructor(method, path, status, parsed) {
    const body = parsed && parsed.error
    super((body && body.detail) || `${method} ${path} failed`)
    this.name = 'ApiError'
    this.status = status
    this.retryable = Boolean(body && body.retryable)
    this.code = body && body.code
    // What the refusal says it would need. The service is adding this field; until
    // it arrives it is absent, which `Refusal.svelte` renders as absent rather than
    // as an empty requirement.
    this.needs = (body && body.needs) ?? null
  }
}

/**
 * One request. The token, if there is one, rides as a bearer on every call —
 * including the reads, because only `/healthz`, `/openapi.json` and the assets are
 * public and the UI does not keep a second table of which is which.
 *
 * @param {string} method
 * @param {string} path
 * @param {any} [body]
 */
export async function request(method, path, body) {
  const headers = { accept: 'application/json' }
  const current = token()
  if (current) headers.authorization = `Bearer ${current}`
  if (body) headers['content-type'] = 'application/json'
  const response = await fetch(path, {
    method,
    headers,
    body: body ? JSON.stringify(body) : undefined,
  })
  const text = await response.text()
  const parsed = text ? JSON.parse(text) : null
  if (!response.ok) {
    throw new ApiError(method, path, response.status, parsed)
  }
  return parsed
}

export const get = (path) => request('GET', path)
const post = (path, body) => request('POST', path, body)

// The mutations channel. A mutation is the one event a projection cannot be trusted
// across, and the client knows about its own mutations before any feed reports
// them, so this is the fastest honest invalidation signal there is.
/** @type {Set<(announcement: {path: string, intent: string}) => void>} */
const listeners = new Set()

/**
 * Hear about every mutation this client sends. Returns the unsubscribe.
 * @param {(announcement: {path: string, intent: string}) => void} listener
 */
export function onMutation(listener) {
  listeners.add(listener)
  return () => listeners.delete(listener)
}

/**
 * A mutation: the key is added here so no caller can forget it, and this is the
 * only POST path out of the client for exactly that reason.
 *
 * It announces after the service answered, not before: a refused mutation changed
 * nothing, and refetching on it would teach the operator that a refusal moves the
 * numbers.
 *
 * @param {string} path
 * @param {string} intent
 * @param {any} [body]
 */
export async function mutate(path, intent, body = {}) {
  const answer = await post(path, { idempotency_key: idempotencyKey(intent), ...body })
  // Only now: until the service has answered, every click of this intent is the
  // same intent and must carry the same key.
  held.delete(intent)
  announce(path, intent)
  return answer
}

/**
 * A DELETE. The one the API has — releasing a kill switch — is named by its path
 * and needs no key, because deleting an engagement twice deletes it once. It is
 * still a mutation, so it is announced like one.
 *
 * @param {string} path
 * @param {string} intent
 */
export async function del(path, intent) {
  const answer = await request('DELETE', path)
  announce(path, intent)
  return answer
}

/** @param {string} path @param {string} intent */
function announce(path, intent) {
  for (const listener of listeners) listener({ path, intent })
}

/**
 * The session changed: a token was entered, replaced or cleared.
 *
 * Announced on the same channel a mutation uses, because it invalidates the same
 * thing — every read already on screen was answered for a different caller, and
 * most of them were refused. Without this, entering a token leaves every panel
 * sitting on the 401 it collected before there was one, which reads as a token
 * that did not work.
 */
export function announceSession() {
  announce('/', 'session')
}
