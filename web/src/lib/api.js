// The S1 client.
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

/** A key that is stable for one intent and different for the next. */
export function idempotencyKey(intent) {
  const random =
    globalThis.crypto && globalThis.crypto.randomUUID
      ? globalThis.crypto.randomUUID()
      : `${Date.now()}-${Math.random().toString(16).slice(2)}`
  return `${intent}:${random}`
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
  }
}

async function request(method, path, body) {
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
export const post = (path, body) => request('POST', path, body)
export const del = (path) => request('DELETE', path)

/** A mutation: the key is added here so no caller can forget it. */
export function mutate(path, intent, body = {}) {
  return post(path, { idempotency_key: idempotencyKey(intent), ...body })
}

export const health = () => get('/healthz')
export const deployments = () => get('/deployments')
export const members = (root) => get(`/deployments/${encodeURIComponent(root)}/members`)
export const functions = (root) => get(`/deployments/${encodeURIComponent(root)}/functions`)
export const promotions = () => get('/promotions')
export const policy = () => get('/policy')
export const budgets = () => get('/budgets')
export const jobs = () => get('/jobs')
export const experiments = () => get('/experiments')
export const killswitches = () => get('/killswitch')

export const approve = (id, note) =>
  mutate(`/promotions/${encodeURIComponent(id)}/approve`, `approve:${id}`, { note })
export const reject = (id, note) =>
  mutate(`/promotions/${encodeURIComponent(id)}/reject`, `reject:${id}`, { note })
export const issuePolicy = (deployments, capacity) =>
  mutate('/policy', 'policy', { deployments, capacity })
export const engage = (scope, mode, reason) =>
  mutate('/killswitch', 'killswitch', { ...scope, mode, reason })
export const release = (id) => del(`/killswitch/${encodeURIComponent(id)}`)
export const pauseExperiment = (id) =>
  mutate(`/experiments/${encodeURIComponent(id)}/pause`, `pause:${id}`)
export const resumeExperiment = (id) =>
  mutate(`/experiments/${encodeURIComponent(id)}/resume`, `resume:${id}`)
export const cancelExperiment = (id, reason) =>
  mutate(`/experiments/${encodeURIComponent(id)}/cancel`, `cancel:${id}`, { reason })

/** Parse whatever whole SSE frames are in `buffer`; return them and the remainder.
 *
 * A frame is terminated by a blank line, so a partial one at the end of a chunk is
 * kept rather than parsed: the service currently answers one body per poll, but it
 * is a stream by content type and will be one in fact, and a parser that assumed
 * the whole body had arrived would drop the tail of every chunk boundary.
 */
function frames(buffer) {
  const parsed = []
  let rest = buffer
  for (;;) {
    const end = rest.indexOf('\n\n')
    if (end === -1) break
    const block = rest.slice(0, end)
    rest = rest.slice(end + 2)
    const frame = { id: null, event: null, data: '' }
    for (const line of block.split('\n')) {
      // `: heartbeat` — an idle feed keeps the connection honest and says nothing.
      if (line.startsWith(':')) continue
      const colon = line.indexOf(':')
      if (colon === -1) continue
      const field = line.slice(0, colon)
      const value = line.slice(colon + 1).replace(/^ /, '')
      if (field === 'id') frame.id = Number(value)
      else if (field === 'event') frame.event = value
      // Repeated `data:` lines are joined with a newline, per the SSE grammar.
      else if (field === 'data') frame.data = frame.data ? `${frame.data}\n${value}` : value
    }
    parsed.push(frame)
  }
  return { parsed, rest }
}

/** A live event feed.
 *
 * **Not `EventSource`.** It cannot send an `Authorization` header, and
 * `/events/subscribe` is not a public route — it declares `Action::Read` like every
 * other read. The service used to serve it without asking, which made the whole
 * event log readable with no credential; now that it admits like the rest, a client
 * has to carry the token, so the feed is read with `fetch` instead.
 *
 * **The cursor is ours.** The service resumes from `?since=`, and nothing else: it
 * does not read `Last-Event-ID`. So each poll's last `id` is remembered and sent
 * back, which is what keeps a reconnect from replaying the ring from zero.
 *
 * `onState({connected, cursor, lagged, oldest})` reports the connection itself,
 * because "nothing is happening" and "the feed is broken" look identical otherwise.
 */
export function subscribe(onEvent, onError, onState) {
  const controller = new AbortController()
  let cursor = 0
  let stopped = false
  let backoff = 500

  const state = (fields) => {
    if (onState) onState({ connected: true, cursor, lagged: false, ...fields })
  }

  async function poll() {
    while (!stopped) {
      try {
        const headers = { accept: 'text/event-stream' }
        const current = token()
        if (current) headers.authorization = `Bearer ${current}`
        const response = await fetch(`/events/subscribe?since=${cursor}`, {
          headers,
          signal: controller.signal,
        })
        if (!response.ok) {
          // A refusal is the service's answer, not a dropped connection: surface it
          // as one, with the status, because 401 and 503 call for opposite actions.
          const text = await response.text()
          let parsed = null
          try {
            parsed = text ? JSON.parse(text) : null
          } catch {
            /* a non-JSON body from a proxy; the status is still the answer */
          }
          throw new ApiError('GET', '/events/subscribe', response.status, parsed)
        }
        backoff = 500
        state({ connected: true })
        const reader = response.body.getReader()
        const decoder = new TextDecoder()
        let buffer = ''
        for (;;) {
          const { done, value } = await reader.read()
          if (done) break
          buffer += decoder.decode(value, { stream: true })
          const { parsed, rest } = frames(buffer)
          buffer = rest
          for (const frame of parsed) {
            if (frame.id != null) cursor = frame.id
            if (frame.event === 'lagged') {
              // Told, not guessed: the ring moved past us and what came before is
              // the store's to answer. Never rendered as a gap.
              let detail = {}
              try {
                detail = JSON.parse(frame.data)
              } catch {
                /* the flag is the signal; the body is advisory */
              }
              state({ lagged: true, oldest: detail.oldest })
              continue
            }
            if (frame.event) continue // an unknown named frame is not ours to guess at
            if (!frame.data) continue
            try {
              onEvent(JSON.parse(frame.data))
            } catch (error) {
              if (onError) onError(error)
            }
          }
        }
      } catch (error) {
        if (stopped || error.name === 'AbortError') return
        if (onState) onState({ connected: false, cursor, lagged: false })
        if (onError) onError(error)
        // A refused read will be refused again immediately; a dropped connection
        // will not. Back off either way rather than spinning on the service.
        await new Promise((resume) => setTimeout(resume, backoff))
        backoff = Math.min(backoff * 2, 30_000)
      }
    }
  }

  poll()
  return () => {
    stopped = true
    controller.abort()
  }
}

/** Short hash, for a table. The full one is always in a title attribute. */
export function short(hash) {
  if (!hash) return '—'
  const hex = String(hash).split(':').pop()
  return hex.slice(0, 10)
}

export function pct(value) {
  return value == null ? '—' : `${(value * 100).toFixed(1)}%`
}

export function money(value) {
  return value == null ? '—' : `$${Number(value).toFixed(4)}`
}

export function ms(value) {
  if (value == null) return '—'
  return value >= 1000 ? `${(value / 1000).toFixed(2)}s` : `${Math.round(value)}ms`
}
