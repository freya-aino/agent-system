// The live event feed: a frame parser and a reader that owns its cursor.
//
// **Not `EventSource`.** It cannot send an `Authorization` header, and
// `/events/subscribe` declares `Action::Read` like every other read, so a client
// has to carry the token. `fetch` plus a small frame parser is the whole cost of
// that, and it buys the cursor as well.
//
// The ring this reads is bounded at `feed::WINDOW = 1000`. Nothing here extends
// that: a client that retained more than the source holds would be presenting its
// own buffer as the history.

import { ApiError, token } from './http.js'

/** The server's ring size (`crates/s1/src/feed.rs`). The client matches it rather
 *  than choosing its own bound, because the window is the service's claim about how
 *  much history it has and the UI states that claim, not a different one. */
export const WINDOW = 1000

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
