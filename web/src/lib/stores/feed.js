// The live feed, as one store every view derives from.
//
// There is one reader for the page, not one per panel. The feed is an authenticated
// read against a bounded ring, and a second reader would hold a second cursor,
// which is two different answers to "am I seeing events at all" — the only question
// a feed indicator answers usefully.
//
// **Bounded at the source's bound.** The ring holds `WINDOW` events, so this holds
// `WINDOW` events. The client must not claim more history than the source has: a
// browser buffer that outgrew the ring would be presenting itself as the log.
//
// **`lagged` is sticky, and it is a boundary.** When the ring moves past our cursor
// the events between are gone from here and are the store's to answer. That is
// recorded as a marker *in* `lines`, in the position where the gap is, and the flag
// stays raised until something acknowledges it. A feed that quietly skipped events
// would make the one thing a dashboard is for — noticing — unreliable.

import { writable } from 'svelte/store'
import { subscribe as read, WINDOW } from '../api/feed.js'

/**
 * @typedef {{seq: number, shard: string, kind: string, actor: string,
 *            subject: string, ts: number, data: any}} Line
 * @typedef {{boundary: true, oldest: number | null, at: number}} Boundary
 */

/** @type {{lines: (Line | Boundary)[], cursor: number, oldest: number | null,
 *          lagged: boolean, connected: boolean, error: string | null,
 *          countsByKind: Record<string, number>}} */
const empty = {
  lines: [],
  cursor: 0,
  oldest: null,
  lagged: false,
  connected: false,
  error: null,
  countsByKind: {},
}

const state = writable(empty)

// The interest mechanism. A resource declares the kinds it cares about and an
// arriving event of one of those kinds refetches it — which gives "nothing is
// cached across a mutation" an enforcement that does not depend on a poll landing
// at the right moment. The kinds are the service's own event kinds; nothing here
// keeps a list of them, because a list would go stale against the log.
/** @type {Set<(line: Line) => void>} */
const arrivals = new Set()

/**
 * Hear every event as it arrives. Returns the unsubscribe.
 * @param {(line: Line) => void} listener
 */
export function onEvent(listener) {
  arrivals.add(listener)
  return () => arrivals.delete(listener)
}

/** @type {(() => void) | null} */
let stop = null

function record(line) {
  state.update((current) => {
    const lines = [line, ...current.lines]
    const countsByKind = { ...current.countsByKind }
    if (line.kind) countsByKind[line.kind] = (countsByKind[line.kind] ?? 0) + 1
    // Evicted at the ring's size, and the counts fall with the lines: a tally over
    // a window has to be a tally over what the window still holds, or the header
    // slowly becomes a lifetime total that is labelled as a window.
    while (lines.length > WINDOW) {
      const evicted = lines.pop()
      if (evicted && !('boundary' in evicted) && evicted.kind) {
        const left = (countsByKind[evicted.kind] ?? 1) - 1
        if (left > 0) countsByKind[evicted.kind] = left
        else delete countsByKind[evicted.kind]
      }
    }
    return { ...current, lines, countsByKind, error: null }
  })
  for (const listener of arrivals) listener(line)
}

function mark(oldest) {
  state.update((current) => {
    const first = current.lines[0]
    // One boundary per gap. Two in a row would say the ring moved twice when it
    // moved once and nothing arrived in between.
    if (first && 'boundary' in first) return current
    /** @type {Boundary} */
    const boundary = { boundary: true, oldest: oldest ?? null, at: Date.now() }
    return { ...current, lines: [boundary, ...current.lines].slice(0, WINDOW) }
  })
}

/**
 * Start, or restart, the one reader.
 *
 * Restarted whenever the token changes: the feed is an authenticated read, so a
 * session that begins without a token is refused, and waiting out the reader's
 * backoff would make entering one look like it had not worked.
 */
export function start() {
  if (stop) stop()
  // The lines go with the reader. They were read under the previous token, and a
  // feed labelled "live" over events a different principal was served is a claim
  // this interface cannot make.
  state.set(empty)
  stop = read(
    (line) => record(line),
    (error) => {
      const message = error.message || 'the event feed dropped; the reader will retry'
      state.update((current) => ({ ...current, error: message }))
    },
    (next) => {
      if (next.lagged) mark(next.oldest)
      state.update((current) => ({
        ...current,
        connected: next.connected,
        cursor: next.cursor,
        oldest: next.oldest ?? current.oldest,
        // Sticky: raised by the service's `lagged` frame, lowered only by
        // `acknowledgeLag`. The operator decides when they have seen it.
        lagged: current.lagged || Boolean(next.lagged),
        error: next.connected ? null : current.error,
      }))
    },
  )
}

/** Stop the reader. */
export function stopFeed() {
  if (stop) stop()
  stop = null
  state.update((current) => ({ ...current, connected: false }))
}

/**
 * The operator has read the boundary. Lowers the flag; the marker stays in `lines`,
 * because what was missed does not become un-missed by being noticed.
 */
export function acknowledgeLag() {
  state.update((current) => ({ ...current, lagged: false }))
}

/** @param {Line | Boundary} line */
export const isBoundary = (line) => 'boundary' in line

export const feed = { subscribe: state.subscribe }
export { WINDOW }
