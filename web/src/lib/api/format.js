// Rendering, and nothing else. No formatter here invents a value.
//
// Each one answers `—` for an absent input rather than `0`, because an unoccupied
// cell, a withheld row and an unrun gate are **absent, with a reason**, and `0` is
// a measurement (SPEC.md rule 6). A formatter that defaulted to zero would be the
// one place in the UI that lied, and it would lie quietly.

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

/**
 * A wall-clock reading of an event's `ts`.
 *
 * `Timestamp` is Unix milliseconds and `agent_contracts` calls it **advisory only,
 * never used for ordering** — so this is shown beside a `seq` or a cursor, never
 * instead of one. Local time, because the reader is at a desk in one place and a
 * UTC offset they have to subtract in their head is a step between them and the
 * event.
 *
 * @param {number | null | undefined} value Unix milliseconds.
 */
export function ts(value) {
  if (value == null) return '—'
  const when = new Date(Number(value))
  if (Number.isNaN(when.getTime())) return '—'
  return when.toLocaleTimeString([], { hour12: false }) + '.' +
    String(when.getMilliseconds()).padStart(3, '0')
}

/**
 * How long something has been as it is: a queued job's wait, a kill switch's
 * engagement, a proposal's time unapproved.
 *
 * Coarse on purpose. An operator deciding whether a thing is stuck needs "19m" and
 * not "19m 04.231s", and a figure that ticks every frame reads as precision the
 * advisory timestamp does not have.
 *
 * @param {number | null | undefined} from Unix milliseconds.
 * @param {number} [to] Unix milliseconds; now by default.
 */
export function dwell(from, to = Date.now()) {
  if (from == null) return '—'
  const span = Math.max(0, Number(to) - Number(from))
  if (!Number.isFinite(span)) return '—'
  const seconds = Math.floor(span / 1000)
  if (seconds < 60) return `${seconds}s`
  const minutes = Math.floor(seconds / 60)
  if (minutes < 60) return `${minutes}m`
  const hours = Math.floor(minutes / 60)
  if (hours < 24) return `${hours}h ${minutes % 60}m`
  return `${Math.floor(hours / 24)}d ${hours % 24}h`
}
