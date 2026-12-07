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

/**
 * A count: tokens, runs, replicates.
 *
 * Grouped, because a budget's token dimension runs to eight digits and `20000000`
 * and `2000000` are one glance apart without separators. Absent rather than `0`
 * for the same reason every formatter here is: a cap dimension of 0 is unbounded
 * and has no headroom figure, so a `0` drawn in its place would be a measurement
 * of something nothing measured.
 *
 * @param {number | null | undefined} value
 */
export function count(value) {
  return value == null ? '—' : Number(value).toLocaleString()
}

export function ms(value) {
  if (value == null) return '—'
  return value >= 1000 ? `${(value / 1000).toFixed(2)}s` : `${Math.round(value)}ms`
}

/**
 * A duration a figure *is*, rather than how long ago something happened.
 *
 * `ms` is for a latency — a p99 of 1620ms — and renders a budget's wall-clock
 * ceiling of a day as `86400.00s`, which is accurate and unreadable. A cap and a
 * rolling window are spans, so they are read in the units a person would say them
 * in. Absent rather than `0`, like everything else here.
 *
 * @param {number | null | undefined} value Milliseconds.
 */
export function span(value) {
  return value == null ? '—' : dwell(0, Number(value))
}

/**
 * The four dimensions a `Budget` has, each with the formatter it is read in.
 *
 * A budget is a **conjunction and not a weighted sum**: tokens, money, time and run
 * count are not exchangeable, so `exceeds` passes on any one of them being crossed
 * (`crates/s1/src/budget.rs`). Both views that draw a cap read this list, so neither
 * can quietly show three dimensions of four, draw them in a different order from the
 * other, or render a token count as money.
 *
 * `key` is the field name on `Budget` and on `Headroom` — they share it, which is
 * what lets one loop draw a cap and the headroom under it.
 */
export const DIMENSIONS = [
  { key: 'cost', label: 'cost', render: money },
  { key: 'tokens', label: 'tokens', render: count },
  { key: 'wall_ms', label: 'wall', render: span },
  { key: 'runs', label: 'runs', render: count },
]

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
