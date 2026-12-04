// One read, held as a store: loading, failed, loaded, and when.
//
// This replaces the `setInterval` that used to live in every component that
// fetched. A poll per panel is not just duplication — it makes the invalidation
// rule a matter of cadence. "Nothing is cached across a mutation" is only true if a
// mutation refetches, and a panel on a ten-second timer is wrong for up to ten
// seconds after every click.
//
// So a resource is invalidated by three things, and the timer is the weakest of
// them:
//
// 1. **A mutation this client sent.** Announced by `api/http.js` the moment the
//    service answered. Every resource hears every mutation, because a mutation's
//    effects are the service's to decide and a client that filtered by path would
//    be guessing which projections moved.
// 2. **An event of a declared kind.** A view says which kinds it is about and an
//    arriving one refetches it. The feed is the invalidation signal, which gives
//    the rule an enforcement independent of polling cadence.
// 3. **`every`, if given.** A floor, not the mechanism.
//
// The error is the service's `ApiError`, kept whole rather than reduced to a
// message, because "overloaded, try again" and "forbidden" are different situations
// and one "something went wrong" would hide which this is. `Refusal.svelte` renders
// it; nothing here decides whether a retry can help.

import { writable } from 'svelte/store'
import { onMutation } from '../api/http.js'
import { onEvent } from './feed.js'

/**
 * @template T
 * @typedef {{status: 'loading' | 'ok' | 'error', data: T | null,
 *            error: any, loadedAt: number | null, stale: boolean}} State
 */

/**
 * @template T
 * @param {() => Promise<T>} loader
 * @param {{interest?: string[], every?: number}} [options]
 *   `interest` — the event kinds that make this read out of date.
 *   `every` — poll interval in ms; 0 for none.
 */
export function resource(loader, options = {}) {
  const interest = new Set(options.interest ?? [])
  const every = options.every ?? 0

  /** @type {State<T>} */
  const initial = { status: 'loading', data: null, error: null, loadedAt: null, stale: false }

  /** @type {Promise<void> | null} */
  let inflight = null
  // A load asked for while one was running. Dedupe is not "ignore the second
  // request": the second request is why the first answer is already out of date, so
  // it runs once the first lands, exactly once however many arrived.
  let again = false

  /** @type {(() => void)[]} */
  let release = []
  /** @type {any} */
  let timer = null

  const state = writable(initial, () => {
    // Only while something is watching. A panel nobody is looking at polling the
    // service is spend with no reader.
    load()
    release = [
      onMutation(() => invalidate()),
      onEvent((line) => {
        if (line && interest.has(line.kind)) invalidate()
      }),
    ]
    if (every > 0) timer = setInterval(() => load(), every)
    return () => {
      for (const off of release) off()
      release = []
      if (timer) clearInterval(timer)
      timer = null
    }
  })

  function invalidate() {
    // Said before it is fixed. The figures on screen are now known to be behind,
    // and a panel that waited for the new answer before admitting that would show
    // a stale number as a current one for the length of a round trip.
    state.update((current) => ({ ...current, stale: current.status === 'ok' }))
    load()
  }

  function load() {
    if (inflight) {
      again = true
      return inflight
    }
    inflight = (async () => {
      try {
        const data = await loader()
        state.set({
          status: 'ok',
          data,
          error: null,
          loadedAt: Date.now(),
          stale: false,
        })
      } catch (error) {
        // The previous data is dropped. A refusal is not a reason to keep showing
        // an answer the service may no longer stand behind, and a panel holding
        // both a figure and an error reads as the figure being fine.
        state.set({ status: 'error', data: null, error, loadedAt: null, stale: false })
      } finally {
        inflight = null
        if (again) {
          again = false
          load()
        }
      }
    })()
    return inflight
  }

  return {
    subscribe: state.subscribe,
    /** Load now. The retry button calls this, and so does a view after its own act. */
    reload: () => load(),
  }
}
