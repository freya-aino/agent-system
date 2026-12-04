<script>
  // What this panel is, stated in the panel.
  //
  // The log is the source of truth and every read model is a fold of it. A figure
  // on screen is therefore a derivation with a time attached, and saying so is not
  // a disclaimer — it is the difference between a number an operator can act on and
  // a number they have to ask about. Rule 4.
  //
  // `bounded` is the other half: a bounded window says it is a window, never
  // implying it is the history. `feed::WINDOW = 1000` events, `CAPACITY_WINDOW =
  // 240` samples, `CELL_HISTORY = 8` elites, `READ_PAGE = 1000` records — each one
  // is a caveat a panel carries rather than a detail the reader is expected to know.
  import { ts, dwell } from '../api/format.js'

  /** @type {number | null} Unix ms of the read this panel is showing. */
  export let loadedAt = null
  /** The bounded-window caveat, where there is one: "the last 1000 events". */
  export let bounded = ''
  /** True while a newer answer is being fetched over this one. */
  export let stale = false
  /** What the fold is of, where the default sentence is not specific enough. */
  export let source = 'the log'
</script>

<p class="projection">
  a fold of {source}
  {#if loadedAt != null}
    · as of <time datetime={new Date(loadedAt).toISOString()}>{ts(loadedAt)}</time>
    <span class="age">({dwell(loadedAt)} ago)</span>
  {:else}
    <!-- Absent, not zero: no read has landed, so there is no "as of". -->
    · not yet read
  {/if}
  {#if stale}<span class="stale">· refetching</span>{/if}
  {#if bounded}
    <br />
    <span class="window">{bounded} — a window, not the history.</span>
  {/if}
</p>

<style>
  .projection {
    color: var(--muted);
    font-size: 0.85em;
    margin: 0.4rem 0 1rem;
    line-height: 1.4;
  }
  time,
  .age {
    font-variant-numeric: tabular-nums;
  }
  .stale {
    color: var(--warn);
  }
  .window {
    font-style: italic;
  }
</style>
