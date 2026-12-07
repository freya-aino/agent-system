<script>
  // One panel over one `resource()`: its three states, and the sentence rule 4 asks
  // for.
  //
  // This exists because the sentence is not optional. Every panel states what it is
  // and when it was read, and a panel that forgot would be indistinguishable from
  // one whose projection had stopped moving. Putting the three states and the
  // projection line in one component means a view cannot render a figure without
  // also rendering what the figure is — and there is one place to test it.
  //
  // It replaced `lib/Fetch.svelte`, which knew when a load returned and did not say
  // so — the moment never reached its slot, so a view on it could not state the age
  // of its own figures. Every view reads through `stores/resource.js` and renders
  // here now, and `Fetch.svelte` is deleted.
  import Projection from './Projection.svelte'
  import Refusal from './Refusal.svelte'

  /** The panel's heading, which is also what a refusal is reported against. */
  export let title = ''
  /** @type {{status: string, data: any, error: any, loadedAt: number | null, stale: boolean}} */
  export let state
  /** The act, for the refusal: "read /killswitch". */
  export let act = ''
  /** @type {(() => void) | null} */
  export let retry = null
  /** The bounded-window caveat, where this panel has one. */
  export let bounded = ''
  /** What the fold is of, where "the log" is not specific enough. */
  export let source = 'the log'
  /** Something here wants a decision. Drawn, never inferred from a figure. */
  export let attention = false
</script>

<section class="panel" class:attention>
  <h2>{title}</h2>

  {#if state.status === 'error'}
    <!-- Rendered, never guessed at: the refusal names the role it would need. -->
    <Refusal error={state.error} {act} {retry} />
  {:else if state.status === 'loading'}
    <p class="reading">Reading…</p>
  {:else if state.data}
    <slot data={state.data} />
  {/if}

  <Projection loadedAt={state.loadedAt} stale={state.stale} {bounded} {source} />
</section>

<style>
  .panel {
    display: flex;
    flex-direction: column;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius-sm);
    padding: var(--s4);
    min-width: 0;
  }
  /* The accent, not the refusal colour: a panel asking for a decision is not a
     fault, and drawing it in red would spend the one colour that means something
     broke. */
  .panel.attention {
    border-color: var(--accent);
  }
  h2 {
    font-size: var(--t-xs);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-3);
    font-weight: 500;
    margin-bottom: var(--s3);
  }
  /* The projection line sits at the foot of the panel whatever the body's height,
     so a row of panels carries one baseline of "what this is" rather than a ragged
     one. The slot's own last element takes the free space; this one only follows it. */
  .panel :global(.projection) {
    margin: 0;
    padding-top: var(--s3);
  }
  .reading {
    color: var(--fg-3);
    margin: 0;
  }
</style>
