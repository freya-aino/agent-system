<script>
  // A URL that does not reach a view, said out loud.
  //
  // Two different things land here and they are not the same news, so they are not
  // the same page:
  //
  // - **`unknown`** — nothing in the route table matches. The link is wrong. Before
  //   the shell used `lib/router.js` this case silently rendered Archive, so a
  //   mistyped URL pasted into an incident channel showed the reader a real page
  //   that was not the page the sender was looking at. That is worse than an error.
  // - **`unbuilt`** — the route matches and the view is not written yet. The link is
  //   right and there is nothing behind it; saying which it is tells the reader
  //   whether to fix their link or wait for the view.
  //
  // Either way this is not a dead end (rule 7): the way back is on screen, and it
  // is the same list the rail holds.
  import Link from '../lib/components/Link.svelte'
  import { route } from '../lib/router.js'

  /** @type {'unknown' | 'unbuilt'} */
  export let reason = 'unknown'
  /** @type {{to: string, label: string}[]} Where a reader can actually go. */
  export let destinations = []

  $: query = $route.query.toString()
</script>

<header class="head">
  <h1>{reason === 'unbuilt' ? 'Not built yet' : 'No view answers this URL'}</h1>
</header>

<p class="said">
  {#if reason === 'unbuilt'}
    <code>#{$route.path}</code> is a route this interface declares and has no view
    for. The link is not wrong; there is nothing behind it yet. Nothing was
    redirected, because landing on a page that answers a different question would
    read as an answer.
  {:else}
    <code>#{$route.path}</code> matches nothing in the route table. Check the link —
    a shared URL carries the whole of the query it was saved from, so one wrong
    segment loses all of it.
  {/if}
</p>

{#if query}
  <p class="carried">
    The query came through intact: <code>{query}</code>. It is still in the URL, so a
    corrected path keeps it.
  </p>
{/if}

<nav aria-label="views that exist">
  <h2>Where this interface can take you</h2>
  <ul>
    {#each destinations as destination}
      <li><Link to={destination.to}>{destination.label}</Link></li>
    {/each}
  </ul>
</nav>

<style>
  .head {
    margin-bottom: var(--s3);
  }
  .said,
  .carried {
    max-width: 68ch;
    color: var(--fg-2);
  }
  .carried {
    color: var(--fg-3);
    font-size: var(--t-sm);
  }
  nav {
    margin-top: var(--s5);
    padding-top: var(--s4);
    border-top: 1px solid var(--line);
  }
  h2 {
    font-size: var(--t-xs);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-3);
    font-weight: 500;
  }
  ul {
    list-style: none;
    padding: 0;
    margin: var(--s3) 0 0;
    display: flex;
    flex-wrap: wrap;
    gap: var(--s2) var(--s5);
  }
</style>
