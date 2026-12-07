<script>
  // The shell: a token, six views, and the live feed indicator.
  //
  // Deliberately plain. Every number on these pages is the service's, every
  // permission decision is the service's, and the UI's whole job is to show the
  // trade-offs the system is making without flattening them into a score.
  //
  // The feed is read once, here, as a store (`lib/stores/feed.js`). One reader for
  // the page: a second would hold a second cursor, and "am I seeing events at all"
  // would have two answers.
  import Archive from './views/Archive.svelte'
  import Served from './views/Served.svelte'
  import Swarms from './views/Swarms.svelte'
  import Promotions from './views/Promotions.svelte'
  import Allocation from './views/Allocation.svelte'
  import Capacity from './views/Capacity.svelte'
  import Operations from './views/Operations.svelte'
  import Refusal from './lib/components/Refusal.svelte'
  import { announceSession, health, money, setToken, token } from './lib/api.js'
  import { acknowledgeLag, feed, isBoundary, start, stopFeed, WINDOW } from './lib/stores/feed.js'

  const views = [
    ['archive', 'Archive', Archive],
    ['served', 'Served surface', Served],
    ['swarms', 'Swarms', Swarms],
    ['promotions', 'Promotions', Promotions],
    ['allocation', 'Allocation', Allocation],
    ['capacity', 'Capacity', Capacity],
    ['operations', 'Operations', Operations],
  ]

  let current = (location.hash || '#archive').slice(1)
  let entered = token()
  /** @type {any} */
  let status = null
  /** @type {any} */
  let refusal = null

  function go(name) {
    current = name
    location.hash = `#${name}`
  }

  // The strip shows the tail of the feed. Events only — no payloads, because a
  // `no_sample` run has none and there is no privileged view that would show one
  // anyway.
  //
  // The reader is restarted whenever the token changes: the feed is an
  // authenticated read, so a session that begins without a token is refused, and
  // waiting out the reader's backoff would make entering one look like it had not
  // worked.
  async function connect() {
    const changed = entered !== token()
    setToken(entered)
    refusal = null
    try {
      status = await health()
    } catch (error) {
      // `/healthz` is public, so a refusal here is the service, not the token.
      status = null
      refusal = error
    }
    start()
    // Every panel on screen was answered for the previous caller — usually
    // refused. Tell the resources, or a token that worked looks like one that
    // did not.
    if (changed) announceSession()
  }

  connect()

  if (typeof window !== 'undefined') {
    window.addEventListener('beforeunload', () => stopFeed())
    window.addEventListener('hashchange', () => {
      current = (location.hash || '#archive').slice(1)
    })
  }

  let feedOpen = false

  $: view = views.find(([name]) => name === current) ?? views[0]
  // The tail, not the window. Twelve lines in a 20rem column; the rest of the 1000
  // the ring holds are Audit's to show, which is why this says which it is.
  $: tail = $feed.lines.slice(0, 12)

  // The first-run hint.
  //
  // Every route but `/healthz`, `/openapi.json` and the assets is an authenticated
  // read, so a session with no token loads the shell and then refuses every panel
  // in it. That is correct and it is unreadable: the tokens *are* printed, on the
  // service's stderr, which is not where anyone looks when a page is empty.
  //
  // Only on a dev profile, and only while no token is held. There the four tokens
  // are fixed literals the binary prints in the clear, so naming them here reveals
  // nothing. On any other profile this stays silent, because there a token is a
  // real credential and a UI that guessed at one would be worse than an empty page.
  const DEV_TOKENS = [
    ['viewer', 'dev-viewer-token'],
    ['operator', 'dev-operator-token'],
    ['approver', 'dev-approver-token'],
    ['admin', 'dev-admin-token'],
  ]
  $: needsToken = Boolean(status && status.ok && status.profile === 'dev' && !token())

  function use(value) {
    entered = value
    connect()
  }
</script>

<header class="top">
  <span class="brand">agent-system</span>

  <div class="session">
    <!-- Whether the feed is connected, and where it has read to. A quiet system and
         a broken feed are indistinguishable in a list that is merely empty, so the
         shell says which this is whatever view is open. -->
    <button
      class="feedstate"
      class:live={$feed.connected}
      class:lagged={$feed.lagged}
      aria-expanded={feedOpen}
      on:click={() => (feedOpen = !feedOpen)}
    >
      <i class="pip"></i>
      {$feed.connected ? `live · ${$feed.cursor}` : 'reconnecting'}
      {#if $feed.lagged}· behind{/if}
    </button>

    {#if status}
      {#if status.ok}
        <span class="profile" title={`node ${status.node}`}>
          {status.profile}{status.needs_external_services ? '' : ' · self-contained'}
        </span>
      {:else}
        <span class="bad">unhealthy</span>
      {/if}
    {/if}

    <input
      type="password"
      placeholder="token"
      aria-label="session token"
      bind:value={entered}
      on:change={connect}
    />
  </div>
</header>

<!-- One slot, because a kill switch and a missing session are both true at once
     often enough that two things claiming the same grid row would overlap. -->
<div class="alerts">
{#if needsToken}
  <p class="firstrun">
    <span class="said">
      <strong>Every view here is an authenticated read.</strong> This node runs the
      <code>dev</code> profile, whose tokens are fixed literals it prints at
      start-up — pick the role you want and the session begins. Nothing is hidden by
      role: a control you may not use is still sent, and the service's refusal names
      what it would need.
    </span>
    <span class="tokens">
      {#each DEV_TOKENS as [role, value]}
        <button on:click={() => use(value)}>{role}</button>
      {/each}
    </span>
  </p>
{/if}

<!-- A finished search, said once and in the shell.
     A population that has spent the cost ceiling its config set stops varying:
     every later generation evaluates nothing, and the archive takes no new cell.
     Without this line that state is indistinguishable from a broken loop — the
     feed reads `live`, the generation counter climbs, and Archive is empty. It is
     shell chrome rather than Archive's own banner because it is true of the node,
     and it is what explains Campaigns and Promotions standing still too. -->
{#if status && status.search && status.search.exhausted}
  <p class="finished">
    <strong>The search has spent its budget.</strong>
    This population has spent
    <code>{money(status.search.spent.cost)}</code> of the
    <code>{money(status.search.ceiling.cost)}</code> its config allows, at
    generation {status.search.generation} over {status.search.members} member{status
      .search.members === 1
      ? ''
      : 's'}. No further generation varies anything and the archive takes no new
    cell. Raise <code>[search].budget_cost</code> to continue it. This is the
    configured end of the search, not a fault.
  </p>
{/if}

<!-- Shell chrome, not view content: a kill switch is engaged against the whole
     deployment, not against whatever is on screen. -->
{#if status && status.kill_switches > 0}
  <p class="banner">
    {status.kill_switches} kill switch{status.kill_switches === 1 ? '' : 'es'} engaged.
    Dispatch is stopped in its scope.
  </p>
{/if}
</div>

<nav aria-label="views">
  {#each views as [name, label]}
    <a
      href={`#${name}`}
      class:on={name === current}
      aria-current={name === current ? 'page' : undefined}
      on:click={() => go(name)}>{label}</a
    >
  {/each}
</nav>

<main>
  <!-- A refusal is rendered, never guessed at. -->
  <Refusal error={refusal} act="read /healthz" retry={connect} />
  <svelte:component this={view[2]} />
</main>

{#if feedOpen}
  <aside aria-label="recent events">
    <header>
      <h2>Recent events</h2>
      <button class="close" on:click={() => (feedOpen = false)} aria-label="close">×</button>
    </header>
    {#if $feed.lagged}
      <p class="bad">
        Fell behind the window{$feed.oldest != null ? ` (oldest ${$feed.oldest})` : ''}. What
        came before is the store's to answer, not this feed's.
        <button on:click={acknowledgeLag}>acknowledge</button>
      </p>
    {/if}
    {#if $feed.error}
      <p class="muted">{$feed.error}</p>
    {/if}
    {#if !tail.length}
      <p class="muted">Nothing yet.</p>
    {:else}
      <ul>
        {#each tail as line}
          {#if isBoundary(line)}
            <!-- An explicit boundary, never a silent gap. -->
            <li class="boundary">
              events were evicted here{line.oldest != null ? ` — oldest held ${line.oldest}` : ''}
            </li>
          {:else}
            <li>
              <code>{line.kind}</code>
              <span class="muted">{line.shard}#{line.seq}</span>
            </li>
          {/if}
        {/each}
      </ul>
    {/if}
    <p class="muted small">
      The newest of the last {WINDOW} events — a window, not the history; Audit holds
      the rest. A <code>no_sample</code> run shows content-free fields only, for every
      role including admin, because the payload does not exist.
    </p>
  </aside>
{/if}

<style>
  /* The shell: a header, a nav rail, the view, and the feed as a drawer.
   *
   * The feed used to be a permanent 20rem column holding twelve lines, which spent a
   * fifth of a dense screen on the smallest surface in the product and squeezed
   * every view that needed width. It is a drawer now, opened from the indicator that
   * is always visible — the indicator is what an operator actually needs at rest,
   * and the lines are what they want when something moved. */
  /* The grid goes on the mount target, not on `body`: Svelte renders the whole app
     inside `#app`, so a grid on `body` lays out that one wrapper and every column
     after the first is empty while the app is crushed into the first. */
  :global(#app) {
    display: grid;
    grid-template-columns: 196px minmax(0, 1fr);
    /* Three rows, and every child is placed explicitly: the banner row collapses to
       nothing when no switch is engaged, and auto-placement would otherwise slide
       the rail and the view up into it. */
    grid-template-rows: 52px auto minmax(0, 1fr);
    min-height: 100vh;
  }
  :global(table) {
    border-collapse: collapse;
    width: 100%;
  }
  :global(th),
  :global(td) {
    border-bottom: 1px solid var(--line);
    padding: var(--s2) var(--s3);
    text-align: left;
    vertical-align: top;
  }
  :global(th) {
    font-weight: 500;
    font-size: var(--t-xs);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-3);
  }
  :global(button) {
    font: inherit;
    font-variant-numeric: tabular-nums;
    padding: var(--s1) var(--s3);
    border: 1px solid var(--line);
    border-radius: var(--radius-sm);
    background: var(--surface-2);
    color: inherit;
    cursor: pointer;
    transition: background 120ms var(--ease), border-color 120ms var(--ease);
  }
  :global(button:hover:not(:disabled)) {
    border-color: var(--line-strong);
    background: var(--surface);
  }
  :global(button:disabled) {
    opacity: 0.45;
    cursor: default;
  }
  :global(input),
  :global(select) {
    font: inherit;
    padding: var(--s1) var(--s2);
    border: 1px solid var(--line);
    border-radius: var(--radius-sm);
    background: var(--surface-2);
    color: inherit;
  }
  :global(.muted) {
    color: var(--fg-3);
  }

  .top {
    grid-column: 1 / -1;
    grid-row: 1;
    display: flex;
    align-items: center;
    gap: var(--s4);
    padding: 0 var(--s4);
    background: var(--surface);
    border-bottom: 1px solid var(--line);
  }
  .brand {
    font-weight: 600;
    letter-spacing: -0.01em;
    white-space: nowrap;
  }
  .session {
    margin-left: auto;
    display: flex;
    align-items: center;
    gap: var(--s3);
    font-size: var(--t-sm);
  }
  .profile {
    color: var(--fg-3);
  }
  .bad {
    color: var(--bad);
  }
  .feedstate {
    display: flex;
    align-items: center;
    gap: var(--s2);
    font-size: var(--t-sm);
    color: var(--fg-3);
    background: transparent;
    border-color: transparent;
  }
  .feedstate .pip {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--fg-3);
    flex: none;
  }
  .feedstate.live {
    color: var(--fg-2);
  }
  .feedstate.live .pip {
    background: var(--ok);
  }
  .feedstate.lagged {
    color: var(--warn);
  }
  .feedstate.lagged .pip {
    background: var(--warn);
  }

  nav {
    grid-row: 3;
    background: var(--surface);
    border-right: 1px solid var(--line);
    padding: var(--s3) var(--s2);
    display: flex;
    flex-direction: column;
    gap: 1px;
  }
  nav a {
    display: block;
    padding: var(--s2) var(--s3);
    border-radius: var(--radius-sm);
    color: var(--fg-2);
    text-decoration: none;
    font-size: var(--t-base);
  }
  nav a:hover {
    background: var(--surface-2);
    color: var(--fg);
  }
  nav a.on {
    background: var(--accent-dim);
    color: var(--fg);
    font-weight: 500;
  }

  main {
    grid-row: 3;
    grid-column: 2;
    padding: var(--s5);
    min-width: 0;
  }

  /* Shares the banner's row: a kill switch and a missing session are both things
     the shell says before the view says anything. */
  .alerts {
    grid-column: 1 / -1;
    grid-row: 2;
  }
  .firstrun {
    margin: 0;
    padding: var(--s3) var(--s4);
    border-bottom: 1px solid var(--line);
    background: var(--accent-dim);
    display: flex;
    align-items: center;
    gap: var(--s3);
    flex-wrap: wrap;
  }
  .said {
    flex: 1 1 42ch;
    min-width: 0;
  }
  .firstrun strong {
    font-weight: 600;
  }
  .tokens {
    display: flex;
    gap: var(--s2);
    margin-left: auto;
  }
  .tokens button {
    font-variant-numeric: tabular-nums;
  }

  /* Not `.banner`: a kill switch is a fault and this is a finished job. Drawing
     it in the refusal colour would make a configured end of the search read as
     something to page someone about. */
  .finished {
    margin: 0;
    padding: var(--s3) var(--s4);
    border-bottom: 1px solid var(--line);
    background: var(--surface-2);
    color: var(--fg-2);
  }
  .finished strong {
    color: var(--fg);
    font-weight: 600;
  }

  .banner {
    margin: 0;
    border-radius: 0;
    border-width: 0 0 1px 0;
    padding: var(--s3) var(--s4);
    border: 1px solid var(--bad);
    background: var(--bad-dim);
    color: var(--fg);
    border-radius: var(--radius-sm);
  }

  aside {
    position: fixed;
    inset: 52px 0 0 auto;
    width: 22rem;
    background: var(--surface);
    border-left: 1px solid var(--line);
    box-shadow: var(--shadow);
    padding: var(--s4);
    overflow-y: auto;
    animation: slide 160ms var(--ease);
  }
  @keyframes slide {
    from {
      transform: translateX(8px);
      opacity: 0;
    }
  }
  aside header {
    display: flex;
    align-items: center;
    gap: var(--s2);
    margin-bottom: var(--s3);
  }
  aside .close {
    margin-left: auto;
    border-color: transparent;
    background: transparent;
    font-size: var(--t-md);
    line-height: 1;
    padding: 0 var(--s2);
  }
  aside ul {
    list-style: none;
    padding: 0;
    margin: 0 0 var(--s4);
  }
  aside li {
    padding: var(--s1) 0;
    border-bottom: 1px solid var(--line);
    display: flex;
    gap: var(--s2);
    font-size: var(--t-sm);
  }
  aside li .muted {
    margin-left: auto;
  }
  .boundary {
    color: var(--warn);
    font-style: italic;
  }
  .small {
    font-size: var(--t-xs);
    line-height: 1.5;
  }
</style>
