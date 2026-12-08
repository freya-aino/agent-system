<script>
  // The shell: a token, the route table, and the live feed indicator.
  //
  // Deliberately plain. Every number on these pages is the service's, every
  // permission decision is the service's, and the UI's whole job is to show the
  // trade-offs the system is making without flattening them into a score.
  //
  // **The route comes from `lib/router.js` and nowhere else.** This used to slice
  // the hash and look the result up in a seven-entry list, which meant no URL with
  // a parameter or a query reached anything: `#/promotions/<id>`, `#/units/<hash>`
  // and `#/audit?kind=approved` all fell through the `?? views[0]` and rendered
  // Archive. For an operations team whose saved query *is* the URL — there is no
  // saved-query storage — that silently showed the reader a different page from the
  // one the sender was looking at. The table's 15 routes, its `:param` segments and
  // its deliberate `name: 'unknown'` are the whole of that feature.
  //
  // The feed is read once, here, as a store (`lib/stores/feed.js`). One reader for
  // the page: a second would hold a second cursor, and "am I seeing events at all"
  // would have two answers.
  import Archive from './views/Archive.svelte'
  import Audit from './views/Audit.svelte'
  import Campaigns from './views/Campaigns.svelte'
  import Overview from './views/Overview.svelte'
  import Swarms from './views/Swarms.svelte'
  import Promotions from './views/Promotions.svelte'
  import PromotionDetail from './views/PromotionDetail.svelte'
  import Lineage from './views/Lineage.svelte'
  import Unit from './views/Unit.svelte'
  import Allocation from './views/Allocation.svelte'
  import Capacity from './views/Capacity.svelte'
  import Experiments from './views/Experiments.svelte'
  import Budgets from './views/Budgets.svelte'
  import Safety from './views/Safety.svelte'
  import Unrouted from './views/Unrouted.svelte'
  import Refusal from './lib/components/Refusal.svelte'
  import { href, route } from './lib/router.js'
  import { announceSession, health, money, setToken, token } from './lib/api.js'
  import { feed, start, stopFeed } from './lib/stores/feed.js'

  // Which component answers which route name. The names are the router table's, not
  // this file's: a name here that the table does not carry would be a view nothing
  // can reach.
  //
  // Experiments, Budgets and Safety were one page — `Operations` — which answered
  // three of these names at once. The three questions belong to three readers at
  // three moments: what is running and what will it cost, where is the money going,
  // and what is stopped. They shared a page because there was nowhere else to put
  // them, and splitting them was the last of the port off `Fetch.svelte`, which is
  // now deleted because nothing imports it.
  const VIEWS = {
    overview: Overview,
    members: Swarms,
    archive: Archive,
    campaigns: Campaigns,
    promotions: Promotions,
    // The first act's own page. `promotions` is triage; this is where approve and
    // reject live, because the evidence they require is on `GET /promotions/{id}`
    // and not on the queue.
    promotion: PromotionDetail,
    lineage: Lineage,
    unit: Unit,
    allocation: Allocation,
    capacity: Capacity,
    experiments: Experiments,
    budgets: Budgets,
    safety: Safety,
    audit: Audit,
  }

  // The rail, in the inventory's order. `names` is every route the entry is the
  // current one for, so a deep link into a parameterised route still marks its
  // section — `#/promotions/<id>` is Promotions.
  //
  // An entry whose routes have no view is listed and **marked**, not hidden: a rail
  // that silently omitted one would make "this interface has no view for that"
  // indistinguishable from "I cannot find it". Campaigns and Audit carried that
  // marker and no longer do, because they are built; the three routes still marked
  // are promotion detail, lineage and unit.
  const RAIL = [
    { to: '/', names: ['overview'], label: 'Overview' },
    { to: '/members', names: ['members'], label: 'Live members' },
    { to: '/archive', names: ['archive'], label: 'Archive' },
    { to: '/campaigns', names: ['campaigns'], label: 'Campaigns' },
    { to: '/promotions', names: ['promotions', 'promotion'], label: 'Promotions' },
    { to: '/allocation', names: ['allocation'], label: 'Allocation' },
    { to: '/capacity', names: ['capacity'], label: 'Capacity' },
    { to: '/experiments', names: ['experiments'], label: 'Experiments' },
    { to: '/budgets', names: ['budgets'], label: 'Budgets' },
    { to: '/safety', names: ['safety'], label: 'Safety' },
    { to: '/audit', names: ['audit'], label: 'Audit' },
  ]

  /** The rail entries that lead somewhere, for the way back out of a bad link. */
  const BUILT = RAIL.filter((entry) => entry.names.some((name) => VIEWS[name]))

  let entered = token()
  /** @type {any} */
  let status = null
  /** @type {any} */
  let refusal = null

  // A matched route with no view and an unmatched path are different news, and
  // `Unrouted` says which. Neither redirects: landing on a page that answers a
  // different question reads as an answer (rule 7 is about reaching the view that
  // explains a thing, not about always reaching *a* view).
  $: view = VIEWS[$route.name] ?? null
  /** @type {'unknown' | 'unbuilt'} */
  let unroutedReason = 'unknown'
  $: unroutedReason = $route.name === 'unknown' ? 'unknown' : 'unbuilt'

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
    // Only while the node says it is still starting; `pollWhileStarting` is a no-op
    // on a node that has finished, so a started node is read exactly as often as
    // before (once).
    pollWhileStarting()
    // Every panel on screen was answered for the previous caller — usually
    // refused. Tell the resources, or a token that worked looks like one that
    // did not.
    if (changed) announceSession()
  }

  connect()

  // Re-read `/healthz` while the node says it is still starting.
  //
  // The shell reads health once, on connect, which is right for everything else on
  // it: a profile and a node name do not change under a running process. A start-up
  // phase does — it is a fold with a progress figure and it ends — so a banner read
  // once would sit there with a stale fraction and then never clear. The poll exists
  // only while there is a phase to report and stops the moment there is not, so a
  // node that has finished starting is read exactly as often as before (once).
  const STARTUP_POLL_MS = 2000
  let polling = null
  $: startup = status && status.startup ? status.startup : null

  // A chain of timeouts rather than an interval in a reactive block: the poll writes
  // `status` and the banner reads it, so a `$:` block that did both would be a
  // cyclical dependency — which is what Svelte says, and it is right. It also means
  // the next read is scheduled only after the previous one has answered, so a node
  // whose `/healthz` is slow is polled less rather than queued against itself.
  function pollWhileStarting() {
    clearTimeout(polling)
    polling = null
    if (!status || !status.startup) return
    polling = setTimeout(async () => {
      try {
        status = await health()
      } catch {
        // Not reported here. `/healthz` is also what `connect` reads and its
        // refusal is already rendered below; a poll that overwrote that with its
        // own error would replace the account of what is wrong with the account of
        // the last retry. The next tick either answers or this banner stops moving,
        // which is the honest signal.
      }
      pollWhileStarting()
    }, STARTUP_POLL_MS)
  }

  if (typeof window !== 'undefined') {
    window.addEventListener('beforeunload', () => {
      stopFeed()
      clearTimeout(polling)
    })
    // No `hashchange` listener here: the `route` store owns that subscription, and a
    // second one would be a second answer to what the URL currently is.
  }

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
         shell says which this is whatever view is open.
         An anchor and not a button: it leads to Audit, which is where the lines
         live now, and middle-click and copy-link are how an operator moves around a
         surface they watch all day. -->
    <a
      class="feedstate"
      class:live={$feed.connected}
      class:lagged={$feed.lagged}
      href={href('/audit')}
      title="the events themselves, filterable, in Audit"
    >
      <i class="pip"></i>
      {$feed.connected ? `live · ${$feed.cursor}` : 'reconnecting'}
      {#if $feed.lagged}· behind{/if}
    </a>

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

<!-- A node that is serving before it has finished starting, said once and in the
     shell.
     S1 binds its port as soon as the store is open and the dashboard projections are
     folded, and goes on building the search after that — the archive replay is a
     store read per record the log named, which is minutes on a shard with a thousand
     archive commits. Before the bind moved, that was the window in which this page
     could not load at all: not a refusal, an empty TCP reply. So the page loads, and
     this is the sentence that makes the empty panels behind it readable. Shell chrome
     rather than each view's own banner, for the same reason as the finished-search
     line: it is true of the node, and it explains Archive, Promotions and Campaigns
     standing still at once. -->
{#if startup}
  <p class="starting">
    <strong>This node is still starting.</strong>
    {startup.said}
    {#if startup.archive_named}
      <!-- A fraction with both its terms, never a spinner: rule 1, and the reason
           the original symptom was unreadable was that nothing said whether it was
           making progress. -->
      <progress value={startup.archive_resolved ?? 0} max={startup.archive_named}
      ></progress>
    {/if}
    {#if startup.waiting && startup.waiting.length}
      <span class="said">
        Waiting on {startup.waiting.join(', ')} — those panels are empty because they
        have not been read yet, not because there is nothing in them.
      </span>
    {/if}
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

<!-- The rail is chrome, so it is plain anchors rather than `Link.svelte` — the
     component carries the accent and the underline a link *in content* wants, which
     is the wrong register for a nav. The hrefs still come from the router's own
     `href()`, so there is one way to build a URL in this application. -->
<nav aria-label="views">
  {#each RAIL as entry}
    {@const on = entry.names.includes($route.name)}
    {@const built = entry.names.some((name) => VIEWS[name])}
    <a
      href={href(entry.to)}
      class:on
      class:unbuilt={!built}
      aria-current={on ? 'page' : undefined}
      title={built ? undefined : 'in the inventory; no view is written yet'}
      >{entry.label}{#if !built}<!-- The marker is `aria-hidden` and not a `::after`
        content string: generated content joins the accessible name, so a dash drawn
        in CSS renamed the link to "Campaigns —" for a screen reader and for every
        by-name lookup. --><i
          class="nv"
          aria-hidden="true">—</i
        >{/if}</a
    >
  {/each}
</nav>

<main>
  <!-- A refusal is rendered, never guessed at. -->
  <Refusal error={refusal} act="read /healthz" retry={connect} />
  {#if view}
    <svelte:component this={view} />
  {:else}
    <Unrouted reason={unroutedReason} destinations={BUILT} />
  {/if}
</main>

<style>
  /* The shell: a header, a nav rail, and the view.
   *
   * The feed was a permanent 20rem column of twelve lines, then a drawer of the
   * same twelve. Neither was the surface an operations team needs: the question
   * "what happened, and who decided" is a filtered query over the whole grammar,
   * which is Audit. What stays here is the indicator — connected, the cursor,
   * `lagged` — because that is what an operator needs at rest, and it is a link to
   * the lines rather than a drawer holding a sample of them. */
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
  /* A link, drawn as status. The state colour is the whole signal, so it carries no
     underline and no accent: the accent means selection and the primary action, and
     an indicator that competed with it would spend that meaning on chrome. */
  .feedstate {
    display: flex;
    align-items: center;
    gap: var(--s2);
    padding: var(--s1) var(--s2);
    border-radius: var(--radius-sm);
    font-size: var(--t-sm);
    color: var(--fg-3);
    text-decoration: none;
  }
  .feedstate:hover,
  .feedstate:focus-visible {
    background: var(--surface-2);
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
  /* In the inventory, not written. Recessed rather than disabled: it is still a
     link, and what it opens says what is missing. Nothing here is greyed out by
     role — this is about a view that does not exist, which is a fact and not a
     permission. */
  nav a.unbuilt {
    color: var(--fg-3);
  }
  nav a.unbuilt .nv {
    float: right;
    font-style: normal;
    color: var(--line-strong);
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
  /* The start-up banner. The same register as `.finished` — a state of the node
   * rather than a fault — and distinguished from it only by being transient, so it
   * borrows that rule's surface rather than introducing a third one. */
  .starting {
    margin: 0;
    padding: var(--s3) var(--s4);
    border-bottom: 1px solid var(--line);
    background: var(--surface-2);
    color: var(--fg-2);
    display: grid;
    gap: var(--s2);
  }
  .starting strong {
    color: var(--fg);
    font-weight: 600;
  }
  .starting progress {
    width: min(28rem, 100%);
  }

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

</style>
