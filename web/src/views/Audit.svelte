<script>
  // What happened; what happened to *this*; who decided?
  //
  // The feed used to be twelve lines in a drawer off the shell's indicator. For an
  // operations team it is a first-class surface over the query grammar the service
  // already has — `kind`, `subject`, `actor`, `experiment`, `seq=from..to`,
  // `ts=from..to`, and repeated `data=<path>:<op>:<value>` — and this is that
  // surface. The indicator stays in the shell, because a quiet system and a broken
  // feed are indistinguishable in a list that is merely empty.
  //
  // **The URL is the saved query.** There is no saved-query storage in this
  // product: an operator pastes `#/audit?kind=approved&ts=1700..1800` into an
  // incident channel and the person who opens it has to see what the sender saw. So
  // every parameter this view filters on is in the hash and nowhere else — there is
  // no filter state in this component that a link does not carry. `href()` drops
  // empties, so a cleared filter leaves the URL rather than sitting in it as
  // `kind=`.
  //
  // **Two sources, one row shape, and the reader always knows which.** The live
  // window is `feed::WINDOW = 1000` events in a ring and says so; `GET
  // /events/history` is C4's own index and carries `head`, the shard's log head,
  // which is the evidence that it is not a window. The service serves the feed's
  // `Line` on both deliberately, so the rows are one table and only the band above
  // them differs.
  //
  // **The live pane reads the one feed store, and filters it here.** That is a
  // decision and it is for the reader: a second reader would hold a second cursor,
  // and "am I seeing events at all" — the only question the indicator answers
  // usefully — would have two answers. The fields compared below are the ones a
  // `Line` carries and are compared the way `feed::matches` compares them. A `data`
  // predicate is **not** approximated against the buffer: it is the store's to
  // evaluate, and this view says so and offers the deep query rather than showing a
  // window filtered by a weaker rule than the one in the URL.
  //
  // **Nothing is silently truncated.** `lagged` is a sticky boundary row until an
  // operator acknowledges it, `oldest` says where the ring now starts, `unhonoured`
  // is the cue for the deep query, and `ignored` names the keys the route did not
  // honour — `since` among them, because it is the window's cursor and is nothing
  // here, and a caller that sent one and got page one back would believe it had
  // paged.
  //
  // Rule 2 holds here as everywhere: a `no_sample` run has no payload, for every
  // role including admin, so these rows carry content-free fields only.
  import Link from '../lib/components/Link.svelte'
  import Projection from '../lib/components/Projection.svelte'
  import Refusal from '../lib/components/Refusal.svelte'
  import { eventsHistory } from '../lib/api/routes.js'
  import { resource } from '../lib/stores/resource.js'
  import { navigate, route } from '../lib/router.js'
  import { acknowledgeLag, feed, isBoundary, WINDOW } from '../lib/stores/feed.js'
  import { short, ts } from '../lib/api/format.js'

  /** The filter keys this view puts in the hash. `data` is repeated and
   *  conjunctive, so it is carried as a list and never collapsed to one value. */
  const FILTERS = ['kind', 'subject', 'actor', 'experiment', 'seq', 'ts']

  // Everything below is derived from `$route.query`. There is deliberately no
  // second copy of the filter in component state: a control bound to local state
  // and a URL updated afterwards are two truths, and the pasted link would carry
  // whichever lost.
  $: query = $route.query
  $: filters = Object.fromEntries(FILTERS.map((key) => [key, query.get(key) ?? '']))
  $: predicates = query.getAll('data')
  $: source = query.get('source') === 'history' ? 'history' : 'window'
  $: order = query.get('order') === 'seq_desc' ? 'seq_desc' : 'seq_asc'
  $: limit = query.get('limit') ?? ''

  /**
   * The hash for this query with one key changed. The whole of "save a query".
   *
   * Built from a `URLSearchParams` rather than through the router's `href()`:
   * `data` is repeated and conjunctive, and `href()` takes a record, which keeps
   * one predicate and drops the rest. The shape it produces is `href()`'s —
   * `#<path>?<search>` with empties dropped — so a link from this view and a link
   * from the rail are still the same kind of link.
   */
  function withParam(key, value) {
    const next = new URLSearchParams(query)
    next.delete(key)
    if (value !== '' && value != null) next.set(key, String(value))
    // A page is a position in one query's answer, so a changed filter starts again
    // rather than continuing from a cursor the previous filter issued.
    if (key !== 'cursor') next.delete('cursor')
    return `#/audit${next.toString() ? `?${next}` : ''}`
  }

  function set(key, value) {
    location.hash = withParam(key, value)
  }

  /** Drop every filter, keeping the source so the pane does not change under the
   *  reader as well. */
  function clear() {
    navigate('/audit', { source: source === 'history' ? 'history' : '' })
  }

  // ---- the deep query ---------------------------------------------------------
  //
  // One resource per query string, because the query *is* the read: a loader that
  // closed over a mutable filter would answer the previous question after a
  // navigation and label it with the new one. `cursor` rides in the hash with the
  // rest, so the page an operator pasted is the page the reader gets.
  /** @type {any} */
  let history = null
  $: history =
    source === 'history'
      ? resource(() => eventsHistory(new URLSearchParams(query)), {
          interest: ['approved', 'rejected', 'kill_switch'],
        })
      : null

  // ---- the live window --------------------------------------------------------

  /** `from..to`, either end optional, rejected rather than half-read — the same
   *  rule the service applies, because a range read as unbounded is a filter the
   *  reader thinks they applied. */
  function parseRange(value) {
    if (!value.includes('..')) return null
    const [from, to] = value.split('..')
    const end = (text) => (text === '' ? null : Number(text))
    const [lo, hi] = [end(from), end(to)]
    if ((lo != null && Number.isNaN(lo)) || (hi != null && Number.isNaN(hi))) return null
    return { lo, hi }
  }

  /** Which filters in the URL this pane cannot answer against the ring's `Line`s. */
  $: unanswerable = [
    ...(predicates.length ? ['data'] : []),
    ...(filters.seq && !parseRange(filters.seq) ? ['seq'] : []),
    ...(filters.ts && !parseRange(filters.ts) ? ['ts'] : []),
  ]

  /** One line against the URL's filter, on the fields a `Line` carries. */
  function matches(line, f) {
    const anyOf = (value, field) =>
      !value || value.split(',').some((wanted) => wanted === field)
    if (!anyOf(f.kind, line.kind)) return false
    if (!anyOf(f.actor, line.actor)) return false
    if (!anyOf(f.subject, line.subject)) return false
    if (f.experiment && (line.data ?? {}).experiment !== f.experiment) return false
    const seq = parseRange(f.seq)
    if (seq && ((seq.lo != null && line.seq < seq.lo) || (seq.hi != null && line.seq > seq.hi)))
      return false
    const when = parseRange(f.ts)
    if (when && ((when.lo != null && line.ts < when.lo) || (when.hi != null && line.ts > when.hi)))
      return false
    return true
  }

  // Boundaries are kept whatever the filter, and whether or not this pane can
  // answer the filter at all: what was missed does not become un-missed by being
  // filtered out, and a gap dropped because the events on either side of it did not
  // match would be the silent truncation this whole surface exists to refuse.
  $: live = $feed.lines.filter(
    (line) => isBoundary(line) || (!unanswerable.length && matches(line, filters)),
  )

  /** The rows on screen, from whichever source the URL names. */
  $: rows =
    source === 'history' ? (($history && $history.data && $history.data.lines) ?? []) : live

  /** The small `data` object an event kind defines, as content-free pairs.
   *
   * Scalars only, and nested values are named rather than dumped: a row that grew
   * with its payload would lose the rhythm this table is read by, and there is no
   * payload to show in any case — production keeps none, for every role. */
  function fields(data) {
    if (!data || typeof data !== 'object') return []
    return Object.entries(data).map(([key, value]) => {
      if (value == null) return { key, value: '—', absent: true }
      if (Array.isArray(value)) return { key, value: `[${value.length}]`, absent: false }
      if (typeof value === 'object') return { key, value: '{…}', absent: false }
      return { key, value: String(value), absent: false }
    })
  }
</script>

<header class="head">
  <h1>Audit</h1>
  <p class="question">
    What happened; what happened to this; who decided? The URL is the saved query —
    there is no saved-query storage, so this link carries every filter below and is
    what you paste into an incident channel. Rows carry kinds, subjects, sequences
    and the small <code>data</code> objects the event kinds define: a
    <code>no_sample</code> run has no payload, for every role including admin,
    because S1 never received one.
  </p>
  <!-- The query itself, on screen and whole. This is the artefact an operator
       copies into an incident channel, so it is shown rather than left for them to
       read out of the address bar — and seeing it is how they know which filters are
       in force when a pasted link arrives with filters they did not set. -->
  <p class="saved">
    saved query <code>#{$route.hash}</code>
  </p>
</header>

<!-- The query. Plain controls, one row, each bound to nothing: every change goes
     through the hash, which is the only place this view's state lives. -->
<form class="query" on:submit|preventDefault>
  <label>
    kind
    <input
      type="text"
      value={filters.kind}
      placeholder="approved,rejected"
      on:change={(event) => set('kind', event.currentTarget.value)}
    />
  </label>
  <label>
    actor
    <input
      type="text"
      value={filters.actor}
      placeholder="human:ada"
      on:change={(event) => set('actor', event.currentTarget.value)}
    />
  </label>
  <label>
    subject
    <input
      type="text"
      value={filters.subject}
      placeholder="sha256:…"
      on:change={(event) => set('subject', event.currentTarget.value)}
    />
  </label>
  <label>
    experiment
    <input
      type="text"
      value={filters.experiment}
      placeholder="exp-000001"
      on:change={(event) => set('experiment', event.currentTarget.value)}
    />
  </label>
  <label>
    seq
    <input
      type="text"
      value={filters.seq}
      placeholder="from..to"
      on:change={(event) => set('seq', event.currentTarget.value)}
    />
  </label>
  <label>
    ts
    <input
      type="text"
      value={filters.ts}
      placeholder="from..to"
      on:change={(event) => set('ts', event.currentTarget.value)}
    />
  </label>
  <label>
    data
    <input
      type="text"
      value={predicates[0] ?? ''}
      placeholder="scope:eq:global"
      on:change={(event) => set('data', event.currentTarget.value)}
    />
  </label>
  <label>
    source
    <select value={source} on:change={(event) => set('source', event.currentTarget.value)}>
      <option value="window">live window</option>
      <option value="history">deep history</option>
    </select>
  </label>
  {#if source === 'history'}
    <label>
      order
      <select value={order} on:change={(event) => set('order', event.currentTarget.value)}>
        <option value="seq_asc">oldest first</option>
        <option value="seq_desc">newest first</option>
      </select>
    </label>
    <label>
      limit
      <input
        type="text"
        value={limit}
        placeholder="100"
        on:change={(event) => set('limit', event.currentTarget.value)}
      />
    </label>
  {/if}
  <button type="button" class="clear" on:click={clear}>clear</button>
</form>

{#if predicates.length > 1}
  <p class="muted small">
    {predicates.length} <code>data</code> predicates are in the URL and all of them
    apply — the service takes them conjunctively. This form edits the first; the rest
    are carried.
  </p>
{/if}

<!-- One section whichever source is in force, because the rows below are one
     table: `/events/history` serves the feed's `Line` deliberately, and the band at
     the top of this section is the only thing that says which source the rows came
     out of. Two sections would be two tables, and a reader would have to learn
     which one they were looking at from its position on the page. -->
<section
  class="pane"
  class:live={source === 'window'}
  class:deep={source === 'history'}
  aria-label={source === 'history' ? 'the deep history' : 'the live window'}
>
  <!-- The sticky boundary, at the head of the rows whichever source is in force.
       Raised by the service's own `lagged` frame and lowered only by an
       acknowledgement: the operator decides when they have seen it, and a flag that
       cleared itself would turn a gap into a list that merely resumed. It is said
       here rather than only in the shell because it is a claim about these rows —
       the deep query is what answers for what the ring dropped, and it is one click
       away. -->
  {#if $feed.lagged}
    <p class="lagged" role="alert">
      <strong
        >Fell behind the window{$feed.oldest != null ? ` (oldest ${$feed.oldest})` : ''}.</strong
      >
      What came before is the store's to answer, not this feed's.
      <Link to="/audit" query={{ ...filters, source: 'history' }} keep={['data']}
        >read it from the log</Link
      >
      <button on:click={acknowledgeLag}>acknowledge</button>
    </p>
  {/if}

  {#if source === 'window'}
    <!-- Said, not implied: this is the ring, and the ring is 1000 events. -->
    <header class="paneline">
      <h2>Live window</h2>
      <span class="muted small">
        the newest of the last {WINDOW} events this node holds · cursor {$feed.cursor}
        {#if $feed.oldest}· oldest held {$feed.oldest}{/if}
        · {$feed.connected ? 'connected' : 'reconnecting'}
      </span>
      <Link to="/audit" query={{ ...filters, source: 'history' }} keep={['data']}
        >the same query over the whole log</Link
      >
    </header>

    {#if $feed.error}
      <!-- The reader's own failure, as the service wrote it: a feed that is not
           being served and a system that is quiet are the same empty list. -->
      <p class="bad">{$feed.error}</p>
    {/if}

    {#if unanswerable.length}
      <p class="none">
        This pane holds the ring's own lines, and
        {unanswerable.map((key) => `\`${key}\``).join(', ')}
        {unanswerable.length === 1 ? 'is' : 'are'} the store's to evaluate — a
        <code>data</code> predicate is matched against C4's indexes and a malformed
        range is refused rather than read as unbounded. Rather than show you a window
        filtered by a weaker rule than the one in this URL, it shows nothing and
        points at the route that answers it:
        <Link to="/audit" query={{ ...filters, source: 'history' }} keep={['data']}
          >the same query over the whole log</Link
        >.
      </p>
    {:else if !rows.length}
      <p class="none">Nothing yet.</p>
    {/if}
  {:else}
    <header class="paneline">
      <h2>Deep history</h2>
      {#if $history && $history.data}
        {@const page = $history.data}
        <span class="muted small">
          shard <code>{page.shard}</code> · log head {page.head ?? '—'} · {page.limit} per page
          · {page.order === 'seq_desc' ? 'newest first' : 'oldest first'}
          — a page of the log, not a window.
        </span>
      {/if}
      <Link to="/audit" query={{ ...filters, source: '' }} keep={['data']}
        >back to the live window</Link
      >
    </header>

    {#if $history}
      {#if $history.status === 'error'}
        <Refusal
          error={$history.error}
          act="read /events/history"
          retry={history.reload}
        />
      {:else if $history.status === 'loading'}
        <p class="muted">Reading the log…</p>
      {:else if $history.data}
        {@const page = $history.data}
        {#if page.unhonoured.length}
          <!-- Named rather than ignored. A filter the route cannot evaluate is not a
               filter that matched everything. -->
          <p class="none">
            {page.unhonoured.join(', ')} — this route did not evaluate{page.unhonoured
              .length === 1
              ? ' it'
              : ' them'}, so the rows below are filtered by less than this URL says.
          </p>
        {/if}
        {#if page.ignored.length}
          <p class="none">
            {#each page.ignored as key, i}<code>{key}</code>{#if i < page.ignored.length - 1}, {/if}{/each}
            — sent and not honoured.
            {#if page.ignored.includes('since')}
              <code>since</code> is the live window's cursor and is nothing here: this
              route pages on the store's own opaque <code>cursor</code>, so a caller
              that sent <code>since</code> and got this page back would believe it had
              paged.
            {/if}
          </p>
        {/if}
        {#if !rows.length}
          <p class="none">
            No event in this shard's log matches. The log head is {page.head ?? '—'}, so
            this is an answer about the whole log and not about a window.
          </p>
        {/if}
      {/if}
      <Projection
        loadedAt={$history.loadedAt}
        stale={$history.stale}
        source="the log, through C4's own indexes"
      />
    {/if}
  {/if}

  {#if rows.length}
  <table class="lines">
    <thead>
      <tr>
        <th class="num">seq</th>
        <th class="num">ts</th>
        <th>kind</th>
        <th>actor</th>
        <th>subject</th>
        <th>data</th>
      </tr>
    </thead>
    <tbody>
      {#each rows as line, i (source === 'history' ? `${line.shard}#${line.seq}` : i)}
        {#if isBoundary(line)}
          <!-- An explicit boundary, in the position where the gap is. Never a
               silent resumption. -->
          <tr class="boundary">
            <td colspan="6">
              events were evicted here{line.oldest != null
                ? ` — oldest held ${line.oldest}`
                : ''}; the store answers for what came before
            </td>
          </tr>
        {:else}
          <tr>
            <td class="num">{line.seq}</td>
            <td class="num">{ts(line.ts)}</td>
            <td>
              <!-- Rule 7: every kind, actor and subject is a link into the query
                   that explains it, which on this surface is this surface. -->
              <a class="facet" href={withParam('kind', line.kind)}><code>{line.kind}</code></a>
            </td>
            <td><a class="facet" href={withParam('actor', line.actor)}>{line.actor}</a></td>
            <td>
              <a class="facet" href={withParam('subject', line.subject)} title={line.subject}
                ><code>{short(line.subject)}</code></a
              >
              <Link to={`/units/${line.subject}`} title="what this hash is">↗</Link>
            </td>
            <td class="data">
              {#each fields(line.data) as field}
                <span class="pair" class:absent={field.absent}
                  ><span class="key">{field.key}</span>{field.value}</span
                >
              {/each}
            </td>
          </tr>
        {/if}
      {/each}
    </tbody>
  </table>

  {#if source === 'history' && $history && $history.data}
    {@const page = $history.data}
    <nav class="paging" aria-label="paging">
      {#if page.cursor != null}
        <!-- The store's own opaque cursor, in the hash with everything else, so a
             pasted link is the page it was pasted from. -->
        <a class="next" href={withParam('cursor', page.cursor)}>next page</a>
      {:else}
        <span class="none">this scan ended — which is not the log ending</span>
      {/if}
      {#if query.get('cursor')}
        <a href={withParam('cursor', '')}>first page</a>
      {/if}
      <span class="muted small">
        {rows.length} row{rows.length === 1 ? '' : 's'} · the shard's log head is {page.head ??
          '—'}
      </span>
    </nav>
  {/if}
  {/if}
</section>

<style>
  .head {
    margin-bottom: var(--s4);
  }
  .question {
    max-width: 92ch;
    margin: var(--s2) 0 0;
    color: var(--fg-3);
    font-size: var(--t-sm);
    line-height: 1.6;
  }
  .saved {
    margin: var(--s2) 0 0;
    font-size: var(--t-xs);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-3);
  }
  .saved code {
    font-size: var(--t-sm);
    letter-spacing: 0;
    text-transform: none;
    color: var(--fg-2);
    word-break: break-all;
  }

  /* The query bar. One line at desk width, wrapping before it ever scrolls: this is
     the control an operator comes back to all day, so it stays where it was. */
  .query {
    display: flex;
    flex-wrap: wrap;
    align-items: flex-end;
    gap: var(--s2) var(--s3);
    padding: var(--s3);
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius-sm);
    margin-bottom: var(--s3);
  }
  .query label {
    display: flex;
    flex-direction: column;
    gap: var(--s1);
    font-size: var(--t-xs);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-3);
  }
  .query input {
    width: 15ch;
    font-variant-numeric: tabular-nums;
  }
  .query input::placeholder {
    color: var(--fg-3);
    opacity: 0.7;
  }
  .query .clear {
    margin-left: auto;
  }

  .lagged {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: var(--s2) var(--s3);
    margin: 0 0 var(--s3);
    padding: var(--s2) var(--s3);
    border: 1px solid var(--warn);
    border-left-width: 3px;
    border-radius: var(--radius-sm);
    background: var(--warn-dim);
    color: var(--fg);
    font-size: var(--t-sm);
  }

  .pane {
    margin-bottom: var(--s3);
  }
  .paneline {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: var(--s2) var(--s3);
    padding-bottom: var(--s2);
    border-bottom: 1px solid var(--line);
  }
  .paneline h2 {
    font-size: var(--t-xs);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-3);
    font-weight: 500;
  }
  .paneline :global(a) {
    margin-left: auto;
    font-size: var(--t-sm);
  }

  /* The table is stared at during an incident, so the rhythm is fixed: one line per
     event, tabular numerals in the two numeric columns, and no cell that grows with
     its contents. */
  .lines {
    font-size: var(--t-sm);
  }
  .lines td,
  .lines th {
    padding: var(--s1) var(--s3);
    white-space: nowrap;
  }
  .num {
    font-variant-numeric: tabular-nums;
    text-align: right;
  }
  .lines tbody tr:hover {
    background: var(--surface-2);
  }
  .facet {
    color: inherit;
    text-decoration: none;
    border-bottom: 1px dashed var(--line-strong);
  }
  .facet:hover,
  .facet:focus-visible {
    border-bottom-color: var(--accent);
  }
  .data {
    white-space: normal;
    max-width: 68ch;
  }
  .pair {
    display: inline-block;
    margin-right: var(--s3);
    font-variant-numeric: tabular-nums;
    font-size: var(--t-xs);
  }
  .pair .key {
    color: var(--fg-3);
    margin-right: var(--s1);
  }
  /* A null inside a `data` object is absent, not zero, and is drawn as the dash the
     formatters use everywhere else. */
  .pair.absent {
    color: var(--fg-3);
    font-style: italic;
  }
  .boundary td {
    color: var(--warn);
    font-style: italic;
    background: var(--warn-dim);
  }

  .paging {
    display: flex;
    align-items: baseline;
    gap: var(--s3);
    margin-top: var(--s3);
    font-size: var(--t-sm);
  }
  .paging a {
    color: var(--accent);
  }

  .none {
    color: var(--fg-3);
    font-style: italic;
    font-size: var(--t-sm);
    line-height: 1.6;
    max-width: 92ch;
    margin: var(--s3) 0;
  }
  .muted {
    color: var(--fg-3);
  }
  .small {
    font-size: var(--t-xs);
  }
  .bad {
    color: var(--bad);
    font-size: var(--t-sm);
  }
</style>
