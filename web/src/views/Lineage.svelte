<script>
  // Where did this come from, and what came of it?
  //
  // The second of `SPEC.md`'s three states of knowledge — *why this object is as it
  // is* — and half of rule 7. Until this view existed every hash in the application
  // was a dead end: `GET /lineages/{root}` was served and `getLineage` was written,
  // and nothing called either, so a candidate on the promotion queue was a
  // ten-character prefix with nothing behind it.
  //
  // `{unit, lineage_root, ancestors, children}`. `ancestors` is the **genealogy**
  // closure upward with `depth: -1` — every parent at every hop, recombination
  // parents included — while `lineage_root` follows index 0 only, which is a
  // different question and the one a lineage is named by. The two are drawn apart
  // for that reason.
  //
  // **`children` is one hop, and this view does not widen it.** `lineage_of` in
  // `crates/s1/src/bin/s1.rs` passes `store.children(zone, &id, 1)`. A deeper tree
  // could come from widening that argument or from walking it here, and both are
  // unbounded: the subtree of an early seed is most of the population, the route
  // has no page size, and a client-side walk is one authenticated request per node
  // from a surface someone leaves open at a desk. So the bound is kept, it is
  // stated as a bound (rule 4), and every child is a link into its own lineage —
  // which is how the tree is walked, one deliberate hop at a time. That is a
  // decision for the operator reading this page, and it would be settled by a
  // paged descendants route rather than by a larger number.
  import { get as read } from 'svelte/store'
  import Link from '../lib/components/Link.svelte'
  import Projection from '../lib/components/Projection.svelte'
  import Refusal from '../lib/components/Refusal.svelte'
  import { getLineage } from '../lib/api/routes.js'
  import { resource } from '../lib/stores/resource.js'
  import { route } from '../lib/router.js'
  import { short } from '../lib/api/format.js'

  /** How deep `GET /lineages/{root}` looks downward. The service's own argument. */
  const CHILD_DEPTH = 1

  // Off the route store, not through `$:`: the resource subscribes during init,
  // before the reactive statements have run.
  let root = read(route).params.root

  const lineage = resource(() => getLineage(root), {
    // A link is written when a generation commits, so a new child is a new edge.
    interest: ['elite_replaced', 'pool_admitted', 'generation'],
    every: 30000,
  })

  $: if ($route.params.root !== root) {
    root = $route.params.root
    lineage.reload()
  }

  // The answer must be the answer for the hash in the URL. `unit` echoes the
  // request, so this is a comparison: a reload in flight leaves the previous
  // genealogy in the store, and drawing it under a new hash would attribute one
  // Unit's ancestry to another.
  $: answered = $lineage.data && $lineage.data.unit === root ? $lineage.data : null

  /** Edges grouped by hop, nearest first. The hop is the distance, and a flat list
      of fifty edges says nothing about which generation they are from. */
  function byHop(edges) {
    const hops = new Map()
    for (const edge of edges ?? []) {
      if (!hops.has(edge.hop)) hops.set(edge.hop, [])
      hops.get(edge.hop).push(edge)
    }
    return [...hops.entries()].sort((a, b) => a[0] - b[0])
  }

  /** `parents[0]` is the lineage parent; a higher index is a recombination parent,
      which is genealogy and not lineage (`crates/store/src/graph.rs`). */
  const isLineage = (edge) => edge.index === 0
</script>

<header class="head">
  <div>
    <h1>Lineage</h1>
    <p class="subject">
      <Link to={`/units/${root}`}><code title={root}>{short(root)}</code></Link>
      <span class="muted">— where it came from, and what came of it</span>
    </p>
  </div>
</header>

{#if $lineage.status === 'error'}
  <Refusal error={$lineage.error} act={`read /lineages/${short(root)}`} retry={lineage.reload} />
{:else if !answered}
  <p class="muted">Reading the genealogy…</p>
{:else}
  {@const data = answered}
  {@const ancestors = byHop(data.ancestors)}
  {@const children = data.children ?? []}

  <Projection
    loadedAt={$lineage.loadedAt}
    stale={$lineage.stale}
    source="C4's genealogy log"
    bounded={`descendants to ${CHILD_DEPTH} hop — the direct children only`}
  />

  <section class="root">
    <dl class="facts">
      <div>
        <dt>this unit</dt>
        <dd>
          <Link to={`/units/${data.unit}`}><code title={data.unit}>{short(data.unit)}</code></Link>
        </dd>
      </div>
      <div>
        <dt>lineage root</dt>
        <dd>
          {#if data.lineage_root === data.unit}
            <span class="none">this unit is the lineage root — it has no lineage parent</span>
          {:else}
            <Link to={`/lineages/${data.lineage_root}`}>
              <code title={data.lineage_root}>{short(data.lineage_root)}</code>
            </Link>
          {/if}
        </dd>
      </div>
      <div>
        <dt>ancestors</dt>
        <dd>
          {#if !ancestors.length}
            <span class="none">none recorded — a seed, or edges nothing has written yet</span>
          {:else}
            {(data.ancestors ?? []).length} edge{(data.ancestors ?? []).length === 1 ? '' : 's'}
            over {ancestors.length} hop{ancestors.length === 1 ? '' : 's'}
          {/if}
        </dd>
      </div>
      <div>
        <dt>direct children</dt>
        <dd>
          {#if !children.length}
            <!-- Absent, not zero: nothing has descended from this Unit *yet*, and a
                 Unit the search has not varied is not a Unit that failed. -->
            <span class="none">none yet — nothing has descended from it</span>
          {:else}
            {children.length}
          {/if}
        </dd>
      </div>
    </dl>
    <p class="said">
      The lineage root is the seed this Unit descends from, following
      <code>parents[0]</code> to the top. It is also this Unit's
      <strong>island</strong> wherever the archive spec assigns
      <code>by_seed_lineage</code>, which is the spec's choice and not something this
      read can confirm — <Link to="/archive">Archive</Link> holds the assignment and
      the cells.
    </p>
  </section>

  <div class="work">
    <section class="up">
      <h2>Upward — the genealogy closure</h2>
      <p class="said">
        Every parent at every hop, breadth-first. An edge at <code>index 0</code> is
        the <strong>lineage</strong> parent; a higher index is a recombination
        parent, which is genealogy and not lineage. Every committed Unit belongs to
        exactly one lineage, which is why only one of these edges per child carries
        the lineage.
      </p>
      {#if !ancestors.length}
        <p class="none">
          No edge upward. Either this is a seed lineage's own root, or the generation
          that produced it wrote its objects and not its links — which the writer
          reports and does not treat as fatal, because the edges can be rebuilt from
          the provenance the events cite.
        </p>
      {:else}
        {#each ancestors as [hop, edges] (hop)}
          <h3>hop {hop} <span class="muted">· {edges.length} edge{edges.length === 1 ? '' : 's'}</span></h3>
          <table>
            <thead>
              <tr><th>parent</th><th>of</th><th>slot</th><th>provenance</th></tr>
            </thead>
            <tbody>
              {#each edges as edge (`${edge.child}/${edge.index}/${edge.parent}`)}
                <tr>
                  <td>
                    <Link to={`/lineages/${edge.parent}`}>
                      <code title={edge.parent}>{short(edge.parent)}</code>
                    </Link>
                  </td>
                  <td>
                    <Link to={`/units/${edge.child}`}>
                      <code title={edge.child}>{short(edge.child)}</code>
                    </Link>
                  </td>
                  <td>
                    {#if isLineage(edge)}
                      <span class="lineage">lineage</span>
                    {:else}
                      <span class="muted">recombination · index {edge.index}</span>
                    {/if}
                  </td>
                  <td>
                    <!-- What produced the edge, by hash. A link, because an operator
                         asking "why is this a parent" is asking about this object. -->
                    <Link to={`/units/${edge.provenance}`}>
                      <code title={edge.provenance}>{short(edge.provenance)}</code>
                    </Link>
                  </td>
                </tr>
              {/each}
            </tbody>
          </table>
        {/each}
      {/if}
    </section>

    <section class="down">
      <h2>Downward — one hop</h2>
      <p class="said">
        The direct children, and only those: the route asks C4 for depth
        {CHILD_DEPTH}. This is a bound and not the subtree — the descendants of an
        early seed are most of the population. Each child links to its own lineage,
        which is how the tree is walked from here.
      </p>
      {#if !children.length}
        <p class="none">
          Nothing descends from this Unit yet. That is an absence of children, not a
          dead lineage: a Unit the search has not varied has not been judged.
        </p>
      {:else}
        <table>
          <thead>
            <tr><th>child</th><th>slot</th><th>provenance</th><th></th></tr>
          </thead>
          <tbody>
            {#each children as edge (`${edge.child}/${edge.index}`)}
              <tr>
                <td>
                  <Link to={`/units/${edge.child}`}>
                    <code title={edge.child}>{short(edge.child)}</code>
                  </Link>
                </td>
                <td>
                  {#if isLineage(edge)}
                    <span class="lineage">lineage</span>
                  {:else}
                    <span class="muted">recombination · index {edge.index}</span>
                  {/if}
                </td>
                <td>
                  <Link to={`/units/${edge.provenance}`}>
                    <code title={edge.provenance}>{short(edge.provenance)}</code>
                  </Link>
                </td>
                <td>
                  <Link to={`/lineages/${edge.child}`}>its own lineage →</Link>
                </td>
              </tr>
            {/each}
          </tbody>
        </table>
      {/if}
    </section>
  </div>
{/if}

<style>
  .head {
    margin-bottom: var(--s3);
  }
  .subject {
    margin: var(--s2) 0 0;
    display: flex;
    align-items: baseline;
    gap: var(--s2);
    font-size: var(--t-sm);
  }

  .root {
    border: 1px solid var(--line);
    border-radius: var(--radius-sm);
    background: var(--surface);
    padding: var(--s4);
    margin-bottom: var(--s5);
  }
  .facts {
    display: flex;
    flex-wrap: wrap;
    gap: var(--s3) var(--s6);
    margin: 0;
  }
  .facts dt {
    font-size: var(--t-xs);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-3);
  }
  .facts dd {
    margin: var(--s1) 0 0;
    font-size: var(--t-sm);
  }

  /* Two columns at desk width: the ancestry is the long list and the children are
     the short one, and reading them side by side is what answers "is this a branch
     the search kept going down". */
  .work {
    display: grid;
    grid-template-columns: minmax(0, 1.4fr) minmax(0, 1fr);
    gap: var(--s5);
    align-items: start;
  }
  @media (max-width: 1100px) {
    .work {
      grid-template-columns: minmax(0, 1fr);
    }
  }

  h2 {
    font-size: var(--t-xs);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-3);
    font-weight: 500;
    margin: 0 0 var(--s2);
  }
  h3 {
    font-size: var(--t-sm);
    font-weight: 500;
    color: var(--fg-2);
    margin: var(--s4) 0 var(--s2);
  }
  .said {
    max-width: 76ch;
    margin: 0 0 var(--s3);
    color: var(--fg-2);
    font-size: var(--t-sm);
    line-height: 1.55;
  }
  .root .said {
    margin: var(--s4) 0 0;
    padding-top: var(--s3);
    border-top: 1px solid var(--line);
    color: var(--fg-3);
  }

  table {
    font-size: var(--t-sm);
  }
  /* The lineage edge, marked: one of a child's parents carries the lineage and the
     rest are recombination, and the whole of `lineage_root` follows that one. */
  .lineage {
    color: var(--accent);
    font-weight: 500;
  }
  .none {
    color: var(--fg-3);
    font-style: italic;
  }
  .muted {
    color: var(--fg-3);
  }
</style>
