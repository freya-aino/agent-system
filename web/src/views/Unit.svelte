<script>
  // What *is* this hash?
  //
  // The other half of rule 7, and the end of every hash chain in the application.
  // `GET /units/{hash}` was served and `getUnit` was written and nothing called
  // either, so a ten-character prefix in a gate's evidence column, an archive
  // cell's elite and a live member's id all stopped at the clipboard.
  //
  // **There is no payload view, for any role including admin** (`SPEC.md` rule 2).
  // That is not a permission this reader lacks: live evaluation keeps no data, the
  // envelope is content-free, `samples_ref` is always absent, and production stores
  // no traces. There is nothing to show. A Unit is its structure, its provenance
  // and its hashes, and that is the whole of this page — which is also why it is
  // the surface a reviewer can open from a promotion without thinking about what
  // they are allowed to see.
  //
  // The route answers `{kind, object}`: `unit` or `primitive`. A hash that is in the
  // store and is neither — a Trace, a dataset, a price table — is a `400` naming
  // what it found, which is rendered as the refusal it is rather than as an object
  // of the wrong kind.
  import { get as read } from 'svelte/store'
  import Link from '../lib/components/Link.svelte'
  import Projection from '../lib/components/Projection.svelte'
  import Refusal from '../lib/components/Refusal.svelte'
  import { getUnit } from '../lib/api/routes.js'
  import { resource } from '../lib/stores/resource.js'
  import { route } from '../lib/router.js'
  import { money, ms, short } from '../lib/api/format.js'

  // Off the route store, not through `$:`: the resource subscribes during init.
  let hash = read(route).params.hash

  // No `interest` and no timer. An object in C4 is content-addressed and
  // immutable: the bytes under a hash cannot change, so there is no event that
  // makes this read stale and a poll would re-fetch a byte-identical answer for
  // as long as the tab is open.
  const unit = resource(() => getUnit(hash), { every: 0 })

  $: if ($route.params.hash !== hash) {
    hash = $route.params.hash
    unit.reload()
  }

  // The object echoes the address it was fetched from in `hash`, so this is a
  // comparison: a reload in flight leaves the previous object in the store, and
  // drawing it under a new address would show one Unit's structure as another's.
  $: answered =
    $unit.data && $unit.data.object && $unit.data.object.hash === hash ? $unit.data : null

  /** The limits that are set. An unset limit is absent — there is no ceiling —
      which is the opposite claim from a ceiling of zero. */
  function limits(policy) {
    const named = {
      max_tokens: (v) => v.toLocaleString(),
      max_cost: money,
      max_wall_ms: ms,
      max_hops: String,
      max_loop_iterations: (v) => v.toLocaleString(),
      max_concurrency: String,
      max_fanout: String,
      max_memory_bytes: (v) => `${(v / 1024).toLocaleString()} KiB`,
    }
    return Object.entries(named)
      .filter(([key]) => policy && policy[key] != null)
      .map(([key, render]) => ({ key, value: render(policy[key]) }))
  }

  /** A member slot's unit hash and its mutability, out of either `MemberRef`
      shape: a bare hash everywhere except L3, where the slot carries both. */
  const memberOf = (ref) =>
    typeof ref === 'string' ? { unit: ref, mutability: null } : { unit: ref.unit, mutability: ref.mutability }
</script>

<header class="head">
  <div>
    <h1>Unit</h1>
    <p class="subject">
      <code title={hash}>{short(hash)}</code>
      {#if answered}<span class="chip">{answered.kind}</span>{/if}
    </p>
  </div>
  <p class="back"><Link to={`/lineages/${hash}`}>Lineage — where it came from →</Link></p>
</header>

{#if $unit.status === 'error'}
  <!-- Including the `400` for a hash that is in the store and is not a Unit or a
       Primitive. The service names what it found; this does not translate it. -->
  <Refusal error={$unit.error} act={`read /units/${short(hash)}`} retry={unit.reload} />
{:else if !answered}
  <p class="muted">Reading the object…</p>
{:else}
  {@const kind = answered.kind}
  {@const object = answered.object}

  <Projection
    loadedAt={$unit.loadedAt}
    stale={$unit.stale}
    source="C4's object store, at this hash"
  />

  <p class="rule2">
    <strong>There is no payload here, for any role including admin.</strong>
    Live evaluation keeps no data: the telemetry envelope is content-free,
    <code>samples_ref</code> is always absent and production stores no traces. This
    page is the object's structure, its provenance and its hashes, which is
    everything there is. Nothing is being withheld from this session.
  </p>

  {#if kind === 'unit'}
    <section class="band">
      <dl class="facts">
        <div><dt>level</dt><dd>L{object.level}</dd></div>
        <div><dt>kind</dt><dd><code>{object.kind}</code></dd></div>
        <div><dt>role</dt><dd>{object.role}</dd></div>
        <div>
          <dt>family</dt>
          <dd>
            {#if object.family}{object.family}{:else}<span class="none">none declared</span>{/if}
          </dd>
        </div>
        <div>
          <dt>memory</dt>
          <!-- `MemoryPolicy` is tagged by `kind`, and its content is runtime state
               that is never hashed and never stored. The policy is the fact. -->
          <dd><code>{object.memory ? object.memory.kind : 'absent'}</code></dd>
        </div>
        <div>
          <dt>model</dt>
          <dd>
            {#if object.model}
              <Link to={`/units/${object.model}`}>
                <code title={object.model}>{short(object.model)}</code>
              </Link>
            {:else}
              <span class="none">none — not a model primitive</span>
            {/if}
          </dd>
        </div>
      </dl>
      {#if (object.labels ?? []).length}
        <p class="labels">
          {#each object.labels as label}<span class="chip quiet">{label}</span>{/each}
          <span class="why">Free labels. Not hashed, and they carry no authority.</span>
        </p>
      {/if}
    </section>

    <div class="work">
      <section>
        <h2>Interface</h2>
        <p class="said">
          The ports, each against the schema it validates under. A schema is a hash
          like any other and links to the object behind it.
        </p>
        {#each [['inputs', object.interface && object.interface.inputs], ['outputs', object.interface && object.interface.outputs]] as [label, ports]}
          <h3>{label}</h3>
          {#if !(ports ?? []).length}
            <p class="none">none declared</p>
          {:else}
            <table>
              <thead><tr><th>port</th><th>schema</th></tr></thead>
              <tbody>
                {#each ports as port (port.name)}
                  <tr>
                    <td><code>{port.name}</code></td>
                    <td>
                      <Link to={`/units/${port.schema}`}>
                        <code title={port.schema}>{short(port.schema)}</code>
                      </Link>
                    </td>
                  </tr>
                {/each}
              </tbody>
            </table>
          {/if}
        {/each}

        <h2 class="second">Advertised functions</h2>
        {#if !(object.functions ?? []).length}
          <p class="none">
            none — this Unit advertises nothing callable, which is the normal state
            below L2
          </p>
        {:else}
          <table>
            <thead>
              <tr><th>function</th><th>in</th><th>out</th><th>completes on</th><th>scope</th><th class="num">timeout</th></tr>
            </thead>
            <tbody>
              {#each object.functions as fn (fn.name)}
                <tr>
                  <td>
                    <code>{fn.name}</code>
                    {#if fn.description}<span class="why">{fn.description}</span>{/if}
                  </td>
                  <td><Link to={`/units/${fn.input}`}><code title={fn.input}>{short(fn.input)}</code></Link></td>
                  <td><Link to={`/units/${fn.output}`}><code title={fn.output}>{short(fn.output)}</code></Link></td>
                  <td>{fn.completion}</td>
                  <td>
                    {fn.scope}
                    {#if fn.scope === 'session' && fn.session_ttl_ms != null}
                      <span class="muted">· ttl {ms(fn.session_ttl_ms)}</span>
                    {/if}
                  </td>
                  <td class="num">
                    {#if fn.timeout_ms == null}
                      <span class="none">none</span>
                    {:else}{ms(fn.timeout_ms)}{/if}
                  </td>
                </tr>
              {/each}
            </tbody>
          </table>
        {/if}

        <h2 class="second">Graph</h2>
        {#if !object.graph}
          <p class="none">none — this Unit is not composed of nodes</p>
        {:else}
          {@const graph = object.graph}
          <dl class="facts">
            <div><dt>nodes</dt><dd>{Object.keys(graph.nodes ?? {}).length}</dd></div>
            <div><dt>edges</dt><dd>{(graph.edges ?? []).length}</dd></div>
            <div><dt>channels</dt><dd>{Object.keys(graph.channels ?? {}).length}</dd></div>
            <div><dt>entry</dt><dd>{(graph.entry ?? []).join(', ') || '—'}</dd></div>
            <div><dt>exit</dt><dd>{(graph.exit ?? []).join(', ') || '—'}</dd></div>
          </dl>
          <table>
            <thead><tr><th>node</th><th>slot</th><th>label</th></tr></thead>
            <tbody>
              {#each Object.entries(graph.nodes ?? {}) as [id, node] (id)}
                <tr>
                  <td><code>{id}</code></td>
                  <td><code>{node.slot}</code></td>
                  <td>
                    {#if node.label}{node.label}{:else}
                      <!-- Presentation only and not hashed, so its absence is not a
                           gap in the object. -->
                      <span class="none">none — presentation only, not hashed</span>
                    {/if}
                  </td>
                </tr>
              {/each}
            </tbody>
          </table>
        {/if}
      </section>

      <aside>
        <h2>Members</h2>
        {#if !Object.keys(object.members ?? {}).length}
          <p class="none">none — nothing is bound into this Unit</p>
        {:else}
          <table>
            <thead><tr><th>slot</th><th>unit</th><th>mutability</th></tr></thead>
            <tbody>
              {#each Object.entries(object.members ?? {}) as [slot, ref] (slot)}
                {@const member = memberOf(ref)}
                <tr>
                  <td><code>{slot}</code></td>
                  <td>
                    <Link to={`/units/${member.unit}`}>
                      <code title={member.unit}>{short(member.unit)}</code>
                    </Link>
                  </td>
                  <td>
                    {#if member.mutability}{member.mutability}{:else}
                      <span class="none">not stated at this level</span>
                    {/if}
                  </td>
                </tr>
              {/each}
            </tbody>
          </table>
        {/if}

        <h2 class="second">Connectors</h2>
        {#if !Object.keys(object.connectors ?? {}).length}
          <p class="none">none bound</p>
        {:else}
          <table>
            <thead><tr><th>name</th><th>kind</th><th>version</th></tr></thead>
            <tbody>
              {#each Object.entries(object.connectors ?? {}) as [name, binding] (name)}
                <tr>
                  <td><code>{name}</code></td>
                  <td>{binding.kind}</td>
                  <td>{binding.version}</td>
                </tr>
              {/each}
            </tbody>
          </table>
          <p class="why">Pinned and read-only. There is no writable connector kind.</p>
        {/if}

        <h2 class="second">Limits</h2>
        {#if !limits(object.policy).length}
          <!-- Absent, not zero: a limit that is not set is the absence of a ceiling,
               and a ceiling of zero would admit nothing at all. -->
          <p class="none">
            none set. That is the absence of a ceiling and not a ceiling of zero.
          </p>
        {:else}
          <dl class="facts stack">
            {#each limits(object.policy) as limit (limit.key)}
              <div><dt>{limit.key.replace('max_', 'max ').replace(/_/g, ' ')}</dt><dd>{limit.value}</dd></div>
            {/each}
          </dl>
        {/if}

        <h2 class="second">Metrics and adapters</h2>
        <p class="hashes">
          {#if !(object.metrics ?? []).length && !(object.adapter ?? []).length}
            <span class="none">none declared</span>
          {:else}
            {#each object.metrics ?? [] as metric}
              <Link to={`/units/${metric}`}><code title={metric}>{short(metric)}</code></Link>
            {/each}
            {#each object.adapter ?? [] as code}
              <Link to={`/units/${code}`}><code title={code}>{short(code)}</code></Link>
            {/each}
          {/if}
        </p>
        <p class="why">
          A result is comparable only under the same <code>MetricRef</code>, which is
          why the metric is a hash and not a name.
        </p>
      </aside>
    </div>
  {:else}
    <!-- A primitive. The same three things: structure, provenance, hashes. -->
    <section class="band">
      <dl class="facts">
        <div><dt>kind</dt><dd><code>{object.kind}</code></dd></div>
        <div><dt>name</dt><dd>{object.name} <span class="muted">· hashed, informational</span></dd></div>
        <div><dt>version</dt><dd>{object.version}</dd></div>
        <div>
          <dt>body schema</dt>
          <dd>
            <Link to={`/units/${object.body_schema}`}>
              <code title={object.body_schema}>{short(object.body_schema)}</code>
            </Link>
          </dd>
        </div>
      </dl>
    </section>

    <div class="work">
      <section>
        <h2>Capabilities</h2>
        <p class="said">
          The declared, closed set. The sandbox grants exactly these: there is no
          network, filesystem, clock-write, subprocess or store-write capability to
          grant, so an undeclared one is a validation error rather than an
          unknown-but-allowed grant.
        </p>
        {#if !(object.capabilities ?? []).length}
          <p class="none">none declared — this primitive is granted nothing</p>
        {:else}
          <ul class="caps">
            {#each object.capabilities as cap}
              <li><code>{typeof cap === 'string' ? cap : JSON.stringify(cap)}</code></li>
            {/each}
          </ul>
        {/if}

        <h2 class="second">Body</h2>
        <!-- **A decision, and it is this page's rather than the service's.** The
             route serves `body`: it is the declaration the hash covers, not run
             data, so rule 2 does not reach it. It is not rendered here because a
             free-form object dumped into an operations surface is the payload view
             by shape — an operator reading a prompt's text off a console learns
             nothing they can act on, and the one reader who needs the bytes has the
             hash and the store. The schema above is what makes the body
             interpretable, and it is a link. Settled by whoever wants a reader for
             one primitive kind; not by widening this page. -->
        <p class="none">
          not rendered. The body is the declaration this hash covers — it is not run
          data and nothing is withholding it — and this surface is structure,
          provenance and hashes. Its schema is linked above, and the bytes are in the
          store under this hash.
        </p>
      </section>

      <aside>
        <h2>Depends on</h2>
        {#if !(object.deps ?? []).length}
          <p class="none">nothing — this primitive stands alone</p>
        {:else}
          <p class="hashes">
            {#each object.deps as dep}
              <Link to={`/units/${dep}`}><code title={dep}>{short(dep)}</code></Link>
            {/each}
          </p>
          <p class="why">Other primitives, by hash, never by name.</p>
        {/if}

        {#if (object.labels ?? []).length}
          <h2 class="second">Labels</h2>
          <p class="labels">
            {#each object.labels as label}<span class="chip quiet">{label}</span>{/each}
            <span class="why">Not hashed, and they carry no authority.</span>
          </p>
        {/if}
      </aside>
    </div>
  {/if}

  <p class="hash">
    <span class="muted">this object's address</span>
    <code>{object.hash}</code>
    <span class="why">
      Filled in from the address it was fetched from. An object's identity is not a
      field inside it, because a field holding the hash would have to be inside what
      the hash covers.
    </span>
  </p>
{/if}

<style>
  .head {
    display: flex;
    align-items: flex-start;
    gap: var(--s4);
    margin-bottom: var(--s3);
  }
  .subject {
    margin: var(--s2) 0 0;
    display: flex;
    align-items: baseline;
    gap: var(--s2);
    font-size: var(--t-sm);
  }
  .back {
    margin: 0 0 0 auto;
    font-size: var(--t-sm);
  }
  .chip {
    background: var(--surface-2);
    border: 1px solid var(--line);
    border-radius: 99px;
    padding: 0 var(--s2);
    color: var(--fg-2);
    font-size: var(--t-xs);
  }
  .chip.quiet {
    color: var(--fg-3);
  }

  /* Stated once, at the top, in the surface colour. It is a fact about the system
     and not a warning: drawing it in the refusal colour would make "there is no
     payload" read as "you are not allowed to see the payload", which is the one
     misreading rule 2 exists to prevent. */
  .rule2 {
    max-width: 92ch;
    margin: 0 0 var(--s5);
    padding: var(--s3) var(--s4);
    background: var(--surface-2);
    border-radius: var(--radius-sm);
    color: var(--fg-2);
    font-size: var(--t-sm);
    line-height: 1.55;
  }
  .rule2 strong {
    color: var(--fg);
  }

  .band {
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
  .facts.stack {
    display: grid;
    grid-template-columns: max-content minmax(0, 1fr);
    gap: var(--s2) var(--s3);
  }
  .facts.stack div {
    display: contents;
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
  .facts.stack dd {
    margin: 0;
    font-variant-numeric: tabular-nums;
  }

  .work {
    display: grid;
    grid-template-columns: minmax(0, 1.5fr) minmax(0, 1fr);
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
  h2.second {
    margin-top: var(--s6);
  }
  h3 {
    font-size: var(--t-sm);
    font-weight: 500;
    color: var(--fg-2);
    margin: var(--s3) 0 var(--s2);
  }
  .said {
    max-width: 80ch;
    margin: 0 0 var(--s3);
    color: var(--fg-2);
    font-size: var(--t-sm);
    line-height: 1.55;
  }

  table {
    font-size: var(--t-sm);
  }
  .num {
    text-align: right;
    font-variant-numeric: tabular-nums;
  }
  th.num {
    text-align: right;
  }

  .caps {
    list-style: none;
    padding: 0;
    margin: 0;
    font-size: var(--t-sm);
  }
  .caps li {
    padding: var(--s1) 0;
    border-bottom: 1px solid var(--line);
  }
  .hashes,
  .labels {
    display: flex;
    flex-wrap: wrap;
    gap: var(--s2);
    align-items: baseline;
    margin: 0 0 var(--s2);
    font-size: var(--t-sm);
  }

  .none {
    color: var(--fg-3);
    font-style: italic;
    margin: 0 0 var(--s2);
  }
  .why {
    display: block;
    flex-basis: 100%;
    color: var(--fg-3);
    font-size: var(--t-xs);
    line-height: 1.5;
    margin: var(--s1) 0 0;
  }
  .muted {
    color: var(--fg-3);
  }

  .hash {
    margin: var(--s6) 0 0;
    padding-top: var(--s3);
    border-top: 1px solid var(--line);
    font-size: var(--t-sm);
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: var(--s2);
  }
  .hash code {
    overflow-wrap: anywhere;
  }
</style>
