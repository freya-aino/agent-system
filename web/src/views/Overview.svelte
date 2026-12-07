<script>
  // What needs me, right now?
  //
  // The landing route, and the only view that reads across the whole service. It is
  // a triage surface, so it answers one question per panel and then hands the
  // reader off: **nothing here mutates anything.** Every panel ends in a link to
  // the view that can act, because a control on a summary is a control used without
  // the evidence the act requires, and the four acts each have a page that shows
  // that evidence.
  //
  // `GET /deployments` already answers full `DeploymentView`s — instances, members,
  // functions and the 240-sample capacity ring. Capacity, Live members and Served
  // surface are therefore three readings of **one** resource, not three polls of
  // the same bytes: the service folds them from one projection and a second request
  // would only buy three different `as of` times for one answer.
  //
  // Not said here: a search that has spent its budget. The shell says it once, in
  // the header, because it is true of the node and it explains Campaigns and
  // Promotions standing still too.
  import Link from '../lib/components/Link.svelte'
  import Panel from '../lib/components/Panel.svelte'
  import {
    health,
    listBudgets,
    listDeployments,
    listJobs,
    listKillSwitches,
    listPromotions,
    getPolicy,
  } from '../lib/api/routes.js'
  import { resource } from '../lib/stores/resource.js'
  import { dwell, money, ms, pct, short, ts } from '../lib/api/format.js'

  // How many capacity samples the read model keeps per deployment
  // (`crates/s1/src/readmodel.rs`: `CAPACITY_WINDOW`). Named here because a figure
  // read off the ring has to say which window it came out of.
  const CAPACITY_WINDOW = 240

  // One resource per read, each with the event kinds that make it out of date. The
  // kinds are the service's own (`crates/s1/src/plugins.rs`, `writer.rs`); a kind
  // this interface invented would never arrive and the panel would be back to
  // polling.
  //
  // `every` is a floor and the weakest of the three invalidations — a mutation this
  // client sent, and an event of a declared kind, both come first. Where a read has
  // no event kind at all it says so rather than claiming one.
  const node = resource(health, {
    interest: ['kill_switch', 'budget_alert', 'budget_exhausted', 'drift_detected'],
    every: 15000,
  })
  const stops = resource(listKillSwitches, { interest: ['kill_switch'], every: 15000 })
  const queue = resource(listPromotions, {
    interest: ['promotion_proposed', 'gate_result', 'approved', 'rejected'],
    every: 15000,
  })
  const spend = resource(listBudgets, {
    interest: ['budget_alert', 'budget_exhausted', 'experiment_outcome'],
    every: 15000,
  })
  const shards = resource(listJobs, {
    interest: ['experiment_outcome', 'infra_failure'],
    every: 10000,
  })
  // No event kind is appended when a policy is issued, so there is nothing to
  // declare an interest in: this one rests on the mutation channel, which hears
  // `PUT /policy` the moment the service answers it, and on the timer for an
  // instance that picked a version up.
  const allocation = resource(getPolicy, { every: 30000 })
  const fleet = resource(listDeployments, {
    interest: ['telemetry_gap', 'cold_start', 'drift_detected'],
    every: 10000,
  })

  /** Sum one field across the shard depths. */
  const across = (shardMap, field) =>
    Object.values(shardMap ?? {}).reduce((total, depth) => total + (depth[field] ?? 0), 0)

  /** Every member of every deployment, with the deployment it serves in. */
  function members(list) {
    return (list ?? []).flatMap((deployment) =>
      (deployment.members ?? []).map((member) => ({ ...member, bundle: deployment.bundle })),
    )
  }

  /**
   * The distribution a member's fitness carries, or null.
   *
   * A member with no `n` is absent and not a zero (rule 6), and a figure without
   * its `n` is not rendered at all (rule 1) — so this answers null rather than a
   * mean whenever the sample count is missing, and the caller draws the absence.
   */
  function figure(member) {
    const first = (member.fitness ?? [])[0]
    const distribution = first && first.distribution
    if (!distribution || distribution.n == null) return null
    return { mean: distribution.mean, n: distribution.n, metric: first.metric }
  }

  /** Gates the change class requires that nothing has run. They are why a verdict
      is inconclusive, so they are counted rather than skipped. */
  const unrun = (proposal) => (proposal.effect ?? []).filter((gate) => gate.result == null).length
</script>

<header class="head">
  <h1>Overview</h1>
  <p class="question">
    What needs me, right now? Every figure below is a fold of the append-only log,
    and every panel hands off to the view that can act on it. Nothing here mutates
    anything.
  </p>
</header>

<div class="tiles">
  <!-- 1. Stopped. First, because it is the one state that means the system is not
       doing the thing it exists to do. -->
  <Panel
    title="Stopped"
    state={$stops}
    act="read /killswitch"
    retry={stops.reload}
    attention={$stops.data ? $stops.data.live.length > 0 : false}
    let:data
  >
    {#if !data.live.length}
      <p class="figure"><strong>none</strong><span class="cap">engaged</span></p>
      <p class="said">
        Dispatch is running in every scope. {data.history.length} engagement{data.history
          .length === 1
          ? ''
          : 's'} in the log before now.
      </p>
    {:else}
      <p class="figure">
        <strong>{data.live.length}</strong><span class="of">/ {data.history.length}</span>
        <span class="cap">engaged, of every engagement the log holds</span>
      </p>
      <ul class="rows">
        {#each data.live as engagement}
          <li>
            <span class="bad">{engagement.scope.scope}</span>
            {#if engagement.scope.bundle}
              <code title={engagement.scope.bundle}>{short(engagement.scope.bundle)}</code>
            {/if}
            <span class="muted"
              >· {engagement.mode} · by {engagement.engaged_by} · {dwell(engagement.ts)} ago</span
            >
            <!-- Always show why: the scope says what stopped, the reason code says
                 what a reader has to resolve before releasing it. -->
            <span class="why">{engagement.reason_code}</span>
          </li>
        {/each}
      </ul>
    {/if}
    <p class="to">
      <Link to="/safety">Safety — the scope, what is in flight inside it, and release</Link>
    </p>
  </Panel>

  <!-- 2. Waiting on a decision. The first of the four acts, and the one with a
       queue that grows while nobody looks at it. -->
  <Panel
    title="Waiting on a decision"
    state={$queue}
    act="read /promotions"
    retry={queue.reload}
    attention={$queue.data ? $queue.data.pending.length > 0 : false}
    let:data
  >
    <p class="figure">
      <strong>{data.pending.length}</strong>
      <span class="cap">
        candidate{data.pending.length === 1 ? '' : 's'} waiting · {data.decided.length} decided
      </span>
    </p>
    {#if !data.pending.length}
      <p class="said">
        Nothing is waiting on a decision. The search keeps running regardless, which
        is why an empty queue is not a stopped system.
      </p>
    {:else}
      <ul class="rows">
        {#each data.pending.slice(0, 4) as proposal}
          {@const missing = unrun(proposal)}
          <li>
            <code title={proposal.candidate}>{short(proposal.candidate)}</code>
            <span class="muted">· {proposal.class}</span>
            {#if missing}
              <!-- Absent, not zero: a gate nothing has run is the reason the verdict
                   is inconclusive, and a count that left it out would read as a
                   proposal that merely failed. -->
              <span class="warn"
                >{missing} of {(proposal.effect ?? []).length} gates have no result</span
              >
            {/if}
            {#if proposal.blocked_by.length}
              <span class="why">blocked by {proposal.blocked_by.join('; ')}</span>
            {/if}
          </li>
        {/each}
      </ul>
      {#if data.pending.length > 4}
        <p class="muted small">
          The four oldest of {data.pending.length}. Promotions holds the rest.
        </p>
      {/if}
    {/if}
    <p class="to">
      <Link to="/promotions">Promotions — every gate, with its <code>n</code>, and who proposed it</Link>
    </p>
  </Panel>

  <!-- 3. Money. The fourth act, read backwards: what has already been spent. -->
  <Panel
    title="Spend"
    state={$spend}
    act="read /budgets"
    retry={spend.reload}
    attention={$spend.data ? $spend.data.alerts.length > 0 : false}
    let:data
  >
    {#if !data.entries.length}
      <!-- An empty ledger, not a zero budget. No run has settled, so there is no
           spend to report — and what caps are in force is not in this read. -->
      <p class="figure"><strong>—</strong><span class="cap">no run has settled</span></p>
      <p class="said">
        The ledger holds nothing, which is an absence of settled runs and not a spend
        of zero. The caps in force are not part of this read.
      </p>
    {:else}
      {@const total = data.entries.reduce((sum, entry) => sum + (entry.spent.cost ?? 0), 0)}
      <p class="figure">
        <strong>{money(total)}</strong>
        <span class="cap">over {data.entries.length} settled run{data.entries.length === 1 ? '' : 's'}</span>
      </p>
    {/if}
    {#if data.alerts.length}
      <p class="warn">
        soft cap crossed: {data.alerts.join(', ')}. The cap is soft, so dispatch
        continues — this is a decision to make, not a stop.
      </p>
    {/if}
    <p class="to"><Link to="/budgets">Budgets — where the money went, and the caps</Link></p>
  </Panel>

  <!-- 4. The queue, with reserved cost beside depth. Depth alone says nothing about
       what is about to be spent: jobs differ by orders of magnitude. -->
  <Panel
    title="Queue"
    state={$shards}
    act="read /jobs"
    retry={shards.reload}
    attention={$shards.data ? across($shards.data.shards, 'dead_letter') > 0 : false}
    let:data
  >
    {@const names = Object.keys(data.shards ?? {})}
    {#if !names.length}
      <p class="figure"><strong>—</strong><span class="cap">no shard is registered</span></p>
      <p class="said">
        Nothing enqueues on a node with no search configured, so there is no depth to
        report. That is an absent queue and not an empty one.
      </p>
    {:else}
      {@const dead = across(data.shards, 'dead_letter')}
      <p class="figure">
        <strong>{across(data.shards, 'ready')}</strong>
        <span class="cap">
          ready across {names.length} shard{names.length === 1 ? '' : 's'} ·
          {across(data.shards, 'in_flight')} in flight
        </span>
      </p>
      <dl class="pairs">
        <div>
          <dt>reserved cost</dt>
          <dd>{money(across(data.shards, 'reserved_cost'))}</dd>
        </div>
        <div>
          <dt>oldest ready</dt>
          <dd>
            {ms(
              Math.max(
                ...Object.values(data.shards).map((depth) => depth.oldest_ready_ms ?? 0),
              ),
            )}
          </dd>
        </div>
        <div>
          <dt>dead letter</dt>
          <dd class:bad={dead > 0}>{dead}</dd>
        </div>
      </dl>
      {#if dead > 0}
        <p class="why">
          A dead-lettered job spent its attempts and will not be retried. What it
          reserved is released; what it already burned is not.
        </p>
      {/if}
    {/if}
    <p class="to"><Link to="/experiments">Operations — the queue per shard, and the experiments feeding it</Link></p>
  </Panel>

  <!-- 5, 6, 7. Three readings of the one `/deployments` fold. -->
  <Panel
    title="Capacity"
    state={$fleet}
    act="read /deployments"
    retry={fleet.reload}
    bounded={`the last ${CAPACITY_WINDOW} capacity samples per deployment`}
    attention={$fleet.data
      ? $fleet.data.deployments.some((deployment) => {
          const latest = (deployment.capacity ?? []).at(-1)
          return Boolean(latest && (latest.breaches > 0 || latest.shed > 0))
        })
      : false}
    let:data
  >
    {#if !data.deployments.length}
      <p class="figure"><strong>—</strong><span class="cap">no deployment is reporting</span></p>
      <p class="said">
        Capacity exists only where an instance signs telemetry. With none, there is
        no share and no p99 — absent, not a nothing-shed zero.
      </p>
    {:else}
      <ul class="rows">
        {#each data.deployments as deployment}
          {@const series = deployment.capacity ?? []}
          {@const latest = series.at(-1)}
          <li>
            <code title={deployment.bundle}>{short(deployment.bundle)}</code>
            {#if !latest}
              <span class="none">no capacity report yet</span>
            {:else}
              <span class:bad={latest.observed_p99 > latest.target_p99}>
                p99 {ms(latest.observed_p99)}
              </span>
              <span class="muted">of {ms(latest.target_p99)} target</span>
              <span>internal {pct(latest.internal_share)}</span>
              <!-- The reason, not just the share. A low share because the SLO is
                   tight and a low one because the ceiling is binding call for
                   opposite actions. -->
              <span class="why">because {latest.reason}</span>
              <span class="muted small">
                {series.length} of the last {CAPACITY_WINDOW} samples the read model keeps
              </span>
            {/if}
          </li>
        {/each}
      </ul>
    {/if}
    <p class="to"><Link to="/capacity">Capacity — the series, the target and the controller's reason</Link></p>
  </Panel>

  <Panel
    title="Live members"
    state={$fleet}
    act="read /deployments"
    retry={fleet.reload}
    let:data
  >
    {@const all = members(data.deployments)}
    {#if !all.length}
      <p class="figure"><strong>—</strong><span class="cap">no member is reporting</span></p>
      <p class="said">
        A member exists here once an instance has signed telemetry naming it. None
        has, so there is nobody to report — not a cohort of zero.
      </p>
    {:else}
      {@const front = all.filter((member) => member.exposure === 'front')}
      <p class="figure">
        <strong>{front.length}</strong>
        <span class="cap">
          serving · {all.length - front.length} locked candidate{all.length - front.length === 1
            ? ''
            : 's'} measured on the live system
        </span>
      </p>
      <ul class="rows">
        {#each all.slice(0, 5) as member}
          {@const fitness = figure(member)}
          <li>
            <code title={member.member}>{short(member.member)}</code>
            <span class="muted">· {member.exposure}</span>
            {#if !fitness}
              <!-- No `n`, so no figure. Rule 1 refuses the number outright rather
                   than showing a mean a reader cannot weigh. -->
              <span class="none">no <code>n</code> yet — nothing to compare</span>
            {:else}
              <span class="mean">{fitness.mean.toFixed(3)}</span>
              <span class="n" class:thin={fitness.n < 20}>n={fitness.n}</span>
              {#if fitness.n < 20}
                <span class="warn small">thin</span>
              {/if}
            {/if}
          </li>
        {/each}
      </ul>
      {#if all.length > 5}
        <p class="muted small">Five of {all.length}. Live members holds the rest.</p>
      {/if}
    {/if}
    <p class="to"><Link to="/members">Live members — each one's fitness, with its <code>n</code></Link></p>
  </Panel>

  <Panel
    title="Served surface"
    state={$fleet}
    act="read /deployments"
    retry={fleet.reload}
    let:data
  >
    {@const advertised = (data.deployments ?? []).reduce(
      (total, deployment) => total + (deployment.functions ?? []).length,
      0,
    )}
    {#if !advertised}
      <p class="figure"><strong>—</strong><span class="cap">no function is advertised</span></p>
      <!-- A known gap, named rather than papered over: `Projections::set_surface`
           has no caller outside a test, so this read is empty in every running S1
           whatever the deployment actually serves. -->
      <p class="said">
        <code>Projections::set_surface</code> has no caller outside a test, so no
        running S1 fills this projection. The surface a caller reaches is not zero
        functions; it is unknown from here.
      </p>
    {:else}
      <p class="figure">
        <strong>{advertised}</strong>
        <span class="cap">
          function{advertised === 1 ? '' : 's'} across {data.deployments.length} deployment{data
            .deployments.length === 1
            ? ''
            : 's'}
        </span>
      </p>
    {/if}
    <p class="to"><Link to="/served">Served surface — every function, per protocol, with its schemas</Link></p>
  </Panel>

  <!-- 8. Allocation: the second act, and the only one whose effect is a pull. -->
  <Panel
    title="Allocation"
    state={$allocation}
    act="read /policy"
    retry={allocation.reload}
    attention={$allocation.data && $allocation.data.adoption
      ? $allocation.data.adoption.pending.length > 0
      : false}
    let:data
  >
    {#if !data.in_force}
      <p class="figure"><strong>—</strong><span class="cap">no policy has been issued</span></p>
      <p class="said">
        Nothing has been signed, so the deployments pull nothing. That is an absent
        policy and not one allocating zero.
      </p>
    {:else}
      <p class="figure">
        <strong>v{data.in_force.version}</strong>
        <span class="cap">
          in force · signed by <code title={data.in_force.signature.sig}
            >{data.in_force.signature.key_id}</code
          > · issued {ts(data.in_force.issued_at)}
        </span>
      </p>
      {#if data.adoption && data.adoption.adopted_by.length + data.adoption.pending.length > 0}
        {@const picked = data.adoption.adopted_by.length}
        {@const waiting = data.adoption.pending.length}
        <p class="said">
          {picked} of {picked + waiting} instance{picked + waiting === 1 ? '' : 's'} have
          picked up v{data.adoption.version}.
          {#if waiting}
            <span class="warn"
              >{waiting} still on an older version — S2 pulls, so adoption lag is how
              you learn a policy did not land.</span
            >
          {/if}
        </p>
      {:else}
        <!-- Absent, not zero: no instance has told this node which version it holds,
             which is a different claim from every instance being behind. -->
        <p class="none">
          No instance has reported a version, so adoption is unknown rather than nil.
        </p>
      {/if}
      {#if data.diff && data.diff.length}
        <p class="warn">
          {data.diff.length} change{data.diff.length === 1 ? '' : 's'} drafted against
          what is in force, unsigned.
        </p>
      {/if}
    {/if}
    <p class="to"><Link to="/allocation">Allocation — the diff against what is in force, and who signs</Link></p>
  </Panel>

  <!-- 9. The node itself. Last, because it is the panel that is usually boring, and
       the two things on it that are not — four-eyes off, a scrub violation — are
       both configuration rather than events. -->
  <Panel
    title="This node"
    state={$node}
    act="read /healthz"
    retry={node.reload}
    attention={$node.data
      ? !$node.data.ok ||
        !$node.data.four_eyes ||
        Object.keys($node.data.scrub_violations ?? {}).length > 0
      : false}
    source="the log, through /healthz"
    let:data
  >
    <p class="figure">
      <strong>{data.profile}</strong>
      <span class="cap">
        <code>{data.node}</code>
        · {data.needs_external_services ? 'needs external services' : 'self-contained'}
        · {data.ok ? 'healthy' : 'unhealthy'}
      </span>
    </p>
    <dl class="pairs">
      <div>
        <dt>four eyes</dt>
        <!-- Not a figure to flatten: with four-eyes off, one approver incorporates
             their own proposal, which is the one thing the queue exists to prevent. -->
        <dd class:warn={!data.four_eyes}>{data.four_eyes ? 'on' : 'off'}</dd>
      </div>
      <div><dt>experiments</dt><dd>{data.experiments}</dd></div>
      <div>
        <dt>scrub violations</dt>
        <dd class:bad={Object.keys(data.scrub_violations ?? {}).length > 0}>
          {Object.keys(data.scrub_violations ?? {}).length}
        </dd>
      </div>
    </dl>
    {#if !data.four_eyes}
      <p class="why">
        Self-approval is refused by comparing the decider against the proposal's
        provenance. With four eyes off that comparison is not made.
      </p>
    {/if}
    <p class="to"><Link to="/audit">Audit — who decided, and under what</Link></p>
  </Panel>
</div>

<style>
  .head {
    margin-bottom: var(--s5);
  }
  .question {
    max-width: 78ch;
    margin: var(--s2) 0 0;
    color: var(--fg-3);
    font-size: var(--t-sm);
  }

  /* Three columns, fixed rather than `auto-fill`. Nine panels divide into three
     rows of three; letting the count follow the window left one panel alone on a
     row of four at desk width, which reads as the last one being different. Panels
     are equal weight on purpose — triage is reading all nine, not drilling into one. */
  .tiles {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: var(--s4);
    align-items: stretch;
  }
  @media (max-width: 1100px) {
    .tiles {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
  }
  @media (max-width: 760px) {
    .tiles {
      grid-template-columns: minmax(0, 1fr);
    }
  }

  .figure {
    margin: 0 0 var(--s3);
  }
  .figure strong {
    font-size: var(--t-xl);
    font-weight: 600;
    letter-spacing: -0.02em;
    line-height: 1;
  }
  .figure .of {
    font-size: var(--t-md);
    color: var(--fg-3);
    margin-left: var(--s1);
  }
  .figure .cap {
    display: block;
    font-size: var(--t-xs);
    color: var(--fg-3);
    margin-top: var(--s2);
    line-height: 1.5;
  }

  .said {
    margin: 0 0 var(--s3);
    color: var(--fg-2);
    font-size: var(--t-sm);
    line-height: 1.55;
  }

  .rows {
    list-style: none;
    padding: 0;
    margin: 0 0 var(--s3);
    display: grid;
    gap: var(--s2);
    font-size: var(--t-sm);
  }
  .rows li {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: var(--s1) var(--s2);
    padding-bottom: var(--s2);
    border-bottom: 1px solid var(--line);
  }
  .rows li:last-child {
    border-bottom: 0;
    padding-bottom: 0;
  }

  .pairs {
    display: flex;
    flex-wrap: wrap;
    gap: var(--s5);
    margin: 0 0 var(--s3);
  }
  .pairs dt {
    font-size: var(--t-xs);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-3);
  }
  .pairs dd {
    margin: var(--s1) 0 0;
    font-size: var(--t-md);
    font-weight: 500;
  }

  /* The cause, on its own line and in the surface colour: it is the sentence that
     decides which way to act, not a warning in itself. */
  .why {
    flex-basis: 100%;
    color: var(--fg-3);
    font-size: var(--t-xs);
    line-height: 1.5;
  }

  .mean {
    font-weight: 600;
  }
  .n {
    padding: 0 var(--s2);
    border: 1px solid var(--line);
    border-radius: 99px;
    font-size: var(--t-xs);
    color: var(--fg-3);
  }
  .n.thin {
    color: var(--warn);
    border-color: var(--warn);
  }

  /* Absence, drawn as absence: italic and in the recessive colour, never styled
     like a measured value. */
  .none {
    color: var(--fg-3);
    font-style: italic;
  }
  .muted {
    color: var(--fg-3);
  }
  .small {
    font-size: var(--t-xs);
  }
  .warn {
    color: var(--warn);
  }
  .bad {
    color: var(--bad);
  }

  .to {
    margin: auto 0 0;
    padding-top: var(--s3);
    font-size: var(--t-sm);
  }
</style>
