<script>
  // What is stopped, by whom, and what is drifting?
  //
  // The third act. **Engaging is an operator's and releasing is an admin's**
  // (`crates/s1/src/auth.rs`): stopping the system is urgent and reversible, and
  // restarting it is a decision. That asymmetry is the whole shape of this page —
  // the engage controls are the primary action and the release control is a
  // deliberate one, and neither is hidden or disabled by role, because the service's
  // refusal names the role it would need and a greyed-out button does not (rule 3).
  //
  // Before this view, only a **global** switch could be engaged from the interface:
  // two buttons, `drain everything` and `stop everything`, against the one scope
  // that stops every shard at once. The service has carried four scopes since the
  // switch was written — global, experiment, lineage and bundle — so an operator who
  // needed to stop one lineage had to stop the node. `SPEC.md` asks for the full
  // picker and for three things on screen *before* the click:
  //
  // - **The scope**, named as what it covers and not merely as a word.
  // - **What is in flight inside that scope right now**: queue depth with
  //   **reserved cost**, because jobs differ by orders of magnitude in spend and
  //   depth alone says nothing about what is about to be spent.
  // - **The engagement history**, so a second switch is not stacked onto a first by
  //   accident. `KillSwitches::engage` is idempotent per scope and returns the
  //   switch already in force rather than stacking, which means a second click is a
  //   no-op — and an operator who did not know that would believe they had changed
  //   something.
  //
  // **What is in flight is derived, and what cannot be derived is absent with its
  // reason.** `/jobs` publishes depth **per shard** and carries no experiment,
  // lineage or bundle dimension, so:
  //
  // - a global scope is the sum across every shard, which is exact;
  // - an experiment or a lineage scope is the depth of the shard(s) its experiments
  //   own, which is an **upper bound** — the shard may hold other experiments — and
  //   is labelled as one rather than presented as the figure;
  // - a bundle scope has no figure at all. A bundle switch revokes a published
  //   bundle in the registry and the queue has no bundle dimension, so what is in
  //   flight inside it is not something this node measures. Absent, with the reason;
  //   never a zero, which would say the scope is empty.
  //
  // The archive surface's direction contract puts the same rule on the state scale:
  // **absence is outside it, never a fourth state colour.** A scope nothing has
  // measured is not a fourth value on red/amber/green, so it is drawn in the
  // recessive surface colour and in italic, as every other absence on this surface
  // is.
  //
  // **`/healthz`'s three standing conditions are on this page because nothing else
  // reports them**: `scrub_violations`, `budget_alerts` and `four_eyes`. They are
  // configuration and counters rather than events, which is why they are read from
  // the health route and not from the feed — and why drift, which *is* an event, is
  // named here as absent from this read and linked to the log that holds it.
  import Link from '../lib/components/Link.svelte'
  import Panel from '../lib/components/Panel.svelte'
  import Refusal from '../lib/components/Refusal.svelte'
  import {
    engageKillSwitch,
    health,
    listExperiments,
    listJobs,
    listKillSwitches,
    releaseKillSwitch,
  } from '../lib/api/routes.js'
  import { resource } from '../lib/stores/resource.js'
  import { dwell, money, ms, short, ts } from '../lib/api/format.js'

  const stops = resource(listKillSwitches, { interest: ['kill_switch'], every: 10000 })
  const node = resource(health, {
    interest: ['kill_switch', 'budget_alert', 'budget_exhausted', 'drift_detected'],
    every: 15000,
  })
  // The two reads that answer "what is in flight inside the scope". Not decoration
  // on a kill-switch page: they are the evidence the act requires, and a picker
  // without them would be a stop button with no idea what it stops.
  const shards = resource(listJobs, {
    interest: ['experiment_outcome', 'infra_failure'],
    every: 10000,
  })
  const runs = resource(listExperiments, {
    interest: ['experiment_outcome', 'kill_switch'],
    every: 10000,
  })

  // The four scopes the service holds (`crates/s1/src/killswitch.rs`: `Scope`), with
  // what each one covers and which field names its subject. Taken from the enum
  // rather than written as a list of words, because a scope this interface invented
  // would be a 400 the operator could not read their way out of.
  const SCOPES = [
    {
      scope: 'global',
      field: null,
      label: 'global',
      covers: 'every shard, every experiment and every lineage on this node',
    },
    {
      scope: 'experiment',
      field: 'id',
      label: 'experiment',
      covers: 'one experiment: its queued work stops and its leases run out',
    },
    {
      scope: 'lineage',
      field: 'root',
      label: 'lineage',
      covers: 'every experiment on one lineage root, including ones not yet submitted',
    },
    {
      scope: 'bundle',
      field: 'bundle',
      label: 'bundle',
      covers:
        'a published bundle, by appending a revocation entry the deployments pull — it reaches no S2 directly',
    },
  ]

  // The two modes, which are two different claims about work already leased.
  const MODES = [
    {
      mode: 'drain',
      label: 'Drain',
      says: 'new dispatch stops; jobs already leased are allowed to finish and settle',
    },
    {
      mode: 'stop',
      label: 'Stop',
      says: 'nothing new dispatches and nothing in this scope is waited for',
    },
  ]

  let scope = 'global'
  let subject = ''
  let mode = 'stop'
  let reason = ''
  /** @type {any} */
  let engaged = null
  /** @type {any} */
  let engageRefused = null

  $: picked = SCOPES.find((s) => s.scope === scope) ?? SCOPES[0]

  /** The engagement already live in the chosen scope, if there is one. */
  $: alreadyLive = ($stops.data ? $stops.data.live : []).find((engagement) => {
    if (engagement.scope.scope !== scope) return false
    if (!picked.field) return true
    return engagement.scope[picked.field] === subject
  })

  /**
   * What is in flight inside the chosen scope: depth and reserved cost.
   *
   * Returns `{ exact, shards, ready, in_flight, reserved_cost }`, or `null` where
   * the scope has no figure on this node — which is the bundle scope, because
   * `/jobs` carries no bundle dimension. `exact` is false where the figure is the
   * shard's and the shard may hold work outside the scope.
   */
  function inFlight(scopeName, subjectValue, shardMap, experiments) {
    const depths = shardMap ?? {}
    const sum = (names, exact) => {
      const held = names.filter((name) => depths[name])
      if (!held.length) return { exact, shards: [], ready: 0, in_flight: 0, reserved_cost: 0 }
      return {
        exact,
        shards: held,
        ready: held.reduce((total, name) => total + depths[name].ready, 0),
        in_flight: held.reduce((total, name) => total + depths[name].in_flight, 0),
        reserved_cost: held.reduce((total, name) => total + depths[name].reserved_cost, 0),
      }
    }
    if (scopeName === 'global') return sum(Object.keys(depths), true)
    if (scopeName === 'bundle') return null
    const all = experiments ?? []
    const mine =
      scopeName === 'experiment'
        ? all.filter((e) => e.id === subjectValue)
        : all.filter((e) => e.lineage_root === subjectValue)
    // The shard is the finest grain `/jobs` publishes, so the figure is the shard's
    // and is an upper bound on the scope's whenever the shard holds anything else.
    const names = [...new Set(mine.map((e) => e.shard))]
    const shared = names.some((name) => all.some((e) => e.shard === name && !mine.includes(e)))
    return sum(names, !shared)
  }

  $: flight = inFlight(
    scope,
    subject,
    $shards.data ? $shards.data.shards : null,
    $runs.data ? $runs.data.experiments : null,
  )

  async function engage() {
    engaged = null
    engageRefused = null
    const body = picked.field ? { scope, [picked.field]: subject } : { scope }
    try {
      engaged = await engageKillSwitch(body, mode, reason)
      stops.reload()
      node.reload()
    } catch (error) {
      engageRefused = error
    }
  }

  /** @type {string | null} */
  let releasing = null
  /** @type {any} */
  let releaseRefused = null
  /** @type {string | null} */
  let released = null

  async function release(id) {
    releasing = id
    released = null
    releaseRefused = null
    try {
      await releaseKillSwitch(id)
      released = id
      stops.reload()
      node.reload()
    } catch (error) {
      releaseRefused = error
    }
  }
</script>

<header class="head">
  <h1>Safety</h1>
  <p class="question">
    What is stopped, by whom, and what is drifting? Engaging a switch is an
    <strong>operator's</strong> act and releasing one is an <strong>admin's</strong>:
    stopping the system is urgent and reversible, and restarting it is a decision.
    Both controls are live whatever role this session holds — the service answers,
    and its refusal names what it would need.
  </p>
</header>

<div class="stack">
  <!-- 1. What is stopped. First, because it is the one state that means the system
       is not doing the thing it exists to do. -->
  <Panel
    title="Engaged now"
    state={$stops}
    act="read /killswitch"
    retry={stops.reload}
    source="the control DB, through /killswitch"
    attention={$stops.data ? $stops.data.live.length > 0 : false}
    let:data
  >
    {#if !data.live.length}
      <p class="figure"><strong>none</strong><span class="cap">engaged</span></p>
      <p class="said">
        Dispatch is running in every scope. A switch is never cleared by a restart —
        the state is in the control DB and mirrored as a <code>kill_switch</code>
        event, and a process that comes back up reads it before it dispatches
        anything — so "none engaged" is a fact about the deployment and not about
        this process.
      </p>
    {:else}
      <p class="figure">
        <strong>{data.live.length}</strong>
        <span class="cap">
          engaged · dispatch is stopped in {data.live.length === 1
            ? 'that scope'
            : 'those scopes'}
        </span>
      </p>
      <ul class="rows">
        {#each data.live as engagement (engagement.id)}
          <li>
            <span class="kind bad">{engagement.scope.scope}</span>
            {#if engagement.scope.id}
              <Link to="/audit" query={{ experiment: engagement.scope.id }}>
                <code>{engagement.scope.id}</code>
              </Link>
            {:else if engagement.scope.root}
              <Link to={`/lineages/${engagement.scope.root}`} title={engagement.scope.root}>
                <code>{short(engagement.scope.root)}</code>
              </Link>
            {:else if engagement.scope.bundle}
              <Link to={`/units/${engagement.scope.bundle}`} title={engagement.scope.bundle}>
                <code>{short(engagement.scope.bundle)}</code>
              </Link>
            {/if}
            <span class="mode">{engagement.mode}</span>
            <span class="muted">
              · <code>{engagement.id}</code> · by {engagement.engaged_by} · engaged
              {ts(engagement.ts)}, {dwell(engagement.ts)} ago
            </span>
            {#if engagement.entry != null}
              <span class="muted small">
                revocation entry {engagement.entry} — each deployment picks it up
                from the feed it already pulls. Nothing was written into S2.
              </span>
            {:else if engagement.scope.scope === 'bundle'}
              <!-- Absent, with its reason: a bundle switch that produced no entry
                   reached no deployment, which is the one thing a reader must not
                   have to infer. -->
              <span class="none">
                no revocation entry — nothing was published for a deployment to pull
              </span>
            {/if}
            <!-- Always show why: the scope says what stopped, the reason code says
                 what has to be resolved before anybody releases it. -->
            <span class="why">{engagement.reason_code || 'no reason was recorded'}</span>
            <span class="release">
              <!-- Live for an operator, and the service refuses it. Rule 3: the
                   refusal names the role, and a disabled button would turn "you are
                   not an admin" into "this cannot be done". -->
              <button
                class="deliberate"
                on:click={() => release(engagement.id)}>Release this switch</button
              >
              <span class="hint">
                release kill switch · needs <strong>admin</strong>. Engaging is urgent
                and reversible; releasing is a decision, and the log records which
                admin made it.
              </span>
            </span>
            {#if releasing === engagement.id}
              {#if releaseRefused}
                <Refusal
                  error={releaseRefused}
                  act={`release ${engagement.id}`}
                  retry={() => release(engagement.id)}
                />
              {:else if released === engagement.id}
                <p class="done small">
                  Released. Dispatch resumes in that scope on the next tick, and the
                  log holds who released it.
                </p>
              {/if}
            {/if}
          </li>
        {/each}
      </ul>
    {/if}
  </Panel>

  <!-- 2. The act, with its scope picker and the three things that must precede the
       click.
       Not a `Panel`, and that is the point: `Panel` renders its body only when its
       one resource loaded, and the stop control must not disappear because `/jobs`
       refused. The evidence block below carries the queue read's own three states
       inline, so a failed read costs the operator the figure and not the switch. -->
  <section class="panel">
    <h2>Engage a switch</h2>
    <div class="form">
      <fieldset>
        <legend>scope</legend>
        {#each SCOPES as option}
          <label class="choice">
            <input type="radio" bind:group={scope} value={option.scope} />
            <span>
              <strong>{option.label}</strong>
              <span class="covers">{option.covers}</span>
            </span>
          </label>
        {/each}
      </fieldset>
      <fieldset>
        <legend>mode</legend>
        {#each MODES as option}
          <label class="choice">
            <input type="radio" bind:group={mode} value={option.mode} />
            <span>
              <strong>{option.label}</strong>
              <span class="covers">{option.says}</span>
            </span>
          </label>
        {/each}
      </fieldset>
      <div class="fields">
        {#if picked.field}
          <!-- The label is a sibling of the control, for the same reason
               Experiments' budget picker's is: a label that wraps a `<select>` takes
               every `<option>` into its own text content, and the control's
               accessible name stops being the word on screen. -->
          <div class="field">
            <label for="ks-subject">{picked.label}</label>
            {#if scope === 'experiment'}
              <select id="ks-subject" bind:value={subject}>
                <option value="">—</option>
                {#each $runs.data ? $runs.data.experiments : [] as experiment}
                  <option value={experiment.id}>
                    {experiment.id} · {experiment.state} · {experiment.shard}
                  </option>
                {/each}
              </select>
            {:else}
              <input
                id="ks-subject"
                bind:value={subject}
                placeholder="sha256:…"
                spellcheck="false"
              />
            {/if}
          </div>
        {:else}
          <p class="none">
            A global switch takes no subject: it is the scope, and it covers
            everything.
          </p>
        {/if}
        <label>
          reason
          <input
            bind:value={reason}
            placeholder="what has to be resolved before this is released"
          />
        </label>
        <p class="why">
          The reason is recorded on the engagement as its <code>reason_code</code> and
          it is what the admin deciding whether to release reads. An engagement with
          no reason is a switch nobody else can act on.
        </p>
      </div>
    </div>

    <!-- The evidence. Three blocks, in the order `SPEC.md` names them. -->
    <dl class="before">
      <div>
        <dt>what this would stop</dt>
        <dd>
          <strong>{picked.label}</strong>
          {#if picked.field && !subject}
            <span class="none">no {picked.label} chosen yet</span>
          {:else if picked.field}
            <code>{subject}</code>
          {/if}
          <span class="muted small">{picked.covers}</span>
        </dd>
      </div>
      <div>
        <dt>in flight inside it</dt>
        <dd>
          {#if $shards.status === 'error'}
            <!-- The queue read's refusal, rendered where its figure would be. The
                 switch above stays live: a read that failed is not a reason to take
                 the stop control away. -->
            <Refusal error={$shards.error} act="read /jobs" retry={shards.reload} />
          {:else if $shards.status === 'loading'}
            <span class="muted">Reading the queue…</span>
          {:else if flight == null}
            <!-- Absent, with its reason, and outside the state scale: a bundle scope
                 is not a third colour on this block, it is a figure this node does
                 not hold.
                 Checked before "no subject yet", because the absence is structural:
                 no bundle has an in-flight figure here, so naming one would not
                 produce the number the other ordering implies is waiting for it. -->
            <span class="none">
              not measured. A bundle switch revokes a published bundle in the
              registry, and <code>/jobs</code> carries no bundle dimension — so what
              is in flight inside this scope is unknown here, which is not a queue of
              nothing.
            </span>
          {:else if picked.field && !subject}
            <span class="none">no {picked.label} chosen yet</span>
          {:else if !flight.shards.length}
            <span class="none">
              no shard holds work for this scope, so there is no depth to report
            </span>
          {:else}
            <span class="mean">{flight.ready} ready</span>
            <span class="muted">· {flight.in_flight} in flight</span>
            <!-- Beside depth, never instead of it. Jobs differ by orders of
                 magnitude in spend, so depth alone says nothing about what is about
                 to be spent. -->
            <strong class="spend">{money(flight.reserved_cost)} reserved</strong>
            <span class="muted small">
              across {flight.shards.map((name) => name).join(', ')}
            </span>
            {#if !flight.exact}
              <!-- An upper bound said as one. `/jobs` publishes depth per shard, and
                   a shard holding other experiments makes this more than the scope's
                   own work. -->
              <span class="warn small">
                an upper bound: <code>/jobs</code> publishes depth per shard, and
                {flight.shards.length === 1 ? 'this shard' : 'these shards'} hold
                experiments outside this scope too
              </span>
            {/if}
          {/if}
        </dd>
      </div>
      <div>
        <dt>already engaged here</dt>
        <dd>
          {#if $stops.status !== 'ok'}
            <span class="none">the switch state has not been read yet</span>
          {:else if !alreadyLive}
            <span class="muted">nothing is engaged in this exact scope</span>
          {:else}
            <!-- The reason this block exists: a second engage of a live scope
                 returns the switch in force rather than stacking a second one, so an
                 operator who clicked would change nothing and believe they had. -->
            <span class="warn">
              <code>{alreadyLive.id}</code> is already live here — {alreadyLive.mode},
              by {alreadyLive.engaged_by}, {dwell(alreadyLive.ts)} ago
            </span>
            <span class="muted small">
              Engaging is idempotent per scope: a second engage returns the switch in
              force rather than stacking one onto it, so this click would change
              nothing. Changing the mode means releasing this one first, which needs
              an admin.
            </span>
          {/if}
        </dd>
      </div>
    </dl>

    <div class="act">
      <!-- The primary action on this page, and in the state colour rather than the
           accent: this is the one control in the interface whose effect is that the
           system stops.
           Never disabled, not even while the request is in flight. The idempotency
           key is the mechanism — `api/http.js` holds one key per intent until the
           service answers, so a double click sends the same key twice and is
           answered once — and a disabled button would be a second mechanism that
           hides whether the first works. On the most urgent control in the system,
           a button that stops taking clicks is also the wrong failure. -->
      <button class="danger" on:click={engage}>
        Engage this kill switch
      </button>
      <span class="hint">
        engage kill switch · needs operator. It takes effect on the next dispatch
        check and survives a restart.
      </span>
    </div>

    {#if engageRefused}
      <Refusal error={engageRefused} act={`engage a ${picked.label} kill switch`} retry={engage} />
    {:else if engaged && engaged.engagement}
      <div class="done">
        <p>
          <code>{engaged.engagement.id}</code> is engaged: {engaged.engagement.mode}, scope
          {engaged.engagement.scope.scope}, by {engaged.engagement.engaged_by}.
        </p>
        <p class="muted small">{engaged.delivery}</p>
        {#if !engaged.revocation}
          <!-- Absent, with its reason: only a bundle scope publishes a revocation,
               so the other three stopping nothing in a registry is correct and is
               said rather than left as a missing field. -->
          <p class="none">
            No revocation entry: only a bundle-scoped switch publishes one. This
            scope stops dispatch here and reaches no deployment.
          </p>
        {/if}
      </div>
    {:else if engaged}
      <!-- A 2xx with no engagement on it. The service always sends one, so this is
           said rather than rendered as a success: an operator told "done" about a
           body that named no switch would believe a scope was stopped. -->
      <p class="none">
        The service answered, and the answer carried no engagement. Nothing here can
        say which switch is live; the panel above reads <code>/killswitch</code>.
      </p>
    {/if}
  </section>

  <!-- 3. The history, so a second switch is not stacked onto a first. -->
  <Panel
    title="Engagement history"
    state={$stops}
    act="read /killswitch"
    retry={stops.reload}
    source="the control DB, through /killswitch"
    bounded="the latest engagement per scope, because the control DB is keyed by scope"
    let:data
  >
    {#if !data.history.length}
      <p class="none">
        This node's control DB holds no engagement. Nothing has been stopped here —
        an absence of engagements, not a count of zero stops.
      </p>
    {:else}
      <p class="said">
        <code>KillSwitches</code> is keyed by scope, so this is the
        <strong>latest engagement per scope</strong> and not every engagement ever
        made: re-engaging a scope replaces the row. Every engagement is in the log as
        a <code>kill_switch</code> event —
        <Link to="/audit" query={{ kind: 'kill_switch' }}>the whole history is there</Link>.
      </p>
      <table>
        <thead>
          <tr>
            <th>switch</th>
            <th>scope</th>
            <th>mode</th>
            <th>reason</th>
            <th>engaged</th>
            <th>released</th>
          </tr>
        </thead>
        <tbody>
          {#each data.history.slice().sort((a, b) => b.ts - a.ts) as engagement (engagement.id)}
            <tr class:live={engagement.released_at == null}>
              <td><code>{engagement.id}</code></td>
              <td>
                <span class="kind">{engagement.scope.scope}</span>
                {#if engagement.scope.id}
                  <code>{engagement.scope.id}</code>
                {:else if engagement.scope.root}
                  <code title={engagement.scope.root}>{short(engagement.scope.root)}</code>
                {:else if engagement.scope.bundle}
                  <code title={engagement.scope.bundle}>{short(engagement.scope.bundle)}</code>
                {/if}
              </td>
              <td><span class="mode">{engagement.mode}</span></td>
              <td>
                {#if engagement.reason_code}
                  <span class="why">{engagement.reason_code}</span>
                {:else}
                  <span class="none">none was recorded</span>
                {/if}
              </td>
              <td>
                {engagement.engaged_by}
                <span class="muted small">{ts(engagement.ts)}</span>
              </td>
              <td>
                {#if engagement.released_at == null}
                  <!-- Still live, said as a state and not as a missing field. -->
                  <span class="bad">still engaged · {dwell(engagement.ts)}</span>
                {:else}
                  {engagement.released_by}
                  <span class="muted small">
                    {ts(engagement.released_at)} · held {dwell(
                      engagement.ts,
                      engagement.released_at,
                    )}
                  </span>
                {/if}
              </td>
            </tr>
          {/each}
        </tbody>
      </table>
    {/if}
  </Panel>

  <!-- 4. What is drifting. Three standing conditions nothing else in this interface
       reports, plus the one thing this read does not carry. -->
  <Panel
    title="Standing conditions"
    state={$node}
    act="read /healthz"
    retry={node.reload}
    source="the node, through /healthz"
    attention={$node.data
      ? !$node.data.four_eyes ||
        Object.keys($node.data.scrub_violations ?? {}).length > 0 ||
        ($node.data.budget_alerts ?? []).length > 0
      : false}
    let:data
  >
    {@const violations = Object.entries(data.scrub_violations ?? {})}
    <dl class="conditions">
      <div>
        <dt>scrub violations</dt>
        <dd>
          {#if !violations.length}
            <span class="mean ok">none</span>
            <span class="muted small">
              No field has reached the sink that the scrub rules forbid. Production
              keeps no payloads, so a violation is a field that should not exist
              having been accepted.
            </span>
          {:else}
            <span class="bad mean">{violations.length}</span>
            <ul class="rows tight">
              {#each violations as [field, times]}
                <li><code>{field}</code> <span class="muted">· {times}×</span></li>
              {/each}
            </ul>
            <span class="why">
              A counted violation means the sink saw a field the scrub rules forbid.
              There is no payload view for any role, admin included, so what is
              reported is the field name and the count.
            </span>
          {/if}
        </dd>
      </div>
      <div>
        <dt>budget alerts</dt>
        <dd>
          {#if !(data.budget_alerts ?? []).length}
            <span class="mean ok">none</span>
            <span class="muted small">
              No account has crossed its soft cap. An account with no soft cap cannot
              raise one, which is absence and not quiet.
            </span>
          {:else}
            <span class="warn mean">{data.budget_alerts.length}</span>
            <p class="muted small">
              {#each data.budget_alerts as id, i}<Link to="/budgets" query={{ account: id }}
                  ><code>{id}</code></Link
                >{#if i < data.budget_alerts.length - 1}, {/if}{/each}
            </p>
            <span class="why">
              A soft cap raises an alert and stops nothing. Whether to keep spending
              is on <Link to="/budgets">Budgets</Link>, with the headroom it is
              against.
            </span>
          {/if}
        </dd>
      </div>
      <div>
        <dt>four eyes</dt>
        <dd>
          <span class="mean" class:warn={!data.four_eyes} class:ok={data.four_eyes}>
            {data.four_eyes ? 'on' : 'off'}
          </span>
          {#if data.four_eyes}
            <span class="muted small">
              Self-approval is refused by comparing the decider against the
              proposal's provenance.
            </span>
          {:else}
            <span class="why">
              With four eyes off that comparison is not made: one approver can
              incorporate their own proposal, which is the one thing the queue exists
              to prevent. It is a configuration and not an event, so nothing in the
              feed will report it changing.
            </span>
          {/if}
        </dd>
      </div>
      <div>
        <dt>drift</dt>
        <dd>
          <!-- Absent, with its reason, and not drawn as a fourth state: `/healthz`
               carries `scrub_violations`, `budget_alerts` and `four_eyes` and no
               drift field, so there is no figure here to colour. -->
          <span class="none">not on this read</span>
          <span class="muted small">
            <code>/healthz</code> carries no drift field. C12 detects drift from a
            window of spans and fitness and the service appends
            <code>drift_detected</code>, so the standing answer is the log's:
            <Link to="/audit" query={{ kind: 'drift_detected' }}>every detection</Link>.
          </span>
        </dd>
      </div>
    </dl>
    <p class="said">
      <code>{data.node}</code> · {data.profile} · {data.ok ? 'healthy' : 'unhealthy'} ·
      {data.kill_switches} switch{data.kill_switches === 1 ? '' : 'es'} engaged, which is
      the same count as the panel above and is what the shell's banner reads.
    </p>
  </Panel>
</div>

<style>
  .head {
    margin-bottom: var(--s5);
  }
  .question {
    max-width: 86ch;
    margin: var(--s2) 0 0;
    color: var(--fg-3);
    font-size: var(--t-sm);
  }

  /* One column: every panel is read full width, and the engage panel's evidence
     block is three columns of its own. `.panel` is `Panel.svelte`'s, so the spacing
     between panels is written here, where the arrangement is. */
  .stack {
    display: flex;
    flex-direction: column;
    gap: var(--s4);
  }

  /* The local panel, matching `Panel.svelte`'s frame. This one holds the act and no
     `resource` of its own, so there is no projection line under it — the two reads
     it draws state their own age in their own panels, above and below. */
  .panel {
    display: flex;
    flex-direction: column;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius-sm);
    padding: var(--s4);
    min-width: 0;
  }
  .panel h2 {
    font-size: var(--t-xs);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-3);
    font-weight: 500;
    margin-bottom: var(--s3);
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
    max-width: 86ch;
  }

  .rows {
    list-style: none;
    padding: 0;
    margin: 0 0 var(--s3);
    display: grid;
    gap: var(--s3);
    font-size: var(--t-sm);
  }
  .rows li {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: var(--s1) var(--s2);
    padding-bottom: var(--s3);
    border-bottom: 1px solid var(--line);
  }
  .rows li:last-child {
    border-bottom: 0;
    padding-bottom: 0;
  }
  .rows.tight {
    gap: var(--s1);
    margin: var(--s1) 0;
  }
  .rows.tight li {
    border-bottom: 0;
    padding-bottom: 0;
  }

  .kind,
  .mode {
    font-family: var(--mono);
    font-size: var(--t-xs);
    letter-spacing: 0.04em;
  }
  .kind.bad {
    color: var(--bad);
  }
  .mode {
    padding: 0 var(--s2);
    border: 1px solid var(--line);
    border-radius: 99px;
    color: var(--fg-2);
  }

  .release {
    flex-basis: 100%;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--s3);
    margin-top: var(--s2);
  }
  /* Releasing is a decision, so the control is a plain one rather than the accent:
     the primary action on this page is the one that stops the system. */
  .deliberate {
    border-color: var(--line-strong);
  }

  .form {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: var(--s4);
    margin: 0 0 var(--s4);
  }
  fieldset {
    border: 1px solid var(--line);
    border-radius: var(--radius-sm);
    padding: var(--s3);
    margin: 0;
    display: grid;
    gap: var(--s3);
    /* The options sit at the top of the box rather than spreading to the height of
       the tallest one beside them: four scopes and two modes are two lists, not a
       pair of columns to be justified against each other. */
    align-content: start;
    min-width: 0;
  }
  legend {
    font-size: var(--t-xs);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-3);
    padding: 0 var(--s2);
  }
  .choice {
    display: grid;
    grid-template-columns: auto minmax(0, 1fr);
    gap: var(--s2);
    align-items: start;
    font-size: var(--t-sm);
  }
  .choice strong {
    font-weight: 500;
  }
  /* What the scope covers, under its own name: the picker is the one control whose
     options are not interchangeable, and a bare word for each would be a choice made
     without the fact it turns on. */
  .covers {
    display: block;
    color: var(--fg-3);
    font-size: var(--t-xs);
    line-height: 1.5;
  }
  .fields {
    display: grid;
    gap: var(--s3);
    align-content: start;
    min-width: 0;
  }
  .fields label,
  .fields .field {
    display: flex;
    flex-direction: column;
    gap: var(--s1);
    font-size: var(--t-xs);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-3);
    min-width: 0;
  }
  .fields input,
  .fields select {
    text-transform: none;
    letter-spacing: normal;
    font-size: var(--t-base);
    color: var(--fg);
    min-width: 0;
  }

  .before {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
    gap: var(--s4);
    margin: 0 0 var(--s4);
    padding: var(--s3) 0;
    border-top: 1px solid var(--line);
    border-bottom: 1px solid var(--line);
  }
  .before dt,
  .conditions dt {
    font-size: var(--t-xs);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-3);
  }
  .before dd,
  .conditions dd {
    margin: var(--s2) 0 0;
    font-size: var(--t-sm);
    line-height: 1.5;
  }
  .before dd .muted,
  .before dd .warn,
  .before dd .none,
  .conditions dd .muted,
  .conditions dd .why,
  .conditions dd .none {
    display: block;
    margin-top: var(--s1);
  }
  .spend {
    font-weight: 600;
    font-variant-numeric: tabular-nums;
  }

  .conditions {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: var(--s4);
    margin: 0 0 var(--s4);
  }

  .act {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--s3);
    margin: 0 0 var(--s3);
  }
  .hint {
    color: var(--fg-3);
    font-size: var(--t-xs);
    max-width: 52ch;
    line-height: 1.5;
  }
  /* The one control in this interface whose effect is that the system stops. The
     state colour and not the accent: the accent is selection and the ordinary
     primary action, and spending it here would make stopping look routine. */
  .danger {
    border-color: var(--bad);
    background: var(--bad-dim);
    color: var(--fg);
    font-weight: 500;
  }

  table {
    font-size: var(--t-sm);
  }
  tr.live td {
    background: var(--bad-dim);
  }
  td .muted,
  td .why {
    display: block;
    margin-top: var(--s1);
  }

  /* The cause, in the surface colour: it is the sentence that decides which way to
     act, not a warning in itself. */
  .why {
    color: var(--fg-3);
    font-size: var(--t-xs);
    line-height: 1.5;
    flex-basis: 100%;
  }
  /* Absence, drawn as absence: italic and recessive, outside the state scale
     entirely. A thing nothing measured is not a fourth colour on red/amber/green. */
  .none {
    color: var(--fg-3);
    font-style: italic;
  }
  .mean {
    font-weight: 600;
    font-variant-numeric: tabular-nums;
  }
  .muted {
    color: var(--fg-3);
  }
  .small {
    font-size: var(--t-xs);
    line-height: 1.5;
  }
  .warn {
    color: var(--warn);
  }
  .bad {
    color: var(--bad);
  }
  .ok {
    color: var(--ok);
  }
  .done {
    color: var(--fg-2);
    font-size: var(--t-sm);
  }
  .done p {
    margin: var(--s2) 0 0;
  }
</style>
