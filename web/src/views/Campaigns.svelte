<script>
  // What is the meta-optimizer spending, under which method, and is it beating its
  // baseline?
  //
  // A viewer surface: nothing here mutates anything, because a campaign is the
  // writer's to run and not a caller's — `GET /campaigns` is the only verb the
  // service serves on it.
  //
  // Two reads, one question. `GET /campaigns` is a fold of the log plus the
  // `running` snapshot the writer tick publishes; `GET /rl` is the policy that log
  // names. The second is folded in here rather than given a rail entry of its own
  // because the checkpoint is a fact about the campaign's **method**: "is a trained
  // policy in force" is the same question as "is `rl` what this is running under",
  // and two pages would let a reader answer one without the other.
  //
  // Four things on this response exist so this view cannot lie, and each reaches
  // the screen as what it is:
  //
  // - **Every value figure travels with `slices.n`.** A best value over one slice
  //   and one over forty are different claims (rule 1), and `n` here is small
  //   enough that the thin marker is the normal case rather than the exception.
  // - **`last_value`, `best_value`, `baseline` and `last_stop` are absent with a
  //   reason, never `0`** (rule 6). A campaign that has stopped and one the log
  //   holds no stop for are different claims.
  // - **`policy_absent` and `/rl`'s `restored: false` mean no trained policy is in
  //   force**, and `method = "rl"` is refused at start-up for exactly that reason.
  //   Nothing here may let a reader infer that a trained policy exists.
  // - **`unreadable` counts campaign-kind events whose `data` did not decode**, and
  //   it is on screen. A fold that silently skipped records would make the one thing
  //   a dashboard is for — noticing — unreliable.
  import Link from '../lib/components/Link.svelte'
  import Panel from '../lib/components/Panel.svelte'
  import { listCampaigns, rlPolicy } from '../lib/api/routes.js'
  import { resource } from '../lib/stores/resource.js'
  import { money, ms, short, ts } from '../lib/api/format.js'

  // The kinds that move a figure on this page, as `crates/s1/src/campaign.rs` folds
  // them. `generation` is here because a campaign's slices *are* generations: C7's
  // `SliceRun` rides on that kind, which is why the fold tells them apart by the
  // `value` field C6's own generation has not got.
  const fold = resource(listCampaigns, {
    interest: [
      'campaign_started',
      'campaign_stopped',
      'generation',
      'baseline_result',
      'budget_exhausted',
    ],
    every: 15000,
  })
  // The checkpoint, folded from the same log and fetched from the store. Nothing
  // appends this kind in any running deployment — the only emitter is a campaign
  // step whose method is `rl`, which is refused for want of a restored policy — so
  // the interest is declared for the deployment that breaks that cycle rather than
  // for this one.
  const policy = resource(rlPolicy, { interest: ['rl_policy_checkpoint'], every: 30000 })

  /** A method is a word or a hashed method config; the hash gets a link. */
  const hashed = (method) => typeof method === 'string' && method.includes(':')

  /** Below this an `n` is marked, so a reader's confidence tracks the evidence. */
  const THIN = 20
</script>

<header class="head">
  <h1>Campaigns</h1>
  <p class="question">
    What is the meta-optimizer spending, under which method, and is it beating its
    baseline? Every figure here is a fold of the append-only log, every value travels
    with the number of slices it was measured over, and nothing on this page mutates
    anything — a campaign is the writer's to run.
  </p>
</header>

<div class="band">
  <!-- 1. The campaign running now. A snapshot the writer publishes, not a fold:
       the goal is the one fact on this route that only the running campaign has,
       because C7's `campaign_started` has no field for it. -->
  <Panel
    title="Running now"
    state={$fold}
    act="read /campaigns"
    retry={fold.reload}
    source="the log, plus the snapshot the writer tick publishes"
    let:data
  >
    {#if !data.running}
      <!-- A legal state, and said as one. `[search.campaign]` declaring nothing
           means the writer runs C6's selection step directly, which is the shape M4
           fixes; it is not a degraded campaign and not a campaign spending zero. -->
      <p class="figure"><strong>none</strong><span class="cap">no campaign is running</span></p>
      <p class="none">{data.running_absent}</p>
    {:else}
      {@const running = data.running}
      <p class="figure">
        <strong class:hash={hashed(running.method)}>{running.method}</strong>
        <span class="cap">
          the method in force · ceiling {money(running.budget.cost)} · snapshot taken {ts(
            running.as_of,
          )}
        </span>
      </p>
      <p class="said">{running.goal}</p>
      <dl class="pairs">
        <div>
          <dt>campaign</dt>
          <dd><code title={running.id}>{short(running.id)}</code></dd>
        </div>
        <div>
          <dt>meta-optimizer</dt>
          <dd>
            <Link to={`/units/${running.meta_optimizer}`} title={running.meta_optimizer}
              ><code>{short(running.meta_optimizer)}</code></Link
            >
          </dd>
        </div>
        <div>
          <dt>optimizer template</dt>
          <dd>
            <Link
              to={`/units/${running.optimizer_template}`}
              title={running.optimizer_template}><code>{short(running.optimizer_template)}</code
              ></Link
            >
          </dd>
        </div>
        <div>
          <dt>populations</dt>
          <dd>
            {#each running.populations as population}
              <code title={`${population.kind} · L${population.level}`}
                >{population.id}</code
              ><span class="muted">@{population.shard}</span>
            {/each}
          </dd>
        </div>
      </dl>
      <p class="why">
        Stops on a plateau of <code>{running.stop.plateau.metric}</code>: no
        {(running.stop.plateau.min_improvement * 100).toFixed(1)}% relative improvement
        over {running.stop.plateau.window} slices, {running.stop.plateau.consecutive}
        times running{running.stop.confirm_with_real_eval
          ? ', confirmed by a real evaluation'
          : ', unconfirmed by any real evaluation'}. The backstop is
        {money(running.stop.hard.budget.cost)}{running.stop.hard.max_generations != null
          ? ` and ${running.stop.hard.max_generations} generations`
          : ''}.
      </p>
    {/if}
  </Panel>

  <!-- 2. The policy, which is a fact about the method. Both of `/rl`'s refusals are
       on screen: an absent checkpoint is `null` with its reason, and a checkpoint
       whose bytes do not hash to the id that named them is an error — which arrives
       as a refusal and `Panel` renders as one, because a broken deployment shown as
       "nothing trained yet" would be hidden behind a state that resolves itself. -->
  <Panel
    title="Trained policy"
    state={$policy}
    act="read /rl"
    retry={policy.reload}
    source="the log, and the checkpoint object the store holds"
    let:data
  >
    {#if !data.restored}
      <p class="figure">
        <strong>no policy in force</strong>
        <span class="cap">shard <code>{data.shard}</code> · read {ts(data.as_of)}</span>
      </p>
      <p class="none">{data.restored_absent}</p>
    {:else}
      <p class="figure">
        <strong>in force</strong>
        <span class="cap">this node is choosing operators from a restored policy</span>
      </p>
    {/if}

    {#if !data.checkpoint}
      <!-- Absent, not a row of zeroes: a uniform policy served under the name of a
           trained one is the one substitution the start-up refusal depends on not
           happening. -->
      <p class="none sub">{data.checkpoint_absent}</p>
    {:else}
      {@const check = data.checkpoint}
      <dl class="pairs">
        <div>
          <dt>checkpoint</dt>
          <dd><code title={check.id}>{short(check.id)}</code></dd>
        </div>
        <div><dt>version</dt><dd>{check.version}</dd></div>
        <div>
          <dt>operator set</dt>
          <dd><code>{check.operator_version}</code></dd>
        </div>
        <div><dt>arms</dt><dd>{check.arms.length}</dd></div>
        <div>
          <dt>states visited</dt>
          <dd>{check.states.toLocaleString()}</dd>
        </div>
        <div>
          <dt>slices advancing</dt>
          <!-- Each figure beside the count it is out of: this is the sign test's
               input, and the fraction alone would be a bare number. -->
          <dd>
            {check.slices_advancing}<span class="of">/ {check.slices}</span>
            {#if check.slices < THIN}<span class="n thin">n={check.slices}</span>{/if}
          </dd>
        </div>
        <div>
          <dt>campaigns won</dt>
          <dd>
            {check.campaigns_won}<span class="of">/ {check.campaigns}</span>
            {#if check.campaigns < THIN}<span class="n thin">n={check.campaigns}</span>{/if}
          </dd>
        </div>
        <div>
          <dt>adopted</dt>
          <dd class:warn={!check.adopted}>{check.adopted ? 'yes' : 'not yet'}</dd>
        </div>
      </dl>
      <p class="why">
        A checkpoint in the log is not a policy this node runs under: the two are
        separate fields on this response so that the second cannot be inferred from
        the first.
      </p>
    {/if}
  </Panel>
</div>

<!-- 3. The ledger: every campaign this shard's log names, folded from it. -->
<Panel
  title="Every campaign this log names"
  state={$fold}
  act="read /campaigns"
  retry={fold.reload}
  source="the log — rebuilt at start-up, so this is the deployment's history and not this process's"
  let:data
>
  <p class="counts">
    <strong>{data.campaigns.length}</strong>
    <span class="cap">campaign{data.campaigns.length === 1 ? '' : 's'} in this shard's log</span>
    <!-- Shown whatever it is. A fold cannot refuse — it is handed the log — so an
         event of a campaign kind whose `data` did not decode is counted, and a
         campaign whose start it could not read is served with `declared: null`,
         which a reader has to be able to tell from a campaign started on another
         shard. -->
    <span class="unreadable" class:warn={data.unreadable > 0}>
      {data.unreadable} unreadable
    </span>
    <span class="muted small">
      — campaign-kind events whose <code>data</code> did not decode to the contract
      shape. Counted rather than skipped.
    </span>
  </p>

  {#if !data.campaigns.length}
    <p class="empty">
      This shard's log names no campaign. With <code>[search.campaign]</code> absent
      the writer runs generations directly and C7 drives nothing, so an empty ledger
      is a configuration and not a fault.
    </p>
  {:else}
    <table>
      <thead>
        <tr>
          <th>campaign</th>
          <th>method</th>
          <th class="num">slices</th>
          <th class="num">spent</th>
          <th class="num">last value</th>
          <th class="num">best value</th>
          <th>baseline</th>
          <th>last stop</th>
          <th class="num">log span</th>
        </tr>
      </thead>
      <tbody>
        {#each data.campaigns as record (record.id)}
          {@const n = record.slices.n}
          {@const thin = n < THIN}
          <tr>
            <td><code title={record.id}>{short(record.id)}</code></td>
            <td>
              {#if !record.declared}
                <!-- Slices and no start: the log was truncated or the campaign
                     started on another shard, which is a different claim from a
                     campaign that never ran. -->
                <span class="none"
                  >no <code>campaign_started</code> in this shard's log</span
                >
              {:else if hashed(record.declared.method)}
                <Link
                  to={`/units/${record.declared.method}`}
                  title={record.declared.method}><code>{short(record.declared.method)}</code
                  ></Link
                >
              {:else}
                <code>{record.declared.method}</code>
              {/if}
              <span class="muted small">
                · {record.starts} start{record.starts === 1 ? '' : 's'} · {record.stops}
                stop{record.stops === 1 ? '' : 's'}
              </span>
            </td>
            <td class="num">
              {n.toLocaleString()}
              <span class="n" class:thin>n={n}</span>
              <span class="muted small">{record.slices.advancing} advancing</span>
            </td>
            <td class="num">
              {money(record.slices.spent.cost)}
              <span class="muted small">
                {record.slices.spent.runs.toLocaleString()} runs · {record.slices.spent.tokens.toLocaleString()}
                tokens · {ms(record.slices.spent.wall_ms)}
              </span>
              {#if record.declared}
                <span class="muted small">of {money(record.declared.budget.cost)} declared</span>
              {/if}
              {#if record.budget_exhausted}
                <span class="warn small"
                  >exhausted: {money(record.budget_exhausted.spent.cost)} against
                  {money(record.budget_exhausted.budget.cost)}</span
                >
              {/if}
            </td>
            <!-- A value with its `n`, or an absence with its reason. Never `0`,
                 which is a measurement. -->
            <td class="num">
              {#if record.slices.last_value == null}
                <span class="none">no slice carried a value</span>
              {:else}
                <span class="mean">{record.slices.last_value.toFixed(4)}</span>
                <span class="n" class:thin>n={n}</span>
              {/if}
            </td>
            <td class="num">
              {#if record.slices.best_value == null}
                <span class="none">no slice carried a value</span>
              {:else}
                <span class="mean">{record.slices.best_value.toFixed(4)}</span>
                <span class="n" class:thin>n={n}</span>
              {/if}
            </td>
            <td>
              {#if !record.baseline}
                <!-- Where the comparison would be, and why it is not there: nothing
                     appends C7's `baseline_result` yet, so no deployment has the
                     equal-budget comparison this column exists for. The fold
                     carries the field for the change that appends one. -->
                <span class="none"
                  >nothing appends <code>baseline_result</code> yet, so this campaign
                  has no equal-budget comparison — not a tie and not a loss</span
                >
              {:else}
                {@const baseline = record.baseline}
                <span class="mean">{baseline.value.toFixed(4)}</span>
                <span class="n" class:thin={baseline.n_campaigns < THIN}
                  >n={baseline.n_campaigns} campaigns</span
                >
                <span class="muted small">
                  against <code>{baseline.baseline}</code> at {money(baseline.budget.cost)}
                </span>
              {/if}
            </td>
            <td>
              {#if !record.last_stop}
                <span class="none">the log holds no stop for this campaign</span>
              {:else}
                <span class="reason">{record.last_stop.reason}</span>
                {#if record.last_stop.value == null}
                  <span class="none">no value on the stop</span>
                {:else}
                  <span class="mean">{record.last_stop.value.toFixed(4)}</span>
                  <span class="n" class:thin>n={n}</span>
                {/if}
                <!-- A plateau no real evaluation confirmed is a different claim from
                     one that was, so the flag travels with the reason. -->
                <span class="muted small" class:warn={!record.last_stop.confirmed_by_real_eval}>
                  {record.last_stop.confirmed_by_real_eval
                    ? 'confirmed by a real evaluation'
                    : 'not confirmed by a real evaluation'}
                </span>
              {/if}
            </td>
            <td class="num">
              <!-- The span of log these figures were folded out of, which is how a
                   reader gets from a number to the events behind it. -->
              <Link to="/audit" query={{ subject: record.id, source: 'history' }}
                >{record.first_seq}–{record.last_seq}</Link
              >
              <span class="muted small">{ts(record.last_ts)}</span>
            </td>
          </tr>
        {/each}
      </tbody>
    </table>
  {/if}
</Panel>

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

  /* Two panels of equal weight: the method and the policy are one reading, and a
     policy tucked under the campaign would be read as a detail of it rather than as
     the thing that decides whether `rl` can run at all. */
  .band {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: var(--s4);
    margin-bottom: var(--s4);
    align-items: stretch;
  }
  @media (max-width: 1100px) {
    .band {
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
    line-height: 1.1;
  }
  .figure strong.hash {
    font-family: var(--mono);
    font-size: var(--t-md);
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

  .pairs {
    display: flex;
    flex-wrap: wrap;
    gap: var(--s3) var(--s5);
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
    font-size: var(--t-base);
    font-variant-numeric: tabular-nums;
  }
  .pairs .of {
    color: var(--fg-3);
    margin-left: var(--s1);
  }

  .counts {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: var(--s2) var(--s3);
    margin: 0 0 var(--s4);
  }
  .counts strong {
    font-size: var(--t-lg);
    font-weight: 600;
    font-variant-numeric: tabular-nums;
  }
  .counts .cap {
    color: var(--fg-3);
    font-size: var(--t-xs);
  }
  .unreadable {
    padding: 0 var(--s2);
    border: 1px solid var(--line);
    border-radius: 99px;
    font-size: var(--t-xs);
    font-variant-numeric: tabular-nums;
    color: var(--fg-3);
  }
  .unreadable.warn {
    color: var(--warn);
    border-color: var(--warn);
  }

  /* The table is read down a column, so every cell in a column keeps one rhythm:
     the figure on the first line, its evidence under it, and tabular numerals so
     digits line up at a glance. */
  table {
    font-size: var(--t-sm);
  }
  .num {
    font-variant-numeric: tabular-nums;
  }
  td .muted,
  td .warn,
  td .none {
    display: block;
    margin-top: var(--s1);
  }
  .mean {
    font-weight: 600;
    font-variant-numeric: tabular-nums;
  }
  .reason {
    font-family: var(--mono);
    font-size: var(--t-xs);
  }

  .n {
    display: inline-block;
    margin-left: var(--s2);
    padding: 0 var(--s2);
    border: 1px solid var(--line);
    border-radius: 99px;
    font-size: var(--t-xs);
    color: var(--fg-3);
    font-variant-numeric: tabular-nums;
  }
  .n.thin {
    color: var(--warn);
    border-color: var(--warn);
  }

  /* Absence, drawn as absence: italic, recessive, and never styled like a value. */
  .none {
    color: var(--fg-3);
    font-style: italic;
    font-size: var(--t-sm);
    line-height: 1.5;
  }
  .none.sub {
    margin-top: var(--s3);
  }
  .why {
    color: var(--fg-3);
    font-size: var(--t-xs);
    line-height: 1.6;
    margin: 0;
    max-width: 72ch;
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
  .empty {
    color: var(--fg-3);
    max-width: 72ch;
    padding: var(--s4) 0;
  }
</style>
