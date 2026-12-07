<script>
  // What is running, what is queued, what did it cost — and start one.
  //
  // The fourth act lives here. `POST /experiments` has been served, authorised and
  // documented for as long as this interface has existed and was reachable from no
  // control in it: `submitExperiment` sat in `lib/api/routes.js` with no caller, so
  // the one thing this system is for — spending money to change itself — could be
  // read about and not done. Starting a run is now a form on the page that shows
  // what the run will cost.
  //
  // **Spend money** (`SPEC.md`) names four things that must be on screen *before*
  // the click, and the submit panel below carries all four:
  //
  // - **Reserved cost before dispatch, not spend after.** A submission queues
  //   `INITIAL_REPLICATES` jobs, each reserving `max_cost`, so the figure an
  //   operator is deciding about is the product and not the field they typed.
  // - **The budget's remaining headroom, and whether a soft cap is already
  //   crossed.** This is why the view reads `/budgets` as well as the two reads the
  //   inventory lists: the account's headroom is the context the act requires, and
  //   a form that made the reader open Budgets in another tab to find it would be
  //   the act without its evidence. One read, declared as its own resource.
  // - **The lineage root and config hash the run will be reproducible from**, each
  //   echoed back as a link — a hash typed into a field is not evidence until the
  //   page says which object it names.
  //
  // The service refuses a submission three ways and each is rendered as what it is:
  // a kill switch covering the lineage, an exhausted budget, and a malformed body.
  // None of them is guessed at here (rule 3).
  //
  // **A submission can half-succeed, and that is said.** `submit_experiment`
  // registers the experiment and then enqueues its replicates; a queue that refuses
  // leaves the experiment existing with `not_queued` naming the refusal, because
  // failing the whole call would lose the experiment too. An operator who read
  // "submitted" and had nothing queued would be waiting on work nothing is going to
  // do.
  //
  // `GET /experiments/{id}` is deliberately not called. It answers the same
  // `Experiment` the list answers — `Experiments::get` against
  // `Experiments::all` — so a per-experiment read would be a second fold of one
  // fact and a second `as of` for one answer. What an experiment's own history is,
  // the log holds, and every row links into it.
  import Link from '../lib/components/Link.svelte'
  import Panel from '../lib/components/Panel.svelte'
  import Refusal from '../lib/components/Refusal.svelte'
  import {
    cancelExperiment,
    listBudgets,
    listExperiments,
    listJobs,
    pauseExperiment,
    resumeExperiment,
    submitExperiment,
  } from '../lib/api/routes.js'
  import { resource } from '../lib/stores/resource.js'
  import { DIMENSIONS, dwell, money, ms, short, ts } from '../lib/api/format.js'

  // Replicates queued per submission (`crates/s1/src/service.rs`:
  // `INITIAL_REPLICATES`). Three, which is `SeedPolicy`'s floor: one run is not a
  // measurement. Named here because it is the multiplier between what an operator
  // types and what the submission reserves, and a form that showed `max_cost` alone
  // would understate the spend by a factor of three.
  const INITIAL_REPLICATES = 3

  // One resource per read, each with the event kinds that make it out of date. The
  // kinds are the service's own; a kind this interface invented would never arrive
  // and the panel would be back to polling.
  const runs = resource(listExperiments, {
    interest: ['experiment_outcome', 'kill_switch', 'budget_exhausted'],
    every: 10000,
  })
  const shards = resource(listJobs, {
    interest: ['experiment_outcome', 'infra_failure'],
    every: 10000,
  })
  // The caps, for the submit panel. Not a second view of Budgets: what is read here
  // is one account's headroom at the moment of a dispatch decision.
  const caps = resource(listBudgets, {
    interest: ['budget_alert', 'budget_exhausted', 'experiment_outcome'],
    every: 15000,
  })

  // ---- the submission ---------------------------------------------------------

  let lineageRoot = ''
  let configRef = ''
  let budgetId = ''
  let shard = ''
  let maxCost = ''
  /** @type {any} */
  let submitted = null
  /** @type {any} */
  let submitRefused = null

  $: accounts = $caps.data ? ($caps.data.accounts ?? []) : []
  // The account the submission would be reserved against. Chosen by the operator
  // and never defaulted: a budget picked for them is a budget they did not decide
  // to spend.
  $: chosen = accounts.find((account) => account.id === budgetId) ?? null
  $: perRun = Number(maxCost)
  $: reserving = Number.isFinite(perRun) && perRun > 0 ? perRun * INITIAL_REPLICATES : null
  // The shard the queue already holds work on, so "what is about to be spent here"
  // is beside what is already standing.
  $: standing = $shards.data && shard ? ($shards.data.shards ?? {})[shard] : null

  async function submit() {
    submitted = null
    submitRefused = null
    try {
      submitted = await submitExperiment({
        lineage_root: lineageRoot,
        config_ref: configRef,
        budget_id: budgetId,
        shard,
        max_cost: perRun,
      })
      // The two reads this changed. The mutation channel refetches every resource
      // already, and these are the two whose figures the operator is about to read
      // back; asking for them by name costs one round trip and removes the window
      // in which the new row is not on screen.
      runs.reload()
      shards.reload()
    } catch (error) {
      submitRefused = error
    }
  }

  // ---- the controls on a running experiment -----------------------------------

  /** @type {string | null} The experiment the last act was against. */
  let acted = null
  /** @type {string | null} */
  let actedText = null
  /** @type {any} */
  let actRefused = null
  /** The act to repeat, for the retry a retryable refusal offers. */
  let again = null
  let cancelReason = ''

  async function act(id, what, fn) {
    acted = id
    actedText = null
    actRefused = null
    again = () => act(id, what, fn)
    try {
      await fn()
      actedText = `${what} — the service answered, and the log holds who asked`
      runs.reload()
    } catch (error) {
      actRefused = error
    }
  }

  /** Below this an `n` is marked. Here it is the replicate count a state rests on. */
  const THIN = 20
</script>

<header class="head">
  <h1>Experiments</h1>
  <p class="question">
    What is running, what is queued, what did it cost — and start one. Every figure
    below is a fold of the append-only log. Starting a run spends real money: the
    reservation is taken before dispatch, against the account named in the form, and
    the caps that account is subject to are on this page beside the button.
  </p>
</header>

<div class="stack">
<!-- 1. The act. First on the page, because the evidence it needs is what the two
     panels under it hold, and an operator who scrolled past the queue to find the
     button would be deciding from memory. -->
<Panel
  title="Start a run"
  state={$caps}
  act="read /budgets"
  retry={caps.reload}
  source="the ledger, through /budgets"
  let:data
>
  <p class="said">
    A submission registers the experiment and queues
    <strong>{INITIAL_REPLICATES}</strong> evaluation jobs against the lineage root —
    one per replicate, because one run is not a measurement. Each reserves
    <code>max cost</code> before it is dispatched, so the figure this spends is
    {INITIAL_REPLICATES} × what you type.
  </p>

  <div class="form">
    <label>
      lineage root
      <input bind:value={lineageRoot} placeholder="sha256:…" spellcheck="false" />
    </label>
    <label>
      config hash
      <input bind:value={configRef} placeholder="sha256:…" spellcheck="false" />
    </label>
    <!-- The label is a **sibling** of the select, not its parent. A label that
         wraps a `<select>` has every `<option>` inside its own text content, so the
         control's accessible name becomes the question followed by the whole list of
         answers — "budget b-web · global b-cost-only · experiment …" — and nothing
         can address it by the name on screen. Every other field here wraps its input
         because a text input has no such content. -->
    <div class="field">
      <label for="budget">budget</label>
      <select id="budget" bind:value={budgetId}>
        <option value="">—</option>
        {#each data.accounts ?? [] as account}
          <option value={account.id}>{account.id} · {account.scope}</option>
        {/each}
      </select>
    </div>
    <label>
      shard
      <input bind:value={shard} placeholder="pop-1-0" spellcheck="false" />
    </label>
    <label>
      max cost per run
      <input bind:value={maxCost} inputmode="decimal" placeholder="0.75" />
    </label>
  </div>

  {#if !(data.accounts ?? []).length}
    <!-- Absent, not an empty picker: with no account open there is nothing to
         reserve against, and `submit_experiment` refuses a submission whose budget
         is not dispatchable. -->
    <p class="none">
      No budget account is open, so there is nothing to reserve a run against.
      Budgets is where one is opened; a submission without one is refused by the
      ledger rather than by this form.
    </p>
  {/if}

  <!-- What the click will do, before it is clicked. The four things `SPEC.md`'s
       fourth act requires, in one block, each absent-with-a-reason where it is not
       known yet. -->
  <dl class="before">
    <div>
      <dt>reserved before dispatch</dt>
      <dd>
        {#if reserving == null}
          <span class="none">no max cost yet</span>
        {:else}
          <strong>{money(reserving)}</strong>
          <span class="muted small">
            {money(perRun)} × {INITIAL_REPLICATES} replicates. Reserved, not spent:
            settlement charges what each run actually consumed.
          </span>
        {/if}
      </dd>
    </div>
    <div>
      <dt>headroom on that budget</dt>
      <dd>
        {#if !chosen}
          <span class="none">no budget chosen</span>
        {:else}
          <!-- Signed, and never clamped: the overrun is the figure an operator
               needs. Absent where the cap dimension is 0, because `exceeds` reads a
               0 cap as unbounded and a 0 drawn here would say "nothing left" about
               the one account that may spend without limit. -->
          {#each DIMENSIONS as dimension}
            {@const render = dimension.render}
            {@const left = chosen.headroom[dimension.key]}
            <span class="dim">
              <span class="dimname">{dimension.label}</span>
              {#if left == null}
                <span class="none">no ceiling</span>
              {:else if left < 0}
                <span class="bad">over by {render(-left)}</span>
              {:else}
                <span class="mean">{render(left)}</span>
              {/if}
            </span>
          {/each}
          {#if reserving != null && chosen.headroom.cost != null && reserving > chosen.headroom.cost}
            <p class="warn small">
              {money(reserving)} is more than the {money(chosen.headroom.cost)} this
              account has left. The ledger reserves all or nothing, so the jobs stay
              queued rather than part-dispatched.
            </p>
          {/if}
        {/if}
      </dd>
    </div>
    <div>
      <dt>soft cap</dt>
      <dd>
        {#if !chosen}
          <span class="none">no budget chosen</span>
        {:else if !chosen.soft_cap}
          <!-- Absent means there is no soft cap. It does not mean a soft cap of 0. -->
          <span class="none">this account has none — no threshold to cross</span>
        {:else if chosen.soft_cap_crossed}
          <span class="warn">already crossed</span>
          <span class="muted small">
            The cap is soft, so dispatch continues and an alert is raised. Whether to
            keep spending is the decision this says is yours.
          </span>
        {:else}
          <span class="mean">{money(chosen.soft_cap.cost)}</span>
          <span class="muted small">not crossed</span>
        {/if}
      </dd>
    </div>
    <div>
      <dt>the chain that must let it through</dt>
      <dd>
        {#if !chosen}
          <span class="none">no budget chosen</span>
        {:else}
          <span class="chain">
            {#each chosen.chain as link, i}
              <code>{link}</code>{#if i < chosen.chain.length - 1}<span class="muted"
                  >&nbsp;in&nbsp;</span
                >{/if}
            {/each}
          </span>
          {#if chosen.blocked_by}
            <!-- Rule 5: which ceiling refuses, by name. A dispatch stopped by an
                 enclosing account and one stopped by this one call for different
                 acts. -->
            <span class="bad">blocked by {chosen.blocked_by}</span>
          {:else}
            <span class="muted small">every account in the chain is open</span>
          {/if}
        {/if}
      </dd>
    </div>
    <div>
      <dt>reproducible from</dt>
      <dd>
        {#if !lineageRoot && !configRef}
          <span class="none">no lineage root and no config hash yet</span>
        {:else}
          {#if lineageRoot}
            <Link to={`/lineages/${lineageRoot}`} title={lineageRoot}>
              <code>{short(lineageRoot)}</code>
            </Link>
            <span class="muted small">lineage root</span>
          {:else}
            <span class="none">no lineage root</span>
          {/if}
          {#if configRef}
            <Link to={`/units/${configRef}`} title={configRef}>
              <code>{short(configRef)}</code>
            </Link>
            <span class="muted small">config object</span>
          {:else}
            <span class="none">no config hash</span>
          {/if}
        {/if}
      </dd>
    </div>
    <div>
      <dt>already standing on that shard</dt>
      <dd>
        {#if !shard}
          <span class="none">no shard yet</span>
        {:else if !standing}
          <!-- Absent, not zero: `/jobs` reports a shard once an experiment owns it,
               so an unnamed shard has no depth rather than a depth of nothing. -->
          <span class="none">no experiment owns <code>{shard}</code>, so it has no depth</span>
        {:else}
          <span class="mean">{standing.ready} ready</span>
          <span class="muted">· {standing.in_flight} in flight ·</span>
          <span class="mean">{money(standing.reserved_cost)} reserved</span>
        {/if}
      </dd>
    </div>
  </dl>

  <div class="act">
    <!-- Live whatever role the session holds. The service's refusal names what it
         would need, and a greyed-out button does not (rule 3). -->
    <!-- Never disabled, not even while the request is in flight. The idempotency
         key is the mechanism: `api/http.js` holds one key per intent until the
         service answers, so a double click sends the same key twice and the service
         answers it once. A disabled button would be a second mechanism, and it
         would hide whether the first works. -->
    <button class="primary" on:click={submit}>Submit this run</button>
    <span class="hint">
      submit experiment · needs operator. Three jobs are queued and the reservation
      is taken at dispatch, not here.
    </span>
  </div>

  {#if submitRefused}
    <Refusal error={submitRefused} act="submit an experiment" retry={submit} />
  {:else if submitted}
    <div class="done">
      <p>
        <code>{submitted.id}</code> is {submitted.state}, on shard
        <code>{submitted.shard}</code>.
        {#if (submitted.queued ?? []).length}
          {submitted.queued.length} job{submitted.queued.length === 1 ? '' : 's'} queued.
        {/if}
      </p>
      {#if submitted.not_queued}
        <!-- The half-success, said as one. The experiment exists; the work does
             not, and an operator told only "submitted" would wait for a result
             nothing is going to produce. -->
        <p class="warn">
          The experiment exists and its jobs were refused: {submitted.not_queued}.
          Nothing will run under it until that clears and the work is queued again.
        </p>
      {/if}
      {#if !(submitted.queued ?? []).length && !submitted.not_queued}
        <p class="none">No job id came back, so there is nothing queued to point at.</p>
      {/if}
    </div>
  {/if}
</Panel>

<!-- 2. What is running. The table an operator pauses, resumes and cancels from. -->
<Panel
  title="Running and queued"
  state={$runs}
  act="read /experiments"
  retry={runs.reload}
  attention={$runs.data
    ? ($runs.data.experiments ?? []).some((e) => e.state === 'failed')
    : false}
  let:data
>
  {#if !(data.experiments ?? []).length}
    <!-- Absent, not zero. An experiment is an operator's submission, so an empty
         list is "nobody has started one", which is a different claim from a search
         that has stopped. -->
    <p class="figure"><strong>none</strong><span class="cap">submitted</span></p>
    <p class="none">
      No experiment has been submitted on this node. Nothing is queued and nothing is
      reserved — that is an absence of submissions and not a run of zero cost.
    </p>
  {:else}
    {@const live = data.experiments.filter((e) => !['done', 'failed', 'killed'].includes(e.state))}
    <p class="figure">
      <strong>{live.length}</strong>
      <span class="cap">
        not finished, of {data.experiments.length} the service holds
      </span>
    </p>
    <table>
      <thead>
        <tr>
          <th>experiment</th>
          <th>state</th>
          <th>lineage root</th>
          <th>config</th>
          <th>budget</th>
          <th>shard</th>
          <th>age</th>
          <th></th>
        </tr>
      </thead>
      <tbody>
        {#each data.experiments as experiment (experiment.id)}
          <tr>
            <td>
              <!-- Rule 7: an id links into the view that explains it. An
                   experiment's own history is the log's, filtered by it. -->
              <Link to="/audit" query={{ experiment: experiment.id }}>
                <code>{experiment.id}</code>
              </Link>
            </td>
            <td>
              <span
                class="state"
                class:bad={experiment.state === 'failed'}
                class:warn={experiment.state === 'paused' || experiment.state === 'killed'}
                class:ok={experiment.state === 'running'}>{experiment.state}</span
              >
              {#if experiment.detail}
                <!-- Always show why: a killed experiment and a failed one are
                     ended by different things, and the detail is which. -->
                <span class="why">{experiment.detail}</span>
              {:else if ['failed', 'killed'].includes(experiment.state)}
                <span class="none">the service recorded no detail</span>
              {/if}
            </td>
            <td>
              <Link to={`/lineages/${experiment.lineage_root}`} title={experiment.lineage_root}>
                <code>{short(experiment.lineage_root)}</code>
              </Link>
            </td>
            <td>
              <Link to={`/units/${experiment.config_ref}`} title={experiment.config_ref}>
                <code>{short(experiment.config_ref)}</code>
              </Link>
            </td>
            <td>
              <Link to="/budgets" query={{ account: experiment.budget_id }}>
                <code>{experiment.budget_id}</code>
              </Link>
            </td>
            <td><code>{experiment.shard}</code></td>
            <td>
              {dwell(experiment.created)}
              <span class="muted small">
                submitted {ts(experiment.created)}
                {#if experiment.updated !== experiment.created}
                  · moved {ts(experiment.updated)}
                {/if}
              </span>
            </td>
            <td class="controls">
              {#if experiment.state === 'paused'}
                <button on:click={() => act(experiment.id, 'resumed', () => resumeExperiment(experiment.id))}>
                  resume
                </button>
              {:else if experiment.state === 'queued' || experiment.state === 'running'}
                <button on:click={() => act(experiment.id, 'paused', () => pauseExperiment(experiment.id))}>
                  pause
                </button>
                <button
                  class="danger"
                  on:click={() =>
                    act(experiment.id, 'cancelled', () =>
                      cancelExperiment(experiment.id, cancelReason || 'cancelled by an operator'),
                    )}
                >
                  cancel
                </button>
              {:else}
                <!-- Terminal. `Experiments::cancel` refuses to resume a cancelled
                     experiment, because resuming it would make the audit trail say
                     something that did not happen. -->
                <span class="none">terminal — nothing to pause or resume</span>
              {/if}
              {#if acted === experiment.id}
                {#if actRefused}
                  <Refusal error={actRefused} act={`act on ${experiment.id}`} retry={again} />
                {:else if actedText}
                  <p class="done small">{actedText}</p>
                {/if}
              {/if}
            </td>
          </tr>
        {/each}
      </tbody>
    </table>
    <p class="said">
      Pausing stops new dispatch and lets leased jobs finish, because killing them
      would throw away spend already charged. Cancelling is terminal: the budget is
      released, the queued work dropped, and the experiment is never resumed.
    </p>
    <div class="act">
      <label class="reason">
        cancellation reason
        <input bind:value={cancelReason} placeholder="why this is being stopped" />
      </label>
      <span class="hint">
        Recorded on the experiment as its <code>detail</code>. Left empty, the service
        writes its own default and the reader learns nothing from it.
      </span>
    </div>
  {/if}
</Panel>

<!-- 3. The queue, with reserved cost beside depth. Depth alone says nothing about
     what is about to be spent: jobs differ by orders of magnitude. -->
<Panel
  title="Queue"
  state={$shards}
  act="read /jobs"
  retry={shards.reload}
  source="the queue, through /jobs"
  attention={$shards.data
    ? Object.values($shards.data.shards ?? {}).some((depth) => depth.dead_letter > 0)
    : false}
  let:data
>
  {@const names = Object.keys(data.shards ?? {})}
  {#if !names.length}
    <p class="figure"><strong>—</strong><span class="cap">no shard is registered</span></p>
    <p class="none">
      <code>/jobs</code> reports a shard once an experiment owns it. With none
      submitted there is no shard and no depth — an absent queue and not an empty
      one.
    </p>
  {:else}
    <table>
      <thead>
        <tr>
          <th>shard</th>
          <th class="num">ready</th>
          <th class="num">in flight</th>
          <th class="num">reserved cost</th>
          <th class="num">oldest ready</th>
          <th class="num">dead letter</th>
        </tr>
      </thead>
      <tbody>
        {#each names as name}
          {@const depth = data.shards[name]}
          <tr>
            <td><code>{name}</code></td>
            <td class="num">{depth.ready}</td>
            <td class="num">{depth.in_flight}</td>
            <!-- The whole reason this column exists. A shard holding three jobs at
                 a cent and one holding three at ten dollars have the same depth. -->
            <td class="num"><strong>{money(depth.reserved_cost)}</strong></td>
            <td class="num">{ms(depth.oldest_ready_ms)}</td>
            <td class="num" class:bad={depth.dead_letter > 0}>{depth.dead_letter}</td>
          </tr>
        {/each}
      </tbody>
      <tfoot>
        <tr>
          <td>across {names.length} shard{names.length === 1 ? '' : 's'}</td>
          <td class="num">
            {Object.values(data.shards).reduce((sum, d) => sum + d.ready, 0)}
          </td>
          <td class="num">
            {Object.values(data.shards).reduce((sum, d) => sum + d.in_flight, 0)}
          </td>
          <td class="num">
            <strong>
              {money(Object.values(data.shards).reduce((sum, d) => sum + d.reserved_cost, 0))}
            </strong>
          </td>
          <td class="num"></td>
          <td class="num">
            {Object.values(data.shards).reduce((sum, d) => sum + d.dead_letter, 0)}
          </td>
        </tr>
      </tfoot>
    </table>
    {#if Object.values(data.shards).some((depth) => depth.dead_letter > 0)}
      <p class="why">
        A dead-lettered job spent its attempts and will not be retried. What it
        reserved is released; what it already burned is not, and it is in the ledger.
      </p>
    {/if}
    <p class="said">
      A job whose reservation the ledger refuses stays <strong>queued</strong>. It is
      never dropped, so a deep queue under an exhausted budget is work waiting on a
      cap and not work that failed. Reserved cost is the queue's figure; what has
      settled is the ledger's, on
      <Link to="/budgets">Budgets</Link>.
    </p>
  {/if}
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

  /* One column, because every panel here is read full width: the submit form's
     evidence block is six fields wide and the queue is a table of six figures.
     `.panel` belongs to `Panel.svelte`, so the rule reaches it through `:global`
     from a wrapper this file owns rather than by being written there — the spacing
     between panels is this page's arrangement and not the component's. */
  .stack {
    display: flex;
    flex-direction: column;
    gap: var(--s4);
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

  /* The form and the evidence sit side by side at desk width: the four things the
     act requires are read *while* the fields are filled, not after scrolling. */
  .form {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: var(--s3);
    margin: 0 0 var(--s4);
  }
  .form label,
  .form .field {
    display: flex;
    flex-direction: column;
    gap: var(--s1);
    font-size: var(--t-xs);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-3);
  }
  .form input,
  .form select {
    text-transform: none;
    letter-spacing: normal;
    font-size: var(--t-base);
    color: var(--fg);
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
  .before dt {
    font-size: var(--t-xs);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-3);
  }
  .before dd {
    margin: var(--s2) 0 0;
    font-size: var(--t-sm);
    line-height: 1.5;
  }
  .before dd strong {
    font-size: var(--t-md);
    font-weight: 600;
  }
  .before dd .muted,
  .before dd .warn,
  .before dd .none {
    display: block;
    margin-top: var(--s1);
  }

  /* A dimension of a budget, one per line, so an absent ceiling sits in the column
     a figure would have and is read as a different kind of thing rather than as a
     smaller number. */
  .dim {
    display: flex;
    align-items: baseline;
    gap: var(--s2);
  }
  .dimname {
    min-width: 4.5em;
    color: var(--fg-3);
    font-size: var(--t-xs);
    letter-spacing: 0.04em;
    text-transform: uppercase;
  }
  .dim .none {
    display: inline;
    margin: 0;
  }

  .chain {
    display: block;
  }

  .act {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--s3);
    margin: 0 0 var(--s3);
  }
  .act .reason {
    display: flex;
    align-items: baseline;
    gap: var(--s2);
    font-size: var(--t-xs);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-3);
  }
  .hint {
    color: var(--fg-3);
    font-size: var(--t-xs);
    max-width: 52ch;
    line-height: 1.5;
  }
  /* The one primary action on the page, in the one accent. */
  .primary {
    border-color: var(--accent);
    background: var(--accent);
    color: var(--accent-fg);
    font-weight: 500;
  }
  .danger {
    border-color: var(--bad);
    color: var(--bad);
  }

  table {
    font-size: var(--t-sm);
  }
  .num {
    font-variant-numeric: tabular-nums;
    text-align: right;
  }
  tfoot td {
    border-bottom: 0;
    border-top: 1px solid var(--line-strong);
    color: var(--fg-2);
  }
  .controls {
    white-space: nowrap;
  }
  td .muted,
  td .why,
  td .none {
    display: block;
    margin-top: var(--s1);
  }

  .state {
    font-family: var(--mono);
    font-size: var(--t-xs);
  }
  .mean {
    font-weight: 600;
    font-variant-numeric: tabular-nums;
  }

  /* The cause, in the surface colour: it is the sentence that decides which way to
     act, not a warning in itself. */
  .why {
    color: var(--fg-3);
    font-size: var(--t-xs);
    line-height: 1.5;
  }
  /* Absence, drawn as absence: italic, recessive, never styled like a value. */
  .none {
    color: var(--fg-3);
    font-style: italic;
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
