<script>
  // Should I incorporate *this one*?
  //
  // The highest-stakes surface in the product: the only place a human spends the
  // system's credibility, and the first of `SPEC.md`'s four acts. Everything the
  // spec says must be on screen before the click is on this page, and the two
  // controls that perform the act are **only** here. The queue is triage — it
  // serves counts, which is enough to pick something to look at and not enough to
  // decide anything — and approve and reject used to be clicked from it, from a
  // row that held three integers and a blocked-by line.
  //
  // `GET /promotions/{id}` is the whole read. It serves `effect` (one row per gate
  // the class requires, including the ones nothing has run), `inbound` and `live`
  // kept apart, `decisions`, `blocked_by`, `mirror_share`, the gate policy's hash
  // and version, `four_eyes`, and the `provenance` that flag is compared against.
  //
  // `/me` is read beside it, and it is **annotation only**. Rule 3: no permission
  // is guessed here. Both buttons are live for every role and for the proposer
  // themselves; what `/me` buys is that an approver can read "you produced this
  // candidate" before clicking rather than learning it from the refusal. The
  // comparison `four_eyes` rests on is the service's and stays the service's.
  import { get as read } from 'svelte/store'
  import Link from '../lib/components/Link.svelte'
  import Projection from '../lib/components/Projection.svelte'
  import Refusal from '../lib/components/Refusal.svelte'
  import { approvePromotion, getPromotion, me, rejectPromotion } from '../lib/api/routes.js'
  import { resource } from '../lib/stores/resource.js'
  import { route } from '../lib/router.js'
  import { dwell, pct, short, ts } from '../lib/api/format.js'

  // `n` below this is marked, and marked twice: `SPEC.md` rule 1 asks that the
  // reader's confidence track the evidence rather than the rendering, and the
  // direction contract asks thin evidence to carry a channel that is not hue.
  const THIN = 20

  // Read off the route store rather than through `$:`. The resource subscribes
  // while this component initialises, which is before the reactive statements have
  // run — a `$: id = $route.params.id` would have the first load fetch
  // `/promotions/undefined`.
  let id = read(route).params.id

  const detail = resource(() => getPromotion(id), {
    interest: ['gate_result', 'approved', 'rejected', 'promotion_proposed', 'build_requested'],
    every: 15000,
  })

  // A different promotion in the URL is a different read. The shell does not
  // remount the view on a hashchange, so without this the page would keep the
  // first proposal's evidence under the second one's heading — which is the
  // failure the router exists to prevent, moved one level in.
  $: if ($route.params.id !== id) {
    id = $route.params.id
    outcome = null
    refusal = null
    detail.reload()
  }

  // **The body must be the body of the promotion this URL names.** `proposal` is
  // the route's own id, so this is a comparison and not a heuristic: while a
  // reload for a new id is in flight the previous answer is still in the store,
  // and rendering it would put one candidate's gates under another's hash.
  $: answered = $detail.data && $detail.data.proposal === id ? $detail.data : null

  // Who the token says I am, from the service's own table. A refusal here costs
  // the annotation and nothing else: the page reads and the buttons send.
  const whoami = resource(me, { every: 0 })

  /** What the actor string for this session would be, in the form a decision
      carries: `human:<id>`. `approval::check` compares exactly this string
      against the provenance, so the annotation compares the same thing. */
  $: myActor = $whoami.data && $whoami.data.id ? `human:${$whoami.data.id}` : null

  let note = ''
  /** @type {'approve' | 'reject' | null} */
  let sending = null
  /** @type {{decision: string, build_requested: boolean, blocked_by: string[]} | null} */
  let outcome = null
  /** @type {any} */
  let refusal = null
  /**
   * Which act the refusal above was for, so a retry re-sends *that* one.
   *
   * A retry of a refused mutation is safe, and is what the idempotency key is for:
   * `api/http.js` releases a key only on success, so the second request carries
   * the first one's key and the service answers it once. Whether a retry is
   * offered at all is `Refusal.svelte`'s reading of the service's `retryable`,
   * never a judgement made here.
   *
   * @type {'approve' | 'reject' | null}
   */
  let failed = null

  /**
   * Send the decision and render what came back.
   *
   * Nothing is decided here and nothing is predicted: the service checks the
   * gates, the approvals and the self-approval prohibition, and either answers
   * what it did or refuses with the role it would need.
   */
  async function decide(which) {
    sending = which
    outcome = null
    refusal = null
    try {
      const answer =
        which === 'approve'
          ? await approvePromotion(id, note)
          : await rejectPromotion(id, note)
      outcome = {
        decision: answer.decision ?? which,
        build_requested: Boolean(answer.build_requested),
        blocked_by: answer.blocked_by ?? [],
      }
      note = ''
    } catch (error) {
      refusal = error
      failed = which
    } finally {
      sending = null
    }
    // `mutate` announced this on the mutations channel the moment the service
    // answered, so the read above is already refetching. Nothing to reload here.
  }

  /** Results for one gate on one side of the evidence, oldest first. */
  function side(list, gate) {
    return (list ?? []).filter((result) => result.gate === gate)
  }

  /**
   * One row per gate, with the two sides of the evidence kept apart.
   *
   * `effect` decides the rows: it is one entry per gate the change class requires,
   * and a gate with `result: null` is a row because it is precisely why the
   * verdict is inconclusive. The statistics come from `inbound` and `live`
   * separately, because a gate judged on production evidence and one judged on
   * inbound evaluation are different claims and a merged figure would read as one.
   *
   * A result for a gate the class does **not** require is appended rather than
   * dropped: it means the gate policy changed under this proposal, and a run that
   * happened is not nothing.
   */
  function rows(data) {
    const required = (data.effect ?? []).map((gate) => ({
      gate: gate.gate,
      required: true,
      result: gate.result,
      inbound: side(data.inbound, gate.gate),
      live: side(data.live, gate.gate),
    }))
    const named = new Set(required.map((row) => row.gate))
    const extra = [...new Set([...(data.inbound ?? []), ...(data.live ?? [])].map((r) => r.gate))]
      .filter((gate) => !named.has(gate))
      .map((gate) => ({
        gate,
        required: false,
        result: null,
        inbound: side(data.inbound, gate),
        live: side(data.live, gate),
      }))
    return [...required, ...extra]
  }

  /** The latest result on one side, and how many the history holds behind it. */
  const latest = (list) => (list.length ? { ...list.at(-1), of: list.length } : null)

  /** Whether a result was measured under the policy in force. `explain` uses
      `rfind(gate && policy == in force)`, so one measured under another policy is
      not in `effect` at all — and a figure on screen that the verdict ignored has
      to say so. */
  const inForce = (result, data) => result.policy === data.gate_policy.id

  /** The actors whose approval `four_eyes` would refuse. */
  function interested(data) {
    const record = data.provenance ?? {}
    return [record.produced_by, ...(record.gated_by ?? [])].filter(Boolean)
  }
</script>

<header class="head">
  <div>
    <h1>Promotion</h1>
    <p class="subject">
      {#if answered}
        candidate
        <Link to={`/units/${answered.candidate}`}>
          <code title={answered.candidate}>{short(answered.candidate)}</code>
        </Link>
        <span class="chip">{answered.class}</span>
        <span class="chip quiet">{answered.exposure}</span>
      {:else}
        <code title={id}>{short(id)}</code>
      {/if}
    </p>
  </div>
  <p class="back">
    <Link to="/promotions">Promotion queue — everything else waiting</Link>
  </p>
</header>

{#if $detail.status === 'error'}
  <Refusal error={$detail.error} act={`read /promotions/${short(id)}`} retry={detail.reload} />
{:else if !answered}
  <p class="muted">Reading the proposal…</p>
{:else}
  {@const data = answered}
  {@const table = rows(data)}
  {@const blocked = data.blocked_by ?? []}

  <Projection loadedAt={$detail.loadedAt} stale={$detail.stale} source="the log, through C9's own explanation" />

  <!-- Always show why. `blocked_by` is C9's, not recomputed here, so what this says
       and what a build would decide cannot disagree. -->
  <section class="verdict" class:blocked={blocked.length}>
    {#if blocked.length}
      <h2>Not buildable</h2>
      <ul class="why">
        {#each blocked as reason}
          <li>{reason}</li>
        {/each}
      </ul>
    {:else}
      <h2>Buildable</h2>
      <p class="why">
        Every gate the class requires has a verdict and the approvals on record
        satisfy the policy. Approving writes <code>approved{'{'}actor, evidence{'}'}</code>
        and queues a build; nothing here calls a deployment, because S2 pulls.
      </p>
    {/if}
    <dl class="facts">
      <div>
        <dt>proposal</dt>
        <dd><code title={data.proposal}>{short(data.proposal)}</code></dd>
      </div>
      <div>
        <dt>baseline</dt>
        <dd>
          {#if data.baseline}
            <Link to={`/units/${data.baseline}`}>
              <code title={data.baseline}>{short(data.baseline)}</code>
            </Link>
          {:else}
            <!-- Absent, not a hash of zeros: a proposal with no baseline is a new
                 capability rather than a change to one, and the change class was
                 decided on that absence. -->
            <span class="none">none — nothing to compare against</span>
          {/if}
        </dd>
      </div>
      <div>
        <dt>first stage mirrors</dt>
        <dd>
          {#if data.mirror_share == null}
            <span class="none">not stated by the policy</span>
          {:else}
            {pct(data.mirror_share)} <span class="muted">of real traffic</span>
          {/if}
        </dd>
      </div>
      <div>
        <dt>gate policy</dt>
        <dd>
          <Link to={`/units/${data.gate_policy.id}`}>
            <code title={data.gate_policy.id}>{short(data.gate_policy.id)}</code>
          </Link>
          <span class="muted">v{data.gate_policy.version}</span>
        </dd>
      </div>
      <div>
        <dt>proposed</dt>
        <dd>{ts(data.created)} <span class="muted">· {dwell(data.created)} ago</span></dd>
      </div>
      <div>
        <dt>build</dt>
        <dd>
          {#if data.build_requested == null}
            <span class="none">not requested</span>
          {:else}
            requested {ts(data.build_requested)}
          {/if}
        </dd>
      </div>
    </dl>
  </section>

  <div class="work">
    <section class="gates">
      <h2>Every gate the class requires</h2>
      <p class="said">
        One row per gate <code>{data.class}</code> requires, <strong>including the
        ones nothing has run</strong> — those are why a verdict is inconclusive, so
        they are rows and not omissions. The two evidence columns are kept apart
        because a gate judged on production traffic and one judged on inbound
        evaluation are different claims. No statistic appears without the
        <code>n</code> under it.
      </p>
      {#if !table.length}
        <!-- Absent, not zero: `effect` is empty only when there is no explanation
             to serve, which is a different thing from a class that requires nothing. -->
        <p class="none">
          No gate list came back. C9 could not assemble an explanation for this
          proposal, so what the class requires is unknown from here — not empty.
        </p>
      {:else}
        <table>
          <thead>
            <tr>
              <th rowspan="2">gate</th>
              <th rowspan="2">verdict</th>
              <th colspan="4" class="group">judged on inbound evaluation</th>
              <th colspan="4" class="group start">judged on live production evidence</th>
            </tr>
            <tr>
              <th class="num">statistic</th>
              <th class="num">against</th>
              <th class="num">n</th>
              <th>evidence</th>
              <th class="num start">statistic</th>
              <th class="num">against</th>
              <th class="num">n</th>
              <th>evidence</th>
            </tr>
          </thead>
          <tbody>
            {#each table as row (row.gate)}
              <tr class:unrequired={!row.required}>
                <td>
                  <code>{row.gate}</code>
                  {#if !row.required}
                    <span class="why small">
                      run, but not required by <code>{data.class}</code> — the policy
                      changed under this proposal, so the verdict ignores it
                    </span>
                  {/if}
                </td>
                <td class={row.result ?? 'absent'}>
                  {#if row.result}
                    {row.result}
                  {:else}
                    <!-- Rule 6. Nothing has run, which is not a failure and not a
                         zero: the gate has not finished judging. -->
                    <span class="none">nothing has run</span>
                  {/if}
                </td>
                {#each [latest(row.inbound), latest(row.live)] as answer, i}
                  {@const start = i === 1}
                  {#if !answer}
                    <td colspan="4" class="empty" class:start>
                      <span class="none">no result on this evidence</span>
                    </td>
                  {:else}
                    <td class="num" class:start>{answer.statistic == null ? '—' : answer.statistic.toFixed(3)}</td>
                    <td class="num">{answer.threshold == null ? '—' : answer.threshold.toFixed(3)}</td>
                    <td class="num">
                      {#if answer.n == null}
                        <!-- A gate that answered with no `n` measured nothing, and
                             the statistic beside it is not a measurement either. -->
                        <span class="none">no n</span>
                      {:else}
                        <span class="n" class:thin={answer.n < THIN}>{answer.n}</span>
                        {#if answer.n < THIN}<span class="thinword">thin</span>{/if}
                      {/if}
                    </td>
                    <td>
                      {#if !(answer.evidence ?? []).length}
                        <span class="none">none cited</span>
                      {:else}
                        {#each answer.evidence as hash, j}
                          <Link to={`/units/${hash}`}>
                            <code title={hash}>{short(hash)}</code>
                          </Link>{#if j < answer.evidence.length - 1}<span class="muted">, </span>{/if}
                        {/each}
                      {/if}
                      {#if answer.of > 1}
                        <span class="why small">
                          the latest of {answer.of} runs on this side; the earlier
                          ones are in the log
                        </span>
                      {/if}
                      {#if !inForce(answer, data)}
                        <span class="why small">
                          measured under policy <code title={answer.policy}>{short(answer.policy)}</code>,
                          not the one in force — the verdict does not read it
                        </span>
                      {/if}
                      {#if answer.seed != null}
                        <span class="why small">seed {answer.seed}</span>
                      {/if}
                    </td>
                  {/if}
                {/each}
              </tr>
            {/each}
          </tbody>
        </table>
        <p class="legend">
          <span><span class="n thin">7</span> <span class="thinword">thin</span> — fewer than {THIN} samples; the interval is wider than most differences you would read off it</span>
          <span><span class="none">nothing has run</span> — absent, with its reason, never a zero</span>
        </p>
      {/if}

      <h2 class="second">Decisions on record</h2>
      {#if !(data.decisions ?? []).length}
        <p class="none">
          Nobody has decided. That is an absence of decisions, not a rejection — a
          rejection is a line in the log with an actor on it.
        </p>
      {:else}
        <ul class="decisions">
          {#each data.decisions as decided}
            <li>
              <strong class={decided.decision}>{decided.decision}</strong>
              <span>by <code>{decided.actor}</code></span>
              <span class="muted">· scoped to {decided.scope}</span>
              {#if decided.reason}<span class="muted">· “{decided.reason}”</span>{/if}
              {#if decided.policy_hash !== data.gate_policy.id}
                <!-- `approval::check` skips a decision taken under another policy.
                     A decision on screen that the count ignored has to say so. -->
                <span class="why">
                  taken under policy <code title={decided.policy_hash}>{short(decided.policy_hash)}</code>,
                  which is not the one in force — it says nothing about this one and
                  is not counted
                </span>
              {/if}
              {#if decided.expires != null}
                <span class="why">expires {ts(decided.expires)}</span>
              {/if}
            </li>
          {/each}
        </ul>
      {/if}
    </section>

    <!-- The act. On the page that holds the evidence, and nowhere else. -->
    <aside class="decide">
      <h2>Incorporate</h2>

      <dl class="fields">
        <dt>produced by</dt>
        <dd>
          {#if data.provenance && data.provenance.produced_by}
            <code>{data.provenance.produced_by}</code>
          {:else}
            <!-- No actor on record. Not "nobody": the provenance is how
                 self-approval is refused, and an empty record means the comparison
                 has nothing to compare against. -->
            <span class="none">no actor on record — the four-eyes comparison has nothing to read</span>
          {/if}
        </dd>
        <dt>gated by</dt>
        <dd>
          {#if data.provenance && (data.provenance.gated_by ?? []).length}
            {#each data.provenance.gated_by as actor, i}<code>{actor}</code>{#if i < data.provenance.gated_by.length - 1}<span class="muted">, </span>{/if}{/each}
          {:else}
            <span class="none">nobody on record</span>
          {/if}
        </dd>
        <dt>four eyes</dt>
        <dd class:warn={!data.four_eyes}>
          {data.four_eyes ? 'on for this class' : 'off for this class'}
        </dd>
      </dl>

      {#if data.four_eyes}
        <p class="why">
          Self-approval is refused by comparing the decider against the two records
          above. Two distinct approvers are required, and an approval from either of
          them is not one of the two.
        </p>
      {:else}
        <p class="why warn">
          With four eyes off, that comparison is not made: whoever proposed this can
          incorporate it alone.
        </p>
      {/if}

      {#if myActor}
        <!-- Annotation, from the service's own `/me`. Rule 3: it changes what the
             page *says* and never what it sends — both buttons stay live, because
             the refusal names what it would need and a greyed-out button does not. -->
        <p class="whoami" class:warn={data.four_eyes && interested(data).includes(myActor)}>
          {#if data.four_eyes && interested(data).includes(myActor)}
            You are <code>{myActor}</code>, which is on this proposal's provenance.
            The service will refuse your approval for that reason. The button is
            still live: what comes back is the service's answer and not a guess made
            here.
          {:else}
            You are <code>{myActor}</code> ({$whoami.data.role}).
          {/if}
        </p>
      {:else if $whoami.status === 'error'}
        <p class="none">
          <code>/me</code> did not answer, so this page cannot name who you are. It
          changes nothing about what the buttons send.
        </p>
      {/if}

      <label class="note">
        note
        <textarea
          bind:value={note}
          rows="3"
          placeholder="recorded with the decision, in the log, under your name"
        ></textarea>
      </label>

      <div class="actions">
        <button class="primary" disabled={sending !== null} on:click={() => decide('approve')}>
          {sending === 'approve' ? 'approving…' : 'Approve'}
        </button>
        <button class="danger" disabled={sending !== null} on:click={() => decide('reject')}>
          {sending === 'reject' ? 'rejecting…' : 'Reject'}
        </button>
      </div>
      <p class="muted small">
        Both are sent whatever role this session holds — nothing here is disabled by
        role. Each carries an idempotency key, so a double click decides once.
      </p>

      {#if refusal}
        <Refusal
          error={refusal}
          act={failed === 'reject' ? 'reject this promotion' : 'approve this promotion'}
          retry={() => decide(failed)}
        />
      {/if}
      {#if outcome}
        <div class="outcome" class:ok={outcome.build_requested}>
          <p class="line"><strong>{outcome.decision}</strong>, and it is in the log.</p>
          {#if outcome.build_requested}
            <p>A build has been queued. S2 pulls it; nothing here reached a deployment.</p>
          {:else if outcome.blocked_by.length}
            <ul class="why">
              {#each outcome.blocked_by as reason}
                <li>{reason}</li>
              {/each}
            </ul>
          {:else}
            <!-- The decision landed and no build followed, and the response named
                 nothing further. Said as it is rather than as a success. -->
            <p class="why">
              No build was requested and the response named nothing still missing.
              The gate table above is the current answer.
            </p>
          {/if}
        </div>
      {/if}

      <p class="to">
        <Link to={`/lineages/${data.candidate}`}>Where this candidate came from</Link>
      </p>
    </aside>
  </div>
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
    color: var(--fg-3);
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

  /* The verdict band. The accent, not the refusal colour: a proposal that cannot
     be built yet is the normal state of the queue and not a fault. */
  .verdict {
    border: 1px solid var(--line);
    border-left-width: 3px;
    border-radius: var(--radius-sm);
    background: var(--surface);
    padding: var(--s4);
    margin-bottom: var(--s5);
  }
  .verdict.blocked {
    border-left-color: var(--warn);
  }
  .verdict:not(.blocked) {
    border-left-color: var(--ok);
  }
  .verdict h2 {
    margin: 0 0 var(--s2);
    font-size: var(--t-md);
    font-weight: 600;
  }
  .verdict .facts {
    display: flex;
    flex-wrap: wrap;
    gap: var(--s3) var(--s6);
    margin: var(--s4) 0 0;
    padding-top: var(--s3);
    border-top: 1px solid var(--line);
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

  /* The gate table takes the width; the act sits beside it in a fixed rail, so the
     evidence and the button are in one viewport at desk width. */
  .work {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 24rem;
    gap: var(--s5);
    align-items: start;
  }
  @media (max-width: 1180px) {
    .work {
      grid-template-columns: minmax(0, 1fr);
    }
  }

  .gates h2,
  .decide h2 {
    font-size: var(--t-xs);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-3);
    font-weight: 500;
    margin: 0 0 var(--s2);
  }
  .gates h2.second {
    margin-top: var(--s6);
  }
  .said {
    max-width: 92ch;
    margin: 0 0 var(--s4);
    color: var(--fg-2);
    font-size: var(--t-sm);
    line-height: 1.55;
  }

  /* The densest surface in the product. Tabular numerals throughout, and the two
     evidence groups separated by a rule rather than by spacing alone: at this
     density a gap reads as a column, and reading an inbound statistic as a live one
     is the one misreading this table must not allow. */
  table {
    font-size: var(--t-sm);
    font-variant-numeric: tabular-nums;
  }
  th.group {
    text-align: left;
    color: var(--fg-2);
    border-bottom-color: var(--line-strong);
  }
  th.start,
  td.start {
    border-left: 1px solid var(--line-strong);
  }
  .num {
    text-align: right;
    font-variant-numeric: tabular-nums;
  }
  th.num {
    text-align: right;
  }
  td.empty {
    color: var(--fg-3);
  }
  tbody tr:hover {
    background: var(--surface);
  }
  tr.unrequired code {
    color: var(--fg-3);
  }

  .pass {
    color: var(--ok);
  }
  .fail {
    color: var(--bad);
  }
  /* Inconclusive is not a failure: a gate with too little evidence has not refused
     the candidate, it has not finished judging it. */
  .inconclusive {
    color: var(--warn);
  }

  /* Thin evidence, marked twice. The colour alone does not survive a glance at this
     density, and the word is the channel that is not hue. */
  .n {
    padding: 0 var(--s2);
    border: 1px solid var(--line);
    border-radius: 99px;
    font-size: var(--t-xs);
    color: var(--fg-2);
  }
  .n.thin {
    color: var(--warn);
    border-color: var(--warn);
    font-weight: 600;
  }
  .thinword {
    color: var(--warn);
    font-size: var(--t-xs);
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-left: var(--s1);
  }

  /* Absence, drawn as absence: italic, recessive, never styled like a value. */
  .none {
    color: var(--fg-3);
    font-style: italic;
  }
  .why {
    display: block;
    color: var(--fg-3);
    font-size: var(--t-xs);
    line-height: 1.5;
    margin: var(--s1) 0 0;
  }
  ul.why {
    padding-left: var(--s4);
    margin: 0;
  }
  ul.why li {
    margin: var(--s1) 0;
  }
  .why.warn,
  .warn {
    color: var(--warn);
  }
  .muted {
    color: var(--fg-3);
  }
  .small {
    font-size: var(--t-xs);
  }

  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: var(--s2) var(--s5);
    margin: var(--s3) 0 0;
    color: var(--fg-3);
    font-size: var(--t-xs);
    line-height: 1.6;
  }

  .decisions {
    list-style: none;
    padding: 0;
    margin: 0;
    font-size: var(--t-sm);
  }
  .decisions li {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: var(--s1) var(--s2);
    padding: var(--s2) 0;
    border-bottom: 1px solid var(--line);
  }
  .decisions .approve {
    color: var(--ok);
  }
  .decisions .reject {
    color: var(--bad);
  }

  .decide {
    position: sticky;
    top: var(--s4);
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius-sm);
    padding: var(--s4);
  }
  .fields {
    display: grid;
    grid-template-columns: max-content minmax(0, 1fr);
    gap: var(--s2) var(--s3);
    margin: 0 0 var(--s3);
    font-size: var(--t-sm);
  }
  .fields dt {
    font-size: var(--t-xs);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-3);
  }
  .fields dd {
    margin: 0;
    min-width: 0;
    overflow-wrap: anywhere;
  }
  .whoami {
    margin: var(--s3) 0;
    padding: var(--s2) var(--s3);
    background: var(--surface-2);
    border-radius: var(--radius-sm);
    font-size: var(--t-sm);
    line-height: 1.5;
  }
  .whoami.warn {
    background: var(--warn-dim);
    color: var(--fg);
  }
  .note {
    display: block;
    margin: var(--s3) 0;
    font-size: var(--t-xs);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-3);
  }
  textarea {
    display: block;
    width: 100%;
    margin-top: var(--s2);
    font: inherit;
    font-size: var(--t-sm);
    text-transform: none;
    letter-spacing: 0;
    color: var(--fg);
    background: var(--surface-2);
    border: 1px solid var(--line);
    border-radius: var(--radius-sm);
    padding: var(--s2);
    resize: vertical;
  }
  .actions {
    display: flex;
    gap: var(--s2);
  }
  .actions button {
    flex: 1;
  }
  .primary {
    border-color: var(--accent);
    background: var(--accent);
    color: var(--accent-fg);
  }
  .danger {
    border-color: var(--bad);
    color: var(--bad);
  }

  .outcome {
    margin-top: var(--s3);
    padding: var(--s3);
    border: 1px solid var(--line);
    border-left: 3px solid var(--warn);
    border-radius: var(--radius-sm);
    font-size: var(--t-sm);
  }
  .outcome.ok {
    border-left-color: var(--ok);
  }
  .outcome .line {
    margin: 0 0 var(--s2);
  }
  .outcome p {
    margin: 0;
  }

  .to {
    margin: var(--s4) 0 0;
    padding-top: var(--s3);
    border-top: 1px solid var(--line);
    font-size: var(--t-sm);
  }
</style>
