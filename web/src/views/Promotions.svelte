<script>
  // What is waiting to be incorporated, on what evidence, and what still blocks it?
  //
  // **Triage, and nothing else.** Approve and reject used to be on this page, one
  // pair per row, which meant the act `SPEC.md` calls the first of the four was
  // performed from a list holding three integers and a blocked-by line. The
  // evidence the spec requires before that click — every gate the class requires
  // including the ones nothing has run, each statistic with its `n`, live and
  // inbound kept apart, and who proposed it — is not on `GET /promotions` and
  // cannot be: the queue route serves a summary on purpose, because a list of every
  // gate result of every queued proposal is a page nobody reads and a payload that
  // grows with the queue. So the controls moved to `PromotionDetail.svelte`, which
  // reads `GET /promotions/{id}`, and this page's job is to make the thing worth
  // opening obvious.
  //
  // `pending` and `decided` overlap, and that is the service's doing rather than a
  // bug here: `Promotions::pending` is "no build has been requested", so a
  // rejection and a first approval under four-eyes both leave the entry on the
  // queue. Both lists are shown, and the overlap is said.
  import Link from '../lib/components/Link.svelte'
  import Projection from '../lib/components/Projection.svelte'
  import Refusal from '../lib/components/Refusal.svelte'
  import { listPromotions } from '../lib/api/routes.js'
  import { resource } from '../lib/stores/resource.js'
  import { pct, short } from '../lib/api/format.js'

  const queue = resource(listPromotions, {
    interest: ['promotion_proposed', 'gate_result', 'approved', 'rejected'],
    every: 15000,
  })

  /** The gate rows, split by what they say. `effect` is one row per gate the class
      requires — a gate with no result is one of them, which is why it is counted
      here rather than filtered out. */
  function census(entry) {
    const gates = entry.effect ?? []
    return {
      total: gates.length,
      passed: gates.filter((gate) => gate.result === 'pass').length,
      failed: gates.filter((gate) => gate.result === 'fail').length,
      inconclusive: gates.filter((gate) => gate.result === 'inconclusive').length,
      unrun: gates.filter((gate) => gate.result == null).length,
      // A verdict resting on fewer than 20 samples. Counted, not averaged: a mean
      // of the `n`s would be a bare number about the evidence itself.
      thin: gates.filter((gate) => gate.n != null && gate.n < 20).length,
    }
  }
</script>

<header class="head">
  <h1>Promotion queue</h1>
  <p class="question">
    What is waiting to be incorporated, and what still blocks it. This page decides
    nothing: approving writes <code>approved{'{'}actor, evidence{'}'}</code> and
    queues a build, and it is done on the proposal's own page, where every gate the
    class requires, each statistic with its <code>n</code>, and who proposed it are
    on screen first.
  </p>
</header>

{#if $queue.status === 'error'}
  <Refusal error={$queue.error} act="read /promotions" retry={queue.reload} />
{:else if $queue.status === 'loading'}
  <p class="muted">Reading the queue…</p>
{:else if $queue.data}
  {@const data = $queue.data}

  <Projection loadedAt={$queue.loadedAt} stale={$queue.stale} />

  <section>
    <h2>Waiting on a decision</h2>
    {#if !data.pending.length}
      <p class="none">
        Nothing is waiting. The search keeps running regardless, so an empty queue is
        not a stopped system — and a node whose budget is spent proposes nothing,
        which the header says when it is the case.
      </p>
    {:else}
      <table>
        <thead>
          <tr>
            <th>candidate</th>
            <th>class</th>
            <th>gates</th>
            <th class="num">mirrors</th>
            <th>blocked by</th>
            <th>decide</th>
          </tr>
        </thead>
        <tbody>
          {#each data.pending as entry (entry.proposal)}
            {@const gates = census(entry)}
            <tr>
              <td>
                <!-- Rule 7: the hash links to what explains it, in both directions
                     — the object itself and where it came from. -->
                <Link to={`/units/${entry.candidate}`}>
                  <code title={entry.candidate}>{short(entry.candidate)}</code>
                </Link>
                <span class="why">
                  proposal <code title={entry.proposal}>{short(entry.proposal)}</code>
                  · <Link to={`/lineages/${entry.candidate}`}>lineage</Link>
                </span>
              </td>
              <td><span class="chip">{entry.class}</span></td>
              <td>
                {#if !gates.total}
                  <!-- No gate list came back, which is not a class that requires
                       nothing: C9 could not assemble an explanation. -->
                  <span class="none">no gate list — unknown from here</span>
                {:else}
                  <span class="counts">
                    {#if gates.passed}<span class="pass">{gates.passed} pass</span>{/if}
                    {#if gates.failed}<span class="fail">{gates.failed} fail</span>{/if}
                    {#if gates.inconclusive}<span class="inconclusive">{gates.inconclusive} inconclusive</span>{/if}
                    {#if gates.unrun}
                      <!-- Absent, not zero. A gate nothing has run is why the verdict
                           is inconclusive, so it is counted and named rather than
                           folded into a pass rate. -->
                      <span class="absent">{gates.unrun} nothing has run</span>
                    {/if}
                    <span class="muted">of {gates.total}</span>
                  </span>
                  {#if gates.thin}
                    <span class="why">
                      <span class="thinword">thin</span>
                      {gates.thin} verdict{gates.thin === 1 ? '' : 's'} rest on fewer
                      than 20 samples
                    </span>
                  {/if}
                {/if}
                <!-- How many results each side of the evidence holds. Counts, not
                     figures: which side a verdict was judged on is a claim about the
                     verdict, and the detail page is where the two are read apart. -->
                <span class="why">
                  {entry.inbound_gates} inbound · {entry.live_gates} live result{entry.live_gates ===
                  1
                    ? ''
                    : 's'} recorded
                </span>
              </td>
              <td class="num">
                {#if entry.mirror_share == null}
                  <span class="none">—</span>
                {:else}{pct(entry.mirror_share)}{/if}
              </td>
              <td class="reasons">
                {#if !(entry.blocked_by ?? []).length}
                  <span class="ok">nothing — this one is buildable</span>
                {:else}
                  <ul>
                    {#each entry.blocked_by as reason}
                      <li>{reason}</li>
                    {/each}
                  </ul>
                {/if}
              </td>
              <td>
                <Link to={`/promotions/${entry.proposal}`}>Open the evidence →</Link>
              </td>
            </tr>
          {/each}
        </tbody>
      </table>
    {/if}
  </section>

  <section class="second">
    <h2>Decided, and still on the queue</h2>
    <p class="said">
      An entry carrying a decision that has not produced a build. A rejection and a
      first approval under four eyes both land here, which is why this list overlaps
      the one above rather than complementing it. An entry whose build *was*
      requested has left the queue entirely and is reached by its own id.
    </p>
    {#if !data.decided.length}
      <p class="none">
        Nobody has decided anything on the queue. That is an absence of decisions,
        not a queue of rejections.
      </p>
    {:else}
      <table>
        <thead>
          <tr><th>candidate</th><th>class</th><th>decisions</th><th>blocked by</th><th></th></tr>
        </thead>
        <tbody>
          {#each data.decided as entry (entry.proposal)}
            <tr>
              <td>
                <Link to={`/units/${entry.candidate}`}>
                  <code title={entry.candidate}>{short(entry.candidate)}</code>
                </Link>
              </td>
              <td><span class="chip">{entry.class}</span></td>
              <td>{entry.decisions}</td>
              <td class="reasons">
                {#if !(entry.blocked_by ?? []).length}
                  <span class="ok">nothing</span>
                {:else}
                  <ul>
                    {#each entry.blocked_by as reason}
                      <li>{reason}</li>
                    {/each}
                  </ul>
                {/if}
              </td>
              <td><Link to={`/promotions/${entry.proposal}`}>who decided, and under what →</Link></td>
            </tr>
          {/each}
        </tbody>
      </table>
    {/if}
  </section>
{/if}

<style>
  .head {
    margin-bottom: var(--s4);
  }
  .question {
    max-width: 86ch;
    margin: var(--s2) 0 0;
    color: var(--fg-3);
    font-size: var(--t-sm);
    line-height: 1.55;
  }
  h2 {
    font-size: var(--t-xs);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-3);
    font-weight: 500;
    margin: 0 0 var(--s3);
  }
  .second {
    margin-top: var(--s7);
    padding-top: var(--s4);
    border-top: 1px solid var(--line);
  }
  .said {
    max-width: 86ch;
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
  .chip {
    background: var(--surface-2);
    border: 1px solid var(--line);
    border-radius: 99px;
    padding: 0 var(--s2);
    color: var(--fg-2);
    font-size: var(--t-xs);
  }

  .counts {
    display: flex;
    flex-wrap: wrap;
    gap: var(--s1) var(--s3);
  }
  .pass {
    color: var(--ok);
  }
  .fail {
    color: var(--bad);
  }
  .inconclusive {
    color: var(--warn);
  }
  /* Absence, drawn as absence rather than as a verdict: nothing has run is not a
     colour on the pass/fail scale. */
  .absent {
    color: var(--fg-3);
    font-style: italic;
  }
  .thinword {
    color: var(--warn);
    font-size: var(--t-xs);
    letter-spacing: 0.04em;
    text-transform: uppercase;
  }

  .reasons ul {
    list-style: none;
    padding: 0;
    margin: 0;
  }
  .reasons li {
    color: var(--warn);
    line-height: 1.5;
  }
  .reasons li + li {
    margin-top: var(--s1);
  }
  .ok {
    color: var(--ok);
  }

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
  .muted {
    color: var(--fg-3);
  }
</style>
