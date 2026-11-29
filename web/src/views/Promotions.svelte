<script>
  // The incorporate workflow: the main thing this interface is for.
  //
  // A candidate is shown with its gate evidence split **live versus inbound**,
  // because a gate judged on production evidence and one judged on inbound
  // evaluation are different claims. Approve is disabled only when the *service*
  // says the proposal is blocked — never because of a role guess, since the refusal
  // is more informative than a greyed-out button.
  import Fetch from '../lib/Fetch.svelte'
  import { promotions, approve, reject, short } from '../lib/api.js'

  let note = ''
  let busy = null
  let outcome = null

  async function decide(id, which, refresh) {
    busy = id
    outcome = null
    try {
      const result = which === 'approve' ? await approve(id, note) : await reject(id, note)
      outcome = {
        ok: true,
        text:
          which === 'approve'
            ? // `build_requested` is what the service answers. This read
              // `result.build`, which no response carries, so every approval —
              // including one that queued a build — reported itself as still
              // blocked, by a list that was usually empty.
              result.build_requested
              ? 'approved; a build has been queued'
              : `approved; still blocked by: ${(result.blocked_by || []).join(', ') || 'nothing this response named'}`
            : 'rejected',
      }
      note = ''
      await refresh()
    } catch (error) {
      outcome = { ok: false, text: error.message }
    } finally {
      busy = null
    }
  }
</script>

<h2>Promotion queue</h2>
<p class="muted">
  Approving writes <code>approved{'{'}actor, evidence{'}'}</code> and triggers a
  build. That is how a proposed change reaches production; nothing here calls a
  deployment.
</p>

{#if outcome}
  <p class={outcome.ok ? 'ok' : 'error'}>{outcome.text}</p>
{/if}

<Fetch load={promotions} every={10000} let:data let:refresh>
  {#if !data.pending.length}
    <p class="muted">Nothing is waiting. The search keeps running regardless.</p>
  {:else}
    {#each data.pending as entry}
      <section class="proposal">
        <header>
          <h3><code title={entry.candidate}>{short(entry.candidate)}</code></h3>
          <span class="chip">{entry.class}</span>
          <span class="muted">proposal <code>{short(entry.proposal)}</code></span>
        </header>

        <dl>
          <dt>gates on inbound evaluation</dt>
          <dd>{entry.inbound_gates}</dd>
          <dt>gates on live evidence</dt>
          <dd>{entry.live_gates}</dd>
          <dt>decisions recorded</dt>
          <dd>{entry.decisions}</dd>
        </dl>

        <!-- What each required gate measured. One row per gate, because the
             judgement is per gate: a single number for "the effect" would hide
             which gate the candidate is actually stuck on. `statistic` against
             `threshold` is the comparison the gate made, and `n` is the evidence
             under it — a gate with no `n` has not measured anything yet, which is
             what `inconclusive` means and is said rather than drawn.

             A row with no verdict is a gate the class requires and nothing has
             run. It is listed, because it is the reason the candidate is blocked:
             a panel showing only the gates that answered would show four passes
             next to a "blocked by" line nobody could reconcile with them. -->
        {#if entry.effect && entry.effect.length}
          <table class="effect">
            <thead>
              <tr><th>gate</th><th>verdict</th><th>measured</th><th>against</th><th>evidence</th></tr>
            </thead>
            <tbody>
              {#each entry.effect as gate}
                <tr>
                  <td><code>{gate.gate}</code></td>
                  <td class={gate.result ?? 'muted'}>{gate.result ?? 'not run'}</td>
                  <td class="num">{gate.statistic == null ? '—' : gate.statistic.toFixed(3)}</td>
                  <td class="num">{gate.threshold == null ? '—' : gate.threshold.toFixed(3)}</td>
                  <td>
                    {#if gate.n == null}
                      <span class="muted">no evidence</span>
                    {:else}
                      <span class="num" class:thin={gate.n < 20}>n={gate.n}</span>
                    {/if}
                  </td>
                </tr>
              {/each}
            </tbody>
          </table>
        {:else}
          <p class="muted">No gate has judged this candidate yet.</p>
        {/if}

        {#if entry.blocked_by && entry.blocked_by.length}
          <p class="blocked">
            blocked by: {entry.blocked_by.join(', ')}
          </p>
        {/if}

        <div class="actions">
          <input placeholder="note (recorded with the decision)" bind:value={note} />
          <button
            disabled={busy === entry.proposal}
            on:click={() => decide(entry.proposal, 'approve', refresh)}>Approve</button
          >
          <button
            class="reject"
            disabled={busy === entry.proposal}
            on:click={() => decide(entry.proposal, 'reject', refresh)}>Reject</button
          >
        </div>
      </section>
    {/each}
  {/if}
</Fetch>

<style>
  .proposal {
    border: 1px solid var(--line);
    border-radius: 6px;
    padding: 1rem;
    margin: 1rem 0;
  }
  header {
    display: flex;
    align-items: baseline;
    gap: 0.75rem;
  }
  header h3 {
    margin: 0;
  }
  dl {
    display: grid;
    grid-template-columns: max-content 1fr;
    gap: 0.2rem 1rem;
    margin: 0.75rem 0;
  }
  dt {
    color: var(--muted);
  }
  .blocked {
    color: var(--warn);
  }
  table.effect {
    border-collapse: collapse;
    margin: 0.75rem 0;
    font-size: 0.95em;
  }
  table.effect th,
  table.effect td {
    text-align: left;
    padding: 0.15rem 0.9rem 0.15rem 0;
  }
  table.effect th {
    color: var(--muted);
    font-weight: 400;
  }
  .num {
    font-variant-numeric: tabular-nums;
  }
  .pass {
    color: var(--ok);
  }
  .fail {
    color: var(--bad);
  }
  /* Inconclusive is not a failure: a gate with too little evidence has not
     refused the candidate, it has not finished judging it. */
  .inconclusive {
    color: var(--warn);
  }
  /* Few replicates are marked, because the reader's confidence should track the
     evidence rather than the rendering. */
  .thin {
    color: var(--warn);
    font-weight: 600;
  }
  .muted {
    color: var(--muted);
  }
  .actions {
    display: flex;
    gap: 0.5rem;
  }
  .actions input {
    flex: 1;
  }
  .reject {
    border-color: var(--bad);
    color: var(--bad);
  }
  .chip {
    background: var(--chip);
    border-radius: 3px;
    padding: 0 0.35em;
  }
</style>
