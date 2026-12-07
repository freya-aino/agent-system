<script>
  // The policy draft form, as its own component — and that is the whole point.
  //
  // This used to live inside `Allocation.svelte`'s `<Fetch>` slot, seeding its
  // `draft` from a function called in the slot's own `{#if}` condition. That
  // cannot work, and it took the entire app down with it: Svelte hands slot
  // content a **copy** of the parent's context (`get_slot_context` does
  // `$$scope.ctx.slice()`), so a `$$invalidate` from inside a slot expression
  // writes the parent's context and not the snapshot the rest of that render is
  // reading. The condition saw the fresh object, the `{#each}` four lines later
  // still saw `null`, and `null.deployments` threw during create — which aborts
  // the render of the one root component the SPA has. Every later nav click then
  // did nothing, so the symptom was a frozen interface rather than a broken page.
  //
  // A prop has none of that problem: `data` arrives through `$$props`, the draft
  // is this component's own state, and the seeding happens in the instance body
  // before the fragment exists.
  import Refusal from '../lib/components/Refusal.svelte'
  import { putPolicy } from '../lib/api/routes.js'
  import { pct, short, ts } from '../lib/api/format.js'

  /** The `/policy` read model: `{in_force, draft, diff, adoption}`. */
  export let data

  // The defaults bundle.md fixes (contracts: CapacityPolicy::default). A fresh
  // deployment has issued no policy, so there is nothing to copy from and the form
  // still has to render: without these the nested `slo` is undefined and the first
  // binding throws before anything is drawn.
  const DEFAULT_CAPACITY = {
    slo: { metric: 'ttft_ms', target_p99: 2000 },
    front_reserve: 0.8,
    internal_max: 0.2,
    internal_min: 0.0,
    shadow_share: 0.05,
    preempt_grace_ms: 1000,
  }

  /** Seed from what is in force. Deep, not shallow: a spread would share the
   *  nested `slo` with the object the poll replaces, so editing the SLO target
   *  would mutate the fetched read model and the next read would discard the edit. */
  function seed(source) {
    const from = source.draft ?? source.in_force ?? {}
    const capacity = from.capacity ?? {}
    return {
      deployments: (from.deployments ?? []).map((d) => ({ ...d })),
      capacity: {
        ...DEFAULT_CAPACITY,
        ...capacity,
        slo: { ...DEFAULT_CAPACITY.slo, ...(capacity.slo ?? {}) },
      },
    }
  }

  /**
   * Which draft the form is holding.
   *
   * Re-seeding is tied to this rather than to the arrival of a read, because the
   * read arrives every 20 seconds and on every mutation this client sends. Seeding
   * on each one would discard whatever the operator had typed; seeding on none
   * would leave the form on a draft the service has replaced — which is exactly
   * what a drain from Live members does, since it edits this draft and nothing
   * else.
   */
  const identity = (source) =>
    `${source.in_force ? source.in_force.version : 'none'}/${
      source.draft ? source.draft.edited_at : 'none'
    }`

  let held = identity(data)
  let draft = seed(data)
  $: if (identity(data) !== held) {
    held = identity(data)
    draft = seed(data)
  }

  /** What the service answered, kept apart from what it refused. */
  let busy = false
  /** @type {string | null} */
  let issued = null
  /** @type {any} */
  let refused = null

  async function save() {
    busy = true
    issued = null
    refused = null
    try {
      const result = await putPolicy(draft.deployments, draft.capacity)
      issued = `signed v${result.policy.version} with key ${result.policy.signature.key_id} — ${result.delivery}`
    } catch (error) {
      // Kept whole, not reduced to a message: the `code`, the status and the role
      // it would need are all the service's and all three decide what the reader
      // does next (rules 3 and 5).
      refused = error
    } finally {
      busy = false
    }
  }
</script>

{#if !draft.deployments.length}
  <!-- Absent, not zero: there is no deployment to give a share to, so the table
       would be an empty promise rather than an empty state. -->
  <p class="none">
    No deployment is registered, so there are no shares to divide. The capacity
    bounds below still apply to whatever registers next.
  </p>
{:else}
  <table>
    <thead>
      <tr><th>deployment</th><th>state</th><th class="num">share</th></tr>
    </thead>
    <tbody>
      {#each draft.deployments as deployment}
        <tr>
          <td><code title={deployment.root}>{short(deployment.root)}</code></td>
          <td>
            <select bind:value={deployment.state}>
              {#each ['shadow', 'canary', 'active', 'draining', 'retired', 'quarantined'] as state}
                <option value={state}>{state}</option>
              {/each}
            </select>
          </td>
          <td class="num">
            <input type="number" min="0" max="1" step="0.01" bind:value={deployment.share} />
            <span class="muted">{pct(deployment.share)}</span>
          </td>
        </tr>
      {/each}
    </tbody>
  </table>
{/if}

<h3>Capacity bounds</h3>
<p class="muted">
  The controller's bounds, not its decisions: it is local to each deployment and
  reacts immediately, which is why this page cannot set the share per request.
</p>
<div class="bounds">
  <label>
    SLO target p99 (ms)
    <input type="number" min="1" bind:value={draft.capacity.slo.target_p99} />
  </label>
  <label>
    front-facing reserve
    <input type="number" min="0" max="1" step="0.05" bind:value={draft.capacity.front_reserve} />
  </label>
  <label>
    internal ceiling
    <input type="number" min="0" max="1" step="0.05" bind:value={draft.capacity.internal_max} />
  </label>
  <label>
    internal floor
    <input type="number" min="0" max="1" step="0.05" bind:value={draft.capacity.internal_min} />
  </label>
  <label>
    shadow share
    <input type="number" min="0" max="1" step="0.01" bind:value={draft.capacity.shadow_share} />
  </label>
  <label>
    preempt grace (ms)
    <input type="number" min="0" bind:value={draft.capacity.preempt_grace_ms} />
  </label>
</div>

{#if data.draft && data.draft.edited_by}
  <p class="muted">
    The draft on the service was last edited by {data.draft.edited_by}, {ts(
      data.draft.edited_at,
    )}. A drain from Live members edits it too.
  </p>
{/if}

<!-- The diff, and not the new value alone: what changes is the act, and a reader
     comparing two full policies by eye is the failure mode this exists to avoid. -->
<h3>Diff against what is in force</h3>
{#if data.diff && data.diff.length}
  <ul class="diff">
    {#each data.diff as change}
      <li><code>{JSON.stringify(change)}</code></li>
    {/each}
  </ul>
{:else}
  <p class="none">
    Nothing differs from what is in force, so signing would issue the same policy
    under a new version.
  </p>
{/if}

<div class="act">
  <button disabled={busy} on:click={save}>Sign and publish</button>
  <button class="ghost" on:click={() => (draft = seed(data))}>Discard draft</button>
  <span class="hint">
    issue policy · needs admin. S2 pulls, so the effect is each instance's next feed
    interval and not this click.
  </span>
</div>

{#if refused}
  <Refusal error={refused} act="issue policy" retry={save} />
{:else if issued}
  <p class="done">{issued}</p>
{/if}

<style>
  .bounds {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(14rem, 1fr));
    gap: var(--s3);
    margin: var(--s3) 0 var(--s4);
  }
  .bounds label {
    display: flex;
    flex-direction: column;
    gap: var(--s1);
    font-size: var(--t-sm);
    color: var(--fg-3);
  }

  table {
    border-collapse: collapse;
    width: 100%;
    max-width: 44rem;
    font-size: var(--t-sm);
    margin-bottom: var(--s4);
  }
  th {
    text-align: left;
    font-weight: 500;
    color: var(--fg-3);
    font-size: var(--t-xs);
    letter-spacing: 0.06em;
    text-transform: uppercase;
    padding: 0 var(--s3) var(--s2) 0;
    border-bottom: 1px solid var(--line-strong);
  }
  td {
    padding: var(--s2) var(--s3) var(--s2) 0;
    border-bottom: 1px solid var(--line);
  }
  tbody tr:last-child td {
    border-bottom: 0;
  }
  .num {
    text-align: right;
    padding-right: var(--s4);
  }

  h3 {
    margin-top: var(--s4);
  }
  .diff {
    margin: var(--s2) 0 var(--s4);
    padding-left: var(--s5);
  }
  .diff li {
    font-size: var(--t-sm);
  }

  .act {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: var(--s2) var(--s3);
  }
  .ghost {
    background: none;
  }
  .hint {
    color: var(--fg-3);
    font-size: var(--t-xs);
    max-width: 56ch;
  }
  .done {
    margin: var(--s3) 0 0;
    color: var(--fg-2);
    font-size: var(--t-sm);
  }

  .muted {
    color: var(--fg-3);
    font-size: var(--t-sm);
  }
  .none {
    color: var(--fg-3);
    font-style: italic;
    max-width: 78ch;
  }
</style>
