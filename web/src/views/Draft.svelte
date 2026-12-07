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
  import { issuePolicy, short, pct } from '../lib/api.js'

  /** The `/policy` read model: `{in_force, draft, diff, adoption}`. */
  export let data
  /** Refetch, so a published policy is read back rather than assumed. */
  export let refresh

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
   *  nested `slo` with the object the 20 s poll replaces, so editing the SLO
   *  target would mutate the fetched read model and the next poll would discard
   *  the edit. */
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

  let draft = seed(data)
  let outcome = null
  let busy = false

  async function save() {
    busy = true
    outcome = null
    try {
      const result = await issuePolicy(draft.deployments, draft.capacity)
      outcome = {
        ok: true,
        text: `signed version ${result.policy.version} with key ${result.policy.signature.key_id}; ${result.delivery}`,
      }
      await refresh()
      // Only after the read-back: the draft is now whatever the service says is
      // in force, not what this form last held.
      draft = seed(data)
    } catch (error) {
      outcome = { ok: false, text: error.message }
    } finally {
      busy = false
    }
  }
</script>

{#if outcome}
  <p class={outcome.ok ? 'ok' : 'error'}>{outcome.text}</p>
{/if}

<h3>In force</h3>
{#if data.in_force}
  <p>
    version <strong>{data.in_force.version}</strong>, signed by
    <code>{data.in_force.signature.key_id}</code>, policy
    <code title={data.in_force.policy_id}>{short(data.in_force.policy_id)}</code>
  </p>
  {#if data.adoption}
    <p>
      picked up by: {data.adoption.adopted_by.join(', ') || 'no instance yet'}
      {#if data.adoption.pending.length}
        <span class="warn">
          — still on an older version: {data.adoption.pending.join(', ')}
        </span>
      {/if}
    </p>
  {/if}
{:else}
  <p class="muted">No policy has been issued. Deployments run on local config.</p>
{/if}

<h3>Draft</h3>
{#if !draft.deployments.length}
  <!-- Absent, not zero: there is no deployment to give a share to, so the table
       would be an empty promise rather than an empty state. -->
  <p class="muted">
    No deployment is registered, so there are no shares to divide. The capacity
    bounds below still apply to whatever registers next.
  </p>
{:else}
  <table>
    <thead>
      <tr><th>deployment</th><th>state</th><th>share</th></tr>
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
          <td>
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

{#if data.diff && data.diff.length}
  <h3>Diff against what is in force</h3>
  <ul class="diff">
    {#each data.diff as change}
      <li><code>{JSON.stringify(change)}</code></li>
    {/each}
  </ul>
{/if}

<button disabled={busy} on:click={save}>Sign and publish</button>
<button class="ghost" on:click={() => (draft = seed(data))}>Discard draft</button>

<style>
  .bounds {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(14rem, 1fr));
    gap: 0.75rem;
    margin: 1rem 0;
  }
  .bounds label {
    display: flex;
    flex-direction: column;
    gap: 0.2rem;
  }
  .diff li {
    font-size: 0.9em;
  }
  .warn {
    color: var(--warn);
  }
  .ghost {
    background: none;
  }
</style>
