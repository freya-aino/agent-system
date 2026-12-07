<script>
  // Allocation: shares, states and the capacity *bounds*.
  //
  // Issuing produces a new signed `DeploymentPolicy` that each instance pulls on its
  // next feed interval. This page therefore shows three things a console that called
  // production would not need: the diff against what is in force, who signed it, and
  // which instances have actually picked it up. Adoption lag is how you learn a
  // policy did not land.
  //
  // The capacity controller itself is not editable here. It is a closed loop inside
  // each deployment; what a human sets are its bounds, and an operator fighting a
  // controller at a 30-second round trip would lose.
  //
  // Two notes on the port off `Fetch.svelte`:
  //
  // - The read is a `resource`, so it is refetched by any mutation this client sends
  //   — including a drain issued from Live members, which edits this draft and
  //   nothing else. On `Fetch`'s 20-second timer the form showed a draft that was
  //   already superseded for up to twenty seconds after the click that superseded it.
  // - No event kind is appended when a policy is issued, so there is no interest set
  //   to declare. This resource rests on the mutation channel and the timer, and says
  //   so rather than claiming a kind that would never arrive.
  //
  // The form is `Draft.svelte` and not this file's slot body, for a reason worth
  // reading before moving it back: see that component's own note.
  import Panel from '../lib/components/Panel.svelte'
  import Refusal from '../lib/components/Refusal.svelte'
  import Draft from './Draft.svelte'
  import { getPolicy, setAutoIncorporate } from '../lib/api/routes.js'
  import { resource } from '../lib/stores/resource.js'
  import { short, ts } from '../lib/api/format.js'

  const allocation = resource(getPolicy, { every: 20000 })

  // The six change classes the promotion policy defines
  // (`crates/promotion/src/policy.rs`: `ChangeClass::as_str`). Named here because
  // the switch is per class and the service refuses a body without one.
  const CHANGE_CLASSES = [
    'cohort_admission',
    'lineage_internal',
    'size_increase',
    'new_function',
    'schema_change',
    'router_replacement',
  ]

  let changeClass = CHANGE_CLASSES[0]
  let handing = false
  /** @type {string | null} */
  let handed = null
  /** @type {any} */
  let handRefused = null
  /** @type {boolean} */
  let wanted = true

  async function hand(enabled) {
    wanted = enabled
    handing = true
    handed = null
    handRefused = null
    try {
      const answer = await setAutoIncorporate(changeClass, enabled)
      handed = `${answer.change_class}: auto-incorporate ${answer.enabled ? 'on' : 'off'}`
    } catch (error) {
      handRefused = error
    } finally {
      handing = false
    }
  }
</script>

<header class="head">
  <h1>Allocation</h1>
  <p class="question">
    What shares and bounds are in force, what would change, who signed it, and which
    instances have picked it up? S2 <strong>pulls</strong>: there is no inbound
    control path into a deployment, so signing a policy is the whole of the act and
    adoption is a separate fact.
  </p>
</header>

<div class="panels">
  <Panel
    title="In force"
    state={$allocation}
    act="read /policy"
    retry={allocation.reload}
    source="the log, through /policy"
    attention={$allocation.data && $allocation.data.adoption
      ? $allocation.data.adoption.pending.length > 0
      : false}
    let:data
  >
    {#if !data.in_force}
      <!-- Absent, not zero: nothing has been signed, so the deployments pull
           nothing and run on local config. That is not a policy allocating zero. -->
      <p class="none">
        No policy has been issued. Deployments run on local config, which is an
        absent policy and not one allocating nothing.
      </p>
    {:else}
      <p class="figure">
        <strong>v{data.in_force.version}</strong>
        <span class="cap">
          in force · signed by <code title={data.in_force.signature.sig}
            >{data.in_force.signature.key_id}</code
          >
          · policy <code title={data.in_force.policy_id}>{short(data.in_force.policy_id)}</code>
          · issued {ts(data.in_force.issued_at)}
        </span>
      </p>
      {#if data.adoption && data.adoption.adopted_by.length + data.adoption.pending.length > 0}
        <p class="said">
          picked up v{data.adoption.version}: {data.adoption.adopted_by.join(', ') ||
            'no instance yet'}
          {#if data.adoption.pending.length}
            <span class="warn">
              — still on an older version: {data.adoption.pending.join(', ')}. S2
              pulls, so adoption lag is how you learn a policy did not land.
            </span>
          {/if}
        </p>
      {:else}
        <!-- Absent, not zero: no instance has told this node which version it holds,
             which is a different claim from every instance being behind. -->
        <p class="none">
          No instance has reported a version, so adoption is unknown rather than nil.
        </p>
      {/if}
    {/if}
  </Panel>

  <Panel
    title="Draft"
    state={$allocation}
    act="read /policy"
    retry={allocation.reload}
    source="the log, through /policy"
    let:data
  >
    <Draft {data} />
  </Panel>

  <!-- The admin act that is not a policy: whether an approved proposal incorporates
       itself. Its own panel, because it is signed by nobody and takes effect at
       once — unlike everything else on this page. -->
  <section class="panel">
    <h2>Auto-incorporate</h2>
    <p class="said">
      Whether an approved proposal of a change class incorporates itself. It is an
      admin act and it is audited as one: the service appends an <code>approved</code>
      event naming the class, the new setting and the actor.
    </p>
    <!-- Absent, with its reason. No read model publishes this switch: `/policy`
         answers `in_force`, `draft`, `diff` and `adoption`, and `/healthz` answers
         `four_eyes` and not this. Rendering "off" would be a measurement of
         something nothing here measured. -->
    <p class="none">
      No read model reports the current setting — <code>/policy</code> does not carry
      it and <code>/healthz</code> does not either. What it was last set to is in the
      log, as the <code>approved</code> event that set it.
    </p>
    <div class="act">
      <label>
        change class
        <select bind:value={changeClass}>
          {#each CHANGE_CLASSES as name}
            <option value={name}>{name}</option>
          {/each}
        </select>
      </label>
      <button disabled={handing} on:click={() => hand(true)}>Turn auto-incorporate on</button>
      <button class="ghost" disabled={handing} on:click={() => hand(false)}>
        Turn auto-incorporate off
      </button>
      <span class="hint">
        set auto-incorporate · needs admin. With it on, nobody decides this class
        again — four eyes stops applying to it.
      </span>
    </div>
    {#if handRefused}
      <Refusal
        error={handRefused}
        act="set auto-incorporate {wanted ? 'on' : 'off'} for {changeClass}"
        retry={() => hand(wanted)}
      />
    {:else if handed}
      <p class="done">{handed}. The log holds the event that says who did it.</p>
    {/if}
  </section>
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

  /* Stacked, in the order the act is performed: what is in force, what would
     change, and then the one switch that is not a policy at all. */
  .panels {
    display: grid;
    gap: var(--s4);
  }

  /* The auto-incorporate panel is not over a resource — there is no read model for
     it — so it is the frame without `Panel`'s projection line, which would be a
     sentence about a read nobody made. */
  .panel {
    display: flex;
    flex-direction: column;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius-sm);
    padding: var(--s4);
    min-width: 0;
  }
  h2 {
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
    max-width: 78ch;
  }

  .act {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: var(--s2) var(--s3);
    padding-top: var(--s2);
  }
  .act label {
    display: flex;
    align-items: baseline;
    gap: var(--s2);
    color: var(--fg-3);
    font-size: var(--t-sm);
  }
  .ghost {
    background: none;
  }
  .hint {
    color: var(--fg-3);
    font-size: var(--t-xs);
    max-width: 60ch;
  }
  .done {
    margin: var(--s3) 0 0;
    color: var(--fg-2);
    font-size: var(--t-sm);
  }

  .warn {
    color: var(--warn);
  }
  .none {
    color: var(--fg-3);
    font-style: italic;
    max-width: 78ch;
    margin: 0 0 var(--s3);
  }
</style>
