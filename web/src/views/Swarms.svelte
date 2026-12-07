<script>
  // Live members: who is serving, and who is being measured.
  //
  // The internal cohort is shown as what it is — locked candidates measured on the
  // live system, with the capacity they get and how often they were preempted. One
  // table holding both would read as clients reaching them, which is the one thing
  // that is never true of an `internal` member.
  //
  // **One read.** `GET /deployments` answers full `DeploymentView`s, members
  // included (`crates/s1/src/readmodel.rs`), so the separate
  // `/deployments/{root}/members` fetch this view used to make bought a second
  // `as of` time for an answer the first request already held. Capacity reads the
  // same resource.
  //
  // **Drain is a policy edit, not a dispatch.** `POST /deployments/{root}/drain`
  // sets this deployment's *draft* state to `draining` and its share to zero
  // (`crates/s1/src/service.rs`: `drain_member`). Nothing is in force until an admin
  // signs the policy and each instance pulls it, so the outcome says so and links to
  // the page that signs. A control that said "drained" would be claiming an effect
  // S1 cannot have: S2 pulls.
  import Link from '../lib/components/Link.svelte'
  import Panel from '../lib/components/Panel.svelte'
  import Refusal from '../lib/components/Refusal.svelte'
  import Distribution from '../lib/Distribution.svelte'
  import { drainMember, listDeployments } from '../lib/api/routes.js'
  import { resource } from '../lib/stores/resource.js'
  import { pct, short } from '../lib/api/format.js'

  const fleet = resource(listDeployments, {
    interest: ['telemetry_gap', 'cold_start', 'approved'],
    every: 10000,
  })

  /** The bundle on screen, or null for "the first one". */
  let selected = null

  function chosen(list) {
    return (list ?? []).find((deployment) => deployment.bundle === selected) ?? (list ?? [])[0]
  }

  // The drain act's own state. Not a role check: the button is live whatever the
  // session holds, the request is sent, and whatever came back is rendered — the
  // refusal names the role it would need and a greyed-out button does not (rule 3).
  let draining = false
  /** @type {string | null} */
  let drained = null
  /** @type {any} */
  let refused = null
  /** @type {string | null} */
  let lastRoot = null

  async function drain(root) {
    lastRoot = root
    draining = true
    drained = null
    refused = null
    try {
      const answer = await drainMember(root)
      drained = answer.next ?? 'the draft was edited; issue the policy to put it in force'
    } catch (error) {
      refused = error
    } finally {
      draining = false
    }
  }

  /** The members of one exposure, in the order the read model lists them. */
  const cohort = (deployment, front) =>
    (deployment.members ?? []).filter((member) => (member.exposure === 'front') === front)
</script>

<header class="head">
  <h1>Live members</h1>
  <p class="question">
    Who is serving, which candidates are being measured on the live system, and what
    is each one's fitness with its <code>n</code>? Every figure below is a live
    measurement, so none of them is rendered without the sample count it rests on.
  </p>
</header>

{#if $fleet.data && $fleet.data.deployments.length > 1}
  <label class="pick">
    deployment
    <select bind:value={selected}>
      {#each $fleet.data.deployments as option}
        <option value={option.bundle}>{short(option.bundle)}</option>
      {/each}
    </select>
  </label>
{/if}

<div class="tables">
  <Panel
    title="Serving"
    state={$fleet}
    act="read /deployments"
    retry={fleet.reload}
    let:data
  >
    {@const deployment = chosen(data.deployments)}
    {#if !deployment}
      <!-- Absent, not zero: nothing has registered, so there is no cohort to show
           rather than a cohort of none. -->
      <p class="none">
        No deployment is registered on this node. A member appears here once an
        instance has signed telemetry naming it.
      </p>
    {:else}
      {@const front = cohort(deployment, true)}
      <p class="said">
        deployment <code title={deployment.bundle}>{short(deployment.bundle)}</code>
      </p>
      {#if !front.length}
        <p class="none">No member is serving traffic in this deployment.</p>
      {:else}
        <div class="scroll">
          <table>
            <thead>
              <tr>
                <th>member</th>
                <th>slot</th>
                <th class="num">share</th>
                <th>requests</th>
                <th class="num">preempted</th>
                <th>live fitness</th>
              </tr>
            </thead>
            <tbody>
              {#each front as member}
                <tr>
                  <td><code title={member.member}>{short(member.member)}</code></td>
                  <!-- A withheld field and an unoccupied slot are absences, and
                       `obs::scrub` suppresses rather than zeroes: `—`, never `0%`. -->
                  <td>{member.slot || '—'}</td>
                  <td class="num">{pct(member.share)}</td>
                  <td>
                    {#each Object.entries(member.requests_by_class ?? {}) as [cls, count]}
                      <span class="chip">{cls}: {count}</span>
                    {:else}
                      <span class="none">no request recorded</span>
                    {/each}
                  </td>
                  <td class="num">{member.preempted == null ? '—' : member.preempted}</td>
                  <td>
                    {#each member.fitness ?? [] as record}
                      <div class="metric">
                        <code title={record.metric}>{short(record.metric)}</code>
                        <Distribution distribution={record.distribution} n={record.n} />
                      </div>
                    {:else}
                      <span class="none">nothing measured yet</span>
                    {/each}
                  </td>
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
      {/if}

      <!-- The one act on this page. Live for every role; the service decides. -->
      <div class="act">
        <button disabled={draining} on:click={() => drain(deployment.bundle)}>
          Drain this deployment
        </button>
        <span class="hint">
          drain · needs operator. It edits the policy draft — state
          <code>draining</code>, share zero — and nothing is in force until it is
          signed.
        </span>
      </div>
      {#if refused && lastRoot === deployment.bundle}
        <Refusal
          error={refused}
          act="drain {short(deployment.bundle)}"
          retry={() => drain(deployment.bundle)}
        />
      {:else if drained && lastRoot === deployment.bundle}
        <p class="done">
          {drained}
          <Link to="/allocation">Allocation — the diff against what is in force, and who signs</Link>
        </p>
      {/if}
    {/if}
  </Panel>

  <Panel
    title="Internal cohort"
    state={$fleet}
    act="read /deployments"
    retry={fleet.reload}
    let:data
  >
    {@const deployment = chosen(data.deployments)}
    <p class="said">
      Locked candidates measured on the live system. They serve no client, nothing
      they produce is stored, and they are preempted whenever front-facing traffic
      needs the capacity.
    </p>
    {#if !deployment}
      <p class="none">No deployment is registered on this node.</p>
    {:else}
      {@const internal = cohort(deployment, false)}
      {#if !internal.length}
        <p class="none">No candidate is being measured on this deployment.</p>
      {:else}
        <div class="scroll">
          <table>
            <thead>
              <tr>
                <th>candidate</th>
                <th class="num">capacity</th>
                <th>runs</th>
                <th class="num">preempted</th>
                <th>live fitness</th>
              </tr>
            </thead>
            <tbody>
              {#each internal as member}
                <tr>
                  <td><code title={member.member}>{short(member.member)}</code></td>
                  <td class="num">{pct(member.share)}</td>
                  <td>
                    {#each Object.entries(member.requests_by_class ?? {}) as [cls, count]}
                      <span class="chip">{cls}: {count}</span>
                    {:else}
                      <span class="none">no run recorded</span>
                    {/each}
                  </td>
                  <td class="num">{member.preempted == null ? '—' : member.preempted}</td>
                  <td>
                    {#each member.fitness ?? [] as record}
                      <div class="metric">
                        <code title={record.metric}>{short(record.metric)}</code>
                        <Distribution distribution={record.distribution} n={record.n} />
                      </div>
                    {:else}
                      <span class="none">nothing measured yet</span>
                    {/each}
                  </td>
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
      {/if}
    {/if}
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

  .pick {
    display: block;
    margin-bottom: var(--s4);
    color: var(--fg-3);
    font-size: var(--t-sm);
  }

  /* Two tables stacked, not side by side: the point of separating them is that the
     internal cohort is *not* the same kind of row, and two columns would invite
     reading across. */
  .tables {
    display: grid;
    gap: var(--s4);
  }

  .said {
    margin: 0 0 var(--s3);
    color: var(--fg-3);
    font-size: var(--t-sm);
    max-width: 72ch;
  }

  .scroll {
    overflow-x: auto;
  }
  table {
    border-collapse: collapse;
    width: 100%;
    font-size: var(--t-sm);
  }
  th {
    text-align: left;
    font-weight: 500;
    color: var(--fg-3);
    font-size: var(--t-xs);
    letter-spacing: 0.06em;
    text-transform: uppercase;
    white-space: nowrap;
    padding: 0 var(--s3) var(--s2) 0;
    border-bottom: 1px solid var(--line-strong);
  }
  td {
    padding: var(--s2) var(--s3) var(--s2) 0;
    border-bottom: 1px solid var(--line);
    vertical-align: top;
  }
  tbody tr:last-child td {
    border-bottom: 0;
  }
  /* Live fitness is last and widest, so it takes the slack: at desk width the
     other five columns would otherwise spread across the panel and a row would be
     read in two halves. */
  th:last-child,
  td:last-child {
    width: 100%;
  }
  .num {
    text-align: right;
    padding-right: var(--s4);
  }

  .chip {
    display: inline-block;
    background: var(--surface-2);
    border-radius: var(--radius-sm);
    padding: 0 0.35em;
    margin-right: 0.3em;
  }
  .metric {
    display: flex;
    gap: var(--s2);
    align-items: baseline;
  }

  .act {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: var(--s2) var(--s3);
    padding-top: var(--s4);
  }
  /* Annotation, derived from the service's own answer and never a reason to hide
     the control: "drain · needs operator" tells the reader what to expect while
     leaving the button live (rule 3). */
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

  /* Absence, drawn as absence: italic, recessive, never styled like a value. */
  .none {
    color: var(--fg-3);
    font-style: italic;
  }
</style>
