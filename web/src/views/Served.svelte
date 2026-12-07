<script>
  // The served surface: the deployment's public face.
  //
  // What the outside world can actually call, per protocol. This is the page a
  // caller's integration is checked against, so the schemas shown here are the ones
  // the front validates — not a copy maintained beside them.
  //
  // **One read, not two.** This used to fetch `/deployments` for the bundle list and
  // then `/deployments/{root}/functions` for the surface. `GET /deployments` already
  // answers full `DeploymentView`s — members, functions and the capacity ring
  // (`crates/s1/src/readmodel.rs`) — so the second request bought a second `as of`
  // time for an answer the first one already held, and a reader comparing this page
  // against Capacity was comparing two moments. Overview reads the same resource the
  // same way.
  import Panel from '../lib/components/Panel.svelte'
  import { listDeployments } from '../lib/api/routes.js'
  import { resource } from '../lib/stores/resource.js'
  import { pct, short } from '../lib/api/format.js'

  // `telemetry_gap` and `cold_start` are what change a deployment's surface from
  // this node's side; the surface itself changes when a bundle is incorporated,
  // which arrives as `approved`.
  const fleet = resource(listDeployments, {
    interest: ['approved', 'telemetry_gap', 'cold_start'],
    every: 15000,
  })

  /** The bundle whose surface is on screen, or null for "the first one". */
  let selected = null

  /** The deployment the selection names, falling back to the first. */
  function chosen(list) {
    return (list ?? []).find((deployment) => deployment.bundle === selected) ?? (list ?? [])[0]
  }
</script>

<header class="head">
  <h1>Served surface</h1>
  <p class="question">
    What can the outside world actually call, per protocol, against which schemas?
    Every row is one advertised function as a caller reaches it, and the input and
    output schemas are the ones the front validates against.
  </p>
</header>

<Panel
  title="Advertised functions"
  state={$fleet}
  act="read /deployments"
  retry={fleet.reload}
  let:data
>
  {@const deployment = chosen(data.deployments)}
  {#if !deployment}
    <!-- Absent, not zero: a node with no deployment advertises nothing because
         nothing has registered, which is a different claim from a bundle that
         advertises no function. -->
    <p class="none">
      No deployment is registered on this node, so there is no surface to show — not
      a deployment serving nothing.
    </p>
  {:else}
    {@const rows = deployment.functions ?? []}
    {#if data.deployments.length > 1}
      <label class="pick">
        deployment
        <select bind:value={selected}>
          {#each data.deployments as option}
            <option value={option.bundle}>{short(option.bundle)}</option>
          {/each}
        </select>
      </label>
    {:else}
      <p class="said">
        <code title={deployment.bundle}>{short(deployment.bundle)}</code>, served by
        {deployment.instances.join(', ') || 'no instance'}.
      </p>
    {/if}

    {#if !rows.length}
      <!-- A known gap, named rather than drawn as an empty table:
           `Projections::set_surface` has no caller outside a test, so this array is
           empty in every running S1 whatever the deployment actually serves. The
           surface a caller reaches is not zero functions; it is unknown from here. -->
      <p class="none">
        <code>Projections::set_surface</code> has no caller outside a test, so no
        running S1 fills this projection. What this bundle advertises is unknown from
        here rather than nothing.
      </p>
    {:else}
      <div class="scroll">
        <table>
          <thead>
            <tr>
              <th>protocol</th>
              <th>advertised as</th>
              <th>endpoint</th>
              <th>scope</th>
              <th>timeout</th>
              <th>in → out</th>
              <th>adapter</th>
              <th>auth</th>
              <th>quota</th>
              <th>isolation</th>
              <th>state</th>
              <th class="num">share</th>
            </tr>
          </thead>
          <tbody>
            {#each rows as fn}
              <tr>
                <td><code>{fn.protocol}</code></td>
                <td><strong>{fn.advertised_as}</strong></td>
                <td><code>{fn.endpoint}</code></td>
                <td>{fn.descriptor.scope}</td>
                <!-- Absent, not zero: no timeout configured is not a timeout of
                     nothing, and `format.js` answers `—` rather than a figure. -->
                <td class="num">{fn.descriptor.timeout_ms == null ? '—' : `${fn.descriptor.timeout_ms}ms`}</td>
                <td>
                  <code title={fn.descriptor.input}>{short(fn.descriptor.input)}</code>
                  <span class="arrow">→</span>
                  <code title={fn.descriptor.output}>{short(fn.descriptor.output)}</code>
                </td>
                <td>{fn.adapter}@{fn.adapter_version}</td>
                <td>{fn.auth_mode}</td>
                <td class="num">{fn.quota_per_caller == null ? 'none' : fn.quota_per_caller}</td>
                <td>{fn.isolation_level}</td>
                <td>{fn.deploy_state}</td>
                <td class="num">{pct(fn.traffic_share)}</td>
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
    {/if}
  {/if}
</Panel>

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

  .pick,
  .said {
    display: block;
    margin: 0 0 var(--s4);
    color: var(--fg-3);
    font-size: var(--t-sm);
  }

  /* The table is twelve columns of a caller's contract and it is read left to
     right, so it scrolls in its own box rather than wrapping cells that have to
     line up. */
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
    white-space: nowrap;
  }
  tbody tr:last-child td {
    border-bottom: 0;
  }
  .num {
    text-align: right;
    padding-right: var(--s4);
  }
  .arrow {
    color: var(--fg-3);
  }
  .none {
    color: var(--fg-3);
    font-style: italic;
    max-width: 72ch;
    margin: 0;
  }
</style>
