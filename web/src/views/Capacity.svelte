<script>
  // The evaluation-versus-latency trade, made visible rather than inferred.
  //
  // Front-facing p99 against the target, the internal share the controller settled
  // on **and why**, preemptions, and sheds. Without the reason the series is a
  // mystery: a low internal share because the SLO is tight and a low one because
  // the ceiling is binding call for opposite actions.
  //
  // Every series on this page is the read model's ring and not the deployment's
  // history. `Projections::apply_envelope` drains the oldest sample once the ring
  // is full (`crates/s1/src/readmodel.rs`: `CAPACITY_WINDOW`), so a chart drawn from
  // it ends on the left at whatever the window happens to reach. That caveat is the
  // `bounded` prop on each panel now, which means it is rendered by the same
  // component that renders the read's age — one sentence, in one place, that a panel
  // cannot be written without.
  //
  // One read: `GET /deployments` answers the ring along with the members, so this
  // page and Live members are two readings of one resource rather than two polls of
  // the same bytes.
  import Panel from '../lib/components/Panel.svelte'
  import Spark from '../lib/Spark.svelte'
  import { listDeployments } from '../lib/api/routes.js'
  import { resource } from '../lib/stores/resource.js'
  import { ms, short } from '../lib/api/format.js'

  /** What the read model keeps per deployment (`crates/s1/src/readmodel.rs`). */
  const CAPACITY_WINDOW = 240

  const fleet = resource(listDeployments, {
    interest: ['telemetry_gap', 'cold_start', 'drift_detected'],
    every: 10000,
  })
</script>

<header class="head">
  <h1>Capacity</h1>
  <p class="question">
    Is front-facing p99 under target, how much capacity is internal work getting,
    and <strong>why</strong> did the controller settle there? The controller is a
    closed loop inside each deployment; what a human sets are its bounds, on
    Allocation.
  </p>
</header>

{#if !$fleet.data || !$fleet.data.deployments.length}
  <Panel
    title="Capacity and latency"
    state={$fleet}
    act="read /deployments"
    retry={fleet.reload}
  >
    <!-- Absent, not zero: capacity exists only where an instance signs telemetry.
         With none there is no share and no p99 — not a nothing-shed zero. -->
    <p class="none">
      No deployment is reporting. Capacity exists only where an instance signs
      telemetry, so there is no p99 and no share here rather than a p99 of nothing.
    </p>
  </Panel>
{:else}
  <div class="plates">
    {#each $fleet.data.deployments as deployment (deployment.bundle)}
      {@const series = deployment.capacity ?? []}
      {@const latest = series.at(-1)}
      <Panel
        title={`Capacity and latency · ${short(deployment.bundle)}`}
        state={$fleet}
        act="read /deployments"
        retry={fleet.reload}
        bounded={latest
          ? `${series.length} of the last ${CAPACITY_WINDOW} samples the read model keeps`
          : ''}
        attention={Boolean(latest && (latest.breaches > 0 || latest.shed > 0))}
      >
        <p class="said">
          instances {deployment.instances.join(', ') || 'none'} · telemetry through seq
          {deployment.last_seq}
        </p>

        {#if !latest}
          <!-- The deployment is registered and has reported nothing. That is a
               telemetry gap, not a deployment running at zero load. -->
          <p class="none">
            No capacity report yet. The ring is empty, so there is nothing to draw —
            what this deployment is doing is unknown from here.
          </p>
        {:else}
          <table>
            <tbody>
              <tr>
                <th>front-facing p99</th>
                <td>
                  <!-- The target is drawn, not described: the question is always
                       whether the line is under it. -->
                  <Spark
                    points={series.map((sample) => sample.observed_p99)}
                    target={latest.target_p99}
                    unit="ms"
                  />
                </td>
                <td class="note" class:bad={latest.observed_p99 > latest.target_p99}>
                  against a {Math.round(latest.target_p99)}ms target
                </td>
              </tr>
              <tr>
                <th>internal share</th>
                <td>
                  <Spark points={series.map((sample) => sample.internal_share * 100)} unit="%" />
                </td>
                <td class="note">
                  because <strong class="why">{latest.reason}</strong>
                </td>
              </tr>
              <tr>
                <th>preempted</th>
                <td><Spark points={series.map((sample) => sample.preempted)} /></td>
                <td class="note">
                  internal work stood down for front-facing traffic, in the last sample
                </td>
              </tr>
              <tr>
                <th>shed</th>
                <td><Spark points={series.map((sample) => sample.shed)} /></td>
                <td class="note" class:bad={latest.shed > 0}>
                  {latest.shed > 0
                    ? 'front-facing demand alone exceeded capacity'
                    : 'nothing shed: front-facing demand fitted'}
                </td>
              </tr>
              <tr>
                <th>SLO breaches</th>
                <td><Spark points={series.map((sample) => sample.breaches)} /></td>
                <td class="note" class:bad={latest.breaches > 0}>
                  {latest.breaches > 0
                    ? 'the target was missed in the last sample'
                    : 'the target held through the last sample'}
                </td>
              </tr>
            </tbody>
          </table>
        {/if}
      </Panel>
    {/each}
  </div>
{/if}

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

  /* One plate per deployment, stacked. Five series read against one shared target
     line is a lot of width; two plates side by side at desk width would put the
     same metric at two different scales a column apart. */
  .plates {
    display: grid;
    gap: var(--s4);
  }

  .said {
    margin: 0 0 var(--s3);
    color: var(--fg-3);
    font-size: var(--t-sm);
  }

  table {
    border-collapse: collapse;
  }
  th {
    text-align: left;
    font-weight: 500;
    color: var(--fg-3);
    font-size: var(--t-sm);
    white-space: nowrap;
    padding: var(--s1) var(--s4) var(--s1) 0;
    vertical-align: middle;
  }
  td {
    padding: var(--s1) var(--s4) var(--s1) 0;
    vertical-align: middle;
  }
  /* The sentence takes the slack, so the label, the series and the reading stay
     together instead of spreading across a desk-width row. */
  .note {
    color: var(--fg-3);
    font-size: var(--t-sm);
    width: 100%;
  }
  /* The cause, in the surface colour and not a warning colour: it is the sentence
     that decides which way to act, not a fault in itself. */
  .why {
    color: var(--fg-2);
    font-weight: 600;
  }
  .bad {
    color: var(--bad);
  }
  .none {
    color: var(--fg-3);
    font-style: italic;
    max-width: 72ch;
    margin: 0;
  }
</style>
