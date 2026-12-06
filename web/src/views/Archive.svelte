<script>
  // What the search has covered, and what it is ignoring.
  //
  // The archive is four-dimensional over 1,920 cells — num_nodes × cost_p50 ×
  // task_class_region × failure_mode_class — with bins that are deliberately not
  // uniform: Fibonacci-ish for counts, logarithmic for cost, one class per bin for
  // the class axes. It cannot be a flat heatmap, so two axes make the grid and the
  // other two make the facets, and **every facet plate is drawn at the same scale on
  // the same ground**. A plate fitted to its own range would make thirty plates look
  // comparable while measuring thirty different things.
  //
  // The one thing this view refuses, and the reason it is worth building at all: a
  // sequential colour ramp where an unreached cell is the dark end. Two thirds of
  // this grid has never been reached, and "not reached" is a different claim from
  // "reached and bad". Unreached cells are outside the ramp entirely — an outlined
  // ground square, never a value (SPEC.md rule 6).
  import Projection from '../lib/components/Projection.svelte'
  import Refusal from '../lib/components/Refusal.svelte'
  import { archive } from '../lib/api/routes.js'
  import { resource } from '../lib/stores/resource.js'
  import { short, pct } from '../lib/api/format.js'

  // `elite_replaced` is the heartbeat of this view: a cell changing hands is the
  // only thing that moves a number on this page.
  const cells = resource(archive, {
    interest: ['elite_replaced', 'pool_admitted', 'pool_evicted', 'generation'],
    every: 15000,
  })

  let selected = null
  /** Which axis pair makes the grid; the other pair makes the facets. */
  let gridAxes = 'task_class_region,failure_mode_class'

  /** Bin index for an axis name, out of a cell's `bins` array. */
  function at(cell, axes, name) {
    const i = axes.findIndex((a) => a.name === name)
    return i === -1 ? 0 : cell.bins[i]
  }

  /** Five steps, not a continuous ramp: a gradient invites reading a precision that
      an `n` of 7 cannot support. */
  function step(mean) {
    if (mean >= 0.8) return 'd5'
    if (mean >= 0.65) return 'd4'
    if (mean >= 0.5) return 'd3'
    if (mean >= 0.35) return 'd2'
    return 'd1'
  }

  /** The facets, as a grid of plates at one scale.
   *
   *  Built here rather than in the template because the shape is the whole argument:
   *  rows × cols are the facet axes, and each plate is a dense map of the grid axes.
   */
  function layout(data) {
    const axes = data.spec.axes
    const [gx, gy] = gridAxes.split(',')
    const facet = axes.filter((a) => a.name !== gx && a.name !== gy)
    const [fx, fy] = facet
    const plate = axes.filter((a) => a.name === gx || a.name === gy)
    const [px, py] = plate

    const byFacet = new Map()
    for (const cell of data.cells) {
      const key = `${at(cell, axes, fx.name)},${at(cell, axes, fy.name)}`
      if (!byFacet.has(key)) byFacet.set(key, new Map())
      byFacet.get(key).set(`${at(cell, axes, px.name)},${at(cell, axes, py.name)}`, cell)
    }

    const plates = []
    for (let y = 0; y < fy.cells; y += 1) {
      for (let x = 0; x < fx.cells; x += 1) {
        const held = byFacet.get(`${x},${y}`) ?? new Map()
        const marks = []
        for (let b = 0; b < py.cells; b += 1) {
          for (let a = 0; a < px.cells; a += 1) {
            marks.push(held.get(`${a},${b}`) ?? null)
          }
        }
        plates.push({
          key: `${x},${y}`,
          x,
          y,
          label: `${fx.bins[x]} · ${fy.bins[y]}`,
          occupied: held.size,
          total: px.cells * py.cells,
          marks,
        })
      }
    }
    return { plates, cols: fx.cells, px, py, fx, fy }
  }
</script>

<header class="head">
  <h1>Archive</h1>
  <div class="controls">
    <label>
      grid axes
      <select bind:value={gridAxes}>
        <option value="task_class_region,failure_mode_class">region × failure mode</option>
        <option value="num_nodes,cost_p50">num_nodes × cost</option>
        <option value="task_class_region,cost_p50">region × cost</option>
      </select>
    </label>
  </div>
</header>

{#if $cells.status === 'error'}
  <Refusal error={$cells.error} act="read the archive" retry={cells.reload} />
{:else if $cells.status === 'loading'}
  <p class="muted">Reading the archive…</p>
{:else if $cells.data}
  {@const data = $cells.data}
  {@const view = layout(data)}

  <Projection
    loadedAt={$cells.loadedAt}
    stale={$cells.stale}
    bounded={data.rebuilt
      ? null
      : 'not rebuilt at start-up, so this is coverage since this writer started'}
  />

  <section class="summary">
    <div class="figure">
      <strong>{data.coverage.occupied.toLocaleString()}</strong><span class="of"
        >/ {data.coverage.total.toLocaleString()}</span
      >
      <span class="cap">cells hold an elite</span>
    </div>
    <dl>
      <div><dt>covered</dt><dd>{pct(data.coverage.fraction)}</dd></div>
      <div>
        <dt>unreached</dt>
        <dd>{(data.coverage.total - data.coverage.occupied).toLocaleString()}</dd>
      </div>
      <div><dt>unscored</dt><dd>{data.unscored}</dd></div>
      <!-- The count the sheet draws. These two used to disagree: `unscored` counts
           a status, while a cell loses its figure whenever it has no distribution
           under the selection metric, which a committed entry can also lack. -->
      <div>
        <dt>no figure</dt>
        <dd class:warn={data.without_fitness > 0}>{data.without_fitness ?? 0}</dd>
      </div>
      <div><dt>islands</dt><dd>{data.spec.islands}</dd></div>
      <div><dt>generation</dt><dd>{data.generation}</dd></div>
    </dl>
  </section>

  {#if !data.cells.length}
    <p class="empty">
      No cell holds an elite yet. The archive fills as the population is measured;
      with no search configured, it stays empty and this is not a failure.
    </p>
  {:else}
    <div class="work">
    <section class="sheet" style="--cols:{view.cols}">
      <p class="axis">
        facets <strong>{view.fx.name}</strong> across · <strong>{view.fy.name}</strong> down
        — every plate <strong>{view.px.name}</strong> × <strong>{view.py.name}</strong>, one scale
        {#if data.metric}
          · figures under <strong title={data.metric}>{short(data.metric)}</strong>
        {/if}
      </p>
      <div class="plates">
        {#each view.plates as plate (plate.key)}
          <figure class="plate">
            <div
              class="grid"
              style="--px:{view.px.cells};--py:{view.py.cells}"
              role="img"
              aria-label={`${plate.occupied} of ${plate.total} cells hold an elite at ${plate.label}`}
            >
              {#each plate.marks as cell, i (i)}
                {#if cell === null}
                  <i class="c"></i>
                {:else if !cell.fitness}
                  <!-- Held, but no figure. Which absence it is decides the mark:
                       waiting to be measured is not the same as measured on some
                       other metric, and one grey square for both says neither. -->
                  <button
                    class="c nofigure"
                    class:other-metric={cell.absent === 'not_under_metric'}
                    class:on={selected && selected.cell === cell.cell}
                    title={`${cell.cell} — ${
                      cell.absent === 'not_under_metric'
                        ? 'measured, but not on this archive\u2019s metric'
                        : 'unscored \u2014 no record yet'
                    }`}
                    on:click={() => (selected = cell)}
                  ></button>
                {:else}
                  <button
                    class="c held {step(cell.fitness.mean)}"
                    class:thin={cell.fitness.n < 20}
                    class:on={selected && selected.cell === cell.cell}
                    title={`${cell.cell} — ${cell.fitness.mean.toFixed(3)} (n=${cell.fitness.n})`}
                    on:click={() => (selected = cell)}
                  ></button>
                {/if}
              {/each}
            </div>
            <figcaption>
              <span>{plate.label}</span>
              <span class="n">{plate.occupied}/{plate.total}</span>
            </figcaption>
          </figure>
        {/each}
      </div>
      <p class="legend">
        <span><i class="c held d4"></i> holds an elite</span>
        <span><i class="c held d4 thin"></i> thin, n&lt;20</span>
        <span><i class="c nofigure"></i> unscored — never measured</span>
        <span><i class="c nofigure other-metric"></i> measured, not on this metric</span>
        <span><i class="c"></i> unreached — ground, not a low value</span>
      </p>
    </section>

    <!-- The same fields in the same order, always, so comparing two cells is reading
         one card twice rather than hunting for where the number moved to. -->
    <aside class="detail">
      <h2>Selected cell</h2>
      {#if !selected}
        <p class="muted">
          Choose a cell. Its elite, the evidence that elite rests on, and how long it
          has held appear here.
        </p>
      {:else}
        <dl class="fields">
          <dt>cell</dt>
          <dd><code class="key">{selected.cell.split(';').join(';\n')}</code></dd>
          <dt>elite</dt>
          <dd><code title={selected.elite}>{short(selected.elite)}</code></dd>
          <dt>fitness</dt>
          <dd>
            {#if !selected.fitness}
              {#if selected.absent === 'not_under_metric'}
                <span class="none">
                  measured, but not under this archive's selection metric — so there
                  is nothing here that could be compared against the other cells,
                  which is not the same as a zero and not the same as unmeasured
                </span>
              {:else}
                <span class="none">unscored — no record yet, which is not a zero</span>
              {/if}
            {:else}
              <span class="mean">{selected.fitness.mean.toFixed(3)}</span>
              {#if selected.fitness.bootstrap_ci}
                <span class="ci"
                  >[{selected.fitness.bootstrap_ci.lo.toFixed(3)}, {selected.fitness.bootstrap_ci.hi.toFixed(
                    3,
                  )}]</span
                >
              {/if}
              <span class="n" class:thin={selected.fitness.n < 20}>n={selected.fitness.n}</span>
              {#if selected.fitness.n < 20}
                <span class="warnline">
                  Thin. The interval is wider than most differences you would read off it.
                </span>
              {/if}
            {/if}
          </dd>
          <dt>dwell</dt>
          <dd>{selected.dwell} generations, since {selected.since}</dd>
          <dt>island</dt>
          <dd>{selected.island}</dd>
          <dt>elite history</dt>
          <dd>{selected.history} of 8 <span class="muted">kept</span></dd>
        </dl>
      {/if}
    </aside>
    </div>
  {/if}
{/if}

<style>
  .head {
    display: flex;
    align-items: center;
    gap: var(--s4);
    margin-bottom: var(--s3);
  }
  .controls {
    margin-left: auto;
    display: flex;
    gap: var(--s3);
  }
  label {
    display: flex;
    align-items: center;
    gap: var(--s2);
    font-size: var(--t-xs);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-3);
  }
  select {
    font: inherit;
    font-size: var(--t-sm);
    text-transform: none;
    letter-spacing: 0;
    color: var(--fg);
    background: var(--surface-2);
    border: 1px solid var(--line);
    border-radius: var(--radius-sm);
    padding: var(--s1) var(--s2);
  }

  .summary {
    display: flex;
    align-items: flex-end;
    gap: var(--s6);
    padding: var(--s4) 0 var(--s5);
    border-bottom: 1px solid var(--line);
    margin-bottom: var(--s5);
  }
  .figure strong {
    font-size: var(--t-2xl);
    font-weight: 600;
    letter-spacing: -0.03em;
    line-height: 1;
  }
  .figure .of {
    font-size: var(--t-lg);
    color: var(--fg-3);
    margin-left: var(--s1);
  }
  .figure .cap {
    display: block;
    font-size: var(--t-xs);
    color: var(--fg-3);
    margin-top: var(--s2);
  }
  dl {
    display: flex;
    gap: var(--s5);
    margin: 0;
  }
  dt {
    font-size: var(--t-xs);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-3);
  }
  dd {
    margin: var(--s1) 0 0;
    font-size: var(--t-md);
    font-weight: 500;
  }

  .axis {
    font-size: var(--t-xs);
    color: var(--fg-3);
    margin: 0 0 var(--s3);
  }
  .axis strong {
    color: var(--fg-2);
    font-weight: 500;
    font-family: var(--mono);
    font-size: 0.95em;
  }

  .plates {
    display: grid;
    grid-template-columns: repeat(var(--cols), minmax(0, 1fr));
    gap: var(--s3);
  }
  .plate {
    margin: 0;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius-sm);
    padding: var(--s2);
  }
  .grid {
    display: grid;
    grid-template-columns: repeat(var(--px), minmax(0, 1fr));
    grid-template-rows: repeat(var(--py), minmax(0, 1fr));
    gap: 1px;
    aspect-ratio: var(--px) / var(--py);
  }
  /* One line, always: a caption that wraps makes its plate taller than its
     neighbours, and the whole claim of this sheet is that the plates are
     comparable because nothing about them differs. */
  figcaption {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: var(--s2);
    margin-top: var(--s2);
    font-size: var(--t-xs);
    color: var(--fg-3);
    white-space: nowrap;
  }
  figcaption span:first-child {
    overflow: hidden;
    text-overflow: ellipsis;
  }
  figcaption .n {
    flex: none;
    font-variant-numeric: tabular-nums;
  }

  /* An unreached cell is ground: outlined, never filled, and categorically not the
     dark end of the ramp the held cells use. */
  .c {
    display: block;
    width: 100%;
    height: 100%;
    min-height: 7px;
    padding: 0;
    border: 1px solid var(--line);
    background: transparent;
    border-radius: 1px;
  }
  button.c {
    cursor: pointer;
  }
  .held {
    border-color: transparent;
  }
  .d1 { background: var(--d1); }
  .d2 { background: var(--d2); }
  .d3 { background: var(--d3); }
  .d4 { background: var(--d4); }
  .d5 { background: var(--d5); }

  /* Thin evidence carries a second, non-hue channel so it survives a 7px cell and a
     colourblind reader: the mark is hollowed and ringed. */
  .thin {
    background: transparent;
    border: 1.5px solid var(--warn);
  }
  /* Never measured: a half mark, because half of what a cell should carry is
     there — the elite, and no figure for it. */
  .nofigure {
    border-color: transparent;
    background: linear-gradient(to top, var(--fg-3) 50%, transparent 50%);
    opacity: 0.6;
  }
  /* Measured on another metric: hatched rather than half, because the evidence
     exists and is simply not comparable on this sheet. */
  .nofigure.other-metric {
    opacity: 0.75;
    background: repeating-linear-gradient(
      45deg,
      var(--fg-3) 0 1px,
      transparent 1px 3px
    );
  }
  .on {
    outline: 2px solid var(--accent);
    outline-offset: 1px;
  }

  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: var(--s4);
    margin: var(--s4) 0 0;
    font-size: var(--t-xs);
    color: var(--fg-3);
  }
  .legend span {
    display: flex;
    align-items: center;
    gap: var(--s2);
  }
  .legend .c {
    width: 11px;
    height: 11px;
    flex: none;
  }

  .work {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 19rem;
    gap: var(--s5);
    align-items: start;
  }
  @media (max-width: 1200px) {
    .work {
      grid-template-columns: minmax(0, 1fr);
    }
  }
  .detail {
    position: sticky;
    top: var(--s5);
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius-sm);
    padding: var(--s4);
  }
  .detail h2 {
    font-size: var(--t-xs);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-3);
    font-weight: 500;
    margin-bottom: var(--s3);
  }
  .fields {
    margin: 0;
    display: grid;
    gap: var(--s1) 0;
  }
  .fields dt {
    font-size: var(--t-xs);
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--fg-3);
    margin-top: var(--s3);
  }
  .fields dd {
    margin: 0;
  }
  .key {
    white-space: pre;
    font-size: var(--t-xs);
    line-height: 1.6;
    color: var(--fg-2);
  }
  .mean {
    font-size: var(--t-xl);
    font-weight: 600;
    letter-spacing: -0.02em;
  }
  .ci {
    color: var(--fg-3);
    font-size: var(--t-sm);
    margin-left: var(--s1);
  }
  .n {
    display: inline-block;
    margin-left: var(--s2);
    padding: 0 var(--s2);
    border: 1px solid var(--line);
    border-radius: 99px;
    font-size: var(--t-xs);
    color: var(--fg-3);
  }
  .n.thin {
    color: var(--warn);
    border-color: var(--warn);
  }
  .warnline {
    display: block;
    margin-top: var(--s2);
    color: var(--warn);
    font-size: var(--t-xs);
  }
  .none {
    color: var(--fg-3);
    font-style: italic;
    font-size: var(--t-sm);
  }

  dd.warn {
    color: var(--warn);
  }

  .muted,
  .empty {
    color: var(--fg-3);
  }
  .empty {
    max-width: 68ch;
    padding: var(--s5) 0;
  }
</style>
