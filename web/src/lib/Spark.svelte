<script>
  // A series as inline SVG. Twenty lines against a charting dependency.
  //
  // The target line below asked for `--muted`, which `lib/tokens.css` does not
  // define. An undefined custom property in `stroke` is invalid at computed-value
  // time and inherits, and `stroke`'s initial value is `none` — so the line was in
  // the DOM and painted nothing. Every series this component has ever drawn was
  // drawn without the line it is read against. `tests/e2e/tokens.spec.js` holds the
  // assertion.
  /** @type {(number | null)[]} */
  export let points = []
  /** @type {number | null} */
  export let target = null
  export let height = 40
  export let width = 240
  export let unit = ''

  $: values = points.filter((v) => typeof v === 'number')
  $: max = Math.max(...values, target ?? 0, 1)
  // Oldest on the left, newest on the right. A series of one sits at the right edge
  // for the same reason: it is the newest sample, and drawing it at x=0 would put
  // the one reading this deployment has where the oldest one belongs.
  $: path = values
    .map((value, index) => {
      const x = values.length > 1 ? (index / (values.length - 1)) * width : width
      const y = height - (value / max) * height
      return `${index === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`
    })
    .join(' ')
  $: targetY = target == null ? null : height - (target / max) * height
  $: last = values.at(-1)
  // The newest sample, marked. A path of one point draws nothing at all — SVG has
  // no segment to stroke — so a deployment with a single capacity report rendered
  // as an empty box with a target line across it.
  $: lastY = last == null ? null : height - (last / max) * height
  $: breaching = target != null && last != null && last > target
</script>

<span class="spark">
  <svg {width} {height} role="img" aria-label="series">
    {#if targetY != null}
      <!-- The target is drawn, not described: the question is always whether the
           line is under it. -->
      <line x1="0" y1={targetY} x2={width} y2={targetY} class="target" />
    {/if}
    <path d={path} class:breaching />
    {#if lastY != null}
      <circle cx={width} cy={lastY} r="2" class:breaching />
    {/if}
  </svg>
  <span class="last" class:breaching>{last == null ? '—' : last.toFixed(0)}{unit}</span>
</span>

<style>
  .spark {
    display: inline-flex;
    align-items: center;
    gap: 0.5em;
  }
  /* The mark may sit on the right edge, so the box does not clip it. */
  svg {
    overflow: visible;
  }
  path {
    fill: none;
    stroke: var(--accent);
    stroke-width: 1.5;
  }
  path.breaching {
    stroke: var(--bad);
  }
  circle {
    fill: var(--accent);
  }
  circle.breaching {
    fill: var(--bad);
  }
  .target {
    stroke: var(--fg-3);
    stroke-dasharray: 3 3;
    stroke-width: 1;
  }
  .last {
    font-variant-numeric: tabular-nums;
    color: var(--fg-3);
  }
  .last.breaching {
    color: var(--bad);
    font-weight: 600;
  }
</style>
