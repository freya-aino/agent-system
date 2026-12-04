<script>
  // A link into another view, as a real anchor.
  //
  // An anchor and not a button: middle-click, copy-link and open-in-new-tab are how
  // an operator actually moves around a surface they watch all day, and rule 7 says
  // every hash, proposal id, shard, actor and event kind links into the view that
  // explains it — a span with a click handler is not a link.
  //
  // `keep` carries parameters forward from the current URL. Moving from the audit
  // query to a unit and back should not lose the filter that found it.
  import { route, href } from '../router.js'

  /** @type {string} */
  export let to
  /** @type {Record<string, string | number | null | undefined>} */
  export let query = {}
  /** @type {string[]} Parameters to preserve from the current route's query. */
  export let keep = []
  export let title = ''

  $: carried = Object.fromEntries(
    keep.map((key) => [key, $route.query.get(key)]).filter(([, value]) => value != null),
  )
  $: target = href(to, { ...carried, ...query })
</script>

<a href={target} {title}><slot /></a>

<style>
  a {
    color: var(--accent);
    text-decoration: none;
    border-bottom: 1px solid color-mix(in srgb, var(--accent) 35%, transparent);
  }
  a:hover,
  a:focus-visible {
    border-bottom-color: var(--accent);
  }
</style>
