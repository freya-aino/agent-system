<script>
  // Where is the money going, and what caps are in force?
  //
  // `GET /budgets` served the settled ledger lines and the soft-cap alerts, and
  // nothing else: an account with no finished run said nothing at all, so the
  // headroom `SPEC.md`'s fourth act requires *before* a dispatch was on no response
  // in the system. The route now serves `accounts`, and this view is what that was
  // added for.
  //
  // **Three things in that response are shaped the way they are so that a view
  // cannot lie, and each reaches the screen as what it is.**
  //
  // - **`headroom` is a per-dimension object of nullable numbers, not a `Budget`.**
  //   `exceeds` reads a cap dimension of `0` as **unbounded**, so a `0` drawn in a
  //   headroom column would say "nothing left" about exactly the account that may
  //   spend without limit — the inversion rule 6 exists to prevent. An unbounded
  //   dimension is drawn absent, with the reason.
  // - **`soft_cap` and `soft_headroom` are `null` where there is no soft cap**, and
  //   `window.window_ms` and `window.from` are `null` for an all-time account —
  //   never `0`, which reads as the epoch. A total under a rolling cap is a claim
  //   about the last `window_ms`; the same number under an all-time cap is a
  //   different claim, and the window is what tells them apart.
  // - **Headroom is signed, and an overrun is published as the overrun.** It is not
  //   clamped at zero here either: settlement charges what a run actually spent and
  //   `Ledger::settle` marks the account exhausted afterwards rather than refusing
  //   the charge, so the overshoot is real money and the figure an operator needs.
  //   `blocked_by` names which account in the chain refuses (rule 5).
  //
  // **`settled`, `reserved` and `committed` are all three served on purpose** and
  // all three are drawn. Settled is money spent, reserved is money about to be, and
  // committed is their sum — the figure every cap is actually checked against
  // (`Ledger::reserve`). A budget held entirely by jobs in flight must not read as
  // one already spent, and publishing only the sum would make it.
  //
  // The mutation is `POST /budgets/{id}`, which `setBudget` has carried with no
  // caller since it was written. It opens an account or replaces one: the cap, an
  // optional soft cap, an optional parent and an optional rolling window. A `0` in a
  // cap dimension means **no ceiling on that dimension**, which the form says in as
  // many words, because an operator typing it means one of two opposite things and
  // the service only implements one.
  import Link from '../lib/components/Link.svelte'
  import Panel from '../lib/components/Panel.svelte'
  import Refusal from '../lib/components/Refusal.svelte'
  import { listBudgets, setBudget } from '../lib/api/routes.js'
  import { resource } from '../lib/stores/resource.js'
  import { route } from '../lib/router.js'
  import { DIMENSIONS, count, dwell, money, ms, short, span, ts } from '../lib/api/format.js'

  const ledger = resource(listBudgets, {
    interest: ['budget_alert', 'budget_exhausted', 'experiment_outcome'],
    every: 15000,
  })

  // Which account the reader arrived for. In the hash and nowhere else, because the
  // URL is the saved query: an operator pastes `#/budgets?account=b-web` into an
  // incident channel and the person who opens it sees the account that was being
  // talked about.
  $: selected = $route.query.get('account')

  /** The ledger's settled lines for one account, newest first. */
  const linesFor = (entries, id) => (entries ?? []).filter((entry) => entry.budget_id === id)

  // ---- opening or replacing an account ----------------------------------------

  let id = ''
  let parent = ''
  let windowMs = ''
  /** The cap and the soft cap, per dimension, as typed. */
  let cap = { cost: '', tokens: '', wall_ms: '', runs: '' }
  let soft = { cost: '', tokens: '', wall_ms: '', runs: '' }
  let withSoftCap = false
  /** @type {any} */
  let set = null
  /** @type {any} */
  let setRefused = null

  /** A typed dimension as the service's `Budget` wants it: a number, and `0` for a
   *  field left empty, which is what "no ceiling on this dimension" is spelled as. */
  const dimension = (value) => {
    const parsed = Number(value)
    return Number.isFinite(parsed) && value !== '' ? parsed : 0
  }

  const budgetFrom = (fields) => ({
    cost: dimension(fields.cost),
    tokens: dimension(fields.tokens),
    wall_ms: dimension(fields.wall_ms),
    runs: dimension(fields.runs),
  })

  async function apply() {
    set = null
    setRefused = null
    try {
      set = await setBudget(id, {
        cap: budgetFrom(cap),
        soft_cap: withSoftCap ? budgetFrom(soft) : null,
        parent: parent || null,
        window_ms: windowMs === '' ? null : Number(windowMs),
      })
      ledger.reload()
    } catch (error) {
      setRefused = error
    }
  }

  /** Which cap dimensions the form would leave unbounded, for the sentence below it. */
  $: unbounded = DIMENSIONS.filter((d) => dimension(cap[d.key]) === 0).map((d) => d.label)
</script>

<header class="head">
  <h1>Budgets</h1>
  <p class="question">
    Where is the money going, and what caps are in force? Every figure here is a fold
    of the ledger. <strong>Settled</strong> is money spent, <strong>reserved</strong>
    is money about to be, and <strong>committed</strong> is the sum every cap is
    actually checked against — a budget held entirely by jobs in flight is not a
    budget already spent.
  </p>
</header>

<div class="stack">
  <!-- 1. The caps, and what stands against them. The headline panel: the only place
       in the interface that answers "may a dispatch here happen, and how much is
       left before it cannot". -->
  <Panel
    title="Accounts, caps and headroom"
    state={$ledger}
    act="read /budgets"
    retry={ledger.reload}
    source="the ledger, through /budgets"
    attention={$ledger.data
      ? ($ledger.data.accounts ?? []).some((a) => !a.dispatchable || a.soft_cap_crossed)
      : false}
    let:data
  >
    {#if !(data.accounts ?? []).length}
      <!-- Absent, not a cap of zero. With no account open nothing can be reserved
           and every submission is refused by the ledger, which is a different state
           from an account whose ceiling is nothing. -->
      <p class="figure"><strong>none</strong><span class="cap">open</span></p>
      <p class="none">
        No budget account is open. Nothing can be reserved, so every submission is
        refused by the ledger — that is an absence of accounts and not a cap of zero.
      </p>
    {:else}
      <p class="counts">
        <strong>{data.accounts.length}</strong>
        <span class="cap">
          account{data.accounts.length === 1 ? '' : 's'} ·
          {data.accounts.filter((a) => a.dispatchable).length} would let a dispatch
          through
        </span>
        <!-- The service's own fold instant, which is not the moment this client
             read it. Both are on the page: the panel's line says when the read
             landed here, and this says when the ledger was folded. -->
        <span class="muted small">ledger folded at {ts(data.as_of)}</span>
      </p>

      {#if data.alerts.length}
        <p class="warn">
          soft cap crossed: {data.alerts.join(', ')}. The cap is soft, so dispatch
          continues and this is a decision to make rather than a stop.
        </p>
      {/if}

      {#each data.accounts as account (account.id)}
        <section class="account" class:picked={selected === account.id}>
          <header class="line">
            <h3><code>{account.id}</code></h3>
            <span class="scope">{account.scope}</span>
            {#if account.subject}
              <!-- Rule 7: the subject is a `HashId`, and a hash links into the view
                   that explains it — which view depends on the scope, because a
                   lineage account's subject is a root and any other is an object. -->
              <Link
                to={`${account.scope === 'lineage' ? '/lineages' : '/units'}/${account.subject}`}
                title={account.subject}
              >
                <code>{short(account.subject)}</code>
              </Link>
            {:else}
              <span class="none">no subject — this account is the scope itself</span>
            {/if}
            <span
              class="state"
              class:bad={account.state !== 'open'}>{account.state}</span
            >
            {#if account.dispatchable}
              <span class="ok small">a dispatch here would be let through</span>
            {:else}
              <!-- Rule 5: which ceiling refuses, by name. A dispatch stopped by an
                   enclosing account and one stopped by this one call for different
                   acts, and `dispatchable` alone does not say which. -->
              <span class="bad small">
                nothing dispatches here{#if account.blocked_by}: <code>{account.blocked_by}</code>
                  in the chain is not open{/if}
              </span>
            {/if}
          </header>

          <p class="chain">
            <span class="label">chain</span>
            {#each account.chain as link, i}
              <Link to="/budgets" query={{ account: link }}><code>{link}</code></Link
              >{#if i < account.chain.length - 1}<span class="muted"> inside </span>{/if}
            {/each}
            <span class="muted small">
              innermost first — every cap in it applies to a dispatch in this scope
            </span>
          </p>

          <p class="window">
            <span class="label">window</span>
            {#if account.window.window_ms == null}
              <!-- `null` and not `0`: an all-time account has no window, and `0`
                   drawn here would read as a window of nothing while `from: 0`
                   would read as the epoch. -->
              <span class="all">all time</span>
              <span class="muted small">
                no rolling window, so these totals are every settled run this account
                has ever held
              </span>
            {:else}
              <span class="mean">{span(account.window.window_ms)}</span>
              <!-- The length and the end, not the two endpoints. `ts` is a
                   time-of-day reading — local, because the reader is at a desk in
                   one place — so a 24-hour window printed as `from` and `to` reads
                   as `23:13:29.000 to 23:13:29.000`: the one window shape where two
                   clock times cannot be told apart is the common one. -->
              <span class="muted small">
                rolling · a total about the last {span(account.window.window_ms)},
                ending {ts(account.window.to)} — not about the account's life
                {#if account.window.from == null}
                  · the service reported no start for it
                {/if}
              </span>
            {/if}
          </p>

          <table>
            <thead>
              <tr>
                <th>dimension</th>
                <th class="num">cap</th>
                <th class="num">settled</th>
                <th class="num">reserved</th>
                <th class="num">committed</th>
                <th class="num">headroom</th>
                <th class="num">soft cap</th>
                <th class="num">soft headroom</th>
              </tr>
            </thead>
            <tbody>
              {#each DIMENSIONS as d}
                {@const render = d.render}
                {@const ceiling = account.cap[d.key]}
                {@const left = account.headroom[d.key]}
                {@const softLeft = account.soft_headroom ? account.soft_headroom[d.key] : null}
                <tr>
                  <th scope="row">{d.label}</th>
                  <td class="num">
                    {#if ceiling === 0}
                      <!-- A cap dimension of 0 is unbounded, which is why the
                           headroom beside it is absent rather than zero. Said here
                           too, because the reader is looking at the 0 the service
                           actually holds. -->
                      <span class="none">no ceiling</span>
                    {:else}
                      {render(ceiling)}
                    {/if}
                  </td>
                  <td class="num">{render(account.settled[d.key])}</td>
                  <td class="num">{render(account.reserved[d.key])}</td>
                  <td class="num"><strong>{render(account.committed[d.key])}</strong></td>
                  <td class="num">
                    {#if left == null}
                      <span class="none">unbounded</span>
                    {:else if left < 0}
                      <!-- Not clamped. The overshoot is real: settlement charges
                           what a run spent and the account is marked exhausted
                           afterwards rather than the charge being refused. -->
                      <span class="bad">over by {render(-left)}</span>
                    {:else}
                      <span class="mean">{render(left)}</span>
                    {/if}
                  </td>
                  <td class="num">
                    {#if !account.soft_cap}
                      <span class="none">none</span>
                    {:else if account.soft_cap[d.key] === 0}
                      <span class="none">no threshold</span>
                    {:else}
                      {render(account.soft_cap[d.key])}
                    {/if}
                  </td>
                  <td class="num">
                    {#if !account.soft_cap}
                      <span class="none">none</span>
                    {:else if softLeft == null}
                      <span class="none">unbounded</span>
                    {:else if softLeft < 0}
                      <span class="warn">over by {render(-softLeft)}</span>
                    {:else}
                      {render(softLeft)}
                    {/if}
                  </td>
                </tr>
              {/each}
            </tbody>
          </table>

          {#if account.soft_cap_crossed}
            <p class="why">
              The soft cap is crossed. It raises an alert and nothing else: dispatch
              continues, and whether it should is the decision this exists to put in
              front of somebody.
            </p>
          {/if}

          <p class="rollup">
            {#if !linesFor(data.entries, account.id).length}
              <!-- Absent, not zero: no run has settled against this account, which
                   is a different claim from runs that settled at no cost. -->
              <span class="none">no run has settled against this account</span>
            {:else}
              {@const lines = linesFor(data.entries, account.id)}
              <span class="mean">{lines.length}</span>
              <span class="muted small">
                settled run{lines.length === 1 ? '' : 's'} in the ledger below
              </span>
            {/if}
            <Link to="/audit" query={{ subject: account.id }}>the events behind it</Link>
          </p>
        </section>
      {/each}
    {/if}
  </Panel>

  <!-- 2. The mutation. `POST /budgets/{id}` opens an account or replaces one; it is
       the only way a cap gets into the ledger, and it had no control in this
       interface. -->
  <section class="panel">
    <h2>Set a cap</h2>
    <p class="said">
      Opens an account under this id, or replaces the one there. The cap is what a
      dispatch is checked against; the soft cap only raises an alert. An account with
      a <strong>parent</strong> nests inside it, and every cap in the chain applies —
      which is what makes a global ceiling hold over per-experiment ones.
    </p>

    <div class="form">
      <label>
        account id
        <input bind:value={id} placeholder="b-web" spellcheck="false" />
      </label>
      <label>
        parent account
        <input bind:value={parent} placeholder="none — a global account" spellcheck="false" />
      </label>
      <label>
        rolling window (ms)
        <input bind:value={windowMs} inputmode="numeric" placeholder="empty — all time" />
      </label>
    </div>

    <div class="caps">
      <fieldset>
        <legend>cap</legend>
        {#each DIMENSIONS as d}
          <label>
            {d.label}
            <input bind:value={cap[d.key]} inputmode="decimal" placeholder="0" />
          </label>
        {/each}
      </fieldset>
      <fieldset>
        <legend>
          <label class="inline">
            <input type="checkbox" bind:checked={withSoftCap} />
            soft cap
          </label>
        </legend>
        {#if !withSoftCap}
          <!-- Absent and not a soft cap of zero, which is the distinction the
               service holds as `Option<Budget>`: no soft cap means no threshold to
               cross, and a soft cap of 0 would be one crossed by the first token. -->
          <p class="none">
            None. The account will have no threshold to cross, which is not a
            threshold of zero.
          </p>
        {:else}
          {#each DIMENSIONS as d}
            <label>
              {d.label}
              <input bind:value={soft[d.key]} inputmode="decimal" placeholder="0" />
            </label>
          {/each}
        {/if}
      </fieldset>
    </div>

    <!-- The one thing about this form that could be read backwards. A reader typing
         0 means either "no ceiling" or "spend nothing", and the service implements
         the first. -->
    <p class="why">
      A dimension left empty or set to <code>0</code> is
      <strong>unbounded</strong>, not a ceiling of nothing: <code>exceeds</code> skips
      a cap dimension of 0, so that account may spend without limit on it.
      {#if unbounded.length === DIMENSIONS.length}
        <span class="bad">
          As typed, every dimension is unbounded — this would be an account no cap
          can stop.
        </span>
      {:else if unbounded.length}
        <span class="warn">As typed, unbounded on: {unbounded.join(', ')}.</span>
      {/if}
    </p>

    <div class="act">
      <!-- Live whatever role the session holds (rule 3). The service's refusal names
           what it would need. -->
      <!-- Never disabled, not even while the request is in flight: the idempotency
           key is the mechanism, and a disabled button would be a second one that
           hides whether the first works. -->
      <button class="primary" on:click={apply}>Set this cap</button>
      <span class="hint">
        set budget · needs operator. It takes effect on the next reservation; a
        reservation already granted is not re-checked.
      </span>
    </div>

    {#if setRefused}
      <Refusal error={setRefused} act={`set the cap on ${id || 'an account'}`} retry={apply} />
    {:else if set}
      <p class="done">
        <code>{set.id}</code> is {set.state}, scope {set.scope}, cap
        {money(set.cap.cost)}{set.soft_cap ? ` with a soft cap at ${money(set.soft_cap.cost)}` : ' with no soft cap'}.
      </p>
    {/if}
  </section>

  <!-- 3. Where the money went. The settled lines: one per finished run per account
       in its chain, idempotent on `run_id`. -->
  <Panel
    title="Settled runs"
    state={$ledger}
    act="read /budgets"
    retry={ledger.reload}
    source="the ledger's entries, through /budgets"
    let:data
  >
    {#if !(data.entries ?? []).length}
      <!-- An empty ledger, not a spend of zero: nothing has finished running. What
           is about to be spent is `reserved` above, and it is a different figure. -->
      <p class="figure"><strong>—</strong><span class="cap">no run has settled</span></p>
      <p class="none">
        The ledger holds no line. That is an absence of finished runs and not a spend
        of zero — money already committed is in <strong>reserved</strong> above.
      </p>
    {:else}
      {@const total = data.entries.reduce((sum, entry) => sum + (entry.spent.cost ?? 0), 0)}
      <p class="counts">
        <strong>{money(total)}</strong>
        <span class="cap">
          across {data.entries.length} ledger line{data.entries.length === 1 ? '' : 's'}
        </span>
        <!-- Said because the sum above is not the money spent: a run settles once
             against every account in its chain, so a nested run is several lines of
             one charge. -->
        <span class="muted small">
          one line per account in each run's chain, so a nested run is several lines
          of one charge and this sum double-counts it deliberately
        </span>
      </p>
      <table>
        <thead>
          <tr>
            <th>account</th>
            <th>run</th>
            <th>job</th>
            <th class="num">cost</th>
            <th class="num">tokens</th>
            <th class="num">wall</th>
            <th class="num">runs</th>
            <th>settled</th>
          </tr>
        </thead>
        <tbody>
          {#each data.entries.slice().reverse() as entry}
            <tr>
              <td>
                <Link to="/budgets" query={{ account: entry.budget_id }}>
                  <code>{entry.budget_id}</code>
                </Link>
              </td>
              <td>
                <!-- Rule 7: a run id links into the log that explains it. -->
                <Link to="/audit" query={{ subject: entry.run_id }}>
                  <code>{entry.run_id}</code>
                </Link>
              </td>
              <td><code>{entry.job_id}</code></td>
              <td class="num"><strong>{money(entry.spent.cost)}</strong></td>
              <td class="num">{count(entry.spent.tokens)}</td>
              <td class="num">{ms(entry.spent.wall_ms)}</td>
              <td class="num">{count(entry.spent.runs)}</td>
              <td>
                {ts(entry.ts)}
                <span class="muted small">{dwell(entry.ts)} ago</span>
              </td>
            </tr>
          {/each}
        </tbody>
      </table>
      <p class="said">
        A failed or limit-exhausted run costs what it consumed and is recorded: an
        operator whose candidates burn budget and fail is a fact about the operator,
        not noise to filter out.
      </p>
    {/if}
  </Panel>
</div>

<style>
  .head {
    margin-bottom: var(--s5);
  }
  .question {
    max-width: 86ch;
    margin: var(--s2) 0 0;
    color: var(--fg-3);
    font-size: var(--t-sm);
  }

  /* One column. Every panel here is a wide table, and `.panel` belongs to
     `Panel.svelte` — the gap between panels is this page's arrangement, so it is
     written here and reaches the component through `:global`. */
  .stack {
    display: flex;
    flex-direction: column;
    gap: var(--s4);
  }

  /* The local panel, matching `Panel.svelte`'s frame: this one holds a mutation and
     no `resource`, so there is no projection line to render under it — the figures
     it shows are the ones the operator typed. */
  .panel {
    display: flex;
    flex-direction: column;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius-sm);
    padding: var(--s4);
    min-width: 0;
  }
  .panel h2 {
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

  .counts {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: var(--s2) var(--s3);
    margin: 0 0 var(--s4);
  }
  .counts strong {
    font-size: var(--t-lg);
    font-weight: 600;
    font-variant-numeric: tabular-nums;
  }
  .counts .cap {
    color: var(--fg-3);
    font-size: var(--t-xs);
  }

  /* One account, framed on the ground rather than in a second card: nested cards
     are always the wrong container, and these are rows of one list. */
  .account {
    border-top: 1px solid var(--line);
    padding: var(--s4) 0 var(--s3);
  }
  .account:first-of-type {
    border-top: 0;
    padding-top: 0;
  }
  /* The account a pasted URL arrived for. The accent, which is selection — not a
     state colour, because being linked to is not a condition of the account. */
  .account.picked {
    border-left: 2px solid var(--accent);
    padding-left: var(--s3);
    margin-left: calc(-1 * var(--s3) - 2px);
  }

  .line {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: var(--s2) var(--s3);
    margin-bottom: var(--s3);
  }
  .line h3 {
    font-size: var(--t-md);
  }
  .scope,
  .state {
    font-family: var(--mono);
    font-size: var(--t-xs);
    color: var(--fg-3);
  }
  .state.bad {
    color: var(--bad);
  }

  .chain,
  .window {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: var(--s2);
    margin: 0 0 var(--s3);
    font-size: var(--t-sm);
  }
  .label {
    min-width: 5em;
    font-size: var(--t-xs);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-3);
  }
  /* All-time, in the mono face a measurement uses but not styled as one: it is the
     absence of a window and not a window of a particular length. */
  .all {
    font-family: var(--mono);
    font-size: var(--t-xs);
    color: var(--fg-2);
  }

  .rollup {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: var(--s2) var(--s3);
    margin: var(--s3) 0 0;
    font-size: var(--t-sm);
  }

  table {
    font-size: var(--t-sm);
  }
  tbody th[scope='row'] {
    font-weight: 500;
    color: var(--fg-2);
    text-transform: none;
    letter-spacing: normal;
    font-size: var(--t-sm);
  }
  .num {
    font-variant-numeric: tabular-nums;
    text-align: right;
  }
  td .muted {
    display: block;
    margin-top: var(--s1);
  }

  .form {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: var(--s3);
    margin: 0 0 var(--s4);
  }
  .caps {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: var(--s4);
    margin: 0 0 var(--s4);
  }
  fieldset {
    border: 1px solid var(--line);
    border-radius: var(--radius-sm);
    padding: var(--s3);
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(110px, 1fr));
    gap: var(--s3);
    min-width: 0;
  }
  legend {
    font-size: var(--t-xs);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-3);
    padding: 0 var(--s2);
  }
  fieldset .none {
    grid-column: 1 / -1;
    margin: 0;
    font-size: var(--t-sm);
  }
  label {
    display: flex;
    flex-direction: column;
    gap: var(--s1);
    font-size: var(--t-xs);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-3);
    min-width: 0;
  }
  label.inline {
    flex-direction: row;
    align-items: center;
    gap: var(--s2);
  }
  label input {
    text-transform: none;
    letter-spacing: normal;
    font-size: var(--t-base);
    color: var(--fg);
    min-width: 0;
  }
  label.inline input {
    width: auto;
  }

  .act {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--s3);
    margin: 0 0 var(--s3);
  }
  .hint {
    color: var(--fg-3);
    font-size: var(--t-xs);
    max-width: 52ch;
    line-height: 1.5;
  }
  .primary {
    border-color: var(--accent);
    background: var(--accent);
    color: var(--accent-fg);
    font-weight: 500;
  }

  .said {
    margin: 0 0 var(--s3);
    color: var(--fg-2);
    font-size: var(--t-sm);
    line-height: 1.55;
    max-width: 86ch;
  }
  /* The cause, in the surface colour: the sentence that decides which way to act. */
  .why {
    color: var(--fg-3);
    font-size: var(--t-xs);
    line-height: 1.6;
    margin: 0 0 var(--s3);
    max-width: 78ch;
  }
  /* Absence, drawn as absence: italic, recessive, never styled like a value. */
  .none {
    color: var(--fg-3);
    font-style: italic;
  }
  .mean {
    font-weight: 600;
    font-variant-numeric: tabular-nums;
  }
  .muted {
    color: var(--fg-3);
  }
  .small {
    font-size: var(--t-xs);
    line-height: 1.5;
  }
  .warn {
    color: var(--warn);
  }
  .bad {
    color: var(--bad);
  }
  .ok {
    color: var(--ok);
  }
  .done {
    color: var(--fg-2);
    font-size: var(--t-sm);
    margin: var(--s2) 0 0;
  }
</style>
