<script>
  // A refusal, rendered. One component, because rules 3 and 5 are one claim:
  //
  // The interface never hides a control by role. It sends the request and shows
  // what came back — and the refusal is *more informative* than a greyed-out
  // button, because it names the role it would need. A UI that guessed would
  // eventually guess differently from the service, and the disagreement would be
  // invisible. One place to render that means one place to test it.
  //
  // Four things are shown and none is optional where the service sent it:
  //
  // - **`code`** — the service's own name for what happened.
  // - **the HTTP status** — necessary while `unauthorized` covers both 401 and 403.
  //   "No token" and "not your role" call for opposite actions by the reader.
  // - **`detail`** — the sentence.
  // - **`needs`** — what it would take. Rendered when present; absent otherwise,
  //   not as an empty requirement.
  //
  // And a retry button **only** where the service said `retryable`. "Overloaded,
  // try again" and "forbidden" are different situations, and a retry offered on the
  // second would invite the operator to hammer a decision that will not change.
  /** @type {{code?: string, status?: number, detail?: string, message?: string,
   *          retryable?: boolean, needs?: any} | null} */
  export let error = null
  /** The act that was refused, for the heading: "approve", "issue policy". */
  export let act = ''
  /** @type {(() => void) | null} */
  export let retry = null

  $: detail = error && (error.detail || error.message)
  // A list, a string or an object: the field is the service's and it is new, so it
  // is rendered as whatever it is rather than assumed into a shape.
  $: needs = error && error.needs
  $: needsList = Array.isArray(needs) ? needs : needs == null ? [] : [needs]
</script>

{#if error}
  <div class="refusal" role="alert">
    <p class="line">
      <strong class="code">{error.code ?? 'refused'}</strong>
      {#if error.status}<span class="status">HTTP {error.status}</span>{/if}
      {#if act}<span class="act">· {act}</span>{/if}
    </p>
    {#if detail}
      <p class="detail">{detail}</p>
    {/if}
    {#if needsList.length}
      <p class="needs">
        needs
        {#each needsList as item, i}<code
            >{typeof item === 'string' ? item : JSON.stringify(item)}</code
          >{#if i < needsList.length - 1}<span class="sep">, </span>{/if}{/each}
      </p>
    {/if}
    {#if error.retryable && retry}
      <!-- Only here. The service said this one can succeed on a second attempt. -->
      <button on:click={retry}>retry</button>
    {:else if error.retryable}
      <p class="muted small">The service says this is retryable.</p>
    {:else}
      <p class="muted small">
        Not retryable. The service will answer the same way until something changes.
      </p>
    {/if}
  </div>
{/if}

<style>
  .refusal {
    border: 1px solid var(--bad);
    border-left-width: 3px;
    border-radius: 4px;
    padding: 0.5rem 0.7rem;
    margin: 0.5rem 0;
    max-width: 48rem;
  }
  .line {
    margin: 0;
    display: flex;
    align-items: baseline;
    gap: 0.5rem;
    flex-wrap: wrap;
  }
  .code {
    color: var(--bad);
    font-family: ui-monospace, monospace;
  }
  .status {
    color: var(--fg-3);
    font-variant-numeric: tabular-nums;
    font-size: 0.85em;
  }
  .act {
    color: var(--fg-3);
    font-size: 0.85em;
  }
  .detail {
    margin: 0.3rem 0 0;
  }
  .needs {
    margin: 0.3rem 0 0;
    font-size: 0.9em;
  }
  .needs code {
    background: var(--surface-2);
    padding: 0 0.25em;
    border-radius: 3px;
  }
  .sep {
    color: var(--fg-3);
  }
  .muted {
    color: var(--fg-3);
  }
  .small {
    font-size: 0.85em;
    margin: 0.3rem 0 0;
  }
  button {
    margin-top: 0.4rem;
  }
</style>
