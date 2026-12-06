# A populated S1, from a clean checkout

```sh
deploy/dev/seeded-s1.sh /var/tmp/agent-run
```

That verifies the committed seed set, imports it into a local-disk store under the
directory given, writes `<data-dir>/s1.toml` from the set, and starts the node on it.
`--import-only` stops after writing the config and prints the command to start.

No external services, no absolute paths in anything committed, and no credentials.
The only provider is the in-process deterministic fake (`inproc://fake`), which
reaches no network and spends nothing, so the script is safe to run on a laptop and
in CI. Re-running it is a no-op for the import: the set's id is the hash of its
content, so "have I already imported this?" is a lookup rather than bookkeeping.

The four dev tokens are literals the binary prints at start-up:
`dev-viewer-token`, `dev-operator-token`, `dev-approver-token`, `dev-admin-token`.

## Why there is a generator and not a committed `s1.toml`

`[search]` needs eight hashes out of `seeds/`, and a hash is only ever correct for
one version of the set. A committed template would be a file that is wrong the
first time the seed batch changes, and wrong silently — a stale hash points at
nothing and the service refuses the dereference a generation later.

So `agent-seeds recipe` derives them. The seed Units and the `Evaluation` are read
off `manifest.json`, which names them outright. The Swarms, the price table and the
gate policy are found by their **verified domain tag** rather than by shape-guessing
`objects/*.json`: two of those objects carry no `kind` field at all. Two candidates
for one role is a refusal rather than a choice of the first, because a set with two
price tables has no single price table and C3 refuses a comparison spanning two of
them anyway.

## The two things that cost an afternoon

**`[store].root` is `<data-dir>/store`, not `<data-dir>`.** One disk backend rooted
at `R` holds objects under `R/objects/` and logs under `R/log/`; a node opens two of
them, objects at `<data-dir>/store` and the log at `<data-dir>/log`. That is what
`agent-s1 --dev` does and what `agent-seeds import` writes, so the layouts agree —
what was missing was anything saying so. Point `root` at the data directory and the
node opens an *empty* object space, starts cleanly, and then refuses every
dereference with "object … is not present in this zone", a long way from the
mistake. `agent-seeds import` now prints the two lines its layout implies and
refuses a directory that is itself a backend root; `recipe` writes them, so the
choice is not made by hand.

**`[search].config_ref` is a placeholder and `gate_policy` is not.** The emitted
config says which is which and why. `gate_policy` is fetched from the store at
start-up, so the set ships C9's default policy as a real object; a placeholder there
leaves the service running under a different policy and refusing every proposal that
names the configured one. `config_ref` is never dereferenced, and minting an object
for it would record a provenance that looks checkable and is not. See
`crates/seeds/src/recipe.rs` and the State section of `docs/roadmap.md`.

## Changing what the recipe emits

`node`, `bind`, `population`, `offspring`, `budget_cost`, `interval_ms` and
`web_root` are the deployment's, not the set's; they come from
`recipe::Deployment`'s defaults. A third argument to `agent-seeds recipe` is the
web root, for a node that serves the built UI:

```sh
agent-seeds recipe seeds <data-dir> web/dist > <data-dir>/s1.toml
```

Edit the generated file for anything else. Do not edit the hashes: each one is an
object the import put in the store, and an edited hash points at nothing.
