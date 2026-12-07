# A populated S1, from a clean checkout

```sh
deploy/dev/seeded-s1.sh /var/tmp/agent-run
```

That verifies the committed seed set, imports it into a local-disk store under the
directory given, writes `<data-dir>/s1.toml` from the set, and starts the node on it.
`--import-only` stops after writing the config and prints the command to start.

No external services, nothing absolute in anything committed, and no credential to
anything. The only provider is the in-process deterministic fake (`inproc://fake`),
which reaches no network and spends nothing, so the script is safe to run on a
laptop and in CI. Re-running it is a no-op for the import: the set's id is the hash
of its content, so "have I already imported this?" is a lookup rather than
bookkeeping.

`--debug` builds and uses the dev profile instead of release. It is for CI, where
the `workspace` job has already filled the cache with that profile and a release
build would be a full rebuild inside a ten-minute job.

The four dev tokens are literals the binary prints at start-up:
`dev-viewer-token`, `dev-operator-token`, `dev-approver-token`, `dev-admin-token`.

## The interface, and the two things that are not the search's to produce

The recipe takes the web root as a third argument and the script passes
`web/dist`, so the scripted path serves the same interface `docker compose up`
serves on 58080. Before this it passed nothing and the node ran headless, which is
a valid deployment — the API is the product — and was not what anyone running this
script wanted.

**The script does not build the UI.** It reaches no network and `npm install` does,
so a reader who has not built `web/` is told so and told what to run. The web root
is configured either way: S1 answers a page request with `assets::UNBUILT_PAGE`,
which says what to run, and that is a better thing to land on than a 404.

**Members, the capacity series and live fitness are not produced by the search.**
They are a projection of a signed `TelemetryEnvelope` and of nothing else
(`crates/s1/src/readmodel.rs`), and only a deployed S2 instance pushes one. So a
node started by this script has a population and a filling archive, and an empty
Swarms view and an empty Capacity view, until telemetry arrives:

```sh
deploy/dev/seeded-s1.sh /var/tmp/agent-run --import-only
./target/release/agent-s1 --config /var/tmp/agent-run/s1.toml &
./target/release/agent-s1-telemetry-fixture /var/tmp/agent-run/s1.toml
```

The script builds that binary and prints the command; it cannot run it, because it
hands the process over to the node.

The fixture is a `[[bin]]` on `agent-s1` behind the `dev-fixture` feature, so no
ordinary build — release included — produces something that pushes numbers nobody
measured, and it refuses a config that is not the `dev` profile. Because
`--all-targets` does not enable features, `cargo clippy --workspace --all-targets`
does not see it; CI lints and tests it with `cargo clippy -p agent-s1 --features
dev-fixture --all-targets`, and so should anyone changing it.

It reads the instance key, the bind address and the member hashes out of the config
the node was started on, so nothing is passed twice and allowed to disagree. The
members it reports are the set's own seed Units — objects the import put in the
store — and the bundle it reports under is the recognisable placeholder
`sha256:fefe…fe`, for the same reason `[search].config_ref` stays `[4; 32]`:
nothing dereferences it, and minting a Bundle to fill it would record a provenance
that looks checkable and is not.

**`[auth].instance_keys` is why the recipe now writes a secret.** An empty table
accepts nothing, which is right for a real deployment and leaves a dev node unable
to have members at all. The value is a dev-profile HMAC shared with a loopback
fixture: it authorises a push into this data directory and reaches nothing else,
the same standing the four dev tokens have.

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

`node`, `bind`, `population`, `offspring`, `budget_cost`, `interval_ms`,
`web_root` and the telemetry instance and key are the deployment's, not the set's;
they come from `recipe::Deployment`'s defaults. A third argument to `agent-seeds
recipe` is the web root, for a node that serves the built UI:

```sh
agent-seeds recipe seeds <data-dir> web/dist > <data-dir>/s1.toml
```

Edit the generated file for anything else. Do not edit the hashes: each one is an
object the import put in the store, and an edited hash points at nothing.
