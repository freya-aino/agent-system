# Third-party dependencies (cap: 30 direct, workspace-wide)

Adding one needs a spec change. Exceeding 30 needs owner approval first — never silently.

**Reserved: 24 of 30. Declared and compiled against: 18.** The two numbers are kept
apart deliberately, because a single figure hid six approved-but-unspent slots and so
understated the headroom by a quarter. A row below is an *approval to spend*; the
crate is declared in a manifest only when something imports it.

| # | Crate | Why |
|---|-------|-----|
| 1 | tokio | async runtime, timers, unix sockets (Firecracker API) |
| 2 | futures | stream combinators |
| 3 | bytes | zero-copy buffers |
| 4 | hyper | HTTP server/client for MCP/A2A, the S1 API and the Firecracker API |
| 5 | hyper-util | hyper server/client glue |
| 6 | http-body-util | body handling |
| 7 | rustls | TLS, for the service listeners and for the provider client's transport |
| 8 | tokio-rustls | async TLS |
| 9 | serde | derive for the contract types |
| 10 | serde_json | JSON (schemas, wire formats, canonical encoding input) |
| 11 | sha2 | canonical hash (SHA-256, `hash.md`) |
| 12 | ed25519-dalek | bundle, revocation-feed and telemetry-envelope signatures |
| 13 | tokio-postgres | event log, leases, job queue, control DB |
| 14 | postgres-types | Postgres type mapping |
| 15 | rand_chacha | seedable deterministic RNG; all stochastic code is seeded |
| 16 | tracing | internal logging and spans |
| 17 | tracing-subscriber | log output |
| 18 | clap | CLI for the binaries |
| 19 | thiserror | error types |
| 20 | anyhow | binary-level errors |
| 21 | toml | configuration files (`docs/stack.md`) |
| 22 | tempfile | tests |
| 23 | proptest | property tests for hashing, `Subsumes`, graph validation, schedulers, reducer algebra |
| 24 | unicode-normalization | NFC verification in the canonical encoder (`hash.md`: strings are UTF-8 in NFC) |

Built in-house, no crate: the JSON-Schema subset checker and `Subsumes`, the guard DSL, graph validation and the
scheduler, the S3 client (SigV4 over hyper), the OpenAI-compatible provider client, MCP/A2A message handling,
the Firecracker API client, statistics and optimisers, the Qdrant REST client, the in-process exact-search
`VectorIndex` fallback, the host↔sandbox frame protocol, the PEM/base64 reader for TLS roots, and static-asset
serving for the dashboard.

**Why `unicode-normalization` rather than in-house (added 2026-11-16).** NFC is the one rule in `hash.md` that
cannot be checked without the Unicode character database: it needs decomposition mappings, combining classes and
composition exclusions, which are data, not logic. The alternative was to ship a generated table, which is the
same data with worse provenance and no upstream for Unicode revisions. The encoder refuses non-NFC input rather
than normalising it, so the crate is a validator, never a silent rewriter.

**Why the provider client is synchronous (recorded 2026-11-16).** C2 is a deterministic step machine with no
async runtime, and the Node contract is non-streaming by design (C1), so the provider client is a request/response
JSON POST over `TcpStream`, with `rustls` for `https` and HTTP/1.1 framing written in-house. `tokio`/`hyper` and
the async stack remain for the S1 and S2 listeners, where a server genuinely needs them.

Frontend (`web/`): Svelte and Vite are npm dependencies, outside this cap, kept minimal and listed in
`web/DEPS.md`.

**Activated by C4 (2026-11-24), none new.** The store uses `tokio`, `tokio-postgres`,
`postgres-types`, `hyper`, `hyper-util`, `http-body-util`, `bytes`, `tokio-rustls`,
`rustls` and `tempfile` (tests) — all already on the list above. The Postgres and S3
backends are behind the `postgres` and `s3` cargo features, so the single-binary dev
profile and the test suite build without them. The S3 client is in-house as planned:
SigV4 and HMAC-SHA256 over `sha2` here, HTTP/1.1 framing by `hyper`, TLS by
`tokio-rustls`. The compose object store is **Garage**, not MinIO (`docs/stack.md`).

**Activated by C3, C6 and C13 (2026-11-24), none new.** The metrics, optimizer and
swarm crates use `serde`, `serde_json`, `thiserror` and `proptest` (tests) only; every
statistic is C0's, every hash is `sha2` through C0's encoder, and the seeded RNG is the
one `rand_chacha` already backs. The three crates pull no async runtime: C3 is pure, C6
is a deterministic step machine that emits events for the shard writer to append, and
C13 drives C2, which is itself synchronous (the decision recorded above for the
provider client). The loop therefore builds and runs with no external service.

**Activated by C5 and the Qdrant `VectorIndex` (2026-11-25), none new.** The archive
crate is pure and synchronous like C3: `serde`, `serde_json`, `thiserror`, `proptest`
in tests, every statistic from C0, every hash through C0's encoder, and no async
runtime — it emits events for the shard writer and resolves Unit bodies through C1.
The Qdrant client is in-house over the HTTP/1.1 transport the S3 client already uses
(`hyper`, `tokio-rustls`), now shared as `store::http` behind a `http` feature that
`s3` and `qdrant` both enable; the note in `backend/s3.rs` said the third copy of
that transport should become one, and Qdrant was the third. The in-process
exact-search `VectorIndex` needs nothing at all, which is what keeps the
single-binary profile free of external services.

**Activated by C7 (2026-11-25), none new.** The meta-optimizer is pure and
synchronous like C3 and C5; R-hat and ESS went into C0 beside the rest of the
statistics rather than into C7, so S1's diagnostics and a dashboard's cannot drift
apart on what "converged" means. `agent-testkit` is a dev-dependency crate holding
the shared integration fixture (a real Swarm over the fake provider, the suites and
the loop); it pulls no external crate of its own and is never compiled into a
binary.

**Activated by C8, C9, C11 and C12 (2026-11-25), one allocated crate turned on.**
`toml` (#21) is now used, by S2's configuration loader — the format `docs/stack.md`
fixed, with environment overrides that can only tighten. C9 and C12 are pure like
C3 and C5; the dev signing service and the instance key are HMAC over `sha2`, which
is the same arrangement the S3 client already uses and is labelled as the dev
profile rather than presented as a signature. S2's HTTP front turns on `hyper`'s
`server` feature beside the `client` one the provider and S3 clients already use,
with `hyper-util`, `http-body-util`, `bytes` and `tokio` — no new entry in the
table, and still no web framework: the front is four routes per protocol and a
health route.

**Activated by C2's Firecracker driver (2026-11-25), none new.** The Firecracker
API is nine `PUT`/`PATCH` requests with JSON bodies over a unix socket, so the
client is written out in `driver-fc/src/api.rs` rather than taken as a dependency:
the same trade as the S3, Qdrant and provider clients, and the whole boot sequence
fits in one value a test can assert on. The frame transport reuses C2's own
`sandbox_proto` over vsock, which is what keeps one implementation of the protocol
and lets a guest binary run unchanged under the process driver. `sha2` derives the
guest cid and the image ids through C0's encoder; the jailer and the VMM are
`std::process::Command`, and the egress proxy's decisions are pure. No async
runtime: a VM boot is a handful of blocking calls, like the rest of C2.

**Activated by C10 and the seed set (2026-11-25), none new.** S1's HTTP surface is
the same `hyper` arrangement S2's front already uses (`hyper-util`,
`http-body-util`, `bytes`, `tokio`), with `toml` for the config and `sha2` for the
token digests and the dev-profile MAC; the route table, the OpenAPI document and
the static asset server are hand-written, because the API is thirty routes and a
web framework would be a dependency for a match statement. The seed set needs only
C0's encoder and C1's builders: its on-disk format is canonical JSON and its
importer is `std::fs`. The management UI's npm packages do not count against the
30-crate cap (`docs/stack.md`) and are listed in `web/DEPS.md`.

**Activated by the compose stack and the image (2026-11-25), none new.** The
`Dockerfile` is one multi-stage build for both services, pinned to the same
toolchain as `rust-toolchain.toml`, and the compose services are the two binaries
with a shared registry volume. No build tool, no entrypoint script, no process
supervisor: a container that runs one binary needs none of them.

**Activated by S1's store, evaluator and selection loop (2026-11-25), none new.**
Binding C4's backends, implementing C6's `Evaluator` over C13 and driving `step`
added only *internal* crate edges — `agent-s1` now depends on `agent-archive`,
`agent-meta-optimizer`, `agent-optimizer`, `agent-swarm` and actually imports
`agent-store`, `agent-library` and `agent-runtime`, which it had declared and never
used. Workspace crates do not count against the cap. The durable backends stay
behind the `postgres`/`s3`/`qdrant` features of `agent-store`, so a dev build links
none of their dependencies. The one new *dev*-dependency is `tempfile`, already in
the workspace and already allocated.

## Reserved but not yet spent (recorded 2026-12-04)

Six of the twenty-four rows are approvals nothing has drawn on: they appear in no
`Cargo.toml` and no `use`. Recorded because a reader comparing this file to
`cargo tree` would otherwise conclude the ledger had drifted, when in fact the work
those slots were approved for has not been done.

| # | Crate | What is there instead |
|---|-------|----------------------|
| 2 | `futures` | the async code needs no stream combinators yet; the SSE body is assembled per poll |
| 12 | `ed25519-dalek` | `promotion::sign` is a *seam*. `DevSigner` is a keyed MAC over the same canonical bytes and says so loudly — same structure, no claim to be an asymmetric signature — and nothing but the dev profile and the tests uses it. A deployment plugs in a real service holding a real key; that is when this slot is spent. |
| 16, 17 | `tracing`, `tracing-subscriber` | `eprintln!`. They appear in `Cargo.lock` only as transitive dependencies of `tokio-postgres` and `hyper-util`. |
| 18 | `clap` | `load_config` parses one flag with its value as a `match`, so an unknown argument is a refusal rather than being skipped |
| 20 | `anyhow` | `Box<dyn Error>` at the binary edge; `thiserror` types everywhere below it |

Headroom: 6 reserved slots unspent, plus 6 unreserved against the cap. Likely first
additions if needed: a compression crate for blobs, and a regex crate if the
hand-written anchored matcher in the guard DSL and `Subsumes` proves insufficient.
