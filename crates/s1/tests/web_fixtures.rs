//! The browser tier's mocks, pinned from the service that serves them.
//!
//! The web tests mock the S1 API. A hand-written mock drifts from the service
//! silently, and from then on the interface is tested against a fiction: the shape
//! the UI was written to and the shape the service sends are two different claims,
//! and nothing compares them. So the mocks are **golden files this test writes**.
//! A changed response shape fails `cargo test` here, before it can reach the UI.
//! It is the dual pinning `routes()` and `openapi()` already have, pointed at the
//! bodies rather than the route table.
//!
//! The state is driven through `Service::handle` — the same entry the HTTP layer
//! uses — so a fixture is a real response to a real request, never a sketch of
//! one. Nothing is written by hand and nothing is invented:
//!
//! - **`functions` is `[]`**, in this fixture and in every running S1, because
//!   `Projections::set_surface` has no caller outside a test. The served surface is
//!   a known gap, and a populated fixture would hide it behind a mock that works.
//! - **`promotions` is empty.** `Config::dev` sets `search: None`, so there is no
//!   population, no archive, no campaign and nothing proposing a promotion. A
//!   proposal here would need a store, a gate run and a loop tick, which is
//!   `promotions.rs`'s subject and not an API shape.
//! - **`budgets` is empty**, with a budget set and three jobs queued against it.
//!   `GET /budgets` serves `{entries, alerts}`: the ledger's *settled* lines and
//!   the accounts over a soft cap. An account with no finished run has neither, so
//!   the route says nothing about the cap that was just set — the headroom the
//!   Budgets view is specified to show is not on this response at all. The fixture
//!   records that rather than hiding it behind a mock that works. What money is
//!   committed is visible in `jobs` as `reserved_cost`, which is the figure the
//!   spec asks for before dispatch.
//! - **No `policy` event in `events`.** `issue_policy` signs, stores and returns a
//!   policy and appends nothing, so the four-eyes record the spec reads over
//!   `/events` has no line for who issued what. The feed fixture holds what the
//!   service actually appends: the telemetry window's fitness and the two kill
//!   switches.
//! - **The archive fixture is a filled view, not the dev profile's refusal.**
//!   `Config::dev` runs no search, so `GET /archive` answers `503` and names what
//!   is missing — which `service.rs` pins and which is not a shape the Archive
//!   view can be built against. So this drives the route the way a searching node
//!   does: C5's own default L2 spec, filled through `register` and
//!   `update_fitness`, published into the service the way the writer tick
//!   publishes it. `rebuilt` is `false` and `cells` holds only occupied cells,
//!   both of which are the service's own doing and neither of which is arranged
//!   here.
//! - **No payload, anywhere.** Production keeps none, the envelope is content-free
//!   and `samples_ref` is always absent. There is nothing to put in a fixture.
//!
//! Regenerate with
//! `UPDATE_WEB_FIXTURES=1 cargo test -p agent-s1 --test web_fixtures`, then read
//! the diff: a change here is a change to the API the browser tier was written to.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use agent_contracts::store::Zone;
use agent_contracts::telemetry::LiveFitness;
use agent_contracts::types::{Budget, HashId, RunClass, ShardId, Timestamp};
use agent_s1::auth::Role;
use agent_s1::config::Config;
use agent_s1::service::Service;
use agent_s1::storelog::StoreLog;
use agent_s1::tests_support::{DevKey, envelope, live_fitness};
use agent_s1::writer::{Log, Writer};
use agent_store::backend::Split;
use agent_store::backend::any::{AnyBackend, AnyLog, AnyObjects};
use agent_store::backend::disk::DiskBackend;
use agent_store::{Identity, Store};
use serde_json::{Map, Value, json};

const SHARD: &str = "pop-1-0";

/// A clock far enough from the epoch that a rendered timestamp looks like one.
/// Every `now` this test passes is derived from it, which is what makes the
/// fixtures stable: a timestamp the test chose cannot move.
const NOW: Timestamp = 1_700_000_000_000;

/// What a clock-stamped field becomes. The store stamps an event's `ts` when it
/// appends — that one is the wall clock's and nothing here can pin it — so it is
/// replaced rather than compared. A fixture that failed on the clock is a fixture
/// nobody would keep, and it would be rewritten until it stopped failing, which is
/// the same as deleting it.
const PINNED_TS: i64 = 1_700_000_000_000;

/// The dev profile's own tokens, as `agent-s1 --dev` prints them. Reusing them
/// rather than inventing a token table means a fixture can be reproduced against a
/// running dev service by hand.
const ADMIN: &str = "dev-admin-token";
const OPERATOR: &str = "dev-operator-token";

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/")
        .parent()
        .expect("the workspace root")
        .join("web/tests/fixtures")
}

fn store_at(root: &Path) -> Arc<Store<AnyBackend>> {
    let backend: AnyBackend = Split::new(
        AnyObjects::Disk(DiskBackend::open(root.join("store")).expect("objects")),
        AnyLog::Disk(DiskBackend::open(root.join("log")).expect("log")),
    );
    Arc::new(Store::new(backend, Identity::inbound("s1-web-fixtures")))
}

/// Keys rebuilt in order, at every depth. `serde_json`'s map is already sorted
/// without `preserve_order`, and this does not rely on that: a diff a reviewer
/// reads must not depend on a feature flag two crates away.
fn sorted(value: &Value) -> Value {
    match value {
        Value::Object(fields) => {
            let mut keys: Vec<&String> = fields.keys().collect();
            keys.sort();
            let mut out = Map::new();
            for key in keys {
                out.insert(key.clone(), sorted(&fields[key]));
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(sorted).collect()),
        other => other.clone(),
    }
}

/// Replace every occurrence of `key`, at any depth, with `PINNED_TS`.
///
/// Applied only where a value is genuinely the wall clock's. Every other
/// timestamp in these fixtures is a `now` this test passed to `Service::handle`,
/// so it is already reproducible — and pinning those too would throw away the one
/// thing the UI needs from them, which is a plausible ordering in time.
fn pin(value: &mut Value, key: &str) {
    match value {
        Value::Object(fields) => {
            for (name, field) in fields.iter_mut() {
                if name == key && field.is_i64() {
                    *field = json!(PINNED_TS);
                } else {
                    pin(field, key);
                }
            }
        }
        Value::Array(items) => {
            for item in items.iter_mut() {
                pin(item, key);
            }
        }
        _ => {}
    }
}

/// The first differing lines, with their numbers. A whole-body dump of both sides
/// names the file and nothing else; this names the field.
fn diff(expected: &str, actual: &str) -> String {
    let left: Vec<&str> = expected.lines().collect();
    let right: Vec<&str> = actual.lines().collect();
    let mut out = String::new();
    let mut shown = 0;
    for i in 0..left.len().max(right.len()) {
        let (a, b) = (left.get(i).copied(), right.get(i).copied());
        if a == b {
            continue;
        }
        if shown == 12 {
            out.push_str("  … more differences follow\n");
            break;
        }
        shown += 1;
        out.push_str(&format!(
            "  line {}:\n    golden:  {}\n    served:  {}\n",
            i + 1,
            a.unwrap_or("<absent>"),
            b.unwrap_or("<absent>"),
        ));
    }
    out
}

/// Compare one response against its golden file, or rewrite it when asked.
fn check(name: &str, body: &Value) {
    let mut normalised = sorted(body);
    if name == "events" {
        // The only clock-stamped field in any of these bodies.
        pin(&mut normalised, "ts");
    }
    let actual = format!(
        "{}\n",
        serde_json::to_string_pretty(&normalised).expect("a response serialises")
    );
    let path = fixtures().join(format!("{name}.json"));

    if std::env::var("UPDATE_WEB_FIXTURES").is_ok() {
        std::fs::create_dir_all(path.parent().expect("a parent")).expect("the fixture directory");
        std::fs::write(&path, &actual).expect("the fixture is writable");
        return;
    }

    let expected = std::fs::read_to_string(&path).unwrap_or_else(|_| {
        panic!(
            "no golden file for {name} at {}.\n\
             Write it with: UPDATE_WEB_FIXTURES=1 cargo test -p agent-s1 --test web_fixtures",
            path.display()
        )
    });
    assert!(
        expected == actual,
        "the web mock for {name} is not what the service serves:\n{}\n\
         The browser tier is tested against this file, so one of the two is wrong.\n\
         If the service is right, regenerate and read the diff:\n  \
         UPDATE_WEB_FIXTURES=1 cargo test -p agent-s1 --test web_fixtures",
        diff(&expected, &actual),
    );
}

/// Read one surface as the interface reads it, and fail loudly if the service
/// refused: a 403 serialised into a fixture would mock a refusal as data.
fn read(service: &mut Service, path: &str) -> Value {
    let response = service.handle("GET", path, Some(ADMIN), &json!({}), NOW + 9_000);
    assert_eq!(response.status, 200, "GET {path}: {:?}", response.body);
    response.body
}

/// A proposal on the queue, gated on exactly one of the gates its class requires.
///
/// Part-gated on purpose: the rows with no result are what the detail route exists
/// to show, and a fully gated proposal would pin a fixture in which rule 6's case
/// does not occur. A schema change, because that is the class `four_eyes` is on for
/// by default, so the fixture carries the flag *and* the provenance it is compared
/// against.
///
/// Driven through `Promotions`' own API rather than through a generation: a
/// proposal from a loop tick needs a store, a population and a gate run, which is
/// `promotions.rs`'s subject. What is pinned here is the response, and the response
/// is `Service::handle`'s.
fn a_queued_proposal(service: &mut Service) -> String {
    use agent_contracts::bundle::{Drain, Exposure, OnBreach, RolloutPlan};
    use agent_contracts::events::{GateResult, GateVerdict};
    use agent_promotion::approval::Provenance;
    use agent_promotion::policy::ChangeClass;
    use agent_promotion::proposal::Proposal;

    let policy = service.gate_policy.id.clone();
    let proposal = Proposal {
        id: HashId::from_sha256([9; 32]),
        candidate: HashId::from_sha256([2; 32]),
        baseline: Some(HashId::from_sha256([1; 32])),
        exposure: Exposure::Front,
        class: ChangeClass::SchemaChange,
        population: agent_contracts::types::Population {
            id: "pop-1".into(),
            kind: "text".into(),
            level: 0,
            shard: SHARD.into(),
        },
        rollout: RolloutPlan {
            stages: vec![],
            previous: None,
            drain: Drain {
                max_drain_ms: 0,
                session_pin_ttl_ms: 0,
            },
            on_breach: OnBreach::Rollback,
        },
        policy: policy.clone(),
        created: NOW + 7_000,
        functions: vec!["answer".into()],
    };
    let id = proposal.id.as_str().to_owned();
    service.promotions.enqueue(
        proposal,
        Provenance {
            produced_by: Some("optimizer:o-1".into()),
            gated_by: vec!["system:gates".into()],
        },
    );
    let first = service.gate_policy.gates_for(ChangeClass::SchemaChange)[0];
    service
        .promotions
        .record_gate(
            &id,
            GateResult {
                proposal: HashId::from_sha256([9; 32]),
                gate: first.as_str().to_owned(),
                result: GateVerdict::Pass,
                statistic: Some(0.91),
                threshold: Some(0.9),
                n: Some(240),
                seed: Some(7),
                policy,
                evidence: vec![HashId::from_sha256([5; 32])],
            },
            false,
        )
        .expect("the entry is on the queue");
    id
}

/// The thirteen bodies the browser tier mocks, taken from one service driven to a
/// state an operator could actually be looking at.
#[tokio::test]
async fn the_web_fixtures_are_what_the_service_serves() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let mut service = Service::new(Config::dev(dir.path().to_path_buf()));
    // The dev binary's identities, so a fixture is reproducible by hand.
    for (id, role, token) in [
        ("dev-viewer", Role::Viewer, "dev-viewer-token"),
        ("dev-operator", Role::Operator, OPERATOR),
        ("dev-approver", Role::Approver, "dev-approver-token"),
        ("dev-admin", Role::Admin, ADMIN),
    ] {
        service.identities.add_user(id, role, token);
    }
    service.register_instance("eu-1", "k-eu-1");

    let bundle = HashId::from_sha256([9; 32]);
    let incumbent = HashId::from_sha256([1; 32]);
    let candidate = HashId::from_sha256([2; 32]);
    let lineage = HashId::from_sha256([3; 32]);
    let config_ref = HashId::from_sha256([4; 32]);

    // ---- one signed envelope, which is the only way a deployment speaks ------
    // An incumbent serving clients and a candidate being measured as internal
    // work: the pair the Live members view exists to compare. Both carry their
    // `n`, and neither carries a sample reference, because none was ever stored.
    let key = DevKey {
        key_id: "eu-1".into(),
        secret: "k-eu-1".into(),
    };
    let fitness = vec![
        live_fitness(&incumbent, 0.82, 120),
        LiveFitness {
            class: RunClass::InternalEval,
            ..live_fitness(&candidate, 0.91, 40)
        },
    ];
    let pushed = serde_json::to_value(envelope("eu-1", &bundle, 1, fitness, &key))
        .expect("the envelope serialises");
    let ingested = service.handle("POST", "/telemetry", None, &pushed, NOW);
    assert_eq!(ingested.status, 200, "{:?}", ingested.body);

    // ---- a budget, because an experiment that cannot be reserved is refused --
    let budget = service.handle(
        "POST",
        "/budgets/b-web",
        Some(OPERATOR),
        &json!({
            "idempotency_key": "b-1",
            "cap": Budget { tokens: 20_000_000, cost: 250.0, wall_ms: 86_400_000, runs: 5_000 },
            "soft_cap": Budget { tokens: 16_000_000, cost: 200.0, wall_ms: 86_400_000, runs: 4_000 },
            "window_ms": 86_400_000u64,
        }),
        NOW + 1_000,
    );
    assert_eq!(budget.status, 200, "{:?}", budget.body);

    // ---- an experiment, which queues the jobs `/jobs` then reports -----------
    let submitted = service.handle(
        "POST",
        "/experiments",
        Some(OPERATOR),
        &json!({
            "idempotency_key": "x-1",
            "lineage_root": lineage,
            "config_ref": config_ref,
            "budget_id": "b-web",
            "shard": SHARD,
            "max_cost": 0.75,
        }),
        NOW + 2_000,
    );
    assert_eq!(submitted.status, 201, "{:?}", submitted.body);

    // ---- a policy, so `/policy` is a diff and an adoption rather than nulls --
    // Issued by an admin, signed, and *pulled*: this produces an artifact and
    // reaches no deployment.
    let issued = service.handle(
        "POST",
        "/policy",
        Some(ADMIN),
        &json!({
            "idempotency_key": "p-1",
            "deployments": [{"root": bundle, "state": "active", "share": 1.0}],
        }),
        NOW + 3_000,
    );
    assert_eq!(issued.status, 201, "{:?}", issued.body);

    // ---- a kill switch engaged and released ---------------------------------
    // Engaged by an operator, released by an admin, which is the asymmetry the
    // Safety view is built around. Released first, then a second switch left live
    // on the bundle: the fixture needs both halves of `{live, history}`, and a
    // released-only one would mock the empty case twice.
    let engaged = service.handle(
        "POST",
        "/killswitch",
        Some(OPERATOR),
        &json!({
            "idempotency_key": "k-1",
            "scope": "global",
            "reason": "a provider's error rate climbed during a release",
        }),
        NOW + 4_000,
    );
    assert_eq!(engaged.status, 201, "{:?}", engaged.body);
    let id = engaged.body["engagement"]["id"]
        .as_str()
        .expect("an engagement id")
        .to_owned();
    let released = service.handle(
        "DELETE",
        &format!("/killswitch/{id}"),
        Some(ADMIN),
        &json!({"idempotency_key": "k-2"}),
        NOW + 5_000,
    );
    assert_eq!(released.status, 200, "{:?}", released.body);
    let scoped = service.handle(
        "POST",
        "/killswitch",
        Some(OPERATOR),
        &json!({
            "idempotency_key": "k-3",
            "scope": "bundle",
            "bundle": bundle,
            "reason": "the canary is being held while its drift is read",
        }),
        NOW + 6_000,
    );
    assert_eq!(scoped.status, 201, "{:?}", scoped.body);

    // ---- the ten bodies that do not depend on the log ------------------------
    let root = bundle.as_str();
    check("healthz", &read(&mut service, "/healthz"));
    check("deployments", &read(&mut service, "/deployments"));
    check(
        "members",
        &read(&mut service, &format!("/deployments/{root}/members")),
    );
    // `[]`, honestly: nothing calls `set_surface`.
    check(
        "functions",
        &read(&mut service, &format!("/deployments/{root}/functions")),
    );
    // Empty, honestly: the dev profile runs no search, so nothing proposes.
    check("promotions", &read(&mut service, "/promotions"));
    // One promotion, whole. The queue above stays empty because nothing on a dev
    // node proposes; this one is put on the queue through `Promotions`' own API and
    // then read over HTTP, so the body is the service's and only the state is the
    // test's. It is the shape the detail view decides on, and the three things that
    // view cannot be built without are all in it: a gate that passed, the gates the
    // class requires that nothing has run, and the provenance `four_eyes` is
    // compared against.
    let promotion = a_queued_proposal(&mut service);
    check(
        "promotion",
        &read(&mut service, &format!("/promotions/{promotion}")),
    );
    check("policy", &read(&mut service, "/policy"));
    // Empty, honestly: this route serves settled ledger lines and soft-cap
    // alerts, and nothing has finished running. The cap set above is on no
    // response.
    check("budgets", &read(&mut service, "/budgets"));
    check("jobs", &read(&mut service, "/jobs"));
    check("experiments", &read(&mut service, "/experiments"));
    check("killswitch", &read(&mut service, "/killswitch"));

    // ---- and the feed, which only the log can fill ---------------------------
    // The feed shows what is in the log, never what is about to be: a handler
    // drafts, the writer appends, reads its own batch back and folds *that*
    // through `Service::replay`. This test takes the same path, because a feed
    // line built from a draft is a second projection and the two disagreed.
    let shard: ShardId = SHARD.to_owned();
    let store = store_at(dir.path());
    let fence = store
        .lease(Zone::Inbound, &shard, 30_000)
        .await
        .expect("the lease");
    let mut log = StoreLog::new(Arc::clone(&store));
    let mut writer = Writer::new(shard.clone(), "s1-dev");
    let drafts = service.take_outbox();
    assert!(
        !drafts.is_empty(),
        "the drives above decide things, and a decision that appends nothing is \
         unattributable"
    );
    writer
        .append(&drafts, &mut log, &fence)
        .await
        .expect("the append");
    let events = log.read(&shard, 0, 1_000).await.expect("read back");
    service.replay(&shard, &events);
    check("events", &read(&mut service, "/events?limit=1000"));

    // ---- and the archive, which only a writer can fill ----------------------
    // Last, because it is the one fixture that needs the config this service was
    // built with to say something else: with `search: None` there is no archive
    // and the route refuses, so the section is declared here and the snapshot is
    // published the way the writer tick publishes it after an archive commit.
    // Every number below it is C5's — the axes, the 1920-cell grid, the cell keys
    // and which cells are occupied at all.
    let hash = json!(HashId::from_sha256([1; 32]));
    service.config.search = Some(
        serde_json::from_value(json!({
            "population": "pop-1",
            "swarm": [hash, hash],
            "evaluation": hash,
            "price_table": hash,
            "config_ref": hash,
            "gate_policy": hash,
            "seeds": [hash],
            // Declared: a population may legally search without an archive, and
            // the route distinguishes that from an archive nothing has filled.
            // Empty means C5's own default spec for the level.
            "archive": {},
        }))
        .expect("a search section"),
    );
    let filled = agent_s1::tests_support::filled_archive();
    service.search_snapshot = Some(agent_s1::archive::snapshot(
        &filled.view,
        &filled.metric,
        NOW,
    ));
    check("archive", &read(&mut service, "/archive"));
}
