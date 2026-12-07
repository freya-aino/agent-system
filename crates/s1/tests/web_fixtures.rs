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
//! - **`budgets` holds five accounts, because one fully-unspent global cap is the
//!   only case the Budgets view does not have to get right.** `GET /budgets` serves
//!   `headroom` as a per-dimension object of **nullable** numbers, `soft_cap` and
//!   `soft_headroom` as `null` where there is none, a window that is `null` for an
//!   all-time account, and a **signed** headroom that publishes an overrun as the
//!   overrun. Every one of those is a case where drawing a `0` would invert the
//!   claim, so the fixture carries one account per case:
//!
//!   - `b-web` — the global cap, with every dimension bounded, a soft cap and a
//!     rolling 24h window. The one the experiments reserve against.
//!   - `b-cost-only` — a cap on money and nothing else, no soft cap, no window. Its
//!     `headroom.tokens`, `.wall_ms` and `.runs` are `null` because `exceeds` reads
//!     a cap dimension of 0 as **unbounded**: a `0` drawn there would say "nothing
//!     left" about the one account that may spend without limit. `window.window_ms`
//!     and `window.from` are `null` rather than `0`, which reads as the epoch.
//!   - `b-lineage` — a child of `b-web` whose spend is **entirely reservations**:
//!     `settled` is zero, `reserved` is not, and `committed` is their sum, which is
//!     the figure the caps are checked against. A budget held by jobs in flight must
//!     not read as one already spent. Its soft cap is crossed by that reservation,
//!     so `soft_cap_crossed`, `soft_headroom` (negative) and the `alerts` list are
//!     all exercised.
//!   - `b-overrun` — a child settled past its cap. `headroom.cost` is negative and
//!     is **not clamped**: settlement charges what a run actually spent and
//!     `Ledger::settle` marks the account `Exhausted` afterwards rather than
//!     refusing the charge, so the overshoot is real money.
//!   - `b-held` — a child of `b-overrun`, open itself and `dispatchable: false`,
//!     with `blocked_by` naming `b-overrun`. The case where the account that refuses
//!     is not the one being read (rule 5).
//!
//!   The reservations and the settlement are driven through `Ledger::reserve` and
//!   `Ledger::settle` — the ledger's own API, which is what the scheduler and the
//!   writer call — rather than over HTTP, because no route reserves or settles: both
//!   happen around a job the fixture has no worker to run. `entries` is therefore
//!   the real two lines one settled run posts, one per account in its chain.
//! - **`events` holds the `policy_issued` line.** The feed fixture is what the
//!   service appends: the telemetry window's fitness, the policy issuance and the
//!   two kill switches.
//! - **The archive fixture is a filled view, not the dev profile's refusal.**
//!   `Config::dev` runs no search, so `GET /archive` answers `503` and names what
//!   is missing — which `service.rs` pins and which is not a shape the Archive
//!   view can be built against. So this drives the route the way a searching node
//!   does: C5's own default L2 spec, filled through `register` and
//!   `update_fitness`, published into the service the way the writer tick
//!   publishes it. `cells` holds only occupied cells, which is the service's own
//!   doing and not arranged here. `rebuilt` is `false` and `rebuild.state` is
//!   `empty` because this view is built in memory and no log was folded into it —
//!   the honest value for a writer with no log, and the one case the three states
//!   exist to keep apart from a restarted population's.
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
    if name == "events" || name.starts_with("events_history") {
        // The store stamps an event's `ts` as it appends, on both the window and
        // the history route, because both serve the feed's `Line`.
        pin(&mut normalised, "ts");
    }
    if name == "campaigns" {
        // A campaign record's `last_ts` is the `ts` of the last event that named
        // it, so it is the same wall clock under another key.
        pin(&mut normalised, "last_ts");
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

/// The bodies the browser tier mocks, taken from one service driven to a state an
/// operator could actually be looking at.
///
/// **This list is written out rather than harvested from `routes()`.** That is why
/// `/campaigns`, `/rl` and `/events/history` arrived on `master` with no mock and
/// nothing failed: a route missing from here is a route the UI is written against
/// nothing at all, and the only thing that notices is a reader. Harvesting the
/// route table instead is the fix, and it is not this change — several routes are
/// answered outside the dispatcher and a few need a log or a store driven first, so
/// the harvest needs a per-route drive rather than a loop.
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

    // A second experiment, on a second shard. `/jobs` publishes depth **per
    // shard**, and Safety's scope picker has to show what is in flight inside one
    // experiment's scope and inside the whole node — two figures that are the same
    // number while one shard holds everything, which is a fixture that cannot tell
    // a correct derivation from a wrong one.
    let second = service.handle(
        "POST",
        "/experiments",
        Some(OPERATOR),
        &json!({
            "idempotency_key": "x-2",
            "lineage_root": lineage,
            "config_ref": config_ref,
            "budget_id": "b-web",
            "shard": "pop-1-1",
            "max_cost": 0.5,
        }),
        NOW + 2_500,
    );
    assert_eq!(second.status, 201, "{:?}", second.body);

    // ---- four more accounts, for the four cases a `0` would invert -----------
    //
    // Driven through the route, like `b-web`: the caps are a caller's to set. What
    // the route cannot do is reserve or settle — both happen around a job, and
    // there is no worker here to run one — so the spend below goes through
    // `Ledger::reserve` and `Ledger::settle`, which is what the scheduler and the
    // writer call.
    for (id, cap, soft, parent, window) in [
        // A cap on money and nothing else: three dimensions unbounded, no soft cap,
        // no window.
        (
            "b-cost-only",
            Budget {
                tokens: 0,
                cost: 40.0,
                wall_ms: 0,
                runs: 0,
            },
            None,
            None,
            None,
        ),
        // A child whose whole spend is reservations, with a soft cap low enough
        // that holding the money crosses it.
        (
            "b-lineage",
            Budget {
                tokens: 4_000_000,
                cost: 25.0,
                wall_ms: 3_600_000,
                runs: 400,
            },
            Some(Budget {
                tokens: 2_000_000,
                cost: 2.0,
                wall_ms: 3_600_000,
                runs: 200,
            }),
            Some("b-web"),
            Some(3_600_000u64),
        ),
        // A child that will settle past its own cap.
        (
            "b-overrun",
            Budget {
                tokens: 0,
                cost: 1.0,
                wall_ms: 0,
                runs: 0,
            },
            None,
            Some("b-web"),
            None,
        ),
        // A child of the overrun one: open itself, and refused by its parent.
        (
            "b-held",
            Budget {
                tokens: 0,
                cost: 10.0,
                wall_ms: 0,
                runs: 0,
            },
            None,
            Some("b-overrun"),
            None,
        ),
    ] {
        let mut body = json!({
            "idempotency_key": format!("b-{id}"),
            "cap": cap,
        });
        if let Some(soft) = soft {
            body["soft_cap"] = json!(soft);
        }
        if let Some(parent) = parent {
            body["parent"] = json!(parent);
        }
        if let Some(window) = window {
            body["window_ms"] = json!(window);
        }
        let opened = service.handle(
            "POST",
            &format!("/budgets/{id}"),
            Some(OPERATOR),
            &body,
            NOW + 1_500,
        );
        assert_eq!(opened.status, 200, "{id}: {:?}", opened.body);
    }

    // Money held and not spent: `settled` stays zero, `reserved` does not, and
    // `committed` is the sum the cap is checked against. The soft cap is 2.0, so
    // this crossing is what puts `b-lineage` in `alerts` and in `/healthz`'s
    // `budget_alerts`.
    let held = Budget {
        tokens: 150_000,
        cost: 3.0,
        wall_ms: 60_000,
        runs: 1,
    };
    service
        .ledger
        .reserve("job-in-flight", "b-lineage", &held, NOW + 6_500)
        .expect("the chain lets it through");

    // And money spent past a cap. Reserved at the cap and settled above it:
    // settlement charges what the run actually consumed, which is why `Headroom` is
    // signed and why clamping it would hide the one figure an operator needs.
    let reserved = Budget {
        tokens: 0,
        cost: 1.0,
        wall_ms: 0,
        runs: 1,
    };
    service
        .ledger
        .reserve("job-overran", "b-overrun", &reserved, NOW + 6_600)
        .expect("at the cap, which `exceeds` allows");
    let spent = Budget {
        tokens: 90_000,
        cost: 1.5,
        wall_ms: 42_000,
        runs: 1,
    };
    let posted = service
        .ledger
        .settle("job-overran", "run-overran", &spent, NOW + 6_700)
        .expect("the reservation exists");
    // One line per account in the chain — `b-overrun` and `b-web` — which is why
    // the ledger's `cost` column sums to more than the money spent.
    assert_eq!(posted.len(), 2, "a charge posts once per enclosing account");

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
    // The account with its caps and headroom; `entries` and `alerts` empty,
    // honestly, because nothing has finished running and nothing is over a cap.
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
        // Nothing was folded into this view: it is built in memory by
        // `tests_support::filled_archive`, so the honest value is the one a writer
        // with no log would publish.
        agent_s1::archive::SnapshotRebuild::none(),
    ));
    check("archive", &read(&mut service, "/archive"));

    // ---- the campaign, the policy, and the log behind the window -------------
    //
    // Three routes landed on `master` with no fixture and nothing failed, because
    // this test lists its fixtures rather than enumerating `routes()`: a route with
    // no `check` call is a route the browser tier has no mock for, and the only
    // thing that says so is a reader noticing. These three are together in one
    // block for that reason — they are also one claim on screen. Campaigns folds
    // `GET /rl` into itself, because the checkpoint is a fact about the campaign's
    // method; Audit reads the window and `/events/history` as two sources with one
    // row shape.
    // First, the answer a node that declares no campaign gives — which is every
    // node running `--dev`. It is a legal state and not a degraded one, and it is a
    // separate fixture because it is the one the first-run sweep needs: a mock that
    // only ever carried a running campaign would let a view render `running.method`
    // with no branch for its absence.
    check("campaigns_empty", &read(&mut service, "/campaigns"));

    let search: agent_s1::config::SearchConfig = serde_json::from_value(json!({
        "population": "pop-1",
        "swarm": [hash, hash],
        "evaluation": hash,
        "price_table": hash,
        "config_ref": hash,
        "gate_policy": hash,
        "seeds": [hash],
        "archive": {},
        // The section `Config::dev` does not declare. `method` is `mcmc`: a
        // campaign naming `rl` is refused at start-up for want of a trained policy,
        // so a fixture declaring it would mock a campaign this binary cannot run.
        "campaign": {
            "id": "sha256:5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a",
            "goal": "a cheaper assistant at no loss of quality",
            "meta_optimizer":
                "sha256:5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b",
            "method": "mcmc",
            "budget_cost": 2.0,
            // The hard backstop, set above the plateau window on purpose: the
            // plateau test is C7's normal exit, and a backstop that fired first
            // would make `last_stop.reason` read `budget` for a campaign that
            // plateaued.
            "max_generations": 12,
        },
    }))
    .expect("a search section with a campaign");
    let declared = search
        .campaign
        .clone()
        .expect("the section just declared one");
    // Built by the function the writer builds it with, so the price table, the
    // optimizer template, the population and the seeds are the search's own rather
    // than written down twice.
    let campaign =
        agent_s1::campaign::of(&search, &declared, &shard, 2).expect("the declared campaign");
    service.config.search = Some(search);

    // C7's own `run_campaign_with`, over a stub Optimizer.
    //
    // **The invented part, named.** C6 inside a slice needs an environment, a
    // provider connection and a store closure — `crates/s1/tests/campaign.rs`
    // builds all three — and what a fixture needs is the events a campaign emits,
    // which are C7's and which `run_campaign_with` produces from any runner. So the
    // six slice values are chosen, rising and then flat so the campaign exits on
    // its plateau test rather than on its budget. Everything folded out of them is
    // the service's: the kinds, the subjects, the sums, the stop reason.
    struct Plateauing {
        values: Vec<f64>,
        run: usize,
    }
    impl agent_meta_optimizer::campaign::OptimizerRunner for Plateauing {
        fn run_slice(
            &mut self,
            _slice: &agent_meta_optimizer::campaign::Slice,
        ) -> std::result::Result<
            agent_meta_optimizer::campaign::SliceOutcome,
            agent_meta_optimizer::MetaError,
        > {
            let i = self.run;
            self.run += 1;
            let value = self
                .values
                .get(i)
                .copied()
                .unwrap_or_else(|| *self.values.last().expect("values"));
            Ok(agent_meta_optimizer::campaign::SliceOutcome {
                best: Some(HashId::from_sha256([0x2b; 32])),
                value,
                spent: Budget {
                    tokens: 40_000,
                    cost: 0.12,
                    wall_ms: 9_000,
                    runs: 6,
                },
                // The sign test's input: the front advances while the value climbs
                // and not after, which is what makes `advancing` of `n` a figure
                // rather than a count of slices.
                pareto_advance: i < 3,
                generations: 1,
            })
        }
    }
    let mut runner = Plateauing {
        values: vec![0.41, 0.56, 0.64, 0.645, 0.6455, 0.6456],
        run: 0,
    };
    let outcome = {
        let mut method =
            agent_meta_optimizer::campaign::method_for(&campaign.method, None).expect("mcmc");
        agent_meta_optimizer::campaign::run_campaign_with(
            campaign.clone(),
            agent_meta_optimizer::reward::Weights::default(),
            &HashId::from_sha256([7; 32]),
            &agent_meta_optimizer::campaign::Plan::new(campaign.stop.plateau.window),
            &mut runner,
            method.as_mut(),
        )
        .expect("the campaign runs")
    };

    // The drafts `Loops::meta_optimizer_step` makes of those events, by its own
    // mapping: the kind through `plugins::kind_str`, so a kind S1 forwards for no
    // plug-in is an error here too, and the subject is the campaign — the field a
    // reader filtering by subject is asking about.
    let campaign_drafts: Vec<agent_obs::sink::Draft> = outcome
        .events
        .iter()
        .map(|event| agent_obs::sink::Draft {
            kind: agent_s1::plugins::kind_str(event.kind()).expect("a kind S1 forwards"),
            subject: event.campaign().unwrap_or_else(|| campaign.id.clone()),
            data: event.data(),
            evidence: vec![],
        })
        .collect();
    assert!(
        campaign_drafts.iter().any(|d| d.kind == "campaign_started")
            && campaign_drafts.iter().any(|d| d.kind == "campaign_stopped"),
        "a campaign that neither started nor stopped folds to nothing a reader can read"
    );
    writer
        .append(&campaign_drafts, &mut log, &fence)
        .await
        .expect("the campaign's events append");
    let whole = log.read(&shard, 0, 1_000).await.expect("read back");
    // Folded by the service over the batch the writer read back, which is the path
    // a restart takes: that is what makes `/campaigns` a claim about the deployment
    // rather than about this process.
    service.replay(&shard, &whole[events.len()..]);
    // The running snapshot, published the way the writer tick publishes it.
    //
    // Assembled field for field as `Loops::campaign_snapshot` assembles it, because
    // a `Loops` needs the environment and the provider connection `Config::dev` has
    // neither of — and field for field rather than behind a helper, so a field added
    // to `Running` stops this test compiling instead of going quietly unmocked.
    //
    // `policy` is absent and `last_result` is `None`, and neither is arranged:
    // `rl::restore` has no caller in the binary and nothing appends
    // `baseline_result`, so this is what every running S1 publishes.
    service.campaign_running = Some(agent_s1::campaign::Running {
        id: campaign.id.clone(),
        goal: campaign.goal.clone(),
        meta_optimizer: campaign.meta_optimizer.clone(),
        optimizer_template: campaign.optimizer_template.clone(),
        method: campaign.method.clone(),
        budget: campaign.budget,
        stop: campaign.stop.clone(),
        populations: campaign.populations.clone(),
        as_of: NOW + 8_000,
        policy: None,
        policy_absent: Some(agent_s1::campaign::NO_POLICY),
        last_result: None,
    });
    check("campaigns", &read(&mut service, "/campaigns"));

    // `GET /rl`, which the dispatcher does not serve: the fold is a paged log read
    // and the bytes behind the hash are a store read, so `bin/s1.rs` answers it and
    // this calls what that handler calls.
    //
    // **The checkpoint is absent, and a populated fixture would be a fiction.** The
    // only thing that appends an `rl_policy_checkpoint` is a campaign step whose
    // method is `rl` (`Loops::meta_optimizer_step`), and a campaign naming `rl` is
    // refused at start-up for want of a restored policy, because `rl::restore` has
    // no caller. No running deployment can reach the state where this route serves
    // a summary, so the honest fixture is the absence with its reason — the same
    // decision as `functions` being `[]`.
    let policy_state = agent_s1::rl::state(&log, &shard, NOW + 9_000)
        .await
        .expect("an untrained population is an answer, not a failure");
    check(
        "rl",
        &serde_json::to_value(&policy_state).expect("the state serialises"),
    );

    // The log behind the window, out of C4's own indexes. Two bodies, because the
    // second is the only evidence for a row Audit has to draw: `since` is the live
    // feed's cursor and is nothing here, so a caller that sent one and got page one
    // back would believe it had paged. The route names it in `ignored` instead.
    check(
        "events_history",
        &agent_s1::feed::history(&store, &shard, "limit=100", NOW + 9_000)
            .await
            .expect("the history query"),
    );
    check(
        "events_history_ignored",
        &agent_s1::feed::history(&store, &shard, "limit=100&since=4", NOW + 9_000)
            .await
            .expect("the history query"),
    );
}
