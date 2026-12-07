//! What the archive refuses, and why — the paired comparison behind a cell.
//!
//! A real search run against three Swarm variations and the deterministic provider
//! evolved for 42 generations and **never placed a candidate**: the archive held
//! only its first few entries, and 3,331 candidates were refused with one identical
//! line, `no shared (task, seed) pairs; a comparison must be paired`.
//!
//! The obvious readings were both wrong. The candidate and the incumbent are
//! measured on the *same* Swarm variations with the *same* seeds — one
//! `ServiceEvaluator` runs every variation for every candidate and the seeds come
//! from the suite's `base_seed`, so the keys cannot drift between two candidates —
//! and the Traces do carry their task ids. The first test here is what establishes
//! that: three variations, measured end to end, pair.
//!
//! What actually happened is in the second test. Every run in that environment
//! failed on infra (a model the connection did not offer), and C3 excludes an infra
//! failure as evidence because it says nothing about the candidate. The record is
//! still produced — it names the metric, with an `na` verdict, no distribution and
//! an **empty** sample set — and an empty sample set is not an absent one, so the
//! comparison fell through to the join, came back with nothing and blamed pairing.
//! The first few entries took their cells because an empty cell is taken *without*
//! a contest, so nothing tested them; every later challenger then met an incumbent
//! that had measured nothing, and the run could never place anything again.

use std::sync::Arc;

use agent_contracts::store::Zone;
use agent_contracts::types::{HashId, Population};
use agent_core::canon::{self, DomainTag};
use agent_library::registry::{InMemoryRegistry, Resolver};
use agent_s1::closure::references;
use agent_s1::config::{ArchiveConfig, ConnectionConfig, ConnectionProtocol, SearchConfig};
use agent_s1::evaluate::Environment;
use agent_s1::loops::{Loops, bootstrap_state, search_settings};
use agent_s1::plugins::{Archive, Selection};
use agent_store::backend::Split;
use agent_store::backend::any::{AnyBackend, AnyLog, AnyObjects};
use agent_store::backend::memory::MemoryBackend;
use agent_store::{Identity, Store};
use agent_swarm::{Workload, WorkloadItem};

const SHARD: &str = "pop-1-0";
const LEVEL: u8 = 2;

fn store() -> Arc<Store<AnyBackend>> {
    Arc::new(Store::new(
        Split::new(
            AnyObjects::Memory(MemoryBackend::new()),
            AnyLog::Memory(MemoryBackend::new()),
        ),
        Identity::inbound("s1-archive-pairing"),
    ))
}

/// The deterministic endpoint. `models` is the knob the second test turns: a
/// connection that does not offer the model a candidate's Node pinned refuses every
/// call at the broker, which is an environment fault and so an infra failure on
/// every run — the same shape as an endpoint that is down.
fn fake_connection(models: &[&str]) -> ConnectionConfig {
    ConnectionConfig {
        name: agent_testkit::CONNECTION.to_owned(),
        base_url: "inproc://fake".to_owned(),
        protocol: ConnectionProtocol::Fake,
        models: models.iter().map(|m| (*m).to_owned()).collect(),
        rpm: 6_000,
        tpm: 6_000_000,
        credential_env: None,
    }
}

async fn put_closure(store: &Store<AnyBackend>, registry: &InMemoryRegistry, root: &HashId) {
    let mut frontier = vec![root.clone()];
    let mut seen = std::collections::BTreeSet::new();
    while let Some(id) = frontier.pop() {
        if !seen.insert(id.clone()) {
            continue;
        }
        let (tag, value) = if let Some(unit) = Resolver::unit(registry, &id) {
            (DomainTag::Unit, serde_json::to_value(unit).unwrap())
        } else if let Some(p) = Resolver::primitive(registry, &id) {
            (DomainTag::Primitive, serde_json::to_value(p).unwrap())
        } else {
            continue;
        };
        frontier.extend(references(&value));
        let bytes = canon::object_bytes(tag, &value).unwrap();
        store
            .put_verified(Zone::Inbound, &id, &bytes)
            .await
            .expect("object lands");
    }
}

async fn put_tagged(store: &Store<AnyBackend>, tag: DomainTag, v: &serde_json::Value) -> HashId {
    let bytes = canon::object_bytes(tag, v).unwrap();
    store.put(Zone::Inbound, &bytes).await.expect("put")
}

/// One variation's workload. The task ids are the variation's own, as the shipped
/// seed set's three are: the join key a paired test uses is `(task, seed)`, so two
/// variations sharing a task id would make the join ambiguous rather than empty.
fn variation(prefix: &str) -> Workload {
    Workload::from_items(
        (0..4)
            .map(|i| WorkloadItem {
                task: format!("{prefix}-{i}"),
                input: serde_json::json!(format!("question {i}")),
                expected: Some(serde_json::json!("the answer")),
            })
            .collect(),
    )
    .unwrap()
}

struct Fixture {
    store: Arc<Store<AnyBackend>>,
    loops: Loops,
}

/// A population over **three** Swarm variations, as `SWARM_VARIATIONS` wants and as
/// the shipped seed set ships, with C5's default archive.
async fn fixture(models: &[&str]) -> Fixture {
    let store = store();
    let mut f = agent_testkit::fixture();
    let pair = f.agent("pair", &["Answer: {{input}}", "Polish: {{input}}"]);
    let redundant = f.agent(
        "redundant",
        &[
            "Answer: {{input}}",
            "Polish: {{input}}",
            "Finalize: {{input}}",
        ],
    );

    let qdef = agent_metrics::def::completion_rate();
    let quality = agent_metrics::def::metric_ref(&qdef).unwrap();
    put_tagged(
        &store,
        DomainTag::Metric,
        &serde_json::to_value(&qdef).unwrap(),
    )
    .await;

    let mut swarms = vec![];
    for prefix in ["facts", "reason", "open"] {
        let workload = variation(prefix);
        put_tagged(
            &store,
            DomainTag::Dataset,
            &serde_json::to_value(&workload.items).unwrap(),
        )
        .await;
        let swarm = f.swarm(pair.clone(), &workload, quality.clone());
        swarms.push(swarm.hash.clone().unwrap());
    }
    for root in swarms.iter().chain([&pair, &redundant]) {
        put_closure(&store, &f.registry, root).await;
    }

    let config = SearchConfig {
        population: "pop-1".to_owned(),
        swarm: swarms.clone(),
        evaluation: HashId::from_sha256([3; 32]),
        price_table: agent_testkit::price_table().id,
        config_ref: HashId::from_sha256([4; 32]),
        gate_policy: HashId::from_sha256([8; 32]),
        seeds: vec![pair, redundant],
        offspring: 2,
        budget_cost: 10_000.0,
        interval_ms: 0,
        archive: Some(ArchiveConfig { spec: None }),
        campaign: None,
    };

    let env = Environment::load_variations(
        &store,
        &config.swarm,
        &config.evaluation,
        agent_testkit::price_table(),
    )
    .await
    .expect("environment");

    let state = bootstrap_state(
        Population {
            id: config.population.clone(),
            kind: "agent".to_owned(),
            level: LEVEL,
            shard: SHARD.to_owned(),
        },
        config.config_ref.clone(),
        config.seeds.clone(),
    );

    let mut registry = InMemoryRegistry::new();
    for member in state.members().into_iter().cloned().collect::<Vec<_>>() {
        let loaded = agent_s1::closure::load(&store, &member)
            .await
            .expect("closure");
        for id in &loaded.visited {
            if let Some(u) = Resolver::unit(&loaded.registry, id) {
                let _ = registry.put_unit(u.clone());
            } else if let Some(p) = Resolver::primitive(&loaded.registry, id) {
                let _ = registry.put(p.clone());
            }
        }
    }

    let fence = store
        .lease(Zone::Inbound, SHARD, 300_000)
        .await
        .expect("the lease");
    let mut loops = Loops::new(
        Arc::new(env),
        vec![fake_connection(models)],
        registry,
        state,
        // Three variations, which is what the environment holds.
        search_settings(&config, 3),
        fence,
    )
    .expect("loops");
    loops.set_interval_ms(0);
    let view = agent_s1::archive::open(&store, &ArchiveConfig { spec: None }, LEVEL, 2)
        .await
        .expect("the archive opens");
    loops.with_archive(view);

    Fixture { store, loops }
}

/// Run `n` generations, each followed by the archive commit, and return the
/// placements the commits produced and every event the generations drafted.
async fn generations(f: &mut Fixture, n: usize) -> (usize, Vec<agent_obs::sink::Draft>) {
    let mut placements = 0;
    let mut events = vec![];
    for _ in 0..n {
        let produced = f
            .loops
            .selection_step(&SHARD.to_owned())
            .expect("a generation");
        events.extend(produced.events);
        for object in f.loops.new_objects().expect("minted") {
            let bytes = canon::object_bytes(object.tag, &object.value).unwrap();
            f.store
                .put_verified(Zone::Inbound, &object.id, &bytes)
                .await
                .expect("minted object lands");
        }
        // The records the commit will be decided on, before the commit names them.
        for record in f.loops.archive_records().expect("the records") {
            let bytes = canon::object_bytes(record.tag, &record.value).unwrap();
            f.store
                .put_verified(Zone::Inbound, &record.id, &bytes)
                .await
                .expect("the record lands");
        }
        let committed = f
            .loops
            .archive_commit(&SHARD.to_owned())
            .expect("the commit runs");
        // Cells, not events: every commit also appends one `archive_recorded`,
        // which is the generation boundary and not a placement.
        placements += committed
            .events
            .iter()
            .filter(|draft| draft.kind == "elite_replaced")
            .count();
        events.extend(committed.events);
    }
    (placements, events)
}

/// The hypothesis this kills: that a candidate and its incumbent are measured on
/// different Swarms and so on different seeds, and can never share a `(task, seed)`
/// key. They cannot be — one evaluator runs every variation for every candidate and
/// the seeds come from the suite — and three variations with three disjoint task
/// sets pair, generation after generation.
#[tokio::test]
async fn candidates_measured_across_three_swarm_variations_are_paired_against_their_incumbents() {
    let mut f = fixture(&[agent_testkit::MODEL_A, agent_testkit::MODEL_B]).await;
    let (placements, _) = generations(&mut f, 4).await;
    assert!(
        placements > 0,
        "a measured generation takes at least the cells nothing held"
    );
    let view = f.loops.archive_view(&SHARD.to_owned()).expect("a read");
    assert!(
        view["coverage"]["occupied"].as_u64().unwrap() > 0,
        "and the cells it took are occupied: {view}"
    );
    assert!(
        view["unscored"].as_array().unwrap().is_empty(),
        "everything held was measured: {view}"
    );
    assert!(
        view["held"].as_u64().unwrap() > view["coverage"]["occupied"].as_u64().unwrap(),
        "and more Units are held than there are cells, so later candidates did meet \
         an incumbent and were compared against it rather than refused: {view}"
    );
}

/// The defect, reproduced: an environment in which every run fails.
///
/// Nothing is measured, so no cell may be taken — and the archive must say that in
/// those words. Before the fix it did the opposite: it marked every candidate
/// `committed` on a record with no samples, let the first few take cells
/// uncontested, and then refused every challenger for the rest of the run with
/// `no shared (task, seed) pairs`, which is a statement about keys and was never
/// true here.
///
/// C6's funnel now refuses such a candidate a stage earlier — a record with no
/// sample under any of the suite's metrics is a typed failure, not an evaluation — so
/// selection never commits it, the archive is never offered it, and it holds nothing
/// at all. The spend is reported once per candidate by the stage that spent it
/// instead of once per candidate per generation by the placement that refused it.
#[tokio::test]
async fn an_environment_where_every_run_fails_places_nothing_and_says_so_where_it_spent() {
    // The connection offers only the other model, so every call is refused at the
    // broker: an environment fault, which C3 excludes from the evidence.
    let mut f = fixture(&[agent_testkit::MODEL_B]).await;
    let (placements, events) = generations(&mut f, 4).await;
    assert_eq!(
        placements, 0,
        "a run that measured nothing may not take a cell, not even an empty one: an \
         uncontested placement runs no dominance test, so a cell taken here is a \
         cell no later challenger can ever win"
    );

    let view = f.loops.archive_view(&SHARD.to_owned()).expect("a read");
    assert_eq!(
        view["coverage"]["occupied"].as_u64().unwrap(),
        0,
        "no cell is occupied: {view}"
    );
    assert_eq!(
        view["held"].as_u64().unwrap(),
        0,
        "and nothing is held: a candidate the funnel refused was never selected into \
         the population, so the archive is not asked to place it and does not have to \
         refuse it once per candidate per generation: {view}"
    );

    // What the budget bought, said once per candidate by the stage that spent it.
    let outcomes: Vec<&serde_json::Value> = events
        .iter()
        .filter(|e| e.kind == "experiment_outcome")
        .map(|e| &e.data)
        .collect();
    assert!(!outcomes.is_empty(), "the generations funnelled children");
    assert!(
        outcomes.iter().all(|o| o["kind"] == "infra_error"),
        "every one of them is the environment's failure and not the candidate's: {:?}",
        outcomes
            .iter()
            .map(|o| o["kind"].clone())
            .collect::<Vec<_>>()
    );
    assert!(
        outcomes
            .iter()
            .all(|o| o["result"]["unscored"]["reason"]["infra_error"].as_u64() > Some(0)),
        "and each says why, with its count: {outcomes:?}"
    );
}
