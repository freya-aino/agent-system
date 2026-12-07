//! The archive commit happens: candidates a generation measured are placed in
//! C5's MAP-Elites archive, and the placements reach the log.
//!
//! `plugins::Archive` had an implementation that registered members and appended an
//! `elite_replaced` carrying an `ArchiveEntry` — a kind the store knows under a
//! payload it does not, filed under the Unit rather than the archive the kind
//! indexes. It also never ran the dominance test, so **nothing ever became an
//! elite**: `register` places a Unit as `unscored`, and an unscored entry cannot
//! hold a cell.
//!
//! This drives the real seam: the real store, a real generation over the fake
//! provider, C5's own view under a hashed spec, and the writer appending what the
//! commit produced under the shard's fence.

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
use agent_s1::storelog::StoreLog;
use agent_s1::writer::{Log, Writer};
use agent_store::backend::Split;
use agent_store::backend::any::{AnyBackend, AnyLog, AnyObjects};
use agent_store::backend::memory::MemoryBackend;
use agent_store::{Identity, Store};

const SHARD: &str = "pop-1-0";
const LEVEL: u8 = 2;

fn store() -> Arc<Store<AnyBackend>> {
    Arc::new(Store::new(
        Split::new(
            AnyObjects::Memory(MemoryBackend::new()),
            AnyLog::Memory(MemoryBackend::new()),
        ),
        Identity::inbound("s1-archive-test"),
    ))
}

fn fake_connection() -> ConnectionConfig {
    ConnectionConfig {
        name: agent_testkit::CONNECTION.to_owned(),
        base_url: "inproc://fake".to_owned(),
        protocol: ConnectionProtocol::Fake,
        models: vec![
            agent_testkit::MODEL_A.to_owned(),
            agent_testkit::MODEL_B.to_owned(),
        ],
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

struct Fixture {
    store: Arc<Store<AnyBackend>>,
    loops: Loops,
    fence: agent_contracts::types::Fence,
    spec: agent_contracts::archive::ArchiveSpec,
    seeds: Vec<HashId>,
}

/// Everything `open_search` does, with an `[search.archive]` section that names a
/// spec the store holds.
async fn fixture(archive: Option<ArchiveConfig>) -> Fixture {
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
    let workload = agent_testkit::workload(4);
    put_tagged(
        &store,
        DomainTag::Dataset,
        &serde_json::to_value(&workload.items).unwrap(),
    )
    .await;
    let swarm = f.swarm(pair.clone(), &workload, quality);
    let swarm_hash = swarm.hash.clone().unwrap();
    for root in [&swarm_hash, &pair, &redundant] {
        put_closure(&store, &f.registry, root).await;
    }

    let seeds = vec![pair, redundant];
    let config = SearchConfig {
        population: "pop-1".to_owned(),
        swarm: vec![swarm_hash.clone()],
        evaluation: HashId::from_sha256([3; 32]),
        price_table: agent_testkit::price_table().id,
        config_ref: HashId::from_sha256([4; 32]),
        gate_policy: HashId::from_sha256([8; 32]),
        seeds: seeds.clone(),
        offspring: 2,
        budget_cost: 100.0,
        interval_ms: 0,
        archive,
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
        .lease(Zone::Inbound, SHARD, 30_000)
        .await
        .expect("the lease");
    let mut loops = Loops::new(
        Arc::new(env),
        vec![fake_connection()],
        registry,
        state,
        search_settings(&config, 1),
        fence.clone(),
    )
    .expect("loops");
    loops.set_interval_ms(config.interval_ms);

    // The archive, exactly as the binary opens it: one island per seed lineage.
    let mut spec = agent_archive::spec::default_spec(LEVEL, seeds.len() as u32).expect("a spec");
    if let Some(archive) = &config.archive {
        let view = agent_s1::archive::open(&store, archive, LEVEL, seeds.len() as u32)
            .await
            .expect("the archive opens");
        spec = view.spec().clone();
        loops.with_archive(view);
    }

    Fixture {
        store,
        loops,
        fence,
        spec,
        seeds,
    }
}

/// A generation, then the archive commit, then the log.
#[tokio::test]
async fn a_generation_is_placed_in_the_archive_and_the_log_records_the_cells_it_took() {
    // The spec goes in the store first, so the config names an address a deployment
    // could have written down rather than one this test computed.
    let staged = store();
    let spec = agent_archive::spec::default_spec(LEVEL, 2).expect("a level-2 default");
    let address = put_tagged(
        &staged,
        DomainTag::ArchiveSpec,
        &serde_json::to_value(&spec).unwrap(),
    )
    .await;
    drop(staged);

    let mut f = fixture(Some(ArchiveConfig { spec: None })).await;
    assert!(f.loops.has_archive());
    assert_eq!(
        f.spec.id, spec.id,
        "the default spec is the spec: {address} is the address it would be stored \
         under, and the id is the hash of its content"
    );

    // Nothing is in the archive before anything has been measured. An archive full
    // of unscored members would claim a coverage the evidence does not support.
    let before = f
        .loops
        .archive_view(&SHARD.to_owned())
        .expect("the view is a read");
    assert_eq!(before["held"], 0);
    assert_eq!(before["coverage"]["occupied"], 0);

    let produced = f
        .loops
        .selection_step(&SHARD.to_owned())
        .expect("a generation");
    // The minted objects first, as the writer does it: an `elite_replaced` naming a
    // Unit the store does not hold would be a dangling reference.
    for object in f.loops.new_objects().expect("minted") {
        let bytes = canon::object_bytes(object.tag, &object.value).unwrap();
        f.store
            .put_verified(Zone::Inbound, &object.id, &bytes)
            .await
            .expect("minted object lands");
    }

    // Then the records the commit will be decided on, before the commit: it appends
    // an `archive_recorded` naming each one by address, and an event naming an
    // object the store does not hold is a dangling reference.
    let records = f.loops.archive_records().expect("the records");
    assert!(
        !records.is_empty(),
        "a measured generation has a record per member it measured"
    );
    for record in &records {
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
    let cells: Vec<&agent_obs::sink::Draft> = committed
        .events
        .iter()
        .filter(|draft| draft.kind == "elite_replaced")
        .collect();
    assert!(
        !cells.is_empty(),
        "a measured generation takes at least the cells nothing held"
    );
    let members: Vec<HashId> = f.loops.state().members().into_iter().cloned().collect();
    for draft in cells {
        // The indexed subject is the archive, not the Unit: "what happened in this
        // archive" is the query the kind exists for.
        assert_eq!(draft.subject, f.spec.id);
        let event: agent_contracts::events::EliteReplaced =
            serde_json::from_value(draft.data.clone())
                .expect("C5's own payload, not a shape S1 assembled");
        assert_eq!(event.archive, f.spec.id);
        assert!(!event.cell.is_empty(), "a placement names its cell");
        assert!(
            members.contains(&event.new),
            "{} took a cell without being a member of the population",
            event.new
        );
        assert!(
            !event.descriptor.is_empty(),
            "and the descriptor that put it there travels with it"
        );
        assert!(
            draft.evidence.contains(&HashId::from_sha256([3; 32])),
            "the evaluation the placement rests on: a cell taken on evidence nobody \
             can find again is a cell nobody can audit"
        );
    }

    // The view now says what it holds, which is what the dashboard reads.
    let after = f
        .loops
        .archive_view(&SHARD.to_owned())
        .expect("the view is a read");
    assert!(
        after["held"].as_u64().unwrap() > 0,
        "the archive holds the candidates it placed: {after}"
    );
    assert!(
        after["coverage"]["occupied"].as_u64().unwrap() > 0,
        "and reports the descriptor space it has reached: {after}"
    );
    assert_eq!(
        after["generation"], 1,
        "the generation boundary is recorded, or every incumbent stays eternally \
         young and unchallengeable"
    );
    assert!(
        after["unscored"].as_array().unwrap().is_empty()
            || after["held"].as_u64().unwrap() > after["coverage"]["occupied"].as_u64().unwrap(),
        "unscored is a status, not a descriptor of zeroes: {after}"
    );

    // What the archive was shown, which is the replay input of this generation: an
    // `elite_replaced` names only the cells that *moved*, and a view is every entry
    // registered, so a fold of elite replacements alone rebuilds a different
    // archive.
    let recorded: Vec<&agent_obs::sink::Draft> = committed
        .events
        .iter()
        .filter(|draft| draft.kind == agent_s1::archive::RECORDED_KIND)
        .collect();
    assert_eq!(
        recorded.len(),
        1,
        "one per commit: it is the generation boundary as well as the records"
    );
    let shown: agent_s1::archive::Recorded =
        serde_json::from_value(recorded[0].data.clone()).expect("the kind's own payload");
    assert_eq!(recorded[0].subject, f.spec.id);
    assert_eq!(shown.archive, f.spec.id, "coverage is per spec");
    assert_eq!(
        shown.generation, 0,
        "the generation the commit ran in, not the one its boundary opened"
    );
    assert_eq!(
        shown.shown.len(),
        records.len(),
        "every record the commit was shown is named: {shown:?}"
    );
    for pair in &shown.shown {
        assert!(
            f.store
                .has(Zone::Inbound, &pair.record)
                .await
                .expect("a read"),
            "{} decided a placement and the store does not hold it: a cell taken on \
             evidence nobody can find again is a cell nobody can audit",
            pair.record
        );
        // And it reads back as the record it names, verified against the address.
        agent_s1::archive::read_record(f.store.as_ref(), &pair.record)
            .await
            .expect("the record dereferences");
    }

    // And now the claim: the placements are in the log, appended by the one path
    // that appends, under the shard's fence.
    let mut writer = Writer::new(SHARD.to_owned(), "s1-a");
    let mut log = StoreLog::new(Arc::clone(&f.store));
    writer
        .append(&produced.events, &mut log, &f.fence)
        .await
        .expect("the generation's events");
    writer
        .append(&committed.events, &mut log, &f.fence)
        .await
        .expect("the archive's events");
    let events = log.read(&SHARD.to_owned(), 0, 1_000).await.expect("read");
    let elites: Vec<&agent_contracts::trace_event::Event> = events
        .iter()
        .filter(|e| e.kind == "elite_replaced")
        .collect();
    assert_eq!(
        elites.len(),
        committed
            .events
            .iter()
            .filter(|d| d.kind == "elite_replaced")
            .count(),
        "every cell the archive took is in the log: {:?}",
        events.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    for event in elites {
        // The ordering the writer exists to guarantee: the Unit an elite event
        // names is already in the store.
        let unit = event.data["new"]
            .as_str()
            .and_then(|s| HashId::parse(s).ok())
            .expect("a payload naming a Unit");
        assert!(
            f.store.has(Zone::Inbound, &unit).await.expect("a read"),
            "{unit} holds a cell and the store does not have it"
        );
        assert_eq!(
            event.subject, f.spec.id,
            "the store indexed it under the archive, which is what the kind declares"
        );
    }

    // A second commit over the same evidence changes nothing: a Unit already
    // holding its cell is not a challenger to itself, so the cells do not churn.
    let again = f
        .loops
        .archive_commit(&SHARD.to_owned())
        .expect("the commit runs again");
    assert!(
        !again.events.iter().any(|d| d.kind == "elite_replaced"),
        "an elite does not replace itself every generation: {:?}",
        again.events
    );
    assert_eq!(
        again
            .events
            .iter()
            .filter(|d| d.kind == agent_s1::archive::RECORDED_KIND)
            .count(),
        1,
        "and the generation is still recorded, because the boundary is what dwell \
         is counted in: a commit that took no cell and recorded nothing would make \
         every incumbent younger than it is on the next rebuild"
    );
    let _ = f.seeds;
}

/// The placement rule, which is the whole content of the seam's contract: the
/// commit replaces elites, so only the lease holder may run it.
#[tokio::test]
async fn an_archive_commit_refuses_a_shard_the_writer_does_not_hold() {
    let mut f = fixture(Some(ArchiveConfig { spec: None })).await;
    let err = f
        .loops
        .archive_commit(&"pop-2-0".to_owned())
        .expect_err("another shard's population is not this writer's to decide about");
    assert!(
        matches!(err, agent_s1::S1Error::Fenced { .. }),
        "two archives over one population would interleave: {err}"
    );
}

/// A population without an archive says so rather than silently committing to
/// nothing. Searching without one is legal — what is lost is coverage and the
/// router priors C8 reads out of it — so this is a refusal with a reason, not a
/// failure.
#[tokio::test]
async fn a_population_with_no_archive_names_what_it_does_not_have() {
    let mut f = fixture(None).await;
    assert!(!f.loops.has_archive());
    let err = f
        .loops
        .archive_commit(&SHARD.to_owned())
        .expect_err("there is nothing to commit to");
    assert!(err.to_string().contains("archive"), "{err}");
    // The view is a read and says the same thing, rather than reporting an empty
    // archive that does not exist.
    assert!(f.loops.archive_view(&SHARD.to_owned()).is_err());
}

/// A spec named by hash is read out of the store, and a hash the store does not
/// hold is a refusal at start-up rather than a population that searches without the
/// archive its config asked for.
#[tokio::test]
async fn an_archive_spec_is_read_from_the_store_and_a_missing_one_refuses() {
    let store = store();
    let spec = agent_archive::spec::default_spec(LEVEL, 3).expect("a spec");
    let address = put_tagged(
        &store,
        DomainTag::ArchiveSpec,
        &serde_json::to_value(&spec).unwrap(),
    )
    .await;

    let view = agent_s1::archive::open(
        &store,
        &ArchiveConfig {
            spec: Some(address.clone()),
        },
        LEVEL,
        // Ignored when a spec is named: the islands are the spec's, and a config
        // that could override them would make two claims under one hash.
        99,
    )
    .await
    .expect("the stored spec opens");
    assert_eq!(view.spec().id, spec.id);
    assert_eq!(view.spec().islands.n, 3);

    let missing = agent_s1::archive::open(
        &store,
        &ArchiveConfig {
            spec: Some(HashId::from_sha256([7; 32])),
        },
        LEVEL,
        1,
    )
    .await
    .expect_err("a spec the store does not hold");
    assert_eq!(missing.status(), 404, "{missing}");
}
