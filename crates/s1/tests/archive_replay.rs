//! The archive is a projection: a writer that is dropped and rebuilt from its own
//! log alone comes back with the same cells.
//!
//! This is the claim `SearchSnapshot::rebuilt` was hardcoded `false` for. C5's
//! `rebuild::replay` reconstructs a view from the log, but its input is not an
//! `Event` — a placement needs the Unit's body *and* the `Evaluated` record its cell
//! was decided on — and the log carried only the `evaluation` *hash*, which names
//! the evaluation **spec** and is the same hash for every member of the population.
//! Nothing stored the record. So a restarted writer started from an empty view,
//! `GET /archive`'s coverage could only ever mean "since this writer started", and on
//! the compose stack that read as 1920 cells with nothing in any of them over a
//! population of 394 members with a thousand generations behind it.
//!
//! What is asserted here is equality against the pre-restart view — the same
//! occupied cells, the same elites, the same `since` — and not a coverage count that
//! happens to agree. A fold that placed the right *number* of cells in the wrong
//! ones is the failure this is written to catch.
//!
//! It sits beside `search_tick.rs`, which is the same shape for the population:
//! folded from the log, not carried in memory.

use std::sync::Arc;

use agent_contracts::store::Zone;
use agent_contracts::types::{Fence, HashId, Population};
use agent_core::canon::{self, DomainTag};
use agent_library::registry::{InMemoryRegistry, Resolver};
use agent_s1::closure::references;
use agent_s1::config::{ArchiveConfig, ConnectionConfig, ConnectionProtocol, SearchConfig};
use agent_s1::evaluate::Environment;
use agent_s1::loops::{Loops, bootstrap_state, replay_state, search_settings};
use agent_s1::plugins::{Archive, Selection};
use agent_s1::storelog::StoreLog;
use agent_s1::writer::{Log, Writer};
use agent_store::backend::Split;
use agent_store::backend::any::{AnyBackend, AnyLog, AnyObjects};
use agent_store::backend::memory::MemoryBackend;
use agent_store::{Identity, Store};

const SHARD: &str = "pop-1-0";
const LEVEL: u8 = 2;
const NOW: i64 = 1_700_000_000_000;

fn store() -> Arc<Store<AnyBackend>> {
    Arc::new(Store::new(
        Split::new(
            AnyObjects::Memory(MemoryBackend::new()),
            AnyLog::Memory(MemoryBackend::new()),
        ),
        Identity::inbound("s1-archive-replay-test"),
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

/// The store, seeded with the environment and the seed lineages, and the `[search]`
/// section a deployment would write.
async fn staged() -> (Arc<Store<AnyBackend>>, SearchConfig) {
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

    let config = SearchConfig {
        population: "pop-1".to_owned(),
        swarm: vec![swarm_hash],
        evaluation: HashId::from_sha256([3; 32]),
        price_table: agent_testkit::price_table().id,
        config_ref: HashId::from_sha256([4; 32]),
        gate_policy: HashId::from_sha256([8; 32]),
        seeds: vec![pair, redundant],
        offspring: 2,
        budget_cost: 100.0,
        interval_ms: 0,
        archive: Some(ArchiveConfig { spec: None }),
        campaign: None,
    };
    (store, config)
}

/// `open_search`, as the binary runs it: the environment, the population folded from
/// the log, the closure of the members that fold left standing, the archive, and —
/// this is the part under test — the archive folded back out of the same log.
async fn open_search(store: &Arc<Store<AnyBackend>>, config: &SearchConfig) -> (Loops, Fence) {
    let env = Environment::load_variations(
        store,
        &config.swarm,
        &config.evaluation,
        agent_testkit::price_table(),
    )
    .await
    .expect("environment");

    let mut state = bootstrap_state(
        Population {
            id: config.population.clone(),
            kind: "agent".to_owned(),
            level: LEVEL,
            shard: SHARD.to_owned(),
        },
        config.config_ref.clone(),
        config.seeds.clone(),
    );
    let log = StoreLog::new(Arc::clone(store));
    let events = log.read(&SHARD.to_owned(), 0, 10_000).await.expect("read");
    state = replay_state(state, &events);

    let mut registry = InMemoryRegistry::new();
    for member in state.members().into_iter().cloned().collect::<Vec<_>>() {
        let loaded = agent_s1::closure::load(store, &member)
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
        search_settings(config, 1),
        fence.clone(),
    )
    .expect("loops");
    loops.set_interval_ms(config.interval_ms);

    let archive = config.archive.as_ref().expect("this population has one");
    let view = agent_s1::archive::open(store, archive, LEVEL, config.seeds.len() as u32)
        .await
        .expect("the archive opens");
    let spec = view.spec().id.clone();
    loops.with_archive(view);

    let folded =
        agent_s1::archive::fold_recorded(agent_s1::archive::Folded::default(), &spec, &events);
    let read = std::sync::atomic::AtomicU64::new(0);
    let input = agent_s1::archive::replay_input(store.as_ref(), folded, &read).await;
    // What the start-up publishes as it folds: one count per pair it was asked for,
    // which is what makes the figure a fraction of `named` rather than of the
    // subset that happened to resolve.
    assert_eq!(
        read.load(std::sync::atomic::Ordering::Relaxed),
        input.named,
        "the progress counter counts every pair the fold was asked for"
    );
    loops
        .rebuild_archive(&input, &std::sync::atomic::AtomicU64::new(0))
        .expect("the replay runs");
    (loops, fence)
}

/// One turn, in the order `search_turn` runs it: the minted objects, then the
/// records the archive commit will be decided on, then the commit, then the append.
async fn turn(store: &Arc<Store<AnyBackend>>, loops: &mut Loops, fence: &Fence) {
    let produced = loops
        .selection_step(&SHARD.to_owned())
        .expect("a generation");
    for object in loops.new_objects().expect("minted") {
        let bytes = canon::object_bytes(object.tag, &object.value).unwrap();
        store
            .put_verified(Zone::Inbound, &object.id, &bytes)
            .await
            .expect("minted object lands");
    }
    // Before the commit, not after: the commit appends an `archive_recorded` naming
    // each record by address, and an event naming an object the store does not hold
    // is a dangling reference.
    for record in loops.archive_records().expect("the records") {
        let bytes = canon::object_bytes(record.tag, &record.value).unwrap();
        store
            .put_verified(Zone::Inbound, &record.id, &bytes)
            .await
            .expect("the record lands");
    }
    let committed = loops
        .archive_commit(&SHARD.to_owned())
        .expect("the commit runs");

    let mut writer = Writer::new(SHARD.to_owned(), "s1-a");
    let mut log = StoreLog::new(Arc::clone(store));
    writer
        .append(&produced.events, &mut log, fence)
        .await
        .expect("the generation's events");
    writer
        .append(&committed.events, &mut log, fence)
        .await
        .expect("the archive's events");
}

/// The claim. Two generations, then the writer is dropped, and what comes back from
/// the log alone is the same archive.
#[tokio::test]
async fn a_writer_rebuilt_from_its_own_log_comes_back_with_the_same_cells() {
    let (store, config) = staged().await;

    let before = {
        let (mut loops, fence) = open_search(&store, &config).await;
        assert_eq!(
            loops.archive_rebuild().state,
            agent_s1::archive::RebuildState::Empty,
            "a fresh population's log names no record, which is not the same claim \
             as a rebuilt archive"
        );
        // Two, because one would not test the generation boundary: dwell and `since`
        // are counted in boundaries, and a replay that dropped them would hand back
        // the same cells with every incumbent eternally young.
        turn(&store, &mut loops, &fence).await;
        turn(&store, &mut loops, &fence).await;
        let snapshot = loops
            .archive_snapshot(NOW)
            .expect("the writer published one");
        assert!(
            snapshot.coverage.occupied > 0,
            "the archive took cells, or there is nothing to rebuild: {snapshot:?}"
        );
        assert!(
            !snapshot.rebuilt,
            "this view was filled by this writer, so its coverage is coverage since \
             it started"
        );
        snapshot
        // And the writer goes away, with everything it held.
    };

    let (loops, _) = open_search(&store, &config).await;
    let after = loops
        .archive_snapshot(NOW)
        .expect("the rebuilt writer publishes one");

    assert_eq!(
        after.cells, before.cells,
        "the same occupied cells, the same elites and the same `since` — not a \
         coverage count that happens to match"
    );
    assert_eq!(after.coverage, before.coverage);
    assert_eq!(
        after.generation, before.generation,
        "dwell is counted in generations, so the boundaries are part of what is \
         replayed"
    );
    assert_eq!(after.unscored, before.unscored);
    assert_eq!(after.without_fitness, before.without_fitness);
    assert_eq!(after.spec.id, before.spec.id);

    // And it says so, on evidence a reader can check: the counts are what the log
    // named and what the store produced for it.
    assert!(after.rebuilt, "{:?}", after.rebuild);
    assert_eq!(
        after.rebuild.state,
        agent_s1::archive::RebuildState::Rebuilt
    );
    assert_eq!(after.rebuild.generations, 2, "{:?}", after.rebuild);
    assert_eq!(
        after.rebuild.named,
        after.rebuild.shown + after.rebuild.refused,
        "every record the log named was dereferenced and shown again: {:?}",
        after.rebuild
    );
    assert_eq!(
        after.rebuild.missing, 0,
        "nothing was missing, which is the only thing that makes `rebuilt` true"
    );
    assert!(
        after.rebuild.through_seq > 0,
        "the fold says how far into the log it read: {:?}",
        after.rebuild
    );
}

/// A log written before this change names no record. A node that refused to start
/// over one would be a migration nobody asked for, so it starts, the archive is
/// empty, and the view says which of the two reasons that is.
#[tokio::test]
async fn an_archive_with_no_records_in_its_log_starts_empty_and_says_so() {
    let (store, config) = staged().await;
    // A log with a generation in it and no `archive_recorded`: exactly the shape of
    // a log from before the archive recorded what it was shown.
    {
        let (mut loops, fence) = open_search(&store, &config).await;
        let produced = loops
            .selection_step(&SHARD.to_owned())
            .expect("a generation");
        for object in loops.new_objects().expect("minted") {
            let bytes = canon::object_bytes(object.tag, &object.value).unwrap();
            store
                .put_verified(Zone::Inbound, &object.id, &bytes)
                .await
                .expect("minted object lands");
        }
        let mut writer = Writer::new(SHARD.to_owned(), "s1-a");
        let mut log = StoreLog::new(Arc::clone(&store));
        writer
            .append(&produced.events, &mut log, &fence)
            .await
            .expect("the generation's events");
    }

    let (loops, _) = open_search(&store, &config).await;
    let snapshot = loops.archive_snapshot(NOW).expect("a snapshot");
    assert!(
        !snapshot.rebuilt,
        "nothing was folded, so the coverage figure is not lifetime coverage"
    );
    assert_eq!(
        snapshot.rebuild.state,
        agent_s1::archive::RebuildState::Empty,
    );
    assert_eq!(snapshot.rebuild.named, 0);
    assert_eq!(snapshot.rebuild.generations, 0);
    assert!(
        snapshot.cells.is_empty(),
        "and it holds nothing rather than registering every member at the bottom of \
         every axis: {:?}",
        snapshot.cells
    );
    assert!(
        snapshot.rebuild.through_seq > 0,
        "the log is not empty, which is what tells this apart from a population \
         that has done nothing: {:?}",
        snapshot.rebuild
    );
}

/// A record the store cannot produce is one placement this view does not make, and
/// the snapshot says `partial` rather than rounding up to `rebuilt`.
///
/// A cell resting on evidence nobody can dereference is the one thing worse than an
/// empty cell — the same rule `archive_commit`'s refusal line states.
#[tokio::test]
async fn a_record_the_store_cannot_produce_makes_the_rebuild_partial() {
    let (store, config) = staged().await;
    let (mut loops, fence) = open_search(&store, &config).await;
    turn(&store, &mut loops, &fence).await;
    let spec = loops.archive_snapshot(NOW).expect("a snapshot").spec.id;
    drop(loops);

    let log = StoreLog::new(Arc::clone(&store));
    let events = log.read(&SHARD.to_owned(), 0, 10_000).await.expect("read");
    let mut folded =
        agent_s1::archive::fold_recorded(agent_s1::archive::Folded::default(), &spec, &events);
    assert_eq!(folded.commits.len(), 1);
    // One pair naming a record address nothing was ever stored under.
    folded.commits[0].shown.push(agent_s1::archive::Shown {
        unit: config.seeds[0].clone(),
        record: HashId::from_sha256([0xab; 32]),
    });

    let read = std::sync::atomic::AtomicU64::new(0);
    let input = agent_s1::archive::replay_input(store.as_ref(), folded, &read).await;
    assert_eq!(input.missing, 1, "the address is not in the store");
    // Counted even though it could not be dereferenced: a pair the store cannot
    // produce is progress through the fold, and the shortfall is `missing`.
    assert_eq!(read.load(std::sync::atomic::Ordering::Relaxed), input.named);

    let (mut loops, _) = open_search(&store, &config).await;
    // `open_search` has already replayed this log, so the view holds entries: a
    // second replay into it would apply every record twice and reorder the lineage
    // roots the island assignment indexes into.
    let err = loops
        .rebuild_archive(&input, &std::sync::atomic::AtomicU64::new(0))
        .expect_err("a view that already holds entries is not one to replay into");
    assert!(err.to_string().contains("archive"), "{err}");

    // Into a view that holds nothing, which is where a restart does it.
    let (mut fresh, _) = open_search(&store, &config).await;
    let view = agent_s1::archive::open(
        &store,
        config.archive.as_ref().unwrap(),
        LEVEL,
        config.seeds.len() as u32,
    )
    .await
    .expect("a second view over the same spec");
    fresh.with_archive(view);
    fresh
        .rebuild_archive(&input, &std::sync::atomic::AtomicU64::new(0))
        .expect("the replay runs");
    let rebuild = fresh.archive_rebuild();
    assert_eq!(rebuild.state, agent_s1::archive::RebuildState::Partial);
    assert_eq!(rebuild.missing, 1);
    assert!(
        !fresh.archive_snapshot(NOW).expect("a snapshot").rebuilt,
        "a partial fold is not a rebuilt archive, and a boolean that rounded it up \
         would put a lifetime coverage figure on a sheet the log contradicts"
    );
}
