//! A campaign runs: C7 plans slices, C6 runs the generations inside them, and both
//! the decisions and the work they caused reach the log.
//!
//! `plugins::MetaOptimizer` had an implementation that nothing constructed —
//! `Loops::with_campaign` had no caller and no config section named a campaign — so
//! no campaign had ever been run by the service. It also called `run_campaign`,
//! which runs C6's bandit for every method including `rl`: the one way a campaign
//! can report a result under a method that did not produce it.
//!
//! This drives the real seam: a real store, a real environment over the fake
//! provider, C7's own `run_campaign_with`, and the writer appending what the
//! campaign produced under the shard's fence.

use std::sync::Arc;

use agent_contracts::campaign::MethodRef;
use agent_contracts::store::Zone;
use agent_contracts::types::{HashId, Population};
use agent_core::canon::{self, DomainTag};
use agent_library::registry::{InMemoryRegistry, Resolver};
use agent_s1::closure::references;
use agent_s1::config::{CampaignConfig, ConnectionConfig, ConnectionProtocol, SearchConfig};
use agent_s1::evaluate::Environment;
use agent_s1::loops::{Loops, bootstrap_state, replay_state, search_settings};
use agent_s1::plugins::MetaOptimizer;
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
        Identity::inbound("s1-campaign-test"),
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

async fn put_tagged(store: &Store<AnyBackend>, tag: DomainTag, v: &serde_json::Value) {
    let bytes = canon::object_bytes(tag, v).unwrap();
    store.put(Zone::Inbound, &bytes).await.expect("put");
}

fn declared(method: MethodRef) -> CampaignConfig {
    CampaignConfig {
        id: HashId::from_sha256([0x5a; 32]),
        goal: "a cheaper assistant at no loss of quality".to_owned(),
        meta_optimizer: HashId::from_sha256([0x5b; 32]),
        method,
        // Small on purpose: a slice's share is the budget divided by slices, and
        // what this test is about is that the campaign *runs and stops*, which the
        // hard backstop below makes quick.
        budget_cost: 2.0,
        max_generations: Some(1),
    }
}

struct Fixture {
    store: Arc<Store<AnyBackend>>,
    loops: Loops,
    fence: agent_contracts::types::Fence,
    config: SearchConfig,
}

/// Everything `open_search` does, with a `[search.campaign]` section.
async fn fixture(campaign: Option<CampaignConfig>) -> Fixture {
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
    let workload = agent_testkit::workload(3);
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
        archive: None,
        campaign,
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

    // 300 s, not the 30 s `agent_s1::shards::DEFAULT_TTL_MS` a deployment runs: this
    // fixture hands the fence to `Loops` for the whole of a campaign slice and
    // cannot re-take it mid-step, so its TTL is a bound on how long the test itself
    // may take and not a statement about a deployment. At 30 s a full-workspace run
    // here failed once at `writer.append` with `Fenced { shard: "pop-1-0", epoch: 0
    // }` and did not reproduce in six later runs — a loaded machine, not a bug.
    // `archive_pairing.rs` already leases for 300 s for the same reason.
    let fence = store
        .lease(Zone::Inbound, SHARD, 300_000)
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
    if let Some(declared) = &config.campaign {
        let campaign = agent_s1::campaign::of(&config, declared, &SHARD.to_owned(), LEVEL)
            .expect("the campaign is built from what the search pins");
        loops.with_campaign(campaign);
    }

    Fixture {
        store,
        loops,
        fence,
        config,
    }
}

/// The campaign runs, the slices run generations, and the log carries both the
/// decision and the work it caused.
#[tokio::test]
async fn a_campaign_runs_its_slices_and_the_log_records_the_decision_and_the_work() {
    let mut f = fixture(Some(declared(MethodRef::Mcmc))).await;
    assert!(
        f.loops.has_campaign(),
        "C7 drives C6 for this population, so the writer runs campaign slices"
    );

    let produced = f
        .loops
        .meta_optimizer_step(&SHARD.to_owned())
        .expect("the campaign runs");

    let kinds: Vec<&str> = produced.events.iter().map(|d| d.kind).collect();
    assert!(
        kinds.contains(&"campaign_started"),
        "a campaign says it started: {kinds:?}"
    );
    assert!(
        kinds.contains(&"campaign_stopped"),
        "and why it stopped, or \"why did this campaign end\" is unanswerable \
         from the log: {kinds:?}"
    );
    assert!(
        kinds.contains(&"committed"),
        "the slices' own work travels with the campaign's decisions: {kinds:?}"
    );
    assert!(
        kinds.iter().filter(|k| **k == "generation").count() >= 2,
        "a slice is a run of generations and records itself as one too: {kinds:?}"
    );

    let started = produced
        .events
        .iter()
        .find(|d| d.kind == "campaign_started")
        .expect("the start event");
    assert_eq!(
        started.subject,
        HashId::from_sha256([0x5a; 32]),
        "filed under the campaign, which is the field the kind indexes"
    );
    let start: agent_contracts::events::CampaignStarted =
        serde_json::from_value(started.data.clone()).expect("C7's own payload");
    assert_eq!(start.method, MethodRef::Mcmc);
    assert_eq!(
        start.optimizer_template, f.config.config_ref,
        "the campaign configures the L4 Unit this population actually runs under"
    );
    assert_eq!(start.budget.cost, 2.0);

    let stopped: agent_contracts::events::CampaignStopped = produced
        .events
        .iter()
        .find(|d| d.kind == "campaign_stopped")
        .map(|d| serde_json::from_value(d.data.clone()).expect("C7's own payload"))
        .expect("the stop event");
    assert_eq!(
        stopped.reason,
        agent_contracts::events::StopReason::Budget,
        "the hard backstop fired, which is what a one-generation campaign asked for"
    );

    // The objects the slices minted, before the events that name them.
    let minted = f.loops.new_objects().expect("minted");
    assert!(
        !minted.is_empty(),
        "a campaign's generations produce candidates like any other"
    );
    for object in &minted {
        let bytes = canon::object_bytes(object.tag, &object.value).unwrap();
        f.store
            .put_verified(Zone::Inbound, &object.id, &bytes)
            .await
            .expect("minted object lands");
    }

    // Then the events, through the writer, under the fence.
    let mut writer = Writer::new(SHARD.to_owned(), "s1-a");
    let mut log = StoreLog::new(Arc::clone(&f.store));
    writer
        .append(&produced.events, &mut log, &f.fence)
        .await
        .expect("the append");
    let events = log.read(&SHARD.to_owned(), 0, 1_000).await.expect("read");
    assert_eq!(events.len(), produced.events.len());

    // And the population a restart rebuilds is the one the campaign left behind:
    // the generations a slice ran are the log's, not a counter in memory.
    let rebuilt = replay_state(
        bootstrap_state(
            Population {
                id: f.config.population.clone(),
                kind: "agent".to_owned(),
                level: LEVEL,
                shard: SHARD.to_owned(),
            },
            f.config.config_ref.clone(),
            f.config.seeds.clone(),
        ),
        &events,
    );
    assert!(
        rebuilt.generation >= 1,
        "a campaign's generations are generations: {}",
        rebuilt.generation
    );
    for member in rebuilt.members() {
        assert!(
            f.store.has(Zone::Inbound, member).await.expect("a read"),
            "{member} is a member the store does not hold"
        );
    }

    // The campaign survives its own step: it is taken out of the loops for the
    // duration so the runner can borrow them, and a campaign dropped on the way out
    // would make the next step report that none is configured.
    assert!(f.loops.has_campaign());
    assert!(f.loops.meta_optimizer_step(&SHARD.to_owned()).is_ok());
}

/// The fold reads what C7 actually emitted, out of the log it was appended to.
///
/// `campaign::fold` exists so `GET /campaigns` is a claim about the deployment
/// rather than about this process: without it the route could only report the
/// campaign running right now, and a restart would erase every campaign that had
/// finished. Pinned here rather than only in the unit tests because the unit tests
/// hand the fold events this crate wrote, and what has to hold is that the fold
/// reads **C7's** shapes — which is also where the one ambiguity is: a slice rides
/// on the `generation` kind, and only `value` tells it from C6's own generation.
#[tokio::test]
async fn the_campaign_a_restart_reads_back_is_the_campaign_c7_ran() {
    let mut f = fixture(Some(declared(MethodRef::Mcmc))).await;
    let produced = f
        .loops
        .meta_optimizer_step(&SHARD.to_owned())
        .expect("the campaign runs");

    let mut writer = Writer::new(SHARD.to_owned(), "s1-a");
    let mut log = StoreLog::new(Arc::clone(&f.store));
    writer
        .append(&produced.events, &mut log, &f.fence)
        .await
        .expect("the append");

    // A second reader over the same log, in pages, which is how a restart folds it.
    let reader = StoreLog::new(Arc::clone(&f.store));
    let mut ledger = agent_s1::campaign::Ledger::default();
    let mut from = 0u64;
    loop {
        let page = reader.read(&SHARD.to_owned(), from, 4).await.expect("read");
        if page.is_empty() {
            break;
        }
        from += page.len() as u64;
        ledger = agent_s1::campaign::fold(ledger, &page);
    }

    assert_eq!(
        ledger.unreadable(),
        0,
        "every campaign event C7 emits decodes to the contract shape it declares"
    );
    assert_eq!(
        ledger.len(),
        1,
        "one campaign ran, and a bare generation is not a second one"
    );
    let record = ledger
        .get(&HashId::from_sha256([0x5a; 32]))
        .expect("the campaign the config declared");
    assert_eq!(record.starts, 1);
    assert_eq!(record.stops, 1);
    let declared = record
        .declared
        .as_ref()
        .expect("`campaign_started` is in the log");
    assert_eq!(declared.method, MethodRef::Mcmc);
    assert_eq!(declared.budget.cost, 2.0);
    assert_eq!(
        declared.optimizer_template, f.config.config_ref,
        "the L4 Unit the campaign configured is the one the population runs under"
    );
    assert_eq!(
        record.last_stop.as_ref().map(|stop| stop.reason),
        Some(agent_contracts::events::StopReason::Budget),
        "the hard backstop fired, which is what a one-generation campaign asked for"
    );
    // The slices, which is the figure the Campaigns view asks for — and the one
    // that would have been wrong if the fold had counted every `generation`.
    assert!(
        record.slices.n >= 1,
        "a campaign's slices are in the log as `generation` events carrying a value"
    );
    let slices = produced
        .events
        .iter()
        .filter(|draft| draft.kind == "generation" && draft.data.get("value").is_some())
        .count() as u64;
    assert_eq!(
        record.slices.n, slices,
        "exactly the slice records, and none of C6's own generations"
    );
    assert!(
        record.slices.spent.cost > 0.0,
        "a slice's cost is what equal-budget comparison rests on: {:?}",
        record.slices
    );
    assert!(
        record.slices.last_value.is_some(),
        "a slice carries the value the campaign ranked it on"
    );
}

/// A campaign naming `rl` is refused, because this service holds no trained policy
/// and running the bandit instead would report the result under a method that did
/// not produce it.
#[tokio::test]
async fn a_campaign_naming_rl_without_a_policy_is_refused_rather_than_run_as_the_bandit() {
    let mut f = fixture(Some(declared(MethodRef::Rl))).await;
    let err = f
        .loops
        .meta_optimizer_step(&SHARD.to_owned())
        .expect_err("rl needs a trained policy");
    let text = err.to_string();
    assert!(text.contains("rl"), "{text}");
    assert!(text.contains("policy"), "{text}");
    // Refused, not dropped: the campaign is still there for a step that can run it.
    assert!(
        f.loops.has_campaign(),
        "a campaign dropped on a refusal would make the next step say there is none"
    );
}

/// The placement rule: a campaign step is the lease holder's, and at most one per
/// shard in flight.
#[tokio::test]
async fn a_campaign_step_refuses_a_shard_the_writer_does_not_hold() {
    let mut f = fixture(Some(declared(MethodRef::Mcmc))).await;
    let err = f
        .loops
        .meta_optimizer_step(&"pop-2-0".to_owned())
        .expect_err("another shard's population is not this writer's to spend on");
    assert!(
        matches!(err, agent_s1::S1Error::Fenced { .. }),
        "two campaigns over one population would interleave: {err}"
    );
}

/// A population with no campaign says so. Running the selection step directly is
/// the M4 shape — "without a Meta-Optimizer the owner supplies the
/// `OptimizerConfig` directly" — not a degraded one.
#[tokio::test]
async fn a_population_with_no_campaign_names_what_it_does_not_have() {
    let mut f = fixture(None).await;
    assert!(!f.loops.has_campaign());
    let err = f
        .loops
        .meta_optimizer_step(&SHARD.to_owned())
        .expect_err("there is no campaign to step");
    assert!(err.to_string().contains("campaign"), "{err}");
}
