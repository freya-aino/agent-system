//! The adoption rule, run on campaigns that happened.
//!
//! `baseline::adopt` decides whether a method may replace the MCMC baseline, and
//! until now it had only ever been fed hand-written `MethodResult` literals — so
//! the arithmetic was verified and the comparison had never been run on a measured
//! outcome. This runs it on ten real campaigns: five paired, each pair the *same*
//! campaign — same id, same seeds, same datasets, same budget — spent by two
//! methods over the same starting population, with every evaluation a real run of
//! a candidate against the testkit's Swarm.

use std::sync::Arc;

use agent_contracts::campaign::{
    Campaign, HardStop, MethodRef, Plateau, PlateauMetric, StopPolicy,
};
use agent_contracts::store::Zone;
use agent_contracts::types::{Budget, HashId, Population, ShardId};
use agent_meta_optimizer::baseline;
use agent_meta_optimizer::rl::{Features, Learned, Policy};
use agent_s1::config::{ConnectionConfig, ConnectionProtocol, SearchConfig};
use agent_s1::loops::Loops;
use agent_s1::plugins::MetaOptimizer;
use agent_store::backend::Split;
use agent_store::backend::any::{AnyBackend, AnyLog, AnyObjects};
use agent_store::backend::memory::MemoryBackend;
use agent_store::{Identity, Store};

const SHARD: &str = "pop-1-0";
/// How much one campaign may spend. Small, because both halves of a pair have to
/// spend the same amount to be comparable at all, and a budget that buys one
/// generation is the only one a test can hold to.
const CAMPAIGN_COST: f64 = 0.0005;

fn store() -> Arc<Store<AnyBackend>> {
    Arc::new(Store::new(
        Split::new(
            AnyObjects::Memory(MemoryBackend::new()),
            AnyLog::Memory(MemoryBackend::new()),
        ),
        Identity::inbound("s1-baseline-test"),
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

async fn put_closure(
    store: &Store<AnyBackend>,
    registry: &agent_library::registry::InMemoryRegistry,
    root: &HashId,
) {
    use agent_library::registry::Resolver;
    let mut frontier = vec![root.clone()];
    let mut seen = std::collections::BTreeSet::new();
    while let Some(id) = frontier.pop() {
        if !seen.insert(id.clone()) {
            continue;
        }
        let (tag, value) = if let Some(unit) = Resolver::unit(registry, &id) {
            (
                agent_core::canon::DomainTag::Unit,
                serde_json::to_value(unit).unwrap(),
            )
        } else if let Some(p) = Resolver::primitive(registry, &id) {
            (
                agent_core::canon::DomainTag::Primitive,
                serde_json::to_value(p).unwrap(),
            )
        } else {
            continue;
        };
        frontier.extend(agent_s1::closure::references(&value));
        let bytes = agent_core::canon::object_bytes(tag, &value).unwrap();
        store
            .put_verified(Zone::Inbound, &id, &bytes)
            .await
            .expect("object lands");
    }
}

async fn put_tagged(
    store: &Store<AnyBackend>,
    tag: agent_core::canon::DomainTag,
    v: &serde_json::Value,
) -> HashId {
    let bytes = agent_core::canon::object_bytes(tag, v).unwrap();
    store.put(Zone::Inbound, &bytes).await.expect("put")
}

/// One campaign: the experiment. The method is what spends its budget, so a pair
/// shares this record and differs only in `method`.
fn campaign(n: u8, method: MethodRef) -> Campaign {
    Campaign {
        id: HashId::from_sha256([n; 32]),
        goal: "a cheaper qa agent at no loss of quality".into(),
        meta_optimizer: HashId::from_sha256([0x5b; 32]),
        optimizer_template: HashId::from_sha256([4; 32]),
        populations: vec![Population {
            id: "pop-1".to_owned(),
            kind: "agent".to_owned(),
            level: 2,
            shard: SHARD.to_owned(),
        }],
        budget: Budget {
            tokens: 0,
            cost: CAMPAIGN_COST,
            wall_ms: 0,
            runs: 0,
        },
        price_table: agent_testkit::price_table().id,
        seeds: vec![],
        datasets: vec![],
        method,
        stop: StopPolicy {
            plateau: Plateau {
                metric: PlateauMetric::ValueFunction,
                window: 3,
                min_improvement: 0.01,
                consecutive: 2,
            },
            confirm_with_real_eval: true,
            hard: HardStop {
                budget: Budget {
                    tokens: 0,
                    cost: CAMPAIGN_COST,
                    wall_ms: 0,
                    runs: 0,
                },
                max_generations: None,
                max_wall_ms: None,
            },
        },
    }
}

fn trained() -> Learned {
    let policy = Policy::new(
        vec![
            "prompt_edit".to_owned(),
            "model_swap".to_owned(),
            "remove_node".to_owned(),
        ],
        0.2,
    )
    .expect("a policy");
    Learned::new(policy, Features::of(2, 1, false, 0.1))
}

/// Ten campaigns, five pairs, and the adoption rule run on what they measured.
#[tokio::test]
async fn the_adoption_rule_runs_on_paired_campaigns_that_actually_ran() {
    let store = store();
    let shard: ShardId = SHARD.to_owned();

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
        agent_core::canon::DomainTag::Metric,
        &serde_json::to_value(&qdef).unwrap(),
    )
    .await;
    let workload = agent_testkit::workload(2);
    put_tagged(
        &store,
        agent_core::canon::DomainTag::Dataset,
        &serde_json::to_value(&workload.items).unwrap(),
    )
    .await;
    let swarm = f.swarm(pair.clone(), &workload, quality);
    let swarm_hash = swarm.hash.clone().unwrap();
    for root in [&swarm_hash, &pair, &redundant] {
        put_closure(&store, &f.registry, root).await;
    }

    let config = SearchConfig {
        archive: None,
        campaign: None,
        population: "pop-1".to_owned(),
        swarm: vec![swarm_hash.clone()],
        evaluation: HashId::from_sha256([3; 32]),
        price_table: agent_testkit::price_table().id,
        config_ref: HashId::from_sha256([4; 32]),
        gate_policy: HashId::from_sha256([8; 32]),
        seeds: vec![pair.clone(), redundant.clone()],
        offspring: 2,
        budget_cost: 100.0,
        interval_ms: 0,
    };
    let env = Arc::new(
        agent_s1::evaluate::Environment::load_variations(
            &store,
            &config.swarm,
            &config.evaluation,
            agent_testkit::price_table(),
        )
        .await
        .expect("environment"),
    );
    // The closure of the population's members, kept as values rather than as a
    // registry: each campaign gets its own registry, because a step mints into one.
    let mut units = vec![];
    let mut primitives = vec![];
    for member in [&pair, &redundant] {
        let loaded = agent_s1::closure::load(&store, member)
            .await
            .expect("closure");
        for id in &loaded.visited {
            if let Some(u) = agent_library::registry::Resolver::unit(&loaded.registry, id) {
                units.push(u.clone());
            } else if let Some(p) =
                agent_library::registry::Resolver::primitive(&loaded.registry, id)
            {
                primitives.push(p.clone());
            }
        }
    }
    let fence = store
        .lease(Zone::Inbound, SHARD, 30_000)
        .await
        .expect("the lease");

    // A fresh population per campaign, so both halves of a pair face the same
    // starting members: a comparison in which one method inherited the other's
    // candidates would not be a comparison of the methods.
    let fresh = || {
        let state = agent_s1::loops::bootstrap_state(
            Population {
                id: config.population.clone(),
                kind: "agent".to_owned(),
                level: 2,
                shard: SHARD.to_owned(),
            },
            config.config_ref.clone(),
            config.seeds.clone(),
        );
        Loops::new(
            Arc::clone(&env),
            vec![fake_connection()],
            agent_s1::loops::registry_of(units.clone(), primitives.clone()).expect("registry"),
            state,
            agent_s1::loops::search_settings(&config, 1),
            fence.clone(),
        )
        .expect("loops")
    };

    let mut challenger = vec![];
    let mut default = vec![];
    for n in 0..5u8 {
        for method in [MethodRef::Mcmc, MethodRef::Rl] {
            let mut loops = fresh();
            if method == MethodRef::Rl {
                // The policy a campaign naming `rl` runs under; without one the
                // campaign is refused, which is the whole point of the refusal.
                loops.with_policy(trained());
            }
            loops.with_campaign(campaign(n + 1, method.clone()));
            loops.meta_optimizer_step(&shard).expect("a campaign step");
            let result = loops
                .take_method_result()
                .expect("a campaign that ran has a result");
            assert_eq!(result.method, method);
            if method == MethodRef::Rl {
                challenger.push(result);
            } else {
                default.push(result);
            }
        }
    }
    assert_eq!(challenger.len(), 5);

    // The pairs are comparable: one campaign, one price table, the same seeds and
    // datasets, and — because a slice stops on its budget rather than on a
    // generation count — the same spend to within C7's tolerance.
    for (a, b) in challenger.iter().zip(&default) {
        baseline::comparable(a, b).unwrap_or_else(|e| {
            panic!(
                "a pair of the same campaign is not comparable: {e} \
                 (rl spent {}, mcmc spent {})",
                a.spent.cost, b.spent.cost
            )
        });
    }

    let adoption = baseline::adopt(&challenger, &default).expect("the comparison runs");
    assert_eq!(adoption.n_campaigns, 5, "five paired campaigns");

    // **And what the measurement says is that it cannot tell them apart.** Every
    // campaign's value is the same, because the only metric this environment ships
    // is `completion_rate` — programmatic, payload-blind, and saturated: every
    // candidate finishes, so every pair is a tie, and the sign test conditions on
    // the decided pairs, of which there are none.
    //
    // That is the honest outcome of running the rule on measured outcomes rather
    // than on literals, and it is a statement about the evidence rather than about
    // the methods: telling two search methods apart needs a metric with spread,
    // which means a *quality* metric, which needs a hand-labelled corpus to
    // calibrate against. None exists, so no method can be adopted here yet — which
    // is the rule working rather than failing.
    for (a, b) in challenger.iter().zip(&default) {
        assert_eq!(
            a.value, b.value,
            "a saturated metric makes every pair a tie: {} vs {}",
            a.value, b.value
        );
    }
    assert_eq!(adoption.wins, 0);
    assert!((adoption.p_value - 1.0).abs() < 1e-12, "no decided pair");
    assert!(
        !adoption.adopt,
        "a method is not adopted on evidence that distinguishes nothing: {:?}",
        adoption.reasons
    );
    assert!(
        adoption.reasons.iter().any(|r| r.contains("sign test")),
        "and the reason is the test, not the campaign count: {:?}",
        adoption.reasons
    );
    assert_eq!(
        baseline::default_method(&adoption, &MethodRef::Rl),
        MethodRef::Mcmc,
        "the MCMC baseline stays the default until it loses properly"
    );
}
