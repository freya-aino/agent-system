//! A trained RL policy survives the process.
//!
//! This is the claim that was false: `rl::Learned` learns from every slice's
//! `pareto_advance`, and that learning lived only in the `Loops` that held it — so
//! a restart started the next campaign uniform, having thrown away every campaign's
//! worth of evidence the deployment had paid for.
//!
//! What makes it a test rather than a diagram, as in `durability.rs`: the second
//! half opens a *different* `Store` and a *different* `StoreLog` over the same
//! directory, and the policy it runs under is built by folding that log. Nothing is
//! carried across in memory and nothing is read from config. If the preference
//! arrives, it came off the disk.

use std::sync::Arc;

use agent_contracts::campaign::{
    Campaign, HardStop, MethodRef, Plateau, PlateauMetric, StopPolicy,
};
use agent_contracts::store::Zone;
use agent_contracts::types::{Budget, HashId, Population, ShardId};
use agent_meta_optimizer::campaign::{Plan, Slice, SliceOutcome, run_campaign_with};
use agent_meta_optimizer::rl::{Features, Learned, MIN_PROBABILITY, Policy};
use agent_s1::storelog::StoreLog;
use agent_s1::writer::Writer;
use agent_store::backend::Split;
use agent_store::backend::any::{AnyBackend, AnyLog, AnyObjects};
use agent_store::backend::disk::DiskBackend;
use agent_store::{Identity, Store};

const SHARD: &str = "pop-1-0";
const ARMS: [&str; 3] = ["prompt_edit", "model_swap", "llm_proposed"];

fn store_at(root: &std::path::Path) -> Arc<Store<AnyBackend>> {
    let backend: AnyBackend = Split::new(
        AnyObjects::Disk(DiskBackend::open(root.join("store")).expect("objects")),
        AnyLog::Disk(DiskBackend::open(root.join("log")).expect("log")),
    );
    Arc::new(Store::new(backend, Identity::inbound("s1-rl-restart")))
}

/// The state the policy is consulted about. Not part of a checkpoint: it is where
/// the population stands *now*, where the weights are what was learned.
fn features() -> Features {
    Features::of(4, 2, false, 0.3)
}

fn campaign(method: MethodRef) -> Campaign {
    Campaign {
        id: HashId::from_sha256([0x5a; 32]),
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
            cost: 10.0,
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
                    cost: 10.0,
                    wall_ms: 0,
                    runs: 0,
                },
                max_generations: None,
                max_wall_ms: None,
            },
        },
    }
}

/// A runner whose slices advance the front and then do not, so the policy has
/// something to learn from. The reward the policy reads is `pareto_advance` and
/// nothing else — and a reward that never varies teaches nothing, which is the
/// baseline doing its job rather than a gap in the test.
struct Alternating {
    mixes: Vec<Option<Vec<agent_contracts::campaign::OperatorWeight>>>,
}

impl agent_meta_optimizer::campaign::OptimizerRunner for Alternating {
    fn run_slice(
        &mut self,
        slice: &Slice,
    ) -> Result<SliceOutcome, agent_meta_optimizer::MetaError> {
        self.mixes.push(slice.config.operators.clone());
        Ok(SliceOutcome {
            best: Some(HashId::from_sha256([9; 32])),
            value: 0.5 + (self.mixes.len() % 3) as f64 / 10.0,
            spent: Budget {
                tokens: 10,
                cost: 1.0,
                wall_ms: 10,
                runs: 1,
            },
            pareto_advance: self.mixes.len() % 2 == 1,
            generations: 1,
        })
    }
}

/// Train a policy the way a campaign does: one arm earns, another loses, and the
/// slices it ran are on its record.
fn trained() -> Learned {
    let policy =
        Policy::new(ARMS.iter().map(|a| (*a).to_owned()).collect(), 0.2).expect("a policy");
    let mut learned = Learned::new(policy, features());
    let mut runner = Alternating { mixes: vec![] };
    {
        let mut method =
            agent_meta_optimizer::campaign::method_for(&MethodRef::Rl, Some(&mut learned))
                .expect("rl with a policy is dispatchable");
        run_campaign_with(
            campaign(MethodRef::Rl),
            agent_meta_optimizer::reward::Weights::default(),
            &HashId::from_sha256([5; 32]),
            &Plan::new(8),
            &mut runner,
            method.as_mut(),
        )
        .expect("the campaign runs");
    }
    assert!(
        !runner.mixes.is_empty(),
        "the policy supplied the mix, so it is what the slices ran under"
    );
    learned
}

/// The restart proof: a policy that learned something, a restart, and the same
/// policy — folded from the log rather than carried in memory.
#[tokio::test]
async fn a_trained_policy_survives_a_restart_because_the_log_names_its_checkpoint() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let shard: ShardId = SHARD.to_owned();

    // ---- the first process: a campaign trains a policy, the writer persists it ----
    let (before, record) = {
        let store = store_at(dir.path());
        let fence = store
            .lease(Zone::Inbound, &shard, 30_000)
            .await
            .expect("the lease");
        let mut log = StoreLog::new(Arc::clone(&store));
        let mut writer = Writer::new(shard.clone(), "s1-a");

        let learned = trained();
        let checkpoint = learned.checkpoint();
        let before = learned.policy().probabilities(&features());
        // It has to have learned something for the second half to mean anything.
        let uniform = 1.0 / ARMS.len() as f64;
        assert!(
            before.iter().any(|p| (p - uniform).abs() > 1e-6),
            "a policy that learned nothing is not evidence that learning survives: {before:?}"
        );

        // The object **before** the event that names it: an event naming a
        // checkpoint the store does not hold is a dangling reference, and the
        // restart that followed it would refuse the campaign it was told to run.
        let id = agent_s1::rl::put(&store, &checkpoint)
            .await
            .expect("the checkpoint lands");
        let draft = agent_s1::rl::checkpoint_draft(&campaign(MethodRef::Rl).id, &checkpoint)
            .expect("the draft");
        assert_eq!(draft.subject, id, "the event names the object by its hash");
        // Appended by the one path that appends, under the shard's fence.
        writer
            .append(&[draft], &mut log, &fence)
            .await
            .expect("the append");
        (before, learned.record())
    };

    // ---- a different process over the same directory ----
    let store = store_at(dir.path());
    let log = StoreLog::new(Arc::clone(&store));
    let restored = agent_s1::rl::restore(&log, &shard, features())
        .await
        .expect("the fold and the load succeed")
        .expect("the log names a checkpoint, so there is a policy to restore");

    assert_eq!(
        restored.policy().probabilities(&features()),
        before,
        "the restored policy prefers what the trained one preferred"
    );
    assert_eq!(
        restored.record(),
        record,
        "and its record came back with it, because the sign test reads it"
    );
    for probability in restored.policy().probabilities(&features()) {
        assert!(
            probability >= MIN_PROBABILITY,
            "the floor survives serialisation too: {probability}"
        );
    }

    // And the restored policy is what a campaign naming `rl` runs under.
    let mut restored = restored;
    assert!(
        agent_meta_optimizer::campaign::method_for(&MethodRef::Rl, Some(&mut restored)).is_ok(),
        "a restored policy satisfies the refusal honestly"
    );
}

/// What `GET /rl` serves, and the two refusals it must keep apart.
///
/// The route exists because `fold_checkpoint`, `load` and the paged fold were all
/// here and none of them was reachable: the only way to answer "has this deployment
/// trained a policy" was to read the log by hand. What has to hold is that the
/// absence and the failure stay different answers — an absent checkpoint is `null`
/// and never a zeroed policy, and bytes that do not hash to the id that named them
/// are an error and never an absence. A route that flattened the second into the
/// first would hide a broken deployment behind a state that resolves on its own.
#[tokio::test]
async fn the_policy_state_is_null_for_an_untrained_population_and_an_error_for_a_broken_one() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let shard: ShardId = SHARD.to_owned();
    let store = store_at(dir.path());
    let fence = store
        .lease(Zone::Inbound, &shard, 30_000)
        .await
        .expect("the lease");
    let log = StoreLog::new(Arc::clone(&store));

    // Nothing has trained a policy here.
    let empty = agent_s1::rl::state(&log, &shard, 1_000)
        .await
        .expect("an empty log is an answer, not a failure");
    assert_eq!(empty.shard, shard);
    assert_eq!(empty.as_of, 1_000, "a fold is only ever as of a moment");
    assert!(
        empty.checkpoint.is_none(),
        "no checkpoint is an absence, never a policy of zeroes"
    );
    assert!(
        empty
            .checkpoint_absent
            .expect("the reason")
            .contains("rl_policy_checkpoint"),
        "and it names what the log does not hold: {empty:?}"
    );
    assert!(
        !empty.restored,
        "and this node runs under no restored policy either"
    );
    assert!(empty.restored_absent.is_some());

    // A trained one, persisted the way the writer persists it.
    let learned = trained();
    let checkpoint = learned.checkpoint();
    let id = agent_s1::rl::put(&store, &checkpoint)
        .await
        .expect("the checkpoint lands");
    {
        let mut writer = Writer::new(shard.clone(), "s1-a");
        let mut log = StoreLog::new(Arc::clone(&store));
        writer
            .append(
                &[
                    agent_s1::rl::checkpoint_draft(&campaign(MethodRef::Rl).id, &checkpoint)
                        .expect("the draft"),
                ],
                &mut log,
                &fence,
            )
            .await
            .expect("the append");
    }
    let trained_state = agent_s1::rl::state(&log, &shard, 2_000)
        .await
        .expect("the log names a checkpoint the store holds");
    let summary = trained_state.checkpoint.expect("the summary");
    assert_eq!(
        summary.id, id,
        "the id is the address the bytes were fetched from and re-derived against"
    );
    assert_eq!(summary.arms.len(), ARMS.len());
    assert_eq!(summary.slices, learned.record().0);
    assert_eq!(
        summary.slices_advancing,
        learned.record().1,
        "the sign test's input travels with the weights or the record is untested"
    );
    assert_eq!(summary.adopted, learned.adopted());
    assert!(trained_state.checkpoint_absent.is_none());
    assert!(
        !trained_state.restored,
        "a checkpoint in the log is not a policy this node chose under: `rl::restore` \
         has no caller, so the two must stay separate fields"
    );

    // And a later checkpoint the store does not hold: an error, not the earlier
    // policy and not an absence.
    {
        let mut writer = Writer::new(shard.clone(), "s1-a");
        let mut log = StoreLog::new(Arc::clone(&store));
        writer
            .append(
                &[agent_obs::sink::Draft {
                    kind: agent_s1::rl::CHECKPOINT_KIND,
                    subject: HashId::from_sha256([0x11; 32]),
                    data: serde_json::json!({"campaign": "none"}),
                    evidence: vec![],
                }],
                &mut log,
                &fence,
            )
            .await
            .expect("the append");
    }
    let error = agent_s1::rl::state(&log, &shard, 3_000)
        .await
        .expect_err("a checkpoint the store does not hold is a refusal");
    assert!(
        error.status() >= 400,
        "and it reaches a caller as a refusal with a status: {error}"
    );
}

/// A log that names no checkpoint restores nothing — and `rl` is then refused,
/// rather than running a fresh uniform policy under the name of a trained one.
#[tokio::test]
async fn a_population_that_never_trained_a_policy_restores_none_and_rl_is_refused() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let shard: ShardId = SHARD.to_owned();
    let store = store_at(dir.path());
    let log = StoreLog::new(Arc::clone(&store));

    // An empty log, and then a log with other events in it: neither names a policy.
    assert!(
        agent_s1::rl::restore(&log, &shard, features())
            .await
            .expect("an empty log is not an error")
            .is_none()
    );
    {
        let fence = store
            .lease(Zone::Inbound, &shard, 30_000)
            .await
            .expect("the lease");
        let mut writer = Writer::new(shard.clone(), "s1-a");
        let mut log = StoreLog::new(Arc::clone(&store));
        writer
            .append(
                &[agent_obs::sink::Draft {
                    kind: "committed",
                    subject: HashId::from_sha256([7; 32]),
                    data: serde_json::json!({"marker": 7}),
                    evidence: vec![],
                }],
                &mut log,
                &fence,
            )
            .await
            .expect("the append");
    }
    let mut none = agent_s1::rl::restore(&log, &shard, features())
        .await
        .expect("a log of other kinds is not an error");
    assert!(none.is_none(), "membership events are not a policy");

    match agent_meta_optimizer::campaign::method_for(&MethodRef::Rl, none.as_mut()) {
        Ok(_) => panic!("rl without a trained policy must be refused, not quietly the bandit"),
        Err(error) => assert!(
            error.to_string().contains("trained policy"),
            "and the refusal says why: {error}"
        ),
    }
}

/// A checkpoint the log names and the store cannot honour is a refusal, not a
/// policy that starts from zero. The difference matters: a campaign reported under
/// `rl` must have been run by the policy the log says it was.
#[tokio::test]
async fn a_checkpoint_that_cannot_be_honoured_is_refused_rather_than_zeroed() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let shard: ShardId = SHARD.to_owned();
    let store = store_at(dir.path());
    let fence = store
        .lease(Zone::Inbound, &shard, 30_000)
        .await
        .expect("the lease");

    // An event naming an object the store does not hold.
    let absent = HashId::from_sha256([0x11; 32]);
    {
        let mut writer = Writer::new(shard.clone(), "s1-a");
        let mut log = StoreLog::new(Arc::clone(&store));
        writer
            .append(
                &[agent_obs::sink::Draft {
                    kind: agent_s1::rl::CHECKPOINT_KIND,
                    subject: absent.clone(),
                    data: serde_json::json!({"campaign": "none"}),
                    evidence: vec![],
                }],
                &mut log,
                &fence,
            )
            .await
            .expect("the append");
    }
    let log = StoreLog::new(Arc::clone(&store));
    assert!(
        agent_s1::rl::restore(&log, &shard, features())
            .await
            .is_err(),
        "a checkpoint the store does not hold is a refusal"
    );

    // Bytes that are in the store, are addressed correctly, and are not a policy.
    let bytes = agent_core::canon::object_bytes(
        agent_core::canon::DomainTag::Policy,
        &serde_json::json!({
            "version": 1,
            "operator_version": "1.0.0",
            "slices": 3,
            "wins": 2,
        }),
    )
    .expect("canonical bytes");
    let id = store
        .put(Zone::Inbound, &bytes)
        .await
        .expect("the bytes land");
    {
        let mut writer = Writer::new(shard.clone(), "s1-a");
        let mut log = StoreLog::new(Arc::clone(&store));
        writer
            .append(
                &[agent_obs::sink::Draft {
                    kind: agent_s1::rl::CHECKPOINT_KIND,
                    subject: id.clone(),
                    data: serde_json::json!({"campaign": "none"}),
                    evidence: vec![],
                }],
                &mut log,
                &fence,
            )
            .await
            .expect("the append");
    }
    let error = agent_s1::rl::restore(&log, &shard, features())
        .await
        .expect_err("a checkpoint with no policy in it is a refusal");
    assert!(
        error.to_string().contains("checkpoint"),
        "and it says what it could not read: {error}"
    );

    // A well-formed checkpoint whose weights do not match its arm set is refused
    // for the same reason: serde runs no constructor, so nothing else would catch
    // it before the policy started choosing arms.
    let mut corrupt = trained().checkpoint();
    corrupt.policy.operators.truncate(1);
    let bytes = agent_core::canon::object_bytes(
        agent_core::canon::DomainTag::Policy,
        &serde_json::to_value(&corrupt).expect("serialises"),
    )
    .expect("canonical bytes");
    let id = store
        .put(Zone::Inbound, &bytes)
        .await
        .expect("the bytes land");
    {
        let mut writer = Writer::new(shard.clone(), "s1-a");
        let mut log = StoreLog::new(Arc::clone(&store));
        writer
            .append(
                &[agent_obs::sink::Draft {
                    kind: agent_s1::rl::CHECKPOINT_KIND,
                    subject: id,
                    data: serde_json::json!({"campaign": "none"}),
                    evidence: vec![],
                }],
                &mut log,
                &fence,
            )
            .await
            .expect("the append");
    }
    assert!(
        agent_s1::rl::restore(&log, &shard, features())
            .await
            .is_err(),
        "a policy whose logit rows do not match its arms is not a policy"
    );
}

// ---------------------------------------------------------------------------
// The writer's own campaign step, over a real environment
// ---------------------------------------------------------------------------

fn fake_connection() -> agent_s1::config::ConnectionConfig {
    agent_s1::config::ConnectionConfig {
        name: agent_testkit::CONNECTION.to_owned(),
        base_url: "inproc://fake".to_owned(),
        protocol: agent_s1::config::ConnectionProtocol::Fake,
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

/// The whole path a deployment takes, with a *campaign* at the top of it: the
/// population and its environment read from the store, a campaign naming `rl`, the
/// policy the log restores, a campaign step under the shard's fence, the checkpoint
/// stored before the event that names it, and the event appended by the one path
/// that appends. Then a second process restores the policy that step produced.
#[tokio::test]
async fn the_writers_campaign_step_persists_what_the_policy_learned() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let shard: ShardId = SHARD.to_owned();
    let store = store_at(dir.path());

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

    let config = agent_s1::config::SearchConfig {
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
    let env = agent_s1::evaluate::Environment::load_variations(
        &store,
        &config.swarm,
        &config.evaluation,
        agent_testkit::price_table(),
    )
    .await
    .expect("environment");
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
    let mut registry = agent_library::registry::InMemoryRegistry::new();
    for member in state.members().into_iter().cloned().collect::<Vec<_>>() {
        let loaded = agent_s1::closure::load(&store, &member)
            .await
            .expect("closure");
        for id in &loaded.visited {
            if let Some(u) = agent_library::registry::Resolver::unit(&loaded.registry, id) {
                let _ = registry.put_unit(u.clone());
            } else if let Some(p) =
                agent_library::registry::Resolver::primitive(&loaded.registry, id)
            {
                let _ = registry.put(p.clone());
            }
        }
    }
    let fence = store
        .lease(Zone::Inbound, SHARD, 30_000)
        .await
        .expect("the lease");
    let mut loops = agent_s1::loops::Loops::new(
        Arc::new(env),
        vec![fake_connection()],
        registry,
        state,
        agent_s1::loops::search_settings(&config, 1),
        fence.clone(),
    )
    .expect("loops");

    // A campaign naming `rl` with no trained policy: refused, before a penny of the
    // budget is spent, rather than quietly running the bandit under its name.
    let mut small = campaign(MethodRef::Rl);
    small.budget.cost = 0.0005;
    small.stop.hard.budget.cost = 0.0005;
    loops.with_campaign(small.clone());
    let refusal = agent_s1::plugins::MetaOptimizer::meta_optimizer_step(&mut loops, &shard)
        .expect_err("rl without a policy is refused");
    assert!(
        refusal.to_string().contains("trained policy"),
        "and it says why: {refusal}"
    );
    assert!(
        loops.take_checkpoint().is_none(),
        "a refused campaign checkpoints nothing"
    );

    // The policy the log would have restored, had this population trained one
    // before. Given to the loops the way `rl::restore` gives it.
    loops.with_policy(trained());
    let produced = agent_s1::plugins::MetaOptimizer::meta_optimizer_step(&mut loops, &shard)
        .expect("a campaign step under the policy");
    let draft = produced
        .events
        .iter()
        .find(|d| d.kind == agent_s1::rl::CHECKPOINT_KIND)
        .expect("the step names a checkpoint")
        .clone();
    let checkpoint = loops
        .take_checkpoint()
        .expect("and reports the object for the caller to store");
    let after = loops
        .policy()
        .expect("the policy stayed with the loops")
        .policy()
        .probabilities(&features());
    let record = loops.policy().expect("the policy").record();
    assert!(
        record.0 > trained().record().0,
        "the campaign's slices are on the policy: {record:?}"
    );

    // The object first, then the events — and both through the paths that own them.
    let id = agent_s1::rl::put(&store, &checkpoint)
        .await
        .expect("the checkpoint lands");
    assert_eq!(id, draft.subject, "the event names the object it stored");
    let mut log = StoreLog::new(Arc::clone(&store));
    let mut writer = Writer::new(shard.clone(), "s1-a");
    writer
        .append(&produced.events, &mut log, &fence)
        .await
        .expect("the append");

    // ---- a different process over the same directory ----
    let store = store_at(dir.path());
    let log = StoreLog::new(Arc::clone(&store));
    let restored = agent_s1::rl::restore(&log, &shard, features())
        .await
        .expect("the fold and the load")
        .expect("the log names the checkpoint the campaign step produced");
    assert_eq!(
        restored.policy().probabilities(&features()),
        after,
        "the campaign resumes under the policy it ended with"
    );
    assert_eq!(restored.record(), record);
}
