//! The promotion loop, end to end: proposed, gated, served, decided.
//!
//! Every piece of this existed and none of them were joined. C6 appended
//! `promotion_proposed` events, C9's gates were complete, `Promotions::enqueue` and
//! `record_gate` compiled, and `GET /promotions` returned `{"pending": []}` in every
//! deployment — because nothing called them in a path a test could reach. This is
//! that path:
//!
//! 1. a candidate is **proposed**, as C6 proposes one, naming the gate policy it is
//!    to be judged under;
//! 2. the **gates judge it** and each verdict is recorded against the proposal and
//!    appended to the log as a `gate_result`;
//! 3. **`GET /promotions` serves it** — the class, the per-gate effect with the `n`
//!    behind it, and what it is blocked by;
//! 4. a human **approves or rejects** it, and the decision is an event in the
//!    outbox rather than a 503.
//!
//! The verdict for a fresh candidate is **inconclusive**, and that is the answer
//! rather than a gap: nothing has served it, so the live gates have not finished
//! judging it. An approval is still recorded — a human may decide — and the build
//! stays blocked, which is what `blocked_by` is for.

use std::sync::Arc;

use agent_contracts::store::Zone;
use agent_contracts::types::{Fence, HashId, Population};
use agent_core::canon::{self, DomainTag};
use agent_library::registry::{InMemoryRegistry, Resolver};
use agent_obs::sink::Draft;
use agent_promotion::policy::{ChangeClass, GatePolicy};
use agent_s1::auth::Role;
use agent_s1::config::{ConnectionConfig, ConnectionProtocol, SearchConfig};
use agent_s1::evaluate::Environment;
use agent_s1::loops::{Loops, bootstrap_state, fold_policy_ref, fold_standing, search_settings};
use agent_s1::service::Service;
use agent_s1::storelog::StoreLog;
use agent_s1::writer::{Log, Writer};
use agent_store::backend::Split;
use agent_store::backend::any::{AnyBackend, AnyLog, AnyObjects};
use agent_store::backend::memory::MemoryBackend;
use agent_store::{Identity, Store};
use serde_json::json;

const SHARD: &str = "pop-1-0";
/// A clock far enough from zero that "has this survived its window" is a real
/// question rather than an artefact of starting at the epoch.
const NOW: i64 = 1_700_000_000_000;

fn store() -> Arc<Store<AnyBackend>> {
    Arc::new(Store::new(
        Split::new(
            AnyObjects::Memory(MemoryBackend::new()),
            AnyLog::Memory(MemoryBackend::new()),
        ),
        Identity::inbound("s1-promotions-test"),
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
        frontier.extend(agent_s1::closure::references(&value));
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

fn population() -> Population {
    Population {
        id: "pop-1".to_owned(),
        kind: "agent".to_owned(),
        level: 2,
        shard: SHARD.to_owned(),
    }
}

/// Everything a promotion needs behind it: a store holding the policy, the swarm
/// and the candidate's closure, and the loops over that population.
struct World {
    store: Arc<Store<AnyBackend>>,
    loops: Loops,
    policy: GatePolicy,
    candidate: HashId,
}

async fn world() -> World {
    let store = store();
    let mut f = agent_testkit::fixture();
    let seed = f.agent("pair", &["Answer: {{input}}", "Polish: {{input}}"]);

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
    let swarm = f.swarm(seed.clone(), &workload, quality);
    let swarm_hash = swarm.hash.clone().unwrap();
    put_closure(&store, &f.registry, &swarm_hash).await;
    put_closure(&store, &f.registry, &seed).await;

    // **The gate policy is an object in the store, addressed by its own hash.**
    // That is what lets a gate result name the policy it was judged under and a
    // reader check it: the thresholds are not a line in a config file.
    let (policy_hash, policy_object) =
        agent_s1::promote::policy_bytes(&GatePolicy::default()).expect("the policy encodes");
    store
        .put_verified(Zone::Inbound, &policy_hash, &policy_object)
        .await
        .expect("the policy lands under its own hash");
    // Loaded back the way the binary loads it, so the test runs against the
    // verifying path rather than the value it happens to hold in memory.
    let bytes = store.get(Zone::Inbound, &policy_hash).await.expect("bytes");
    let policy = agent_s1::promote::policy_of(&policy_hash, &bytes).expect("the policy loads");

    let env = Environment::load(
        &store,
        &swarm_hash,
        &HashId::from_sha256([3; 32]),
        agent_testkit::price_table(),
    )
    .await
    .expect("environment");

    let loaded = agent_s1::closure::load(&store, &seed)
        .await
        .expect("closure");
    let mut registry = InMemoryRegistry::new();
    for id in &loaded.visited {
        if let Some(u) = Resolver::unit(&loaded.registry, id) {
            let _ = registry.put_unit(u.clone());
        } else if let Some(p) = Resolver::primitive(&loaded.registry, id) {
            let _ = registry.put(p.clone());
        }
    }

    // A candidate has to advertise something: a bundle advertises functions, and
    // C9 fails one with none rather than passing it by default. The fixture builds
    // Agents without one, exactly as `search_tick.rs` does it.
    let candidate = {
        let mut unit = Resolver::unit(&registry, &seed).expect("the seed").clone();
        let schema = unit.interface.inputs.first().map(|p| p.schema.clone());
        unit.functions
            .push(agent_contracts::unit::FunctionDescriptor {
                name: "answer".to_owned(),
                description: "Answer a question.".to_owned(),
                input: schema.clone().expect("an input schema"),
                output: schema.expect("an output schema"),
                completion: agent_contracts::unit::Completion::Output,
                scope: agent_contracts::unit::FunctionScope::Invocation,
                timeout_ms: Some(60_000),
                session_ttl_ms: None,
            });
        unit.hash = None;
        registry.put_unit(unit).expect("the candidate re-hashes")
    };

    let config = SearchConfig {
        archive: None,
        campaign: None,
        population: "pop-1".to_owned(),
        swarm: vec![swarm_hash],
        evaluation: HashId::from_sha256([3; 32]),
        price_table: agent_testkit::price_table().id,
        config_ref: HashId::from_sha256([4; 32]),
        gate_policy: policy_hash,
        seeds: vec![candidate.clone()],
        offspring: 2,
        budget_cost: 100.0,
        interval_ms: 0,
    };
    let state = bootstrap_state(
        population(),
        config.config_ref.clone(),
        vec![candidate.clone()],
    );
    let mut loops = Loops::new(
        Arc::new(env),
        vec![fake_connection()],
        registry,
        state,
        search_settings(&config, 1),
        Fence {
            shard: SHARD.to_owned(),
            epoch: 1,
        },
    )
    .expect("loops");
    // The policy the log names, as the binary sets it. Without this the loops judge
    // under C9's default, which is a different hash, and every proposal naming the
    // configured policy is refused.
    loops.set_gate_policy(policy.clone());

    World {
        store,
        loops,
        policy,
        candidate,
    }
}

/// The `promotion_proposed` event C6 appends for a candidate that earned one, built
/// by C6's own constructor so the shape is not this test's invention.
fn proposed(candidate: &HashId, unit: &agent_contracts::unit::Unit, policy: &HashId) -> Draft {
    let event = agent_optimizer::proposal::proposal(
        unit,
        &population(),
        None,
        policy,
        &agent_optimizer::proposal::Evidence {
            clears_floor: true,
            on_front: true,
            against_incumbent: None,
            stable_generations: agent_optimizer::proposal::STABLE_GENERATIONS,
            swarm_variations: agent_optimizer::proposal::SWARM_VARIATIONS,
            refs: vec![],
        },
    );
    Draft {
        kind: "promotion_proposed",
        subject: candidate.clone(),
        data: serde_json::to_value(&event).expect("the event encodes"),
        evidence: vec![],
    }
}

fn service_with_an_approver(policy: GatePolicy) -> Service {
    let mut service = Service::new(agent_s1::Config::dev(std::path::PathBuf::from(
        "/tmp/s1-promotions-test",
    )));
    service.identities.add_user("app", Role::Approver, "t-app");
    service
        .identities
        .add_user("other", Role::Approver, "t-other");
    // What the writer loads from the log before anything serves a request.
    service.gate_policy = policy;
    service
}

/// The whole chain, in the order the service runs it.
#[tokio::test]
async fn a_proposed_candidate_is_gated_served_and_decided() {
    let World {
        store,
        mut loops,
        policy,
        candidate,
    } = world().await;
    let mut service = service_with_an_approver(policy.clone());

    let unit = Resolver::unit(loops.registry(), &candidate)
        .expect("the candidate")
        .clone();
    let proposal_event = proposed(&candidate, &unit, &policy.id);

    // ---- 1 and 2: proposed, queued, judged ----
    let judged = agent_s1::promote::queue_proposals(
        &mut service.promotions,
        &mut loops,
        std::slice::from_ref(&proposal_event),
        NOW,
    );
    assert!(
        !judged.is_empty(),
        "the gates ran, so there is a verdict to append"
    );
    assert!(
        judged.iter().all(|d| d.kind == "gate_result"),
        "and each one is a gate_result: {:?}",
        judged.iter().map(|d| d.kind).collect::<Vec<_>>()
    );
    assert_eq!(
        service.promotions.pending().len(),
        1,
        "the queue holds the proposal"
    );
    let entry = service.promotions.pending()[0];
    let id = entry.proposal.id.as_str().to_owned();
    assert_eq!(
        entry.proposal.class,
        ChangeClass::CohortAdmission,
        "a proposal enters as an internal-cohort candidate; reaching a client is a \
         separate decision"
    );
    assert!(
        !entry.inbound.is_empty(),
        "the verdicts are recorded against the proposal, on the inbound side"
    );
    assert!(
        entry.live.is_empty(),
        "and nothing is claimed about live evidence, because there is none"
    );
    assert!(
        entry.inbound.iter().all(|r| r.policy == policy.id),
        "every result names the one policy it was judged under"
    );

    // The verdicts the log now carries, through the one path that appends.
    let fence = store
        .lease(Zone::Inbound, SHARD, 30_000)
        .await
        .expect("the lease");
    let mut log = StoreLog::new(Arc::clone(&store));
    let mut writer = Writer::new(SHARD.to_owned(), "s1-a");
    let mut batch = vec![proposal_event];
    batch.extend(judged);
    writer
        .append(&batch, &mut log, &fence)
        .await
        .expect("the append");
    let events = log.read(&SHARD.to_owned(), 0, 1_000).await.expect("read");
    assert!(
        events.iter().any(|e| e.kind == "gate_result"),
        "the judgement is in the log, not only in this process's memory"
    );
    assert_eq!(
        fold_policy_ref(&events),
        Some(policy.id.clone()),
        "and the log names the policy it was judged under, which is how a restarted \
         service finds the policy in force"
    );

    // ---- 3: served ----
    let response = service.handle("GET", "/promotions", Some("t-app"), &json!({}), NOW);
    assert_eq!(response.status, 200);
    let pending = response.body["pending"]
        .as_array()
        .expect("pending is a list")
        .clone();
    assert_eq!(pending.len(), 1, "{:?}", response.body);
    let served = &pending[0];
    assert_eq!(served["proposal"], json!(id));
    assert_eq!(served["candidate"], json!(candidate));
    assert_eq!(served["class"], json!("cohort_admission"));
    assert!(served["inbound_gates"].as_u64().unwrap() > 0);

    // The effect panel and the "blocked by" line: the two fields the view asks for
    // and the API used to omit, so neither could render.
    let effect = served["effect"].as_array().expect("effect is a list");
    assert_eq!(
        effect.len(),
        policy.gates_for(ChangeClass::CohortAdmission).len(),
        "one row per gate the class requires — including the ones nothing has run, \
         because those are the reason it is blocked: {effect:?}"
    );
    for gate in effect {
        assert!(gate["gate"].is_string(), "{gate:?}");
        assert!(
            gate["result"].is_string() || gate["result"].is_null(),
            "a gate has a verdict or has not run, and says which: {gate:?}"
        );
    }
    assert!(
        effect
            .iter()
            .any(|g| g["result"].as_str() == Some("inconclusive") || g["result"].is_null()),
        "a fresh candidate has at least one gate that has not finished judging it, \
         which is what makes the verdict inconclusive: {effect:?}"
    );
    let blocked = served["blocked_by"]
        .as_array()
        .expect("blocked_by is a list");
    assert!(
        !blocked.is_empty(),
        "a fresh candidate is blocked, and the reason is readable rather than inferred"
    );
    assert!(
        blocked.iter().any(|b| b
            .as_str()
            .map(|t| t.contains("inconclusive") || t.contains("approval"))
            .unwrap_or(false)),
        "and it names the gates that have not finished and the approvals it lacks: \
         {blocked:?}"
    );
    assert!(
        served["mirror_share"].as_f64().unwrap() > 0.0,
        "the share of real traffic the first stage mirrors comes from the policy"
    );

    // ---- 4: decided ----
    let approve = service.handle(
        "POST",
        &format!("/promotions/{id}/approve"),
        Some("t-app"),
        &json!({"note": "the numbers hold", "idempotency_key": "k-approve"}),
        NOW,
    );
    assert_eq!(
        approve.status, 200,
        "approve answers, where it used to be a 503 with a retry that could not \
         succeed: {:?}",
        approve.body
    );
    assert_eq!(approve.body["decision"], json!("approved"));
    assert_eq!(
        approve.body["build_requested"],
        json!(false),
        "the gates have not finished, so an approval does not queue a build; saying \
         it did would be the worst of both"
    );
    assert!(
        !approve.body["blocked_by"]
            .as_array()
            .expect("blocked_by")
            .is_empty(),
        "and the response says what is still missing"
    );

    // The decision is an event, naming the human who took it and the evidence the
    // gates verified.
    let decision = service
        .take_outbox()
        .into_iter()
        .find(|d| d.kind == "approved")
        .expect("an approval is an event");
    assert_eq!(decision.subject, candidate);
    assert_eq!(decision.data["actor"], json!("human:app"));
    assert_eq!(
        decision.data["scope"],
        json!("cohort_admission"),
        "an approval is scoped to the class it was taken for and does not generalise"
    );
    assert_eq!(decision.data["policy_hash"], json!(policy.id));

    // And it folds back out of the log as standing, which is the other half of what
    // `approve` needed: C9 reads the Optimizer's record to decide whether a machine
    // may approve a class without a human.
    let appended = agent_contracts::trace_event::Event {
        id: agent_contracts::types::EventId {
            shard: SHARD.to_owned(),
            seq: 99,
        },
        shard: SHARD.to_owned(),
        seq: 99,
        prev: HashId::from_sha256([0; 32]),
        ts: NOW,
        actor: agent_contracts::trace_event::Actor::Human("app".to_owned()),
        kind: "approved".to_owned(),
        subject: candidate.clone(),
        data: decision.data.clone(),
        evidence: vec![],
    };
    let standing = fold_standing(
        Default::default(),
        std::slice::from_ref(&appended),
        NOW + agent_promotion::approval::DEMOTION_WINDOW_MS,
    );
    assert_eq!(
        standing.clean_promotions.get(&ChangeClass::CohortAdmission),
        Some(&1),
        "the approval this service appends is one the standing fold can read"
    );
}

/// A rejection is recorded, and it supersedes: C9 refuses the candidate afterwards
/// however the gates later come out, and the log keeps both decisions.
#[tokio::test]
async fn a_rejection_is_recorded_and_supersedes() {
    let World {
        store: _store,
        mut loops,
        policy,
        candidate,
    } = world().await;
    let mut service = service_with_an_approver(policy.clone());
    let unit = Resolver::unit(loops.registry(), &candidate)
        .expect("the candidate")
        .clone();

    agent_s1::promote::queue_proposals(
        &mut service.promotions,
        &mut loops,
        &[proposed(&candidate, &unit, &policy.id)],
        NOW,
    );
    let id = service.promotions.pending()[0]
        .proposal
        .id
        .as_str()
        .to_owned();

    let reject = service.handle(
        "POST",
        &format!("/promotions/{id}/reject"),
        Some("t-app"),
        &json!({"note": "not under this budget", "idempotency_key": "k-reject"}),
        NOW,
    );
    assert_eq!(reject.status, 200, "{:?}", reject.body);
    assert_eq!(reject.body["decision"], json!("rejected"));
    let event = service
        .take_outbox()
        .into_iter()
        .find(|d| d.kind == "rejected")
        .expect("a rejection is an event too");
    assert_eq!(event.data["actor"], json!("human:app"));
    assert_eq!(event.data["reason"], json!("not under this budget"));

    // A later approval by someone else does not undo it: the rejection is on
    // record, and `explain` reports it as the reason nothing can be built.
    let approve = service.handle(
        "POST",
        &format!("/promotions/{id}/approve"),
        Some("t-other"),
        &json!({"note": "second opinion", "idempotency_key": "k-second"}),
        NOW,
    );
    assert_eq!(approve.status, 200);
    assert_eq!(
        approve.body["build_requested"],
        json!(false),
        "a rejection on record is not overridden by a later approval"
    );
    assert!(
        approve.body["blocked_by"]
            .as_array()
            .expect("blocked_by")
            .iter()
            .any(|b| b.as_str().map(|t| t.contains("rejected")).unwrap_or(false)),
        "and the refusal names the rejection: {:?}",
        approve.body["blocked_by"]
    );
}

/// A proposal naming a policy this shard does not judge under is **not** queued.
///
/// C9's whole guarantee is that a result names the policy it was judged under, so
/// judging a candidate proposed under one set of thresholds against another is
/// exactly the "the thresholds were lowered to let this through" failure the hash
/// exists to rule out.
#[tokio::test]
async fn a_proposal_under_another_policy_is_not_queued() {
    let World {
        store: _store,
        mut loops,
        policy,
        candidate,
    } = world().await;
    let mut service = service_with_an_approver(policy.clone());
    let unit = Resolver::unit(loops.registry(), &candidate)
        .expect("the candidate")
        .clone();

    let elsewhere = HashId::from_sha256([7; 32]);
    assert_ne!(elsewhere, policy.id);
    let judged = agent_s1::promote::queue_proposals(
        &mut service.promotions,
        &mut loops,
        &[proposed(&candidate, &unit, &elsewhere)],
        NOW,
    );
    assert!(judged.is_empty(), "nothing was judged");
    assert!(
        service.promotions.pending().is_empty(),
        "and nothing was queued under thresholds this shard cannot show"
    );

    // The same candidate under the policy in force is queued, so the refusal is
    // about the policy and not about the candidate.
    agent_s1::promote::queue_proposals(
        &mut service.promotions,
        &mut loops,
        &[proposed(&candidate, &unit, &policy.id)],
        NOW,
    );
    assert_eq!(service.promotions.pending().len(), 1);
}

/// A proposal nothing has gated yet lists **every gate its class requires**, each
/// with no verdict.
///
/// This is what a reviewer needs to see: not an empty panel, but the four gates the
/// candidate is waiting on. The queue holds a proposal whose gating failed — the
/// gates are a read and a read can fail — and that proposal is still a proposal.
#[tokio::test]
async fn an_ungated_proposal_still_names_the_gates_it_is_waiting_on() {
    let World {
        store: _store,
        mut loops,
        policy,
        candidate,
    } = world().await;
    let mut service = service_with_an_approver(policy.clone());
    let unit = Resolver::unit(loops.registry(), &candidate)
        .expect("the candidate")
        .clone();

    // Queued, and deliberately not judged.
    for (proposal, provenance) in loops.proposals(&[proposed(&candidate, &unit, &policy.id)], NOW) {
        service.promotions.enqueue(proposal, provenance);
    }
    assert_eq!(service.promotions.pending().len(), 1);

    let response = service.handle("GET", "/promotions", Some("t-app"), &json!({}), NOW);
    let served = response.body["pending"][0].clone();
    let effect = served["effect"]
        .as_array()
        .expect("effect is a list")
        .clone();
    let required = policy.gates_for(ChangeClass::CohortAdmission);
    assert_eq!(
        effect.len(),
        required.len(),
        "every required gate is named even though none has run: {effect:?}"
    );
    for (row, gate) in effect.iter().zip(required) {
        assert_eq!(row["gate"], json!(gate.as_str()));
        assert!(
            row["result"].is_null(),
            "a gate nothing ran has no verdict, and does not borrow one: {row:?}"
        );
        assert!(row["n"].is_null(), "and no evidence either: {row:?}");
    }
    assert!(
        !served["blocked_by"]
            .as_array()
            .expect("blocked_by")
            .is_empty(),
        "and it is blocked, which is what those empty rows explain"
    );
}

/// A restart rebuilds the queue from the log: the proposal, its verdicts and the
/// decision taken against it.
///
/// The queue used to live only in the memory of whichever process had run the
/// generation, so a restart served `{"pending": []}` over a log that held all three
/// — and an operator who restarted the service lost the review they were in the
/// middle of.
#[tokio::test]
async fn the_queue_is_rebuilt_from_the_log() {
    let World {
        store,
        mut loops,
        policy,
        candidate,
    } = world().await;
    let mut service = service_with_an_approver(policy.clone());
    let unit = Resolver::unit(loops.registry(), &candidate)
        .expect("the candidate")
        .clone();
    let proposal_event = proposed(&candidate, &unit, &policy.id);

    let judged = agent_s1::promote::queue_proposals(
        &mut service.promotions,
        &mut loops,
        std::slice::from_ref(&proposal_event),
        NOW,
    );
    let id = service.promotions.pending()[0]
        .proposal
        .id
        .as_str()
        .to_owned();
    let gates = service.promotions.pending()[0].inbound.len();
    assert!(gates > 0);

    // Every verdict in the log names the proposal it judged, which is how a fold
    // attaches it to the right entry. It used to name the *candidate*, because the
    // plug-in point is keyed by candidate alone.
    for draft in &judged {
        assert_eq!(
            draft.data["proposal"],
            json!(id),
            "a verdict that named something other than the proposal could not be \
             folded back onto it"
        );
    }

    // The human decides, and the decision is an event like any other.
    service.handle(
        "POST",
        &format!("/promotions/{id}/approve"),
        Some("t-app"),
        &json!({"note": "the numbers hold", "idempotency_key": "k-approve"}),
        NOW,
    );

    // Everything the live path produced, appended under the fence.
    let fence = store
        .lease(Zone::Inbound, SHARD, 30_000)
        .await
        .expect("the lease");
    let mut log = StoreLog::new(Arc::clone(&store));
    let mut writer = Writer::new(SHARD.to_owned(), "s1-a");
    let mut batch = vec![proposal_event];
    batch.extend(judged);
    batch.extend(service.take_outbox());
    writer
        .append(&batch, &mut log, &fence)
        .await
        .expect("the append");
    let events = log.read(&SHARD.to_owned(), 0, 1_000).await.expect("read");

    // ---- the restart ----
    let mut restarted = service_with_an_approver(policy.clone());
    assert!(
        restarted.promotions.pending().is_empty(),
        "a fresh process knows nothing until it reads the log"
    );
    let queued =
        agent_s1::promote::replay_queue(&mut restarted.promotions, &mut loops, &events, NOW);
    assert_eq!(queued, 1, "one proposal came back out of the log");

    let entry = restarted.promotions.get(&id).expect("by its own id");
    assert_eq!(entry.proposal.candidate, candidate);
    assert_eq!(
        entry.inbound.len(),
        gates,
        "with every verdict it was judged with, on the side it was judged on"
    );
    assert!(entry.live.is_empty(), "and nothing moved to the live side");
    assert_eq!(
        entry.decisions.len(),
        1,
        "and the approval the human gave, restored rather than taken again"
    );
    assert_eq!(entry.decisions[0].actor, "human:app");
    assert_eq!(
        entry.decisions[0].decision,
        agent_contracts::events::Decision::Approve,
        "which the payload could not have said before: it carried no `decision` at \
         all, only the event's kind"
    );

    // Reading the same page twice changes nothing: the log is read in pages and a
    // page may be re-read after a retry.
    agent_s1::promote::replay_queue(&mut restarted.promotions, &mut loops, &events, NOW);
    let entry = restarted.promotions.get(&id).expect("still one entry");
    assert_eq!(entry.inbound.len(), gates);
    assert_eq!(entry.decisions.len(), 1);

    // And it serves: the same entry a reviewer was looking at before the restart.
    let response = restarted.handle("GET", "/promotions", Some("t-app"), &json!({}), NOW);
    let pending = response.body["pending"]
        .as_array()
        .expect("pending")
        .clone();
    assert_eq!(pending.len(), 1, "{:?}", response.body);
    assert_eq!(pending[0]["proposal"], json!(id));
    assert_eq!(pending[0]["decisions"], json!(1));
}
