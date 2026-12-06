//! The first batch of dedicated agents.
//!
//! A **dedicated agent** is an Agent built for one purpose, which evolves from
//! there. The batch is several, one per purpose, so the starting population is
//! broad: each seed founds its own lineage and its own island, and a search that
//! starts from one workflow can only ever discover variations of it.
//!
//! Three workflows, and why these three:
//!
//! * **assistant** — answer a question. The shortest useful graph (two nodes), so
//!   it is the one right-sizing can actually shrink.
//! * **research** — plan, retrieve through a read-only connector, synthesise, cite.
//!   The one with a connector and a loop bound, so it exercises the parts an
//!   assistant does not.
//! * **document** — ingest, extract, transform, validate against a schema. The one
//!   whose output is checkable without a judge, so it gives the optimiser a hard
//!   signal from the first generation.
//!
//! The router, judge and comparator seeds follow once these run end to end: a judge
//! seed is only meaningful once there is something to judge, and seeding it earlier
//! would put a Unit in the population whose fitness nothing measures.
//!
//! **Seeds enter like any other Unit** — `Provenance.source: authored`, no special
//! status afterwards. There is no "seed" flag to honour later, which is why there
//! is no code here that treats one differently.

use std::collections::BTreeMap;

use agent_contracts::events::Seed;
use agent_contracts::primitive::{Primitive, PrimitiveKind, ReadOnlyTrue};
use agent_contracts::types::HashId;
use agent_contracts::unit::{
    Completion, ConnectorBinding, ConnectorKind, FunctionDescriptor, FunctionScope, Limits,
    Mutability, SUBJECT_SLOT, Unit,
};
use agent_core::canon::DomainTag;
use agent_library::builder::{AgentBuilder, EdgeOpts, NodeBuilder, NodeClass, SwarmBuilder};
use agent_library::hashing::{hash_primitive, hash_unit};
use agent_library::primitive::{define_primitive, schema_primitive, schema_ref_of};
use serde_json::{Value, json};

use crate::error::SeedError;
use crate::format::{Loaded, Object, verify};
use crate::import::seed_set;

/// The connection a seed's model primitive pins. Deployment configuration supplies
/// the URL and the credentials; the name is what is hashed.
pub const CONNECTION: &str = "default";
/// A pinned model id. `-latest` would make the Unit's hash a lie, so the encoder
/// refuses it (C1).
pub const MODEL_ID: &str = "gpt-4o-2024-08-06";

/// Everything the batch builds, ready to write or import.
pub struct Batch {
    pub loaded: Loaded,
}

struct Workshop {
    objects: Vec<Object>,
    str_ref: HashId,
    json_ref: HashId,
    model: HashId,
}

impl Workshop {
    fn new() -> Result<Workshop, SeedError> {
        let mut workshop = Workshop {
            objects: vec![],
            str_ref: HashId::from_sha256([0; 32]),
            json_ref: HashId::from_sha256([0; 32]),
            model: HashId::from_sha256([0; 32]),
        };
        let string = json!({"type": "string"});
        let document = json!({
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "fields": {"type": "object"},
            },
            "required": ["title", "fields"],
        });
        workshop.str_ref = workshop.schema("str", &string)?;
        workshop.json_ref = workshop.schema("document", &document)?;
        workshop.model = workshop.primitive(define_primitive(
            PrimitiveKind::Model,
            "seed-model",
            "1.0.0",
            json!({
                "connection": CONNECTION,
                "model_id": MODEL_ID,
                "params": {
                    // Deterministic by default: a seed whose output varies run to
                    // run would make its own baseline noisy.
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "max_tokens": 1024,
                    "seed_supported": true
                },
                "retry": {"max": 2, "backoff_ms": 100}
            }),
            vec![],
            vec![],
        )?)?;
        Ok(workshop)
    }

    fn schema(&mut self, name: &str, document: &Value) -> Result<HashId, SeedError> {
        let primitive = schema_primitive(name, "1.0.0", document.clone())?;
        self.primitive(primitive)?;
        Ok(schema_ref_of(document)?)
    }

    fn primitive(&mut self, primitive: Primitive) -> Result<HashId, SeedError> {
        let id = hash_primitive(&primitive)?;
        let value = serde_json::to_value(&primitive).map_err(|e| SeedError::Unrecognised {
            detail: format!("{e}"),
        })?;
        self.objects.push(verify(&id, &value)?);
        Ok(id)
    }

    fn unit(&mut self, unit: Unit) -> Result<HashId, SeedError> {
        let id = hash_unit(&unit)?;
        let hashed = Unit {
            hash: Some(id.clone()),
            ..unit
        };
        let value = serde_json::to_value(&hashed).map_err(|e| SeedError::Unrecognised {
            detail: format!("{e}"),
        })?;
        self.objects.push(verify(&id, &value)?);
        Ok(id)
    }

    /// An object whose domain is stated rather than inferred: a dataset, a metric,
    /// a price table, an evaluation.
    fn tagged(&mut self, tag: DomainTag, value: Value) -> Result<HashId, SeedError> {
        let object = crate::format::object_of(tag, value)?;
        let id = object.id.clone();
        self.objects.push(object);
        Ok(id)
    }

    /// C9's default gate policy, as the object S1 loads it back from.
    ///
    /// Two encodings have to agree and only one combination does: the store is
    /// addressed by `sha256(canon::object_bytes(tag, value))`, while a policy's
    /// identity is `policy_ref` — the digest of its content with `id` excluded,
    /// under the `manifest` tag. Writing the `id`-less value under that tag is the
    /// one way those two are the same number, which is why the projection happens
    /// here rather than being left to a caller to remember.
    fn gate_policy(&mut self) -> Result<HashId, SeedError> {
        let policy = agent_promotion::policy::GatePolicy::default();
        let value = serde_json::to_value(&policy).map_err(|e| SeedError::Unrecognised {
            detail: format!("{e}"),
        })?;
        let id = self.tagged(
            DomainTag::Manifest,
            agent_core::canon::hashable_view_excluding(&value, &["id"]),
        )?;
        // The id the gates will name. If these ever disagree the object is
        // unloadable, so it is checked here instead of at a deployment's start-up.
        let expected =
            agent_promotion::policy::policy_ref(&policy).map_err(|e| SeedError::Unrecognised {
                detail: format!("the default gate policy does not hash: {e}"),
            })?;
        if id != expected {
            return Err(SeedError::HashMismatch {
                claimed: expected.as_str().to_owned(),
                actual: id.as_str().to_owned(),
            });
        }
        Ok(id)
    }

    fn prompt(&mut self, name: &str, template: &str, output: &HashId) -> Result<HashId, SeedError> {
        let primitive = define_primitive(
            PrimitiveKind::Prompt,
            name,
            "1.0.0",
            json!({
                "template": template,
                "variables": {"input": self.str_ref.as_str()},
                "response": output.as_str(),
            }),
            vec![],
            vec![],
        )?;
        self.primitive(primitive)
    }

    /// One node: a prompt, the pinned model, and the Unit's own limits.
    fn node(
        &mut self,
        name: &str,
        template: &str,
        output: &HashId,
        limits: Limits,
    ) -> Result<HashId, SeedError> {
        let prompt = self.prompt(name, template, output)?;
        let node = NodeBuilder::new(
            NodeClass::Transform,
            ("in", self.str_ref.clone()),
            ("out", output.clone()),
        )
        .member("prompt", prompt)
        .model(self.model.clone())
        .policy(limits)
        .label(name)
        .build();
        self.unit(node)
    }

    /// A node that reads through a connector rather than calling a model.
    fn retrieval_node(&mut self, name: &str, limits: Limits) -> Result<HashId, SeedError> {
        let schema = self.str_ref.clone();
        let node = NodeBuilder::new(
            NodeClass::StoreRead,
            ("in", self.str_ref.clone()),
            ("out", self.str_ref.clone()),
        )
        .policy(limits)
        .label(name)
        .build();
        // Pinned and read-only: a seed that could write through a connector would
        // be a seed that can change the world it is evaluated against.
        let mut connectors = BTreeMap::new();
        connectors.insert(
            "corpus".to_owned(),
            ConnectorBinding {
                name: "corpus".into(),
                kind: ConnectorKind::Persistent,
                version: "2026-01".into(),
                schema,
                read_only: ReadOnlyTrue,
            },
        );
        self.unit(Unit { connectors, ..node })
    }
}

/// A seed's limits, every field stated.
///
/// C1 requires a root Unit to state every limit, and it is right to: a limit left
/// unset is a limit nobody chose, and the first time it matters is in production.
/// A node inherits what it does not state, so the per-node values here are the ones
/// that differ from the Unit's.
fn limits(cost: f64, wall_ms: u64, tokens: u64, hops: u64, loops: u64) -> Limits {
    Limits {
        max_tokens: Some(tokens),
        max_cost: Some(cost),
        max_wall_ms: Some(wall_ms),
        max_hops: Some(hops),
        max_loop_iterations: Some(loops),
        // One at a time: a seed is a starting point, and concurrency is something
        // the optimiser may discover is worth it rather than something seeded in.
        max_concurrency: Some(1),
        max_fanout: Some(1),
        max_memory_bytes: Some(1 << 20),
        retry: Some(agent_contracts::primitive::Retry {
            max: 2,
            backoff_ms: 100,
            jitter: true,
        }),
        cost_unit: Some(agent_contracts::unit::CostUnit::Budget),
    }
}

fn function(name: &str, description: &str, input: &HashId, output: &HashId) -> FunctionDescriptor {
    FunctionDescriptor {
        name: name.to_owned(),
        description: description.to_owned(),
        input: input.clone(),
        output: output.clone(),
        completion: Completion::Output,
        // Invocation, not session: a seed that kept state between calls would make
        // its own evaluation order-dependent.
        scope: FunctionScope::Invocation,
        timeout_ms: Some(60_000),
        session_ttl_ms: None,
    }
}

/// Build the first batch.
pub fn first_batch() -> Result<Batch, SeedError> {
    let mut shop = Workshop::new()?;
    let str_ref = shop.str_ref.clone();
    let json_ref = shop.json_ref.clone();

    // ---- the assistant: understand, then answer -------------------------------
    let understand = shop.node(
        "assistant_understand",
        "Restate the user's request as a single precise question.\n\n{input}",
        &str_ref,
        limits(0.02, 20_000, 512, 1, 1),
    )?;
    let answer = shop.node(
        "assistant_answer",
        "Answer the question directly and completely.\n\n{input}",
        &str_ref,
        limits(0.05, 30_000, 1_024, 1, 1),
    )?;
    let assistant = shop.unit(
        AgentBuilder::new(("in", str_ref.clone()), ("out", str_ref.clone()))
            .family("assistant")
            .member("understand", understand)
            .member("answer", answer)
            .add_node("n0", "understand")
            .add_node("n1", "answer")
            .add_edge("n0", "n1", EdgeOpts::default())
            .entry(&["n0"])
            .exit(&["n1"])
            .function(function("answer", "Answer a question.", &str_ref, &str_ref))
            .policy(limits(0.1, 60_000, 2_048, 4, 1))
            .build(),
    )?;

    // ---- research: plan, retrieve, synthesise, cite ---------------------------
    let plan = shop.node(
        "research_plan",
        "List the questions that must be answered to address this request.\n\n{input}",
        &str_ref,
        limits(0.03, 20_000, 512, 1, 1),
    )?;
    let retrieve = shop.retrieval_node("research_retrieve", limits(0.01, 10_000, 1, 1, 4))?;
    let synthesise = shop.node(
        "research_synthesise",
        "Write an answer using only the retrieved material.\n\n{input}",
        &str_ref,
        limits(0.08, 40_000, 2_048, 1, 1),
    )?;
    let cite = shop.node(
        "research_cite",
        "Attach to each claim the source it came from. Drop any claim with no source.\n\n{input}",
        &str_ref,
        limits(0.04, 20_000, 1_024, 1, 1),
    )?;
    let research = shop.unit(
        AgentBuilder::new(("in", str_ref.clone()), ("out", str_ref.clone()))
            .family("research")
            .member("plan", plan)
            .member("retrieve", retrieve)
            .member("synthesise", synthesise)
            .member("cite", cite)
            .add_node("n0", "plan")
            .add_node("n1", "retrieve")
            .add_node("n2", "synthesise")
            .add_node("n3", "cite")
            // Retrieval repeats per planned question, bounded: an unbounded loop
            // is the one shape a cost limit cannot save.
            .add_edge(
                "n0",
                "n1",
                EdgeOpts {
                    loop_bound: Some(4),
                    ..EdgeOpts::default()
                },
            )
            .add_edge("n1", "n2", EdgeOpts::default())
            .add_edge("n2", "n3", EdgeOpts::default())
            .entry(&["n0"])
            .exit(&["n3"])
            .function(function(
                "research",
                "Answer a question from a read-only corpus, with citations.",
                &str_ref,
                &str_ref,
            ))
            .policy(limits(0.3, 120_000, 8_192, 8, 4))
            .build(),
    )?;

    // ---- documents: ingest, extract, transform, validate ----------------------
    let extract = shop.node(
        "document_extract",
        "Extract the titled fields from this document.\n\n{input}",
        &str_ref,
        limits(0.04, 30_000, 1_024, 1, 1),
    )?;
    let transform = shop.node(
        "document_transform",
        "Normalise the extracted fields: dates as ISO 8601, numbers as decimals.\n\n{input}",
        &json_ref,
        limits(0.03, 20_000, 1_024, 1, 1),
    )?;
    let document = shop.unit(
        AgentBuilder::new(("in", str_ref.clone()), ("out", json_ref.clone()))
            .family("document")
            .member("extract", extract)
            .member("transform", transform)
            .add_node("n0", "extract")
            .add_node("n1", "transform")
            .add_edge("n0", "n1", EdgeOpts::default())
            .entry(&["n0"])
            .exit(&["n1"])
            .function(function(
                "process_document",
                "Extract and normalise a document's fields against a schema.",
                &str_ref,
                &json_ref,
            ))
            .policy(limits(0.1, 60_000, 2_048, 4, 1))
            .build(),
    )?;

    // ---- what makes the set runnable, not just importable ---------------------
    //
    // Three Agents are not a loop. A search needs an *environment* — C13's Swarm,
    // which carries the workload and the metric refs — plus the metric definitions
    // those refs name and a price table to cost the runs under. None of that
    // shipped, so the seeds imported and then sat there: there was nothing to
    // evaluate them in.

    // The price table. Costs are derived from the Traces against this, never
    // self-reported, and C3 refuses a comparison spanning two tables because
    // cheap-model substitution would otherwise look like a win.
    let price_table_value = json!({
        "id": HashId::from_sha256([0; 32]).as_str(),
        "entries": [{
            "connection": CONNECTION,
            "model_id": MODEL_ID,
            "in_per_mtok": "2.50",
            "out_per_mtok": "10.00",
        }],
        "currency": "USD",
        "effective_from": 0,
    });
    let price_table = shop.tagged(DomainTag::PriceTable, price_table_value.clone())?;

    // The metric. `completion_rate` is programmatic and payload-blind: it asks
    // whether a run finished, which needs no labels and no judge. That is the only
    // honest metric to ship, because a *quality* metric needs a hand-labelled
    // corpus to calibrate against and none exists (docs/roadmap.md). A seed set
    // that shipped a quality metric with no labels would be shipping a number
    // nobody had earned.
    // Three metrics, all programmatic and payload-blind, because **one metric is
    // not a search.** With completion alone every candidate that finishes scores
    // the same, the Pareto front is everything, and selection has nothing to
    // discriminate on — so no candidate stays on the front long enough to become
    // stable and nothing is ever proposed. Cost and size are what give the funnel
    // its direction, and they are exactly the vertical slice's success criterion:
    // "non-inferior in quality and measurably smaller or cheaper".
    let defs = [
        agent_metrics::def::completion_rate(),
        agent_metrics::def::cost(),
        agent_metrics::def::size("graph_nodes", "nodes"),
    ];
    let mut metric_refs = vec![];
    for def in &defs {
        let value = serde_json::to_value(def).map_err(|e| SeedError::Unrecognised {
            detail: format!("{e}"),
        })?;
        metric_refs.push(shop.tagged(DomainTag::Metric, value)?);
    }
    let completion_ref = metric_refs[0].clone();

    // The smoke workloads. Inputs only: `completion_rate` reads no payload, so there
    // are no expected answers here to get wrong. Their purpose is "does the loop
    // run", which is exactly what the metric measures.
    //
    // **Three of them, because a promotion needs three.** C6 refuses to propose a
    // candidate whose evidence covers fewer than `SWARM_VARIATIONS` variations of
    // the environment — one measured in a single environment has not shown it
    // generalises — so a set shipping one environment could be searched and never
    // promote anything. They differ in what they ask, not in how it is scored: the
    // same metric, so the numbers pool.
    let variations: [Value; 3] = [
        json!([
            {"task": "facts-1", "input": "What is the capital of France?"},
            {"task": "facts-2", "input": "In what year did the Bretton Woods system end?"},
            {"task": "facts-3", "input": "Which ocean lies east of Madagascar?"},
            {"task": "facts-4", "input": "What does a Fresnel lens do?"},
        ]),
        json!([
            {"task": "reason-1", "input": "Convert 12 miles to kilometres and show the working."},
            {"task": "reason-2", "input": "A train leaves at 09:40 and arrives at 13:15. How long is the journey?"},
            {"task": "reason-3", "input": "Order these by magnitude: 2^10, 10^3, 3^7."},
            {"task": "reason-4", "input": "A tap fills a tank in 6 hours, another in 3. How long together?"},
        ]),
        json!([
            {"task": "open-1", "input": "Summarise the causes of the 1929 crash."},
            {"task": "open-2", "input": "Explain why a spring tide is higher than a neap tide."},
            {"task": "open-3", "input": "Describe the trade-off between latency and throughput."},
            {"task": "open-4", "input": "What makes a good postmortem?"},
        ]),
    ];

    // One Swarm per variation: the subject slot is what a search varies, and
    // everything else about each environment is held constant, which is what makes
    // a comparison paired.
    //
    // **Only the assistant gets them.** The research seed's retrieval node needs a
    // live pinned connector and the document seed needs documents; neither can be
    // evaluated offline without inventing a corpus, so shipping environments for
    // them would ship two nobody can run.
    let mut swarms = vec![];
    let mut workloads = vec![];
    for items in &variations {
        let workload = shop.tagged(DomainTag::Dataset, items.clone())?;
        let mut builder = SwarmBuilder::new(("in", str_ref.clone()), ("out", str_ref.clone()))
            .slot(SUBJECT_SLOT, assistant.clone(), Mutability::Subject)
            .workload(workload.clone());
        for metric in &metric_refs {
            builder = builder.metric(metric.clone());
        }
        let swarm = shop.unit(
            builder
                .entry(&[SUBJECT_SLOT])
                .exit(&[SUBJECT_SLOT])
                .policy(limits(1.0, 300_000, 32_768, 16, 4))
                .build(),
        )?;
        workloads.push(workload);
        swarms.push(swarm);
    }
    let workload = workloads[0].clone();
    let swarm = swarms[0].clone();

    // The starting evaluation each seed is committed with — now an object the set
    // actually ships, rather than the hash of an inline blob nothing resolved.
    let evaluation_value = json!({
        "id": HashId::from_sha256([0; 32]).as_str(),
        "swarm": swarm.as_str(),
        "dataset": workload.as_str(),
        // Every variation, so the `Evaluation` names the whole environment a number
        // came from rather than only the first of it.
        "baselines": swarms.iter().map(HashId::as_str).collect::<Vec<_>>(),
        "metrics": metric_refs.iter().map(HashId::as_str).collect::<Vec<_>>(),
        "fitness_spec": {
            "constraints": [],
            // Quality up, cost and size down: each metric in the direction its own
            // definition declares, which is what makes "smaller or cheaper at equal
            // quality" a thing selection can find.
            "objectives": defs
                .iter()
                .zip(&metric_refs)
                .map(|(def, metric)| json!({
                    "metric": metric.as_str(),
                    "direction": def.direction,
                }))
                .collect::<Vec<_>>(),
            "quality_floor": {
                "metric": completion_ref.as_str(),
                "margin": 0.02,
                "test": {"kind": "paired_bootstrap", "alpha": 0.05, "correction": "holm"},
            },
            "size_metrics": [],
        },
        "seeds": [1, 2, 3],
        "variant": {"suite": "seed-smoke", "kind": "train", "seed": 42},
    });
    let evaluation = shop.tagged(DomainTag::Dataset, evaluation_value)?;
    let _ = price_table;

    // The gate policy. C9's own defaults, shipped as an object rather than left to
    // the config to name a hash nothing holds.
    //
    // **Because S1 dereferences it.** `[search].gate_policy` is fetched from the
    // store at start-up; when the fetch fails the binary says so and falls back to
    // `GatePolicy::default()` — which has a *different* hash, so every proposal
    // naming the configured one is then refused and the search runs forever
    // producing nothing. A placeholder here does not postpone promotion, it
    // disables it quietly. The bytes are the `id`-less projection, because a
    // policy's identity is its content without `id` and a value cannot contain its
    // own digest.
    let gate_policy = shop.gate_policy()?;
    let _ = gate_policy;

    let seeds = vec![
        Seed {
            unit: assistant,
            purpose: "general-purpose assistant workflow".into(),
            functions: vec!["answer".into()],
            evaluation: evaluation.clone(),
            labels: vec!["seed".into(), "assistant".into()],
        },
        Seed {
            unit: research,
            purpose: "research workflow: plan, retrieve, synthesise, cite".into(),
            functions: vec!["research".into()],
            evaluation: evaluation.clone(),
            labels: vec!["seed".into(), "research".into()],
        },
        Seed {
            unit: document,
            purpose: "document processing: ingest, extract, transform, validate".into(),
            functions: vec!["process_document".into()],
            evaluation,
            labels: vec!["seed".into(), "document".into()],
        },
    ];
    Ok(Batch {
        loaded: Loaded {
            manifest: seed_set(seeds)?,
            objects: shop.objects,
        },
    })
}

impl From<agent_contracts::types::Diagnostic> for SeedError {
    fn from(diagnostic: agent_contracts::types::Diagnostic) -> Self {
        SeedError::Unrecognised {
            detail: format!("{}: {}", diagnostic.code, diagnostic.message),
        }
    }
}

/// C1 reports every problem with an authored object at once rather than the first,
/// and all of them belong in the message: a seed that fails to define is a bug in
/// this file, and the second diagnostic is usually the one that explains it.
impl From<Vec<agent_contracts::types::Diagnostic>> for SeedError {
    fn from(diagnostics: Vec<agent_contracts::types::Diagnostic>) -> Self {
        SeedError::Unrecognised {
            detail: diagnostics
                .iter()
                .map(|d| format!("{}: {}", d.code, d.message))
                .collect::<Vec<_>>()
                .join("; "),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_batch_is_three_dedicated_agents_each_founding_its_own_lineage() {
        let batch = first_batch().expect("the batch builds");
        let seeds = &batch.loaded.manifest.seeds;
        assert_eq!(seeds.len(), 3);
        let purposes: Vec<&str> = seeds.iter().map(|s| s.purpose.as_str()).collect();
        assert!(purposes.iter().any(|p| p.contains("assistant")));
        assert!(purposes.iter().any(|p| p.contains("research")));
        assert!(purposes.iter().any(|p| p.contains("document")));
        // Distinct Units, so each founds its own lineage and island.
        let units: std::collections::BTreeSet<&str> =
            seeds.iter().map(|s| s.unit.as_str()).collect();
        assert_eq!(units.len(), 3);
        crate::import::validate(&batch.loaded).expect("the batch is a valid seed set");
    }

    #[test]
    fn every_object_verifies_against_its_own_hash() {
        let batch = first_batch().unwrap();
        assert!(
            batch.loaded.objects.len() > 10,
            "prompts, schemas, nodes, agents"
        );
        for object in &batch.loaded.objects {
            let again = verify(&object.id, &object.value).expect("it re-verifies");
            assert_eq!(again.bytes, object.bytes);
        }
    }

    #[test]
    fn the_batch_is_reproducible_from_nothing_but_the_code() {
        let first = first_batch().unwrap();
        let second = first_batch().unwrap();
        assert_eq!(
            first.loaded.manifest.id, second.loaded.manifest.id,
            "two machines building the batch get the same set"
        );
        assert_eq!(first.loaded.objects.len(), second.loaded.objects.len());
    }

    #[test]
    fn the_model_is_pinned_so_a_units_hash_is_not_a_lie() {
        assert!(
            agent_library::primitive::model_id_is_pinned(MODEL_ID),
            "a -latest model id would make the hash mean nothing"
        );
        assert!(!agent_library::primitive::model_id_is_pinned(
            "gpt-4o-latest"
        ));
    }

    #[test]
    fn every_seed_advertises_a_function_and_declares_a_cost_ceiling() {
        let batch = first_batch().unwrap();
        let units: BTreeMap<&str, &Object> = batch
            .loaded
            .objects
            .iter()
            .map(|o| (o.id.as_str(), o))
            .collect();
        for seed in &batch.loaded.manifest.seeds {
            assert!(!seed.functions.is_empty());
            let unit = units[seed.unit.as_str()];
            let parsed: Unit = serde_json::from_value(unit.value.clone()).unwrap();
            assert_eq!(parsed.functions.len(), 1);
            assert_eq!(parsed.functions[0].name, seed.functions[0]);
            assert!(
                parsed.policy.max_cost.is_some(),
                "a Unit with no ceiling cannot be dispatched"
            );
            assert_eq!(
                parsed.functions[0].scope,
                FunctionScope::Invocation,
                "session state would make a seed's own evaluation order-dependent"
            );
        }
    }

    #[test]
    fn the_research_seed_reads_through_a_read_only_connector_and_bounds_its_loop() {
        let batch = first_batch().unwrap();
        let units: Vec<Unit> = batch
            .loaded
            .objects
            .iter()
            .filter_map(|o| serde_json::from_value::<Unit>(o.value.clone()).ok())
            .filter(|u| u.level >= 1)
            .collect();
        let retrieval = units
            .iter()
            .find(|u| u.connectors.contains_key("corpus"))
            .expect("a retrieval node");
        let binding = &retrieval.connectors["corpus"];
        assert_eq!(binding.kind, ConnectorKind::Persistent);
        // `ReadOnlyTrue` cannot be false, so this is a type-level guarantee rather
        // than a check: a seed cannot change the world it is evaluated against.
        assert_eq!(binding.read_only, ReadOnlyTrue);

        let research = units
            .iter()
            .find(|u| u.family.as_deref() == Some("research"))
            .expect("the research agent");
        let graph = research.graph.as_ref().expect("a graph");
        assert!(
            graph.edges.iter().any(|e| e.loop_bound == Some(4)),
            "an unbounded loop is the one shape a cost limit cannot save"
        );
    }

    #[test]
    fn the_assistant_is_the_shortest_useful_graph() {
        let batch = first_batch().unwrap();
        let assistant: Unit = batch
            .loaded
            .objects
            .iter()
            .filter_map(|o| serde_json::from_value::<Unit>(o.value.clone()).ok())
            .find(|u| u.family.as_deref() == Some("assistant"))
            .expect("the assistant");
        let graph = assistant.graph.as_ref().unwrap();
        assert_eq!(
            graph.nodes.len(),
            2,
            "two nodes: the thing right-sizing can actually shrink"
        );
        assert_eq!(assistant.memory, agent_contracts::unit::MemoryPolicy::None);
    }
}
