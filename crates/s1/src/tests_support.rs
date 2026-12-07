//! Fixtures the unit tests and the integration tests share.
//!
//! Public rather than `#[cfg(test)]` because an integration test is a separate
//! crate, which is the same reason C9 and C12 expose theirs.

use agent_contracts::telemetry::{
    AdapterRef, CapacityReport, ControllerReason, ControllerReport, FrontFacingReport,
    InternalReport, IsolationLevel, LiveFitness, SloReport, TelemetryEnvelope, Window,
};
use agent_contracts::types::{HashId, RunClass};
use agent_obs::envelope::{InstanceKey, WindowBuilder, build};

/// An instance key that signs the dev-profile way.
pub struct DevKey {
    pub key_id: String,
    pub secret: String,
}

impl InstanceKey for DevKey {
    fn key_id(&self) -> String {
        self.key_id.clone()
    }

    fn sign(&self, bytes: &[u8]) -> String {
        crate::sign::hmac(&self.secret, bytes)
    }
}

/// A capacity report with the trade visible: the SLO has headroom and the
/// controller let internal work up to meet it.
pub fn capacity_report(observed_p99: f64, internal_share: f64) -> CapacityReport {
    CapacityReport {
        slo: SloReport {
            metric: agent_contracts::bundle::SloMetric::WallMs,
            target_p99: 2_000.0,
            observed_p99,
            breaches: 0,
        },
        front_facing: FrontFacingReport {
            admitted: 100,
            queued_p99_ms: 12.0,
            shed: 0,
        },
        internal: InternalReport {
            admitted: 10,
            preempted: 1,
            share_observed: internal_share,
            share_cap: 0.3,
        },
        controller: ControllerReport {
            internal_share_now: internal_share,
            reason: ControllerReason::SloMargin,
        },
    }
}

/// One member's live window, with `n` — never a bare number.
///
/// C12 owns this shape, so the fixture is its own with the member swapped: two
/// copies of it would drift on what "content-free" means.
pub fn live_fitness(member: &HashId, mean: f64, n: u64) -> LiveFitness {
    LiveFitness {
        member: member.clone(),
        ..agent_obs::drift::tests_support::live_fitness(mean, n)
    }
}

/// A complete, signed envelope: what an S2 instance actually pushes.
pub fn envelope(
    instance: &str,
    bundle: &HashId,
    seq: u64,
    fitness: Vec<LiveFitness>,
    key: &DevKey,
) -> TelemetryEnvelope {
    envelope_with_capacity(
        instance,
        bundle,
        seq,
        fitness,
        capacity_report(1_200.0, 0.2),
        key,
    )
}

/// The same envelope with the capacity report chosen by the caller.
///
/// A series of windows that all carry one report draws a flat line, and a flat line
/// cannot distinguish a controller holding steady from a projection that stopped
/// folding. The fixture binary varies the report per window for that reason, which
/// is the only thing it needs beyond [`envelope`].
pub fn envelope_with_capacity(
    instance: &str,
    bundle: &HashId,
    seq: u64,
    fitness: Vec<LiveFitness>,
    capacity: CapacityReport,
    key: &DevKey,
) -> TelemetryEnvelope {
    let mut builder = WindowBuilder {
        requests: 100,
        errors: 1,
        cold_starts: 2,
        fitness,
        ..WindowBuilder::default()
    };
    builder.counts.insert(
        RunClass::FrontFacing,
        agent_contracts::telemetry::ClassCounts {
            runs: 100,
            errors: 1,
            preempted: 0,
        },
    );
    build(
        instance,
        bundle,
        None,
        seq,
        Window {
            from_seq: seq,
            to_seq: seq,
        },
        IsolationLevel::Microvm,
        AdapterRef {
            name: "mcp".into(),
            version: "2026-01".into(),
        },
        &builder,
        capacity,
        key,
    )
    .expect("the fixture envelope is content-free and signable")
}

// ---------------------------------------------------------------------------
// The archive, filled
// ---------------------------------------------------------------------------

/// A view with cells taken, one of them twice, and the metric its elites were
/// decided on.
///
/// The service's own `View` lives in the writer tick, which needs a store, a
/// lease and a generation's worth of real runs. A route that serves a snapshot of
/// one can be tested against far less: C5's own default L2 spec, a Unit per cell,
/// and a record built from Traces by C3. Nothing about the *shape* of a snapshot
/// depends on how the Units got there, and everything about its honesty does —
/// which is why this fills the view through `register` and `update_fitness`
/// rather than constructing entries.
pub struct FilledArchive {
    pub view: agent_archive::View,
    /// The suite's quality metric: the one the cells were taken on.
    pub metric: agent_contracts::types::MetricRef,
    /// A Unit registered and never measured. It is in a cell as `unscored`, and
    /// that cell is **not** occupied — which is the case the archive route exists
    /// to keep visible.
    pub unscored: HashId,
}

/// Four measured Units over three cells of the 1920-cell L2 grid, and one
/// registered and never measured.
///
/// The fourth measured Unit lands in a cell another already holds and dominates
/// it, so one cell has a succession and the rest have none. Two generations pass
/// between each, so `since` and `dwell` differ per cell and the challenger clears
/// the spec's `min_dwell_generations`: a view where every cell was taken in
/// generation 0 would make dwell untestable and hysteresis invisible.
pub fn filled_archive() -> FilledArchive {
    use agent_archive::descriptor::{Evidence, FailureClass};
    use agent_contracts::trace_event::FailureKind;
    use agent_metrics::def;

    let quality_def = def::completion_rate();
    let quality = def::metric_ref(&quality_def).expect("a hashable definition");
    let cost_def = def::cost();
    let cost = def::metric_ref(&cost_def).expect("a hashable definition");
    let defs = std::collections::BTreeMap::from([
        (quality.clone(), quality_def),
        (cost.clone(), cost_def),
    ]);
    let suite = def::suite(
        "archive-fixture",
        agent_contracts::metric::SuiteStage::Full,
        vec![quality.clone(), cost.clone()],
        def::constraint_set(&quality, 0.0, &cost, 1e9),
        7,
    )
    .expect("the fixture suite hashes");

    // C5's own default for an L2 population over three seed lineages: four axes,
    // 1920 cells, one island per seed lineage.
    let spec = agent_archive::spec::default_spec(2, 3).expect("L2 has a default descriptor");
    let mut view = agent_archive::View::new(spec).expect("the default spec verifies");
    let registry = agent_library::registry::InMemoryRegistry::default();

    struct Member {
        /// The byte the fixture Unit's hash is made of.
        byte: u8,
        nodes: usize,
        cost_p50: f64,
        region: u32,
        failure: Option<FailureKind>,
        /// Runs that completed, of runs made. `0` of `0` is registered and never
        /// measured: it is in a cell, as `unscored`, and holds none.
        ok: usize,
        n: usize,
    }
    let members = [
        Member {
            byte: 0xa1,
            nodes: 2,
            cost_p50: 0.004,
            region: 3,
            failure: None,
            ok: 12,
            n: 12,
        },
        Member {
            byte: 0xb2,
            nodes: 5,
            cost_p50: 0.08,
            region: 1,
            failure: Some(FailureKind::SchemaViolation),
            ok: 17,
            n: 24,
        },
        Member {
            byte: 0xc3,
            nodes: 1,
            cost_p50: 0.000_4,
            region: 0,
            failure: None,
            ok: 6,
            n: 12,
        },
        Member {
            byte: 0xd4,
            nodes: 3,
            cost_p50: 0.01,
            region: 2,
            failure: None,
            ok: 0,
            n: 0,
        },
        // The same cell as `c3`, measured better and measured more: it dominates,
        // takes the cell, and leaves one elite in that cell's history.
        Member {
            byte: 0xe5,
            nodes: 1,
            cost_p50: 0.000_5,
            region: 0,
            failure: None,
            ok: 24,
            n: 24,
        },
    ];

    let mut unscored = HashId::from_sha256([0; 32]);
    for member in members {
        let unit = agent_unit_of(member.byte, member.nodes);
        let hash = unit.hash.clone().expect("the fixture Unit is hashed");
        let mut failures = std::collections::BTreeMap::new();
        if let Some(kind) = member.failure {
            failures.insert(FailureClass::of(kind).expect("a classed failure"), 2);
        }
        let evidence = Evidence {
            cost_p50: Some(member.cost_p50),
            task_class_region: Some(member.region),
            workload_class: None,
            failures,
            n_runs: member.n as u64,
        };
        view.register(&unit, &evidence, &registry)
            .expect("the descriptor is the spec's own");
        if member.n == 0 {
            unscored = hash;
        } else {
            let record = evaluated(&hash, member.ok, member.n, member.cost_p50, &suite, &defs);
            view.update_fitness(
                &hash,
                &record,
                agent_archive::view::Selection {
                    metric: &quality,
                    def: &defs[&quality],
                    test: &suite.constraints.test,
                    seed: 11,
                },
            )
            .expect("a record for a registered Unit");
        }
        // Two, so the next challenger clears `min_dwell_generations`: an incumbent
        // inside the challenger's noise is not challenged at all, which is what
        // keeps two candidates from trading a cell every generation.
        view.end_generation();
        view.end_generation();
    }
    FilledArchive {
        view,
        metric: quality,
        unscored,
    }
}

/// An L2 Unit with `nodes` nodes on its graph, hashed by fiat.
///
/// `num_nodes` is the graph's size and the other three L2 axes come from the
/// evidence, so nothing here has to resolve a member: the descriptor functions
/// never consult the resolver for this level.
fn agent_unit_of(byte: u8, nodes: usize) -> agent_contracts::unit::Unit {
    let schema = agent_contracts::types::SchemaRef::from(HashId::from_sha256([7; 32]));
    let mut builder =
        agent_library::builder::AgentBuilder::new(("in", schema.clone()), ("out", schema.clone()))
            .family("qa");
    for i in 0..nodes {
        let slot = format!("s{i}");
        builder = builder
            .member(&slot, HashId::from_sha256([byte.wrapping_add(i as u8); 32]))
            .add_node(&format!("n{i}"), &slot);
    }
    let mut unit = builder.build();
    unit.hash = Some(HashId::from_sha256([byte; 32]));
    unit
}

/// One Unit's record: `ok` of `n` runs completed, each costing `cost`.
///
/// Built by C3 from Traces rather than written out, so the mean, the `n` and the
/// bootstrap interval are the ones the real path produces.
fn evaluated(
    unit: &HashId,
    ok: usize,
    n: usize,
    cost: f64,
    suite: &agent_contracts::metric::MetricSuite,
    defs: &std::collections::BTreeMap<
        agent_contracts::types::MetricRef,
        agent_contracts::metric::MetricDef,
    >,
) -> agent_metrics::Evaluated {
    use agent_contracts::trace_event::{Completion, ContentFreeSummary, Trace, TraceStatus};

    let traces: Vec<Trace> = (0..n)
        .map(|i| Trace {
            run_id: format!("{unit}:{i}"),
            unit: unit.clone(),
            seed: i as i64,
            job_ref: None,
            evaluation: None,
            variant: None,
            task: Some(format!("t{i}")),
            workspace_ref: None,
            connector_versions: Default::default(),
            price_table: HashId::from_sha256([9; 32]),
            status: TraceStatus::Complete,
            failure: None,
            class: Default::default(),
            spans: vec![],
            verdicts: vec![],
            summary: ContentFreeSummary {
                tokens: 10,
                wall_ms: 5,
                cost,
                probe_cost: 0.0,
                hops: 1,
                loop_iterations: 0,
                completion: if i < ok {
                    Completion::Output
                } else {
                    Completion::Error
                },
            },
            flags: Default::default(),
        })
        .collect();
    let refs: Vec<&Trace> = traces.iter().collect();
    agent_metrics::evaluate_from_traces(
        unit,
        &HashId::from_sha256([3; 32]),
        &refs,
        suite,
        defs,
        None,
    )
    .expect("the fixture traces evaluate")
}
