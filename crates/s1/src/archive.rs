//! The archive seam's own half: the spec a population's archive runs under, and
//! C5's events as drafts the writer appends.
//!
//! `plugins::Archive` is implemented in [`crate::loops`]; what is here is the part
//! that needs a store and the part that needs the event table — neither of which
//! belongs in a loop, because a loop is synchronous and never appends.
//!
//! **The descriptor is inside the hashed spec.** C5 is explicit that a descriptor
//! which moved while the archive filled would make cells meaningless and coverage
//! incomparable across generations, so the spec is an object with an id that is the
//! hash of its content. A deployment names one by hash and the service reads it;
//! where it names none, C5's own `default_spec` for the population's level is used,
//! whose id is still the hash of its content. Neither path lets this service invent
//! a descriptor.
//!
//! **The archive is a projection that this service does not yet rebuild.** C5's
//! `rebuild::replay` reconstructs a view from the log, but its input is not an
//! `Event`: a placement needs the Unit's body *and* the `Evaluated` record its
//! cell was decided on, and the log carries only the `evaluation` *hash* — nothing
//! in this service stores the `FitnessRecord` behind it. So a restarted writer
//! starts with an empty view and refills it as the population is measured again,
//! rather than registering every member at the bottom of every axis and claiming a
//! coverage the evidence does not support.

use agent_archive::View;
use agent_archive::events::ArchiveEvent;
use agent_archive::spec as archive_spec;
use agent_contracts::archive::{ArchiveSpec, EntryStatus};
use agent_contracts::store::Zone;
use agent_contracts::types::{HashId, MetricRef, Timestamp};
use agent_core::canon::{self, DomainTag};
use agent_obs::sink::Draft;
use agent_store::Store;
use agent_store::backend::Backend;
use serde::Serialize;

use crate::config::ArchiveConfig;
use crate::error::{Result, S1Error};

/// The archive as a reader may have it: a value, taken once, that holds no
/// reference to the view it was taken from.
///
/// **The `View` lives in the writer's tick task**, because an archive commit
/// replaces elites and that is a single-writer decision. A read handler that
/// locked it would contend with the selection step for the one lock the
/// generation needs, so the writer publishes this instead and the handler serves
/// what was published. The cost is that a reader sees the last committed
/// generation rather than a half-finished one, which is the honest thing to show
/// anyway.
///
/// Everything here is derived from the spec and the view. Nothing is invented and
/// nothing is defaulted: a field this cannot fill is absent or `null`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SearchSnapshot {
    pub spec: SnapshotSpec,
    pub generation: u64,
    pub coverage: SnapshotCoverage,
    /// Which metric every `fitness` on this snapshot is under.
    ///
    /// Said rather than assumed. A mean is only comparable against another mean of
    /// the same metric, and a reader handed a number with no metric cannot know
    /// which claim it is — the same gap `n` closes for sample size, this closes for
    /// what was measured.
    pub metric: MetricRef,
    /// How many held Units carry `EntryStatus::Unscored` — never measured at all.
    /// A **status**, counted; never a descriptor of zeroes and never a cell.
    ///
    /// **Not the same as a cell whose `fitness` is `null`**, and the two disagreeing
    /// is what made this worth splitting: a live run served three occupied cells,
    /// every one with `fitness: null`, beside `unscored: 0`. Both were correct and
    /// together they were unreadable. An entry can be committed — so absent from
    /// this count — and still carry no distribution under the selection metric.
    /// [`SearchSnapshot::without_fitness`] counts that second thing.
    pub unscored: u64,
    /// How many of `cells` carry no `fitness`, for either reason. The summary and
    /// the sheet are then the same claim: this many marks on screen cannot show a
    /// figure, and each one says which reason it is.
    pub without_fitness: u64,
    /// Always `false`, and said out loud rather than left to be assumed: C5's
    /// `rebuild::replay` needs the `FitnessRecord` a placement was decided on and
    /// nothing in this service stores one, so a restarted writer starts from an
    /// empty view. See [`snapshot`].
    pub rebuilt: bool,
    /// When this snapshot was taken, which with `rebuilt: false` is what makes
    /// `coverage` readable as "since this writer started".
    pub as_of: Timestamp,
    /// **Occupied cells only.** An unreached cell is absent from this array; it is
    /// never a row of zeroes, which would be a measurement (`web/SPEC.md` rule 6).
    pub cells: Vec<SnapshotCell>,
}

/// The hashed spec the cells are cells *of*. Coverage is only comparable inside
/// one spec, so the id travels with the figure.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SnapshotSpec {
    pub id: HashId,
    pub version: String,
    pub axes: Vec<SnapshotAxis>,
    pub islands: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SnapshotAxis {
    pub name: String,
    /// The bin edges, which are deliberately non-uniform: a client that drew
    /// equal cells would be drawing a grid this archive does not have.
    pub bins: Vec<f64>,
    pub cells: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct SnapshotCoverage {
    pub occupied: u64,
    pub total: u64,
    pub fraction: f64,
}

/// One occupied cell: who holds it, since when, and on what evidence.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SnapshotCell {
    /// C5's own cell key, which names its axes so it still says what it means
    /// without the spec in hand.
    pub cell: String,
    /// The per-axis bin index, in `spec.axes` order, so a client can place the
    /// cell without re-parsing the key. The same `spec::bin_of` the key is built
    /// with, over the elite's own descriptor.
    pub bins: Vec<usize>,
    pub elite: HashId,
    pub island: u32,
    /// The generation the elite took the cell in.
    pub since: u64,
    /// How long it has held it, in generations. Hysteresis is counted in these,
    /// so a dwell below the spec's `min_dwell_generations` is a cell nothing may
    /// challenge yet.
    pub dwell: u64,
    /// How many elites this cell has had before the current one, bounded by C5's
    /// `CELL_HISTORY`. A window, so a count rather than a claim about all time.
    pub history: usize,
    /// The selection metric's distribution, or `null` where there is none.
    /// **Never a zeroed object**: a mean of 0 over an `n` of 0 is a measurement
    /// nobody made.
    pub fitness: Option<SnapshotFitness>,
    /// Why `fitness` is `null`, and absent when it is not.
    ///
    /// The two reasons are different situations for whoever is reading, and the
    /// interface has to be able to draw them differently: a Unit nothing has
    /// measured yet is waiting, while a Unit measured under some other metric is a
    /// comparison this archive cannot make. Rendering both as one grey mark — which
    /// is what a single `null` forced — says neither.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub absent: Option<FitnessAbsent>,
}

/// Why a cell holds an elite and still shows no figure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FitnessAbsent {
    /// `EntryStatus::Unscored`: held, never measured. It is in the view because
    /// the novelty strategy can reach it, and it has no record of any kind.
    Unscored,
    /// Measured, but not under the metric this archive selects on. The entry has a
    /// record; it has no distribution for *this* metric, so there is nothing here
    /// that could be compared against the other cells on this sheet.
    NotUnderMetric,
}

/// A figure with its `n`, always. `web/SPEC.md` rule 1: a mean over three runs and
/// a mean over three hundred are different claims.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct SnapshotFitness {
    pub mean: f64,
    pub n: u64,
    pub bootstrap_ci: SnapshotInterval,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct SnapshotInterval {
    pub lo: f64,
    pub hi: f64,
}

/// Take a snapshot of one view, under the metric its elites were decided on.
///
/// `metric` is the archive's own selection metric — the suite's quality floor —
/// and not a choice made here: a cell's fitness read under a different metric than
/// the one that took the cell would be a figure that does not explain the cell.
///
/// **`rebuilt` is `false` and `as_of` is now**, because this view was filled by
/// this writer since it started. `docs/roadmap.md` records why: a replay needs the
/// `FitnessRecord` a placement was decided on, the log carries only the
/// evaluation's hash, and nothing stores the record — so there is no path that
/// could set this to `true` yet. The two fields exist so a reader cannot mistake
/// the coverage figure for lifetime coverage: the alternative was serving a
/// fraction that silently means "since the last restart", which is the kind of
/// number a dashboard would quote in a review.
pub fn snapshot(view: &View, metric: &MetricRef, as_of: Timestamp) -> SearchSnapshot {
    let spec = view.spec();
    let generation = view.generation();
    let axes: Vec<SnapshotAxis> = spec
        .descriptor
        .axes
        .iter()
        .map(|axis| {
            let bins = spec.grid.bins.get(axis.name()).cloned().unwrap_or_default();
            SnapshotAxis {
                name: axis.name().to_owned(),
                cells: bins.len() as u64,
                bins,
            }
        })
        .collect();
    let coverage = view.coverage();
    let cells: Vec<SnapshotCell> = view
        .occupied()
        .into_iter()
        .filter_map(|cell| {
            // Both of these hold by construction: `occupied` is the cells whose
            // elite is `Some`, a cell is only ever installed for a Unit the view
            // holds, and nothing is ever removed from the view. A cell that broke
            // either is dropped rather than rendered with an invented island and a
            // null fitness, which would be the zero rule 6 forbids wearing a
            // different hat.
            let state = view.cell_state(cell)?;
            let elite = state.elite.as_ref()?;
            let entry = view.entry(elite)?;
            Some(SnapshotCell {
                cell: cell.to_owned(),
                bins: spec
                    .descriptor
                    .axes
                    .iter()
                    .map(|axis| {
                        let edges = spec
                            .grid
                            .bins
                            .get(axis.name())
                            .map(Vec::as_slice)
                            .unwrap_or(&[]);
                        let value = entry.descriptor.get(axis.name()).copied().unwrap_or(0.0);
                        archive_spec::bin_of(edges, value)
                    })
                    .collect(),
                elite: elite.clone(),
                island: entry.island,
                since: state.since,
                dwell: generation.saturating_sub(state.since),
                history: state.history.len(),
                fitness: entry.fitness.get(metric).map(|d| SnapshotFitness {
                    mean: d.mean,
                    n: d.n,
                    bootstrap_ci: SnapshotInterval {
                        lo: d.bootstrap_ci.lo,
                        hi: d.bootstrap_ci.hi,
                    },
                }),
                // Only when there is no figure, and then always: an absence a
                // reader cannot account for is the thing rule 5 exists to stop.
                absent: match entry.fitness.get(metric) {
                    Some(_) => None,
                    None if entry.status == EntryStatus::Unscored => Some(FitnessAbsent::Unscored),
                    None => Some(FitnessAbsent::NotUnderMetric),
                },
            })
        })
        .collect();
    let without_fitness = cells.iter().filter(|c| c.fitness.is_none()).count() as u64;
    SearchSnapshot {
        spec: SnapshotSpec {
            id: spec.id.clone(),
            version: spec.version.clone(),
            axes,
            islands: spec.islands.n,
        },
        generation,
        coverage: SnapshotCoverage {
            occupied: coverage.occupied,
            total: coverage.total,
            fraction: coverage.fraction,
        },
        metric: metric.clone(),
        unscored: view.unscored().len() as u64,
        without_fitness,
        rebuilt: false,
        as_of,
        cells,
    }
}

/// Build the archive a population searches under.
///
/// `level` is the population's own level and `islands` is how many seed lineages it
/// starts from — one island per seed lineage is C5's default assignment, so the
/// number is derived from the seed set rather than configured beside it.
pub async fn open<B: Backend>(
    store: &Store<B>,
    config: &ArchiveConfig,
    level: u8,
    islands: u32,
) -> Result<View> {
    let spec = match &config.spec {
        Some(hash) => read_spec(store, hash).await?,
        // C5's own default for the level. Its `id` is the hash of its content, so
        // this is C5's claim about what the axes are and not the service's.
        None => agent_archive::spec::default_spec(level, islands)
            .map_err(|e| S1Error::bad_request("search.archive", e.to_string()))?,
    };
    View::new(spec).map_err(|e| S1Error::bad_request("search.archive.spec", e.to_string()))
}

/// Read a hashed `ArchiveSpec` out of the store.
///
/// The hash in the config is the object's **address**, which for a spec is not the
/// same string as its `id`: an address is `sha256` over the stored bytes and an id
/// is C5's hash over every field *but* `id`. `View::new` verifies the second, so a
/// spec whose `id` does not match its own content is refused here rather than
/// filling an archive whose cells nobody can reproduce.
pub async fn read_spec<B: Backend>(store: &Store<B>, address: &HashId) -> Result<ArchiveSpec> {
    let bytes = store
        .get(Zone::Inbound, address)
        .await
        .map_err(|_| S1Error::not_found("archive_spec", address.as_str()))?;
    let value = canon::parse_object(DomainTag::ArchiveSpec, &bytes)
        .map_err(|d| S1Error::bad_request("search.archive.spec", d.message))?;
    serde_json::from_value(value)
        .map_err(|e| S1Error::bad_request("search.archive.spec", e.to_string()))
}

/// One of C5's events as a draft the writer appends.
///
/// **The subject is the event's own indexed field** (`events.md`): for an elite
/// replacement that is the *archive view*, not the Unit, because the query these
/// events exist for is "what happened in this archive". The Unit is in the payload.
///
/// A kind whose indexed subject is not a hash — a pool is *named*, not hashed — is
/// refused rather than appended under a subject no reader can resolve. S1 forwards
/// `pool_admitted` and `pool_evicted`, but it has nowhere to put a pool's name in
/// an event's subject, and inventing a hash for it would make the index lie.
pub fn draft_of(event: &ArchiveEvent, evidence: Vec<HashId>) -> Result<Draft> {
    let kind = crate::plugins::kind_str(event.kind()).ok_or_else(|| {
        S1Error::bad_request(
            "event.kind",
            format!("{} is not a kind S1 forwards for a plug-in", event.kind()),
        )
    })?;
    let subject = event.subject();
    let subject = HashId::parse(&subject).map_err(|_| {
        S1Error::bad_request(
            "event.subject",
            format!("{kind} indexes {subject:?}, which is not a hash S1 can append under"),
        )
    })?;
    Ok(Draft {
        kind,
        subject,
        data: event.data(),
        evidence,
    })
}

#[cfg(test)]
mod tests {
    use agent_contracts::events::{EliteReplaced, EvictionReason, PoolEvicted};

    use super::*;

    fn elite_replaced(archive: &HashId, unit: &HashId) -> ArchiveEvent {
        ArchiveEvent::EliteReplaced(EliteReplaced {
            archive: archive.clone(),
            cell: "num_nodes=1|cost_p50=0".to_owned(),
            old: None,
            new: unit.clone(),
            descriptor: Default::default(),
            comparison: HashId::from_sha256([3; 32]),
        })
    }

    /// The subject is the archive, not the Unit: "what happened in this archive" is
    /// the query the kind's indexed field exists for, and the Unit is in the
    /// payload where a reader of one event finds it anyway.
    #[test]
    fn an_elite_replacement_is_appended_under_the_archive_it_happened_in() {
        let archive = HashId::from_sha256([1; 32]);
        let unit = HashId::from_sha256([2; 32]);
        let evaluation = HashId::from_sha256([9; 32]);
        let draft = draft_of(&elite_replaced(&archive, &unit), vec![evaluation.clone()])
            .expect("a forwarded kind with a hash subject");
        assert_eq!(draft.kind, "elite_replaced");
        assert_eq!(draft.subject, archive);
        assert_eq!(draft.data["new"].as_str(), Some(unit.as_str()));
        assert_eq!(
            draft.evidence,
            vec![evaluation],
            "a cell taken on evidence nobody can find again is a cell nobody can audit"
        );
    }

    /// A pool is named, not hashed. Refused rather than appended under an invented
    /// subject, which would make the index lie about what the event is filed under.
    #[test]
    fn an_event_whose_subject_is_a_name_rather_than_a_hash_is_refused() {
        let event = ArchiveEvent::PoolEvicted(PoolEvicted {
            pool: "pool-l2-core".to_owned(),
            unit: HashId::from_sha256([2; 32]),
            reason: EvictionReason::Cap,
        });
        let err = draft_of(&event, vec![]).expect_err("a pool name is not a hash");
        assert!(err.to_string().contains("pool-l2-core"), "{err}");
    }

    /// The default spec is C5's, and its id is the hash of its own content — which
    /// is what `View::new` checks before it will hold anything.
    #[test]
    fn the_default_spec_is_c5s_own_and_verifies_against_its_content() {
        let spec = agent_archive::spec::default_spec(2, 3).expect("a level-2 default");
        assert_eq!(
            agent_archive::spec::spec_ref(&spec).expect("hashable"),
            spec.id,
            "a spec whose id is not its content's hash would make cells irreproducible"
        );
        let view = View::new(spec.clone()).expect("the view accepts it");
        assert_eq!(view.spec().islands.n, 3, "one island per seed lineage");
        assert!(
            view.is_empty(),
            "and it starts empty: nothing is measured yet"
        );
    }
}
