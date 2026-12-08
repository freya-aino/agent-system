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
//! **The archive is a projection, and this is how it is rebuilt.** C5's
//! `rebuild::replay` reconstructs a view from the log, but its input is not an
//! `Event`: a placement needs the Unit's body *and* the `Evaluated` record its cell
//! was decided on. The log carried only the `evaluation` *hash* — which names the
//! evaluation **spec**, the same hash for every member of the population — and
//! nothing stored the record behind it. So a restarted writer started from an empty
//! view, `SearchSnapshot::rebuilt` was hardcoded `false`, and `GET /archive`'s
//! coverage could only ever mean "since this writer started". On the compose stack
//! that read as 1920 cells with nothing in any of them over a population of 394
//! members and a thousand generations, indistinguishable from a new search.
//!
//! Two things close it, and neither is a payload in the log.
//!
//! * **The record is an object.** An `Evaluated` goes into the store under
//!   [`DomainTag::Evaluation`], addressed by the hash of its own bytes like every
//!   other object this service writes. Inlining it into an event would make the log
//!   a payload store, which `web/SPEC.md` rule 2 and C4 both refuse, and would put
//!   every member's samples in the log once per generation.
//! * **The log says what the archive was shown.** [`RECORDED_KIND`] is one event
//!   per archive commit: the `(unit, record)` pairs that commit applied, in the
//!   order it applied them, under the spec they were applied to. Not derivable from
//!   `elite_replaced` — that names only the cells that *changed*, and a view is
//!   every entry ever registered, so a fold of elite replacements rebuilds a
//!   different archive. Not derivable from `committed` either: which members a
//!   generation had measured evidence for is not in the log, and a replay that
//!   guessed it would disagree with [`crate::loops::Loops::archive_commit`], which
//!   is the one thing that must not happen.
//!
//! The ordering is the writer's: the record objects are stored **before** the
//! commit runs, so the commit is the thing that fails when the store will not take
//! them and the view is never mutated on evidence the log cannot name. A rebuilt
//! cell that could not be dereferenced is worse than an empty archive, which is the
//! same rule `archive_commit`'s refusal line states — a cell taken on evidence
//! nobody can find again is a cell nobody can audit.

use std::collections::{BTreeMap, BTreeSet};

use agent_archive::View;
use agent_archive::events::ArchiveEvent;
use agent_archive::spec as archive_spec;
use agent_contracts::archive::{ArchiveSpec, EntryStatus};
use agent_contracts::store::Zone;
use agent_contracts::trace_event::Event;
use agent_contracts::types::{HashId, MetricRef, Timestamp};
use agent_contracts::unit::Unit;
use agent_core::canon::{self, DomainTag};
use agent_library::registry::{InMemoryRegistry, Resolver};
use agent_metrics::Evaluated;
use agent_obs::sink::Draft;
use agent_store::Store;
use agent_store::backend::Backend;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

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
    /// Whether `coverage` is lifetime coverage of this archive, or coverage since
    /// this writer started.
    ///
    /// One question, so one boolean, and `rebuild` beside it is the evidence for
    /// the answer. True exactly when the start-up fold replayed every record the
    /// log named for this spec ([`RebuildState::Rebuilt`]).
    pub rebuilt: bool,
    /// How `rebuilt` was arrived at: which of the three outcomes the start-up fold
    /// reached, and the counts behind it.
    ///
    /// Beside the boolean rather than folded into it. A single flag had to stand for
    /// "rebuilt", "rebuilt in part because a record could not be dereferenced" and
    /// "there was nothing in the log to rebuild from", and a reader handed `false`
    /// for all three cannot tell a restarted thousand-generation population from a
    /// search that started a minute ago — which is the whole defect this closed.
    /// `web/SPEC.md` rule 5: the reason travels with the claim.
    pub rebuild: SnapshotRebuild,
    /// When this snapshot was taken. With `rebuilt: false` it is also what makes
    /// `coverage` readable as "since this writer started"; with `rebuilt: true` the
    /// span `coverage` covers is `rebuild.through_seq` of the log plus everything
    /// this writer has committed since.
    pub as_of: Timestamp,
    /// **Occupied cells only.** An unreached cell is absent from this array; it is
    /// never a row of zeroes, which would be a measurement (`web/SPEC.md` rule 6).
    pub cells: Vec<SnapshotCell>,
}

/// What the start-up fold managed, and on how much evidence.
///
/// Every field is a count of something the log named, so a reader can check the
/// claim rather than take it: `named` is what the log asked for, `shown` is what the
/// view was given again and placed, and `missing` and `refused` are the difference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct SnapshotRebuild {
    pub state: RebuildState,
    /// Archive commits the log recorded for this spec — one per generation the
    /// archive was shown anything, including the ones it was shown nothing in,
    /// because dwell is counted in generation boundaries.
    pub generations: u64,
    /// `(unit, record)` pairs those commits named.
    pub named: u64,
    /// Of those, the ones the view was shown again and placed. `named` is
    /// `shown + refused + missing`.
    pub shown: u64,
    /// Pairs the store could not produce. Each one is a placement this view does not
    /// make: a cell resting on evidence nobody can dereference is the one thing
    /// worse than an empty cell.
    pub missing: u64,
    /// Pairs the view was shown and refused — a descriptor outside the spec's space,
    /// say. The live commit refuses the same records for the same reasons, so this is
    /// not a shortfall; it is the number that tells "shown" from "placed".
    pub refused: u64,
    /// Pairs the log carries under a *different* archive spec. A new descriptor is a
    /// new view rebuilt beside the old one (C5), so these are not replayed here —
    /// and this is what distinguishes "empty because the spec changed" from "empty
    /// because nothing has happened".
    pub under_other_spec: u64,
    /// Commits of this archive whose event data would not parse. Their boundary is
    /// kept and their records are gone, so the generations are counted and the cells
    /// they would have taken are not in this view.
    pub unreadable: u64,
    /// How far into the shard's log the fold read. `coverage` is coverage as of
    /// here, plus whatever this writer has committed since.
    pub through_seq: u64,
}

impl SnapshotRebuild {
    /// A view nothing was folded into: no log read, or a log that named no record.
    pub fn none() -> Self {
        SnapshotRebuild {
            state: RebuildState::Empty,
            generations: 0,
            named: 0,
            shown: 0,
            missing: 0,
            refused: 0,
            under_other_spec: 0,
            unreadable: 0,
            through_seq: 0,
        }
    }

    /// Whether `coverage` may be read as lifetime coverage.
    pub fn is_rebuilt(&self) -> bool {
        self.state == RebuildState::Rebuilt
    }
}

/// The three outcomes of a start-up fold, which is one more than a boolean has.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RebuildState {
    /// Every record the log named for this spec was dereferenced and shown to the
    /// view. `coverage` is this archive's lifetime coverage.
    Rebuilt,
    /// Records were folded and at least one could not be dereferenced, so at least
    /// one placement the log describes is not in this view. Rounding this up to
    /// "rebuilt" would put a coverage figure on a sheet that the log contradicts.
    Partial,
    /// The log named no record for this spec: a new population, or a log written
    /// before the archive recorded what it was shown. `under_other_spec` and the
    /// shard's own event count are what tell those two apart.
    Empty,
}

/// The event kind that records what one archive was shown in one generation.
///
/// S1's own event rather than a plug-in's, like `rl_policy_checkpoint`: C5 produces
/// `elite_replaced` for the cells that moved and has no opinion about what a service
/// needs in order to replay a commit. So this is not in
/// [`crate::plugins::FORWARDED_KINDS`] — nothing forwards it — and it is registered
/// in `crates/contracts/specs/events.md` with its indexed subject.
pub const RECORDED_KIND: &str = "archive_recorded";

/// One archive commit, as the log carries it: the replay input of one generation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Recorded {
    /// The `ArchiveSpec` id the records were applied under, and the event's indexed
    /// subject. Coverage is only comparable inside one spec, so a replay that
    /// ignored this would fold two archives into one.
    pub archive: HashId,
    /// The view's generation when the commit ran, before its boundary. A
    /// cross-check for a reader of one event; the replay counts boundaries rather
    /// than trusting the number, because a log spanning this change carries the
    /// generations of a view that was never rebuilt beside the ones of a view that
    /// is.
    pub generation: u64,
    /// In the order the commit applied them. Order decides the lineage-root order
    /// that `IslandAssignment::BySeedLineage` indexes into, so a set would rebuild a
    /// different archive.
    pub shown: Vec<Shown>,
}

/// One `(unit, record)` pair a commit applied.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Shown {
    pub unit: HashId,
    /// The `Evaluated` object the placement was decided on, by its address.
    pub record: HashId,
}

/// The bytes an `Evaluated` is stored as, and the address they are stored under.
///
/// `canon::object_bytes` and the domain-tag prefix, like every other object this
/// service writes: the prefix is part of what the id hashes, so a writer that
/// serialised the struct itself would land the record under a hash no reader looks
/// it up by.
pub fn record_bytes(record: &Evaluated) -> Result<(HashId, Vec<u8>)> {
    let value = serde_json::to_value(record).map_err(|e| {
        S1Error::internal(
            "archive.record",
            format!("a record that will not serialise: {e}"),
        )
    })?;
    let bytes = canon::object_bytes(DomainTag::Evaluation, &value)
        .map_err(|d| S1Error::internal("archive.record", d.message))?;
    let id = canon::hash(DomainTag::Evaluation, &value)
        .map_err(|d| S1Error::internal("archive.record", d.message))?;
    Ok((id, bytes))
}

/// The address an `Evaluated` is named by.
pub fn record_id(record: &Evaluated) -> Result<HashId> {
    record_bytes(record).map(|(id, _)| id)
}

/// Read one `Evaluated` back by the address an event named.
///
/// The address is verified against the bytes. A record whose content does not hash
/// to the id that named it is a refusal and never a placement: the whole point of
/// storing it is that the cell it decided can be checked again.
pub async fn read_record<B: Backend>(store: &Store<B>, address: &HashId) -> Result<Evaluated> {
    let bytes = store
        .get(Zone::Inbound, address)
        .await
        .map_err(|_| S1Error::not_found("archive_record", address.as_str()))?;
    let value = canon::parse_object(DomainTag::Evaluation, &bytes)
        .map_err(|d| S1Error::bad_request("archive.record", d.message))?;
    let record: Evaluated = serde_json::from_value(value).map_err(|e| {
        S1Error::bad_request("archive.record", format!("{address} is not a record: {e}"))
    })?;
    let recomputed = record_id(&record)?;
    if recomputed != *address {
        return Err(S1Error::bad_request(
            "archive.record",
            format!(
                "the object at {address} hashes to {recomputed}, so it is not the record \
                 that address names"
            ),
        ));
    }
    Ok(record)
}

/// The draft that records one commit, for the writer to append **after** the record
/// objects are stored.
///
/// Appended even when `shown` is empty: it is also the generation boundary, and a
/// boundary nothing recorded would make every incumbent younger than it is on the
/// next rebuild — which is hysteresis, so it would make cells challengeable that
/// are not.
pub fn recorded_draft(archive: &HashId, generation: u64, shown: Vec<Shown>) -> Result<Draft> {
    let data = serde_json::to_value(Recorded {
        archive: archive.clone(),
        generation,
        shown,
    })
    .map_err(|e| S1Error::internal("archive.recorded", e.to_string()))?;
    Ok(Draft {
        kind: RECORDED_KIND,
        // The archive, as `elite_replaced` does it: "what happened in this archive"
        // is the query both kinds exist for.
        subject: archive.clone(),
        data,
        // The records are named in the data, as the pairs they belong to. Evidence
        // is a flat list and the pairing is the thing that matters here: which
        // record decided which unit's placement.
        evidence: vec![],
    })
}

/// Every commit the log records for one archive, in log order, continued over
/// another page.
///
/// Paged like every other projection in this service. A fold over the first page
/// only would rebuild the archive's first few generations and call it the archive.
///
/// An event naming another spec is counted, not folded: C5 is explicit that a new
/// descriptor is a new view rebuilt beside the old one, so replaying one spec's
/// records into another's grid would place cells nobody decided.
pub fn fold_recorded(previous: Folded, archive: &HashId, events: &[Event]) -> Folded {
    let mut folded = previous;
    for event in events {
        folded.through_seq = folded.through_seq.max(event.seq);
        if event.kind != RECORDED_KIND {
            continue;
        }
        let Ok(recorded) = serde_json::from_value::<Recorded>(event.data.clone()) else {
            // Data that will not parse under a kind this service writes itself over a
            // hash-chained log is corruption, and the records in it are gone. **The
            // boundary is not.** The commit happened, the event's indexed subject
            // still says which archive it happened in, and dropping the event
            // outright would count every generation after it one boundary early and
            // so shift the `since` of every cell taken later. So an empty commit
            // stands in for it, and the count makes the rebuild `partial`.
            if event.subject == *archive {
                folded.commits.push(Recorded {
                    archive: archive.clone(),
                    generation: 0,
                    shown: vec![],
                });
                folded.unreadable += 1;
            }
            continue;
        };
        if recorded.archive != *archive {
            folded.under_other_spec += recorded.shown.len() as u64;
            continue;
        }
        folded.commits.push(recorded);
    }
    folded
}

/// The fold's result: the commits, and what it passed over.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Folded {
    pub commits: Vec<Recorded>,
    pub under_other_spec: u64,
    /// Events under [`RECORDED_KIND`] whose data would not parse.
    pub unreadable: u64,
    pub through_seq: u64,
}

/// The replay input: what the log named, dereferenced.
///
/// Held as maps rather than inside the per-generation lists because the same record
/// and the same Unit are shown again in every generation the member survives — on
/// the compose stack 394 members over a thousand generations, which is a third of a
/// million dereferences of a thousand distinct objects.
pub struct ReplayInput {
    /// One entry per commit, in log order; each is the `(unit, record)` pairs that
    /// commit applied, minus the ones the store could not produce.
    pub commits: Vec<Vec<(HashId, HashId)>>,
    pub units: BTreeMap<HashId, Unit>,
    pub records: BTreeMap<HashId, Evaluated>,
    /// The closures of those Units, which is what C5 computes a descriptor against.
    pub registry: InMemoryRegistry,
    pub named: u64,
    pub missing: u64,
    pub under_other_spec: u64,
    pub unreadable: u64,
    pub through_seq: u64,
}

impl ReplayInput {
    /// Whether the log named anything for this archive at all.
    pub fn is_empty(&self) -> bool {
        self.commits.is_empty()
    }
}

/// Dereference what the fold found: the `Evaluated` objects and the Unit closures a
/// replay needs.
///
/// Both halves, because `rebuild::apply` needs both: `View::register` computes the
/// descriptor from the Unit's body against its closure, and `update_fitness` runs
/// the paired dominance test against the record. A pair missing either half is
/// dropped and counted — the alternative is a cell whose evidence a reader cannot
/// fetch, and a reader who cannot fetch it cannot audit it.
///
/// A Unit that is not a member any more is still in the store (nothing is ever
/// deleted), which is why this loads closures itself rather than reusing the
/// registry `open_search` built from the surviving members: an elite that was
/// replaced ten generations ago is in the view's history and not in the population.
/// Dereference everything the fold named, so the view can be shown it again.
///
/// **`progress` is how the start-up says it is making any.** This is the long part
/// of a boot — a store read per pair, and a shard of a thousand archive commits
/// names hundreds of thousands of them — and S1 now serves while it runs, so the
/// count has to be observable from outside this function. It is incremented per pair
/// *attempted*: a pair the store cannot produce is progress too, and the shortfall
/// is `ReplayInput::missing`, which is reported on its own.
pub async fn replay_input<B: Backend>(
    store: &Store<B>,
    folded: Folded,
    progress: &AtomicU64,
) -> ReplayInput {
    let mut input = ReplayInput {
        commits: Vec::with_capacity(folded.commits.len()),
        units: BTreeMap::new(),
        records: BTreeMap::new(),
        registry: InMemoryRegistry::new(),
        named: 0,
        missing: 0,
        under_other_spec: folded.under_other_spec,
        unreadable: folded.unreadable,
        through_seq: folded.through_seq,
    };
    // Addresses already tried and failed, so one absent object is one store read and
    // not one per generation it is named in. Named apart from `Folded::unreadable`,
    // which is about an event's data rather than an object's absence.
    let mut unresolvable: BTreeSet<HashId> = BTreeSet::new();
    for commit in &folded.commits {
        let mut shown = Vec::with_capacity(commit.shown.len());
        for pair in &commit.shown {
            input.named += 1;
            progress.fetch_add(1, Ordering::Relaxed);
            if unresolvable.contains(&pair.record) || unresolvable.contains(&pair.unit) {
                input.missing += 1;
                continue;
            }
            if !input.records.contains_key(&pair.record) {
                match read_record(store, &pair.record).await {
                    Ok(record) => {
                        input.records.insert(pair.record.clone(), record);
                    }
                    Err(error) => {
                        eprintln!(
                            "s1: the archive record {} is not readable, so the cell it \
                             decided is not rebuilt: {error}",
                            pair.record
                        );
                        unresolvable.insert(pair.record.clone());
                        input.missing += 1;
                        continue;
                    }
                }
            }
            if !input.units.contains_key(&pair.unit) {
                match crate::closure::load(store, &pair.unit).await {
                    Ok(loaded) => {
                        for id in &loaded.visited {
                            if let Some(unit) = Resolver::unit(&loaded.registry, id) {
                                let _ = input.registry.put_unit(unit.clone());
                            } else if let Some(primitive) =
                                Resolver::primitive(&loaded.registry, id)
                            {
                                let _ = input.registry.put(primitive.clone());
                            }
                        }
                        input.units.insert(pair.unit.clone(), loaded.root);
                    }
                    Err(error) => {
                        eprintln!(
                            "s1: the Unit {} held a cell and its closure is not readable, \
                             so the cell is not rebuilt: {error}",
                            pair.unit
                        );
                        unresolvable.insert(pair.unit.clone());
                        input.missing += 1;
                        continue;
                    }
                }
            }
            shown.push((pair.unit.clone(), pair.record.clone()));
        }
        input.commits.push(shown);
    }
    input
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
/// **`rebuild` is the writer's, not this function's.** It is established once, by
/// the start-up fold, and carried on every snapshot after it: a reader cannot work
/// out from a view whether the view was folded from a log or filled by this process,
/// and a snapshot that guessed would be guessing about exactly the figure it is
/// serving. `rebuilt` is `rebuild.is_rebuilt()` and nothing else, so the two can
/// never disagree.
pub fn snapshot(
    view: &View,
    metric: &MetricRef,
    as_of: Timestamp,
    rebuild: SnapshotRebuild,
) -> SearchSnapshot {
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
        rebuilt: rebuild.is_rebuilt(),
        rebuild,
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
    use agent_contracts::trace_event::Actor;
    use agent_contracts::types::EventId;

    use super::*;

    fn memory_store() -> Store<agent_store::backend::memory::MemoryBackend> {
        Store::new(
            agent_store::backend::memory::MemoryBackend::new(),
            agent_store::Identity::inbound("s1-archive-unit-test"),
        )
    }

    fn event(kind: &str, seq: u64, subject: &HashId, data: serde_json::Value) -> Event {
        Event {
            id: EventId {
                shard: "pop-1-0".to_owned(),
                seq,
            },
            shard: "pop-1-0".to_owned(),
            seq,
            prev: HashId::from_sha256([0; 32]),
            ts: 0,
            actor: Actor::System("s1".to_owned()),
            kind: kind.to_owned(),
            subject: subject.clone(),
            data,
            evidence: vec![],
        }
    }

    /// The record goes in under the hash of its own bytes and comes back verified
    /// against that address. Both halves matter: the address is what an
    /// `archive_recorded` event names, and a cell decided on bytes that do not hash
    /// to the name in the log is a cell nobody can check.
    #[tokio::test]
    async fn a_record_round_trips_under_the_address_the_log_names() {
        let filled = crate::tests_support::filled_archive();
        let unit = filled
            .view
            .occupied()
            .into_iter()
            .next()
            .and_then(|cell| filled.view.cell_state(cell))
            .and_then(|state| state.elite.clone())
            .expect("a cell with an elite");
        let record = filled.view.record(&unit).expect("an elite was measured");

        let store = memory_store();
        let (id, bytes) = record_bytes(record).expect("hashable");
        store
            .put_verified(Zone::Inbound, &id, &bytes)
            .await
            .expect("the bytes hash to the address");
        let back = read_record(&store, &id).await.expect("it dereferences");
        assert_eq!(
            &back, record,
            "the dominance test is paired, so the samples have to survive the round \
             trip: a record read back as summary statistics could not decide the \
             cell again"
        );

        // An address the store does not hold is a refusal, not an empty record.
        let absent = HashId::from_sha256([0x5a; 32]);
        assert!(read_record(&store, &absent).await.is_err());
    }

    /// The fold is per `ArchiveSpec`. C5 is explicit that a new descriptor is a new
    /// view rebuilt beside the old one, so a record under another spec is counted
    /// and not folded — which is also what tells "empty because the spec changed"
    /// from "empty because nothing has happened".
    #[test]
    fn the_fold_keeps_one_specs_records_and_counts_the_others() {
        let mine = HashId::from_sha256([1; 32]);
        let other = HashId::from_sha256([2; 32]);
        let shown = vec![Shown {
            unit: HashId::from_sha256([3; 32]),
            record: HashId::from_sha256([4; 32]),
        }];
        let events = vec![
            event("committed", 1, &mine, serde_json::json!({})),
            event(
                RECORDED_KIND,
                2,
                &mine,
                serde_json::to_value(Recorded {
                    archive: mine.clone(),
                    generation: 0,
                    shown: shown.clone(),
                })
                .unwrap(),
            ),
            event(
                RECORDED_KIND,
                3,
                &other,
                serde_json::to_value(Recorded {
                    archive: other.clone(),
                    generation: 0,
                    shown,
                })
                .unwrap(),
            ),
            event(RECORDED_KIND, 4, &mine, serde_json::json!({"not": "one"})),
        ];
        let folded = fold_recorded(Folded::default(), &mine, &events);
        assert_eq!(folded.under_other_spec, 1);
        assert_eq!(folded.unreadable, 1);
        assert_eq!(
            folded.commits.len(),
            2,
            "the unreadable one keeps its boundary and loses its records: dropping \
             it would count every later generation one boundary early and shift \
             the `since` of every cell taken after it"
        );
        assert!(
            folded.commits[1].shown.is_empty(),
            "and it stands in as a commit that was shown nothing"
        );
        assert_eq!(
            folded.through_seq, 4,
            "how far the fold read, so coverage is readable as coverage as of here"
        );

        // Continued over another page, because the log is read in pages and a fold
        // over the first would rebuild an archive's first generations and call it
        // the archive.
        let more = fold_recorded(folded, &mine, &[]);
        assert_eq!(more.commits.len(), 2);
    }

    /// The subject is the archive, and the kind is one the store knows how to index.
    /// A kind the registry does not carry would be appended and never queryable.
    #[test]
    fn a_recorded_commit_is_filed_under_the_archive_it_happened_in() {
        let archive = HashId::from_sha256([1; 32]);
        let draft = recorded_draft(&archive, 7, vec![]).expect("a draft");
        assert_eq!(draft.kind, RECORDED_KIND);
        assert_eq!(draft.subject, archive);
        assert_eq!(draft.data["generation"], 7);
        assert_eq!(
            agent_contracts::store::indexed_field(RECORDED_KIND),
            Some("archive"),
            "the same field `elite_replaced` declares: \"what happened in this \
             archive\" is the query both kinds exist for"
        );
    }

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
