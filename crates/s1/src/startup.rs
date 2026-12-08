//! What this node's start-up is still doing, while it is doing it.
//!
//! **Why this exists at all: the port opens before the folds finish.** S1 binds and
//! serves as soon as the store is open and the dashboard projections are folded, and
//! then goes on building the search — the environment, the population's closure, the
//! archive replay, the promotion queue. The archive replay is the expensive one: it
//! dereferences every `(unit, record)` pair the log named, and on a shard of a
//! thousand archive commits that is hundreds of thousands of store reads. It used to
//! run *before* the bind, which meant the management interface answered nothing at
//! all — not a refusal, an empty TCP reply — for as long as the fold took, and the
//! one thing an operator could have read was the explanation of what it was waiting
//! for.
//!
//! Serving earlier buys that explanation and owes a different one: for the length of
//! the fold the read models the search feeds are legitimately empty, and an empty
//! archive, an empty promotion queue and a `running: null` campaign are each the
//! same sentence as the states that mean something else entirely. `web/SPEC.md`
//! rule 6 — absent, with its reason, never zero. So the phase is published, every
//! route whose answer depends on a fold that has not run says which phase it is
//! waiting on, and the one thing none of them do is round a part-built projection up
//! to a finished one.
//!
//! `Service::startup` is `None` once the start-up is over, because the absence of
//! this object is the claim that nothing is pending — a `Phase::Ready` variant would
//! be a second way to say the same thing and a third state for every reader to
//! handle.

use serde::Serialize;

/// The phase of a start-up, in the order they run.
///
/// Named by the fold they are running rather than by a step number: the sentence a
/// reader needs is "the archive is being folded out of the log", and a counter would
/// make that a lookup. Each one is published when it begins, so the phase on the
/// wire is the phase in progress and never the one just finished.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    /// The environment, the population's own log and the closure of the members
    /// that fold leaves standing. Everything the search resolves a step against.
    OpeningSearch,
    /// The archive replay's first half: the fold of `archive_recorded` over the
    /// shard's log, and then a store read per pair those commits named.
    FoldingArchive,
    /// The archive replay's second half: showing those records to the view, through
    /// the same `rebuild::apply` a live commit uses.
    ///
    /// A phase of its own and not a detail of the one above, because the two are
    /// bounded by different things and neither is a fraction of the other — the
    /// first is store reads and the second is arithmetic over what they produced.
    /// Folded into one figure, the count would sit at "done" for the whole of the
    /// second, which is the longest single stretch of a boot and exactly the stretch
    /// a reader is asking about.
    ReplayingArchive,
    /// The promotion queue, rebuilt from the log against the registry the search
    /// just built.
    RebuildingPromotions,
}

impl Phase {
    /// Which routes this phase has not finished answering for.
    ///
    /// Said as the route paths rather than as read-model names, because the reader
    /// of this is looking at one of those routes wondering why it is empty.
    pub fn waiting(&self) -> &'static [&'static str] {
        match self {
            Phase::OpeningSearch => &["/archive", "/promotions", "/campaigns"],
            Phase::FoldingArchive | Phase::ReplayingArchive => &["/archive"],
            Phase::RebuildingPromotions => &["/promotions"],
        }
    }
}

/// How far a start-up has got, published while it is still running.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Startup {
    pub phase: Phase,
    /// The `(unit, record)` pairs *this phase* has to get through, once that is
    /// known. `None` before the fold over the log finishes and in every other
    /// phase: a total guessed from the event count would make the fraction below a
    /// fraction of a fiction.
    ///
    /// **Per phase, and the two archive phases do not share it.** `FoldingArchive`
    /// has to dereference every pair the log named; `ReplayingArchive` applies only
    /// the pairs that dereferenced, so its total is the first phase's minus whatever
    /// the store could not produce. Carrying the first number into the second would
    /// make the fraction stop short of its own denominator by exactly the shortfall
    /// — which is a real number, reported as `rebuild.missing`, and not a reason for
    /// a progress bar to never finish.
    pub archive_named: Option<u64>,
    /// Of those, how many the replay has tried to dereference so far. Compared
    /// against `archive_named` this is the only progress figure in the start-up that
    /// a reader can check, which is why it is a count of attempts rather than of
    /// successes — a pair the store cannot produce is progress too, and the
    /// shortfall is reported separately by `rebuild.missing`.
    pub archive_resolved: Option<u64>,
}

impl Startup {
    /// The phase, with no progress to report yet.
    pub fn at(phase: Phase) -> Startup {
        Startup {
            phase,
            archive_named: None,
            archive_resolved: None,
        }
    }

    /// One sentence for a refusal's `detail` and for a banner.
    ///
    /// It names the phase, what it is waiting on, and — where there is one — the
    /// progress, because "still starting" with no number behind it is the sentence
    /// that made the original symptom unreadable.
    pub fn sentence(&self) -> String {
        let what = match self.phase {
            Phase::OpeningSearch => {
                "this node is still starting: the search is being opened — the \
                 environment, the population's log and the closure of its members"
            }
            Phase::FoldingArchive => {
                "this node is still starting: the archive is being folded back out of \
                 the shard's log, which is a store read per record the log named"
            }
            Phase::ReplayingArchive => {
                "this node is still starting: the records that fold read are being \
                 shown to the archive, one placement at a time"
            }
            Phase::RebuildingPromotions => {
                "this node is still starting: the promotion queue is being rebuilt \
                 from the log"
            }
        };
        match (self.archive_named, self.archive_resolved) {
            (Some(named), Some(resolved)) => format!(
                "{what} ({resolved} of {named} record(s) read). It resolves on its own; \
                 nothing here is a fault."
            ),
            _ => format!("{what}. It resolves on its own; nothing here is a fault."),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sentence carries the progress when there is progress to carry, because a
    /// fold that takes minutes and reports no number is the symptom this phase was
    /// added to explain.
    #[test]
    fn the_archive_phase_says_how_far_it_has_read() {
        let bare = Startup::at(Phase::FoldingArchive);
        assert!(!bare.sentence().contains("record(s) read"));
        let going = Startup {
            phase: Phase::FoldingArchive,
            archive_named: Some(392_118),
            archive_resolved: Some(12_431),
        };
        let said = going.sentence();
        assert!(said.contains("12431 of 392118 record(s) read"), "{said}");
    }

    /// The second half of the replay carries the same denominator and its own
    /// sentence: a figure that sat at `named of named` for the whole of it would be
    /// "done" printed over the longest stretch of a boot.
    #[test]
    fn the_replay_half_has_its_own_sentence_over_the_same_total() {
        let going = Startup {
            phase: Phase::ReplayingArchive,
            archive_named: Some(519_937),
            archive_resolved: Some(140_002),
        };
        let said = going.sentence();
        assert!(said.contains("shown to the archive"), "{said}");
        assert!(said.contains("140002 of 519937 record(s) read"), "{said}");
        assert!(
            !said.contains("store read per record"),
            "that is the other half: {said}"
        );
    }

    /// Each phase names the routes it has not finished answering for, so a reader
    /// looking at an empty panel is told whether this phase is the reason.
    #[test]
    fn a_phase_names_the_routes_it_is_still_answering_for() {
        assert!(Phase::OpeningSearch.waiting().contains(&"/campaigns"));
        assert!(Phase::FoldingArchive.waiting().contains(&"/archive"));
        assert!(!Phase::FoldingArchive.waiting().contains(&"/campaigns"));
    }
}
