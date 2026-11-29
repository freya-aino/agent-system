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
use agent_contracts::archive::ArchiveSpec;
use agent_contracts::store::Zone;
use agent_contracts::types::HashId;
use agent_core::canon::{self, DomainTag};
use agent_obs::sink::Draft;
use agent_store::Store;
use agent_store::backend::Backend;

use crate::config::ArchiveConfig;
use crate::error::{Result, S1Error};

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
