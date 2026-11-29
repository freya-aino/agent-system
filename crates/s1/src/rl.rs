//! The RL policy's durable form: the checkpoint object, and the fold that finds it.
//!
//! C7's `rl::Learned` learns from every slice's `pareto_advance`, and until this
//! existed that learning lived only in `Loops` — so a restart forgot it, and a
//! deployment that had paid for a hundred campaigns' worth of evidence started the
//! next one uniform. Persisting it is a store write nothing did.
//!
//! **The log says which, the store holds what.** The weights go in as a
//! content-addressed object ([`agent_meta_optimizer::rl::Checkpoint`]) and the
//! event names it by hash — the shape the rest of this service uses for everything
//! a loop mints. The reason it is both and not either:
//!
//! * **Not the event alone.** The weights are a table that grows with the states a
//!   policy has visited, and an event is immutable: inlining them would make the
//!   log carry every intermediate copy of the table, and would make "the current
//!   policy" a value a reader has to reconstruct by replaying arithmetic rather
//!   than a hash it can fetch and verify.
//! * **Not the object alone.** An object store has no order and no fence. *Which*
//!   checkpoint is current is a decision, and a decision is an event — appended by
//!   the lease holder, under the shard's epoch, like every other decision. Two
//!   nodes that read one hash out of the log are holding one policy.
//!
//! So a restart is a fold: read the shard's log, keep the last checkpoint it names,
//! fetch those bytes, verify and validate them. Nothing is read from config and
//! nothing is carried in memory.
//!
//! **Absent and corrupt are both refusals.** A campaign naming `rl` without a
//! trained policy is refused rather than quietly running the bandit
//! (`campaign::method_for`), and that refusal is only honest if loading cannot
//! silently substitute a fresh uniform policy for the trained one. So a log that
//! names no checkpoint restores `None` — which `method_for` then refuses — and a
//! checkpoint whose bytes do not parse, do not validate or do not hash to the id
//! that named them is an error, never a zeroed policy.

use agent_contracts::store::Zone;
use agent_contracts::trace_event::Event;
use agent_contracts::types::{HashId, ShardId};
use agent_meta_optimizer::rl::{Checkpoint, Features, Learned};
use agent_obs::sink::Draft;
use agent_store::Store;
use agent_store::backend::Backend;

use crate::error::{Result, S1Error};
use crate::storelog::{READ_PAGE, StoreLog};
use crate::writer::Log;

/// The event kind that names a checkpoint. The subject **is** the checkpoint
/// object's hash, so "which policy is current" is a read of the log's last one.
pub const CHECKPOINT_KIND: &str = "rl_policy_checkpoint";

/// The last checkpoint the log names, continued over another page.
///
/// Paged like every other projection in this service: a fold over the first page
/// only would restore whichever policy happened to be checkpointed early in the
/// shard's history, which is worse than restoring none.
pub fn fold_checkpoint(previous: Option<HashId>, events: &[Event]) -> Option<HashId> {
    events
        .iter()
        .filter(|event| event.kind == CHECKPOINT_KIND)
        .map(|event| event.subject.clone())
        .next_back()
        .or(previous)
}

/// The same fold over a whole log read.
pub fn replay_checkpoint(events: &[Event]) -> Option<HashId> {
    fold_checkpoint(None, events)
}

/// The event that names a checkpoint, for the writer to append **after** the object
/// is stored.
///
/// The numbers in the data are a summary for a reader of the feed — the policy
/// itself is the object, and this is how a dashboard answers "has the policy earned
/// the right to replace the bandit" without fetching the weights.
pub fn checkpoint_draft(campaign: &HashId, checkpoint: &Checkpoint) -> Result<Draft> {
    let id = checkpoint.id().map_err(|e| meta("checkpoint", e))?;
    Ok(Draft {
        kind: CHECKPOINT_KIND,
        subject: id,
        data: serde_json::json!({
            "campaign": campaign,
            "operator_version": checkpoint.operator_version,
            "arms": checkpoint.policy.operators,
            "states": checkpoint.policy.visited(),
            "slices": checkpoint.slices,
            "slices_advancing": checkpoint.wins,
            "campaigns": checkpoint.policy.campaigns,
            "campaigns_won": checkpoint.policy.wins,
            "adopted": checkpoint.policy.adopted(),
        }),
        // The campaign id is not an object in the store, so it travels in the data
        // rather than as evidence: evidence is a list of objects a reader can
        // fetch, and naming one that is not there would be a dangling reference.
        evidence: vec![],
    })
}

/// Store a checkpoint's bytes, returning the id the event will name.
///
/// `put_verified` and `canon::object_bytes`, like every other object this service
/// writes: the stored bytes carry the domain-tag prefix because the prefix is part
/// of what the id hashes, and a writer that serialised the struct itself would land
/// the policy under a hash no reader looks it up by.
pub async fn put<B: Backend>(store: &Store<B>, checkpoint: &Checkpoint) -> Result<HashId> {
    let bytes = checkpoint
        .object_bytes()
        .map_err(|e| meta("checkpoint", e))?;
    let id = checkpoint.id().map_err(|e| meta("checkpoint", e))?;
    store
        .put_verified(Zone::Inbound, &id, &bytes)
        .await
        .map_err(|e| S1Error::internal("store", e.to_string()))?;
    Ok(id)
}

/// Load one checkpoint by the hash an event named.
///
/// Every failure here is a refusal: the policy a campaign was told to run under is
/// not available, and the alternative — a uniform policy under the name of a
/// trained one — would report results under a method that did not produce them.
pub async fn load<B: Backend>(store: &Store<B>, id: &HashId) -> Result<Checkpoint> {
    let bytes = store
        .get(Zone::Inbound, id)
        .await
        .map_err(|e| S1Error::internal("store", format!("checkpoint {id}: {e}")))?;
    let checkpoint = Checkpoint::from_object_bytes(&bytes).map_err(|e| meta("checkpoint", e))?;
    // The id is the address the bytes were fetched from; re-deriving it is what
    // catches bytes that parse as a checkpoint and are not the one the log named.
    let actual = checkpoint.id().map_err(|e| meta("checkpoint", e))?;
    if &actual != id {
        return Err(S1Error::bad_request(
            "checkpoint",
            format!("the object at {id} re-encodes as {actual}"),
        ));
    }
    Ok(checkpoint)
}

/// The policy a restart resumes with: folded from the log, loaded from the store.
///
/// `None` means the log names no checkpoint — which is the honest answer for a
/// population that has never trained one, and is what makes a campaign naming `rl`
/// refuse rather than start from zero.
pub async fn restore<B: Backend + 'static>(
    log: &StoreLog<B>,
    shard: &ShardId,
    features: Features,
) -> Result<Option<Learned>> {
    let mut named: Option<HashId> = None;
    let mut from = 0u64;
    loop {
        let page = log.read(shard, from, READ_PAGE).await?;
        if page.is_empty() {
            break;
        }
        from += page.len() as u64;
        named = fold_checkpoint(named, &page);
        if page.len() < READ_PAGE {
            break;
        }
    }
    let Some(id) = named else {
        return Ok(None);
    };
    let checkpoint = load(log.store(), &id).await?;
    let learned = Learned::restore(checkpoint, features).map_err(|e| meta("policy", e))?;
    Ok(Some(learned))
}

fn meta(what: &str, error: agent_meta_optimizer::MetaError) -> S1Error {
    S1Error::bad_request(what, error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_contracts::trace_event::Actor;

    fn event(kind: &str, byte: u8, seq: u64) -> Event {
        Event {
            id: agent_contracts::types::EventId {
                shard: "pop-1-0".to_owned(),
                seq,
            },
            shard: "pop-1-0".to_owned(),
            seq,
            prev: HashId::from_sha256([0; 32]),
            ts: 0,
            actor: Actor::System("s1".to_owned()),
            kind: kind.to_owned(),
            subject: HashId::from_sha256([byte; 32]),
            data: serde_json::Value::Null,
            evidence: vec![],
        }
    }

    /// The last checkpoint wins, and a page with none leaves the answer alone — the
    /// fold has to survive being handed the log a page at a time.
    #[test]
    fn the_fold_keeps_the_last_checkpoint_the_log_names() {
        assert_eq!(replay_checkpoint(&[]), None, "an empty log names none");
        assert_eq!(
            replay_checkpoint(&[event("committed", 1, 0)]),
            None,
            "and a log of other kinds names none"
        );
        let first = fold_checkpoint(
            None,
            &[event(CHECKPOINT_KIND, 2, 0), event("committed", 1, 1)],
        );
        assert_eq!(first, Some(HashId::from_sha256([2; 32])));
        // A later page that checkpoints again replaces it; one that does not keeps
        // it rather than forgetting it.
        let second = fold_checkpoint(first.clone(), &[event("committed", 3, 2)]);
        assert_eq!(second, first);
        let third = fold_checkpoint(second, &[event(CHECKPOINT_KIND, 4, 3)]);
        assert_eq!(third, Some(HashId::from_sha256([4; 32])));
    }
}
