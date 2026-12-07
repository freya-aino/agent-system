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
///
/// Registered in `crates/contracts/specs/events.md`, in `store::indexed_field` (on
/// `campaign`) and in `contracts::events` as `RlPolicyCheckpoint`. It is **not** in
/// `obs::feed::AUDIT_KINDS`, and that is a decision rather than an omission: that
/// list is a deployed Unit's audit trail, and the configuration changes it names are
/// admin acts deciding what a deployment serves — issuing an allocation policy,
/// handing a change class to automatic incorporation. A checkpoint is neither. It is
/// written by the writer loop as a consequence of a slice running, one per
/// `meta_optimizer_step`, and no deployed Unit serves anything differently because
/// of it; putting it in the list would put a per-slice stream into every Unit's
/// history and make the one admin act in it harder to find.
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
    let Some((_, checkpoint)) = current(log, shard).await? else {
        return Ok(None);
    };
    let learned = Learned::restore(checkpoint, features).map_err(|e| meta("policy", e))?;
    Ok(Some(learned))
}

/// The checkpoint the log names, fetched and verified, with the id that named it.
///
/// The paged fold [`restore`] used to do inline, shared with the read route so that
/// "which checkpoint is current" has **one** definition. Two paged folds over the
/// same kind would be two answers a page boundary could separate.
///
/// `Ok(None)` is the log naming no checkpoint. Everything else is an error, because
/// the alternatives are all a policy presented as something it is not: bytes that do
/// not parse, a policy that fails `Checkpoint::validate`, or bytes that re-encode to
/// a hash other than the one the log named ([`load`]).
pub async fn current<B: Backend + 'static>(
    log: &StoreLog<B>,
    shard: &ShardId,
) -> Result<Option<(HashId, Checkpoint)>> {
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
    Ok(Some((id, checkpoint)))
}

/// What `Route::Rl` serves: the policy this shard's log names, and whether this node
/// is running under it.
///
/// **The two refusals stay visible rather than being smoothed into one answer.**
///
/// * **No checkpoint is `checkpoint: null`**, never a zeroed policy. A campaign
///   naming `rl` is refused for want of a trained policy, and that refusal is only
///   honest if nothing anywhere substitutes a fresh uniform one — including a route
///   that would rather serve a row of zeroes than an absence (`web/SPEC.md`
///   rule 6).
/// * **A checkpoint that does not verify is an error**, not an absence: [`current`]
///   returns the failure and the handler turns it into the refusal body. A log that
///   names a policy whose bytes are not that policy is a broken deployment, and
///   serving it as "no policy yet" would hide it behind a state that resolves on
///   its own.
///
/// **`restored` is separate from `checkpoint`, and it is false.** A checkpoint in
/// the log is not a policy this node is choosing under: `rl::restore` has no caller
/// in `crates/s1/src`, so `campaign::method_for` is always handed `None` and a
/// campaign naming `rl` is refused at start-up. One field for "the log holds a
/// trained policy" and one for "this node runs under it" is what stops a reader
/// inferring the second from the first.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct PolicyState {
    pub shard: ShardId,
    /// When this read was taken. The state is a fold of the log, so it is only ever
    /// as of a moment.
    pub as_of: agent_contracts::types::Timestamp,
    /// The checkpoint the log's last `rl_policy_checkpoint` names, verified against
    /// the id that named it. `None` is the log naming none.
    pub checkpoint: Option<PolicySummary>,
    /// Why `checkpoint` is absent, where it is.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint_absent: Option<&'static str>,
    /// Whether this node is running under a restored policy.
    pub restored: bool,
    /// Why not, where it is not. [`crate::campaign::NO_POLICY`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub restored_absent: Option<&'static str>,
}

/// One checkpoint as a reader needs it: the counters, never the weights.
///
/// The weights are a table that grows with the states the policy has visited, and
/// the question a dashboard asks is whether the policy has earned the right to
/// replace the bandit — which is `campaigns_won` of `campaigns` and
/// `slices_advancing` of `slices`, each figure beside the count it is out of.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct PolicySummary {
    /// The object's hash, which is the id the log named it by and the address its
    /// bytes were fetched from and re-derived against.
    pub id: HashId,
    pub version: u32,
    /// The operator set these weights are a claim about. A policy trained against
    /// another one is not this one.
    pub operator_version: String,
    pub arms: Vec<String>,
    /// How many states the policy has visited, which is how large the table is. The
    /// table itself is the object, not this.
    pub states: usize,
    pub learning_rate: f64,
    pub slices: u64,
    pub slices_advancing: u64,
    pub campaigns: usize,
    pub campaigns_won: usize,
    /// Whether the policy has earned the right to replace the bandit, measured by
    /// `Policy::adopted` rather than assumed.
    pub adopted: bool,
}

/// The checkpoint the log names is absent, and that is an answer rather than a
/// failure: a population that has never run an `rl` campaign has trained nothing.
const NO_CHECKPOINT: &str = "this shard's log names no `rl_policy_checkpoint`: nothing has \
                             trained a policy here, which is why a campaign naming `rl` is \
                             refused rather than run under a uniform one";

/// Read the policy state for one shard.
pub async fn state<B: Backend + 'static>(
    log: &StoreLog<B>,
    shard: &ShardId,
    as_of: agent_contracts::types::Timestamp,
) -> Result<PolicyState> {
    let checkpoint = current(log, shard).await?.map(|(id, checkpoint)| {
        let policy = &checkpoint.policy;
        PolicySummary {
            id,
            version: checkpoint.version,
            operator_version: checkpoint.operator_version.clone(),
            arms: policy.operators.clone(),
            states: policy.visited(),
            learning_rate: policy.learning_rate,
            slices: checkpoint.slices,
            slices_advancing: checkpoint.wins,
            campaigns: policy.campaigns,
            campaigns_won: policy.wins,
            adopted: policy.adopted(),
        }
    });
    Ok(PolicyState {
        shard: shard.clone(),
        as_of,
        checkpoint_absent: checkpoint.is_none().then_some(NO_CHECKPOINT),
        checkpoint,
        // Said rather than derived from the checkpoint: `rl::restore` has no caller,
        // so a checkpoint in the log is never a policy this node is choosing under.
        restored: false,
        restored_absent: Some(crate::campaign::NO_POLICY),
    })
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

    /// The kind this file emits is registered where every other kind is registered.
    ///
    /// It was emitted and registered nowhere: not in
    /// `crates/contracts/specs/events.md`, not in `store::indexed_field`, so
    /// `is_known_kind` was false for it and `EventFilter.data` could not name a
    /// field of it. Found while reading the registry for another kind. The three
    /// assertions are the three places a kind has to be, and the last one is what
    /// makes the index entry worth having: the indexed field must be a field the
    /// emitter actually writes.
    #[test]
    fn the_kind_this_emits_is_registered_with_an_indexed_field_the_draft_carries() {
        assert!(agent_contracts::store::is_known_kind(CHECKPOINT_KIND));
        let field = agent_contracts::store::indexed_field(CHECKPOINT_KIND)
            .expect("the kind declares an indexed field");
        assert_eq!(field, "campaign");

        let policy = agent_meta_optimizer::rl::Policy::new(
            vec!["prompt_edit".to_owned(), "model_swap".to_owned()],
            0.2,
        )
        .expect("a policy");
        let learned = Learned::new(policy, Features::of(4, 2, false, 0.3));
        let campaign = HashId::from_sha256([0x5a; 32]);
        let draft = checkpoint_draft(&campaign, &learned.checkpoint()).expect("the draft");
        assert_eq!(draft.kind, CHECKPOINT_KIND);
        assert_eq!(
            draft.data.get(field).and_then(|v| v.as_str()),
            Some(campaign.as_str()),
            "the indexed field has to be a field the emitter writes"
        );
        // And the data is the registered shape, so a reader of the feed parses it
        // rather than guessing at it.
        let typed: agent_contracts::events::RlPolicyCheckpoint =
            serde_json::from_value(draft.data.clone()).expect("the registered shape");
        assert_eq!(typed.campaign, campaign);
        assert_eq!(typed.arms, ["prompt_edit", "model_swap"]);
        assert!(!typed.adopted, "an untrained policy has adopted nothing");
    }
}
