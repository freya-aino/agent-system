//! The campaign a population runs under: C7's record, built from what a deployment
//! declared and from what the search already pins.
//!
//! `plugins::MetaOptimizer` is implemented in [`crate::loops`]; this is the half
//! that turns a config section into the [`Campaign`] C7 consumes, and it exists so
//! that the numbers a campaign is accounted and compared on are **derived from the
//! search they run inside** rather than written down twice:
//!
//! * the **price table** is the search's own, because a campaign is the unit of
//!   comparison and C3 refuses a comparison spanning two tables — a campaign free
//!   to name a different one could make a cheaper model look like a win;
//! * the **optimizer template** is the search's `config_ref`, which *is* the L4
//!   Unit this population runs under: a second hash here would mean the campaign
//!   configured an algorithm the population does not run;
//! * the **populations** are this node's one population, because a campaign
//!   spanning several needs each one's shard writer, and one writer holds one
//!   fence;
//! * the **seeds** are the search's.
//!
//! What a deployment does have to say is the goal, the Meta-Optimizer Unit, the
//! method, and what the campaign may spend.

use std::collections::BTreeMap;

use agent_contracts::campaign::{BaselineRun, Campaign, HardStop, MethodRef, Plateau, StopPolicy};
use agent_contracts::events::{CampaignStarted, CampaignStopped, StopReason};
use agent_contracts::trace_event::Event;
use agent_contracts::types::{Budget, HashId, Population, ShardId, Timestamp};
use serde_json::Value;

use crate::config::{CampaignConfig, SearchConfig};
use crate::error::{Result, S1Error};

/// Build the campaign this population runs under.
pub fn of(
    search: &SearchConfig,
    config: &CampaignConfig,
    shard: &ShardId,
    level: u8,
) -> Result<Campaign> {
    // A campaign with no budget is not an unbounded campaign, it is an
    // unaccountable one: C7's affordability check treats a zero limit as "no
    // limit", so a slice would always be affordable and the hard stop that exists
    // to hold when the value model is wrong about itself would never fire.
    if !config.budget_cost.is_finite() || config.budget_cost <= 0.0 {
        return Err(S1Error::config(
            "search.campaign.budget_cost",
            "a campaign is the unit of accounting, so it needs a budget it can spend; \
             zero reads as no limit and the hard stop would never fire",
        ));
    }
    let budget = Budget {
        tokens: 0,
        cost: config.budget_cost,
        wall_ms: 0,
        runs: 0,
    };
    Ok(Campaign {
        id: config.id.clone(),
        goal: config.goal.clone(),
        meta_optimizer: config.meta_optimizer.clone(),
        optimizer_template: search.config_ref.clone(),
        populations: vec![Population {
            id: search.population.clone(),
            kind: "agent".to_owned(),
            level,
            shard: shard.clone(),
        }],
        budget,
        price_table: search.price_table.clone(),
        seeds: search.seeds.clone(),
        // No datasets: a campaign's datasets are C5's minimal-IO ones, and C5
        // builds none yet (`ServiceEvaluator::evaluate_node` returns `None` for
        // every Node for the same reason). Naming one that is not built would be a
        // dangling reference in a `campaign_started` event.
        datasets: vec![],
        method: config.method.clone(),
        stop: StopPolicy {
            plateau: Plateau {
                // C7's own defaults, named rather than silently absent: a campaign
                // with no plateau test would only ever stop on its budget.
                ..StopPolicy::default().plateau
            },
            confirm_with_real_eval: true,
            hard: HardStop {
                // The backstop is the campaign's own budget: the plateau test is
                // the normal exit, and this holds even when the value model is
                // wrong about itself.
                budget,
                max_generations: config.max_generations,
                max_wall_ms: None,
            },
        },
    })
}

// ---------------------------------------------------------------------------
// The fold: what this shard's log says about the campaigns it has run.
// ---------------------------------------------------------------------------

/// Why this node holds no trained policy.
///
/// A sentence rather than a bare absence, because "no policy" and "a policy nothing
/// looked for" are different claims to a reader. `crate::rl::restore` has no caller
/// in `crates/s1/src` — only the doc comments in [`crate::loops`] point at it — so
/// `campaign::method_for` is always handed `None` and a campaign naming `rl` is
/// refused at start-up. A reader must therefore not read `method: "mcmc"` beside an
/// absent policy as a method this deployment chose over `rl`.
pub const NO_POLICY: &str = "this node restored no trained policy: `rl::restore` has no caller \
                             in the binary, so a campaign naming `rl` is refused at start-up \
                             rather than run under a uniform policy";

/// The campaign this node's writer is driving, as a value a read handler may hold.
///
/// **Published by the writer tick**, like [`crate::archive::SearchSnapshot`] and
/// [`crate::loops::SearchStatus`] and for the same reason: the [`Campaign`] and the
/// policy it runs under live inside `Loops`, which lives inside the writer's task.
/// `Service::handle` is synchronous, and a read that locked that task's state would
/// contend with the campaign step for the lock a slice needs.
///
/// This is the **running** campaign and not the campaign's history: the history is
/// [`Ledger`], which is a fold of the log and survives a restart. `None` where
/// `[search.campaign]` declares nothing, which the route says rather than serving an
/// empty campaign.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Running {
    pub id: HashId,
    /// What a deployment declared it for. **Not in the log**: C7's
    /// `campaign_started` carries the method, the budget and the stop policy and has
    /// no field for the goal, so this is the one fact on this route that only the
    /// running campaign can report.
    pub goal: String,
    pub meta_optimizer: HashId,
    pub optimizer_template: HashId,
    pub method: MethodRef,
    pub budget: Budget,
    pub stop: StopPolicy,
    pub populations: Vec<Population>,
    /// When the writer took this snapshot.
    pub as_of: Timestamp,
    /// The trained policy this node restored, counted rather than served: the
    /// weights are the checkpoint object, which `Route::Rl` resolves by hash.
    pub policy: Option<RunningPolicy>,
    /// Why `policy` is absent, where it is. [`NO_POLICY`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub policy_absent: Option<&'static str>,
    /// The last campaign step's own account, as `baseline::result_of` measured it.
    ///
    /// `None` until a step has finished one. Nothing appends C7's `baseline_result`
    /// for it yet (`docs/roadmap.md`), so this is the only place the figure is
    /// readable and it does not survive the process.
    pub last_result: Option<LastResult>,
}

/// What a restored policy has been through, for a reader deciding whether it has
/// earned the right to replace the bandit.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct RunningPolicy {
    pub arms: usize,
    pub states: usize,
    pub slices: u64,
    pub slices_advancing: u64,
    pub campaigns: usize,
    pub campaigns_won: usize,
    pub adopted: bool,
}

/// One campaign step's result, as the equal-budget comparison records it.
///
/// `value` travels with `spent`, because the whole point of `baseline::adopt` is
/// that two values are only comparable at equal budget — a value served alone would
/// be the bare number `web/SPEC.md` rule 1 refuses.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct LastResult {
    pub method: MethodRef,
    pub spent: Budget,
    pub value: f64,
    pub best: Option<HashId>,
    pub evaluation: HashId,
    pub price_table: HashId,
}

/// Every campaign this shard's log names, in hash order.
///
/// A fold of the log and never a source of truth, continued page by page like
/// [`crate::loops::fold_standing`] and [`crate::rl::fold_checkpoint`]: a ledger
/// built from the first page alone would report the shard's earliest campaigns and
/// call them the campaigns.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize)]
pub struct Ledger {
    campaigns: BTreeMap<HashId, Record>,
    /// Events of a campaign kind whose `data` did not decode to the contract shape.
    ///
    /// Counted rather than skipped. A fold cannot refuse — it is handed the log —
    /// but a campaign whose start this could not read is served with `declared:
    /// null`, and a reader has to be able to tell that from a campaign whose start
    /// is not in this shard's log at all.
    unreadable: u64,
}

/// One campaign as the log records it.
///
/// Every `Option` here is "the log holds no such event", never a defaulted value: an
/// unstarted campaign is not a campaign with a zero budget (`web/SPEC.md` rule 6).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Record {
    pub id: HashId,
    /// What `campaign_started` declared, last one wins.
    ///
    /// `None` where this shard's log holds slices and no start — which happens when
    /// the log was truncated or the campaign started on another shard, and is a
    /// different claim from a campaign that never ran.
    pub declared: Option<Declared>,
    /// How many times a campaign of this id was started. More than one is normal:
    /// the writer runs a whole campaign per tick, so a long-lived deployment
    /// restarts the same declared campaign many times.
    pub starts: u64,
    pub stops: u64,
    /// The last stop, with the reason C7 gave. A plateau no real evaluation
    /// confirmed is a different claim from one that was, which is why
    /// `confirmed_by_real_eval` travels with it.
    pub last_stop: Option<Stop>,
    pub slices: Slices,
    /// The last `baseline_result` for this campaign. Nothing appends one yet, so
    /// this is `None` in every running deployment — folded here because the fold is
    /// what will carry it when something does.
    pub baseline: Option<Baseline>,
    /// The campaign's own budget exhaustion, where C7 recorded one.
    pub budget_exhausted: Option<Exhausted>,
    pub first_seq: u64,
    pub last_seq: u64,
    pub last_ts: Timestamp,
}

/// `campaign_started`, as a reader needs it.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Declared {
    pub meta_optimizer: HashId,
    pub optimizer_template: HashId,
    pub method: MethodRef,
    pub budget: Budget,
    pub stop: StopPolicy,
    pub seeds: Vec<HashId>,
}

/// `campaign_stopped`.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Stop {
    pub reason: StopReason,
    pub value: Option<f64>,
    pub confirmed_by_real_eval: bool,
}

/// What the slices of this campaign cost and found.
///
/// `n` is served beside every figure derived from it: a best value over one slice
/// and one over forty are different claims, and `web/SPEC.md` rule 1 is that the
/// figure cannot be rendered without its `n`.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize)]
pub struct Slices {
    pub n: u64,
    /// How many advanced the Pareto front. The sign test's input, and the only
    /// thing that distinguishes a campaign that searched from one that spent.
    pub advancing: u64,
    pub spent: SpentBudget,
    /// The last slice's value and the best any slice reached. `None` where no slice
    /// carried one — never `0.0`, which is a measurement.
    pub last_value: Option<f64>,
    pub best_value: Option<f64>,
}

/// A budget summed over slices. [`Budget`] is the unit of account and has no zero
/// constructor, because a zero field means "no limit" to C7's affordability check —
/// so a sum starts here rather than at a `Budget` of zeroes that would read as one.
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize)]
pub struct SpentBudget {
    pub tokens: u64,
    pub cost: f64,
    pub wall_ms: u64,
    pub runs: u64,
}

impl SpentBudget {
    fn add(&mut self, budget: &Budget) {
        self.tokens = self.tokens.saturating_add(budget.tokens);
        self.cost += budget.cost;
        self.wall_ms = self.wall_ms.saturating_add(budget.wall_ms);
        self.runs = self.runs.saturating_add(budget.runs);
    }
}

/// `baseline_result`: one method's value at one campaign's budget.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Baseline {
    pub baseline: MethodRef,
    pub budget: Budget,
    pub evaluation: HashId,
    pub best: Option<HashId>,
    pub value: f64,
    /// What the adoption rule counts. Below `MIN_CAMPAIGNS_FOR_ADOPTION` no claim is
    /// made, so the count is served with the value rather than behind it.
    pub n_campaigns: u32,
}

/// `budget_exhausted` in the campaign scope.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct Exhausted {
    pub budget: Budget,
    pub spent: Budget,
}

impl Ledger {
    /// The campaigns, in hash order — stable across restarts, and the order every
    /// other id in this service sorts in.
    pub fn records(&self) -> Vec<&Record> {
        self.campaigns.values().collect()
    }

    pub fn get(&self, id: &HashId) -> Option<&Record> {
        self.campaigns.get(id)
    }

    pub fn len(&self) -> usize {
        self.campaigns.len()
    }

    pub fn is_empty(&self) -> bool {
        self.campaigns.is_empty()
    }

    /// Events of a campaign kind this fold could not decode.
    pub fn unreadable(&self) -> u64 {
        self.unreadable
    }

    /// The record for one campaign, created on the first event that names it.
    ///
    /// `first_seq` is set once and `last_seq` every time, so a reader can see the
    /// span of log a campaign's figures were folded out of.
    fn entry(&mut self, id: &HashId, event: &Event) -> &mut Record {
        let record = self.campaigns.entry(id.clone()).or_insert_with(|| Record {
            id: id.clone(),
            declared: None,
            starts: 0,
            stops: 0,
            last_stop: None,
            slices: Slices::default(),
            baseline: None,
            budget_exhausted: None,
            first_seq: event.seq,
            last_seq: event.seq,
            last_ts: event.ts,
        });
        record.last_seq = event.seq;
        record.last_ts = event.ts;
        record
    }
}

/// The ledger, continued over another page of the log.
///
/// **Which campaign an event belongs to is the event's `subject`**, not a field in
/// its data: `Loops::meta_optimizer_step` files every campaign event under
/// `MetaEvent::campaign()`, falling back to the campaign's own id for the two kinds
/// C7 leaves unattributed (a sentinel result, a budget exhaustion). The subject is
/// the one place the attribution is guaranteed to be, and it is the field
/// `events.md` indexes those kinds by.
///
/// **A slice rides on the `generation` kind**, because C7's `MetaEvent::SliceRun` is
/// an `experiment_outcome`-shaped fact about a campaign and `generation` is the kind
/// whose indexed field is the population. The only thing that tells it from C6's own
/// generation is `value`: `GenerationEvent` has no such field, and a fold that
/// counted every `generation` as a slice would report a bare search's generations as
/// a campaign's spend.
pub fn fold(mut ledger: Ledger, events: &[Event]) -> Ledger {
    for event in events {
        match event.kind.as_str() {
            "campaign_started" => {
                match serde_json::from_value::<CampaignStarted>(event.data.clone()) {
                    Ok(started) => {
                        let record = ledger.entry(&started.campaign, event);
                        record.starts += 1;
                        record.declared = Some(Declared {
                            meta_optimizer: started.meta_optimizer,
                            optimizer_template: started.optimizer_template,
                            method: started.method,
                            budget: started.budget,
                            stop: started.stop,
                            seeds: started.seeds,
                        });
                    }
                    Err(_) => ledger.unreadable += 1,
                }
            }
            "campaign_stopped" => {
                match serde_json::from_value::<CampaignStopped>(event.data.clone()) {
                    Ok(stopped) => {
                        let record = ledger.entry(&stopped.campaign, event);
                        record.stops += 1;
                        record.last_stop = Some(Stop {
                            reason: stopped.reason,
                            value: stopped.value,
                            confirmed_by_real_eval: stopped.confirmed_by_real_eval,
                        });
                    }
                    Err(_) => ledger.unreadable += 1,
                }
            }
            "baseline_result" => match serde_json::from_value::<BaselineRun>(event.data.clone()) {
                Ok(run) => {
                    let record = ledger.entry(&run.campaign, event);
                    record.baseline = Some(Baseline {
                        baseline: run.baseline,
                        budget: run.budget,
                        evaluation: run.evaluation,
                        best: run.best,
                        value: run.value,
                        n_campaigns: run.n_campaigns,
                    });
                }
                Err(_) => ledger.unreadable += 1,
            },
            // A slice, and only a slice.
            "generation" => {
                let Some(value) = event.data.get("value").and_then(Value::as_f64) else {
                    continue;
                };
                let advanced = event
                    .data
                    .get("committed")
                    .and_then(Value::as_u64)
                    .unwrap_or(0)
                    > 0;
                let cost: Option<Budget> = event
                    .data
                    .get("cost")
                    .cloned()
                    .and_then(|cost| serde_json::from_value(cost).ok());
                let subject = event.subject.clone();
                let record = ledger.entry(&subject, event);
                record.slices.n += 1;
                record.slices.advancing += u64::from(advanced);
                if let Some(cost) = cost {
                    record.slices.spent.add(&cost);
                }
                record.slices.last_value = Some(value);
                record.slices.best_value = Some(match record.slices.best_value {
                    Some(best) if best >= value => best,
                    _ => value,
                });
            }
            // The campaign scope only. The writer appends the same kind for a
            // refused job reservation, whose `ref` is a ledger account's *name*
            // rather than a campaign, and folding that in would mint a campaign out
            // of a budget refusal.
            "budget_exhausted" => {
                if event.data.get("scope").and_then(Value::as_str) != Some("campaign") {
                    continue;
                }
                let budget = event
                    .data
                    .get("budget")
                    .cloned()
                    .and_then(|b| serde_json::from_value::<Budget>(b).ok());
                let spent = event
                    .data
                    .get("spent")
                    .cloned()
                    .and_then(|b| serde_json::from_value::<Budget>(b).ok());
                let (Some(budget), Some(spent)) = (budget, spent) else {
                    ledger.unreadable += 1;
                    continue;
                };
                let subject = event.subject.clone();
                let record = ledger.entry(&subject, event);
                record.budget_exhausted = Some(Exhausted { budget, spent });
            }
            _ => {}
        }
    }
    ledger
}

/// The same fold over a whole log read.
pub fn replay(events: &[Event]) -> Ledger {
    fold(Ledger::default(), events)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn search() -> SearchConfig {
        SearchConfig {
            population: "pop-1".to_owned(),
            swarm: vec![HashId::from_sha256([1; 32])],
            evaluation: HashId::from_sha256([2; 32]),
            price_table: HashId::from_sha256([3; 32]),
            config_ref: HashId::from_sha256([4; 32]),
            gate_policy: HashId::from_sha256([5; 32]),
            seeds: vec![HashId::from_sha256([6; 32])],
            offspring: 2,
            budget_cost: 10.0,
            interval_ms: 0,
            archive: None,
            campaign: None,
        }
    }

    fn declared() -> CampaignConfig {
        CampaignConfig {
            id: HashId::from_sha256([9; 32]),
            goal: "a cheaper assistant at no loss of quality".to_owned(),
            meta_optimizer: HashId::from_sha256([8; 32]),
            method: MethodRef::Mcmc,
            budget_cost: 2.5,
            max_generations: Some(2),
        }
    }

    /// Everything a campaign is accounted and compared on comes from the search it
    /// runs inside. A campaign free to name its own price table could make a
    /// cheaper model look like a win, and C3 refuses a comparison spanning two.
    #[test]
    fn a_campaign_inherits_what_the_search_already_pins() {
        let search = search();
        let campaign = of(&search, &declared(), &"pop-1-0".to_owned(), 2).expect("a campaign");
        assert_eq!(campaign.price_table, search.price_table);
        assert_eq!(
            campaign.optimizer_template, search.config_ref,
            "the L4 Unit the campaign configures is the one the population runs under"
        );
        assert_eq!(campaign.seeds, search.seeds);
        assert_eq!(campaign.populations.len(), 1, "one writer holds one fence");
        assert_eq!(campaign.populations[0].shard, "pop-1-0");
        assert_eq!(campaign.populations[0].level, 2);
        assert!(
            campaign.datasets.is_empty(),
            "naming a minimal-IO dataset nothing builds would be a dangling reference"
        );
        assert_eq!(campaign.budget.cost, 2.5);
        assert_eq!(
            campaign.stop.hard.budget.cost, 2.5,
            "the hard stop holds even when the value model is wrong about itself"
        );
        assert_eq!(campaign.stop.hard.max_generations, Some(2));
        assert_eq!(campaign.stop.plateau.window, 5, "C7's own default");
    }

    /// Zero is not "unbounded", it is "unaccountable": C7 reads a zero limit as no
    /// limit, so every slice would be affordable for ever.
    #[test]
    fn a_campaign_with_no_budget_is_refused_rather_than_run_unbounded() {
        let mut declared = declared();
        declared.budget_cost = 0.0;
        let err = of(&search(), &declared, &"pop-1-0".to_owned(), 2).expect_err("no budget");
        assert!(err.to_string().contains("budget"), "{err}");
    }

    // -----------------------------------------------------------------------
    // The fold.
    // -----------------------------------------------------------------------

    fn campaign_id() -> HashId {
        HashId::from_sha256([9; 32])
    }

    fn budget(cost: f64, runs: u64) -> Budget {
        Budget {
            tokens: 10,
            cost,
            wall_ms: 5,
            runs,
        }
    }

    fn event(kind: &str, subject: HashId, seq: u64, data: Value) -> Event {
        Event {
            id: agent_contracts::types::EventId {
                shard: "pop-1-0".to_owned(),
                seq,
            },
            shard: "pop-1-0".to_owned(),
            seq,
            prev: HashId::from_sha256([0; 32]),
            ts: 1_000 + seq as i64,
            actor: agent_contracts::trace_event::Actor::System("s1".to_owned()),
            kind: kind.to_owned(),
            subject,
            data,
            evidence: vec![],
        }
    }

    fn started(seq: u64) -> Event {
        let campaign = of(&search(), &declared(), &"pop-1-0".to_owned(), 2).expect("a campaign");
        event(
            "campaign_started",
            campaign_id(),
            seq,
            serde_json::to_value(CampaignStarted {
                campaign: campaign.id.clone(),
                meta_optimizer: campaign.meta_optimizer.clone(),
                optimizer_template: campaign.optimizer_template.clone(),
                budget: campaign.budget,
                seeds: campaign.seeds.clone(),
                method: campaign.method.clone(),
                stop: campaign.stop.clone(),
            })
            .expect("the contract shape"),
        )
    }

    fn slice(seq: u64, value: f64, advanced: bool, cost: Budget) -> Event {
        event(
            "generation",
            campaign_id(),
            seq,
            serde_json::json!({
                "population": {"id": "pop-1", "kind": "agent", "level": 2, "shard": "pop-1-0"},
                "gen": 0,
                "evaluated": cost.runs,
                "committed": u64::from(advanced),
                "cost": cost,
                "value": value,
            }),
        )
    }

    /// The whole reason the fold exists: a campaign survives a restart. Without it
    /// the route can only report the campaign running in *this* process, which is a
    /// different claim from the campaign's history.
    #[test]
    fn a_campaign_is_a_fold_of_the_log_and_survives_being_read_a_page_at_a_time() {
        let whole = replay(&[
            started(0),
            slice(1, 0.4, true, budget(0.25, 3)),
            slice(2, 0.6, false, budget(0.25, 3)),
            event(
                "campaign_stopped",
                campaign_id(),
                3,
                serde_json::json!({
                    "campaign": campaign_id(),
                    "reason": "plateau",
                    "value": 0.6,
                    "confirmed_by_real_eval": true,
                }),
            ),
        ]);
        // And the same log in two pages, because the start-up fold is paged and a
        // ledger that forgot the earlier page would report the shard's last tick as
        // the campaign.
        let paged = fold(
            fold(
                Ledger::default(),
                &[started(0), slice(1, 0.4, true, budget(0.25, 3))],
            ),
            &[
                slice(2, 0.6, false, budget(0.25, 3)),
                event(
                    "campaign_stopped",
                    campaign_id(),
                    3,
                    serde_json::json!({
                        "campaign": campaign_id(),
                        "reason": "plateau",
                        "value": 0.6,
                        "confirmed_by_real_eval": true,
                    }),
                ),
            ],
        );
        assert_eq!(
            whole, paged,
            "a page boundary is not a fact about a campaign"
        );

        assert_eq!(whole.len(), 1);
        assert_eq!(whole.unreadable(), 0);
        let record = whole.get(&campaign_id()).expect("the campaign");
        assert_eq!(record.starts, 1);
        assert_eq!(record.stops, 1);
        assert_eq!(record.slices.n, 2);
        assert_eq!(
            record.slices.advancing, 1,
            "spending is not searching: only an advancing slice moved the front"
        );
        assert_eq!(record.slices.spent.cost, 0.5);
        assert_eq!(record.slices.spent.runs, 6);
        assert_eq!(record.slices.last_value, Some(0.6));
        assert_eq!(record.slices.best_value, Some(0.6));
        assert_eq!(record.first_seq, 0);
        assert_eq!(record.last_seq, 3);
        let declared = record.declared.as_ref().expect("the start was in the log");
        assert_eq!(declared.method, MethodRef::Mcmc);
        assert_eq!(declared.budget.cost, 2.5);
        let stop = record.last_stop.as_ref().expect("the stop");
        assert_eq!(stop.reason, StopReason::Plateau);
        assert!(
            stop.confirmed_by_real_eval,
            "a plateau no real evaluation confirmed is a different claim"
        );
    }

    /// A bare search's generations are not a campaign's slices. C7 rides its slice
    /// record on the `generation` kind, and `value` is the only field that tells the
    /// two apart — `GenerationEvent` has none. A fold that counted both would report
    /// a population searching with no campaign as a campaign that spent.
    #[test]
    fn a_generation_with_no_value_is_c6s_own_and_not_a_slice() {
        let ledger = replay(&[event(
            "generation",
            HashId::from_sha256([7; 32]),
            0,
            serde_json::json!({
                "population": {"id": "pop-1", "kind": "agent", "level": 2, "shard": "pop-1-0"},
                "gen": 11,
                "evaluated": 4,
                "committed": 2,
                "cost": budget(0.01, 4),
            }),
        )]);
        assert!(
            ledger.is_empty(),
            "a bare generation names no campaign: {ledger:?}"
        );
    }

    /// The writer appends `budget_exhausted` for a refused job reservation too, and
    /// its `ref` is a ledger account's name rather than a campaign. Folding that in
    /// would mint a campaign out of a budget refusal.
    #[test]
    fn a_budget_refusal_outside_the_campaign_scope_mints_no_campaign() {
        let ledger = replay(&[
            event(
                "budget_exhausted",
                HashId::from_sha256([3; 32]),
                0,
                serde_json::json!({
                    "scope": "experiment",
                    "ref": HashId::from_sha256([3; 32]),
                    "budget": budget(1.0, 0),
                    "spent": budget(1.5, 0),
                }),
            ),
            started(1),
            event(
                "budget_exhausted",
                campaign_id(),
                2,
                serde_json::json!({
                    "scope": "campaign",
                    "ref": campaign_id(),
                    "budget": budget(2.5, 0),
                    "spent": budget(2.6, 0),
                }),
            ),
        ]);
        assert_eq!(ledger.len(), 1, "one campaign, not two: {ledger:?}");
        let record = ledger.get(&campaign_id()).expect("the campaign");
        let exhausted = record.budget_exhausted.expect("the campaign's own");
        assert_eq!(exhausted.spent.cost, 2.6);
    }

    /// A campaign whose start this shard's log does not hold is served with
    /// `declared: null` rather than a zero budget, and an event of a campaign kind
    /// the fold could not decode is *counted* rather than dropped: a reader has to
    /// be able to tell "nothing was declared" from "this could not be read".
    #[test]
    fn an_undecodable_campaign_event_is_counted_rather_than_dropped() {
        let ledger = replay(&[
            event(
                "campaign_started",
                campaign_id(),
                0,
                serde_json::json!({"campaign": campaign_id()}),
            ),
            slice(1, 0.5, true, budget(0.1, 1)),
        ]);
        assert_eq!(ledger.unreadable(), 1);
        let record = ledger.get(&campaign_id()).expect("the slice named it");
        assert!(
            record.declared.is_none(),
            "an unread start is absent, never a budget of zero"
        );
        assert_eq!(record.starts, 0);
        assert_eq!(record.slices.n, 1);
    }
}
