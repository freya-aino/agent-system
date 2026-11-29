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

use agent_contracts::campaign::{Campaign, HardStop, Plateau, StopPolicy};
use agent_contracts::types::{Budget, Population, ShardId};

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

#[cfg(test)]
mod tests {
    use agent_contracts::campaign::MethodRef;
    use agent_contracts::types::HashId;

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
}
