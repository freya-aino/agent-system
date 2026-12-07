//! From a seed set to a config S1 can start on.
//!
//! A seed set is a directory of files named by their hashes, which is the right
//! format for carrying objects and a bad one for answering "what do I put in
//! `[search]`?". Before this module the answer was to read `objects/*.json` by eye
//! and sort them by `kind` — and two of the objects a `[search]` section needs
//! carry no `kind` field at all, so the sorting was a guess that happened to work.
//! A recipe that has to be reconstructed by hand is a recipe that was never
//! committed.
//!
//! **Every role is derived, not guessed where it can be read.** The seed Units and
//! the Evaluation come from the manifest, which names them outright. Only the
//! Swarms, the price table and the gate policy are found by shape, and each is
//! found by its *domain tag* — the thing the format already verified — with the
//! count checked, so an ambiguous set is refused rather than resolved by taking the
//! first match.
//!
//! **One thing stays a placeholder, and it is said out loud.** See
//! [`PLACEHOLDER_CONFIG_REF`].

use agent_contracts::types::HashId;
use agent_core::canon::DomainTag;

use crate::error::SeedError;
use crate::format::Loaded;

/// The level a Swarm sits at: the environment a candidate is evaluated in.
const SWARM_LEVEL: u8 = 3;

/// `[search].config_ref` has no object behind it, and minting one would be worse.
///
/// The field is documented as "the hashed Optimizer Unit configuring this
/// population", and the search path never dereferences it: it is recorded as the
/// population's `config_ref` and copied into `campaign.optimizer_template`. The
/// settings a generation actually runs under are built in Rust — `search_settings`
/// in `crates/s1/src/loops.rs` takes `offspring`, `budget_cost` and `gate_policy`
/// from this config and everything else, the funnel thresholds and the niche
/// descriptor, from `OptimizerSettings::default()`.
///
/// So an object minted to fill this field would be a digest asserting "this is the
/// algorithm that ran" over content that does not contain most of the algorithm.
/// That is a worse failure than an obvious placeholder, because it is a false
/// provenance record rather than a missing one, and a gate result naming it would
/// look checkable and not be. The honest shape is this constant: the same
/// `[4; 32]` the S1 tests use, recognisable on sight, resolving to nothing, and
/// named in the emitted config and on stderr every time a recipe is printed.
///
/// What would resolve it: an Optimizer Unit whose members carry `OptimizerSettings`
/// as hashed hyperparameters (`specs/unit.md`, "L4/L5 conventions") and a C6 reader
/// that builds the settings *from* that Unit. Then the hash would be the
/// configuration rather than a name for it. That is optimizer and S1 work, not seed
/// work, which is why it is not done here.
pub fn placeholder_config_ref() -> HashId {
    HashId::from_sha256([4; 32])
}

/// What a `[search]` section needs, read off a verified set.
#[derive(Debug, Clone, PartialEq)]
pub struct Roles {
    /// The seed Units, in manifest order: one lineage and one archive island each.
    pub seeds: Vec<HashId>,
    /// The Swarms that are the evaluation environment, in hash order so the
    /// rendered config is the same on every machine.
    pub swarms: Vec<HashId>,
    /// The Evaluation the seeds were committed with.
    pub evaluation: HashId,
    pub price_table: HashId,
    pub gate_policy: HashId,
}

/// Sort the objects of a verified set into the roles a search names.
pub fn roles(loaded: &Loaded) -> Result<Roles, SeedError> {
    crate::import::validate(loaded)?;

    let seeds: Vec<HashId> = loaded
        .manifest
        .seeds
        .iter()
        .map(|seed| seed.unit.clone())
        .collect();

    // The Evaluation is named by every seed, so it is read rather than recognised.
    // All seeds must name the same one: a population evaluated two ways is two
    // populations, and `[search].evaluation` is a single field.
    let evaluation = loaded.manifest.seeds[0].evaluation.clone();
    for seed in &loaded.manifest.seeds {
        if seed.evaluation != evaluation {
            return Err(SeedError::InvalidSeed {
                purpose: seed.purpose.clone(),
                detail: format!(
                    "this seed is evaluated under {} and the set's first seed under {}, \
                     so the set has no single evaluation to configure",
                    seed.evaluation, evaluation
                ),
            });
        }
    }
    present(loaded, &evaluation, "evaluation")?;

    let mut swarms: Vec<HashId> = loaded
        .objects
        .iter()
        .filter(|object| {
            object.tag == DomainTag::Unit
                && object.value.get("level").and_then(|v| v.as_u64()) == Some(SWARM_LEVEL as u64)
        })
        .map(|object| object.id.clone())
        .collect();
    // Hash order, so two machines rendering the same set render the same file.
    swarms.sort_by(|a, b| a.as_str().cmp(b.as_str()));
    if swarms.is_empty() {
        return Err(SeedError::Missing {
            what: "swarm".to_owned(),
            id: "(none at level 3)".to_owned(),
        });
    }

    let price_table = exactly_one(loaded, DomainTag::PriceTable, |_| true, "price table")?;
    // A `manifest`-tagged object is either a schema or a gate policy; the policy is
    // the one that says who may approve what.
    let gate_policy = exactly_one(
        loaded,
        DomainTag::Manifest,
        |value| value.get("approvers").is_some(),
        "gate policy",
    )?;

    Ok(Roles {
        seeds,
        swarms,
        evaluation,
        price_table,
        gate_policy,
    })
}

fn present(loaded: &Loaded, id: &HashId, what: &str) -> Result<(), SeedError> {
    if loaded.objects.iter().any(|object| &object.id == id) {
        return Ok(());
    }
    Err(SeedError::Missing {
        what: what.to_owned(),
        id: id.as_str().to_owned(),
    })
}

/// The one object of a tag and shape, or a refusal naming how many there were.
///
/// Not "the first match": a set with two price tables has no single price table,
/// and C3 refuses a comparison spanning two of them anyway, so picking one here
/// would only move the failure to where it is harder to read.
fn exactly_one(
    loaded: &Loaded,
    tag: DomainTag,
    shape: impl Fn(&serde_json::Value) -> bool,
    what: &str,
) -> Result<HashId, SeedError> {
    let found: Vec<&HashId> = loaded
        .objects
        .iter()
        .filter(|object| object.tag == tag && shape(&object.value))
        .map(|object| &object.id)
        .collect();
    match found.as_slice() {
        [one] => Ok((*one).clone()),
        [] => Err(SeedError::Missing {
            what: what.to_owned(),
            id: format!("(no {} object in the set)", tag.as_str()),
        }),
        many => Err(SeedError::Unrecognised {
            detail: format!(
                "the set holds {} objects that could be the {what}, so there is no single \
                 one to configure: {}",
                many.len(),
                many.iter()
                    .map(|id| id.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }),
    }
}

/// The things a deployment chooses, as opposed to the things the set fixes.
#[derive(Debug, Clone, PartialEq)]
pub struct Deployment {
    /// This node's id, which is also its lease holder name.
    pub node: String,
    pub bind: String,
    /// The data directory: the one `agent-seeds import` was given and the one
    /// `agent-s1 --dev` would take. `[store].root` is its `store/` and
    /// `[control].dsn` its `log/`.
    pub data_dir: String,
    pub population: String,
    pub offspring: usize,
    pub budget_cost: f64,
    pub interval_ms: i64,
    /// The web assets directory, if this node serves a UI.
    pub web_root: Option<String>,
    /// The one S2 instance allowed to push telemetry, and the key it signs with.
    ///
    /// Both are rendered because an empty `[auth].instance_keys` accepts nothing —
    /// the right default for a real deployment and the wrong one for a dev node,
    /// where `agent-s1-telemetry-fixture` is the only way members, a capacity
    /// series and live fitness come to exist at all. The fixture reads the pair out
    /// of this same file, so it is configured once and the two cannot disagree.
    ///
    /// The key is a shared secret for a dev-profile HMAC and not a credential: it
    /// authorises a loopback push into this data directory and reaches nothing
    /// else, the same standing the four dev tokens have.
    pub instance: String,
    pub instance_key: String,
}

impl Default for Deployment {
    fn default() -> Self {
        Deployment {
            node: "s1-dev".to_owned(),
            bind: "127.0.0.1:8080".to_owned(),
            data_dir: ".".to_owned(),
            population: "pop-1".to_owned(),
            offspring: 4,
            budget_cost: 5.0,
            interval_ms: 1_000,
            web_root: None,
            instance: "dev-1".to_owned(),
            instance_key: "dev-telemetry-key".to_owned(),
        }
    }
}

/// Render the config for this set and this deployment.
///
/// **The only provider is the deterministic fake.** A generation makes a provider
/// call per node per task, so a recipe that could be run with a real endpoint
/// configured is a recipe that spends money by being followed. `inproc://fake`
/// needs no credential and reaches no network, and it is the connection the seeds'
/// own model primitive pins by name.
pub fn render(roles: &Roles, deployment: &Deployment) -> String {
    let list = |ids: &[HashId]| {
        ids.iter()
            .map(|id| format!("  \"{}\",", id.as_str()))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let web_root = match &deployment.web_root {
        Some(path) => format!("web_root = {path:?}\n"),
        None => String::new(),
    };
    format!(
        r#"# Generated by `agent-seeds recipe`. The hashes are this seed set's content, so
# re-running the command on the same set produces the same file.
#
# Not hand-written, and not hand-edited either: every hash below is an object the
# import put in the store, and a hash edited here points at nothing.
profile = "dev"
node = {node:?}
bind = {bind:?}
{web_root}
# The data directory's two halves. `[store].root` is the data directory's `store/`
# and not the data directory itself: one disk backend serves objects under
# `<root>/objects/` and logs under `<root>/log/`, and `agent-seeds import` opens two
# of them — objects at `<data-dir>/store` and the log at `<data-dir>/log` — which is
# the same layout `agent-s1 --dev` uses. Pointing `root` at the data directory finds
# an empty object space and fails at the first dereference instead of at start-up.
[store]
backend = "disk"
root = {store_root:?}

[control]
backend = "disk"
dsn = {log_root:?}

[queue]
backend = "in_db"

[vector]
backend = "in_process"

[driver]
isolation = "process"

[auth]
mode = "static_tokens"

# The S2 instance allowed to push telemetry, by key id, and the key it signs with.
# Without this the node registers no instance, `POST /telemetry` accepts nothing,
# and the node has no members, no capacity series and no live fitness — because
# those three exist only as a projection of an envelope. The dev-profile signature
# is an HMAC over the value here, which is a shared secret for a loopback push into
# this data directory and not a credential to anything: the same standing the four
# dev tokens have. `agent-s1-telemetry-fixture` reads the pair out of this file.
[auth.instance_keys]
{instance:?} = {instance_key:?}

# The deterministic fake provider: no network, no credential, no spend. The name is
# the connection the seeds' model primitive pins, and the model id is the one it
# pins, so a run dispatches instead of refusing an unknown model.
[[connections]]
name = "{connection}"
base_url = "inproc://fake"
protocol = "fake"
models = ["{model}"]

[search]
population = {population:?}
# The Swarms that *are* the evaluation environment. Three, because a promotion
# needs evidence from three variations of it.
swarm = [
{swarms}
]
evaluation = "{evaluation}"
price_table = "{price_table}"
# C9's default policy, shipped as an object by this seed set. S1 fetches it at
# start-up; a hash nothing holds leaves the service running under a *different*
# policy and refusing every proposal that names this one.
gate_policy = "{gate_policy}"
# A PLACEHOLDER, and deliberately the recognisable one. Nothing dereferences
# `config_ref`; the settings a generation runs under are built in Rust from
# `offspring`, `budget_cost` and `gate_policy` plus `OptimizerSettings::default()`.
# Minting an object to fill this field would record a provenance that looks
# checkable and is not. See `crates/seeds/src/recipe.rs`.
config_ref = "{config_ref}"
# Where the population starts. The log's own `committed` events take over from the
# first generation.
seeds = [
{seeds}
]
offspring = {offspring}
budget_cost = {budget_cost}
interval_ms = {interval_ms}

# An archive with no `spec` means C5's own `default_spec` for the population's
# level, whose id is still the hash of its content. The island count is not here:
# C5 assigns one per seed lineage.
[search.archive]
"#,
        node = deployment.node,
        bind = deployment.bind,
        web_root = web_root,
        store_root = format!("{}/store", deployment.data_dir.trim_end_matches('/')),
        log_root = format!("{}/log", deployment.data_dir.trim_end_matches('/')),
        instance = deployment.instance,
        instance_key = deployment.instance_key,
        connection = crate::batch::CONNECTION,
        model = crate::batch::MODEL_ID,
        population = deployment.population,
        swarms = list(&roles.swarms),
        evaluation = roles.evaluation,
        price_table = roles.price_table,
        gate_policy = roles.gate_policy,
        config_ref = placeholder_config_ref(),
        seeds = list(&roles.seeds),
        offspring = deployment.offspring,
        budget_cost = deployment.budget_cost,
        interval_ms = deployment.interval_ms,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set() -> Loaded {
        crate::batch::first_batch()
            .expect("the batch builds")
            .loaded
    }

    #[test]
    fn every_role_a_search_names_is_found_in_the_shipped_set() {
        let loaded = set();
        let roles = roles(&loaded).expect("the set is configurable");
        assert_eq!(roles.seeds.len(), 3, "one lineage and island per seed");
        assert_eq!(
            roles.swarms.len(),
            3,
            "a promotion needs evidence from three variations of the environment"
        );
        for id in roles.seeds.iter().chain(&roles.swarms).chain([
            &roles.evaluation,
            &roles.price_table,
            &roles.gate_policy,
        ]) {
            present(&loaded, id, "role").expect("a configured hash is an object the set ships");
        }
    }

    /// The one claim the gate policy object exists to support: the hash the recipe
    /// configures is the hash C9's gates will name.
    #[test]
    fn the_configured_gate_policy_is_the_one_the_gates_name() {
        let roles = roles(&set()).unwrap();
        let expected =
            agent_promotion::policy::policy_ref(&agent_promotion::policy::GatePolicy::default())
                .expect("the default policy hashes");
        assert_eq!(roles.gate_policy, expected);
    }

    /// And it loads back as a policy, under the address it is stored at. This is
    /// S1's start-up path, run here so a wrong projection fails in this crate's
    /// tests rather than as "nothing can be promoted" in a deployment's log.
    #[test]
    fn the_gate_policy_object_loads_back_as_the_policy_it_names() {
        let loaded = set();
        let roles = roles(&loaded).unwrap();
        let object = loaded
            .objects
            .iter()
            .find(|object| object.id == roles.gate_policy)
            .expect("the set ships it");
        let bytes = agent_core::canon::object_bytes(object.tag, &object.value)
            .expect("the stored bytes encode");
        let mut value = agent_core::canon::parse_object(DomainTag::Manifest, &bytes)
            .expect("they parse back as an object");
        value["id"] = serde_json::json!(roles.gate_policy);
        let policy: agent_promotion::policy::GatePolicy =
            serde_json::from_value(value).expect("and deserialise as a policy");
        assert_eq!(
            policy,
            agent_promotion::policy::GatePolicy {
                id: roles.gate_policy.clone(),
                ..Default::default()
            }
        );
        policy.validate().expect("C9 accepts its own default");
    }

    #[test]
    fn the_rendered_config_is_deterministic_and_parses_as_toml() {
        let roles = roles(&set()).unwrap();
        let deployment = Deployment {
            data_dir: "/tmp/run".to_owned(),
            ..Deployment::default()
        };
        let text = render(&roles, &deployment);
        assert_eq!(text, render(&roles, &deployment), "same set, same file");
        let value: toml::Value = toml::from_str(&text).expect("the recipe is valid TOML");
        assert_eq!(value["store"]["root"].as_str(), Some("/tmp/run/store"));
        assert_eq!(value["control"]["dsn"].as_str(), Some("/tmp/run/log"));
        assert_eq!(
            value["connections"][0]["base_url"].as_str(),
            Some("inproc://fake"),
            "never a real provider"
        );
        assert_eq!(
            value["search"]["config_ref"].as_str(),
            Some(placeholder_config_ref().as_str())
        );
        assert!(
            text.contains("PLACEHOLDER"),
            "the one placeholder says so in the file it is written into"
        );
    }

    /// The two fields a dev node needs before it has anything to show: the web
    /// root, so the scripted path serves the same interface the compose stack does,
    /// and the instance key, so `POST /telemetry` accepts the fixture's push.
    ///
    /// An empty `[auth].instance_keys` accepts nothing, which is the right default
    /// and leaves a node with no members, no capacity series and no live fitness —
    /// the three things that exist only as a projection of an envelope.
    #[test]
    fn a_node_that_serves_a_ui_and_accepts_telemetry_is_configured_for_both() {
        let roles = roles(&set()).unwrap();
        let deployment = Deployment {
            data_dir: "run".to_owned(),
            web_root: Some("web/dist".to_owned()),
            ..Deployment::default()
        };
        let value: toml::Value =
            toml::from_str(&render(&roles, &deployment)).expect("the recipe is valid TOML");
        assert_eq!(value["web_root"].as_str(), Some("web/dist"));
        assert_eq!(
            value["auth"]["instance_keys"]["dev-1"].as_str(),
            Some("dev-telemetry-key"),
            "the fixture signs as this instance and reads the key from this file"
        );
    }

    /// A headless node is still a valid configuration — the API is the product —
    /// so `web_root` is absent rather than empty when no UI was asked for.
    #[test]
    fn a_node_asked_for_no_ui_carries_no_web_root_at_all() {
        let roles = roles(&set()).unwrap();
        let value: toml::Value = toml::from_str(&render(&roles, &Deployment::default())).unwrap();
        assert!(value.get("web_root").is_none());
    }

    /// The emitted file holds no absolute path but the data directory it was asked
    /// for, so a committed template cannot carry somebody's scratch directory.
    #[test]
    fn nothing_absolute_is_baked_in() {
        let roles = roles(&set()).unwrap();
        let text = render(
            &roles,
            &Deployment {
                data_dir: "run".to_owned(),
                ..Deployment::default()
            },
        );
        for line in text.lines() {
            assert!(
                !line.contains(" \"/") && !line.contains("=\"/"),
                "an absolute path nobody asked for: {line}"
            );
        }
    }

    #[test]
    fn a_set_whose_seeds_disagree_about_the_evaluation_has_none_to_configure() {
        let mut loaded = set();
        loaded.manifest.seeds[1].evaluation = HashId::from_sha256([7; 32]);
        loaded.manifest.id = crate::format::manifest_id(&loaded.manifest.seeds).unwrap();
        let err = roles(&loaded).unwrap_err();
        assert!(
            format!("{err}").contains("no single evaluation"),
            "a population evaluated two ways is two populations: {err}"
        );
    }

    #[test]
    fn two_candidates_for_one_role_are_refused_rather_than_resolved() {
        let mut loaded = set();
        let second = crate::format::object_of(
            DomainTag::PriceTable,
            serde_json::json!({
                "id": HashId::from_sha256([0; 32]).as_str(),
                "entries": [],
                "currency": "EUR",
                "effective_from": 1,
            }),
        )
        .unwrap();
        loaded.objects.push(second);
        let err = roles(&loaded).unwrap_err();
        assert!(
            format!("{err}").contains("price table"),
            "no single price table: {err}"
        );
    }
}
