//! A dev-only fixture that pushes signed telemetry envelopes into a local node.
//!
//! ```text
//! agent-s1-telemetry-fixture <config.toml> [--windows N] [--wait-ms M]
//! ```
//!
//! **Why it exists.** Members, the capacity series and live fitness are a
//! projection of a [`TelemetryEnvelope`] and of nothing else
//! (`crates/s1/src/readmodel.rs`): no generation, no seed import and no promotion
//! produces one, because only a deployed S2 instance pushes. So a node brought up
//! by `deploy/dev/seeded-s1.sh` has a population, an archive and a promotion queue
//! and still has an empty Swarms view and an empty Capacity view, and the `@live`
//! browser tier could assert nothing about either. This binary is what makes those
//! two views have content to be wrong about.
//!
//! **The signing stays here, in Rust.** An envelope's `envelope_id` is
//! `canon::hash(DomainTag::Manifest, …)` over the envelope without `sig` and
//! without `envelope_id`, the signature is an HMAC over `envelope::signing_bytes`
//! of the same view, and `agent_obs::sink` re-derives the id and rejects an
//! envelope whose own id does not match. A second implementation of that rule in
//! JavaScript would be a second rule, and on the day the two disagreed the test
//! would be the thing that is wrong. The browser tier therefore posts nothing: it
//! reads what this binary already pushed.
//!
//! **Why a `[[bin]]` on `agent-s1` and not its own crate.** The envelope it signs
//! is built by [`agent_s1::tests_support::envelope_with_capacity`], which is `pub`
//! rather than `#[cfg(test)]` precisely so a separate target can use it, and the
//! HMAC is [`agent_s1::sign`]. A separate crate would therefore depend on
//! `agent-s1` anyway, and would additionally need `hyper`, `hyper-util`,
//! `http-body-util` and `tokio` — all four already direct dependencies of this
//! crate and of no other dev crate — as a new workspace member. That is a new
//! member and a new Cargo.toml for no isolation that `required-features` does not
//! already give. **This is a decision, and it is for whoever next asks where a dev
//! tool belongs.**
//!
//! **Dev-only, twice over.** The target carries `required-features =
//! ["dev-fixture"]`, so no ordinary build of this crate — including a release
//! build — produces it; and it refuses a config that is not the `dev` profile,
//! because telemetry nobody measured must never reach a node whose numbers someone
//! will act on. The feature also means `cargo clippy --workspace --all-targets`
//! does not see this file, which is why CI runs `cargo clippy -p agent-s1
//! --features dev-fixture --all-targets` as its own step.

use agent_contracts::telemetry::{CapacityReport, LiveFitness, TelemetryEnvelope};
use agent_contracts::types::{HashId, RunClass};
use agent_s1::config::{Config, Profile};
use agent_s1::tests_support::{DevKey, capacity_report, envelope_with_capacity, live_fitness};
use http_body_util::{BodyExt, Full};
use hyper::body::Bytes;
use hyper::{Request, StatusCode};

/// The bundle the fixture reports under, and deliberately a recognisable
/// placeholder.
///
/// Nothing dereferences it: `readmodel` keys a `DeploymentView` by it and the views
/// render it as a short hash with the full one in a `title`. Minting a real Bundle
/// object to fill it would record a provenance that looks checkable and is not —
/// the same reason `[search].config_ref` stays `[4; 32]` and says so
/// (`crates/seeds/src/recipe.rs`). `0xfe` repeated is readable on sight as not a
/// real digest, and the binary prints it on every run.
fn fixture_bundle() -> HashId {
    HashId::from_sha256([0xfe; 32])
}

/// How many windows to push when none is asked for. Six, because a capacity spark
/// over one point is a dot and over two is a guess at a trend.
const DEFAULT_WINDOWS: u64 = 6;

fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut config_path = None;
    let mut windows = DEFAULT_WINDOWS;
    let mut wait_ms = 30_000u64;
    let mut at = 0;
    while at < args.len() {
        let number = |index: usize| args.get(index).and_then(|v| v.parse::<u64>().ok());
        match args[at].as_str() {
            "--windows" => match number(at + 1) {
                Some(n) if n > 0 => {
                    windows = n;
                    at += 2;
                }
                _ => return usage(),
            },
            "--wait-ms" => match number(at + 1) {
                Some(n) => {
                    wait_ms = n;
                    at += 2;
                }
                None => return usage(),
            },
            other if other.starts_with('-') => return usage(),
            other if config_path.is_none() => {
                config_path = Some(other.to_owned());
                at += 1;
            }
            _ => return usage(),
        }
    }
    let Some(config_path) = config_path else {
        return usage();
    };

    let text = match std::fs::read_to_string(&config_path) {
        Ok(text) => text,
        Err(error) => {
            eprintln!("fixture: {config_path}: {error}");
            return std::process::ExitCode::from(1);
        }
    };
    let config = match Config::from_toml(&text) {
        Ok(config) => config,
        Err(error) => {
            eprintln!("fixture: {config_path}: {error}");
            return std::process::ExitCode::from(1);
        }
    };
    let plan = match plan(&config) {
        Ok(plan) => plan,
        Err(detail) => {
            eprintln!("fixture: {config_path}: {detail}");
            return std::process::ExitCode::from(2);
        }
    };

    let envelopes = plan.windows(windows);
    eprintln!(
        "fixture: pushing {windows} window(s) to http://{}/telemetry as instance {} \
         under the placeholder bundle {}",
        config.bind,
        plan.key.key_id,
        fixture_bundle()
    );
    eprintln!(
        "fixture: {} serving clients and {} measured as internal work, both with their n",
        plan.front, plan.internal
    );

    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("fixture: no runtime: {error}");
            return std::process::ExitCode::from(1);
        }
    };
    match runtime.block_on(push_all(&config.bind, &envelopes, wait_ms)) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(detail) => {
            eprintln!("fixture: {detail}");
            std::process::ExitCode::from(1)
        }
    }
}

fn usage() -> std::process::ExitCode {
    eprintln!(
        "usage: agent-s1-telemetry-fixture <config.toml> [--windows N] [--wait-ms M]\n\
         \n\
         The config is the one the node was started on — `agent-seeds recipe` writes\n\
         it — because the instance key, the bind address and the member hashes are\n\
         read out of it rather than passed again and allowed to disagree with it."
    );
    std::process::ExitCode::from(2)
}

/// What to push, read off the config the node was started on.
struct Plan {
    key: DevKey,
    /// The member serving clients: the first seed Unit, which is an object the
    /// import put in the store, so the hash the view shows resolves.
    front: HashId,
    /// The candidate being measured as internal work: the second seed Unit.
    internal: HashId,
}

/// Read the plan out of a config, or say which part of the config refuses it.
///
/// Every refusal here is a configuration that would otherwise fail later and
/// further from the cause: an empty `instance_keys` makes `POST /telemetry` answer
/// `rejected` with a code the browser tier would report as a UI failure, and a
/// config with no `[search]` has no seed Units to name as members.
fn plan(config: &Config) -> Result<Plan, String> {
    if config.profile != Profile::Dev {
        return Err(format!(
            "this is the {:?} profile. The fixture pushes telemetry nobody measured, \
             so it refuses any node whose numbers someone might act on",
            config.profile
        ));
    }
    let keys: Vec<(&String, &String)> = config.auth.instance_keys.iter().collect();
    let (instance, secret) = match keys.as_slice() {
        [(instance, secret)] => (*instance, *secret),
        [] => {
            return Err(
                "[auth].instance_keys is empty, so the node has registered no \
                        instance and accepts no envelope. `agent-seeds recipe` renders \
                        the pair; a hand-written config is where this goes wrong"
                    .to_owned(),
            );
        }
        many => {
            return Err(format!(
                "[auth].instance_keys names {} instances, so there is no single one to \
                 sign as: {}",
                many.len(),
                many.iter()
                    .map(|(instance, _)| instance.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
    };
    let search = config.search.as_ref().ok_or_else(|| {
        "there is no [search] section, so this node runs no population and has no seed \
         Units to report members for. `deploy/dev/seeded-s1.sh` renders one"
            .to_owned()
    })?;
    // Two, because the view this fills is a comparison: an incumbent serving
    // clients beside a candidate measured on the same system. One member would
    // make the internal cohort permanently empty, which is the half of the Swarms
    // view that says what the system is actually doing.
    let [front, internal, ..] = search.seeds.as_slice() else {
        return Err(format!(
            "[search].seeds names {} seed Unit(s) and the fixture reports one member \
             serving clients and one measured as internal work",
            search.seeds.len()
        ));
    };
    Ok(Plan {
        key: DevKey {
            key_id: instance.clone(),
            secret: secret.clone(),
        },
        front: front.clone(),
        internal: internal.clone(),
    })
}

impl Plan {
    /// The windows, signed. Deterministic in the window index, so two runs against
    /// two data directories push the same numbers and a browser assertion on one of
    /// them is an assertion about the projection rather than about the clock.
    fn windows(&self, count: u64) -> Vec<TelemetryEnvelope> {
        let bundle = fixture_bundle();
        (1..=count)
            .map(|seq| {
                envelope_with_capacity(
                    &self.key.key_id,
                    &bundle,
                    seq,
                    self.fitness(seq),
                    self.capacity(seq),
                    &self.key,
                )
            })
            .collect()
    }

    /// One window's live fitness. The incumbent's `n` is 120 and the candidate's is
    /// 12, which is the case rule 1 is about: `n < 20` has to *look* thin, and a
    /// live run is the only place that rendering can be checked against the
    /// service's own number rather than a fixture's.
    fn fitness(&self, seq: u64) -> Vec<LiveFitness> {
        let drift = (seq as f64) * 0.004;
        vec![
            live_fitness(&self.front, 0.82 + drift, 120),
            LiveFitness {
                class: RunClass::InternalEval,
                ..live_fitness(&self.internal, 0.90 + drift, 12)
            },
        ]
    }

    /// One window's capacity report. The observed p99 climbs towards the 2000ms
    /// target and the internal share the controller settles on falls as it does,
    /// which is the trade the Capacity view exists to show: a flat series could not
    /// tell a controller holding steady from a projection that stopped folding.
    fn capacity(&self, seq: u64) -> CapacityReport {
        let observed = 900.0 + (seq as f64) * 120.0;
        let share = (0.22 - (seq as f64) * 0.02).max(0.02);
        capacity_report(observed, share)
    }
}

/// POST every window in order, waiting for the node to answer `/healthz` first.
///
/// In order and sequentially: `seq` is the window and the sink keeps the last one
/// acknowledged per instance, so two windows racing would be an ack sequence that
/// went backwards for no reason the node could explain.
async fn push_all(bind: &str, envelopes: &[TelemetryEnvelope], wait_ms: u64) -> Result<(), String> {
    await_healthz(bind, wait_ms).await?;
    for envelope in envelopes {
        let body = serde_json::to_vec(envelope)
            .map_err(|e| format!("the envelope does not serialise: {e}"))?;
        let (status, answer) = post(bind, "/telemetry", body).await?;
        if status != StatusCode::OK {
            return Err(format!(
                "window {} was refused with HTTP {status}: {answer}",
                envelope.seq
            ));
        }
        // The ack and nothing else: the response carries a sequence and no
        // configuration, which is the one-way rule showing up in the reply.
        eprintln!("fixture: window {} accepted — {answer}", envelope.seq);
    }
    Ok(())
}

/// Wait for the node to be up, because the script that starts it does not block.
async fn await_healthz(bind: &str, wait_ms: u64) -> Result<(), String> {
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(wait_ms);
    loop {
        // `/healthz` is public and answers a GET; a POST to it is a 404 or a 405
        // from a node that is *listening*, which is all this needs to know.
        let refused = match post(bind, "/healthz", Vec::new()).await {
            Ok(_) => return Ok(()),
            Err(detail) => detail,
        };
        if std::time::Instant::now() >= deadline {
            return Err(format!(
                "{bind} did not accept a connection within {wait_ms}ms: {refused}"
            ));
        }
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    }
}

/// One request, over one connection.
///
/// A connection per request rather than a pooled client: this pushes single digits
/// of envelopes once, and a pool would be the only thing in the file that needed
/// `hyper-util`'s client at all.
async fn post(bind: &str, path: &str, body: Vec<u8>) -> Result<(StatusCode, String), String> {
    let request = Request::builder()
        .method("POST")
        .uri(path)
        .header("host", bind)
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(body)))
        .map_err(|e| format!("the request does not build: {e}"))?;
    let stream = tokio::net::TcpStream::connect(bind)
        .await
        .map_err(|e| format!("connect to {bind}: {e}"))?;
    let io = hyper_util::rt::TokioIo::new(stream);
    let (mut sender, connection) = hyper::client::conn::http1::handshake(io)
        .await
        .map_err(|e| format!("handshake with {bind}: {e}"))?;
    tokio::spawn(async move {
        let _ = connection.await;
    });
    let response = sender
        .send_request(request)
        .await
        .map_err(|e| format!("POST {path}: {e}"))?;
    let status = response.status();
    let bytes = response
        .into_body()
        .collect()
        .await
        .map_err(|e| format!("reading the answer to POST {path}: {e}"))?
        .to_bytes();
    Ok((status, String::from_utf8_lossy(&bytes).into_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOW: i64 = 1_700_000_000_000;

    fn dev_config() -> Config {
        let mut config = Config::dev(std::path::PathBuf::from("/tmp/fixture"));
        config
            .auth
            .instance_keys
            .insert("dev-1".to_owned(), "dev-telemetry-key".to_owned());
        config.search = Some(agent_s1::config::SearchConfig {
            population: "pop-1".to_owned(),
            swarm: vec![HashId::from_sha256([1; 32])],
            evaluation: HashId::from_sha256([2; 32]),
            price_table: HashId::from_sha256([3; 32]),
            config_ref: HashId::from_sha256([4; 32]),
            gate_policy: HashId::from_sha256([5; 32]),
            seeds: vec![
                HashId::from_sha256([0xa1; 32]),
                HashId::from_sha256([0xb2; 32]),
            ],
            offspring: 4,
            budget_cost: 5.0,
            interval_ms: 1_000,
            archive: None,
            campaign: None,
        });
        config
    }

    /// The one claim this binary exists to support: what it pushes is what the real
    /// sink accepts. The sink re-derives `envelope_id` from the envelope's own
    /// content and verifies the HMAC against the registered key, so a fixture that
    /// built the signing view differently from C12 fails here rather than as a
    /// browser test that cannot find a member.
    #[test]
    fn every_window_this_fixture_builds_is_accepted_by_the_real_sink() {
        let config = dev_config();
        let plan = plan(&config).expect("the dev recipe configures the fixture");
        let mut service = agent_s1::service::Service::new(config);
        service.register_instance("dev-1", "dev-telemetry-key");

        let windows = plan.windows(3);
        assert_eq!(windows.len(), 3);
        for envelope in &windows {
            let raw = serde_json::to_value(envelope).expect("it serialises");
            let answered = service.handle("POST", "/telemetry", None, &raw, NOW);
            assert_eq!(answered.status, 200, "{:?}", answered.body);
        }
        assert_eq!(
            service.sink.last_seq("dev-1"),
            Some(3),
            "the acks are the windows, in order"
        );
    }

    /// The projection the browser tier reads, folded here from the same envelopes:
    /// one member serving clients, one measured as internal work, both with their
    /// `n`, and a capacity series with more than one point.
    #[test]
    fn the_windows_project_into_the_two_views_the_live_tier_asserts_on() {
        let config = dev_config();
        let plan = plan(&config).expect("configured");
        let windows = plan.windows(4);
        let projections = agent_s1::readmodel::Projections::replay(&[], &windows, NOW);
        let bundle = fixture_bundle();
        let view = projections
            .deployment(&bundle)
            .expect("the envelopes name one deployment");
        assert_eq!(view.members.len(), 2);
        let front = view
            .members
            .iter()
            .find(|m| m.serves_clients())
            .expect("one member serves clients");
        let internal = view
            .members
            .iter()
            .find(|m| !m.serves_clients())
            .expect("one candidate is measured as internal work");
        assert_eq!(front.member, plan.front);
        assert_eq!(internal.member, plan.internal);
        for member in [front, internal] {
            for record in &member.fitness {
                assert!(record.n > 0, "a figure here travels with its n");
                assert!(
                    record.is_content_free(),
                    "nothing a production run produced is stored, so nothing can be sent"
                );
            }
        }
        assert!(
            internal.fitness.iter().all(|record| record.n < 20),
            "the candidate's window is the thin-n case the interface has to mark"
        );
        assert_eq!(view.capacity.len(), 4, "one sample per window, in order");
        assert!(
            view.capacity.first().expect("a sample").observed_p99
                < view.capacity.last().expect("a sample").observed_p99,
            "a flat series cannot tell a steady controller from a stopped projection"
        );
    }

    /// Each refusal names the part of the config that caused it, because every one
    /// of these otherwise fails later: an empty key table as a rejected envelope,
    /// and a missing `[search]` as a view that is empty for a second reason.
    #[test]
    fn a_config_that_cannot_be_pushed_to_says_which_part_refuses_it() {
        // `.err().expect(...)` rather than `unwrap_err`, so `Plan` does not have to
        // derive `Debug` to hold an instance key in a field.
        let refusal = |config: &Config| plan(config).err().expect("the config is refused");

        let mut config = dev_config();
        config.auth.instance_keys.clear();
        assert!(
            refusal(&config).contains("instance_keys"),
            "an unregistered instance is rejected at the sink, far from the config"
        );

        let mut config = dev_config();
        config.search = None;
        assert!(refusal(&config).contains("[search]"));

        let mut config = dev_config();
        config.search.as_mut().expect("present").seeds.truncate(1);
        assert!(refusal(&config).contains("[search].seeds"));

        let mut config = dev_config();
        config.profile = Profile::Prod;
        assert!(
            refusal(&config).contains("profile"),
            "telemetry nobody measured must not reach a node whose numbers are acted on"
        );
    }
}
