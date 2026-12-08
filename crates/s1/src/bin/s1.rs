//! The S1 binary: the API, the shard writer loop, and the management UI.
//!
//! What it does:
//!
//! * reads a TOML config plus the environment and **refuses to start** on anything
//!   it cannot validate;
//! * serves the REST+JSON API, the SSE event feed and the built SPA on one port;
//! * takes the writer lease for its shards and runs the single-writer loops;
//! * accepts signed telemetry envelopes from S2 instances on the one endpoint they
//!   may reach, and folds them into the read models.
//!
//! It never calls S2. Everything an operator decides leaves as an event, a bundle
//! or a signed `DeploymentPolicy`, and S2 pulls it.
//!
//! The dev profile needs nothing external: `agent-s1 --dev <dir>` runs the whole
//! API over an in-process queue and a local-disk store.
//!
//! **The lease and the fence are the store's** (`Store::lease`, C4's compare-and-set
//! on the control log), not a second in-process scheme. `shards::Coordinator` over
//! `MemoryLeases` is what this binary used before it had a store: it could not
//! fence anything, because the epoch it handed out was never shown to a log. Now
//! the epoch comes from the control log and `Store::append_batch` verifies it, so a
//! writer that lost the lease cannot fork the log even if it has not noticed yet.

use std::collections::BTreeMap;
use std::sync::Arc;

use agent_contracts::store::Zone;
use agent_contracts::types::ShardId;
use agent_s1::api::Route;
use agent_s1::assets;
use agent_s1::auth::Role;
use agent_s1::config::Config;
use agent_s1::config::SearchConfig;
use agent_s1::loops::Loops;
use agent_s1::plugins::{Archive, MetaOptimizer, Selection};
use agent_s1::service::Service;
use agent_s1::shards::{Coordinator, DEFAULT_TTL_MS, MemoryLeases, WriterLoop};
use agent_s1::startup::{Phase, Startup};
use agent_s1::storelog::StoreLog;
use agent_s1::writer::{Log, Writer};
use http_body_util::{BodyExt, Full};
use hyper::body::Bytes;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use tokio::net::TcpListener;
use tokio::sync::Mutex;

/// How often the writer tick runs: renew leases, reclaim expired job leases, drain
/// the outbox.
const TICK_MS: u64 = 5_000;

/// The single-binary profile's one shard. A real deployment has one per population
/// and the coordinator assigns them.
///
/// Hyphens, not a colon: a shard id is also a log name, and C4's file-backed
/// backends make that name a path component restricted to `[A-Za-z0-9_.+-]`. The
/// colon form appended happily to a memory log and was refused by every durable
/// one — which nothing noticed while the binary appended to no log at all.
const DEV_SHARD: &str = "pop-1-0";

/// The level of a population S1 searches: L2, an Agent.
///
/// Named once rather than written beside every use, because the archive's axes and
/// the elites a router reads are both per level: two places disagreeing about which
/// level a population is would place candidates in one space and read priors out of
/// another.
const POPULATION_LEVEL: u8 = 2;

/// How often the SSE stream looks for new events.
const STREAM_POLL_MS: u64 = 500;

/// Run workers in this process.
///
/// A deployment scales these out; in one binary they are tasks. More than one
/// because a single worker would serialise a generation's replicates through one
/// provider connection, and fewer than many because each holds a provider client.
const WORKERS: usize = 4;

/// How long an idle worker waits before asking the queue again. Long enough that an
/// empty queue costs nothing, short enough that a submitted job starts promptly.
const IDLE_MS: u64 = 250;

/// How often the archive replay republishes how far it has read.
///
/// The fold runs for minutes on a shard with a thousand archive commits and this
/// node serves while it does, so the figure has to move; once a second is faster
/// than anyone reads it and costs one lock per second against a fold that holds the
/// lock for none of it.
const PROGRESS_MS: u64 = 1_000;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let config = match load_config(&args) {
        Ok(config) => config,
        Err(error) => {
            // A config that half-parses is a deployment that behaves in a way
            // nobody wrote down, so this is fatal rather than a warning.
            eprintln!("s1: {error}");
            eprintln!("usage: agent-s1 --config <file.toml> | --dev <dir>");
            std::process::exit(2);
        }
    };
    // A config this build cannot honour is a refusal, not a warning: starting with
    // Postgres in the file and the state in memory is the failure mode the
    // validator exists to prevent.
    let unwired = agent_s1::backends::unbindable(&config);
    if !unwired.is_empty() {
        eprintln!(
            "s1: this build cannot bind {}: the component behind it exists (C4, \
             C5/C8) but this binary does not construct it",
            unwired.join(", ")
        );
        eprintln!("s1: refusing to start rather than keeping that state in memory");
        std::process::exit(2);
    }
    eprintln!(
        "s1: node {} on {} ({:?} profile, external services: {})",
        config.node,
        config.bind,
        config.profile,
        config.needs_external_services()
    );
    if let Some(root) = &config.web_root {
        eprintln!("s1: serving the web interface from {}", root.display());
    } else {
        eprintln!("s1: headless (no web_root configured)");
    }

    // The store, before anything serves: a service that opened its backends lazily
    // would answer requests for however long it took to discover it could not.
    let secrets = agent_s1::backends::Secrets::from_env();
    let store = match agent_s1::backends::open(&config, &secrets).await {
        Ok(store) => store,
        Err(error) => {
            eprintln!("s1: cannot open the store: {error}");
            std::process::exit(2);
        }
    };
    eprintln!(
        "s1: store open ({:?} objects, {:?} log)",
        config.store.backend, config.control.backend
    );

    let bind = config.bind.clone();
    let web_root = config.web_root.clone();
    let node = config.node.clone();
    let search_config = config.search.clone();
    let otel_config = config.otel.clone();
    let connections = config.connections.clone();
    // Said out loud in every result: a number produced under weaker isolation than
    // a deployment expects is something someone has to be able to notice.
    let isolation = format!("{:?}", config.driver.isolation).to_lowercase();
    let mut service = Service::new(config);
    // The dev profile's tokens, printed once at start. A real deployment resolves
    // humans through OIDC and never holds a token at all.
    if service.config.auth.mode == agent_s1::config::AuthMode::StaticTokens {
        for (id, role, token) in [
            ("dev-viewer", Role::Viewer, "dev-viewer-token"),
            ("dev-operator", Role::Operator, "dev-operator-token"),
            ("dev-approver", Role::Approver, "dev-approver-token"),
            ("dev-admin", Role::Admin, "dev-admin-token"),
        ] {
            service.identities.add_user(id, role, token);
            eprintln!("s1: dev token for {role:?}: {token}");
        }
    }
    for (instance, key) in service.config.auth.instance_keys.clone() {
        service.register_instance(&instance, &key);
        eprintln!("s1: registered telemetry instance {instance}");
    }

    // The OTel exporter, if a collector is configured. Built before anything serves,
    // so a bad endpoint fails the start rather than the first envelope.
    if let Some(otel) = &otel_config {
        let counters = Arc::new(agent_s1::otel::Counters::default());
        match agent_s1::otel::exporter(&otel.endpoint, Arc::clone(&counters)) {
            Ok((sink, exporter)) => {
                service.otel = Some(Box::new(sink));
                tokio::spawn(exporter.run());
                eprintln!("s1: exporting telemetry to {}", otel.endpoint);
            }
            Err(error) => {
                eprintln!("s1: cannot export to {}: {error}", otel.endpoint);
                std::process::exit(2);
            }
        }
    } else {
        eprintln!("s1: telemetry export is off (no collector configured)");
    }

    let service = Arc::new(Mutex::new(service));
    let shard = DEV_SHARD.to_owned();

    // Fold the dashboard projections from the log before serving a single request.
    // Without this a restart would show an empty feed over a full log, which is the
    // read model claiming something the source of truth contradicts.
    //
    // **All of it, in pages.** The feed is a bounded ring and keeps the last window
    // on its own, but the projections are counts: reading only the first page would
    // under-count every one of them, and reading only the last would miss the
    // history. Paging is what makes the projection a fold over the whole log.
    let policy_named_by_the_log = {
        let log = StoreLog::new(Arc::clone(&store));
        let mut from = 0u64;
        let mut total = 0usize;
        let mut policy_ref = None;
        loop {
            let page = match log.read(&shard, from, agent_s1::storelog::READ_PAGE).await {
                Ok(page) => page,
                Err(error) => {
                    // Serving over a log it could not read would be serving a guess.
                    eprintln!("s1: cannot read the log of {shard}: {error}");
                    std::process::exit(2);
                }
            };
            if page.is_empty() {
                break;
            }
            from += page.len() as u64;
            total += page.len();
            {
                let mut service = service.lock().await;
                service.replay(&shard, &page);
                // The Optimizer's standing, folded alongside the read models: C9
                // decides whether it may approve a class without a human from its
                // record, and `approve` had neither this nor the gate policy, which
                // is why it answered 503.
                service.optimizer_standing = agent_s1::loops::fold_standing(
                    std::mem::take(&mut service.optimizer_standing),
                    &page,
                    now_ms(),
                );
            }
            // And which gate policy the shard has been judging under. The hash is
            // the log's; the bytes come out of the store below.
            if let Some(named) = agent_s1::loops::fold_policy_ref(&page) {
                policy_ref = Some(named);
            }
            if page.len() < agent_s1::storelog::READ_PAGE {
                break;
            }
        }
        eprintln!("s1: replayed {total} event(s) of {shard} from the log");
        policy_ref
    };

    // **Serve now.** Everything below this line is a fold, and the archive replay
    // is a store read per record a thousand archive commits named — 19 minutes on
    // the compose node's shard, during which this binary used to have no socket
    // open at all. Not a refusal and not a holding page: an empty TCP reply, so the
    // management interface that exists to explain what a node is doing was the one
    // thing that could not load, and `docker compose up` looked like a stack that
    // builds no UI.
    //
    // Three things make serving this early honest rather than merely earlier:
    //
    // * **The store is open and the dashboard projections are folded.** Both are
    //   above: a read here is answered from the log's own fold, not from an empty
    //   struct. Those two stay ahead of the bind, which is why the bind is here and
    //   not at the top of `main`.
    // * **Every route that waits on a fold below says so.** `Service::startup`
    //   carries the phase, and `/archive`, `/promotions` and `/campaigns` name it
    //   instead of serving a part-built projection as a finished one
    //   (`agent_s1::startup`, `web/SPEC.md` rule 6).
    // * **A refusal below is still fatal.** `open_search` exits non-zero on a
    //   misconfigured population exactly as before. The node now answers requests
    //   for the seconds before it does, which is a better failure than a port that
    //   never opens and no message anywhere but stderr.
    //
    // The accept loop is a task and `main` waits on it at the end, so a bind error
    // is still fatal at the point of bind and an accept error still ends the
    // process.
    let serving = serve_on(
        TcpListener::bind(&bind).await?,
        Arc::clone(&service),
        Arc::clone(&store),
        shard.clone(),
        web_root.clone(),
    );
    eprintln!("s1: listening on {bind}");

    // The search loop, if this node runs one. Built before the tick so a
    // misconfigured population fails the start rather than failing quietly on the
    // first generation an hour later.
    let search = match &search_config {
        None => {
            eprintln!("s1: no search configured; this node serves the API only");
            None
        }
        Some(config) => match open_search(&store, config, &connections, &shard, &service).await {
            Ok(loops) => {
                let variations = loops.environment().swarms.len();
                eprintln!(
                    "s1: search ready for population {} over {variations} swarm variation(s) \
                     (generation {}, {} member(s))",
                    config.population,
                    loops.state().generation,
                    loops.state().members().len()
                );
                if variations < agent_optimizer::proposal::SWARM_VARIATIONS as usize {
                    // Said at start-up rather than left to be inferred from a
                    // promotion queue that never fills.
                    eprintln!(
                        "s1: note: a promotion needs {} variations, so this population can be \
                         searched but nothing in it can be proposed",
                        agent_optimizer::proposal::SWARM_VARIATIONS
                    );
                }
                // What the rebuild folded, published before anything serves. Without
                // this `GET /archive` refuses until the first tick publishes a
                // snapshot — and a population that has spent its cost ceiling runs
                // no tick at all, so the one state in which a rebuilt archive is the
                // only thing there is to show was the one state that could not show
                // it.
                if let Some(snapshot) = loops.archive_snapshot(now_ms()) {
                    service.lock().await.search_snapshot = Some(snapshot);
                }
                Some(loops)
            }
            Err(error) => {
                eprintln!("s1: cannot start the search: {error}");
                std::process::exit(2);
            }
        },
    };

    // The gate policy promotions are judged under. **The hash is the log's and the
    // bytes are the store's**: the fold above reports which policy this shard has
    // been judging under, and only when it has judged nothing does the `[search]`
    // section's hash stand in — which C6 then copies into the first proposal, so
    // from that point the log is the authority and the config is only a bootstrap.
    //
    // One policy for the whole service, because the loops gate a candidate and the
    // handler approves it: two policies would make `GET /promotions` report a
    // judgement the approval path refuses to honour, which is what `explain`'s
    // "gated under policy X, in force is Y" line is for.
    let mut search = search;
    // The campaign this node drives, published before the first tick rather than
    // after it: the writer tick is five seconds away, and a `GET /campaigns` in
    // between would read `running: null` on a node whose config declares one — which
    // is the same sentence as a node that declares none.
    if let Some(loops) = search.as_ref()
        && let Some(running) = loops.campaign_snapshot(now_ms())
    {
        service.lock().await.campaign_running = Some(running);
    }
    {
        let bootstrap = search_config.as_ref().map(|c| c.gate_policy.clone());
        if let Some(hash) = policy_named_by_the_log.clone().or(bootstrap) {
            match load_policy(&store, &hash).await {
                Ok(policy) => {
                    eprintln!(
                        "s1: gate policy {} v{} in force ({})",
                        policy.id,
                        policy.version,
                        if policy_named_by_the_log.is_some() {
                            "named by the log"
                        } else {
                            "named by the configuration, until the log names one"
                        }
                    );
                    if let Some(loops) = search.as_mut() {
                        loops.set_gate_policy(policy.clone());
                    }
                    service.lock().await.gate_policy = policy;
                }
                Err(error) => {
                    // Not fatal, and not silent: C9's default stands, which is a
                    // *different* policy with a different hash — so a proposal
                    // naming this one is refused rather than judged under
                    // thresholds nobody wrote down. An operator sees why.
                    eprintln!(
                        "s1: the gate policy {hash} could not be loaded, so nothing can be \
                         promoted under it: {error}"
                    );
                    eprintln!(
                        "s1: put the policy object in the store under that hash, or correct \
                         [search].gate_policy"
                    );
                }
            }
        }
    }

    // The promotion queue, folded from the log. **`/promotions` is already being
    // served**, and answers with this phase's sentence until the fold lands: the
    // route's own `rebuilding` field, because an empty queue and a queue nothing has
    // read yet render as the same empty table.
    //
    // A second pass over the log rather than part of the first, because rebuilding a
    // proposal needs the candidate's Unit and the registry that holds it belongs to
    // the search, which is opened above. A node with no search has no registry to
    // resolve a candidate against and serves no queue — which is honest: it is not
    // the node that judged them.
    if let Some(loops) = search.as_mut() {
        service.lock().await.startup = Some(Startup::at(Phase::RebuildingPromotions));
        let log = StoreLog::new(Arc::clone(&store));
        let mut from = 0u64;
        let mut queued = 0usize;
        loop {
            let page = match log.read(&shard, from, agent_s1::storelog::READ_PAGE).await {
                Ok(page) => page,
                Err(error) => {
                    eprintln!("s1: the promotion queue could not be rebuilt: {error}");
                    break;
                }
            };
            if page.is_empty() {
                break;
            }
            from += page.len() as u64;
            let mut service = service.lock().await;
            queued +=
                agent_s1::promote::replay_queue(&mut service.promotions, loops, &page, now_ms());
            if page.len() < agent_s1::storelog::READ_PAGE {
                break;
            }
        }
        if queued > 0 {
            eprintln!(
                "s1: {queued} promotion proposal(s) rebuilt from the log, {} still pending",
                service.lock().await.promotions.pending().len()
            );
        }
    }

    // Every fold the search feeds has run, so nothing is pending. `None` rather than
    // a `Ready` phase: the absence is the claim, and the routes above read it as
    // "answer normally" without a third state to handle.
    service.lock().await.startup = None;

    // Results travel from the workers to the writer over a channel, because only the
    // lease holder appends. A remote worker would POST them instead; the seam is the
    // same either way, which is why `Writer::apply_result` deduplicates on
    // `(job, attempt)` rather than trusting a sender.
    let (results_tx, mut results_rx) =
        tokio::sync::mpsc::unbounded_channel::<agent_contracts::worker::JobResult>();

    // The run workers. Stateless by construction: each claims a job, runs it and
    // reports: nothing about a run survives in the worker. `WORKERS` of them,
    // because a single worker would serialise a population's whole generation
    // through one provider connection.
    if let Some(env) = search.as_ref().map(|loops| loops.environment()) {
        for n in 0..WORKERS {
            let id = format!("{node}-w{n}");
            let worker_store = Arc::clone(&store);
            let worker_service = Arc::clone(&service);
            let worker_env = Arc::clone(&env);
            let worker_connections = connections.clone();
            let worker_shard = shard.clone();
            let results = results_tx.clone();
            let info = agent_s1::worker::worker_info(&id, &isolation);
            tokio::spawn(async move {
                loop {
                    let now = now_ms();
                    // Claim under the queue's visibility timeout: a worker that
                    // stops heartbeating loses the job and the next attempt runs.
                    let claimed = {
                        let mut service = worker_service.lock().await;
                        let lease = service.config.queue.visibility_timeout_ms;
                        service.queue.claim(&worker_shard, &[], lease, &id, now)
                    };
                    let Some(job) = claimed else {
                        tokio::time::sleep(std::time::Duration::from_millis(IDLE_MS)).await;
                        continue;
                    };
                    match agent_s1::worker::run_job(
                        &worker_store,
                        &worker_env,
                        &worker_connections,
                        &job,
                        &info,
                    )
                    .await
                    {
                        Ok(result) => {
                            if results.send(result).is_err() {
                                // The writer is gone, so there is nothing to report
                                // to and nothing this task can usefully do.
                                return;
                            }
                        }
                        Err(error) => {
                            // An infrastructure fault, not the candidate's: say so
                            // and let the visibility timeout re-queue the job. The
                            // third attempt dead-letters it as `infra_failure`,
                            // which is C10's rule and not this task's to apply.
                            eprintln!("s1: {id}: job {} failed to run: {error}", job.id);
                        }
                    }
                }
            });
        }
        eprintln!("s1: {WORKERS} run worker(s) claiming from {shard}");
    }

    // The writer tick. One task, because the writer is one holder per shard by
    // construction: a second task would be a second writer.
    let ticking = Arc::clone(&service);
    let ticking_store = Arc::clone(&store);
    let tick_shard = shard.clone();
    let mut coordinator = Coordinator::new(MemoryLeases::default(), node.clone(), DEFAULT_TTL_MS);
    tokio::spawn(async move {
        let mut log = StoreLog::new(Arc::clone(&ticking_store));
        let mut writer = Writer::new(tick_shard.clone(), &node);
        let mut last_generation: i64 = 0;
        loop {
            tokio::time::sleep(std::time::Duration::from_millis(TICK_MS)).await;
            let now = now_ms();

            // Take or renew the shard's lease. This is the real one: a
            // compare-and-set on C4's control log that raises the epoch, so the
            // previous holder is fenced out of the log itself.
            let fence = match ticking_store
                .lease(Zone::Inbound, &tick_shard, agent_s1::shards::DEFAULT_TTL_MS)
                .await
            {
                Ok(fence) => fence,
                Err(error) => {
                    // Someone else holds it: do not write, and do not drop what is
                    // in the outbox — the holder's own tick will not have it, but a
                    // later lease will.
                    eprintln!("s1: no lease on {tick_shard}: {error}");
                    continue;
                }
            };

            let mut service = ticking.lock().await;
            // Jobs whose visibility timeout passed go back on the ready list.
            let reclaimed = service.queue.reclaim_expired(now);
            if !reclaimed.is_empty() {
                eprintln!("s1: reclaimed {} expired job leases", reclaimed.len());
            }

            // Results the workers reported. Applied by the writer and nobody else:
            // the queue is at-least-once, so `apply_result` deduplicates on
            // `(job, attempt)` *before* appending rather than after.
            let mut applied = 0;
            // One reborrow through the guard, so the queue and the ledger can be
            // borrowed as the separate fields they are.
            let state = &mut *service;
            while let Ok(result) = results_rx.try_recv() {
                match writer
                    .apply_result(
                        &result,
                        &mut state.queue,
                        &mut state.ledger,
                        &mut log,
                        &fence,
                        now,
                    )
                    .await
                {
                    Ok(outcome) => {
                        if !outcome.duplicate {
                            applied += 1;
                        }
                    }
                    Err(error) => {
                        eprintln!("s1: a result could not be applied: {error}");
                    }
                }
            }
            if applied > 0 {
                eprintln!("s1: applied {applied} job result(s)");
            }

            // One turn of the search, if a search is configured and it is due.
            //
            // **Inside the writer, under the fence, one at a time.** C6's selection
            // step is a single-writer loop: two over one population would vary the
            // same parents twice and commit both.
            if let Some(loops) = search.as_mut() {
                // The store granted the lease; the coordinator mirrors it so its
                // per-loop exclusion is checked against the same epoch C4 verifies.
                coordinator.adopt(&fence, now);
                if now - last_generation >= loops.interval_ms()
                    && search_turn(
                        &ticking_store,
                        &mut service,
                        loops,
                        &mut coordinator,
                        &tick_shard,
                        &fence,
                        now,
                    )
                    .await
                {
                    last_generation = now;
                }
            }

            // The outbox is where handlers leave events for the writer. One batch,
            // because `append_batch` is atomic per batch: a tick's events either
            // all land, consecutively, or none do.
            let drafts = service.take_outbox();
            if drafts.is_empty() {
                continue;
            }
            match writer.append(&drafts, &mut log, &fence).await {
                Ok(head) => {
                    // Read the batch back and fold *that* into the read models,
                    // rather than folding the drafts a second way.
                    //
                    // It costs one read per tick and buys an invariant: the feed a
                    // running service shows and the feed a restarted one rebuilds
                    // are the same projection of the same bytes. Folding the drafts
                    // here instead looked equivalent and was not — it rendered the
                    // actor unprefixed and stamped the tick's clock rather than the
                    // event's, so the feed changed across a restart.
                    let first = head - drafts.len() as u64;
                    match log.read(&tick_shard, first, drafts.len()).await {
                        Ok(events) => {
                            service.replay(&tick_shard, &events);
                            eprintln!(
                                "s1: appended {} event(s) to {tick_shard}, head {head}",
                                events.len()
                            );
                        }
                        Err(error) => {
                            // The batch is committed; only the window is behind,
                            // and the next restart rebuilds it. Not fatal, and not
                            // silent either.
                            eprintln!(
                                "s1: appended to {tick_shard} but could not read it \
                                 back for the feed: {error}"
                            );
                        }
                    }
                }
                Err(error) => {
                    // The batch did not land, so the feed must not show it. Putting
                    // the drafts back is what makes a lost lease a delay rather
                    // than silent data loss.
                    eprintln!("s1: append to {tick_shard} failed: {error}");
                    service.restore_outbox(drafts);
                }
            }
        }
    });

    // The accept loop runs for the life of the process, so waiting on it here is
    // what keeps `main` alive — and an accept error still ends it, with the status
    // it had when the loop was `main`'s own tail.
    serving.await??;
    Ok(())
}

/// Accept connections on an already-bound listener, for as long as the process runs.
///
/// A task rather than the tail of `main`, because the bind happens before the search
/// folds and those folds are the rest of `main`. The listener is passed in bound:
/// a port this node cannot take is a start-up failure and belongs at the point in
/// `main` that reports one, not in a task whose error arrives later.
fn serve_on(
    listener: TcpListener,
    service: Arc<Mutex<Service>>,
    store: Arc<agent_store::Store<agent_store::backend::any::AnyBackend>>,
    shard: ShardId,
    web_root: Option<std::path::PathBuf>,
) -> tokio::task::JoinHandle<std::io::Result<()>> {
    let serving_shard_name: Arc<ShardId> = Arc::new(shard);
    tokio::spawn(async move {
        loop {
            let (stream, _) = listener.accept().await?;
            let io = TokioIo::new(stream);
            let service = Arc::clone(&service);
            let web_root = web_root.clone();
            let serving_store = Arc::clone(&store);
            // The shard this node writes. The store-served reads are per shard — C4's
            // `query` scans one shard's indexes and pages on a cursor inside it — so the
            // name has to reach the handler rather than being guessed from a parameter a
            // caller might not send.
            let serving_shard = Arc::clone(&serving_shard_name);
            tokio::spawn(async move {
                let handler = service_fn(move |request: Request<hyper::body::Incoming>| {
                    let service = Arc::clone(&service);
                    let web_root = web_root.clone();
                    let store = Arc::clone(&serving_store);
                    let shard = Arc::clone(&serving_shard);
                    async move {
                        Ok::<_, std::convert::Infallible>(
                            serve(service, store, shard, web_root, request).await,
                        )
                    }
                });
                if let Err(error) = http1::Builder::new().serve_connection(io, handler).await {
                    eprintln!("s1: connection: {error}");
                }
            });
        }
    })
}

async fn serve(
    service: Arc<Mutex<Service>>,
    store: Arc<agent_store::Store<agent_store::backend::any::AnyBackend>>,
    shard: Arc<ShardId>,
    web_root: Option<std::path::PathBuf>,
    request: Request<hyper::body::Incoming>,
) -> Response<Full<Bytes>> {
    let method = request.method().as_str().to_owned();
    // **With the query**, because the query is part of what a handler is given:
    // `Route::parse` strips it to match segments, and the filter grammars read it
    // back off the same string — `Service::handle` for `/events`, `request_cursor`
    // for the stream's `since`. `uri().path()` drops it, so every documented event
    // filter was silently ignored (`?kind=committed` answered with every kind) and
    // the stream resumed from zero whatever cursor a client sent.
    let path = request
        .uri()
        .path_and_query()
        .map(|both| both.as_str().to_owned())
        .unwrap_or_else(|| request.uri().path().to_owned());
    let token = request
        .headers()
        .get("authorization")
        .and_then(|value| value.to_str().ok())
        .map(|value| value.trim_start_matches("Bearer ").to_owned());
    let body = request
        .into_body()
        .collect()
        .await
        .map(|collected| collected.to_bytes())
        .unwrap_or_default();

    let route = Route::parse(&method, &path);

    // The two routes that read C4's genealogy and objects directly.
    //
    // Served here rather than in `Service::dispatch` because the store is async and
    // a handler is not — and because a lineage view assembled from the read models
    // would be a different claim than the log's. Admission is still the service's:
    // `admit_read` applies the same route table, token table and roles.
    if let Route::GetLineage(root) | Route::GetUnit(root) = &route {
        let now = now_ms();
        if let Err(error) = service
            .lock()
            .await
            .admit_read(&route, token.as_deref(), now)
        {
            return json(
                status_of(&error),
                &agent_s1::api::ApiResponse::error(&error).body,
            );
        }
        let answered = match &route {
            Route::GetLineage(_) => lineage_of(&store, root).await,
            _ => unit_of(&store, root).await,
        };
        return match answered {
            Ok(body) => json(StatusCode::OK, &body),
            Err(error) => json(
                status_of(&error),
                &agent_s1::api::ApiResponse::error(&error).body,
            ),
        };
    }

    // The policy this shard's log names, out of the log and the store.
    //
    // Here rather than in the dispatcher for the two reasons the reads above are:
    // the fold is a paged log read and the bytes behind the hash are a store read,
    // both async. And for a third that is this route's own — the checkpoint's bytes
    // are re-hashed against the id the log named, and a verification a synchronous
    // handler could not perform would have to be reported as an absence, which is
    // the one answer a policy that does not verify must not get.
    if route == Route::Rl {
        let now = now_ms();
        if let Err(error) = service
            .lock()
            .await
            .admit_read(&route, token.as_deref(), now)
        {
            return json(
                status_of(&error),
                &agent_s1::api::ApiResponse::error(&error).body,
            );
        }
        let log = StoreLog::new(Arc::clone(&store));
        return match agent_s1::rl::state(&log, &shard, now).await {
            Ok(state) => json(
                StatusCode::OK,
                &serde_json::to_value(&state).unwrap_or_default(),
            ),
            Err(error) => json(
                status_of(&error),
                &agent_s1::api::ApiResponse::error(&error).body,
            ),
        };
    }

    // The deeper event query, out of C4's own indexes.
    //
    // `crates/s1/src/service.rs` says what to do when the feed reports a filter it
    // cannot honour — "a filter this window cannot honour is a query for the store"
    // — and until this route existed there was nowhere to do it, so Audit could only
    // ever show the last `feed::WINDOW` events. Served here because `Store::query`
    // is async and because the shard it scans is this node's, not a parameter.
    if route == Route::EventsHistory {
        let now = now_ms();
        if let Err(error) = service
            .lock()
            .await
            .admit_read(&route, token.as_deref(), now)
        {
            return json(
                status_of(&error),
                &agent_s1::api::ApiResponse::error(&error).body,
            );
        }
        let query = path.split_once('?').map(|(_, q)| q).unwrap_or("");
        return match agent_s1::feed::history(&store, &shard, query, now).await {
            Ok(body) => json(StatusCode::OK, &body),
            Err(error) => json(
                status_of(&error),
                &agent_s1::api::ApiResponse::error(&error).body,
            ),
        };
    }

    if let Route::Asset(requested) = &route {
        return match assets::resolve(web_root.as_deref(), requested) {
            Ok(asset) => match std::fs::read(&asset.path) {
                Ok(bytes) => Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", asset.content_type)
                    .body(Full::new(Bytes::from(bytes)))
                    .expect("a valid response"),
                Err(error) => text(StatusCode::INTERNAL_SERVER_ERROR, &format!("{error}")),
            },
            // No UI built, or none configured: say so on the page rather than
            // serving a blank 404 that looks like a broken service.
            Err(_) if requested == "index.html" || !requested.contains('.') => Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "text/html; charset=utf-8")
                .body(Full::new(Bytes::from_static(
                    assets::UNBUILT_PAGE.as_bytes(),
                )))
                .expect("a valid response"),
            Err(error) => text(
                StatusCode::from_u16(error.status()).unwrap(),
                &format!("{error}"),
            ),
        };
    }

    // The event stream owns its connection, so it is served here rather than by a
    // handler: a handler returning a body cannot hold one open.
    //
    // **Admission is still the service's.** Being served here is a statement about
    // who holds the connection, not about who may read it: this interception used to
    // reach `stream_events` directly, and because `api::admit` was never consulted
    // the whole event log was readable with no credential at all. The route is not
    // public — `api::routes` gives it `Action::Read` — so it is admitted exactly like
    // the two store-served reads above.
    if route == Route::SubscribeEvents {
        let now = now_ms();
        if let Err(error) = service
            .lock()
            .await
            .admit_read(&route, token.as_deref(), now)
        {
            return json(
                status_of(&error),
                &agent_s1::api::ApiResponse::error(&error).body,
            );
        }
        return stream_events(service, request_cursor(&path)).await;
    }

    let parsed = if body.is_empty() {
        serde_json::Value::Object(serde_json::Map::new())
    } else {
        match serde_json::from_slice(&body) {
            Ok(value) => value,
            Err(error) => {
                return json(
                    StatusCode::BAD_REQUEST,
                    &serde_json::json!({"error": {"detail": format!("{error}")}}),
                );
            }
        }
    };

    let response = service
        .lock()
        .await
        .handle(&method, &path, token.as_deref(), &parsed, now_ms());
    json(
        StatusCode::from_u16(response.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
        &response.body,
    )
}

/// Where a client wants to resume from: the `since` parameter.
///
/// **Not `Last-Event-ID`.** This said it read that header and never did, so every
/// reconnect restarted at zero and replayed the ring. The client owns its cursor and
/// sends it back on `since`, which is the one of the two this function has ever
/// honoured; a header read can be added when there is a client that needs it.
fn request_cursor(path: &str) -> u64 {
    path.split_once('?')
        .map(|(_, query)| query)
        .unwrap_or("")
        .split('&')
        .filter_map(|pair| pair.split_once('='))
        .find(|(key, _)| *key == "since")
        .and_then(|(_, value)| value.parse().ok())
        .unwrap_or(0)
}

/// One SSE response.
///
/// Bounded in time rather than open forever: the browser's `EventSource`
/// reconnects on its own with `Last-Event-ID`, and a stream that never ended would
/// hold a connection through a deploy. A client that falls behind the ring gets a
/// `lagged` event rather than a silent gap.
async fn stream_events(service: Arc<Mutex<Service>>, since: u64) -> Response<Full<Bytes>> {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    let mut cursor = since;
    let mut body = String::new();
    loop {
        {
            let guard = service.lock().await;
            let page = guard.feed.query(cursor, &default_filter(), 200);
            if page.lagged {
                body.push_str(&agent_s1::feed::sse_lagged(page.oldest));
            }
            for (offset, line) in page.lines.iter().enumerate() {
                body.push_str(&agent_s1::feed::sse_frame(line, cursor + offset as u64 + 1));
            }
            cursor = page.cursor;
        }
        if !body.is_empty() || std::time::Instant::now() >= deadline {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(STREAM_POLL_MS)).await;
    }
    if body.is_empty() {
        // A heartbeat comment, so an idle feed keeps the connection honest rather
        // than looking like a failure.
        body.push_str(": heartbeat\n\n");
    }
    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-store")
        .body(Full::new(Bytes::from(body)))
        .expect("a valid response")
}

fn default_filter() -> agent_contracts::store::EventFilter {
    agent_s1::feed::filter_from_query("").0
}

fn json(status: StatusCode, body: &serde_json::Value) -> Response<Full<Bytes>> {
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        // The API is for the UI and for scripts; a browser from another origin is
        // not a client, so there is no permissive CORS header here.
        .body(Full::new(Bytes::from(body.to_string())))
        .expect("a valid response")
}

fn text(status: StatusCode, body: &str) -> Response<Full<Bytes>> {
    Response::builder()
        .status(status)
        .header("content-type", "text/plain; charset=utf-8")
        .body(Full::new(Bytes::from(body.to_owned())))
        .expect("a valid response")
}

fn load_config(args: &[String]) -> Result<Config, agent_s1::S1Error> {
    let env: BTreeMap<String, String> = std::env::vars().collect();
    // One flag, with its value: the parse is a match rather than a loop so an
    // unknown argument is a refusal rather than being skipped.
    match args.get(1).map(String::as_str) {
        Some("--config") => {
            let index = 1;
            {
                let path = args
                    .get(index + 1)
                    .ok_or_else(|| agent_s1::S1Error::config("--config", "needs a path"))?;
                let text = std::fs::read_to_string(path)
                    .map_err(|e| agent_s1::S1Error::config("--config", format!("{path}: {e}")))?;
                Config::from_toml(&text)?.with_env(&env)
            }
        }
        Some("--dev") => {
            let index = 1;
            {
                let root = args
                    .get(index + 1)
                    .ok_or_else(|| agent_s1::S1Error::config("--dev", "needs a directory"))?;
                Config::dev(std::path::PathBuf::from(root)).with_env(&env)
            }
        }
        Some(other) => Err(agent_s1::S1Error::config(
            "argv",
            format!("unknown argument {other:?}"),
        )),
        None => Err(agent_s1::S1Error::config(
            "argv",
            "no configuration: pass --config or --dev",
        )),
    }
}

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// One turn of the search, inside the writer and under its fence.
///
/// **Which loop runs is not a choice between equals.** When the population has a
/// campaign, C7 drives C6 — a campaign's slices *are* generations — so running the
/// selection step beside it would be two selections over one population, which is
/// exactly what the single-writer rule exists to prevent. `Coordinator::begin`
/// excludes a loop from a second copy of itself, not from the loop that drives it,
/// so the choice is made here and the claim names which one ran.
///
/// Everything after the loop is the same either way, and that is the point of
/// having one function: the objects a turn minted are stored **before** the events
/// that name them, the genealogy after the objects and before the events, the
/// proposals are queued and gated, and the archive commit runs last over what the
/// turn measured. A campaign path that persisted any of it differently would make
/// the log mean two things.
///
/// Returns whether a turn ran, so the interval is only advanced when one did.
async fn search_turn<B: agent_s1::shards::LeaseBackend>(
    store: &Arc<agent_store::Store<agent_store::backend::any::AnyBackend>>,
    service: &mut Service,
    loops: &mut Loops,
    coordinator: &mut Coordinator<B>,
    shard: &agent_contracts::types::ShardId,
    fence: &agent_contracts::types::Fence,
    now: i64,
) -> bool {
    // The budget position first, because it decides whether there is a generation
    // to run at all — and because it is the one fact that makes a finished search
    // readable as finished.
    //
    // A population whose cost ceiling is reached cannot vary anything:
    // `agent_optimizer::step` breaks out of every offspring slot on
    // `PopulationState::exhausted`, so the generation evaluates nothing, commits
    // nothing and places nothing. Running it anyway appended a `generation` event
    // with three zeroes in it every tick, for ever — a log that grows without
    // carrying information, and a counter that climbs while nothing happens. That
    // is what made an exhausted search look like a broken one.
    //
    // So the turn stops here, says so once, and publishes the figure. The archive
    // snapshot is still published: the view holds whatever this writer filled, and
    // a `503` here would turn a finished search into a route that refuses.
    let status = loops.search_status();
    let first_time = status.exhausted
        && !service
            .search_status
            .as_ref()
            .is_some_and(|previous| previous.exhausted);
    let exhausted = status.exhausted;
    service.search_status = Some(status);
    if exhausted {
        if first_time {
            eprintln!(
                "s1: the population has spent its cost ceiling ({:.4} of {:.4} \
                 configured) at generation {}. No further generation will vary \
                 anything and the archive will take no new cell; raise \
                 `[search].budget_cost` to continue the search. This is the \
                 configured end of it, not a fault.",
                status.spent.cost, status.ceiling.cost, status.generation,
            );
        }
        if let Some(snapshot) = loops.archive_snapshot(now) {
            service.search_snapshot = Some(snapshot);
        }
        // And the campaign, for the same reason the archive is still published: a
        // finished search is not a campaign that disappeared, and a route that
        // stopped answering here would make the end of the search look like the
        // loss of the campaign.
        service.campaign_running = loops.campaign_snapshot(now);
        return false;
    }

    let which = if loops.has_campaign() {
        WriterLoop::MetaOptimizerUpdate
    } else {
        WriterLoop::Selection
    };
    // The in-process claim; the store's fence is what stops another *node*, and the
    // two are not the same guarantee. Either the lease lapsed or the loop is still
    // running: both are reasons to wait, not to force it.
    let Some(_claim) = coordinator.begin(shard, which, now) else {
        return false;
    };
    loops.set_fence(fence.clone());
    let outcome = match which {
        WriterLoop::MetaOptimizerUpdate => loops.meta_optimizer_step(shard),
        _ => loops.selection_step(shard),
    };
    coordinator.end(shard, which);
    // What the campaign now stands at, published before the turn's outcome is
    // examined: a step that failed still changed what the campaign has spent and
    // what its policy has learned, and a reader asking why it failed needs the
    // state it failed in rather than the state before it.
    service.campaign_running = loops.campaign_snapshot(now);
    let produced = match outcome {
        Ok(produced) => produced,
        Err(error) => {
            eprintln!("s1: {} failed: {error}", which.as_str());
            return true;
        }
    };

    // The objects the turn minted go in **before** the events that name them: an
    // event referencing a Unit the store does not hold is a dangling reference, and
    // the log is the thing other components read.
    match persist_objects(store, loops).await {
        Ok(n) if n > 0 => eprintln!("s1: stored {n} new object(s)"),
        Ok(_) => {}
        Err(error) => {
            // The events are dropped with the objects. Appending them over objects
            // that are not there would be worse than losing a generation.
            eprintln!(
                "s1: a generation's objects could not be stored, so its events are \
                 not appended: {error}"
            );
            return true;
        }
    }
    // Then the genealogy, which needs the objects to exist and the events to not yet
    // reference a child with no lineage. Without this every candidate is its own
    // lineage root.
    match persist_links(store, loops, fence).await {
        Ok(n) if n > 0 => eprintln!("s1: linked {n} child(ren)"),
        Ok(_) => {}
        Err(error) => {
            eprintln!("s1: a generation's genealogy could not be written: {error}")
        }
    }
    // Candidates the turn proposed: queued, judged, and their verdicts recorded —
    // and the `gate_result` drafts it hands back go in the outbox with the turn's
    // own events, so the judgement is in the log and not only in this process's
    // memory.
    let judged =
        agent_s1::promote::queue_proposals(&mut service.promotions, loops, &produced.events, now);
    // Into the outbox, so they are appended by the one path that appends.
    service.extend_outbox(produced.events);
    service.extend_outbox(judged);

    // Then the archive, over what this turn measured. Its own single-writer loop,
    // claimed separately: an archive commit is not a selection, and it replaces
    // elites, which is a decision about the population. It runs **after** the
    // objects are stored and after the events that commit them are queued, so an
    // `elite_replaced` never names a Unit a reader cannot resolve.
    if loops.has_archive()
        && let Some(_claim) = coordinator.begin(shard, WriterLoop::ArchiveCommit, now)
    {
        // The records the commit will decide on, stored **before** it runs. The
        // commit appends an `archive_recorded` naming each one by address, and an
        // event naming an object the store does not hold is a dangling reference —
        // the same ordering the minted objects go in under, for the same reason.
        //
        // **The commit is skipped when they will not store, not its events.** The
        // view is already mutated by the time a draft exists, so dropping the drafts
        // would leave this process holding cells the log cannot name and the next
        // restart rebuilding a different archive.
        if let Err(error) = persist_records(store, loops).await {
            coordinator.end(shard, WriterLoop::ArchiveCommit);
            eprintln!(
                "s1: a generation's archive records could not be stored, so the \
                 archive commit did not run: {error}"
            );
            return true;
        }
        let committed = loops.archive_commit(shard);
        coordinator.end(shard, WriterLoop::ArchiveCommit);
        match committed {
            Ok(produced) => {
                // The cells, not the events: every commit now also appends one
                // `archive_recorded`, which is the generation boundary and not a
                // cell, so counting drafts would report a turn that took nothing as
                // having taken one.
                let cells = produced
                    .events
                    .iter()
                    .filter(|draft| draft.kind == "elite_replaced")
                    .count();
                if cells > 0 {
                    eprintln!("s1: the archive took {cells} cell(s) this turn");
                }
                service.extend_outbox(produced.events);
            }
            Err(error) => eprintln!("s1: the archive commit failed: {error}"),
        }
        // Then publish what the view now holds, so `GET /archive` has something to
        // serve. Here rather than in the handler: the view belongs to this task,
        // and a read that locked it would contend with the selection step for the
        // lock the generation needs. Published even when the commit failed —
        // the view is still the one this writer filled, and `as_of` says when it
        // was read.
        if let Some(snapshot) = loops.archive_snapshot(now) {
            service.search_snapshot = Some(snapshot);
        }
    }
    true
}

/// Build the search loops for this node's shard.
///
/// Three reads, in this order: the environment (one Swarm hash fixes the workload
/// and the metrics), the population's own log (membership is a fold of `committed`,
/// `retired` and `quarantined`, never configuration), and the closure of whatever
/// members that fold left standing.
async fn open_search(
    store: &Arc<agent_store::Store<agent_store::backend::any::AnyBackend>>,
    config: &SearchConfig,
    connections: &[agent_s1::config::ConnectionConfig],
    shard: &str,
    service: &Arc<Mutex<Service>>,
) -> Result<Loops, Box<dyn std::error::Error>> {
    // This node is already serving (see the bind above), so every phase of what
    // follows is published as it begins rather than inferred from a port that is
    // not open yet.
    service.lock().await.startup = Some(Startup::at(Phase::OpeningSearch));
    let env = agent_s1::evaluate::Environment::load_variations(
        store,
        &config.swarm,
        &config.evaluation,
        price_table_of(store, config).await?,
    )
    .await?;

    let population = agent_contracts::types::Population {
        id: config.population.clone(),
        kind: "agent".to_owned(),
        level: POPULATION_LEVEL,
        shard: shard.to_owned(),
    };
    let mut state = agent_s1::loops::bootstrap_state(
        population,
        config.config_ref.clone(),
        config.seeds.clone(),
    );

    // Fold the log over the seed set, in pages. A writer that skipped this would
    // select over the seeds again and re-commit candidates already retired.
    let log = StoreLog::new(Arc::clone(store));
    let shard_id = shard.to_owned();
    let mut from = 0u64;
    loop {
        let page = log
            .read(&shard_id, from, agent_s1::storelog::READ_PAGE)
            .await?;
        if page.is_empty() {
            break;
        }
        from += page.len() as u64;
        state = agent_s1::loops::replay_state(state, &page);
        if page.len() < agent_s1::storelog::READ_PAGE {
            break;
        }
    }

    // The closure of the surviving members, which is what a step resolves against.
    let mut registry = agent_library::registry::InMemoryRegistry::new();
    for member in state.members().into_iter().cloned().collect::<Vec<_>>() {
        let loaded = agent_s1::closure::load(store, &member).await?;
        for id in &loaded.visited {
            if let Some(unit) = agent_library::registry::Resolver::unit(&loaded.registry, id) {
                let _ = registry.put_unit(unit.clone());
            } else if let Some(primitive) =
                agent_library::registry::Resolver::primitive(&loaded.registry, id)
            {
                let _ = registry.put(primitive.clone());
            }
        }
    }

    // How many variations actually loaded, not how many were asked for.
    let settings = agent_s1::loops::search_settings(config, env.swarms.len());
    // Replaced by the real one on every tick; this is only a placeholder so the
    // loops can be constructed before the first lease is taken.
    let fence = agent_contracts::types::Fence {
        shard: shard.to_owned(),
        epoch: 0,
    };
    let mut loops = Loops::new(
        Arc::new(env),
        connections.to_vec(),
        registry,
        state,
        settings,
        fence,
    )?;

    // The archive, if the population has one. One island per seed lineage is C5's
    // own assignment, so the number comes from the seed set rather than from a
    // second config key that could disagree with it.
    if let Some(archive) = &config.archive {
        let view = agent_s1::archive::open(
            store,
            archive,
            POPULATION_LEVEL,
            config.seeds.len().max(1) as u32,
        )
        .await?;
        eprintln!(
            "s1: archive {} over {} cell(s) of descriptor space",
            view.spec().id,
            view.coverage().total
        );
        let spec = view.spec().id.clone();
        loops.with_archive(view);
        service.lock().await.startup = Some(Startup::at(Phase::FoldingArchive));
        // And then the fold that makes it a projection rather than a cache of this
        // process's own run. Before this, a restarted writer served 1920 cells with
        // nothing in any of them over a population of a thousand generations, and
        // `GET /archive`'s coverage could only ever mean "since this writer
        // started".
        rebuild_archive(store, &mut loops, &shard_id, &spec, service).await?;
    }

    // The campaign, if C7 drives this population. Built at start-up so a campaign
    // naming a method this service cannot run — `rl` without a trained policy — or
    // a budget it cannot account fails the start rather than the first tick.
    if let Some(declared) = &config.campaign {
        let campaign =
            agent_s1::campaign::of(config, declared, &shard.to_owned(), POPULATION_LEVEL)?;
        agent_meta_optimizer::campaign::method_for(&campaign.method, None)
            .map_err(|e| agent_s1::S1Error::config("search.campaign.method", e.to_string()))?;
        eprintln!(
            "s1: campaign {} ({}) under {:?}, budget {}",
            campaign.id, campaign.goal, campaign.method, campaign.budget.cost
        );
        eprintln!(
            "s1: C7 drives C6 for {}: the writer runs campaign slices, not bare \
             generations",
            config.population
        );
        loops.with_campaign(campaign);
    }
    Ok(loops)
}

/// Fold one archive back out of its own log, before anything serves it.
///
/// A third pass over the shard's log, and deliberately not part of the first two:
/// the fold is per `ArchiveSpec` and the spec's id comes from the store by way of
/// the `[search.archive]` section, which is read above. Folding first and filtering
/// after would hold every archive's records for a shard that may carry several.
///
/// **A shortfall in the evidence is reported and never fatal.** A log that names no
/// record is the state of a new population *and* of a log written before the archive
/// recorded what it was shown; refusing to start over the second would be a
/// migration nobody asked for. A record the store cannot produce is one placement
/// this view does not make. In both cases the view is the honest subset and
/// `GET /archive` says which it is — `rebuild.state` and the counts behind it — so
/// the coverage figure is never rounded up to a lifetime claim it cannot support.
///
/// What *is* fatal is the replay refusing outright: an environment that names no
/// definition for the metric the archive selects on cannot decide a cell, now or in
/// any later generation, so it fails the start rather than running a search whose
/// every commit refuses.
async fn rebuild_archive(
    store: &Arc<agent_store::Store<agent_store::backend::any::AnyBackend>>,
    loops: &mut Loops,
    shard: &agent_contracts::types::ShardId,
    spec: &agent_contracts::types::HashId,
    service: &Arc<Mutex<Service>>,
) -> Result<(), Box<dyn std::error::Error>> {
    let log = StoreLog::new(Arc::clone(store));
    let mut folded = agent_s1::archive::Folded::default();
    let mut from = 0u64;
    loop {
        let page = log.read(shard, from, agent_s1::storelog::READ_PAGE).await?;
        if page.is_empty() {
            break;
        }
        from += page.len() as u64;
        folded = agent_s1::archive::fold_recorded(folded, spec, &page);
        if page.len() < agent_s1::storelog::READ_PAGE {
            break;
        }
    }
    if folded.unreadable > 0 {
        eprintln!(
            "s1: {} archive_recorded event(s) of {shard} would not parse, so the \
             generations they recorded are not in the rebuilt archive",
            folded.unreadable
        );
    }
    // The dereference, which is the part that takes minutes, published as a
    // fraction while it runs.
    //
    // **A counter and a task rather than a callback.** `replay_input` is async and
    // awaits a store read per pair; a callback that locked the `Service` would make
    // the fold's inner loop contend with every request this node is now serving, for
    // a number nobody reads more than once a second. So the fold increments an
    // atomic it knows nothing else about, and one task copies it into the published
    // phase on a timer.
    let named = folded
        .commits
        .iter()
        .map(|commit| commit.shown.len() as u64)
        .sum::<u64>();
    let resolved = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let reporting = {
        let resolved = Arc::clone(&resolved);
        let service = Arc::clone(service);
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(std::time::Duration::from_millis(PROGRESS_MS)).await;
                let mut service = service.lock().await;
                // Only ever a refinement of the phase this fold is in: a start-up
                // that has moved on is not overwritten by a timer that has not
                // noticed, which it could not be anyway — the task is stopped below
                // before the next phase is published — and this makes that ordering
                // a property of the code rather than of the schedule.
                if let Some(startup) = service.startup.as_mut()
                    && startup.phase == Phase::FoldingArchive
                {
                    startup.archive_named = Some(named);
                    startup.archive_resolved =
                        Some(resolved.load(std::sync::atomic::Ordering::Relaxed));
                }
            }
        })
    };
    let input = agent_s1::archive::replay_input(store.as_ref(), folded, &resolved).await;
    reporting.abort();

    // And the second half: the same records shown to the view through the same
    // `rebuild::apply` a live commit uses. Synchronous arithmetic rather than store
    // reads, and on a shard of this size the longest single stretch of the boot — so
    // it is published the same way, over its own total. Its own, because `input`
    // carries only the pairs that dereferenced: counting against the first phase's
    // denominator would leave the figure short of it by exactly the shortfall.
    //
    // It blocks this thread and not the runtime's workers, which is why the
    // reporting task below still ticks and why this node answers requests
    // throughout.
    let applying = input.commits.iter().map(|c| c.len() as u64).sum::<u64>();
    let applied = Arc::new(std::sync::atomic::AtomicU64::new(0));
    // The phase before the task that refines it, so the task's first tick cannot
    // land on the previous phase and republish its numbers under this one.
    service.lock().await.startup = Some(Startup::at(Phase::ReplayingArchive));
    let reporting = {
        let applied = Arc::clone(&applied);
        let service = Arc::clone(service);
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(std::time::Duration::from_millis(PROGRESS_MS)).await;
                let mut service = service.lock().await;
                if let Some(startup) = service.startup.as_mut()
                    && startup.phase == Phase::ReplayingArchive
                {
                    startup.archive_named = Some(applying);
                    startup.archive_resolved =
                        Some(applied.load(std::sync::atomic::Ordering::Relaxed));
                }
            }
        })
    };
    let outcome = loops.rebuild_archive(&input, &applied);
    reporting.abort();
    outcome?;
    let rebuild = loops.archive_rebuild();
    match rebuild.state {
        agent_s1::archive::RebuildState::Empty => eprintln!(
            "s1: the log of {shard} names no archive record for {spec}, so the archive \
             starts empty and its coverage means \"since this writer started\". \
             {} record(s) in that log belong to another archive spec",
            rebuild.under_other_spec
        ),
        agent_s1::archive::RebuildState::Partial => eprintln!(
            "s1: the archive is rebuilt in part: {} of {} record(s) over {} \
             generation(s) replayed, {} could not be dereferenced. Its coverage is \
             not lifetime coverage and says so",
            rebuild.shown, rebuild.named, rebuild.generations, rebuild.missing
        ),
        agent_s1::archive::RebuildState::Rebuilt => eprintln!(
            "s1: the archive is rebuilt from the log of {shard}: {} record(s) over {} \
             generation(s) through seq {}, {} occupied cell(s)",
            rebuild.shown,
            rebuild.generations,
            rebuild.through_seq,
            loops.archive_snapshot(0).map_or(0, |s| s.coverage.occupied),
        ),
    }
    Ok(())
}

/// The price table a run is costed under, read from the store by hash.
///
/// Not built here and not taken from config inline: C3 refuses a comparison
/// spanning two tables because cheap-model substitution would look like a win, so
/// the table is an object both sides of a comparison name. A table that is absent
/// is a refusal rather than an empty one — costing everything at zero and calling
/// the result a saving is the failure worth preventing.
async fn price_table_of(
    store: &Arc<agent_store::Store<agent_store::backend::any::AnyBackend>>,
    config: &SearchConfig,
) -> Result<agent_contracts::types::PriceTable, Box<dyn std::error::Error>> {
    let bytes = store
        .get(agent_contracts::store::Zone::Inbound, &config.price_table)
        .await?;
    let value = agent_core::canon::parse_object(agent_core::canon::DomainTag::PriceTable, &bytes)
        .map_err(|d| d.message)?;
    let mut table: agent_contracts::types::PriceTable = serde_json::from_value(value)?;
    // The identity is the address, as for every other object.
    table.id = config.price_table.clone();
    Ok(table)
}

/// The gate policy at one hash, out of the store.
///
/// Read the same way the price table is: the object's bytes, parsed under their
/// domain tag, with the identity taken from the address. The digest is verified
/// against that address in [`agent_s1::promote::policy_of`], because a policy whose
/// content does not match the hash every gate result names would break the one
/// chain that makes "the thresholds were not lowered" checkable.
async fn load_policy(
    store: &Arc<agent_store::Store<agent_store::backend::any::AnyBackend>>,
    hash: &agent_contracts::types::HashId,
) -> Result<agent_promotion::policy::GatePolicy, Box<dyn std::error::Error>> {
    let bytes = store
        .get(agent_contracts::store::Zone::Inbound, hash)
        .await?;
    Ok(agent_s1::promote::policy_of(hash, &bytes)?)
}

/// Put the objects a generation minted, before the events that name them.
async fn persist_objects(
    store: &Arc<agent_store::Store<agent_store::backend::any::AnyBackend>>,
    loops: &mut Loops,
) -> Result<usize, Box<dyn std::error::Error + Send + Sync>> {
    let objects = loops.new_objects()?;
    let n = objects.len();
    for object in objects {
        let bytes =
            agent_core::canon::object_bytes(object.tag, &object.value).map_err(|d| d.message)?;
        store
            .put_verified(agent_contracts::store::Zone::Inbound, &object.id, &bytes)
            .await?;
    }
    // The policy a campaign step learned, under the same rule as every other object
    // a turn minted: stored **here**, before the caller queues the events, because
    // `meta_optimizer_step` appends an `rl_policy_checkpoint` naming it and an event
    // naming an object the store does not hold is a dangling reference — and the
    // restart that followed it would refuse the campaign it was told to run.
    if let Some(checkpoint) = loops.take_checkpoint() {
        let id = agent_s1::rl::put(store.as_ref(), &checkpoint).await?;
        eprintln!("s1: checkpointed the policy as {id}");
    }
    Ok(n)
}

/// Put the `Evaluated` records the archive commit will be decided on.
///
/// Separate from [`persist_objects`] because it runs at a different point: the
/// minted Units go in before the generation's own events, and these go in after
/// them and before the archive's. Both are the same rule — an object before the
/// event that names it — applied to the two things one turn mints.
///
/// `put_verified`, so a record whose bytes do not hash to the address the event will
/// name is refused here rather than stored under an address no reader resolves.
async fn persist_records(
    store: &Arc<agent_store::Store<agent_store::backend::any::AnyBackend>>,
    loops: &mut Loops,
) -> Result<usize, Box<dyn std::error::Error + Send + Sync>> {
    let records = loops.archive_records()?;
    let n = records.len();
    for record in records {
        let bytes =
            agent_core::canon::object_bytes(record.tag, &record.value).map_err(|d| d.message)?;
        store
            .put_verified(agent_contracts::store::Zone::Inbound, &record.id, &bytes)
            .await?;
    }
    Ok(n)
}

/// An error's HTTP status, or 500 if it names one that is not a status.
fn status_of(error: &agent_s1::error::S1Error) -> StatusCode {
    StatusCode::from_u16(error.status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR)
}

/// `GET /lineages/{root}`: the genealogy closure, out of C4.
///
/// The full upward closure (`depth = -1`) plus the immediate children, because the
/// question an operator asks of a lineage is "where did this come from, and what
/// came of it". Not assembled from the read models: a projection that silently
/// showed less than the log would be a different claim.
async fn lineage_of(
    store: &Arc<agent_store::Store<agent_store::backend::any::AnyBackend>>,
    root: &str,
) -> Result<serde_json::Value, agent_s1::error::S1Error> {
    use agent_contracts::store::Zone;
    let id = agent_contracts::types::HashId::parse(root)
        .map_err(|_| agent_s1::error::S1Error::bad_request("root", "not a hash"))?;
    let ancestors = store
        .lineage(Zone::Inbound, &id, -1)
        .await
        .map_err(store_unavailable)?;
    let children = store
        .children(Zone::Inbound, &id, 1)
        .await
        .map_err(store_unavailable)?;
    // The lineage root is `parents[0]` followed to the top, which is a different
    // question from "every ancestor" and the one a lineage is named by.
    let lineage_root = store
        .lineage_root(Zone::Inbound, &id)
        .await
        .map_err(store_unavailable)?;
    Ok(serde_json::json!({
        "unit": id,
        "lineage_root": lineage_root,
        "ancestors": ancestors,
        "children": children,
    }))
}

/// `GET /units/{hash}`: the object, out of C4.
///
/// Returned as the canonical value under its own hash, with `hash` filled in from
/// the address it was fetched from — an object's identity is not a field inside it,
/// because a field holding the hash would have to be inside what the hash covers.
async fn unit_of(
    store: &Arc<agent_store::Store<agent_store::backend::any::AnyBackend>>,
    hash: &str,
) -> Result<serde_json::Value, agent_s1::error::S1Error> {
    use agent_contracts::store::Zone;
    let id = agent_contracts::types::HashId::parse(hash)
        .map_err(|_| agent_s1::error::S1Error::bad_request("hash", "not a hash"))?;
    let bytes = store
        .get(Zone::Inbound, &id)
        .await
        .map_err(|_| agent_s1::error::S1Error::not_found("unit", hash))?;
    let tag = [
        agent_core::canon::DomainTag::Unit,
        agent_core::canon::DomainTag::Primitive,
    ]
    .into_iter()
    .find_map(|tag| {
        agent_core::canon::parse_object(tag, &bytes)
            .ok()
            .filter(|value| agent_core::canon::tag_of(value) == Some(tag))
            .map(|value| (tag, value))
    });
    let Some((tag, mut value)) = tag else {
        // Present but not a Unit or a Primitive: a Trace, a dataset, a price table.
        // Said plainly rather than returned as an object of the wrong kind.
        return Err(agent_s1::error::S1Error::bad_request(
            "hash",
            format!("{hash} is in the store but is not a Unit or a Primitive"),
        ));
    };
    if let serde_json::Value::Object(map) = &mut value {
        map.insert("hash".to_owned(), serde_json::json!(id.as_str()));
    }
    Ok(serde_json::json!({
        "kind": format!("{tag:?}").to_lowercase(),
        "object": value,
    }))
}

fn store_unavailable(error: agent_store::error::StoreError) -> agent_s1::error::S1Error {
    agent_s1::error::S1Error::Unavailable {
        detail: error.to_string(),
    }
}

/// Write the genealogy edges a generation produced.
///
/// After the objects and before the events: a link needs its child in the store
/// (C4 refuses one for an absent child), and an event naming a child whose lineage
/// is not yet written would be readable before the thing that explains it.
///
/// A failure here is reported and not fatal: the objects and the events are a
/// generation's result, and the edges can be rebuilt from the `Provenance` the
/// events cite. Refusing to append over a missing *object* is different — that is a
/// dangling reference with nothing to rebuild from.
async fn persist_links(
    store: &Arc<agent_store::Store<agent_store::backend::any::AnyBackend>>,
    loops: &mut Loops,
    fence: &agent_contracts::types::Fence,
) -> Result<usize, Box<dyn std::error::Error + Send + Sync>> {
    let links = loops.take_links();
    let n = links.len();
    for link in links {
        store
            .link(
                agent_contracts::store::Zone::Inbound,
                &link.child,
                &link.parents,
                &link.provenance,
                fence,
            )
            .await?;
    }
    Ok(n)
}
