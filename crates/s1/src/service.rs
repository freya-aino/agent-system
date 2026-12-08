//! The service: the state the API operates on, and the handlers.
//!
//! One aggregate rather than a dozen globals, because almost every handler touches
//! more than one piece — a dispatch is the queue *and* the ledger *and* the kill
//! switch — and the invariants live between them rather than inside any one.
//!
//! **Every handler is a pure function of the state and the request.** The HTTP
//! layer parses and serialises; nothing here knows what a socket is, which is what
//! lets the whole API be tested without one.
//!
//! **A mutation that is replayed does nothing twice.** The idempotency key is
//! checked here, once, for every mutating route, rather than in each handler.

use std::collections::BTreeMap;

use agent_contracts::bundle::DeploymentPolicy;
use agent_contracts::trace_event::{Actor, Event};
use agent_contracts::types::{HashId, JobKind, Timestamp};
use agent_obs::sink::Draft;
use agent_promotion::proposal::Explanation;
use serde_json::{Value, json};

use crate::api::{ApiResponse, Route, admit};
use crate::auth::{InstanceKey, Principal, Role, ServiceToken, User, digest, digests_match};
use crate::budget::{AccountState, BudgetAccount, Ledger};
use crate::config::Config;
use crate::error::{Result, S1Error};
use crate::experiments::{Experiments, Submission};
use crate::feed::{Feed, Line};
use crate::killswitch::{KillSwitches, Scope};
use crate::policy::Draft as PolicyDraft;
use crate::promotions::Promotions;
use crate::queue::{Queue, QueueConfig};
use crate::readmodel::Projections;
use crate::telemetry::{Registry, TelemetrySink};

/// Who this service knows.
#[derive(Debug, Default)]
pub struct Identities {
    pub users: BTreeMap<String, User>,
    pub service_tokens: BTreeMap<String, ServiceToken>,
}

impl Identities {
    /// Resolve a presented token. Compared against stored digests, never against a
    /// stored token, because the service does not have one.
    pub fn resolve(&self, token: &str, now: Timestamp) -> Option<Principal> {
        let presented = digest(token);
        for user in self.users.values() {
            if !user.disabled && digests_match(&user.token_digest, &presented) {
                return Some(Principal::Human {
                    id: user.id.clone(),
                    role: user.role,
                });
            }
        }
        for service in self.service_tokens.values() {
            if digests_match(&service.token_digest, &presented) {
                // An expired service token is not a principal. Short-lived is the
                // point: a leaked worker token stops working on its own.
                if service.expires <= now {
                    return None;
                }
                return Some(Principal::Worker {
                    id: service.worker_id.clone(),
                    shard: service.shard.clone(),
                    job: service.job.clone(),
                });
            }
        }
        None
    }

    /// Register a human. The token is hashed on the way in and the caller keeps
    /// the only copy.
    pub fn add_user(&mut self, id: &str, role: Role, token: &str) {
        self.users.insert(
            id.to_owned(),
            User {
                id: id.to_owned(),
                role,
                token_digest: digest(token),
                disabled: false,
            },
        );
    }

    pub fn add_service_token(&mut self, token: &str, service: ServiceToken) {
        self.service_tokens.insert(
            service.worker_id.clone(),
            ServiceToken {
                token_digest: digest(token),
                ..service
            },
        );
    }
}

/// The submitted experiment, with the jobs it queued.
///
/// The experiment's own fields stay at the top level and `queued` is **added**: a
/// caller that read `id` before still reads it, so making the route do its job did
/// not change what the route says.
fn created_with_jobs(
    experiment: &crate::experiments::Experiment,
    queued: Vec<String>,
    refused: Option<S1Error>,
) -> ApiResponse {
    let mut body = json!(experiment);
    if let Value::Object(map) = &mut body {
        map.insert("queued".to_owned(), json!(queued));
        if let Some(error) = refused {
            // The experiment exists and is visible; the queue refusing is a separate
            // fact, said here rather than by failing the submission and losing it.
            map.insert("not_queued".to_owned(), json!(error.to_string()));
        }
    }
    ApiResponse::created(body)
}

/// Replicates queued when an experiment is submitted.
///
/// Three, which is `SeedPolicy`'s floor: one run is not a measurement, and the
/// paired comparison every decision rests on needs replicates to pair. The
/// Optimizer asks for more when racing says it needs them.
pub const INITIAL_REPLICATES: u64 = 3;

/// The service state.
pub struct Service {
    pub config: Config,
    pub identities: Identities,
    pub experiments: Experiments,
    pub queue: Queue,
    pub ledger: Ledger,
    pub kill: KillSwitches,
    pub promotions: Promotions,
    pub projections: Projections,
    pub sink: TelemetrySink,
    /// The recent-event window the dashboard reads. A projection of the log, and
    /// bounded: the store has the history.
    pub feed: Feed,
    pub instances: Registry,
    pub policy_draft: Option<PolicyDraft>,
    pub policy_in_force: Option<DeploymentPolicy>,
    /// Which policy version each instance has picked up, from telemetry.
    pub policy_adoption: BTreeMap<String, u64>,
    /// Mutations already applied, by idempotency key. Bounded by the control DB in
    /// a real deployment; here it is what makes a replayed POST a no-op.
    applied: BTreeMap<String, Value>,
    /// Events the writer should append. Drained by the writer loop, because an API
    /// handler is not a writer.
    pub outbox: Vec<Draft>,
    /// Rolling drift state per (connection, model) key.
    ///
    /// C12 detects drift from a window of spans and fitness, and the telemetry sink
    /// is where both arrive — so detection belongs here. Keyed, because a baseline
    /// is per pinned model: one that pooled two models would call a switch between
    /// them "drift".
    pub drift: BTreeMap<agent_obs::drift::Key, agent_obs::drift::DriftState>,
    /// Where telemetry is exported, if anywhere.
    ///
    /// `None` is off, and off is the absence of a sink rather than a flag: there is
    /// no code path that exports without one.
    pub otel: Option<Box<dyn crate::wiring::OtelSink>>,
    /// The gate policy promotions are judged against, and the Optimizer's standing.
    ///
    /// Both are folds of the log, loaded by the writer and set here, because a
    /// handler cannot read the store. `approve` and `reject` needed exactly these
    /// two and had neither, which is why they returned 503.
    pub gate_policy: agent_promotion::policy::GatePolicy,
    pub optimizer_standing: agent_promotion::approval::OptimizerStanding,
    /// The archive, as the writer last left it.
    ///
    /// A **snapshot**, published by the writer tick after its archive commit,
    /// because the `View` itself lives inside that task: `handle` is synchronous
    /// and a read that locked the view would contend with C6's selection step for
    /// the lock a generation needs. `None` until a writer has committed once, and
    /// for ever on a node with no search — which the route says rather than
    /// hiding behind an empty archive.
    pub search_snapshot: Option<crate::archive::SearchSnapshot>,
    /// The population's budget position, published by the writer tick.
    ///
    /// `None` on a node with no search. It is here rather than folded in `health`
    /// for the same reason `search_snapshot` is: the `PopulationState` lives in
    /// the writer's task, and a read that locked it would contend with the
    /// selection step.
    pub search_status: Option<crate::loops::SearchStatus>,
    /// The campaign the writer is driving, published by the writer tick.
    ///
    /// The third thing published this way, and for the same reason as the first two:
    /// the `Campaign` lives in the `Loops` inside the writer's task, and a read
    /// that locked it would contend with the campaign step for the lock a slice
    /// needs. `None` where `[search.campaign]` declares nothing.
    ///
    /// **This is the campaign running now, not the campaign's history.** The
    /// history is [`Service::campaigns`], which is a fold of the log.
    pub campaign_running: Option<crate::campaign::Running>,
    /// Every campaign this shard's log names, folded from it.
    ///
    /// A read model like every other here: filled by [`Service::replay`], at
    /// start-up over the whole log in pages and then on every batch the writer reads
    /// back. So a campaign survives a restart, which is what makes
    /// `Route::ListCampaigns` a claim about the deployment rather than about this
    /// process.
    pub campaigns: crate::campaign::Ledger,
    /// What this node's start-up is still doing, or `None` once it has finished.
    ///
    /// **S1 binds its port before the search is built**, so for the length of the
    /// archive replay the read models the search feeds are legitimately empty. An
    /// empty archive, an empty promotion queue and a `running: null` campaign are
    /// each the same sentence as a state that means something else entirely, so
    /// every route whose answer waits on a fold says which phase it is waiting on
    /// rather than serving the part-built projection as a finished one
    /// (`web/SPEC.md` rule 6, and `crate::startup` for why the bind moved).
    ///
    /// `None` is the claim that nothing is pending, which is why there is no
    /// `Ready` phase: the absence says it once instead of every reader handling a
    /// third state.
    pub startup: Option<crate::startup::Startup>,
}

impl Service {
    pub fn new(config: Config) -> Service {
        let queue = Queue::new(QueueConfig {
            max_ready_per_shard: config.max_ready_per_shard,
            max_attempts: config.queue.max_attempts,
            default_lease_ms: config.queue.visibility_timeout_ms,
        });
        Service {
            config,
            identities: Identities::default(),
            experiments: Experiments::new(),
            queue,
            ledger: Ledger::new(),
            kill: KillSwitches::new(),
            promotions: Promotions::new(),
            projections: Projections::new(),
            sink: TelemetrySink::new(),
            feed: Feed::new(),
            instances: Registry::new(),
            policy_draft: None,
            policy_in_force: None,
            policy_adoption: BTreeMap::new(),
            applied: BTreeMap::new(),
            outbox: vec![],
            drift: BTreeMap::new(),
            otel: None,
            // C9's own defaults until the log says otherwise: margin 0.02,
            // stability 3x3, four-eyes on schema changes. A gate policy that was
            // absent rather than default would pass everything.
            gate_policy: agent_promotion::policy::GatePolicy::default(),
            // Empty: the Optimizer has earned nothing until the log shows it has,
            // so every class needs a human until then. That is the right direction
            // to be wrong in.
            optimizer_standing: agent_promotion::approval::OptimizerStanding::default(),
            // Nothing has been committed yet, and an empty snapshot would claim a
            // view exists.
            search_snapshot: None,
            search_status: None,
            campaign_running: None,
            // Empty rather than absent: a log that names no campaign is a readable
            // state, and the route says which of the two it is.
            campaigns: crate::campaign::Ledger::default(),
            // Nothing is pending until a start-up says so. A `Service` built by a
            // test or by a node with no search never sets it, and the routes below
            // then behave exactly as they did before the bind moved.
            startup: None,
        }
    }

    /// Handle one request: route, authorize, deduplicate, dispatch.
    pub fn handle(
        &mut self,
        method: &str,
        path: &str,
        token: Option<&str>,
        body: &Value,
        now: Timestamp,
    ) -> ApiResponse {
        let route = Route::parse(method, path);
        let query = path.split_once('?').map(|(_, q)| q).unwrap_or("");
        let principal = token.and_then(|token| self.identities.resolve(token, now));
        // An instance's principal does not come from the token table: it comes from
        // the envelope's signature, checked by the sink. The route is admitted for
        // an instance and the body is what authenticates it.
        let principal = match (&route, principal) {
            (Route::Telemetry, None) => Some(Principal::Instance {
                instance: body
                    .get("source")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
            }),
            (_, resolved) => resolved,
        };
        let admitted = match admit(&route, principal.as_ref(), body) {
            Ok(admitted) => admitted,
            Err(error) => return ApiResponse::error(&error),
        };
        // A replayed mutation returns what it returned the first time.
        if let Some(key) = &admitted.idempotency_key
            && let Some(previous) = self.applied.get(key)
        {
            return ApiResponse::ok(previous.clone());
        }
        let actor = admitted.actor.clone().unwrap_or(Actor::System("s1".into()));
        let outcome = self.dispatch(&route, principal.as_ref(), &actor, body, query, now);
        match outcome {
            Ok(response) => {
                if let Some(key) = admitted.idempotency_key
                    && (200..300).contains(&response.status)
                {
                    self.applied.insert(key, response.body.clone());
                }
                response
            }
            Err(error) => ApiResponse::error(&error),
        }
    }

    /// `principal` as well as `actor`: the actor is who to attribute an Event to
    /// and carries no role, and `GET /me` answers with the role. Everything else
    /// authorizes in [`admit`] and never looks at it.
    fn dispatch(
        &mut self,
        route: &Route,
        principal: Option<&Principal>,
        actor: &Actor,
        body: &Value,
        query: &str,
        now: Timestamp,
    ) -> Result<ApiResponse> {
        match route {
            Route::Health => Ok(ApiResponse::ok(self.health(now))),
            Route::OpenApi => Ok(ApiResponse::ok(crate::api::openapi())),

            Route::ListExperiments => Ok(ApiResponse::ok(json!({
                "experiments": self.experiments.all(),
            }))),
            Route::SubmitExperiment => self.submit_experiment(body, now),
            Route::GetExperiment(id) => Ok(ApiResponse::ok(json!(self.experiments.get(id)?))),
            Route::PauseExperiment(id) => {
                Ok(ApiResponse::ok(json!(self.experiments.pause(id, now)?)))
            }
            Route::ResumeExperiment(id) => {
                Ok(ApiResponse::ok(json!(self.experiments.resume(id, now)?)))
            }
            Route::CancelExperiment(id) => {
                let reason = body
                    .get("reason")
                    .and_then(Value::as_str)
                    .unwrap_or("cancelled by an operator");
                Ok(ApiResponse::ok(json!(
                    self.experiments.cancel(id, reason, now)?
                )))
            }

            Route::ListJobs => Ok(ApiResponse::ok(json!({
                "shards": self.shard_depths(now),
            }))),
            // `accounts` is **added**: `entries` and `alerts` are what they were, so
            // a caller that read them still reads them. Without the accounts the
            // route answered nothing about a budget until a run had finished under
            // it, and the headroom `web/SPEC.md`'s fourth act requires before a
            // dispatch was on no response at all.
            Route::ListBudgets => Ok(ApiResponse::ok(json!({
                "accounts": self.ledger.accounts_view(now),
                "entries": self.ledger.entries(),
                "alerts": self.ledger.soft_alerts(now),
                // Every figure here is a fold of the ledger at this instant; the
                // per-account window says what each total is a total over.
                "as_of": now,
            }))),
            Route::SetBudget(id) => self.set_budget(id, body),

            Route::ListPromotions => Ok(ApiResponse::ok(self.list_promotions(now))),
            Route::GetPromotion(id) => Ok(ApiResponse::ok(self.promotion(id, now)?)),

            Route::ListDeployments => Ok(ApiResponse::ok(json!({
                "deployments": self.projections.deployments(),
            }))),
            Route::DeploymentMembers(root) => {
                let bundle = parse_hash(root)?;
                let view = self
                    .projections
                    .deployment(&bundle)
                    .ok_or_else(|| S1Error::not_found("deployment", root))?;
                Ok(ApiResponse::ok(json!({"members": view.members})))
            }
            Route::DeploymentFunctions(root) => {
                let bundle = parse_hash(root)?;
                let view = self
                    .projections
                    .deployment(&bundle)
                    .ok_or_else(|| S1Error::not_found("deployment", root))?;
                Ok(ApiResponse::ok(json!({"functions": view.functions})))
            }

            Route::GetPolicy => Ok(ApiResponse::ok(json!({
                "in_force": self.policy_in_force,
                "draft": self.policy_draft,
                "diff": self
                    .policy_draft
                    .as_ref()
                    .map(|draft| crate::policy::diff(self.policy_in_force.as_ref(), draft)),
                "adoption": self.policy_in_force.as_ref().map(|policy| {
                    crate::policy::adoption(
                        policy.version,
                        &self
                            .policy_adoption
                            .iter()
                            .map(|(instance, version)| (instance.clone(), *version))
                            .collect::<Vec<_>>(),
                    )
                }),
            }))),
            Route::PutPolicy => self.issue_policy(body, actor, now),
            Route::SetAutoIncorporate => self.set_auto_incorporate(body, actor),

            Route::Archive => self.archive(),

            Route::ListCampaigns => Ok(ApiResponse::ok(self.campaigns(now))),
            Route::GetCampaign(id) => Ok(ApiResponse::ok(self.campaign(id, now)?)),

            Route::ListKillSwitches => Ok(ApiResponse::ok(json!({
                "live": self.kill.live(),
                "history": self.kill.all(),
            }))),
            Route::EngageKillSwitch => self.engage_kill_switch(body, actor, now),
            Route::ReleaseKillSwitch(id) => {
                let engagement = self.kill.release(id, actor_name(actor), now)?;
                Ok(ApiResponse::ok(json!(engagement)))
            }

            Route::Telemetry => self.ingest_telemetry(body, now),

            // The recent window, from the feed. A caller asking for more than the
            // window is told so (`lagged`) rather than served a truncated range.
            Route::QueryEvents => {
                let (filter, ignored) = crate::feed::filter_from_query(query);
                let since = query_value(query, "since")
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(0);
                let limit = query_value(query, "limit")
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(100)
                    .min(1_000);
                let page = self.feed.query(since, &filter, limit);
                Ok(ApiResponse::ok(json!({
                    "lines": page.lines,
                    "cursor": page.cursor,
                    "lagged": page.lagged,
                    "oldest": page.oldest,
                    // Named rather than ignored: a filter this window cannot
                    // honour is a query for the store.
                    "unhonoured": crate::feed::unsupported(&filter),
                    "ignored": ignored,
                })))
            }
            // The stream is the HTTP layer's, because it owns the connection. This
            // answers with the cursor to start from, so a client that cannot do SSE
            // polls the same data.
            Route::SubscribeEvents => Ok(ApiResponse::ok(json!({
                "cursor": self.feed.cursor(),
                "poll": "/events?since=<cursor>",
            }))),
            // Served by the HTTP layer, which holds the store: these read C4's
            // genealogy and objects, the store is async and a handler is not, and a
            // lineage view assembled from the read models would be a different
            // claim than the log's. `Service::admit_read` is how they are still
            // subject to this route table's rules. Reaching here means the HTTP
            // layer did not intercept them, which is a wiring bug rather than a
            // condition a caller can fix.
            // `Route::Rl` joins them for the same reason and with one more: the
            // checkpoint's bytes have to be fetched and re-hashed against the id the
            // log named, and a verification a handler could not perform would have to
            // be reported as an absence — which is the one answer that route must
            // not give for a policy that does not verify.
            // `Route::EventsHistory` is there too: it is `Store::query` over the
            // shard's indexes, which is the read the window's `unhonoured` points at
            // and which this handler has no store to perform.
            Route::GetLineage(_) | Route::GetUnit(_) | Route::Rl | Route::EventsHistory => {
                Err(S1Error::Internal {
                    component: "api".to_owned(),
                    detail: "a store-served route reached the handler".to_owned(),
                })
            }
            Route::DrainMember(root) => self.drain_member(root, actor, now),
            Route::ApprovePromotion(id) => self.decide_promotion(id, body, actor, true, now),
            Route::RejectPromotion(id) => self.decide_promotion(id, body, actor, false, now),
            Route::Me => self.me(principal),
            Route::Asset(_) => Err(S1Error::not_found("asset", "served by the HTTP layer")),
            Route::NotFound => Err(S1Error::not_found("route", "unknown")),
        }
    }

    fn health(&self, now: Timestamp) -> Value {
        json!({
            "ok": true,
            "node": self.config.node,
            "profile": self.config.profile,
            "needs_external_services": self.config.needs_external_services(),
            "kill_switches": self.kill.live().len(),
            "experiments": self.experiments.dispatchable().len(),
            "budget_alerts": self.ledger.soft_alerts(now),
            "scrub_violations": self.sink.violations(),
            "four_eyes": self.config.four_eyes,
            // The search's budget position, or `null` where there is no search.
            //
            // A population that has spent its ceiling stops varying, so every
            // later generation evaluates nothing and the archive takes no cell.
            // Without this the state is indistinguishable from a broken loop:
            // the feed is live, the generation counter climbs, and the archive is
            // empty. `web/SPEC.md` rule 5 — always show why.
            "search": self.search_status,
            // What the start-up is still doing, or `null` once it has finished.
            //
            // Here because `/healthz` is the one route the shell reads whatever
            // view is open, and because it is the only unauthenticated one: a node
            // whose panels are all empty for twenty minutes should be able to say
            // why before a token is entered. The phase's own `waiting` names the
            // routes it has not finished answering for.
            "startup": self.startup.map(|s| json!({
                "phase": s.phase,
                "waiting": s.phase.waiting(),
                "archive_named": s.archive_named,
                "archive_resolved": s.archive_resolved,
                "said": s.sentence(),
            })),
        })
    }

    /// The QD archive: how much of the descriptor space has been reached, and who
    /// holds each cell.
    ///
    /// **Occupied cells only.** An unreached cell is absent from `cells`; it is
    /// never a row of zeroes, because zero is a measurement and "nothing has
    /// landed here" is not one (`web/SPEC.md` rule 6). The grid's size is in
    /// `coverage.total`, so a client can draw the unreached part without being
    /// handed a fabricated row for every cell nothing has reached.
    ///
    /// **`rebuilt` is the start-up fold's own verdict, not a constant.** It was
    /// hardcoded `false` while nothing replayed the view, and a replay landed:
    /// `archive::replay_input` dereferences the `Evaluated` each placement was
    /// decided on and `Loops::rebuild_archive` shows the view the same records
    /// through the same `rebuild::apply` the live commit uses. So `rebuilt` is
    /// `rebuild.is_rebuilt()` and the three outcomes behind it — rebuilt, rebuilt in
    /// part, empty — travel with it in `rebuild`, each with the counts that support
    /// it. With `rebuilt: true` the coverage figure is lifetime coverage; with
    /// `false` it means "since this writer started", and `as_of` is what makes that
    /// readable either way. Serving the fraction alone would have been a number a
    /// review would quote.
    ///
    /// **A node with no search refuses rather than inventing an empty archive.**
    /// `Config::dev` sets `search: None`: there is no population, no spec and so
    /// no grid to be a fraction of. A `200` with `coverage: {0, 0, 0}` and
    /// `cells: []` is indistinguishable from a real archive nothing has reached
    /// yet, and the denominator would be fiction — the spec decides the cell count
    /// and there is no spec. So it is a `503` whose `detail` names what is
    /// missing, which is the refusal shape every other route already uses and the
    /// interface already renders.
    ///
    /// Three refusals rather than one, because they are three situations for a
    /// reader: no search at all, a search that declares no archive — a legal
    /// state, and not a degraded one — and a writer that has not committed its
    /// first generation, which resolves on its own. One sentence for all three
    /// would have left an operator guessing which they were in.
    ///
    /// One cost, named rather than hidden: `Unavailable` is retryable, which is
    /// true of the third and generous about the first two. The detail is what
    /// distinguishes them, and a second 503 variant whose only caller is this
    /// route would buy one boolean.
    fn archive(&self) -> Result<ApiResponse> {
        let Some(search) = self.config.search.as_ref() else {
            return Err(S1Error::Unavailable {
                detail: "no search is configured on this node, so there is no archive: \
                         a coverage figure would have no grid to be a fraction of"
                    .to_owned(),
            });
        };
        if search.archive.is_none() {
            return Err(S1Error::Unavailable {
                detail: "this population searches without an archive, which `[search.archive]` \
                         is what declares: the funnel runs and no cell is ever taken"
                    .to_owned(),
            });
        }
        // Still starting, which is a *fourth* situation and the one that lasts
        // longest: the replay this route's coverage figure depends on has not
        // finished reading the log. Checked before the snapshot because a start-up
        // that has got as far as publishing the rebuilt snapshot has left this
        // phase — so the order is what makes the two answers exclusive — and said
        // ahead of the writer's sentence because "the writer has not committed a
        // generation yet" is true here and is not the reason.
        if let Some(startup) = self.startup {
            return Err(S1Error::Unavailable {
                detail: startup.sentence(),
            });
        }
        let snapshot = self.search_snapshot.as_ref().ok_or_else(|| {
            // Configured, and the writer has not committed a generation yet. The
            // same status, and a different sentence, because the two are different
            // situations for a reader: this one resolves on its own.
            S1Error::Unavailable {
                detail: "the writer has not published an archive snapshot yet".to_owned(),
            }
        })?;
        Ok(ApiResponse::ok(json!(snapshot)))
    }

    /// The campaigns: what the log says each one did, and which one is running.
    ///
    /// **Two claims, kept apart, because they are not the same claim.**
    /// `campaigns` is a fold of this shard's log and survives a restart;
    /// `running` is the campaign this node's writer is driving right now, published
    /// by the writer tick. A single merged object would make "the campaign" mean
    /// either, and the question the Campaigns view asks — what method is running,
    /// against what budget and stop policy — is about the second while "is it
    /// beating its baseline" is about the first.
    ///
    /// **`rebuilt` is `true`**, unlike the archive's. The campaign events C7 emits
    /// carry everything this fold reports — the method, the budget, the stop policy,
    /// each slice's value and cost — so a restarted node reports the deployment's
    /// campaigns rather than this process's. That is the difference the archive
    /// cannot make, and saying it on both routes is what stops a reader carrying the
    /// archive's caveat over to here.
    ///
    /// **`running` is not evidence that `method` was chosen.** `method = "rl"` is
    /// refused at start-up, because `rl::restore` has no caller and
    /// `campaign::method_for` is therefore always handed `None`. So the snapshot
    /// carries `policy_absent` beside the method, and a reader must not take an
    /// absent policy as a deployment's preference.
    ///
    /// **No budget headroom is computed here.** A campaign's spend is the sum of its
    /// slices' own costs, and its ceiling is what `campaign_started` declared: both
    /// are served, and the subtraction is the view's. A headroom figure folded here
    /// would be a derived number with no `n` beside it, and the two inputs disagree
    /// legitimately — a campaign restarted by the tick spends its budget again.
    fn campaigns(&self, now: Timestamp) -> Value {
        json!({
            "as_of": now,
            // A projection, and it says which one and over what.
            "rebuilt": true,
            "unreadable": self.campaigns.unreadable(),
            "campaigns": self.campaigns.records(),
            "running": self.campaign_running,
            // Three reasons `running` is null, not one. The campaign is built as
            // part of opening the search, so a node still in that phase declares
            // nothing *yet* — and saying "`[search.campaign]` declares none" there
            // would be the config's answer given on the start-up's behalf, which is
            // the one mistake moving the bind earlier could introduce here.
            "running_absent": match (&self.campaign_running, self.startup) {
                (Some(_), _) => None,
                (None, Some(startup)) => Some(startup.sentence()),
                (None, None) => Some(
                    "this node drives no campaign: `[search.campaign]` declares none, so C6 \
                     runs bare generations and C7 drives nothing"
                        .to_owned(),
                ),
            },
        })
    }

    /// One campaign, by the id a `campaign_started` named it.
    ///
    /// A `404` only when **neither** the fold nor the running snapshot knows the id:
    /// a campaign the writer is driving and has not yet appended an event for is
    /// served with `campaign: null` and the reason, because "the log holds nothing
    /// for this yet" and "there is no such campaign" are different answers and the
    /// first resolves on its own.
    fn campaign(&self, id: &str, now: Timestamp) -> Result<Value> {
        // A campaign's id is a hash a config declared, so a path segment that is not
        // one is a bad request rather than a campaign nothing holds: a `404` there
        // would tell a caller to go looking for it.
        let id = parse_hash(id)?;
        let record = self.campaigns.get(&id);
        let running = self
            .campaign_running
            .as_ref()
            .filter(|running| running.id == id);
        if record.is_none() && running.is_none() {
            return Err(S1Error::not_found("campaign", id.as_str()));
        }
        Ok(json!({
            "as_of": now,
            "rebuilt": true,
            "campaign": record,
            "campaign_absent": record.map_or(
                Some("this shard's log holds no event for this campaign yet"),
                |_| None,
            ),
            "running": running,
        }))
    }

    fn shard_depths(&self, now: Timestamp) -> Value {
        let mut shards: BTreeMap<String, Value> = BTreeMap::new();
        for experiment in self.experiments.all() {
            let depth = self.queue.depth(&experiment.shard, None, now);
            shards.insert(
                experiment.shard.clone(),
                json!({
                    "ready": depth.ready,
                    "in_flight": depth.in_flight,
                    "oldest_ready_ms": depth.oldest_ready_ms,
                    // What the autoscaler scales on, rather than depth.
                    "reserved_cost": self.queue.reserved_cost(&experiment.shard),
                    "dead_letter": self.queue.dead_letter(&experiment.shard).len(),
                }),
            );
        }
        json!(shards)
    }

    fn submit_experiment(&mut self, body: &Value, now: Timestamp) -> Result<ApiResponse> {
        let submission: Submission = serde_json::from_value(body.clone())
            .map_err(|e| S1Error::bad_request("experiment", format!("{e}")))?;
        // A kill switch stops a submission as well as a dispatch: queueing work
        // that cannot run would make the queue a list of things an operator has
        // already forbidden.
        self.kill.check(None, Some(&submission.lineage_root))?;
        if !self.ledger.dispatchable(&submission.budget_id) {
            return Err(S1Error::BudgetExhausted {
                id: submission.budget_id.clone(),
                scope: "experiment".to_owned(),
            });
        }
        let max_cost = submission.max_cost;
        let experiment = self.experiments.submit(submission, now)?;

        // Queue the work the experiment asks for. Until this existed the route
        // registered an experiment and enqueued nothing, so the API accepted work
        // that nothing would ever do — and `enqueue_job` had no caller outside the
        // tests.
        //
        // One `Eval` job per replicate, on the lineage root. The replicate count is
        // `SeedPolicy.n0`'s floor rather than a number chosen here: one run is not a
        // measurement, and a figure with no `n` is not a result.
        let mut queued = vec![];
        for seed in 0..INITIAL_REPLICATES {
            match self.enqueue_job(
                &experiment.id,
                experiment.lineage_root.clone(),
                JobKind::Eval,
                seed,
                agent_contracts::unit::Limits {
                    max_cost: Some(max_cost),
                    ..agent_contracts::unit::Limits::default()
                },
                now,
            ) {
                Ok(id) => queued.push(id),
                // The experiment exists and is visible; the queue being full or
                // killed is a separate fact the caller can see in `/jobs`. Failing
                // the submission here would lose the experiment too.
                Err(error) => return Ok(created_with_jobs(&experiment, queued, Some(error))),
            }
        }
        Ok(created_with_jobs(&experiment, queued, None))
    }

    /// Drain a deployment: stop sending it new traffic.
    ///
    /// **A draft edit, not a command.** The old handler refused with "draining is a
    /// policy change: edit the draft and issue a policy" — which was true and left
    /// the route unusable, routed and authorized and incapable of succeeding. It
    /// now makes that edit. Nothing reaches a deployment until a human issues the
    /// signed policy, which S2 then *pulls*: there is no inbound control path, and
    /// a drain that took effect by itself would be one.
    fn drain_member(&mut self, root: &str, actor: &Actor, now: Timestamp) -> Result<ApiResponse> {
        let root = agent_contracts::types::HashId::parse(root)
            .map_err(|_| S1Error::bad_request("root", "not a hash"))?;
        // The draft, seeded from what is in force: an operator draining one member
        // must not silently revert everything else to a default.
        let mut draft = self.policy_draft.clone().unwrap_or_else(|| PolicyDraft {
            deployments: self
                .policy_in_force
                .as_ref()
                .map(|p| p.deployments.clone())
                .unwrap_or_default(),
            capacity: self
                .policy_in_force
                .as_ref()
                .map(|p| p.capacity)
                .unwrap_or_default(),
            edited_by: None,
            edited_at: now,
        });
        let member = draft
            .deployments
            .iter_mut()
            .find(|d| d.root == root)
            .ok_or_else(|| S1Error::not_found("deployment", root.as_str()))?;
        member.state = agent_contracts::types::DeployState::Draining;
        // Share zero, because `draining` and a non-zero share together would be a
        // policy that says two things.
        member.share = 0.0;
        draft.edited_by = Some(actor_name(actor));
        draft.edited_at = now;
        let diff = crate::policy::diff(self.policy_in_force.as_ref(), &draft);
        self.policy_draft = Some(draft);
        Ok(ApiResponse::ok(json!({
            "draft": self.policy_draft,
            "diff": diff,
            // Said plainly: the edit is local until somebody signs it.
            "next": "issue the policy with POST /policy; S2 pulls it on its next feed interval",
        })))
    }

    /// What each required gate measured, with the `n` it rests on.
    ///
    /// **One row per gate the class requires, including the ones nothing has
    /// run** — `result: null` for those. Listing only the gates that produced a
    /// result hid the gates that did not, which are exactly the reason a verdict
    /// is inconclusive: a reviewer saw four rows that all passed and a "blocked
    /// by" line they could not reconcile with them.
    ///
    /// Written once and read by both the queue and the single-promotion route, so
    /// the detail view cannot show a reviewer a different set of gates than the
    /// list they reached it from.
    fn effect(explanation: Option<&Explanation>) -> Vec<Value> {
        explanation
            .map(|e| {
                e.gates
                    .iter()
                    .map(|(gate, result)| {
                        json!({
                            "gate": gate.as_str(),
                            "result": result.as_ref().map(|r| r.result),
                            "statistic": result.as_ref().and_then(|r| r.statistic),
                            "threshold": result.as_ref().and_then(|r| r.threshold),
                            "n": result.as_ref().and_then(|r| r.n),
                        })
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default()
    }

    /// One queue row: the counts a list needs, and why the entry cannot be built.
    ///
    /// A **summary**. The arrays themselves are `GET /promotions/{id}`, because a
    /// list of every gate result of every queued proposal is a page nobody reads
    /// and a payload that grows with the queue.
    fn promotion_row(&self, entry: &crate::promotions::Entry, now: Timestamp) -> Value {
        let id = entry.proposal.id.as_str();
        let explanation = self
            .promotions
            .explain(id, &self.gate_policy, &self.optimizer_standing, now)
            .ok();
        json!({
            "proposal": entry.proposal.id,
            "candidate": entry.proposal.candidate,
            "class": entry.proposal.class.as_str(),
            "inbound_gates": entry.inbound.len(),
            "live_gates": entry.live.len(),
            "decisions": entry.decisions.len(),
            // Why it cannot be built yet, empty when it can.
            "blocked_by": explanation
                .as_ref()
                .map(|e| e.blocked_by.clone())
                .unwrap_or_default(),
            "effect": Service::effect(explanation.as_ref()),
            "mirror_share": explanation.as_ref().map(|e| e.mirror_share),
        })
    }

    /// The promotion queue, with what a reviewer needs to decide.
    ///
    /// **`effect` and `blocked_by` were missing**, so the UI's effect panel and its
    /// "blocked by" line could never render even though it asks for both: a
    /// reviewer saw gate *counts* and nothing about what the change would do or why
    /// it could not be built. Both come from C9's own explanation rather than being
    /// recomputed here, so what the API says and what a build would decide cannot
    /// disagree.
    ///
    /// **`decided` is not `pending`'s complement.** `Promotions::pending` is "no
    /// build has been requested", not "nobody has decided" — a rejection and a
    /// first approval under four-eyes both leave the entry on the queue, which is
    /// correct and is why the two lists overlap. `decided` is the entries that
    /// carry a decision at all, so an interface can show what has been acted on
    /// without reading `decisions > 0` out of the pending rows and calling it a
    /// second list. An entry whose build *was* requested has left the queue
    /// entirely and is reached by its own id.
    fn list_promotions(&self, now: Timestamp) -> Value {
        let pending = self.promotions.pending();
        json!({
            "pending": pending
                .iter()
                .map(|entry| self.promotion_row(entry, now))
                .collect::<Vec<_>>(),
            "decided": pending
                .iter()
                .filter(|entry| !entry.decisions.is_empty())
                .map(|entry| self.promotion_row(entry, now))
                .collect::<Vec<_>>(),
            // Why both lists are empty, when that is the reason. The queue is a
            // fold of the log rebuilt during start-up, so until that phase is over
            // "nothing is pending" and "nothing has been read yet" render as the
            // same empty table — `web/SPEC.md` rule 6.
            "rebuilding": self.startup.map(|s| s.sentence()),
        })
    }

    /// One promotion, whole: the evidence a reviewer decides on.
    ///
    /// The queue route serves counts, which is enough to pick something to look at
    /// and not enough to decide anything — so `Promotions::get` and
    /// `Promotions::explain` both existed and neither was reachable over HTTP, and
    /// the view `web/SPEC.md` calls "Should I incorporate *this one*?" had no
    /// route to read.
    ///
    /// **`inbound` and `live` stay apart.** A gate judged on production evidence
    /// and one judged on inbound evaluation are different claims, and merging them
    /// into one list would make a reviewer read two claims as one.
    ///
    /// **`provenance` is served with `four_eyes`, because one is the subject of the
    /// other.** Self-approval is refused by comparing the decider against the
    /// proposal's provenance, and the route carried the flag without the record it
    /// is compared against.
    ///
    /// A decided entry stays in the queue's map, so this is also the per-subject
    /// history of a proposal: the third of the three states of knowledge.
    fn promotion(&self, id: &str, now: Timestamp) -> Result<Value> {
        let entry = self.promotions.get(id)?;
        let explanation = self
            .promotions
            .explain(id, &self.gate_policy, &self.optimizer_standing, now)
            .ok();
        let class = entry.proposal.class;
        Ok(json!({
            "proposal": entry.proposal.id,
            "candidate": entry.proposal.candidate,
            // The baseline the class was decided against. A reviewer who cannot
            // reach it cannot check the comparison the class rests on, and
            // `classify` reads exactly this pair.
            "baseline": entry.proposal.baseline,
            "exposure": entry.proposal.exposure,
            "class": class.as_str(),
            "created": entry.proposal.created,
            "functions": entry.proposal.functions,
            "inbound": entry.inbound,
            "live": entry.live,
            "decisions": entry.decisions,
            // **Who produced the candidate and who ran its gates.**
            //
            // `four_eyes` was served without the thing it is checked against.
            // `approval::check` refuses an approval whose actor appears in this
            // record — `Provenance::is_interested` — so an approver could read
            // "four eyes: on", click, and learn from the refusal that they were
            // the proposer. The comparison is the service's and stays the
            // service's; this is what lets the surface say so before the click.
            "provenance": {
                "produced_by": entry.provenance.produced_by,
                "gated_by": entry.provenance.gated_by,
            },
            // When a build was requested, or null. An entry whose build was
            // requested has left `pending` and is only reachable by this route, so
            // without the field the detail view cannot tell a queued proposal from
            // one that is already being built.
            "build_requested": entry.build_requested,
            "blocked_by": explanation
                .as_ref()
                .map(|e| e.blocked_by.clone())
                .unwrap_or_default(),
            "effect": Service::effect(explanation.as_ref()),
            "mirror_share": explanation.as_ref().map(|e| e.mirror_share),
            // Which policy judged it, by its hash and version: a gate result is
            // only meaningful against the thresholds it was measured under, and
            // two shards can hold two versions.
            "gate_policy": {
                "id": self.gate_policy.id,
                "version": self.gate_policy.version,
            },
            // Whether this class needs two distinct approvers. On screen before
            // the click, because self-approval is refused by comparing the decider
            // against the proposal's provenance and a reviewer who did not know
            // that learns it from a rejection.
            "four_eyes": self.gate_policy.approvers_for(class).four_eyes,
        }))
    }

    /// Who the caller is, and what each action needs — **the service's own answer**.
    ///
    /// **It must never be used to hide or disable a control.** That is rule 3 in
    /// `web/SPEC.md`: controls are never hidden or disabled by role, the request
    /// is sent, and the service's refusal is rendered, because the refusal names
    /// the role it would need and is more informative than a greyed-out button. A
    /// UI that guessed would eventually guess differently from the service and the
    /// disagreement would be invisible. This route exists so the one legitimate
    /// use — **annotation**: "approve · needs approver; you are operator" — comes
    /// from the table `admit` authorizes from rather than from a copy of it in the
    /// interface.
    ///
    /// Reads no store and no read model: the principal was resolved before the
    /// dispatcher ran, and the table is a pure function.
    fn me(&self, principal: Option<&Principal>) -> Result<ApiResponse> {
        // `admit` refuses this route to a worker, an instance and a request with no
        // token, so a human is the only principal that reaches here. Reaching it
        // with anything else is a wiring bug rather than a condition a caller can
        // fix.
        let Some(Principal::Human { id, role }) = principal else {
            return Err(S1Error::Internal {
                component: "api".to_owned(),
                detail: "/me reached the handler without a human principal".to_owned(),
            });
        };
        Ok(ApiResponse::ok(json!({
            "id": id,
            "role": role.as_str(),
            "actions": crate::auth::Action::ALL
                .iter()
                .map(|action| json!({
                    "action": action.as_str(),
                    "needs": action.needs().as_str(),
                }))
                .collect::<Vec<_>>(),
        })))
    }

    /// Approve or reject a promotion.
    ///
    /// The two things this needed and did not have are now loaded from the log by
    /// the writer: the gate policy the proposal was judged under, and the
    /// Optimizer's standing — which is what decides whether it may approve a class
    /// without a human at all.
    ///
    /// The actor is **the caller's identity**, converted to C9's `Actor`, never a
    /// value from the body: self-approval is refused by comparing the decider
    /// against the proposal's provenance, and a decider a request could name would
    /// make that check meaningless.
    fn decide_promotion(
        &mut self,
        id: &str,
        body: &Value,
        actor: &Actor,
        approve: bool,
        now: Timestamp,
    ) -> Result<ApiResponse> {
        let decider = match actor {
            Actor::Human(who) => agent_promotion::approval::Actor::Human(who.clone()),
            Actor::Optimizer(who) => agent_promotion::approval::Actor::Optimizer(who.clone()),
            // A service or system identity is neither: approval is a decision with
            // an accountable author, and `four_eyes` is meaningless without one.
            other => {
                return Err(S1Error::Forbidden {
                    detail: format!("{} cannot decide a promotion", actor_name(other)),
                    needs: "a human or optimizer identity".to_owned(),
                });
            }
        };
        // The note the spec names, which the handler never read before.
        let reason = body
            .get("note")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let decision = if approve {
            agent_contracts::events::Decision::Approve
        } else {
            agent_contracts::events::Decision::Reject
        };
        let incorporated = self.promotions.decide(
            id,
            &decider,
            decision,
            &reason,
            &self.gate_policy,
            &self.optimizer_standing,
            now,
        )?;
        let build = incorporated.build;
        let blocked_by = incorporated.blocked_by.clone();
        self.outbox.push(incorporated.event);
        Ok(ApiResponse::ok(json!({
            "proposal": id,
            "decision": if approve { "approved" } else { "rejected" },
            // Whether a build was requested, and if not, what is still missing.
            // An approval that silently did nothing would be the worst of both.
            "build_requested": build,
            "blocked_by": blocked_by,
        })))
    }

    fn set_budget(&mut self, id: &str, body: &Value) -> Result<ApiResponse> {
        #[derive(serde::Deserialize)]
        struct Request {
            cap: agent_contracts::types::Budget,
            #[serde(default)]
            soft_cap: Option<agent_contracts::types::Budget>,
            #[serde(default)]
            parent: Option<String>,
            #[serde(default)]
            window_ms: Option<u64>,
        }
        let request: Request = serde_json::from_value(body.clone())
            .map_err(|e| S1Error::bad_request("budget", format!("{e}")))?;
        let scope = if request.parent.is_none() {
            agent_contracts::events::BudgetScope::Global
        } else {
            agent_contracts::events::BudgetScope::Experiment
        };
        self.ledger.open(BudgetAccount {
            id: id.to_owned(),
            scope,
            subject: None,
            cap: request.cap,
            soft_cap: request.soft_cap,
            parent: request.parent,
            state: AccountState::Open,
            window_ms: request.window_ms,
        })?;
        Ok(ApiResponse::ok(json!(self.ledger.account(id))))
    }

    fn issue_policy(&mut self, body: &Value, actor: &Actor, now: Timestamp) -> Result<ApiResponse> {
        #[derive(serde::Deserialize)]
        struct Request {
            deployments: Vec<agent_contracts::bundle::PolicyDeployment>,
            #[serde(default)]
            capacity: Option<agent_contracts::bundle::CapacityPolicy>,
        }
        let request: Request = serde_json::from_value(body.clone())
            .map_err(|e| S1Error::bad_request("policy", format!("{e}")))?;
        let draft = PolicyDraft {
            deployments: request.deployments,
            capacity: request.capacity.unwrap_or_default(),
            edited_by: Some(actor_name(actor)),
            edited_at: now,
        };
        crate::policy::validate(&draft)?;
        // The signing key is the deployment's; in the dev profile it is the
        // service's own secret and is labelled as such.
        let secret = format!("policy-{}", self.config.node);
        let signer = |bytes: &[u8]| agent_contracts::bundle::Signature {
            key_id: format!("policy-{}", self.config.node),
            sig: crate::sign::hmac(&secret, bytes),
        };
        let policy = crate::policy::issue(self.policy_in_force.as_ref(), &draft, &signer, now)?;
        let diff = crate::policy::diff(self.policy_in_force.as_ref(), &draft);
        self.policy_draft = Some(draft);
        self.policy_in_force = Some(policy.clone());
        // The audit record. Issuing a policy decided what every instance will serve
        // and appended nothing, so "who issued which version" was answerable only
        // from the policy currently in force — which the next issuance overwrites,
        // and which a restart reads back from nowhere. The event names the actor,
        // the version, the policy id and the key that signed it; the signature and
        // the policy body stay out, because S2 pulls the policy and a copy here
        // would be a second source of truth for what is in force.
        self.outbox.push(Draft {
            kind: "policy_issued",
            subject: policy.policy_id.clone(),
            data: json!({
                "policy": policy.policy_id,
                "version": policy.version,
                "actor": actor_name(actor),
                "key_id": policy.signature.key_id,
            }),
            evidence: vec![],
        });
        Ok(ApiResponse::created(json!({
            "policy": policy,
            "diff": diff,
            // S2 pulls it; S1 does not push.
            "delivery": "pulled by each instance on its next feed interval",
        })))
    }

    fn set_auto_incorporate(&mut self, body: &Value, actor: &Actor) -> Result<ApiResponse> {
        let class = body
            .get("change_class")
            .and_then(Value::as_str)
            .ok_or_else(|| S1Error::bad_request("change_class", "which class?"))?;
        let on = body
            .get("enabled")
            .and_then(Value::as_bool)
            .ok_or_else(|| S1Error::bad_request("enabled", "on or off?"))?;
        self.config.auto_incorporate.insert(class.to_owned(), on);
        // Turning it on is itself an audited event: it is the hand-over of the
        // decision that changes what a client is served.
        //
        // Its own kind. It was appended as `approved`, which is C9's decision on a
        // promotion proposal: no `proposal` field, which is what the store indexes
        // `approved` on, so the event could not be found by the one index its kind
        // declares — and it sat in the set `loops::fold_standing` reads for clean
        // human promotions, escaping the count only because the class is in
        // `change_class` here while `class_of` reads `scope` and `class`.
        self.outbox.push(Draft {
            kind: "auto_incorporate_set",
            subject: HashId::from_sha256([0; 32]),
            data: json!({
                "change_class": class,
                "enabled": on,
                "actor": actor_name(actor),
            }),
            evidence: vec![],
        });
        Ok(ApiResponse::ok(json!({
            "change_class": class,
            "enabled": on,
        })))
    }

    fn engage_kill_switch(
        &mut self,
        body: &Value,
        actor: &Actor,
        now: Timestamp,
    ) -> Result<ApiResponse> {
        #[derive(serde::Deserialize)]
        struct Request {
            #[serde(flatten)]
            scope: Scope,
            #[serde(default = "stop")]
            mode: agent_contracts::events::KillMode,
            reason: String,
        }
        fn stop() -> agent_contracts::events::KillMode {
            agent_contracts::events::KillMode::Stop
        }
        let request: Request = serde_json::from_value(body.clone())
            .map_err(|e| S1Error::bad_request("killswitch", format!("{e}")))?;
        let engagement = self.kill.engage(
            request.scope.clone(),
            request.mode,
            request.reason,
            actor_name(actor),
            now,
        );
        // The event, and for a bundle the revocation entry S2 pulls. Never a write
        // into S2, even here.
        self.outbox.push(Draft {
            kind: "kill_switch",
            subject: HashId::from_sha256([0; 32]),
            data: json!({
                "scope": engagement.scope,
                "mode": engagement.mode,
                "reason_code": engagement.reason_code,
                "entry": engagement.entry,
                "issued_by": engagement.engaged_by,
            }),
            evidence: vec![],
        });
        Ok(ApiResponse::created(json!({
            "engagement": engagement,
            "revocation": request.scope.revocation(),
            "delivery": "picked up from the revocation feed S2 already pulls",
        })))
    }

    fn ingest_telemetry(&mut self, body: &Value, now: Timestamp) -> Result<ApiResponse> {
        let accepted = self.sink.ingest(body, &self.instances)?;
        if let Some(envelope) = &accepted.envelope {
            self.projections.apply_envelope(envelope, now);
            // Drift, over the window this envelope reports. C12 detects and C7
            // reacts; this is the join, and it is the service's because the sink is
            // where the spans and the fitness arrive.
            let reaction = self.react_to_drift(envelope, now);
            self.outbox.extend(reaction);
            // Export, if this deployment exports anything. `wiring::export` is a
            // no-op without a sink, which is how "off" is expressed — the absence
            // of a sink rather than a flag a code path could forget.
            //
            // **An export failure never fails the ingest.** An S2 instance's
            // envelope is accepted or refused on its own merits; a collector being
            // down is not one of them, and refusing here would make external
            // tooling able to stop telemetry reaching the store.
            // Reborrowed through the `Box` rather than through `&mut Option<Box<_>>`,
            // which is invariant and would tie the trait object's lifetime to this
            // method's borrow of `self`.
            let exported = {
                let sink: Option<&mut dyn crate::wiring::OtelSink> =
                    self.otel.as_mut().map(|boxed| boxed.as_mut());
                crate::wiring::export(envelope, sink)
            };
            match exported {
                Ok(Some(draft)) => self.outbox.push(draft),
                Ok(None) => {}
                Err(error) => eprintln!("s1: telemetry was accepted but not exported: {error}"),
            }
        }
        self.outbox.extend(accepted.events.clone());
        Ok(ApiResponse::ok(json!(accepted.response)))
    }

    /// Dispatch one job for an experiment, honouring the kill switch and the
    /// budget.
    pub fn enqueue_job(
        &mut self,
        experiment_id: &str,
        unit: HashId,
        kind: JobKind,
        seed: u64,
        limits: agent_contracts::unit::Limits,
        now: Timestamp,
    ) -> Result<String> {
        let experiment = self.experiments.get(experiment_id)?.clone();
        self.kill
            .check(Some(experiment_id), Some(&experiment.lineage_root))?;
        let job = crate::queue::Job {
            id: String::new(),
            kind,
            shard: experiment.shard.clone(),
            attempt: 0,
            created: now,
            unit,
            input_ref: None,
            suite: None,
            seed,
            limits,
            budget_id: Some(experiment.budget_id.clone()),
            experiment: Some(experiment_id.to_owned()),
            idempotency_key: String::new(),
        };
        Ok(self.queue.submit(job, now)?.id)
    }

    /// Detect drift in one envelope's window and react to it.
    ///
    /// **A critical drift pauses the affected lineage and recommends nothing
    /// wider.** An advisory one is an alert: pausing on it would stop the search
    /// whenever a provider got slower. A critical drift with no lineage to scope to
    /// escalates to a human, because an automatic global stop is a denial-of-service
    /// with extra steps — so `recommend_kill` is reported and never acted on.
    fn react_to_drift(
        &mut self,
        envelope: &agent_contracts::telemetry::TelemetryEnvelope,
        now: Timestamp,
    ) -> Vec<Draft> {
        let mut out = vec![];
        // One pass per (connection, model) the window mentions: a baseline is per
        // pinned model, and pooling two would read a switch between them as drift.
        let mut keys: BTreeMap<agent_obs::drift::Key, Vec<agent_contracts::telemetry::SpanCf>> =
            BTreeMap::new();
        for span in &envelope.spans {
            let Some(meta) = &span.provider_meta else {
                continue;
            };
            let key = agent_obs::drift::Key {
                // The **reporting instance**, not a connection name: a connection is
                // deployment configuration and a content-free span does not carry
                // one, which is correct — telemetry says nothing about how a
                // deployment is wired. Keying per instance and model is the finest
                // scope the evidence supports, and pooling two models under one
                // baseline would read a switch between them as drift.
                connection: envelope.source.clone(),
                model_id: meta.model_id.clone(),
                endpoint: meta.region.clone().unwrap_or_default(),
            };
            keys.entry(key).or_default().push(span.clone());
        }
        for (key, spans) in keys {
            let state = self.drift.entry(key.clone()).or_default();
            let detection = match agent_obs::drift::detect(
                state,
                &key,
                envelope.window,
                &spans,
                &envelope.fitness,
                None,
            ) {
                Ok(detection) => detection,
                Err(error) => {
                    eprintln!("s1: drift detection failed for {}: {error}", key.model_id);
                    continue;
                }
            };
            for event in detection.events {
                let severity = match event.severity {
                    agent_contracts::metric::AlertSeverity::Critical => {
                        crate::wiring::Severity::Critical
                    }
                    _ => crate::wiring::Severity::Advisory,
                };
                let detail = format!("{:?} on {}", event.signal, key.model_id);
                let reaction = crate::wiring::react(
                    severity,
                    // The lineage a drift is scoped to is not in the signal: a
                    // provider drifted, not a lineage. Scoping it is the router's
                    // question and is left to a human, which is what
                    // `recommend_kill` is for.
                    None,
                    &detail,
                    &mut self.experiments,
                    now,
                );
                if reaction.recommend_kill {
                    eprintln!(
                        "s1: critical drift with no lineage to scope to: {detail}. A human \
                         decides whether to engage the kill switch; nothing is stopped \
                         automatically."
                    );
                }
                out.extend(reaction.events);
            }
        }
        out
    }

    /// Drain the outbox for the writer. An API handler never appends.
    pub fn take_outbox(&mut self) -> Vec<Draft> {
        std::mem::take(&mut self.outbox)
    }

    /// Admit a request the HTTP layer will serve from the store itself.
    ///
    /// Three routes are served outside `handle`: `/lineages/{root}` and
    /// `/units/{hash}`, because they read C4 directly and the store is async while a
    /// handler is not, and `/events/subscribe`, because a handler that returns a body
    /// cannot hold a connection open. This is how all three are still subject to the
    /// *same* admission rules: the route table's required action, the token table,
    /// the roles. A second copy of those rules in the HTTP layer is exactly the drift
    /// this avoids — and the drift that let the event stream be read with no
    /// credential for as long as it was intercepted without asking.
    pub fn admit_read(&self, route: &Route, token: Option<&str>, now: Timestamp) -> Result<()> {
        let principal = token.and_then(|token| self.identities.resolve(token, now));
        admit(route, principal.as_ref(), &Value::Null).map(|_| ())
    }

    /// Add drafts the writer's own loops produced.
    ///
    /// Distinct from `restore_outbox`: these are new, so they go **after** whatever
    /// a handler left, preserving the order decisions were actually made in.
    pub fn extend_outbox(&mut self, drafts: Vec<Draft>) {
        self.outbox.extend(drafts);
    }

    /// Put drafts back after an append that did not land.
    ///
    /// The writer drains the outbox before it knows whether the batch committed, so
    /// a failed append has to give them back or they are lost with no trace. They go
    /// in front of anything a handler added meanwhile, because they were produced
    /// first and the log's order is the order decisions were made.
    pub fn restore_outbox(&mut self, drafts: Vec<Draft>) {
        let later = std::mem::replace(&mut self.outbox, drafts);
        self.outbox.extend(later);
    }

    /// Rebuild the read models from the log.
    ///
    /// Called at start-up, before the service answers anything. Until the binary
    /// had a store this could not exist: the feed was the only record of what had
    /// happened and it died with the process, so a restart served an empty window
    /// over whatever the log held. Both folds here are the ones the read models
    /// already define — `Line: From<&Event>` and `Projections::apply_event` — so a
    /// replayed service and a running one cannot disagree.
    pub fn replay(&mut self, shard: &str, events: &[Event]) {
        for event in events {
            let mut line = Line::from(event);
            // `From<&Event>` takes the shard from the event; a log read gives the
            // shard it was read from, and they agree. Asserting it would be a
            // panic on a corrupt log, which the store already refuses.
            line.shard = shard.to_owned();
            self.feed.record_line(line);
            self.projections.apply_event(event);
        }
        // The campaigns, folded through the same call and for the same reason: the
        // writer reads its own appended batch back and hands it here, so a running
        // service and a restarted one fold one set of events with one function.
        // Without this the campaign route could only report the campaign running in
        // this process, which is a different claim from the campaign's history.
        self.campaigns = crate::campaign::fold(std::mem::take(&mut self.campaigns), events);
    }

    // `appended(shard, seq, draft, actor, now)` used to live here: it built a feed
    // line out of a *draft* once the writer said the append had succeeded. It is
    // gone because it was a second fold of the same events, and the two did not
    // agree — it rendered the actor unprefixed where `Line: From<&Event>` prefixes
    // it, and stamped the tick's clock where the event carries its own. A running
    // service and a restarted one therefore showed different feeds for the same
    // log. The writer now reads its own batch back and folds it through [`replay`],
    // so there is one projection and it is the log's.

    pub fn register_instance(&mut self, instance: &str, key: &str) {
        self.instances.register(InstanceKey {
            instance: instance.to_owned(),
            public_key: key.to_owned(),
            revoked: false,
        });
    }
}

fn actor_name(actor: &Actor) -> String {
    match actor {
        Actor::Human(id) | Actor::Optimizer(id) | Actor::System(id) | Actor::Service(id) => {
            id.clone()
        }
    }
}

/// One value out of a query string.
fn query_value<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    query
        .split('&')
        .filter_map(|pair| pair.split_once('='))
        .find(|(k, _)| *k == key)
        .map(|(_, v)| v)
}

fn parse_hash(text: &str) -> Result<HashId> {
    HashId::parse(text).map_err(|_| S1Error::bad_request("hash", format!("{text:?}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests_support::{DevKey, envelope as fixture_envelope};

    fn service() -> Service {
        let mut service = Service::new(Config::dev(std::path::PathBuf::from("/tmp/s1-test")));
        service.identities.add_user("viv", Role::Viewer, "t-viewer");
        service.identities.add_user("ops", Role::Operator, "t-ops");
        service
            .identities
            .add_user("app", Role::Approver, "t-approver");
        service.identities.add_user("adm", Role::Admin, "t-admin");
        service
    }

    fn with_budget(service: &mut Service) {
        let response = service.handle(
            "POST",
            "/budgets/exp-budget",
            Some("t-admin"),
            &json!({
                "idempotency_key": "b-1",
                "cap": {"tokens": 0, "cost": 100.0, "wall_ms": 0, "runs": 0},
            }),
            1_000,
        );
        assert_eq!(response.status, 200, "{:?}", response.body);
    }

    fn submission(key: &str) -> Value {
        json!({
            "idempotency_key": key,
            "lineage_root": HashId::from_sha256([1; 32]),
            "config_ref": HashId::from_sha256([2; 32]),
            "budget_id": "exp-budget",
            "shard": "pop-1-0",
            "max_cost": 0.1,
        })
    }

    /// Draining edits the draft and nothing else. The route used to be routed,
    /// authorized, tested as mutating — and incapable of succeeding.
    #[test]
    fn draining_a_member_edits_the_draft_rather_than_reaching_a_deployment() {
        let mut service = service();
        let root = HashId::from_sha256([7; 32]);
        // A policy in force with one active member.
        service.policy_in_force = Some(agent_contracts::bundle::DeploymentPolicy {
            version: 1,
            deployments: vec![agent_contracts::bundle::PolicyDeployment {
                root: root.clone(),
                state: agent_contracts::types::DeployState::Active,
                share: 1.0,
            }],
            capacity: agent_contracts::bundle::CapacityPolicy::default(),
            signature: agent_contracts::bundle::Signature {
                key_id: "k".into(),
                sig: "sig".into(),
            },
            policy_id: HashId::from_sha256([1; 32]),
            issued_at: 0,
        });

        let response = service.handle(
            "POST",
            &format!("/deployments/{root}/drain"),
            Some("t-ops"),
            &json!({"idempotency_key": "d-1"}),
            1_000,
        );
        assert_eq!(response.status, 200, "{:?}", response.body);

        let draft = service.policy_draft.as_ref().expect("the draft");
        let member = draft
            .deployments
            .iter()
            .find(|d| d.root == root)
            .expect("the member is in the draft");
        assert_eq!(member.state, agent_contracts::types::DeployState::Draining);
        assert_eq!(
            member.share, 0.0,
            "draining with a non-zero share would be a policy that says two things"
        );
        // And nothing is in force yet: a drain that took effect by itself would be
        // an inbound control path into a deployment.
        assert_eq!(
            service
                .policy_in_force
                .as_ref()
                .map(|p| p.deployments[0].state),
            Some(agent_contracts::types::DeployState::Active),
            "the signed policy is unchanged until somebody issues one"
        );
    }

    /// Draining something that is not in the policy is a 404, not a draft entry
    /// invented on the caller's behalf.
    #[test]
    fn draining_an_unknown_deployment_is_not_found() {
        let mut service = service();
        let response = service.handle(
            "POST",
            &format!("/deployments/{}/drain", HashId::from_sha256([9; 32])),
            Some("t-ops"),
            &json!({"idempotency_key": "d-2"}),
            1_000,
        );
        assert_eq!(response.status, 404, "{:?}", response.body);
    }

    /// A finished search is reported as finished, and a node with no search says
    /// nothing rather than claiming a population that has spent nothing.
    ///
    /// The regression this pins: a population that reaches
    /// `[search].budget_cost` stops varying, so every later generation evaluates
    /// nothing and the archive takes no cell. For a whole session that was
    /// indistinguishable from a broken loop — the feed was live, the generation
    /// counter climbed and `GET /archive` served `occupied: 0` — because the one
    /// figure that decides it was never published. `web/SPEC.md` rule 5.
    #[test]
    fn health_says_whether_the_search_has_spent_its_ceiling() {
        let mut service = service();
        let bare = service.handle("GET", "/healthz", None, &json!({}), 1_000);
        assert!(
            bare.body["search"].is_null(),
            "a node with no search has no budget position: {:?}",
            bare.body
        );

        service.search_status = Some(crate::loops::SearchStatus {
            generation: 1_019,
            members: 394,
            spent: agent_contracts::types::Budget {
                tokens: 1_548_300,
                cost: 5.011_05,
                wall_ms: 21_709,
                runs: 35_160,
            },
            ceiling: agent_contracts::types::Budget {
                tokens: 0,
                cost: 5.0,
                wall_ms: 0,
                runs: 0,
            },
            exhausted: true,
        });
        let spent = service.handle("GET", "/healthz", None, &json!({}), 1_000);
        assert_eq!(spent.body["search"]["exhausted"], json!(true));
        // Both figures, because "exhausted" alone is a verdict with no evidence:
        // the reader has to be able to see which ceiling was met and by how much.
        assert_eq!(spent.body["search"]["spent"]["cost"], json!(5.011_05));
        assert_eq!(spent.body["search"]["ceiling"]["cost"], json!(5.0));
        assert_eq!(spent.body["search"]["generation"], json!(1_019));
    }

    /// `GET /budgets` served the ledger's settled lines and the soft-cap alerts
    /// and nothing about any account, so a budget under which nothing had finished
    /// said nothing at all — not the cap that had just been set, not what was
    /// reserved against it, not what was left. That is the whole of what
    /// `web/SPEC.md`'s fourth act requires on screen *before* a dispatch, which is
    /// why the Budgets view could not be built against this route.
    #[test]
    fn budgets_publish_the_caps_and_the_headroom_a_dispatch_is_checked_against() {
        const T: Timestamp = 1_700_000_000_000;
        let mut service = service();
        let set = service.handle(
            "POST",
            "/budgets/exp-1",
            Some("t-admin"),
            &json!({
                "idempotency_key": "b-1",
                "cap": {"tokens": 1_000_000, "cost": 100.0, "wall_ms": 0, "runs": 0},
                "soft_cap": {"tokens": 0, "cost": 80.0, "wall_ms": 0, "runs": 0},
                "window_ms": 3_600_000u64,
            }),
            T,
        );
        assert_eq!(set.status, 200, "{:?}", set.body);

        // One run finished and one job still in flight: what was spent and what is
        // about to be are different claims, and the caps are checked against both.
        let in_flight = crate::budget::cost_cap(4.0);
        service
            .ledger
            .reserve("j-1", "exp-1", &in_flight, T + 1_000)
            .expect("the reservation");
        service
            .ledger
            .settle(
                "j-1",
                "run-1",
                &agent_contracts::types::Budget {
                    tokens: 1_000,
                    cost: 1.5,
                    wall_ms: 500,
                    runs: 1,
                },
                T + 2_000,
            )
            .expect("the settlement");
        service
            .ledger
            .reserve("j-2", "exp-1", &in_flight, T + 2_000)
            .expect("the second reservation");

        let body = service
            .handle("GET", "/budgets", Some("t-ops"), &json!({}), T + 3_000)
            .body;
        let account = &body["accounts"][0];
        assert_eq!(account["id"], json!("exp-1"));
        assert_eq!(account["scope"], json!("global"));
        assert_eq!(account["cap"]["cost"], json!(100.0));
        assert_eq!(account["soft_cap"]["cost"], json!(80.0));
        assert_eq!(account["settled"]["cost"], json!(1.5));
        assert_eq!(account["reserved"]["cost"], json!(4.0));
        assert_eq!(account["committed"]["cost"], json!(5.5));
        // Headroom is against what is committed, reservations included — the figure
        // before the dispatch rather than after it, which is what the act asks for.
        assert_eq!(account["headroom"]["cost"], json!(94.5));
        assert_eq!(account["headroom"]["tokens"], json!(999_000));
        assert_eq!(account["soft_headroom"]["cost"], json!(74.5));
        assert_eq!(account["soft_cap_crossed"], json!(false));
        assert_eq!(account["state"], json!("open"));
        assert_eq!(account["dispatchable"], json!(true));
        assert!(
            account["blocked_by"].is_null(),
            "nothing refused: {account:?}"
        );
        assert_eq!(account["chain"], json!(["exp-1"]));
        // A committed total is a total over a window, and says which.
        assert_eq!(account["window"]["window_ms"], json!(3_600_000));
        assert_eq!(account["window"]["from"], json!(T + 3_000 - 3_600_000));
        assert_eq!(account["window"]["to"], json!(T + 3_000));
        assert_eq!(body["as_of"], json!(T + 3_000));
        // And what the route said before, it still says.
        assert_eq!(body["entries"].as_array().map(Vec::len), Some(1));
        assert_eq!(body["alerts"], json!([]));
    }

    /// Rule 6, on the one response where a zero would read as the opposite of the
    /// truth: `exceeds` treats a cap dimension of 0 as unbounded, so a headroom of
    /// 0 published for an unbounded dimension would say "nothing left" about the
    /// account that can spend without limit.
    #[test]
    fn a_budget_with_no_soft_cap_publishes_no_soft_cap_rather_than_one_of_zero() {
        let mut service = service();
        let set = service.handle(
            "POST",
            "/budgets/cost-only",
            Some("t-admin"),
            &json!({
                "idempotency_key": "b-1",
                "cap": {"tokens": 0, "cost": 10.0, "wall_ms": 0, "runs": 0},
            }),
            1_000,
        );
        assert_eq!(set.status, 200, "{:?}", set.body);

        let body = service
            .handle("GET", "/budgets", Some("t-ops"), &json!({}), 2_000)
            .body;
        let account = &body["accounts"][0];
        assert!(
            account["soft_cap"].is_null() && account["soft_headroom"].is_null(),
            "an account with no soft cap has none, not one of 0: {account:?}"
        );
        assert_eq!(account["headroom"]["cost"], json!(10.0));
        for dimension in ["tokens", "wall_ms", "runs"] {
            assert!(
                account["headroom"][dimension].is_null(),
                "{dimension} has no ceiling, so it has no headroom figure: {account:?}"
            );
        }
        // And an all-time account has no window start, rather than one at the epoch.
        assert!(
            account["window"]["window_ms"].is_null() && account["window"]["from"].is_null(),
            "{account:?}"
        );
    }

    #[test]
    fn an_unknown_token_gets_nowhere() {
        let mut service = service();
        let response = service.handle("GET", "/deployments", Some("t-forged"), &json!({}), 1_000);
        assert_eq!(response.status, 401);
        // And the health route needs no token at all.
        assert_eq!(
            service
                .handle("GET", "/healthz", None, &json!({}), 1_000)
                .status,
            200
        );
    }

    #[test]
    fn an_expired_worker_token_stops_working_on_its_own() {
        let mut service = service();
        service.identities.add_service_token(
            "t-worker",
            ServiceToken {
                worker_id: "w-1".into(),
                shard: "pop-1:0".into(),
                job: Some("job-1".into()),
                expires: 5_000,
                token_digest: String::new(),
            },
        );
        assert!(service.identities.resolve("t-worker", 4_000).is_some());
        assert!(
            service.identities.resolve("t-worker", 6_000).is_none(),
            "short-lived is the point"
        );
    }

    #[test]
    fn a_replayed_mutation_does_nothing_twice() {
        let mut service = service();
        with_budget(&mut service);
        let first = service.handle(
            "POST",
            "/experiments",
            Some("t-ops"),
            &submission("k-1"),
            1_000,
        );
        assert_eq!(first.status, 201);
        let again = service.handle(
            "POST",
            "/experiments",
            Some("t-ops"),
            &submission("k-1"),
            2_000,
        );
        assert_eq!(
            again.body["id"], first.body["id"],
            "the same answer, and no second experiment"
        );
        assert_eq!(service.experiments.all().len(), 1);
    }

    #[test]
    fn a_kill_switch_stops_a_submission_as_well_as_a_dispatch() {
        let mut service = service();
        with_budget(&mut service);
        let engaged = service.handle(
            "POST",
            "/killswitch",
            Some("t-ops"),
            &json!({
                "idempotency_key": "ks-1",
                "scope": "global",
                "reason": "provider_outage",
            }),
            1_000,
        );
        assert_eq!(engaged.status, 201);
        assert_eq!(
            engaged.body["delivery"],
            "picked up from the revocation feed S2 already pulls"
        );

        let refused = service.handle(
            "POST",
            "/experiments",
            Some("t-ops"),
            &submission("k-1"),
            2_000,
        );
        assert_eq!(refused.status, 409, "{:?}", refused.body);
        assert!(
            service
                .take_outbox()
                .iter()
                .any(|draft| draft.kind == "kill_switch"),
            "the switch is mirrored as an event"
        );
    }

    /// A query string reaches the handler that reads it.
    ///
    /// Nothing tested this above `filter_from_query`, and the binary did not do it:
    /// `serve` built its path from `uri().path()`, which drops the query, so every
    /// filter in the event grammar was accepted and then ignored — `?kind=` answered
    /// with every kind, `?since=` never advanced, and the SSE stream resumed from
    /// zero whatever a client asked for. `Route::parse` strips the query itself, so a
    /// handler is meant to be given the whole thing.
    #[test]
    fn a_query_string_reaches_the_handler_that_reads_it() {
        let mut service = service();
        // Through `replay`, the same fold a restart uses, so the lines under test are
        // the ones the log would produce.
        let line = |kind: &str, seq: u64| Event {
            id: agent_contracts::types::EventId {
                shard: "pop-1-0".into(),
                seq,
            },
            shard: "pop-1-0".into(),
            seq,
            prev: HashId::from_sha256([0; 32]),
            ts: 1_000 + seq as i64,
            actor: Actor::System("s1".into()),
            kind: kind.to_owned(),
            subject: HashId::from_sha256([0; 32]),
            data: json!({}),
            evidence: vec![],
        };
        service.replay("pop-1-0", &[line("approved", 1), line("committed", 2)]);

        let all = service.handle("GET", "/events", Some("t-viewer"), &json!({}), 1_000);
        assert_eq!(all.body["lines"].as_array().unwrap().len(), 2);

        let filtered = service.handle(
            "GET",
            "/events?kind=approved",
            Some("t-viewer"),
            &json!({}),
            1_000,
        );
        let lines = filtered.body["lines"].as_array().unwrap();
        assert_eq!(
            lines.len(),
            1,
            "the filter is honoured: {:?}",
            filtered.body
        );
        assert_eq!(lines[0]["kind"], "approved");

        // And the route still parses with a query hanging off it.
        assert_eq!(all.status, 200);
        assert_eq!(filtered.status, 200);
    }

    /// The three routes served outside `handle` are admitted by `admit_read`, and the
    /// event stream is one of them.
    ///
    /// It was not. `serve` intercepted `Route::SubscribeEvents` to hold the
    /// connection open and reached the stream without asking, so the entire event
    /// log — every kind, subject, actor and `data` object in the ring — was readable
    /// by anyone who could reach the port. Being served outside the dispatcher is a
    /// statement about who holds the socket, never about who may read.
    #[test]
    fn the_routes_served_outside_the_dispatcher_are_still_admitted() {
        let service = service();
        for route in [
            Route::SubscribeEvents,
            Route::GetLineage("sha256:00".into()),
            Route::GetUnit("sha256:00".into()),
            // The policy route joins them: its fold is a paged log read and the
            // bytes behind the hash are a store read, so it is served by the HTTP
            // layer and admitted here.
            Route::Rl,
            // And the deeper event query, which is `Store::query` over the shard's
            // indexes. It carries the same event data the window does, so a read of
            // it with no token would be the same credential-free log read the stream
            // allowed for as long as it was intercepted without asking.
            Route::EventsHistory,
        ] {
            assert!(
                service.admit_read(&route, None, 1_000).is_err(),
                "{route:?} must refuse a request with no token"
            );
            assert!(
                service.admit_read(&route, Some("t-viewer"), 1_000).is_ok(),
                "{route:?} is a read, so a viewer holds it"
            );
        }
    }

    /// A proposal on the queue, gated on exactly one of the gates its class
    /// requires. Deliberately part-gated: the rows with no result are what the
    /// detail route exists to show.
    fn a_queued_proposal(service: &mut Service) -> String {
        use agent_contracts::bundle::{Drain, Exposure, OnBreach, RolloutPlan};
        use agent_contracts::events::{GateResult, GateVerdict};
        use agent_promotion::approval::Provenance;
        use agent_promotion::policy::ChangeClass;
        use agent_promotion::proposal::Proposal;

        let policy = service.gate_policy.id.clone();
        let proposal = Proposal {
            id: HashId::from_sha256([9; 32]),
            candidate: HashId::from_sha256([3; 32]),
            baseline: Some(HashId::from_sha256([4; 32])),
            exposure: Exposure::Front,
            // A schema change, because that is the class four-eyes is on for by
            // default, and `four_eyes` is one of the things that must be on screen.
            class: ChangeClass::SchemaChange,
            population: agent_contracts::types::Population {
                id: "pop-1".into(),
                kind: "text".into(),
                level: 0,
                shard: "pop-1-0".into(),
            },
            rollout: RolloutPlan {
                stages: vec![],
                previous: None,
                drain: Drain {
                    max_drain_ms: 0,
                    session_pin_ttl_ms: 0,
                },
                on_breach: OnBreach::Rollback,
            },
            policy: policy.clone(),
            created: 1_000,
            functions: vec!["answer".into()],
        };
        let id = proposal.id.as_str().to_owned();
        service.promotions.enqueue(
            proposal,
            Provenance {
                produced_by: Some("optimizer:o-1".into()),
                gated_by: vec!["system:gates".into()],
            },
        );
        let first = service.gate_policy.gates_for(ChangeClass::SchemaChange)[0];
        service
            .promotions
            .record_gate(
                &id,
                GateResult {
                    proposal: HashId::from_sha256([9; 32]),
                    gate: first.as_str().to_owned(),
                    result: GateVerdict::Pass,
                    statistic: Some(0.91),
                    threshold: Some(0.9),
                    n: Some(240),
                    seed: Some(7),
                    policy,
                    evidence: vec![HashId::from_sha256([5; 32])],
                },
                false,
            )
            .expect("the entry is on the queue");
        id
    }

    /// One promotion, with every gate its class requires — **including the ones
    /// nothing has run**.
    ///
    /// `Promotions::get` and `Promotions::explain` both existed and neither was
    /// reachable over HTTP, so the view the spec calls "Should I incorporate *this
    /// one*?" had nothing to read: the queue route serves counts, and a count is
    /// enough to pick something to look at and not enough to decide anything.
    #[test]
    fn one_promotion_serves_every_gate_its_class_requires_including_the_unrun_ones() {
        use agent_promotion::policy::ChangeClass;

        let mut service = service();
        let id = a_queued_proposal(&mut service);
        let response = service.handle(
            "GET",
            &format!("/promotions/{id}"),
            Some("t-viewer"),
            &json!({}),
            1_000,
        );
        assert_eq!(response.status, 200, "{:?}", response.body);
        let body = &response.body;
        assert_eq!(body["proposal"], json!(HashId::from_sha256([9; 32])));
        assert_eq!(body["candidate"], json!(HashId::from_sha256([3; 32])));
        assert_eq!(body["class"], "schema_change");

        // Live and inbound kept apart: a gate judged on production evidence and
        // one judged on inbound evaluation are different claims.
        assert_eq!(body["inbound"].as_array().expect("inbound").len(), 1);
        assert!(body["live"].as_array().expect("live").is_empty());
        assert!(body["decisions"].as_array().expect("decisions").is_empty());

        let required = service.gate_policy.gates_for(ChangeClass::SchemaChange);
        let effect = body["effect"].as_array().expect("effect").clone();
        assert!(required.len() > 1, "the class requires more than one gate");
        assert_eq!(
            effect.len(),
            required.len(),
            "one row per required gate, not one per result: {effect:?}"
        );
        assert_eq!(effect[0]["result"], "pass");
        assert_eq!(effect[0]["n"], 240, "no figure renders without its `n`");
        for row in effect.iter().skip(1) {
            assert_eq!(
                row["result"],
                Value::Null,
                "a gate nothing has run is absent, never a measurement: {row:?}"
            );
            assert_eq!(row["n"], Value::Null);
        }

        // Why it cannot be built, and what deciding it will take.
        assert!(
            !body["blocked_by"]
                .as_array()
                .expect("blocked_by")
                .is_empty(),
            "the gates nothing has run are exactly why the verdict is inconclusive"
        );
        assert_eq!(body["four_eyes"], true, "the default for a schema change");
        assert_eq!(body["gate_policy"]["id"], json!(service.gate_policy.id));
        assert!(body["mirror_share"].is_number());
    }

    /// The route serves the record `four_eyes` is checked against.
    ///
    /// It served the flag and not the provenance, so an approver read "four eyes:
    /// on" with nothing on screen saying whether they were the proposer —
    /// `approval::check` refuses a decision whose actor appears in this record, and
    /// the only way to find that out was to click and read the refusal. The
    /// comparison stays the service's; this is what lets the surface anticipate it.
    #[test]
    fn one_promotion_serves_the_provenance_four_eyes_is_compared_against() {
        let mut service = service();
        let id = a_queued_proposal(&mut service);
        let response = service.handle(
            "GET",
            &format!("/promotions/{id}"),
            Some("t-viewer"),
            &json!({}),
            1_000,
        );
        assert_eq!(response.status, 200, "{:?}", response.body);
        let body = &response.body;
        assert_eq!(body["provenance"]["produced_by"], "optimizer:o-1");
        assert_eq!(body["provenance"]["gated_by"], json!(["system:gates"]));
        // And the baseline the class was decided against, which `classify` reads
        // as the other half of the pair.
        assert_eq!(body["baseline"], json!(HashId::from_sha256([4; 32])));
        assert_eq!(body["exposure"], "front");
        assert_eq!(
            body["build_requested"],
            Value::Null,
            "nothing has been approved, so no build has been asked for"
        );
    }

    #[test]
    fn a_promotion_the_queue_does_not_hold_is_not_found_rather_than_empty() {
        let mut service = service();
        let response = service.handle(
            "GET",
            "/promotions/p-nothing",
            Some("t-viewer"),
            &json!({}),
            1_000,
        );
        assert_eq!(response.status, 404, "{:?}", response.body);
    }

    /// The queue says what has been decided as well as what is pending.
    ///
    /// `decided` is not `pending`'s complement, and the test says so: a first
    /// approval under four-eyes leaves the entry on the queue, so it is in both
    /// lists — which is the truth about the entry rather than a bookkeeping
    /// accident.
    #[test]
    fn the_queue_says_what_has_been_decided_beside_what_is_pending() {
        let mut service = service();
        let id = a_queued_proposal(&mut service);

        let response = service.handle("GET", "/promotions", Some("t-viewer"), &json!({}), 1_000);
        assert_eq!(
            response.body["pending"].as_array().expect("pending").len(),
            1
        );
        assert!(
            response.body["decided"]
                .as_array()
                .expect("decided is a list, present and empty rather than missing")
                .is_empty(),
            "nobody has decided yet"
        );

        let decided = service.handle(
            "POST",
            &format!("/promotions/{id}/approve"),
            Some("t-approver"),
            &json!({"idempotency_key": "d-1", "note": "the gates I can see pass"}),
            2_000,
        );
        assert_eq!(decided.status, 200, "{:?}", decided.body);

        let response = service.handle("GET", "/promotions", Some("t-viewer"), &json!({}), 2_000);
        let decided = response.body["decided"]
            .as_array()
            .expect("decided")
            .clone();
        assert_eq!(decided.len(), 1, "{:?}", response.body);
        assert_eq!(decided[0]["proposal"], json!(HashId::from_sha256([9; 32])));
        assert_eq!(decided[0]["decisions"], 1);
        assert_eq!(
            response.body["pending"].as_array().expect("pending").len(),
            1,
            "and it is still pending: a schema change needs two distinct approvers,              so one approval decided something and settled nothing"
        );
    }

    /// `GET /me` answers with the caller and the table `admit` authorizes from.
    ///
    /// Rule 3: the role is for **annotation only** — "approve · needs approver;
    /// you are operator". The control stays live, the request is sent, and the
    /// refusal is what says no. This test pins both halves, because the whole
    /// point of serving the table is that the interface does not keep one of its
    /// own that could disagree with it.
    #[test]
    fn the_service_says_who_the_caller_is_and_what_each_action_needs() {
        let mut service = service();
        let response = service.handle("GET", "/me", Some("t-ops"), &json!({}), 1_000);
        assert_eq!(response.status, 200, "{:?}", response.body);
        assert_eq!(response.body["id"], "ops");
        assert_eq!(response.body["role"], "operator");

        let actions = response.body["actions"]
            .as_array()
            .expect("actions")
            .clone();
        assert_eq!(
            actions.len(),
            crate::auth::Action::ALL.len(),
            "every action, so no control is left unannotated: {actions:?}"
        );
        let needs = |name: &str| -> String {
            actions
                .iter()
                .find(|a| a["action"] == name)
                .unwrap_or_else(|| panic!("{name} is in the table"))["needs"]
                .as_str()
                .expect("a role")
                .to_owned()
        };
        assert_eq!(needs("read"), "viewer");
        assert_eq!(needs("incorporate_proposal"), "approver");
        assert_eq!(needs("issue_policy"), "admin");
        assert_eq!(needs("engage_kill_switch"), "operator");

        // The annotation and the check are the same table, so the one it says an
        // operator may not perform is the one the service refuses — and it refuses
        // it by naming the role, which is more informative than a greyed-out
        // button and is why nothing here is hidden or disabled.
        let refused = service.handle(
            "POST",
            "/promotions/p-1/approve",
            Some("t-ops"),
            &json!({"idempotency_key": "a-1"}),
            1_000,
        );
        assert_eq!(refused.status, 403);
        assert_eq!(
            refused.body["error"]["needs"],
            needs("incorporate_proposal")
        );
    }

    /// A viewer reaches `/me`, and an unauthenticated request does not: the table
    /// is a read like any other, not a login page.
    #[test]
    fn the_caller_route_is_a_read_and_not_a_public_one() {
        let mut service = service();
        assert_eq!(
            service
                .handle("GET", "/me", Some("t-viewer"), &json!({}), 1_000)
                .status,
            200
        );
        let anonymous = service.handle("GET", "/me", None, &json!({}), 1_000);
        assert_eq!(anonymous.status, 401);
        assert!(
            anonymous.body["error"].get("needs").is_none(),
            "there is nobody to be short of a role yet"
        );
    }

    #[test]
    fn a_viewer_can_read_everything_and_change_nothing() {
        let mut service = service();
        with_budget(&mut service);
        for path in [
            "/deployments",
            "/promotions",
            "/budgets",
            "/policy",
            "/jobs",
            "/me",
        ] {
            let response = service.handle("GET", path, Some("t-viewer"), &json!({}), 1_000);
            assert_eq!(response.status, 200, "{path}: {:?}", response.body);
        }
        for (method, path) in [
            ("POST", "/experiments"),
            ("POST", "/killswitch"),
            ("POST", "/policy"),
        ] {
            let response = service.handle(
                method,
                path,
                Some("t-viewer"),
                &json!({"idempotency_key": "k"}),
                1_000,
            );
            assert_eq!(response.status, 403, "{method} {path}");
            assert_eq!(response.body["error"]["retryable"], false);
        }
    }

    #[test]
    fn issuing_a_policy_is_an_admins_act_and_produces_a_signed_artifact_s2_pulls() {
        let mut service = service();
        let request = json!({
            "idempotency_key": "p-1",
            "deployments": [{
                "root": HashId::from_sha256([7; 32]),
                "state": "active",
                "share": 1.0,
            }],
        });
        assert_eq!(
            service
                .handle("POST", "/policy", Some("t-approver"), &request, 1_000)
                .status,
            403,
            "an approver incorporates proposals; an admin issues policy"
        );
        let response = service.handle("POST", "/policy", Some("t-admin"), &request, 1_000);
        assert_eq!(response.status, 201, "{:?}", response.body);
        assert_eq!(response.body["policy"]["version"], 1);
        assert!(response.body["policy"]["signature"]["sig"].is_string());
        assert_eq!(
            response.body["delivery"],
            "pulled by each instance on its next feed interval"
        );

        // The next one is version 2: monotonic, so a replay cannot roll back.
        let mut next = request.clone();
        next["idempotency_key"] = json!("p-2");
        next["deployments"][0]["share"] = json!(0.5);
        let response = service.handle("POST", "/policy", Some("t-admin"), &next, 2_000);
        assert_eq!(response.body["policy"]["version"], 2);
        assert!(
            !response.body["diff"].as_array().unwrap().is_empty(),
            "the UI shows what changed"
        );
    }

    /// `issue_policy` signed a policy, stored it, returned it — and appended
    /// nothing. So who issued which version was answerable only from the policy
    /// currently in force, which the next issuance overwrites and which a restart
    /// reads back from nowhere. `web/SPEC.md`'s second act is precisely about
    /// reading that afterwards.
    #[test]
    fn issuing_a_policy_appends_who_issued_which_version() {
        let mut service = service();
        let root = HashId::from_sha256([7; 32]);
        let issued = service.handle(
            "POST",
            "/policy",
            Some("t-admin"),
            &json!({
                "idempotency_key": "p-1",
                "deployments": [{"root": root, "state": "active", "share": 1.0}],
            }),
            1_000,
        );
        assert_eq!(issued.status, 201, "{:?}", issued.body);
        let policy = service.policy_in_force.clone().expect("a policy in force");

        let drafts = service.take_outbox();
        let event = drafts
            .iter()
            .find(|draft| draft.kind == "policy_issued")
            .expect("an admin action appends an event");
        assert_eq!(event.subject, policy.policy_id);
        assert_eq!(event.data["policy"], json!(policy.policy_id));
        assert_eq!(event.data["version"], json!(1));
        assert_eq!(event.data["actor"], json!("adm"));
        assert_eq!(event.data["key_id"], json!(policy.signature.key_id));
        // No secret and no payload. The signature's bytes are not in the log, and
        // neither is the policy body: S2 pulls that, and a copy here would be a
        // second source of truth for what is in force.
        assert!(
            event.data.get("sig").is_none() && event.data.get("deployments").is_none(),
            "{:?}",
            event.data
        );
        // What was appended is the shape the registry declares.
        serde_json::from_value::<agent_contracts::events::PolicyIssued>(event.data.clone())
            .expect("the registered shape");

        // A second issuance is a second line naming the version that landed, which
        // is what makes the sequence of versions readable rather than only the last.
        let again = service.handle(
            "POST",
            "/policy",
            Some("t-admin"),
            &json!({
                "idempotency_key": "p-2",
                "deployments": [{"root": root, "state": "draining", "share": 0.0}],
            }),
            2_000,
        );
        assert_eq!(again.status, 201, "{:?}", again.body);
        let second = service.take_outbox();
        assert_eq!(second.len(), 1);
        assert_eq!(second[0].data["version"], json!(2));
    }

    #[test]
    fn the_auto_incorporate_switch_is_off_by_default_and_turning_it_on_is_audited() {
        let mut service = service();
        assert!(!service.config.auto_incorporates("lineage_internal"));
        let response = service.handle(
            "POST",
            "/policy/auto-incorporate",
            Some("t-admin"),
            &json!({
                "idempotency_key": "a-1",
                "change_class": "lineage_internal",
                "enabled": true,
            }),
            1_000,
        );
        assert_eq!(response.status, 200, "{:?}", response.body);
        assert!(service.config.auto_incorporates("lineage_internal"));
        // The hand-over is itself an event, and its own kind. It was appended as
        // `approved`, which is C9's decision on a promotion proposal: it carried no
        // `proposal`, the field the store indexes `approved` on, so the event was
        // unfindable by the only index its kind declares — and it sat in the set
        // `loops::fold_standing` reads for clean human promotions, escaping that
        // count only because `class_of` reads `scope` and `class` while the class is
        // in `change_class` here.
        let drafts = service.take_outbox();
        assert_eq!(drafts.len(), 1);
        assert_eq!(drafts[0].kind, "auto_incorporate_set");
        assert_eq!(drafts[0].data["change_class"], json!("lineage_internal"));
        assert_eq!(drafts[0].data["enabled"], json!(true));
        assert_eq!(drafts[0].data["actor"], json!("adm"));
        serde_json::from_value::<agent_contracts::events::AutoIncorporateSet>(
            drafts[0].data.clone(),
        )
        .expect("the registered shape");

        // And an approver cannot flip it: it is the decision about decisions.
        assert_eq!(
            service
                .handle(
                    "POST",
                    "/policy/auto-incorporate",
                    Some("t-approver"),
                    &json!({"idempotency_key": "a-2", "change_class": "x", "enabled": true}),
                    1_000
                )
                .status,
            403
        );
    }

    #[test]
    fn telemetry_is_ingested_from_a_registered_instance_and_projected() {
        let mut service = service();
        service.register_instance("eu-1", "k-eu-1");
        let bundle = HashId::from_sha256([9; 32]);
        let envelope = fixture_envelope(
            "eu-1",
            &bundle,
            1,
            vec![],
            &DevKey {
                key_id: "eu-1".into(),
                secret: "k-eu-1".into(),
            },
        );
        let body = serde_json::to_value(&envelope).unwrap();
        let response = service.handle("POST", "/telemetry", None, &body, 1_000);
        assert_eq!(response.status, 200, "{:?}", response.body);
        assert_eq!(
            response.body,
            json!({"accepted": true, "ack_seq": 1}),
            "an ack sequence and nothing else"
        );
        assert!(service.projections.deployment(&bundle).is_some());
    }

    #[test]
    fn a_human_cannot_push_telemetry_and_an_instance_cannot_do_anything_else() {
        let mut service = service();
        service.register_instance("eu-1", "k-eu-1");
        let body = json!({"source": "eu-1"});
        // An admin's token on the telemetry route: the principal is a human, and
        // the route is not theirs.
        assert_eq!(
            service
                .handle("POST", "/telemetry", Some("t-admin"), &body, 1_000)
                .status,
            403
        );
        // And the instance principal, inferred from the envelope, reaches nothing
        // else: no token resolves to it, so every other route is unauthenticated.
        assert_eq!(
            service
                .handle("GET", "/deployments", None, &json!({}), 1_000)
                .status,
            401
        );
    }

    #[test]
    fn a_job_is_refused_when_its_lineage_is_killed() {
        let mut service = service();
        with_budget(&mut service);
        let experiment = service.handle(
            "POST",
            "/experiments",
            Some("t-ops"),
            &submission("k-1"),
            1_000,
        );
        let id = experiment.body["id"].as_str().unwrap().to_owned();
        let limits = agent_contracts::unit::Limits {
            max_cost: Some(0.1),
            ..agent_contracts::unit::Limits::default()
        };
        service
            .enqueue_job(
                &id,
                HashId::from_sha256([3; 32]),
                JobKind::Eval,
                1,
                limits.clone(),
                1_100,
            )
            .expect("the first job is dispatchable");

        service.kill.engage(
            Scope::Lineage {
                root: HashId::from_sha256([1; 32]),
            },
            agent_contracts::events::KillMode::Stop,
            "bad_lineage",
            "ops",
            1_200,
        );
        let err = service
            .enqueue_job(
                &id,
                HashId::from_sha256([4; 32]),
                JobKind::Eval,
                2,
                limits,
                1_300,
            )
            .unwrap_err();
        assert!(matches!(err, S1Error::KillSwitched { .. }), "{err}");
    }

    #[test]
    fn the_jobs_view_reports_reserved_cost_rather_than_only_depth() {
        let mut service = service();
        with_budget(&mut service);
        let experiment = service.handle(
            "POST",
            "/experiments",
            Some("t-ops"),
            &submission("k-1"),
            1_000,
        );
        let id = experiment.body["id"].as_str().unwrap().to_owned();
        service
            .enqueue_job(
                &id,
                HashId::from_sha256([3; 32]),
                JobKind::Eval,
                1,
                agent_contracts::unit::Limits {
                    max_cost: Some(2.5),
                    ..agent_contracts::unit::Limits::default()
                },
                1_100,
            )
            .unwrap();
        let response = service.handle("GET", "/jobs", Some("t-viewer"), &json!({}), 1_200);
        let shard = &response.body["shards"]["pop-1-0"];
        // The submission itself queues `INITIAL_REPLICATES`, so this one makes four.
        assert_eq!(shard["ready"], 1 + INITIAL_REPLICATES);
        let reserved = shard["reserved_cost"].as_f64().expect("a number");
        let expected = 2.5 + 0.1 * INITIAL_REPLICATES as f64;
        assert!(
            (reserved - expected).abs() < 1e-9,
            "the view reports what was reserved, not how many rows there are: \
             {reserved} != {expected}"
        );
    }

    #[test]
    fn an_experiment_against_an_exhausted_budget_is_refused_with_a_payment_status() {
        let mut service = service();
        with_budget(&mut service);
        service
            .ledger
            .set_state("exp-budget", AccountState::Exhausted)
            .unwrap();
        let response = service.handle(
            "POST",
            "/experiments",
            Some("t-ops"),
            &submission("k-1"),
            1_000,
        );
        assert_eq!(response.status, 402, "{:?}", response.body);
    }

    // -----------------------------------------------------------------------
    // The archive
    // -----------------------------------------------------------------------

    /// A node that runs a search. Only the presence of the section matters here:
    /// the route serves the snapshot the writer published and never opens an
    /// archive itself.
    fn with_search(service: &mut Service) {
        let hash = json!(HashId::from_sha256([1; 32]));
        service.config.search = Some(
            serde_json::from_value(json!({
                "population": "pop-1",
                "swarm": [hash, hash],
                "evaluation": hash,
                "price_table": hash,
                "config_ref": hash,
                "gate_policy": hash,
                "seeds": [hash],
                // Declared, because a population may legally search without an
                // archive and the route distinguishes the two. Empty means C5's
                // own default spec for the level.
                "archive": {},
            }))
            .expect("a search section"),
        );
    }

    // -----------------------------------------------------------------------
    // Serving while the start-up folds
    //
    // S1 binds its port before the archive replay, which takes minutes on a shard
    // with a thousand archive commits (`crate::startup`). These are the claim that
    // serving earlier did not buy an empty page for a blank one: every route whose
    // answer waits on a fold names the phase instead of serving the part-built
    // projection as a finished one.
    // -----------------------------------------------------------------------

    /// The long phase, and the one a reader is most likely to be looking at: the
    /// archive refuses with the fold's own progress rather than with the writer's
    /// sentence, which is true here and is not the reason.
    #[test]
    fn the_archive_refuses_with_the_fold_it_is_waiting_on() {
        let mut service = service();
        with_search(&mut service);
        service.startup = Some(crate::startup::Startup {
            phase: crate::startup::Phase::FoldingArchive,
            archive_named: Some(392_118),
            archive_resolved: Some(12_431),
        });
        let response = service.handle("GET", "/archive", Some("t-viewer"), &json!({}), 1_000);
        assert_eq!(response.status, 503, "{:?}", response.body);
        let detail = response.body["error"]["detail"]
            .as_str()
            .expect("a detail")
            .to_owned();
        assert!(detail.contains("folded back out of"), "{detail}");
        assert!(detail.contains("12431 of 392118"), "{detail}");
        assert!(
            !detail.contains("has not published"),
            "the writer's sentence is true here and is not the reason: {detail}"
        );
    }

    /// And once the start-up is over the route answers as it always did — the
    /// absence of a phase is what says nothing is pending, so a published snapshot
    /// is served and not shadowed by a lingering state.
    #[test]
    fn a_finished_start_up_leaves_the_archive_route_as_it_was() {
        let mut service = service();
        with_search(&mut service);
        let filled = crate::tests_support::filled_archive();
        service.search_snapshot = Some(crate::archive::snapshot(
            &filled.view,
            &filled.metric,
            1_700_000_000_000,
            crate::archive::SnapshotRebuild::none(),
        ));
        assert!(service.startup.is_none());
        let response = service.handle("GET", "/archive", Some("t-viewer"), &json!({}), 1_000);
        assert_eq!(response.status, 200, "{:?}", response.body);
    }

    /// An empty promotion queue mid-rebuild is not an empty promotion queue.
    #[test]
    fn the_promotion_queue_says_when_it_has_not_been_read_yet() {
        let mut service = service();
        with_search(&mut service);
        service.startup = Some(crate::startup::Startup::at(
            crate::startup::Phase::RebuildingPromotions,
        ));
        let response = service.handle("GET", "/promotions", Some("t-viewer"), &json!({}), 1_000);
        assert_eq!(response.status, 200, "{:?}", response.body);
        assert_eq!(response.body["pending"], json!([]));
        let said = response.body["rebuilding"].as_str().expect("a sentence");
        assert!(said.contains("promotion queue is being rebuilt"), "{said}");

        // And nothing to explain once the fold has run: `rebuilding` is absent, so
        // an empty queue reads as an empty queue.
        service.startup = None;
        let response = service.handle("GET", "/promotions", Some("t-viewer"), &json!({}), 1_000);
        assert_eq!(response.body["rebuilding"], json!(null));
    }

    /// A campaign built as part of opening the search is not a campaign the config
    /// declines to declare. Answering the first with the second's sentence is the
    /// one mistake moving the bind earlier could introduce on this route.
    #[test]
    fn a_starting_node_does_not_claim_its_config_declares_no_campaign() {
        let mut service = service();
        with_search(&mut service);
        service.startup = Some(crate::startup::Startup::at(
            crate::startup::Phase::OpeningSearch,
        ));
        let response = service.handle("GET", "/campaigns", Some("t-viewer"), &json!({}), 1_000);
        assert_eq!(response.body["running"], json!(null));
        let said = response.body["running_absent"]
            .as_str()
            .expect("a sentence");
        assert!(said.contains("still starting"), "{said}");
        assert!(!said.contains("declares none"), "{said}");

        service.startup = None;
        let response = service.handle("GET", "/campaigns", Some("t-viewer"), &json!({}), 1_000);
        let said = response.body["running_absent"]
            .as_str()
            .expect("a sentence");
        assert!(said.contains("declares none"), "{said}");
    }

    /// `/healthz` carries the phase, because it is the route the shell reads whatever
    /// view is open and the only one that needs no token: a node whose panels are all
    /// empty should be able to say why before a session begins.
    #[test]
    fn healthz_says_which_fold_the_node_is_still_running() {
        let mut service = service();
        service.startup = Some(crate::startup::Startup {
            phase: crate::startup::Phase::FoldingArchive,
            archive_named: Some(10),
            archive_resolved: Some(4),
        });
        let response = service.handle("GET", "/healthz", None, &json!({}), 1_000);
        assert_eq!(response.status, 200, "{:?}", response.body);
        let startup = &response.body["startup"];
        assert_eq!(startup["phase"], "folding_archive");
        assert_eq!(startup["archive_resolved"], 4);
        assert_eq!(startup["archive_named"], 10);
        // The routes this phase has not finished answering for, so a reader looking
        // at one empty panel is told whether this is the reason for that one.
        assert_eq!(startup["waiting"], json!(["/archive"]));

        service.startup = None;
        let response = service.handle("GET", "/healthz", None, &json!({}), 1_000);
        assert_eq!(response.body["startup"], json!(null));
    }

    /// Everything the Archive view asks for: coverage against the spec's own grid,
    /// the axes with their non-uniform bin edges, and one row per **occupied**
    /// cell with its elite, its dwell and a fitness that carries its `n`.
    #[test]
    fn the_archive_serves_coverage_and_one_row_per_occupied_cell() {
        let mut service = service();
        with_search(&mut service);
        let filled = crate::tests_support::filled_archive();
        service.search_snapshot = Some(crate::archive::snapshot(
            &filled.view,
            &filled.metric,
            1_700_000_000_000,
            crate::archive::SnapshotRebuild::none(),
        ));

        let response = service.handle("GET", "/archive", Some("t-viewer"), &json!({}), 1_000);
        assert_eq!(response.status, 200, "{:?}", response.body);
        let body = &response.body;

        // The spec, because coverage is only comparable inside one of them.
        assert_eq!(body["spec"]["id"], json!(filled.view.spec().id));
        assert_eq!(body["spec"]["islands"], 3);
        let axes = body["spec"]["axes"].as_array().expect("axes");
        assert_eq!(
            axes.iter()
                .map(|a| a["name"].as_str().expect("a name"))
                .collect::<Vec<_>>(),
            [
                "num_nodes",
                "cost_p50",
                "task_class_region",
                "failure_mode_class"
            ],
            "four axes, in the spec's own order, which is the order `bins` is in"
        );
        assert_eq!(axes[0]["bins"], json!([1.0, 2.0, 3.0, 5.0, 8.0, 13.0]));
        assert_eq!(axes[0]["cells"], 6);

        // 6 x 5 x 8 x 8. The denominator is the spec's, so a client can draw the
        // unreached part without being handed a row for every cell of it.
        assert_eq!(body["coverage"]["total"], 1_920);
        assert_eq!(body["coverage"]["occupied"], 3);
        assert!(body["coverage"]["fraction"].as_f64().expect("a fraction") > 0.0);

        // Unscored is a status, counted: the fourth Unit is held, is in a cell, and
        // holds none.
        assert_eq!(body["unscored"], 1);

        // The gap, stated on the response rather than left to a reader's optimism.
        assert_eq!(body["rebuilt"], false);
        assert_eq!(body["as_of"], 1_700_000_000_000i64);

        let cells = body["cells"].as_array().expect("cells");
        assert_eq!(cells.len(), 3, "one row per occupied cell: {cells:?}");
        let generation = filled.view.generation();
        for cell in cells {
            assert!(
                cell["cell"].as_str().expect("a key").contains("num_nodes="),
                "C5's key names its axes: {cell:?}"
            );
            assert_eq!(
                cell["bins"].as_array().expect("bins").len(),
                4,
                "one bin index per axis, so the cell can be placed without \
                 re-parsing the key"
            );
            assert!(
                cell["elite"]
                    .as_str()
                    .expect("an elite")
                    .starts_with("sha256:")
            );
            assert!(cell["island"].is_number());
            let since = cell["since"].as_u64().expect("a generation");
            assert_eq!(cell["dwell"], json!(generation - since));
            assert!(
                cell["history"].as_u64().expect("a history count") <= 8,
                "C5's cell history is a window of 8 elites, so this is a count \
                 over a window and never a claim about all time: {cell:?}"
            );
            // No figure without its `n`.
            let fitness = &cell["fitness"];
            assert!(fitness["n"].as_u64().expect("an n") > 0, "{cell:?}");
            assert!(fitness["mean"].is_number());
            assert!(fitness["bootstrap_ci"]["lo"].is_number());
            assert!(fitness["bootstrap_ci"]["hi"].is_number());
        }
        assert!(
            cells.iter().any(|cell| cell["history"].as_u64() == Some(1)),
            "one cell changed hands, and its succession is readable from the \
             response rather than only from the log: {cells:?}"
        );
    }

    /// Rule 6, pinned: an unreached cell is **absent**, and so is the cell a
    /// registered-but-unmeasured Unit sits in. Neither is a row of zeroes, because
    /// zero is a measurement and "nothing has landed here" is not one.
    #[test]
    fn a_cell_nothing_has_reached_is_absent_from_the_archive_rather_than_zero() {
        let mut service = service();
        with_search(&mut service);
        let filled = crate::tests_support::filled_archive();
        let unscored_cell = filled
            .view
            .cell(&filled.unscored)
            .expect("the unmeasured Unit is in a cell")
            .to_owned();
        service.search_snapshot = Some(crate::archive::snapshot(
            &filled.view,
            &filled.metric,
            1_700_000_000_000,
            crate::archive::SnapshotRebuild::none(),
        ));

        let response = service.handle("GET", "/archive", Some("t-viewer"), &json!({}), 1_000);
        let cells = response.body["cells"].as_array().expect("cells").clone();
        assert_eq!(
            cells.len() as u64,
            response.body["coverage"]["occupied"]
                .as_u64()
                .expect("an occupied count"),
            "the array is the occupied cells and nothing else"
        );
        assert!(
            cells.len() < 1_920,
            "1917 cells are unreached, and none of them is on this response"
        );
        assert!(
            !cells
                .iter()
                .any(|cell| cell["cell"] == json!(unscored_cell)),
            "an unscored entry never takes a cell, so its cell is unoccupied: \
             {unscored_cell}"
        );
        for cell in &cells {
            assert_ne!(
                cell["fitness"],
                Value::Null,
                "an occupied cell was taken on evidence: {cell:?}"
            );
            assert_ne!(
                cell["fitness"]["n"],
                json!(0),
                "a mean over no runs is not a measurement anybody made: {cell:?}"
            );
        }
    }

    /// An occupied cell with no figure says **which** absence it is.
    ///
    /// Found on a live run, not reasoned about: the route served three occupied
    /// cells, every one with `fitness: null`, beside `unscored: 0`. Both numbers
    /// were right and together they were unreadable — `unscored` counts
    /// `EntryStatus::Unscored`, while `fitness` is `null` whenever the entry has no
    /// distribution under the metric this archive selects on, which a *committed*
    /// entry can also lack. One `null` for two situations left the sheet drawing a
    /// grey mark that the summary said did not exist.
    ///
    /// Read under a metric nothing was measured on, which is that second case for
    /// every cell at once.
    #[test]
    fn a_cell_with_no_figure_says_which_absence_it_is() {
        use agent_contracts::types::MetricRef;

        let filled = crate::tests_support::filled_archive();
        let elsewhere = MetricRef::from(HashId::from_sha256([0x5e; 32]));
        let snap = crate::archive::snapshot(
            &filled.view,
            &elsewhere,
            7_000,
            crate::archive::SnapshotRebuild::none(),
        );

        assert_eq!(
            snap.metric, elsewhere,
            "the snapshot names the metric its figures are under, so a mean is \
             never a number with no claim attached"
        );
        assert!(
            !snap.cells.is_empty(),
            "the cells are still held; it is the figure that is missing"
        );
        assert_eq!(
            snap.without_fitness,
            snap.cells.len() as u64,
            "nothing was measured under this metric, so every occupied cell is \
             without a figure — and the summary says the same number the sheet draws"
        );
        for cell in &snap.cells {
            assert!(cell.fitness.is_none());
            assert_eq!(
                cell.absent,
                Some(crate::archive::FitnessAbsent::NotUnderMetric),
                "measured, but not on this metric: a comparison this archive \
                 cannot make, which is not the same as never having been measured"
            );
        }

        // And the other direction: under the metric the cells were taken on, every
        // one carries its figure and nothing claims an absence.
        let real = crate::archive::snapshot(
            &filled.view,
            &filled.metric,
            7_000,
            crate::archive::SnapshotRebuild::none(),
        );
        assert_eq!(real.without_fitness, 0);
        for cell in &real.cells {
            assert!(cell.absent.is_none(), "a figure and a reason it is missing");
            assert!(cell.fitness.is_some());
        }
        assert_eq!(
            real.unscored, 1,
            "the registered-and-never-measured Unit is still counted, and it is \
             still not a cell"
        );
    }

    /// `Config::dev` runs no search, so there is no spec, no grid and nothing a
    /// coverage fraction could be a fraction *of*. The route refuses and names
    /// what is missing, because a `200` with `{occupied: 0, total: 0}` and an
    /// empty `cells` is indistinguishable from a real archive nothing has reached
    /// yet — and the denominator would be invented.
    #[test]
    fn a_node_with_no_search_refuses_the_archive_rather_than_inventing_an_empty_one() {
        let mut service = service();
        let response = service.handle("GET", "/archive", Some("t-viewer"), &json!({}), 1_000);
        assert_eq!(response.status, 503, "{:?}", response.body);
        assert!(
            response.body["error"]["detail"]
                .as_str()
                .expect("a detail")
                .contains("no search is configured"),
            "the refusal names it: {:?}",
            response.body
        );
        assert!(
            response.body.get("coverage").is_none(),
            "nothing on a refusal looks like an archive: {:?}",
            response.body
        );

        // A search that declares no archive is a third situation, and a legal
        // one: the funnel runs and no cell is ever taken.
        let mut without_archive = service;
        with_search(&mut without_archive);
        without_archive
            .config
            .search
            .as_mut()
            .expect("a search section")
            .archive = None;
        let response =
            without_archive.handle("GET", "/archive", Some("t-viewer"), &json!({}), 1_000);
        assert_eq!(response.status, 503, "{:?}", response.body);
        assert!(
            response.body["error"]["detail"]
                .as_str()
                .expect("a detail")
                .contains("without an archive"),
            "{:?}",
            response.body
        );

        // Configured with one and not yet committed is the last, and resolves on
        // its own: the next tick publishes a snapshot.
        let mut service = without_archive;
        with_search(&mut service);
        let response = service.handle("GET", "/archive", Some("t-viewer"), &json!({}), 1_000);
        assert_eq!(response.status, 503, "{:?}", response.body);
        assert!(
            response.body["error"]["detail"]
                .as_str()
                .expect("a detail")
                .contains("has not published"),
            "{:?}",
            response.body
        );
    }

    // -----------------------------------------------------------------------
    // The campaign routes, at `Service::handle`.
    // -----------------------------------------------------------------------

    fn campaign_id() -> agent_contracts::types::HashId {
        agent_contracts::types::HashId::from_sha256([9; 32])
    }

    fn campaign_event(kind: &str, seq: u64, data: Value) -> Event {
        Event {
            id: agent_contracts::types::EventId {
                shard: "pop-1-0".to_owned(),
                seq,
            },
            shard: "pop-1-0".to_owned(),
            seq,
            prev: agent_contracts::types::HashId::from_sha256([0; 32]),
            ts: 900 + seq as i64,
            actor: Actor::System("s1".to_owned()),
            kind: kind.to_owned(),
            subject: campaign_id(),
            data,
            evidence: vec![],
        }
    }

    fn a_campaign_in_the_log(service: &mut Service) {
        let budget = json!({"tokens": 0, "cost": 2.5, "wall_ms": 0, "runs": 0});
        service.replay(
            "pop-1-0",
            &[
                campaign_event(
                    "campaign_started",
                    0,
                    json!({
                        "campaign": campaign_id(),
                        "meta_optimizer": agent_contracts::types::HashId::from_sha256([8; 32]),
                        "optimizer_template":
                            agent_contracts::types::HashId::from_sha256([4; 32]),
                        "budget": budget,
                        "seeds": [],
                        "method": "mcmc",
                        "stop": {
                            "plateau": {
                                "metric": "value_function",
                                "window": 5,
                                "min_improvement": 0.01,
                                "consecutive": 2,
                            },
                            "confirm_with_real_eval": true,
                            "hard": {"budget": budget, "max_generations": 2},
                        },
                    }),
                ),
                campaign_event(
                    "generation",
                    1,
                    json!({
                        "population": {
                            "id": "pop-1", "kind": "agent", "level": 2, "shard": "pop-1-0",
                        },
                        "gen": 0,
                        "evaluated": 3,
                        "committed": 1,
                        "cost": {"tokens": 10, "cost": 0.25, "wall_ms": 5, "runs": 3},
                        "value": 0.4,
                    }),
                ),
            ],
        );
    }

    /// The Campaigns view asks what is running, against what budget and stop policy,
    /// and whether it is beating its baseline. Nothing served any of it: `GET
    /// /campaigns` is the route, and what it answers with is a **fold of the log**,
    /// so it is the deployment's campaigns and not this process's.
    #[test]
    fn the_campaign_route_serves_what_the_log_says_each_campaign_did() {
        let mut service = service();
        let empty = service.handle("GET", "/campaigns", Some("t-viewer"), &json!({}), 1_000);
        assert_eq!(empty.status, 200, "{:?}", empty.body);
        assert_eq!(
            empty.body["campaigns"],
            json!([]),
            "a log that names no campaign is a readable state"
        );
        assert!(empty.body["running"].is_null());
        assert!(
            empty.body["running_absent"]
                .as_str()
                .expect("the reason")
                .contains("[search.campaign]"),
            "an absent campaign says which section declares one: {:?}",
            empty.body
        );

        a_campaign_in_the_log(&mut service);
        let response = service.handle("GET", "/campaigns", Some("t-viewer"), &json!({}), 1_000);
        assert_eq!(response.status, 200, "{:?}", response.body);
        assert_eq!(response.body["as_of"], json!(1_000));
        assert_eq!(
            response.body["rebuilt"], true,
            "unlike the archive's, this projection is rebuilt from the log"
        );
        assert_eq!(response.body["unreadable"], json!(0));
        let row = &response.body["campaigns"][0];
        assert_eq!(row["id"], json!(campaign_id()));
        assert_eq!(row["declared"]["method"], "mcmc");
        assert_eq!(row["declared"]["budget"]["cost"], json!(2.5));
        assert_eq!(row["declared"]["stop"]["hard"]["max_generations"], json!(2));
        // The figure travels with its `n`: one slice's value and forty slices' are
        // different claims (`web/SPEC.md` rule 1).
        assert_eq!(row["slices"]["n"], json!(1));
        assert_eq!(row["slices"]["best_value"], json!(0.4));
        assert_eq!(row["slices"]["spent"]["cost"], json!(0.25));
        assert_eq!(row["slices"]["advancing"], json!(1));
        assert!(
            row["last_stop"].is_null(),
            "a campaign that has not stopped has no stop, not a stop of nothing"
        );
        assert!(
            row["baseline"].is_null(),
            "nothing appends `baseline_result` yet, and an absent baseline is not a tie"
        );
    }

    /// The running campaign is a second claim and is kept apart from the fold: the
    /// goal is not in the log at all, and the method it reports is **not** evidence
    /// that the method was chosen — `rl` is refused at start-up, so the snapshot
    /// carries why no policy is held.
    #[test]
    fn the_running_campaign_is_published_by_the_writer_and_says_it_holds_no_policy() {
        let mut service = service();
        a_campaign_in_the_log(&mut service);
        service.campaign_running = Some(crate::campaign::Running {
            id: campaign_id(),
            goal: "a cheaper assistant at no loss of quality".to_owned(),
            meta_optimizer: agent_contracts::types::HashId::from_sha256([8; 32]),
            optimizer_template: agent_contracts::types::HashId::from_sha256([4; 32]),
            method: agent_contracts::campaign::MethodRef::Mcmc,
            budget: agent_contracts::types::Budget {
                tokens: 0,
                cost: 2.5,
                wall_ms: 0,
                runs: 0,
            },
            stop: Default::default(),
            populations: vec![],
            as_of: 950,
            policy: None,
            policy_absent: Some(crate::campaign::NO_POLICY),
            last_result: None,
        });

        let response = service.handle("GET", "/campaigns", Some("t-viewer"), &json!({}), 1_000);
        assert_eq!(response.body["running"]["id"], json!(campaign_id()));
        assert_eq!(
            response.body["running"]["goal"], "a cheaper assistant at no loss of quality",
            "the goal is on the running campaign and nowhere in the log"
        );
        assert_eq!(
            response.body["running"]["as_of"],
            json!(950),
            "the writer's snapshot carries when it was taken, not when it was read"
        );
        assert!(response.body["running"]["policy"].is_null());
        assert!(
            response.body["running"]["policy_absent"]
                .as_str()
                .expect("the reason")
                .contains("rl::restore"),
            "an absent policy says why, so `mcmc` is not read as a preference: {:?}",
            response.body["running"]
        );
        assert!(response.body["running_absent"].is_null());
    }

    /// One campaign, and the two ways it can be unknown. A campaign the writer is
    /// driving and has appended nothing for yet is served with the reason rather
    /// than a `404`: that one resolves on its own.
    #[test]
    fn a_campaign_the_log_does_not_name_is_not_found_and_a_malformed_id_is_a_bad_request() {
        let mut service = service();
        a_campaign_in_the_log(&mut service);

        let found = service.handle(
            "GET",
            &format!("/campaigns/{}", campaign_id().as_str()),
            Some("t-viewer"),
            &json!({}),
            1_000,
        );
        assert_eq!(found.status, 200, "{:?}", found.body);
        assert_eq!(found.body["campaign"]["slices"]["n"], json!(1));
        assert!(found.body["campaign_absent"].is_null());

        let other = agent_contracts::types::HashId::from_sha256([1; 32]);
        let missing = service.handle(
            "GET",
            &format!("/campaigns/{}", other.as_str()),
            Some("t-viewer"),
            &json!({}),
            1_000,
        );
        assert_eq!(missing.status, 404, "{:?}", missing.body);
        assert_eq!(
            missing.body["error"]["code"],
            json!(agent_contracts::types::ErrorCode::BadRequest),
            "`ErrorCode` has no `not_found`, so the status is what distinguishes it"
        );
        assert_eq!(missing.body["error"]["retryable"], false);
        assert!(
            missing.body["error"].get("needs").is_none(),
            "a campaign nobody holds is not a permission problem"
        );

        let malformed = service.handle(
            "GET",
            "/campaigns/not-a-hash",
            Some("t-viewer"),
            &json!({}),
            1_000,
        );
        assert_eq!(
            malformed.status, 400,
            "a path segment that is not a hash is a bad request, not a campaign to go \
             looking for: {:?}",
            malformed.body
        );
    }

    /// A tokenless read is `401` with the uniform body, and a viewer may perform it:
    /// the campaign routes are reads like every other.
    #[test]
    fn the_campaign_routes_need_a_token_and_no_more_than_a_viewers_role() {
        let mut service = service();
        for path in ["/campaigns", "/campaigns/sha256:00"] {
            let refused = service.handle("GET", path, None, &json!({}), 1_000);
            assert_eq!(refused.status, 401, "{path}: {:?}", refused.body);
            assert_eq!(
                refused.body["error"]["code"],
                json!(agent_contracts::types::ErrorCode::Unauthorized)
            );
            assert_eq!(refused.body["error"]["retryable"], false);
            assert!(
                refused.body["error"].get("needs").is_none(),
                "{path}: a missing token has no role to compare against yet"
            );
        }
        let allowed = service.handle("GET", "/campaigns", Some("t-viewer"), &json!({}), 1_000);
        assert_eq!(allowed.status, 200, "{:?}", allowed.body);
    }

    /// `GET /rl` is refused before it reaches anything, with the uniform body — the
    /// check is the route table's and happens in `handle`, not in the HTTP layer that
    /// serves the route. And a request that *is* admitted and still arrives here is
    /// a wiring bug rather than a condition a caller can fix, which is the answer it
    /// gets.
    #[test]
    fn the_policy_route_refuses_a_tokenless_read_in_handle_and_is_served_elsewhere() {
        let mut service = service();
        let refused = service.handle("GET", "/rl", None, &json!({}), 1_000);
        assert_eq!(refused.status, 401, "{:?}", refused.body);
        assert_eq!(
            refused.body["error"]["code"],
            json!(agent_contracts::types::ErrorCode::Unauthorized)
        );
        assert_eq!(refused.body["error"]["retryable"], false);
        assert!(refused.body["error"].get("needs").is_none());

        let misrouted = service.handle("GET", "/rl", Some("t-viewer"), &json!({}), 1_000);
        assert_eq!(
            misrouted.status, 500,
            "the HTTP layer holds the store and serves this one: {:?}",
            misrouted.body
        );
        assert_eq!(
            misrouted.body["error"]["code"],
            json!(agent_contracts::types::ErrorCode::InfraError),
            "a store-served route reaching the dispatcher is the service's fault"
        );
    }

    #[test]
    fn the_health_route_says_whether_this_deployment_needs_anything_external() {
        let mut service = service();
        let response = service.handle("GET", "/healthz", None, &json!({}), 1_000);
        assert_eq!(response.body["needs_external_services"], false);
        assert_eq!(response.body["four_eyes"], true);
        assert_eq!(response.body["profile"], "dev");
    }
}
