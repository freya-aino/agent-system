//! The API: REST+JSON, every mutation carrying an idempotency key.
//!
//! Routing is a pure function of the method and path ([`Route::parse`]), and each
//! route declares the [`Action`] it needs, so there is **no handler that forgets
//! the permission check**: the dispatcher authorizes from the route itself and
//! hands the handler the actor to attribute the Event to.
//!
//! **Nothing here edits a Unit, a bundle or an event.** Changing behaviour means a
//! new Unit, evaluated. The write surface is: experiments, budgets, approvals, the
//! policy draft, the kill switch, and telemetry ingestion.
//!
//! **`POST /telemetry` is the only route an S2 instance may reach**, and it is the
//! only one whose principal is an instance rather than a human or a worker.

use agent_contracts::types::ErrorCode;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::auth::{Action, Principal};
use crate::error::{Result, S1Error};

/// Every route the service serves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Route {
    Health,
    /// The published OpenAPI document.
    OpenApi,
    ListExperiments,
    SubmitExperiment,
    GetExperiment(String),
    PauseExperiment(String),
    ResumeExperiment(String),
    CancelExperiment(String),
    GetLineage(String),
    GetUnit(String),
    ListJobs,
    ListBudgets,
    SetBudget(String),
    ListPromotions,
    GetPromotion(String),
    ApprovePromotion(String),
    RejectPromotion(String),
    ListDeployments,
    DeploymentMembers(String),
    DeploymentFunctions(String),
    DrainMember(String),
    GetPolicy,
    PutPolicy,
    SetAutoIncorporate,
    QueryEvents,
    /// The SSE variant of the same query.
    SubscribeEvents,
    /// The same query, answered by the store instead of the window.
    ///
    /// **A route of its own and not a flag on [`Route::QueryEvents`]**, because the
    /// two have different latency and different pagination: the window pages on the
    /// feed's monotonic cursor and this pages on an opaque cursor C4 issued inside
    /// one shard. A flag would make one documented path mean two things, and the
    /// sentence `/events` carries — that it is a window — would be true of half the
    /// requests to it. Served outside the dispatcher, like [`Route::Rl`].
    EventsHistory,
    /// The QD archive's coverage and the cell each elite holds.
    ///
    /// One segment and all of it lowercase, because `routes()` is the published
    /// surface and the test that enumerates the router brute-forces paths of one
    /// to three lowercase segments out of this file's own string literals. The
    /// path literal is written here and nowhere else.
    Archive,
    /// The campaigns this shard's log names, and the one the writer is driving.
    ///
    /// One lowercase segment, under the same rule as [`Route::Archive`]: the path
    /// literal is written here and nowhere else, because
    /// `the_document_covers_exactly_the_routes_the_router_serves` harvests this
    /// file's own string literals to enumerate the router.
    ListCampaigns,
    GetCampaign(String),
    /// The RL policy this shard's log names: the checkpoint, verified against the
    /// hash that named it, and whether this node runs under one.
    ///
    /// **Served outside the dispatcher**, like [`Route::GetUnit`]: the fold yields a
    /// hash and the bytes behind it are a store read, the store is async and a
    /// handler is not. Admitted through `Service::admit_read`, so being served there
    /// is a statement about who holds the store and not about who may read.
    Rl,
    ListKillSwitches,
    EngageKillSwitch,
    ReleaseKillSwitch(String),
    /// S2 → S1. The only surface an instance may reach.
    Telemetry,
    /// Who the caller is, and the action→role table [`admit`] authorizes from.
    ///
    /// **For annotation only. It must never be used to hide or disable a
    /// control** — that is rule 3 in `web/SPEC.md`. See the handler.
    Me,
    /// The management UI's static assets.
    Asset(String),
    NotFound,
}

/// Percent-decode one path segment.
///
/// Hand-written, because the alternative is a crate for thirty lines and
/// `deps.md` runs a deliberate budget. Invalid escapes are **left as they were
/// written** rather than dropped or rejected: a segment that is not a valid
/// escape is not a route, so it falls through to the same refusal it would have
/// had, with the text the caller sent in the message. Decoding is per segment,
/// so an encoded `/` never becomes a segment boundary — a decode over the whole
/// path would let `%2F` invent a path depth the router never matched.
fn percent_decode(segment: &str) -> String {
    if !segment.contains('%') {
        return segment.to_owned();
    }
    let bytes = segment.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).ok();
            match hex.and_then(|h| u8::from_str_radix(h, 16).ok()) {
                Some(byte) => {
                    out.push(byte);
                    i += 3;
                    continue;
                }
                None => {
                    out.push(bytes[i]);
                    i += 1;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    // A segment that does not decode to UTF-8 is not a route either, and the
    // undecoded text is the more useful thing to put in the refusal.
    String::from_utf8(out).unwrap_or_else(|_| segment.to_owned())
}

impl Route {
    /// Parse one request line.
    ///
    /// **Path segments are percent-decoded before they are matched**, and that is
    /// not a refinement — without it a large part of the interface could not
    /// reach the service that serves it. Every id this table carries in a path is
    /// a `HashId`, which is written `sha256:<hex>`; a browser client that builds
    /// the path with `encodeURIComponent` sends the colon as `%3A`, and matching
    /// the raw target meant the segment was `sha256%3A…` and `parse_hash` refused
    /// it as "not a hash". Both of these are the same request:
    ///
    /// ```text
    /// GET /units/sha256:246b9fce…     -> 200
    /// GET /units/sha256%3A246b9fce…   -> 400 bad_request "bad request at hash"
    /// ```
    ///
    /// It affected a deployment's members and functions, a lineage, a Unit and a
    /// promotion — so Lineage, Unit, Promotion detail and Live members were all
    /// unreachable. The browser tier could not see it, because it intercepts by
    /// URL pattern and never sends the request; the `@live` tier found it on its
    /// first run against a real node.
    ///
    /// Decoded here rather than in the client, because the client is not the only
    /// caller: a link pasted into an incident channel, a `curl`, or anything else
    /// that encodes a legal `pchar` must reach the same route. `:` is legal in a
    /// path segment, so the client was not wrong either — the server was the half
    /// that could not read what the other half may legitimately send.
    ///
    /// `Route::Asset` keeps the **raw** path. Its own refusals live in
    /// [`crate::assets`] and are written against what the request actually said;
    /// decoding a segment on the way there would hand that code a `..` it never
    /// received.
    pub fn parse(method: &str, path: &str) -> Route {
        let path = path.split('?').next().unwrap_or(path);
        let raw: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
        let decoded: Vec<String> = raw.iter().map(|segment| percent_decode(segment)).collect();
        let segments: Vec<&str> = decoded.iter().map(String::as_str).collect();
        match (method, segments.as_slice()) {
            ("GET", ["healthz"]) => Route::Health,
            ("GET", ["openapi.json"]) => Route::OpenApi,

            ("GET", ["experiments"]) => Route::ListExperiments,
            ("POST", ["experiments"]) => Route::SubmitExperiment,
            ("GET", ["experiments", id]) => Route::GetExperiment((*id).to_owned()),
            ("POST", ["experiments", id, "pause"]) => Route::PauseExperiment((*id).to_owned()),
            ("POST", ["experiments", id, "resume"]) => Route::ResumeExperiment((*id).to_owned()),
            ("POST", ["experiments", id, "cancel"]) => Route::CancelExperiment((*id).to_owned()),

            ("GET", ["lineages", root]) => Route::GetLineage((*root).to_owned()),
            ("GET", ["units", hash]) => Route::GetUnit((*hash).to_owned()),
            ("GET", ["jobs"]) => Route::ListJobs,
            ("GET", ["budgets"]) => Route::ListBudgets,
            ("POST", ["budgets", id]) => Route::SetBudget((*id).to_owned()),

            ("GET", ["promotions"]) => Route::ListPromotions,
            ("GET", ["promotions", id]) => Route::GetPromotion((*id).to_owned()),
            ("POST", ["promotions", id, "approve"]) => Route::ApprovePromotion((*id).to_owned()),
            ("POST", ["promotions", id, "reject"]) => Route::RejectPromotion((*id).to_owned()),

            ("GET", ["deployments"]) => Route::ListDeployments,
            ("GET", ["deployments", root, "members"]) => {
                Route::DeploymentMembers((*root).to_owned())
            }
            ("GET", ["deployments", root, "functions"]) => {
                Route::DeploymentFunctions((*root).to_owned())
            }
            ("POST", ["deployments", root, "drain"]) => Route::DrainMember((*root).to_owned()),

            ("GET", ["policy"]) => Route::GetPolicy,
            ("POST", ["policy"]) => Route::PutPolicy,
            ("POST", ["policy", "auto-incorporate"]) => Route::SetAutoIncorporate,

            ("GET", ["events"]) => Route::QueryEvents,
            ("GET", ["events", "subscribe"]) => Route::SubscribeEvents,
            ("GET", ["events", "history"]) => Route::EventsHistory,

            ("GET", ["archive"]) => Route::Archive,

            ("GET", ["campaigns"]) => Route::ListCampaigns,
            ("GET", ["campaigns", id]) => Route::GetCampaign((*id).to_owned()),

            ("GET", ["rl"]) => Route::Rl,

            ("GET", ["killswitch"]) => Route::ListKillSwitches,
            ("POST", ["killswitch"]) => Route::EngageKillSwitch,
            ("DELETE", ["killswitch", id]) => Route::ReleaseKillSwitch((*id).to_owned()),

            ("POST", ["telemetry"]) => Route::Telemetry,

            ("GET", ["me"]) => Route::Me,

            ("GET", []) => Route::Asset("index.html".to_owned()),
            // The raw segments, not the decoded ones: see the note on `parse`.
            ("GET", _) if !raw.is_empty() => Route::Asset(raw.join("/")),
            _ => Route::NotFound,
        }
    }

    /// The action this route performs. **The permission check reads this**, so a
    /// new route cannot be added without saying what it needs.
    pub fn action(&self) -> Action {
        match self {
            Route::Health
            | Route::OpenApi
            | Route::ListExperiments
            | Route::GetExperiment(_)
            | Route::GetLineage(_)
            | Route::GetUnit(_)
            | Route::ListJobs
            | Route::ListBudgets
            | Route::ListPromotions
            | Route::GetPromotion(_)
            | Route::ListDeployments
            | Route::DeploymentMembers(_)
            | Route::DeploymentFunctions(_)
            | Route::GetPolicy
            | Route::QueryEvents
            | Route::SubscribeEvents
            | Route::EventsHistory
            | Route::Archive
            | Route::ListCampaigns
            | Route::GetCampaign(_)
            | Route::Rl
            | Route::ListKillSwitches
            | Route::Asset(_)
            | Route::Me
            | Route::NotFound
            // Telemetry is authenticated by the envelope's own signature against a
            // registered instance key, which is a stronger check than a role: the
            // route is listed as a read so no human role grants it.
            | Route::Telemetry => Action::Read,

            Route::SubmitExperiment => Action::SubmitExperiment,
            Route::PauseExperiment(_) | Route::ResumeExperiment(_) => Action::PauseExperiment,
            Route::CancelExperiment(_) => Action::CancelExperiment,
            Route::SetBudget(_) => Action::SetBudget,
            Route::ApprovePromotion(_) | Route::RejectPromotion(_) => {
                Action::IncorporateProposal
            }
            Route::DrainMember(_) => Action::DrainMember,
            Route::PutPolicy => Action::IssuePolicy,
            Route::SetAutoIncorporate => Action::SetAutoIncorporate,
            Route::EngageKillSwitch => Action::EngageKillSwitch,
            Route::ReleaseKillSwitch(_) => Action::ReleaseKillSwitch,
        }
    }

    /// Whether this route changes state. A mutation needs an idempotency key.
    pub fn mutating(&self) -> bool {
        !matches!(self.action(), Action::Read)
    }

    /// Whether an unauthenticated caller may reach it. Only the health route and
    /// the assets: a dashboard that needed a token to render its login page would
    /// be unusable.
    pub fn public(&self) -> bool {
        matches!(self, Route::Health | Route::Asset(_) | Route::OpenApi)
    }
}

/// One API response.
#[derive(Debug, Clone, PartialEq)]
pub struct ApiResponse {
    pub status: u16,
    pub body: Value,
    /// `text/event-stream` for the SSE route, `application/json` otherwise.
    pub content_type: &'static str,
}

impl ApiResponse {
    pub fn ok(body: Value) -> ApiResponse {
        ApiResponse {
            status: 200,
            body,
            content_type: "application/json",
        }
    }

    pub fn created(body: Value) -> ApiResponse {
        ApiResponse {
            status: 201,
            body,
            content_type: "application/json",
        }
    }

    /// The error body: `{code, detail, retryable}`, plus `needs` where the
    /// refusal has a role to name.
    ///
    /// `needs` is a **sibling field** rather than prose. `code` is `unauthorized`
    /// for a missing token and for an insufficient role alike, so a client that
    /// honours "always show why" had to find the role by matching a sentence in
    /// `detail` — and a sentence is not an interface. The field is additive and
    /// optional: a reader that only knows the three fields reads them unchanged,
    /// and nothing emits `needs` where there is no role to name.
    pub fn error(error: &S1Error) -> ApiResponse {
        let mut body = json!({
            "error": {
                "code": error.code(),
                "detail": format!("{error}"),
                "retryable": error.retryable(),
            }
        });
        if let Some(needs) = error.needs() {
            body["error"]["needs"] = json!(needs);
        }
        ApiResponse {
            status: error.status(),
            body,
            content_type: "application/json",
        }
    }
}

/// The envelope every mutating request carries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mutation<T> {
    /// Every mutation carries one, so a retried POST does not do the work twice.
    pub idempotency_key: String,
    #[serde(flatten)]
    pub body: T,
}

/// Check a request before a handler runs: the key, then the permission.
pub fn admit(route: &Route, principal: Option<&Principal>, body: &Value) -> Result<AdmittedCall> {
    if route == &Route::NotFound {
        return Err(S1Error::not_found("route", "unknown"));
    }
    if route.public() {
        return Ok(AdmittedCall {
            actor: None,
            idempotency_key: None,
        });
    }
    let principal = principal.ok_or_else(|| S1Error::Unauthenticated {
        detail: "this route needs a token".to_owned(),
    })?;
    // Telemetry is the one route an instance reaches, and a human never does: its
    // body is verified by signature, not by role.
    if route == &Route::Telemetry {
        return match principal {
            Principal::Instance { .. } => Ok(AdmittedCall {
                actor: Some(principal.actor()),
                idempotency_key: None,
            }),
            _ => Err(S1Error::Forbidden {
                detail: "the telemetry endpoint is for S2 instances".to_owned(),
                needs: "a registered instance key".to_owned(),
            }),
        };
    }
    if matches!(principal, Principal::Instance { .. }) {
        return Err(S1Error::Forbidden {
            detail: "an S2 instance has one endpoint and no other".to_owned(),
            needs: "a human or worker token".to_owned(),
        });
    }
    let actor = principal.authorize(route.action())?;
    let idempotency_key = if route.mutating() {
        let key = body
            .get("idempotency_key")
            .and_then(Value::as_str)
            .filter(|key| !key.is_empty())
            .ok_or_else(|| {
                S1Error::bad_request(
                    "idempotency_key",
                    "every mutation carries an idempotency key",
                )
            })?;
        Some(key.to_owned())
    } else {
        None
    };
    Ok(AdmittedCall {
        actor: Some(actor),
        idempotency_key,
    })
}

/// What `admit` established: who is calling, and the key to deduplicate on.
#[derive(Debug, Clone, PartialEq)]
pub struct AdmittedCall {
    pub actor: Option<agent_contracts::trace_event::Actor>,
    pub idempotency_key: Option<String>,
}

/// The published surface: every path, its method, and the route it must parse to.
///
/// **A list of values, so the compiler cannot prove it complete** — but both
/// directions are now tested. Every entry here parses to the route it claims
/// (`every_documented_path_is_one_the_router_serves`), which is the direction that
/// was wrong: five paths were advertised in a colon form `Route::parse` cannot
/// match. And every route the router answers appears here
/// (`the_document_covers_exactly_the_routes_the_router_serves`), which is the
/// direction that let three served routes go unadvertised: `Route::parse` is a pure
/// function of the method and the path's segments, so that test enumerates its
/// routes by probing it rather than by trusting a second hand-written list.
pub fn routes() -> Vec<(&'static str, &'static str, Route)> {
    vec![
        ("get", "/healthz", Route::Health),
        ("get", "/experiments", Route::ListExperiments),
        ("post", "/experiments", Route::SubmitExperiment),
        (
            "get",
            "/experiments/{id}",
            Route::GetExperiment(String::new()),
        ),
        (
            "post",
            "/experiments/{id}/pause",
            Route::PauseExperiment(String::new()),
        ),
        (
            "post",
            "/experiments/{id}/resume",
            Route::ResumeExperiment(String::new()),
        ),
        (
            "post",
            "/experiments/{id}/cancel",
            Route::CancelExperiment(String::new()),
        ),
        ("get", "/lineages/{root}", Route::GetLineage(String::new())),
        ("get", "/units/{hash}", Route::GetUnit(String::new())),
        ("get", "/openapi.json", Route::OpenApi),
        ("get", "/jobs", Route::ListJobs),
        ("get", "/budgets", Route::ListBudgets),
        ("post", "/budgets/{id}", Route::SetBudget(String::new())),
        ("get", "/promotions", Route::ListPromotions),
        (
            "get",
            "/promotions/{id}",
            Route::GetPromotion(String::new()),
        ),
        (
            "post",
            "/promotions/{id}/approve",
            Route::ApprovePromotion(String::new()),
        ),
        (
            "post",
            "/promotions/{id}/reject",
            Route::RejectPromotion(String::new()),
        ),
        ("get", "/deployments", Route::ListDeployments),
        (
            "get",
            "/deployments/{root}/members",
            Route::DeploymentMembers(String::new()),
        ),
        (
            "get",
            "/deployments/{root}/functions",
            Route::DeploymentFunctions(String::new()),
        ),
        (
            "post",
            "/deployments/{root}/drain",
            Route::DrainMember(String::new()),
        ),
        ("get", "/policy", Route::GetPolicy),
        (
            "post",
            "/policy/auto-incorporate",
            Route::SetAutoIncorporate,
        ),
        ("post", "/policy", Route::PutPolicy),
        ("get", "/events", Route::QueryEvents),
        ("get", "/events/subscribe", Route::SubscribeEvents),
        ("get", "/events/history", Route::EventsHistory),
        ("get", "/archive", Route::Archive),
        ("get", "/campaigns", Route::ListCampaigns),
        ("get", "/campaigns/{id}", Route::GetCampaign(String::new())),
        ("get", "/rl", Route::Rl),
        ("get", "/killswitch", Route::ListKillSwitches),
        ("post", "/killswitch", Route::EngageKillSwitch),
        (
            "delete",
            "/killswitch/{id}",
            Route::ReleaseKillSwitch(String::new()),
        ),
        ("post", "/telemetry", Route::Telemetry),
        ("get", "/me", Route::Me),
    ]
}

/// The published OpenAPI document, as far as this crate fixes it: the paths, their
/// methods and the role each one needs. Built from [`routes`], which is checked
/// against `Route::parse`, so a documented path is one a caller can reach.
pub fn openapi() -> Value {
    let mut paths = serde_json::Map::new();
    for (method, path, route) in routes() {
        let entry = paths.entry(path.to_owned()).or_insert_with(|| json!({}));
        entry[method] = json!({
            "x-role": route.action().needs().as_str(),
            "x-mutating": route.mutating(),
        });
    }
    json!({
        "openapi": "3.1.0",
        "info": {"title": "agent-system S1", "version": "0.1.0"},
        "paths": paths,
    })
}

/// The error body an unknown route gets.
pub fn not_found() -> ApiResponse {
    ApiResponse {
        status: 404,
        body: json!({"error": {"code": ErrorCode::BadRequest, "detail": "no such route"}}),
        content_type: "application/json",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::Role;

    fn human(role: Role) -> Principal {
        Principal::Human {
            id: "ada".into(),
            role,
        }
    }

    fn key() -> Value {
        json!({"idempotency_key": "k-1"})
    }

    #[test]
    fn the_routes_parse_the_way_the_spec_lists_them() {
        assert_eq!(Route::parse("GET", "/healthz"), Route::Health);
        assert_eq!(
            Route::parse("POST", "/experiments"),
            Route::SubmitExperiment
        );
        assert_eq!(
            Route::parse("POST", "/experiments/exp-1/pause"),
            Route::PauseExperiment("exp-1".into())
        );
        assert_eq!(
            Route::parse("GET", "/events?filter=kind&since=10"),
            Route::QueryEvents,
            "the query string is not part of the route"
        );
        assert_eq!(
            Route::parse("GET", "/events/subscribe"),
            Route::SubscribeEvents
        );
        assert_eq!(
            Route::parse("DELETE", "/killswitch/ks-1"),
            Route::ReleaseKillSwitch("ks-1".into())
        );
        assert_eq!(Route::parse("POST", "/telemetry"), Route::Telemetry);
        assert_eq!(
            Route::parse("GET", "/promotions/p-1"),
            Route::GetPromotion("p-1".into())
        );
        assert_eq!(
            Route::parse("GET", "/me"),
            Route::Me,
            "a route, not a file the asset fallback would look for"
        );
        assert_eq!(Route::parse("GET", "/"), Route::Asset("index.html".into()));
        assert_eq!(
            Route::parse("GET", "/assets/app.js"),
            Route::Asset("assets/app.js".into())
        );
        assert_eq!(Route::parse("PUT", "/experiments"), Route::NotFound);
    }

    /// A path segment that was percent-encoded is the same route as the one that
    /// was not, and the asset fallback still sees what the caller wrote.
    ///
    /// The defect this pins: every id this table carries in a path is a `HashId`,
    /// written `sha256:<hex>`. A browser client building the path with
    /// `encodeURIComponent` sends the colon as `%3A`, the raw segment did not
    /// parse as a hash, and `GET /units/sha256%3A…` was a `400 bad_request` while
    /// the identical unencoded request was a `200`. Lineage, Unit, Promotion
    /// detail and a deployment's members were all unreachable from the client that
    /// ships with the service. The browser tier could not see it — it intercepts
    /// by URL pattern and never sends the request — and the `@live` tier found it
    /// on its first run.
    #[test]
    fn an_encoded_path_segment_is_the_same_route_as_the_segment_it_encodes() {
        let hash = "sha256:246b9fce02eef53a61c484e67549d61ef6bb326dc5a6c844a75922035b6e7c10";
        let encoded = hash.replace(':', "%3A");
        for (raw, enc) in [
            (format!("/units/{hash}"), format!("/units/{encoded}")),
            (format!("/lineages/{hash}"), format!("/lineages/{encoded}")),
            (
                format!("/promotions/{hash}"),
                format!("/promotions/{encoded}"),
            ),
            (
                format!("/deployments/{hash}/members"),
                format!("/deployments/{encoded}/members"),
            ),
            (
                format!("/deployments/{hash}/functions"),
                format!("/deployments/{encoded}/functions"),
            ),
        ] {
            assert_eq!(
                Route::parse("GET", &raw),
                Route::parse("GET", &enc),
                "{enc} must reach the same route as {raw}"
            );
        }

        // Per segment, never over the whole path: an encoded slash must not
        // invent a path depth the router never matched.
        assert_eq!(
            Route::parse("GET", "/units/a%2Fb"),
            Route::parse("GET", "/units/a%2Fb"),
        );
        assert!(matches!(
            Route::parse("GET", "/deployments%2Ffoo%2Fmembers"),
            Route::Asset(_)
        ));

        // An invalid escape is left as it was written, so the refusal quotes the
        // caller rather than something this function invented.
        assert_eq!(
            Route::parse("GET", "/units/sha256%zz"),
            Route::GetUnit("sha256%zz".to_owned())
        );

        // The asset fallback sees the raw path: its own refusals are written
        // against what the request said, and decoding would hand it a `..` it
        // never received.
        assert_eq!(
            Route::parse("GET", "/assets/%2e%2e%2fetc%2fpasswd"),
            Route::Asset("assets/%2e%2e%2fetc%2fpasswd".to_owned())
        );
    }

    #[test]
    fn every_mutating_route_needs_a_role_above_viewer() {
        let mutating = [
            Route::SubmitExperiment,
            Route::PauseExperiment("e".into()),
            Route::CancelExperiment("e".into()),
            Route::SetBudget("b".into()),
            Route::ApprovePromotion("p".into()),
            Route::RejectPromotion("p".into()),
            Route::DrainMember("d".into()),
            Route::PutPolicy,
            Route::SetAutoIncorporate,
            Route::EngageKillSwitch,
            Route::ReleaseKillSwitch("k".into()),
        ];
        for route in mutating {
            assert!(route.mutating(), "{route:?}");
            assert!(route.action().needs() > Role::Viewer, "{route:?}");
            assert!(
                admit(&route, Some(&human(Role::Viewer)), &key()).is_err(),
                "{route:?} must not be a viewer's to perform"
            );
        }
    }

    #[test]
    fn every_mutation_must_carry_an_idempotency_key() {
        let admitted = admit(
            &Route::SubmitExperiment,
            Some(&human(Role::Operator)),
            &key(),
        )
        .unwrap();
        assert_eq!(admitted.idempotency_key.as_deref(), Some("k-1"));

        for body in [json!({}), json!({"idempotency_key": ""})] {
            let err = admit(
                &Route::SubmitExperiment,
                Some(&human(Role::Operator)),
                &body,
            )
            .unwrap_err();
            assert_eq!(err.status(), 400, "a retried POST must not do it twice");
        }
    }

    #[test]
    fn a_read_needs_a_token_but_no_key() {
        let admitted = admit(
            &Route::ListPromotions,
            Some(&human(Role::Viewer)),
            &json!({}),
        )
        .unwrap();
        assert_eq!(admitted.idempotency_key, None);
        assert!(admitted.actor.is_some(), "every call is attributed");

        let err = admit(&Route::ListPromotions, None, &json!({})).unwrap_err();
        assert_eq!(err.status(), 401);
    }

    /// The archive is the richest data in the system and had no route at all, so
    /// an operator could not see cell coverage. It is a **read**: nothing about
    /// looking at an archive changes it, and like every other read it needs a
    /// token.
    #[test]
    fn the_archive_is_a_read_that_needs_a_token_and_a_viewer_may_perform_it() {
        assert_eq!(Route::parse("GET", "/archive"), Route::Archive);
        assert_eq!(
            Route::parse("POST", "/archive"),
            Route::NotFound,
            "a cell is taken by the writer under the shard's fence, never by a caller"
        );
        assert_eq!(Route::Archive.action(), Action::Read);
        assert!(!Route::Archive.mutating());
        assert!(
            !Route::Archive.public(),
            "everything but the health route, the document and the assets needs a token"
        );

        let err = admit(&Route::Archive, None, &json!({})).unwrap_err();
        assert_eq!(err.status(), 401);
        let admitted = admit(&Route::Archive, Some(&human(Role::Viewer)), &json!({})).unwrap();
        assert_eq!(admitted.idempotency_key, None, "a read carries no key");
        assert!(admitted.actor.is_some(), "every call is attributed");
    }

    /// The Campaigns view in `web/SPEC.md` asks what the meta-optimizer is
    /// spending, under which method, and whether it is beating its baseline — and
    /// nothing served any of it. Both routes are reads: C7's campaign is driven by
    /// the writer under the shard's fence, never by a caller, so there is no method
    /// on this path that changes one.
    #[test]
    fn the_campaign_routes_are_reads_a_viewer_may_perform_and_no_caller_drives_a_campaign() {
        assert_eq!(Route::parse("GET", "/campaigns"), Route::ListCampaigns);
        assert_eq!(
            Route::parse("GET", "/campaigns/sha256:aa"),
            Route::GetCampaign("sha256:aa".into())
        );
        for method in ["POST", "PUT", "DELETE", "PATCH"] {
            assert_eq!(
                Route::parse(method, "/campaigns"),
                Route::NotFound,
                "{method} /campaigns: a campaign is the writer's to run, not a caller's"
            );
        }
        for route in [Route::ListCampaigns, Route::GetCampaign("c".into())] {
            assert_eq!(route.action(), Action::Read);
            assert!(!route.mutating(), "{route:?}");
            assert!(!route.public(), "{route:?}");
            let err = admit(&route, None, &json!({})).unwrap_err();
            assert_eq!(err.status(), 401, "{route:?}");
            let admitted = admit(&route, Some(&human(Role::Viewer)), &json!({})).unwrap();
            assert_eq!(admitted.idempotency_key, None, "a read carries no key");
            assert!(admitted.actor.is_some(), "every call is attributed");
        }
    }

    /// The policy route is a read, and `POST /rl` is nothing: a policy is trained by
    /// a campaign under the shard's fence and checkpointed by the writer, so there is
    /// no method here that sets one.
    #[test]
    fn the_policy_route_is_a_read_and_no_caller_sets_a_policy() {
        assert_eq!(Route::parse("GET", "/rl"), Route::Rl);
        for method in ["POST", "PUT", "DELETE", "PATCH"] {
            assert_eq!(
                Route::parse(method, "/rl"),
                Route::NotFound,
                "{method} /rl: a policy is what a campaign learned, not a value to set"
            );
        }
        assert_eq!(Route::Rl.action(), Action::Read);
        assert!(!Route::Rl.mutating());
        assert!(
            !Route::Rl.public(),
            "a read served outside the dispatcher is still a read that needs a token"
        );
        assert_eq!(
            admit(&Route::Rl, None, &json!({})).unwrap_err().status(),
            401
        );
        assert!(admit(&Route::Rl, Some(&human(Role::Viewer)), &json!({})).is_ok());
    }

    /// The deeper query is its own path, not a flag. `/events` says it is a window
    /// and this one is not, so one path cannot carry both claims — and the two page
    /// on cursors that cannot continue each other.
    #[test]
    fn the_event_history_is_a_route_beside_the_window_and_not_a_flag_on_it() {
        assert_eq!(Route::parse("GET", "/events/history"), Route::EventsHistory);
        assert_eq!(
            Route::parse("GET", "/events/history?kind=committed&limit=10"),
            Route::EventsHistory,
            "the query string is not part of the route"
        );
        assert_eq!(
            Route::parse("GET", "/events"),
            Route::QueryEvents,
            "and the window is still its own route, with its own latency"
        );
        for method in ["POST", "PUT", "DELETE", "PATCH"] {
            assert_eq!(
                Route::parse(method, "/events/history"),
                Route::NotFound,
                "{method} /events/history: the log is append-only and this is a read"
            );
        }
        assert_eq!(Route::EventsHistory.action(), Action::Read);
        assert!(!Route::EventsHistory.mutating());
        assert!(!Route::EventsHistory.public());
        assert_eq!(
            admit(&Route::EventsHistory, None, &json!({}))
                .unwrap_err()
                .status(),
            401,
            "being served outside the dispatcher says who holds the store, not who may read"
        );
        assert!(
            admit(
                &Route::EventsHistory,
                Some(&human(Role::Viewer)),
                &json!({})
            )
            .is_ok()
        );
    }

    #[test]
    fn the_health_route_and_the_assets_are_public_and_nothing_else_is() {
        for route in [
            Route::Health,
            Route::Asset("index.html".into()),
            Route::OpenApi,
        ] {
            assert!(route.public(), "{route:?}");
            assert!(admit(&route, None, &json!({})).is_ok());
        }
        for route in [
            Route::ListDeployments,
            Route::QueryEvents,
            // The stream is a read like any other. It is served outside `handle`
            // because it holds a connection, and for a while that was mistaken for
            // being public: the interception reached the stream without calling
            // `admit_read`, so the whole event log was readable with no credential.
            Route::SubscribeEvents,
            Route::Telemetry,
            Route::SubmitExperiment,
        ] {
            assert!(!route.public(), "{route:?}");
            assert!(admit(&route, None, &json!({})).is_err(), "{route:?}");
        }
    }

    #[test]
    fn telemetry_is_the_only_route_an_instance_reaches_and_a_human_does_not_reach_it() {
        let instance = Principal::Instance {
            instance: "eu-1".into(),
        };
        let admitted = admit(&Route::Telemetry, Some(&instance), &json!({})).unwrap();
        assert_eq!(
            admitted.actor,
            Some(agent_contracts::trace_event::Actor::Service("eu-1".into()))
        );

        for route in [
            Route::ListDeployments,
            Route::SubmitExperiment,
            Route::GetPolicy,
        ] {
            assert!(
                admit(&route, Some(&instance), &key()).is_err(),
                "{route:?}: an instance has one endpoint and no other"
            );
        }
        // And a human — even an admin — does not push telemetry: the envelope is
        // verified by signature, not by role.
        assert!(admit(&Route::Telemetry, Some(&human(Role::Admin)), &json!({})).is_err());
    }

    #[test]
    fn approving_a_promotion_is_an_approvers_act_and_the_policy_is_an_admins() {
        admit(
            &Route::ApprovePromotion("p-1".into()),
            Some(&human(Role::Approver)),
            &key(),
        )
        .unwrap();
        assert!(admit(&Route::PutPolicy, Some(&human(Role::Approver)), &key()).is_err());
        admit(&Route::PutPolicy, Some(&human(Role::Admin)), &key()).unwrap();
    }

    #[test]
    fn engaging_the_kill_switch_is_operator_and_releasing_it_is_admin() {
        admit(
            &Route::EngageKillSwitch,
            Some(&human(Role::Operator)),
            &key(),
        )
        .unwrap();
        assert!(
            admit(
                &Route::ReleaseKillSwitch("ks-1".into()),
                Some(&human(Role::Operator)),
                &key()
            )
            .is_err()
        );
        admit(
            &Route::ReleaseKillSwitch("ks-1".into()),
            Some(&human(Role::Admin)),
            &key(),
        )
        .unwrap();
    }

    #[test]
    fn there_is_no_route_that_edits_a_unit_a_bundle_or_an_event() {
        for (method, path) in [
            ("PUT", "/units/sha256:aa"),
            ("POST", "/units"),
            ("DELETE", "/events/1"),
            ("PUT", "/events/1"),
            ("POST", "/bundles"),
            ("DELETE", "/units/sha256:aa"),
        ] {
            let route = Route::parse(method, path);
            assert_eq!(
                route,
                Route::NotFound,
                "{method} {path}: changing behaviour means a new Unit, evaluated"
            );
        }
    }

    #[test]
    fn the_openapi_document_is_generated_from_the_route_table() {
        let document = openapi();
        assert_eq!(document["openapi"], "3.1.0");
        assert_eq!(
            document["paths"]["/policy"]["post"]["x-role"], "admin",
            "the document cannot drift from the service, because it is the table"
        );
        assert_eq!(document["paths"]["/experiments"]["get"]["x-role"], "viewer");
        assert_eq!(
            document["paths"]["/experiments"]["post"]["x-mutating"],
            true
        );
        assert_eq!(
            document["paths"]["/promotions/{id}/approve"]["post"]["x-role"],
            "approver"
        );
    }

    /// **The claim, checked.** The document's comment said it "cannot drift from the
    /// service, because it is the table" — and it had drifted: it advertised
    /// `/promotions/{id}:approve` and four other colon forms that `Route::parse`
    /// cannot match, and omitted three routes the service serves. A test asserting
    /// one path's role could not catch either.
    ///
    /// This closes the direction that matters most to a caller: every documented
    /// path is one they can actually reach.
    #[test]
    fn every_documented_path_is_one_the_router_serves() {
        for (method, path, route) in routes() {
            // A concrete value for each template segment, which is what a caller
            // would send.
            let concrete: String = path
                .split('/')
                .map(|segment| {
                    if segment.starts_with('{') {
                        "x"
                    } else {
                        segment
                    }
                })
                .collect::<Vec<_>>()
                .join("/");
            let parsed = Route::parse(&method.to_uppercase(), &concrete);
            assert_eq!(
                std::mem::discriminant(&parsed),
                std::mem::discriminant(&route),
                "the document advertises {method} {path}, which the router parses as \
                 {parsed:?} rather than {route:?}"
            );
        }
    }

    /// **The other direction, which nothing could check before.** The forward test
    /// above proves every documented path is reachable; it cannot notice a route
    /// the service serves and the document omits, which is how `GET /openapi.json`,
    /// the drain route and `POST /policy/auto-incorporate` went unadvertised.
    ///
    /// `Route::parse` is a pure function of the method and the path's segments, so
    /// its routes can be *enumerated* rather than listed by hand: take every
    /// segment-shaped string literal in this file — which is where a route's
    /// literal segments are written, so a new route brings its own vocabulary with
    /// it — cross it with the methods and the path depths the router matches on,
    /// and collect the routes that come back. Anything the router answers and the
    /// table omits fails here.
    #[test]
    fn the_document_covers_exactly_the_routes_the_router_serves() {
        use std::collections::{BTreeSet, HashMap};
        use std::mem::{Discriminant, discriminant};

        let source = include_str!("api.rs");
        let vocabulary: BTreeSet<&str> = source
            .split('"')
            .skip(1)
            .step_by(2)
            .filter(|literal| {
                !literal.is_empty()
                    && literal.len() <= 32
                    && literal
                        .chars()
                        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || "._-".contains(c))
            })
            // `{id}` and friends stand for any segment, and the router treats them
            // as opaque, so one placeholder covers every value a caller could send.
            .chain(["x"])
            .collect();
        let vocabulary: Vec<&str> = vocabulary.into_iter().collect();

        let mut served: HashMap<Discriminant<Route>, String> = HashMap::new();
        let mut record = |method: &str, path: &str| {
            let route = Route::parse(method, path);
            if matches!(route, Route::NotFound | Route::Asset(_)) {
                return;
            }
            served
                .entry(discriminant(&route))
                .or_insert_with(|| format!("{method} {path}"));
        };
        for method in ["GET", "POST", "PUT", "DELETE", "PATCH"] {
            record(method, "/");
            for a in &vocabulary {
                record(method, &format!("/{a}"));
                for b in &vocabulary {
                    record(method, &format!("/{a}/{b}"));
                    for c in &vocabulary {
                        record(method, &format!("/{a}/{b}/{c}"));
                    }
                }
            }
        }

        let documented: HashMap<Discriminant<Route>, String> = routes()
            .into_iter()
            .map(|(method, path, route)| {
                (
                    discriminant(&route),
                    format!("{} {path}", method.to_uppercase()),
                )
            })
            .collect();

        for (route, example) in &served {
            assert!(
                documented.contains_key(route),
                "the router serves {example}, which the document does not advertise"
            );
        }
        for (route, entry) in &documented {
            assert!(
                served.contains_key(route),
                "the document advertises {entry}, which no request reaches"
            );
        }

        // And each documented path is checked against the route it claims.
        //
        // **The two set comparisons above are not enough, and that was found by
        // running the experiment rather than by reading the test.** They compare
        // sets of `Discriminant<Route>`, so a documented path for a variant that
        // is already reachable by some *other* path is invisible to both of them:
        // adding `("get", "/nonesuch", Route::Health)` to `routes()` passed, with
        // `/healthz` keeping the discriminant satisfied. The document could
        // advertise a path no request reaches and the pin would stay green —
        // which is the failure the pin exists to prevent, in the one direction
        // nobody checked.
        //
        // So every entry is probed: its `{placeholder}` segments become the
        // opaque segment the harvest already uses, and the request that path
        // describes must reach the variant the entry declares.
        for (method, path, route) in routes() {
            let probe: String = path
                .split('/')
                .filter(|segment| !segment.is_empty())
                .map(|segment| {
                    if segment.starts_with('{') && segment.ends_with('}') {
                        "x"
                    } else {
                        segment
                    }
                })
                .fold(String::new(), |mut acc, segment| {
                    acc.push('/');
                    acc.push_str(segment);
                    acc
                });
            let probe = if probe.is_empty() {
                "/".to_owned()
            } else {
                probe
            };
            let reached = Route::parse(&method.to_uppercase(), &probe);
            assert_eq!(
                discriminant(&reached),
                discriminant(&route),
                "the document advertises {} {path}, and that request reaches {reached:?} \
                 instead of the route the entry declares",
                method.to_uppercase(),
            );
        }
    }

    /// The error body is `{code, detail, retryable}`, and a refusal with a role to
    /// name carries it as a fourth field rather than only inside the prose.
    ///
    /// `code` is `unauthorized` for 401 and 403 alike, so "always show why" used to
    /// mean matching a sentence. The field is additive: the three that were always
    /// there are unchanged, and it is absent — not empty, not `"none"` — where
    /// there is no role to name.
    #[test]
    fn an_error_response_says_whether_to_retry_and_names_the_role_it_would_need() {
        let response = ApiResponse::error(&S1Error::Overloaded {
            detail: "shard".into(),
        });
        assert_eq!(response.status, 429);
        assert_eq!(response.body["error"]["code"], json!(ErrorCode::Overloaded));
        assert_eq!(response.body["error"]["detail"], "overloaded: shard");
        assert_eq!(response.body["error"]["retryable"], true);
        assert!(
            response.body["error"].get("needs").is_none(),
            "a shed request is nobody's permission problem"
        );

        let response = ApiResponse::error(&S1Error::Forbidden {
            detail: "issue_policy needs a higher role".into(),
            needs: "admin".into(),
        });
        assert_eq!(response.status, 403);
        assert_eq!(
            response.body["error"]["code"],
            json!(ErrorCode::Unauthorized)
        );
        assert_eq!(response.body["error"]["retryable"], false);
        assert_eq!(
            response.body["error"]["needs"], "admin",
            "read as a field, not matched out of the sentence beside it"
        );

        // 401 shares the code and has no role to name: there is nobody to compare
        // against yet.
        let response = ApiResponse::error(&S1Error::Unauthenticated {
            detail: "this route needs a token".into(),
        });
        assert_eq!(response.status, 401);
        assert_eq!(
            response.body["error"]["code"],
            json!(ErrorCode::Unauthorized),
            "which is why `needs` is what tells the two apart for a reader"
        );
        assert!(response.body["error"].get("needs").is_none());
    }
}
