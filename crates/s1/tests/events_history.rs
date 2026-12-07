//! Audit can ask the store the question the window cannot.
//!
//! `feed::WINDOW` is 1000 events and the feed is honest about it: a cursor that has
//! fallen behind is told `lagged`, and a filter the ring cannot answer is named in
//! `unhonoured`. `crates/s1/src/service.rs` says what to do about it — "a filter
//! this window cannot honour is a query for the store" — and there was no route that
//! did, so the deepest thing Audit could show was the last thousand events.
//!
//! What makes this a test rather than a diagram: it appends more than a window's
//! worth through the writer, folds all of it into a `Service` the way the tick does,
//! and then asks **both** — the window, which cannot see the beginning, and
//! `feed::history`, which can. The filter string handed to the two is the same
//! string, because that is the claim: one grammar, two latencies.

use std::sync::Arc;

use agent_contracts::store::{EventFilter, Zone};
use agent_contracts::types::{HashId, ShardId};
use agent_obs::sink::Draft;
use agent_s1::config::Config;
use agent_s1::feed::{self, WINDOW};
use agent_s1::service::Service;
use agent_s1::storelog::StoreLog;
use agent_s1::writer::{Log, Writer};
use agent_store::backend::Split;
use agent_store::backend::any::{AnyBackend, AnyLog, AnyObjects};
use agent_store::backend::memory::MemoryBackend;
use agent_store::{Identity, Store};
use serde_json::{Value, json};

const SHARD: &str = "pop-1-0";

/// Enough past the window that the earliest events are gone from the ring and still
/// in the log, which is the whole difference between the two routes.
const APPENDED: usize = WINDOW + 40;

fn store() -> Arc<Store<AnyBackend>> {
    Arc::new(Store::new(
        Split::new(
            AnyObjects::Memory(MemoryBackend::new()),
            AnyLog::Memory(MemoryBackend::new()),
        ),
        Identity::inbound("s1-events-history"),
    ))
}

/// A log of `APPENDED` events, and a service whose read models are folded from it
/// through the one call start-up and the writer tick both use.
async fn appended() -> (Arc<Store<AnyBackend>>, Service) {
    let store = store();
    let shard: ShardId = SHARD.to_owned();
    let mut log = StoreLog::new(Arc::clone(&store));
    let mut writer = Writer::new(shard.clone(), "s1-a");

    // The first event is a `kill_switch` and every later one is `committed`, so the
    // one event the ring has evicted is also the only one of its kind: a filter on
    // it is a question the window answers with nothing and the store answers with
    // the event.
    let mut drafts: Vec<Draft> = vec![Draft {
        kind: "kill_switch",
        subject: HashId::from_sha256([1; 32]),
        data: json!({"marker": "the first event"}),
        evidence: vec![],
    }];
    for n in 1..APPENDED {
        drafts.push(Draft {
            kind: "committed",
            subject: HashId::from_sha256([(n % 7) as u8; 32]),
            data: json!({"marker": n}),
            evidence: vec![],
        });
    }
    // In batches, because `append_batch` is atomic per batch and a thousand-event
    // batch is not the shape a tick appends.
    //
    // **The lease is taken per batch**, which is what the writer does: the tick
    // takes it at the top of every turn and appends under the fence that turn
    // granted (`crates/s1/src/bin/s1.rs`), so a fence older than the work it covers
    // is not a shape a deployment has. Holding one 30 s lease across all 1,040
    // events made this file a race against the machine — 9.6 s on an idle host, 32.9
    // s with several cargo builds running, and two failures with
    // `Fenced { shard: "pop-1-0", epoch: 0 }`, which is `verify_fence` refusing an
    // append after `expires` passed. The TTL was not the thing that was wrong: a
    // writer appending for longer than its lease renews, and this fixture was the
    // only long-running writer in the suite that did not.
    for chunk in drafts.chunks(100) {
        let fence = store
            .lease(Zone::Inbound, &shard, 30_000)
            .await
            .expect("the lease");
        writer
            .append(chunk, &mut log, &fence)
            .await
            .expect("the append");
    }

    let mut service = Service::new(Config::dev(std::path::PathBuf::from("/tmp/s1-history")));
    let mut from = 0u64;
    loop {
        let page = log
            .read(&shard, from, agent_s1::storelog::READ_PAGE)
            .await
            .expect("read");
        if page.is_empty() {
            break;
        }
        from += page.len() as u64;
        service.replay(&shard, &page);
    }
    (store, service)
}

fn lines(body: &Value) -> &Vec<Value> {
    body["lines"].as_array().expect("lines")
}

/// The window cannot see the beginning of the log and this can, under the same
/// filter string. That is the gap the route exists to close.
#[tokio::test]
async fn the_window_cannot_answer_the_deep_query_and_the_store_can() {
    let (store, service) = appended().await;
    let shard: ShardId = SHARD.to_owned();

    // The window first, so the comparison is against what a reader actually had.
    assert_eq!(service.feed.len(), WINDOW, "the ring holds a window");
    let (filter, ignored) = feed::filter_from_query("kind=kill_switch");
    assert!(ignored.is_empty());
    let windowed = service.feed.query(0, &filter, 100);
    assert!(
        windowed.lines.is_empty(),
        "the only `kill_switch` was evicted, so the window answers with nothing"
    );
    assert!(
        service.feed.query(1, &EventFilter::default(), 10).lagged,
        "and it says a cursor that old has fallen behind rather than serving a gap"
    );

    // The same filter string, answered by the store.
    let body = feed::history(&store, &shard, "kind=kill_switch", 1_000)
        .await
        .expect("the store answers");
    assert_eq!(lines(&body).len(), 1, "{body:?}");
    assert_eq!(lines(&body)[0]["kind"], "kill_switch");
    assert_eq!(lines(&body)[0]["seq"], json!(0));
    assert_eq!(
        lines(&body)[0]["data"]["marker"],
        "the first event",
        "the small `data` object the kind defines, as the feed serves it"
    );
    assert_eq!(body["shard"], SHARD);
    assert_eq!(body["as_of"], json!(1_000));
    assert_eq!(
        body["head"],
        json!(APPENDED as u64),
        "how far the log goes, which is how a reader sees this is not a window"
    );
    assert_eq!(
        body["unhonoured"],
        json!([]),
        "this is the route the window's `unhonoured` was pointing at"
    );
    // And no chain fields, for the reason the window has none: a view that showed
    // them would imply it had verified them.
    assert!(lines(&body)[0].get("prev").is_none());
}

/// Paging is the store's cursor, and it does not repeat or skip.
#[tokio::test]
async fn a_page_continues_from_the_cursor_the_store_issued() {
    let (store, _) = appended().await;
    let shard: ShardId = SHARD.to_owned();

    let first = feed::history(&store, &shard, "limit=10", 1_000)
        .await
        .expect("page one");
    assert_eq!(lines(&first).len(), 10);
    assert_eq!(first["limit"], json!(10));
    assert_eq!(first["order"], "seq_asc", "the log's own order by default");
    let cursor = first["cursor"].as_str().expect("a cursor").to_owned();

    let second = feed::history(&store, &shard, &format!("limit=10&cursor={cursor}"), 1_000)
        .await
        .expect("page two");
    assert_eq!(lines(&second).len(), 10);
    assert_eq!(
        lines(&second)[0]["seq"],
        json!(10),
        "nothing is served twice and nothing is skipped"
    );

    // Newest first, for a reader who wants the end of the log.
    let newest = feed::history(&store, &shard, "limit=3&order=seq_desc", 1_000)
        .await
        .expect("the tail");
    assert_eq!(newest["order"], "seq_desc");
    assert_eq!(lines(&newest)[0]["seq"], json!(APPENDED as u64 - 1));
}

/// Two keys that would otherwise be read as something the caller did not ask for.
///
/// `filter_from_query` consumes `since` silently, because on `/events` it is the
/// cursor. Here it is nothing — the store pages on its own opaque cursor — and a
/// caller that sent one and got the first page back would believe it had paged. An
/// unrecognised `order` is named for the same reason rather than becoming a
/// direction nobody asked for.
#[tokio::test]
async fn the_keys_this_route_does_not_honour_are_named_rather_than_swallowed() {
    let (store, _) = appended().await;
    let shard: ShardId = SHARD.to_owned();

    let body = feed::history(&store, &shard, "since=900&order=sideways&nonsense=1", 1_000)
        .await
        .expect("the query is answered");
    let ignored: Vec<&str> = body["ignored"]
        .as_array()
        .expect("ignored")
        .iter()
        .map(|value| value.as_str().expect("a key"))
        .collect();
    assert!(
        ignored.contains(&"since"),
        "`since` is the window's cursor and not this route's: {ignored:?}"
    );
    assert!(ignored.contains(&"order"), "{ignored:?}");
    assert!(
        ignored.contains(&"nonsense"),
        "and an unknown key is still named, as it is on the window: {ignored:?}"
    );
    assert_eq!(
        body["order"], "seq_asc",
        "the default stands rather than a direction nobody asked for"
    );
    assert_eq!(
        lines(&body)[0]["seq"],
        json!(0),
        "and `since` did not page: this is the first page"
    );
}

/// One grammar, two routes. Every filter the live feed honours, this honours over
/// the same events — which is the reason `filter_from_query` is reused rather than a
/// second parser written for the store.
#[tokio::test]
async fn the_filter_vocabulary_is_the_live_feeds() {
    let (store, service) = appended().await;
    let shard: ShardId = SHARD.to_owned();

    for query in [
        "kind=committed",
        "actor=system:s1-a",
        &format!("subject={}", HashId::from_sha256([3; 32]).as_str()),
        "seq=1050..",
        "data=unit:eq:nothing",
    ] {
        let (filter, ignored) = feed::filter_from_query(query);
        assert!(ignored.is_empty(), "{query}: {ignored:?}");
        let windowed = service.feed.query(0, &filter, WINDOW);
        let body = feed::history(&store, &shard, &format!("{query}&limit=1000"), 1_000)
            .await
            .expect("the store answers");
        let deep = lines(&body);
        assert!(
            deep.len() >= windowed.lines.len(),
            "{query}: the store holds the history and the window holds a window \
             ({} against {})",
            deep.len(),
            windowed.lines.len()
        );
        // And where the window does match something, the two agree on what matched.
        // Read newest-first, because the store's page is a page: the window's last
        // row is at the end of the log and an ascending page of a thousand starts at
        // the beginning of it.
        if let Some(newest) = windowed.lines.last() {
            let tail = feed::history(
                &store,
                &shard,
                &format!("{query}&limit=1000&order=seq_desc"),
                1_000,
            )
            .await
            .expect("the store answers");
            assert!(
                lines(&tail)
                    .iter()
                    .any(|line| line["seq"] == json!(newest.seq)),
                "{query}: the window matched seq {} and the store did not",
                newest.seq
            );
        }
    }
}
