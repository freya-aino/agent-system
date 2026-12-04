//! The event feed: a paged query and an SSE subscription.
//!
//! **The log is the source of truth and this is not it.** A real deployment serves
//! these from the store (C4's `query` and `subscribe`), which is where the history
//! and the hash chain live. What this module adds is the *recent* window every
//! dashboard needs and no store query serves cheaply: a bounded ring the API can
//! read without a round trip, and a cursor a browser can resume from.
//!
//! **Bounded, and it says so.** The ring holds the last [`WINDOW`] events; a cursor
//! that has fallen behind is told it has, rather than being served a silently
//! truncated range. A feed that quietly skipped events would make the one thing a
//! dashboard is for — noticing — unreliable.
//!
//! **Content-free, like everything else here.** What flows through is kinds,
//! subjects, sequences and the small `data` objects the event kinds define. There is
//! no payload to leak because S1 never receives one.

use std::collections::VecDeque;

use agent_contracts::store::{DataOp, DataPredicate, EventFilter, SeqRange, TsRange};
use agent_contracts::trace_event::{Actor, Event};
use agent_contracts::types::Timestamp;
use serde_json::{Value, json};

/// How many recent events the ring holds per node. A few minutes of a busy shard,
/// which is what a dashboard window is.
pub const WINDOW: usize = 1_000;

/// One line as the feed serves it. The contract `Event` without its chain fields:
/// `prev` and the hash chain are the store's business, and a dashboard that showed
/// them would imply it had verified them.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Line {
    pub seq: u64,
    pub shard: String,
    pub kind: String,
    pub actor: String,
    pub subject: String,
    pub ts: i64,
    pub data: Value,
}

impl From<&Event> for Line {
    fn from(event: &Event) -> Line {
        Line {
            seq: event.seq,
            shard: event.shard.clone(),
            kind: event.kind.clone(),
            actor: match &event.actor {
                Actor::Human(id) => format!("human:{id}"),
                Actor::Optimizer(id) => format!("optimizer:{id}"),
                Actor::System(id) => format!("system:{id}"),
                Actor::Service(id) => format!("service:{id}"),
            },
            subject: event.subject.as_str().to_owned(),
            ts: event.ts,
            data: event.data.clone(),
        }
    }
}

/// The bounded ring.
#[derive(Debug, Default)]
pub struct Feed {
    lines: VecDeque<Line>,
    /// The monotonic cursor the feed hands out. Not a shard sequence: a feed spans
    /// shards, and a browser needs one number to resume from.
    next_cursor: u64,
    /// The cursor of the oldest line still held, so a caller that has fallen behind
    /// can be told rather than quietly served a gap.
    oldest_cursor: u64,
    cursors: VecDeque<u64>,
}

/// One page of the feed.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Page {
    pub lines: Vec<Line>,
    /// Pass this as `since` to continue.
    pub cursor: u64,
    /// True when the caller's `since` was older than the ring: events between were
    /// evicted and must be read from the store.
    pub lagged: bool,
    /// The oldest cursor still available here.
    pub oldest: u64,
}

impl Feed {
    pub fn new() -> Feed {
        Feed::default()
    }

    /// Record an event. Called by the writer after it appends, never before: the
    /// feed shows what is in the log, not what is about to be.
    pub fn record(&mut self, event: &Event) {
        self.push(Line::from(event));
    }

    /// Record a line the writer produced from a draft. The same rule applies.
    pub fn record_line(&mut self, line: Line) {
        self.push(line);
    }

    fn push(&mut self, line: Line) {
        self.next_cursor += 1;
        self.lines.push_back(line);
        self.cursors.push_back(self.next_cursor);
        while self.lines.len() > WINDOW {
            self.lines.pop_front();
            if let Some(evicted) = self.cursors.pop_front() {
                self.oldest_cursor = evicted;
            }
        }
    }

    /// A page from `since`, filtered.
    pub fn query(&self, since: u64, filter: &EventFilter, limit: usize) -> Page {
        let lagged = since > 0 && since < self.oldest_cursor;
        let mut lines = vec![];
        for (cursor, line) in self.cursors.iter().zip(self.lines.iter()) {
            if *cursor <= since {
                continue;
            }
            if !matches(line, filter) {
                continue;
            }
            lines.push(line.clone());
            if lines.len() >= limit {
                break;
            }
        }
        Page {
            lines,
            cursor: self.next_cursor,
            lagged,
            oldest: self.oldest_cursor,
        }
    }

    pub fn cursor(&self) -> u64 {
        self.next_cursor
    }

    pub fn len(&self) -> usize {
        self.lines.len()
    }

    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }
}

/// Whether a line matches a filter.
///
/// Everything the ring itself can answer: kind, subject, actor, experiment, the
/// `seq` and `ts` ranges, and the `data` predicates — the last through C4's own
/// [`agent_store::query::matches_data_predicate`], so "what a `data` predicate
/// means" has one definition and the window cannot answer a filter differently
/// from the store. A filter this feed cannot honour is a query for the store, and
/// [`unsupported`] says which.
pub fn matches(line: &Line, filter: &EventFilter) -> bool {
    if let Some(kinds) = &filter.kind
        && !kinds.iter().any(|k| k == &line.kind)
    {
        return false;
    }
    if let Some(subjects) = &filter.subject
        && !subjects.iter().any(|s| s.as_str() == line.subject)
    {
        return false;
    }
    if let Some(actors) = &filter.actor
        && !actors.iter().any(|a| a == &line.actor)
    {
        return false;
    }
    if let Some(experiment) = &filter.experiment
        && line.data.get("experiment").and_then(Value::as_str) != Some(experiment.as_str())
    {
        return false;
    }
    // A line carries the event's own shard sequence, which is what `seq` ranges
    // over. Not the feed cursor: a cursor spans shards and is the feed's own
    // numbering, and `since` is how a caller pages by it.
    if let Some(range) = &filter.seq
        && (range.from.is_some_and(|f| line.seq < f) || range.to.is_some_and(|t| line.seq > t))
    {
        return false;
    }
    if let Some(range) = &filter.ts
        && (range.from.is_some_and(|f| line.ts < f) || range.to.is_some_and(|t| line.ts > t))
    {
        return false;
    }
    if let Some(predicates) = &filter.data
        && !predicates.iter().all(|predicate| {
            agent_store::query::matches_data_predicate(&line.data, &line.kind, predicate)
        })
    {
        return false;
    }
    true
}

/// The filter fields this feed cannot answer, named rather than ignored.
///
/// One is left: `lineage_of` expands to the genealogy closure of a Unit, which is a
/// recursive read of C4's graph index. The window holds events, not genealogy, and
/// the handler that serves `/events` is sync and holds no store — so answering it
/// here would mean guessing at a subject set, and a dashboard shown a subtly wrong
/// lineage is worse served than one told to ask the store.
///
/// `seq`, `ts` and `data` used to be here too, and should not have been: every one
/// of them is a predicate over fields a [`Line`] already carries, and the window
/// now evaluates them — `data` through the store's own definition.
pub fn unsupported(filter: &EventFilter) -> Vec<&'static str> {
    let mut missing = vec![];
    if filter.lineage_of.is_some() {
        missing.push("lineage_of");
    }
    missing
}

/// Parse a query string into a filter. Only what the feed supports; anything else
/// is reported rather than silently dropped.
pub fn filter_from_query(query: &str) -> (EventFilter, Vec<String>) {
    let mut filter = EventFilter {
        kind: None,
        subject: None,
        actor: None,
        seq: None,
        ts: None,
        data: None,
        lineage_of: None,
        experiment: None,
    };
    let mut ignored = vec![];
    for pair in query.split('&').filter(|p| !p.is_empty()) {
        let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
        let value = value.replace("%3A", ":").replace("%2C", ",");
        match key {
            "kind" => {
                filter.kind = Some(value.split(',').map(str::to_owned).collect());
            }
            "actor" => {
                filter.actor = Some(value.split(',').map(str::to_owned).collect());
            }
            "subject" => {
                let subjects: Vec<agent_contracts::types::HashId> = value
                    .split(',')
                    .filter_map(|s| agent_contracts::types::HashId::parse(s).ok())
                    .collect();
                filter.subject = Some(subjects);
            }
            "experiment" => filter.experiment = Some(value),
            "seq" => match range(&value, str::parse::<u64>) {
                Some((from, to)) => filter.seq = Some(SeqRange { from, to }),
                None => ignored.push(key.to_owned()),
            },
            "ts" => match range(&value, str::parse::<Timestamp>) {
                Some((from, to)) => filter.ts = Some(TsRange { from, to }),
                None => ignored.push(key.to_owned()),
            },
            // Repeated, and conjunctive: every predicate has to hold, which is what
            // the store does with a list of them.
            "data" => match predicate(&value) {
                Some(predicate) => filter.data.get_or_insert_default().push(predicate),
                None => ignored.push(key.to_owned()),
            },
            "since" | "limit" => {}
            other => ignored.push(other.to_owned()),
        }
    }
    (filter, ignored)
}

/// `from..to`, either end optional: `10..20`, `10..`, `..20`. Rejected rather than
/// half-read, because a range silently read as unbounded is a filter the caller
/// thinks they applied.
fn range<T, E>(
    value: &str,
    parse: fn(&str) -> std::result::Result<T, E>,
) -> Option<(Option<T>, Option<T>)> {
    let (from, to) = value.split_once("..")?;
    let end = |text: &str| match text {
        "" => Some(None),
        text => parse(text).ok().map(Some),
    };
    Some((end(from)?, end(to)?))
}

/// `path:op:value`, for example `scope:eq:global`. `path` and `op` hold no colons
/// and a value may (a `HashId` does), so the split is on the first two only.
///
/// The accepted paths are the ones the event kind declares indexed — the store
/// refuses any other, and this window answers the same predicates through the same
/// function, so a path it never indexed matches nothing here either.
fn predicate(value: &str) -> Option<DataPredicate> {
    let mut parts = value.splitn(3, ':');
    let path = parts.next()?.to_owned();
    let op = match parts.next()? {
        "eq" => DataOp::Eq,
        "in" => DataOp::In,
        "gte" => DataOp::Gte,
        "lte" => DataOp::Lte,
        _ => return None,
    };
    let text = parts.next()?;
    if path.is_empty() || text.is_empty() {
        return None;
    }
    // A number stays a number: `gte`/`lte` compare numerically when both sides are
    // numeric and fall back to the string order otherwise, which is the index's.
    let scalar = |text: &str| match text.parse::<f64>() {
        Ok(number) => json!(number),
        Err(_) => json!(text),
    };
    let value = match op {
        DataOp::In => Value::Array(text.split(',').map(scalar).collect()),
        _ => scalar(text),
    };
    Some(DataPredicate { path, op, value })
}

/// One SSE frame. Written out here because the format is two lines and a crate for
/// it would be a dependency for a `format!`.
///
/// **No `event:` field, deliberately.** The kind is already in `data`, and naming
/// the frame after it would make the event name an open set: a client would have to
/// register one listener per kind, from a registry that grows whenever a component
/// emits a new one, and would silently receive nothing for every kind it had not
/// heard of. That is exactly what happened — `EventSource.onmessage` fires only for
/// an unnamed frame, so the dashboard's event strip received nothing at all for as
/// long as it existed. An unnamed frame is delivered by `onmessage` and by a
/// `fetch` reader alike, which leaves [`sse_lagged`] as the one named frame a
/// client registers for.
pub fn sse_frame(line: &Line, cursor: u64) -> String {
    let data = serde_json::to_string(line).unwrap_or_else(|_| "{}".to_owned());
    format!("id: {cursor}\ndata: {data}\n\n")
}

/// The frame that tells a client it has fallen behind the ring. A comment frame
/// would be silently dropped by `EventSource`, so this is a real event the UI can
/// act on.
pub fn sse_lagged(oldest: u64) -> String {
    format!(
        "event: lagged\ndata: {}\n\n",
        json!({"oldest": oldest, "detail": "read the store for what came before"})
    )
}

#[cfg(test)]
mod tests {
    use agent_contracts::types::{EventId, HashId};

    use super::*;

    fn event(kind: &str, seq: u64, subject: u8, data: Value) -> Event {
        Event {
            id: EventId {
                shard: "pop-1:0".into(),
                seq,
            },
            shard: "pop-1:0".into(),
            seq,
            prev: HashId::from_sha256([0; 32]),
            ts: 1_000 + seq as i64,
            actor: Actor::System("s1".into()),
            kind: kind.to_owned(),
            subject: HashId::from_sha256([subject; 32]),
            data,
            evidence: vec![],
        }
    }

    fn feed_with(count: u64) -> Feed {
        let mut feed = Feed::new();
        for seq in 1..=count {
            feed.record(&event("committed", seq, 1, json!({})));
        }
        feed
    }

    #[test]
    fn a_page_resumes_from_its_cursor_without_repeating() {
        let feed = feed_with(5);
        let first = feed.query(0, &filter_from_query("").0, 3);
        assert_eq!(first.lines.len(), 3);
        assert!(!first.lagged);
        let second = feed.query(3, &filter_from_query("").0, 10);
        assert_eq!(second.lines.len(), 2);
        assert_eq!(second.lines[0].seq, 4, "nothing is served twice");
        assert_eq!(second.cursor, 5);
        assert!(feed.query(5, &filter_from_query("").0, 10).lines.is_empty());
    }

    #[test]
    fn a_caller_that_fell_behind_the_ring_is_told_rather_than_served_a_gap() {
        let feed = feed_with(WINDOW as u64 + 50);
        assert_eq!(feed.len(), WINDOW);
        let page = feed.query(1, &filter_from_query("").0, 10);
        assert!(
            page.lagged,
            "a feed that quietly skipped events would make noticing unreliable"
        );
        assert!(page.oldest > 1);
        // And a current cursor is not lagged.
        assert!(
            !feed
                .query(feed.cursor() - 1, &filter_from_query("").0, 10)
                .lagged
        );
    }

    #[test]
    fn the_filters_a_dashboard_uses_are_honoured() {
        let mut feed = Feed::new();
        feed.record(&event("committed", 1, 1, json!({"experiment": "exp-1"})));
        feed.record(&event("retired", 2, 2, json!({"experiment": "exp-2"})));
        feed.record(&event("committed", 3, 2, json!({"experiment": "exp-2"})));

        let (kinds, _) = filter_from_query("kind=committed");
        assert_eq!(feed.query(0, &kinds, 10).lines.len(), 2);

        let (subject, _) = filter_from_query(&format!(
            "subject={}",
            HashId::from_sha256([2; 32]).as_str()
        ));
        assert_eq!(feed.query(0, &subject, 10).lines.len(), 2);

        let (experiment, _) = filter_from_query("experiment=exp-2");
        assert_eq!(feed.query(0, &experiment, 10).lines.len(), 2);

        let (actor, _) = filter_from_query("actor=system:s1");
        assert_eq!(feed.query(0, &actor, 10).lines.len(), 3);
        let (nobody, _) = filter_from_query("actor=human:ada");
        assert!(feed.query(0, &nobody, 10).lines.is_empty());
    }

    /// `seq`, `ts` and `data` were reported unhonoured, and every one of them is a
    /// predicate over a field a [`Line`] already carries. A caller who filtered by
    /// them got the unfiltered window back with a note.
    #[test]
    fn the_seq_ts_and_data_filters_are_honoured_over_the_window() {
        let mut feed = Feed::new();
        feed.record(&event("kill_switch", 1, 1, json!({"scope": "global"})));
        feed.record(&event("kill_switch", 2, 2, json!({"scope": "pop-1"})));
        feed.record(&event("kill_switch", 3, 3, json!({"scope": "global"})));

        let (seq, ignored) = filter_from_query("seq=2..3");
        assert!(ignored.is_empty());
        let lines = feed.query(0, &seq, 10).lines;
        assert_eq!(
            lines.iter().map(|l| l.seq).collect::<Vec<_>>(),
            vec![2, 3],
            "the range is over the event's own sequence"
        );
        let (open_ended, _) = filter_from_query("seq=3..");
        assert_eq!(feed.query(0, &open_ended, 10).lines.len(), 1);

        // `ts` is 1_000 + seq in this fixture.
        let (ts, _) = filter_from_query("ts=..1002");
        assert_eq!(feed.query(0, &ts, 10).lines.len(), 2);

        // `scope` is what `kill_switch` declares indexed, so the predicate is one
        // the store would accept too.
        let (data, _) = filter_from_query("data=scope:eq:global");
        assert_eq!(feed.query(0, &data, 10).lines.len(), 2);
        let (any_of, _) = filter_from_query("data=scope:in:pop-1,pop-2");
        assert_eq!(feed.query(0, &any_of, 10).lines.len(), 1);

        // A path the kind never declared indexed matches nothing, which is the
        // store's rule and not a second one invented here.
        let (unindexed, _) = filter_from_query("data=marker:eq:global");
        assert!(feed.query(0, &unindexed, 10).lines.is_empty());

        // Conjunctive, and narrowing: both predicates hold or the line is out.
        let (both, _) = filter_from_query("seq=1..2&data=scope:eq:global");
        assert_eq!(feed.query(0, &both, 10).lines.len(), 1);

        // A malformed range is reported, not read as unbounded.
        let (broken, ignored) = filter_from_query("seq=two..three");
        assert!(broken.seq.is_none());
        assert_eq!(ignored, vec!["seq".to_owned()]);
        let (broken, ignored) = filter_from_query("data=scope:like:global");
        assert!(broken.data.is_none());
        assert_eq!(ignored, vec!["data".to_owned()]);
    }

    #[test]
    fn a_filter_this_feed_cannot_answer_is_named_rather_than_ignored() {
        let mut filter = filter_from_query("").0;
        filter.lineage_of = Some(HashId::from_sha256([1; 32]));
        assert_eq!(
            unsupported(&filter),
            vec!["lineage_of"],
            "the genealogy closure is a recursive read of the graph index, and a \
             guess at the subject set would be a subtly wrong lineage"
        );

        // The three that are no longer among them.
        let (honoured, ignored) = filter_from_query("seq=1..2&ts=0..9&data=scope:eq:global");
        assert!(ignored.is_empty());
        assert!(unsupported(&honoured).is_empty());

        // And an unknown query parameter is reported too.
        let (_, ignored) = filter_from_query("kind=committed&weird=1");
        assert_eq!(ignored, vec!["weird".to_owned()]);
    }

    #[test]
    fn a_line_carries_no_chain_fields() {
        let mut feed = Feed::new();
        feed.record(&event("committed", 1, 1, json!({"x": 1})));
        let line = &feed.query(0, &filter_from_query("").0, 1).lines[0];
        let encoded = serde_json::to_value(line).unwrap();
        assert!(
            encoded.get("prev").is_none() && encoded.get("evidence").is_none(),
            "a dashboard showing the chain would imply it had verified it"
        );
        assert_eq!(encoded["kind"], "committed");
        assert_eq!(encoded["actor"], "system:s1");
    }

    #[test]
    fn an_sse_frame_carries_its_cursor_so_a_browser_can_resume() {
        let mut feed = Feed::new();
        feed.record(&event("approved", 1, 1, json!({})));
        let line = feed.query(0, &filter_from_query("").0, 1).lines[0].clone();
        let frame = sse_frame(&line, 7);
        assert!(frame.starts_with("id: 7\n"));
        // The kind rides in `data`, never in an `event:` name. A named frame is not
        // delivered to `onmessage`, and the event kinds are an open set, so naming
        // them would oblige every client to listen per kind — which is how the
        // dashboard's strip came to receive nothing at all.
        assert!(
            !frame.contains("event:"),
            "a data frame must be unnamed, or a client has to listen per kind: {frame}"
        );
        assert!(
            frame.contains("\"kind\":\"approved\""),
            "the kind is carried in the data: {frame}"
        );
        assert!(frame.ends_with("\n\n"), "a frame ends with a blank line");
        // The one named frame, because `lagged` is a closed set of exactly one and a
        // client can register for it once.
        assert!(sse_lagged(42).contains("event: lagged"));
    }
}
