//! Sequenced, cursor-resumable [`HarnessEvent`] log and fan-out bus.
//!
//! Wraps any [`EventSink`] (or acts as one directly) to assign monotonic sequence numbers
//! (`seq: u64`) and wall-clock timestamps to every [`HarnessEvent`], keep a bounded replay ring
//! buffer, and broadcast live events to zero or more subscribers.
//!
//! Designed for reconnecting clients (such as web UIs, Agent Superviser, or `--rpc` stdio
//! frontends) that want atomic `(missed_events, live_rx)` catch-up via [`EventLog::subscribe_since`]
//! without changing the core [`EventSink`] trait.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use tokio::sync::broadcast;

use crate::engine::{EventSink, HarnessEvent};

/// Default maximum number of non-delta events kept in the in-memory replay ring buffer.
pub const DEFAULT_EVENT_LOG_CAPACITY: usize = 1_024;
/// Default capacity of the live `tokio::sync::broadcast` channel.
const DEFAULT_BROADCAST_CAPACITY: usize = 512;

/// One [`HarnessEvent`] stamped with a monotonic sequence number and millisecond timestamp.
///
/// Serializes flat (`{"seq": 1, "timestamp_ms": ..., "type": "...", ...}`) so existing
/// consumers that dispatch on `"type"` continue working unchanged.
#[derive(Debug, Clone, Serialize)]
pub struct SequencedEvent {
    pub seq: u64,
    pub timestamp_ms: u64,
    #[serde(flatten)]
    pub event: HarnessEvent,
}

struct EventLogInner {
    next_seq: u64,
    buffer: VecDeque<SequencedEvent>,
}

/// Thread-safe [`EventSink`] providing monotonic sequencing, bounded cursor replay, and live
/// `broadcast` fan-out.
pub struct EventLog {
    inner: Mutex<EventLogInner>,
    capacity: usize,
    buffer_deltas: bool,
    tx: broadcast::Sender<SequencedEvent>,
    downstream: Option<Arc<dyn EventSink>>,
}

impl Default for EventLog {
    fn default() -> Self {
        Self::new(DEFAULT_EVENT_LOG_CAPACITY)
    }
}

impl EventLog {
    /// Creates an [`EventLog`] retaining up to `capacity` events in its replay ring buffer.
    ///
    /// By default, high-frequency [`HarnessEvent::Delta`] events are still sequenced and broadcast
    /// live to subscribers, but NOT stored in the replay buffer so long streaming turns never evict
    /// `Message`, `ToolOutput`, `Approval`, `Usage`, `Notice`, or `State` events.
    pub fn new(capacity: usize) -> Self {
        let (tx, _) = broadcast::channel(DEFAULT_BROADCAST_CAPACITY);
        Self {
            inner: Mutex::new(EventLogInner {
                next_seq: 1,
                buffer: VecDeque::with_capacity(capacity.min(256)),
            }),
            capacity: capacity.max(1),
            buffer_deltas: false,
            tx,
            downstream: None,
        }
    }

    /// Configures whether [`HarnessEvent::Delta`] events are also stored in the replay buffer.
    pub fn with_buffered_deltas(mut self, enabled: bool) -> Self {
        self.buffer_deltas = enabled;
        self
    }

    /// Forwards every emitted [`HarnessEvent`] to a downstream [`EventSink`] after recording it.
    pub fn with_downstream(mut self, sink: Arc<dyn EventSink>) -> Self {
        self.downstream = Some(sink);
        self
    }

    /// Emits an event into the log and returns the stamped [`SequencedEvent`].
    pub fn record(&self, event: HarnessEvent) -> SequencedEvent {
        self.record_inner(event, true)
            .expect("record_inner always returns Some when need_return is true")
    }

    fn record_inner(&self, event: HarnessEvent, need_return: bool) -> Option<SequencedEvent> {
        let has_downstream = self.downstream.is_some();
        let is_delta = matches!(event, HarnessEvent::Delta { .. });
        let will_buffer = !is_delta || self.buffer_deltas;

        let (sequenced, downstream_ev) = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let seq = guard.next_seq;
            guard.next_seq = guard.next_seq.saturating_add(1);
            let has_receivers = self.tx.receiver_count() > 0;

            // Fast path: fire-and-forget emit with neither replay buffering nor live broadcast
            // subscribers (e.g., streaming 50 ms deltas when `buffer_deltas == false`).
            if !need_return && !will_buffer && !has_receivers {
                (None, if has_downstream { Some(event) } else { None })
            } else {
                let downstream_ev = if has_downstream {
                    Some(event.clone())
                } else {
                    None
                };
                let stamped = SequencedEvent {
                    seq,
                    timestamp_ms: now_ms(),
                    event,
                };
                let ret = if need_return {
                    if will_buffer {
                        if guard.buffer.len() >= self.capacity {
                            guard.buffer.pop_front();
                        }
                        guard.buffer.push_back(stamped.clone());
                    }
                    if has_receivers {
                        let _ = self.tx.send(stamped.clone());
                    }
                    Some(stamped)
                } else if will_buffer && has_receivers {
                    if guard.buffer.len() >= self.capacity {
                        guard.buffer.pop_front();
                    }
                    guard.buffer.push_back(stamped.clone());
                    let _ = self.tx.send(stamped);
                    None
                } else if will_buffer {
                    if guard.buffer.len() >= self.capacity {
                        guard.buffer.pop_front();
                    }
                    guard.buffer.push_back(stamped);
                    None
                } else {
                    if has_receivers {
                        let _ = self.tx.send(stamped);
                    }
                    None
                };
                (ret, downstream_ev)
            }
        };
        if let (Some(sink), Some(ev)) = (&self.downstream, downstream_ev) {
            sink.emit(ev);
        }
        sequenced
    }

    /// Highest sequence number emitted so far (`0` if no events have been recorded yet).
    pub fn latest_seq(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .next_seq
            .saturating_sub(1)
    }

    /// Lowest sequence number still present in the replay ring buffer, if non-empty.
    pub fn oldest_buffered_seq(&self) -> Option<u64> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .buffer
            .front()
            .map(|e| e.seq)
    }

    /// Returns all buffered events with `seq > after_seq`, in ascending sequence order.
    pub fn since(&self, after_seq: u64) -> Vec<SequencedEvent> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let start = guard.buffer.partition_point(|e| e.seq <= after_seq);
        guard.buffer.range(start..).cloned().collect()
    }

    /// Atomically captures `(events_after, latest_seq, oldest_buffered_seq)` under a single lock
    /// so cursor-resuming clients (such as `--rpc` `replay`) never observe a `latest_seq` ahead of
    /// the returned event slice.
    pub fn replay_since(&self, after_seq: u64) -> (Vec<SequencedEvent>, u64, Option<u64>) {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let start = guard.buffer.partition_point(|e| e.seq <= after_seq);
        let events = guard.buffer.range(start..).cloned().collect();
        let latest_seq = guard.next_seq.saturating_sub(1);
        let oldest_buffered_seq = guard.buffer.front().map(|e| e.seq);
        (events, latest_seq, oldest_buffered_seq)
    }

    /// Atomically returns `(missed_events, live_receiver)` for a client resuming from `after_seq`.
    ///
    /// Because the snapshot and `broadcast::Sender::subscribe` happen under the same lock that
    /// gates `tx.send`, no event can slip between the replay slice and the live stream.
    pub fn subscribe_since(
        &self,
        after_seq: u64,
    ) -> (Vec<SequencedEvent>, broadcast::Receiver<SequencedEvent>) {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let rx = self.tx.subscribe();
        let start = guard.buffer.partition_point(|e| e.seq <= after_seq);
        let missed = guard.buffer.range(start..).cloned().collect();
        (missed, rx)
    }

    /// Subscribes to live events from this point onward without replaying history.
    pub fn subscribe(&self) -> broadcast::Receiver<SequencedEvent> {
        self.tx.subscribe()
    }
}

impl EventSink for EventLog {
    fn emit(&self, event: HarnessEvent) {
        let _ = self.record_inner(event, false);
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn sequences_events_buffers_non_deltas_and_replays_from_cursor() {
        let log = EventLog::new(3);
        assert_eq!(log.latest_seq(), 0);

        let e1 = log.record(HarnessEvent::State {
            chat: "c1".into(),
            busy: true,
            error: None,
        });
        // Deltas are sequenced & broadcast, but don't evict durable events from the replay ring.
        let e2 = log.record(HarnessEvent::Delta {
            chat: "c1".into(),
            content: "hi".into(),
            reasoning: String::new(),
        });
        let e3 = log.record(HarnessEvent::Notice {
            chat: "c1".into(),
            text: "working".into(),
        });
        let e4 = log.record(HarnessEvent::Message {
            chat: "c1".into(),
            message: json!({"role": "assistant", "content": "hi"}),
        });

        assert_eq!((e1.seq, e2.seq, e3.seq, e4.seq), (1, 2, 3, 4));
        assert_eq!(log.latest_seq(), 4);

        let all = log.since(0);
        let seqs: Vec<u64> = all.iter().map(|e| e.seq).collect();
        assert_eq!(seqs, vec![1, 3, 4]);

        let after_one = log.since(1);
        let seqs_after: Vec<u64> = after_one.iter().map(|e| e.seq).collect();
        assert_eq!(seqs_after, vec![3, 4]);

        // Serializes flat with both `seq` and `type` at top level.
        let val = serde_json::to_value(&e3).unwrap();
        assert_eq!(val["seq"], 3);
        assert_eq!(val["type"], "notice");
        assert_eq!(val["text"], "working");
    }

    #[tokio::test]
    async fn subscribe_since_delivers_missed_and_live_without_gaps() {
        let log = Arc::new(EventLog::new(16));
        log.emit(HarnessEvent::Notice {
            chat: "c1".into(),
            text: "before".into(),
        });
        let (missed, mut rx) = log.subscribe_since(0);
        assert_eq!(missed.len(), 1);
        assert_eq!(missed[0].seq, 1);

        log.emit(HarnessEvent::Notice {
            chat: "c1".into(),
            text: "live".into(),
        });
        let live = rx.recv().await.unwrap();
        assert_eq!(live.seq, 2);
        assert!(matches!(live.event, HarnessEvent::Notice { ref text, .. } if text == "live"));
    }

    #[test]
    fn ring_buffer_evicts_oldest_when_capacity_exceeded() {
        let log = EventLog::new(2);
        for i in 0..4 {
            log.emit(HarnessEvent::Notice {
                chat: "c1".into(),
                text: format!("n{i}"),
            });
        }
        assert_eq!(log.oldest_buffered_seq(), Some(3));
        let seqs: Vec<u64> = log.since(0).into_iter().map(|e| e.seq).collect();
        assert_eq!(seqs, vec![3, 4]);

        let (events, latest, oldest) = log.replay_since(3);
        assert_eq!(latest, 4);
        assert_eq!(oldest, Some(3));
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].seq, 4);
    }
}
