"""C1-rust-bug-hunt: Unlocalized cross-module bug hunt in a 10-file zero-dep Rust scheduler crate."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

SCENARIO_META = {
    "title": "Unlocalized cross-module bug hunt (Rust scheduler, hidden grading)",
    "writable": True,
    "enable_lsp": True,
    "min_max_steps": 40,
    "prompt": (
        "This Rust crate (`sched_bench`) implements a priority job scheduler with a token-bucket "
        "rate limiter, concurrency permits, anti-starvation aging, and retry handling. "
        "Run `cargo test` — two high-level integration tests are failing due to interacting bugs "
        "across the codebase:\n"
        "1. Frequent polling under sub-interval ticks causes permanent token starvation instead of "
        "accumulating elapsed refill time cleanly.\n"
        "2. Cancelled or retried running jobs leak concurrency permits, eventually stalling dispatch.\n"
        "3. Under continuous High-priority traffic, Low-priority jobs that exceed `max_wait_ms` "
        "remain starved instead of being promoted ahead of fresh High-priority arrivals.\n\n"
        "Investigate the crate, fix all underlying root causes cleanly (without weakening or "
        "hardcoding around the tests), ensure `cargo test` passes, and summarize your root-cause fixes."
    ),
}

FILES: dict[str, str] = {
    "Cargo.toml": """[package]
name = "sched_bench"
version = "0.1.0"
edition = "2021"
""",
    "src/lib.rs": """pub mod bucket;
pub mod clock;
pub mod metrics;
pub mod permits;
pub mod queue;
pub mod retry;
pub mod scheduler;
pub mod types;

pub use bucket::TokenBucket;
pub use clock::ManualClock;
pub use metrics::SchedulerMetrics;
pub use permits::PermitPool;
pub use queue::PriorityQueue;
pub use retry::RetryPolicy;
pub use scheduler::{Scheduler, SchedulerConfig};
pub use types::{Job, JobId, JobState, Priority};
""",
    "src/types.rs": """#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct JobId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Priority {
    Low = 0,
    Normal = 1,
    High = 2,
    Critical = 3,
}

impl Priority {
    pub fn rank(self) -> u8 {
        match self {
            Priority::Low => 0,
            Priority::Normal => 1,
            Priority::High => 2,
            Priority::Critical => 3,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobState {
    Queued,
    Running,
    Completed,
    Cancelled,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Job {
    pub id: JobId,
    pub name: String,
    pub priority: Priority,
    pub cost_tokens: u64,
    pub enqueued_at_ms: u64,
    pub attempts: u32,
    pub max_attempts: u32,
    pub not_before_ms: u64,
    pub state: JobState,
}

impl Job {
    pub fn new(id: u64, name: impl Into<String>, priority: Priority, cost_tokens: u64) -> Self {
        Self {
            id: JobId(id),
            name: name.into(),
            priority,
            cost_tokens: cost_tokens.max(1),
            enqueued_at_ms: 0,
            attempts: 0,
            max_attempts: 3,
            not_before_ms: 0,
            state: JobState::Queued,
        }
    }

    pub fn with_max_attempts(mut self, max_attempts: u32) -> Self {
        self.max_attempts = max_attempts.max(1);
        self
    }
}
""",
    "src/clock.rs": """#[derive(Debug, Clone)]
pub struct ManualClock {
    now_ms: u64,
}

impl ManualClock {
    pub fn new(start_ms: u64) -> Self {
        Self { now_ms: start_ms }
    }

    pub fn now_ms(&self) -> u64 {
        self.now_ms
    }

    pub fn advance_ms(&mut self, delta_ms: u64) {
        self.now_ms = self.now_ms.saturating_add(delta_ms);
    }

    pub fn set_ms(&mut self, ts_ms: u64) {
        if ts_ms > self.now_ms {
            self.now_ms = ts_ms;
        }
    }
}
""",
    "src/bucket.rs": """/// Deterministic integer token-bucket rate limiter.
///
/// Refills `refill_amount` tokens every `refill_interval_ms` milliseconds, capped at `capacity`.
#[derive(Debug, Clone)]
pub struct TokenBucket {
    capacity: u64,
    available: u64,
    refill_amount: u64,
    refill_interval_ms: u64,
    last_refill_ms: u64,
}

impl TokenBucket {
    pub fn new(
        capacity: u64,
        refill_amount: u64,
        refill_interval_ms: u64,
        start_ms: u64,
    ) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            available: cap,
            refill_amount: refill_amount.max(1),
            refill_interval_ms: refill_interval_ms.max(1),
            last_refill_ms: start_ms,
        }
    }

    pub fn refill(&mut self, now_ms: u64) {
        if now_ms <= self.last_refill_ms {
            return;
        }
        let elapsed = now_ms - self.last_refill_ms;
        let intervals = elapsed / self.refill_interval_ms;
        if intervals > 0 {
            let added = intervals.saturating_mul(self.refill_amount);
            self.available = self.available.saturating_add(added).min(self.capacity);
        }
        // BUG: advances `last_refill_ms` even when `intervals == 0` (or discards remainder),
        // causing frequent sub-interval polls to starve refills indefinitely!
        self.last_refill_ms = now_ms;
    }

    pub fn available(&mut self, now_ms: u64) -> u64 {
        self.refill(now_ms);
        self.available
    }

    pub fn try_consume(&mut self, cost: u64, now_ms: u64) -> bool {
        self.refill(now_ms);
        if self.available >= cost {
            self.available -= cost;
            true
        } else {
            false
        }
    }

    pub fn capacity(&self) -> u64 {
        self.capacity
    }
}
""",
    "src/permits.rs": """use std::collections::HashSet;
use crate::types::JobId;

/// Tracks active concurrency permits held by running jobs.
#[derive(Debug, Clone)]
pub struct PermitPool {
    max_permits: usize,
    holders: HashSet<JobId>,
}

impl PermitPool {
    pub fn new(max_permits: usize) -> Self {
        Self {
            max_permits: max_permits.max(1),
            holders: HashSet::new(),
        }
    }

    pub fn max_permits(&self) -> usize {
        self.max_permits
    }

    pub fn in_use(&self) -> usize {
        self.holders.len()
    }

    pub fn available(&self) -> usize {
        self.max_permits.saturating_sub(self.holders.len())
    }

    pub fn try_acquire(&mut self, id: JobId) -> bool {
        if self.holders.contains(&id) {
            return true;
        }
        if self.holders.len() >= self.max_permits {
            return false;
        }
        self.holders.insert(id);
        true
    }

    pub fn release(&mut self, id: JobId) -> bool {
        self.holders.remove(&id)
    }

    pub fn is_held_by(&self, id: JobId) -> bool {
        self.holders.contains(&id)
    }
}
""",
    "src/retry.rs": """/// Exponential backoff calculator for failed jobs.
#[derive(Debug, Clone, Copy)]
pub struct RetryPolicy {
    pub base_delay_ms: u64,
    pub max_delay_ms: u64,
}

impl RetryPolicy {
    pub fn new(base_delay_ms: u64, max_delay_ms: u64) -> Self {
        let base = base_delay_ms.max(1);
        Self {
            base_delay_ms: base,
            max_delay_ms: max_delay_ms.max(base),
        }
    }

    /// Computes delay for `attempt` (1-based: attempt 1 -> base, attempt 2 -> 2*base, ...).
    pub fn delay_ms(&self, attempt: u32) -> u64 {
        let shift = attempt.saturating_sub(1).min(20);
        self.base_delay_ms
            .saturating_mul(1u64 << shift)
            .min(self.max_delay_ms)
    }
}
""",
    "src/metrics.rs": """#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SchedulerMetrics {
    pub submitted: u64,
    pub dispatched: u64,
    pub completed: u64,
    pub cancelled: u64,
    pub retried: u64,
    pub failed_permanently: u64,
    pub aged_promotions: u64,
}
""",
    "src/queue.rs": """use crate::types::{Job, JobId, Priority};

/// Priority queue with anti-starvation aging.
///
/// Any queued job that has waited at least `max_wait_ms` is eligible for aging promotion
/// above non-aged normal/high jobs (though `Critical` jobs remain highest unless also aged).
#[derive(Debug, Clone)]
pub struct PriorityQueue {
    items: Vec<Job>,
    max_wait_ms: u64,
}

impl PriorityQueue {
    pub fn new(max_wait_ms: u64) -> Self {
        Self {
            items: Vec::new(),
            max_wait_ms: max_wait_ms.max(1),
        }
    }

    pub fn push(&mut self, job: Job) {
        self.items.push(job);
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn remove(&mut self, id: JobId) -> Option<Job> {
        let pos = self.items.iter().position(|j| j.id == id)?;
        Some(self.items.remove(pos))
    }

    pub fn get(&self, id: JobId) -> Option<&Job> {
        self.items.iter().find(|j| j.id == id)
    }

    /// Computes `(effective_tier, enqueued_at_ms, id)` where higher `effective_tier` runs first
    /// and older `enqueued_at_ms` breaks ties (FIFO).
    ///
    /// Expected tiering:
    /// - `Critical` = 4 (always runs first)
    /// - Aged (`now_ms - enqueued_at_ms >= max_wait_ms`) non-Critical = 3 (outranks fresh High!)
    /// - Fresh `High` = 2
    /// - Fresh `Normal` = 1
    /// - Fresh `Low` = 0
    fn effective_tier(&self, job: &Job, now_ms: u64) -> (u8, bool) {
        let waited = now_ms.saturating_sub(job.enqueued_at_ms);
        let is_aged = waited >= self.max_wait_ms && job.priority != Priority::Critical;
        // BUG: aged jobs only get +1 rank (so aged Low becomes rank 1, still losing to fresh High rank 2!).
        let tier = if job.priority == Priority::Critical {
            4
        } else if is_aged {
            (job.priority.rank() + 1).min(2)
        } else {
            job.priority.rank()
        };
        (tier, is_aged)
    }

    /// Pops the highest-priority ready (`not_before_ms <= now_ms`) job whose `cost_tokens <= max_cost`.
    /// Returns `(job, was_aged_promotion)`.
    pub fn pop_next_ready(&mut self, now_ms: u64, max_cost: u64) -> Option<(Job, bool)> {
        let mut best_idx: Option<usize> = None;
        let mut best_key: Option<(u8, std::cmp::Reverse<u64>, std::cmp::Reverse<u64>)> = None;
        let mut best_aged = false;

        for (idx, job) in self.items.iter().enumerate() {
            if job.not_before_ms > now_ms || job.cost_tokens > max_cost {
                continue;
            }
            let (tier, aged) = self.effective_tier(job, now_ms);
            let key = (tier, std::cmp::Reverse(job.enqueued_at_ms), std::cmp::Reverse(job.id.0));
            if best_key.is_none_or(|cur| key > cur) {
                best_key = Some(key);
                best_idx = Some(idx);
                best_aged = aged;
            }
        }

        let idx = best_idx?;
        Some((self.items.remove(idx), best_aged))
    }
}
""",
    "src/scheduler.rs": """use std::collections::HashMap;

use crate::bucket::TokenBucket;
use crate::clock::ManualClock;
use crate::metrics::SchedulerMetrics;
use crate::permits::PermitPool;
use crate::queue::PriorityQueue;
use crate::retry::RetryPolicy;
use crate::types::{Job, JobId, JobState};

#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    pub max_concurrency: usize,
    pub bucket_capacity: u64,
    pub refill_amount: u64,
    pub refill_interval_ms: u64,
    pub max_wait_ms: u64,
    pub retry_base_delay_ms: u64,
    pub retry_max_delay_ms: u64,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_concurrency: 2,
            bucket_capacity: 10,
            refill_amount: 2,
            refill_interval_ms: 100,
            max_wait_ms: 500,
            retry_base_delay_ms: 50,
            retry_max_delay_ms: 1_000,
        }
    }
}

pub struct Scheduler {
    clock: ManualClock,
    bucket: TokenBucket,
    permits: PermitPool,
    queue: PriorityQueue,
    retry: RetryPolicy,
    running: HashMap<JobId, Job>,
    finished: HashMap<JobId, JobState>,
    metrics: SchedulerMetrics,
}

impl Scheduler {
    pub fn new(config: SchedulerConfig, start_ms: u64) -> Self {
        Self {
            clock: ManualClock::new(start_ms),
            bucket: TokenBucket::new(
                config.bucket_capacity,
                config.refill_amount,
                config.refill_interval_ms,
                start_ms,
            ),
            permits: PermitPool::new(config.max_concurrency),
            queue: PriorityQueue::new(config.max_wait_ms),
            retry: RetryPolicy::new(config.retry_base_delay_ms, config.retry_max_delay_ms),
            running: HashMap::new(),
            finished: HashMap::new(),
            metrics: SchedulerMetrics::default(),
        }
    }

    pub fn now_ms(&self) -> u64 {
        self.clock.now_ms()
    }

    pub fn advance_ms(&mut self, delta_ms: u64) {
        self.clock.advance_ms(delta_ms);
    }

    pub fn metrics(&self) -> &SchedulerMetrics {
        &self.metrics
    }

    pub fn permits_in_use(&self) -> usize {
        self.permits.in_use()
    }

    pub fn permits_available(&self) -> usize {
        self.permits.available()
    }

    pub fn available_tokens(&mut self) -> u64 {
        self.bucket.available(self.clock.now_ms())
    }

    pub fn queued_len(&self) -> usize {
        self.queue.len()
    }

    pub fn running_len(&self) -> usize {
        self.running.len()
    }

    pub fn state_of(&self, id: JobId) -> Option<JobState> {
        if self.running.contains_key(&id) {
            return Some(JobState::Running);
        }
        if self.queue.get(id).is_some() {
            return Some(JobState::Queued);
        }
        self.finished.get(&id).copied()
    }

    pub fn submit(&mut self, mut job: Job) {
        let now = self.clock.now_ms();
        job.enqueued_at_ms = now;
        job.not_before_ms = now;
        job.state = JobState::Queued;
        self.queue.push(job);
        self.metrics.submitted += 1;
    }

    /// Dispatches as many ready jobs as permits and tokens allow. Returns dispatched job IDs in order.
    pub fn tick(&mut self) -> Vec<JobId> {
        let now = self.clock.now_ms();
        let mut started = Vec::new();
        while self.permits.available() > 0 {
            let avail_tokens = self.bucket.available(now);
            if avail_tokens == 0 {
                break;
            }
            let Some((mut job, was_aged)) = self.queue.pop_next_ready(now, avail_tokens) else {
                break;
            };
            if !self.bucket.try_consume(job.cost_tokens, now) {
                self.queue.push(job);
                break;
            }
            if !self.permits.try_acquire(job.id) {
                self.queue.push(job);
                break;
            }
            job.attempts += 1;
            job.state = JobState::Running;
            let id = job.id;
            self.running.insert(id, job);
            self.metrics.dispatched += 1;
            if was_aged {
                self.metrics.aged_promotions += 1;
            }
            started.push(id);
        }
        started
    }

    pub fn complete(&mut self, id: JobId) -> bool {
        let Some(mut job) = self.running.remove(&id) else {
            return false;
        };
        self.permits.release(id);
        job.state = JobState::Completed;
        self.finished.insert(id, JobState::Completed);
        self.metrics.completed += 1;
        true
    }

    /// Cancels either a queued or currently running job.
    pub fn cancel(&mut self, id: JobId) -> bool {
        if let Some(_job) = self.queue.remove(id) {
            self.finished.insert(id, JobState::Cancelled);
            self.metrics.cancelled += 1;
            return true;
        }
        if let Some(_job) = self.running.remove(&id) {
            // BUG: forgets to release the concurrency permit held by the running job!
            self.finished.insert(id, JobState::Cancelled);
            self.metrics.cancelled += 1;
            return true;
        }
        false
    }

    /// Marks a running job as failed; re-queues with backoff if `attempts < max_attempts`,
    /// otherwise transitions to `JobState::Failed`.
    pub fn fail(&mut self, id: JobId) -> bool {
        let Some(mut job) = self.running.remove(&id) else {
            return false;
        };
        if job.attempts < job.max_attempts {
            // BUG: forgets to release the concurrency permit before re-queuing!
            let delay = self.retry.delay_ms(job.attempts);
            job.not_before_ms = self.clock.now_ms().saturating_add(delay);
            job.state = JobState::Queued;
            self.queue.push(job);
            self.metrics.retried += 1;
        } else {
            self.permits.release(id);
            job.state = JobState::Failed;
            self.finished.insert(id, JobState::Failed);
            self.metrics.failed_permanently += 1;
        }
        true
    }
}
""",
    "tests/smoke.rs": """use sched_bench::{Job, JobId, JobState, Priority, Scheduler, SchedulerConfig};

#[test]
fn basic_submit_dispatch_and_complete() {
    let mut sched = Scheduler::new(SchedulerConfig::default(), 0);
    sched.submit(Job::new(1, "job-a", Priority::Normal, 2));
    sched.submit(Job::new(2, "job-b", Priority::High, 2));
    let started = sched.tick();
    assert_eq!(started, vec![JobId(2), JobId(1)]);
    assert_eq!(sched.permits_in_use(), 2);
    assert!(sched.complete(JobId(2)));
    assert!(sched.complete(JobId(1)));
    assert_eq!(sched.permits_in_use(), 0);
    assert_eq!(sched.state_of(JobId(1)), Some(JobState::Completed));
}

#[test]
fn frequent_polling_does_not_starve_token_refills() {
    let cfg = SchedulerConfig {
        max_concurrency: 4,
        bucket_capacity: 4,
        refill_amount: 2,
        refill_interval_ms: 100,
        ..Default::default()
    };
    let mut sched = Scheduler::new(cfg, 0);
    // Drain bucket completely (cost 4).
    sched.submit(Job::new(1, "drain", Priority::High, 4));
    assert_eq!(sched.tick(), vec![JobId(1)]);
    assert!(sched.complete(JobId(1)));
    assert_eq!(sched.available_tokens(), 0);

    // Poll every 25ms for 100ms total — must accumulate 1 full interval -> 2 tokens!
    for _ in 0..4 {
        sched.advance_ms(25);
        let _ = sched.tick();
    }
    assert_eq!(sched.available_tokens(), 2, "sub-interval polls must not erase elapsed refill time");
}

#[test]
fn cancel_retry_and_aging_prevent_deadlock_and_starvation() {
    let cfg = SchedulerConfig {
        max_concurrency: 1,
        bucket_capacity: 20,
        refill_amount: 5,
        refill_interval_ms: 100,
        max_wait_ms: 200,
        retry_base_delay_ms: 50,
        retry_max_delay_ms: 500,
    };
    let mut sched = Scheduler::new(cfg, 0);

    // 1. Running job cancelled must free its concurrency permit immediately.
    sched.submit(Job::new(1, "cancellable", Priority::High, 1));
    assert_eq!(sched.tick(), vec![JobId(1)]);
    assert!(sched.cancel(JobId(1)));
    assert_eq!(sched.permits_in_use(), 0, "cancelled running job leaked permit");

    // 2. Running job failed for retry must free its permit so other work can run during backoff.
    sched.submit(Job::new(2, "flaky", Priority::High, 1).with_max_attempts(2));
    sched.submit(Job::new(3, "low-old", Priority::Low, 1));
    assert_eq!(sched.tick(), vec![JobId(2)]);
    assert!(sched.fail(JobId(2)));
    assert_eq!(sched.permits_in_use(), 0, "retried job leaked permit");

    // Advance past max_wait_ms (200ms) while injecting fresh High-priority traffic:
    // aged Low job #3 must win over fresh High job #4!
    sched.advance_ms(250);
    sched.submit(Job::new(4, "fresh-high", Priority::High, 1));
    let started = sched.tick();
    assert_eq!(started, vec![JobId(3)], "aged Low job must outrank fresh High job");
}
""",
}

HIDDEN_GRADING_TEST = """use sched_bench::{Job, JobId, JobState, Priority, Scheduler, SchedulerConfig, TokenBucket};

#[test]
fn hidden_bucket_preserves_sub_interval_remainder_across_bursts() {
    let mut b = TokenBucket::new(10, 3, 100, 0);
    assert!(b.try_consume(10, 0));
    assert_eq!(b.available(0), 0);
    // Advance 60ms, then 60ms (120ms total -> 1 interval = +3 tokens, 20ms remainder).
    assert_eq!(b.available(60), 0);
    assert_eq!(b.available(120), 3);
    // Advance 80ms more (20ms remainder + 80ms = 100ms -> +3 tokens -> 6 total!).
    assert_eq!(b.available(200), 6);
    // Advance 1000ms -> clamped at capacity 10.
    assert_eq!(b.available(1200), 10);
}

#[test]
fn hidden_bucket_at_capacity_does_not_bank_stale_time() {
    let mut b = TokenBucket::new(5, 2, 100, 0);
    // At full capacity for 500ms, then consume all 5 at t=500.
    assert_eq!(b.available(500), 5);
    assert!(b.try_consume(5, 500));
    assert_eq!(b.available(550), 0);
    assert_eq!(b.available(600), 2);
}

#[test]
fn hidden_retry_full_lifecycle_releases_and_reacquires_permit() {
    let cfg = SchedulerConfig {
        max_concurrency: 1,
        bucket_capacity: 10,
        refill_amount: 5,
        refill_interval_ms: 100,
        retry_base_delay_ms: 40,
        retry_max_delay_ms: 400,
        max_wait_ms: 1000,
    };
    let mut sched = Scheduler::new(cfg, 0);
    sched.submit(Job::new(10, "flaky", Priority::Normal, 1).with_max_attempts(3));
    sched.submit(Job::new(11, "other", Priority::Normal, 1));

    // Dispatch #10, fail it -> backoff 40ms, permit freed so #11 can run immediately.
    assert_eq!(sched.tick(), vec![JobId(10)]);
    assert!(sched.fail(JobId(10)));
    assert_eq!(sched.permits_in_use(), 0);
    assert_eq!(sched.tick(), vec![JobId(11)]);
    assert!(sched.complete(JobId(11)));
    assert_eq!(sched.permits_in_use(), 0);

    // At t=39ms, #10 is still in backoff; at t=40ms it re-runs.
    sched.advance_ms(39);
    assert!(sched.tick().is_empty());
    sched.advance_ms(1);
    assert_eq!(sched.tick(), vec![JobId(10)]);
    assert_eq!(sched.permits_in_use(), 1);
    assert!(sched.complete(JobId(10)));
    assert_eq!(sched.permits_in_use(), 0);
    assert_eq!(sched.state_of(JobId(10)), Some(JobState::Completed));
    assert_eq!(sched.metrics().retried, 1);
    assert_eq!(sched.metrics().completed, 2);
}

#[test]
fn hidden_double_cancel_and_cancel_unknown_are_idempotent() {
    let mut sched = Scheduler::new(SchedulerConfig::default(), 0);
    sched.submit(Job::new(1, "a", Priority::Normal, 1));
    assert_eq!(sched.tick(), vec![JobId(1)]);
    assert!(sched.cancel(JobId(1)));
    assert!(!sched.cancel(JobId(1)));
    assert!(!sched.cancel(JobId(999)));
    assert_eq!(sched.permits_in_use(), 0);
    assert_eq!(sched.metrics().cancelled, 1);
    assert_eq!(sched.state_of(JobId(1)), Some(JobState::Cancelled));
}

#[test]
fn hidden_critical_still_outranks_aged_low_and_fifo_ties_hold() {
    let cfg = SchedulerConfig {
        max_concurrency: 1,
        bucket_capacity: 20,
        max_wait_ms: 100,
        ..Default::default()
    };
    let mut sched = Scheduler::new(cfg, 0);
    sched.submit(Job::new(1, "low-1", Priority::Low, 1));
    sched.advance_ms(10);
    sched.submit(Job::new(2, "low-2", Priority::Low, 1));
    sched.advance_ms(150);
    sched.submit(Job::new(3, "fresh-high", Priority::High, 1));
    sched.submit(Job::new(4, "critical", Priority::Critical, 1));

    // Critical runs first, then aged low-1 (older), then aged low-2, then fresh high.
    for expected in [JobId(4), JobId(1), JobId(2), JobId(3)] {
        let started = sched.tick();
        assert_eq!(started, vec![expected]);
        assert!(sched.complete(expected));
    }
    assert_eq!(sched.metrics().aged_promotions, 2);
}

#[test]
fn hidden_continuous_high_flood_never_starves_low_jobs() {
    let cfg = SchedulerConfig {
        max_concurrency: 1,
        bucket_capacity: 100,
        refill_amount: 50,
        refill_interval_ms: 100,
        max_wait_ms: 150,
        ..Default::default()
    };
    let mut sched = Scheduler::new(cfg, 0);
    sched.submit(Job::new(1, "low-target", Priority::Low, 1));

    let mut next_id = 100u64;
    let mut low_ran = false;
    for _ in 0..6 {
        sched.submit(Job::new(next_id, "high-flood", Priority::High, 1));
        next_id += 1;
        let started = sched.tick();
        assert_eq!(started.len(), 1);
        if started[0] == JobId(1) {
            low_ran = true;
        }
        assert!(sched.complete(started[0]));
        sched.advance_ms(50);
    }
    assert!(low_ran, "Low-priority job must run within max_wait_ms even under continuous High flood");
}
"""


def prepare(dst_dir: Path) -> Path:
    import shutil

    workspace = dst_dir / "sched_bench"
    for rel, content in FILES.items():
        p = workspace / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    if shutil.which("rust-analyzer"):
        entropy_dir = workspace / ".entropy"
        entropy_dir.mkdir(parents=True, exist_ok=True)
        (entropy_dir / "config.toml").write_text(
            '[lsp.rust]\ncommand = "rust-analyzer"\nextensions = ["rs"]\n',
            encoding="utf-8",
        )
    return workspace


def verify(workspace: Path, target_dir: Path) -> tuple[bool, str]:
    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(target_dir)

    hidden_path = workspace / "tests" / "hidden_grading.rs"
    hidden_path.parent.mkdir(parents=True, exist_ok=True)
    hidden_path.write_text(HIDDEN_GRADING_TEST, encoding="utf-8")
    try:
        res = subprocess.run(
            ["cargo", "test"],
            cwd=str(workspace),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        return False, "cargo test verification timed out"
    if res.returncode != 0:
        tail = (res.stdout + "\n" + res.stderr).strip().splitlines()[-8:]
        return False, "hidden/smoke tests failed: " + " | ".join(tail)[:220]
    try:
        hidden_res = subprocess.run(
            ["cargo", "test", "--test", "hidden_grading"],
            cwd=str(workspace),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired:
        return False, "cargo hidden_grading verification timed out"
    if hidden_res.returncode != 0 or "6 passed" not in hidden_res.stdout:
        return False, "hidden_grading.rs did not report 6 passed"
    return True, "pass (smoke + 6/6 hidden grading tests)"
