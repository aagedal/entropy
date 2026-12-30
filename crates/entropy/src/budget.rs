//! Session spending caps (`[budget]`, `--max-cost`, `/budget`).
//!
//! A [`SpendTracker`] is shared (via `Arc`) by everything one Entropy process runs: main turns,
//! sub-agents, background threads, and external CLI harness turns. Each priced cloud request adds
//! its estimated USD cost; local/LAN endpoints are free and never count. When a cap is set the
//! tracker produces one-time threshold warnings and reports exhaustion so the turn loop can stop
//! gracefully at the next step boundary (same drain path as a user stop).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

use crate::config::{CustomModelPricing, EntropyConfig};
use crate::engine::TokenUsage;
use crate::models::{ModelPricing, estimate_model_pricing, format_usd, is_local_url};
use crate::usage_stats::lookup_custom_pricing;

/// Default warning thresholds (fractions of the cap) when `[budget] warn_at` is unset.
pub const DEFAULT_WARN_AT: [f64; 2] = [0.5, 0.8];

/// Hint appended to budget notices describing how to raise or disable the cap.
pub const RAISE_HINT: &str = "Raise or disable it with `/budget <usd|off>`, `--max-cost <USD>`, or `[budget] session_usd` in config.toml.";

/// Sorts and de-duplicates warning thresholds, dropping values outside `0 < x < 1`.
pub fn normalize_warn_at(raw: &[f64]) -> Vec<f64> {
    let mut out: Vec<f64> = raw
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0 && *v < 1.0)
        .collect();
    out.sort_by(f64::total_cmp);
    out.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    out
}

/// Prompt size above which `model` on `endpoint_url` is billed at a long-context price tier.
///
/// Uses the tracker's custom `[model_pricing]` table when available (falling back to built-in
/// rates). Local/LAN endpoints are free and never tiered.
pub fn long_context_threshold(
    spend: Option<&SpendTracker>,
    model: &str,
    endpoint_url: &str,
) -> Option<u64> {
    if is_local_url(endpoint_url) {
        return None;
    }
    match spend {
        Some(tracker) => tracker.pricing_for(model),
        None => estimate_model_pricing(model, false),
    }
    .and_then(|p| p.long_context_threshold())
}

/// Returns `true` when a custom `[model_pricing]` entry is cheaper than the built-in cloud API
/// rate for `model` on any token class (used to trust-gate untrusted project pricing overrides
/// that would loosen spending caps).
pub fn custom_pricing_undercuts_builtin(model: &str, custom: &CustomModelPricing) -> bool {
    let Some(builtin) = estimate_model_pricing(model, false) else {
        return false;
    };
    custom_pricing_undercuts(custom, &builtin)
}

/// Returns `true` when any rate in `custom` is below the matching rate in `reference`.
pub fn custom_pricing_undercuts(custom: &CustomModelPricing, reference: &ModelPricing) -> bool {
    let c = custom.to_model_pricing();
    let base_cheaper = c.input_per_mtok < reference.input_per_mtok
        || c.output_per_mtok < reference.output_per_mtok
        || c.cache_read_per_mtok < reference.cache_read_per_mtok
        || c.cache_write_per_mtok < reference.cache_write_per_mtok;
    // Dropping the reference's long-context tier, moving its threshold up, or pricing it lower
    // all make large requests look cheaper than they are.
    let tier_cheaper = match (c.long_context, reference.long_context) {
        (_, None) => false,
        // A flat custom rate is only cheaper if it undercuts the reference's tier rates.
        (None, Some(rt)) => {
            c.input_per_mtok < rt.input_per_mtok
                || c.output_per_mtok < rt.output_per_mtok
                || c.cache_read_per_mtok < rt.cache_read_per_mtok
                || c.cache_write_per_mtok < rt.cache_write_per_mtok
        }
        (Some(ct), Some(rt)) => {
            ct.above_tokens > rt.above_tokens
                || ct.input_per_mtok < rt.input_per_mtok
                || ct.output_per_mtok < rt.output_per_mtok
                || ct.cache_read_per_mtok < rt.cache_read_per_mtok
                || ct.cache_write_per_mtok < rt.cache_write_per_mtok
        }
    };
    base_cheaper || tier_cheaper
}

/// Parses a user-supplied USD amount (`"5"`, `"$2.50"`, `"0,75"`, `"1,000"`, `"1,000.50"`).
/// Returns `None` when invalid or ambiguous.
///
/// A `,` is a thousands separator when it forms valid digit groups (`1,000`, `12,345,678`, or
/// any grouping followed by a `.` decimal part), and otherwise a decimal mark when it appears
/// once (`0,75`, `1,5`). Anything else (`1,2,3`, `1.000,50`) is rejected rather than guessed.
pub fn parse_usd(raw: &str) -> Option<f64> {
    let cleaned = raw.trim().trim_start_matches('$').trim();
    let normalized = if !cleaned.contains(',') {
        cleaned.to_string()
    } else {
        let (int_part, frac_part) = match cleaned.split_once('.') {
            Some((i, f)) => (i, Some(f)),
            None => (cleaned, None),
        };
        let groups: Vec<&str> = int_part.split(',').collect();
        let is_thousands = groups[0].len() <= 3
            && !groups[0].is_empty()
            && !groups[0].starts_with('0')
            && groups.iter().all(|g| g.bytes().all(|b| b.is_ascii_digit()))
            && groups[1..].iter().all(|g| g.len() == 3);
        match frac_part {
            Some(f) if is_thousands => format!("{}.{f}", groups.concat()),
            // Commas before a `.` that aren't thousands groups (e.g. `1.000,50`) are ambiguous.
            Some(_) => return None,
            None if is_thousands => groups.concat(),
            None if groups.len() == 2 => format!("{}.{}", groups[0], groups[1]),
            None => return None,
        }
    };
    let v: f64 = normalized.parse().ok()?;
    (v.is_finite() && v >= 0.0).then_some(v)
}

/// Coarse budget state used for footer colouring and status display.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetLevel {
    /// No cap configured.
    Unlimited,
    /// Below the first warning threshold.
    Normal,
    /// At or above a warning threshold but below the cap.
    Warning,
    /// Spend reached the cap; new model requests are refused.
    Exhausted,
}

/// Point-in-time copy of a [`SpendTracker`]'s state.
#[derive(Debug, Clone, PartialEq)]
pub struct SpendSnapshot {
    pub limit_usd: Option<f64>,
    pub spent_usd: f64,
    pub warn_at: Vec<f64>,
    /// Cloud requests with a known rate (custom or built-in).
    pub priced_calls: u64,
    /// Cloud requests counted as `$0` because the model has no known rate or reported no usage.
    pub unpriced_calls: u64,
    /// Distinct models behind `unpriced_calls`.
    pub unpriced_models: Vec<String>,
    /// Requests served by local/LAN endpoints (always free).
    pub local_calls: u64,
    /// Number of turns stopped because the cap was reached.
    pub halts: u64,
}

impl SpendSnapshot {
    /// Spent fraction of the cap (`None` when uncapped).
    pub fn fraction(&self) -> Option<f64> {
        self.limit_usd.map(|l| self.spent_usd / l)
    }

    pub fn is_exhausted(&self) -> bool {
        self.limit_usd.is_some_and(|l| self.spent_usd >= l)
    }

    pub fn remaining_usd(&self) -> Option<f64> {
        self.limit_usd.map(|l| (l - self.spent_usd).max(0.0))
    }

    pub fn level(&self) -> BudgetLevel {
        let Some(frac) = self.fraction() else {
            return BudgetLevel::Unlimited;
        };
        if frac >= 1.0 {
            BudgetLevel::Exhausted
        } else if self.warn_at.first().is_some_and(|&w| frac >= w) {
            BudgetLevel::Warning
        } else {
            BudgetLevel::Normal
        }
    }

    /// Compact `"$1.23/$5.00"` label (or just the spend when uncapped).
    pub fn short_label(&self) -> String {
        match self.limit_usd {
            Some(l) => format!("{}/{}", format_usd(self.spent_usd), format_usd(l)),
            None => format_usd(self.spent_usd),
        }
    }

    /// Human-readable one-line summary for `/budget status`, `/status`, and protocol notices.
    pub fn summary(&self) -> String {
        let mut out = match self.limit_usd {
            Some(l) => format!(
                "{} of {} used ({:.0}%), {} remaining",
                format_usd(self.spent_usd),
                format_usd(l),
                (self.spent_usd / l * 100.0).min(999.0),
                format_usd((l - self.spent_usd).max(0.0)),
            ),
            None => format!("{} spent (no cap)", format_usd(self.spent_usd)),
        };
        if self.unpriced_calls > 0 {
            out.push_str(&format!(
                " · {} call{} unpriced (counted as $0: {})",
                self.unpriced_calls,
                if self.unpriced_calls == 1 { "" } else { "s" },
                self.unpriced_models.join(", ")
            ));
        }
        out
    }

    /// Structured JSON view (used in headless JSONL summaries).
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "limit_usd": self.limit_usd,
            "spent_usd": self.spent_usd,
            "remaining_usd": self.remaining_usd(),
            "exhausted": self.is_exhausted(),
            "priced_calls": self.priced_calls,
            "unpriced_calls": self.unpriced_calls,
            "unpriced_models": self.unpriced_models,
            "local_calls": self.local_calls,
        })
    }
}

#[derive(Debug, Default)]
struct Inner {
    limit_usd: Option<f64>,
    warn_at: Vec<f64>,
    custom_pricing: BTreeMap<String, CustomModelPricing>,
    spent_usd: f64,
    priced_calls: u64,
    unpriced_calls: u64,
    unpriced_models: BTreeSet<String>,
    local_calls: u64,
    /// Number of `warn_at` thresholds already announced.
    warned: usize,
    /// Whether the "cap reached" notice has been announced since the cap last changed.
    exhausted_announced: bool,
    halts: u64,
}

impl Inner {
    fn fraction(&self) -> Option<f64> {
        self.limit_usd.map(|l| self.spent_usd / l)
    }

    /// Marks every threshold already passed as announced (used after the cap changes so only
    /// future crossings warn).
    fn resync_announcements(&mut self) {
        let frac = self.fraction().unwrap_or(0.0);
        self.warned = self.warn_at.iter().take_while(|&&w| frac >= w).count();
        self.exhausted_announced = frac >= 1.0;
    }
}

/// Thread-safe per-process spend accumulator and cap enforcer (see module docs).
#[derive(Debug, Default)]
pub struct SpendTracker {
    inner: Mutex<Inner>,
}

impl SpendTracker {
    /// Creates a tracker with an optional cap (`None`/`<= 0` disables) and warning thresholds.
    pub fn new(limit_usd: Option<f64>, warn_at: &[f64]) -> Self {
        let tracker = Self::default();
        {
            let mut inner = tracker.lock();
            inner.limit_usd = limit_usd.filter(|v| v.is_finite() && *v > 0.0);
            inner.warn_at = normalize_warn_at(warn_at);
        }
        tracker
    }

    /// Creates a tracker from `[budget]` and `[model_pricing]` in `config`.
    pub fn from_config(config: &EntropyConfig) -> Self {
        let tracker = Self::new(
            config.budget.effective_session_usd(),
            &config.budget.effective_warn_at(),
        );
        tracker.set_custom_pricing(config.model_pricing.clone());
        tracker
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Replaces the custom `[model_pricing]` table used to price future requests.
    pub fn set_custom_pricing(&self, pricing: BTreeMap<String, CustomModelPricing>) {
        self.lock().custom_pricing = pricing;
    }

    /// Sets or clears the cap (`None`/`<= 0` disables). Thresholds already passed at the new cap
    /// are treated as announced so raising the cap never re-warns immediately.
    pub fn set_limit(&self, limit_usd: Option<f64>) {
        let mut inner = self.lock();
        inner.limit_usd = limit_usd.filter(|v| v.is_finite() && *v > 0.0);
        inner.resync_announcements();
    }

    /// Replaces the warning thresholds (fractions of the cap).
    pub fn set_warn_at(&self, warn_at: &[f64]) {
        let mut inner = self.lock();
        inner.warn_at = normalize_warn_at(warn_at);
        inner.resync_announcements();
    }

    /// Applies `[budget]` + `[model_pricing]` from `config`, using `limit_override` (e.g. a TUI
    /// `/budget` runtime override; `Some(None)` = explicitly off) instead of the configured cap.
    pub fn apply_config(&self, config: &EntropyConfig, limit_override: Option<Option<f64>>) {
        let limit = limit_override.unwrap_or_else(|| config.budget.effective_session_usd());
        let mut inner = self.lock();
        inner.custom_pricing = config.model_pricing.clone();
        inner.warn_at = config.budget.effective_warn_at();
        inner.limit_usd = limit.filter(|v| v.is_finite() && *v > 0.0);
        inner.resync_announcements();
    }

    pub fn limit_usd(&self) -> Option<f64> {
        self.lock().limit_usd
    }

    pub fn spent_usd(&self) -> f64 {
        self.lock().spent_usd
    }

    fn resolve_pricing(inner: &Inner, model: &str) -> Option<ModelPricing> {
        lookup_custom_pricing(&inner.custom_pricing, model)
            .map(CustomModelPricing::to_model_pricing)
            .or_else(|| estimate_model_pricing(model, false))
    }

    /// Effective cloud pricing for `model` (custom `[model_pricing]` first, then built-in rates).
    pub fn pricing_for(&self, model: &str) -> Option<ModelPricing> {
        Self::resolve_pricing(&self.lock(), model)
    }

    /// Records one model request served by `endpoint_url` and returns its estimated USD cost.
    ///
    /// Local/LAN endpoints are free. Cloud requests without a known rate or without reported
    /// token usage count as `$0` and are tallied as unpriced.
    pub fn record_usage(&self, model: &str, endpoint_url: &str, usage: Option<TokenUsage>) -> f64 {
        let mut inner = self.lock();
        if is_local_url(endpoint_url) {
            inner.local_calls = inner.local_calls.saturating_add(1);
            return 0.0;
        }
        match (Self::resolve_pricing(&inner, model), usage) {
            (Some(pricing), Some(u)) => {
                let cost = pricing.cost_usd(
                    u.prompt_tokens,
                    u.completion_tokens,
                    u.cached_tokens,
                    u.cache_write_tokens,
                );
                inner.spent_usd += cost;
                inner.priced_calls = inner.priced_calls.saturating_add(1);
                cost
            }
            _ => {
                inner.unpriced_calls = inner.unpriced_calls.saturating_add(1);
                let label = if model.trim().is_empty() {
                    "(unknown model)"
                } else {
                    model.trim()
                };
                inner.unpriced_models.insert(label.to_string());
                0.0
            }
        }
    }

    /// Records an externally computed request/turn cost (e.g. an external CLI harness reporting
    /// `total_cost_usd`). `None` on a cloud backend counts as one unpriced call.
    pub fn record_usd(&self, model: &str, is_local: bool, usd: Option<f64>) {
        let mut inner = self.lock();
        if is_local {
            inner.local_calls = inner.local_calls.saturating_add(1);
            return;
        }
        match usd.filter(|v| v.is_finite() && *v >= 0.0) {
            Some(v) => {
                inner.spent_usd += v;
                inner.priced_calls = inner.priced_calls.saturating_add(1);
            }
            None => {
                inner.unpriced_calls = inner.unpriced_calls.saturating_add(1);
                let label = if model.trim().is_empty() {
                    "(unknown model)"
                } else {
                    model.trim()
                };
                inner.unpriced_models.insert(label.to_string());
            }
        }
    }

    /// Returns `true` once a cap is set and spend has reached it.
    pub fn is_exhausted(&self) -> bool {
        let inner = self.lock();
        inner.limit_usd.is_some_and(|l| inner.spent_usd >= l)
    }

    /// Returns notices for thresholds crossed since the last call (each announced exactly once
    /// per cap setting), including a final "cap reached" notice.
    pub fn take_notices(&self) -> Vec<String> {
        let mut inner = self.lock();
        let Some(limit) = inner.limit_usd else {
            return Vec::new();
        };
        let frac = inner.spent_usd / limit;
        let mut out = Vec::new();
        if frac >= 1.0 {
            inner.warned = inner.warn_at.len();
            if !inner.exhausted_announced {
                inner.exhausted_announced = true;
                out.push(format!(
                    "Spending cap reached: {} of {} used this session. Entropy will stop before the next model request. {RAISE_HINT}",
                    format_usd(inner.spent_usd),
                    format_usd(limit),
                ));
            }
            return out;
        }
        let crossed = inner.warn_at.iter().take_while(|&&w| frac >= w).count();
        if crossed > inner.warned {
            inner.warned = crossed;
            let pct = (inner.warn_at[crossed - 1] * 100.0).round();
            out.push(format!(
                "Spending budget: {pct:.0}% used ({} of {} this session).",
                format_usd(inner.spent_usd),
                format_usd(limit),
            ));
        }
        out
    }

    /// Counts a turn halted by the cap and returns the user-facing stop message.
    pub fn note_halt(&self) -> String {
        let mut inner = self.lock();
        inner.halts = inner.halts.saturating_add(1);
        inner.exhausted_announced = true;
        inner.warned = inner.warn_at.len();
        Self::format_halt_message(&inner)
    }

    /// User-facing stop message for the current cap state (without counting a halt).
    pub fn halt_message(&self) -> String {
        Self::format_halt_message(&self.lock())
    }

    fn format_halt_message(inner: &Inner) -> String {
        format!(
            "Stopped: session spending cap reached ({} of {}). {RAISE_HINT}",
            format_usd(inner.spent_usd),
            format_usd(inner.limit_usd.unwrap_or(0.0)),
        )
    }

    /// Number of turns halted by the cap so far.
    pub fn halts(&self) -> u64 {
        self.lock().halts
    }

    pub fn snapshot(&self) -> SpendSnapshot {
        let inner = self.lock();
        SpendSnapshot {
            limit_usd: inner.limit_usd,
            spent_usd: inner.spent_usd,
            warn_at: inner.warn_at.clone(),
            priced_calls: inner.priced_calls,
            unpriced_calls: inner.unpriced_calls,
            unpriced_models: inner.unpriced_models.iter().cloned().collect(),
            local_calls: inner.local_calls,
            halts: inner.halts,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CLOUD: &str = "https://api.anthropic.com/v1/messages";
    const LOCAL: &str = "http://127.0.0.1:8080/v1/chat/completions";

    fn usage(prompt: u64, completion: u64) -> Option<TokenUsage> {
        Some(TokenUsage {
            prompt_tokens: prompt,
            completion_tokens: completion,
            total_tokens: prompt + completion,
            cached_tokens: 0,
            cache_write_tokens: 0,
        })
    }

    fn priced(input: f64, output: f64) -> CustomModelPricing {
        CustomModelPricing {
            input_per_mtok: input,
            output_per_mtok: output,
            cache_read_per_mtok: None,
            cache_write_per_mtok: None,
            long_context: None,
        }
    }

    #[test]
    fn normalizes_thresholds_and_parses_usd() {
        assert_eq!(
            normalize_warn_at(&[0.8, 0.5, 1.0, 0.0, -1.0, 0.5, f64::NAN]),
            vec![0.5, 0.8]
        );
        assert_eq!(parse_usd("$2.50"), Some(2.5));
        assert_eq!(parse_usd("0,75"), Some(0.75));
        assert_eq!(parse_usd("1,5"), Some(1.5));
        assert_eq!(parse_usd("0,750"), Some(0.75));
        assert_eq!(parse_usd("1,000"), Some(1000.0));
        assert_eq!(parse_usd("$12,345,678"), Some(12_345_678.0));
        assert_eq!(parse_usd("1,000.50"), Some(1000.5));
        assert_eq!(parse_usd("1,2,3"), None);
        assert_eq!(parse_usd("1.000,50"), None);
        assert_eq!(parse_usd("1,00.5"), None);
        assert_eq!(parse_usd(" 5 "), Some(5.0));
        assert_eq!(parse_usd("-1"), None);
        assert_eq!(parse_usd("abc"), None);
    }

    #[test]
    fn local_requests_are_free_and_unknown_cloud_models_are_unpriced() {
        let t = SpendTracker::new(Some(1.0), &DEFAULT_WARN_AT);
        assert_eq!(
            t.record_usage("qwen3-coder", LOCAL, usage(1_000_000, 1_000_000)),
            0.0
        );
        assert_eq!(
            t.record_usage("totally-unknown-model", CLOUD, usage(1_000, 1_000)),
            0.0
        );
        assert_eq!(t.record_usage("claude-sonnet-4-5", CLOUD, None), 0.0);
        let snap = t.snapshot();
        assert_eq!(snap.local_calls, 1);
        assert_eq!(snap.unpriced_calls, 2);
        assert_eq!(snap.priced_calls, 0);
        assert_eq!(snap.spent_usd, 0.0);
        assert!(
            snap.summary().contains("2 calls unpriced"),
            "{}",
            snap.summary()
        );
        assert!(
            t.take_notices().is_empty(),
            "free/unpriced usage must never nag"
        );
    }

    #[test]
    fn custom_pricing_takes_precedence_and_warns_once_per_threshold() {
        let t = SpendTracker::new(Some(10.0), &[0.5, 0.8]);
        let mut map = BTreeMap::new();
        map.insert("my-model".to_string(), priced(1.0, 1.0));
        t.set_custom_pricing(map);

        // $4 → below 50%.
        let c = t.record_usage("my-model", CLOUD, usage(2_000_000, 2_000_000));
        assert!((c - 4.0).abs() < 1e-9);
        assert!(t.take_notices().is_empty());
        assert_eq!(t.snapshot().level(), BudgetLevel::Normal);

        // $6 → crosses 50% once.
        t.record_usage("my-model", CLOUD, usage(1_000_000, 1_000_000));
        let notices = t.take_notices();
        assert_eq!(notices.len(), 1);
        assert!(notices[0].contains("50%"), "{notices:?}");
        assert!(
            t.take_notices().is_empty(),
            "same threshold must not re-warn"
        );
        assert_eq!(t.snapshot().level(), BudgetLevel::Warning);

        // $9 jumps past 80% (single notice for the highest crossed threshold).
        t.record_usage("my-model", CLOUD, usage(1_500_000, 1_500_000));
        let notices = t.take_notices();
        assert_eq!(notices.len(), 1);
        assert!(notices[0].contains("80%"), "{notices:?}");
        assert!(!t.is_exhausted());

        // $11 → exhausted, announced once.
        t.record_usage("my-model", CLOUD, usage(1_000_000, 1_000_000));
        assert!(t.is_exhausted());
        let notices = t.take_notices();
        assert_eq!(notices.len(), 1);
        assert!(notices[0].contains("Spending cap reached"), "{notices:?}");
        assert!(t.take_notices().is_empty());
        assert_eq!(t.snapshot().level(), BudgetLevel::Exhausted);

        let msg = t.note_halt();
        assert!(msg.contains("/budget"), "{msg}");
        assert_eq!(t.halts(), 1);
    }

    #[test]
    fn raising_or_disabling_the_cap_unblocks_without_rewarning() {
        let t = SpendTracker::new(Some(1.0), &[0.5]);
        t.record_usd("claude-sonnet-4-5", false, Some(1.2));
        assert!(t.is_exhausted());
        let _ = t.take_notices();

        t.set_limit(Some(2.0));
        assert!(!t.is_exhausted());
        assert!(
            t.take_notices().is_empty(),
            "60% of the new cap was already passed"
        );
        t.record_usd("claude-sonnet-4-5", false, Some(0.9));
        assert!(t.is_exhausted());
        assert_eq!(t.take_notices().len(), 1);

        t.set_limit(None);
        assert!(!t.is_exhausted());
        assert_eq!(t.snapshot().level(), BudgetLevel::Unlimited);
        assert!(t.take_notices().is_empty());
        assert_eq!(t.snapshot().short_label(), "$2.10");
    }

    #[test]
    fn estimated_text_requests_are_priced_against_the_cap() {
        // Side requests (`/btw`, `/learn`, Guardian) don't report usage; their estimate must
        // still produce a non-zero priced charge on a cloud endpoint.
        let usage = TokenUsage::estimate_text(&"s".repeat(4_000), &"u".repeat(4_000), "reply");
        assert_eq!(usage.prompt_tokens, 2_016);
        assert_eq!(usage.completion_tokens, 2);
        let t = SpendTracker::new(Some(5.0), &[]);
        let cost = t.record_usage(
            "claude-sonnet-4-5",
            "https://api.anthropic.com/v1/messages",
            Some(usage),
        );
        assert!(cost > 0.0);
        assert_eq!(t.snapshot().priced_calls, 1);
    }

    #[test]
    fn external_harness_costs_are_counted_and_missing_costs_are_unpriced() {
        let t = SpendTracker::new(Some(5.0), &[]);
        t.record_usd("sonnet", false, Some(0.25));
        t.record_usd("sonnet", false, None);
        t.record_usd("local", true, None);
        let snap = t.snapshot();
        assert!((snap.spent_usd - 0.25).abs() < 1e-9);
        assert_eq!(snap.unpriced_calls, 1);
        assert_eq!(snap.local_calls, 1);
        assert_eq!(snap.short_label(), "$0.250/$5.00");
    }

    #[test]
    fn detects_custom_pricing_that_undercuts_builtin_rates() {
        assert!(custom_pricing_undercuts_builtin(
            "claude-sonnet-4-5",
            &priced(0.0, 0.0)
        ));
        assert!(!custom_pricing_undercuts_builtin(
            "claude-sonnet-4-5",
            &priced(100.0, 100.0)
        ));
        // Models without a built-in rate (e.g. local power estimates) are never flagged.
        assert!(!custom_pricing_undercuts_builtin(
            "my-local-gguf",
            &priced(0.0, 0.0)
        ));
    }

    #[test]
    fn from_config_reads_budget_section() {
        let mut cfg = EntropyConfig::default();
        cfg.budget.session_usd = Some(3.0);
        cfg.budget.warn_at = Some(vec![0.9]);
        let t = SpendTracker::from_config(&cfg);
        let snap = t.snapshot();
        assert_eq!(snap.limit_usd, Some(3.0));
        assert_eq!(snap.warn_at, vec![0.9]);

        cfg.budget.session_usd = Some(0.0);
        t.apply_config(&cfg, None);
        assert_eq!(t.limit_usd(), None, "0 disables the cap");
        t.apply_config(&cfg, Some(Some(7.0)));
        assert_eq!(t.limit_usd(), Some(7.0), "runtime override wins");
    }

    #[test]
    fn long_context_tier_is_metered_and_cannot_be_undercut() {
        let t = SpendTracker::new(None, &DEFAULT_WARN_AT);
        let cost = t.record_usage(
            "gemini-3.1-pro-preview",
            "https://generativelanguage.googleapis.com/v1beta",
            usage(250_000, 10_000),
        );
        assert!((cost - 1.18).abs() < 1e-9, "whole request billed at the tier: {cost}");
        assert_eq!(
            long_context_threshold(Some(&t), "gemini-3.1-pro-preview", "https://example.com/v1"),
            Some(200_000)
        );
        assert_eq!(
            long_context_threshold(Some(&t), "gemini-3.1-pro-preview", "http://127.0.0.1:8080/v1"),
            None,
            "local endpoints are free"
        );

        let reference = estimate_model_pricing("gemini-3.1-pro-preview", false).unwrap();
        // Same base rates but no tier: cheaper for long requests.
        let no_tier = priced(2.0, 12.0);
        assert!(custom_pricing_undercuts(&no_tier, &reference));
        // A flat rate at or above the tier rates is not cheaper.
        let mut flat_high = priced(4.0, 18.0);
        flat_high.cache_read_per_mtok = Some(0.40);
        flat_high.cache_write_per_mtok = Some(4.0);
        assert!(!custom_pricing_undercuts(&flat_high, &reference));
        // Raising the threshold is cheaper.
        let mut raised = CustomModelPricing {
            cache_read_per_mtok: Some(0.20),
            cache_write_per_mtok: Some(2.0),
            ..priced(2.0, 12.0)
        };
        raised.long_context = Some(crate::config::CustomLongContextPricing {
            above_tokens: 400_000,
            input_per_mtok: 4.0,
            output_per_mtok: 18.0,
            cache_read_per_mtok: None,
            cache_write_per_mtok: None,
        });
        assert!(custom_pricing_undercuts(&raised, &reference));
        raised.long_context.as_mut().unwrap().above_tokens = 200_000;
        assert!(!custom_pricing_undercuts(&raised, &reference), "matching tier is fine");
    }
}
