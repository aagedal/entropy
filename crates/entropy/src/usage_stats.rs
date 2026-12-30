//! Persistent per-model token usage statistics, optional local/custom pricing, and CSV/JSON export.
//!
//! Usage is stored in a compact ledger (`usage_stats.json`) alongside the [`ChatStore`] root so
//! totals persist across sessions, survive deleting individual chats, and isolate cleanly under
//! `--chats-dir` or tests.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Context;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::chat::ChatStore;
use crate::config::CustomModelPricing;
use crate::models::{
    ExternalHarnessKind, ModelPricing, UsageTokens, estimate_model_pricing, is_local_url,
};

const LEDGER_VERSION: u32 = 1;
const LEGACY_UNKNOWN_MODEL: &str = "(earlier sessions)";

/// Persistent per-model cumulative usage record.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelUsageRecord {
    pub model: String,
    /// `true` when this model was most recently served by a local/LAN endpoint.
    #[serde(default)]
    pub is_local: bool,
    /// Best-effort provider or endpoint host label (e.g. `"anthropic"`, `"127.0.0.1:8080"`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub provider: String,
    #[serde(default)]
    pub sessions: u64,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub last_chat_id: String,
    #[serde(default)]
    pub turns: u64,
    #[serde(default)]
    pub steps: u64,
    #[serde(default)]
    pub tool_calls: u64,
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub cached_tokens: u64,
    #[serde(default)]
    pub cache_write_tokens: u64,
    /// Part of the token totals above that came from requests billed at the model's
    /// long-context price tier (prompt above its threshold when recorded).
    #[serde(default, skip_serializing_if = "UsageTokens::is_zero")]
    pub long_context: UsageTokens,
    #[serde(default)]
    pub llm_ms: u64,
    /// External CLI harness that served this usage (e.g. `"Claude Code"`, `"Codex"`, or an ACP
    /// agent's name). Empty for Entropy's built-in engine and sub-agents.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub harness: String,
    /// Cost the harness itself reported (Claude Code `total_cost_usd`, ACP cost deltas).
    /// Authoritative for the tokens in [`Self::reported_usage`]; preferred over pricing estimates.
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub reported_cost_usd: f64,
    /// Part of the token totals above whose cost is covered by [`Self::reported_cost_usd`].
    #[serde(default, skip_serializing_if = "UsageTokens::is_zero")]
    pub reported_usage: UsageTokens,
    #[serde(default)]
    pub first_used_at: u64,
    #[serde(default)]
    pub last_used_at: u64,
}

impl ModelUsageRecord {
    pub fn total_tokens(&self) -> u64 {
        self.prompt_tokens.saturating_add(self.completion_tokens)
    }

    /// Summed token counts as [`UsageTokens`].
    pub fn usage_tokens(&self) -> UsageTokens {
        UsageTokens {
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            cached_tokens: self.cached_tokens,
            cache_write_tokens: self.cache_write_tokens,
        }
    }

    pub fn uncached_prompt_tokens(&self) -> u64 {
        self.prompt_tokens
            .saturating_sub(self.cached_tokens)
            .saturating_sub(self.cache_write_tokens)
    }

    pub fn cache_hit_ratio(&self) -> Option<f64> {
        if self.prompt_tokens > 0 && self.cached_tokens > 0 {
            Some((self.cached_tokens as f64 / self.prompt_tokens as f64).clamp(0.0, 1.0))
        } else {
            None
        }
    }

    /// Label for list rows: the model, suffixed with the harness that served it (if any).
    pub fn display_label(&self) -> String {
        if self.harness.is_empty() {
            self.model.clone()
        } else {
            format!("{} · {}", self.model, self.harness)
        }
    }

    pub fn avg_tokens_per_sec(&self) -> Option<f64> {
        if self.llm_ms > 0 && self.completion_tokens > 0 {
            Some(self.completion_tokens as f64 / (self.llm_ms as f64 / 1_000.0))
        } else {
            None
        }
    }
}

/// Incremental usage sample recorded at the end of a turn or sub-agent run.
#[derive(Debug, Clone, Default)]
pub struct UsageDelta {
    pub chat_id: String,
    pub model: String,
    pub endpoint_url: String,
    pub turns: u64,
    pub steps: u64,
    pub tool_calls: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
    pub cache_write_tokens: u64,
    /// Part of the token counts above from requests billed at the long-context tier.
    pub long_context: UsageTokens,
    pub llm_ms: u64,
}

impl UsageDelta {
    pub fn is_empty(&self) -> bool {
        self.prompt_tokens == 0 && self.completion_tokens == 0 && self.steps == 0
    }
}

/// Usage from one completed external CLI harness turn (Claude Code, Codex, ACP agents).
///
/// Kept apart from [`UsageDelta`] so harness rows get their own ledger entries (the same model
/// used through Claude Code and through the API are shown separately) and can carry the
/// harness-reported cost.
#[derive(Debug, Clone, Default)]
pub struct HarnessUsageDelta {
    pub usage: UsageDelta,
    /// Display label of the harness (`"Claude Code"`, `"Codex"`, ACP agent name).
    pub harness: String,
    /// Cost reported by the harness for this turn, when it reports one.
    pub reported_cost_usd: Option<f64>,
}

impl HarnessUsageDelta {
    /// `true` when the turn carried no token usage at all (nothing worth recording).
    pub fn is_empty(&self) -> bool {
        let u = &self.usage;
        u.prompt_tokens == 0
            && u.completion_tokens == 0
            && u.cached_tokens == 0
            && u.cache_write_tokens == 0
    }
}

fn is_zero_f64(v: &f64) -> bool {
    *v == 0.0
}

/// Ledger key for a harness row: distinct from the plain model key used by the built-in engine.
fn harness_ledger_key(model_key: &str, harness: &str) -> String {
    format!("{model_key} [{harness}]")
}

/// Days of per-day history kept in [`UsageLedger::daily`].
pub const DAILY_HISTORY_DAYS: u64 = 400;
/// Hours of per-hour history kept in [`UsageLedger::hourly`].
pub const HOURLY_HISTORY_HOURS: u64 = 48;

/// Where a usage row's tokens came from, for `/stats` breakdowns and stacked bars.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum UsageSource {
    /// Entropy's own engine against a cloud API endpoint.
    Api,
    /// An external CLI harness (Claude Code, Codex, ACP agents).
    Harness,
    /// Entropy's own engine against a local/LAN endpoint.
    Local,
}

impl ModelUsageRecord {
    /// Source bucket for this row: harness rows first, then local vs. API endpoints.
    pub fn source(&self) -> UsageSource {
        if !self.harness.is_empty() {
            UsageSource::Harness
        } else if self.is_local {
            UsageSource::Local
        } else {
            UsageSource::Api
        }
    }
}

/// Token usage within one time bucket (a UTC day or hour), split by [`UsageSource`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsageBucket {
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub turns: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub prompt_tokens: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub completion_tokens: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub cached_tokens: u64,
    /// Prompt + completion tokens served by cloud APIs through Entropy's engine.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub api_tokens: u64,
    /// Prompt + completion tokens served through external CLI harnesses.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub harness_tokens: u64,
    /// Prompt + completion tokens served by local/LAN endpoints.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub local_tokens: u64,
}

impl UsageBucket {
    /// Prompt + completion tokens across all sources.
    pub fn total_tokens(&self) -> u64 {
        self.prompt_tokens.saturating_add(self.completion_tokens)
    }

    fn add_delta(&mut self, delta: &UsageDelta, source: UsageSource) {
        let tokens = delta.prompt_tokens.saturating_add(delta.completion_tokens);
        self.turns = self.turns.saturating_add(delta.turns);
        self.prompt_tokens = self.prompt_tokens.saturating_add(delta.prompt_tokens);
        self.completion_tokens = self.completion_tokens.saturating_add(delta.completion_tokens);
        self.cached_tokens = self.cached_tokens.saturating_add(delta.cached_tokens);
        let slot = match source {
            UsageSource::Api => &mut self.api_tokens,
            UsageSource::Harness => &mut self.harness_tokens,
            UsageSource::Local => &mut self.local_tokens,
        };
        *slot = slot.saturating_add(tokens);
    }

    fn merge(&mut self, other: &UsageBucket) {
        self.turns = self.turns.saturating_add(other.turns);
        self.prompt_tokens = self.prompt_tokens.saturating_add(other.prompt_tokens);
        self.completion_tokens = self.completion_tokens.saturating_add(other.completion_tokens);
        self.cached_tokens = self.cached_tokens.saturating_add(other.cached_tokens);
        self.api_tokens = self.api_tokens.saturating_add(other.api_tokens);
        self.harness_tokens = self.harness_tokens.saturating_add(other.harness_tokens);
        self.local_tokens = self.local_tokens.saturating_add(other.local_tokens);
    }
}

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

/// UTC calendar date (`YYYY-MM-DD`) of a Unix timestamp; the key of [`UsageLedger::daily`].
pub fn utc_date_key(secs: u64) -> String {
    format_unix_utc(secs)[..10].to_string()
}

/// On-disk JSON ledger of cumulative per-model token usage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UsageLedger {
    #[serde(default = "default_ledger_version")]
    pub version: u32,
    #[serde(default)]
    pub backfilled: bool,
    #[serde(default)]
    pub models: BTreeMap<String, ModelUsageRecord>,
    /// Per-UTC-day usage (`YYYY-MM-DD` → bucket), pruned to [`DAILY_HISTORY_DAYS`]. Ledgers
    /// written before time buckets existed load with this empty and start accumulating.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub daily: BTreeMap<String, UsageBucket>,
    /// Per-hour usage keyed by the hour's index since the Unix epoch (`unix_secs / 3600`),
    /// pruned to the last [`HOURLY_HISTORY_HOURS`].
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub hourly: BTreeMap<u64, UsageBucket>,
    /// Earliest timestamp covered by the time buckets (0 = none yet). Lets `/stats` say when
    /// the history is shorter than the requested range.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub history_since: u64,
}

fn default_ledger_version() -> u32 {
    LEDGER_VERSION
}

impl Default for UsageLedger {
    fn default() -> Self {
        Self {
            version: LEDGER_VERSION,
            backfilled: false,
            models: BTreeMap::new(),
            daily: BTreeMap::new(),
            hourly: BTreeMap::new(),
            history_since: 0,
        }
    }
}

impl UsageLedger {
    /// Merges cumulative counters from `other` (e.g. a historical chat-store backfill) into `self`.
    pub fn merge_from(&mut self, other: &UsageLedger) {
        for (key, src) in &other.models {
            let entry = self
                .models
                .entry(key.clone())
                .or_insert_with(|| ModelUsageRecord {
                    model: src.model.clone(),
                    is_local: src.is_local,
                    provider: src.provider.clone(),
                    harness: src.harness.clone(),
                    first_used_at: src.first_used_at,
                    last_used_at: src.last_used_at,
                    ..Default::default()
                });
            entry.sessions = entry.sessions.saturating_add(src.sessions);
            entry.turns = entry.turns.saturating_add(src.turns);
            entry.steps = entry.steps.saturating_add(src.steps);
            entry.tool_calls = entry.tool_calls.saturating_add(src.tool_calls);
            entry.prompt_tokens = entry.prompt_tokens.saturating_add(src.prompt_tokens);
            entry.completion_tokens = entry
                .completion_tokens
                .saturating_add(src.completion_tokens);
            entry.cached_tokens = entry.cached_tokens.saturating_add(src.cached_tokens);
            entry.cache_write_tokens = entry
                .cache_write_tokens
                .saturating_add(src.cache_write_tokens);
            entry.long_context = entry.long_context.saturating_add(src.long_context);
            entry.llm_ms = entry.llm_ms.saturating_add(src.llm_ms);
            entry.reported_cost_usd += src.reported_cost_usd;
            entry.reported_usage = entry.reported_usage.saturating_add(src.reported_usage);
            if src.first_used_at > 0
                && (entry.first_used_at == 0 || src.first_used_at < entry.first_used_at)
            {
                entry.first_used_at = src.first_used_at;
            }
            if src.last_used_at > entry.last_used_at {
                entry.last_used_at = src.last_used_at;
            }
        }
        for (day, bucket) in &other.daily {
            self.daily.entry(day.clone()).or_default().merge(bucket);
        }
        for (hour, bucket) in &other.hourly {
            self.hourly.entry(*hour).or_default().merge(bucket);
        }
        if other.history_since > 0
            && (self.history_since == 0 || other.history_since < self.history_since)
        {
            self.history_since = other.history_since;
        }
        self.prune_history();
    }

    /// Adds `delta` to the day and hour buckets containing `ts`, then prunes old buckets.
    fn record_buckets(&mut self, delta: &UsageDelta, source: UsageSource, ts: u64) {
        if ts == 0 {
            return;
        }
        self.daily
            .entry(utc_date_key(ts))
            .or_default()
            .add_delta(delta, source);
        self.hourly
            .entry(ts / 3_600)
            .or_default()
            .add_delta(delta, source);
        if self.history_since == 0 || ts < self.history_since {
            self.history_since = ts;
        }
        self.prune_history();
    }

    /// Drops day buckets older than [`DAILY_HISTORY_DAYS`] and hour buckets older than
    /// [`HOURLY_HISTORY_HOURS`], measured from the newest bucket (so backfilling old chats never
    /// evicts recent history).
    fn prune_history(&mut self) {
        if let Some(&newest_hour) = self.hourly.keys().next_back() {
            let cutoff = newest_hour.saturating_sub(HOURLY_HISTORY_HOURS - 1);
            self.hourly = self.hourly.split_off(&cutoff);
        }
        let newest_day = self
            .hourly
            .keys()
            .next_back()
            .map(|h| utc_date_key(h * 3_600))
            .into_iter()
            .chain(self.daily.keys().next_back().cloned())
            .max();
        if let Some(newest_day) = newest_day
            && let Some(newest_secs) = parse_utc_date_key(&newest_day)
        {
            let cutoff_secs = newest_secs.saturating_sub((DAILY_HISTORY_DAYS - 1) * 86_400);
            self.daily = self.daily.split_off(&utc_date_key(cutoff_secs));
            // Pruned days are no longer covered by the history.
            if self.history_since > 0 && self.history_since < cutoff_secs {
                self.history_since = cutoff_secs;
            }
        }
    }

    /// Applies one completed turn or sub-agent usage delta to the ledger.
    pub fn record(&mut self, delta: &UsageDelta, now_unix: u64) {
        if delta.is_empty() {
            return;
        }
        let model_key = normalize_model_key(&delta.model);
        let is_local = !delta.endpoint_url.trim().is_empty() && is_local_url(&delta.endpoint_url);
        let provider = infer_provider_label(&delta.endpoint_url, is_local);
        let entry = self.entry_for(model_key.clone(), &model_key, "", is_local, &provider, now_unix);
        Self::apply(entry, delta, is_local, provider, now_unix);
        let source = if entry.is_local {
            UsageSource::Local
        } else {
            UsageSource::Api
        };
        self.record_buckets(delta, source, now_unix);
    }

    /// Applies one completed external harness turn. Harness turns have no HTTP endpoint, so the
    /// provider column shows the harness label, and a reported cost is kept alongside the tokens
    /// it covers.
    pub fn record_harness(&mut self, delta: &HarnessUsageDelta, now_unix: u64) {
        if delta.is_empty() {
            return;
        }
        let usage = &delta.usage;
        let model_key = normalize_model_key(&usage.model);
        let harness = match delta.harness.trim() {
            "" => "external harness".to_string(),
            h => h.to_string(),
        };
        let key = harness_ledger_key(&model_key, &harness);
        let entry = self.entry_for(key, &model_key, &harness, false, &harness, now_unix);
        if let Some(cost) = delta
            .reported_cost_usd
            .filter(|c| c.is_finite() && *c >= 0.0)
        {
            entry.reported_cost_usd += cost;
            entry.reported_usage = entry.reported_usage.saturating_add(UsageTokens {
                prompt_tokens: usage.prompt_tokens,
                completion_tokens: usage.completion_tokens,
                cached_tokens: usage.cached_tokens,
                cache_write_tokens: usage.cache_write_tokens,
            });
        }
        // Harness turns always count as one step so token-less-but-cached turns aren't dropped.
        let usage = UsageDelta {
            steps: usage.steps.max(1),
            ..usage.clone()
        };
        Self::apply(entry, &usage, false, harness, now_unix);
        self.record_buckets(&usage, UsageSource::Harness, now_unix);
    }

    fn entry_for(
        &mut self,
        key: String,
        model: &str,
        harness: &str,
        is_local: bool,
        provider: &str,
        now_unix: u64,
    ) -> &mut ModelUsageRecord {
        self.models.entry(key).or_insert_with(|| ModelUsageRecord {
            model: model.to_string(),
            is_local,
            provider: provider.to_string(),
            harness: harness.to_string(),
            first_used_at: now_unix,
            last_used_at: now_unix,
            ..Default::default()
        })
    }

    fn apply(
        entry: &mut ModelUsageRecord,
        delta: &UsageDelta,
        is_local: bool,
        provider: String,
        now_unix: u64,
    ) {
        if !delta.endpoint_url.trim().is_empty() {
            entry.is_local = is_local;
        }
        if !provider.is_empty() {
            entry.provider = provider;
        }
        if !delta.chat_id.is_empty() && entry.last_chat_id != delta.chat_id {
            entry.sessions = entry.sessions.saturating_add(1);
            entry.last_chat_id = delta.chat_id.clone();
        }
        entry.turns = entry.turns.saturating_add(delta.turns);
        entry.steps = entry.steps.saturating_add(delta.steps);
        entry.tool_calls = entry.tool_calls.saturating_add(delta.tool_calls);
        entry.prompt_tokens = entry.prompt_tokens.saturating_add(delta.prompt_tokens);
        entry.completion_tokens = entry
            .completion_tokens
            .saturating_add(delta.completion_tokens);
        entry.cached_tokens = entry.cached_tokens.saturating_add(delta.cached_tokens);
        entry.cache_write_tokens = entry
            .cache_write_tokens
            .saturating_add(delta.cache_write_tokens);
        entry.long_context = entry.long_context.saturating_add(delta.long_context);
        entry.llm_ms = entry.llm_ms.saturating_add(delta.llm_ms);
        if entry.first_used_at == 0 || (now_unix > 0 && now_unix < entry.first_used_at) {
            entry.first_used_at = now_unix;
        }
        if now_unix >= entry.last_used_at {
            entry.last_used_at = now_unix;
        }
    }
}

/// How a model's estimated USD cost was determined.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PricingSource {
    /// Explicit user-configured rate in `[model_pricing.<model>]` (local power/HW or cloud override).
    Custom,
    /// Built-in cloud API pricing table (`estimate_model_pricing`).
    BuiltInApi,
    /// No rate available (e.g. local model without an optional custom cost, or unknown cloud model).
    Unpriced,
    /// Cost reported by the external harness itself (Claude Code, ACP agents).
    Reported,
}

impl PricingSource {
    pub fn label(self) -> &'static str {
        match self {
            Self::Custom => "custom",
            Self::BuiltInApi => "built-in API",
            Self::Unpriced => "unpriced",
            Self::Reported => "reported",
        }
    }
}

/// Enriched per-model usage row ready for UI rendering and export.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelStatsView {
    pub record: ModelUsageRecord,
    pub pricing_source: PricingSource,
    pub pricing: Option<ModelPricing>,
    pub estimated_cost_usd: Option<f64>,
    pub token_share: f64,
}

/// Accumulated totals for one [`UsageSource`] in a [`UsageStatsSummary`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SourceTotals {
    pub models: usize,
    pub turns: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
    pub total_tokens: u64,
    /// Summed cost of this source's priced rows (an estimate for harnesses and local models).
    pub cost_usd: f64,
    /// Rows of this source with no rate and no reported cost.
    pub unpriced_models: usize,
}

impl SourceTotals {
    fn add(&mut self, rec: &ModelUsageRecord, cost: Option<f64>) {
        self.models += 1;
        self.turns = self.turns.saturating_add(rec.turns);
        self.prompt_tokens = self.prompt_tokens.saturating_add(rec.prompt_tokens);
        self.completion_tokens = self.completion_tokens.saturating_add(rec.completion_tokens);
        self.cached_tokens = self.cached_tokens.saturating_add(rec.cached_tokens);
        self.total_tokens = self.total_tokens.saturating_add(rec.total_tokens());
        match cost {
            Some(usd) => self.cost_usd += usd,
            None => self.unpriced_models += 1,
        }
    }
}

/// Time range of the `/stats` usage graph.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum UsageRange {
    /// Last 24 hours, one bucket per UTC hour.
    Day,
    /// Last 7 UTC days, one bucket per day.
    #[default]
    Week,
    /// Last 30 UTC days, one bucket per day.
    Month,
}

impl UsageRange {
    pub fn label(self) -> &'static str {
        match self {
            Self::Day => "Day",
            Self::Week => "Week",
            Self::Month => "Month",
        }
    }

    /// Short description for chart titles (`"last 24 hours"`).
    pub fn description(self) -> &'static str {
        match self {
            Self::Day => "last 24 hours",
            Self::Week => "last 7 days",
            Self::Month => "last 30 days",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Day => Self::Week,
            Self::Week => Self::Month,
            Self::Month => Self::Day,
        }
    }

    pub fn prev(self) -> Self {
        match self {
            Self::Day => Self::Month,
            Self::Week => Self::Day,
            Self::Month => Self::Week,
        }
    }
}

/// One bar of a [`UsageSeries`].
#[derive(Debug, Clone, PartialEq)]
pub struct UsageSeriesPoint {
    /// Axis label: `"HH"` (UTC hour) for [`UsageRange::Day`], `"MM-DD"` (UTC date) otherwise.
    pub label: String,
    pub bucket: UsageBucket,
}

/// Bucketed token usage over a [`UsageRange`], oldest first, ending at the current hour/day.
#[derive(Debug, Clone, PartialEq)]
pub struct UsageSeries {
    pub range: UsageRange,
    pub points: Vec<UsageSeriesPoint>,
    /// Unix timestamp where the range starts (start of its first bucket).
    pub range_start: u64,
    /// `true` when the recorded history begins after `range_start` (older usage isn't bucketed).
    pub history_truncated: bool,
}

impl UsageSeries {
    pub fn total_tokens(&self) -> u64 {
        self.points.iter().map(|p| p.bucket.total_tokens()).sum()
    }

    pub fn max_tokens(&self) -> u64 {
        self.points
            .iter()
            .map(|p| p.bucket.total_tokens())
            .max()
            .unwrap_or(0)
    }
}

/// Aggregated overview across all recorded models plus sorted per-model breakdowns.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct UsageStatsSummary {
    pub total_models: usize,
    pub total_turns: u64,
    pub total_steps: u64,
    pub total_tool_calls: u64,
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    pub total_cached_tokens: u64,
    pub total_cache_write_tokens: u64,
    pub total_tokens: u64,
    pub total_llm_ms: u64,
    /// API + local + harness-estimated cost.
    pub total_cost_usd: f64,
    /// Actual pay-per-token API spend through Entropy's engine (excludes harness estimates).
    pub api_cost_usd: f64,
    pub local_cost_usd: f64,
    /// Cost of external harness turns: reported by the harness (Claude Code) or priced from the
    /// table (Codex). Usually theoretical: subscription plans aren't billed per token.
    pub harness_estimated_cost_usd: f64,
    pub has_any_priced_model: bool,
    pub unpriced_local_models: usize,
    /// Unpriced API rows (harness rows are counted in [`Self::harness`] instead).
    pub unpriced_api_models: usize,
    /// Totals per source.
    pub api: SourceTotals,
    pub harness: SourceTotals,
    pub local: SourceTotals,
    pub models: Vec<ModelStatsView>,
    /// Per-UTC-day buckets copied from the ledger (see [`UsageLedger::daily`]).
    pub daily: BTreeMap<String, UsageBucket>,
    /// Per-hour buckets copied from the ledger (see [`UsageLedger::hourly`]).
    pub hourly: BTreeMap<u64, UsageBucket>,
    /// Earliest bucketed timestamp (0 = no history yet).
    pub history_since: u64,
}

impl UsageStatsSummary {
    /// Builds a complete summary from a [`UsageLedger`] and optional custom per-model pricing table.
    pub fn build(
        ledger: &UsageLedger,
        custom_pricing: &BTreeMap<String, CustomModelPricing>,
    ) -> Self {
        let mut summary = Self::default();
        let mut raw_records: Vec<ModelUsageRecord> = ledger
            .models
            .values()
            .filter(|r| r.total_tokens() > 0 || r.turns > 0 || r.steps > 0)
            .cloned()
            .collect();

        raw_records.sort_by(|a, b| {
            b.total_tokens()
                .cmp(&a.total_tokens())
                .then_with(|| b.last_used_at.cmp(&a.last_used_at))
                .then_with(|| a.model.cmp(&b.model))
        });

        for rec in &raw_records {
            summary.total_turns = summary.total_turns.saturating_add(rec.turns);
            summary.total_steps = summary.total_steps.saturating_add(rec.steps);
            summary.total_tool_calls = summary.total_tool_calls.saturating_add(rec.tool_calls);
            summary.total_prompt_tokens = summary
                .total_prompt_tokens
                .saturating_add(rec.prompt_tokens);
            summary.total_completion_tokens = summary
                .total_completion_tokens
                .saturating_add(rec.completion_tokens);
            summary.total_cached_tokens = summary
                .total_cached_tokens
                .saturating_add(rec.cached_tokens);
            summary.total_cache_write_tokens = summary
                .total_cache_write_tokens
                .saturating_add(rec.cache_write_tokens);
            summary.total_tokens = summary.total_tokens.saturating_add(rec.total_tokens());
            summary.total_llm_ms = summary.total_llm_ms.saturating_add(rec.llm_ms);
        }
        summary.total_models = raw_records.len();

        let denom = summary.total_tokens.max(1) as f64;
        for rec in raw_records {
            let (mut pricing_source, mut pricing) = resolve_model_pricing(&rec, custom_pricing);
            let estimated_cost_usd = if rec.reported_usage.is_zero() {
                pricing.map(|p| p.cost_usd_split(rec.usage_tokens(), rec.long_context))
            } else {
                // The harness-reported cost is authoritative for the tokens it covers; only
                // tokens from turns without a reported cost fall back to the pricing table.
                let rest = rec.usage_tokens().saturating_sub(rec.reported_usage);
                let rest_cost = if rest.is_zero() {
                    None
                } else {
                    pricing.map(|p| p.cost_usd_split(rest, UsageTokens::default()))
                };
                if rest_cost.is_none() {
                    pricing_source = PricingSource::Reported;
                    pricing = None;
                }
                Some(rec.reported_cost_usd + rest_cost.unwrap_or(0.0))
            };
            let source = rec.source();
            if let Some(usd) = estimated_cost_usd {
                summary.has_any_priced_model = true;
                summary.total_cost_usd += usd;
                match source {
                    UsageSource::Api => summary.api_cost_usd += usd,
                    UsageSource::Harness => summary.harness_estimated_cost_usd += usd,
                    UsageSource::Local => summary.local_cost_usd += usd,
                }
            } else {
                match source {
                    UsageSource::Api => summary.unpriced_api_models += 1,
                    UsageSource::Harness => {}
                    UsageSource::Local => summary.unpriced_local_models += 1,
                }
            }
            match source {
                UsageSource::Api => summary.api.add(&rec, estimated_cost_usd),
                UsageSource::Harness => summary.harness.add(&rec, estimated_cost_usd),
                UsageSource::Local => summary.local.add(&rec, estimated_cost_usd),
            }
            let token_share = if summary.total_tokens > 0 {
                rec.total_tokens() as f64 / denom
            } else {
                0.0
            };
            summary.models.push(ModelStatsView {
                record: rec,
                pricing_source,
                pricing,
                estimated_cost_usd,
                token_share,
            });
        }
        summary.daily = ledger.daily.clone();
        summary.hourly = ledger.hourly.clone();
        summary.history_since = ledger.history_since;

        summary
    }

    /// Totals for one source.
    pub fn source_totals(&self, source: UsageSource) -> &SourceTotals {
        match source {
            UsageSource::Api => &self.api,
            UsageSource::Harness => &self.harness,
            UsageSource::Local => &self.local,
        }
    }

    /// Buckets usage over `range` ending at `now_unix` (UTC hours for a day, UTC days otherwise).
    pub fn usage_series(&self, range: UsageRange, now_unix: u64) -> UsageSeries {
        let points: Vec<UsageSeriesPoint>;
        let range_start;
        match range {
            UsageRange::Day => {
                let now_hour = now_unix / 3_600;
                let first = now_hour.saturating_sub(23);
                range_start = first * 3_600;
                points = (first..=now_hour)
                    .map(|h| UsageSeriesPoint {
                        label: format_unix_utc(h * 3_600)[11..13].to_string(),
                        bucket: self.hourly.get(&h).copied().unwrap_or_default(),
                    })
                    .collect();
            }
            UsageRange::Week | UsageRange::Month => {
                let days = if range == UsageRange::Week { 7 } else { 30 };
                let today = now_unix / 86_400;
                let first = today.saturating_sub(days - 1);
                range_start = first * 86_400;
                points = (first..=today)
                    .map(|d| {
                        let key = utc_date_key(d * 86_400);
                        UsageSeriesPoint {
                            label: key[5..].to_string(),
                            bucket: self.daily.get(&key).copied().unwrap_or_default(),
                        }
                    })
                    .collect();
            }
        }
        UsageSeries {
            range,
            points,
            range_start,
            history_truncated: self.history_since == 0 || self.history_since > range_start,
        }
    }

    pub fn overall_cache_hit_ratio(&self) -> Option<f64> {
        if self.total_prompt_tokens > 0 && self.total_cached_tokens > 0 {
            Some(
                (self.total_cached_tokens as f64 / self.total_prompt_tokens as f64).clamp(0.0, 1.0),
            )
        } else {
            None
        }
    }
}

/// Resolves the effective pricing for a [`ModelUsageRecord`], preferring user-defined custom
/// rates (including for local models) before falling back to the built-in cloud API table.
pub fn resolve_model_pricing(
    rec: &ModelUsageRecord,
    custom_pricing: &BTreeMap<String, CustomModelPricing>,
) -> (PricingSource, Option<ModelPricing>) {
    if let Some(custom) = lookup_custom_pricing(custom_pricing, &rec.model) {
        return (PricingSource::Custom, Some(custom.to_model_pricing()));
    }
    if rec.model == LEGACY_UNKNOWN_MODEL {
        return (PricingSource::Unpriced, None);
    }
    if let Some(api) = estimate_model_pricing(&rec.model, rec.is_local) {
        return (PricingSource::BuiltInApi, Some(api));
    }
    (PricingSource::Unpriced, None)
}

/// Looks up a custom pricing entry by exact key or case-insensitive match.
pub fn lookup_custom_pricing(
    custom_pricing: &BTreeMap<String, CustomModelPricing>,
    model: &str,
) -> Option<CustomModelPricing> {
    if let Some(&exact) = custom_pricing.get(model) {
        return Some(exact);
    }
    let needle = model.trim();
    custom_pricing
        .iter()
        .find(|(k, _)| k.trim().eq_ignore_ascii_case(needle))
        .map(|(_, &v)| v)
}

/// Parses user input for setting/clearing an optional custom per-model rate in USD per 1M tokens.
///
/// Accepted formats:
/// - `""`, `"clear"`, `"none"`, `"off"`, `"reset"`, `"unset"` → `Ok(None)` (remove custom rate)
/// - `"0.08"`, `"0,08"` or `"$0.08"` → flat `$0.08` per 1M input & output tokens
/// - `"0.05 / 0.20"`, `"0.05 0.20"`, `"$0.05, $0.20"`, `"0,05 / 0,20"` → `$0.05` input, `$0.20` output per 1M
///
/// Both `.` and `,` are accepted as the decimal mark (rates are capped well below any need for
/// thousands separators). A `,` acts as the input/output separator only when followed by
/// whitespace (`"0,05, 0,20"`) or when the token already uses `.` decimals (`"0.05,0.20"`).
pub fn parse_custom_pricing_input(raw: &str) -> Result<Option<CustomModelPricing>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || matches!(
            trimmed.to_ascii_lowercase().as_str(),
            "clear" | "none" | "off" | "reset" | "unset" | "delete" | "remove"
        )
    {
        return Ok(None);
    }
    let usage_err = || -> String {
        "Enter `<flat>` or `<input> <output>` in USD per 1M tokens (e.g. `0.05` or `0.05 / 0.20`; `,` also works as the decimal mark), or empty to clear."
            .into()
    };
    let mut parts: Vec<String> = Vec::new();
    for token in trimmed.split(|c: char| c.is_whitespace() || c == '/' || c == ';') {
        // A trailing comma (`"$0.05, $0.20"`) separates rates rather than marking a decimal.
        let token = token.trim().trim_end_matches(',');
        if token.is_empty() {
            continue;
        }
        let commas = token.matches(',').count();
        let has_dot = token.contains('.');
        if commas == 0 {
            parts.push(token.to_string());
        } else if commas == 1 && !has_dot {
            // Decimal comma: `0,05` → `0.05`.
            parts.push(token.replace(',', "."));
        } else if has_dot {
            // `.` already marks decimals, so commas separate rates: `0.05,0.20`.
            parts.extend(token.split(',').filter(|p| !p.is_empty()).map(str::to_string));
        } else {
            return Err(format!(
                "Ambiguous rate `{token}`: separate input and output with ` / ` (e.g. `0,05 / 0,20`)."
            ));
        }
    }
    let parts: Vec<&str> = parts
        .iter()
        .map(|s| s.trim_start_matches('$'))
        .filter(|s| !s.is_empty())
        .collect();
    if parts.is_empty() || parts.len() > 2 {
        return Err(usage_err());
    }
    let parse_rate = |s: &str| -> Result<f64, String> {
        let v: f64 = s
            .parse()
            .map_err(|_| format!("Invalid dollar rate `{s}` (expected a number like `0.05` or `0,05`)."))?;
        if !v.is_finite() || v < 0.0 || v > 10_000.0 {
            return Err(format!(
                "Rate `{s}` out of range (expected `0.0` .. `10000.0` USD per 1M tokens)."
            ));
        }
        Ok(v)
    };
    let input_per_mtok = parse_rate(parts[0])?;
    let output_per_mtok = if parts.len() == 2 {
        parse_rate(parts[1])?
    } else {
        input_per_mtok
    };
    Ok(Some(CustomModelPricing {
        input_per_mtok,
        output_per_mtok,
        cache_read_per_mtok: None,
        cache_write_per_mtok: None,
        long_context: None,
    }))
}

/// Output format for `/stats` exports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatsExportFormat {
    Csv,
    Json,
}

impl StatsExportFormat {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "csv" => Some(Self::Csv),
            "json" => Some(Self::Json),
            _ => None,
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            Self::Csv => "csv",
            Self::Json => "json",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Csv => "CSV",
            Self::Json => "JSON",
        }
    }
}

/// Formats a [`UsageStatsSummary`] as RFC-4180 CSV with one header row and one row per model.
pub fn format_stats_csv(summary: &UsageStatsSummary) -> String {
    let mut out = String::from(
        "model,endpoint_type,provider,sessions,turns,steps,tool_calls,prompt_tokens,uncached_prompt_tokens,cached_tokens,cache_write_tokens,completion_tokens,total_tokens,llm_ms,avg_tok_per_sec,pricing_source,input_per_mtok_usd,output_per_mtok_usd,estimated_cost_usd,first_used_utc,last_used_utc,harness\n",
    );
    for m in &summary.models {
        let r = &m.record;
        let endpoint_type = if r.is_local { "local" } else { "api" };
        let avg_tps = r
            .avg_tokens_per_sec()
            .map(|v| format!("{v:.2}"))
            .unwrap_or_default();
        let in_rate = m
            .pricing
            .map(|p| format!("{:.6}", p.input_per_mtok))
            .unwrap_or_default();
        let out_rate = m
            .pricing
            .map(|p| format!("{:.6}", p.output_per_mtok))
            .unwrap_or_default();
        let cost = m
            .estimated_cost_usd
            .map(|v| format!("{v:.6}"))
            .unwrap_or_default();
        let first_utc = if r.first_used_at > 0 {
            format_unix_utc(r.first_used_at)
        } else {
            String::new()
        };
        let last_utc = if r.last_used_at > 0 {
            format_unix_utc(r.last_used_at)
        } else {
            String::new()
        };
        let row = [
            csv_escape(&r.model),
            endpoint_type.to_string(),
            csv_escape(&r.provider),
            r.sessions.to_string(),
            r.turns.to_string(),
            r.steps.to_string(),
            r.tool_calls.to_string(),
            r.prompt_tokens.to_string(),
            r.uncached_prompt_tokens().to_string(),
            r.cached_tokens.to_string(),
            r.cache_write_tokens.to_string(),
            r.completion_tokens.to_string(),
            r.total_tokens().to_string(),
            r.llm_ms.to_string(),
            avg_tps,
            m.pricing_source.label().to_string(),
            in_rate,
            out_rate,
            cost,
            first_utc,
            last_utc,
            csv_escape(&r.harness),
        ];
        out.push_str(&row.join(","));
        out.push('\n');
    }
    out
}

/// Formats a [`UsageStatsSummary`] as pretty-printed JSON including totals and per-model breakdowns.
pub fn format_stats_json(summary: &UsageStatsSummary) -> anyhow::Result<String> {
    let now = now_unix_secs();
    let models: Vec<serde_json::Value> = summary
        .models
        .iter()
        .map(|m| {
            let r = &m.record;
            json!({
                "model": r.model,
                "endpoint_type": if r.is_local { "local" } else { "api" },
                "provider": r.provider,
                "harness": (!r.harness.is_empty()).then_some(&r.harness),
                "sessions": r.sessions,
                "turns": r.turns,
                "steps": r.steps,
                "tool_calls": r.tool_calls,
                "prompt_tokens": r.prompt_tokens,
                "uncached_prompt_tokens": r.uncached_prompt_tokens(),
                "cached_tokens": r.cached_tokens,
                "cache_write_tokens": r.cache_write_tokens,
                "completion_tokens": r.completion_tokens,
                "total_tokens": r.total_tokens(),
                "token_share": m.token_share,
                "llm_ms": r.llm_ms,
                "avg_tok_per_sec": r.avg_tokens_per_sec(),
                "cache_hit_ratio": r.cache_hit_ratio(),
                "pricing_source": m.pricing_source,
                "pricing": m.pricing.map(|p| json!({
                    "input_per_mtok_usd": p.input_per_mtok,
                    "output_per_mtok_usd": p.output_per_mtok,
                    "cache_read_per_mtok_usd": p.cache_read_per_mtok,
                    "cache_write_per_mtok_usd": p.cache_write_per_mtok,
                    "long_context": p.long_context.map(|t| json!({
                        "above_tokens": t.above_tokens,
                        "input_per_mtok_usd": t.input_per_mtok,
                        "output_per_mtok_usd": t.output_per_mtok,
                        "cache_read_per_mtok_usd": t.cache_read_per_mtok,
                        "cache_write_per_mtok_usd": t.cache_write_per_mtok,
                    })),
                })),
                "long_context_tokens": (!r.long_context.is_zero()).then(|| json!({
                    "prompt_tokens": r.long_context.prompt_tokens,
                    "completion_tokens": r.long_context.completion_tokens,
                    "cached_tokens": r.long_context.cached_tokens,
                    "cache_write_tokens": r.long_context.cache_write_tokens,
                })),
                "estimated_cost_usd": m.estimated_cost_usd,
                "reported_cost_usd": (!r.reported_usage.is_zero()).then_some(r.reported_cost_usd),
                "first_used_utc": (r.first_used_at > 0).then(|| format_unix_utc(r.first_used_at)),
                "last_used_utc": (r.last_used_at > 0).then(|| format_unix_utc(r.last_used_at)),
            })
        })
        .collect();
    let payload = json!({
        "exported_at_utc": format_unix_utc(now),
        "totals": {
            "models": summary.total_models,
            "turns": summary.total_turns,
            "steps": summary.total_steps,
            "tool_calls": summary.total_tool_calls,
            "prompt_tokens": summary.total_prompt_tokens,
            "completion_tokens": summary.total_completion_tokens,
            "cached_tokens": summary.total_cached_tokens,
            "cache_write_tokens": summary.total_cache_write_tokens,
            "total_tokens": summary.total_tokens,
            "llm_ms": summary.total_llm_ms,
            "cache_hit_ratio": summary.overall_cache_hit_ratio(),
            "estimated_cost_usd": summary.has_any_priced_model.then_some(summary.total_cost_usd),
            "api_cost_usd": summary.api_cost_usd,
            "local_cost_usd": summary.local_cost_usd,
            "harness_estimated_cost_usd": summary.harness_estimated_cost_usd,
            "by_source": {
                "api": source_totals_json(&summary.api),
                "harness": source_totals_json(&summary.harness),
                "local": source_totals_json(&summary.local),
            },
        },
        "models": models,
        "daily_utc": summary.daily,
    });
    Ok(serde_json::to_string_pretty(&payload)?)
}

fn source_totals_json(t: &SourceTotals) -> serde_json::Value {
    json!({
        "models": t.models,
        "turns": t.turns,
        "prompt_tokens": t.prompt_tokens,
        "completion_tokens": t.completion_tokens,
        "cached_tokens": t.cached_tokens,
        "total_tokens": t.total_tokens,
        "cost_usd": t.cost_usd,
    })
}

/// Writes exported stats to `dest` (creating parent directories if needed).
pub fn write_stats_export(
    summary: &UsageStatsSummary,
    format: StatsExportFormat,
    dest: &Path,
) -> anyhow::Result<()> {
    let body = match format {
        StatsExportFormat::Csv => format_stats_csv(summary),
        StatsExportFormat::Json => format_stats_json(summary)?,
    };
    if let Some(parent) = dest.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating export directory {}", parent.display()))?;
    }
    std::fs::write(dest, body).with_context(|| format!("writing {}", dest.display()))?;
    Ok(())
}

/// Atomic filesystem store for [`UsageLedger`] located at `<chats_dir>/usage_stats.json`.
#[derive(Debug, Clone)]
pub struct UsageStore {
    path: PathBuf,
}

impl UsageStore {
    pub fn at(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn for_chat_store(store: &ChatStore) -> Self {
        Self::at(store.root().join("usage_stats.json"))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Loads the existing ledger, returning an empty ledger when the file does not yet exist.
    pub fn load(&self) -> anyhow::Result<UsageLedger> {
        let gate = usage_write_gate(&self.path);
        let _guard = gate.lock().unwrap_or_else(|e| e.into_inner());
        let _flock = self.acquire_file_lock();
        self.load_unlocked()
    }

    /// Loads the ledger, performing a one-time best-effort backfill from existing chats in `store`
    /// if `usage_stats.json` does not yet exist (or has not yet been backfilled). Never overwrites
    /// an existing unreadable/corrupt ledger file and never writes without holding the file lock.
    pub fn load_or_backfill(&self, store: &ChatStore) -> UsageLedger {
        let gate = usage_write_gate(&self.path);
        let _guard = gate.lock().unwrap_or_else(|e| e.into_inner());
        let flock = self.acquire_file_lock();
        if self.path.exists() {
            match self.load_unlocked() {
                Ok(mut ledger) => {
                    if !ledger.backfilled {
                        let cutoff = ledger
                            .models
                            .values()
                            .filter(|m| m.first_used_at > 0)
                            .map(|m| m.first_used_at)
                            .min();
                        let hist = backfill_from_chat_store(store, cutoff);
                        if !hist.models.is_empty() {
                            ledger.merge_from(&hist);
                        }
                        ledger.backfilled = true;
                        if flock.is_ok() {
                            let _ = self.save_unlocked(&ledger);
                        }
                    }
                    return ledger;
                }
                Err(err) => {
                    tracing::warn!(
                        path = %self.path.display(),
                        error = %err,
                        "usage_stats ledger unreadable/corrupt; refusing to overwrite existing file"
                    );
                    return UsageLedger::default();
                }
            }
        }
        let mut backfilled = backfill_from_chat_store(store, None);
        backfilled.backfilled = true;
        if flock.is_ok() && !backfilled.models.is_empty() {
            let _ = self.save_unlocked(&backfilled);
        }
        backfilled
    }

    /// Atomically loads, applies `delta`, and saves the updated ledger.
    pub fn record(&self, delta: &UsageDelta) -> anyhow::Result<()> {
        if delta.is_empty() {
            return Ok(());
        }
        self.update(|ledger| ledger.record(delta, now_unix_secs()))
    }

    /// Atomically loads, applies one external harness turn, and saves the updated ledger.
    pub fn record_harness(&self, delta: &HarnessUsageDelta) -> anyhow::Result<()> {
        if delta.is_empty() {
            return Ok(());
        }
        self.update(|ledger| ledger.record_harness(delta, now_unix_secs()))
    }

    /// Async wrapper around [`Self::record_harness`] (file I/O runs on the blocking pool).
    pub async fn record_harness_async(&self, delta: HarnessUsageDelta) -> anyhow::Result<()> {
        if delta.is_empty() {
            return Ok(());
        }
        let store = self.clone();
        tokio::task::spawn_blocking(move || store.record_harness(&delta))
            .await
            .context("usage stats record task panicked")?
    }

    fn update(&self, apply: impl FnOnce(&mut UsageLedger)) -> anyhow::Result<()> {
        let gate = usage_write_gate(&self.path);
        let _guard = gate.lock().unwrap_or_else(|e| e.into_inner());
        let _flock = self.acquire_file_lock()?;
        let mut ledger = self.load_unlocked()?;
        apply(&mut ledger);
        self.save_unlocked(&ledger)
    }

    /// Async wrapper around [`Self::record`] that offloads file locking, JSON I/O, and `fsync`
    /// onto Tokio's blocking pool so async worker threads are never stalled.
    pub async fn record_async(&self, delta: UsageDelta) -> anyhow::Result<()> {
        if delta.is_empty() {
            return Ok(());
        }
        let store = self.clone();
        tokio::task::spawn_blocking(move || store.record(&delta))
            .await
            .context("usage stats record task panicked")?
    }

    fn acquire_file_lock(&self) -> anyhow::Result<std::fs::File> {
        if let Some(parent) = self.path.parent()
            && !parent.as_os_str().is_empty()
        {
            crate::fs_util::create_private_dir_all(parent)?;
        }
        let lock_path = self.path.with_extension("lock");
        let mut opts = std::fs::OpenOptions::new();
        opts.create(true).read(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.mode(0o600);
        }
        let file = opts
            .open(&lock_path)
            .with_context(|| format!("opening {}", lock_path.display()))?;
        crate::fs_util::lock_file_exclusive_with_timeout(
            &file,
            std::time::Duration::from_secs(5),
            std::time::Duration::from_millis(10),
        )
        .with_context(|| format!("locking {}", lock_path.display()))?;
        Ok(file)
    }

    fn load_unlocked(&self) -> anyhow::Result<UsageLedger> {
        let raw = match std::fs::read_to_string(&self.path) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(UsageLedger::default());
            }
            Err(e) => {
                return Err(e).with_context(|| format!("reading {}", self.path.display()));
            }
        };
        let ledger: UsageLedger = serde_json::from_str(&raw)
            .with_context(|| format!("parsing {}", self.path.display()))?;
        Ok(ledger)
    }

    fn save_unlocked(&self, ledger: &UsageLedger) -> anyhow::Result<()> {
        let payload = serde_json::to_string_pretty(ledger)?;
        crate::fs_util::atomic_write_private(&self.path, payload.as_bytes())
            .with_context(|| format!("writing {}", self.path.display()))?;
        Ok(())
    }
}

fn usage_write_gate(path: &Path) -> Arc<Mutex<()>> {
    static GATES: OnceLock<Mutex<HashMap<PathBuf, Arc<Mutex<()>>>>> = OnceLock::new();
    let map_mutex = GATES.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = map_mutex.lock().unwrap_or_else(|e| e.into_inner());
    Arc::clone(
        map.entry(path.to_path_buf())
            .or_insert_with(|| Arc::new(Mutex::new(()))),
    )
}

/// Scans persisted chat JSON files once to seed initial stats for users upgrading from earlier
/// versions before `usage_stats.json` existed. When `before_unix` is `Some(cutoff)`, skips chats
/// updated at or after `cutoff` so post-upgrade turns already recorded in the ledger are never
/// double-counted.
fn backfill_from_chat_store(store: &ChatStore, before_unix: Option<u64>) -> UsageLedger {
    #[derive(Deserialize)]
    struct MinimalChatUsage {
        #[serde(default)]
        id: String,
        #[serde(default)]
        created: u64,
        #[serde(default)]
        updated: u64,
        #[serde(default)]
        subagent: Option<crate::chat::SubagentMeta>,
        #[serde(default)]
        external_session: Option<crate::chat::ExternalSessionMeta>,
        #[serde(default)]
        session_prompt_tokens: u64,
        #[serde(default)]
        session_completion_tokens: u64,
        #[serde(default)]
        session_cost_usd: f64,
    }

    let mut ledger = UsageLedger::default();
    let Ok(project_dirs) = std::fs::read_dir(store.root()) else {
        return ledger;
    };
    for proj in project_dirs.flatten() {
        let proj_path = proj.path();
        if !proj_path.is_dir() {
            continue;
        }
        let Ok(files) = std::fs::read_dir(&proj_path) else {
            continue;
        };
        for file in files.flatten() {
            let path = file.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            // Skip multi-MB `<id>.checkpoints.json` sidecar files instead of reading them into RAM.
            if path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".checkpoints.json"))
            {
                continue;
            }
            let Ok(raw) = std::fs::read_to_string(&path) else {
                continue;
            };
            let Ok(chat) = serde_json::from_str::<MinimalChatUsage>(&raw) else {
                continue;
            };
            let ts = if chat.updated > 0 {
                chat.updated
            } else {
                chat.created
            };
            if let Some(cutoff) = before_unix
                && ts >= cutoff
            {
                continue;
            }
            if let Some(sub) = chat.subagent {
                let pt = sub.prompt_tokens.unwrap_or(0);
                let ct = sub.completion_tokens.unwrap_or(0);
                if pt > 0 || ct > 0 {
                    let model = if sub.model.trim().is_empty() {
                        LEGACY_UNKNOWN_MODEL.to_string()
                    } else {
                        sub.model
                    };
                    let is_local = estimate_model_pricing(&model, false).is_none();
                    let delta = UsageDelta {
                        chat_id: chat.id,
                        model,
                        endpoint_url: if is_local {
                            "http://127.0.0.1/v1".into()
                        } else {
                            String::new()
                        },
                        turns: 1,
                        steps: 1,
                        tool_calls: 0,
                        prompt_tokens: pt,
                        completion_tokens: ct,
                        cached_tokens: 0,
                        cache_write_tokens: 0,
                        long_context: Default::default(),
                        llm_ms: sub.elapsed_ms.unwrap_or(0),
                    };
                    ledger.record(&delta, ts);
                }
            } else if let Some(ext) = chat.external_session.filter(|_| {
                chat.session_prompt_tokens > 0 || chat.session_completion_tokens > 0
            }) {
                // External harness chat: attribute to the harness instead of guessing local/API
                // from the cost (Codex never reports one, which used to read as "local").
                let delta = HarnessUsageDelta {
                    usage: UsageDelta {
                        chat_id: chat.id,
                        model: LEGACY_UNKNOWN_MODEL.to_string(),
                        turns: 1,
                        steps: 1,
                        prompt_tokens: chat.session_prompt_tokens,
                        completion_tokens: chat.session_completion_tokens,
                        ..Default::default()
                    },
                    harness: harness_label(ext.kind, ext.provider.as_deref()),
                    reported_cost_usd: (chat.session_cost_usd > 0.0)
                        .then_some(chat.session_cost_usd),
                };
                ledger.record_harness(&delta, ts);
            } else if chat.session_prompt_tokens > 0 || chat.session_completion_tokens > 0 {
                let delta = UsageDelta {
                    chat_id: chat.id,
                    model: LEGACY_UNKNOWN_MODEL.to_string(),
                    endpoint_url: if chat.session_cost_usd > 0.0 {
                        String::new()
                    } else {
                        "http://127.0.0.1/v1".into()
                    },
                    turns: 1,
                    steps: 1,
                    tool_calls: 0,
                    prompt_tokens: chat.session_prompt_tokens,
                    completion_tokens: chat.session_completion_tokens,
                    cached_tokens: 0,
                    cache_write_tokens: 0,
                    long_context: Default::default(),
                    llm_ms: 0,
                };
                ledger.record(&delta, ts);
            }
        }
    }
    ledger
}

/// Display label for an external harness in `/stats` (`"Claude Code"`, `"Codex"`, or the ACP
/// agent's name when known).
pub fn harness_label(kind: ExternalHarnessKind, acp_agent: Option<&str>) -> String {
    match kind {
        ExternalHarnessKind::ClaudeCode => "Claude Code".to_string(),
        ExternalHarnessKind::Codex => "Codex".to_string(),
        ExternalHarnessKind::Acp => acp_agent
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or_else(|| "ACP agent".to_string(), str::to_string),
    }
}

fn normalize_model_key(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        "(unknown)".to_string()
    } else {
        trimmed.to_string()
    }
}

fn infer_provider_label(endpoint_url: &str, is_local: bool) -> String {
    let trimmed = endpoint_url.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let after_scheme = trimmed
        .split_once("://")
        .map(|(_, rest)| rest)
        .unwrap_or(trimmed);
    let authority = after_scheme.split(['/', '?']).next().unwrap_or("");
    let host_port = authority.rsplit('@').next().unwrap_or(authority);
    let lower = host_port.to_ascii_lowercase();
    // Match `x.ai` on a domain boundary: a bare substring would also match `helix.ai`, `minimax.ai`.
    let host = lower.split(':').next().unwrap_or("");
    let is_xai = host == "x.ai" || host.ends_with(".x.ai");
    if lower.contains("anthropic.com") {
        "anthropic".into()
    } else if lower.contains("openai.com") {
        "openai".into()
    } else if lower.contains("openrouter.ai") {
        "openrouter".into()
    } else if lower.contains("generativelanguage.googleapis.com") {
        "gemini".into()
    } else if lower.contains("deepseek.com") {
        "deepseek".into()
    } else if lower.contains("groq.com") {
        "groq".into()
    } else if is_xai {
        "xai".into()
    } else if lower.contains("mistral.ai") {
        "mistral".into()
    } else if lower.contains("together.xyz") {
        "together".into()
    } else if lower.contains("fireworks.ai") {
        "fireworks".into()
    } else if is_local {
        format!("local ({host_port})")
    } else {
        host_port.to_string()
    }
}

fn csv_escape(field: &str) -> String {
    if field.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", field.replace('"', "\"\""))
    } else {
        field.to_string()
    }
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Parses a `YYYY-MM-DD` UTC date key back to the Unix timestamp of its midnight.
fn parse_utc_date_key(key: &str) -> Option<u64> {
    let mut parts = key.splitn(3, '-');
    let y: i64 = parts.next()?.parse().ok()?;
    let m: i64 = parts.next()?.parse().ok()?;
    let d: i64 = parts.next()?.parse().ok()?;
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    // Inverse of the civil-from-days conversion in `format_unix_utc`.
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let mp = if m > 2 { m - 3 } else { m + 9 };
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    u64::try_from(days).ok().map(|d| d * 86_400)
}

/// Formats a Unix timestamp (seconds since 1970-01-01 UTC) as ISO-8601 `YYYY-MM-DDTHH:MM:SSZ`.
pub fn format_unix_utc(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{second:02}Z")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infer_provider_label_matches_xai_only_on_domain_boundary() {
        assert_eq!(infer_provider_label("https://api.x.ai/v1", false), "xai");
        assert_eq!(infer_provider_label("https://x.ai:443/v1", false), "xai");
        assert_ne!(infer_provider_label("https://api.helix.ai/v1", false), "xai");
        assert_ne!(infer_provider_label("https://api.minimax.ai/v1", false), "xai");
    }

    #[test]
    fn usage_store_persists_aggregates_and_computes_api_and_local_custom_costs() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-usage-stats-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let chat_store = ChatStore::at(&dir);
        let store = UsageStore::for_chat_store(&chat_store);

        store
            .record(&UsageDelta {
                chat_id: "c1".into(),
                model: "claude-sonnet-4-5".into(),
                endpoint_url: "https://api.anthropic.com/v1/messages".into(),
                turns: 1,
                steps: 3,
                tool_calls: 2,
                prompt_tokens: 100_000,
                completion_tokens: 10_000,
                cached_tokens: 60_000,
                cache_write_tokens: 10_000,
                long_context: Default::default(),
                llm_ms: 4_000,
            })
            .unwrap();
        store
            .record(&UsageDelta {
                chat_id: "c1".into(),
                model: "qwen3-coder:30b".into(),
                endpoint_url: "http://127.0.0.1:8080/v1/chat/completions".into(),
                turns: 2,
                steps: 5,
                tool_calls: 4,
                prompt_tokens: 500_000,
                completion_tokens: 50_000,
                cached_tokens: 0,
                cache_write_tokens: 0,
                long_context: Default::default(),
                llm_ms: 10_000,
            })
            .unwrap();

        let ledger = store.load().unwrap();
        assert_eq!(ledger.models.len(), 2);

        // Without custom pricing: local model is unpriced, API model uses built-in table.
        let summary_default = UsageStatsSummary::build(&ledger, &BTreeMap::new());
        assert_eq!(summary_default.total_models, 2);
        assert_eq!(summary_default.total_tokens, 660_000);
        assert_eq!(summary_default.models[0].record.model, "qwen3-coder:30b");
        assert_eq!(summary_default.models[0].pricing_source, PricingSource::Unpriced);
        assert!(summary_default.models[0].estimated_cost_usd.is_none());
        assert_eq!(summary_default.unpriced_local_models, 1);
        assert_eq!(summary_default.models[1].pricing_source, PricingSource::BuiltInApi);
        assert!(summary_default.models[1].estimated_cost_usd.unwrap() > 0.0);
        assert_eq!(summary_default.local_cost_usd, 0.0);

        // With optional local custom cost (e.g. power usage estimate: $0.05 in / $0.20 out per 1M).
        let mut custom = BTreeMap::new();
        custom.insert(
            "qwen3-coder:30b".into(),
            CustomModelPricing {
                input_per_mtok: 0.05,
                output_per_mtok: 0.20,
                cache_read_per_mtok: None,
                cache_write_per_mtok: None,
                long_context: None,
            },
        );
        let summary_custom = UsageStatsSummary::build(&ledger, &custom);
        assert_eq!(summary_custom.unpriced_local_models, 0);
        assert_eq!(summary_custom.models[0].pricing_source, PricingSource::Custom);
        // 500k * 0.05 / 1M + 50k * 0.20 / 1M = 0.025 + 0.010 = $0.035
        assert!((summary_custom.local_cost_usd - 0.035).abs() < 1e-9);
        assert!((summary_custom.total_cost_usd - (summary_custom.api_cost_usd + 0.035)).abs() < 1e-9);

        // CSV and JSON exports serialize cleanly.
        let csv = format_stats_csv(&summary_custom);
        assert!(csv.starts_with("model,endpoint_type,provider,"));
        assert!(csv.contains("qwen3-coder:30b,local,"));
        assert!(csv.contains("claude-sonnet-4-5,api,anthropic,"));

        let json_str = format_stats_json(&summary_custom).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&json_str).unwrap();
        assert_eq!(parsed["totals"]["total_tokens"], 660_000);
        assert_eq!(parsed["models"].as_array().unwrap().len(), 2);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_custom_pricing_inputs_and_escapes_csv_fields() {
        assert_eq!(parse_custom_pricing_input("").unwrap(), None);
        assert_eq!(parse_custom_pricing_input("clear").unwrap(), None);
        let flat = parse_custom_pricing_input("$0.12").unwrap().unwrap();
        assert_eq!(flat.input_per_mtok, 0.12);
        assert_eq!(flat.output_per_mtok, 0.12);
        let pair = parse_custom_pricing_input("0.05 / 0.25").unwrap().unwrap();
        assert_eq!(pair.input_per_mtok, 0.05);
        assert_eq!(pair.output_per_mtok, 0.25);
        assert!(parse_custom_pricing_input("-1.0").is_err());
        assert!(parse_custom_pricing_input("1 2 3").is_err());

        // Decimal commas are accepted alongside decimal points.
        let comma_flat = parse_custom_pricing_input("0,05").unwrap().unwrap();
        assert_eq!((comma_flat.input_per_mtok, comma_flat.output_per_mtok), (0.05, 0.05));
        for input in ["0,05 / 0,25", "0,05 0,25", "$0,05, $0,25", "0.05,0.25", "$0.05, $0.25", "0,05;0,25"] {
            let p = parse_custom_pricing_input(input).unwrap().unwrap();
            assert_eq!((p.input_per_mtok, p.output_per_mtok), (0.05, 0.25), "{input}");
        }
        assert!(parse_custom_pricing_input("0,05,0,25").is_err());

        assert_eq!(csv_escape("simple"), "simple");
        assert_eq!(csv_escape("a,b\"c"), "\"a,b\"\"c\"");
    }

    #[test]
    fn usage_store_record_does_not_wipe_corrupt_ledger() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-usage-corrupt-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("usage_stats.json");
        std::fs::write(&path, "{not valid json").unwrap();
        let store = UsageStore::at(path.clone());
        let res = store.record(&UsageDelta {
            chat_id: "c1".into(),
            model: "qwen".into(),
            endpoint_url: "http://127.0.0.1:8080/v1".into(),
            turns: 1,
            steps: 1,
            tool_calls: 0,
            prompt_tokens: 100,
            completion_tokens: 20,
            cached_tokens: 0,
            cache_write_tokens: 0,
            long_context: Default::default(),
            llm_ms: 100,
        });
        assert!(res.is_err(), "corrupt ledger must return Err instead of wiping");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{not valid json");

        // `load_or_backfill` must likewise refuse to overwrite a corrupt ledger file.
        let chat_store = ChatStore::at(dir.join("chats"));
        let _loaded = store.load_or_backfill(&chat_store);
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "{not valid json",
            "load_or_backfill must not overwrite corrupt ledger"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ledger_bills_only_long_context_requests_at_the_tier() {
        let mut ledger = UsageLedger::default();
        let delta = |prompt: u64, long: bool| UsageDelta {
            chat_id: "c".into(),
            model: "gemini-3.1-pro-preview".into(),
            endpoint_url: "https://generativelanguage.googleapis.com/v1beta".into(),
            turns: 1,
            steps: 1,
            prompt_tokens: prompt,
            completion_tokens: 10_000,
            long_context: if long {
                UsageTokens { prompt_tokens: prompt, completion_tokens: 10_000, ..Default::default() }
            } else {
                UsageTokens::default()
            },
            ..Default::default()
        };
        // Three ordinary 100k requests and one 250k request.
        for _ in 0..3 {
            ledger.record(&delta(100_000, false), 1);
        }
        ledger.record(&delta(250_000, true), 2);
        let rec = ledger.models.values().next().unwrap();
        assert_eq!(rec.long_context.prompt_tokens, 250_000);

        // Round-trips through JSON; older ledgers without the field load as zero.
        let json = serde_json::to_string(&ledger).unwrap();
        let back: UsageLedger = serde_json::from_str(&json).unwrap();
        assert_eq!(back, ledger);
        let old: ModelUsageRecord = serde_json::from_str(r#"{"model":"m","prompt_tokens":5}"#).unwrap();
        assert!(old.long_context.is_zero());

        let summary = UsageStatsSummary::build(&ledger, &BTreeMap::new());
        let usd = summary.models[0].estimated_cost_usd.unwrap();
        // 3 x (100k*2 + 10k*12)/1M = 0.96, plus (250k*4 + 10k*18)/1M = 1.18.
        assert!((usd - 2.14).abs() < 1e-9, "{usd}");
    }

    fn harness_delta(harness: &str, prompt: u64, cost: Option<f64>) -> HarnessUsageDelta {
        HarnessUsageDelta {
            usage: UsageDelta {
                chat_id: "h1".into(),
                model: "claude-sonnet-4-5".into(),
                turns: 1,
                steps: 1,
                tool_calls: 2,
                prompt_tokens: prompt,
                completion_tokens: 10_000,
                llm_ms: 5_000,
                ..Default::default()
            },
            harness: harness.into(),
            reported_cost_usd: cost,
        }
    }

    #[test]
    fn harness_usage_gets_its_own_row_and_prefers_reported_cost() {
        let mut ledger = UsageLedger::default();
        ledger.record(
            &UsageDelta {
                chat_id: "api".into(),
                model: "claude-sonnet-4-5".into(),
                endpoint_url: "https://api.anthropic.com/v1/messages".into(),
                turns: 1,
                steps: 1,
                prompt_tokens: 1_000,
                completion_tokens: 100,
                ..Default::default()
            },
            10,
        );
        ledger.record_harness(&harness_delta("Claude Code", 100_000, Some(0.75)), 20);
        ledger.record_harness(&harness_delta("Claude Code", 50_000, Some(0.25)), 30);
        // No usage at all: nothing recorded.
        ledger.record_harness(
            &HarnessUsageDelta {
                harness: "Claude Code".into(),
                reported_cost_usd: Some(0.0),
                ..Default::default()
            },
            40,
        );
        assert_eq!(ledger.models.len(), 2, "API and harness use of one model stay separate");

        let rec = &ledger.models["claude-sonnet-4-5 [Claude Code]"];
        assert_eq!(rec.model, "claude-sonnet-4-5");
        assert_eq!(rec.provider, "Claude Code");
        assert_eq!(rec.harness, "Claude Code");
        assert_eq!(rec.display_label(), "claude-sonnet-4-5 · Claude Code");
        assert!(!rec.is_local);
        assert_eq!((rec.sessions, rec.turns, rec.tool_calls), (1, 2, 4));
        assert_eq!((rec.prompt_tokens, rec.completion_tokens, rec.llm_ms), (150_000, 20_000, 10_000));
        assert!((rec.reported_cost_usd - 1.0).abs() < 1e-12);
        assert_eq!(rec.reported_usage, rec.usage_tokens());
        assert_eq!(ledger.models["claude-sonnet-4-5"].provider, "anthropic");

        let summary = UsageStatsSummary::build(&ledger, &BTreeMap::new());
        let harness_row = summary
            .models
            .iter()
            .find(|m| !m.record.harness.is_empty())
            .unwrap();
        assert_eq!(harness_row.pricing_source, PricingSource::Reported);
        assert_eq!(harness_row.pricing, None);
        assert!((harness_row.estimated_cost_usd.unwrap() - 1.0).abs() < 1e-12);
        let api_row = summary.models.iter().find(|m| m.record.harness.is_empty()).unwrap();
        assert_eq!(api_row.pricing_source, PricingSource::BuiltInApi);
        let api_cost = api_row.estimated_cost_usd.unwrap();
        let expected_total = 1.0 + api_cost;
        assert!((summary.total_cost_usd - expected_total).abs() < 1e-9);
        // Harness cost is an estimate kept apart from actual API spend.
        assert!((summary.api_cost_usd - api_cost).abs() < 1e-9);
        assert!((summary.harness_estimated_cost_usd - 1.0).abs() < 1e-12);
        assert_eq!((summary.api.models, summary.harness.models, summary.local.models), (1, 1, 0));
        assert_eq!(summary.harness.total_tokens, 170_000);
        assert_eq!(summary.harness.turns, 2);

        // Exports name the harness and the reported cost.
        let csv = format_stats_csv(&summary);
        assert!(csv.lines().next().unwrap().ends_with(",harness"));
        assert!(csv.contains("claude-sonnet-4-5,api,Claude Code,"));
        assert!(csv.contains(",reported,"));
        let json: serde_json::Value =
            serde_json::from_str(&format_stats_json(&summary).unwrap()).unwrap();
        let row = json["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["harness"] == "Claude Code")
            .unwrap();
        assert_eq!(row["pricing_source"], "reported");
        assert_eq!(row["reported_cost_usd"], 1.0);
        // Totals keep their old fields and add the API / harness split.
        assert_eq!(json["totals"]["harness_estimated_cost_usd"], 1.0);
        assert!((json["totals"]["api_cost_usd"].as_f64().unwrap() - api_cost).abs() < 1e-9);
        assert!(
            (json["totals"]["estimated_cost_usd"].as_f64().unwrap() - expected_total).abs() < 1e-9
        );
        assert_eq!(json["totals"]["by_source"]["harness"]["total_tokens"], 170_000);
    }

    const DAY: u64 = 86_400;
    // 2026-12-30T12:00:00Z
    const NOON: u64 = 1_798_632_000;

    fn api_delta(prompt: u64) -> UsageDelta {
        UsageDelta {
            chat_id: "c".into(),
            model: "claude-sonnet-4-5".into(),
            endpoint_url: "https://api.anthropic.com/v1/messages".into(),
            turns: 1,
            steps: 1,
            prompt_tokens: prompt,
            completion_tokens: 10,
            cached_tokens: 5,
            ..Default::default()
        }
    }

    #[test]
    fn utc_date_keys_round_trip() {
        assert_eq!(utc_date_key(NOON), "2026-12-30");
        for secs in [0, DAY - 1, NOON, 951_782_400 /* 2000-02-29 */, 4_107_542_400] {
            let key = utc_date_key(secs);
            assert_eq!(parse_utc_date_key(&key), Some(secs / DAY * DAY), "{key}");
        }
        assert_eq!(parse_utc_date_key("2026-13-01"), None);
        assert_eq!(parse_utc_date_key("junk"), None);
    }

    #[test]
    fn ledger_buckets_usage_by_utc_day_hour_and_source() {
        let mut ledger = UsageLedger::default();
        ledger.record(&api_delta(100), NOON);
        ledger.record(&api_delta(200), NOON + 60);
        ledger.record_harness(&harness_delta("Claude Code", 1_000, Some(0.1)), NOON + 3_600);
        let mut local = api_delta(50);
        local.model = "qwen".into();
        local.endpoint_url = "http://127.0.0.1:8080/v1".into();
        ledger.record(&local, NOON - DAY);

        let today = &ledger.daily["2026-12-30"];
        assert_eq!(today.turns, 3);
        assert_eq!(today.prompt_tokens, 1_300);
        assert_eq!(today.completion_tokens, 10_020);
        assert_eq!(today.cached_tokens, 10);
        assert_eq!(today.api_tokens, 320);
        assert_eq!(today.harness_tokens, 11_000);
        assert_eq!(today.local_tokens, 0);
        assert_eq!(ledger.daily["2026-12-29"].local_tokens, 60);
        assert_eq!(ledger.hourly[&(NOON / 3_600)].api_tokens, 320);
        assert_eq!(ledger.hourly[&(NOON / 3_600 + 1)].harness_tokens, 11_000);
        assert_eq!(ledger.history_since, NOON - DAY);

        let summary = UsageStatsSummary::build(&ledger, &BTreeMap::new());
        let week = summary.usage_series(UsageRange::Week, NOON + 7_200);
        assert_eq!(week.points.len(), 7);
        assert_eq!(week.points[6].label, "12-30");
        assert_eq!(week.points[5].label, "12-29");
        assert_eq!(week.total_tokens(), 320 + 11_000 + 60);
        assert_eq!(week.max_tokens(), 11_320);
        assert!(week.history_truncated, "history began yesterday");

        let day = summary.usage_series(UsageRange::Day, NOON + 7_200);
        assert_eq!(day.points.len(), 24);
        assert_eq!(day.points[23].label, "14");
        assert_eq!(day.points[21].bucket.api_tokens, 320);
        assert_eq!(day.points[22].bucket.harness_tokens, 11_000);
        assert_eq!(day.total_tokens(), 11_320, "yesterday's local turn is >24h old");

        let month = summary.usage_series(UsageRange::Month, NOON);
        assert_eq!(month.points.len(), 30);
        assert_eq!(month.points[0].label, "12-01");
    }

    #[test]
    fn ledger_history_is_pruned_and_backfill_keeps_recent_buckets() {
        let mut ledger = UsageLedger::default();
        ledger.record(&api_delta(1), NOON);
        // 50 hours later: the first hour falls out of the 48-hour window.
        ledger.record(&api_delta(1), NOON + 50 * 3_600);
        assert_eq!(ledger.hourly.len(), 1);
        assert_eq!(ledger.daily.len(), 2);
        // Very old usage (e.g. backfilled chats) is pruned against the newest bucket, never the
        // other way around.
        ledger.record(&api_delta(1), NOON - 500 * DAY);
        assert_eq!(ledger.daily.len(), 2);
        assert_eq!(ledger.hourly.len(), 1);
        assert!(ledger.history_since >= NOON - 400 * DAY, "pruned days aren't history");
        ledger.record(&api_delta(1), NOON - 300 * DAY);
        assert_eq!(ledger.daily.len(), 3);
        // A year later the old days roll off.
        ledger.record(&api_delta(1), NOON + 400 * DAY);
        assert_eq!(ledger.daily.keys().next().unwrap(), &utc_date_key(NOON + 2 * DAY));
        assert!(ledger.daily.len() <= DAILY_HISTORY_DAYS as usize);

        // Merging (one-time backfill into an existing ledger) sums buckets.
        let mut a = UsageLedger::default();
        a.record(&api_delta(100), NOON);
        let mut b = UsageLedger::default();
        b.record(&api_delta(50), NOON + 10);
        b.record(&api_delta(50), NOON - DAY);
        a.merge_from(&b);
        assert_eq!(a.daily["2026-12-30"].prompt_tokens, 150);
        assert_eq!(a.daily["2026-12-29"].prompt_tokens, 50);
        assert_eq!(a.hourly[&(NOON / 3_600)].prompt_tokens, 150);
        assert_eq!(a.history_since, NOON - DAY);
    }

    #[test]
    fn ledgers_without_time_buckets_load_and_start_accumulating() {
        let old = r#"{"version":1,"backfilled":true,"models":{"gpt-5":{"model":"gpt-5",
            "provider":"openai","turns":3,"prompt_tokens":10,"completion_tokens":5}}}"#;
        let mut ledger: UsageLedger = serde_json::from_str(old).unwrap();
        assert!(ledger.daily.is_empty() && ledger.hourly.is_empty());
        assert_eq!(ledger.history_since, 0);
        let summary = UsageStatsSummary::build(&ledger, &BTreeMap::new());
        let week = summary.usage_series(UsageRange::Week, NOON);
        assert_eq!(week.total_tokens(), 0);
        assert!(week.history_truncated);

        ledger.record(&api_delta(10), NOON);
        let json = serde_json::to_string(&ledger).unwrap();
        let back: UsageLedger = serde_json::from_str(&json).unwrap();
        assert_eq!(back, ledger);
        assert_eq!(back.models["gpt-5"].turns, 3, "cumulative totals are untouched");
        assert_eq!(back.daily["2026-12-30"].prompt_tokens, 10);
    }

    #[test]
    fn harness_turns_without_reported_cost_fall_back_to_pricing_for_the_rest() {
        let mut ledger = UsageLedger::default();
        // One turn with a reported cost, one without (e.g. an ACP agent that skipped `cost`).
        ledger.record_harness(&harness_delta("opencode", 100_000, Some(0.5)), 1);
        ledger.record_harness(&harness_delta("opencode", 100_000, None), 2);
        let rec = &ledger.models["claude-sonnet-4-5 [opencode]"];
        assert_eq!(rec.provider, "opencode");
        assert_eq!(rec.reported_usage.prompt_tokens, 100_000);

        let summary = UsageStatsSummary::build(&ledger, &BTreeMap::new());
        let m = &summary.models[0];
        assert_eq!(m.pricing_source, PricingSource::BuiltInApi);
        let pricing = m.pricing.unwrap();
        let rest = pricing.cost_usd_split(
            UsageTokens { prompt_tokens: 100_000, completion_tokens: 10_000, ..Default::default() },
            UsageTokens::default(),
        );
        assert!((m.estimated_cost_usd.unwrap() - (0.5 + rest)).abs() < 1e-9);

        // Codex reports no cost at all: plain pricing-table estimate for the model.
        let mut codex = UsageLedger::default();
        codex.record_harness(&harness_delta("Codex", 100_000, None), 1);
        let summary = UsageStatsSummary::build(&codex, &BTreeMap::new());
        assert_eq!(summary.models[0].pricing_source, PricingSource::BuiltInApi);
        assert_eq!(summary.models[0].record.provider, "Codex");
    }

    #[test]
    fn ledgers_without_harness_fields_still_load_and_engine_rows_serialize_unchanged() {
        let old = r#"{"version":1,"backfilled":true,"models":{"gpt-5":{"model":"gpt-5",
            "provider":"openai","turns":3,"prompt_tokens":10,"completion_tokens":5}}}"#;
        let ledger: UsageLedger = serde_json::from_str(old).unwrap();
        let rec = &ledger.models["gpt-5"];
        assert!(rec.harness.is_empty());
        assert_eq!(rec.reported_cost_usd, 0.0);
        assert!(rec.reported_usage.is_zero());
        let out = serde_json::to_string(&ledger).unwrap();
        assert!(!out.contains("harness") && !out.contains("reported"), "{out}");
    }

    #[test]
    fn backfill_attributes_harness_chats_to_the_harness_not_local() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-usage-backfill-harness-{}-{}",
            std::process::id(),
            now_unix_secs()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let proj = dir.join("proj");
        std::fs::create_dir_all(&proj).unwrap();
        let chat = |id: &str, kind: &str, cost: f64| {
            json!({
                "id": id, "created": 100, "updated": 100,
                "external_session": {"kind": kind, "session_id": "s"},
                "session_prompt_tokens": 1_000, "session_completion_tokens": 100,
                "session_cost_usd": cost, "messages": [],
            })
            .to_string()
        };
        std::fs::write(proj.join("a.json"), chat("a", "codex", 0.0)).unwrap();
        std::fs::write(proj.join("b.json"), chat("b", "claude-code", 0.2)).unwrap();

        let ledger = backfill_from_chat_store(&ChatStore::at(&dir), None);
        let codex = &ledger.models[&format!("{LEGACY_UNKNOWN_MODEL} [Codex]")];
        assert!(!codex.is_local);
        assert_eq!(codex.provider, "Codex");
        assert!(codex.reported_usage.is_zero());
        let claude = &ledger.models[&format!("{LEGACY_UNKNOWN_MODEL} [Claude Code]")];
        assert!((claude.reported_cost_usd - 0.2).abs() < 1e-12);
        assert_eq!(ledger.models.len(), 2);
        // Historical chats are bucketed by their `updated` day.
        assert_eq!(ledger.daily["1970-01-01"].harness_tokens, 2_200);
        assert_eq!(ledger.history_since, 100);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
