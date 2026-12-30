//! Pi-inspired context budget management for local models:
//!
//! 1. **Token estimation** (used alongside real `usage.prompt_tokens` reported by `llama-server`).
//! 2. **Stage 1 — Stale tool-output pruning (zero LLM calls):** Once context crosses ~65% of the
//!    model's window, older large `role: "tool"` outputs (leaving the most recent tool results
//!    intact) are replaced in the outgoing request with compact stubs noting what was pruned.
//!    The saved `Chat.messages` on disk remain untouched for the UI.
//! 3. **Stage 2 — Structured conversation compaction:** When context crosses ~80% (or on manual
//!    `/compact`), older turns are summarized into a [`Compaction`] checkpoint preserving goals,
//!    modified files, decisions, and open tasks.

use std::collections::{BTreeSet, HashMap};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::chat::{Chat, Compaction};
use crate::models::WireProtocol;

/// Default provider-aligned auto-compaction ceiling for 1M-context Anthropic Claude sessions
/// (matching Anthropic's effective sweet spot & avoiding runaway multi-dollar prompts unless the
/// user explicitly overrides `[compaction] max_tokens` or `buffer`).
pub const ANTHROPIC_1M_SOFT_COMPACT_TOKENS: u64 = 367_000;

/// Auto-compaction trigger used below a long-context price tier of `tier_tokens`: 5% under the
/// tier (at least 8k tokens), leaving room for the tool results and reply that land between the
/// compaction check and the next request.
pub fn price_tier_compaction_cap(tier_tokens: u64) -> u64 {
    tier_tokens.saturating_sub((tier_tokens / 20).max(8_192)).max(4_096)
}

/// Context window threshold above which Entropy switches to large-window / cloud-cache-friendly
/// ratios (avoiding premature mid-session Stage 1 prefix invalidation on 128k–200k+ models).
const LARGE_WINDOW_THRESHOLD: u64 = 100_000;
/// Context window threshold above which Entropy scales retained compaction tails, recent-tool
/// protection, and Stage 1 pruning batch floors for 256k–1M context regimes.
const ULTRA_LARGE_WINDOW_THRESHOLD: u64 = 250_000;
/// Minimum headroom reserved before auto-compaction on large windows (matches Pi's 16k reserve).
const LARGE_WINDOW_COMPACT_RESERVE: u64 = 16_384;
/// Target post-compaction fraction of `compact_threshold()` (~72%), leaving ~28% headroom so
/// local servers retain a valid KV prefix cache across multiple subsequent turns instead of
/// re-compacting on every turn.
pub const COMPACT_TARGET_FRACTION: f64 = 0.72;
/// Estimated token budget reserved for the newly synthesized compaction summary message itself.
const COMPACTION_SUMMARY_RESERVE_TOKENS: u64 = 800;

/// Thresholds controlling pruning and automatic compaction.
#[derive(Debug, Clone, Copy)]
pub struct ContextBudget {
    /// Model context window in tokens.
    pub context_window: u64,
    /// Fraction of `context_window` at which a Stage 1 pruning epoch triggers (e.g. 0.65).
    pub prune_ratio: f32,
    /// Target fraction of `context_window` to prune down to within a single epoch (e.g. 0.45),
    /// creating hysteresis so subsequent steps keep an identical KV-cache prefix until `prune_ratio`
    /// is crossed again.
    pub prune_target_ratio: f32,
    /// Fraction of `context_window` at which automatic compaction triggers (e.g. 0.80).
    pub compact_ratio: f32,
    /// Minimum number of most-recent `role: "tool"` messages left verbatim during pruning.
    pub keep_recent_tools: usize,
    /// Minimum number of most-recent assistant tool-call turns whose `reasoning_content` is
    /// left intact when a Stage 1 pruning epoch fires.
    pub keep_recent_reasoning: usize,
    /// Minimum number of trailing messages kept un-compacted during legacy count-based compaction.
    pub keep_recent_messages: usize,
    /// Token budget for retained trailing messages during token-budgeted compaction.
    pub keep_recent_tokens: u64,
}

impl ContextBudget {
    /// Builds a window-aware [`ContextBudget`]:
    /// - Small/medium local windows (`<= 65k` / `< 100k`, primary 12B–40B target):
    ///   aggressive Stage 1 hysteresis pruning (`65% → 45%`) + compaction at `80%`, keeping
    ///   smaller models in their peak attention sweet spot and protecting local KV caches.
    /// - Large windows (`>= 100k`, e.g. large local or 200k cloud models):
    ///   defers Stage 1 pruning (`82% → 62%`) and compacts at `88%` (or `window - 16k`),
    ///   avoiding premature cloud prompt-cache invalidation on typical multi-step tasks.
    pub fn for_window(context_window: u64) -> Self {
        let window = context_window.max(4_096);
        let keep_recent_tokens = if window > 200_000 {
            (window / 10).clamp(20_000, 64_000)
        } else {
            (window / 4).clamp(2_000, 20_000)
        };
        if window >= ULTRA_LARGE_WINDOW_THRESHOLD {
            let reserve_ratio =
                (window.saturating_sub(LARGE_WINDOW_COMPACT_RESERVE) as f64) / (window as f64);
            let compact_ratio = 0.88f64.min(reserve_ratio) as f32;
            Self {
                context_window: window,
                prune_ratio: 0.80f32.min((compact_ratio - 0.08).max(0.50)),
                prune_target_ratio: 0.60f32.min((compact_ratio - 0.25).max(0.35)),
                compact_ratio,
                keep_recent_tools: 10,
                keep_recent_reasoning: 4,
                keep_recent_messages: 8,
                keep_recent_tokens,
            }
        } else if window >= LARGE_WINDOW_THRESHOLD {
            let reserve_ratio =
                (window.saturating_sub(LARGE_WINDOW_COMPACT_RESERVE) as f64) / (window as f64);
            let compact_ratio = 0.88f64.min(reserve_ratio) as f32;
            Self {
                context_window: window,
                prune_ratio: 0.82f32.min((compact_ratio - 0.05).max(0.50)),
                prune_target_ratio: 0.62f32.min((compact_ratio - 0.20).max(0.35)),
                compact_ratio,
                keep_recent_tools: 6,
                keep_recent_reasoning: 3,
                keep_recent_messages: 6,
                keep_recent_tokens,
            }
        } else {
            Self {
                context_window: window,
                prune_ratio: 0.65,
                prune_target_ratio: 0.45,
                compact_ratio: 0.80,
                keep_recent_tools: 4,
                keep_recent_reasoning: 3,
                keep_recent_messages: 6,
                keep_recent_tokens,
            }
        }
    }

    /// Wire-aware variant of [`Self::for_window`].
    ///
    /// On 1M-context Anthropic Claude endpoints (`>= 500k`), applies a provider-aligned soft
    /// auto-compaction cap (~`367k` tokens) so sessions stay responsive and cost-predictable
    /// unless overridden via [`Self::with_compaction_max_tokens`] or [`Self::with_compaction_buffer`].
    pub fn for_window_and_wire(context_window: u64, wire: WireProtocol) -> Self {
        let b = Self::for_window(context_window);
        if wire == WireProtocol::AnthropicMessages && b.context_window >= 500_000 {
            b.with_compaction_max_tokens(Some(ANTHROPIC_1M_SOFT_COMPACT_TOKENS))
        } else {
            b
        }
    }

    /// Applies an optional explicit auto-compaction token ceiling (`Some(0)` resets to the
    /// window's default ratio, disabling any provider soft cap).
    pub fn with_compaction_max_tokens(mut self, max_tokens: Option<u64>) -> Self {
        let Some(cap) = max_tokens else {
            return self;
        };
        if cap == 0 {
            return Self::for_window(self.context_window);
        }
        let base = Self::for_window(self.context_window);
        let clamped_cap = cap.clamp(4_096, self.context_window);
        let ratio = ((clamped_cap as f64) / (self.context_window as f64)).clamp(0.02, 0.95) as f32;
        self.compact_ratio = ratio;
        self.prune_ratio = base.prune_ratio;
        self.prune_target_ratio = base.prune_target_ratio;
        if self.prune_ratio >= self.compact_ratio - 0.04 {
            self.prune_ratio = (self.compact_ratio * 0.88).max(0.015);
            self.prune_target_ratio = (self.prune_ratio * 0.75).max(0.01);
        }
        self
    }

    /// Applies an optional user-configured compaction headroom buffer (e.g. `"20%"`, `"15%"`,
    /// `"16384"`, or `"32k"`), keeping Stage 1 hysteresis pruning cleanly below compaction.
    pub fn with_compaction_buffer(mut self, buffer_spec: Option<&str>) -> Self {
        let Some(spec) = buffer_spec else {
            return self;
        };
        let Some(reserve_tokens) = parse_compaction_buffer(spec, self.context_window) else {
            return self;
        };
        let base = Self::for_window(self.context_window);
        let target_compact_tokens = self.context_window.saturating_sub(reserve_tokens);
        let ratio = ((target_compact_tokens as f64) / (self.context_window as f64))
            .clamp(0.50, 0.95) as f32;
        self.compact_ratio = ratio;
        self.prune_ratio = base.prune_ratio;
        self.prune_target_ratio = base.prune_target_ratio;
        if self.prune_ratio >= self.compact_ratio - 0.05 {
            self.prune_ratio = (self.compact_ratio - 0.12).clamp(0.35, 0.85);
            self.prune_target_ratio = (self.prune_ratio - 0.18).clamp(0.25, self.prune_ratio);
        }
        self
    }

    /// Applies an explicit auto-compaction trigger threshold (e.g. `"65%"`, `"24k"`, `"32768"`),
    /// clamping within `[30%, 95%]` of `context_window` and keeping Stage 1 pruning hysteresis below.
    pub fn with_auto_compact_at(mut self, spec: Option<&str>) -> Self {
        let Some(spec) = spec else {
            return self;
        };
        let Some(target_tokens) = parse_auto_compact_at(spec, self.context_window) else {
            return self;
        };
        let base = Self::for_window(self.context_window);
        let ratio = ((target_tokens as f64) / (self.context_window as f64)).clamp(0.30, 0.95) as f32;
        self.compact_ratio = ratio;
        self.prune_ratio = base.prune_ratio;
        self.prune_target_ratio = base.prune_target_ratio;
        if self.prune_ratio >= self.compact_ratio - 0.05 {
            self.prune_ratio = (self.compact_ratio - 0.12).clamp(0.20, 0.85);
            self.prune_target_ratio = (self.prune_ratio - 0.15).clamp(0.15, self.prune_ratio);
        }
        self
    }

    /// Applies `[compaction].buffer`, `[compaction].auto_compact_at`, and `[compaction].max_tokens`
    /// in canonical precedence:
    /// `max_tokens = 0` disables provider soft caps before applying `auto_compact_at`/`buffer`;
    /// `auto_compact_at` overrides `buffer`; any non-zero `max_tokens` sets an explicit ceiling.
    ///
    /// When the model has a long-context price tier (`price_tier_tokens`) and `max_tokens` is
    /// unset, the trigger is additionally capped just below the tier (see
    /// [`price_tier_compaction_cap`]) so no request crosses into the higher rate by default.
    pub fn with_compaction_config(self, cfg: &crate::config::CompactionConfig) -> Self {
        let configured = self.with_compaction_config_inner(cfg);
        match (cfg.max_tokens, cfg.price_tier_tokens) {
            (None, Some(tier)) => {
                let cap = price_tier_compaction_cap(tier);
                if cap < configured.compact_threshold() {
                    configured.with_compaction_max_tokens(Some(cap))
                } else {
                    configured
                }
            }
            _ => configured,
        }
    }

    /// `true` when the active long-context price tier lowered the auto-compaction trigger.
    pub fn price_tier_caps_compaction(
        context_window: u64,
        wire: WireProtocol,
        cfg: &crate::config::CompactionConfig,
    ) -> bool {
        let Some(tier) = cfg.price_tier_tokens else {
            return false;
        };
        if cfg.max_tokens.is_some() {
            return false;
        }
        let uncapped = Self::for_window_and_wire(context_window, wire).with_compaction_config_inner(cfg);
        price_tier_compaction_cap(tier) < uncapped.compact_threshold()
    }

    fn with_compaction_config_inner(self, cfg: &crate::config::CompactionConfig) -> Self {
        let valid_auto_at = cfg
            .auto_compact_at
            .as_deref()
            .and_then(|s| parse_auto_compact_at(s, self.context_window));
        let has_explicit_threshold = valid_auto_at.is_some()
            || cfg
                .buffer
                .as_deref()
                .and_then(|s| parse_compaction_buffer(s, self.context_window))
                .is_some();
        let apply_threshold = |b: Self| {
            if valid_auto_at.is_some() {
                b.with_auto_compact_at(cfg.auto_compact_at.as_deref())
            } else {
                b.with_compaction_buffer(cfg.buffer.as_deref())
            }
        };
        match cfg.max_tokens {
            Some(0) => apply_threshold(self.with_compaction_max_tokens(Some(0))),
            Some(cap) => {
                let after = apply_threshold(self);
                if has_explicit_threshold && after.compact_threshold() <= cap {
                    after
                } else {
                    after.with_compaction_max_tokens(Some(cap))
                }
            }
            None => apply_threshold(self),
        }
    }

    /// Soft token watermark where background auto-compaction pre-computes a summary asynchronously
    /// so the active turn does not stall at the hard limit.
    ///
    /// Anchored strictly above [`Self::prune_threshold`] (at least halfway between Stage 1 pruning
    /// and Stage 2 compaction) so large-window cloud sessions always run zero-cost Stage 1 pruning
    /// before triggering a Stage 2 compaction LLM call.
    pub fn background_compact_threshold(&self) -> u64 {
        let compact = self.compact_threshold();
        let prune = self.prune_threshold();
        let soft = ((compact as f64) * 0.88) as u64;
        if compact > prune {
            let midpoint = prune.saturating_add((compact - prune) / 2);
            soft.max(midpoint)
        } else {
            soft
        }
    }

    /// Tighter budget tuned for isolated sub-agents so multi-file exploration prunes stale
    /// reads earlier on local `<= 64k` windows instead of ballooning to 40k+ peak tokens.
    pub fn for_subagent(context_window: u64) -> Self {
        let mut b = Self::for_window(context_window);
        if b.context_window < LARGE_WINDOW_THRESHOLD {
            b.prune_ratio = 0.55;
            b.prune_target_ratio = 0.35;
            b.keep_recent_tools = 3;
            b.keep_recent_reasoning = 2;
        }
        b
    }

    pub fn prune_threshold(&self) -> u64 {
        ((self.context_window as f64) * (self.prune_ratio as f64)) as u64
    }

    pub fn prune_target(&self) -> u64 {
        ((self.context_window as f64) * (self.prune_target_ratio.min(self.prune_ratio) as f64)) as u64
    }

    /// Minimum adjusted-token reduction required to open a new Stage 1 pruning epoch when
    /// pruning cannot drop prompt usage all the way down to [`Self::prune_target`].
    ///
    /// Scales with the hysteresis band (`prune_threshold - prune_target`), capped below the
    /// Stage 1 → Stage 2 gap and at `6,144` tokens on `>= 100k` windows, so tight local windows
    /// accumulate multiple smaller tool outputs into one discrete pruning epoch instead of
    /// invalidating the KV prefix cache turn-after-turn for tiny savings.
    pub fn min_prune_epoch_savings(&self) -> u64 {
        let band = self.prune_threshold().saturating_sub(self.prune_target());
        if band == 0 {
            return 0;
        }
        let half_band = band / 2;
        let compact_gap = self
            .compact_threshold()
            .saturating_sub(self.prune_threshold());
        let gap_cap = if compact_gap > 0 {
            (compact_gap.saturating_mul(2) / 3).max(1)
        } else {
            half_band
        };
        let window_cap = if self.context_window >= ULTRA_LARGE_WINDOW_THRESHOLD {
            (self.context_window / 16).clamp(6_144, 32_768)
        } else {
            6_144
        };
        half_band.min(gap_cap).min(window_cap)
    }

    pub fn compact_threshold(&self) -> u64 {
        ((self.context_window as f64) * (self.compact_ratio as f64)) as u64
    }

    /// Target token ceiling after Stage 2 compaction (~72% of [`Self::compact_threshold`]).
    ///
    /// Compacting down to ~70–75% of the compaction budget rather than ~90–95% leaves generous
    /// rolling headroom so local servers (`llama-server`, MLX) keep their KV prefix cache hot for
    /// several subsequent turns instead of re-compacting and invalidating the prefix every turn.
    pub fn compact_target(&self) -> u64 {
        ((self.compact_threshold() as f64) * COMPACT_TARGET_FRACTION) as u64
    }

    /// Computes the maximum raw (uncalibrated) token budget for the retained trailing messages
    /// during Stage 2 compaction so the post-compaction prompt (`system + tools + summary + tail`)
    /// lands at or below [`Self::compact_target`].
    pub fn compact_tail_budget(
        &self,
        fixed_overhead_tokens: u64,
        calibrator: Option<&TokenCalibrator>,
    ) -> u64 {
        let fixed_plus_summary = fixed_overhead_tokens.saturating_add(COMPACTION_SUMMARY_RESERVE_TOKENS);
        let adjusted_fixed = calibrator.map_or(fixed_plus_summary, |c| c.adjust(fixed_plus_summary));
        let remaining_adjusted = self.compact_target().saturating_sub(adjusted_fixed);
        let ratio = calibrator.map_or(1.0, |c| c.ratio().max(0.6));
        let max_raw_tail = ((remaining_adjusted as f64) / ratio).floor() as u64;
        max_raw_tail.min(self.keep_recent_tokens)
    }
}

/// Parses a compaction buffer specification (`"20%"`, `"15%"`, `"32k"`, or `"16384"`) into
/// reserved headroom tokens for `context_window` (clamped to `[5%, 50%]` of the window).
pub fn parse_compaction_buffer(raw: &str, context_window: u64) -> Option<u64> {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.is_empty() || context_window == 0 {
        return None;
    }
    let min_reserve = ((context_window as f64) * 0.05).round() as u64;
    let max_reserve = ((context_window as f64) * 0.50).round() as u64;
    if let Some(pct_str) = trimmed.strip_suffix('%') {
        let pct: f64 = pct_str.trim().parse().ok()?;
        if !pct.is_finite() || pct <= 0.0 {
            return None;
        }
        let frac = (pct / 100.0).clamp(0.05, 0.50);
        return Some(((context_window as f64) * frac).round() as u64);
    }
    let tokens = if let Some(k_str) = trimmed.strip_suffix('k') {
        let k: f64 = k_str.trim().parse().ok()?;
        if !k.is_finite() || k <= 0.0 {
            return None;
        }
        (k * 1024.0).round() as u64
    } else {
        trimmed.parse::<u64>().ok()?
    };
    if tokens == 0 || max_reserve == 0 {
        return None;
    }
    let lo = min_reserve.max(1_024).min(max_reserve);
    Some(tokens.clamp(lo, max_reserve))
}

/// Parses an explicit `[compaction].auto_compact_at` threshold (`"65%"`, `"24k"`, `"32768"`)
/// into a token count clamped to `[30%, 95%]` of `context_window`.
pub fn parse_auto_compact_at(raw: &str, context_window: u64) -> Option<u64> {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.is_empty() || context_window == 0 {
        return None;
    }
    let min_trigger = ((context_window as f64) * 0.30).round() as u64;
    let max_trigger = ((context_window as f64) * 0.95).round() as u64;
    if let Some(pct_str) = trimmed.strip_suffix('%') {
        let pct: f64 = pct_str.trim().parse().ok()?;
        if !pct.is_finite() || pct <= 0.0 {
            return None;
        }
        let frac = (pct / 100.0).clamp(0.30, 0.95);
        return Some(((context_window as f64) * frac).round() as u64);
    }
    let tokens = if let Some(k_str) = trimmed.strip_suffix('k') {
        let k: f64 = k_str.trim().parse().ok()?;
        if !k.is_finite() || k <= 0.0 {
            return None;
        }
        (k * 1024.0).round() as u64
    } else {
        trimmed.parse::<u64>().ok()?
    };
    if tokens == 0 || max_trigger == 0 {
        return None;
    }
    let lo = min_trigger.max(2_048).min(max_trigger);
    Some(tokens.clamp(lo, max_trigger))
}

/// Rolling tokenizer calibration tracker (`actual_prompt_tokens / estimated_tokens`) so local
/// `chars/4` estimates adapt to Gemma, Qwen, Llama, and Claude tokenizers without extra deps.
#[derive(Debug, Clone, Copy)]
pub struct TokenCalibrator {
    ratio: f64,
    samples: u32,
}

impl Default for TokenCalibrator {
    fn default() -> Self {
        Self {
            ratio: 1.0,
            samples: 0,
        }
    }
}

impl TokenCalibrator {
    /// Updates the calibration factor from one server-reported `(estimated, actual)` pair.
    pub fn record(&mut self, estimated: u64, actual_prompt_tokens: u64) {
        if estimated < 200 || actual_prompt_tokens == 0 {
            return;
        }
        let sample = (actual_prompt_tokens as f64 / estimated as f64).clamp(0.6, 1.6);
        if self.samples == 0 {
            self.ratio = sample;
        } else {
            self.ratio = 0.6 * self.ratio + 0.4 * sample;
        }
        self.samples = self.samples.saturating_add(1);
    }

    /// Applies the learned tokenizer ratio to a local `chars/4` token estimate.
    pub fn adjust(&self, estimated: u64) -> u64 {
        ((estimated as f64) * self.ratio).round() as u64
    }

    pub fn ratio(&self) -> f64 {
        self.ratio
    }
}

fn calibrator_cache() -> &'static std::sync::Mutex<HashMap<(String, String), TokenCalibrator>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<HashMap<(String, String), TokenCalibrator>>> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

/// Loads the process-wide cached [`TokenCalibrator`] for `(url, model)`, or a default `1.0`
/// calibrator on first use so subsequent turns, compactions, and sub-agents start calibrated.
pub fn load_cached_calibrator(url: &str, model: &str) -> TokenCalibrator {
    let key = (url.trim().to_string(), model.trim().to_string());
    calibrator_cache()
        .lock()
        .ok()
        .and_then(|map| map.get(&key).copied())
        .unwrap_or_default()
}

/// Persists an updated [`TokenCalibrator`] for `(url, model)` into the process-wide cache.
pub fn save_cached_calibrator(url: &str, model: &str, calibrator: TokenCalibrator) {
    if calibrator.samples == 0 {
        return;
    }
    let key = (url.trim().to_string(), model.trim().to_string());
    if let Ok(mut map) = calibrator_cache().lock() {
        if map.len() >= 64 && !map.contains_key(&key) {
            map.clear();
        }
        map.insert(key, calibrator);
    }
}

/// Persistent pruning epoch state keeping pruned prefixes byte-for-byte stable
/// across consecutive steps and user turns so `llama-server` / MLX retain their KV cache prefix.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct PruneState {
    /// `tool_call_id`s already stubbed in previous epochs.
    #[serde(default)]
    pruned_call_ids: BTreeSet<String>,
    /// First `tool_call_id`s of assistant messages whose `reasoning_content` was pruned in previous epochs.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pruned_reasoning_call_ids: BTreeSet<String>,
    /// Number of discrete pruning epochs triggered so far.
    #[serde(default)]
    pub epoch: usize,
    /// In-memory cache of generated stub strings keyed by unique `tool_call_id` so subsequent
    /// steps reuse already-built stubs without re-parsing tool metadata or re-scanning output lines.
    #[serde(skip)]
    stub_cache: HashMap<String, String>,
}

impl PartialEq for PruneState {
    fn eq(&self, other: &Self) -> bool {
        self.pruned_call_ids == other.pruned_call_ids
            && self.pruned_reasoning_call_ids == other.pruned_reasoning_call_ids
            && self.epoch == other.epoch
    }
}

impl Eq for PruneState {}

impl PruneState {
    pub fn reset(&mut self) {
        self.pruned_call_ids.clear();
        self.pruned_reasoning_call_ids.clear();
        self.stub_cache.clear();
        self.epoch = 0;
    }

    pub fn is_empty(&self) -> bool {
        self.pruned_call_ids.is_empty()
            && self.pruned_reasoning_call_ids.is_empty()
            && self.epoch == 0
    }

    pub fn pruned_count(&self) -> usize {
        self.pruned_call_ids.len() + self.pruned_reasoning_call_ids.len()
    }

    pub fn pruned_reasoning_count(&self) -> usize {
        self.pruned_reasoning_call_ids.len()
    }

    /// Retains only `tool_call_id`s and assistant reasoning keys still present in `messages`
    /// (used when branching/forking or compacting a chat).
    pub fn retain_existing_calls(&mut self, messages: &[Value]) {
        if self.pruned_call_ids.is_empty() && self.pruned_reasoning_call_ids.is_empty() {
            self.stub_cache.clear();
            return;
        }
        let present_tools: BTreeSet<&str> = messages
            .iter()
            .filter(|m| m["role"].as_str() == Some("tool"))
            .filter_map(|m| m["tool_call_id"].as_str())
            .collect();
        self.pruned_call_ids
            .retain(|id| present_tools.contains(id.as_str()));
        self.stub_cache
            .retain(|id, _| self.pruned_call_ids.contains(id));

        let present_reasoning: BTreeSet<&str> = messages
            .iter()
            .filter_map(assistant_reasoning_key)
            .collect();
        self.pruned_reasoning_call_ids
            .retain(|id| present_reasoning.contains(id.as_str()));

        if self.pruned_call_ids.is_empty() && self.pruned_reasoning_call_ids.is_empty() {
            self.epoch = 0;
        }
    }
}

/// Result of calling [`apply_pruning_epoch`] on an outgoing request's active messages.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PruneReport {
    /// Whether a brand-new pruning epoch fired on this step (meaning the prefix changed).
    pub epoch_triggered: bool,
    /// Number of newly pruned tool messages in this epoch (0 when reusing prior stubs only).
    pub newly_pruned: usize,
    /// Total number of tool messages stubbed in the outgoing request.
    pub total_stubbed: usize,
    /// Number of older assistant turns whose `reasoning_content` was cleared in this epoch.
    pub newly_pruned_reasoning: usize,
    /// Total number of assistant turns whose `reasoning_content` is stripped in the outgoing request.
    pub total_pruned_reasoning: usize,
    /// Current epoch number.
    pub epoch: usize,
}

/// Fast local token estimate (~4 chars/token + light structural overhead, aligned with typical BPE/SentencePiece tokenizers).
pub fn estimate_value_tokens(value: &Value) -> u64 {
    match value {
        Value::Null => 1,
        Value::Bool(_) => 1,
        Value::Number(_) => 1,
        Value::String(s) => {
            // Base64 image data URLs consume vision tokens, not raw base64 chars.
            if s.starts_with("data:image/") {
                1_024
            } else {
                (s.len() as u64).div_ceil(4).max(1)
            }
        }
        Value::Array(arr) => arr.iter().map(estimate_value_tokens).sum::<u64>() + 1,
        Value::Object(map) => {
            let is_redacted_thinking =
                map.get("type").and_then(Value::as_str) == Some("redacted_thinking");
            map.iter()
                .filter(|(k, _)| {
                    // Opaque provider reasoning signatures and encrypted reasoning ciphertext
                    // (`signature`, `reasoning_signature`, `encrypted_content`, and
                    // `redacted_thinking.data`) are not tokenized as text chars; counting their
                    // raw base64/ciphertext length inflates estimates and poisons TokenCalibrator.
                    !matches!(
                        k.as_str(),
                        "signature" | "reasoning_signature" | "encrypted_content"
                    ) && !(is_redacted_thinking && k.as_str() == "data")
                })
                .map(|(k, v)| (k.len() as u64).div_ceil(4) + estimate_value_tokens(v))
                .sum::<u64>()
                + 2
        }
    }
}

/// Estimates serialized JSON byte length without allocating a `String` (used for tool schemas).
fn estimate_json_bytes(value: &Value) -> u64 {
    match value {
        Value::Null => 4,
        Value::Bool(b) => if *b { 4 } else { 5 },
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                6
            } else {
                10
            }
        }
        Value::String(s) => s.len() as u64 + 2,
        Value::Array(arr) => {
            let inner: u64 = arr.iter().map(estimate_json_bytes).sum();
            inner + arr.len().saturating_sub(1) as u64 + 2
        }
        Value::Object(map) => {
            let inner: u64 = map
                .iter()
                .map(|(k, v)| k.len() as u64 + 3 + estimate_json_bytes(v))
                .sum();
            inner + map.len().saturating_sub(1) as u64 + 2
        }
    }
}

/// Estimates total prompt tokens for a system message, active chat messages, and tool schemas.
pub fn estimate_request_tokens(system: &Value, messages: &[Value], tools: &[Value]) -> u64 {
    let sys = estimate_value_tokens(system);
    let msgs: u64 = messages.iter().map(estimate_value_tokens).sum();
    // Tool schemas are serialized by the server's chat template (compact prose/JSON), typically ~4 chars/token.
    let tls: u64 = tools
        .iter()
        .map(|t| estimate_json_bytes(t).div_ceil(4))
        .sum();
    sys + msgs + tls
}

/// Strips internal harness/UI metadata from a message before sending it to the model.
pub fn for_model(message: &Value) -> Value {
    for_model_with_wire(message, WireProtocol::OpenAiCompletions)
}

pub fn for_model_with_wire(message: &Value, wire: WireProtocol) -> Value {
    for_model_with_wire_options(message, wire, false)
}

fn for_model_with_wire_options(
    message: &Value,
    wire: WireProtocol,
    keep_interleaved_reasoning: bool,
) -> Value {
    let mut message = message.clone();
    if let Some(object) = message.as_object_mut() {
        let sig_wire = object
            .remove("reasoning_signature_wire")
            .and_then(|v| v.as_str().map(str::to_string));
        let wire_matches = match sig_wire.as_deref() {
            Some("anthropic-messages") => wire == WireProtocol::AnthropicMessages,
            Some("google-genai") => wire == WireProtocol::GoogleGenAi,
            Some("openai-responses") => wire == WireProtocol::OpenAiResponses,
            Some(_) => false,
            None => matches!(
                wire,
                WireProtocol::AnthropicMessages
                    | WireProtocol::GoogleGenAi
                    | WireProtocol::OpenAiResponses
            ),
        };
        let valid_reasoning_blocks: Vec<Value> = if wire_matches
            && matches!(
                wire,
                WireProtocol::AnthropicMessages | WireProtocol::OpenAiResponses
            )
        {
            object
                .get("reasoning_blocks")
                .and_then(Value::as_array)
                .map(|blocks| {
                    blocks
                        .iter()
                        .filter(|b| match (wire, b["type"].as_str().unwrap_or("")) {
                            (WireProtocol::AnthropicMessages, "thinking") => b["signature"]
                                .as_str()
                                .is_some_and(|s| !s.is_empty()),
                            (WireProtocol::AnthropicMessages, "redacted_thinking") => b["data"]
                                .as_str()
                                .is_some_and(|s| !s.is_empty()),
                            (WireProtocol::OpenAiResponses, "reasoning") => b["encrypted_content"]
                                .as_str()
                                .is_some_and(|s| !s.is_empty()),
                            _ => false,
                        })
                        .cloned()
                        .collect()
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let has_reasoning_blocks = !valid_reasoning_blocks.is_empty();
        let keep_signed_thinking = wire_matches
            && (has_reasoning_blocks
                || object
                    .get("reasoning_signature")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty()));
        if !keep_signed_thinking {
            // DeepSeek Thinking Mode (V3.2/V4, `deepseek-reasoner`) and interleaved-thinking local
            // templates require `reasoning_content` to be replayed on assistant `tool_calls`
            // messages within the active user turn (and omitted on earlier completed turns so
            // context & prefix caches stay clean).
            let raw_reasoning = object
                .remove("reasoning")
                .and_then(|v| v.as_str().map(str::to_string))
                .filter(|s| !s.is_empty());
            let has_tool_calls = object
                .get("tool_calls")
                .and_then(Value::as_array)
                .is_some_and(|arr| !arr.is_empty());
            if keep_interleaved_reasoning
                && wire == WireProtocol::OpenAiCompletions
                && object.get("role").and_then(Value::as_str) == Some("assistant")
                && has_tool_calls
                && let Some(rc) = raw_reasoning
            {
                object.insert("reasoning_content".into(), Value::String(rc));
            } else {
                object.remove("reasoning_content");
            }
            object.remove("reasoning_signature");
            object.remove("reasoning_blocks");
        } else if has_reasoning_blocks {
            // Anthropic sends only `reasoning_blocks`; drop duplicate `reasoning` / `reasoning_signature`
            // so token estimation doesn't double-count thinking text and signatures.
            object.insert("reasoning_blocks".into(), Value::Array(valid_reasoning_blocks));
            object.remove("reasoning");
            object.remove("reasoning_content");
            object.remove("reasoning_signature");
        } else {
            object.remove("reasoning_content");
            object.remove("reasoning_blocks");
        }
        object.remove("entropy_display");
        if let Some(delta) = object
            .remove("entropy_runtime_delta")
            .and_then(|v| v.as_str().map(str::to_string))
            .filter(|s| !s.trim().is_empty())
            && object.get("role").and_then(Value::as_str) == Some("user")
        {
            match object.get_mut("content") {
                Some(Value::String(text)) => {
                    *text = format!("{delta}\n\n{text}");
                }
                Some(Value::Array(parts)) => {
                    parts.insert(0, json!({ "type": "text", "text": delta }));
                }
                _ => {}
            }
        }
        if let Some(parts) = object.get_mut("content").and_then(Value::as_array_mut) {
            for part in parts {
                if let Some(part_obj) = part.as_object_mut() {
                    part_obj.remove("entropy_meta");
                    part_obj.remove("entropy_image_name");
                    part_obj.remove("superviser_meta");
                }
            }
        }
        // Sanitize truncated/unparseable tool-call arguments in history so providers and local
        // Jinja templates (`| fromjson`) never reject a recovery turn with HTTP 400.
        if let Some(calls) = object.get_mut("tool_calls").and_then(Value::as_array_mut) {
            for call in calls {
                if let Some(func) = call.get_mut("function").and_then(Value::as_object_mut)
                    && let Some(raw_args) = func.get("arguments").and_then(Value::as_str)
                    && !is_valid_json_object_fast(raw_args)
                {
                    func.insert("arguments".into(), Value::String("{}".into()));
                }
            }
        }
    }
    message
}

/// Validates that `raw` is a well-formed JSON object without building a full `serde_json::Value` DOM.
fn is_valid_json_object_fast(raw: &str) -> bool {
    crate::wire::is_valid_json_object(raw)
}

/// Builds the active message list sent to the model (after the system prompt), honoring any
/// saved [`Compaction`] checkpoint on `chat`.
pub fn active_messages(chat: &Chat) -> Vec<Value> {
    active_messages_for_wire(chat, WireProtocol::OpenAiCompletions)
}

/// Returns `true` only when `summary` already contains a line-anchored `<tag> ... </tag>`
/// section (opening `<tag>` on its own trimmed line followed by `</tag>` on a later trimmed line),
/// so inline prose mentioning `<read_files>` / `<tasks>` never suppresses harness metadata blocks.
fn has_xml_section(summary: &str, tag: &str) -> bool {
    let mut saw_open = false;
    for line in summary.lines() {
        let trimmed = line.trim();
        if !saw_open {
            if let Some(inner) = trimmed.strip_prefix('<').and_then(|s| s.strip_suffix('>'))
                && inner == tag
            {
                saw_open = true;
            }
        } else if let Some(inner) = trimmed.strip_prefix("</").and_then(|s| s.strip_suffix('>'))
            && inner == tag
        {
            return true;
        }
    }
    false
}

fn build_compaction_summary_message(chat: &Chat) -> (usize, Option<Value>) {
    let clear_start = chat
        .clear_before_index
        .unwrap_or(0)
        .min(chat.messages.len());
    match &chat.compaction {
        Some(Compaction {
            before_index,
            summary,
            read_files,
            modified_files,
            tasks,
            pinned_user_prompt,
            user_constraints,
            ..
        }) if chat.clear_before_index.is_none() || *before_index > clear_start => {
            let start = (*before_index).min(chat.messages.len());
            let mut body = String::from("[Conversation summary of earlier turns — continue from here]");
            if let Some(pinned) = pinned_user_prompt.as_deref().map(str::trim).filter(|s| !s.is_empty())
                && !has_xml_section(summary, "user_request")
            {
                body.push_str("\n\n<user_request>\n");
                body.push_str(pinned);
                body.push_str("\n</user_request>");
            }
            if !user_constraints.is_empty() && !has_xml_section(summary, "user_constraints") {
                body.push_str("\n\n<user_constraints>\n");
                for c in user_constraints {
                    body.push_str("- ");
                    body.push_str(c);
                    body.push('\n');
                }
                body.push_str("</user_constraints>");
            }
            body.push_str("\n\n");
            body.push_str(summary);
            if !read_files.is_empty() && !has_xml_section(summary, "read_files") {
                body.push_str("\n\n<read_files>\n");
                body.push_str(&read_files.join("\n"));
                body.push_str("\n</read_files>");
            }
            if !modified_files.is_empty() && !has_xml_section(summary, "modified_files") {
                body.push_str("\n\n<modified_files>\n");
                body.push_str(&modified_files.join("\n"));
                body.push_str("\n</modified_files>");
            }
            if !tasks.is_empty() && !has_xml_section(summary, "tasks") {
                body.push_str("\n\n<tasks>\n");
                body.push_str(&crate::chat::format_task_list(tasks));
                body.push_str("\n</tasks>");
            }
            (
                start,
                Some(json!({
                    "role": "user",
                    "content": body
                })),
            )
        }
        _ => (clear_start, None),
    }
}

/// Wire-aware variant of [`active_messages`] that preserves Anthropic/Gemini signed `thinking`
/// blocks and replays DeepSeek/interleaved `reasoning_content` on assistant `tool_calls` within
/// the active user turn while stripping reasoning from earlier completed turns.
pub fn active_messages_for_wire(chat: &Chat, wire: WireProtocol) -> Vec<Value> {
    let (start, summary_msg) = build_compaction_summary_message(chat);
    let tail = &chat.messages[start..];
    // Find the latest real user prompt boundary so interleaved `reasoning_content` is replayed
    // only for assistant tool-call steps inside the active user turn.
    let last_user_pos = tail
        .iter()
        .rposition(|m| m["role"].as_str() == Some("user"));
    let mut out = Vec::with_capacity(tail.len() + usize::from(summary_msg.is_some()));
    let has_summary = summary_msg.is_some();
    if let Some(msg) = summary_msg {
        out.push(msg);
    }
    for (idx, m) in tail.iter().enumerate() {
        // After a split-turn compaction, `summary_msg` (role: "user") precedes `tail`, which
        // begins directly with the active turn's assistant tool calls; treat `tail` as active.
        let in_active_turn = match last_user_pos {
            Some(u) => idx > u,
            None => has_summary,
        };
        out.push(for_model_with_wire_options(m, wire, in_active_turn));
    }
    repair_dangling_wire_tool_calls(&mut out);
    out
}

/// Prepares a raw message slice (e.g. a sub-agent's conversation history) for `wire`,
/// preserving interleaved `reasoning_content` inside the active user turn and repairing any
/// dangling `tool_calls` that lack matching `role: "tool"` results.
pub fn active_messages_for_wire_slice(messages: &[Value], wire: WireProtocol) -> Vec<Value> {
    active_messages_for_wire_slice_with_active_fallback(messages, wire, false)
}

/// Like [`active_messages_for_wire_slice`], with an explicit fallback for `in_active_turn` when
/// `messages` contains no `role: "user"` message (e.g., estimating a split-turn tail that will
/// immediately follow a compaction summary `role: "user"` message).
pub fn active_messages_for_wire_slice_with_active_fallback(
    messages: &[Value],
    wire: WireProtocol,
    fallback_active: bool,
) -> Vec<Value> {
    let last_user_pos = messages
        .iter()
        .rposition(|m| m["role"].as_str() == Some("user"));
    let mut out = Vec::with_capacity(messages.len());
    for (idx, m) in messages.iter().enumerate() {
        let in_active_turn = match last_user_pos {
            Some(u) => idx > u,
            None => fallback_active,
        };
        out.push(for_model_with_wire_options(m, wire, in_active_turn));
    }
    repair_dangling_wire_tool_calls(&mut out);
    out
}

/// Ensures every `role: "assistant"` message with `tool_calls` is immediately followed by
/// matching `role: "tool"` results and strips orphaned/unmatched/duplicate `role: "tool"`
/// messages (which Anthropic Messages, OpenAI Responses, and strict Jinja templates reject with
/// HTTP 400). Zero allocations when clean.
fn repair_dangling_wire_tool_calls(messages: &mut Vec<Value>) {
    let mut needs_repair = false;
    let len = messages.len();
    let mut expected_counts: HashMap<&str, usize> = HashMap::new();
    let mut remaining_counts: HashMap<&str, usize> = HashMap::new();
    let mut i = 0usize;
    while i < len {
        let role = messages[i]["role"].as_str();
        if role == Some("tool") {
            // Stray/orphaned `role: "tool"` with no preceding assistant `tool_calls` batch.
            needs_repair = true;
            break;
        }
        let raw_calls = if role == Some("assistant") {
            messages[i]["tool_calls"].as_array()
        } else {
            None
        };
        let Some(raw_calls) = raw_calls else {
            i += 1;
            continue;
        };
        expected_counts.clear();
        for c in raw_calls {
            if let Some(id) = c["id"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
                *expected_counts.entry(id).or_insert(0) += 1;
            }
        }
        if expected_counts.is_empty() {
            i += 1;
            continue;
        }
        remaining_counts.clear();
        remaining_counts.extend(expected_counts.iter().map(|(&k, &v)| (k, v)));
        let mut j = i + 1;
        while j < len && messages[j]["role"].as_str() == Some("tool") {
            let Some(id) = messages[j]["tool_call_id"].as_str() else {
                needs_repair = true;
                break;
            };
            let Some(rem) = remaining_counts.get_mut(id) else {
                needs_repair = true;
                break;
            };
            if *rem == 0 {
                needs_repair = true;
                break;
            }
            *rem -= 1;
            j += 1;
        }
        if needs_repair || remaining_counts.values().any(|&rem| rem > 0) {
            needs_repair = true;
            break;
        }
        i = j;
    }
    if !needs_repair {
        return;
    }

    let mut rebuilt = Vec::with_capacity(messages.len() + 2);
    let mut idx = 0usize;
    while idx < len {
        if messages[idx]["role"].as_str() == Some("tool") {
            // Drop orphaned `role: "tool"` messages outside an assistant `tool_calls` batch.
            idx += 1;
            continue;
        }
        let calls = crate::chat::extract_tool_calls_from_message(&messages[idx]);
        rebuilt.push(messages[idx].clone());
        if calls.is_empty() {
            idx += 1;
            continue;
        }
        let mut remaining: HashMap<&str, usize> = HashMap::new();
        for call in &calls {
            *remaining.entry(call.id.as_str()).or_insert(0) += 1;
        }
        let mut j = idx + 1;
        let mut answered_counts: HashMap<String, usize> = HashMap::new();
        while j < len && messages[j]["role"].as_str() == Some("tool") {
            if let Some(id) = messages[j]["tool_call_id"].as_str()
                && let Some(rem) = remaining.get_mut(id)
                && *rem > 0
            {
                *rem -= 1;
                *answered_counts.entry(id.to_string()).or_insert(0) += 1;
                rebuilt.push(messages[j].clone());
            }
            j += 1;
        }
        for call in calls {
            let entry = answered_counts.entry(call.id.clone()).or_insert(0);
            if *entry > 0 {
                *entry -= 1;
            } else {
                let policy = crate::tools::replay_policy_for_args(&call.name, &call.arguments);
                rebuilt.push(json!({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": crate::chat::interrupted_tool_receipt(&call.name, policy),
                }));
            }
        }
        idx = j;
    }
    *messages = rebuilt;
}

const MIN_PRUNABLE_CHARS: usize = 800;
const MIN_PRUNABLE_REASONING_CHARS: usize = 120;
const STUB_PREVIEW_CHARS: usize = 160;

/// Stable identifier for an assistant tool-call message whose `reasoning_content` can be pruned
/// across Stage 1 epochs (uses its first `tool_calls[0].id`, matching how `PruneState` tracks
/// pruned `role: "tool"` messages).
fn assistant_reasoning_key(msg: &Value) -> Option<&str> {
    if msg["role"].as_str() != Some("assistant") {
        return None;
    }
    msg["tool_calls"]
        .as_array()?
        .first()?
        .get("id")?
        .as_str()
        .filter(|s| !s.is_empty())
}

fn estimate_reasoning_entry_tokens(rc: &str) -> u64 {
    ("reasoning_content".len() as u64).div_ceil(4) + (rc.len() as u64).div_ceil(4).max(1)
}

fn is_pruned_stub(content: &str) -> bool {
    content.starts_with("[Earlier tool output pruned")
        || content.starts_with("[Pruned tool output:")
}

#[derive(Debug, Clone)]
struct ToolCallMeta {
    /// Human-readable short description (e.g. `read src/engine.rs:1-200`, `bash "cargo test"`).
    summary: String,
    /// Normalized file path touched by `read` / `edit` / `write` / `apply_patch`, if applicable.
    file_path: Option<String>,
    /// Additional normalized paths mutated by multi-file tools (`apply_patch`).
    extra_write_paths: Vec<String>,
    /// True if this call is a `read` (eligible to be marked superseded by a later read/edit/write).
    is_read: bool,
    /// Optional `(offset, limit)` range for `read` calls.
    read_range: Option<(Option<u64>, Option<u64>)>,
    /// True if this call mutates `file_path` (`edit`, `write`, `apply_patch`, or mutating `lsp`).
    is_write: bool,
    /// Normalized shell command string for `bash` calls (used to prioritize repeated test/build runs).
    bash_command: Option<String>,
}

fn normalize_meta_path(raw: &str) -> String {
    let slash = raw.trim().replace('\\', "/");
    slash.strip_prefix("./").unwrap_or(&slash).to_string()
}

fn extract_apply_patch_modified_paths(parsed: &Value) -> Vec<String> {
    if parsed
        .get("dry_run")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        return Vec::new();
    }
    let Some(raw_patch) = parsed.get("patch").and_then(Value::as_str) else {
        return Vec::new();
    };
    let Ok(ops) = crate::tools::parse_patch(raw_patch) else {
        return Vec::new();
    };
    let mut paths = Vec::new();
    let mut push_unique = |raw: &str| {
        let norm = normalize_meta_path(raw);
        if !norm.is_empty() && !paths.contains(&norm) {
            paths.push(norm);
        }
    };
    for op in ops {
        match op {
            crate::tools::PatchOp::Add { path, .. }
            | crate::tools::PatchOp::Delete { path } => push_unique(&path),
            crate::tools::PatchOp::Update { path, move_to, .. } => {
                push_unique(&path);
                if let Some(dest) = move_to {
                    push_unique(&dest);
                }
            }
        }
    }
    paths
}

/// Maps each message index `i` (for `role == "tool"`) to the metadata of the nearest preceding
/// assistant `tool_call` with matching `id`, so reused call IDs across turns (common on local
/// servers) never overwrite earlier turns' metadata or rewrite already-pruned KV-cached stubs.
fn build_tool_call_meta_by_index(messages: &[Value]) -> Vec<Option<ToolCallMeta>> {
    let mut latest_by_id: HashMap<String, ToolCallMeta> = HashMap::new();
    let mut out = vec![None; messages.len()];
    for (idx, msg) in messages.iter().enumerate() {
        match msg["role"].as_str() {
            Some("assistant") => {
                let Some(calls) = msg["tool_calls"].as_array() else {
                    continue;
                };
                for call in calls {
                    let Some(id) = call["id"].as_str() else {
                        continue;
                    };
                    let name = call["function"]["name"].as_str().unwrap_or("tool");
                    let raw_args = call["function"]["arguments"].as_str().unwrap_or("");
                    let parsed = serde_json::from_str::<Value>(raw_args).ok();
                    let path = parsed
                        .as_ref()
                        .and_then(|v| v.get("path").and_then(Value::as_str))
                        .map(normalize_meta_path)
                        .filter(|s| !s.is_empty());

                    let meta = match name {
                        "read" => {
                            let offset = parsed
                                .as_ref()
                                .and_then(|v| v.get("offset").and_then(Value::as_u64));
                            let limit = parsed
                                .as_ref()
                                .and_then(|v| v.get("limit").and_then(Value::as_u64));
                            let range_suffix = match (offset, limit) {
                                (Some(o), Some(l)) => {
                                    format!(":{o}-{}", o.saturating_add(l).saturating_sub(1))
                                }
                                (Some(o), None) => format!(":{o}-"),
                                (None, Some(l)) => format!(":1-{l}"),
                                (None, None) => String::new(),
                            };
                            let batch_paths: Vec<String> = parsed
                                .as_ref()
                                .and_then(|v| v.get("paths").and_then(Value::as_array))
                                .map(|arr| {
                                    arr.iter()
                                        .filter_map(Value::as_str)
                                        .map(normalize_meta_path)
                                        .filter(|s| !s.is_empty())
                                        .collect()
                                })
                                .unwrap_or_default();
                            let (summary, file_path) = if let Some(p) = path {
                                (format!("read {p}{range_suffix}"), Some(p))
                            } else if !batch_paths.is_empty() {
                                let joined = if batch_paths.len() <= 3 {
                                    batch_paths.join(", ")
                                } else {
                                    format!(
                                        "{}, {} (+{} more)",
                                        batch_paths[0],
                                        batch_paths[1],
                                        batch_paths.len() - 2
                                    )
                                };
                                let single = (batch_paths.len() == 1)
                                    .then(|| batch_paths[0].clone());
                                (format!("read {joined}{range_suffix}"), single)
                            } else {
                                (format!("read ?{range_suffix}"), None)
                            };
                            ToolCallMeta {
                                summary,
                                file_path,
                                extra_write_paths: Vec::new(),
                                is_read: true,
                                read_range: Some((offset, limit)),
                                is_write: false,
                                bash_command: None,
                            }
                        }
                        "edit" | "write" => {
                            let target = path.as_deref().unwrap_or("?");
                            ToolCallMeta {
                                summary: format!("{name} {target}"),
                                file_path: path,
                                extra_write_paths: Vec::new(),
                                is_read: false,
                                read_range: None,
                                is_write: true,
                                bash_command: None,
                            }
                        }
                        "apply_patch" => {
                            let mut patched = parsed
                                .as_ref()
                                .map(extract_apply_patch_modified_paths)
                                .unwrap_or_default();
                            let summary = if patched.is_empty() {
                                "apply_patch".to_string()
                            } else if patched.len() == 1 {
                                format!("apply_patch {}", patched[0])
                            } else {
                                format!(
                                    "apply_patch {} (+{} more)",
                                    patched[0],
                                    patched.len() - 1
                                )
                            };
                            let first = if patched.is_empty() {
                                None
                            } else {
                                Some(patched.remove(0))
                            };
                            let is_write = first.is_some();
                            ToolCallMeta {
                                summary,
                                file_path: first,
                                extra_write_paths: patched,
                                is_read: false,
                                read_range: None,
                                is_write,
                                bash_command: None,
                            }
                        }
                        "grep" => {
                            let pattern = parsed
                                .as_ref()
                                .and_then(|v| v.get("pattern").and_then(Value::as_str))
                                .unwrap_or("");
                            let pat_clip: String = pattern.chars().take(40).collect();
                            let summary = match path.as_deref() {
                                Some(p) => format!("grep {pat_clip:?} in {p}"),
                                None => format!("grep {pat_clip:?}"),
                            };
                            ToolCallMeta {
                                summary,
                                file_path: None,
                                extra_write_paths: Vec::new(),
                                is_read: false,
                                read_range: None,
                                is_write: false,
                                bash_command: None,
                            }
                        }
                        "glob" => {
                            let pattern = parsed
                                .as_ref()
                                .and_then(|v| v.get("pattern").and_then(Value::as_str))
                                .unwrap_or("*");
                            ToolCallMeta {
                                summary: format!("glob {pattern}"),
                                file_path: None,
                                extra_write_paths: Vec::new(),
                                is_read: false,
                                read_range: None,
                                is_write: false,
                                bash_command: None,
                            }
                        }
                        "lsp" => {
                            let op = parsed
                                .as_ref()
                                .and_then(|v| {
                                    v.get("op")
                                        .or_else(|| v.get("action"))
                                        .and_then(Value::as_str)
                                })
                                .unwrap_or("query");
                            let is_write = crate::lsp::is_lsp_mutating_args(raw_args);
                            let summary = match path.as_deref() {
                                Some(p) => format!("lsp {op} {p}"),
                                None => format!("lsp {op}"),
                            };
                            ToolCallMeta {
                                summary,
                                file_path: if is_write { path } else { None },
                                extra_write_paths: Vec::new(),
                                is_read: false,
                                read_range: None,
                                is_write,
                                bash_command: None,
                            }
                        }
                        "bash" => {
                            let cmd = parsed
                                .as_ref()
                                .and_then(|v| v.get("command").and_then(Value::as_str))
                                .unwrap_or("")
                                .trim();
                            let norm_cmd = cmd.split_whitespace().collect::<Vec<_>>().join(" ");
                            let cmd_clip: String = cmd.chars().take(60).collect();
                            ToolCallMeta {
                                summary: format!("bash {cmd_clip:?}"),
                                file_path: None,
                                extra_write_paths: Vec::new(),
                                is_read: false,
                                read_range: None,
                                is_write: false,
                                bash_command: (!norm_cmd.is_empty()).then_some(norm_cmd),
                            }
                        }
                        "subagent" => {
                            let role = parsed
                                .as_ref()
                                .and_then(|v| v.get("role").and_then(Value::as_str))
                                .unwrap_or("research");
                            ToolCallMeta {
                                summary: format!("subagent ({role})"),
                                file_path: None,
                                extra_write_paths: Vec::new(),
                                is_read: false,
                                read_range: None,
                                is_write: false,
                                bash_command: None,
                            }
                        }
                        other => ToolCallMeta {
                            summary: other.to_string(),
                            file_path: None,
                            extra_write_paths: Vec::new(),
                            is_read: false,
                            read_range: None,
                            is_write: false,
                            bash_command: None,
                        },
                    };
                    latest_by_id.insert(id.to_string(), meta);
                }
            }
            Some("tool") => {
                if let Some(id) = msg["tool_call_id"].as_str()
                    && let Some(meta) = latest_by_id.get(id)
                {
                    out[idx] = Some(meta.clone());
                }
            }
            _ => {}
        }
    }
    out
}

fn extract_offload_path(content: &str) -> Option<&str> {
    const MARKER: &str = "lines) saved to ";
    let idx = content.rfind(MARKER)?;
    let rest = &content[idx + MARKER.len()..];
    let end = rest.find(" — use `read(")?;
    let path = rest[..end].trim();
    (!path.is_empty()).then_some(path)
}

/// Strips an optional `read` line-number gutter (`"  34 | code"` or `"34: code"` → `"code"`).
fn strip_read_gutter(line: &str) -> &str {
    let trimmed = line.trim_start();
    if let Some((num, rest)) = trimmed
        .split_once(" | ")
        .or_else(|| trimmed.split_once(": "))
        && !num.is_empty()
        && num.bytes().all(|b| b.is_ascii_digit())
    {
        return rest.trim();
    }
    trimmed
}

fn is_upper_const_assignment(code: &str) -> bool {
    let Some((lhs, _rhs)) = code.split_once('=').or_else(|| code.split_once(':')) else {
        return false;
    };
    let ident = lhs.trim();
    if ident.len() < 3 || ident.len() > 64 {
        return false;
    }
    let has_upper = ident.bytes().any(|b| b.is_ascii_uppercase());
    let valid_chars = ident
        .bytes()
        .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_');
    has_upper && valid_chars && (ident.contains('_') || ident.len() >= 4)
}

/// Deterministically extracts high-signal constant/value declarations (priority 1) and top-level
/// type/function signatures (priority 2) from a `read` tool output so critical facts survive
/// Stage 1 pruning and Stage 2 compaction even on tight 16k local windows.
pub fn extract_key_fact_lines(content: &str, max_chars: usize) -> Vec<String> {
    const CONST_PREFIXES: &[&str] = &[
        "pub const ",
        "pub(crate) const ",
        "pub(super) const ",
        "const ",
        "pub static ",
        "pub(crate) static ",
        "pub(super) static ",
        "static ",
        "export const ",
        "#define ",
    ];
    const DEF_PREFIXES: &[&str] = &[
        "pub struct ",
        "pub enum ",
        "pub trait ",
        "pub fn ",
        "pub async fn ",
        "pub type ",
        "pub(crate) struct ",
        "pub(crate) enum ",
        "pub(crate) trait ",
        "pub(crate) fn ",
        "pub(crate) async fn ",
        "pub(crate) type ",
        "pub(super) fn ",
        "pub(super) async fn ",
        "impl ",
        "struct ",
        "enum ",
        "trait ",
        "fn ",
        "async fn ",
        "class ",
        "def ",
        "async def ",
        "export function ",
        "export async function ",
        "export type ",
        "export class ",
        "export interface ",
        "interface ",
        "func ",
    ];

    let mut priority1: Vec<String> = Vec::new();
    let mut priority2: Vec<String> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();

    for raw_line in content.lines() {
        let code = strip_read_gutter(raw_line);
        if code.is_empty()
            || code.starts_with("//")
            || code.starts_with('#') && !code.starts_with("#define ")
            || code.starts_with('*')
            || code.starts_with('[')
        {
            continue;
        }
        let is_p1 = CONST_PREFIXES.iter().any(|p| code.starts_with(p))
            || is_upper_const_assignment(code);
        let is_p2 = !is_p1 && DEF_PREFIXES.iter().any(|p| code.starts_with(p));
        if !is_p1 && !is_p2 {
            continue;
        }
        let clipped: String = code.chars().take(110).collect();
        let entry = clipped.trim_end().to_string();
        if !seen.insert(entry.clone()) {
            continue;
        }
        if is_p1 {
            priority1.push(entry);
        } else if priority2.len() < 12 {
            priority2.push(entry);
        }
    }

    let mut out = Vec::new();
    let mut used = 0usize;
    for item in priority1.into_iter().chain(priority2) {
        let cost = item.len() + if out.is_empty() { 0 } else { 3 };
        if !out.is_empty() && used + cost > max_chars {
            break;
        }
        used += cost;
        out.push(item);
        if out.len() >= 10 {
            break;
        }
    }
    out
}

/// Zero-allocation ASCII case-insensitive substring check (`needle` must be lowercase ASCII).
#[inline]
fn contains_ascii_ci(haystack: &str, needle_lower: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle_lower.as_bytes();
    if n.is_empty() {
        return true;
    }
    if h.len() < n.len() {
        return false;
    }
    let first = n[0];
    let limit = h.len() - n.len();
    for i in 0..=limit {
        if h[i].to_ascii_lowercase() == first
            && h[i..i + n.len()].eq_ignore_ascii_case(n)
        {
            return true;
        }
    }
    false
}

#[inline]
fn starts_with_ascii_ci(haystack: &str, prefix_lower: &str) -> bool {
    let h = haystack.as_bytes();
    let p = prefix_lower.as_bytes();
    h.len() >= p.len() && h[..p.len()].eq_ignore_ascii_case(p)
}

fn is_diagnostic_line(line: &str) -> bool {
    const SPECIFIC_MARKERS: &[&str] = &[
        "error:",
        "error[",
        "fatal:",
        "fail:",
        "fail ",
        "panic",
        "panicked at",
        "traceback",
        "assertionerror",
        "assertion failed",
        "exception:",
        "undefined reference",
        "segmentation fault",
        "timed out",
        "command was stopped",
    ];
    if SPECIFIC_MARKERS
        .iter()
        .any(|m| contains_ascii_ci(line, m))
    {
        return true;
    }
    if contains_ascii_ci(line, "failed")
        && !contains_ascii_ci(line, "0 failed")
        && !starts_with_ascii_ci(line.trim_start(), "test result: ok.")
    {
        return true;
    }
    if crate::tools::is_bash_failure_status_line(line) {
        return true;
    }
    false
}

/// Extracts high-signal error/failure lines and trailing summary lines from a `bash` or error
/// tool output so Stage 1 pruning preserves what failed (compiler errors, failing test names,
/// exit status) instead of only keeping the uninformative first line.
///
/// When `require_diagnostic` is `true`, returns `None` if no diagnostic lines are present so
/// callers avoid scanning `content` twice.
fn extract_bash_or_error_tail_inner(
    content: &str,
    max_chars: usize,
    require_diagnostic: bool,
) -> Option<String> {
    let lines: Vec<&str> = content
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if lines.is_empty() {
        return None;
    }

    // Prioritize up to 3 diagnostic/error lines (first + last two) in a single scan.
    let mut diag_indices: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter_map(|(i, l)| is_diagnostic_line(l).then_some(i))
        .collect();
    let had_diag = !diag_indices.is_empty();
    if require_diagnostic && !had_diag {
        return None;
    }
    if diag_indices.len() > 3 {
        let first = diag_indices[0];
        let last_two = [
            diag_indices[diag_indices.len() - 2],
            diag_indices[diag_indices.len() - 1],
        ];
        diag_indices = vec![first, last_two[0], last_two[1]];
    }

    let mut picked: Vec<String> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut push_line = |raw: &str| {
        let clipped: String = raw.chars().take(110).collect();
        let entry = clipped.trim_end().to_string();
        if !entry.is_empty() && seen.insert(entry.clone()) {
            picked.push(entry);
        }
    };

    for idx in diag_indices {
        push_line(lines[idx]);
    }

    // Always include the trailing 1–2 non-empty lines (typically exit status / test summary).
    let tail_take = if had_diag { 2 } else { 3 };
    let tail_start = lines.len().saturating_sub(tail_take);
    for &line in &lines[tail_start..] {
        push_line(line);
    }

    let mut out = String::new();
    for item in picked {
        let sep = if out.is_empty() { "" } else { " | " };
        if !out.is_empty() && out.len() + sep.len() + item.len() > max_chars {
            break;
        }
        out.push_str(sep);
        out.push_str(&item);
    }
    (!out.is_empty()).then_some(out)
}

fn extract_bash_or_error_tail(content: &str, max_chars: usize) -> Option<String> {
    extract_bash_or_error_tail_inner(content, max_chars, false)
}

fn format_pruned_stub(meta: Option<&ToolCallMeta>, content: &str) -> String {
    let preview: String = content
        .lines()
        .next()
        .unwrap_or("")
        .chars()
        .take(STUB_PREVIEW_CHARS)
        .collect();
    if let Some(m) = meta {
        if let Some(offload) = extract_offload_path(content) {
            if m.bash_command.is_some()
                && let Some(tail) = extract_bash_or_error_tail(content, 200)
            {
                return format!(
                    "[Earlier tool output pruned: {} ({} chars; full output at {offload}). Tail/errors: {tail}. Re-run or `read` if needed.]",
                    m.summary,
                    content.len()
                );
            }
            return format!(
                "[Earlier tool output pruned: {} ({} chars; full output at {offload}). Re-run or `read` if needed.]",
                m.summary,
                content.len()
            );
        }
        if m.is_read {
            let facts = extract_key_fact_lines(content, 380);
            if !facts.is_empty() {
                return format!(
                    "[Earlier tool output pruned: {} ({} chars). Key defs: {}. Re-run if needed.]",
                    m.summary,
                    content.len(),
                    facts.join(" ; ")
                );
            }
        }
        let require_diag = m.bash_command.is_none() && !content.starts_with("Error:");
        if let Some(tail) = extract_bash_or_error_tail_inner(content, 340, require_diag) {
            return format!(
                "[Earlier tool output pruned: {} ({} chars). Tail/errors: {tail}. Re-run if needed.]",
                m.summary,
                content.len(),
            );
        }
        return format!(
            "[Earlier tool output pruned: {} ({} chars). First line: {:?}. Re-run if needed.]",
            m.summary,
            content.len(),
            preview
        );
    }
    format!(
        "[Earlier tool output pruned to save context ({} chars). First line: {:?}. Re-run tool if needed.]",
        content.len(),
        preview
    )
}

/// Converts an optional `(offset, limit)` pair into a closed `[start, end]` line span.
fn read_line_span(range: (Option<u64>, Option<u64>)) -> (u64, u64) {
    let start = range.0.unwrap_or(1).max(1);
    let end = match range.1 {
        Some(lim) => start.saturating_add(lim.max(1)).saturating_sub(1),
        None => u64::MAX,
    };
    (start, end)
}

/// Identifies indices of older `read` tool messages whose file/range was superseded by a later
/// overlapping/superset `read` or `edit`/`write` of that file, as well as repeated identical `bash`
/// commands (e.g. earlier `cargo test` / `make test` runs).
fn find_superseded_tool_indices(
    tool_indices: &[usize],
    call_meta: &[Option<ToolCallMeta>],
) -> BTreeSet<usize> {
    let mut superseded = BTreeSet::new();
    let mut seen_writes: BTreeSet<String> = BTreeSet::new();
    let mut seen_reads: HashMap<String, Vec<(u64, u64)>> = HashMap::new();
    let mut seen_bash: BTreeSet<String> = BTreeSet::new();

    for &idx in tool_indices.iter().rev() {
        let Some(meta) = call_meta.get(idx).and_then(Option::as_ref) else {
            continue;
        };
        if let Some(cmd) = meta.bash_command.as_ref() {
            if !seen_bash.insert(cmd.clone()) {
                superseded.insert(idx);
            }
            continue;
        }
        let Some(path) = meta.file_path.as_ref() else {
            continue;
        };
        if meta.is_write {
            seen_writes.insert(path.clone());
            for extra in &meta.extra_write_paths {
                seen_writes.insert(extra.clone());
            }
        } else if meta.is_read {
            let span = read_line_span(meta.read_range.unwrap_or((None, None)));
            let covered_by_later_read = seen_reads
                .get(path)
                .is_some_and(|later| later.iter().any(|&(ls, le)| ls <= span.0 && span.1 <= le));
            if seen_writes.contains(path) || covered_by_later_read {
                superseded.insert(idx);
            } else {
                seen_reads.entry(path.clone()).or_default().push(span);
            }
        }
    }
    superseded
}

/// Stage 1 (KV-cache-friendly discrete epochs with hysteresis):
///
/// 1. Deterministically re-applies stubs for every `tool_call_id` already pruned in earlier
///    epochs so the prompt prefix stays byte-for-byte identical between epochs.
/// 2. Only triggers a new pruning epoch when estimated tokens cross `budget.prune_threshold()`
///    (e.g. 65% on local windows, 82% on >=100k windows), batch-pruning eligible older tool
///    outputs (superseded file reads first, then oldest-first) down to `budget.prune_target()`
///    in one shot so subsequent steps enjoy uninterrupted KV-cache prefix hits.
fn tool_content_for_pruning(content: &Value) -> Option<(std::borrow::Cow<'_, str>, bool)> {
    match content {
        Value::String(s) if !is_pruned_stub(s) => Some((std::borrow::Cow::Borrowed(s.as_str()), false)),
        Value::Array(parts) => {
            let mut summary = String::new();
            let mut has_image = false;
            for part in parts {
                if let Some(t) = part.get("text").and_then(Value::as_str) {
                    if !summary.is_empty() {
                        summary.push(' ');
                    }
                    summary.push_str(t);
                } else if matches!(
                    part.get("type").and_then(Value::as_str),
                    Some("image_url" | "input_image")
                ) {
                    has_image = true;
                }
            }
            if has_image {
                if summary.is_empty() {
                    summary = "[Image tool output]".into();
                }
                Some((std::borrow::Cow::Owned(summary), true))
            } else if !summary.is_empty() && !is_pruned_stub(&summary) {
                Some((std::borrow::Cow::Owned(summary), false))
            } else {
                None
            }
        }
        _ => None,
    }
}

pub fn apply_pruning_epoch(
    system: &Value,
    messages: &mut [Value],
    tools: &[Value],
    budget: &ContextBudget,
    state: &mut PruneState,
) -> PruneReport {
    apply_pruning_epoch_with_calibrator(system, messages, tools, budget, state, None).0
}

/// Calibrator-aware variant of [`apply_pruning_epoch`] that also returns the updated raw
/// `estimate_request_tokens` count so callers don't re-walk the prompt immediately afterward.
pub(crate) fn apply_pruning_epoch_with_calibrator(
    system: &Value,
    messages: &mut [Value],
    tools: &[Value],
    budget: &ContextBudget,
    state: &mut PruneState,
    calibrator: Option<&TokenCalibrator>,
) -> (PruneReport, u64) {
    apply_pruning_epoch_with_observed(system, messages, tools, budget, state, calibrator, None)
}

fn is_prunable_tool_content(content: &Value) -> bool {
    match content {
        Value::String(s) => !is_pruned_stub(s),
        Value::Array(parts) => {
            let mut first_text: Option<&str> = None;
            let mut multiple_text = false;
            for part in parts {
                if let Some(t) = part.get("text").and_then(Value::as_str) {
                    if first_text.is_none() {
                        first_text = Some(t);
                    } else {
                        multiple_text = true;
                    }
                } else if matches!(
                    part.get("type").and_then(Value::as_str),
                    Some("image_url" | "input_image")
                ) {
                    return true;
                }
            }
            let Some(first) = first_text else {
                return false;
            };
            if !multiple_text {
                return !first.is_empty() && !is_pruned_stub(first);
            }
            tool_content_for_pruning(content).is_some()
        }
        _ => false,
    }
}

/// Deterministically re-applies already-pruned tool output stubs and pruned assistant
/// `reasoning_content` removals from `state` onto `messages` without opening a new pruning epoch.
pub fn reapply_existing_pruning_stubs(
    messages: &mut [Value],
    budget: &ContextBudget,
    state: &PruneState,
) -> usize {
    if state.pruned_call_ids.is_empty() && state.pruned_reasoning_call_ids.is_empty() {
        return 0;
    }
    let tool_indices: Vec<usize> = if state.pruned_call_ids.is_empty() {
        Vec::new()
    } else {
        messages
            .iter()
            .enumerate()
            .filter_map(|(i, m)| (m["role"].as_str() == Some("tool")).then_some(i))
            .collect()
    };
    let asst_indices: Vec<usize> = if state.pruned_reasoning_call_ids.is_empty() {
        Vec::new()
    } else {
        messages
            .iter()
            .enumerate()
            .filter_map(|(i, m)| assistant_reasoning_key(m).map(|_| i))
            .collect()
    };
    let mut meta_by_idx = None;
    reapply_existing_pruning_stubs_detailed(
        messages,
        budget,
        state,
        &tool_indices,
        &asst_indices,
        &mut meta_by_idx,
        None,
    )
    .0
}

fn reapply_existing_pruning_stubs_detailed(
    messages: &mut [Value],
    budget: &ContextBudget,
    state: &PruneState,
    tool_indices: &[usize],
    asst_indices: &[usize],
    meta_by_idx: &mut Option<Vec<Option<ToolCallMeta>>>,
    mut new_stub_cache_entries: Option<&mut Vec<(String, String)>>,
) -> (usize, usize) {
    let mut total_stubbed = 0usize;
    if !state.pruned_call_ids.is_empty() && !tool_indices.is_empty() {
        let cutoff = tool_indices.len().saturating_sub(budget.keep_recent_tools);
        let protected_start_idx = tool_indices.get(cutoff).copied().unwrap_or(usize::MAX);
        // Only count IDs present in `state.pruned_call_ids`, borrowing keys from `state` (zero alloc).
        let mut id_counts: HashMap<&str, usize> =
            HashMap::with_capacity(state.pruned_call_ids.len());
        for &idx in tool_indices {
            if let Some(call_id) = messages[idx]["tool_call_id"].as_str()
                && let Some(key) = state.pruned_call_ids.get(call_id)
            {
                *id_counts.entry(key.as_str()).or_insert(0) += 1;
            }
        }
        for &idx in tool_indices {
            let Some(call_id) = messages[idx]["tool_call_id"].as_str() else {
                continue;
            };
            let Some(&count) = id_counts.get(call_id) else {
                continue;
            };
            if idx >= protected_start_idx && count > 1 {
                continue;
            }
            // Reuse cached stub directly for unique call IDs without building tool metadata or
            // re-scanning tool output content.
            if count == 1
                && let Some(cached_stub) = state.stub_cache.get(call_id)
            {
                if is_prunable_tool_content(&messages[idx]["content"]) {
                    messages[idx]["content"] = Value::String(cached_stub.clone());
                    total_stubbed += 1;
                }
                continue;
            }
            if let Some(stub) = {
                let meta = meta_by_idx.get_or_insert_with(|| build_tool_call_meta_by_index(messages));
                tool_content_for_pruning(&messages[idx]["content"])
                    .map(|(content, _)| format_pruned_stub(meta[idx].as_ref(), &content))
            } {
                if count == 1
                    && let Some(updates) = new_stub_cache_entries.as_deref_mut()
                {
                    updates.push((call_id.to_string(), stub.clone()));
                }
                messages[idx]["content"] = Value::String(stub);
                total_stubbed += 1;
            }
        }
    }

    let mut total_pruned_reasoning = 0usize;
    if !state.pruned_reasoning_call_ids.is_empty() && !asst_indices.is_empty() {
        let asst_cutoff = asst_indices
            .len()
            .saturating_sub(budget.keep_recent_reasoning);
        let protected_asst_start = asst_indices.get(asst_cutoff).copied().unwrap_or(usize::MAX);
        let mut asst_id_counts: HashMap<&str, usize> =
            HashMap::with_capacity(state.pruned_reasoning_call_ids.len());
        for &idx in asst_indices {
            if let Some(key) = assistant_reasoning_key(&messages[idx])
                && let Some(stored) = state.pruned_reasoning_call_ids.get(key)
            {
                *asst_id_counts.entry(stored.as_str()).or_insert(0) += 1;
            }
        }
        for &idx in asst_indices {
            let Some(key) = assistant_reasoning_key(&messages[idx]) else {
                continue;
            };
            let Some(&count) = asst_id_counts.get(key) else {
                continue;
            };
            if idx >= protected_asst_start && count > 1 {
                continue;
            }
            if messages[idx]
                .as_object_mut()
                .and_then(|o| o.remove("reasoning_content"))
                .is_some()
            {
                total_pruned_reasoning += 1;
            }
        }
    }

    (total_stubbed, total_pruned_reasoning)
}

/// Extended variant accepting the last server-reported prompt token count so Stage 1 pruning
/// triggers reliably before Stage 2 compaction even when actual server tokens exceed the
/// `TokenCalibrator`-clamped heuristic.
pub(crate) fn apply_pruning_epoch_with_observed(
    system: &Value,
    messages: &mut [Value],
    tools: &[Value],
    budget: &ContextBudget,
    state: &mut PruneState,
    calibrator: Option<&TokenCalibrator>,
    observed_prompt_tokens: Option<u64>,
) -> (PruneReport, u64) {
    let adjust = |raw: u64| calibrator.map_or(raw, |c| c.adjust(raw));

    let tool_indices: Vec<usize> = messages
        .iter()
        .enumerate()
        .filter_map(|(i, m)| (m["role"].as_str() == Some("tool")).then_some(i))
        .collect();
    let cutoff = tool_indices.len().saturating_sub(budget.keep_recent_tools);

    let asst_indices: Vec<usize> = messages
        .iter()
        .enumerate()
        .filter_map(|(i, m)| assistant_reasoning_key(m).map(|_| i))
        .collect();
    let asst_cutoff = asst_indices
        .len()
        .saturating_sub(budget.keep_recent_reasoning);

    // 1. Deterministically re-apply already-pruned tool outputs and assistant reasoning removals
    //    so the prefix never drifts between pruning epochs, sharing `meta_by_idx` lazily so
    //    `build_tool_call_meta_by_index` never runs more than once per step.
    let mut meta_by_idx: Option<Vec<Option<ToolCallMeta>>> = None;
    let mut stub_cache_updates: Vec<(String, String)> = Vec::new();
    let (mut total_stubbed, mut total_pruned_reasoning) = reapply_existing_pruning_stubs_detailed(
        messages,
        budget,
        state,
        &tool_indices,
        &asst_indices,
        &mut meta_by_idx,
        Some(&mut stub_cache_updates),
    );
    if !stub_cache_updates.is_empty() {
        state.stub_cache.extend(stub_cache_updates);
    }

    // 2. Hysteresis check: only open a new epoch if we crossed the high-water threshold
    //    and have at least one eligible tool message or older assistant reasoning turn outside
    //    the protected recent tail.
    let current_raw_tokens = estimate_request_tokens(system, messages, tools);
    let effective_before = observed_prompt_tokens
        .map_or_else(|| adjust(current_raw_tokens), |obs| obs.max(adjust(current_raw_tokens)));
    if effective_before < budget.prune_threshold() || (cutoff == 0 && asst_cutoff == 0) {
        return (
            PruneReport {
                epoch_triggered: false,
                newly_pruned: 0,
                total_stubbed,
                newly_pruned_reasoning: 0,
                total_pruned_reasoning,
                epoch: state.epoch,
            },
            current_raw_tokens,
        );
    }

    let meta_by_idx = meta_by_idx.get_or_insert_with(|| build_tool_call_meta_by_index(messages));
    let target = budget.prune_target();
    let min_savings = budget.min_prune_epoch_savings();
    let superseded = find_superseded_tool_indices(&tool_indices, meta_by_idx);

    let mut superseded_candidates: Vec<usize> = Vec::new();
    let mut regular_candidates: Vec<usize> = Vec::new();
    for &idx in &tool_indices[..cutoff] {
        if superseded.contains(&idx) {
            superseded_candidates.push(idx);
        } else {
            regular_candidates.push(idx);
        }
    }

    // 3. Plan the pruning batch before mutating `messages` or `state` so futile / low-yield
    //    prunes never invalidate the server's KV prefix cache turn-after-turn when non-prunable
    //    context hovers near `prune_threshold()`.
    //
    //    Priority order:
    //    a) Superseded tool outputs (stale reads of edited/re-read files, earlier repeated `bash`).
    //    b) Older assistant `reasoning_content` outside the protected recent `K` turns (cleared in
    //       the same epoch so KV-cache invalidation happens once with maximum hysteresis headroom).
    //    c) Remaining older non-superseded tool outputs (oldest-first) only if still above `target`.
    struct PlannedPrune {
        idx: usize,
        call_id: Option<String>,
        new_val: Value,
    }
    struct PlannedReasoningPrune {
        idx: usize,
        key: String,
    }
    let mut planned: Vec<PlannedPrune> = Vec::new();
    let mut planned_reasoning: Vec<PlannedReasoningPrune> = Vec::new();
    let mut planned_raw_tokens = current_raw_tokens;
    let mut planned_effective = effective_before;

    let plan_tool_idx = |idx: usize,
                             planned: &mut Vec<PlannedPrune>,
                             planned_raw_tokens: &mut u64,
                             planned_effective: &mut u64| {
        let Some((content, has_image)) = tool_content_for_pruning(&messages[idx]["content"]) else {
            return;
        };
        if !has_image && content.len() < MIN_PRUNABLE_CHARS {
            return;
        }
        let meta = meta_by_idx[idx].as_ref();
        let stub = format_pruned_stub(meta, &content);
        if !has_image && stub.len() >= content.len() {
            return;
        }
        let old_tokens = estimate_value_tokens(&messages[idx]["content"]);
        let new_val = Value::String(stub);
        let new_tokens = estimate_value_tokens(&new_val);
        if !has_image && new_tokens >= old_tokens {
            return;
        }
        let call_id = messages[idx]["tool_call_id"].as_str().map(str::to_string);
        let saved_raw = old_tokens.saturating_sub(new_tokens);
        *planned_raw_tokens = planned_raw_tokens
            .saturating_sub(old_tokens)
            .saturating_add(new_tokens);
        *planned_effective = planned_effective
            .saturating_sub(adjust(saved_raw))
            .max(adjust(*planned_raw_tokens));
        planned.push(PlannedPrune {
            idx,
            call_id,
            new_val,
        });
    };

    // Pass 1: Superseded tool outputs (oldest→newest).
    for idx in superseded_candidates {
        plan_tool_idx(idx, &mut planned, &mut planned_raw_tokens, &mut planned_effective);
        if planned_effective <= target {
            break;
        }
    }

    // Pass 2: Older assistant `reasoning_content` outside the protected `keep_recent_reasoning` tail.
    for &idx in &asst_indices[..asst_cutoff] {
        let Some(rc) = messages[idx]
            .get("reasoning_content")
            .and_then(Value::as_str)
            .filter(|s| s.len() >= MIN_PRUNABLE_REASONING_CHARS)
        else {
            continue;
        };
        let Some(key) = assistant_reasoning_key(&messages[idx]) else {
            continue;
        };
        let saved_raw = estimate_reasoning_entry_tokens(rc);
        planned_raw_tokens = planned_raw_tokens.saturating_sub(saved_raw);
        planned_effective = planned_effective
            .saturating_sub(adjust(saved_raw))
            .max(adjust(planned_raw_tokens));
        planned_reasoning.push(PlannedReasoningPrune {
            idx,
            key: key.to_string(),
        });
    }

    // Pass 3: Remaining older tool outputs (oldest→newest) if still above `target`.
    if planned_effective > target {
        for idx in regular_candidates {
            plan_tool_idx(idx, &mut planned, &mut planned_raw_tokens, &mut planned_effective);
            if planned_effective <= target {
                break;
            }
        }
    }

    let saved_effective = effective_before.saturating_sub(planned_effective);
    let compact_threshold = budget.compact_threshold();
    let reached_target = planned_effective <= target;
    let meets_batch_yield = saved_effective >= min_savings;
    let averts_compaction = effective_before >= compact_threshold
        && planned_effective < compact_threshold
        && saved_effective >= (min_savings.saturating_mul(3)) / 4
        && compact_threshold.saturating_sub(planned_effective) >= min_savings / 2;

    if (planned.is_empty() && planned_reasoning.is_empty())
        || !(reached_target || meets_batch_yield || averts_compaction)
    {
        return (
            PruneReport {
                epoch_triggered: false,
                newly_pruned: 0,
                total_stubbed,
                newly_pruned_reasoning: 0,
                total_pruned_reasoning,
                epoch: state.epoch,
            },
            current_raw_tokens,
        );
    }

    let newly_pruned = planned.len();
    if !planned.is_empty() {
        let mut tool_id_counts: HashMap<String, usize> = HashMap::new();
        for &idx in &tool_indices {
            if let Some(call_id) = messages[idx]["tool_call_id"].as_str() {
                *tool_id_counts.entry(call_id.to_string()).or_insert(0) += 1;
            }
        }
        for item in planned {
            if let Some(id) = item.call_id {
                if tool_id_counts.get(&id).copied().unwrap_or(0) == 1
                    && let Some(stub) = item.new_val.as_str()
                {
                    state.stub_cache.insert(id.clone(), stub.to_string());
                }
                state.pruned_call_ids.insert(id);
            }
            messages[item.idx]["content"] = item.new_val;
        }
    }
    let newly_pruned_reasoning = planned_reasoning.len();
    for item in planned_reasoning {
        state.pruned_reasoning_call_ids.insert(item.key);
        if let Some(obj) = messages[item.idx].as_object_mut() {
            obj.remove("reasoning_content");
        }
    }
    state.epoch += 1;
    total_stubbed += newly_pruned;
    total_pruned_reasoning += newly_pruned_reasoning;

    (
        PruneReport {
            epoch_triggered: true,
            newly_pruned,
            total_stubbed,
            newly_pruned_reasoning,
            total_pruned_reasoning,
            epoch: state.epoch,
        },
        planned_raw_tokens,
    )
}

/// Stage 1 (stateless single-shot helper): Replaces large stale `role: "tool"` outputs
/// (older than `budget.keep_recent_tools`) with compact stubs when the estimated prompt exceeds
/// `budget.prune_threshold()`. Returns the number of tool messages pruned.
pub fn prune_stale_tool_outputs(
    system: &Value,
    messages: &mut [Value],
    tools: &[Value],
    budget: &ContextBudget,
) -> usize {
    let mut state = PruneState::default();
    apply_pruning_epoch(system, messages, tools, budget, &mut state).newly_pruned
}

/// Aggressive emergency Stage 1 pruning used when the model server rejects a prompt for exceeding
/// its real context window. Stubs every large tool output except the single most recent tool reply.
pub fn emergency_prune_tool_outputs(messages: &mut [Value], state: &mut PruneState) -> usize {
    let call_meta = build_tool_call_meta_by_index(messages);
    let tool_indices: Vec<usize> = messages
        .iter()
        .enumerate()
        .filter_map(|(i, m)| (m["role"].as_str() == Some("tool")).then_some(i))
        .collect();
    let cutoff = tool_indices.len().saturating_sub(1);
    let mut newly_pruned = 0usize;

    let mut tool_id_counts: HashMap<String, usize> = HashMap::new();
    for &idx in &tool_indices {
        if let Some(call_id) = messages[idx]["tool_call_id"].as_str() {
            *tool_id_counts.entry(call_id.to_string()).or_insert(0) += 1;
        }
    }

    for &idx in &tool_indices[..cutoff] {
        let Some((content, has_image)) = tool_content_for_pruning(&messages[idx]["content"]) else {
            continue;
        };
        if !has_image && content.len() < 240 {
            continue;
        }
        let call_id = messages[idx]["tool_call_id"].as_str().map(str::to_string);
        let meta = call_meta[idx].as_ref();
        let stub = format_pruned_stub(meta, &content);
        // Never inflate a short tool output with a longer stub during emergency pruning.
        if !has_image && stub.len() >= content.len() {
            continue;
        }
        if let Some(id) = call_id {
            if tool_id_counts.get(&id).copied().unwrap_or(0) == 1 {
                state.stub_cache.insert(id.clone(), stub.clone());
            }
            state.pruned_call_ids.insert(id);
        }
        messages[idx]["content"] = Value::String(stub);
        newly_pruned += 1;
    }

    let asst_indices: Vec<usize> = messages
        .iter()
        .enumerate()
        .filter_map(|(i, m)| assistant_reasoning_key(m).map(|_| i))
        .collect();
    let asst_cutoff = asst_indices.len().saturating_sub(1);
    for &idx in &asst_indices[..asst_cutoff] {
        let has_rc = messages[idx]
            .get("reasoning_content")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty());
        if !has_rc {
            continue;
        }
        if let Some(key) = assistant_reasoning_key(&messages[idx]).map(str::to_string) {
            state.pruned_reasoning_call_ids.insert(key);
        }
        if let Some(obj) = messages[idx].as_object_mut() {
            obj.remove("reasoning_content");
        }
        newly_pruned += 1;
    }

    if newly_pruned > 0 {
        state.epoch += 1;
    }
    newly_pruned
}

/// Deterministic zero-LLM-call fallback summary used if an emergency compaction summary request
/// itself fails or overflows the model's context window.
pub fn fallback_extractive_summary(chat: &Chat, split_index: usize) -> String {
    let end = split_index.min(chat.messages.len());
    let clear_start = chat.clear_before_index.unwrap_or(0).min(end);
    let start = chat.active_start_index().min(end);
    let mut out = String::new();
    if let Some(prev) = &chat.compaction
        && (chat.clear_before_index.is_none() || prev.before_index > clear_start)
    {
        out.push_str(crate::tools::clip(prev.summary.trim(), 1_500).as_str());
        out.push_str("\n\n");
    }
    out.push_str("## Compacted earlier turns (automatic fallback)\n");
    for msg in &chat.messages[start..end] {
        let role = msg["role"].as_str().unwrap_or("");
        match role {
            "user" => {
                if let Some(text) = crate::chat::user_message_title_source(&msg["content"]) {
                    out.push_str(&format!("- User: {}\n", crate::tools::clip(&text, 240)));
                }
            }
            "assistant" => {
                if let Some(text) = msg["content"].as_str()
                    && !text.trim().is_empty()
                {
                    out.push_str(&format!("- Assistant: {}\n", crate::tools::clip(text.trim(), 240)));
                }
                if let Some(calls) = msg["tool_calls"].as_array() {
                    let names: Vec<&str> = calls
                        .iter()
                        .filter_map(|c| c["function"]["name"].as_str())
                        .collect();
                    if !names.is_empty() {
                        out.push_str(&format!("- Tools called: {}\n", names.join(", ")));
                    }
                }
            }
            "tool" => {
                if let Some(text) = msg["content"].as_str() {
                    let facts = extract_key_fact_lines(text, 320);
                    if !facts.is_empty() {
                        let first = text.lines().next().unwrap_or("").trim();
                        let label: String = first.chars().take(80).collect();
                        out.push_str(&format!("- Tool ({label}): {}\n", facts.join(" ; ")));
                    }
                }
            }
            _ => {}
        }
        if out.len() >= 4_000 {
            out.push_str("- … (earlier details omitted to fit context window)\n");
            break;
        }
    }
    out
}

/// Computed compaction cut point, split-turn metadata, and cumulative file operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactionPlan {
    /// Index in `chat.messages` where the retained tail begins (`before_index`).
    pub split_index: usize,
    /// True when `split_index` lands inside an in-progress user turn rather than at a `user`
    /// message boundary.
    pub is_split_turn: bool,
    /// Index of the originating `user` message for the active turn when `is_split_turn` is true.
    pub turn_user_index: Option<usize>,
    /// Cumulative sorted files read (and not modified) across compacted turns.
    pub read_files: Vec<String>,
    /// Cumulative sorted files written or edited across compacted turns.
    pub modified_files: Vec<String>,
}

/// Deterministically extracts cumulative `(read_files, modified_files)` from prior compaction
/// metadata plus `chat.messages[start..split_index]`. Files that were modified are placed only in
/// `modified_files` so paths aren't duplicated across both lists.
pub fn collect_compacted_files(chat: &Chat, split_index: usize) -> (Vec<String>, Vec<String>) {
    let mut read_set: BTreeSet<String> = BTreeSet::new();
    let mut modified_set: BTreeSet<String> = BTreeSet::new();
    let end = split_index.min(chat.messages.len());
    let clear_start = chat.clear_before_index.unwrap_or(0).min(end);
    if let Some(prev) = &chat.compaction
        && (chat.clear_before_index.is_none() || prev.before_index > clear_start)
    {
        read_set.extend(
            prev.read_files
                .iter()
                .map(|p| normalize_meta_path(p))
                .filter(|p| !p.is_empty()),
        );
        modified_set.extend(
            prev.modified_files
                .iter()
                .map(|p| normalize_meta_path(p))
                .filter(|p| !p.is_empty()),
        );
    }
    let start = chat.active_start_index().min(end);
    for msg in &chat.messages[start..end] {
        if msg["role"].as_str() != Some("assistant") {
            continue;
        }
        let Some(calls) = msg["tool_calls"].as_array() else {
            continue;
        };
        for call in calls {
            let name = call["function"]["name"].as_str().unwrap_or("");
            let raw_args = call["function"]["arguments"].as_str().unwrap_or("");
            let Some(parsed) = crate::wire::parse_tool_args_object(raw_args) else {
                continue;
            };
            match name {
                "read" => {
                    if let Some(path) = parsed
                        .get("path")
                        .and_then(Value::as_str)
                        .map(normalize_meta_path)
                        .filter(|s| !s.is_empty())
                    {
                        read_set.insert(path);
                    }
                    if let Some(paths) = parsed.get("paths").and_then(Value::as_array) {
                        for item in paths {
                            if let Some(path) = item
                                .as_str()
                                .map(normalize_meta_path)
                                .filter(|s| !s.is_empty())
                            {
                                read_set.insert(path);
                            }
                        }
                    }
                }
                "edit" | "write" => {
                    let Some(path) = parsed
                        .get("path")
                        .and_then(Value::as_str)
                        .map(normalize_meta_path)
                        .filter(|s| !s.is_empty())
                    else {
                        continue;
                    };
                    modified_set.insert(path);
                }
                "lsp" if crate::lsp::is_lsp_mutating_args(raw_args) => {
                    if let Some(path) = parsed
                        .get("path")
                        .and_then(Value::as_str)
                        .map(normalize_meta_path)
                        .filter(|s| !s.is_empty())
                    {
                        modified_set.insert(path);
                    }
                }
                "apply_patch" => {
                    for p in extract_apply_patch_modified_paths(&parsed) {
                        modified_set.insert(p);
                    }
                }
                "subagent" => {
                    let dry_run = parsed
                        .get("dry_run")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    if !dry_run
                        && let Some(patch) = parsed
                            .get("apply_patch")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                    {
                        modified_set.insert(format!("patch:{patch}"));
                    }
                }
                _ => {}
            }
        }
    }
    for path in &modified_set {
        read_set.remove(path);
    }
    (
        read_set.into_iter().collect(),
        modified_set.into_iter().collect(),
    )
}

/// Estimates wire-facing tokens for a persisted chat message, excluding UI-only metadata
/// (`entropy_display`, `entropy_meta`, `superviser_meta`, etc.) and stripped `reasoning`
/// so compaction retention budgets reflect actual model context rather than display diffs.
fn estimate_wire_message_tokens(msg: &Value) -> u64 {
    let Some(map) = msg.as_object() else {
        return estimate_value_tokens(msg);
    };
    map.iter()
        .filter(|(k, _)| {
            !matches!(
                k.as_str(),
                "entropy_display"
                    | "entropy_meta"
                    | "entropy_image_name"
                    | "superviser_meta"
                    | "reasoning_signature_wire"
                    | "reasoning_signature"
                    | "signature"
                    | "encrypted_content"
                    | "reasoning"
            )
        })
        .map(|(k, v)| (k.len() as u64).div_ceil(4) + estimate_value_tokens(v))
        .sum::<u64>()
        + 2
}

/// Estimates a wire message's tokens while accounting for already-applied Stage 1 pruning stubs
/// in `prune_state` and active-turn replayed `reasoning_content`, so compaction tail sizing
/// reflects actual outgoing prompt size without double-subtracting or undercounting reasoning.
fn estimate_pruned_wire_message_tokens(
    msg: &Value,
    prune_state: &PruneState,
    in_active_turn: bool,
) -> u64 {
    if msg["role"].as_str() == Some("tool")
        && let Some(cid) = msg["tool_call_id"].as_str()
        && prune_state.pruned_call_ids.contains(cid)
    {
        // Pruned stubs include optional key-def / error-tail excerpts (~340-480 chars ≈ 90-120 tok).
        return 110;
    }
    let mut tokens = estimate_wire_message_tokens(msg);
    let is_pruned_reasoning = assistant_reasoning_key(msg)
        .is_some_and(|rkey| prune_state.pruned_reasoning_call_ids.contains(rkey));
    let has_tool_calls = msg
        .get("tool_calls")
        .and_then(Value::as_array)
        .is_some_and(|arr| !arr.is_empty());
    // `estimate_wire_message_tokens` strips `reasoning`, which matches completed turns. Within the
    // active turn, assistant tool-call turns replay `reasoning` as `reasoning_content` unless
    // pruned in `prune_state`.
    if in_active_turn && msg["role"].as_str() == Some("assistant") && has_tool_calls {
        let already_counted_rc = msg.get("reasoning_content").and_then(Value::as_str);
        if is_pruned_reasoning {
            if let Some(rc) = already_counted_rc {
                let r_tok = (rc.len() as u64).div_ceil(4);
                tokens = tokens.saturating_sub(r_tok).max(1);
            }
        } else if already_counted_rc.is_none()
            && let Some(r) = msg.get("reasoning").and_then(Value::as_str)
            && !r.is_empty()
        {
            tokens = tokens.saturating_add((r.len() as u64).div_ceil(4) + 5);
        }
    } else if is_pruned_reasoning
        && let Some(rc) = msg.get("reasoning_content").and_then(Value::as_str)
    {
        let r_tok = (rc.len() as u64).div_ceil(4);
        tokens = tokens.saturating_sub(r_tok).max(1);
    }
    tokens
}

/// Chooses a token-budgeted compaction cut point in `chat.messages` keeping roughly
/// `keep_recent_tokens` (and at least `min_keep_messages` when possible) in the retained tail.
///
/// Guarantees:
/// - Never starts the retained tail on a `role: "tool"` message (preventing orphaned `tool_call_id`s).
/// - Compacts at least 2 messages (`split_index > start + 1`).
/// - Detects when the cut lands mid-turn (`is_split_turn`) and locates the originating user message.
/// - Deterministically computes cumulative `read_files` and `modified_files`.
pub fn plan_compaction(
    chat: &Chat,
    keep_recent_tokens: u64,
    min_keep_messages: usize,
) -> Option<CompactionPlan> {
    let start = chat.active_start_index();
    let total = chat.messages.len();
    let active_len = total.saturating_sub(start);
    if active_len <= 3 {
        return None;
    }

    let last_user_idx = (start..total)
        .rev()
        .find(|&i| chat.messages[i]["role"].as_str() == Some("user"));
    let is_active_turn_idx = |idx: usize| last_user_idx.is_none_or(|u| idx > u);

    let min_keep = min_keep_messages.max(1).min(active_len.saturating_sub(2));
    let mut kept_tokens = 0u64;
    let mut kept_msgs = 0usize;
    let mut split = total;

    for idx in (start..total).rev() {
        let msg_tokens = estimate_pruned_wire_message_tokens(
            &chat.messages[idx],
            &chat.prune_state,
            is_active_turn_idx(idx),
        );
        let would_exceed = kept_msgs >= min_keep && kept_tokens.saturating_add(msg_tokens) > keep_recent_tokens;
        if would_exceed {
            break;
        }
        kept_tokens = kept_tokens.saturating_add(msg_tokens);
        kept_msgs += 1;
        split = idx;
        if kept_msgs >= min_keep && kept_tokens >= keep_recent_tokens {
            break;
        }
    }

    // Never start the retained tail on a `tool` message (which would orphan its `tool_call_id`).
    // If walking backward across a large tool batch would blow past `keep_recent_tokens`, prefer
    // advancing forward past that tool run when a clean non-tool tail still remains.
    let orig_split = split;
    while split > start && chat.messages[split]["role"].as_str() == Some("tool") {
        split -= 1;
    }
    if split < orig_split {
        let back_tokens: u64 = (split..total)
            .map(|i| {
                estimate_pruned_wire_message_tokens(
                    &chat.messages[i],
                    &chat.prune_state,
                    is_active_turn_idx(i),
                )
            })
            .sum();
        if back_tokens > keep_recent_tokens {
            let mut fwd = orig_split;
            while fwd < total && chat.messages[fwd]["role"].as_str() == Some("tool") {
                fwd += 1;
            }
            if fwd > start + 1 && fwd < total {
                split = fwd;
            }
        }
    }

    // If the token budget wanted to keep nearly everything (e.g. emergency compaction on a
    // tight window or manual `/compact`), fall back to keeping `min_keep` safe trailing messages.
    if split <= start + 1 {
        let initial_fallback = total.saturating_sub(min_keep);
        let mut fallback_split = initial_fallback;
        while fallback_split > start
            && chat.messages[fallback_split]["role"].as_str() == Some("tool")
        {
            fallback_split -= 1;
        }
        if fallback_split <= start + 1 {
            let mut fwd = initial_fallback;
            while fwd < total && chat.messages[fwd]["role"].as_str() == Some("tool") {
                fwd += 1;
            }
            if fwd > start + 1 && fwd < total {
                fallback_split = fwd;
            } else {
                return None;
            }
        }
        split = fallback_split;
    }

    let is_split_turn = chat.messages[split]["role"].as_str() != Some("user");
    let turn_user_index = if is_split_turn {
        (start..split)
            .rev()
            .find(|&i| chat.messages[i]["role"].as_str() == Some("user"))
    } else {
        None
    };

    let (read_files, modified_files) = collect_compacted_files(chat, split);
    Some(CompactionPlan {
        split_index: split,
        is_split_turn,
        turn_user_index,
        read_files,
        modified_files,
    })
}

/// Plans a user-directed partial compaction ("summarize up to here") that folds every active
/// message before the user turn starting at `before_index` into the summary checkpoint while
/// keeping that turn and everything after it verbatim.
///
/// Returns `None` unless `before_index` is a `role: "user"` message strictly after the active
/// start (`/clear` / previous compaction boundary), so there is something new to summarize and
/// the retained tail never begins mid-turn or on an orphaned `tool` result.
pub fn plan_compaction_before(chat: &Chat, before_index: usize) -> Option<CompactionPlan> {
    let start = chat.active_start_index();
    if before_index <= start || before_index >= chat.messages.len() {
        return None;
    }
    if chat.messages[before_index]["role"].as_str() != Some("user") {
        return None;
    }
    let (read_files, modified_files) = collect_compacted_files(chat, before_index);
    Some(CompactionPlan {
        split_index: before_index,
        is_split_turn: false,
        turn_user_index: None,
        read_files,
        modified_files,
    })
}

/// Budget-aware compaction planner that sizes the retained tail via
/// [`ContextBudget::compact_tail_budget`] so post-compaction usage (`system + tools + summary + tail`)
/// lands at or below [`ContextBudget::compact_target`] (~72% of `compact_threshold()`), preserving
/// local KV prefix cache headroom across multiple subsequent turns.
pub fn plan_compaction_for_budget(
    chat: &Chat,
    system: &Value,
    tools: &[Value],
    budget: &ContextBudget,
    calibrator: Option<&TokenCalibrator>,
    min_keep_messages: usize,
) -> Option<CompactionPlan> {
    let fixed_overhead = estimate_request_tokens(system, &[], tools);
    let tail_budget = budget.compact_tail_budget(fixed_overhead, calibrator);
    plan_compaction(chat, tail_budget, min_keep_messages)
}

/// Chooses a clean compaction cut index in `chat.messages` that keeps at least
/// `keep_recent_messages` trailing messages and never splits an assistant `tool_calls`
/// message from its corresponding `role: "tool"` replies.
pub fn compaction_split_index(chat: &Chat, keep_recent_messages: usize) -> Option<usize> {
    let keep = keep_recent_messages.max(1);
    let start = chat.active_start_index();
    let active_len = chat.messages.len().saturating_sub(start);
    if active_len <= keep.saturating_add(2) {
        return None;
    }
    let initial_split = chat.messages.len().saturating_sub(keep);
    let mut split = initial_split;
    // Never start the retained tail on a `tool` message (which would orphan its `tool_call_id`).
    while split > start
        && split < chat.messages.len()
        && chat.messages[split]["role"].as_str() == Some("tool")
    {
        split -= 1;
    }
    if split <= start + 1 || split >= chat.messages.len() {
        let mut fwd = initial_split;
        while fwd < chat.messages.len() && chat.messages[fwd]["role"].as_str() == Some("tool") {
            fwd += 1;
        }
        if fwd > start + 1 && fwd < chat.messages.len() {
            split = fwd;
        } else {
            return None;
        }
    }
    Some(split)
}

fn format_messages_for_compaction(
    messages: &[Value],
    per_msg_clip: usize,
    tool_clip: usize,
) -> String {
    let mut out = String::new();
    for msg in messages {
        let role = msg["role"].as_str().unwrap_or("unknown");
        let content: std::borrow::Cow<'_, str> = match &msg["content"] {
            Value::String(s) => std::borrow::Cow::Borrowed(s.as_str()),
            Value::Array(parts) => std::borrow::Cow::Owned(
                parts
                    .iter()
                    .filter_map(|p| p.get("text").and_then(Value::as_str))
                    .collect::<Vec<_>>()
                    .join("\n"),
            ),
            _ => std::borrow::Cow::Borrowed(""),
        };
        let trimmed = content.trim();
        let effective_clip = if role == "tool" {
            per_msg_clip.max(tool_clip)
        } else {
            per_msg_clip
        };
        let snippet = crate::tools::clip(trimmed, effective_clip);
        if !snippet.is_empty() {
            out.push_str(&format!("[{role}]: {snippet}\n"));
            // If a tool output was clipped, preserve any key constant/definition lines that may
            // have fallen into the omitted middle so compaction never loses exact values.
            if role == "tool" && trimmed.chars().count() > effective_clip {
                let facts = extract_key_fact_lines(trimmed, 420);
                if !facts.is_empty() {
                    out.push_str(&format!("[tool key defs]: {}\n", facts.join(" ; ")));
                }
            }
        }
        if let Some(calls) = msg["tool_calls"].as_array() {
            for call in calls {
                let name = call["function"]["name"].as_str().unwrap_or("tool");
                let args = call["function"]["arguments"].as_str().unwrap_or("");
                out.push_str(&format!(
                    "[tool_call {name}]: {}\n",
                    crate::tools::clip(args, 240)
                ));
            }
        }
    }
    out
}

/// Scales the compaction summary `max_tokens` output cap to the model's context window
/// (`1,024` on tight `<= 48k` local windows, `2,048` on `100k–200k`, up to `4,096` on `>= 256k` windows).
pub fn compaction_summary_max_tokens(context_window: u64) -> u32 {
    if context_window > 200_000 {
        (context_window / 96).clamp(2_048, 4_096) as u32
    } else {
        (context_window / 48).clamp(1_024, 2_048) as u32
    }
}

/// Builds the OpenAI chat-completions messages for summarizing `chat.messages[..plan.split_index]`,
/// scaling transcript capacity to `context_window`, preserving split-turn user intent, and
/// optionally incorporating user-provided focus instructions (`/compact <focus>`).
pub fn build_compaction_prompt_with_options(
    chat: &Chat,
    plan: &CompactionPlan,
    context_window: u64,
    focus_instructions: Option<&str>,
) -> Vec<Value> {
    build_compaction_prompt_with_scale(chat, plan, context_window, focus_instructions, 100)
}

/// Progressive shrink-retry variant of [`build_compaction_prompt_with_options`] where `scale_pct`
/// (`100`, `70`, `45`, …) scales both the overall transcript budget and per-message clip limits
/// when a server rejects an earlier compaction prompt for exceeding its context window.
pub fn build_compaction_prompt_with_scale(
    chat: &Chat,
    plan: &CompactionPlan,
    context_window: u64,
    focus_instructions: Option<&str>,
    scale_pct: usize,
) -> Vec<Value> {
    let scale = scale_pct.clamp(20, 100);
    let msg_clip = (1_200 * scale / 100).max(240);
    let tool_clip = (2_400 * scale / 100).max(480);
    let user_clip = (3_000 * scale / 100).max(600);
    let split_end = plan.split_index.min(chat.messages.len());
    let clear_start = chat.clear_before_index.unwrap_or(0).min(split_end);
    let start = chat.active_start_index().min(split_end);
    let mut transcript = String::new();
    let has_active_prev_compaction = chat
        .compaction
        .as_ref()
        .is_some_and(|prev| chat.clear_before_index.is_none() || prev.before_index > clear_start);

    if has_active_prev_compaction
        && let Some(prev) = &chat.compaction
    {
        transcript.push_str("## Previous summary\n");
        transcript.push_str(prev.summary.trim());
        transcript.push_str("\n\n");
    }

    if plan.is_split_turn
        && let Some(turn_user) = plan.turn_user_index
        && turn_user >= start
        && turn_user < split_end
    {
        if turn_user > start {
            transcript.push_str("## Earlier conversation history\n");
            transcript.push_str(&format_messages_for_compaction(
                &chat.messages[start..turn_user],
                msg_clip,
                tool_clip,
            ));
            transcript.push('\n');
        }
        transcript.push_str("## Current in-progress turn (prefix being compacted)\n");
        // Preserve the originating user prompt generously so smaller models stay anchored.
        transcript.push_str(&format_messages_for_compaction(
            &chat.messages[turn_user..=turn_user],
            user_clip,
            tool_clip,
        ));
        if turn_user + 1 < split_end {
            transcript.push_str(&format_messages_for_compaction(
                &chat.messages[turn_user + 1..split_end],
                msg_clip,
                tool_clip,
            ));
        }
    } else {
        if has_active_prev_compaction {
            transcript.push_str("## Subsequent turns to fold in\n");
        }
        transcript.push_str(&format_messages_for_compaction(
            &chat.messages[start..split_end],
            msg_clip,
            tool_clip,
        ));
    }

    if let Some(focus) = focus_instructions.map(str::trim).filter(|s| !s.is_empty()) {
        transcript.push_str(&format!(
            "\n## Additional user focus instructions\nPrioritize preserving: {focus}\n"
        ));
    }

    // Scale compaction transcript budget to the model's context window (leaving room for system + output).
    let base_char_cap = ((context_window as usize).saturating_sub(1_500).saturating_mul(2))
        .clamp(3_000, 256_000);
    let char_cap = (base_char_cap * scale / 100).max(1_500);
    let split_turn_clause = if plan.is_split_turn {
        "\n- Current in-progress turn: exact user request and work already completed before this cut"
    } else {
        ""
    };
    let system_prompt = format!(
        "Summarize this coding session tightly so the coding agent can continue seamlessly. \
         Keep ONLY high-signal facts in short bullet points:\n\
         - Goal, explicit user corrections & constraints (preserve every override verbatim)\n\
         - Active plan & recent short tool results still relevant to the next step\n\
         - Key findings (exact file paths, symbols, exact numeric constants/values, errors)\n\
         - Changes already made\n\
         - Remaining work / next steps{split_turn_clause}\n\
         Be concise (under 400 words). Do not invent facts. Note: read/modified file paths are tracked separately."
    );

    vec![
        json!({
            "role": "system",
            "content": system_prompt
        }),
        json!({
            "role": "user",
            "content": crate::tools::clip(&transcript, char_cap)
        }),
    ]
}

/// Builds a KV/prompt-cache-reusing compaction message list consisting of the active prefix
/// already sent to the model (with existing `chat.prune_state` stubs re-applied) plus a trailing
/// `role: "user"` summarization directive.
///
/// - For token-level prefix caches (OpenAI, Gemini, local `llama-server`), slices at
///   `plan.split_index` so only the compacted history is summarized while still hitting the prefix
///   cache on `chat.messages[start..split_index]`.
/// - For `WireProtocol::AnthropicMessages`, preserves the full active prefix `chat.messages[start..]`
///   so Anthropic's explicit last-two-user-message `cache_control` breakpoints stay anchored on the
///   warm cached turn instead of shifting backward past a recent pruning epoch or expired TTL.
///
/// Sending this with the conversation's existing `system_prompt` and `tools` (and `tool_choice: none`)
/// lets Anthropic, OpenAI, Gemini, and local `llama-server` reuse ~90%+ of the warm prefix cache
/// instead of cold-prefilling a separate flattened transcript.
pub fn build_cached_compaction_messages(
    chat: &Chat,
    plan: &CompactionPlan,
    wire: WireProtocol,
    budget: &ContextBudget,
    focus_instructions: Option<&str>,
) -> Vec<Value> {
    build_cached_compaction_messages_with_last_user_pos(
        chat,
        plan,
        wire,
        budget,
        focus_instructions,
        None,
    )
}

/// Like [`build_cached_compaction_messages`], allowing background compaction to supply the
/// original active-turn `last_user_pos` (relative to `start`) before `chat.messages` was sliced
/// at `plan.split_index`, keeping `in_active_turn` reasoning stripping identical to the live KV cache.
pub fn build_cached_compaction_messages_with_last_user_pos(
    chat: &Chat,
    plan: &CompactionPlan,
    wire: WireProtocol,
    budget: &ContextBudget,
    focus_instructions: Option<&str>,
    last_user_pos_override: Option<Option<usize>>,
) -> Vec<Value> {
    let prefix_end = if wire == WireProtocol::AnthropicMessages {
        chat.messages.len()
    } else {
        plan.split_index.min(chat.messages.len())
    };
    let (start, summary_msg) = build_compaction_summary_message(chat);
    let start = start.min(prefix_end);
    let tail = &chat.messages[start..];
    let last_user_pos = last_user_pos_override.unwrap_or_else(|| {
        tail.iter()
            .rposition(|m| m["role"].as_str() == Some("user"))
    });
    let has_summary = summary_msg.is_some();
    let prefix_slice = &chat.messages[start..prefix_end];
    let mut prefix = Vec::with_capacity(prefix_slice.len() + usize::from(has_summary) + 1);
    if let Some(msg) = summary_msg {
        prefix.push(msg);
    }
    for (idx, m) in prefix_slice.iter().enumerate() {
        let in_active_turn = match last_user_pos {
            Some(u) => idx > u,
            None => has_summary,
        };
        prefix.push(for_model_with_wire_options(m, wire, in_active_turn));
    }
    // Re-apply already-pruned stubs deterministically so the prefix stays byte-for-byte identical
    // to what the server cached on the previous step.
    reapply_existing_pruning_stubs(&mut prefix, budget, &chat.prune_state);
    repair_dangling_wire_tool_calls(&mut prefix);

    let split_turn_clause = if plan.is_split_turn {
        "\n- Current in-progress turn: exact user request and work already completed so far"
    } else {
        ""
    };
    let mut instruction = format!(
        "[Context compaction request — do NOT call any tools]\n\
         Summarize our conversation above tightly so you can continue seamlessly from this point. \
         Keep ONLY high-signal facts in short bullet points:\n\
         - Goal, explicit user corrections & constraints (preserve every override verbatim)\n\
         - Active plan & recent short tool results still relevant to the next step\n\
         - Key findings (exact file paths, symbols, exact numeric constants/values, errors)\n\
         - Changes already made\n\
         - Remaining work / next steps{split_turn_clause}\n\
         Be concise (under 400 words). Do not invent facts. Read/modified file paths are tracked separately."
    );
    if let Some(focus) = focus_instructions.map(str::trim).filter(|s| !s.is_empty()) {
        instruction.push_str(&format!("\n\nPrioritize preserving: {focus}"));
    }
    prefix.push(json!({
        "role": "user",
        "content": instruction
    }));
    prefix
}

/// Builds the OpenAI chat-completions messages for summarizing `chat.messages[..split_index]`.
pub fn build_compaction_prompt(chat: &Chat, split_index: usize) -> Vec<Value> {
    let (read_files, modified_files) = collect_compacted_files(chat, split_index);
    let plan = CompactionPlan {
        split_index,
        is_split_turn: false,
        turn_user_index: None,
        read_files,
        modified_files,
    };
    build_compaction_prompt_with_options(chat, &plan, 65_536, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prunes_only_older_large_tool_outputs() {
        let system = json!({"role": "system", "content": "sys"});
        let big = "line\n".repeat(4_000); // ~20k chars
        let mut msgs = vec![
            json!({"role": "user", "content": "inspect"}),
            json!({"role": "tool", "tool_call_id": "1", "content": big}),
            json!({"role": "tool", "tool_call_id": "2", "content": big}),
            json!({"role": "tool", "tool_call_id": "3", "content": "recent output"}),
        ];
        let budget = ContextBudget {
            context_window: 8_000,
            prune_ratio: 0.50,
            prune_target_ratio: 0.30,
            compact_ratio: 0.80,
            keep_recent_tools: 1,
            keep_recent_reasoning: 3,
            keep_recent_messages: 4,
            keep_recent_tokens: 2_000,
        };
        let pruned = prune_stale_tool_outputs(&system, &mut msgs, &[], &budget);
        assert!(pruned >= 1);
        assert!(msgs[1]["content"].as_str().unwrap().contains("pruned to save context"));
        assert_eq!(msgs[3]["content"].as_str().unwrap(), "recent output");
    }

    #[test]
    fn pruning_epochs_preserve_prefix_stability_with_hysteresis() {
        let system = json!({"role": "system", "content": "sys"});
        let chunk = "abcd\n".repeat(1_200); // 6,000 chars ≈ 1,500 tokens each
        let base_msgs = vec![
            json!({"role": "user", "content": "inspect"}),
            json!({"role": "tool", "tool_call_id": "t1", "content": chunk}),
            json!({"role": "tool", "tool_call_id": "t2", "content": chunk}),
            json!({"role": "tool", "tool_call_id": "t3", "content": chunk}),
            json!({"role": "tool", "tool_call_id": "t4", "content": "small recent"}),
        ];
        // Window = 6,000 -> threshold 65% = 3,900, target 45% = 2,700.
        // Initial tokens ≈ 4,500 (> 3,900). Epoch 1 should prune t1 + t2 to get <= 2,700.
        let budget = ContextBudget {
            context_window: 6_000,
            prune_ratio: 0.65,
            prune_target_ratio: 0.45,
            compact_ratio: 0.85,
            keep_recent_tools: 1,
            keep_recent_reasoning: 3,
            keep_recent_messages: 4,
            keep_recent_tokens: 2_000,
        };
        let mut state = PruneState::default();

        let mut step1 = base_msgs.clone();
        let r1 = apply_pruning_epoch(&system, &mut step1, &[], &budget, &mut state);
        assert!(r1.epoch_triggered);
        assert_eq!(r1.epoch, 1);
        assert_eq!(r1.newly_pruned, 2);

        // Step 2 adds ~800 tokens (still below 65% threshold): NO new epoch should fire,
        // and messages[..base_msgs.len()] must be byte-for-byte identical to step1!
        let mut step2 = base_msgs.clone();
        step2.push(json!({"role": "assistant", "content": "x".repeat(3_000)}));
        let r2 = apply_pruning_epoch(&system, &mut step2, &[], &budget, &mut state);
        assert!(!r2.epoch_triggered);
        assert_eq!(r2.epoch, 1);
        assert_eq!(r2.newly_pruned, 0);
        assert_eq!(r2.total_stubbed, 2);
        assert_eq!(step2[..base_msgs.len()], step1[..]);

        // Step 3 pushes usage back over 65% threshold -> Epoch 2 fires and prunes t3.
        let mut step3 = step2.clone();
        step3[1] = base_msgs[1].clone();
        step3[2] = base_msgs[2].clone();
        step3.push(json!({"role": "tool", "tool_call_id": "t5", "content": "y".repeat(8_000)}));
        let r3 = apply_pruning_epoch(&system, &mut step3, &[], &budget, &mut state);
        assert!(r3.epoch_triggered);
        assert_eq!(r3.epoch, 2);
        assert_eq!(r3.newly_pruned, 1);
    }

    #[test]
    fn compaction_split_never_orphans_tool_messages() {
        let mut chat = Chat::new("p1");
        chat.messages = vec![
            json!({"role": "user", "content": "1"}),
            json!({"role": "assistant", "content": "a1"}),
            json!({"role": "user", "content": "2"}),
            json!({"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "ok"}),
            json!({"role": "assistant", "content": "done"}),
            json!({"role": "user", "content": "3"}),
            json!({"role": "assistant", "content": "a3"}),
        ];
        let split = compaction_split_index(&chat, 4).unwrap();
        assert_ne!(chat.messages[split]["role"].as_str(), Some("tool"));
    }

    #[test]
    fn active_messages_starts_from_compaction_summary() {
        let mut chat = Chat::new("p1");
        chat.messages = vec![
            json!({"role": "user", "content": "old"}),
            json!({"role": "assistant", "content": "old reply"}),
            json!({"role": "user", "content": "new question"}),
        ];
        chat.set_compaction(2, "Fixed bug in src/main.rs".into());
        let active = active_messages(&chat);
        assert_eq!(active.len(), 2);
        assert!(active[0]["content"].as_str().unwrap().contains("Fixed bug in src/main.rs"));
        assert_eq!(active[1]["content"].as_str().unwrap(), "new question");
    }

    #[test]
    fn base_prompt_and_all_tools_stay_under_1000_tokens() {
        use std::sync::Arc;
        let root = std::env::temp_dir().join(format!("entropy-budget-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&root);
        let runner = Arc::new(crate::tools::LocalShellRunner::new(&root));
        let ws = crate::tools::Workspace::new(
            &[crate::tools::WorkspaceFolder { path: root.clone(), writable: true }],
            Some(runner),
            true,
        )
        .unwrap();
        let mut tools = ws.definitions();
        let sub = crate::subagent::DefaultSubagentHandler {
            project_name: "demo".into(),
            folders: vec![],
            endpoint: crate::engine::ModelEndpoint::new("", "", "", 65_536),
            observer: None,
            persistence: None,
            sessions: None,
            max_steps: None,
            max_tokens: None,
            max_duration_secs: None,
            lsp: None,
            capabilities: Default::default(),
            swarm_enabled: false,
            board: None,
        };
        tools.push(crate::engine::SubagentHandler::tool_definition(&sub));

        let prompt_cfg = crate::prompt::PromptConfig::local("demo", root.clone(), "zsh");
        let system = json!({ "role": "system", "content": crate::prompt::build(&prompt_cfg) });
        let msgs = vec![json!({ "role": "user", "content": "Hi" })];
        let est = estimate_request_tokens(&system, &msgs, &tools);
        assert!(est < 1_000, "base prompt + 7 tools + 'Hi' estimated {est} tokens (expected < 1000)");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn context_budget_adapts_for_local_vs_large_windows() {
        let local_32k = ContextBudget::for_window(32_768);
        assert!((local_32k.prune_ratio - 0.65).abs() < 1e-6);
        assert!((local_32k.compact_ratio - 0.80).abs() < 1e-6);
        assert_eq!(local_32k.keep_recent_tokens, 8_192);

        let cloud_200k = ContextBudget::for_window(200_000);
        assert!((cloud_200k.prune_ratio - 0.82).abs() < 1e-6);
        assert_eq!(cloud_200k.keep_recent_tokens, 20_000);
        assert!(cloud_200k.compact_threshold() <= 200_000 - LARGE_WINDOW_COMPACT_RESERVE);
    }

    #[test]
    fn token_calibrator_tracks_tokenizer_ratio_and_clamps() {
        let mut cal = TokenCalibrator::default();
        assert_eq!(cal.adjust(1_000), 1_000);
        // Server reports 25% more tokens than chars/4 estimate.
        cal.record(1_000, 1_250);
        assert_eq!(cal.adjust(1_000), 1_250);
        // Extreme outlier is clamped to 1.6x max.
        let mut extreme = TokenCalibrator::default();
        extreme.record(1_000, 9_000);
        assert_eq!(extreme.adjust(1_000), 1_600);
    }

    #[test]
    fn pruning_stubs_include_tool_context_and_prioritize_superseded_reads() {
        let system = json!({"role": "system", "content": "sys"});
        let big_b = "b_line\n".repeat(1_200); // ~8,400 chars ≈ 2,100 tokens
        let big_a = format!(
            "a_line\n{}\n… [5000 chars omitted; full output (9999 bytes, 400 lines) saved to /tmp/entropy-tool-t2.txt — use `read(path, offset, limit)` or `grep`] …\ntail",
            "a".repeat(8_000)
        );
        let mut msgs = vec![
            json!({"role": "user", "content": "check both files"}),
            // Older read of fresh file `src/b.rs` (NOT superseded).
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"src/b.rs","offset":1,"limit":100}"#}}]
            }),
            json!({"role": "tool", "tool_call_id": "t1", "content": big_b}),
            // Newer read of `src/a.rs`, which is THEN edited by t3 -> superseded!
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "t2", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"src/a.rs","offset":1,"limit":120}"#}}]
            }),
            json!({"role": "tool", "tool_call_id": "t2", "content": big_a}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "t3", "type": "function", "function": {"name": "edit", "arguments": r#"{"path":"src/a.rs","old_text":"x","new_text":"y"}"#}}]
            }),
            json!({"role": "tool", "tool_call_id": "t3", "content": "edited src/a.rs"}),
        ];

        // Total ≈ 4,200 tokens. Window = 6,000 -> threshold 3,900, target 2,700.
        // Pruning ONLY superseded t2 (~2,100 tok) brings total to ~2,200 <= 2,700,
        // so fresh read t1 (`src/b.rs`) stays completely untouched!
        let budget = ContextBudget {
            context_window: 6_000,
            prune_ratio: 0.65,
            prune_target_ratio: 0.45,
            compact_ratio: 0.85,
            keep_recent_tools: 1,
            keep_recent_reasoning: 3,
            keep_recent_messages: 4,
            keep_recent_tokens: 2_000,
        };
        let mut state = PruneState::default();
        let report = apply_pruning_epoch(&system, &mut msgs, &[], &budget, &mut state);
        assert!(report.epoch_triggered);
        assert_eq!(report.newly_pruned, 1);

        // `t1` (fresh read of src/b.rs) was NOT pruned.
        assert!(msgs[2]["content"].as_str().unwrap().starts_with("b_line"));
        // `t2` (superseded read of src/a.rs) WAS pruned with tool metadata + offload path.
        let stub = msgs[4]["content"].as_str().unwrap();
        assert!(stub.contains("Earlier tool output pruned: read src/a.rs:1-120"), "got: {stub}");
        assert!(stub.contains("/tmp/entropy-tool-t2.txt"), "got: {stub}");
    }

    #[test]
    fn plan_compaction_tracks_cumulative_files_and_detects_split_turn() {
        let mut chat = Chat::new("p1");
        chat.messages = vec![
            json!({"role": "user", "content": "Refactor the auth middleware and run tests."}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"src/auth.rs"}"#}},
                    {"id": "c2", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"src/config.rs"}"#}}
                ]
            }),
            json!({"role": "tool", "tool_call_id": "c1", "content": "x".repeat(4_000)}),
            json!({"role": "tool", "tool_call_id": "c2", "content": "y".repeat(4_000)}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c3", "type": "function", "function": {"name": "edit", "arguments": r#"{"path":"src/auth.rs","old_text":"a","new_text":"b"}"#}}
                ]
            }),
            json!({"role": "tool", "tool_call_id": "c3", "content": "z".repeat(4_000)}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c4", "type": "function", "function": {"name": "bash", "arguments": r#"{"command":"cargo test"}"#}}
                ]
            }),
            json!({"role": "tool", "tool_call_id": "c4", "content": "test result: ok"}),
        ];

        // Keep ~400 tokens in tail -> cuts mid-turn before c4 (leaving c4 + tool result in tail,
        // while compacting c1, c2, and c3).
        let plan = plan_compaction(&chat, 400, 2).expect("expected compaction plan");
        assert!(plan.is_split_turn);
        assert_eq!(plan.turn_user_index, Some(0));
        assert_ne!(chat.messages[plan.split_index]["role"].as_str(), Some("tool"));
        assert_eq!(plan.modified_files, vec!["src/auth.rs"]);
        assert_eq!(plan.read_files, vec!["src/config.rs"]);

        let prompt = build_compaction_prompt_with_options(
            &chat,
            &plan,
            32_768,
            Some("preserve auth middleware invariants"),
        );
        let user_prompt = prompt[1]["content"].as_str().unwrap();
        assert!(user_prompt.contains("Current in-progress turn"));
        assert!(user_prompt.contains("Refactor the auth middleware"));
        assert!(user_prompt.contains("preserve auth middleware invariants"));

        // Verify active_messages_for_wire renders `<read_files>` and `<modified_files>`.
        chat.set_compaction_with_files(
            plan.split_index,
            "Refactored auth middleware.".into(),
            plan.read_files.clone(),
            plan.modified_files.clone(),
        );
        let active = active_messages(&chat);
        let summary_msg = active[0]["content"].as_str().unwrap();
        assert!(summary_msg.contains("<read_files>\nsrc/config.rs\n</read_files>"));
        assert!(summary_msg.contains("<modified_files>\nsrc/auth.rs\n</modified_files>"));
    }

    #[test]
    fn for_model_sanitizes_truncated_tool_call_arguments() {
        let msg = json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": { "name": "read", "arguments": r#"{"path":"src/lib.rs"}"# }
                },
                {
                    "id": "c2",
                    "type": "function",
                    "function": { "name": "edit", "arguments": r#"{"path":"src/lib.rs","new_string":"cut off"# }
                }
            ]
        });
        let sanitized = for_model(&msg);
        assert_eq!(
            sanitized["tool_calls"][0]["function"]["arguments"].as_str(),
            Some(r#"{"path":"src/lib.rs"}"#)
        );
        assert_eq!(
            sanitized["tool_calls"][1]["function"]["arguments"].as_str(),
            Some("{}")
        );
    }

    #[test]
    fn active_messages_for_wire_defensively_repairs_dangling_tool_calls() {
        let mut chat = Chat::new("p1");
        chat.messages = vec![
            json!({"role": "user", "content": "edit file"}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "t1", "type": "function", "function": {"name": "edit", "arguments": "{}"}}
                ]
            }),
            json!({"role": "user", "content": "still there?"}),
        ];
        let wire = active_messages_for_wire(&chat, WireProtocol::AnthropicMessages);
        assert_eq!(wire.len(), 4);
        assert_eq!(wire[2]["role"], "tool");
        assert_eq!(wire[2]["tool_call_id"], "t1");
        assert!(wire[2]["content"].as_str().unwrap().contains("may have partially executed"));
        assert_eq!(wire[3]["role"], "user");
    }

    #[test]
    fn pruning_and_compaction_preserve_key_constants_on_tight_windows() {
        let mut big_read = String::from("[crates/entropy/src/engine/mod.rs — lines 1–120 of 120]\n");
        for i in 1..=25 {
            big_read.push_str(&format!("{i:>3} | // comment padding line {i} {}\n", "x".repeat(60)));
        }
        big_read.push_str(" 26 | pub const MAX_STEPS: usize = 60;\n");
        big_read.push_str(" 27 | pub const LAZY_MCP_THRESHOLD: usize = 5;\n");
        for i in 28..=90 {
            big_read.push_str(&format!("{i:>3} | // trailing code line {i} {}\n", "y".repeat(60)));
        }

        // 1. Stage 1 pruning stub for a `read` tool retains key constant declarations.
        let system = json!({"role": "system", "content": "sys"});
        let mut msgs = vec![
            json!({"role": "user", "content": "audit constants"}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "r1", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"crates/entropy/src/engine/mod.rs"}"#}},
                    {"id": "r2", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"other.rs"}"#}}
                ]
            }),
            json!({"role": "tool", "tool_call_id": "r1", "content": big_read.clone()}),
            json!({"role": "tool", "tool_call_id": "r2", "content": "recent small read"}),
        ];
        let mut state = PruneState::default();
        let budget = ContextBudget {
            context_window: 2_000,
            prune_ratio: 0.40,
            prune_target_ratio: 0.20,
            compact_ratio: 0.85,
            keep_recent_tools: 1,
            keep_recent_reasoning: 3,
            keep_recent_messages: 2,
            keep_recent_tokens: 500,
        };
        let report = apply_pruning_epoch(&system, &mut msgs, &[], &budget, &mut state);
        assert!(report.epoch_triggered);
        let stub = msgs[2]["content"].as_str().unwrap();
        assert!(stub.starts_with("[Earlier tool output pruned: read crates/entropy/src/engine/mod.rs"), "{stub}");
        assert!(stub.contains("MAX_STEPS: usize = 60"), "{stub}");
        assert!(stub.contains("LAZY_MCP_THRESHOLD: usize = 5"), "{stub}");
        assert!(stub.len() < 700, "stub should stay compact, got {} chars", stub.len());

        // 2. Stage 2 compaction prompt and fallback summary both retain middle-of-file constants.
        let mut chat = Chat::new("p1");
        chat.messages = vec![
            json!({"role": "user", "content": "audit constants"}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "r1", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"crates/entropy/src/engine/mod.rs"}"#}}]
            }),
            json!({"role": "tool", "tool_call_id": "r1", "content": big_read}),
            json!({"role": "assistant", "content": "next"}),
            json!({"role": "user", "content": "summarize"}),
        ];
        let prompt_msgs = build_compaction_prompt(&chat, 4);
        assert!(prompt_msgs[0]["content"].as_str().unwrap().contains("exact numeric constants"));
        let transcript = prompt_msgs[1]["content"].as_str().unwrap();
        assert!(transcript.contains("MAX_STEPS: usize = 60"), "{transcript}");
        assert!(transcript.contains("LAZY_MCP_THRESHOLD: usize = 5"), "{transcript}");

        let fallback = fallback_extractive_summary(&chat, 4);
        assert!(fallback.contains("MAX_STEPS: usize = 60"), "{fallback}");

        // 3. Sub-agent budget prunes earlier than main chat on local 64k windows.
        let main_64k = ContextBudget::for_window(65_536);
        let sub_64k = ContextBudget::for_subagent(65_536);
        assert!(sub_64k.prune_ratio < main_64k.prune_ratio);
        assert!(sub_64k.prune_target_ratio < main_64k.prune_target_ratio);
        assert!(sub_64k.keep_recent_tools < main_64k.keep_recent_tools);
    }

    #[test]
    fn compaction_targets_rolling_headroom_for_kv_prefix_cache_stability() {
        for window in [16_384u64, 32_768, 65_536, 200_000] {
            let b = ContextBudget::for_window(window);
            let target_ratio = (b.compact_target() as f64) / (b.compact_threshold() as f64);
            assert!(
                (0.70..=0.75).contains(&target_ratio),
                "window={window}: expected compact_target within 70-75% of compact_threshold, got {target_ratio:.3}"
            );
        }

        // Simulate a 16k local window with heavy system+tools overhead (~4,000 raw tokens) and a
        // tokenizer calibrator running 1.25× higher than chars/4, plus a long conversation that
        // crossed compact_threshold (~13,107 tokens).
        let budget = ContextBudget::for_window(16_384);
        let system = json!({ "role": "system", "content": "s".repeat(12_000) }); // ~3,000 raw tok
        let tools = vec![json!({
            "type": "function",
            "function": { "name": "read", "description": "d".repeat(4_000), "parameters": {} }
        })];
        let mut cal = TokenCalibrator::default();
        cal.record(1_000, 1_250); // 1.25× actual/est

        let mut chat = Chat::new("p1");
        for i in 0..10 {
            chat.messages.push(json!({
                "role": "user",
                "content": format!("turn {i}: {}", "u".repeat(1_600))
            }));
            chat.messages.push(json!({
                "role": "assistant",
                "content": format!("reply {i}: {}", "a".repeat(1_600))
            }));
        }

        let pre_est = cal.adjust(estimate_request_tokens(&system, &active_messages(&chat), &tools));
        assert!(
            pre_est >= budget.compact_threshold(),
            "expected pre-compaction prompt ({pre_est}) >= compact_threshold ({})",
            budget.compact_threshold()
        );

        let plan = plan_compaction_for_budget(&chat, &system, &tools, &budget, Some(&cal), 2)
            .expect("expected budget-aware compaction plan");
        chat.set_compaction_with_files(
            plan.split_index,
            "Summary of turns 0..k.".into(),
            plan.read_files,
            plan.modified_files,
        );
        let post_est = cal.adjust(estimate_request_tokens(&system, &active_messages(&chat), &tools));
        assert!(
            post_est <= budget.compact_target(),
            "post-compaction est ({post_est}) must be <= compact_target ({}) for KV-cache runway",
            budget.compact_target()
        );

        // Several subsequent turns (~800 tokens each) should fit WITHOUT immediately re-triggering
        // compaction, preserving the local server's KV prefix cache.
        let runway = budget.compact_threshold().saturating_sub(post_est);
        assert!(
            runway >= 3_000,
            "expected >=3,000 tokens of KV-cache runway after compaction, got {runway}"
        );
    }

    #[test]
    fn plan_compaction_skips_giant_trailing_tool_batch_when_backward_walk_blows_budget() {
        let mut chat = Chat::new("p1");
        chat.messages = vec![
            json!({"role": "user", "content": "start"}),
            json!({"role": "assistant", "content": "ok"}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "t1", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"big1.rs"}"#}},
                    {"id": "t2", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"big2.rs"}"#}}
                ]
            }),
            json!({"role": "tool", "tool_call_id": "t1", "content": "x".repeat(16_000)}),
            json!({"role": "tool", "tool_call_id": "t2", "content": "y".repeat(16_000)}),
            json!({"role": "assistant", "content": "Finished analyzing both files."}),
        ];

        // Keeping only ~1,000 tokens in tail must NOT walk backward over the 8,000-token tool batch;
        // it should land cleanly on index 5 ("Finished analyzing both files.").
        let plan = plan_compaction(&chat, 1_000, 2).expect("expected plan");
        assert_eq!(plan.split_index, 5);
        assert_ne!(chat.messages[plan.split_index]["role"].as_str(), Some("tool"));
    }

    #[test]
    fn replays_deepseek_reasoning_content_only_in_active_turn() {
        let mut chat = Chat::new("p1");
        chat.messages = vec![
            json!({"role": "user", "content": "turn 1"}),
            json!({
                "role": "assistant",
                "content": "",
                "reasoning": "old turn thinking that must be stripped",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"a.rs"}"#}}
                ]
            }),
            json!({"role": "tool", "tool_call_id": "c1", "content": "fn a() {}"}),
            json!({"role": "assistant", "content": "done with turn 1", "reasoning": "old summary thought"}),
            json!({"role": "user", "content": "turn 2"}),
            json!({
                "role": "assistant",
                "content": "",
                "reasoning": "active turn thought for DeepSeek tool call",
                "tool_calls": [
                    {"id": "c2", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"b.rs"}"#}}
                ]
            }),
            json!({"role": "tool", "tool_call_id": "c2", "content": "fn b() {}"}),
        ];

        let openai_msgs = active_messages_for_wire(&chat, WireProtocol::OpenAiCompletions);
        // Prior turn assistant tool_calls: stripped to protect prefix cache and context.
        assert!(openai_msgs[1].get("reasoning").is_none());
        assert!(openai_msgs[1].get("reasoning_content").is_none());
        // Active turn assistant tool_calls: replayed as `reasoning_content` for DeepSeek/interleaved thinking!
        assert!(openai_msgs[5].get("reasoning").is_none());
        assert_eq!(
            openai_msgs[5]["reasoning_content"].as_str(),
            Some("active turn thought for DeepSeek tool call")
        );

        // Other wire protocols (Responses / Anthropic without signatures) must not get `reasoning_content`.
        let resp_msgs = active_messages_for_wire(&chat, WireProtocol::OpenAiResponses);
        assert!(resp_msgs[5].get("reasoning_content").is_none());
    }

    #[test]
    fn compaction_buffer_adjusts_thresholds_and_preserves_hysteresis() {
        assert_eq!(parse_compaction_buffer("20%", 100_000), Some(20_000));
        assert_eq!(parse_compaction_buffer("32k", 200_000), Some(32_768));
        assert_eq!(parse_compaction_buffer("16384", 65_536), Some(16_384));
        assert_eq!(parse_compaction_buffer("bad", 65_536), None);

        let b = ContextBudget::for_window(100_000).with_compaction_buffer(Some("25%"));
        assert!((b.compact_ratio - 0.75).abs() < 0.01, "got {}", b.compact_ratio);
        assert!(b.prune_threshold() < b.compact_threshold());
        assert!(b.background_compact_threshold() < b.compact_threshold());
        assert!(b.background_compact_threshold() > b.compact_threshold() * 80 / 100);

        // Background compaction threshold must stay strictly above Stage 1 prune threshold on all windows.
        for window in [32_768u64, 100_000, 128_000, 200_000, 1_048_576] {
            let wb = ContextBudget::for_window(window);
            assert!(
                wb.background_compact_threshold() > wb.prune_threshold(),
                "window {window}: bg={} <= prune={}",
                wb.background_compact_threshold(),
                wb.prune_threshold()
            );
            assert!(
                wb.background_compact_threshold() < wb.compact_threshold(),
                "window {window}: bg={} >= compact={}",
                wb.background_compact_threshold(),
                wb.compact_threshold()
            );
        }
        // Tiny windows must never return a reserve larger than context_window.
        assert!(parse_compaction_buffer("100", 500).is_some_and(|r| r <= 250));
    }

    #[test]
    fn replays_deepseek_reasoning_content_after_split_turn_compaction() {
        let mut chat = Chat::new("p1");
        chat.messages = vec![
            json!({"role": "user", "content": "big task"}),
            json!({
                "role": "assistant",
                "content": "",
                "reasoning": "step 1 thought",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"a.rs"}"#}}
                ]
            }),
            json!({"role": "tool", "tool_call_id": "c1", "content": "fn a() {}"}),
            json!({
                "role": "assistant",
                "content": "",
                "reasoning": "active split-turn thought",
                "tool_calls": [
                    {"id": "c2", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"b.rs"}"#}}
                ]
            }),
            json!({"role": "tool", "tool_call_id": "c2", "content": "fn b() {}"}),
        ];
        // Simulate split-turn compaction cutting at index 3 (inside the active user turn).
        chat.set_compaction(3, "Summary of earlier tool calls in active turn.".into());

        let wire_msgs = active_messages_for_wire(&chat, WireProtocol::OpenAiCompletions);
        // wire_msgs[0] is the compaction summary (role: user); wire_msgs[1] is the active assistant tool call.
        assert_eq!(wire_msgs[0]["role"].as_str(), Some("user"));
        assert_eq!(
            wire_msgs[1]["reasoning_content"].as_str(),
            Some("active split-turn thought")
        );
    }

    #[test]
    fn reused_call_ids_across_turns_do_not_prune_fresh_results_or_overwrite_old_stubs() {
        let system = json!({"role": "system", "content": "sys"});
        let big_a = "fn old_alpha() {}\n".repeat(120);
        let big_b = "fn fresh_beta() {}\n".repeat(120);
        let mut msgs = vec![
            json!({"role": "user", "content": "turn 1"}),
            json!({"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_0", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"old.rs"}"#}}
            ]}),
            json!({"role": "tool", "tool_call_id": "call_0", "content": big_a}),
            json!({"role": "assistant", "content": "ok"}),
            json!({"role": "user", "content": "turn 2"}),
            json!({"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_0", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"fresh.rs"}"#}}
            ]}),
            json!({"role": "tool", "tool_call_id": "call_0", "content": big_b}),
        ];
        let mut state = PruneState::default();
        state.pruned_call_ids.insert("call_0".into());
        let budget = ContextBudget {
            context_window: 100_000,
            prune_ratio: 0.9,
            prune_target_ratio: 0.5,
            compact_ratio: 0.95,
            keep_recent_tools: 1,
            keep_recent_reasoning: 3,
            keep_recent_messages: 4,
            keep_recent_tokens: 4_000,
        };
        apply_pruning_epoch(&system, &mut msgs, &[], &budget, &mut state);
        let old_stub = msgs[2]["content"].as_str().unwrap();
        assert!(old_stub.contains("read old.rs"), "old stub should keep old.rs meta: {old_stub}");
        assert!(!old_stub.contains("fresh.rs"), "old stub must not be overwritten by turn 2 meta: {old_stub}");
        let fresh = msgs[6]["content"].as_str().unwrap();
        assert!(fresh.contains("fn fresh_beta()"), "fresh tool output must not be prematurely pruned: {fresh}");
    }

    #[test]
    fn explicit_small_compaction_buffer_is_not_overridden_on_large_windows() {
        let b = ContextBudget::for_window(100_000).with_compaction_buffer(Some("5%"));
        assert!(
            b.compact_threshold() >= 94_000,
            "explicit 5% buffer on 100k should yield ~95k compact threshold, got {}",
            b.compact_threshold()
        );
    }

    #[test]
    fn active_messages_preserves_chat_tasks_across_compaction() {
        let mut chat = Chat::new("proj");
        chat.messages.push(json!({"role": "user", "content": "old task"}));
        chat.messages.push(json!({"role": "assistant", "content": "working"}));
        chat.tasks = vec![
            crate::chat::TaskItem {
                id: "1".into(),
                title: "Refactor parser".into(),
                status: crate::chat::TaskStatus::Done,
            },
            crate::chat::TaskItem {
                id: "2".into(),
                title: "Add regression tests".into(),
                status: crate::chat::TaskStatus::InProgress,
            },
        ];
        chat.set_compaction(2, "Summary of earlier work.".into());

        let active = active_messages(&chat);
        let summary = active[0]["content"].as_str().unwrap();
        assert!(summary.contains("<tasks>"), "expected <tasks> section in compaction summary: {summary}");
        assert!(summary.contains("[x] Refactor parser"), "{summary}");
        assert!(summary.contains("[>] Add regression tests"), "{summary}");

        // Updating `chat.tasks` after compaction must NOT mutate `active[0]` (preserves KV/prompt caches).
        chat.tasks[1].status = crate::chat::TaskStatus::Done;
        let active_after = active_messages(&chat);
        assert_eq!(
            active_after[0]["content"],
            active[0]["content"],
            "post-compaction task edits must not mutate active[0]"
        );

        // Dangling `subagent(apply_patch=...)` must be classified as Unsafe (mutating), not Safe.
        chat.messages.push(json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_patch_1",
                "type": "function",
                "function": {
                    "name": "subagent",
                    "arguments": "{\"apply_patch\":\"/tmp/wt.patch\"}"
                }
            }]
        }));
        let repaired = active_messages(&chat);
        let receipt = repaired.last().unwrap()["content"].as_str().unwrap();
        assert!(
            receipt.contains("may have partially executed"),
            "expected Unsafe receipt for dangling apply_patch, got: {receipt}"
        );
    }

    #[test]
    fn emergency_prune_skips_short_outputs_that_stub_would_inflate() {
        // 255 bytes of `read` output full of `pub const` lines: `format_pruned_stub` includes
        // key-fact lines plus wrapper text, producing a >300-byte stub that would inflate it.
        let short_output = "\
pub const ALPHA_VALUE: usize = 1001;
pub const BETA_VALUE: usize = 2002;
pub const GAMMA_VALUE: usize = 3003;
pub const DELTA_VALUE: usize = 4004;
pub const EPSILON_VALUE: usize = 5005;
pub const ZETA_VALUE: usize = 6006;
pub const ETA_VALUE: usize = 7007;
";
        assert!(short_output.len() >= 240);
        let mut msgs = vec![
            json!({"role": "user", "content": "read"}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"a.rs\"}"}},
                    {"id": "c2", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"b.rs\"}"}}
                ]
            }),
            json!({"role": "tool", "tool_call_id": "c1", "content": short_output}),
            json!({"role": "tool", "tool_call_id": "c2", "content": "recent"}),
        ];
        let mut state = PruneState::default();
        let pruned = emergency_prune_tool_outputs(&mut msgs, &mut state);
        assert_eq!(pruned, 0, "emergency prune must not inflate output into a longer stub");
        assert_eq!(msgs[2]["content"].as_str().unwrap(), short_output);
    }

    #[test]
    fn compaction_fallback_advances_past_leading_tool_batch() {
        let mut chat = Chat::new("p1");
        chat.messages.push(json!({"role": "user", "content": "start"}));
        let calls: Vec<Value> = (1..=6)
            .map(|i| {
                json!({
                    "id": format!("c{i}"),
                    "type": "function",
                    "function": {"name": "read", "arguments": "{}"}
                })
            })
            .collect();
        chat.messages.push(json!({"role": "assistant", "content": "", "tool_calls": calls}));
        for i in 1..=6 {
            chat.messages
                .push(json!({"role": "tool", "tool_call_id": format!("c{i}"), "content": "ok"}));
        }
        chat.messages.push(json!({"role": "assistant", "content": "summary"}));
        chat.messages.push(json!({"role": "user", "content": "next"}));

        let plan = plan_compaction(&chat, 20_000, 6).expect("fallback must advance past tool batch");
        assert_eq!(plan.split_index, 8);
        assert_eq!(compaction_split_index(&chat, 6), Some(8));
    }

    #[test]
    fn min_prune_epoch_savings_scales_between_single_tool_cap_and_compaction_gap() {
        for window in [16_384u64, 24_576, 32_768, 65_536, 100_000, 200_000] {
            let b = ContextBudget::for_window(window);
            let min_save = b.min_prune_epoch_savings();
            let compact_gap = b.compact_threshold().saturating_sub(b.prune_threshold());
            assert!(min_save > 0, "window={window}: expected positive min_prune_epoch_savings");
            assert!(
                min_save < compact_gap,
                "window={window}: min_prune_epoch_savings ({min_save}) must stay below compact-prune gap ({compact_gap})"
            );
            if window <= 65_536 {
                let single_cap_tokens = (crate::tools::inline_output_cap(window) as u64).div_ceil(4);
                assert!(
                    min_save > single_cap_tokens,
                    "window={window}: min_prune_epoch_savings ({min_save}) must exceed one capped tool output ({single_cap_tokens}) to prevent 1-message sliding-window thrashing"
                );
            }
        }
    }

    #[test]
    fn pruning_skips_futile_single_message_prune_above_threshold() {
        let budget = ContextBudget::for_window(24_576); // prune=15,974, target=11,059, min_save=2,457
        let system = json!({"role": "system", "content": "sys"});
        // Heavy non-prunable floor (~15,600 tokens) + 1 medium eligible tool (~400 tok) + 4 recent tools.
        let mut msgs = vec![
            json!({"role": "user", "content": "implement WAL"}),
            json!({"role": "assistant", "content": "a".repeat(62_400)}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "t0", "type": "function", "function": {"name": "bash", "arguments": r#"{"command":"cargo test"}"#}}
                ]
            }),
            json!({"role": "tool", "tool_call_id": "t0", "content": "out\n".repeat(400)}), // 1,600 chars (~400 tok)
        ];
        for i in 1..=4 {
            msgs.push(json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": format!("r{i}"), "type": "function", "function": {"name": "edit", "arguments": "{}"}}
                ]
            }));
            msgs.push(json!({"role": "tool", "tool_call_id": format!("r{i}"), "content": "edited ok"}));
        }

        let before = msgs.clone();
        let mut state = PruneState::default();
        let est_before = estimate_request_tokens(&system, &msgs, &[]);
        assert!(est_before >= budget.prune_threshold(), "est_before={est_before}");

        let report = apply_pruning_epoch(&system, &mut msgs, &[], &budget, &mut state);
        assert!(
            !report.epoch_triggered,
            "futile 1-message ~400-token prune must be skipped to preserve KV prefix cache"
        );
        assert_eq!(report.newly_pruned, 0);
        assert_eq!(state.epoch, 0);
        assert_eq!(state.pruned_count(), 0);
        assert_eq!(msgs, before, "deferred prune must leave messages byte-for-byte identical");
    }

    #[test]
    fn pruning_defers_low_yield_trickle_and_batches_across_discrete_epochs_on_24k_window() {
        // Reproduces C4-rust-wal-compaction (24k ctx): context hovers at ~16.2k–18.5k while each
        // step appends one ~800-token tool output, sliding one older output out of `keep_recent_tools = 4`.
        let budget = ContextBudget::for_window(24_576);
        let system = json!({"role": "system", "content": "sys"});
        let mut history = vec![
            json!({"role": "user", "content": "implement miniwal"}),
            // Non-prunable assistant code/reasoning baseline (~14,000 tokens).
            json!({"role": "assistant", "content": "c".repeat(56_000)}),
        ];
        // Seed 4 protected recent tool outputs (~800 tokens each -> ~3,200 tok; total ~17.2k > 15,974).
        let medium_out = "test line output\n".repeat(190); // 3,230 chars ≈ 808 tokens
        for i in 0..4 {
            history.push(json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": format!("t{i}"), "type": "function", "function": {"name": "bash", "arguments": r#"{"command":"cargo test"}"#}}]
            }));
            history.push(json!({
                "role": "tool",
                "tool_call_id": format!("t{i}"),
                "content": medium_out
            }));
        }

        let mut state = PruneState::default();
        let mut epochs_triggered = 0usize;
        let mut batch_sizes: Vec<usize> = Vec::new();
        let mut prev_active: Vec<Value> = Vec::new();
        let mut prefix_hits = 0usize;

        for step in 4..12 {
            history.push(json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": format!("t{step}"), "type": "function", "function": {"name": "bash", "arguments": r#"{"command":"cargo test"}"#}}]
            }));
            history.push(json!({
                "role": "tool",
                "tool_call_id": format!("t{step}"),
                "content": medium_out
            }));

            let mut active = history.clone();
            let report = apply_pruning_epoch(&system, &mut active, &[], &budget, &mut state);
            if report.epoch_triggered {
                epochs_triggered += 1;
                batch_sizes.push(report.newly_pruned);
            } else if !prev_active.is_empty() && active[..prev_active.len()] == prev_active[..] {
                prefix_hits += 1;
            }
            prev_active = active;
        }

        // Without batching, all 8 steps would fire 8 separate 1-message pruning epochs.
        // With `min_prune_epoch_savings` (~2,457 tok), ~4 medium outputs (~750 tok net each) batch
        // into one discrete epoch -> at most 2 epochs across 8 hovering steps!
        assert!(
            epochs_triggered <= 2,
            "expected <= 2 batched epochs across 8 hovering steps, got {epochs_triggered} (batches={batch_sizes:?})"
        );
        assert!(
            epochs_triggered >= 1,
            "expected at least 1 batched epoch once enough prunable outputs accumulated"
        );
        assert!(
            batch_sizes.iter().all(|&n| n >= 3),
            "each committed epoch should batch multiple medium tool outputs, got {batch_sizes:?}"
        );
        assert!(
            prefix_hits >= 5,
            "expected >= 5 uninterrupted prefix-cache-hit steps, got {prefix_hits}"
        );
    }

    #[test]
    fn pruning_averts_stage2_compaction_only_when_clearance_is_meaningful() {
        let budget = ContextBudget::for_window(24_576); // compact=19,660, min_save=2,457
        let system = json!({"role": "system", "content": "sys"});

        // Case A: At 20,000 tokens, a tiny 400-token prunable output cannot even drop below compact_threshold.
        let mut msgs_futile = vec![
            json!({"role": "user", "content": "task"}),
            json!({"role": "assistant", "content": "x".repeat(78_400)}), // 19,600 tok
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "small_old", "type": "function", "function": {"name": "bash", "arguments": r#"{"command":"ls"}"#}}]
            }),
            json!({"role": "tool", "tool_call_id": "small_old", "content": "file\n".repeat(320)}), // 1,600 chars (~400 tok)
        ];
        for i in 1..=4 {
            msgs_futile.push(json!({"role": "tool", "tool_call_id": format!("r{i}"), "content": "ok"}));
        }
        let mut state_a = PruneState::default();
        let (rep_a, _) = apply_pruning_epoch_with_observed(
            &system,
            &mut msgs_futile,
            &[],
            &budget,
            &mut state_a,
            None,
            Some(20_000),
        );
        assert!(!rep_a.epoch_triggered, "futile prune at compact_threshold must not fire");

        // Case B: At 20,000 tokens, a 1,500-token prunable output only clears compact_threshold
        // by ~1,160 (< min_save/2 = 1,228) and saves < 3/4 * min_save (1,842) — must NOT fire,
        // avoiding a wasted KV-cache bust right before Stage 2 compacts on the next step.
        let mut msgs_thin = vec![
            json!({"role": "user", "content": "task"}),
            json!({"role": "assistant", "content": "x".repeat(74_000)}), // 18,500 tok
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "thin_old", "type": "function", "function": {"name": "bash", "arguments": r#"{"command":"cargo test"}"#}}]
            }),
            json!({"role": "tool", "tool_call_id": "thin_old", "content": "line\n".repeat(1_200)}), // 6,000 chars (~1,500 tok)
        ];
        for i in 1..=4 {
            msgs_thin.push(json!({"role": "tool", "tool_call_id": format!("r{i}"), "content": "ok"}));
        }
        let mut state_b = PruneState::default();
        let (rep_b, _) = apply_pruning_epoch_with_observed(
            &system,
            &mut msgs_thin,
            &[],
            &budget,
            &mut state_b,
            None,
            Some(20_000),
        );
        assert!(
            !rep_b.epoch_triggered,
            "thin-clearance prune right at compact_threshold must not double-bust KV cache"
        );

        // Case C: At 20,000 tokens, a 2,100-token prunable output (< 2,457 normal batch threshold,
        // but >= 3/4 * min_save = 1,842 and clears compact_threshold by >= min_save/2 = 1,228)
        // SHOULD fire to meaningfully avert Stage 2 compaction with multi-step runway.
        let mut msgs_rescue = vec![
            json!({"role": "user", "content": "task"}),
            json!({"role": "assistant", "content": "x".repeat(71_600)}), // 17,900 tok
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "med_old", "type": "function", "function": {"name": "bash", "arguments": r#"{"command":"cargo test"}"#}}]
            }),
            json!({"role": "tool", "tool_call_id": "med_old", "content": "line\n".repeat(1_680)}), // 8,400 chars (~2,100 tok)
        ];
        for i in 1..=4 {
            msgs_rescue.push(json!({"role": "tool", "tool_call_id": format!("r{i}"), "content": "ok"}));
        }
        let mut state_c = PruneState::default();
        let (rep_c, raw_after) = apply_pruning_epoch_with_observed(
            &system,
            &mut msgs_rescue,
            &[],
            &budget,
            &mut state_c,
            None,
            Some(20_000),
        );
        assert!(rep_c.epoch_triggered, "meaningful compaction-averting prune should fire");
        assert_eq!(rep_c.newly_pruned, 1);
        assert!(
            raw_after <= budget.compact_threshold() - budget.min_prune_epoch_savings() / 2,
            "post-prune tokens ({raw_after}) should leave meaningful runway below compact_threshold ({})",
            budget.compact_threshold()
        );
    }

    #[test]
    fn superseded_detection_handles_normalized_paths_range_supersets_and_repeated_bash() {
        // Range superset + normalized `./` path + repeated bash commands are all marked superseded.
        let msgs = vec![
            json!({"role": "assistant", "content": "", "tool_calls": [
                {"id": "r1", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"./src/lib.rs","offset":1,"limit":100}"#}},
                {"id": "b1", "type": "function", "function": {"name": "bash", "arguments": r#"{"command":"cargo   test"}"#}}
            ]}),
            json!({"role": "tool", "tool_call_id": "r1", "content": "small slice"}),
            json!({"role": "tool", "tool_call_id": "b1", "content": "old test failure"}),
            json!({"role": "assistant", "content": "", "tool_calls": [
                {"id": "r2", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"src/lib.rs","offset":1,"limit":300}"#}},
                {"id": "b2", "type": "function", "function": {"name": "bash", "arguments": r#"{"command":"cargo test"}"#}}
            ]}),
            json!({"role": "tool", "tool_call_id": "r2", "content": "wider slice"}),
            json!({"role": "tool", "tool_call_id": "b2", "content": "new test pass"}),
        ];
        let tool_indices = vec![1, 2, 4, 5];
        let meta = build_tool_call_meta_by_index(&msgs);
        let sup = find_superseded_tool_indices(&tool_indices, &meta);
        assert!(sup.contains(&1), "earlier narrower ./src/lib.rs read should be superseded: {sup:?}");
        assert!(sup.contains(&2), "earlier repeated cargo test should be superseded: {sup:?}");
        assert!(!sup.contains(&4) && !sup.contains(&5));
    }

    #[test]
    fn compaction_pins_original_user_prompt_scales_budget_and_builds_cached_prefix() {
        let mut chat = Chat::new("p1");
        let original_goal = "Implement WAL compaction WITHOUT breaking public API signatures.";
        chat.messages = vec![
            json!({"role": "user", "content": original_goal}),
            json!({"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"src/wal.rs"}"#}}
            ]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "pub fn open() {}\n".repeat(120)}),
            json!({"role": "user", "content": "Your previous response was cut off at the token limit. Continue concisely."}),
            json!({"role": "assistant", "content": "Working on WAL."}),
            json!({"role": "assistant", "content": "Almost done."}),
        ];
        // Mid-turn split at index 4 should pin the genuine original user request (skipping the synthetic nudge).
        chat.set_compaction(4, "WAL inspected; edits pending.".into());
        let active = active_messages(&chat);
        let summary_text = active[0]["content"].as_str().unwrap();
        assert!(summary_text.contains("<user_request>"), "{summary_text}");
        assert!(summary_text.contains(original_goal), "{summary_text}");
        assert!(!summary_text.contains("cut off at the token limit"), "{summary_text}");

        // Window-scaled summary max_tokens.
        assert_eq!(compaction_summary_max_tokens(16_384), 1_024);
        assert!(compaction_summary_max_tokens(65_536) > 1_024);
        assert_eq!(compaction_summary_max_tokens(200_000), 2_048);

        // Progressive shrink-retry shrinks transcript strictly.
        let mut chat2 = Chat::new("p2");
        chat2.messages = vec![
            json!({"role": "user", "content": "Fix everything"}),
            json!({"role": "assistant", "content": "x".repeat(4_000)}),
            json!({"role": "assistant", "content": "y".repeat(4_000)}),
            json!({"role": "user", "content": "next"}),
        ];
        let plan = CompactionPlan {
            split_index: 3,
            is_split_turn: false,
            turn_user_index: None,
            read_files: Vec::new(),
            modified_files: Vec::new(),
        };
        let p100 = build_compaction_prompt_with_scale(&chat2, &plan, 16_384, None, 100);
        let p70 = build_compaction_prompt_with_scale(&chat2, &plan, 16_384, None, 70);
        let p45 = build_compaction_prompt_with_scale(&chat2, &plan, 16_384, None, 45);
        assert!(p70[1]["content"].as_str().unwrap().len() < p100[1]["content"].as_str().unwrap().len());
        assert!(p45[1]["content"].as_str().unwrap().len() < p70[1]["content"].as_str().unwrap().len());

        // Cached compaction messages reuse the exact prefix up to split_index + trailing directive.
        let budget = ContextBudget::for_window(65_536);
        let cached = build_cached_compaction_messages(
            &chat2,
            &plan,
            WireProtocol::OpenAiCompletions,
            &budget,
            Some("preserve API constraints"),
        );
        assert_eq!(cached.len(), 4); // 3 prefix messages + 1 trailing compaction instruction
        assert_eq!(cached[0]["content"], "Fix everything");
        let last = cached.last().unwrap()["content"].as_str().unwrap();
        assert!(last.contains("Context compaction request") && last.contains("preserve API constraints"));
    }

    #[test]
    fn pruned_bash_and_error_stubs_preserve_diagnostics_and_exit_tail() {
        let mut bash_out = "Compiling app v0.1.0\n".to_string();
        for i in 0..80 {
            bash_out.push_str(&format!("   Compiling dep_{i} v0.1.0\n"));
        }
        bash_out.push_str("error[E0308]: mismatched types in src/wal.rs:42\n");
        bash_out.push_str("test result: FAILED. 12 passed; 1 failed\n");
        bash_out.push_str("(exit code 101)\n");

        let meta = ToolCallMeta {
            summary: "bash \"cargo test\"".into(),
            file_path: None,
            extra_write_paths: Vec::new(),
            is_read: false,
            read_range: None,
            is_write: false,
            bash_command: Some("cargo test".into()),
        };
        let stub = format_pruned_stub(Some(&meta), &bash_out);
        assert!(stub.contains("Tail/errors:"), "{stub}");
        assert!(stub.contains("error[E0308]: mismatched types"), "{stub}");
        assert!(stub.contains("exit code 101"), "{stub}");
        assert!(stub.len() < bash_out.len() / 2, "stub too large: {}", stub.len());

        // Non-bash Error output also retains its diagnostic tail rather than only line 1.
        let err_out = format!(
            "Error: patch rejected\n{}\nfailed assertion: expected 42 got 0\n",
            "context line\n".repeat(80)
        );
        let edit_meta = ToolCallMeta {
            summary: "edit src/wal.rs".into(),
            file_path: Some("src/wal.rs".into()),
            extra_write_paths: Vec::new(),
            is_read: false,
            read_range: None,
            is_write: true,
            bash_command: None,
        };
        let err_stub = format_pruned_stub(Some(&edit_meta), &err_out);
        assert!(err_stub.contains("Tail/errors:") && err_stub.contains("failed assertion"), "{err_stub}");
    }

    #[test]
    fn epoch_scoped_reasoning_pruning_keeps_recent_k_and_stays_kv_stable_between_epochs() {
        let system = json!({"role": "system", "content": "sys"});
        let make_turn = |id: &str, reasoning_len: usize, tool_len: usize| -> [Value; 2] {
            [
                json!({
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": format!("plan-{id}: {}", "r".repeat(reasoning_len)),
                    "tool_calls": [{
                        "id": id,
                        "type": "function",
                        "function": {"name": "read", "arguments": format!(r#"{{"path":"src/{id}.rs"}}"#)}
                    }]
                }),
                json!({
                    "role": "tool",
                    "tool_call_id": id,
                    "content": "x".repeat(tool_len),
                }),
            ]
        };

        // 5 assistant turns × ~1,000 tokens of reasoning each (small tool outputs so pruning
        // must come from older `reasoning_content`). Window = 8,000 -> threshold 65% = 5,200,
        // target 45% = 3,600. With `keep_recent_reasoning = 3`, turns c1 & c2 are eligible while
        // c3, c4, c5 MUST remain intact.
        let mut base = vec![json!({"role": "user", "content": "debug wal"})];
        for id in ["c1", "c2", "c3", "c4", "c5"] {
            base.extend(make_turn(id, 4_000, 120));
        }

        let budget = ContextBudget {
            context_window: 8_000,
            prune_ratio: 0.65,
            prune_target_ratio: 0.45,
            compact_ratio: 0.85,
            keep_recent_tools: 4,
            keep_recent_reasoning: 3,
            keep_recent_messages: 6,
            keep_recent_tokens: 2_000,
        };
        let mut state = PruneState::default();

        // Below threshold (only 3 turns): no epoch fires, no reasoning stripped.
        let mut small = base[..7].to_vec();
        let r0 = apply_pruning_epoch(&system, &mut small, &[], &budget, &mut state);
        assert!(!r0.epoch_triggered);
        assert_eq!(r0.newly_pruned_reasoning, 0);
        assert!(small[1].get("reasoning_content").is_some());

        // Crossing threshold with 5 turns: Epoch 1 fires, clearing c1 & c2 reasoning only.
        let mut step1 = base.clone();
        let r1 = apply_pruning_epoch(&system, &mut step1, &[], &budget, &mut state);
        assert!(r1.epoch_triggered);
        assert_eq!(r1.epoch, 1);
        assert_eq!(r1.newly_pruned_reasoning, 2);
        assert_eq!(r1.total_pruned_reasoning, 2);
        assert!(step1[1].get("reasoning_content").is_none(), "c1 reasoning must be pruned");
        assert!(step1[3].get("reasoning_content").is_none(), "c2 reasoning must be pruned");
        assert!(step1[5].get("reasoning_content").is_some(), "c3 (within K=3) must stay intact");
        assert!(step1[7].get("reasoning_content").is_some(), "c4 (within K=3) must stay intact");
        assert!(step1[9].get("reasoning_content").is_some(), "c5 (within K=3) must stay intact");

        // Next step adds one modest turn (still below 65% threshold): NO new epoch fires,
        // and the entire prefix `step2[..base.len()]` is byte-for-byte identical to `step1`!
        let mut step2 = base.clone();
        step2.extend(make_turn("c6", 400, 120));
        let r2 = apply_pruning_epoch(&system, &mut step2, &[], &budget, &mut state);
        assert!(!r2.epoch_triggered);
        assert_eq!(r2.epoch, 1);
        assert_eq!(r2.newly_pruned_reasoning, 0);
        assert_eq!(r2.total_pruned_reasoning, 2);
        assert_eq!(step2[..base.len()], step1[..], "prefix must stay KV-cache-stable between epochs");
        assert!(step2[5].get("reasoning_content").is_some(), "c3 stays intact until next epoch");
        assert!(step2[11].get("reasoning_content").is_some(), "c6 stays intact");

        // Serde persistence & fork trimming via `retain_existing_calls`.
        let json_state = serde_json::to_string(&state).unwrap();
        let mut reloaded: PruneState = serde_json::from_str(&json_state).unwrap();
        assert_eq!(reloaded.pruned_reasoning_count(), 2);
        reloaded.retain_existing_calls(&base[..3]); // keeps only c1
        assert_eq!(reloaded.pruned_reasoning_count(), 1);
        assert_eq!(reloaded.epoch, 1);
        reloaded.retain_existing_calls(&base[..1]); // keeps only user msg
        assert!(reloaded.is_empty());
    }

    #[test]
    fn reused_call_id_on_recent_assistant_turn_never_strips_recent_reasoning() {
        let mut msgs = vec![
            json!({"role": "user", "content": "turn 1"}),
            json!({
                "role": "assistant",
                "content": "",
                "reasoning_content": "old reasoning ".repeat(30),
                "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"a.rs"}"#}}]
            }),
            json!({"role": "tool", "tool_call_id": "call_0", "content": "ok"}),
            json!({
                "role": "assistant",
                "content": "",
                "reasoning_content": "fresh recent reasoning",
                "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"b.rs"}"#}}]
            }),
            json!({"role": "tool", "tool_call_id": "call_0", "content": "ok"}),
        ];
        let mut state = PruneState::default();
        state.pruned_reasoning_call_ids.insert("call_0".into());
        let budget = ContextBudget::for_window(24_576);
        reapply_existing_pruning_stubs(&mut msgs, &budget, &state);
        // Both are within K=3 and share reused `call_0`, so the protected recent turn keeps its reasoning.
        assert!(msgs[3].get("reasoning_content").is_some());
    }

    #[test]
    fn compaction_scale_shrinks_tool_outputs_and_plan_ignores_entropy_display() {
        // 1. `build_compaction_prompt_with_scale` must shrink large `role: "tool"` outputs too.
        let mut chat = Chat::new("proj");
        chat.messages.push(json!({"role": "user", "content": "inspect"}));
        for i in 0..6 {
            chat.messages.push(json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": format!("c{i}"), "type": "function", "function": {"name": "read", "arguments": "{}"}}]
            }));
            chat.messages.push(json!({
                "role": "tool",
                "tool_call_id": format!("c{i}"),
                "content": format!("line_{i} ").repeat(400)
            }));
        }
        chat.messages.push(json!({"role": "assistant", "content": "done"}));
        let plan = plan_compaction(&chat, 200, 2).expect("compaction plan");
        let p100 = build_compaction_prompt_with_scale(&chat, &plan, 32_768, None, 100)[1]["content"]
            .as_str()
            .unwrap()
            .len();
        let p70 = build_compaction_prompt_with_scale(&chat, &plan, 32_768, None, 70)[1]["content"]
            .as_str()
            .unwrap()
            .len();
        let p45 = build_compaction_prompt_with_scale(&chat, &plan, 32_768, None, 45)[1]["content"]
            .as_str()
            .unwrap()
            .len();
        assert!(p70 < p100 && p45 < p70, "expected strict shrink: {p100} -> {p70} -> {p45}");

        // 2. `plan_compaction` must not count huge UI-only `entropy_display` diffs against `keep_recent_tokens`.
        let mut c_plain = Chat::new("proj");
        let mut c_disp = Chat::new("proj");
        for c in [&mut c_plain, &mut c_disp] {
            c.messages.push(json!({"role": "user", "content": "old ".repeat(200)}));
            c.messages.push(json!({"role": "assistant", "content": "reply ".repeat(200)}));
            c.messages.push(json!({"role": "user", "content": "recent edit"}));
            c.messages.push(json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "e1", "type": "function", "function": {"name": "edit", "arguments": r#"{"path":"a.rs"}"#}}]
            }));
        }
        c_plain.messages.push(json!({
            "role": "tool",
            "tool_call_id": "e1",
            "content": "Edited a.rs (1 replacement)."
        }));
        c_disp.messages.push(json!({
            "role": "tool",
            "tool_call_id": "e1",
            "content": "Edited a.rs (1 replacement).",
            "entropy_display": "+diff line\n".repeat(1_500)
        }));
        let plan_plain = plan_compaction(&c_plain, 400, 1).unwrap();
        let plan_disp = plan_compaction(&c_disp, 400, 1).unwrap();
        assert_eq!(plan_plain.split_index, plan_disp.split_index);

        // 3. `is_diagnostic_line` ignores passing `0 failed` test summaries.
        assert!(!is_diagnostic_line(
            "test result: ok. 12 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out"
        ));
        assert!(is_diagnostic_line(
            "test result: FAILED. 11 passed; 1 failed; 0 ignored"
        ));
        assert_eq!(strip_read_gutter("34: pub fn foo() {}"), "pub fn foo() {}");
        assert_eq!(strip_read_gutter("  34 | pub fn foo() {}"), "pub fn foo() {}");
    }

    #[test]
    fn kv_cache_prefix_is_byte_stable_across_metadata_and_appended_turns() {
        let mut chat = Chat::new("proj");
        chat.messages.push(json!({"role": "user", "content": "Inspect lib.rs"}));
        chat.messages.push(json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"src/lib.rs"}"#}}]
        }));
        chat.messages.push(json!({
            "role": "tool",
            "tool_call_id": "c1",
            "content": "pub fn alpha() {}",
            "entropy_display": "UI-only diff"
        }));
        chat.messages.push(json!({"role": "assistant", "content": "Read alpha."}));
        chat.set_compaction_with_files(
            2,
            "Earlier summary.".into(),
            vec!["src/lib.rs".into()],
            vec![],
        );

        let budget = ContextBudget::for_window(65_536);
        let snap1: Vec<String> = active_messages(&chat)
            .iter()
            .map(|m| serde_json::to_string(m).unwrap())
            .collect();

        // Mutating non-wire metadata and live tasks must leave the post-compaction prefix
        // byte-for-byte identical.
        chat.updated += 9_999;
        chat.title = "Renamed session".into();
        chat.session_cost_usd += 1.25;
        chat.session_prompt_tokens += 50_000;
        chat.tasks.push(crate::chat::TaskItem {
            id: "t1".into(),
            title: "Verify cache stability".into(),
            status: crate::chat::TaskStatus::InProgress,
        });
        let snap2: Vec<String> = active_messages(&chat)
            .iter()
            .map(|m| serde_json::to_string(m).unwrap())
            .collect();
        assert_eq!(snap1, snap2, "non-wire metadata/task mutations must not alter projected wire bytes");

        // Appending a new turn below the pruning threshold must preserve every earlier prefix
        // message byte-for-byte (append-only prefix invariant).
        chat.messages.push(json!({"role": "user", "content": "Next step"}));
        let mut msgs = active_messages(&chat);
        let sys = json!({"role": "system", "content": "base"});
        let _ = apply_pruning_epoch(&sys, &mut msgs, &[], &budget, &mut chat.prune_state);
        let snap3: Vec<String> = msgs
            .iter()
            .take(snap1.len())
            .map(|m| serde_json::to_string(m).unwrap())
            .collect();
        assert_eq!(snap1, snap3, "appending a turn must keep prior wire prefix byte-identical");

        // Built-in tool schemas must serialize byte-identically across invocations.
        let t1 = serde_json::to_string(&crate::engine::tasks_tool_definition()).unwrap();
        let t2 = serde_json::to_string(&crate::engine::tasks_tool_definition()).unwrap();
        assert_eq!(t1, t2);
    }

    #[test]
    fn repair_dangling_wire_tool_calls_strips_orphaned_and_mismatched_tool_results() {
        let mut chat = Chat::new("p1");
        chat.messages = vec![
            json!({"role": "tool", "tool_call_id": "leading_orphan", "content": "stray"}),
            json!({"role": "user", "content": "hi"}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]
            }),
            json!({"role": "tool", "tool_call_id": "c1", "content": "ok"}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "duplicate"}),
            json!({"role": "tool", "tool_call_id": "unknown_id", "content": "wrong"}),
            json!({"role": "user", "content": "next"}),
            json!({"role": "tool", "tool_call_id": "trailing_orphan", "content": "stray2"}),
        ];
        let msgs = active_messages_for_wire(&chat, WireProtocol::AnthropicMessages);
        let roles_and_ids: Vec<(&str, Option<&str>)> = msgs
            .iter()
            .map(|m| (m["role"].as_str().unwrap_or(""), m["tool_call_id"].as_str()))
            .collect();
        assert_eq!(
            roles_and_ids,
            vec![
                ("user", None),
                ("assistant", None),
                ("tool", Some("c1")),
                ("user", None),
            ]
        );
    }

    #[test]
    fn ultra_large_context_budget_and_compaction_scale_for_256k_and_1m() {
        let b200 = ContextBudget::for_window(200_000);
        let b256 = ContextBudget::for_window(262_144);
        let b1m = ContextBudget::for_window(1_048_576);

        // Preserve existing 200k behavior while scaling >= 250k windows.
        assert_eq!(b200.keep_recent_tokens, 20_000);
        assert_eq!(compaction_summary_max_tokens(200_000), 2_048);

        assert!(b256.keep_recent_tokens > b200.keep_recent_tokens);
        assert_eq!(b256.keep_recent_tools, 10);
        assert_eq!(b256.keep_recent_reasoning, 4);
        assert_eq!(b256.keep_recent_messages, 8);
        assert!(b256.prune_ratio >= 0.80);

        assert_eq!(b1m.keep_recent_tokens, 64_000);
        assert_eq!(compaction_summary_max_tokens(1_048_576), 4_096);
        assert!(compaction_summary_max_tokens(262_144) > 2_048);

        // Pruning epoch hysteresis invariant: min_prune_epoch_savings > single tool cap tokens
        // and strictly < compact_gap.
        for (window, budget) in [(262_144u64, &b256), (1_048_576u64, &b1m)] {
            let cap_tokens = (crate::tools::inline_output_cap(window) / 4) as u64;
            let min_save = budget.min_prune_epoch_savings();
            let compact_gap = budget
                .compact_threshold()
                .saturating_sub(budget.prune_threshold());
            assert!(
                min_save > cap_tokens,
                "window={window}: min_save={min_save} should exceed single cap_tokens={cap_tokens}"
            );
            assert!(
                min_save < compact_gap,
                "window={window}: min_save={min_save} must stay below compact_gap={compact_gap}"
            );
        }
    }

    #[test]
    fn compaction_summary_attaches_metadata_blocks_even_when_prose_mentions_tags() {
        assert!(!has_xml_section(
            "Updated <read_files> and <modified_files> handling plus <tasks> and <user_request>.",
            "read_files"
        ));
        assert!(!has_xml_section("<read_files>inline</read_files>", "read_files"));
        assert!(!has_xml_section("<read_files>\nunclosed only", "read_files"));
        assert!(!has_xml_section("</read_files>\n<read_files>", "read_files"));
        assert!(has_xml_section(
            "Notes:\n  <read_files>  \nsrc/lib.rs\n  </read_files>  \nDone.",
            "read_files"
        ));

        let mut chat = Chat::new("entropy");
        chat.messages = vec![
            json!({"role": "user", "content": "Fix XML tag anchoring in context.rs"}),
            json!({"role": "assistant", "content": "Inspecting context.rs"}),
            json!({"role": "assistant", "content": "Continuing"}),
        ];
        chat.tasks = vec![crate::chat::TaskItem {
            id: "1".into(),
            title: "Anchor XML section checks".into(),
            status: crate::chat::TaskStatus::InProgress,
        }];
        // Summary prose mentions every tag name inline, which must NOT suppress harness blocks.
        let prose_summary = "\
            - Fixed `build_compaction_summary_message` checks for <user_request>, <read_files>, \
            <modified_files>, and <tasks> so inline mentions don't drop metadata.\n\
            - Even a line mentioning <read_files> and </read_files> inline is prose, not a section.";
        chat.set_compaction_with_files(
            2,
            prose_summary.into(),
            vec!["crates/entropy/src/context.rs".into()],
            vec!["crates/entropy/src/engine/sse.rs".into()],
        );

        let active = active_messages(&chat);
        let content = active[0]["content"].as_str().unwrap();
        assert!(
            content.contains("\n<user_request>\nFix XML tag anchoring in context.rs\n</user_request>"),
            "missing pinned <user_request> block:\n{content}"
        );
        assert!(
            content.contains("\n<read_files>\ncrates/entropy/src/context.rs\n</read_files>"),
            "missing <read_files> block:\n{content}"
        );
        assert!(
            content.contains("\n<modified_files>\ncrates/entropy/src/engine/sse.rs\n</modified_files>"),
            "missing <modified_files> block:\n{content}"
        );
        assert!(
            content.contains("\n<tasks>\nTasks (0/1 done):\n1. [>] Anchor XML section checks\n</tasks>"),
            "missing <tasks> block:\n{content}"
        );

        // If the summary genuinely already contains a line-anchored `<read_files>...</read_files>`
        // section, it must NOT be duplicated.
        chat.set_compaction_with_files(
            2,
            "Summary body.\n\n<read_files>\nalready/included.rs\n</read_files>".into(),
            vec!["crates/entropy/src/context.rs".into()],
            vec![],
        );
        let deduped = active_messages(&chat)[0]["content"].as_str().unwrap().to_string();
        assert_eq!(deduped.matches("\n<read_files>\n").count(), 1, "{deduped}");
        assert!(!deduped.contains("crates/entropy/src/context.rs"), "{deduped}");
    }

    #[test]
    fn pruning_state_caches_stubs_preserves_equality_and_reuses_across_steps() {
        let system = json!({"role": "system", "content": "sys"});
        let big_read = format!(
            "  1 | pub const CACHE_MAGIC: u64 = 42;\n{}",
            "  2 | // filler line\n".repeat(400)
        );
        let base_msgs = vec![
            json!({"role": "user", "content": "inspect"}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"src/a.rs"}"#}},
                    {"id": "call_2", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"src/b.rs"}"#}}
                ]
            }),
            json!({"role": "tool", "tool_call_id": "call_1", "content": big_read.clone()}),
            json!({"role": "tool", "tool_call_id": "call_2", "content": "recent"}),
        ];
        let budget = ContextBudget {
            context_window: 2_000,
            prune_ratio: 0.40,
            prune_target_ratio: 0.20,
            compact_ratio: 0.85,
            keep_recent_tools: 1,
            keep_recent_reasoning: 3,
            keep_recent_messages: 2,
            keep_recent_tokens: 500,
        };
        let mut state = PruneState::default();

        // Step 1: triggers epoch 1 and caches the generated stub for `call_1`.
        let mut step1 = base_msgs.clone();
        let (r1, _) = apply_pruning_epoch_with_observed(&system, &mut step1, &[], &budget, &mut state, None, None);
        assert!(r1.epoch_triggered);
        assert_eq!(r1.newly_pruned, 1);
        let expected_stub = step1[2]["content"].as_str().unwrap().to_string();
        assert_eq!(state.stub_cache.get("call_1").map(String::as_str), Some(expected_stub.as_str()));

        // Serde round-trip drops `#[serde(skip)] stub_cache`, yet `PartialEq` still holds!
        let serialized = serde_json::to_string(&state).unwrap();
        assert!(!serialized.contains("stub_cache"), "stub_cache must not serialize: {serialized}");
        let mut reloaded: PruneState = serde_json::from_str(&serialized).unwrap();
        assert_eq!(state, reloaded, "PruneState PartialEq must ignore transient stub_cache");
        assert!(reloaded.stub_cache.is_empty());

        // Step 2 with warm cache re-applies the identical stub directly from `stub_cache`.
        let mut step2 = base_msgs.clone();
        let (r2, _) = apply_pruning_epoch_with_observed(&system, &mut step2, &[], &budget, &mut state, None, None);
        assert!(!r2.epoch_triggered);
        assert_eq!(r2.total_stubbed, 1);
        assert_eq!(step2[2]["content"].as_str(), Some(expected_stub.as_str()));

        // Step 2 with cold deserialized state repopulates `stub_cache` on first reapply and matches byte-for-byte.
        let mut step2_reloaded = base_msgs.clone();
        let (r2_cold, _) = apply_pruning_epoch_with_observed(
            &system,
            &mut step2_reloaded,
            &[],
            &budget,
            &mut reloaded,
            None,
            None,
        );
        assert!(!r2_cold.epoch_triggered);
        assert_eq!(step2_reloaded[2]["content"].as_str(), Some(expected_stub.as_str()));
        assert_eq!(reloaded.stub_cache.get("call_1").map(String::as_str), Some(expected_stub.as_str()));

        // `retain_existing_calls` and `reset` both evict stale cache entries.
        reloaded.retain_existing_calls(&base_msgs[..1]);
        assert!(reloaded.stub_cache.is_empty());
        state.reset();
        assert!(state.stub_cache.is_empty());
    }

    #[test]
    fn cached_compaction_preserves_full_prefix_for_anthropic_breakpoints() {
        let mut chat = Chat::new("p1");
        chat.messages = vec![
            json!({"role": "user", "content": "step 1"}),
            json!({"role": "assistant", "content": "reply 1"}),
            json!({"role": "user", "content": "step 2"}),
            json!({"role": "assistant", "content": "reply 2"}),
            json!({"role": "user", "content": "step 3"}),
        ];
        let plan = CompactionPlan {
            split_index: 2,
            is_split_turn: false,
            turn_user_index: None,
            read_files: Vec::new(),
            modified_files: Vec::new(),
        };
        let budget = ContextBudget::for_window(200_000);

        let openai_cached = build_cached_compaction_messages(
            &chat,
            &plan,
            WireProtocol::OpenAiCompletions,
            &budget,
            None,
        );
        assert_eq!(openai_cached.len(), 3); // messages[..2] + compaction instruction

        let anthropic_cached = build_cached_compaction_messages(
            &chat,
            &plan,
            WireProtocol::AnthropicMessages,
            &budget,
            None,
        );
        // Preserves full active prefix (5 messages) + compaction instruction so Anthropic's
        // last-two-user-message `cache_control` breakpoints stay anchored on the warm turn.
        assert_eq!(anthropic_cached.len(), 6);
        assert_eq!(anthropic_cached[4]["content"], "step 3");
        assert!(anthropic_cached[5]["content"]
            .as_str()
            .unwrap()
            .contains("Context compaction request"));
    }

    #[test]
    fn cached_compaction_override_preserves_kv_prefix_when_active_user_sliced_off() {
        let mut chat = Chat::new("proj");
        chat.messages = vec![
            json!({"role": "user", "content": "turn 1"}),
            json!({
                "role": "assistant",
                "content": "",
                "reasoning": "old reasoning that was stripped on live turn 2",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]
            }),
            json!({"role": "tool", "tool_call_id": "c1", "content": "ok"}),
            json!({"role": "assistant", "content": "done 1"}),
        ];
        let plan = CompactionPlan {
            split_index: 4,
            is_split_turn: false,
            turn_user_index: None,
            read_files: Vec::new(),
            modified_files: Vec::new(),
        };
        let budget = ContextBudget::for_window(128_000);
        // Simulate original chat having a turn-2 user message at index 4 (sliced off for bg compaction).
        let cached = build_cached_compaction_messages_with_last_user_pos(
            &chat,
            &plan,
            WireProtocol::OpenAiCompletions,
            &budget,
            None,
            Some(Some(4)),
        );
        assert!(
            cached[1].get("reasoning_content").is_none(),
            "historical turn-1 reasoning must stay stripped to preserve KV cache prefix"
        );
    }

    #[test]
    fn batched_read_paths_tracked_in_compaction_and_pruning_stubs() {
        let messages = vec![
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_batch",
                    "type": "function",
                    "function": {
                        "name": "read",
                        "arguments": r#"{"paths":["src/a.rs","src/b.rs"]}"#
                    }
                }]
            }),
            json!({
                "role": "tool",
                "tool_call_id": "call_batch",
                "content": "fn alpha() {}\n".repeat(80)
            }),
        ];
        let mut chat = Chat::new("proj");
        chat.messages = messages.clone();
        let (read_files, modified_files) = collect_compacted_files(&chat, chat.messages.len());
        assert!(read_files.contains(&"src/a.rs".to_string()), "{read_files:?}");
        assert!(read_files.contains(&"src/b.rs".to_string()), "{read_files:?}");
        assert!(modified_files.is_empty());

        let meta = build_tool_call_meta_by_index(&messages);
        let stub = format_pruned_stub(meta[1].as_ref(), messages[1]["content"].as_str().unwrap());
        assert!(stub.contains("read src/a.rs, src/b.rs"), "{stub}");
        assert!(!stub.contains("read ?"), "{stub}");
    }

    #[test]
    fn compaction_config_raises_and_overrides_provider_soft_cap_and_respects_clear_boundary() {
        // 1. 1M Anthropic soft cap (~367k) can be raised via `max_tokens`, disabled via `0`
        //    while keeping `buffer`, or overridden via `buffer` alone with healthy `prune_ratio`.
        let anth = ContextBudget::for_window_and_wire(1_000_000, WireProtocol::AnthropicMessages);
        assert_eq!(anth.compact_threshold(), ANTHROPIC_1M_SOFT_COMPACT_TOKENS);

        let raised = anth.with_compaction_config(&crate::config::CompactionConfig {
            buffer: None,
            auto_compact_at: None,
            max_tokens: Some(600_000),
            background: None,
            price_tier_tokens: None,
        });
        assert!(
            (595_000..=605_000).contains(&raised.compact_threshold()),
            "expected explicit max_tokens=600k to raise above 367k soft cap, got {}",
            raised.compact_threshold()
        );
        assert!(
            raised.prune_ratio > 0.50,
            "prune_ratio should scale up with raised ceiling, got {}",
            raised.prune_ratio
        );

        let disabled_with_buf = anth.with_compaction_config(&crate::config::CompactionConfig {
            buffer: Some("20%".into()),
            auto_compact_at: None,
            max_tokens: Some(0),
            background: None,
            price_tier_tokens: None,
        });
        assert!(
            (795_000..=805_000).contains(&disabled_with_buf.compact_threshold()),
            "max_tokens=0 + buffer=20% must honor 800k, got {}",
            disabled_with_buf.compact_threshold()
        );
        assert!(
            disabled_with_buf.prune_ratio > 0.60,
            "prune_ratio should not stay stuck at 32%, got {}",
            disabled_with_buf.prune_ratio
        );

        let buf_only = anth.with_compaction_config(&crate::config::CompactionConfig {
            buffer: Some("20%".into()),
            auto_compact_at: None,
            max_tokens: None,
            background: None,
            price_tier_tokens: None,
        });
        assert!((795_000..=805_000).contains(&buf_only.compact_threshold()));
        assert!(buf_only.prune_ratio > 0.60);

        // 2. Compaction split & prompt generation must respect `clear_before_index` and never
        //    leak pre-`/clear` messages into summaries.
        let mut chat = Chat::new("proj");
        chat.messages = vec![
            json!({"role": "user", "content": "PRE_CLEAR_SECRET_TOKEN"}),
            json!({"role": "assistant", "content": "Acknowledged pre-clear."}),
            json!({"role": "user", "content": "Turn 2 before clear"}),
            json!({"role": "assistant", "content": "Reply 2"}),
        ];
        chat.clear_context();
        chat.messages.extend([
            json!({"role": "user", "content": "Post-clear Q1"}),
            json!({"role": "assistant", "content": "Post-clear A1"}),
            json!({"role": "user", "content": "Post-clear Q2"}),
            json!({"role": "assistant", "content": "Post-clear A2"}),
            json!({"role": "user", "content": "Post-clear Q3"}),
            json!({"role": "assistant", "content": "Post-clear A3"}),
        ]);
        let split = compaction_split_index(&chat, 2).expect("post-clear messages should split");
        assert!(
            split >= 5,
            "split index must be strictly after clear_before_index (4), got {split}"
        );
        let plan = CompactionPlan {
            split_index: split,
            is_split_turn: false,
            turn_user_index: None,
            read_files: Vec::new(),
            modified_files: Vec::new(),
        };
        let prompt = build_compaction_prompt_with_options(&chat, &plan, 32_768, None);
        let serialized = serde_json::to_string(&prompt).unwrap();
        assert!(
            !serialized.contains("PRE_CLEAR_SECRET_TOKEN"),
            "compaction prompt must never include pre-/clear history: {serialized}"
        );
        assert!(serialized.contains("Post-clear Q1"));
    }

    #[test]
    fn estimate_tokens_excludes_opaque_reasoning_signatures_and_encrypted_content() {
        let blob = "A".repeat(40_000);
        let msg = json!({
            "role": "assistant",
            "content": "Done.",
            "reasoning_signature": blob,
            "reasoning_blocks": [
                { "type": "reasoning", "encrypted_content": blob },
                { "type": "thinking", "thinking": "short", "signature": blob },
                { "type": "redacted_thinking", "data": blob }
            ]
        });
        let est_val = estimate_value_tokens(&msg);
        let est_wire = estimate_wire_message_tokens(&msg);
        assert!(
            est_val < 500 && est_wire < 500,
            "opaque signatures/encrypted_content must not inflate token estimates (val={est_val}, wire={est_wire})"
        );
    }

    #[test]
    fn repair_dangling_wire_tool_calls_preserves_duplicate_tool_call_ids() {
        let mut msgs = vec![
            json!({ "role": "user", "content": "run two reads" }),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    { "id": "0", "type": "function", "function": { "name": "read", "arguments": "{\"path\":\"a.rs\"}" } },
                    { "id": "0", "type": "function", "function": { "name": "read", "arguments": "{\"path\":\"b.rs\"}" } }
                ]
            }),
            json!({ "role": "tool", "tool_call_id": "0", "content": "content a" }),
            json!({ "role": "tool", "tool_call_id": "0", "content": "content b" }),
        ];
        repair_dangling_wire_tool_calls(&mut msgs);
        let tool_msgs: Vec<&Value> = msgs
            .iter()
            .filter(|m| m["role"].as_str() == Some("tool"))
            .collect();
        assert_eq!(tool_msgs.len(), 2, "must preserve both matching tool results for duplicate id");
        assert_eq!(tool_msgs[0]["content"], "content a");
        assert_eq!(tool_msgs[1]["content"], "content b");
    }

    #[test]
    fn apply_patch_tracked_in_compacted_files_and_supersedes_prior_reads() {
        let mut chat = Chat::new("p1");
        let patch = "*** Begin Patch\n*** Update File: src/a.rs\n*** Move to: src/b.rs\n@@\n-old\n+new\n*** Add File: src/c.rs\n+hi\n*** End Patch\n";
        chat.messages = vec![
            json!({ "role": "user", "content": "patch files" }),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    { "id": "c1", "type": "function", "function": { "name": "read", "arguments": "{\"path\":\"src/a.rs\"}" } }
                ]
            }),
            json!({ "role": "tool", "tool_call_id": "c1", "content": "old" }),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    { "id": "c2", "type": "function", "function": { "name": "apply_patch", "arguments": serde_json::json!({"patch": patch}).to_string() } },
                    { "id": "c3", "type": "function", "function": { "name": "apply_patch", "arguments": serde_json::json!({"patch": "*** Begin Patch\n*** Add File: src/dry.rs\n+x\n*** End Patch\n", "dry_run": true}).to_string() } },
                    { "id": "c4", "type": "function", "function": { "name": "subagent", "arguments": serde_json::json!({"apply_patch": "work.patch", "dry_run": true}).to_string() } }
                ]
            }),
            json!({ "role": "tool", "tool_call_id": "c2", "content": "Applied patch." }),
            json!({ "role": "tool", "tool_call_id": "c3", "content": "Dry run ok." }),
            json!({ "role": "tool", "tool_call_id": "c4", "content": "Dry run ok." }),
        ];

        let (read_files, modified_files) = collect_compacted_files(&chat, chat.messages.len());
        assert!(
            !read_files.contains(&"src/a.rs".to_string()),
            "src/a.rs was modified by apply_patch so should move out of read_files: {read_files:?}"
        );
        assert!(modified_files.contains(&"src/a.rs".to_string()));
        assert!(modified_files.contains(&"src/b.rs".to_string()));
        assert!(modified_files.contains(&"src/c.rs".to_string()));
        assert!(
            !modified_files.contains(&"src/dry.rs".to_string()),
            "dry_run apply_patch must not be recorded as modified"
        );
        assert!(
            !modified_files.iter().any(|p| p.contains("work.patch")),
            "dry_run subagent apply_patch must not be recorded as modified"
        );

        let meta = build_tool_call_meta_by_index(&chat.messages);
        let superseded = find_superseded_tool_indices(&[2, 4, 5, 6], &meta);
        assert!(
            superseded.contains(&2),
            "read of src/a.rs at idx 2 must be superseded by apply_patch at idx 4: {superseded:?}"
        );
    }

    #[test]
    fn price_tier_caps_auto_compaction_unless_max_tokens_is_set() {
        use crate::config::CompactionConfig;
        let tiered = CompactionConfig { price_tier_tokens: Some(272_000), ..Default::default() };
        let b = ContextBudget::for_window_and_wire(1_050_000, WireProtocol::OpenAiResponses)
            .with_compaction_config(&tiered);
        let cap = price_tier_compaction_cap(272_000);
        assert_eq!(cap, 258_400);
        assert!(b.compact_threshold() <= cap, "{}", b.compact_threshold());
        assert!(b.compact_threshold() > cap - 1_000, "{}", b.compact_threshold());
        assert!(b.prune_threshold() < b.compact_threshold());
        assert!(ContextBudget::price_tier_caps_compaction(1_050_000, WireProtocol::OpenAiResponses, &tiered));

        // An explicit trigger above the tier is still capped; a lower one is kept.
        let high = CompactionConfig { auto_compact_at: Some("400k".into()), ..tiered.clone() };
        let b = ContextBudget::for_window_and_wire(1_050_000, WireProtocol::OpenAiResponses)
            .with_compaction_config(&high);
        assert!(b.compact_threshold() <= cap);
        let low = CompactionConfig { auto_compact_at: Some("150k".into()), ..tiered.clone() };
        let b = ContextBudget::for_window_and_wire(400_000, WireProtocol::OpenAiResponses)
            .with_compaction_config(&low);
        // `k` means 1024 tokens here.
        assert!((153_000..=153_600).contains(&b.compact_threshold()), "{}", b.compact_threshold());

        // `max_tokens` opts out: an explicit ceiling, or 0 for the window default.
        let explicit = CompactionConfig { max_tokens: Some(500_000), ..tiered.clone() };
        let b = ContextBudget::for_window_and_wire(1_050_000, WireProtocol::OpenAiResponses)
            .with_compaction_config(&explicit);
        assert!(b.compact_threshold() > 490_000, "{}", b.compact_threshold());
        let off = CompactionConfig { max_tokens: Some(0), ..tiered.clone() };
        assert!(!ContextBudget::price_tier_caps_compaction(1_050_000, WireProtocol::OpenAiResponses, &off));

        // A tier above the window's own trigger changes nothing.
        let small = ContextBudget::for_window_and_wire(128_000, WireProtocol::OpenAiResponses);
        let same = small.with_compaction_config(&tiered);
        assert_eq!(same.compact_threshold(), small.compact_threshold());
    }
}
