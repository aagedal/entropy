//! Dynamic local-first vs. cloud runtime rulesets based on endpoint locality, model context
//! window, and live host available memory.
//!
//! Entropy prioritizes small/medium local models by default (lean prompts, sequential sub-agents,
//! forgiving fuzzy edits, tight token budgets), while lifting constraints automatically when the
//! host has plentiful free RAM after loading a model or when connected to a large-window cloud API.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::engine::ModelEndpoint;
use crate::models::is_local_url;

const GIB: u64 = 1024 * 1024 * 1024;
const MEMORY_CACHE_TTL: Duration = Duration::from_secs(5);

/// Live snapshot of host physical RAM availability (bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostMemorySnapshot {
    pub total_bytes: u64,
    pub available_bytes: u64,
}

impl HostMemorySnapshot {
    pub fn total_gib(self) -> f64 {
        self.total_bytes as f64 / GIB as f64
    }

    pub fn available_gib(self) -> f64 {
        self.available_bytes as f64 / GIB as f64
    }
}

/// Adaptive runtime tier inferred from endpoint locality, context window, and free host RAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeTier {
    /// Local endpoint with tight free RAM (< 8 GiB) or small context (<= 32k).
    /// Maximizes safety: strictly sequential sub-agents, tighter token caps, forgiving edits.
    ConstrainedLocal,
    /// Local endpoint with moderate free RAM (8–16 GiB) or mid-sized context.
    StandardLocal,
    /// Local endpoint with plentiful free RAM (>= 16 GiB) and large context (>= 64k).
    /// Lifts sub-agent step/token/concurrency limits while preserving local KV-cache discipline.
    CapableLocal,
    /// Remote / cloud API endpoint (no local RAM contention with inference weights).
    Cloud,
}

impl RuntimeTier {
    pub fn label(self) -> &'static str {
        match self {
            Self::ConstrainedLocal => "local (constrained)",
            Self::StandardLocal => "local (standard)",
            Self::CapableLocal => "local (high-memory)",
            Self::Cloud => "cloud",
        }
    }

    pub fn is_local(self) -> bool {
        !matches!(self, Self::Cloud)
    }
}

/// Concrete adaptive ruleset derived from [`RuntimeTier`], model context window, and host RAM.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RuntimeProfile {
    pub tier: RuntimeTier,
    pub context_window: u64,
    pub memory: Option<HostMemorySnapshot>,
    /// Default step cap for read-only / verify sub-agents.
    pub subagent_steps_readonly: usize,
    /// Default step cap for `worktree` sub-agents (needs room for read -> edit -> test -> verify).
    pub subagent_steps_worktree: usize,
    /// Maximum step cap an agent may request via per-call `subagent(max_steps=...)`.
    pub subagent_max_steps_ceiling: usize,
    /// Default cumulative token budget for one sub-agent run.
    pub subagent_max_tokens: u64,
    /// Default wall-clock duration budget (seconds) for one sub-agent run.
    pub subagent_duration_secs: u64,
    /// Maximum concurrent read-only sub-agents in a single parent step (1 = strictly sequential).
    pub subagent_max_concurrency: usize,
    /// Minimum token-overlap similarity required for `edit`'s `BlockAnchor` fuzzy fallback.
    pub block_anchor_threshold: f64,
    /// Only deduplicate unchanged `read` calls issued within the last `N` read operations.
    pub read_dedup_window: u64,
}

impl RuntimeProfile {
    /// Detects the active profile for `endpoint` using live (briefly cached) host memory stats
    /// and any discovered local server KV-cache slot count (`total_slots`).
    pub fn detect(endpoint: &ModelEndpoint) -> Self {
        let local = is_local_url(&endpoint.completions_url);
        let mem = if local { probe_host_memory() } else { None };
        let local_slots = if local {
            crate::wire::cached_local_total_slots(&endpoint.completions_url)
        } else {
            None
        };
        Self::from_signals_with_slots(local, endpoint.context_window, mem, local_slots)
    }

    /// Deterministic ruleset derivation from explicit signals (used in production and unit tests).
    pub fn from_signals(
        local: bool,
        context_window: u64,
        memory: Option<HostMemorySnapshot>,
    ) -> Self {
        Self::from_signals_with_slots(local, context_window, memory, None)
    }

    /// Extended ruleset derivation that also accounts for a local server's reported KV-cache slot
    /// count (`total_slots`, e.g. `llama-server -np N`) so single-slot servers never launch parallel
    /// sub-agents that evict Slot 0 and thrash each other's prefixes.
    pub fn from_signals_with_slots(
        local: bool,
        context_window: u64,
        memory: Option<HostMemorySnapshot>,
        local_total_slots: Option<usize>,
    ) -> Self {
        let ctx = context_window.max(4_096);
        let ultra_large = ctx >= 250_000;
        if !local {
            let large_cloud = ctx >= 128_000;
            return Self {
                tier: RuntimeTier::Cloud,
                context_window: ctx,
                memory,
                subagent_steps_readonly: if large_cloud { 14 } else { 12 },
                subagent_steps_worktree: if large_cloud { 20 } else { 16 },
                subagent_max_steps_ceiling: 24,
                subagent_max_tokens: if ultra_large {
                    ctx.saturating_mul(2).clamp(262_144, 524_288)
                } else {
                    ctx.saturating_mul(3).clamp(48_000, 262_144)
                },
                subagent_duration_secs: if ultra_large { 300 } else { 240 },
                subagent_max_concurrency: 4,
                block_anchor_threshold: 0.75,
                read_dedup_window: 4,
            };
        }

        let avail = memory.map(|m| m.available_bytes);
        let very_low_ram = avail.is_some_and(|b| b < 4 * GIB);
        let low_ram = avail.is_some_and(|b| b < 8 * GIB);
        let high_ram = avail.is_some_and(|b| b >= 16 * GIB);
        let very_high_ram = avail.is_some_and(|b| b >= 32 * GIB);

        let mut profile = if low_ram || ctx <= 32_768 {
            let token_cap = if very_low_ram { 65_536 } else { 98_304 };
            Self {
                tier: RuntimeTier::ConstrainedLocal,
                context_window: ctx,
                memory,
                subagent_steps_readonly: 8,
                subagent_steps_worktree: 10,
                subagent_max_steps_ceiling: 14,
                subagent_max_tokens: ctx.saturating_mul(2).clamp(24_000, token_cap),
                subagent_duration_secs: 120,
                subagent_max_concurrency: 1,
                block_anchor_threshold: 0.65,
                read_dedup_window: 6,
            }
        } else if high_ram && ctx >= 65_536 {
            Self {
                tier: RuntimeTier::CapableLocal,
                context_window: ctx,
                memory,
                subagent_steps_readonly: 12,
                subagent_steps_worktree: 16,
                subagent_max_steps_ceiling: 20,
                subagent_max_tokens: if ultra_large {
                    ctx.saturating_mul(2).clamp(196_608, 393_216)
                } else {
                    ctx.saturating_mul(3).clamp(64_000, 196_608)
                },
                subagent_duration_secs: if ultra_large { 240 } else { 180 },
                subagent_max_concurrency: if very_high_ram { 3 } else { 2 },
                block_anchor_threshold: 0.70,
                read_dedup_window: 4,
            }
        } else {
            Self {
                tier: RuntimeTier::StandardLocal,
                context_window: ctx,
                memory,
                subagent_steps_readonly: 10,
                subagent_steps_worktree: 12,
                subagent_max_steps_ceiling: 16,
                subagent_max_tokens: ctx.saturating_mul(2).clamp(32_000, 131_072),
                subagent_duration_secs: if ultra_large { 210 } else { 150 },
                subagent_max_concurrency: 1,
                block_anchor_threshold: 0.65,
                read_dedup_window: 5,
            }
        };

        if let Some(slots) = local_total_slots {
            // Reserve Slot 0 for the main conversation when >=2 slots exist; serialize on `-np 1`.
            let max_from_slots = if slots <= 1 {
                1
            } else {
                slots.saturating_sub(1).max(1)
            };
            profile.subagent_max_concurrency = profile.subagent_max_concurrency.min(max_from_slots);
        }
        profile
    }

    /// Short human-readable summary for `/status` and `/context`.
    pub fn summary(&self) -> String {
        match self.memory {
            Some(m) => format!(
                "{} · {:.1}/{:.1} GiB RAM free · subagents {}–{} steps (×{} parallel)",
                self.tier.label(),
                m.available_gib(),
                m.total_gib(),
                self.subagent_steps_readonly,
                self.subagent_steps_worktree,
                self.subagent_max_concurrency,
            ),
            None => format!(
                "{} · subagents {}–{} steps (×{} parallel)",
                self.tier.label(),
                self.subagent_steps_readonly,
                self.subagent_steps_worktree,
                self.subagent_max_concurrency,
            ),
        }
    }
}

/// Probes host RAM availability with a short in-process cache (5s TTL) so repeated turn/tool
/// checks incur near-zero overhead while adapting dynamically as models are loaded or unloaded.
pub fn probe_host_memory() -> Option<HostMemorySnapshot> {
    type CachedMem = Option<(Instant, Option<HostMemorySnapshot>)>;
    static CACHE: std::sync::OnceLock<Mutex<CachedMem>> = std::sync::OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(None));
    {
        let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((ts, snap)) = *guard
            && ts.elapsed() < MEMORY_CACHE_TTL
        {
            return snap;
        }
    }
    let fresh = probe_host_memory_uncached();
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    *guard = Some((Instant::now(), fresh));
    fresh
}

#[cfg(target_os = "linux")]
fn probe_host_memory_uncached() -> Option<HostMemorySnapshot> {
    let raw = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_linux_meminfo(&raw)
}

#[cfg(target_os = "macos")]
fn macos_total_memory_bytes() -> Option<u64> {
    static TOTAL_RAM: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *TOTAL_RAM.get_or_init(|| {
        let mut mib = [libc::CTL_HW, libc::HW_MEMSIZE];
        let mut memsize: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        // SAFETY: `mib` holds two valid `CTL_HW`/`HW_MEMSIZE` selectors, `memsize` is a valid
        // writable `u64`, and `len` matches its exact byte size.
        let rc = unsafe {
            libc::sysctl(
                mib.as_mut_ptr(),
                mib.len() as libc::c_uint,
                (&mut memsize as *mut u64).cast::<libc::c_void>(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        (rc == 0 && len == std::mem::size_of::<u64>() && memsize > 0).then_some(memsize)
    })
}

#[cfg(target_os = "macos")]
fn macos_page_size_bytes() -> Option<u64> {
    static PAGE_SIZE: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *PAGE_SIZE.get_or_init(|| {
        // SAFETY: `sysconf(_SC_PAGESIZE)` is thread-safe and has no pointer arguments.
        let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        (ps > 0).then_some(ps as u64)
    })
}

#[cfg(target_os = "macos")]
fn macos_available_memory_bytes() -> Option<u64> {
    static HOST_PORT: std::sync::OnceLock<libc::mach_port_t> = std::sync::OnceLock::new();
    let host = *HOST_PORT.get_or_init(|| {
        // SAFETY: `mach_host_self()` returns the Mach host name port for the current host; caching
        // it avoids leaking extra send rights on repeated probes.
        #[allow(deprecated)]
        unsafe {
            libc::mach_host_self()
        }
    });
    let page_size = macos_page_size_bytes()?;

    let mut vm_stats: libc::vm_statistics64 = unsafe { std::mem::zeroed() };
    let mut count: libc::mach_msg_type_number_t = libc::HOST_VM_INFO64_COUNT;
    // SAFETY: `vm_stats` is properly aligned and sized for `HOST_VM_INFO64_COUNT` integers.
    let kr = unsafe {
        libc::host_statistics64(
            host,
            libc::HOST_VM_INFO64,
            (&mut vm_stats as *mut libc::vm_statistics64).cast::<libc::integer_t>(),
            &mut count,
        )
    };
    if kr != libc::KERN_SUCCESS {
        return None;
    }
    // `free_count + inactive_count + speculative_count` captures free + reclaimable pages without
    // double-counting `purgeable_count` (which overlaps `inactive_count`).
    let avail_pages = u64::from(vm_stats.free_count)
        .saturating_add(u64::from(vm_stats.inactive_count))
        .saturating_add(u64::from(vm_stats.speculative_count));
    (avail_pages > 0).then(|| avail_pages.saturating_mul(page_size))
}

#[cfg(target_os = "macos")]
fn probe_host_memory_uncached() -> Option<HostMemorySnapshot> {
    let total_bytes = macos_total_memory_bytes()?;
    let available_bytes = macos_available_memory_bytes()?;
    Some(HostMemorySnapshot {
        total_bytes,
        available_bytes: available_bytes.min(total_bytes),
    })
}

#[cfg(target_os = "windows")]
fn probe_host_memory_uncached() -> Option<HostMemorySnapshot> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    // SAFETY: `status` is properly initialized with `dw_length == size_of::<MemoryStatusEx>()`,
    // and `GlobalMemoryStatusEx` writes strictly within `lp_buffer`.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok == 0 || status.ull_total_phys == 0 {
        return None;
    }
    Some(HostMemorySnapshot {
        total_bytes: status.ull_total_phys,
        available_bytes: status.ull_avail_phys.min(status.ull_total_phys),
    })
}

#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
fn probe_host_memory_uncached() -> Option<HostMemorySnapshot> {
    None
}

/// Parses Linux `/proc/meminfo` (`MemTotal` and `MemAvailable`, with `MemFree + Buffers + Cached`
/// fallback on older kernels).
#[cfg(any(target_os = "linux", test))]
pub(crate) fn parse_linux_meminfo(raw: &str) -> Option<HostMemorySnapshot> {
    let mut total_kb: Option<u64> = None;
    let mut avail_kb: Option<u64> = None;
    let mut free_kb: u64 = 0;
    let mut buffers_kb: u64 = 0;
    let mut cached_kb: u64 = 0;

    for line in raw.lines() {
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else { continue };
        let Some(val) = parts.next().and_then(|s| s.parse::<u64>().ok()) else {
            continue;
        };
        match key {
            "MemTotal:" => total_kb = Some(val),
            "MemAvailable:" => avail_kb = Some(val),
            "MemFree:" => free_kb = val,
            "Buffers:" => buffers_kb = val,
            "Cached:" => cached_kb = val,
            _ => {}
        }
    }

    let total = total_kb?.saturating_mul(1024);
    if total == 0 {
        return None;
    }
    let avail = avail_kb
        .unwrap_or_else(|| free_kb.saturating_add(buffers_kb).saturating_add(cached_kb))
        .saturating_mul(1024)
        .min(total);
    Some(HostMemorySnapshot {
        total_bytes: total,
        available_bytes: avail,
    })
}

#[cfg(any(target_os = "macos", test))]
#[allow(dead_code)]
pub(crate) fn parse_macos_vm_stat(raw: &str) -> Option<u64> {
    let mut page_size: u64 = 4096;
    let mut free_pages: u64 = 0;
    let mut inactive_pages: u64 = 0;
    let mut speculative_pages: u64 = 0;

    for line in raw.lines() {
        if let Some(idx) = line.find("page size of ") {
            let rest = &line[idx + "page size of ".len()..];
            if let Some(num) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                page_size = num;
            }
            continue;
        }
        let Some((key, val_part)) = line.split_once(':') else {
            continue;
        };
        let pages = val_part
            .trim()
            .trim_end_matches('.')
            .parse::<u64>()
            .unwrap_or(0);
        match key.trim() {
            "Pages free" => free_pages = pages,
            "Pages inactive" => inactive_pages = pages,
            "Pages speculative" => speculative_pages = pages,
            _ => {}
        }
    }
    // Do not add `Pages purgeable` on top of `Pages inactive`: purgeable volatile pages already
    // overlap inactive/active counts, so summing both double-counts available RAM.
    let avail_pages = free_pages
        .saturating_add(inactive_pages)
        .saturating_add(speculative_pages);
    (avail_pages > 0).then(|| avail_pages.saturating_mul(page_size))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_linux_meminfo_and_macos_vm_stat() {
        let meminfo = "\
MemTotal:       32768000 kB
MemFree:         2000000 kB
MemAvailable:   18432000 kB
Buffers:          500000 kB
Cached:         14000000 kB
";
        let snap = parse_linux_meminfo(meminfo).unwrap();
        assert_eq!(snap.total_bytes, 32_768_000 * 1024);
        assert_eq!(snap.available_bytes, 18_432_000 * 1024);

        let vm = "\
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               100000.
Pages inactive:                           200000.
Pages speculative:                         50000.
Pages purgeable:                           25000.
";
        // `Pages purgeable` overlaps `Pages inactive` and must not be double-counted.
        assert_eq!(parse_macos_vm_stat(vm), Some(350_000 * 16384));
    }

    #[test]
    fn profile_scales_dynamically_with_local_ram_and_cloud_window() {
        let constrained = RuntimeProfile::from_signals(
            true,
            65_536,
            Some(HostMemorySnapshot {
                total_bytes: 16 * GIB,
                available_bytes: 3 * GIB,
            }),
        );
        assert_eq!(constrained.tier, RuntimeTier::ConstrainedLocal);
        assert_eq!(constrained.subagent_max_concurrency, 1);
        assert_eq!(constrained.subagent_steps_readonly, 8);
        assert!(constrained.subagent_max_tokens <= 65_536);

        let standard = RuntimeProfile::from_signals(
            true,
            65_536,
            Some(HostMemorySnapshot {
                total_bytes: 32 * GIB,
                available_bytes: 12 * GIB,
            }),
        );
        assert_eq!(standard.tier, RuntimeTier::StandardLocal);
        assert_eq!(standard.subagent_max_concurrency, 1);
        assert_eq!(standard.subagent_steps_worktree, 12);

        let capable = RuntimeProfile::from_signals(
            true,
            131_072,
            Some(HostMemorySnapshot {
                total_bytes: 64 * GIB,
                available_bytes: 36 * GIB,
            }),
        );
        assert_eq!(capable.tier, RuntimeTier::CapableLocal);
        assert_eq!(capable.subagent_max_concurrency, 3);
        assert_eq!(capable.subagent_steps_worktree, 16);
        assert!(capable.subagent_max_tokens > standard.subagent_max_tokens);

        let cloud = RuntimeProfile::from_signals(false, 200_000, None);
        assert_eq!(cloud.tier, RuntimeTier::Cloud);
        assert_eq!(cloud.subagent_max_concurrency, 4);
        assert_eq!(cloud.subagent_steps_worktree, 20);
        assert!(cloud.block_anchor_threshold > constrained.block_anchor_threshold);
    }

    #[test]
    fn local_slot_clamping_and_ultra_large_subagent_budgets() {
        let mem = Some(HostMemorySnapshot {
            total_bytes: 64 * GIB,
            available_bytes: 48 * GIB,
        });
        let single_slot = RuntimeProfile::from_signals_with_slots(true, 1_048_576, mem, Some(1));
        assert_eq!(single_slot.tier, RuntimeTier::CapableLocal);
        assert_eq!(single_slot.subagent_max_concurrency, 1);
        assert_eq!(single_slot.subagent_max_tokens, 393_216);
        assert_eq!(single_slot.subagent_duration_secs, 240);

        let two_slots = RuntimeProfile::from_signals_with_slots(true, 262_144, mem, Some(2));
        assert_eq!(two_slots.subagent_max_concurrency, 1);
        assert_eq!(two_slots.subagent_max_tokens, 393_216);
        assert_eq!(two_slots.subagent_duration_secs, 240);

        let three_slots = RuntimeProfile::from_signals_with_slots(true, 262_144, mem, Some(3));
        assert_eq!(three_slots.subagent_max_concurrency, 2);

        let four_slots = RuntimeProfile::from_signals_with_slots(true, 262_144, mem, Some(4));
        assert_eq!(four_slots.subagent_max_concurrency, 3);

        let cloud_1m = RuntimeProfile::from_signals_with_slots(false, 1_048_576, None, Some(1));
        assert_eq!(cloud_1m.subagent_max_concurrency, 4);
        assert_eq!(cloud_1m.subagent_max_tokens, 524_288);
        assert_eq!(cloud_1m.subagent_duration_secs, 300);
    }

    #[test]
    fn parse_macos_vm_stat_does_not_double_count_purgeable() {
        let vm_no_purge = "\
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               100000.
Pages inactive:                           200000.
Pages speculative:                         50000.
Pages purgeable:                               0.
";
        let vm_high_purge = "\
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               100000.
Pages inactive:                           200000.
Pages speculative:                         50000.
Pages purgeable:                          150000.
";
        assert_eq!(parse_macos_vm_stat(vm_no_purge), parse_macos_vm_stat(vm_high_purge));
        assert_eq!(parse_macos_vm_stat(vm_high_purge), Some(350_000 * 16384));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_libc_host_memory_probe_returns_valid_snapshot() {
        let uncached = probe_host_memory_uncached().expect("macOS libc probe should succeed");
        assert!(uncached.total_bytes >= 512 * 1024 * 1024, "total: {}", uncached.total_bytes);
        assert!(uncached.available_bytes > 0, "available must be > 0");
        assert!(
            uncached.available_bytes <= uncached.total_bytes,
            "available {} exceeded total {}",
            uncached.available_bytes,
            uncached.total_bytes
        );

        let cached = probe_host_memory().expect("cached probe should succeed");
        assert_eq!(cached.total_bytes, uncached.total_bytes);
        assert!(cached.available_bytes > 0 && cached.available_bytes <= cached.total_bytes);
    }
}
