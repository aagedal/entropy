//! Built-in update checker and verified self-updater for Entropy.
//!
//! Checks GitHub Releases (`aagedal/entropy`) with a 12-hour local cache for non-blocking
//! startup notifications, and supports explicit self-updates (`entropy --update` / `/update`)
//! with mandatory `SHA256SUMS.txt` verification, bounded downloads, native executable sanity
//! checks, and atomic binary replacement.

use std::cmp::Ordering;
use std::fmt;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, bail};
use serde::{Deserialize, Serialize};

use crate::fs_util::{
    atomic_write_private, create_private_dir_all, open_regular_file_nonblocking_with_meta,
    read_bounded_utf8,
};
use crate::mcp::oauth::Sha256Hasher;

/// Compile-time version of the running `entropy` crate/binary.
pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Default GitHub repository slug hosting official Entropy releases.
pub const DEFAULT_RELEASE_REPO: &str = "aagedal/entropy";

/// Default cache TTL for background startup update checks (12 hours).
pub const DEFAULT_UPDATE_CHECK_TTL_SECS: u64 = 12 * 60 * 60;

const CHECK_TIMEOUT: Duration = Duration::from_secs(6);
const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(120);
const MAX_API_RESPONSE_BYTES: usize = 1024 * 1024; // 1 MiB
const MAX_CHECKSUMS_BYTES: usize = 256 * 1024; // 256 KiB
const MAX_ARCHIVE_BYTES: usize = 128 * 1024 * 1024; // 128 MiB
const MAX_BINARY_BYTES: u64 = 256 * 1024 * 1024; // 256 MiB decompressed executable cap
const MAX_CACHE_BYTES: usize = 64 * 1024; // 64 KiB
const MAX_RELEASE_NOTES_CHARS: usize = 600;

/// Parsed SemVer 2.0 version (`major.minor.patch[-pre][+build]`).
#[derive(Debug, Clone, Eq)]
pub struct SemVer {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
    pub pre: Option<String>,
}

impl PartialEq for SemVer {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl PartialOrd for SemVer {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SemVer {
    fn cmp(&self, other: &Self) -> Ordering {
        self.major
            .cmp(&other.major)
            .then_with(|| self.minor.cmp(&other.minor))
            .then_with(|| self.patch.cmp(&other.patch))
            .then_with(|| compare_prerelease(self.pre.as_deref(), other.pre.as_deref()))
    }
}

impl fmt::Display for SemVer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)?;
        if let Some(pre) = &self.pre {
            write!(f, "-{pre}")?;
        }
        Ok(())
    }
}

fn compare_prerelease(a: Option<&str>, b: Option<&str>) -> Ordering {
    match (a, b) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Greater, // release > prerelease
        (Some(_), None) => Ordering::Less,
        (Some(a), Some(b)) => {
            let mut ai = a.split('.');
            let mut bi = b.split('.');
            loop {
                match (ai.next(), bi.next()) {
                    (None, None) => return Ordering::Equal,
                    (None, Some(_)) => return Ordering::Less,
                    (Some(_), None) => return Ordering::Greater,
                    (Some(x), Some(y)) => {
                        let ord = match (x.parse::<u64>(), y.parse::<u64>()) {
                            (Ok(nx), Ok(ny)) => nx.cmp(&ny),
                            (Ok(_), Err(_)) => Ordering::Less, // numeric < alphanumeric
                            (Err(_), Ok(_)) => Ordering::Greater,
                            (Err(_), Err(_)) => x.cmp(y),
                        };
                        if ord != Ordering::Equal {
                            return ord;
                        }
                    }
                }
            }
        }
    }
}

/// Parses a SemVer string with optional leading `v`/`V` prefix and optional `+build` metadata.
pub fn parse_semver(raw: &str) -> anyhow::Result<SemVer> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains("..")
        || trimmed.bytes().any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
    {
        bail!("invalid version string `{raw}`");
    }
    let stripped = trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .unwrap_or(trimmed);
    let (without_build, build_meta) = match stripped.split_once('+') {
        Some((before, build)) => (before, Some(build)),
        None => (stripped, None),
    };
    if let Some(build) = build_meta
        && (build.is_empty()
            || build.split('.').any(|part| {
                part.is_empty()
                    || !part
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'-')
            }))
    {
        bail!("invalid build metadata in version `{raw}`");
    }
    let (core, pre) = match without_build.split_once('-') {
        Some((c, p)) => {
            if p.is_empty()
                || p.split('.').any(|part| {
                    part.is_empty()
                        || !part
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b == b'-')
                })
            {
                bail!("invalid pre-release identifier in version `{raw}`");
            }
            (c, Some(p.to_string()))
        }
        None => (without_build, None),
    };
    let mut parts = core.split('.');
    let major = parts
        .next()
        .and_then(|s| s.parse::<u64>().ok())
        .ok_or_else(|| anyhow::anyhow!("invalid major version in `{raw}`"))?;
    let minor = parts
        .next()
        .and_then(|s| s.parse::<u64>().ok())
        .ok_or_else(|| anyhow::anyhow!("invalid minor version in `{raw}`"))?;
    let patch = parts
        .next()
        .and_then(|s| s.parse::<u64>().ok())
        .ok_or_else(|| anyhow::anyhow!("invalid patch version in `{raw}`"))?;
    if parts.next().is_some() {
        bail!("too many version components in `{raw}`");
    }
    Ok(SemVer {
        major,
        minor,
        patch,
        pre,
    })
}

/// Validates and normalizes a release tag (e.g. `"0.13.0"` -> `"v0.13.0"`).
pub fn normalize_release_tag(raw: &str) -> anyhow::Result<(String, SemVer)> {
    let ver = parse_semver(raw)?;
    let trimmed = raw.trim();
    let tag = if trimmed.starts_with('v') {
        trimmed.to_string()
    } else if let Some(rest) = trimmed.strip_prefix('V') {
        format!("v{rest}")
    } else {
        format!("v{trimmed}")
    };
    Ok((tag, ver))
}

/// How the currently running `entropy` binary appears to have been installed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstallMethod {
    Standalone,
    Homebrew,
    Cargo,
    DevBuild,
}

impl InstallMethod {
    pub fn label(self) -> &'static str {
        match self {
            Self::Standalone => "standalone binary",
            Self::Homebrew => "Homebrew",
            Self::Cargo => "Cargo",
            Self::DevBuild => "local Cargo build",
        }
    }

    pub fn upgrade_hint(self) -> &'static str {
        match self {
            Self::Homebrew => "brew upgrade entropy",
            Self::Cargo => "cargo install --git https://github.com/aagedal/entropy entropy-tui --force",
            Self::DevBuild => "git pull && cargo build --release -p entropy-tui",
            Self::Standalone => "entropy --update",
        }
    }
}

/// Strips Windows verbatim path prefixes (`\\?\` / `\\?\UNC\`) for clean matching & display.
fn strip_windows_verbatim_path(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        if let Some(s) = path.to_str() {
            if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
                return PathBuf::from(format!(r"\\{rest}"));
            }
            if let Some(rest) = s.strip_prefix(r"\\?\") {
                return PathBuf::from(rest);
            }
        }
    }
    path
}

fn normalize_path_for_install_match(path: &Path) -> String {
    let mut normalized = path.to_string_lossy().replace('\\', "/").to_ascii_lowercase();
    if let Some(rest) = normalized.strip_prefix("//?/unc/") {
        normalized = format!("//{rest}");
    } else if let Some(rest) = normalized.strip_prefix("//?/") {
        normalized = rest.to_string();
    }
    normalized
}

/// Detects the installation method from an executable path (preferring its canonical path).
pub fn detect_install_method(exe_path: &Path) -> InstallMethod {
    let canonical = std::fs::canonicalize(exe_path)
        .map(strip_windows_verbatim_path)
        .unwrap_or_else(|_| exe_path.to_path_buf());
    detect_install_method_from_path(&canonical)
}

/// Pure path-based install method detection (testable without touching the filesystem).
pub fn detect_install_method_from_path(path: &Path) -> InstallMethod {
    let normalized = normalize_path_for_install_match(path);
    if normalized.contains("/cellar/entropy/")
        || normalized.contains("/caskroom/entropy/")
        || normalized.contains("/homebrew/opt/entropy/")
        || normalized.contains("/linuxbrew/cellar/entropy/")
    {
        return InstallMethod::Homebrew;
    }
    if normalized.contains("/target/debug/")
        || normalized.contains("/target/release/")
        || normalized.contains("/target/x86_64-")
        || normalized.contains("/target/aarch64-")
    {
        return InstallMethod::DevBuild;
    }
    if normalized.contains("/.cargo/bin/") {
        return InstallMethod::Cargo;
    }
    if let Ok(cargo_home) = std::env::var("CARGO_HOME") {
        let trimmed = cargo_home.trim();
        if !trimmed.is_empty() {
            let cargo_bin_raw = Path::new(trimmed).join("bin");
            let cargo_bin_canon = std::fs::canonicalize(&cargo_bin_raw)
                .map(strip_windows_verbatim_path)
                .ok();
            for candidate in [Some(cargo_bin_raw), cargo_bin_canon].into_iter().flatten() {
                let cargo_bin = normalize_path_for_install_match(&candidate);
                let prefix = format!("{}/", cargo_bin.trim_end_matches('/'));
                if normalized.starts_with(&prefix) {
                    return InstallMethod::Cargo;
                }
            }
        }
    }
    InstallMethod::Standalone
}

/// Supported release target archive format matching `.github/workflows/release.yml`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchiveFormat {
    TarGz,
    Zip,
}

/// Prebuilt release asset descriptor for a host `(os, arch)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReleaseTarget {
    pub triple: &'static str,
    pub format: ArchiveFormat,
    pub binary_name: &'static str,
}

impl ReleaseTarget {
    /// Returns the release target for the current compile-time OS and CPU architecture.
    pub fn current() -> Option<Self> {
        Self::for_os_arch(std::env::consts::OS, std::env::consts::ARCH)
    }

    /// Maps `(os, arch)` to a published release target from `.github/workflows/release.yml`.
    pub fn for_os_arch(os: &str, arch: &str) -> Option<Self> {
        match (os, arch) {
            ("macos", "aarch64") => Some(Self {
                triple: "aarch64-apple-darwin",
                format: ArchiveFormat::TarGz,
                binary_name: "entropy",
            }),
            ("linux", "x86_64") => Some(Self {
                triple: "x86_64-unknown-linux-gnu",
                format: ArchiveFormat::TarGz,
                binary_name: "entropy",
            }),
            ("linux", "aarch64") => Some(Self {
                triple: "aarch64-unknown-linux-gnu",
                format: ArchiveFormat::TarGz,
                binary_name: "entropy",
            }),
            ("windows", "x86_64") => Some(Self {
                triple: "x86_64-pc-windows-msvc",
                format: ArchiveFormat::Zip,
                binary_name: "entropy.exe",
            }),
            _ => None,
        }
    }

    pub fn archive_filename(self, tag: &str) -> String {
        let ext = match self.format {
            ArchiveFormat::TarGz => "tar.gz",
            ArchiveFormat::Zip => "zip",
        };
        format!("entropy-{tag}-{}.{ext}", self.triple)
    }

    pub fn archive_member_path(self, tag: &str) -> String {
        format!("entropy-{tag}-{}/{}", self.triple, self.binary_name)
    }
}

/// Result of checking whether a newer Entropy release is available.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateCheckResult {
    pub current_version: String,
    pub latest_version: String,
    pub latest_tag: String,
    pub update_available: bool,
    pub release_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub release_notes: Option<String>,
    pub install_method: InstallMethod,
    #[serde(default)]
    pub from_cache: bool,
}

/// Options controlling [`perform_update`].
#[derive(Debug, Clone, Default)]
pub struct UpdateOptions {
    /// Specific tag or version to install (e.g. `"v0.13.0"` or `"0.13.0"`). `None` fetches latest.
    pub target_version: Option<String>,
    /// Reinstall even if already on the same/newer version or managed by Homebrew/DevBuild.
    pub force: bool,
}

/// Live progress phase emitted by [`perform_update_with_progress`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpdateProgress {
    /// Querying GitHub Releases metadata for the latest or requested tag.
    FetchingMetadata { target: Option<String> },
    /// Fetching and parsing `SHA256SUMS.txt` for the resolved release tag.
    FetchingChecksums { tag: String },
    /// Streaming the release archive while computing SHA-256 incrementally.
    Downloading {
        tag: String,
        archive_name: String,
        downloaded_bytes: u64,
        total_bytes: Option<u64>,
    },
    /// Finalizing SHA-256 verification of the downloaded archive.
    VerifyingChecksum { tag: String },
    /// Extracting the binary in a private staging directory and replacing the executable.
    Installing { tag: String },
}

/// Outcome of an attempted self-update.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum UpdateOutcome {
    AlreadyUpToDate {
        current_version: String,
        latest_version: String,
        latest_tag: String,
    },
    Updated {
        from_version: String,
        to_version: String,
        to_tag: String,
        exe_path: PathBuf,
        release_url: String,
        sha256: String,
    },
    ManagedExternally {
        install_method: InstallMethod,
        current_version: String,
        latest_version: String,
        latest_tag: String,
        hint: String,
        release_url: String,
    },
}

/// Endpoint overrides (defaults to official GitHub HTTPS endpoints; overridable in tests).
#[derive(Debug, Clone)]
pub struct UpdateEndpoints {
    /// Base URL for GitHub API (default: `https://api.github.com`).
    pub api_base: String,
    /// Base URL for release asset downloads (default: `https://github.com`).
    pub download_base: String,
    /// Repository slug `owner/repo` (default: `aagedal/entropy`).
    pub repo: String,
    /// Only enabled in unit tests targeting a loopback mock server.
    pub allow_insecure_http: bool,
}

impl Default for UpdateEndpoints {
    fn default() -> Self {
        Self {
            api_base: "https://api.github.com".to_string(),
            download_base: "https://github.com".to_string(),
            repo: DEFAULT_RELEASE_REPO.to_string(),
            allow_insecure_http: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedUpdateCheck {
    checked_at_epoch_secs: u64,
    latest_tag: String,
    latest_version: String,
    release_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    release_notes: Option<String>,
}

#[derive(Debug, Deserialize)]
struct GithubReleaseResponse {
    tag_name: String,
    #[serde(default)]
    html_url: String,
    #[serde(default)]
    body: Option<String>,
}

/// Returns `true` when automatic background update checks are disabled via `ENTROPY_NO_UPDATE_CHECK`.
pub fn is_update_check_disabled_by_env() -> bool {
    std::env::var("ENTROPY_NO_UPDATE_CHECK")
        .ok()
        .is_some_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}

/// Default cache file path (`~/.cache/entropy/update-check.json` on Linux, OS cache dir elsewhere).
pub fn default_update_cache_path() -> Option<PathBuf> {
    if let Some(dirs) = directories::ProjectDirs::from("", "", "entropy") {
        return Some(dirs.cache_dir().join("update-check.json"));
    }
    directories::BaseDirs::new().map(|b| b.cache_dir().join("entropy").join("update-check.json"))
}

fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn load_update_cache(path: &Path) -> Option<CachedUpdateCheck> {
    let raw = read_bounded_utf8(path, MAX_CACHE_BYTES, true).ok()?;
    serde_json::from_str::<CachedUpdateCheck>(&raw).ok()
}

fn save_update_cache(path: &Path, entry: &CachedUpdateCheck) {
    if let Ok(bytes) = serde_json::to_vec_pretty(entry) {
        let _ = atomic_write_private(path, &bytes);
    }
}

fn summarize_release_notes(body: Option<&str>) -> Option<String> {
    let raw = body?.trim();
    if raw.is_empty() {
        return None;
    }
    let mut out = String::new();
    let mut chars = 0usize;
    for line in raw.lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push('\n');
            chars += 1;
        }
        for ch in l.chars() {
            if chars >= MAX_RELEASE_NOTES_CHARS {
                out.push('…');
                return Some(out);
            }
            out.push(ch);
            chars += 1;
        }
    }
    (!out.is_empty()).then_some(out)
}

fn build_update_client(timeout: Duration, allow_insecure_http: bool) -> anyhow::Result<reqwest::Client> {
    let redirect_policy = reqwest::redirect::Policy::custom(move |attempt| {
        if attempt.previous().len() >= 10 {
            return attempt.error("too many HTTP redirects while downloading update");
        }
        if !allow_insecure_http && attempt.url().scheme() != "https" {
            return attempt.error("refusing insecure non-HTTPS redirect during update");
        }
        attempt.follow()
    });
    reqwest::Client::builder()
        .user_agent(format!("entropy/{CURRENT_VERSION}"))
        .timeout(timeout)
        .redirect(redirect_policy)
        .build()
        .context("failed to build HTTP client for updater")
}

async fn read_bounded_response(
    mut response: reqwest::Response,
    max_bytes: usize,
) -> anyhow::Result<Vec<u8>> {
    if let Some(len) = response.content_length()
        && len > max_bytes as u64
    {
        bail!(
            "update response size ({len} bytes) exceeds limit ({max_bytes} bytes)"
        );
    }
    let initial_cap = response
        .content_length()
        .map(|n| (n as usize).min(max_bytes).min(4 * 1024 * 1024))
        .unwrap_or(0);
    let mut buf = Vec::with_capacity(initial_cap);
    while let Some(chunk) = response
        .chunk()
        .await
        .context("failed reading update response body")?
    {
        if buf.len().saturating_add(chunk.len()) > max_bytes {
            bail!("update response exceeded {max_bytes} byte limit");
        }
        buf.extend_from_slice(&chunk);
    }
    Ok(buf)
}

fn ensure_url_scheme(url: &str, allow_insecure_http: bool) -> anyhow::Result<()> {
    if url.starts_with("https://") || (allow_insecure_http && url.starts_with("http://")) {
        Ok(())
    } else {
        bail!("refusing non-HTTPS update URL: {url}")
    }
}

async fn fetch_release_metadata(
    client: &reqwest::Client,
    endpoints: &UpdateEndpoints,
    target_tag: Option<&str>,
) -> anyhow::Result<(String, SemVer, String, Option<String>)> {
    let api_base = endpoints.api_base.trim_end_matches('/');
    let url = match target_tag {
        Some(tag) => format!("{api_base}/repos/{}/releases/tags/{tag}", endpoints.repo),
        None => format!("{api_base}/repos/{}/releases/latest", endpoints.repo),
    };
    ensure_url_scheme(&url, endpoints.allow_insecure_http)?;

    let github_token = if api_base == "https://api.github.com" {
        ["GITHUB_TOKEN", "GH_TOKEN"].into_iter().find_map(|key| {
            std::env::var(key)
                .ok()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        })
    } else {
        None
    };

    let build_req = |token: Option<&str>| {
        let mut req = client
            .get(&url)
            .header(reqwest::header::ACCEPT, "application/vnd.github+json")
            .header("X-GitHub-Api-Version", "2022-11-28");
        if let Some(tok) = token {
            req = req.bearer_auth(tok);
        }
        req
    };

    let mut resp = build_req(github_token.as_deref())
        .send()
        .await
        .with_context(|| format!("failed to contact GitHub Releases at {url}"))?;
    // Public releases shouldn't break if a user has an expired/revoked GITHUB_TOKEN in their env.
    if resp.status() == reqwest::StatusCode::UNAUTHORIZED && github_token.is_some() {
        resp = build_req(None)
            .send()
            .await
            .with_context(|| format!("failed to contact GitHub Releases at {url}"))?;
    }
    let status = resp.status();
    if !status.is_success() {
        let body = read_bounded_response(resp, 16 * 1024)
            .await
            .ok()
            .and_then(|b| String::from_utf8(b).ok())
            .unwrap_or_default();
        let detail = serde_json::from_str::<serde_json::Value>(&body)
            .ok()
            .and_then(|v| v.get("message").and_then(|m| m.as_str()).map(str::to_string))
            .unwrap_or_else(|| body.lines().next().unwrap_or("").trim().to_string());
        if detail.is_empty() {
            bail!("GitHub Releases API returned HTTP {status}");
        }
        bail!("GitHub Releases API returned HTTP {status}: {detail}");
    }

    let bytes = read_bounded_response(resp, MAX_API_RESPONSE_BYTES).await?;
    let parsed: GithubReleaseResponse =
        serde_json::from_slice(&bytes).context("invalid GitHub release JSON response")?;
    let (norm_tag, ver) = normalize_release_tag(&parsed.tag_name)
        .with_context(|| format!("release returned invalid tag `{}`", parsed.tag_name))?;
    let release_url = if parsed.html_url.trim().is_empty() {
        format!(
            "{}/{}/releases/tag/{norm_tag}",
            endpoints.download_base.trim_end_matches('/'),
            endpoints.repo
        )
    } else {
        parsed.html_url
    };
    let notes = summarize_release_notes(parsed.body.as_deref());
    Ok((norm_tag, ver, release_url, notes))
}

/// Checks for an available Entropy update, consulting the local cache when `force_refresh` is `false`.
pub async fn check_for_update(force_refresh: bool) -> anyhow::Result<UpdateCheckResult> {
    let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("entropy"));
    let cache_path = default_update_cache_path();
    check_for_update_with_endpoints(
        &UpdateEndpoints::default(),
        CURRENT_VERSION,
        &exe,
        cache_path.as_deref(),
        DEFAULT_UPDATE_CHECK_TTL_SECS,
        force_refresh,
    )
    .await
}

/// Testable update check accepting custom endpoints, current version, executable path, and cache path.
pub async fn check_for_update_with_endpoints(
    endpoints: &UpdateEndpoints,
    current_version: &str,
    exe_path: &Path,
    cache_path: Option<&Path>,
    ttl_secs: u64,
    force_refresh: bool,
) -> anyhow::Result<UpdateCheckResult> {
    let current_ver = parse_semver(current_version)?;
    let exe_owned = exe_path.to_path_buf();
    let cache_owned = (!force_refresh).then(|| cache_path.map(Path::to_path_buf)).flatten();
    let (install_method, cached_opt) = tokio::task::spawn_blocking(move || {
        let method = detect_install_method(&exe_owned);
        let cached = cache_owned.as_deref().and_then(load_update_cache);
        (method, cached)
    })
    .await
    .map_err(|e| anyhow::anyhow!("update pre-check task failed: {e}"))?;
    let now = now_epoch_secs();

    if let Some(cached) = cached_opt
        && now
            .checked_sub(cached.checked_at_epoch_secs)
            .is_some_and(|age| age < ttl_secs)
        && let Ok(cached_ver) = parse_semver(&cached.latest_version)
    {
        return Ok(UpdateCheckResult {
            current_version: current_ver.to_string(),
            latest_version: cached_ver.to_string(),
            latest_tag: cached.latest_tag,
            update_available: cached_ver > current_ver,
            release_url: cached.release_url,
            release_notes: cached.release_notes,
            install_method,
            from_cache: true,
        });
    }

    let client = build_update_client(CHECK_TIMEOUT, endpoints.allow_insecure_http)?;
    let (latest_tag, latest_ver, release_url, release_notes) =
        fetch_release_metadata(&client, endpoints, None).await?;

    if let Some(path) = cache_path {
        let path_owned = path.to_path_buf();
        let entry = CachedUpdateCheck {
            checked_at_epoch_secs: now,
            latest_tag: latest_tag.clone(),
            latest_version: latest_ver.to_string(),
            release_url: release_url.clone(),
            release_notes: release_notes.clone(),
        };
        let _ = tokio::task::spawn_blocking(move || save_update_cache(&path_owned, &entry)).await;
    }

    Ok(UpdateCheckResult {
        current_version: current_ver.to_string(),
        latest_version: latest_ver.to_string(),
        latest_tag,
        update_available: latest_ver > current_ver,
        release_url,
        release_notes,
        install_method,
        from_cache: false,
    })
}

/// Parses a `SHA256SUMS.txt` file and returns the lowercase 64-hex SHA-256 digest for `filename`.
pub fn parse_sha256sums(contents: &str, filename: &str) -> Option<String> {
    for raw_line in contents.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.splitn(2, char::is_whitespace);
        let (Some(hash), Some(rest)) = (parts.next(), parts.next()) else {
            continue;
        };
        let hash = hash.trim();
        let rest = rest.trim();
        if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            continue;
        }
        let entry_name = rest
            .strip_prefix('*')
            .unwrap_or(rest)
            .strip_prefix("./")
            .unwrap_or_else(|| rest.strip_prefix('*').unwrap_or(rest));
        if entry_name == filename {
            return Some(hash.to_ascii_lowercase());
        }
    }
    None
}

/// Verifies that `bytes` starts with the expected native executable header magic bytes.
pub fn verify_executable_magic(bytes: &[u8], target_os: &str) -> bool {
    match target_os {
        "linux" => bytes.len() >= 4 && &bytes[..4] == b"\x7fELF",
        "macos" => {
            if bytes.len() < 4 {
                return false;
            }
            matches!(
                &bytes[..4],
                [0xfe, 0xed, 0xfa, 0xce]
                    | [0xce, 0xfa, 0xed, 0xfe]
                    | [0xfe, 0xed, 0xfa, 0xcf]
                    | [0xcf, 0xfa, 0xed, 0xfe]
                    | [0xca, 0xfe, 0xba, 0xbe]
                    | [0xbe, 0xba, 0xfe, 0xca]
            )
        }
        "windows" => bytes.len() >= 2 && &bytes[..2] == b"MZ",
        _ => !bytes.is_empty(),
    }
}

/// Downloads, SHA-256-verifies, extracts, and atomically installs an Entropy release.
pub async fn perform_update(options: &UpdateOptions) -> anyhow::Result<UpdateOutcome> {
    perform_update_with_progress(options, |_| {}).await
}

/// Resolves the running executable path while protecting against Linux `/proc/self/exe` returning
/// `"<path> (deleted)"` after an in-process atomic replacement (e.g. running `/update` twice in the
/// same TUI session without restarting).
fn resolve_live_executable_path(raw: PathBuf) -> anyhow::Result<PathBuf> {
    if let Ok(canon) = std::fs::canonicalize(&raw) {
        return Ok(strip_windows_verbatim_path(canon));
    }
    if let Some(s) = raw.to_str()
        && let Some(stripped) = s.strip_suffix(" (deleted)")
    {
        let candidate = PathBuf::from(stripped);
        if let Ok(canon) = std::fs::canonicalize(&candidate) {
            return Ok(strip_windows_verbatim_path(canon));
        }
        bail!(
            "current executable path `{s}` points to an unlinked binary and `{stripped}` no longer exists; restart entropy before updating again"
        );
    }
    Ok(strip_windows_verbatim_path(raw))
}

fn current_executable_path() -> anyhow::Result<PathBuf> {
    static CACHED_STARTUP_EXE: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    if let Some(cached) = CACHED_STARTUP_EXE.get() {
        return resolve_live_executable_path(cached.clone());
    }
    let raw = std::env::current_exe().context("couldn't determine current entropy executable path")?;
    let resolved = resolve_live_executable_path(raw)?;
    let _ = CACHED_STARTUP_EXE.set(resolved.clone());
    Ok(resolved)
}

/// Same as [`perform_update`], reporting live phase and byte-level download progress via
/// `on_progress`.
pub async fn perform_update_with_progress<F>(
    options: &UpdateOptions,
    on_progress: F,
) -> anyhow::Result<UpdateOutcome>
where
    F: FnMut(UpdateProgress) + Send,
{
    let exe = tokio::task::spawn_blocking(current_executable_path)
        .await
        .context("failed locating current executable path")??;
    let target = ReleaseTarget::current().ok_or_else(|| {
        anyhow::anyhow!(
            "no prebuilt release binary is published for {}/{}; update with: {}",
            std::env::consts::OS,
            std::env::consts::ARCH,
            InstallMethod::Cargo.upgrade_hint()
        )
    })?;
    let cache_path = default_update_cache_path();
    perform_update_with_endpoints_and_progress(
        &UpdateEndpoints::default(),
        CURRENT_VERSION,
        &exe,
        target,
        std::env::consts::OS,
        cache_path.as_deref(),
        options,
        on_progress,
    )
    .await
}

/// Testable self-update implementation accepting custom endpoints, target exe, and platform info.
pub async fn perform_update_with_endpoints(
    endpoints: &UpdateEndpoints,
    current_version: &str,
    exe_path: &Path,
    target: ReleaseTarget,
    target_os: &str,
    cache_path: Option<&Path>,
    options: &UpdateOptions,
) -> anyhow::Result<UpdateOutcome> {
    perform_update_with_endpoints_and_progress(
        endpoints,
        current_version,
        exe_path,
        target,
        target_os,
        cache_path,
        options,
        |_| {},
    )
    .await
}

/// Testable self-update implementation with progress reporting.
#[allow(clippy::too_many_arguments)]
pub async fn perform_update_with_endpoints_and_progress<F>(
    endpoints: &UpdateEndpoints,
    current_version: &str,
    exe_path: &Path,
    target: ReleaseTarget,
    target_os: &str,
    cache_path: Option<&Path>,
    options: &UpdateOptions,
    mut on_progress: F,
) -> anyhow::Result<UpdateOutcome>
where
    F: FnMut(UpdateProgress) + Send,
{
    let current_ver = parse_semver(current_version)?;
    let requested_tag = match options.target_version.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => Some(normalize_release_tag(raw)?.0),
        None => None,
    };

    on_progress(UpdateProgress::FetchingMetadata {
        target: requested_tag.clone(),
    });
    let client = build_update_client(DOWNLOAD_TIMEOUT, endpoints.allow_insecure_http)?;
    let (latest_tag, latest_ver, release_url, release_notes) =
        fetch_release_metadata(&client, endpoints, requested_tag.as_deref()).await?;

    // Allow explicit version downgrades when `target_version` is specified and differs from current.
    let already_satisfied = if requested_tag.is_some() {
        latest_ver == current_ver
    } else {
        latest_ver <= current_ver
    };
    if !options.force && already_satisfied {
        if requested_tag.is_none()
            && let Some(path) = cache_path
        {
            let path_owned = path.to_path_buf();
            let entry = CachedUpdateCheck {
                checked_at_epoch_secs: now_epoch_secs(),
                latest_tag: latest_tag.clone(),
                latest_version: latest_ver.to_string(),
                release_url: release_url.clone(),
                release_notes: release_notes.clone(),
            };
            let _ =
                tokio::task::spawn_blocking(move || save_update_cache(&path_owned, &entry)).await;
        }
        return Ok(UpdateOutcome::AlreadyUpToDate {
            current_version: current_ver.to_string(),
            latest_version: latest_ver.to_string(),
            latest_tag,
        });
    }

    let exe_owned = exe_path.to_path_buf();
    let (resolved_exe, install_method) = tokio::task::spawn_blocking(move || {
        let resolved = resolve_live_executable_path(exe_owned)?;
        let method = detect_install_method_from_path(&resolved);
        Ok::<_, anyhow::Error>((resolved, method))
    })
    .await
    .map_err(|e| anyhow::anyhow!("executable path resolution failed: {e}"))??;
    if !options.force
        && matches!(install_method, InstallMethod::Homebrew | InstallMethod::DevBuild)
    {
        return Ok(UpdateOutcome::ManagedExternally {
            install_method,
            current_version: current_ver.to_string(),
            latest_version: latest_ver.to_string(),
            latest_tag,
            hint: install_method.upgrade_hint().to_string(),
            release_url,
        });
    }

    let archive_name = target.archive_filename(&latest_tag);
    let download_base = endpoints.download_base.trim_end_matches('/');
    let checksums_url = format!(
        "{download_base}/{}/releases/download/{latest_tag}/SHA256SUMS.txt",
        endpoints.repo
    );
    let archive_url = format!(
        "{download_base}/{}/releases/download/{latest_tag}/{archive_name}",
        endpoints.repo
    );
    ensure_url_scheme(&checksums_url, endpoints.allow_insecure_http)?;
    ensure_url_scheme(&archive_url, endpoints.allow_insecure_http)?;

    // 1. Fetch & parse SHA256SUMS.txt first (fail closed if asset checksum is missing).
    on_progress(UpdateProgress::FetchingChecksums {
        tag: latest_tag.clone(),
    });
    let checksums_resp = client
        .get(&checksums_url)
        .send()
        .await
        .with_context(|| format!("failed to download SHA256SUMS.txt for {latest_tag}"))?;
    if !checksums_resp.status().is_success() {
        bail!(
            "failed to download SHA256SUMS.txt for {latest_tag} (HTTP {})",
            checksums_resp.status()
        );
    }
    let checksums_bytes = read_bounded_response(checksums_resp, MAX_CHECKSUMS_BYTES).await?;
    let checksums_text = String::from_utf8(checksums_bytes)
        .context("SHA256SUMS.txt is not valid UTF-8")?;
    let expected_sha = parse_sha256sums(&checksums_text, &archive_name).ok_or_else(|| {
        anyhow::anyhow!(
            "SHA256SUMS.txt for {latest_tag} does not contain a valid checksum for `{archive_name}`"
        )
    })?;

    // 2. Stream the release archive directly to a private staging file while computing SHA-256
    // incrementally (bounded to MAX_ARCHIVE_BYTES, avoiding 256+ MiB RAM spikes).
    let mut archive_resp = client
        .get(&archive_url)
        .send()
        .await
        .with_context(|| format!("failed to download release archive `{archive_name}`"))?;
    if !archive_resp.status().is_success() {
        bail!(
            "failed to download release archive `{archive_name}` (HTTP {})",
            archive_resp.status()
        );
    }
    let expected_total_bytes = archive_resp.content_length();
    if let Some(cl) = expected_total_bytes
        && cl > MAX_ARCHIVE_BYTES as u64
    {
        bail!("response exceeds maximum allowed size of {MAX_ARCHIVE_BYTES} bytes");
    }

    on_progress(UpdateProgress::Downloading {
        tag: latest_tag.clone(),
        archive_name: archive_name.clone(),
        downloaded_bytes: 0,
        total_bytes: expected_total_bytes,
    });

    let stage_dir = tokio::task::spawn_blocking(|| create_unique_staging_dir("entropy-update"))
        .await
        .context("updater staging task panicked")??;
    let stage_guard = StagingDirGuard(stage_dir.clone());
    let archive_file = stage_dir.join(match target.format {
        ArchiveFormat::TarGz => "release.tar.gz",
        ArchiveFormat::Zip => "release.zip",
    });

    let actual_sha = {
        use tokio::io::AsyncWriteExt as _;
        let mut out_file = tokio::fs::File::create(&archive_file)
            .await
            .context("failed to create staged archive file")?;
        let mut hasher = Sha256Hasher::new();
        let mut total_bytes = 0usize;
        let mut last_emit_at = std::time::Instant::now();
        let mut last_emit_bytes = 0usize;
        while let Some(chunk) = archive_resp
            .chunk()
            .await
            .context("failed reading HTTP response body")?
        {
            total_bytes = total_bytes.saturating_add(chunk.len());
            if total_bytes > MAX_ARCHIVE_BYTES {
                bail!("response exceeds maximum allowed size of {MAX_ARCHIVE_BYTES} bytes");
            }
            hasher.update(&chunk);
            out_file
                .write_all(&chunk)
                .await
                .context("failed writing downloaded archive to staging directory")?;
            if last_emit_at.elapsed() >= Duration::from_millis(60) {
                on_progress(UpdateProgress::Downloading {
                    tag: latest_tag.clone(),
                    archive_name: archive_name.clone(),
                    downloaded_bytes: total_bytes as u64,
                    total_bytes: expected_total_bytes,
                });
                last_emit_at = std::time::Instant::now();
                last_emit_bytes = total_bytes;
            }
        }
        if total_bytes != last_emit_bytes {
            on_progress(UpdateProgress::Downloading {
                tag: latest_tag.clone(),
                archive_name: archive_name.clone(),
                downloaded_bytes: total_bytes as u64,
                total_bytes: expected_total_bytes.or(Some(total_bytes as u64)),
            });
        }
        out_file
            .flush()
            .await
            .context("failed flushing staged release archive")?;
        on_progress(UpdateProgress::VerifyingChecksum {
            tag: latest_tag.clone(),
        });
        hex::encode(hasher.finalize())
    };
    if actual_sha != expected_sha {
        bail!(
            "SHA-256 verification failed for `{archive_name}`: expected {expected_sha}, got {actual_sha}"
        );
    }

    // 3. Extract the single binary member in the private staging dir, validate, and install atomically.
    on_progress(UpdateProgress::Installing {
        tag: latest_tag.clone(),
    });
    let member_path = target.archive_member_path(&latest_tag);
    let target_os_owned = target_os.to_string();
    let exe_to_replace = resolved_exe.clone();
    let format = target.format;
    let stage_dir_for_extract = stage_dir.clone();

    let extract_res = tokio::task::spawn_blocking(move || {
        // Move `stage_guard` into the blocking thread so cancelling the async caller never
        // races to delete the staging directory while extraction is still reading/writing it.
        let _stage_guard = stage_guard;
        extract_and_replace_binary(
            &stage_dir_for_extract,
            &archive_file,
            format,
            &member_path,
            &target_os_owned,
            &exe_to_replace,
        )
    })
    .await
    .context("updater extraction task panicked")?;
    extract_res?;

    // Best-effort silent `--version` warm-up on the newly installed executable so OS-level
    // first-launch verification (e.g. macOS `syspolicyd`/XProtect) and disk page caching happen
    // during the update rather than on the user's next interactive launch.
    if target_os == std::env::consts::OS
        && ReleaseTarget::current() == Some(target)
        && !cfg!(test)
    {
        warmup_installed_binary(&resolved_exe).await;
    }

    if requested_tag.is_none()
        && let Some(path) = cache_path
    {
        let path_owned = path.to_path_buf();
        let entry = CachedUpdateCheck {
            checked_at_epoch_secs: now_epoch_secs(),
            latest_tag: latest_tag.clone(),
            latest_version: latest_ver.to_string(),
            release_url: release_url.clone(),
            release_notes,
        };
        let _ = tokio::task::spawn_blocking(move || save_update_cache(&path_owned, &entry)).await;
    }

    Ok(UpdateOutcome::Updated {
        from_version: current_ver.to_string(),
        to_version: latest_ver.to_string(),
        to_tag: latest_tag,
        exe_path: resolved_exe,
        release_url,
        sha256: actual_sha,
    })
}

const WARMUP_TIMEOUT: Duration = Duration::from_secs(5);

async fn warmup_installed_binary(exe_path: &Path) {
    let mut cmd = tokio::process::Command::new(exe_path);
    cmd.arg("--version")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true);
    if let Ok(mut child) = crate::tools::spawn_tokio_command(&mut cmd) {
        let _ = tokio::time::timeout(WARMUP_TIMEOUT, child.wait()).await;
    }
}

fn create_unique_staging_dir(prefix: &str) -> anyhow::Result<PathBuf> {
    let base = std::env::temp_dir();
    let pid = std::process::id();
    for attempt in 0..32u32 {
        let mut rnd = [0u8; 8];
        if getrandom::fill(&mut rnd).is_err() {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            rnd = (nanos as u64).to_le_bytes();
        }
        let suffix = hex::encode(rnd);
        let candidate = base.join(format!("{prefix}-{pid}-{suffix}-{attempt}"));
        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt as _;
            builder.mode(0o700);
        }
        match builder.create(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
    bail!("failed to create unique update staging directory")
}

struct StagingDirGuard(PathBuf);

impl Drop for StagingDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn extract_and_replace_binary(
    stage_dir: &Path,
    archive_file: &Path,
    format: ArchiveFormat,
    member_path: &str,
    target_os: &str,
    target_exe: &Path,
) -> anyhow::Result<()> {
    use std::io::Read as _;

    // Reject suspicious member paths defensively (including leading `-` so option flags cannot
    // be smuggled into archive tools).
    if member_path.is_empty()
        || member_path.starts_with('/')
        || member_path.starts_with('\\')
        || member_path.starts_with('-')
        || member_path.contains("..")
    {
        bail!("refusing unsafe archive member path `{member_path}`");
    }

    let extract_dir = stage_dir.join("extracted");
    create_private_dir_all(&extract_dir)?;

    extract_archive_member(archive_file, &extract_dir, format, member_path)?;

    let extracted_bin = extract_dir.join(member_path);
    let canon_extract_dir = std::fs::canonicalize(&extract_dir)
        .context("failed canonicalizing update extraction directory")?;
    let canon_bin = std::fs::canonicalize(&extracted_bin).with_context(|| {
        format!(
            "expected binary `{member_path}` not found after extracting release archive"
        )
    })?;
    if !canon_bin.starts_with(&canon_extract_dir) {
        bail!("extracted release entry `{member_path}` escaped staging directory");
    }
    let (mut src_file, meta) =
        open_regular_file_nonblocking_with_meta(&extracted_bin, true).with_context(|| {
            format!(
                "extracted release entry `{member_path}` is not a regular file"
            )
        })?;
    if meta.len() > MAX_BINARY_BYTES {
        bail!(
            "extracted binary `{member_path}` ({} bytes) exceeds maximum allowed size of {MAX_BINARY_BYTES} bytes",
            meta.len()
        );
    }

    let mut header = [0u8; 8];
    let mut header_len = 0usize;
    while header_len < header.len() {
        let n = src_file
            .read(&mut header[header_len..])
            .context("failed reading extracted release binary header")?;
        if n == 0 {
            break;
        }
        header_len += n;
    }
    if !verify_executable_magic(&header[..header_len], target_os) {
        bail!(
            "extracted binary `{member_path}` does not match expected {target_os} executable format"
        );
    }

    replace_executable_atomically_from_reader(target_exe, &header[..header_len], &mut src_file)
}

const ARCHIVE_EXTRACT_TIMEOUT: Duration = Duration::from_secs(60);

/// Resolves an archive utility from absolute `PATH` entries only (skipping empty or relative
/// entries like `.` so a malicious working directory cannot shadow `tar`/`unzip`).
fn resolve_safe_system_binary(name: &str) -> PathBuf {
    if let Some(path_env) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_env) {
            if !dir.is_absolute() {
                continue;
            }
            let cand = dir.join(name);
            if cand.is_file() {
                return cand;
            }
        }
    }
    #[cfg(unix)]
    for fallback_dir in ["/usr/bin", "/bin"] {
        let cand = Path::new(fallback_dir).join(name);
        if cand.is_file() {
            return cand;
        }
    }
    PathBuf::from(name)
}

/// Spawns `cmd`, streams its stdout directly into a freshly created `0o600` file at `dest_path`
/// capped at `max_bytes`, and enforces `timeout` (killing the child on overflow or timeout).
/// Because the archive tool never creates filesystem entries itself, symlinks, hardlinks, setuid
/// bits, and zip/gzip decompression bombs are all prevented before touching disk past `max_bytes`.
fn stream_archive_member_to_file(
    cmd: &mut std::process::Command,
    dest_path: &Path,
    member_path: &str,
    max_bytes: u64,
    timeout: Duration,
    tool_label: &str,
) -> anyhow::Result<()> {
    use std::io::{Read as _, Write as _};

    if let Some(parent) = dest_path.parent() {
        create_private_dir_all(parent)?;
    }
    let _ = std::fs::remove_file(dest_path);

    let mut open_opts = std::fs::OpenOptions::new();
    open_opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        open_opts.mode(0o600);
    }
    let mut out_file = open_opts
        .open(dest_path)
        .with_context(|| format!("failed creating staged binary `{}`", dest_path.display()))?;

    cmd.stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed to spawn `{tool_label}` to extract release archive"))?;

    let mut stdout = child
        .stdout
        .take()
        .context("archive extractor stdout not piped")?;
    let mut stderr = child
        .stderr
        .take()
        .context("archive extractor stderr not piped")?;

    // Drain stderr concurrently (retaining up to 64 KiB for error diagnostics while draining the
    // remainder to sink) so the child never deadlocks or dies with SIGPIPE on noisy warnings.
    let stderr_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stderr.by_ref().take(64 * 1024).read_to_end(&mut buf);
        let _ = std::io::copy(&mut stderr, &mut std::io::sink());
        buf
    });

    // Stream stdout in a dedicated reader thread so the main thread can enforce `timeout` even if
    // the extractor blocks indefinitely without producing bytes.
    let dest_clone = dest_path.to_path_buf();
    let tool_label_owned = tool_label.to_string();
    let (done_tx, done_rx) = std::sync::mpsc::channel::<anyhow::Result<u64>>();
    let reader_handle = std::thread::spawn(move || {
        let mut buf = [0u8; 32 * 1024];
        let mut written = 0u64;
        loop {
            match stdout.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    written = written.saturating_add(n as u64);
                    if written > max_bytes {
                        let _ = done_tx.send(Err(anyhow::anyhow!(
                            "extracted binary exceeds maximum allowed size of {max_bytes} bytes"
                        )));
                        return;
                    }
                    if let Err(e) = out_file.write_all(&buf[..n]) {
                        let _ = done_tx.send(Err(anyhow::anyhow!(
                            "failed writing staged binary `{}`: {e}",
                            dest_clone.display()
                        )));
                        return;
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    let _ = done_tx.send(Err(anyhow::anyhow!(
                        "failed reading `{tool_label_owned}` output: {e}"
                    )));
                    return;
                }
            }
        }
        if let Err(e) = out_file.flush() {
            let _ = done_tx.send(Err(anyhow::anyhow!("failed flushing staged binary: {e}")));
            return;
        }
        let _ = done_tx.send(Ok(written));
    });

    let deadline = std::time::Instant::now() + timeout;
    let stream_res = match done_rx.recv_timeout(timeout) {
        Ok(res) => res,
        Err(_) => {
            let _ = child.kill();
            let _ = child.wait();
            let _ = reader_handle.join();
            let _ = stderr_handle.join();
            let _ = std::fs::remove_file(dest_path);
            bail!(
                "`{tool_label}` timed out after {}s extracting `{member_path}`",
                timeout.as_secs()
            );
        }
    };

    if let Err(err) = stream_res {
        let _ = child.kill();
        let _ = child.wait();
        let _ = reader_handle.join();
        let _ = stderr_handle.join();
        let _ = std::fs::remove_file(dest_path);
        return Err(err);
    }
    let written = stream_res.unwrap_or(0);
    let _ = reader_handle.join();

    let status = loop {
        match child.try_wait()? {
            Some(status) => break status,
            None => {
                if std::time::Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = stderr_handle.join();
                    let _ = std::fs::remove_file(dest_path);
                    bail!(
                        "`{tool_label}` timed out after {}s finishing extraction of `{member_path}`",
                        timeout.as_secs()
                    );
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    };
    let stderr_bytes = stderr_handle.join().unwrap_or_default();

    if !status.success() {
        let _ = std::fs::remove_file(dest_path);
        let stderr = String::from_utf8_lossy(&stderr_bytes);
        bail!(
            "`{tool_label}` failed to extract `{member_path}` ({status}): {}",
            stderr.trim()
        );
    }
    if written == 0 {
        let _ = std::fs::remove_file(dest_path);
        bail!("expected binary `{member_path}` not found or empty in release archive");
    }
    Ok(())
}

fn extract_archive_member(
    archive_file: &Path,
    extract_dir: &Path,
    format: ArchiveFormat,
    member_path: &str,
) -> anyhow::Result<()> {
    let dest_path = extract_dir.join(member_path);
    match format {
        ArchiveFormat::TarGz => {
            let tar_bin = resolve_safe_system_binary("tar");
            let mut cmd = std::process::Command::new(&tar_bin);
            cmd.arg("-xzOf")
                .arg(archive_file)
                .arg("--")
                .arg(member_path);
            stream_archive_member_to_file(
                &mut cmd,
                &dest_path,
                member_path,
                MAX_BINARY_BYTES,
                ARCHIVE_EXTRACT_TIMEOUT,
                "tar",
            )
        }
        ArchiveFormat::Zip => {
            // Try built-in bsdtar first (on Windows prefer %SystemRoot%\System32\tar.exe over Git's GNU tar).
            #[cfg(windows)]
            let tar_bin = std::env::var_os("SystemRoot")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(r"C:\Windows"))
                .join(r"System32\tar.exe");
            #[cfg(not(windows))]
            let tar_bin = resolve_safe_system_binary("tar");
            let mut tar_cmd = std::process::Command::new(&tar_bin);
            tar_cmd
                .arg("-xOf")
                .arg(archive_file)
                .arg("--")
                .arg(member_path);
            if stream_archive_member_to_file(
                &mut tar_cmd,
                &dest_path,
                member_path,
                MAX_BINARY_BYTES,
                ARCHIVE_EXTRACT_TIMEOUT,
                "tar",
            )
            .is_ok()
            {
                return Ok(());
            }

            #[cfg(windows)]
            {
                let ps_bin = std::env::var_os("SystemRoot")
                    .map(PathBuf::from)
                    .unwrap_or_else(|| PathBuf::from(r"C:\Windows"))
                    .join(r"System32\WindowsPowerShell\v1.0\powershell.exe");
                if let Some(parent) = dest_path.parent() {
                    create_private_dir_all(parent)?;
                }
                let mut cmd = std::process::Command::new(&ps_bin);
                cmd.args([
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    "Add-Type -AssemblyName System.IO.Compression.FileSystem; \
                     $maxBytes = [int64]$env:ENTROPY_MAX_BYTES; \
                     $zip = [System.IO.Compression.ZipFile]::OpenRead($env:ENTROPY_ZIP_SRC); \
                     try { \
                       $entry = $zip.GetEntry($env:ENTROPY_ZIP_MEMBER); \
                       if ($null -eq $entry) { throw 'member not found' } \
                       if ($entry.Length -gt $maxBytes) { throw 'binary exceeds size limit' } \
                       $in = $entry.Open(); \
                       $out = [System.IO.File]::Create($env:ENTROPY_ZIP_OUT); \
                       try { \
                         $buf = New-Object byte[] 65536; \
                         [int64]$total = 0; \
                         while (($n = $in.Read($buf, 0, $buf.Length)) -gt 0) { \
                           $total += $n; \
                           if ($total -gt $maxBytes) { throw 'binary exceeds size limit' } \
                           $out.Write($buf, 0, $n); \
                         } \
                       } finally { $out.Dispose(); $in.Dispose() } \
                     } finally { $zip.Dispose() }",
                ])
                .env("ENTROPY_ZIP_SRC", archive_file)
                .env("ENTROPY_ZIP_MEMBER", member_path)
                .env("ENTROPY_ZIP_OUT", &dest_path)
                .env("ENTROPY_MAX_BYTES", MAX_BINARY_BYTES.to_string())
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::piped());
                let mut child = cmd
                    .spawn()
                    .context("failed to spawn PowerShell to extract release zip")?;
                let err_pipe = child.stderr.take();
                let err_handle = std::thread::spawn(move || {
                    use std::io::Read as _;
                    let mut buf = Vec::new();
                    if let Some(mut pipe) = err_pipe {
                        let _ = pipe.by_ref().take(64 * 1024).read_to_end(&mut buf);
                        let _ = std::io::copy(&mut pipe, &mut std::io::sink());
                    }
                    String::from_utf8_lossy(&buf).into_owned()
                });
                let deadline = std::time::Instant::now() + ARCHIVE_EXTRACT_TIMEOUT;
                let status = loop {
                    match child.try_wait()? {
                        Some(s) => break s,
                        None => {
                            if std::time::Instant::now() >= deadline {
                                let _ = child.kill();
                                let _ = child.wait();
                                let _ = err_handle.join();
                                let _ = std::fs::remove_file(&dest_path);
                                bail!(
                                    "PowerShell zip extraction timed out after {}s",
                                    ARCHIVE_EXTRACT_TIMEOUT.as_secs()
                                );
                            }
                            std::thread::sleep(Duration::from_millis(10));
                        }
                    }
                };
                let stderr = err_handle.join().unwrap_or_default();
                if !status.success() {
                    let _ = std::fs::remove_file(&dest_path);
                    bail!("PowerShell zip extraction failed ({status}): {}", stderr.trim());
                }
                Ok(())
            }

            #[cfg(not(windows))]
            {
                let unzip_bin = resolve_safe_system_binary("unzip");
                let mut cmd = std::process::Command::new(&unzip_bin);
                cmd.arg("-p").arg(archive_file).arg(member_path);
                stream_archive_member_to_file(
                    &mut cmd,
                    &dest_path,
                    member_path,
                    MAX_BINARY_BYTES,
                    ARCHIVE_EXTRACT_TIMEOUT,
                    "unzip",
                )
            }
        }
    }
}

/// Atomically installs a streamed binary (`header` + `rest`) over `target_exe` on the same filesystem.
fn replace_executable_atomically_from_reader(
    target_exe: &Path,
    header: &[u8],
    rest: &mut impl std::io::Read,
) -> anyhow::Result<()> {
    use std::io::{Read as _, Write as _};
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(1);

    let parent = target_exe
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| anyhow::anyhow!("executable path `{}` has no parent directory", target_exe.display()))?;

    let pid = std::process::id();
    let mut staged = None;
    for _ in 0..32 {
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".entropy-update-{pid}-{seq}.tmp"));
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.mode(0o755);
        }
        match opts.open(&candidate) {
            Ok(file) => {
                staged = Some((candidate, file));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
                bail!(
                    "permission denied writing to {} (try running with appropriate permissions or reinstalling into a user-writable directory)",
                    parent.display()
                );
            }
            Err(e) => {
                return Err(e).with_context(|| {
                    format!("failed to create temporary update file in {}", parent.display())
                });
            }
        }
    }
    let (staged_path, mut file) = staged
        .ok_or_else(|| anyhow::anyhow!("failed to allocate unique temporary binary path"))?;

    let max_rest = MAX_BINARY_BYTES.saturating_sub(header.len() as u64);
    let write_res: anyhow::Result<()> = (|| {
        file.write_all(header)
            .context("failed writing new entropy binary header")?;
        let mut limited = rest.take(max_rest.saturating_add(1));
        let copied = std::io::copy(&mut limited, &mut file)
            .context("failed streaming new entropy binary")?;
        if copied > max_rest {
            bail!("extracted binary exceeds maximum allowed size of {MAX_BINARY_BYTES} bytes");
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            file.set_permissions(std::fs::Permissions::from_mode(0o755))
                .context("failed setting executable permissions on updated binary")?;
        }
        file.sync_all()
            .context("failed syncing new entropy binary to disk")?;
        Ok(())
    })();
    drop(file);
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&staged_path);
        return Err(err);
    }

    #[cfg(unix)]
    {
        if let Err(err) = std::fs::rename(&staged_path, target_exe) {
            let _ = std::fs::remove_file(&staged_path);
            return Err(err).with_context(|| {
                format!("failed replacing executable {}", target_exe.display())
            });
        }
        Ok(())
    }

    #[cfg(windows)]
    {
        let mut backup_path = old_binary_backup_path(target_exe);
        let _ = std::fs::remove_file(&backup_path);
        let moved_existing = if target_exe.exists() {
            let mut move_res = std::fs::rename(target_exe, &backup_path);
            if move_res.is_err() && backup_path.exists() {
                for attempt in 0..16u32 {
                    let mut os = target_exe.as_os_str().to_os_string();
                    os.push(format!(".{pid}.{attempt}.old"));
                    let alt = PathBuf::from(os);
                    if !alt.exists() {
                        move_res = std::fs::rename(target_exe, &alt);
                        if move_res.is_ok() {
                            backup_path = alt;
                            break;
                        }
                    }
                }
            }
            move_res.with_context(|| {
                let _ = std::fs::remove_file(&staged_path);
                format!(
                    "failed moving running executable {} aside to {}",
                    target_exe.display(),
                    backup_path.display()
                )
            })?;
            true
        } else {
            false
        };
        if let Err(err) = std::fs::rename(&staged_path, target_exe) {
            let _ = std::fs::remove_file(&staged_path);
            if moved_existing {
                let _ = std::fs::rename(&backup_path, target_exe);
            }
            return Err(err).with_context(|| {
                format!("failed moving updated executable into {}", target_exe.display())
            });
        }
        Ok(())
    }
}

#[allow(dead_code)]
fn old_binary_backup_path(exe: &Path) -> PathBuf {
    let mut os = exe.as_os_str().to_os_string();
    os.push(".old");
    PathBuf::from(os)
}

/// Best-effort cleanup of leftover `.old` executables left after Windows self-updates.
pub fn cleanup_old_binary() {
    #[cfg(windows)]
    {
        if let Ok(exe) = std::env::current_exe() {
            let resolved = std::fs::canonicalize(&exe)
                .map(strip_windows_verbatim_path)
                .unwrap_or(exe);
            let backup = old_binary_backup_path(&resolved);
            if backup.exists() {
                let _ = std::fs::remove_file(backup);
            }
            if let (Some(parent), Some(exe_name)) =
                (resolved.parent(), resolved.file_name().and_then(|n| n.to_str()))
                && let Ok(entries) = std::fs::read_dir(parent)
            {
                let prefix = format!("{exe_name}.");
                for entry in entries.flatten() {
                    let name = entry.file_name();
                    if let Some(s) = name.to_str()
                        && s.starts_with(&prefix)
                        && s.ends_with(".old")
                    {
                        let _ = std::fs::remove_file(entry.path());
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcp::oauth::sha256;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn semver_parsing_and_ordering() {
        let v012 = parse_semver("v0.12.0").unwrap();
        let v012_no_v = parse_semver("0.12.0").unwrap();
        assert_eq!(v012, v012_no_v);

        let v013_alpha = parse_semver("v0.13.0-alpha.2").unwrap();
        let v013_alpha10 = parse_semver("v0.13.0-alpha.10").unwrap();
        let v013_rc1 = parse_semver("v0.13.0-rc.1").unwrap();
        let v013 = parse_semver("v0.13.0+build.42").unwrap();

        assert!(v012 < v013_alpha);
        assert!(v013_alpha < v013_alpha10);
        assert!(v013_alpha10 < v013_rc1);
        assert!(v013_rc1 < v013);

        assert!(parse_semver("../v0.13.0").is_err());
        assert!(parse_semver("v0.13.0/evil").is_err());
        assert!(parse_semver("v0.13").is_err());
        assert!(parse_semver("v0.13.0-").is_err());
    }

    #[test]
    fn parse_sha256sums_handles_formats() {
        let digest = "a".repeat(64);
        let sums = format!(
            "# comment\n\
             {digest}  entropy-v0.13.0-x86_64-unknown-linux-gnu.tar.gz\n\
             {} *./entropy-v0.13.0-aarch64-apple-darwin.tar.gz\n\
             notahash  entropy-v0.13.0-bad.tar.gz\n",
            "B".repeat(64)
        );
        assert_eq!(
            parse_sha256sums(&sums, "entropy-v0.13.0-x86_64-unknown-linux-gnu.tar.gz"),
            Some(digest)
        );
        assert_eq!(
            parse_sha256sums(&sums, "entropy-v0.13.0-aarch64-apple-darwin.tar.gz"),
            Some("b".repeat(64))
        );
        assert_eq!(
            parse_sha256sums(&sums, "entropy-v0.13.0-bad.tar.gz"),
            None
        );
        assert_eq!(parse_sha256sums(&sums, "missing.tar.gz"), None);
    }

    #[test]
    fn detect_install_method_identifies_sources() {
        assert_eq!(
            detect_install_method_from_path(Path::new(
                "/opt/homebrew/Cellar/entropy/0.12.0/bin/entropy"
            )),
            InstallMethod::Homebrew
        );
        assert_eq!(
            detect_install_method_from_path(Path::new(
                "/home/user/entropy/target/debug/entropy"
            )),
            InstallMethod::DevBuild
        );
        assert_eq!(
            detect_install_method_from_path(Path::new(
                "/home/user/.cargo/bin/entropy"
            )),
            InstallMethod::Cargo
        );
        assert_eq!(
            detect_install_method_from_path(Path::new("/usr/local/bin/entropy")),
            InstallMethod::Standalone
        );
    }

    #[test]
    fn executable_magic_checks() {
        assert!(verify_executable_magic(b"\x7fELF\x02\x01", "linux"));
        assert!(!verify_executable_magic(b"#!/bin/sh", "linux"));
        assert!(verify_executable_magic(&[0xcf, 0xfa, 0xed, 0xfe, 0x00], "macos"));
        assert!(verify_executable_magic(&[0xca, 0xfe, 0xba, 0xbe, 0x00], "macos"));
        assert!(verify_executable_magic(b"MZ\x90\x00", "windows"));
        assert!(!verify_executable_magic(b"PK\x03\x04", "windows"));
    }

    async fn spawn_mock_release_server(
        routes: std::collections::HashMap<String, (u16, String, Vec<u8>)>,
    ) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let routes = std::sync::Arc::new(routes);
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let routes = routes.clone();
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 8192];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let path = req
                        .lines()
                        .next()
                        .and_then(|l| l.split_whitespace().nth(1))
                        .unwrap_or("/");
                    let (code, ctype, body) = routes.get(path).cloned().unwrap_or_else(|| {
                        (
                            404,
                            "application/json".to_string(),
                            b"{\"message\":\"Not Found\"}".to_vec(),
                        )
                    });
                    let header = format!(
                        "HTTP/1.1 {code} OK\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = sock.write_all(header.as_bytes()).await;
                    let _ = sock.write_all(&body).await;
                });
            }
        });
        format!("http://{addr}")
    }

    fn build_fake_release_archive(
        target: ReleaseTarget,
        tag: &str,
        bin_bytes: &[u8],
    ) -> Vec<u8> {
        let tmp = create_unique_staging_dir("entropy-update-test-pkg").unwrap();
        let _guard = StagingDirGuard(tmp.clone());
        let pkg_dir = tmp.join(format!("entropy-{tag}-{}", target.triple));
        std::fs::create_dir_all(&pkg_dir).unwrap();
        std::fs::write(pkg_dir.join(target.binary_name), bin_bytes).unwrap();
        let archive_path = tmp.join(target.archive_filename(tag));
        match target.format {
            ArchiveFormat::TarGz => {
                let status = std::process::Command::new("tar")
                    .arg("-C")
                    .arg(&tmp)
                    .arg("-czf")
                    .arg(&archive_path)
                    .arg(format!("entropy-{tag}-{}", target.triple))
                    .status()
                    .unwrap();
                assert!(status.success(), "failed to create test tar.gz");
            }
            ArchiveFormat::Zip => {
                #[cfg(windows)]
                {
                    let bsdtar_ok = std::process::Command::new(r"C:\Windows\System32\tar.exe")
                        .arg("-C")
                        .arg(&tmp)
                        .arg("-a")
                        .arg("-cf")
                        .arg(&archive_path)
                        .arg(format!("entropy-{tag}-{}", target.triple))
                        .status()
                        .is_ok_and(|s| s.success());
                    if !bsdtar_ok {
                        let status = std::process::Command::new("powershell")
                            .args([
                                "-NoProfile",
                                "-NonInteractive",
                                "-Command",
                                "Compress-Archive -LiteralPath $env:ENTROPY_ZIP_SRC -DestinationPath $env:ENTROPY_ZIP_DST -Force",
                            ])
                            .env("ENTROPY_ZIP_SRC", &pkg_dir)
                            .env("ENTROPY_ZIP_DST", &archive_path)
                            .status()
                            .unwrap();
                        assert!(status.success(), "failed to create test zip");
                    }
                }
                #[cfg(not(windows))]
                {
                    let status = std::process::Command::new("tar")
                        .arg("-C")
                        .arg(&tmp)
                        .arg("-a")
                        .arg("-cf")
                        .arg(&archive_path)
                        .arg(format!("entropy-{tag}-{}", target.triple))
                        .status()
                        .unwrap();
                    assert!(status.success(), "failed to create test zip");
                }
            }
        }
        std::fs::read(&archive_path).unwrap()
    }

    fn fake_native_binary(os: &str) -> Vec<u8> {
        let mut b = match os {
            "linux" => b"\x7fELF\x02\x01\x01\x00".to_vec(),
            "macos" => vec![0xcf, 0xfa, 0xed, 0xfe, 0x0c, 0x00, 0x00, 0x01],
            "windows" => b"MZ\x90\x00\x03\x00\x00\x00".to_vec(),
            _ => b"BIN".to_vec(),
        };
        b.extend_from_slice(b"ENTROPY_NEW_BINARY_PAYLOAD");
        b
    }

    #[tokio::test]
    async fn end_to_end_check_cache_and_verified_self_update() {
        let target = ReleaseTarget::current().unwrap_or(ReleaseTarget {
            triple: "x86_64-unknown-linux-gnu",
            format: ArchiveFormat::TarGz,
            binary_name: "entropy",
        });
        let os = if target.format == ArchiveFormat::Zip {
            "windows"
        } else if target.triple.contains("apple") {
            "macos"
        } else {
            "linux"
        };
        let tag = "v0.99.0";
        let new_bin = fake_native_binary(os);
        let archive_bytes = build_fake_release_archive(target, tag, &new_bin);
        let digest = hex::encode(sha256(&archive_bytes));
        let archive_name = target.archive_filename(tag);
        let checksums = format!("{digest}  {archive_name}\n");
        let release_json = serde_json::json!({
            "tag_name": tag,
            "html_url": "https://github.com/aagedal/entropy/releases/tag/v0.99.0",
            "body": "## Highlights\n- Built-in updater"
        })
        .to_string()
        .into_bytes();

        let mut routes = std::collections::HashMap::new();
        routes.insert(
            "/repos/aagedal/entropy/releases/latest".to_string(),
            (200, "application/json".to_string(), release_json),
        );
        routes.insert(
            format!("/aagedal/entropy/releases/download/{tag}/SHA256SUMS.txt"),
            (200, "text/plain".to_string(), checksums.into_bytes()),
        );
        routes.insert(
            format!("/aagedal/entropy/releases/download/{tag}/{archive_name}"),
            (200, "application/octet-stream".to_string(), archive_bytes),
        );
        let base = spawn_mock_release_server(routes).await;
        let endpoints = UpdateEndpoints {
            api_base: base.clone(),
            download_base: base,
            repo: DEFAULT_RELEASE_REPO.to_string(),
            allow_insecure_http: true,
        };

        let tmp = create_unique_staging_dir("entropy-update-e2e").unwrap();
        let _guard = StagingDirGuard(tmp.clone());
        let fake_exe = tmp.join(target.binary_name);
        std::fs::write(&fake_exe, b"OLD_BINARY").unwrap();
        let cache_file = tmp.join("update-check.json");

        // 1. Check for update (live, populates cache).
        let check1 = check_for_update_with_endpoints(
            &endpoints,
            "0.12.0",
            &fake_exe,
            Some(&cache_file),
            DEFAULT_UPDATE_CHECK_TTL_SECS,
            false,
        )
        .await
        .unwrap();
        assert!(check1.update_available);
        assert!(!check1.from_cache);
        assert_eq!(check1.latest_tag, "v0.99.0");

        // 2. Cached hit without network.
        let check2 = check_for_update_with_endpoints(
            &endpoints,
            "0.12.0",
            &fake_exe,
            Some(&cache_file),
            DEFAULT_UPDATE_CHECK_TTL_SECS,
            false,
        )
        .await
        .unwrap();
        assert!(check2.from_cache);
        assert!(check2.update_available);

        // 3. Perform verified update with progress reporting & check atomic replacement.
        let mut phases = Vec::new();
        let outcome = perform_update_with_endpoints_and_progress(
            &endpoints,
            "0.12.0",
            &fake_exe,
            target,
            os,
            Some(&cache_file),
            &UpdateOptions::default(),
            |p| phases.push(p),
        )
        .await
        .unwrap();
        assert!(
            phases
                .iter()
                .any(|p| matches!(p, UpdateProgress::FetchingMetadata { .. }))
        );
        assert!(
            phases
                .iter()
                .any(|p| matches!(p, UpdateProgress::FetchingChecksums { tag } if tag == "v0.99.0"))
        );
        assert!(
            phases
                .iter()
                .any(|p| matches!(p, UpdateProgress::Downloading { downloaded_bytes, .. } if *downloaded_bytes > 0))
        );
        assert!(
            phases
                .iter()
                .any(|p| matches!(p, UpdateProgress::VerifyingChecksum { tag } if tag == "v0.99.0"))
        );
        assert!(
            phases
                .iter()
                .any(|p| matches!(p, UpdateProgress::Installing { tag } if tag == "v0.99.0"))
        );
        match outcome {
            UpdateOutcome::Updated {
                from_version,
                to_version,
                sha256: got_sha,
                ..
            } => {
                assert_eq!(from_version, "0.12.0");
                assert_eq!(to_version, "0.99.0");
                assert_eq!(got_sha, digest);
            }
            other => panic!("expected Updated, got {other:?}"),
        }
        assert_eq!(std::fs::read(&fake_exe).unwrap(), new_bin);

        // 4. Re-running at v0.99.0 reports AlreadyUpToDate.
        let up_to_date = perform_update_with_endpoints(
            &endpoints,
            "0.99.0",
            &fake_exe,
            target,
            os,
            Some(&cache_file),
            &UpdateOptions::default(),
        )
        .await
        .unwrap();
        assert!(matches!(up_to_date, UpdateOutcome::AlreadyUpToDate { .. }));
    }

    #[tokio::test]
    async fn checksum_mismatch_fails_closed_without_modifying_binary() {
        let target = ReleaseTarget::current().unwrap_or(ReleaseTarget {
            triple: "x86_64-unknown-linux-gnu",
            format: ArchiveFormat::TarGz,
            binary_name: "entropy",
        });
        let os = if target.format == ArchiveFormat::Zip {
            "windows"
        } else if target.triple.contains("apple") {
            "macos"
        } else {
            "linux"
        };
        let tag = "v0.99.0";
        let archive_bytes = build_fake_release_archive(target, tag, &fake_native_binary(os));
        let archive_name = target.archive_filename(tag);
        let bad_checksums = format!("{}  {archive_name}\n", "0".repeat(64));
        let release_json = serde_json::json!({
            "tag_name": tag,
            "html_url": "https://github.com/aagedal/entropy/releases/tag/v0.99.0",
        })
        .to_string()
        .into_bytes();

        let mut routes = std::collections::HashMap::new();
        routes.insert(
            "/repos/aagedal/entropy/releases/latest".to_string(),
            (200, "application/json".to_string(), release_json),
        );
        routes.insert(
            format!("/aagedal/entropy/releases/download/{tag}/SHA256SUMS.txt"),
            (200, "text/plain".to_string(), bad_checksums.into_bytes()),
        );
        routes.insert(
            format!("/aagedal/entropy/releases/download/{tag}/{archive_name}"),
            (200, "application/octet-stream".to_string(), archive_bytes),
        );
        let base = spawn_mock_release_server(routes).await;
        let endpoints = UpdateEndpoints {
            api_base: base.clone(),
            download_base: base,
            repo: DEFAULT_RELEASE_REPO.to_string(),
            allow_insecure_http: true,
        };

        let tmp = create_unique_staging_dir("entropy-update-badsha").unwrap();
        let _guard = StagingDirGuard(tmp.clone());
        let fake_exe = tmp.join(target.binary_name);
        std::fs::write(&fake_exe, b"ORIGINAL_BINARY").unwrap();

        let err = perform_update_with_endpoints(
            &endpoints,
            "0.12.0",
            &fake_exe,
            target,
            os,
            None,
            &UpdateOptions::default(),
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("SHA-256 verification failed"),
            "unexpected error: {err:#}"
        );
        assert_eq!(std::fs::read(&fake_exe).unwrap(), b"ORIGINAL_BINARY");
    }

    #[tokio::test]
    async fn https_is_enforced_by_default() {
        let endpoints = UpdateEndpoints {
            api_base: "http://127.0.0.1:1".to_string(),
            download_base: "http://127.0.0.1:1".to_string(),
            repo: DEFAULT_RELEASE_REPO.to_string(),
            allow_insecure_http: false,
        };
        let err = check_for_update_with_endpoints(
            &endpoints,
            "0.12.0",
            Path::new("/usr/local/bin/entropy"),
            None,
            0,
            true,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("refusing non-HTTPS"));
    }

    #[test]
    fn semver_rejects_malicious_build_metadata() {
        assert!(parse_semver("0.13.0+build.123-abc").is_ok());
        assert!(parse_semver("0.13.0+").is_err());
        assert!(parse_semver("0.13.0+a..b").is_err());
        assert!(parse_semver("0.13.0+?foo=bar#baz").is_err());
        assert!(parse_semver("0.13.0+%2f..%2fevil").is_err());
        assert!(parse_semver("0.13.0+*[]").is_err());
        assert!(parse_semver("0.13.0+a+b").is_err());
    }

    #[test]
    fn incremental_sha256_matches_oneshot() {
        let payload: Vec<u8> = (0..10_000u32).map(|i| (i % 251) as u8).collect();
        let mut hasher = Sha256Hasher::new();
        for chunk in payload.chunks(137) {
            hasher.update(chunk);
        }
        assert_eq!(hasher.finalize(), sha256(&payload));
    }

    #[test]
    fn windows_verbatim_path_normalization_matches_cargo_and_homebrew() {
        assert_eq!(
            detect_install_method_from_path(Path::new(r"\\?\C:\Users\dev\.cargo\bin\entropy.exe")),
            InstallMethod::Cargo
        );
        assert_eq!(
            detect_install_method_from_path(Path::new(r"\\?\C:\repo\target\release\entropy.exe")),
            InstallMethod::DevBuild
        );
    }

    #[test]
    fn parse_sha256sums_skips_single_token_lines() {
        let digest = "a".repeat(64);
        let sums = format!(
            "SHA256:\n---\n{digest}  entropy-v0.13.1-x86_64-unknown-linux-gnu.tar.gz\n"
        );
        assert_eq!(
            parse_sha256sums(&sums, "entropy-v0.13.1-x86_64-unknown-linux-gnu.tar.gz"),
            Some(digest)
        );
    }

    #[tokio::test]
    async fn warmup_installed_binary_runs_version_and_ignores_errors() {
        // Missing executable must fail silently without panicking or hanging.
        let tmp = create_unique_staging_dir("entropy-warmup-test").unwrap();
        let _guard = StagingDirGuard(tmp.clone());
        warmup_installed_binary(&tmp.join("does-not-exist")).await;

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let marker = tmp.join("warmed.txt");
            let script = tmp.join("fake-entropy.sh");
            std::fs::write(
                &script,
                format!("#!/bin/sh\nprintf '%s' \"$1\" > \"{}\"\n", marker.display()),
            )
            .unwrap();
            std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
            warmup_installed_binary(&script).await;
            assert_eq!(std::fs::read_to_string(&marker).unwrap(), "--version");
        }
    }

    #[test]
    fn resolve_live_executable_path_handles_linux_deleted_suffix() {
        let tmp = create_unique_staging_dir("entropy-deleted-exe-test").unwrap();
        let _guard = StagingDirGuard(tmp.clone());
        let real_exe = tmp.join("entropy");
        std::fs::write(&real_exe, b"bin").unwrap();

        let deleted_view = PathBuf::from(format!("{} (deleted)", real_exe.display()));
        let resolved = resolve_live_executable_path(deleted_view).unwrap();
        assert_eq!(resolved, strip_windows_verbatim_path(std::fs::canonicalize(&real_exe).unwrap()));

        let missing_deleted = PathBuf::from(format!("{} (deleted)", tmp.join("gone").display()));
        assert!(resolve_live_executable_path(missing_deleted).is_err());
    }

    #[test]
    fn release_targets_skip_intel_macos() {
        assert!(ReleaseTarget::for_os_arch("macos", "aarch64").is_some());
        assert!(ReleaseTarget::for_os_arch("macos", "x86_64").is_none());
        assert!(ReleaseTarget::for_os_arch("linux", "x86_64").is_some());
        assert!(ReleaseTarget::for_os_arch("linux", "aarch64").is_some());
        assert!(ReleaseTarget::for_os_arch("windows", "x86_64").is_some());
    }
}
