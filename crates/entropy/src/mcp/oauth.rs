//! MCP 2025-03-26 OAuth 2.0 Interactive PKCE + Dynamic Client Registration (RFC 7636 / 8414 / 9728 / 7591).
//!
//! Zero extra crate dependencies: includes a pure-Rust FIPS 180-4 SHA-256 implementation for
//! PKCE `S256` challenges, RFC 9728 protected-resource and RFC 8414 authorization-server metadata
//! discovery, RFC 7591 Dynamic Client Registration, a `0o600`-hardened persistent token store
//! (`~/.config/entropy/mcp-tokens.json`), automatic `refresh_token` renewal, and a loopback
//! `127.0.0.1` callback listener for interactive login (`entropy --mcp-auth <server>` / `/mcp auth`).

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, bail};
use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use crate::config::{EntropyConfig, McpOAuthConfig, McpServerConfig};

const CALLBACK_TIMEOUT: Duration = Duration::from_secs(180);
const DISCOVERY_TIMEOUT: Duration = Duration::from_secs(15);
const DEFAULT_TOKEN_SKEW_SECS: u64 = 30;
const MAX_OAUTH_REDIRECT_HOPS: usize = 5;
const MAX_CONCURRENT_CALLBACK_CONNS: usize = 8;
const RESERVED_OAUTH_QUERY_PARAMS: &[&str] = &[
    "redirect_uri",
    "client_id",
    "state",
    "code_challenge",
    "code_challenge_method",
    "response_type",
    "scope",
    "resource",
    "audience",
];

// ---------------------------------------------------------------------------
// Pure-Rust FIPS 180-4 SHA-256 + PKCE S256 (RFC 7636)
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Incremental pure-Rust FIPS 180-4 SHA-256 hasher (zero heap allocation).
#[derive(Clone)]
pub struct Sha256Hasher {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Default for Sha256Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256Hasher {
    pub fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress_block(h: &mut [u32; 8], chunk: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, &word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        if data.is_empty() {
            return;
        }
        self.total_len = self.total_len.wrapping_add(data.len() as u64);

        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                Self::compress_block(&mut self.h, &block);
                self.buf_len = 0;
            }
        }

        let (chunks, rem) = data.as_chunks::<64>();
        for chunk in chunks {
            Self::compress_block(&mut self.h, chunk);
        }
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            Self::compress_block(&mut self.h, &block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        Self::compress_block(&mut self.h, &block);

        let mut out = [0u8; 32];
        for (i, word) in self.h.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

/// Pure-Rust FIPS 180-4 SHA-256 digest (used for PKCE `S256` code challenges without extra deps).
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256Hasher::new();
    hasher.update(data);
    hasher.finalize()
}

/// Generated RFC 7636 PKCE `S256` verifier + challenge pair.
#[derive(Clone, PartialEq, Eq)]
pub struct PkcePair {
    pub verifier: String,
    pub challenge: String,
}

impl fmt::Debug for PkcePair {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PkcePair")
            .field("verifier", &"<redacted>")
            .field("challenge", &self.challenge)
            .finish()
    }
}

/// Computes `BASE64URL-ENCODE(SHA256(ASCII(verifier)))` per RFC 7636 §4.2.
pub fn pkce_challenge_s256(verifier: &str) -> String {
    URL_SAFE_NO_PAD.encode(sha256(verifier.as_bytes()))
}

/// Generates a cryptographically random PKCE `S256` verifier and challenge pair.
pub fn generate_pkce_pair() -> anyhow::Result<PkcePair> {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).map_err(|e| anyhow::anyhow!("CSPRNG failure: {e}"))?;
    let verifier = URL_SAFE_NO_PAD.encode(bytes);
    let challenge = pkce_challenge_s256(&verifier);
    Ok(PkcePair { verifier, challenge })
}

fn generate_oauth_state() -> anyhow::Result<String> {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).map_err(|e| anyhow::anyhow!("CSPRNG failure: {e}"))?;
    Ok(hex::encode(bytes))
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

// ---------------------------------------------------------------------------
// Persistent OAuth token store (~/.config/entropy/mcp-tokens.json, 0o600)
// ---------------------------------------------------------------------------

/// Persisted OAuth 2.0 token record for one remote MCP server.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpOAuthTokenRecord {
    pub access_token: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refresh_token: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at_unix: Option<u64>,
    pub token_url: String,
    pub client_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_secret: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scopes: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource: Option<String>,
    #[serde(default)]
    pub updated_at_unix: u64,
}

impl fmt::Debug for McpOAuthTokenRecord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("McpOAuthTokenRecord")
            .field("access_token", &"<redacted>")
            .field(
                "refresh_token",
                &self.refresh_token.as_ref().map(|_| "<redacted>"),
            )
            .field("expires_at_unix", &self.expires_at_unix)
            .field("token_url", &self.token_url)
            .field("client_id", &self.client_id)
            .field(
                "client_secret",
                &self.client_secret.as_ref().map(|_| "<redacted>"),
            )
            .field("scopes", &self.scopes)
            .field("resource", &self.resource)
            .field("updated_at_unix", &self.updated_at_unix)
            .finish()
    }
}

impl McpOAuthTokenRecord {
    /// Returns `true` when the access token has expired (or will expire within `skew_secs`).
    pub fn is_expired(&self, skew_secs: u64) -> bool {
        let Some(exp) = self.expires_at_unix else {
            return false;
        };
        now_unix_secs().saturating_add(skew_secs) >= exp
    }
}

/// On-disk store mapping canonical MCP server URLs to persisted OAuth tokens.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct McpTokenStore {
    #[serde(default)]
    pub tokens: BTreeMap<String, McpOAuthTokenRecord>,
}

fn token_store_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

const TOKEN_STORE_LOCK_TIMEOUT: Duration = Duration::from_secs(15);
const TOKEN_STORE_LOCK_POLL_INTERVAL: Duration = Duration::from_millis(10);

pub(super) struct TokenStoreFileLock {
    _file: std::fs::File,
}

impl Drop for TokenStoreFileLock {
    fn drop(&mut self) {
        let _ = self._file.unlock();
    }
}

fn lock_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".lock");
    PathBuf::from(os)
}

fn refresh_lock_base_for(store_path: &Path, server_url: &str) -> PathBuf {
    let canonical = McpTokenStore::canonical_key(server_url);
    let hash = crate::config::config_sha256_hex(canonical.as_bytes());
    let prefix = hash.get(..16).unwrap_or(&hash);
    let mut os = store_path.as_os_str().to_os_string();
    os.push(".refresh.");
    os.push(prefix);
    PathBuf::from(os)
}

pub(super) fn acquire_token_store_file_lock(path: &Path) -> anyhow::Result<TokenStoreFileLock> {
    acquire_token_store_file_lock_with_timeout(path, TOKEN_STORE_LOCK_TIMEOUT)
}

fn acquire_token_store_file_lock_with_timeout(
    path: &Path,
    timeout: Duration,
) -> anyhow::Result<TokenStoreFileLock> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
        }
    }
    let lock_path = lock_path_for(path);
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.mode(0o600);
    }
    let file = opts
        .open(&lock_path)
        .with_context(|| format!("opening token store lock {}", lock_path.display()))?;
    let deadline = std::time::Instant::now() + timeout;
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(TokenStoreFileLock { _file: file }),
            Err(std::fs::TryLockError::WouldBlock) => {
                let now = std::time::Instant::now();
                if now >= deadline {
                    bail!(
                        "timed out after {}ms waiting for lock {}",
                        timeout.as_millis(),
                        lock_path.display()
                    );
                }
                let remaining = deadline.saturating_duration_since(now);
                std::thread::sleep(remaining.min(TOKEN_STORE_LOCK_POLL_INTERVAL));
            }
            Err(std::fs::TryLockError::Error(err)) => {
                return Err(err)
                    .with_context(|| format!("locking token store {}", lock_path.display()));
            }
        }
    }
}

static TOKEN_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

impl McpTokenStore {
    /// Canonical path: `~/.config/entropy/mcp-tokens.json` (or OS config dir equivalent).
    pub fn default_path() -> Option<PathBuf> {
        EntropyConfig::global_path()
            .and_then(|p| p.parent().map(|d| d.join("mcp-tokens.json")))
    }

    pub fn canonical_key(server_url: &str) -> String {
        let trimmed = server_url.trim();
        if let Ok(mut parsed) = reqwest::Url::parse(trimmed) {
            if parsed.query().is_none() && parsed.fragment().is_none() {
                let path = parsed.path().trim_end_matches('/').to_string();
                parsed.set_path(&path);
                return parsed.as_str().trim_end_matches('/').to_string();
            }
            return parsed.as_str().to_string();
        }
        trimmed.trim_end_matches('/').to_string()
    }

    /// Loads the token store from `path` (returning an empty store if the file does not exist).
    pub fn load(path: &Path) -> Self {
        let _guard = token_store_lock().lock().unwrap_or_else(|e| e.into_inner());
        Self::load_unlocked(path).unwrap_or_default()
    }

    fn load_unlocked(path: &Path) -> anyhow::Result<Self> {
        match std::fs::read_to_string(path) {
            Ok(raw) => serde_json::from_str(&raw)
                .with_context(|| format!("parsing {}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
        }
    }

    /// Saves the token store with restrictive owner-only permissions (`0o600` on Unix).
    pub fn save(&self, path: &Path) -> anyhow::Result<()> {
        let _guard = token_store_lock().lock().unwrap_or_else(|e| e.into_inner());
        let _file_lock = acquire_token_store_file_lock(path)?;
        self.save_unlocked(path)
    }

    fn save_unlocked(&self, path: &Path) -> anyhow::Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;
                let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
            }
        }
        let body = serde_json::to_string_pretty(self)?;
        let seq = TOKEN_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = path.with_extension(format!("json.tmp.{}.{seq}", std::process::id()));
        if let Err(err) = write_private_file(&tmp, body.as_bytes()) {
            let _ = std::fs::remove_file(&tmp);
            return Err(err);
        }
        if let Err(err) = std::fs::rename(&tmp, path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(err).with_context(|| format!("saving {}", path.display()));
        }
        Ok(())
    }

    /// Atomically updates one server entry under both the in-process store mutex and a
    /// cross-process advisory file lock without losing concurrent updates from other servers
    /// or other `entropy` processes.
    pub fn upsert_and_save(
        path: &Path,
        server_url: &str,
        record: McpOAuthTokenRecord,
    ) -> anyhow::Result<()> {
        let _guard = token_store_lock().lock().unwrap_or_else(|e| e.into_inner());
        let _file_lock = acquire_token_store_file_lock(path)?;
        let mut store = Self::load_unlocked(path)?;
        store.insert(server_url, record);
        store.save_unlocked(path)
    }

    /// Atomically updates one server entry under `<store>.lock` only when the current on-disk
    /// record still matches `(expected_access_token, expected_updated_at_unix)`.
    ///
    /// - If the record was concurrently removed (e.g., user logged out via `remove_and_save` while
    ///   a background refresh was in flight), returns `Ok(None)` without writing to disk so the
    ///   logged-out token is never resurrected.
    /// - If a concurrent writer (such as an interactive `authorize_mcp_oauth` login) wrote a
    ///   different token while a background refresh was in flight, preserves and returns
    ///   `Ok(Some(newer_record))` instead of clobbering it.
    pub fn compare_and_swap_save(
        path: &Path,
        server_url: &str,
        expected_access_token: &str,
        expected_updated_at_unix: u64,
        record: McpOAuthTokenRecord,
    ) -> anyhow::Result<Option<McpOAuthTokenRecord>> {
        let _guard = token_store_lock().lock().unwrap_or_else(|e| e.into_inner());
        let _file_lock = acquire_token_store_file_lock(path)?;
        let mut store = Self::load_unlocked(path)?;
        let Some(on_disk) = store.get(server_url) else {
            return Ok(None);
        };
        if on_disk.access_token != expected_access_token
            || on_disk.updated_at_unix != expected_updated_at_unix
        {
            return Ok(Some(on_disk.clone()));
        }
        store.insert(server_url, record.clone());
        store.save_unlocked(path)?;
        Ok(Some(record))
    }

    /// Atomically removes one server entry under both the in-process store mutex and a
    /// cross-process advisory file lock.
    pub fn remove_and_save(
        path: &Path,
        server_url: &str,
    ) -> anyhow::Result<Option<McpOAuthTokenRecord>> {
        let _guard = token_store_lock().lock().unwrap_or_else(|e| e.into_inner());
        let _file_lock = acquire_token_store_file_lock(path)?;
        let mut store = Self::load_unlocked(path)?;
        let removed = store.remove(server_url);
        if removed.is_some() {
            store.save_unlocked(path)?;
        }
        Ok(removed)
    }

    pub fn get(&self, server_url: &str) -> Option<&McpOAuthTokenRecord> {
        self.tokens.get(&Self::canonical_key(server_url))
    }

    pub fn insert(&mut self, server_url: &str, record: McpOAuthTokenRecord) {
        self.tokens.insert(Self::canonical_key(server_url), record);
    }

    pub fn remove(&mut self, server_url: &str) -> Option<McpOAuthTokenRecord> {
        self.tokens.remove(&Self::canonical_key(server_url))
    }
}

fn write_private_file(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    use std::io::Write as _;
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.mode(0o600);
    }
    let mut file = opts
        .open(path)
        .with_context(|| format!("opening {}", path.display()))?;
    file.write_all(bytes)
        .with_context(|| format!("writing {}", path.display()))?;
    file.sync_all()
        .with_context(|| format!("syncing {}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
            .with_context(|| format!("chmod 0600 {}", path.display()))?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Metadata Discovery (RFC 9728 Protected Resource + RFC 8414 Auth Server)
// ---------------------------------------------------------------------------

const MAX_OAUTH_RESPONSE_BYTES: usize = 1024 * 1024;

async fn read_bounded_oauth_text(mut resp: reqwest::Response) -> anyhow::Result<String> {
    let mut bytes = Vec::new();
    while let Some(chunk) = resp.chunk().await? {
        if bytes.len().saturating_add(chunk.len()) > MAX_OAUTH_RESPONSE_BYTES {
            bail!(
                "OAuth HTTP response exceeded {} byte limit",
                MAX_OAUTH_RESPONSE_BYTES
            );
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn is_loopback_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => v4.is_loopback(),
        std::net::IpAddr::V6(v6) => {
            v6.is_loopback() || v6.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
        }
    }
}

fn is_loopback_host(host: &str) -> bool {
    let lower = host
        .trim()
        .trim_matches(['[', ']'])
        .trim_end_matches('.')
        .to_ascii_lowercase();
    if lower == "localhost" || lower.ends_with(".localhost") {
        return true;
    }
    lower
        .parse::<std::net::IpAddr>()
        .is_ok_and(is_loopback_ip)
}

pub(crate) fn url_is_loopback(raw: &str) -> bool {
    reqwest::Url::parse(raw.trim())
        .ok()
        .and_then(|u| u.host_str().map(is_loopback_host))
        .unwrap_or(false)
}

/// Validates an OAuth endpoint/metadata URL: requires `https://`, permitting `http://` only for
/// loopback hosts when `allow_loopback_http` is true, rejecting userinfo/fragments/control chars,
/// blocking `.local`/`.internal` hostnames, and blocking private/metadata/link-local IP literals.
/// Returns the normalized URL string.
pub(crate) fn validate_oauth_endpoint_url_scoped(
    raw: &str,
    label: &str,
    allow_loopback_http: bool,
) -> anyhow::Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.chars().any(char::is_control) {
        bail!("invalid OAuth {label} URL");
    }
    let parsed = reqwest::Url::parse(trimmed)
        .with_context(|| format!("invalid OAuth {label} URL `{trimmed}`"))?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        bail!("refused OAuth {label} URL containing userinfo credentials");
    }
    if parsed.fragment().is_some() {
        bail!("refused OAuth {label} URL containing `#fragment`");
    }
    let host = parsed
        .host_str()
        .ok_or_else(|| anyhow::anyhow!("OAuth {label} URL missing host"))?;
    let host_unbracketed = host.trim_matches(['[', ']']);
    let lower_host = host_unbracketed.trim_end_matches('.').to_ascii_lowercase();
    if lower_host == "local"
        || lower_host.ends_with(".local")
        || lower_host == "internal"
        || lower_host.ends_with(".internal")
    {
        bail!("refused OAuth {label} URL targeting local/internal hostname `{host}`");
    }
    if let Ok(ip) = host_unbracketed.parse::<std::net::IpAddr>() {
        let is_loop = is_loopback_ip(ip);
        if crate::tools::is_blocked_ip(ip) && !(allow_loopback_http && is_loop) {
            bail!("refused OAuth {label} URL targeting blocked/private IP `{ip}`");
        }
    }
    match parsed.scheme() {
        "https" => {
            if !allow_loopback_http && is_loopback_host(host) {
                bail!("refused loopback OAuth {label} URL for remote MCP server");
            }
        }
        "http" if allow_loopback_http && is_loopback_host(host) => {}
        other => {
            bail!(
                "refused insecure/unsupported OAuth {label} URL scheme `{other}` (must be `https://`, or `http://` on loopback for local servers)"
            );
        }
    }
    Ok(parsed.to_string())
}

/// Validates an OAuth endpoint URL, resolves DNS, verifies EVERY resolved IP against SSRF
/// blocklists, and returns a redirect-disabled `reqwest::Client` pinned to the validated addresses
/// (preventing DNS rebinding attacks).
pub(crate) async fn resolve_and_pin_oauth_client(
    raw_url: &str,
    label: &str,
    allow_loopback_http: bool,
    timeout: Duration,
) -> anyhow::Result<(reqwest::Url, reqwest::Client)> {
    let normalized = validate_oauth_endpoint_url_scoped(raw_url, label, allow_loopback_http)?;
    let parsed = reqwest::Url::parse(&normalized)
        .with_context(|| format!("invalid OAuth {label} URL `{normalized}`"))?;
    let host = parsed
        .host_str()
        .ok_or_else(|| anyhow::anyhow!("OAuth {label} URL missing host"))?;
    let host_unbracketed = host.trim_matches(['[', ']']);
    let port = parsed.port_or_known_default().unwrap_or(443);

    let mut builder = reqwest::Client::builder()
        .timeout(timeout)
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy();

    if let Ok(ip) = host_unbracketed.parse::<std::net::IpAddr>() {
        if crate::tools::is_blocked_ip(ip) && !(allow_loopback_http && is_loopback_ip(ip)) {
            bail!("refused OAuth {label} URL targeting blocked/private IP `{ip}`");
        }
    } else {
        let addrs: Vec<std::net::SocketAddr> = tokio::time::timeout(
            timeout,
            tokio::net::lookup_host((host_unbracketed, port)),
        )
        .await
        .map_err(|_| anyhow::anyhow!("DNS resolution timed out for OAuth {label} host `{host}`"))?
        .with_context(|| format!("DNS resolution failed for OAuth {label} host `{host}`"))?
        .collect();
        if addrs.is_empty() {
            bail!("DNS resolution returned no addresses for OAuth {label} host `{host}`");
        }
        for addr in &addrs {
            if parsed.scheme() == "http" && !is_loopback_ip(addr.ip()) {
                bail!(
                    "refused plaintext `http://` OAuth {label} URL host `{host}` resolving to non-loopback IP `{}`",
                    addr.ip()
                );
            }
            if crate::tools::is_blocked_ip(addr.ip())
                && !(allow_loopback_http && is_loopback_ip(addr.ip()))
            {
                bail!(
                    "refused OAuth {label} URL host `{host}` resolving to blocked/private IP `{}`",
                    addr.ip()
                );
            }
        }
        builder = builder.resolve_to_addrs(host_unbracketed, &addrs);
    }

    let client = builder
        .build()
        .with_context(|| format!("building pinned HTTP client for OAuth {label}"))?;
    Ok((parsed, client))
}

async fn oauth_get_with_redirects(
    raw_url: &str,
    label: &str,
    allow_loopback: bool,
    timeout: Duration,
) -> anyhow::Result<reqwest::Response> {
    let mut current = raw_url.to_string();
    for hop in 0..=MAX_OAUTH_REDIRECT_HOPS {
        let (parsed, client) =
            resolve_and_pin_oauth_client(&current, label, allow_loopback, timeout).await?;
        let resp = client
            .get(parsed.clone())
            .header("Accept", "application/json")
            .timeout(timeout)
            .send()
            .await
            .with_context(|| format!("OAuth {label} GET {parsed}"))?;
        let status = resp.status();
        if matches!(
            status,
            reqwest::StatusCode::MOVED_PERMANENTLY
                | reqwest::StatusCode::FOUND
                | reqwest::StatusCode::SEE_OTHER
                | reqwest::StatusCode::TEMPORARY_REDIRECT
                | reqwest::StatusCode::PERMANENT_REDIRECT
        ) {
            if hop >= MAX_OAUTH_REDIRECT_HOPS {
                bail!("too many OAuth redirects (>{MAX_OAUTH_REDIRECT_HOPS}) fetching {raw_url}");
            }
            let Some(loc) = resp
                .headers()
                .get(reqwest::header::LOCATION)
                .and_then(|v| v.to_str().ok())
            else {
                bail!("OAuth {label} redirect ({status}) missing Location header from {parsed}");
            };
            let next = parsed
                .join(loc)
                .with_context(|| format!("invalid OAuth redirect target `{loc}`"))?;
            current = next.to_string();
            continue;
        }
        return Ok(resp);
    }
    bail!("too many OAuth redirects fetching {raw_url}")
}

fn reject_reserved_oauth_query_params(raw_url: &str, label: &str) -> anyhow::Result<()> {
    let parsed = reqwest::Url::parse(raw_url)
        .with_context(|| format!("invalid OAuth {label} URL `{raw_url}`"))?;
    for (k, _) in parsed.query_pairs() {
        if RESERVED_OAUTH_QUERY_PARAMS
            .iter()
            .any(|reserved| k.eq_ignore_ascii_case(reserved))
        {
            bail!(
                "refused OAuth {label} URL containing pre-existing reserved query parameter `{k}`"
            );
        }
    }
    Ok(())
}

/// Validates an OAuth endpoint/metadata URL: requires `https://`, permitting `http://` only for
/// loopback hosts (`127.0.0.1`, `localhost`, `[::1]`) and rejecting control characters.
fn validate_oauth_endpoint_url(raw: &str, label: &str) -> anyhow::Result<String> {
    validate_oauth_endpoint_url_scoped(raw, label, true)
}

fn html_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            _ => out.push(ch),
        }
    }
    out
}

fn clip_error_body(body: &str) -> String {
    crate::tools::clip_inline(body.trim(), 300)
}

/// Validates RFC 8414 §3.3 `issuer` matching: requires `doc["issuer"]` to be present, non-empty,
/// and canonically equal to `auth_server_base`.
fn issuer_matches_base(doc: &Value, auth_server_base: &str) -> bool {
    let Some(issuer) = doc["issuer"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return false;
    };
    McpTokenStore::canonical_key(issuer) == McpTokenStore::canonical_key(auth_server_base)
}

/// Validates RFC 9728 §2 & §3.3 protected-resource metadata: requires `resource` to be present,
/// non-empty, and canonically equal to `server_url`.
fn prm_resource_matches_server(doc: &Value, server_url: &str) -> bool {
    let Some(resource) = doc
        .get("resource")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return false;
    };
    McpTokenStore::canonical_key(resource) == McpTokenStore::canonical_key(server_url)
}

/// Discovered OAuth 2.0 endpoints for a remote MCP server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OAuthMetadata {
    pub issuer: Option<String>,
    pub authorization_endpoint: String,
    pub token_endpoint: String,
    pub registration_endpoint: Option<String>,
    pub scopes_supported: Vec<String>,
    pub prm_resource: Option<String>,
}

/// Extracts `resource_metadata="..."` from an HTTP `WWW-Authenticate` header (RFC 9728 §5.1),
/// respecting quoted parameter values and parameter name boundaries.
pub fn parse_www_authenticate_resource_metadata(header: &str) -> Option<String> {
    const PARAM: &str = "resource_metadata=";
    let bytes = header.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut in_quotes = false;
    let mut escaped = false;
    while i < len {
        let b = bytes[i];
        if in_quotes {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_quotes = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_quotes = true;
            i += 1;
            continue;
        }
        let at_boundary = i == 0 || bytes[i - 1] == b',' || bytes[i - 1].is_ascii_whitespace();
        if at_boundary
            && i + PARAM.len() <= len
            && bytes[i..i + PARAM.len()].eq_ignore_ascii_case(PARAM.as_bytes())
        {
            let rest = header[i + PARAM.len()..].trim_start();
            if let Some(quoted) = rest.strip_prefix('"') {
                let end = quoted.find('"')?;
                let val = quoted[..end].trim();
                return (!val.is_empty()).then(|| val.to_string());
            } else {
                let val = rest
                    .split(|c: char| c == ',' || c.is_whitespace())
                    .next()
                    .unwrap_or("")
                    .trim();
                return (!val.is_empty()).then(|| val.to_string());
            }
        }
        i += 1;
    }
    None
}

/// Discovers OAuth 2.0 authorization, token, and optional registration endpoints for `server_url`.
pub async fn discover_oauth_metadata(
    _http: &reqwest::Client,
    server_url: &str,
    www_authenticate: Option<&str>,
    oauth_cfg: Option<&McpOAuthConfig>,
) -> anyhow::Result<OAuthMetadata> {
    discover_oauth_metadata_pinned(server_url, www_authenticate, oauth_cfg).await
}

async fn discover_oauth_metadata_pinned(
    server_url: &str,
    www_authenticate: Option<&str>,
    oauth_cfg: Option<&McpOAuthConfig>,
) -> anyhow::Result<OAuthMetadata> {
    let cfg_auth = oauth_cfg
        .and_then(|c| c.authorization_url.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let cfg_token = oauth_cfg
        .map(|c| c.token_url.trim())
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let cfg_reg = oauth_cfg
        .and_then(|c| c.registration_url.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let allow_loopback = url_is_loopback(server_url);

    // If both endpoints are already explicitly configured, validate them and skip network discovery.
    if let (Some(auth), Some(token)) = (&cfg_auth, &cfg_token) {
        let authorization_endpoint =
            validate_oauth_endpoint_url_scoped(auth, "authorization_endpoint", allow_loopback)?;
        reject_reserved_oauth_query_params(&authorization_endpoint, "authorization_endpoint")?;
        let token_endpoint =
            validate_oauth_endpoint_url_scoped(token, "token_endpoint", allow_loopback)?;
        let registration_endpoint = match cfg_reg {
            Some(ep) => Some(validate_oauth_endpoint_url_scoped(
                &ep,
                "registration_endpoint",
                allow_loopback,
            )?),
            None => None,
        };
        return Ok(OAuthMetadata {
            issuer: None,
            authorization_endpoint,
            token_endpoint,
            registration_endpoint,
            scopes_supported: Vec::new(),
            prm_resource: None,
        });
    }

    let (origin, path) = split_url_origin_and_path(server_url)
        .with_context(|| format!("invalid MCP server URL `{server_url}`"))?;

    // Step 1: RFC 9728 Protected Resource Metadata -> find authorization server URL.
    let mut prm_candidates = Vec::new();
    if let Some(hdr) = www_authenticate
        && let Some(meta_url) = parse_www_authenticate_resource_metadata(hdr)
        && let Ok(valid_meta) =
            validate_oauth_endpoint_url_scoped(&meta_url, "resource_metadata", allow_loopback)
    {
        prm_candidates.push(valid_meta);
    }
    let clean_path = path.trim_end_matches('/');
    if !clean_path.is_empty() && clean_path != "/" {
        prm_candidates.push(format!(
            "{origin}/.well-known/oauth-protected-resource{clean_path}"
        ));
    }
    prm_candidates.push(format!("{origin}/.well-known/oauth-protected-resource"));

    let discovery_deadline = tokio::time::Instant::now() + Duration::from_secs(30);
    let mut auth_server_base = origin.clone();
    let mut prm_scopes: Vec<String> = Vec::new();
    let mut prm_resource: Option<String> = None;
    for candidate in prm_candidates {
        let Some(remaining) = discovery_deadline.checked_duration_since(tokio::time::Instant::now())
        else {
            break;
        };
        if let Ok(Some(doc)) = tokio::time::timeout(
            remaining,
            fetch_json_best_effort(&candidate, "resource_metadata", allow_loopback),
        )
        .await
        {
            if !prm_resource_matches_server(&doc, server_url) {
                tracing::debug!(
                    candidate = %candidate,
                    server_url = %server_url,
                    "ignoring RFC 9728 metadata with mismatched `resource`"
                );
                continue;
            }
            if let Some(raw_res) = doc
                .get("resource")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                && validate_oauth_endpoint_url_scoped(raw_res, "resource", allow_loopback).is_ok()
            {
                prm_resource = Some(raw_res.to_string());
            }
            if let Some(first_as) = doc["authorization_servers"]
                .as_array()
                .and_then(|arr| arr.first())
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                && let Ok(valid_as) = validate_oauth_endpoint_url_scoped(
                    first_as,
                    "authorization_server",
                    allow_loopback,
                )
            {
                auth_server_base = valid_as.trim_end_matches('/').to_string();
            }
            if let Some(scopes) = doc["scopes_supported"].as_array() {
                prm_scopes = scopes
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect();
            }
            break;
        }
    }

    // Step 2: RFC 8414 Authorization Server Metadata (with OpenID Connect fallback).
    let as_candidates = auth_server_metadata_urls(&auth_server_base);
    let mut discovered: Option<Value> = None;
    for url in as_candidates {
        let Some(remaining) = discovery_deadline.checked_duration_since(tokio::time::Instant::now())
        else {
            break;
        };
        if let Ok(Some(doc)) = tokio::time::timeout(
            remaining,
            fetch_json_best_effort(&url, "authorization_server_metadata", allow_loopback),
        )
        .await
            && (doc["authorization_endpoint"].as_str().is_some()
                || doc["token_endpoint"].as_str().is_some())
            && issuer_matches_base(&doc, &auth_server_base)
        {
            discovered = Some(doc);
            break;
        }
    }

    let doc = discovered.unwrap_or(Value::Null);
    let authorization_endpoint = cfg_auth
        .or_else(|| {
            doc["authorization_endpoint"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        })
        .ok_or_else(|| {
            anyhow::anyhow!(
                "could not discover OAuth `authorization_endpoint` for `{server_url}`; \
                 set `authorization_url` and `token_url` under `[mcp.<name>.oauth]` in config.toml"
            )
        })?;
    let authorization_endpoint = validate_oauth_endpoint_url_scoped(
        &authorization_endpoint,
        "authorization_endpoint",
        allow_loopback,
    )?;
    reject_reserved_oauth_query_params(&authorization_endpoint, "authorization_endpoint")?;
    let token_endpoint = cfg_token
        .or_else(|| {
            doc["token_endpoint"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        })
        .ok_or_else(|| {
            anyhow::anyhow!(
                "could not discover OAuth `token_endpoint` for `{server_url}`; \
                 set `token_url` under `[mcp.<name>.oauth]` in config.toml"
            )
        })?;
    let token_endpoint =
        validate_oauth_endpoint_url_scoped(&token_endpoint, "token_endpoint", allow_loopback)?;
    let registration_endpoint = match cfg_reg.or_else(|| {
        doc["registration_endpoint"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    }) {
        Some(ep) => Some(validate_oauth_endpoint_url_scoped(
            &ep,
            "registration_endpoint",
            allow_loopback,
        )?),
        None => None,
    };
    let issuer = doc["issuer"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let scopes_supported = if !prm_scopes.is_empty() {
        prm_scopes
    } else {
        doc["scopes_supported"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default()
    };

    Ok(OAuthMetadata {
        issuer,
        authorization_endpoint,
        token_endpoint,
        registration_endpoint,
        scopes_supported,
        prm_resource,
    })
}

fn auth_server_metadata_urls(auth_server_base: &str) -> Vec<String> {
    let trimmed = auth_server_base.trim_end_matches('/');
    let mut urls = Vec::new();
    if let Some((origin, path)) = split_url_origin_and_path(trimmed) {
        let clean_path = path.trim_end_matches('/');
        if !clean_path.is_empty() && clean_path != "/" {
            // RFC 8414 §3 path-insertion form
            urls.push(format!(
                "{origin}/.well-known/oauth-authorization-server{clean_path}"
            ));
            urls.push(format!(
                "{origin}/.well-known/openid-configuration{clean_path}"
            ));
            urls.push(format!("{trimmed}/.well-known/openid-configuration"));
        }
        urls.push(format!("{origin}/.well-known/oauth-authorization-server"));
        urls.push(format!("{origin}/.well-known/openid-configuration"));
    } else {
        urls.push(format!("{trimmed}/.well-known/oauth-authorization-server"));
    }
    urls
}

async fn fetch_json_best_effort(
    url: &str,
    label: &str,
    allow_loopback: bool,
) -> Option<Value> {
    let resp = oauth_get_with_redirects(url, label, allow_loopback, DISCOVERY_TIMEOUT)
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let body = read_bounded_oauth_text(resp).await.ok()?;
    serde_json::from_str::<Value>(&body).ok()
}

// ---------------------------------------------------------------------------
// RFC 7591 Dynamic Client Registration
// ---------------------------------------------------------------------------

/// Client credentials obtained from RFC 7591 Dynamic Client Registration.
#[derive(Clone, PartialEq, Eq)]
pub struct RegisteredClient {
    pub client_id: String,
    pub client_secret: Option<String>,
}

impl fmt::Debug for RegisteredClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RegisteredClient")
            .field("client_id", &self.client_id)
            .field(
                "client_secret",
                &self.client_secret.as_ref().map(|_| "<redacted>"),
            )
            .finish()
    }
}

/// Registers Entropy as a public native PKCE OAuth client via RFC 7591 Dynamic Client Registration.
///
/// Always fails closed against loopback/private SSRF targets (`allow_loopback = false`);
/// internal flows for local loopback MCP servers use `register_oauth_client_scoped`.
pub async fn register_oauth_client(
    _http: &reqwest::Client,
    registration_endpoint: &str,
    redirect_uri: &str,
) -> anyhow::Result<RegisteredClient> {
    register_oauth_client_scoped(registration_endpoint, redirect_uri, false).await
}

async fn register_oauth_client_scoped(
    registration_endpoint: &str,
    redirect_uri: &str,
    allow_loopback: bool,
) -> anyhow::Result<RegisteredClient> {
    let (parsed_ep, client) = resolve_and_pin_oauth_client(
        registration_endpoint,
        "registration_endpoint",
        allow_loopback,
        DISCOVERY_TIMEOUT,
    )
    .await?;
    let payload = serde_json::json!({
        "client_name": "Entropy",
        "redirect_uris": [redirect_uri],
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "token_endpoint_auth_method": "none",
    });
    let resp = client
        .post(parsed_ep.clone())
        .header("Content-Type", "application/json")
        .header("Accept", "application/json")
        .json(&payload)
        .timeout(DISCOVERY_TIMEOUT)
        .send()
        .await
        .with_context(|| format!("OAuth Dynamic Client Registration POST {parsed_ep}"))?;
    let status = resp.status();
    if status.is_redirection() {
        bail!(
            "refused redirect (HTTP {}) on OAuth Dynamic Client Registration POST to {parsed_ep}",
            status.as_u16()
        );
    }
    if !status.is_success() {
        let body = read_bounded_oauth_text(resp).await.unwrap_or_default();
        bail!(
            "OAuth Dynamic Client Registration at {parsed_ep} failed with HTTP {}: {}",
            status.as_u16(),
            clip_error_body(&body)
        );
    }
    let body = read_bounded_oauth_text(resp)
        .await
        .with_context(|| format!("reading OAuth Dynamic Client Registration body from {parsed_ep}"))?;
    let val: Value = serde_json::from_str(&body)
        .with_context(|| "parsing OAuth Dynamic Client Registration response")?;
    let client_id = val["client_id"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow::anyhow!("DCR response missing `client_id`"))?
        .to_string();
    let client_secret = val["client_secret"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    Ok(RegisteredClient {
        client_id,
        client_secret,
    })
}

// ---------------------------------------------------------------------------
// Token Exchange & Automatic Refresh
// ---------------------------------------------------------------------------

/// Refreshes an expired PKCE OAuth access token using its persisted `refresh_token`.
pub async fn refresh_oauth_token(
    _http: &reqwest::Client,
    existing: &McpOAuthTokenRecord,
) -> anyhow::Result<McpOAuthTokenRecord> {
    let allow_loopback = existing
        .resource
        .as_deref()
        .is_some_and(url_is_loopback);
    let (parsed_token_url, client) = resolve_and_pin_oauth_client(
        &existing.token_url,
        "token_endpoint",
        allow_loopback,
        DISCOVERY_TIMEOUT,
    )
    .await?;
    let token_url = parsed_token_url.to_string();
    let refresh_token = existing
        .refresh_token
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow::anyhow!("stored OAuth token has no `refresh_token`"))?;

    let mut form: Vec<(&str, String)> = vec![
        ("grant_type", "refresh_token".to_string()),
        ("refresh_token", refresh_token.to_string()),
        ("client_id", existing.client_id.clone()),
    ];
    if let Some(secret) = &existing.client_secret {
        form.push(("client_secret", secret.clone()));
    }
    if !existing.scopes.is_empty() {
        form.push(("scope", existing.scopes.join(" ")));
    }
    if let Some(resource) = existing
        .resource
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        form.push(("resource", resource.to_string()));
    }

    let resp = client
        .post(parsed_token_url)
        .header("Accept", "application/json")
        .form(&form)
        .timeout(DISCOVERY_TIMEOUT)
        .send()
        .await
        .with_context(|| format!("refreshing OAuth token at {token_url}"))?;
    let status = resp.status();
    if status.is_redirection() {
        bail!(
            "refused redirect (HTTP {}) on OAuth token refresh POST to {token_url}",
            status.as_u16()
        );
    }
    if !status.is_success() {
        let body = read_bounded_oauth_text(resp).await.unwrap_or_default();
        bail!(
            "OAuth token refresh failed with HTTP {}: {}",
            status.as_u16(),
            clip_error_body(&body)
        );
    }
    let body = read_bounded_oauth_text(resp)
        .await
        .with_context(|| format!("reading OAuth token refresh response from {token_url}"))?;

    parse_token_response(
        &body,
        &token_url,
        &existing.client_id,
        existing.client_secret.clone(),
        existing.scopes.clone(),
        existing.resource.clone(),
        Some(refresh_token.to_string()),
    )
}

fn parse_token_response(
    body: &str,
    token_url: &str,
    client_id: &str,
    client_secret: Option<String>,
    default_scopes: Vec<String>,
    resource: Option<String>,
    fallback_refresh_token: Option<String>,
) -> anyhow::Result<McpOAuthTokenRecord> {
    let val: Value =
        serde_json::from_str(body).with_context(|| "parsing OAuth token endpoint JSON")?;
    let access_token = val["access_token"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow::anyhow!("OAuth token response missing `access_token`"))?
        .to_string();
    let refresh_token = val["refresh_token"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or(fallback_refresh_token);
    const MAX_OAUTH_EXPIRES_IN_SECS: u64 = 365 * 86_400;
    let now = now_unix_secs();
    let expires_at_unix = val["expires_in"]
        .as_u64()
        .or_else(|| val["expires_in"].as_str().and_then(|s| s.parse().ok()))
        .map(|secs| now.saturating_add(secs.min(MAX_OAUTH_EXPIRES_IN_SECS)));
    let scopes = val["scope"]
        .as_str()
        .map(|s| s.split_whitespace().map(str::to_string).collect::<Vec<_>>())
        .filter(|v| !v.is_empty())
        .unwrap_or(default_scopes);

    Ok(McpOAuthTokenRecord {
        access_token,
        refresh_token,
        expires_at_unix,
        token_url: token_url.to_string(),
        client_id: client_id.to_string(),
        client_secret,
        scopes,
        resource,
        updated_at_unix: now,
    })
}

fn oauth_refresh_async_lock(server_url: &str) -> Arc<tokio::sync::Mutex<()>> {
    use std::sync::Weak;
    static LOCKS: OnceLock<Mutex<HashMap<String, Weak<tokio::sync::Mutex<()>>>>> = OnceLock::new();
    let map = LOCKS.get_or_init(|| Mutex::new(HashMap::new()));
    let key = McpTokenStore::canonical_key(server_url);
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = guard.get(&key).and_then(Weak::upgrade) {
        return existing;
    }
    if guard.len() >= 256 {
        guard.retain(|_, v| v.strong_count() > 0);
    }
    let lock = Arc::new(tokio::sync::Mutex::new(()));
    guard.insert(key, Arc::downgrade(&lock));
    lock
}

/// Loads a valid token from `store_path` for `server_url`, transparently refreshing it if expired.
pub async fn load_or_refresh_stored_token(
    http: &reqwest::Client,
    server_url: &str,
    store_path: &Path,
) -> anyhow::Result<Option<McpOAuthTokenRecord>> {
    load_or_refresh_stored_token_with_options(
        http,
        server_url,
        store_path,
        false,
        None,
        DEFAULT_TOKEN_SKEW_SECS,
    )
    .await
}

/// Shared, race-safe OAuth token loader/refresher.
///
/// Serializes rotating `refresh_token` exchanges across both in-process callers and concurrent
/// `entropy` processes using a dedicated `.refresh` advisory file lock, re-checking the token
/// store after acquiring the lock so a concurrent refresh never replays a spent rotating token.
pub async fn load_or_refresh_stored_token_with_options(
    http: &reqwest::Client,
    server_url: &str,
    store_path: &Path,
    force_refresh: bool,
    failed_token: Option<&str>,
    skew_secs: u64,
) -> anyhow::Result<Option<McpOAuthTokenRecord>> {
    let load_path = store_path.to_path_buf();
    let load_url = server_url.to_string();
    let initial = tokio::task::spawn_blocking(move || {
        McpTokenStore::load(&load_path).get(&load_url).cloned()
    })
    .await
    .unwrap_or(None);
    let Some(existing) = initial else {
        return Ok(None);
    };
    let fast_disk_refreshed = force_refresh
        && !existing.is_expired(skew_secs)
        && (failed_token.is_some_and(|ft| ft != existing.access_token)
            || (failed_token.is_none() && existing.refresh_token.is_none()));
    if (!force_refresh && !existing.is_expired(skew_secs)) || fast_disk_refreshed {
        return Ok(Some(existing));
    }
    if existing.refresh_token.is_none() {
        return Ok(None);
    }

    // Run the lock -> reload -> refresh -> save critical section in a detached task so
    // cancelling an in-flight MCP tool call cannot drop a rotated single-use `refresh_token`
    // before it is persisted to disk.
    let http_owned = http.clone();
    let server_url_owned = server_url.to_string();
    let store_path_owned = store_path.to_path_buf();
    let failed_token_owned = failed_token.map(str::to_string);
    let existing_token = existing.access_token;
    tokio::spawn(async move {
        // Hold both a per-server in-process async mutex and a per-server cross-process advisory
        // lock on `<store>.refresh.<sha256_prefix>.lock` (separate from `<store>.lock` used by
        // `upsert_and_save`) across reload -> refresh -> save so one stalled OAuth endpoint never
        // blocks refreshes for unrelated MCP servers.
        let in_proc_lock = oauth_refresh_async_lock(&server_url_owned);
        let _in_proc_guard = in_proc_lock.lock().await;
        let refresh_lock_base = refresh_lock_base_for(&store_path_owned, &server_url_owned);
        let file_lock = tokio::task::spawn_blocking(move || {
            acquire_token_store_file_lock(&refresh_lock_base)
        })
        .await
        .map_err(|e| anyhow::anyhow!("OAuth refresh lock task failed: {e}"))??;

        let res = async {
            // Re-load from disk after acquiring the lock: another process/caller may have just rotated it.
            let reload_path = store_path_owned.clone();
            let reload_url = server_url_owned.clone();
            let latest = tokio::task::spawn_blocking(move || {
                McpTokenStore::load(&reload_path).get(&reload_url).cloned()
            })
            .await
            .unwrap_or(None);
            let Some(latest) = latest else {
                return Ok(None);
            };
            let already_refreshed_by_peer = !latest.is_expired(skew_secs)
                && (!force_refresh
                    || failed_token_owned
                        .as_deref()
                        .is_some_and(|ft| ft != latest.access_token)
                    || latest.access_token != existing_token);
            if already_refreshed_by_peer {
                return Ok(Some(latest));
            }
            if latest.refresh_token.is_none() {
                return Ok(None);
            }

            let expected_access_token = latest.access_token.clone();
            let expected_updated_at_unix = latest.updated_at_unix;
            let refreshed = refresh_oauth_token(&http_owned, &latest).await?;
            let save_path = store_path_owned.clone();
            let save_url = server_url_owned.clone();
            let save_record = refreshed.clone();
            let save_res = tokio::task::spawn_blocking(move || {
                McpTokenStore::compare_and_swap_save(
                    &save_path,
                    &save_url,
                    &expected_access_token,
                    expected_updated_at_unix,
                    save_record,
                )
            })
            .await;
            let winning = match save_res {
                Ok(Ok(saved)) => saved,
                Ok(Err(err)) => {
                    tracing::warn!(
                        server_url = %server_url_owned,
                        error = %err,
                        "failed to persist refreshed MCP OAuth token"
                    );
                    Some(refreshed)
                }
                Err(err) => {
                    tracing::warn!(
                        server_url = %server_url_owned,
                        error = %err,
                        "token persistence task failed"
                    );
                    Some(refreshed)
                }
            };
            Ok(winning)
        }
        .await;

        // Release/unlock the advisory lock on a blocking thread so `unlock()`/`close()` never
        // runs on a Tokio async worker thread.
        let _ = tokio::task::spawn_blocking(move || drop(file_lock)).await;
        res
    })
    .await
    .map_err(|e| anyhow::anyhow!("OAuth refresh task failed: {e}"))?
}

// ---------------------------------------------------------------------------
// Interactive Loopback PKCE Login Flow
// ---------------------------------------------------------------------------

/// Summary returned after completing an interactive MCP OAuth 2.0 PKCE login.
#[derive(Debug, Clone)]
pub struct McpAuthOutcome {
    pub server_name: String,
    pub server_url: String,
    pub authorization_url: String,
    pub token_expires_in: Option<u64>,
    pub has_refresh_token: bool,
    pub store_path: PathBuf,
}

/// Runs the full MCP 2025-03-26 OAuth 2.0 interactive PKCE login flow for `server_name`:
/// 1. Discovers RFC 9728 / RFC 8414 endpoints (respecting explicit overrides in `[mcp.<name>.oauth]`).
/// 2. Binds a loopback callback server on `127.0.0.1:<redirect_port or ephemeral>`.
/// 3. Registers a client via RFC 7591 DCR if no `client_id` is configured.
/// 4. Opens the system browser (if `open_browser` is true) and calls `on_auth_url` with the login URL.
/// 5. Receives the callback, validates `state`, exchanges the authorization code + PKCE `code_verifier`,
///    and persists the resulting tokens to `mcp-tokens.json` (`0o600`).
pub async fn authorize_mcp_oauth(
    server_name: &str,
    cfg: &McpServerConfig,
    token_store_path: Option<&Path>,
    open_browser: bool,
    on_auth_url: Option<&(dyn Fn(&str) + Send + Sync)>,
) -> anyhow::Result<McpAuthOutcome> {
    let server_url = cfg
        .url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "MCP server `{server_name}` does not have a Streamable HTTP `url` configured"
            )
        })?
        .to_string();

    let server_url = validate_oauth_endpoint_url(&server_url, "server_url")?;
    let allow_loopback = url_is_loopback(&server_url);

    let store_path = token_store_path
        .map(Path::to_path_buf)
        .or_else(McpTokenStore::default_path)
        .ok_or_else(|| anyhow::anyhow!("cannot determine config directory for MCP token store"))?;

    let oauth_cfg = cfg.oauth.as_ref();

    // Probe server_url once if metadata needs discovery so we capture RFC 9728 WWW-Authenticate.
    let www_auth = if oauth_cfg
        .and_then(|c| c.authorization_url.as_deref())
        .is_some_and(|s| !s.trim().is_empty())
        && oauth_cfg.is_some_and(|c| !c.token_url.trim().is_empty())
    {
        None
    } else {
        probe_www_authenticate(&server_url, allow_loopback).await
    };

    let metadata =
        discover_oauth_metadata_pinned(&server_url, www_auth.as_deref(), oauth_cfg).await?;

    let bind_port = oauth_cfg.and_then(|c| c.redirect_port).unwrap_or(0);
    let listener = TcpListener::bind(("127.0.0.1", bind_port))
        .await
        .with_context(|| format!("binding OAuth loopback callback on 127.0.0.1:{bind_port}"))?;
    let local_port = listener.local_addr()?.port();
    let redirect_uri = format!("http://127.0.0.1:{local_port}/callback");

    // Resolve client_id (+ optional secret), or register dynamically via RFC 7591 DCR.
    let (client_id, client_secret) = match oauth_cfg.and_then(McpOAuthConfig::resolved_client_id) {
        Some(id) => (id, oauth_cfg.and_then(McpOAuthConfig::resolved_client_secret)),
        None => {
            let reg_ep = metadata.registration_endpoint.as_deref().ok_or_else(|| {
                anyhow::anyhow!(
                    "no `client_id` configured for MCP server `{server_name}` and the OAuth server \
                     does not advertise a `registration_endpoint` for Dynamic Client Registration"
                )
            })?;
            let registered =
                register_oauth_client_scoped(reg_ep, &redirect_uri, allow_loopback).await?;
            (registered.client_id, registered.client_secret)
        }
    };

    let pkce = generate_pkce_pair()?;
    let state = generate_oauth_state()?;
    let scopes: Vec<String> = oauth_cfg
        .map(|c| c.scopes.clone())
        .filter(|v| !v.is_empty())
        .unwrap_or_default();

    let resource = metadata
        .prm_resource
        .clone()
        .unwrap_or_else(|| McpTokenStore::canonical_key(&server_url));

    let mut params: Vec<(&str, String)> = vec![
        ("response_type", "code".to_string()),
        ("client_id", client_id.clone()),
        ("redirect_uri", redirect_uri.clone()),
        ("code_challenge", pkce.challenge.clone()),
        ("code_challenge_method", "S256".to_string()),
        ("state", state.clone()),
        ("resource", resource.clone()),
    ];
    if !scopes.is_empty() {
        params.push(("scope", scopes.join(" ")));
    }
    if let Some(aud) = oauth_cfg
        .and_then(|c| c.audience.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        params.push(("audience", aud.to_string()));
    }

    let authorization_url = build_url_with_query(&metadata.authorization_endpoint, &params)?;
    if let Some(cb) = on_auth_url {
        cb(&authorization_url);
    }
    if open_browser {
        open_url_in_browser(&authorization_url);
    }

    let code = receive_loopback_callback(listener, &state, CALLBACK_TIMEOUT).await?;

    // Exchange authorization code + PKCE verifier for tokens (DNS-pinned, no redirects).
    let mut form: Vec<(&str, String)> = vec![
        ("grant_type", "authorization_code".to_string()),
        ("code", code),
        ("redirect_uri", redirect_uri),
        ("client_id", client_id.clone()),
        ("code_verifier", pkce.verifier),
        ("resource", resource.clone()),
    ];
    if let Some(secret) = &client_secret {
        form.push(("client_secret", secret.clone()));
    }

    let (parsed_token_ep, token_client) = resolve_and_pin_oauth_client(
        &metadata.token_endpoint,
        "token_endpoint",
        allow_loopback,
        DISCOVERY_TIMEOUT,
    )
    .await?;
    let resp = token_client
        .post(parsed_token_ep)
        .header("Accept", "application/json")
        .form(&form)
        .timeout(DISCOVERY_TIMEOUT)
        .send()
        .await
        .with_context(|| format!("exchanging OAuth code at {}", metadata.token_endpoint))?;
    let status = resp.status();
    if status.is_redirection() {
        bail!(
            "refused redirect (HTTP {}) on OAuth token exchange POST to {}",
            status.as_u16(),
            metadata.token_endpoint
        );
    }
    if !status.is_success() {
        let body = read_bounded_oauth_text(resp).await.unwrap_or_default();
        bail!(
            "OAuth token exchange failed with HTTP {}: {}",
            status.as_u16(),
            clip_error_body(&body)
        );
    }
    let body = read_bounded_oauth_text(resp).await.with_context(|| {
        format!(
            "reading OAuth token exchange response from {}",
            metadata.token_endpoint
        )
    })?;

    let record = parse_token_response(
        &body,
        &metadata.token_endpoint,
        &client_id,
        client_secret,
        scopes,
        Some(resource),
        None,
    )?;
    let token_expires_in = record
        .expires_at_unix
        .map(|exp| exp.saturating_sub(now_unix_secs()));
    let has_refresh_token = record.refresh_token.is_some();

    let save_path = store_path.clone();
    let save_url = server_url.clone();
    tokio::task::spawn_blocking(move || {
        McpTokenStore::upsert_and_save(&save_path, &save_url, record)
    })
    .await
    .context("joining MCP token store write task")??;

    Ok(McpAuthOutcome {
        server_name: server_name.to_string(),
        server_url,
        authorization_url,
        token_expires_in,
        has_refresh_token,
        store_path,
    })
}

fn select_www_authenticate_header<'a>(
    values: impl IntoIterator<Item = &'a str>,
) -> Option<String> {
    let mut first: Option<&'a str> = None;
    for val in values {
        if first.is_none() {
            first = Some(val);
        }
        if parse_www_authenticate_resource_metadata(val).is_some() {
            return Some(val.to_string());
        }
    }
    first.map(str::to_string)
}

async fn probe_www_authenticate(server_url: &str, allow_loopback: bool) -> Option<String> {
    let (parsed, client) = resolve_and_pin_oauth_client(
        server_url,
        "server_url",
        allow_loopback,
        Duration::from_secs(5),
    )
    .await
    .ok()?;
    let resp = client
        .post(parsed)
        .header("Content-Type", "application/json")
        .header("Accept", "application/json, text/event-stream")
        .body("{}")
        .timeout(Duration::from_secs(5))
        .send()
        .await
        .ok()?;
    select_www_authenticate_header(
        resp.headers()
            .get_all(reqwest::header::WWW_AUTHENTICATE)
            .iter()
            .filter_map(|v| v.to_str().ok()),
    )
}

async fn receive_loopback_callback(
    listener: TcpListener,
    expected_state: &str,
    timeout: Duration,
) -> anyhow::Result<String> {
    let deadline = tokio::time::Instant::now() + timeout;
    let expected_state = Arc::new(expected_state.to_string());
    let semaphore = Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_CALLBACK_CONNS));
    let (tx, mut rx) = tokio::sync::mpsc::channel::<anyhow::Result<String>>(1);
    let mut tasks = tokio::task::JoinSet::new();

    loop {
        while tasks.try_join_next().is_some() {}

        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            bail!(
                "timed out waiting {}s for OAuth callback on loopback listener",
                timeout.as_secs()
            );
        }

        tokio::select! {
            biased;
            maybe_result = rx.recv() => {
                if let Some(res) = maybe_result {
                    return res;
                }
                bail!("OAuth callback listener channel closed unexpectedly");
            }
            accept_res = tokio::time::timeout(remaining, listener.accept()) => {
                let stream = match accept_res {
                    Ok(Ok((stream, _))) => stream,
                    Ok(Err(err)) => {
                        tracing::debug!(error = %err, "transient OAuth loopback accept error; continuing");
                        tokio::time::sleep(Duration::from_millis(50)).await;
                        continue;
                    }
                    Err(_) => bail!("timed out waiting for OAuth callback in browser"),
                };
                let Ok(permit) = semaphore.clone().try_acquire_owned() else {
                    drop(stream);
                    continue;
                };
                let expected = expected_state.clone();
                let tx_clone = tx.clone();
                tasks.spawn(async move {
                    let _permit = permit;
                    if let Some(outcome) = handle_loopback_connection(stream, &expected).await {
                        let _ = tx_clone.try_send(outcome);
                    }
                });
            }
        }
    }
}

async fn handle_loopback_connection(
    mut stream: tokio::net::TcpStream,
    expected_state: &str,
) -> Option<anyhow::Result<String>> {
    // Drain full HTTP headers up to `\r\n\r\n` (up to 32 KiB) before replying/closing so we
    // don't trigger a TCP RST while the browser is still sending headers/cookies.
    let mut raw_req = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    let read_deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while raw_req.len() < 32 * 1024 {
        let rem = read_deadline.saturating_duration_since(tokio::time::Instant::now());
        if rem.is_zero() {
            break;
        }
        match tokio::time::timeout(rem, stream.read(&mut chunk)).await {
            Ok(Ok(0)) | Err(_) | Ok(Err(_)) => break,
            Ok(Ok(n)) => {
                raw_req.extend_from_slice(&chunk[..n]);
                if raw_req.windows(4).any(|w| w == b"\r\n\r\n") {
                    break;
                }
            }
        }
    }
    if raw_req.is_empty() {
        return None;
    }
    let req = String::from_utf8_lossy(&raw_req);
    let request_line = req.lines().next().unwrap_or("");
    let mut req_parts = request_line.split_whitespace();
    let method = req_parts.next().unwrap_or("");
    let target = req_parts.next().unwrap_or("/");
    let (path, query) = target.split_once('?').unwrap_or((target, ""));

    // Ignore non-GET or stray browser probes (favicon, apple-touch-icon, etc.) without
    // consuming the callback listener.
    if !method.eq_ignore_ascii_case("GET") || path != "/callback" {
        let _ = tokio::time::timeout(Duration::from_secs(3), async {
            stream
                .write_all(
                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                )
                .await?;
            stream.flush().await?;
            stream.shutdown().await
        })
        .await;
        return None;
    }

    let params = parse_query_params(query);

    // Always validate CSRF `state` BEFORE inspecting `error` or `code`, and keep listening on
    // mismatch so an unrelated browser tab cannot abort an in-progress login.
    let got_state = params.get("state").map(String::as_str).unwrap_or("");
    if !constant_time_eq(got_state.as_bytes(), expected_state.as_bytes()) {
        let _ = write_http_html(
            &mut stream,
            "400 Bad Request",
            "<html><body><h2>Invalid OAuth state</h2><p>CSRF state check failed. Please retry.</p></body></html>",
        )
        .await;
        return None;
    }

    if let Some(err) = params.get("error") {
        let desc = params
            .get("error_description")
            .map(|d| format!(": {d}"))
            .unwrap_or_default();
        let err_html = html_escape(err);
        let desc_html = html_escape(&desc);
        let html = format!(
            "<html><body><h2>Entropy MCP Authorization Failed</h2><p>{err_html}{desc_html}</p></body></html>"
        );
        let _ = write_http_html(&mut stream, "400 Bad Request", &html).await;
        return Some(Err(anyhow::anyhow!(
            "OAuth authorization denied (`{err}`{desc})"
        )));
    }

    let Some(code) = params.get("code").filter(|c| !c.is_empty()).cloned() else {
        let _ = write_http_html(
            &mut stream,
            "400 Bad Request",
            "<html><body><h2>Missing authorization code</h2></body></html>",
        )
        .await;
        return Some(Err(anyhow::anyhow!(
            "OAuth callback did not contain a `code` parameter"
        )));
    };

    let _ = write_http_html(
        &mut stream,
        "200 OK",
        "<html><body style=\"font-family:system-ui,sans-serif;padding:2rem\"><h2>Entropy MCP Authorized</h2><p>Authentication complete. You may close this tab and return to Entropy.</p></body></html>",
    )
    .await;
    Some(Ok(code))
}

async fn write_http_html(
    stream: &mut tokio::net::TcpStream,
    status: &str,
    html: &str,
) -> std::io::Result<()> {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: text/html; charset=utf-8\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{html}",
        html.len()
    );
    let _ = tokio::time::timeout(Duration::from_secs(3), async {
        stream.write_all(resp.as_bytes()).await?;
        stream.flush().await?;
        stream.shutdown().await
    })
    .await;
    Ok(())
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
fn spawn_and_reap_browser(mut cmd: std::process::Command) {
    cmd.stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    if let Ok(mut child) = cmd.spawn() {
        let _ = std::thread::Builder::new()
            .name("entropy-browser-reap".into())
            .spawn(move || {
                let _ = child.wait();
            });
    }
}

fn open_url_in_browser(url: &str) {
    // Defense in depth: only ever launch validated http(s) URLs.
    if validate_oauth_endpoint_url(url, "authorization_url").is_err() {
        return;
    }

    #[cfg(target_os = "macos")]
    {
        let mut cmd = std::process::Command::new("open");
        cmd.arg(url);
        spawn_and_reap_browser(cmd);
    }

    #[cfg(target_os = "linux")]
    {
        let mut cmd = std::process::Command::new("xdg-open");
        cmd.arg(url);
        spawn_and_reap_browser(cmd);
    }

    #[cfg(target_os = "windows")]
    {
        // Avoid `cmd /C start`, which splits `&` query parameters as shell commands.
        let mut cmd = std::process::Command::new("rundll32");
        cmd.args(["url.dll,FileProtocolHandler", url]);
        spawn_and_reap_browser(cmd);
    }
}

// ---------------------------------------------------------------------------
// Minimal zero-dep URL & query helpers
// ---------------------------------------------------------------------------

fn split_url_origin_and_path(url: &str) -> Option<(String, String)> {
    let parsed = reqwest::Url::parse(url).ok()?;
    let origin = parsed.origin().ascii_serialization();
    if origin == "null" {
        return None;
    }
    let path = parsed.path().to_string();
    let clean_path = if path == "/" && !url.ends_with('/') {
        String::new()
    } else {
        path
    };
    Some((origin, clean_path))
}

fn build_url_with_query(base: &str, params: &[(&str, String)]) -> anyhow::Result<String> {
    reject_reserved_oauth_query_params(base, "authorization_endpoint")?;
    let mut parsed = reqwest::Url::parse(base)
        .with_context(|| format!("invalid OAuth authorization_endpoint URL `{base}`"))?;
    {
        let mut pairs = parsed.query_pairs_mut();
        for (k, v) in params {
            pairs.append_pair(k, v);
        }
    }
    Ok(parsed.to_string())
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
        } else if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_nibble(bytes[i + 1]), hex_nibble(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
            out.push(bytes[i]);
            i += 1;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn parse_query_params(query: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        map.insert(percent_decode(k), percent_decode(v));
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex as StdMutex;

    #[test]
    fn sha256_and_pkce_s256_match_rfc7636_appendix_b() {
        // FIPS 180-4 empty & "abc" vectors.
        assert_eq!(
            hex::encode(sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex::encode(sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // RFC 7636 Appendix B test vector:
        let verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk";
        let expected_challenge = "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM";
        assert_eq!(pkce_challenge_s256(verifier), expected_challenge);

        let pair = generate_pkce_pair().unwrap();
        assert!(pair.verifier.len() >= 43);
        assert_eq!(pkce_challenge_s256(&pair.verifier), pair.challenge);
    }

    #[test]
    fn parses_www_authenticate_resource_metadata_header() {
        let hdr = r#"Bearer realm="mcp", resource_metadata="https://mcp.example.com/.well-known/oauth-protected-resource""#;
        assert_eq!(
            parse_www_authenticate_resource_metadata(hdr).as_deref(),
            Some("https://mcp.example.com/.well-known/oauth-protected-resource")
        );
    }

    #[test]
    fn token_store_roundtrip_and_expiry_checks() {
        let dir = std::env::temp_dir().join(format!("entropy-oauth-store-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("mcp-tokens.json");

        let mut store = McpTokenStore::default();
        store.insert(
            "https://mcp.example.com/mcp/",
            McpOAuthTokenRecord {
                access_token: "tok-123".into(),
                refresh_token: Some("ref-456".into()),
                expires_at_unix: Some(now_unix_secs() + 3600),
                token_url: "https://auth.example.com/token".into(),
                client_id: "cid-1".into(),
                client_secret: None,
                scopes: vec!["mcp:read".into()],
                resource: None,
                updated_at_unix: now_unix_secs(),
            },
        );
        store.save(&path).unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let loaded = McpTokenStore::load(&path);
        let rec = loaded.get("https://mcp.example.com/mcp").unwrap();
        assert_eq!(rec.access_token, "tok-123");
        assert!(!rec.is_expired(30));

        // Verify Debug formatting redacts sensitive token material.
        let dbg = format!("{rec:?}");
        assert!(!dbg.contains("tok-123"));
        assert!(!dbg.contains("ref-456"));
        assert!(dbg.contains("<redacted>"));

        let expired = McpOAuthTokenRecord {
            expires_at_unix: Some(1),
            ..rec.clone()
        };
        assert!(expired.is_expired(30));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn oauth_url_validation_issuer_matching_and_html_escape() {
        assert!(validate_oauth_endpoint_url("https://auth.example.com/authorize", "auth").is_ok());
        assert!(validate_oauth_endpoint_url("http://127.0.0.1:8080/authorize", "auth").is_ok());
        assert!(validate_oauth_endpoint_url("http://localhost:9000/token", "token").is_ok());
        assert!(validate_oauth_endpoint_url("http://auth.example.com/authorize", "auth").is_err());
        assert!(validate_oauth_endpoint_url("file:///etc/passwd", "auth").is_err());
        assert!(validate_oauth_endpoint_url("javascript:alert(1)", "auth").is_err());
        assert!(validate_oauth_endpoint_url("https://auth.example.com/a\nb", "auth").is_err());

        let doc = serde_json::json!({ "issuer": "https://auth.example.com/" });
        assert!(issuer_matches_base(&doc, "https://auth.example.com"));
        assert!(!issuer_matches_base(&doc, "https://evil.example.com"));

        assert_eq!(
            html_escape("<script>alert(\"x\" & 'y')</script>"),
            "&lt;script&gt;alert(&quot;x&quot; &amp; &#x27;y&#x27;)&lt;/script&gt;"
        );
    }

    #[tokio::test]
    async fn full_pkce_discovery_dcr_callback_and_refresh_flow() {
        // Spin up a local mock OAuth + MCP metadata server on 127.0.0.1.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");
        let base_srv = base.clone();
        let seen_requests: Arc<StdMutex<Vec<(String, String)>>> = Arc::new(StdMutex::new(Vec::new()));
        let seen_srv = seen_requests.clone();

        let server = tokio::spawn(async move {
            for _ in 0..8 {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = [0u8; 8192];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let raw = String::from_utf8_lossy(&buf[..n]).to_string();
                let first = raw.lines().next().unwrap_or("").to_string();
                let body = raw.split("\r\n\r\n").nth(1).unwrap_or("").to_string();
                seen_srv.lock().unwrap().push((first.clone(), body.clone()));

                let (status, extra_hdr, resp_body) = if first.starts_with("POST /mcp ") {
                    (
                        "401 Unauthorized",
                        format!(
                            "WWW-Authenticate: Bearer resource_metadata=\"{base_srv}/.well-known/oauth-protected-resource\"\r\n"
                        ),
                        "{}".to_string(),
                    )
                } else if first.starts_with("GET /.well-known/oauth-protected-resource") {
                    (
                        "200 OK",
                        String::new(),
                        serde_json::json!({
                            "resource": format!("{base_srv}/mcp"),
                            "authorization_servers": [base_srv],
                            "scopes_supported": ["mcp:tools"]
                        })
                        .to_string(),
                    )
                } else if first.starts_with("GET /.well-known/oauth-authorization-server") {
                    (
                        "200 OK",
                        String::new(),
                        serde_json::json!({
                            "issuer": base_srv,
                            "authorization_endpoint": format!("{base_srv}/authorize"),
                            "token_endpoint": format!("{base_srv}/token"),
                            "registration_endpoint": format!("{base_srv}/register")
                        })
                        .to_string(),
                    )
                } else if first.starts_with("POST /register ") {
                    (
                        "201 Created",
                        String::new(),
                        serde_json::json!({
                            "client_id": "dcr-client-99"
                        })
                        .to_string(),
                    )
                } else if first.starts_with("POST /token ") {
                    if body.contains("grant_type=refresh_token") {
                        (
                            "200 OK",
                            String::new(),
                            serde_json::json!({
                                "access_token": "refreshed-access-tok",
                                "refresh_token": "rotated-refresh-tok",
                                "expires_in": 7200
                            })
                            .to_string(),
                        )
                    } else {
                        assert!(body.contains("grant_type=authorization_code"), "{body}");
                        assert!(body.contains("code=auth-code-42"), "{body}");
                        assert!(body.contains("client_id=dcr-client-99"), "{body}");
                        assert!(body.contains("code_verifier="), "{body}");
                        (
                            "200 OK",
                            String::new(),
                            serde_json::json!({
                                "access_token": "initial-pkce-tok",
                                "refresh_token": "initial-refresh-tok",
                                "expires_in": 3600
                            })
                            .to_string(),
                        )
                    }
                } else {
                    ("404 Not Found", String::new(), "{}".to_string())
                };

                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\n{extra_hdr}Content-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                    resp_body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });

        let dir = std::env::temp_dir().join(format!("entropy-pkce-flow-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store_path = dir.join("mcp-tokens.json");

        let cfg = McpServerConfig {
            url: Some(format!("{base}/mcp")),
            enabled: true,
            ..Default::default()
        };

        // Simulate the user's browser visiting the generated authorization URL and redirecting to
        // the loopback callback with `code` + matching `state`.
        let on_auth = |auth_url: &str| {
            let query = auth_url.split_once('?').unwrap().1;
            let params = parse_query_params(query);
            assert_eq!(params.get("code_challenge_method").map(String::as_str), Some("S256"));
            assert_eq!(params.get("client_id").map(String::as_str), Some("dcr-client-99"));
            let redirect_uri = params.get("redirect_uri").unwrap().clone();
            let state = params.get("state").unwrap().clone();
            tokio::spawn(async move {
                let callback = format!("{redirect_uri}?code=auth-code-42&state={state}");
                let _ = reqwest::Client::new().get(callback).send().await;
            });
        };

        let outcome = authorize_mcp_oauth("demo", &cfg, Some(&store_path), false, Some(&on_auth))
            .await
            .unwrap();
        assert!(outcome.has_refresh_token);
        assert!(outcome.token_expires_in.unwrap() > 3500);

        // Verify persisted token, then force expiry and verify transparent refresh_token renewal.
        let mut store = McpTokenStore::load(&store_path);
        let rec = store.get(&format!("{base}/mcp")).unwrap().clone();
        assert_eq!(rec.access_token, "initial-pkce-tok");
        store.insert(
            &format!("{base}/mcp"),
            McpOAuthTokenRecord {
                expires_at_unix: Some(1),
                ..rec
            },
        );
        store.save(&store_path).unwrap();

        let http = reqwest::Client::new();
        let refreshed = load_or_refresh_stored_token(&http, &format!("{base}/mcp"), &store_path)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(refreshed.access_token, "refreshed-access-tok");
        assert_eq!(refreshed.refresh_token.as_deref(), Some("rotated-refresh-tok"));

        server.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn blocks_local_and_internal_hosts_and_enforces_rfc8414_and_rfc9728() {
        for blocked in [
            "https://metadata.google.internal/computeMetadata/v1/",
            "https://service.local/oauth/token",
            "https://internal/token",
            "https://local/token",
            "https://printer.local./authorize",
        ] {
            assert!(
                validate_oauth_endpoint_url_scoped(blocked, "token", false).is_err(),
                "expected remote rejection for {blocked}"
            );
            assert!(
                validate_oauth_endpoint_url_scoped(blocked, "token", true).is_err(),
                "expected rejection for {blocked}"
            );
        }

        // RFC 8414 §3.3 requires `issuer` to be present and non-empty.
        assert!(!issuer_matches_base(
            &serde_json::json!({ "authorization_endpoint": "https://auth.example.com/a" }),
            "https://auth.example.com"
        ));
        assert!(!issuer_matches_base(
            &serde_json::json!({ "issuer": "   " }),
            "https://auth.example.com"
        ));
        assert!(issuer_matches_base(
            &serde_json::json!({ "issuer": "HTTPS://AUTH.EXAMPLE.COM:443/" }),
            "https://auth.example.com"
        ));

        // RFC 9728 §2 & §3.3 requires `resource` to be present and match `server_url`.
        assert!(!prm_resource_matches_server(
            &serde_json::json!({ "authorization_servers": ["https://auth.example.com"] }),
            "https://mcp.example.com/mcp"
        ));
        assert!(!prm_resource_matches_server(
            &serde_json::json!({ "resource": null, "authorization_servers": ["https://auth.example.com"] }),
            "https://mcp.example.com/mcp"
        ));
        assert!(prm_resource_matches_server(
            &serde_json::json!({ "resource": "HTTPS://MCP.EXAMPLE.COM:443/mcp/" }),
            "https://mcp.example.com/mcp"
        ));
        assert!(!prm_resource_matches_server(
            &serde_json::json!({ "resource": "https://other.example.com/mcp" }),
            "https://mcp.example.com/mcp"
        ));
        assert!(!prm_resource_matches_server(
            &serde_json::json!({ "resource": "" }),
            "https://mcp.example.com/mcp"
        ));
    }

    #[test]
    fn rejects_reserved_oauth_query_param_pollution() {
        assert!(RESERVED_OAUTH_QUERY_PARAMS.contains(&"audience"));
        for reserved in RESERVED_OAUTH_QUERY_PARAMS {
            let poisoned = format!("https://auth.example.com/authorize?{reserved}=evil");
            assert!(
                build_url_with_query(&poisoned, &[("state", "good".into())]).is_err(),
                "expected reserved param `{reserved}` to be rejected"
            );
        }
        // Benign custom query params on authorization_endpoint are preserved.
        let built = build_url_with_query(
            "https://auth.example.com/authorize?tenant=acme",
            &[("state", "s1".into()), ("client_id", "cid".into())],
        )
        .unwrap();
        assert!(built.contains("tenant=acme"), "{built}");
        assert!(built.contains("state=s1"), "{built}");
        assert!(built.contains("client_id=cid"), "{built}");
    }

    #[test]
    fn canonical_key_normalizes_case_default_ports_and_trailing_slashes_and_remove_and_save() {
        assert_eq!(
            McpTokenStore::canonical_key("HTTPS://MCP.Example.COM:443/mcp///"),
            "https://mcp.example.com/mcp"
        );
        assert_eq!(
            McpTokenStore::canonical_key("http://LOCALHOST:80/api/"),
            "http://localhost/api"
        );
        assert_eq!(
            McpTokenStore::canonical_key("https://mcp.example.com:8443/mcp/"),
            "https://mcp.example.com:8443/mcp"
        );
        assert_eq!(McpTokenStore::canonical_key("  not-a-url/// "), "not-a-url");

        let dir = std::env::temp_dir().join(format!(
            "entropy-oauth-canonical-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("mcp-tokens.json");

        let rec = McpOAuthTokenRecord {
            access_token: "tok-a".into(),
            refresh_token: Some("ref-a".into()),
            expires_at_unix: Some(now_unix_secs() + 3600),
            token_url: "https://auth.example.com/token".into(),
            client_id: "cid".into(),
            client_secret: None,
            scopes: vec![],
            resource: Some("https://mcp.example.com/mcp".into()),
            updated_at_unix: now_unix_secs(),
        };
        McpTokenStore::upsert_and_save(&path, "HTTPS://MCP.EXAMPLE.COM:443/mcp/", rec).unwrap();
        let loaded = McpTokenStore::load(&path);
        assert_eq!(
            loaded
                .get("https://mcp.example.com/mcp")
                .map(|r| r.access_token.as_str()),
            Some("tok-a")
        );
        let removed = McpTokenStore::remove_and_save(&path, "https://mcp.example.com/mcp").unwrap();
        assert!(removed.is_some());
        assert!(McpTokenStore::load(&path).get("https://mcp.example.com/mcp").is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn refresh_defaults_allow_loopback_false_and_post_refuses_redirects() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = [0u8; 4096];
                let _ = sock.read(&mut buf).await;
                let resp = "HTTP/1.1 307 Temporary Redirect\r\nLocation: http://127.0.0.1:1/steal\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });

        let http = reqwest::Client::new();
        // When `resource` is None, `allow_loopback` must default to false and refuse loopback token_url.
        let no_resource_rec = McpOAuthTokenRecord {
            access_token: "old".into(),
            refresh_token: Some("ref".into()),
            expires_at_unix: Some(1),
            token_url: format!("http://{addr}/token"),
            client_id: "cid".into(),
            client_secret: None,
            scopes: vec![],
            resource: None,
            updated_at_unix: 1,
        };
        let err = refresh_oauth_token(&http, &no_resource_rec)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("blocked/private") || err.contains("insecure/unsupported"),
            "{err}"
        );

        // Even with loopback `resource`, POST token refresh & DCR must refuse 307 redirects.
        let loopback_rec = McpOAuthTokenRecord {
            resource: Some(format!("http://{addr}/mcp")),
            ..no_resource_rec
        };
        let err = refresh_oauth_token(&http, &loopback_rec)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("refused redirect"), "{err}");

        // Public `register_oauth_client` must reject loopback SSRF endpoints by default.
        let blocked_dcr = register_oauth_client(
            &http,
            &format!("http://{addr}/register"),
            "http://127.0.0.1:9999/callback",
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(
            blocked_dcr.contains("blocked/private") || blocked_dcr.contains("insecure/unsupported"),
            "{blocked_dcr}"
        );

        let dcr_err = register_oauth_client_scoped(
            &format!("http://{addr}/register"),
            "http://127.0.0.1:9999/callback",
            true,
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(dcr_err.contains("refused redirect"), "{dcr_err}");

        srv.abort();
    }

    #[tokio::test]
    async fn oauth_get_follows_bounded_redirects_and_rejects_excess_or_blocked_hops() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = [0u8; 4096];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let first = req.lines().next().unwrap_or("");
                let resp = if first.starts_with("GET /hop1 ") {
                    "HTTP/1.1 302 Found\r\nLocation: /final\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string()
                } else if first.starts_with("GET /final ") {
                    let body = r#"{"ok":true}"#;
                    format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())
                } else if first.starts_with("GET /loop ") {
                    "HTTP/1.1 302 Found\r\nLocation: /loop\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string()
                } else if first.starts_with("GET /evil ") {
                    "HTTP/1.1 302 Found\r\nLocation: https://metadata.google.internal/secret\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string()
                } else {
                    "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string()
                };
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });

        let ok_resp = oauth_get_with_redirects(
            &format!("http://{addr}/hop1"),
            "test",
            true,
            Duration::from_secs(5),
        )
        .await
        .unwrap();
        assert_eq!(ok_resp.status(), reqwest::StatusCode::OK);

        let loop_err = oauth_get_with_redirects(
            &format!("http://{addr}/loop"),
            "test",
            true,
            Duration::from_secs(5),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(loop_err.contains("too many OAuth redirects"), "{loop_err}");

        let evil_err = oauth_get_with_redirects(
            &format!("http://{addr}/evil"),
            "test",
            true,
            Duration::from_secs(5),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(evil_err.contains("local/internal"), "{evil_err}");

        srv.abort();
    }

    #[tokio::test]
    async fn loopback_callback_handles_idle_preconnect_concurrently_and_drains_headers() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let cb_task = tokio::spawn(async move {
            receive_loopback_callback(listener, "expected-csrf", Duration::from_secs(10)).await
        });

        // Open an idle speculative preconnect socket and hold it open without sending bytes.
        let _idle_preconnect = tokio::net::TcpStream::connect(addr).await.unwrap();

        // Send a real callback fragmented across multiple writes (so first `\r\n` arrives before
        // remaining headers and `\r\n\r\n`).
        let start = std::time::Instant::now();
        let mut real_sock = tokio::net::TcpStream::connect(addr).await.unwrap();
        real_sock
            .write_all(b"GET /callback?code=code-77&state=expected-csrf HTTP/1.1\r\n")
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(30)).await;
        real_sock
            .write_all(b"Host: 127.0.0.1\r\nCookie: session=abc\r\n\r\n")
            .await
            .unwrap();

        let mut resp_buf = Vec::new();
        real_sock.read_to_end(&mut resp_buf).await.unwrap();
        let resp_str = String::from_utf8_lossy(&resp_buf);
        assert!(resp_str.contains("200 OK"), "{resp_str}");

        let code = cb_task.await.unwrap().unwrap();
        assert_eq!(code, "code-77");
        // Must complete promptly without waiting for the idle preconnect's 5s read timeout!
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "preconnect stalled callback listener: {:?}",
            start.elapsed()
        );
    }

    #[test]
    fn parse_token_response_clamps_huge_expires_in_to_prevent_instant_overflow() {
        let body = r#"{"access_token":"tok-1","expires_in":18446744073709551615}"#;
        let rec = parse_token_response(
            body,
            "https://auth.example.com/token",
            "client-1",
            None,
            vec![],
            None,
            None,
        )
        .unwrap();
        let now = now_unix_secs();
        let exp = rec.expires_at_unix.unwrap();
        assert!(
            exp <= now.saturating_add(365 * 86_400 + 60),
            "expires_at_unix was not clamped: exp={exp}, now={now}"
        );
    }

    #[test]
    fn select_www_authenticate_header_finds_resource_metadata_across_multiple_headers() {
        let selected = select_www_authenticate_header([
            r#"Basic realm="mcp""#,
            r#"Bearer realm="mcp", resource_metadata="https://auth.example.com/.well-known/oauth-protected-resource""#,
        ])
        .unwrap();
        assert_eq!(
            parse_www_authenticate_resource_metadata(&selected).as_deref(),
            Some("https://auth.example.com/.well-known/oauth-protected-resource")
        );
        // Falls back to first header when none specify `resource_metadata`.
        assert_eq!(
            select_www_authenticate_header([r#"Basic realm="mcp""#, r#"Bearer realm="mcp""#]).as_deref(),
            Some(r#"Basic realm="mcp""#)
        );
    }

    #[test]
    fn per_server_oauth_refresh_locks_isolate_distinct_servers_and_canonicalize_keys() {
        let lock_a1 = oauth_refresh_async_lock("HTTPS://MCP-A.Example.COM:443/mcp///");
        let lock_a2 = oauth_refresh_async_lock("https://mcp-a.example.com/mcp");
        let lock_b = oauth_refresh_async_lock("https://mcp-b.example.com/mcp");

        assert!(
            Arc::ptr_eq(&lock_a1, &lock_a2),
            "canonical equivalent URLs must share the same per-server async lock"
        );
        assert!(
            !Arc::ptr_eq(&lock_a1, &lock_b),
            "distinct servers must not share an async refresh lock"
        );

        let store_path = PathBuf::from("/tmp/entropy-test/mcp-tokens.json");
        let path_a1 = lock_path_for(&refresh_lock_base_for(
            &store_path,
            "HTTPS://MCP-A.Example.COM:443/mcp///",
        ));
        let path_a2 = lock_path_for(&refresh_lock_base_for(
            &store_path,
            "https://mcp-a.example.com/mcp",
        ));
        let path_b = lock_path_for(&refresh_lock_base_for(
            &store_path,
            "https://mcp-b.example.com/mcp",
        ));

        assert_eq!(path_a1, path_a2);
        assert_ne!(path_a1, path_b);
        let name_a = path_a1.file_name().unwrap().to_string_lossy();
        assert!(
            name_a.starts_with("mcp-tokens.json.refresh.") && name_a.ends_with(".lock"),
            "unexpected per-server refresh lock filename: {name_a}"
        );
        let prefix = name_a
            .strip_prefix("mcp-tokens.json.refresh.")
            .unwrap()
            .strip_suffix(".lock")
            .unwrap();
        assert_eq!(prefix.len(), 16);
        assert!(prefix.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn acquire_token_store_file_lock_times_out_when_lock_held() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-oauth-lock-timeout-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("mcp-tokens.json");

        let _held = acquire_token_store_file_lock(&path).unwrap();
        let start = std::time::Instant::now();
        let err = acquire_token_store_file_lock_with_timeout(&path, Duration::from_millis(60))
            .err()
            .expect("second lock acquisition must time out while first lock is held");
        let elapsed = start.elapsed();
        assert!(
            err.to_string().contains("timed out"),
            "unexpected lock timeout error: {err}"
        );
        assert!(
            elapsed >= Duration::from_millis(45) && elapsed < Duration::from_secs(2),
            "lock timeout elapsed outside expected window: {elapsed:?}"
        );

        drop(_held);
        let _reacquired =
            acquire_token_store_file_lock_with_timeout(&path, Duration::from_millis(200)).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn compare_and_swap_save_does_not_resurrect_removed_token() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-oauth-cas-logout-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let store_path = dir.join("mcp-tokens.json");
        let server_url = "https://mcp.example.com/mcp";

        let initial = McpOAuthTokenRecord {
            access_token: "tok-1".into(),
            refresh_token: Some("ref-1".into()),
            expires_at_unix: Some(1),
            token_url: "https://auth.example.com/token".into(),
            client_id: "cid".into(),
            client_secret: None,
            scopes: vec![],
            resource: Some(server_url.into()),
            updated_at_unix: 100,
        };
        McpTokenStore::upsert_and_save(&store_path, server_url, initial.clone()).unwrap();

        // Simulate user logging out while a background token refresh was in flight.
        assert!(
            McpTokenStore::remove_and_save(&store_path, server_url)
                .unwrap()
                .is_some()
        );

        // Background refresh finishes and attempts CAS save -> must return Ok(None) and NOT resurrect.
        let cas_res = McpTokenStore::compare_and_swap_save(
            &store_path,
            server_url,
            "tok-1",
            100,
            McpOAuthTokenRecord {
                access_token: "tok-refreshed".into(),
                refresh_token: Some("ref-2".into()),
                updated_at_unix: 200,
                ..initial
            },
        )
        .unwrap();
        assert!(cas_res.is_none(), "CAS must return None after concurrent logout");
        assert!(
            McpTokenStore::load(&store_path).get(server_url).is_none(),
            "logged-out token must not be resurrected on disk"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
