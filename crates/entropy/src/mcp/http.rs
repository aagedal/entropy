use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use futures_util::StreamExt as _;
use serde_json::{Value, json};
use tokio::sync::Mutex;

use crate::config::{McpOAuthConfig, McpServerConfig};
use crate::tools::{OutputCallback, clip};

use super::oauth::{self, McpTokenStore};
use super::stdio::format_mcp_progress_notification;
use super::{
    MCP_MAX_RESPONSE_BYTES, MCP_PROTOCOL_VERSION, MCP_REQUEST_TIMEOUT,
    MCP_STATELESS_PROTOCOL_VERSION, MCP_TOOL_CALL_TIMEOUT, McpTransportClient, OAUTH_EXPIRY_SKEW,
    ServerCapabilities,
};

// ---------------------------------------------------------------------------
// Streamable HTTP MCP client (MCP 2025-03-26 JSON-RPC over HTTP + SSE)
// ---------------------------------------------------------------------------

struct CachedOAuthToken {
    access_token: String,
    expires_at: Instant,
}

pub(super) fn validate_mcp_http_url(raw: &str) -> anyhow::Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.chars().any(char::is_control) {
        bail!("invalid Streamable HTTP MCP server URL");
    }
    let parsed = reqwest::Url::parse(trimmed)
        .with_context(|| format!("invalid Streamable HTTP MCP server URL `{trimmed}`"))?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        bail!("refused Streamable HTTP MCP server URL containing userinfo credentials");
    }
    let host = parsed
        .host_str()
        .ok_or_else(|| anyhow::anyhow!("Streamable HTTP MCP server URL missing host"))?;
    match parsed.scheme() {
        "https" => {}
        "http" if oauth::url_is_loopback(parsed.as_str()) => {}
        other => {
            bail!(
                "refused insecure/unsupported Streamable HTTP MCP server URL scheme `{other}` for host `{host}` (must use `https://`, or `http://` on loopback)"
            );
        }
    }
    Ok(parsed.to_string())
}

/// Shared redirect-disabled HTTP client reused across all Streamable HTTP MCP servers so TLS
/// root certificates and connection pools are initialized once.
fn shared_mcp_http_client() -> anyhow::Result<reqwest::Client> {
    static CLIENT: std::sync::OnceLock<Result<reqwest::Client, String>> =
        std::sync::OnceLock::new();
    match CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .timeout(MCP_REQUEST_TIMEOUT)
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|e| e.to_string())
    }) {
        Ok(c) => Ok(c.clone()),
        Err(e) => bail!("building Streamable HTTP MCP client: {e}"),
    }
}

/// TTL for caching negative PKCE token lookups so unauthenticated or static-header HTTP MCP
/// servers do not lock and re-parse `mcp-tokens.json` from disk on every JSON-RPC POST.
const NEGATIVE_OAUTH_CACHE_TTL: Duration = Duration::from_secs(5);

enum CachedOAuthState {
    Unchecked,
    Absent(Instant),
    Present(CachedOAuthToken),
}

pub(super) struct HttpMcpClient {
    name: String,
    url: String,
    cfg: McpServerConfig,
    /// Pre-parsed custom HTTP headers from `[mcp.<name>].headers`, applied before protocol and
    /// auth headers so custom entries can never clobber negotiated sessions or refreshed OAuth tokens.
    custom_headers: reqwest::header::HeaderMap,
    /// Redirect-disabled HTTP client for JSON-RPC POSTs so custom headers, `Mcp-Session-Id`,
    /// bearer tokens, and POST bodies are never forwarded across origins on redirects.
    http: reqwest::Client,
    session_id: Mutex<Option<String>>,
    reinit_lock: Mutex<()>,
    oauth_token: Mutex<CachedOAuthState>,
    pkce_refresh_available: Mutex<Option<bool>>,
    token_store_path: Option<PathBuf>,
    capabilities: Mutex<ServerCapabilities>,
    /// Active MCP protocol revision (`"2025-03-26"` stateful or `"2026-07-28"` stateless).
    protocol_version: Mutex<String>,
    has_explicit_protocol: bool,
    stateless: AtomicBool,
    needs_reinit: AtomicBool,
    next_id: AtomicU64,
}

pub(super) fn is_valid_protocol_version(v: &str) -> bool {
    !v.is_empty()
        && v.len() <= 64
        && v.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

impl HttpMcpClient {
    pub(super) async fn connect(name: &str, cfg: McpServerConfig) -> anyhow::Result<Self> {
        Self::connect_inner(name, cfg, None).await
    }

    #[cfg(test)]
    pub(super) async fn connect_with_token_store(
        name: &str,
        cfg: McpServerConfig,
        token_store_path: PathBuf,
    ) -> anyhow::Result<Self> {
        Self::connect_inner(name, cfg, Some(token_store_path)).await
    }

    async fn connect_inner(
        name: &str,
        cfg: McpServerConfig,
        token_store_path: Option<PathBuf>,
    ) -> anyhow::Result<Self> {
        let raw_url = cfg
            .url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .context("Streamable HTTP MCP server missing `url`")?;
        let url = validate_mcp_http_url(raw_url)?;
        let http = shared_mcp_http_client()?;
        let configured_proto = cfg
            .protocol
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(proto) = configured_proto
            && !is_valid_protocol_version(proto)
        {
            bail!("invalid MCP `protocol` value `{proto}` for server `{name}`");
        }
        let has_explicit_protocol = configured_proto.is_some();
        let is_stateless = configured_proto == Some(MCP_STATELESS_PROTOCOL_VERSION);
        let initial_proto = configured_proto
            .unwrap_or(MCP_PROTOCOL_VERSION)
            .to_string();
        let initial_caps = if is_stateless {
            // Stateless `2026-07-28` servers skip `initialize`; probe resources/prompts gracefully.
            ServerCapabilities {
                tools: true,
                resources: true,
                prompts: true,
            }
        } else {
            ServerCapabilities::default()
        };
        let mut custom_headers = reqwest::header::HeaderMap::new();
        for (k, v) in &cfg.headers {
            let trimmed_k = k.trim();
            if trimmed_k.is_empty()
                || crate::wire::is_reserved_transport_header(trimmed_k)
                || trimmed_k.eq_ignore_ascii_case("mcp-session-id")
                || trimmed_k.eq_ignore_ascii_case("mcp-protocol-version")
            {
                tracing::warn!(
                    server = %name,
                    header = %k,
                    "ignoring reserved or empty custom HTTP header in MCP server config"
                );
                continue;
            }
            match (
                reqwest::header::HeaderName::from_bytes(trimmed_k.as_bytes()),
                reqwest::header::HeaderValue::from_str(v),
            ) {
                (Ok(hname), Ok(mut hval)) => {
                    let lower = trimmed_k.to_ascii_lowercase();
                    if lower == "authorization"
                        || lower == "proxy-authorization"
                        || lower == "cookie"
                        || lower.contains("key")
                        || lower.contains("token")
                        || lower.contains("secret")
                        || lower.contains("auth")
                    {
                        hval.set_sensitive(true);
                    }
                    custom_headers.insert(hname, hval);
                }
                _ => {
                    tracing::warn!(
                        server = %name,
                        header = %k,
                        "ignoring invalid custom HTTP header in MCP server config"
                    );
                }
            }
        }
        let client = Self {
            name: name.to_string(),
            url,
            cfg,
            custom_headers,
            http,
            session_id: Mutex::new(None),
            reinit_lock: Mutex::new(()),
            oauth_token: Mutex::new(CachedOAuthState::Unchecked),
            pkce_refresh_available: Mutex::new(None),
            token_store_path,
            capabilities: Mutex::new(initial_caps),
            protocol_version: Mutex::new(initial_proto),
            has_explicit_protocol,
            stateless: AtomicBool::new(is_stateless),
            needs_reinit: AtomicBool::new(false),
            next_id: AtomicU64::new(1),
        };
        if !is_stateless {
            client.initialize().await?;
        }
        Ok(client)
    }

    pub(super) async fn protocol_version(&self) -> String {
        self.protocol_version.lock().await.clone()
    }

    async fn switch_to_stateless(&self) {
        self.stateless.store(true, Ordering::SeqCst);
        self.needs_reinit.store(false, Ordering::SeqCst);
        *self.protocol_version.lock().await = MCP_STATELESS_PROTOCOL_VERSION.to_string();
        *self.session_id.lock().await = None;
        *self.capabilities.lock().await = ServerCapabilities {
            tools: true,
            resources: true,
            prompts: true,
        };
    }

    pub(super) async fn capabilities(&self) -> ServerCapabilities {
        *self.capabilities.lock().await
    }

    fn resolved_token_store_path(&self) -> Option<PathBuf> {
        self.token_store_path
            .clone()
            .or_else(McpTokenStore::default_path)
    }

    pub(super) async fn can_refresh_auth(&self, sent_token: Option<&str>) -> bool {
        if self.cfg.resolved_bearer_token().is_some() {
            return false;
        }
        if let Some(oauth) = &self.cfg.oauth
            && !oauth.is_pkce()
        {
            return true;
        }
        if *self.pkce_refresh_available.lock().await == Some(true) {
            return true;
        }
        let Some(store_path) = self.resolved_token_store_path() else {
            return false;
        };
        let url = self.url.clone();
        let sent = sent_token.map(str::to_string);
        let (has_refresh, has_newer_disk_token) = tokio::task::spawn_blocking(move || {
            let store = McpTokenStore::load(&store_path);
            let Some(rec) = store.get(&url) else {
                return (false, false);
            };
            let has_refresh = rec.refresh_token.is_some();
            let has_newer = !rec.is_expired(OAUTH_EXPIRY_SKEW.as_secs())
                && sent.as_deref() != Some(rec.access_token.as_str());
            (has_refresh, has_newer)
        })
        .await
        .unwrap_or((false, false));
        if has_refresh {
            *self.pkce_refresh_available.lock().await = Some(true);
        }
        has_refresh || has_newer_disk_token
    }

    async fn resolve_auth_token(
        &self,
        force_refresh: bool,
        failed_token: Option<&str>,
    ) -> anyhow::Result<Option<String>> {
        if let Some(static_token) = self.cfg.resolved_bearer_token() {
            return Ok(Some(static_token));
        }

        // 1. Machine-to-machine OAuth 2.0 client_credentials flow.
        if let Some(oauth) = &self.cfg.oauth
            && !oauth.is_pkce()
        {
            let mut guard = self.oauth_token.lock().await;
            if let CachedOAuthState::Present(cached) = &*guard
                && Instant::now() < cached.expires_at
            {
                let already_refreshed =
                    force_refresh && failed_token.is_some_and(|ft| ft != cached.access_token);
                if !force_refresh || already_refreshed {
                    return Ok(Some(cached.access_token.clone()));
                }
            }
            let fetched =
                fetch_oauth_client_credentials(&self.name, &self.url, oauth).await?;
            let token = fetched.access_token.clone();
            *guard = CachedOAuthState::Present(fetched);
            return Ok(Some(token));
        }

        // 2. Interactive PKCE OAuth tokens persisted in `~/.config/entropy/mcp-tokens.json`
        //    (works both with explicit `[mcp.<name>.oauth]` and zero-config RFC 9728/8414/7591).
        let mut guard = self.oauth_token.lock().await;
        match &*guard {
            CachedOAuthState::Present(cached) if Instant::now() < cached.expires_at => {
                let already_refreshed =
                    force_refresh && failed_token.is_some_and(|ft| ft != cached.access_token);
                if !force_refresh || already_refreshed {
                    return Ok(Some(cached.access_token.clone()));
                }
            }
            CachedOAuthState::Absent(checked_at)
                if !force_refresh && checked_at.elapsed() < NEGATIVE_OAUTH_CACHE_TTL =>
            {
                return Ok(None);
            }
            _ => {}
        }

        let Some(store_path) = self.resolved_token_store_path() else {
            *self.pkce_refresh_available.lock().await = Some(false);
            *guard = CachedOAuthState::Absent(Instant::now());
            return Ok(None);
        };

        let record_opt = oauth::load_or_refresh_stored_token_with_options(
            &self.http,
            &self.url,
            &store_path,
            force_refresh && failed_token.is_some(),
            failed_token,
            OAUTH_EXPIRY_SKEW.as_secs(),
        )
        .await?;
        *self.pkce_refresh_available.lock().await = Some(
            record_opt
                .as_ref()
                .is_some_and(|rec| rec.refresh_token.is_some()),
        );

        let Some(record) = record_opt else {
            *guard = CachedOAuthState::Absent(Instant::now());
            return Ok(None);
        };
        let now_unix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        const MAX_OAUTH_TTL_SECS: u64 = 365 * 86_400;
        let ttl_secs = record
            .expires_at_unix
            .map(|exp| exp.saturating_sub(now_unix).saturating_sub(OAUTH_EXPIRY_SKEW.as_secs()))
            .unwrap_or(3_600)
            .clamp(1, MAX_OAUTH_TTL_SECS);
        let token = record.access_token;
        let expires_at = Instant::now()
            .checked_add(Duration::from_secs(ttl_secs))
            .unwrap_or_else(|| Instant::now() + Duration::from_secs(3_600));
        *guard = CachedOAuthState::Present(CachedOAuthToken {
            access_token: token.clone(),
            expires_at,
        });
        Ok(Some(token))
    }

    async fn initialize(&self) -> anyhow::Result<()> {
        let init_proto = self.protocol_version().await;
        let init_res = match self
            .post_jsonrpc("initialize", initialize_params(&init_proto), true, false, None)
            .await
        {
            Ok(v) => v,
            Err(HttpMcpError::StatelessFallback) => {
                tracing::debug!(
                    server = %self.name,
                    "MCP server rejected `initialize`; falling back to stateless {MCP_STATELESS_PROTOCOL_VERSION}"
                );
                self.switch_to_stateless().await;
                return Ok(());
            }
            Err(HttpMcpError::Unauthorized(failed_tok))
                if self.can_refresh_auth(failed_tok.as_deref()).await =>
            {
                match self
                    .post_jsonrpc(
                        "initialize",
                        initialize_params(&init_proto),
                        true,
                        true,
                        failed_tok.as_deref(),
                    )
                    .await
                {
                    Ok(v) => v,
                    Err(HttpMcpError::StatelessFallback) => {
                        tracing::debug!(
                            server = %self.name,
                            "MCP server rejected `initialize` after auth refresh; falling back to stateless {MCP_STATELESS_PROTOCOL_VERSION}"
                        );
                        self.switch_to_stateless().await;
                        return Ok(());
                    }
                    Err(err) => {
                        return Err(err.into_anyhow()).with_context(|| {
                            format!("initializing Streamable HTTP MCP server `{}`", self.name)
                        });
                    }
                }
            }
            Err(err) => {
                return Err(err.into_anyhow()).with_context(|| {
                    format!("initializing Streamable HTTP MCP server `{}`", self.name)
                });
            }
        };
        if let Some(negotiated) = init_res
            .get("protocolVersion")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| is_valid_protocol_version(s))
        {
            if negotiated == MCP_STATELESS_PROTOCOL_VERSION {
                self.switch_to_stateless().await;
                *self.capabilities.lock().await = ServerCapabilities::from_init_result(&init_res);
                return Ok(());
            }
            *self.protocol_version.lock().await = negotiated.to_string();
        }
        *self.capabilities.lock().await = ServerCapabilities::from_init_result(&init_res);
        self.needs_reinit.store(false, Ordering::SeqCst);
        // Notification — remote servers typically respond `202 Accepted` with empty body.
        let _ = self
            .post_notification("notifications/initialized", json!({}))
            .await;
        Ok(())
    }

    pub(super) async fn request_with_reinit(&self, method: &str, params: Value) -> anyhow::Result<Value> {
        self.request_with_reinit_and_progress(method, params, None)
            .await
    }

    pub(super) async fn request_with_reinit_and_progress(
        &self,
        method: &str,
        params: Value,
        on_progress: Option<&OutputCallback>,
    ) -> anyhow::Result<Value> {
        let mut refreshed_auth = false;
        let mut reinitialized = false;
        let mut force_refresh_next = false;
        let mut failed_token: Option<String> = None;
        loop {
            if !self.stateless.load(Ordering::SeqCst) && self.needs_reinit.load(Ordering::SeqCst) {
                let _reinit_guard = self.reinit_lock.lock().await;
                if !self.stateless.load(Ordering::SeqCst)
                    && self.needs_reinit.load(Ordering::SeqCst)
                {
                    self.initialize().await?;
                }
            }
            let force_refresh = std::mem::take(&mut force_refresh_next);
            let failed_tok = failed_token.take();
            match self
                .post_jsonrpc_with_progress(
                    method,
                    params.clone(),
                    false,
                    force_refresh,
                    failed_tok.as_deref(),
                    on_progress,
                )
                .await
            {
                Ok(v) => return Ok(v),
                Err(HttpMcpError::Unauthorized(tok))
                    if !refreshed_auth && self.can_refresh_auth(tok.as_deref()).await =>
                {
                    tracing::debug!(server = %self.name, "MCP HTTP 401; refreshing OAuth token");
                    refreshed_auth = true;
                    force_refresh_next = true;
                    failed_token = tok;
                }
                Err(HttpMcpError::SessionExpired(sent_sid))
                    if !reinitialized && !self.stateless.load(Ordering::SeqCst) =>
                {
                    tracing::debug!(server = %self.name, "MCP HTTP session expired (404); re-initializing");
                    reinitialized = true;
                    // Serialize re-init so concurrent 404s don't wipe a newly established session ID.
                    // Mark `needs_reinit` before clearing `session_id` so a transient `initialize()`
                    // failure recovers cleanly on the next request instead of wedging the client.
                    let _reinit_guard = self.reinit_lock.lock().await;
                    let current_sid = self.session_id.lock().await.clone();
                    if current_sid == sent_sid {
                        self.needs_reinit.store(true, Ordering::SeqCst);
                        self.initialize().await?;
                    }
                }
                Err(err) => return Err(err.into_anyhow()),
            }
        }
    }

    async fn build_post(
        &self,
        payload: &Value,
        include_session_id: bool,
        force_refresh_auth: bool,
        failed_token: Option<&str>,
    ) -> anyhow::Result<(reqwest::RequestBuilder, Option<String>, Option<String>)> {
        let proto = self.protocol_version.lock().await.clone();
        // Build a single `HeaderMap` seeded from `custom_headers` and use `.insert(...)` so
        // protocol, session, and auth headers replace any conflicting custom entries instead of
        // appending duplicate HTTP headers.
        let mut headers = self.custom_headers.clone();
        headers.insert(
            reqwest::header::CONTENT_TYPE,
            reqwest::header::HeaderValue::from_static("application/json"),
        );
        headers.insert(
            reqwest::header::ACCEPT,
            reqwest::header::HeaderValue::from_static("application/json, text/event-stream"),
        );
        if let Ok(proto_val) = reqwest::header::HeaderValue::from_str(&proto) {
            headers.insert(
                reqwest::header::HeaderName::from_static("mcp-protocol-version"),
                proto_val,
            );
        }
        let sid = if !include_session_id || self.stateless.load(Ordering::SeqCst) {
            None
        } else {
            self.session_id.lock().await.clone()
        };
        if let Some(ref sid_val) = sid
            && let Ok(hval) = reqwest::header::HeaderValue::from_str(sid_val)
        {
            headers.insert(
                reqwest::header::HeaderName::from_static("mcp-session-id"),
                hval,
            );
        } else {
            headers.remove("mcp-session-id");
        }
        let sent_token = self
            .resolve_auth_token(force_refresh_auth, failed_token)
            .await?;
        if let Some(ref token) = sent_token {
            let mut auth_val = reqwest::header::HeaderValue::from_str(&format!("Bearer {token}"))
                .map_err(|_| {
                    anyhow::anyhow!(
                        "MCP server `{}` resolved an invalid bearer/OAuth token for HTTP Authorization header",
                        self.name
                    )
                })?;
            auth_val.set_sensitive(true);
            headers.insert(reqwest::header::AUTHORIZATION, auth_val);
        }
        let req = self
            .http
            .post(&self.url)
            .timeout(if payload.get("method").and_then(Value::as_str) == Some("tools/call") {
                MCP_TOOL_CALL_TIMEOUT
            } else {
                MCP_REQUEST_TIMEOUT
            })
            .headers(headers)
            .json(payload);
        Ok((req, sid, sent_token))
    }

    async fn post_notification(&self, method: &str, params: Value) -> anyhow::Result<()> {
        let payload = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params
        });
        let (req, sent_sid, _) = self.build_post(&payload, true, false, None).await?;
        let resp = req.send().await?;
        if resp.status().is_success()
            && !self.stateless.load(Ordering::SeqCst)
            && let Some(sid) = extract_session_id(resp.headers())
        {
            let mut guard = self.session_id.lock().await;
            if *guard == sent_sid {
                *guard = Some(sid);
            }
        }
        Ok(())
    }

    async fn post_jsonrpc(
        &self,
        method: &str,
        params: Value,
        is_init: bool,
        force_refresh_auth: bool,
        failed_token: Option<&str>,
    ) -> Result<Value, HttpMcpError> {
        self.post_jsonrpc_with_progress(
            method,
            params,
            is_init,
            force_refresh_auth,
            failed_token,
            None,
        )
        .await
    }

    async fn post_jsonrpc_with_progress(
        &self,
        method: &str,
        params: Value,
        is_init: bool,
        force_refresh_auth: bool,
        failed_token: Option<&str>,
        on_progress: Option<&OutputCallback>,
    ) -> Result<Value, HttpMcpError> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let payload = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        });
        let (req, sent_sid, sent_token) = self
            .build_post(&payload, !is_init, force_refresh_auth, failed_token)
            .await
            .map_err(HttpMcpError::Other)?;
        let resp = req
            .send()
            .await
            .with_context(|| format!("reaching MCP server `{}` ({})", self.name, self.url))
            .map_err(HttpMcpError::Other)?;

        let resp_sid = if !self.stateless.load(Ordering::SeqCst) {
            extract_session_id(resp.headers())
        } else {
            None
        };

        let status = resp.status();
        if status == reqwest::StatusCode::UNAUTHORIZED {
            if !force_refresh_auth && self.can_refresh_auth(sent_token.as_deref()).await {
                return Err(HttpMcpError::Unauthorized(sent_token));
            }
            let www_auth = resp
                .headers()
                .get(reqwest::header::WWW_AUTHENTICATE)
                .and_then(|v| v.to_str().ok())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| format!(" ({s})"))
                .unwrap_or_default();
            return Err(HttpMcpError::Other(anyhow::anyhow!(
                "MCP server `{}` requires authentication (401 Unauthorized{www_auth}); run `entropy --mcp-auth {}` or `/mcp auth {}` (or set `bearer_token_env` / `[mcp.{}.oauth]`)",
                self.name,
                self.name,
                self.name,
                self.name
            )));
        }
        // Per MCP Streamable HTTP spec, HTTP 404 on a request sent with a session ID signals expiry.
        if !is_init
            && status == reqwest::StatusCode::NOT_FOUND
            && sent_sid.is_some()
        {
            return Err(HttpMcpError::SessionExpired(sent_sid));
        }
        if !status.is_success() {
            let bytes = read_bounded_http_body(resp, 64 * 1024)
                .await
                .unwrap_or_default();
            let text = String::from_utf8_lossy(&bytes);
            if is_init
                && !self.has_explicit_protocol
                && matches!(
                    status,
                    reqwest::StatusCode::BAD_REQUEST
                        | reqwest::StatusCode::METHOD_NOT_ALLOWED
                        | reqwest::StatusCode::NOT_IMPLEMENTED
                )
            {
                let lower = text.to_ascii_lowercase();
                let is_stateless_reject = lower.contains("stateless")
                    || lower.contains("2026-07-28")
                    || lower.contains("method not found")
                    || lower.contains("unknown method")
                    || lower.contains("unsupported method")
                    || lower.contains("does not support initialize")
                    || lower.contains("initialize is not supported")
                    || lower.contains("-32601")
                    || status == reqwest::StatusCode::NOT_IMPLEMENTED;
                if is_stateless_reject {
                    return Err(HttpMcpError::StatelessFallback);
                }
            }
            return Err(HttpMcpError::Other(anyhow::anyhow!(
                "MCP server `{}` returned {status}: {}",
                self.name,
                clip(text.trim(), 400)
            )));
        }

        let content_type = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();

        let sse_timeout = if method == "tools/call" {
            MCP_TOOL_CALL_TIMEOUT
        } else {
            MCP_REQUEST_TIMEOUT
        };
        let parsed_result = if content_type.contains("text/event-stream") {
            read_mcp_sse_stream(
                resp,
                id,
                &self.name,
                is_init && !self.has_explicit_protocol,
                sse_timeout,
                on_progress,
            )
            .await?
        } else {
            let body = read_bounded_http_body(resp, MCP_MAX_RESPONSE_BYTES)
                .await
                .context("reading MCP HTTP response body")
                .map_err(HttpMcpError::Other)?;
            let text = String::from_utf8_lossy(&body);
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return Err(HttpMcpError::Other(anyhow::anyhow!(
                    "MCP server `{}` returned empty response body for `{method}`",
                    self.name
                )));
            }
            let val: Value = serde_json::from_str(trimmed)
                .with_context(|| format!("invalid JSON from MCP server `{}`", self.name))
                .map_err(HttpMcpError::Other)?;
            if is_init
                && !self.has_explicit_protocol
                && is_jsonrpc_stateless_init_reject(&val)
            {
                return Err(HttpMcpError::StatelessFallback);
            }
            if let Some(res) = extract_jsonrpc_response(&val, id) {
                res.map_err(HttpMcpError::Other)?
            } else {
                return Err(HttpMcpError::Other(anyhow::anyhow!(
                    "MCP server `{}` response missing id {id}",
                    self.name
                )));
            }
        };

        // Only commit `session_id` after confirming `status.is_success()` and parsing a valid
        // response body, with a CAS check so stale concurrent responses cannot clobber a freshly
        // re-initialized session ID.
        if let Some(sid) = resp_sid {
            let mut guard = self.session_id.lock().await;
            if is_init || *guard == sent_sid {
                *guard = Some(sid);
            }
        } else if is_init {
            *self.session_id.lock().await = None;
        }

        Ok(parsed_result)
    }
}

pub(super) fn is_jsonrpc_stateless_init_reject(val: &Value) -> bool {
    let Some(err) = val.get("error").filter(|v| !v.is_null()) else {
        return false;
    };
    if err.get("code").and_then(Value::as_i64) == Some(-32601) {
        return true;
    }
    let msg = err["message"]
        .as_str()
        .unwrap_or("")
        .to_ascii_lowercase();
    msg.contains("stateless")
        || msg.contains("2026-07-28")
        || msg.contains("method not found")
        || msg.contains("does not support initialize")
        || msg.contains("initialize is not supported")
}

#[derive(Debug)]
pub(super) enum HttpMcpError {
    SessionExpired(Option<String>),
    Unauthorized(Option<String>),
    StatelessFallback,
    Other(anyhow::Error),
}

impl HttpMcpError {
    fn into_anyhow(self) -> anyhow::Error {
        match self {
            Self::SessionExpired(_) => anyhow::anyhow!("MCP HTTP session expired"),
            Self::Unauthorized(_) => anyhow::anyhow!("MCP HTTP 401 Unauthorized"),
            Self::StatelessFallback => anyhow::anyhow!("MCP server requires stateless protocol"),
            Self::Other(e) => e,
        }
    }
}

async fn fetch_oauth_client_credentials(
    server_name: &str,
    server_url: &str,
    oauth: &McpOAuthConfig,
) -> anyhow::Result<CachedOAuthToken> {
    let token_url = oauth.token_url.trim();
    if token_url.is_empty() {
        bail!("MCP server `{server_name}` oauth config is missing `token_url`");
    }
    let allow_loopback = oauth::url_is_loopback(server_url);
    let (parsed_token_url, pinned_client) = oauth::resolve_and_pin_oauth_client(
        token_url,
        "token_url",
        allow_loopback,
        MCP_REQUEST_TIMEOUT,
    )
    .await?;
    let client_id = oauth.resolved_client_id().with_context(|| {
        format!("MCP server `{server_name}` oauth config is missing `client_id` / `client_id_env`")
    })?;
    let client_secret = oauth.resolved_client_secret().with_context(|| {
        format!(
            "MCP server `{server_name}` oauth config is missing `client_secret` / `client_secret_env`"
        )
    })?;

    let mut form: Vec<(&str, String)> = vec![
        ("grant_type", "client_credentials".into()),
        ("client_id", client_id),
        ("client_secret", client_secret),
    ];
    let scope = oauth
        .scopes
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    if !scope.is_empty() {
        form.push(("scope", scope));
    }
    if let Some(aud) = oauth.audience.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        form.push(("audience", aud.to_string()));
    }

    let resp = pinned_client
        .post(parsed_token_url.clone())
        .timeout(MCP_REQUEST_TIMEOUT)
        .header("Accept", "application/json")
        .form(&form)
        .send()
        .await
        .with_context(|| {
            format!(
                "fetching OAuth token for MCP server `{server_name}` from {parsed_token_url}"
            )
        })?;
    let status = resp.status();
    if status.is_redirection() {
        bail!(
            "refused redirect ({status}) from OAuth token endpoint for MCP server `{server_name}`"
        );
    }
    let bytes = read_bounded_http_body(resp, 1024 * 1024)
        .await
        .context("reading OAuth token response body")?;
    let body = String::from_utf8_lossy(&bytes);
    if !status.is_success() {
        bail!(
            "OAuth token endpoint for MCP server `{server_name}` returned {status}: {}",
            clip(body.trim(), 300)
        );
    }
    let parsed: Value = serde_json::from_str(&body)
        .with_context(|| format!("invalid JSON from OAuth token endpoint for MCP server `{server_name}`"))?;
    let access_token = parsed["access_token"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .context("OAuth token response missing `access_token`")?
        .to_string();
    if reqwest::header::HeaderValue::from_str(&format!("Bearer {access_token}")).is_err() {
        bail!(
            "OAuth token endpoint for MCP server `{server_name}` returned an invalid `access_token` containing disallowed header characters"
        );
    }
    const MAX_OAUTH_TTL_SECS: u64 = 365 * 86_400;
    let expires_in = parsed["expires_in"]
        .as_u64()
        .unwrap_or(3_600)
        .min(MAX_OAUTH_TTL_SECS);
    let ttl = Duration::from_secs(expires_in)
        .saturating_sub(OAUTH_EXPIRY_SKEW)
        .max(Duration::from_secs(1));
    let expires_at = Instant::now()
        .checked_add(ttl)
        .unwrap_or_else(|| Instant::now() + Duration::from_secs(3_600));
    Ok(CachedOAuthToken {
        access_token,
        expires_at,
    })
}

fn extract_session_id(headers: &reqwest::header::HeaderMap) -> Option<String> {
    headers
        .get("mcp-session-id")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

async fn read_bounded_http_body(
    resp: reqwest::Response,
    max_bytes: usize,
) -> anyhow::Result<Vec<u8>> {
    let mut stream = resp.bytes_stream();
    let mut out = Vec::new();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        if out.len().saturating_add(chunk.len()) > max_bytes {
            bail!("MCP HTTP response exceeded {max_bytes} byte limit");
        }
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

pub(super) struct McpSseParser {
    expected_id: u64,
    allow_stateless_fallback: bool,
    buf: Vec<u8>,
    total_bytes: usize,
    bom_checked: bool,
    skip_leading_lf: bool,
    pub(super) data_lines: Vec<String>,
}

impl McpSseParser {
    pub(super) fn new(expected_id: u64, allow_stateless_fallback: bool) -> Self {
        Self {
            expected_id,
            allow_stateless_fallback,
            buf: Vec::new(),
            total_bytes: 0,
            bom_checked: false,
            skip_leading_lf: false,
            data_lines: Vec::new(),
        }
    }

    fn flush(&mut self, on_progress: Option<&OutputCallback>) -> Option<Result<Value, HttpMcpError>> {
        Self::flush_data_lines(
            &mut self.data_lines,
            self.expected_id,
            self.allow_stateless_fallback,
            on_progress,
        )
    }

    fn flush_data_lines(
        data_lines: &mut Vec<String>,
        expected_id: u64,
        allow_stateless_fallback: bool,
        on_progress: Option<&OutputCallback>,
    ) -> Option<Result<Value, HttpMcpError>> {
        if data_lines.is_empty() {
            return None;
        }
        let payload = if data_lines.len() == 1 {
            data_lines.pop().unwrap_or_default()
        } else {
            let joined = data_lines.join("\n");
            data_lines.clear();
            joined
        };
        let trimmed = payload.trim();
        if trimmed.is_empty() || trimmed == "[DONE]" {
            return None;
        }
        let val: Value = serde_json::from_str(trimmed).ok()?;
        if let Some(cb) = on_progress
            && let Some((_, line)) = format_mcp_progress_notification(&val)
        {
            cb(&line);
        }
        if allow_stateless_fallback && is_jsonrpc_stateless_init_reject(&val) {
            return Some(Err(HttpMcpError::StatelessFallback));
        }
        extract_jsonrpc_response(&val, expected_id).map(|r| r.map_err(HttpMcpError::Other))
    }

    fn process_line_into(
        data_lines: &mut Vec<String>,
        expected_id: u64,
        allow_stateless_fallback: bool,
        raw_line: &[u8],
        on_progress: Option<&OutputCallback>,
    ) -> Option<Result<Value, HttpMcpError>> {
        let line = String::from_utf8_lossy(raw_line);
        if line.is_empty() {
            return Self::flush_data_lines(
                data_lines,
                expected_id,
                allow_stateless_fallback,
                on_progress,
            );
        }
        if let Some(rest) = line.strip_prefix("data:") {
            data_lines.push(rest.strip_prefix(' ').unwrap_or(rest).to_string());
        }
        None
    }

    fn process_line(
        &mut self,
        raw_line: &[u8],
        on_progress: Option<&OutputCallback>,
    ) -> Option<Result<Value, HttpMcpError>> {
        Self::process_line_into(
            &mut self.data_lines,
            self.expected_id,
            self.allow_stateless_fallback,
            raw_line,
            on_progress,
        )
    }

    #[cfg(test)]
    pub(super) fn push_chunk(
        &mut self,
        chunk: &[u8],
        server_name: &str,
    ) -> Result<Option<Value>, HttpMcpError> {
        self.push_chunk_with_progress(chunk, server_name, None)
    }

    pub(super) fn push_chunk_with_progress(
        &mut self,
        chunk: &[u8],
        server_name: &str,
        on_progress: Option<&OutputCallback>,
    ) -> Result<Option<Value>, HttpMcpError> {
        self.total_bytes = self.total_bytes.saturating_add(chunk.len());
        if self.total_bytes > MCP_MAX_RESPONSE_BYTES {
            return Err(HttpMcpError::Other(anyhow::anyhow!(
                "MCP SSE stream from `{server_name}` exceeded {MCP_MAX_RESPONSE_BYTES} byte limit"
            )));
        }
        let prev_len = self.buf.len();
        self.buf.extend_from_slice(chunk);

        let mut scan_from = prev_len;
        if !self.bom_checked {
            if self.buf.len() < 3 {
                if [0xEF, 0xBB, 0xBF].starts_with(&self.buf) {
                    return Ok(None);
                }
                self.bom_checked = true;
                scan_from = 0;
            } else {
                if self.buf.starts_with(&[0xEF, 0xBB, 0xBF]) {
                    self.buf.drain(..3);
                }
                self.bom_checked = true;
                scan_from = 0;
            }
        }

        let mut consumed = 0usize;
        if self.skip_leading_lf && !self.buf.is_empty() {
            self.skip_leading_lf = false;
            if self.buf[0] == b'\n' {
                consumed = 1;
            }
        }
        scan_from = scan_from.max(consumed);

        let expected_id = self.expected_id;
        let allow_stateless_fallback = self.allow_stateless_fallback;
        while let Some(rel_sep) = self.buf[scan_from..]
            .iter()
            .position(|&b| b == b'\n' || b == b'\r')
        {
            let line_end = scan_from + rel_sep;
            let sep = self.buf[line_end];
            let line_start = consumed;
            if sep == b'\r' {
                if line_end + 1 < self.buf.len() {
                    consumed = if self.buf[line_end + 1] == b'\n' {
                        line_end + 2
                    } else {
                        line_end + 1
                    };
                } else {
                    consumed = line_end + 1;
                    self.skip_leading_lf = true;
                }
            } else {
                consumed = line_end + 1;
            }
            scan_from = consumed;
            if let Some(res) = Self::process_line_into(
                &mut self.data_lines,
                expected_id,
                allow_stateless_fallback,
                &self.buf[line_start..line_end],
                on_progress,
            ) {
                if consumed > 0 {
                    self.buf.drain(..consumed);
                }
                return res.map(Some);
            }
        }

        if consumed > 0 {
            self.buf.drain(..consumed);
        }
        Ok(None)
    }

    #[cfg(test)]
    pub(super) fn finish(&mut self) -> Result<Value, HttpMcpError> {
        self.finish_with_progress(None)
    }

    fn finish_with_progress(
        &mut self,
        on_progress: Option<&OutputCallback>,
    ) -> Result<Value, HttpMcpError> {
        if !self.buf.is_empty() {
            let remaining = std::mem::take(&mut self.buf);
            if let Some(res) = self.process_line(&remaining, on_progress) {
                return res;
            }
        }
        if let Some(res) = self.flush(on_progress) {
            return res;
        }
        Err(HttpMcpError::Other(anyhow::anyhow!(
            "MCP SSE stream ended without a matching JSON-RPC response for id {}",
            self.expected_id
        )))
    }
}

async fn read_mcp_sse_stream(
    resp: reqwest::Response,
    expected_id: u64,
    server_name: &str,
    allow_stateless_fallback: bool,
    stream_timeout: Duration,
    on_progress: Option<&OutputCallback>,
) -> Result<Value, HttpMcpError> {
    let mut stream = resp.bytes_stream();
    let mut parser = McpSseParser::new(expected_id, allow_stateless_fallback);
    let hard_deadline = tokio::time::Instant::now() + stream_timeout;

    loop {
        let next_chunk = tokio::time::timeout_at(hard_deadline, stream.next())
            .await
            .map_err(|_| {
                HttpMcpError::Other(anyhow::anyhow!(
                    "MCP SSE stream from `{server_name}` timed out waiting for data"
                ))
            })?;
        let Some(chunk) = next_chunk else {
            break;
        };
        let chunk = chunk
            .with_context(|| format!("reading MCP SSE stream from `{server_name}`"))
            .map_err(HttpMcpError::Other)?;
        if let Some(val) = parser.push_chunk_with_progress(&chunk, server_name, on_progress)? {
            return Ok(val);
        }
    }
    parser.finish_with_progress(on_progress)
}

pub(super) fn format_jsonrpc_error(err: &Value) -> anyhow::Error {
    let msg = err["message"].as_str().unwrap_or("unknown error");
    if let Some(code) = err.get("code").and_then(Value::as_i64) {
        anyhow::anyhow!("MCP error ({code}): {msg}")
    } else {
        anyhow::anyhow!("MCP error: {msg}")
    }
}

pub(super) fn extract_jsonrpc_response(val: &Value, expected_id: u64) -> Option<anyhow::Result<Value>> {
    if let Some(arr) = val.as_array() {
        let mut null_id_err = None;
        for item in arr {
            if item.get("method").is_none() && item.get("id").is_none_or(Value::is_null) {
                if null_id_err.is_none()
                    && let Some(err) = item.get("error").filter(|v| !v.is_null())
                {
                    null_id_err = Some(Err(format_jsonrpc_error(err)));
                }
                continue;
            }
            if let Some(res) = extract_jsonrpc_response(item, expected_id) {
                return Some(res);
            }
        }
        return null_id_err;
    }
    // Ignore server-to-client requests/notifications (which carry a string `"method"` field).
    if val.get("method").and_then(Value::as_str).is_some() {
        return None;
    }
    // JSON-RPC 2.0 `id: null` (or omitted `id`) error response (e.g., `-32700 Parse error`,
    // `-32600 Invalid Request`).
    if val.get("method").is_none()
        && val.get("id").is_none_or(Value::is_null)
        && let Some(err) = val.get("error").filter(|v| !v.is_null())
    {
        return Some(Err(format_jsonrpc_error(err)));
    }
    let id_matches = val.get("id").and_then(Value::as_u64) == Some(expected_id)
        || val
            .get("id")
            .and_then(Value::as_str)
            .and_then(|s| s.parse::<u64>().ok())
            == Some(expected_id);
    if !id_matches {
        return None;
    }
    if let Some(err) = val.get("error").filter(|v| !v.is_null()) {
        return Some(Err(format_jsonrpc_error(err)));
    }
    if let Some(result) = val.get("result") {
        return Some(Ok(result.clone()));
    }
    None
}

pub(super) fn initialize_params(protocol_version: &str) -> Value {
    json!({
        "protocolVersion": protocol_version,
        "capabilities": {},
        "clientInfo": { "name": "entropy", "version": env!("CARGO_PKG_VERSION") }
    })
}

#[derive(Default)]
struct McpHttpPoolInner {
    clients: HashMap<String, Arc<McpTransportClient>>,
    order: std::collections::VecDeque<String>,
}

/// Process-wide or host-owned shared pool for remote Streamable-HTTP MCP clients so multi-workspace
/// hosts (ACP, RPC, Agent Superviser) reuse live HTTP MCP connections across workspaces without
/// repeating OAuth/session handshakes.
#[derive(Clone, Default)]
pub struct McpHttpPool {
    inner: Arc<Mutex<McpHttpPoolInner>>,
}

impl std::fmt::Debug for McpHttpPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpHttpPool").finish_non_exhaustive()
    }
}

impl McpHttpPool {
    pub fn new() -> Self {
        Self::default()
    }

    pub(super) fn key(name: &str, cfg: &McpServerConfig) -> Option<String> {
        let url = cfg.url.as_deref()?.trim().trim_end_matches('/');
        if url.is_empty() {
            return None;
        }
        // Hash all connection-identifying fields (including header values, bearer token, and OAuth
        // settings) with SHA-256 so credentials never collide across workspaces and raw secrets are
        // never stored in map keys.
        let mut hasher = oauth::Sha256Hasher::new();
        let feed = |h: &mut oauth::Sha256Hasher, tag: &str, val: &str| {
            h.update(tag.as_bytes());
            h.update(&[0]);
            h.update(&(val.len() as u64).to_le_bytes());
            h.update(val.as_bytes());
            h.update(&[0]);
        };
        feed(&mut hasher, "name", name);
        feed(&mut hasher, "url", url);
        if let Some(proto) = cfg.protocol.as_deref() {
            feed(&mut hasher, "protocol", proto.trim());
        }
        if let Some(env) = cfg.bearer_token_env.as_deref() {
            feed(&mut hasher, "bearer_token_env", env.trim());
        }
        if let Some(tok) = cfg.bearer_token.as_deref() {
            feed(&mut hasher, "bearer_token", tok);
        }
        for (k, v) in &cfg.headers {
            feed(&mut hasher, "header_key", k);
            feed(&mut hasher, "header_val", v);
        }
        if let Some(oauth_cfg) = &cfg.oauth
            && let Ok(serialized) = serde_json::to_string(oauth_cfg)
        {
            feed(&mut hasher, "oauth", &serialized);
        }
        let digest = hasher.finalize();
        let mut hex = String::with_capacity(digest.len() * 2);
        for b in digest {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{b:02x}");
        }
        Some(hex)
    }

    pub(super) async fn get(&self, name: &str, cfg: &McpServerConfig) -> Option<Arc<McpTransportClient>> {
        let k = Self::key(name, cfg)?;
        let mut guard = self.inner.lock().await;
        let client = guard.clients.get(&k).cloned()?;
        if let Some(pos) = guard.order.iter().position(|existing| existing == &k) {
            guard.order.remove(pos);
        }
        guard.order.push_back(k);
        Some(client)
    }

    pub(super) async fn insert(&self, name: &str, cfg: &McpServerConfig, client: Arc<McpTransportClient>) {
        if let Some(k) = Self::key(name, cfg) {
            let mut guard = self.inner.lock().await;
            if let Some(pos) = guard.order.iter().position(|existing| existing == &k) {
                guard.order.remove(pos);
            } else {
                // Evict only the least-recently-used entry so multi-workspace hosts never wipe all
                // active connections at once.
                while guard.clients.len() >= 64 {
                    if let Some(oldest) = guard.order.pop_front() {
                        guard.clients.remove(&oldest);
                    } else {
                        guard.clients.clear();
                        break;
                    }
                }
            }
            guard.order.push_back(k.clone());
            guard.clients.insert(k, client);
        }
    }

    pub(super) async fn remove(&self, name: &str, cfg: &McpServerConfig) {
        if let Some(k) = Self::key(name, cfg) {
            let mut guard = self.inner.lock().await;
            guard.clients.remove(&k);
            if let Some(pos) = guard.order.iter().position(|existing| existing == &k) {
                guard.order.remove(pos);
            }
        }
    }

    /// Drops all cached HTTP MCP clients (e.g. after explicit `/mcp reconnect`).
    pub async fn clear(&self) {
        let mut guard = self.inner.lock().await;
        guard.clients.clear();
        guard.order.clear();
    }
}
