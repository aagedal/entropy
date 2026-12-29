//! Optional zero-idle-cost `web_fetch` [`ToolProvider`] for bounded HTTP/HTTPS retrieval.
//!
//! Disabled by default (0 prompt/schema tokens when off, and automatically disabled under
//! offline `SandboxMode::Workspace`). Enforces SSRF protection (blocking loopback, private,
//! link-local, CGNAT, ULA, and cloud-metadata IPs on initial requests and every redirect hop),
//! download byte caps, cancellation, and zero-dependency HTML-to-Markdown conversion.

use std::future::Future;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::pin::Pin;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use serde_json::{Value, json};
use tokio::sync::watch;

use super::{OutputCallback, ReplayPolicy, ToolProvider, clip};

/// Default character cap for `web_fetch` output when callers omit `max_chars`.
pub const DEFAULT_WEB_FETCH_MAX_CHARS: usize = 12_000;
/// Hard ceiling for `web_fetch` `max_chars`.
pub const HARD_WEB_FETCH_MAX_CHARS: usize = 30_000;
/// Hard raw download cap (2 MiB) to prevent memory exhaustion on large responses.
const MAX_DOWNLOAD_BYTES: usize = 2 * 1024 * 1024;
/// Per-request network timeout.
const WEB_FETCH_TIMEOUT: Duration = Duration::from_secs(20);
/// Maximum redirect hops followed with per-hop SSRF validation.
const MAX_REDIRECT_HOPS: usize = 5;

#[derive(Debug)]
struct SsrfBlockedError(String);

impl std::fmt::Display for SsrfBlockedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SsrfBlockedError {}

pub(super) fn extract_ssrf_block_reason(err: &(dyn std::error::Error + 'static)) -> Option<String> {
    let mut cur: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(e) = cur {
        if let Some(blocked) = e.downcast_ref::<SsrfBlockedError>() {
            return Some(blocked.0.clone());
        }
        cur = e.source();
    }
    None
}

/// DNS resolver that validates every resolved IP against [`is_blocked_ip`] right before
/// connection establishment, preserving full DNS-rebinding protection on a shared client pool.
struct SsrfGuardDnsResolver;

impl reqwest::dns::Resolve for SsrfGuardDnsResolver {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        let host = name.as_str().to_string();
        Box::pin(async move {
            let lower = host.trim_end_matches('.').to_ascii_lowercase();
            if lower == "localhost"
                || lower.ends_with(".localhost")
                || lower.ends_with(".local")
                || lower.ends_with(".internal")
            {
                return Err(Box::new(SsrfBlockedError(format!(
                    "refused private/local host `{host}`"
                )))
                    as Box<dyn std::error::Error + Send + Sync>);
            }
            if let Ok(ip) = host.trim_matches(['[', ']']).parse::<IpAddr>() {
                if is_blocked_ip(ip) {
                    return Err(Box::new(SsrfBlockedError(format!(
                        "refused private/loopback IP `{ip}`"
                    )))
                        as Box<dyn std::error::Error + Send + Sync>);
                }
                let addrs: reqwest::dns::Addrs =
                    Box::new(std::iter::once(SocketAddr::new(ip, 0)));
                return Ok(addrs);
            }
            let resolved = tokio::time::timeout(
                WEB_FETCH_TIMEOUT,
                tokio::net::lookup_host((host.as_str(), 0)),
            )
            .await
            .map_err(|_| {
                Box::new(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    format!("DNS resolution timed out for `{host}`"),
                )) as Box<dyn std::error::Error + Send + Sync>
            })?
            .map_err(|e| {
                Box::new(std::io::Error::new(
                    e.kind(),
                    format!("DNS resolution failed for `{host}`: {e}"),
                )) as Box<dyn std::error::Error + Send + Sync>
            })?;
            let addrs: Vec<SocketAddr> = resolved.collect();
            if addrs.is_empty() {
                return Err(Box::new(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("DNS resolution returned no addresses for `{host}`"),
                )) as Box<dyn std::error::Error + Send + Sync>);
            }
            for addr in &addrs {
                if is_blocked_ip(addr.ip()) {
                    return Err(Box::new(SsrfBlockedError(format!(
                        "refused host `{host}` resolving to private/loopback IP `{}`",
                        addr.ip()
                    )))
                        as Box<dyn std::error::Error + Send + Sync>);
                }
            }
            let iter: reqwest::dns::Addrs = Box::new(addrs.into_iter());
            Ok(iter)
        })
    }
}

/// Shared cached SSRF-safe `reqwest::Client` reusing TLS root certificates and connection pools
/// while validating every DNS lookup against [`is_blocked_ip`] and disabling automatic redirects.
pub(super) fn ssrf_safe_http_client() -> Result<&'static reqwest::Client, String> {
    static CLIENT: OnceLock<Result<reqwest::Client, String>> = OnceLock::new();
    CLIENT
        .get_or_init(|| {
            reqwest::Client::builder()
                .timeout(WEB_FETCH_TIMEOUT)
                .redirect(reqwest::redirect::Policy::none())
                .no_proxy()
                .user_agent(concat!("entropy/", env!("CARGO_PKG_VERSION")))
                .dns_resolver(Arc::new(SsrfGuardDnsResolver))
                .build()
                .map_err(|e| format!("failed to build SSRF-safe HTTP client: {e}"))
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// Shared cached direct `reqwest::Client` (no redirects, no proxy) for explicitly trusted
/// self-hosted backends (local Firecrawl / SearXNG) and private-host unit tests.
pub(super) fn direct_http_client() -> Result<&'static reqwest::Client, String> {
    static CLIENT: OnceLock<Result<reqwest::Client, String>> = OnceLock::new();
    CLIENT
        .get_or_init(|| {
            reqwest::Client::builder()
                .timeout(WEB_FETCH_TIMEOUT)
                .redirect(reqwest::redirect::Policy::none())
                .no_proxy()
                .user_agent(concat!("entropy/", env!("CARGO_PKG_VERSION")))
                .build()
                .map_err(|e| format!("failed to build direct HTTP client: {e}"))
        })
        .as_ref()
        .map_err(Clone::clone)
}

fn http_client(allow_private: bool) -> Result<&'static reqwest::Client, String> {
    if allow_private {
        direct_http_client()
    } else {
        ssrf_safe_http_client()
    }
}

/// Optional Firecrawl `/v2/scrape` backend for JS-rendered Markdown extraction.
#[derive(Clone)]
struct FirecrawlScrapeBackend {
    base_url: String,
    api_key: Option<String>,
}

impl std::fmt::Debug for FirecrawlScrapeBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FirecrawlScrapeBackend")
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .finish()
    }
}

/// Built-in opt-in `web_fetch` [`ToolProvider`].
#[derive(Debug, Clone)]
pub struct WebFetchProvider {
    default_max_chars: usize,
    allow_private_hosts: bool,
    firecrawl: Option<FirecrawlScrapeBackend>,
}

impl Default for WebFetchProvider {
    fn default() -> Self {
        Self::new(DEFAULT_WEB_FETCH_MAX_CHARS)
    }
}

impl WebFetchProvider {
    pub fn new(default_max_chars: usize) -> Self {
        Self {
            default_max_chars: default_max_chars.clamp(1_000, HARD_WEB_FETCH_MAX_CHARS),
            allow_private_hosts: false,
            firecrawl: None,
        }
    }

    /// Configures an optional Firecrawl server (`http://127.0.0.1:3002` or cloud) to render
    /// pages via `/v2/scrape`. Target URLs are ALWAYS validated against the public-IP SSRF
    /// blocklist before being sent to Firecrawl.
    pub fn with_firecrawl(mut self, base_url: impl Into<String>, api_key: Option<String>) -> Self {
        let trimmed = base_url.into().trim().trim_end_matches('/').to_string();
        if !trimmed.is_empty() {
            self.firecrawl = Some(FirecrawlScrapeBackend {
                base_url: trimmed,
                api_key: api_key
                    .map(|k| k.trim().to_string())
                    .filter(|k| !k.is_empty()),
            });
        }
        self
    }

    #[cfg(test)]
    pub(crate) fn allowing_private_hosts(default_max_chars: usize) -> Self {
        Self {
            default_max_chars: default_max_chars.clamp(1_000, HARD_WEB_FETCH_MAX_CHARS),
            allow_private_hosts: true,
            firecrawl: None,
        }
    }
}

impl ToolProvider for WebFetchProvider {
    fn definitions(&self) -> Vec<Value> {
        vec![json!({
            "type": "function",
            "function": {
                "name": "web_fetch",
                "description": "Fetch an HTTP/HTTPS URL as bounded markdown/text.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": { "type": "string", "description": "http(s) URL" },
                        "max_chars": { "type": "integer", "description": "Max chars (12000, cap 30000)" }
                    },
                    "required": ["url"]
                }
            }
        })]
    }

    fn handles(&self, name: &str) -> bool {
        name == "web_fetch"
    }

    fn needs_approval(&self, _name: &str, policy: crate::engine::ApprovalPolicy) -> bool {
        policy == crate::engine::ApprovalPolicy::Everything
    }

    fn replay_policy(&self, _name: &str) -> ReplayPolicy {
        ReplayPolicy::Safe
    }

    fn run(
        &self,
        _name: &str,
        arguments: &str,
        cancel: watch::Receiver<bool>,
        _on_output: Option<OutputCallback>,
    ) -> Pin<Box<dyn Future<Output = String> + Send + '_>> {
        let raw_args = arguments.to_string();
        let default_cap = self.default_max_chars;
        let allow_private = self.allow_private_hosts;
        let firecrawl = self.firecrawl.clone();
        let defs = self.definitions();
        Box::pin(async move {
            let schema = crate::wire::find_tool_parameters_schema(&defs, "web_fetch");
            let repaired = crate::wire::repair_tool_arguments_with_schema(
                if raw_args.trim().is_empty() { "{}" } else { &raw_args },
                schema,
            );
            let parsed = serde_json::from_str::<Value>(&repaired);
            let Ok(Value::Object(map)) = parsed else {
                return format!(
                    "Error: web_fetch arguments must be a JSON object: {}",
                    clip(&raw_args, 200)
                );
            };
            let Some(url_str) = map.get("url").and_then(Value::as_str).map(str::trim) else {
                return "Error: `url` is required for `web_fetch`.".into();
            };
            if url_str.is_empty() {
                return "Error: `url` cannot be empty.".into();
            }
            let max_chars = map
                .get("max_chars")
                .and_then(Value::as_u64)
                .map(|n| (n as usize).clamp(500, HARD_WEB_FETCH_MAX_CHARS))
                .unwrap_or(default_cap);

            if let Some(fc) = firecrawl {
                match fetch_via_firecrawl(url_str, max_chars, allow_private, &fc, cancel.clone()).await {
                    Ok(text) => return text,
                    Err(FirecrawlScrapeError::Blocked(msg)) => return format!("Error: {msg}"),
                    Err(FirecrawlScrapeError::Cancelled) => return "Error: cancelled".into(),
                    Err(FirecrawlScrapeError::Unavailable) => {
                        // Local Firecrawl server unreachable or failed; fall back to direct
                        // SSRF-hardened `fetch_url`.
                    }
                }
            }

            match fetch_url(url_str, max_chars, allow_private, cancel).await {
                Ok(text) => text,
                Err(e) => format!("Error: {e}"),
            }
        })
    }
}

async fn fetch_url(
    raw_url: &str,
    max_chars: usize,
    allow_private: bool,
    mut cancel: watch::Receiver<bool>,
) -> Result<String, String> {
    if *cancel.borrow() {
        return Err("cancelled".into());
    }
    let mut current = reqwest::Url::parse(raw_url)
        .map_err(|e| format!("invalid URL: {e}"))?;

    for hop in 0..=MAX_REDIRECT_HOPS {
        if !current.username().is_empty() || current.password().is_some() {
            return Err("refused URL containing embedded credentials".into());
        }
        let safe_display = redact_url_userinfo(&current);
        validate_url_target(&current, allow_private)?;

        let client = http_client(allow_private)?;
        let req_fut = client
            .get(current.clone())
            .header(
                reqwest::header::ACCEPT,
                "text/markdown, text/html;q=0.9, application/json;q=0.8, text/plain;q=0.7, */*;q=0.1",
            )
            .send();

        let resp = tokio::select! {
            r = req_fut => r.map_err(|e| {
                if let Some(reason) = extract_ssrf_block_reason(&e) {
                    reason
                } else {
                    format!("fetching {safe_display}: {e}")
                }
            })?,
            _ = wait_cancelled(&mut cancel) => return Err("cancelled".into()),
        };

        let status = resp.status();
        if status.is_redirection() {
            if hop >= MAX_REDIRECT_HOPS {
                return Err(format!("too many redirects (>{MAX_REDIRECT_HOPS}) fetching {safe_display}"));
            }
            let Some(loc) = resp
                .headers()
                .get(reqwest::header::LOCATION)
                .and_then(|v| v.to_str().ok())
            else {
                return Err(format!("redirect ({status}) without Location header from {safe_display}"));
            };
            current = current
                .join(loc)
                .map_err(|e| format!("invalid redirect target: {e}"))?;
            continue;
        }

        if !status.is_success() {
            return Err(format!(
                "HTTP {} {} from {safe_display}",
                status.as_u16(),
                status.canonical_reason().unwrap_or(""),
            ));
        }

        let content_type = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("text/plain")
            .to_string();
        let mime = content_type
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();

        if is_binary_mime(&mime) {
            return Err(format!(
                "unsupported binary content type `{mime}` from {safe_display} (web_fetch supports text, HTML, Markdown, and JSON)"
            ));
        }

        let (bytes, truncated_download) =
            read_bounded_response(resp, MAX_DOWNLOAD_BYTES, &mut cancel)
                .await
                .map_err(|e| {
                    if e == "cancelled" {
                        e
                    } else {
                        format!("reading body from {safe_display}: {e}")
                    }
                })?;

        if bytes[..bytes.len().min(4096)].contains(&0) {
            return Err(format!(
                "response from {safe_display} appears to be binary ({} bytes)",
                bytes.len()
            ));
        }

        let raw_text = String::from_utf8_lossy(&bytes);
        let is_html = mime == "text/html"
            || mime == "application/xhtml+xml"
            || raw_text.trim_start().starts_with("<!DOCTYPE html")
            || raw_text.trim_start().starts_with("<!doctype html")
            || raw_text.trim_start().starts_with("<html");

        let rendered = if is_html {
            sanitize_untrusted_text(&html_to_markdown(&raw_text))
        } else {
            sanitize_untrusted_text(raw_text.trim())
        };

        let header = format!(
            "[web_fetch {} — HTTP {} · {}{}]\n",
            safe_display,
            status.as_u16(),
            if mime.is_empty() { "text" } else { &mime },
            if truncated_download { " · download capped at 2 MiB" } else { "" }
        );
        let body_budget = max_chars.saturating_sub(header.len());
        let body = if rendered.is_empty() {
            "(empty body)".to_string()
        } else if body_budget == 0 {
            String::new()
        } else {
            clip(&rendered, body_budget)
        };
        return Ok(format!("{header}{body}"));
    }

    Err(format!("too many redirects fetching {}", redact_url_userinfo(&current)))
}

enum FirecrawlScrapeError {
    Blocked(String),
    Cancelled,
    Unavailable,
}

async fn fetch_via_firecrawl(
    raw_url: &str,
    max_chars: usize,
    allow_private: bool,
    fc: &FirecrawlScrapeBackend,
    mut cancel: watch::Receiver<bool>,
) -> Result<String, FirecrawlScrapeError> {
    if *cancel.borrow() {
        return Err(FirecrawlScrapeError::Cancelled);
    }
    let mut target = reqwest::Url::parse(raw_url)
        .map_err(|e| FirecrawlScrapeError::Blocked(format!("invalid URL: {e}")))?;
    // CRITICAL SSRF DEFENSE: validate the initial URL AND pre-follow any HTTP redirects with
    // DNS pinning + public-IP checks BEFORE forwarding the final URL to Firecrawl so a public
    // URL redirecting to `127.0.0.1` / `169.254.169.254` / LAN cannot abuse Firecrawl as an
    // internal network proxy.
    for hop in 0..=MAX_REDIRECT_HOPS {
        if !target.username().is_empty() || target.password().is_some() {
            return Err(FirecrawlScrapeError::Blocked(
                "refused URL containing embedded credentials".into(),
            ));
        }
        let safe_display = redact_url_userinfo(&target);
        validate_url_target(&target, allow_private).map_err(FirecrawlScrapeError::Blocked)?;

        let probe_client =
            http_client(allow_private).map_err(|_| FirecrawlScrapeError::Unavailable)?;
        let head_resp = tokio::select! {
            r = probe_client.head(target.clone()).send() => r,
            _ = wait_cancelled(&mut cancel) => return Err(FirecrawlScrapeError::Cancelled),
        };
        let probe_resp = match head_resp {
            Ok(resp)
                if matches!(
                    resp.status(),
                    reqwest::StatusCode::METHOD_NOT_ALLOWED | reqwest::StatusCode::NOT_IMPLEMENTED
                ) =>
            {
                tokio::select! {
                    r = probe_client.get(target.clone()).send() => r,
                    _ = wait_cancelled(&mut cancel) => return Err(FirecrawlScrapeError::Cancelled),
                }
            }
            other => other,
        };
        match probe_resp {
            Ok(resp) if resp.status().is_redirection() => {
                if hop >= MAX_REDIRECT_HOPS {
                    return Err(FirecrawlScrapeError::Blocked(format!(
                        "too many redirects (>{MAX_REDIRECT_HOPS}) fetching {safe_display}"
                    )));
                }
                let Some(loc) = resp
                    .headers()
                    .get(reqwest::header::LOCATION)
                    .and_then(|v| v.to_str().ok())
                else {
                    return Err(FirecrawlScrapeError::Blocked(format!(
                        "redirect ({}) without Location header from {safe_display}",
                        resp.status()
                    )));
                };
                target = target.join(loc).map_err(|e| {
                    FirecrawlScrapeError::Blocked(format!("invalid redirect target: {e}"))
                })?;
                continue;
            }
            Ok(_) => {
                // Non-redirect response on an SSRF-verified target: pass to Firecrawl.
                // Note: Firecrawl resolves DNS and renders pages independently, so operators
                // enabling `scrape_with_firecrawl` should also enforce egress SSRF filtering on
                // the Firecrawl service itself.
                break;
            }
            Err(e) => {
                if let Some(reason) = extract_ssrf_block_reason(&e) {
                    return Err(FirecrawlScrapeError::Blocked(reason));
                }
                // Never fail open on probe errors (e.g. a server dropping Entropy's UA probe and
                // redirecting Firecrawl to an internal/metadata address): fall back to the
                // strictly DNS-pinned direct fetcher.
                return Err(FirecrawlScrapeError::Unavailable);
            }
        }
    }

    let endpoint = reqwest::Url::parse(&format!("{}/v2/scrape", fc.base_url))
        .map_err(|_| FirecrawlScrapeError::Unavailable)?;
    if !matches!(endpoint.scheme(), "http" | "https") {
        return Err(FirecrawlScrapeError::Unavailable);
    }
    let client = direct_http_client().map_err(|_| FirecrawlScrapeError::Unavailable)?;

    let mut req = client
        .post(endpoint)
        .json(&json!({
            "url": target.as_str(),
            "formats": ["markdown"],
            "onlyMainContent": true
        }));
    if let Some(key) = &fc.api_key {
        req = req.bearer_auth(key);
    }

    let resp = tokio::select! {
        r = req.send() => r.map_err(|_| FirecrawlScrapeError::Unavailable)?,
        _ = wait_cancelled(&mut cancel) => return Err(FirecrawlScrapeError::Cancelled),
    };
    if !resp.status().is_success() {
        return Err(FirecrawlScrapeError::Unavailable);
    }
    let (bytes, _) = read_bounded_response(resp, MAX_DOWNLOAD_BYTES, &mut cancel)
        .await
        .map_err(|e| {
            if e == "cancelled" {
                FirecrawlScrapeError::Cancelled
            } else {
                FirecrawlScrapeError::Unavailable
            }
        })?;
    let val: Value =
        serde_json::from_slice(&bytes).map_err(|_| FirecrawlScrapeError::Unavailable)?;
    let markdown = val
        .pointer("/data/markdown")
        .or_else(|| val.get("markdown"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or(FirecrawlScrapeError::Unavailable)?;

    let display_url = redact_url_userinfo(&target);
    let header = format!("[web_fetch {display_url} — firecrawl markdown]\n");
    let body_budget = max_chars.saturating_sub(header.len());
    let body = if body_budget == 0 {
        String::new()
    } else {
        clip(&sanitize_untrusted_text(markdown), body_budget)
    };
    Ok(format!("{header}{body}"))
}

pub(super) async fn read_bounded_response(
    mut resp: reqwest::Response,
    max_bytes: usize,
    cancel: &mut watch::Receiver<bool>,
) -> Result<(Vec<u8>, bool), String> {
    let mut bytes: Vec<u8> = Vec::new();
    let mut truncated = false;
    loop {
        let chunk = tokio::select! {
            c = resp.chunk() => c.map_err(|e| format!("reading response body: {e}"))?,
            _ = wait_cancelled(cancel) => return Err("cancelled".into()),
        };
        let Some(chunk) = chunk else { break };
        let remaining = max_bytes.saturating_sub(bytes.len());
        if chunk.len() > remaining {
            bytes.extend_from_slice(&chunk[..remaining]);
            truncated = true;
            break;
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok((bytes, truncated))
}

/// Strips ASCII control chars (preserving `\n` and `\t`) and Unicode bidi override chars from
/// untrusted external web content so invisible spoofing characters cannot enter context.
pub(super) fn sanitize_untrusted_text(raw: &str) -> String {
    raw.chars()
        .filter(|&c| {
            let is_ctrl = c.is_control() && c != '\n' && c != '\t';
            let is_bidi = matches!(
                c,
                '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
            );
            !is_ctrl && !is_bidi
        })
        .collect()
}

pub(super) fn redact_url_userinfo(url: &reqwest::Url) -> String {
    if url.username().is_empty() && url.password().is_none() {
        return url.to_string();
    }
    let mut clean = url.clone();
    let _ = clean.set_username("");
    let _ = clean.set_password(None);
    clean.to_string()
}

pub(super) fn validate_url_target(url: &reqwest::Url, allow_private: bool) -> Result<(), String> {
    match url.scheme() {
        "http" | "https" => {}
        other => {
            return Err(format!(
                "unsupported URL scheme `{other}` (only `http://` and `https://` are allowed)"
            ));
        }
    }
    let Some(host) = url.host_str() else {
        return Err("URL is missing a host".into());
    };
    if !allow_private {
        let lower = host.trim_end_matches('.').to_ascii_lowercase();
        if lower == "localhost"
            || lower.ends_with(".localhost")
            || lower.ends_with(".local")
            || lower.ends_with(".internal")
        {
            return Err(format!("refused private/local host `{host}`"));
        }
        if let Ok(ip) = host.trim_matches(['[', ']']).parse::<IpAddr>()
            && is_blocked_ip(ip)
        {
            return Err(format!("refused private/loopback IP `{ip}`"));
        }
    }
    Ok(())
}

/// Returns true for loopback, private RFC1918, link-local (including cloud metadata 169.254.169.254),
/// CGNAT (100.64.0.0/10), ULA (`fc00::/7`), NAT64/6to4/Teredo/IPv4-compat IPv6, unspecified,
/// reserved, and multicast IP addresses.
pub fn is_blocked_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_blocked_ipv4(v4),
        IpAddr::V6(v6) => {
            if let Some(mapped) = v6.to_ipv4_mapped() {
                return is_blocked_ipv4(mapped);
            }
            let segs = v6.segments();
            // Deprecated IPv4-compatible IPv6 (`::a.b.c.d`)
            if segs[0..6] == [0, 0, 0, 0, 0, 0] && (segs[6] != 0 || segs[7] > 1) {
                let v4 = Ipv4Addr::from(((segs[6] as u32) << 16) | (segs[7] as u32));
                if is_blocked_ipv4(v4) {
                    return true;
                }
            }
            // NAT64 well-known prefix (`64:ff9b::/96`) and local-use NAT64 (`64:ff9b:1::/48`, RFC 8215)
            if segs[0] == 0x0064 && segs[1] == 0xff9b {
                if segs[2] == 0x0001 {
                    return true;
                }
                if segs[2..6] == [0, 0, 0, 0] {
                    let v4 = Ipv4Addr::from(((segs[6] as u32) << 16) | (segs[7] as u32));
                    if is_blocked_ipv4(v4) {
                        return true;
                    }
                }
            }
            // RFC 2765 SIIT IPv4-translated (`::ffff:0:0:0/96`)
            if segs[0..4] == [0, 0, 0, 0] && segs[4] == 0xffff && segs[5] == 0 {
                let v4 = Ipv4Addr::from(((segs[6] as u32) << 16) | (segs[7] as u32));
                if is_blocked_ipv4(v4) {
                    return true;
                }
            }
            // 6to4 (`2002::/16`) embeds IPv4 in segments 1..2; Teredo (`2001:0000::/32`); site-local (`fec0::/10`)
            if segs[0] == 0x2002 {
                let v4 = Ipv4Addr::from(((segs[1] as u32) << 16) | (segs[2] as u32));
                if is_blocked_ipv4(v4) {
                    return true;
                }
            }
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || is_ipv6_ula(v6)
                || is_ipv6_link_local(v6)
                || (segs[0] & 0xffc0) == 0xfec0 // site-local
                || (segs[0] == 0x2001 && segs[1] == 0x0000) // Teredo
                || (segs[0] == 0x0100 && segs[1..4] == [0, 0, 0]) // RFC 6666 discard-only (`100::/64`)
                || (segs[0] == 0x2001 && segs[1] == 0x0db8) // RFC 3849 documentation (`2001:db8::/32`)
        }
    }
}

fn is_blocked_ipv4(v4: Ipv4Addr) -> bool {
    let o = v4.octets();
    v4.is_loopback()
        || v4.is_private()
        || v4.is_link_local()
        || v4.is_unspecified()
        || v4.is_broadcast()
        || v4.is_multicast()
        || (o[0] == 100 && (o[1] & 0b1100_0000) == 64) // RFC 6598 CGNAT 100.64.0.0/10
        || (o[0] == 192 && o[1] == 0 && o[2] == 0) // RFC 6890 IETF protocol assignments 192.0.0.0/24
        || (o[0] == 198 && (o[1] & 0xfe) == 18) // RFC 2544 benchmarking 198.18.0.0/15
        || o[0] >= 240 // RFC 1112 reserved 240.0.0.0/4
        || o[0] == 0 // 0.0.0.0/8
}

fn is_ipv6_ula(v6: Ipv6Addr) -> bool {
    (v6.segments()[0] & 0xfe00) == 0xfc00
}

fn is_ipv6_link_local(v6: Ipv6Addr) -> bool {
    (v6.segments()[0] & 0xffc0) == 0xfe80
}

fn is_binary_mime(mime: &str) -> bool {
    if mime.is_empty() {
        return false;
    }
    if mime.starts_with("text/")
        || mime == "application/json"
        || mime == "application/xml"
        || mime == "application/xhtml+xml"
        || mime == "application/javascript"
        || mime == "application/toml"
        || mime == "application/yaml"
        || mime == "application/x-yaml"
        || mime.ends_with("+json")
        || mime.ends_with("+xml")
    {
        return false;
    }
    mime.starts_with("image/")
        || mime.starts_with("audio/")
        || mime.starts_with("video/")
        || mime.starts_with("font/")
        || mime == "application/pdf"
        || mime == "application/octet-stream"
        || mime == "application/zip"
        || mime == "application/gzip"
}

/// Zero-dependency HTML-to-Markdown converter stripping `<script>`/`<style>`/`<svg>` noise and
/// preserving headings, paragraphs, code blocks, list items, and links cleanly.
pub fn html_to_markdown(html: &str) -> String {
    let mut out = String::with_capacity(html.len().min(32_768));
    let bytes = html.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut skip_tag: Option<&'static str> = None;
    let mut in_pre = false;
    let mut in_code = false;
    let mut active_link_href: Option<String> = None;
    let mut active_link_text = String::new();
    let mut title_text = String::new();
    let mut in_title = false;

    while i < len {
        // Inside raw-text / skipped elements (`<script>`, `<style>`, `<svg>`, `<template>`),
        // scan directly for the matching closing `</tag` without running normal tag/comment parsing
        // so inline JS like `if (a < b)` or `"<!--"` never swallows the rest of the page.
        if let Some(skip) = skip_tag {
            if let Some(end_pos) = find_closing_tag_end(html, i, skip) {
                i = end_pos;
                skip_tag = None;
            } else {
                break;
            }
            continue;
        }
        if bytes[i] == b'<' {
            let is_tag_start = i + 1 < len
                && (matches!(bytes[i + 1], b'/' | b'!' | b'?')
                    || bytes[i + 1].is_ascii_alphabetic());
            if !is_tag_start {
                if in_title {
                    title_text.push('<');
                } else {
                    let target = if active_link_href.is_some() {
                        &mut active_link_text
                    } else {
                        &mut out
                    };
                    target.push('<');
                }
                i += 1;
                continue;
            }
            // HTML comment `<!-- ... -->`
            if html[i..].starts_with("<!--") {
                if let Some(end) = html[i + 4..].find("-->") {
                    i += 4 + end + 3;
                    continue;
                }
                break;
            }
            let Some(rel_end) = find_tag_end(html, i) else {
                break;
            };
            let raw_tag = &html[i + 1..i + rel_end];
            i += rel_end + 1;

            let trimmed = raw_tag.trim();
            if trimmed.is_empty() || trimmed.starts_with('!') || trimmed.starts_with('?') {
                continue;
            }
            let is_close = trimmed.starts_with('/');
            let is_self_closing = !is_close && is_html_self_closing_tag(trimmed);
            let inner = if is_self_closing {
                trimmed.trim_end_matches('/')
            } else {
                trimmed
            }
            .trim_start_matches('/')
            .trim();
            let tag_name = inner
                .split(|c: char| c.is_ascii_whitespace() || c == '/')
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();

            // Block-level tags nested inside an `<a>` (card links: `<a><h3>Title</h3><p>Blurb</p></a>`)
            // must not emit heading markers / paragraph breaks into `out` while the
            // text itself flows into the link label; treat them as a word break in the label.
            if active_link_href.is_some() && is_link_nested_block_tag(&tag_name) {
                if !active_link_text.is_empty() && !active_link_text.ends_with(' ') {
                    active_link_text.push(' ');
                }
                continue;
            }

            if !is_close {
                match tag_name.as_str() {
                    "script" => {
                        if !is_self_closing {
                            skip_tag = Some("script");
                        }
                        continue;
                    }
                    "style" => {
                        if !is_self_closing {
                            skip_tag = Some("style");
                        }
                        continue;
                    }
                    "noscript" => {
                        if !is_self_closing {
                            skip_tag = Some("noscript");
                        }
                        continue;
                    }
                    "svg" => {
                        if !is_self_closing {
                            skip_tag = Some("svg");
                        }
                        continue;
                    }
                    "template" => {
                        if !is_self_closing {
                            skip_tag = Some("template");
                        }
                        continue;
                    }
                    "title" => {
                        if !is_self_closing {
                            in_title = true;
                            title_text.clear();
                        }
                        continue;
                    }
                    "h1" => {
                        push_block_break(&mut out);
                        out.push_str("# ");
                    }
                    "h2" => {
                        push_block_break(&mut out);
                        out.push_str("## ");
                    }
                    "h3" => {
                        push_block_break(&mut out);
                        out.push_str("### ");
                    }
                    "h4" | "h5" | "h6" => {
                        push_block_break(&mut out);
                        out.push_str("#### ");
                    }
                    "p" | "div" | "section" | "article" | "main" | "header" | "tr" => {
                        push_block_break(&mut out);
                    }
                    "br" | "hr" => {
                        out.push('\n');
                    }
                    "blockquote" => {
                        push_block_break(&mut out);
                        out.push_str("> ");
                    }
                    "li" => {
                        if !out.ends_with('\n') && !out.is_empty() {
                            out.push('\n');
                        }
                        out.push_str("- ");
                    }
                    "pre" => {
                        if !is_self_closing {
                            push_block_break(&mut out);
                            out.push_str("```\n");
                            in_pre = true;
                        }
                    }
                    "code" if !in_pre => {
                        if !is_self_closing {
                            in_code = true;
                            if active_link_href.is_some() {
                                active_link_text.push('`');
                            } else {
                                out.push('`');
                            }
                        }
                    }
                    "a" => {
                        if !is_self_closing
                            && let Some(href) = extract_attr(inner, "href")
                            && (href.starts_with("http://")
                                || href.starts_with("https://")
                                || href.starts_with('/'))
                        {
                            active_link_href = Some(href);
                            active_link_text.clear();
                        }
                    }
                    "td" | "th" => {
                        // Pretty-printed tables leave a collapsed space between `</td>` and
                        // `<td>`; that must not suppress the column separator.
                        let kept = out.trim_end_matches(' ').len();
                        if kept > 0 && !out[..kept].ends_with('\n') {
                            out.truncate(kept);
                            out.push_str(" | ");
                        }
                    }
                    _ => {}
                }
            } else {
                match tag_name.as_str() {
                    "title" => {
                        in_title = false;
                    }
                    "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "p" | "div" | "section"
                    | "article" | "main" | "blockquote" | "ul" | "ol" | "tr" => {
                        if !out.ends_with('\n') {
                            out.push('\n');
                        }
                    }
                    "pre" => {
                        if !out.ends_with('\n') {
                            out.push('\n');
                        }
                        out.push_str("```\n\n");
                        in_pre = false;
                    }
                    "code" if !in_pre && in_code => {
                        in_code = false;
                        if active_link_href.is_some() {
                            active_link_text.push('`');
                        } else {
                            out.push('`');
                        }
                    }
                    "a" => {
                        if let Some(href) = active_link_href.take() {
                            let label = active_link_text.trim();
                            if label.is_empty() {
                                out.push_str(&href);
                            } else if label == href {
                                out.push_str(label);
                            } else {
                                out.push_str(&format!("[{label}]({href})"));
                            }
                            active_link_text.clear();
                        }
                    }
                    _ => {}
                }
            }
            continue;
        }

        // Plain text span up to next `<`.
        let next_lt = html[i..].find('<').map_or(len, |off| i + off);
        let raw_chunk = &html[i..next_lt];
        i = next_lt;

        if skip_tag.is_some() {
            continue;
        }
        let decoded = decode_html_entities(raw_chunk);
        if in_title {
            title_text.push_str(&decoded);
            continue;
        }
        let target = if active_link_href.is_some() {
            &mut active_link_text
        } else {
            &mut out
        };
        if in_pre {
            target.push_str(&decoded);
        } else {
            push_collapsed_whitespace(target, &decoded);
        }
    }

    if let Some(href) = active_link_href.take() {
        let label = active_link_text.trim();
        if !label.is_empty() {
            out.push_str(&format!("[{label}]({href})"));
        }
    }

    let cleaned = normalize_markdown_lines(&out);
    let title = title_text.split_whitespace().collect::<Vec<_>>().join(" ");
    if !title.is_empty() && !cleaned.starts_with(&format!("# {title}")) {
        if cleaned.is_empty() {
            format!("# {title}")
        } else {
            format!("# {title}\n\n{cleaned}")
        }
    } else {
        cleaned
    }
}

fn is_html_self_closing_tag(trimmed: &str) -> bool {
    let Some(before) = trimmed.strip_suffix('/') else {
        return false;
    };
    if before.is_empty() {
        return false;
    }
    let mut quote: Option<u8> = None;
    let mut token_has_eq = false;
    for b in before.bytes() {
        if let Some(q) = quote {
            if b == q {
                quote = None;
            }
        } else {
            match b {
                b'"' | b'\'' => quote = Some(b),
                b if b.is_ascii_whitespace() => token_has_eq = false,
                b'=' => token_has_eq = true,
                _ => {}
            }
        }
    }
    if quote.is_some() {
        return false;
    }
    let last = *before.as_bytes().last().unwrap();
    if last.is_ascii_whitespace() || last == b'"' || last == b'\'' {
        return true;
    }
    !token_has_eq
}

fn push_block_break(out: &mut String) {
    if out.is_empty() {
        return;
    }
    // `<li><p>…` / `<blockquote><p>…`: the marker was just written, so keep the
    // block's text on the marker line instead of orphaning `- ` / `> `.
    let last_line = out.rsplit('\n').next().unwrap_or("");
    if last_line.ends_with(' ') && last_line.trim_end().chars().all(|c| matches!(c, '-' | '>' | ' ')) {
        return;
    }
    if out.ends_with("\n\n") {
        return;
    }
    if out.ends_with('\n') {
        out.push('\n');
    } else {
        out.push_str("\n\n");
    }
}

fn is_link_nested_block_tag(tag: &str) -> bool {
    matches!(
        tag,
        "h1" | "h2"
            | "h3"
            | "h4"
            | "h5"
            | "h6"
            | "p"
            | "div"
            | "section"
            | "article"
            | "main"
            | "header"
            | "blockquote"
            | "li"
            | "br"
            | "hr"
    )
}

fn push_collapsed_whitespace(out: &mut String, text: &str) {
    let mut prev_space = out.is_empty()
        || out.ends_with(' ')
        || out.ends_with('\n')
        || out.ends_with('\t');
    for ch in text.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
}

fn normalize_markdown_lines(raw: &str) -> String {
    let mut lines: Vec<&str> = Vec::new();
    let mut blank_run = 0usize;
    for line in raw.lines() {
        let trimmed_end = line.trim_end();
        if trimmed_end.trim().is_empty() {
            blank_run += 1;
            if blank_run <= 1 && !lines.is_empty() {
                lines.push("");
            }
        } else {
            blank_run = 0;
            lines.push(trimmed_end);
        }
    }
    while lines.last().is_some_and(|l| l.is_empty()) {
        lines.pop();
    }
    lines.join("\n")
}

fn find_closing_tag_end(html: &str, from: usize, tag: &str) -> Option<usize> {
    let bytes = html.as_bytes();
    let tag_bytes = tag.as_bytes();
    let len = bytes.len();
    let mut i = from;
    while i + 2 + tag_bytes.len() <= len {
        if bytes[i] == b'<'
            && bytes[i + 1] == b'/'
            && bytes[i + 2..i + 2 + tag_bytes.len()].eq_ignore_ascii_case(tag_bytes)
        {
            let after = i + 2 + tag_bytes.len();
            if after < len && (bytes[after] == b'>' || bytes[after].is_ascii_whitespace()) {
                if let Some(rel_gt) = html[after..].find('>') {
                    return Some(after + rel_gt + 1);
                }
                return None;
            }
        }
        i += 1;
    }
    None
}

/// Finds the closing `>` of an HTML tag starting at `open_pos` (`'<'`), skipping `>` inside
/// quoted attribute values. Bounds quote scanning to avoid O(N²) behavior on unclosed quotes.
fn find_tag_end(html: &str, open_pos: usize) -> Option<usize> {
    const MAX_TAG_SCAN_BYTES: usize = 16 * 1024;
    let slice = &html[open_pos..];
    let bytes = slice.as_bytes();
    let limit = bytes.len().min(MAX_TAG_SCAN_BYTES);
    let mut quote: Option<u8> = None;
    let mut j = 1usize;
    while j < limit {
        let b = bytes[j];
        match quote {
            Some(q) => {
                if b == q {
                    quote = None;
                }
            }
            None => match b {
                b'>' => return Some(j),
                b'"' | b'\'' => quote = Some(b),
                _ => {}
            },
        }
        j += 1;
    }
    slice.find('>')
}

pub(super) fn extract_attr(tag_inner: &str, attr_name: &str) -> Option<String> {
    let bytes = tag_inner.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    // Skip leading whitespace and the tag name itself.
    while i < len && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    while i < len && !bytes[i].is_ascii_whitespace() && bytes[i] != b'/' {
        i += 1;
    }

    while i < len {
        while i < len && (bytes[i].is_ascii_whitespace() || bytes[i] == b'/') {
            i += 1;
        }
        if i >= len {
            break;
        }
        let name_start = i;
        while i < len
            && !bytes[i].is_ascii_whitespace()
            && bytes[i] != b'='
            && bytes[i] != b'/'
        {
            i += 1;
        }
        let name = &tag_inner[name_start..i];
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len || bytes[i] != b'=' {
            // Boolean attribute without `=value`.
            continue;
        }
        i += 1; // consume '='
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len {
            break;
        }
        let (val_slice, is_quoted) = if bytes[i] == b'"' || bytes[i] == b'\'' {
            let q = bytes[i];
            i += 1;
            let val_start = i;
            let Some(rel_end) = tag_inner[val_start..].find(q as char) else {
                break;
            };
            let val_end = val_start + rel_end;
            i = val_end + 1;
            (&tag_inner[val_start..val_end], true)
        } else {
            let val_start = i;
            while i < len && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            (&tag_inner[val_start..i], false)
        };

        if name.eq_ignore_ascii_case(attr_name) {
            return (is_quoted || !val_slice.is_empty()).then(|| decode_html_entities(val_slice));
        }
    }
    None
}

pub(super) fn decode_html_entities(input: &str) -> String {
    if !input.contains('&') {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        // Bound the `;` scan to 13 bytes (12-byte entity name + `;`) so adversarial inputs with
        // many `&` and no `;` stay O(N) instead of O(N²).
        let search_len = after.len().min(13);
        if let Some(semi) = after.as_bytes()[..search_len].iter().position(|&b| b == b';') {
            let entity = &after[..semi];
            let replacement = match entity {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" | "#39" => Some('\''),
                "nbsp" => Some(' '),
                "ndash" => Some('–'),
                "mdash" => Some('—'),
                "hellip" => Some('…'),
                _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                    u32::from_str_radix(&entity[2..], 16)
                        .ok()
                        .and_then(char::from_u32)
                }
                _ if entity.starts_with('#') => {
                    entity[1..].parse::<u32>().ok().and_then(char::from_u32)
                }
                _ => None,
            };
            if let Some(ch) = replacement {
                out.push(ch);
                rest = &after[semi + 1..];
                continue;
            }
        }
        out.push('&');
        rest = after;
    }
    out.push_str(rest);
    out
}

pub(super) use crate::wait_cancelled;

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn blocks_private_loopback_link_local_and_metadata_ips() {
        assert!(is_blocked_ip("127.0.0.1".parse().unwrap()));
        assert!(is_blocked_ip("10.0.0.1".parse().unwrap()));
        assert!(is_blocked_ip("172.16.5.1".parse().unwrap()));
        assert!(is_blocked_ip("192.168.1.1".parse().unwrap()));
        assert!(is_blocked_ip("169.254.169.254".parse().unwrap()));
        assert!(is_blocked_ip("100.64.0.1".parse().unwrap()));
        assert!(is_blocked_ip("::1".parse().unwrap()));
        assert!(is_blocked_ip("fc00::1".parse().unwrap()));
        assert!(is_blocked_ip("fe80::1".parse().unwrap()));
        assert!(is_blocked_ip("::ffff:127.0.0.1".parse().unwrap()));

        assert!(!is_blocked_ip("1.1.1.1".parse().unwrap()));
        assert!(!is_blocked_ip("93.184.216.34".parse().unwrap()));
        assert!(!is_blocked_ip("2606:2800:220:1:248:1893:25c8:1946".parse().unwrap()));
    }

    #[test]
    fn converts_html_to_clean_markdown_stripping_scripts_and_styles() {
        let html = r#"<!doctype html>
<html>
<head>
  <title>Entropy &amp; Docs</title>
  <style>body { color: red; }</style>
  <script>console.log("secret");</script>
</head>
<body>
  <h2>Overview</h2>
  <p>Read <a href="https://example.com/guide">the guide</a> and run <code>cargo test</code>.</p>
  <ul><li>Fast &mdash; local first</li><li>Low context</li></ul>
  <pre>fn main() { println!("hi"); }</pre>
</body>
</html>"#;
        let md = html_to_markdown(html);
        assert!(md.starts_with("# Entropy & Docs\n\n"), "{md}");
        assert!(md.contains("## Overview"), "{md}");
        assert!(md.contains("[the guide](https://example.com/guide)"), "{md}");
        assert!(md.contains("`cargo test`"), "{md}");
        assert!(md.contains("- Fast — local first"), "{md}");
        assert!(md.contains("```\nfn main() { println!(\"hi\"); }\n```"), "{md}");
        assert!(!md.contains("console.log"), "{md}");
        assert!(!md.contains("color: red"), "{md}");
    }

    #[tokio::test]
    async fn web_fetch_rejects_localhost_by_default_and_fetches_html_when_allowed() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut buf = [0u8; 2048];
                let _ = sock.read(&mut buf).await;
                let body = "<html><head><title>Local Test</title></head><body><p>Hello from test.</p></body></html>";
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.shutdown().await;
            }
        });

        let url = format!("http://{addr}/docs");
        let strict = WebFetchProvider::default();
        let blocked = strict
            .run(
                "web_fetch",
                &json!({ "url": url }).to_string(),
                watch::channel(false).1,
                None,
            )
            .await;
        assert!(blocked.contains("Error: refused"), "{blocked}");

        let test_provider = WebFetchProvider::allowing_private_hosts(8_000);
        let fetched = test_provider
            .run(
                "web_fetch",
                &json!({ "url": url }).to_string(),
                watch::channel(false).1,
                None,
            )
            .await;
        assert!(fetched.contains("HTTP 200"), "{fetched}");
        assert!(fetched.contains("# Local Test"), "{fetched}");
        assert!(fetched.contains("Hello from test."), "{fetched}");

        server.await.unwrap();
    }

    #[test]
    fn html_to_markdown_does_not_truncate_on_less_than_or_comment_inside_script() {
        let html = "<html><head><script>if (a < b) { const x = '<!--'; }</script></head><body><h1>Docs</h1><p>Visible after script.</p></body></html>";
        let md = html_to_markdown(html);
        assert!(md.contains("# Docs"), "missing heading after script: {md}");
        assert!(
            md.contains("Visible after script."),
            "missing body after script: {md}"
        );
    }

    #[tokio::test]
    async fn web_fetch_rejects_embedded_credentials_and_sanitizes_direct_output() {
        let provider = WebFetchProvider::allowing_private_hosts(8_000);
        let rejected = provider
            .run(
                "web_fetch",
                r#"{"url":"https://user:supersecret@example.com/path"}"#,
                watch::channel(false).1,
                None,
            )
            .await;
        assert!(rejected.contains("embedded credentials"), "{rejected}");
        assert!(!rejected.contains("supersecret"), "{rejected}");

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut buf = [0u8; 2048];
                let _ = sock.read(&mut buf).await;
                let body = "hello \x1b[31mred\x1b[0m \u{202E}bidi";
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.shutdown().await;
            }
        });
        let out = provider
            .run(
                "web_fetch",
                &json!({ "url": format!("http://{addr}/plain") }).to_string(),
                watch::channel(false).1,
                None,
            )
            .await;
        assert!(out.contains("hello") && out.contains("red"), "expected fetched body: {out:?}");
        assert!(!out.contains('\x1b'), "ANSI escape leaked: {out:?}");
        assert!(!out.contains('\u{202E}'), "bidi override leaked: {out:?}");
        tokio::time::timeout(Duration::from_secs(5), server)
            .await
            .expect("mock server timed out waiting for connection")
            .unwrap();
    }

    #[test]
    fn html_to_markdown_ignores_self_closing_title_pre_code_and_anchor() {
        let md = html_to_markdown(
            "<html><head><title/></head><body><h2>Docs</h2><pre/><code/><a href=\"https://example.com\"/><p>Hello</p></body></html>",
        );
        assert!(md.contains("## Docs"), "heading lost to self-closing <title/>: {md:?}");
        assert!(md.contains("Hello"), "body lost to self-closing tags: {md:?}");
        assert!(!md.contains("```"), "self-closing <pre/> opened unclosed fence: {md:?}");
    }

    #[test]
    fn decode_html_entities_is_linear_on_unterminated_ampersands() {
        let mut input = "&".repeat(100_000);
        input.push_str("&amp;&lt;&#x41;&#66;");
        let out = decode_html_entities(&input);
        assert!(out.ends_with("&<AB"));
        assert_eq!(out.len(), 100_000 + 4);
    }

    #[test]
    fn html_to_markdown_preserves_prose_with_unescaped_less_than() {
        let html = "<html><body><p>Check x < y and trailing <</p><p>Also a < b > c stays intact.</p><pre>if (x < y && y > z) {}</pre><p><a href=\"https://example.com\">x < y</a> After.</p></body></html>";
        let md = html_to_markdown(html);
        assert!(md.contains("Check x < y and trailing <"), "truncated on x < y: {md:?}");
        assert!(
            md.contains("Also a < b > c stays intact."),
            "swallowed a < b > c: {md:?}"
        );
        assert!(
            md.contains("if (x < y && y > z) {}"),
            "truncated pre block: {md:?}"
        );
        assert!(
            md.contains("[x < y](https://example.com)"),
            "truncated link text: {md:?}"
        );
        assert!(md.contains("After."), "lost trailing paragraph: {md:?}");
    }

    #[test]
    fn ssrf_safe_http_client_is_cached_and_validate_url_target_blocks_private_targets() {
        assert!(std::ptr::eq(
            ssrf_safe_http_client().unwrap(),
            ssrf_safe_http_client().unwrap()
        ));
        assert!(std::ptr::eq(
            direct_http_client().unwrap(),
            direct_http_client().unwrap()
        ));

        for blocked in [
            "http://127.0.0.1/admin",
            "http://[::1]/admin",
            "http://169.254.169.254/latest/meta-data/",
            "http://localhost:8080/",
            "http://service.internal/api",
            "file:///etc/passwd",
        ] {
            let url = reqwest::Url::parse(blocked).unwrap();
            assert!(
                validate_url_target(&url, false).is_err(),
                "expected `{blocked}` to be refused"
            );
        }

        let public_url = reqwest::Url::parse("https://example.com/docs").unwrap();
        assert!(validate_url_target(&public_url, false).is_ok());

        let local_url = reqwest::Url::parse("http://127.0.0.1:8080/health").unwrap();
        assert!(validate_url_target(&local_url, true).is_ok());
    }

    #[test]
    fn html_attr_and_quoted_gt_tag_boundaries_parse_accurately() {
        let tag = r#"a title="see href=bad" href = "https://good.example/path""#;
        assert_eq!(
            extract_attr(tag, "href").as_deref(),
            Some("https://good.example/path")
        );
        let md = html_to_markdown(
            r#"<p><a title="a > b" href="https://good.example/docs">Read</a></p>"#,
        );
        assert!(
            md.contains("[Read](https://good.example/docs)"),
            "expected clean link in markdown: {md:?}"
        );
        assert!(!md.contains("href="), "raw html attribute leaked: {md:?}");
    }

    #[test]
    fn html_to_markdown_keeps_cell_separators_in_pretty_printed_tables() {
        let md = html_to_markdown(
            "<table>\n  <tr>\n    <th>Key</th>\n    <th>Default</th>\n  </tr>\n  <tr>\n    <td>timeout</td>\n    <td>30</td>\n  </tr>\n</table>",
        );
        assert!(md.contains("Key | Default"), "{md:?}");
        assert!(md.contains("timeout | 30"), "{md:?}");
        assert_eq!(
            html_to_markdown("<table><tr><td>a</td><td>b</td></tr></table>"),
            "a | b"
        );
    }

    #[test]
    fn html_to_markdown_keeps_block_content_on_list_and_quote_markers() {
        let md = html_to_markdown(
            "<ul><li><p>First item</p></li><li><p>Second item</p></li></ul><blockquote><p>Quoted</p></blockquote>",
        );
        assert!(md.contains("- First item\n- Second item"), "{md:?}");
        assert!(md.contains("> Quoted"), "{md:?}");
        assert!(!md.contains("-\n"), "{md:?}");
    }

    #[test]
    fn html_to_markdown_block_tags_inside_links_stay_in_the_label() {
        let md = html_to_markdown(
            r#"<p>Latest:</p><a href="/post/1"><h3>Card Title</h3><p>Card description</p></a>"#,
        );
        assert!(
            md.contains("[Card Title Card description](/post/1)"),
            "{md:?}"
        );
        assert!(!md.contains("###"), "{md:?}");
    }

    #[test]
    fn html_to_markdown_unquoted_trailing_slash_urls_are_not_self_closing() {
        let md = html_to_markdown(
            r#"<p><a href=https://example.com/>Docs</a></p><script src=https://cdn.example.com/a/>var secret = 1;</script><p>End</p>"#,
        );
        assert!(
            md.contains("[Docs](https://example.com/)"),
            "unquoted trailing-slash href must preserve full URL and link text: {md:?}"
        );
        assert!(
            !md.contains("var secret"),
            "script tag with unquoted trailing-slash src must still skip script body: {md:?}"
        );
        assert!(md.contains("End"), "trailing content lost: {md:?}");
    }
}
