//! Optional zero-idle-cost `web_fetch` [`ToolProvider`] for bounded HTTP/HTTPS retrieval.
//!
//! Disabled by default (0 prompt/schema tokens when off, and automatically disabled under
//! offline `SandboxMode::Workspace`). Enforces SSRF protection (blocking loopback, private,
//! link-local, CGNAT, ULA, and cloud-metadata IPs on initial requests and every redirect hop),
//! download byte caps, cancellation, and zero-dependency HTML-to-Markdown conversion.

use std::future::Future;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::pin::Pin;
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

/// Built-in opt-in `web_fetch` [`ToolProvider`].
#[derive(Debug, Clone)]
pub struct WebFetchProvider {
    default_max_chars: usize,
    allow_private_hosts: bool,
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
        }
    }

    #[cfg(test)]
    pub(crate) fn allowing_private_hosts(default_max_chars: usize) -> Self {
        Self {
            default_max_chars: default_max_chars.clamp(1_000, HARD_WEB_FETCH_MAX_CHARS),
            allow_private_hosts: true,
        }
    }
}

impl ToolProvider for WebFetchProvider {
    fn definitions(&self) -> Vec<Value> {
        vec![json!({
            "type": "function",
            "function": {
                "name": "web_fetch",
                "description": "Fetch an HTTP/HTTPS URL and return readable markdown/text (bounded).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": { "type": "string", "description": "http:// or https:// URL" },
                        "max_chars": { "type": "integer", "description": "Max output chars (default 12000, max 30000)" }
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
        .map_err(|e| format!("invalid URL `{raw_url}`: {e}"))?;

    for hop in 0..=MAX_REDIRECT_HOPS {
        let pinned = tokio::select! {
            r = tokio::time::timeout(WEB_FETCH_TIMEOUT, validate_url_target(&current, allow_private)) => {
                r.map_err(|_| format!("DNS resolution timed out for {}", current))??
            }
            _ = wait_cancelled(&mut cancel) => return Err("cancelled".into()),
        };

        let mut builder = reqwest::Client::builder()
            .timeout(WEB_FETCH_TIMEOUT)
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy()
            .user_agent(concat!("entropy/", env!("CARGO_PKG_VERSION")));
        if let Some((ref host, ref addrs)) = pinned {
            builder = builder.resolve_to_addrs(host, addrs);
        }
        let client = builder
            .build()
            .map_err(|e| format!("failed to build HTTP client: {e}"))?;

        let req_fut = client
            .get(current.clone())
            .header(
                reqwest::header::ACCEPT,
                "text/markdown, text/html;q=0.9, application/json;q=0.8, text/plain;q=0.7, */*;q=0.1",
            )
            .send();

        let resp = tokio::select! {
            r = req_fut => r.map_err(|e| format!("fetching {}: {e}", current))?,
            _ = wait_cancelled(&mut cancel) => return Err("cancelled".into()),
        };

        let status = resp.status();
        if status.is_redirection() {
            if hop >= MAX_REDIRECT_HOPS {
                return Err(format!("too many redirects (>{MAX_REDIRECT_HOPS}) fetching {raw_url}"));
            }
            let Some(loc) = resp
                .headers()
                .get(reqwest::header::LOCATION)
                .and_then(|v| v.to_str().ok())
            else {
                return Err(format!("redirect ({status}) without Location header from {current}"));
            };
            current = current
                .join(loc)
                .map_err(|e| format!("invalid redirect target `{loc}`: {e}"))?;
            continue;
        }

        if !status.is_success() {
            return Err(format!(
                "HTTP {} {} from {}",
                status.as_u16(),
                status.canonical_reason().unwrap_or(""),
                current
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
                "unsupported binary content type `{mime}` from {current} (web_fetch supports text, HTML, Markdown, and JSON)"
            ));
        }

        let mut resp = resp;
        let mut bytes: Vec<u8> = Vec::new();
        let mut truncated_download = false;
        loop {
            let chunk = tokio::select! {
                c = resp.chunk() => c.map_err(|e| format!("reading body from {current}: {e}"))?,
                _ = wait_cancelled(&mut cancel) => return Err("cancelled".into()),
            };
            let Some(chunk) = chunk else { break };
            let remaining = MAX_DOWNLOAD_BYTES.saturating_sub(bytes.len());
            if chunk.len() > remaining {
                bytes.extend_from_slice(&chunk[..remaining]);
                truncated_download = true;
                break;
            }
            bytes.extend_from_slice(&chunk);
        }

        if bytes[..bytes.len().min(4096)].contains(&0) {
            return Err(format!(
                "response from {current} appears to be binary ({} bytes)",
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
            html_to_markdown(&raw_text)
        } else {
            raw_text.trim().to_string()
        };

        let header = format!(
            "[web_fetch {} — HTTP {} · {}{}]\n",
            current,
            status.as_u16(),
            if mime.is_empty() { "text" } else { &mime },
            if truncated_download { " · download capped at 2 MiB" } else { "" }
        );
        let body_budget = max_chars.saturating_sub(header.len()).max(256);
        let body = if rendered.is_empty() {
            "(empty body)".to_string()
        } else {
            clip(&rendered, body_budget)
        };
        return Ok(format!("{header}{body}"));
    }

    Err(format!("too many redirects fetching {raw_url}"))
}

async fn validate_url_target(
    url: &reqwest::Url,
    allow_private: bool,
) -> Result<Option<(String, Vec<std::net::SocketAddr>)>, String> {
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
        if let Ok(ip) = host.trim_matches(['[', ']']).parse::<IpAddr>() {
            if is_blocked_ip(ip) {
                return Err(format!("refused private/loopback IP `{ip}`"));
            }
            return Ok(None);
        }
        let port = url.port_or_known_default().unwrap_or(80);
        let addrs: Vec<std::net::SocketAddr> = tokio::net::lookup_host((host, port))
            .await
            .map_err(|e| format!("DNS resolution failed for `{host}`: {e}"))?
            .collect();
        if addrs.is_empty() {
            return Err(format!("DNS resolution returned no addresses for `{host}`"));
        }
        for addr in &addrs {
            if is_blocked_ip(addr.ip()) {
                return Err(format!(
                    "refused host `{host}` resolving to private/loopback IP `{}`",
                    addr.ip()
                ));
            }
        }
        return Ok(Some((host.to_string(), addrs)));
    }
    Ok(None)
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
        if bytes[i] == b'<' {
            // HTML comment `<!-- ... -->`
            if html[i..].starts_with("<!--") {
                if let Some(end) = html[i + 4..].find("-->") {
                    i += 4 + end + 3;
                    continue;
                }
                break;
            }
            let Some(rel_end) = html[i..].find('>') else {
                break;
            };
            let raw_tag = &html[i + 1..i + rel_end];
            i += rel_end + 1;

            let trimmed = raw_tag.trim();
            if trimmed.is_empty() || trimmed.starts_with('!') || trimmed.starts_with('?') {
                continue;
            }
            let is_close = trimmed.starts_with('/');
            let is_self_closing = !is_close && trimmed.ends_with('/');
            let inner = trimmed.trim_start_matches('/').trim_end_matches('/').trim();
            let tag_name = inner
                .split(|c: char| c.is_ascii_whitespace() || c == '/')
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();

            if let Some(skip) = skip_tag {
                if is_close && tag_name == skip {
                    skip_tag = None;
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
                        in_title = true;
                        title_text.clear();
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
                        push_block_break(&mut out);
                        out.push_str("```\n");
                        in_pre = true;
                    }
                    "code" if !in_pre => {
                        in_code = true;
                        if active_link_href.is_some() {
                            active_link_text.push('`');
                        } else {
                            out.push('`');
                        }
                    }
                    "a" => {
                        if let Some(href) = extract_attr(inner, "href")
                            && (href.starts_with("http://")
                                || href.starts_with("https://")
                                || href.starts_with('/'))
                        {
                            active_link_href = Some(href);
                            active_link_text.clear();
                        }
                    }
                    "td" | "th"
                        if !out.ends_with('\n') && !out.ends_with(' ') && !out.is_empty() =>
                    {
                        out.push_str(" | ");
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

fn push_block_break(out: &mut String) {
    if out.is_empty() {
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

fn extract_attr(tag_inner: &str, attr_name: &str) -> Option<String> {
    let lower = tag_inner.to_ascii_lowercase();
    let needle = format!("{attr_name}=");
    let mut search_from = 0usize;
    let pos = loop {
        let off = lower[search_from..].find(&needle)?;
        let candidate = search_from + off;
        let boundary_ok = candidate == 0
            || lower.as_bytes()[candidate - 1].is_ascii_whitespace();
        if boundary_ok {
            break candidate;
        }
        search_from = candidate + 1;
    };
    let rest = tag_inner[pos + needle.len()..].trim_start();
    if let Some(quoted) = rest.strip_prefix('"') {
        let end = quoted.find('"')?;
        Some(decode_html_entities(&quoted[..end]))
    } else if let Some(quoted) = rest.strip_prefix('\'') {
        let end = quoted.find('\'')?;
        Some(decode_html_entities(&quoted[..end]))
    } else {
        let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
        let val = &rest[..end];
        (!val.is_empty()).then(|| decode_html_entities(val))
    }
}

fn decode_html_entities(input: &str) -> String {
    if !input.contains('&') {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        if let Some(semi) = after.find(';').filter(|&p| p <= 12) {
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

async fn wait_cancelled(rx: &mut watch::Receiver<bool>) {
    if *rx.borrow() {
        return;
    }
    loop {
        match rx.changed().await {
            Ok(()) if *rx.borrow() => return,
            Ok(()) => {}
            Err(_) => std::future::pending::<()>().await,
        }
    }
}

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
}
