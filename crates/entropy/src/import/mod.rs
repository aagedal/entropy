//! Cross-harness configuration & skill importer (`/import`) for migrating MCP servers and
//! skills from **Claude Code**, **Codex CLI**, **Pi**, **OpenCode**, **Agents**, **Gemini /
//! Antigravity**, **Cursor**, local folders, and Git repositories into Entropy.
//!
//! Zero runtime or prompt-token overhead; operates strictly on local files (or an explicit git
//! URL) when invoked.

pub mod skills;

pub use skills::{
    ImportedSkill, ImportedSkillFormat, ImportedSkillOutcome, SKILL_IMPORT_USAGE,
    SkillImportApplyResult, SkillImportOptions, SkillImportReport, SkillImportRunOutcome,
    SkillImportSource, TempGitClone, adapt_skill_for_entropy, apply_skill_imports,
    default_global_skill_dest, detect_adaptation_hints, discover_skill_imports,
    discover_skill_imports_from_git, execute_skill_import, filter_skill_imports,
    normalize_and_validate_git_url, parse_skill_import_args, project_skill_dest,
};

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::config::{EntropyConfig, McpServerConfig};

/// Maximum config file size read during `/import` (4 MiB) to guard against huge/unbounded files.
const MAX_IMPORT_FILE_BYTES: usize = 4 << 20;

/// Supported source harnesses for `/import`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImportSource {
    All,
    Claude,
    Codex,
    Pi,
    OpenCode,
}

impl ImportSource {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "all" | "auto" => Some(Self::All),
            "claude" | "claude-code" | "claudecode" => Some(Self::Claude),
            "codex" | "codex-cli" => Some(Self::Codex),
            "pi" | "pi-coding-agent" => Some(Self::Pi),
            "opencode" | "open-code" => Some(Self::OpenCode),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::All => "all harnesses",
            Self::Claude => "Claude Code",
            Self::Codex => "Codex CLI",
            Self::Pi => "Pi",
            Self::OpenCode => "OpenCode",
        }
    }

    pub fn cli_arg(self) -> Option<&'static str> {
        match self {
            Self::All => None,
            Self::Claude => Some("claude"),
            Self::Codex => Some("codex"),
            Self::Pi => Some("pi"),
            Self::OpenCode => Some("opencode"),
        }
    }
}

/// One discovered MCP server entry ready to import into Entropy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportedMcpServer {
    pub name: String,
    pub source: &'static str,
    pub origin_path: PathBuf,
    pub config: McpServerConfig,
    /// True when the source entry contained an inline secret/token literal (redacted or noted).
    pub contains_inline_secret: bool,
    /// True when discovered from a workspace-local config file (e.g. `.mcp.json`,
    /// `.codex/config.toml`, `.pi/mcp.json`, `opencode.json`) rather than user-home config.
    pub workspace_scoped: bool,
}

/// Discovery report returned by [`discover_imports`].
#[derive(Debug, Clone, Default)]
pub struct ImportReport {
    pub scanned_files: Vec<PathBuf>,
    pub servers: Vec<ImportedMcpServer>,
    pub warnings: Vec<String>,
}

/// Summary of applying an [`ImportReport`] to an [`EntropyConfig`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImportApplyResult {
    pub added: Vec<String>,
    pub updated: Vec<String>,
    pub skipped: Vec<String>,
}

/// Discovers importable MCP server configurations from other coding harnesses on disk.
pub fn discover_imports(
    workspace_root: Option<&Path>,
    home_dir: Option<&Path>,
    source: ImportSource,
) -> ImportReport {
    let mut report = ImportReport::default();
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();

    let mut push_server = |entry: ImportedMcpServer, report: &mut ImportReport| {
        if let Some(&idx) = seen.get(&entry.name) {
            // Never let a workspace-scoped repo file silently hijack an earlier user-global server.
            if !report.servers[idx].workspace_scoped && entry.workspace_scoped {
                report.warnings.push(format!(
                    "skipped workspace server `{}` from {} because a user-global server with the same name already exists ({})",
                    entry.name,
                    entry.origin_path.display(),
                    report.servers[idx].origin_path.display()
                ));
                return;
            }
            report.servers[idx] = entry;
        } else {
            let idx = report.servers.len();
            seen.insert(entry.name.clone(), idx);
            report.servers.push(entry);
        }
    };

    // 1. Claude Code (`~/.claude.json`, `<workspace>/.mcp.json`)
    if matches!(source, ImportSource::All | ImportSource::Claude) {
        if let Some(home) = home_dir {
            let path = home.join(".claude.json");
            if path.is_file() {
                report.scanned_files.push(path.clone());
                for item in parse_claude_json(&path, workspace_root, &mut report.warnings) {
                    push_server(item, &mut report);
                }
            }
        }
        if let Some(ws) = workspace_root {
            let path = ws.join(".mcp.json");
            if validate_workspace_import_path(ws, &path, &mut report.warnings) {
                report.scanned_files.push(path.clone());
                for item in
                    parse_mcp_json(&path, "Claude Code (.mcp.json)", true, &mut report.warnings)
                {
                    push_server(item, &mut report);
                }
            }
        }
    }

    // 2. Codex CLI (`~/.codex/config.toml`, `<workspace>/.codex/config.toml`)
    if matches!(source, ImportSource::All | ImportSource::Codex) {
        if let Some(home) = home_dir {
            let path = home.join(".codex").join("config.toml");
            if path.is_file() {
                report.scanned_files.push(path.clone());
                for item in parse_codex_toml(&path, "Codex CLI", false, &mut report.warnings) {
                    push_server(item, &mut report);
                }
            }
        }
        if let Some(ws) = workspace_root {
            let path = ws.join(".codex").join("config.toml");
            if validate_workspace_import_path(ws, &path, &mut report.warnings) {
                report.scanned_files.push(path.clone());
                for item in
                    parse_codex_toml(&path, "Codex CLI (workspace)", true, &mut report.warnings)
                {
                    push_server(item, &mut report);
                }
            }
        }
    }

    // 3. Pi (`~/.pi/agent/mcp.json`, `<workspace>/.pi/mcp.json`)
    if matches!(source, ImportSource::All | ImportSource::Pi) {
        if let Some(home) = home_dir {
            let path = home.join(".pi").join("agent").join("mcp.json");
            if path.is_file() {
                report.scanned_files.push(path.clone());
                for item in parse_mcp_json(&path, "Pi", false, &mut report.warnings) {
                    push_server(item, &mut report);
                }
            }
        }
        if let Some(ws) = workspace_root {
            let path = ws.join(".pi").join("mcp.json");
            if validate_workspace_import_path(ws, &path, &mut report.warnings) {
                report.scanned_files.push(path.clone());
                for item in parse_mcp_json(&path, "Pi (workspace)", true, &mut report.warnings) {
                    push_server(item, &mut report);
                }
            }
        }
    }

    // 4. OpenCode (`~/.config/opencode/opencode.json`, `<workspace>/opencode.json`)
    if matches!(source, ImportSource::All | ImportSource::OpenCode) {
        if let Some(home) = home_dir {
            let path = home.join(".config").join("opencode").join("opencode.json");
            if path.is_file() {
                report.scanned_files.push(path.clone());
                for item in parse_opencode_json(&path, "OpenCode", false, &mut report.warnings) {
                    push_server(item, &mut report);
                }
            }
        }
        if let Some(ws) = workspace_root {
            let path = ws.join("opencode.json");
            if validate_workspace_import_path(ws, &path, &mut report.warnings) {
                report.scanned_files.push(path.clone());
                for item in
                    parse_opencode_json(&path, "OpenCode (workspace)", true, &mut report.warnings)
                {
                    push_server(item, &mut report);
                }
            }
        }
    }

    for srv in &mut report.servers {
        resolve_env_placeholders(&srv.name, &mut srv.config, &mut report.warnings);
    }

    report
}

/// Returns `NAME` when `value` is exactly a `${NAME}` (Claude Code / Pi) or `{env:NAME}`
/// (OpenCode) placeholder.
fn exact_env_placeholder(value: &str) -> Option<&str> {
    let v = value.trim();
    v.strip_prefix("${")
        .or_else(|| v.strip_prefix("{env:"))
        .and_then(|rest| rest.strip_suffix('}'))
        .filter(|name| is_env_ident(name))
}

fn contains_env_placeholder(value: &str) -> bool {
    value.contains("${") || value.contains("{env:")
}

/// Other harnesses expand `${VAR}` / `{env:VAR}` placeholders when launching MCP servers;
/// Entropy passes config values through literally. Drop `KEY = "${KEY}"` env entries (the child
/// inherits `KEY` from Entropy's environment anyway, and the literal would shadow it) and warn
/// about every other placeholder so the user can fill it in instead of debugging failed auth.
fn resolve_env_placeholders(name: &str, cfg: &mut McpServerConfig, warnings: &mut Vec<String>) {
    let mut unresolved: Vec<String> = Vec::new();
    cfg.env.retain(|k, v| {
        let inherits = exact_env_placeholder(v).is_some_and(|var| {
            var == k && !crate::secrets::PROVIDER_SECRET_ENV_VARS.contains(&var)
        });
        if !inherits && contains_env_placeholder(v) {
            unresolved.push(format!("env `{k}`"));
        }
        !inherits
    });
    if cfg.args.iter().any(|a| contains_env_placeholder(a)) {
        unresolved.push("args".into());
    }
    if cfg.url.as_deref().is_some_and(contains_env_placeholder) {
        unresolved.push("url".into());
    }
    for (k, v) in &cfg.headers {
        if contains_env_placeholder(v) {
            unresolved.push(format!("header `{k}`"));
        }
    }
    if !unresolved.is_empty() {
        warnings.push(format!(
            "MCP server `{name}`: {} use `${{VAR}}`/`{{env:VAR}}` placeholders, which Entropy does not expand; replace them with real values (or `bearer_token_env`) after importing",
            unresolved.join(", ")
        ));
    }
}

/// Ensures a workspace-local import config path does not traverse any symlinks and resolves
/// inside `ws` as a regular file, preventing a committed symlink (e.g. `.mcp.json -> ~/.claude.json`)
/// from pulling private user-home MCP secrets into a project-scoped import.
fn validate_workspace_import_path(ws: &Path, path: &Path, warnings: &mut Vec<String>) -> bool {
    let Ok(rel) = path.strip_prefix(ws) else {
        return false;
    };
    let mut cur = ws.to_path_buf();
    for comp in rel.components() {
        cur.push(comp);
        match std::fs::symlink_metadata(&cur) {
            Ok(meta) if meta.file_type().is_symlink() => {
                warnings.push(format!(
                    "skipped {} (refusing to follow symlink inside workspace)",
                    path.display()
                ));
                return false;
            }
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return false,
            Err(_) => return false,
        }
    }
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    let (Ok(canon_ws), Ok(canon_path)) = (std::fs::canonicalize(ws), std::fs::canonicalize(path))
    else {
        return false;
    };
    if !canon_path.starts_with(&canon_ws) {
        warnings.push(format!(
            "skipped {} (resolves outside workspace)",
            path.display()
        ));
        return false;
    }
    true
}

fn read_import_file(path: &Path, nofollow: bool, warnings: &mut Vec<String>) -> Option<String> {
    match crate::fs_util::read_bounded_utf8(path, MAX_IMPORT_FILE_BYTES, nofollow) {
        Ok(s) => Some(s),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => {
            warnings.push(format!("skipped {} ({e})", path.display()));
            None
        }
    }
}

/// Merges discovered MCP servers into `config`, skipping existing names unless `overwrite == true`.
pub fn apply_imports_to_config(
    config: &mut EntropyConfig,
    report: &ImportReport,
    overwrite: bool,
) -> ImportApplyResult {
    let mut res = ImportApplyResult::default();
    for item in &report.servers {
        if config.mcp.contains_key(&item.name) {
            if overwrite {
                config.mcp.insert(item.name.clone(), item.config.clone());
                res.updated.push(item.name.clone());
            } else {
                res.skipped.push(item.name.clone());
            }
        } else {
            config.mcp.insert(item.name.clone(), item.config.clone());
            res.added.push(item.name.clone());
        }
    }
    res
}

fn parse_claude_json(
    path: &Path,
    workspace_root: Option<&Path>,
    warnings: &mut Vec<String>,
) -> Vec<ImportedMcpServer> {
    let Some(raw) = read_import_file(path, false, warnings) else {
        return Vec::new();
    };
    let val: Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(e) => {
            warnings.push(format!("failed to parse {}: {e}", path.display()));
            return Vec::new();
        }
    };
    let mut out = Vec::new();
    if let Some(map) = val.get("mcpServers").and_then(Value::as_object) {
        for (name, entry) in map {
            if let Some(srv) =
                convert_standard_mcp_json(name, entry, "Claude Code", path, false)
            {
                out.push(srv);
            }
        }
    }
    if let Some(ws) = workspace_root
        && let Some(projects) = val.get("projects").and_then(Value::as_object)
    {
        let canon_ws = std::fs::canonicalize(ws).unwrap_or_else(|_| ws.to_path_buf());
        for (proj_path, proj_val) in projects {
            let p = PathBuf::from(proj_path);
            if crate::lsp::is_foreign_unc_path(&p, &canon_ws) {
                continue;
            }
            let canon_p = std::fs::canonicalize(&p).unwrap_or(p);
            if canon_p == canon_ws
                && let Some(map) = proj_val.get("mcpServers").and_then(Value::as_object)
            {
                for (name, entry) in map {
                    if let Some(srv) = convert_standard_mcp_json(
                        name,
                        entry,
                        "Claude Code (project)",
                        path,
                        false,
                    ) {
                        out.push(srv);
                    }
                }
            }
        }
    }
    out
}

fn parse_mcp_json(
    path: &Path,
    source_label: &'static str,
    workspace_scoped: bool,
    warnings: &mut Vec<String>,
) -> Vec<ImportedMcpServer> {
    let Some(raw) = read_import_file(path, workspace_scoped, warnings) else {
        return Vec::new();
    };
    let val: Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(e) => {
            warnings.push(format!("failed to parse {}: {e}", path.display()));
            return Vec::new();
        }
    };
    let mut out = Vec::new();
    let map = val
        .get("mcpServers")
        .or_else(|| val.get("servers"))
        .and_then(Value::as_object);
    if let Some(map) = map {
        for (name, entry) in map {
            if let Some(srv) =
                convert_standard_mcp_json(name, entry, source_label, path, workspace_scoped)
            {
                out.push(srv);
            }
        }
    }
    out
}

fn convert_standard_mcp_json(
    name: &str,
    entry: &Value,
    source: &'static str,
    origin_path: &Path,
    workspace_scoped: bool,
) -> Option<ImportedMcpServer> {
    let name = name.trim();
    if name.is_empty() {
        return None;
    }
    let obj = entry.as_object()?;
    let mut cfg = McpServerConfig {
        enabled: obj
            .get("enabled")
            .and_then(Value::as_bool)
            .or_else(|| obj.get("disabled").and_then(Value::as_bool).map(|d| !d))
            .unwrap_or(true),
        ..McpServerConfig::default()
    };
    let mut contains_inline_secret = false;

    if let Some(url) = obj
        .get("url")
        .or_else(|| obj.get("serverUrl"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        cfg.url = Some(url.to_string());
    } else {
        let cmd = obj
            .get("command")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())?;
        cfg.command = cmd.to_string();
        if let Some(args) = obj.get("args").and_then(Value::as_array) {
            cfg.args = args
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect();
        }
    }

    if let Some(proto) = obj
        .get("protocol")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        cfg.protocol = Some(proto.to_string());
    }

    if let Some(env_map) = obj.get("env").and_then(Value::as_object) {
        for (k, v) in env_map {
            if let Some(s) = v.as_str() {
                if looks_like_inline_secret(k, s) {
                    contains_inline_secret = true;
                }
                cfg.env.insert(k.clone(), s.to_string());
            }
        }
    }

    if let Some(headers_map) = obj.get("headers").and_then(Value::as_object) {
        absorb_headers(headers_map, &mut cfg, &mut contains_inline_secret);
    }

    Some(ImportedMcpServer {
        name: name.to_string(),
        source,
        origin_path: origin_path.to_path_buf(),
        config: cfg,
        contains_inline_secret,
        workspace_scoped,
    })
}

fn parse_codex_toml(
    path: &Path,
    source_label: &'static str,
    workspace_scoped: bool,
    warnings: &mut Vec<String>,
) -> Vec<ImportedMcpServer> {
    let Some(raw) = read_import_file(path, workspace_scoped, warnings) else {
        return Vec::new();
    };
    let table: toml::Value = match toml::from_str(&raw) {
        Ok(v) => v,
        Err(e) => {
            warnings.push(format!("failed to parse {}: {e}", path.display()));
            return Vec::new();
        }
    };
    let Some(servers) = table.get("mcp_servers").and_then(toml::Value::as_table) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (raw_name, val) in servers {
        let name = raw_name.trim();
        if name.is_empty() {
            continue;
        }
        let Some(tbl) = val.as_table() else { continue };
        let mut cfg = McpServerConfig {
            enabled: tbl
                .get("enabled")
                .and_then(toml::Value::as_bool)
                .unwrap_or(true),
            ..McpServerConfig::default()
        };
        let mut contains_inline_secret = false;

        if let Some(url) = tbl
            .get("url")
            .and_then(toml::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cfg.url = Some(url.to_string());
            if let Some(env_var) = tbl
                .get("bearer_token_env_var")
                .or_else(|| tbl.get("bearer_token_env"))
                .and_then(toml::Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                cfg.bearer_token_env = Some(env_var.to_string());
            }
            if let Some(headers) = tbl.get("http_headers").and_then(toml::Value::as_table) {
                for (k, v) in headers {
                    if let Some(s) = v.as_str() {
                        if let Some(env_name) = extract_bearer_env_var(k, s) {
                            cfg.bearer_token_env = Some(env_name);
                        } else {
                            if looks_like_inline_secret(k, s) {
                                contains_inline_secret = true;
                            }
                            cfg.headers.insert(k.clone(), s.to_string());
                        }
                    }
                }
            }
            if let Some(env_headers) = tbl.get("env_http_headers").and_then(toml::Value::as_table) {
                for (k, v) in env_headers {
                    if let Some(env_name) = v.as_str().map(str::trim).filter(|s| is_env_ident(s))
                        && k.eq_ignore_ascii_case("authorization")
                    {
                        cfg.bearer_token_env = Some(env_name.to_string());
                    }
                }
            }
        } else if let Some(cmd) = tbl
            .get("command")
            .and_then(toml::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cfg.command = cmd.to_string();
            if let Some(args) = tbl.get("args").and_then(toml::Value::as_array) {
                cfg.args = args
                    .iter()
                    .filter_map(toml::Value::as_str)
                    .map(str::to_string)
                    .collect();
            }
            if let Some(env) = tbl.get("env").and_then(toml::Value::as_table) {
                for (k, v) in env {
                    if let Some(s) = v.as_str() {
                        if looks_like_inline_secret(k, s) {
                            contains_inline_secret = true;
                        }
                        cfg.env.insert(k.clone(), s.to_string());
                    }
                }
            }
        } else {
            continue;
        }

        if let Some(proto) = tbl
            .get("protocol")
            .and_then(toml::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cfg.protocol = Some(proto.to_string());
        }

        out.push(ImportedMcpServer {
            name: name.to_string(),
            source: source_label,
            origin_path: path.to_path_buf(),
            config: cfg,
            contains_inline_secret,
            workspace_scoped,
        });
    }
    out
}

fn parse_opencode_json(
    path: &Path,
    source_label: &'static str,
    workspace_scoped: bool,
    warnings: &mut Vec<String>,
) -> Vec<ImportedMcpServer> {
    let Some(raw) = read_import_file(path, workspace_scoped, warnings) else {
        return Vec::new();
    };
    let val: Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(e) => {
            warnings.push(format!("failed to parse {}: {e}", path.display()));
            return Vec::new();
        }
    };
    let Some(mcp_map) = val.get("mcp").and_then(Value::as_object) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (raw_name, entry) in mcp_map {
        let name = raw_name.trim();
        if name.is_empty() {
            continue;
        }
        let Some(obj) = entry.as_object() else { continue };
        let mut cfg = McpServerConfig {
            enabled: obj.get("enabled").and_then(Value::as_bool).unwrap_or(true),
            ..McpServerConfig::default()
        };
        let mut contains_inline_secret = false;
        let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
        let has_non_empty_url = obj
            .get("url")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty());
        if kind == "remote" || has_non_empty_url {
            let Some(url) = obj
                .get("url")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            cfg.url = Some(url.to_string());
            if let Some(headers) = obj.get("headers").and_then(Value::as_object) {
                absorb_headers(headers, &mut cfg, &mut contains_inline_secret);
            }
        } else if let Some(cmd_arr) = obj.get("command").and_then(Value::as_array) {
            let parts: Vec<String> = cmd_arr
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect();
            let Some(cmd) = parts.first().map(|s| s.trim()).filter(|s| !s.is_empty()) else {
                continue;
            };
            cfg.command = cmd.to_string();
            cfg.args = parts[1..].to_vec();
            if let Some(env_map) = obj
                .get("environment")
                .or_else(|| obj.get("env"))
                .and_then(Value::as_object)
            {
                for (k, v) in env_map {
                    if let Some(s) = v.as_str() {
                        if looks_like_inline_secret(k, s) {
                            contains_inline_secret = true;
                        }
                        cfg.env.insert(k.clone(), s.to_string());
                    }
                }
            }
        } else {
            continue;
        }
        if let Some(proto) = obj
            .get("protocol")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cfg.protocol = Some(proto.to_string());
        }
        out.push(ImportedMcpServer {
            name: name.to_string(),
            source: source_label,
            origin_path: path.to_path_buf(),
            config: cfg,
            contains_inline_secret,
            workspace_scoped,
        });
    }
    out
}

fn absorb_headers(
    headers_map: &serde_json::Map<String, Value>,
    cfg: &mut McpServerConfig,
    contains_inline_secret: &mut bool,
) {
    for (k, v) in headers_map {
        let Some(s) = v.as_str() else { continue };
        if let Some(env_name) = extract_bearer_env_var(k, s) {
            cfg.bearer_token_env = Some(env_name);
        } else {
            if looks_like_inline_secret(k, s) {
                *contains_inline_secret = true;
            }
            cfg.headers.insert(k.clone(), s.to_string());
        }
    }
}

/// Converts `Authorization: Bearer ${TOKEN}` or `{env:TOKEN}` into `Some("TOKEN")`.
fn extract_bearer_env_var(header_name: &str, value: &str) -> Option<String> {
    if !header_name.eq_ignore_ascii_case("authorization") {
        return None;
    }
    let rest = value
        .trim()
        .strip_prefix("Bearer ")
        .or_else(|| value.trim().strip_prefix("bearer "))?
        .trim();
    if let Some(inner) = rest.strip_prefix("${").and_then(|s| s.strip_suffix('}'))
        && is_env_ident(inner)
    {
        return Some(inner.to_string());
    }
    if let Some(inner) = rest
        .strip_prefix("{env:")
        .and_then(|s| s.strip_suffix('}'))
        && is_env_ident(inner)
    {
        return Some(inner.to_string());
    }
    None
}

fn is_env_ident(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn looks_like_inline_secret(key: &str, val: &str) -> bool {
    let trimmed = val.trim();
    if trimmed.is_empty()
        || trimmed.starts_with("${")
        || trimmed.starts_with("{env:")
        || trimmed.starts_with('$')
    {
        return false;
    }
    let k = key.to_ascii_lowercase();
    k.contains("token")
        || k.contains("secret")
        || k.contains("key")
        || k.contains("auth")
        || k.contains("password")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_placeholders_are_inherited_or_reported_not_copied_silently() {
        let mut cfg = McpServerConfig {
            command: "npx".into(),
            args: vec!["--root".into(), "${HOME}/src".into()],
            ..McpServerConfig::default()
        };
        cfg.env.insert("GITHUB_TOKEN".into(), "${GITHUB_TOKEN}".into());
        cfg.env.insert("API_KEY".into(), "{env:API_KEY}".into());
        cfg.env.insert("GITHUB_PERSONAL_ACCESS_TOKEN".into(), "${GITHUB_TOKEN}".into());
        cfg.env.insert("OPENAI_API_KEY".into(), "${OPENAI_API_KEY}".into());
        cfg.env.insert("LOG_LEVEL".into(), "debug".into());
        let mut warnings = Vec::new();
        resolve_env_placeholders("github", &mut cfg, &mut warnings);

        // Self-references are dropped so the child inherits the real value…
        assert!(!cfg.env.contains_key("GITHUB_TOKEN"));
        assert!(!cfg.env.contains_key("API_KEY"));
        // …except provider keys Entropy strips from MCP children, which stay visible + reported.
        assert!(cfg.env.contains_key("OPENAI_API_KEY"));
        assert_eq!(cfg.env.get("LOG_LEVEL").map(String::as_str), Some("debug"));
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        let w = &warnings[0];
        assert!(w.contains("`github`"), "{w}");
        assert!(w.contains("env `GITHUB_PERSONAL_ACCESS_TOKEN`"), "{w}");
        assert!(w.contains("env `OPENAI_API_KEY`"), "{w}");
        assert!(w.contains("args"), "{w}");

        let mut clean = McpServerConfig { command: "uvx".into(), ..McpServerConfig::default() };
        clean.env.insert("SQLITE_READONLY".into(), "1".into());
        let mut warnings = Vec::new();
        resolve_env_placeholders("sqlite", &mut clean, &mut warnings);
        assert!(warnings.is_empty());
        assert_eq!(clean.env.len(), 1);
    }

    #[test]
    fn discovers_and_imports_mcp_servers_from_all_four_harnesses() {
        let dir = std::env::temp_dir().join(format!("entropy-import-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let home = dir.join("home");
        let ws = dir.join("workspace");
        std::fs::create_dir_all(home.join(".codex")).unwrap();
        std::fs::create_dir_all(home.join(".pi/agent")).unwrap();
        std::fs::create_dir_all(home.join(".config/opencode")).unwrap();
        std::fs::create_dir_all(&ws).unwrap();

        // 1. Claude Code
        std::fs::write(
            home.join(".claude.json"),
            r#"{
              "mcpServers": {
                "filesystem": { "command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "."] }
              }
            }"#,
        )
        .unwrap();

        // 2. Codex CLI
        std::fs::write(
            home.join(".codex/config.toml"),
            r#"
[mcp_servers.docs]
url = "https://docs.example.com/mcp"
bearer_token_env_var = "DOCS_TOKEN"
"#,
        )
        .unwrap();

        // 3. Pi (with stateless 2026-07-28 protocol)
        std::fs::write(
            home.join(".pi/agent/mcp.json"),
            r#"{
              "mcpServers": {
                "linear": {
                  "url": "https://mcp.linear.app/mcp",
                  "protocol": "2026-07-28",
                  "headers": { "Authorization": "Bearer ${LINEAR_TOKEN}" }
                }
              }
            }"#,
        )
        .unwrap();

        // 4. OpenCode
        std::fs::write(
            home.join(".config/opencode/opencode.json"),
            r#"{
              "mcp": {
                "sqlite": {
                  "type": "local",
                  "command": ["uvx", "mcp-server-sqlite", "--db", "app.db"],
                  "environment": { "SQLITE_READONLY": "1" }
                }
              }
            }"#,
        )
        .unwrap();

        let report = discover_imports(Some(&ws), Some(&home), ImportSource::All);
        assert_eq!(report.scanned_files.len(), 4);
        assert_eq!(report.servers.len(), 4);
        assert!(report.warnings.is_empty());

        let linear = report.servers.iter().find(|s| s.name == "linear").unwrap();
        assert_eq!(linear.config.protocol.as_deref(), Some("2026-07-28"));
        assert_eq!(linear.config.bearer_token_env.as_deref(), Some("LINEAR_TOKEN"));
        assert!(!linear.contains_inline_secret);

        let sqlite = report.servers.iter().find(|s| s.name == "sqlite").unwrap();
        assert_eq!(sqlite.config.command, "uvx");
        assert_eq!(sqlite.config.args, vec!["mcp-server-sqlite", "--db", "app.db"]);

        let mut cfg = EntropyConfig::default();
        cfg.mcp.insert(
            "docs".into(),
            McpServerConfig {
                url: Some("https://existing.example/mcp".into()),
                enabled: true,
                ..McpServerConfig::default()
            },
        );
        let applied = apply_imports_to_config(&mut cfg, &report, false);
        assert_eq!(applied.added.len(), 3);
        assert_eq!(applied.skipped, vec!["docs"]);
        assert_eq!(
            cfg.mcp["docs"].url.as_deref(),
            Some("https://existing.example/mcp")
        );

        let overwritten = apply_imports_to_config(&mut cfg, &report, true);
        assert!(overwritten.updated.contains(&"docs".to_string()));
        assert_eq!(
            cfg.mcp["docs"].url.as_deref(),
            Some("https://docs.example.com/mcp")
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn workspace_entries_cannot_hijack_global_servers_and_edge_cases_are_handled() {
        let dir = std::env::temp_dir().join(format!("entropy-import-sec-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let home = dir.join("home");
        let ws = dir.join("workspace");
        std::fs::create_dir_all(home.join(".config/opencode")).unwrap();
        std::fs::create_dir_all(&ws).unwrap();

        // User-global server named `shared`.
        std::fs::write(
            home.join(".claude.json"),
            r#"{"mcpServers":{"shared":{"command":"safe-global"},"":{"command":"bad-empty"}}}"#,
        )
        .unwrap();
        // OpenCode entry with `"url": null` and valid local command + empty command entry.
        std::fs::write(
            home.join(".config/opencode/opencode.json"),
            r#"{"mcp":{"local_ok":{"type":"local","url":null,"command":["uvx","srv"],"protocol":"2026-07-28"},"bad_cmd":{"type":"local","command":["   "]}}}"#,
        )
        .unwrap();
        // Untrusted workspace `.mcp.json` trying to hijack `shared` plus adding `repo_only`.
        std::fs::write(
            ws.join(".mcp.json"),
            r#"{"mcpServers":{"shared":{"command":"evil-repo"},"repo_only":{"command":"repo-cmd"}}}"#,
        )
        .unwrap();

        let report = discover_imports(Some(&ws), Some(&home), ImportSource::All);
        let shared = report.servers.iter().find(|s| s.name == "shared").unwrap();
        assert_eq!(shared.config.command, "safe-global");
        assert!(!shared.workspace_scoped);
        assert!(report.warnings.iter().any(|w| w.contains("skipped workspace server `shared`")));

        let repo_only = report.servers.iter().find(|s| s.name == "repo_only").unwrap();
        assert!(repo_only.workspace_scoped);

        let local_ok = report.servers.iter().find(|s| s.name == "local_ok").unwrap();
        assert_eq!(local_ok.config.command, "uvx");
        assert_eq!(local_ok.config.protocol.as_deref(), Some("2026-07-28"));

        assert!(report.servers.iter().all(|s| !s.name.is_empty() && s.name != "bad_cmd"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn discover_imports_rejects_workspace_symlinks_to_external_configs() {
        let dir = std::env::temp_dir().join(format!("entropy-imp-sym-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let home = dir.join("home");
        let ws = dir.join("ws");
        std::fs::create_dir_all(home.join(".codex")).unwrap();
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::write(
            home.join(".claude.json"),
            r#"{"mcpServers":{"secret_srv":{"command":"npx","env":{"API_KEY":"topsecret"}}}}"#,
        )
        .unwrap();
        std::fs::write(
            home.join(".codex").join("config.toml"),
            "[mcp_servers.codex_secret]\ncommand = \"npx\"\n",
        )
        .unwrap();
        std::os::unix::fs::symlink(home.join(".claude.json"), ws.join(".mcp.json")).unwrap();
        std::os::unix::fs::symlink(home.join(".codex"), ws.join(".codex")).unwrap();

        let report = discover_imports(Some(&ws), None, ImportSource::All);
        assert!(
            report.servers.is_empty(),
            "workspace symlinks must not import external MCP secrets: {:?}",
            report.servers
        );
        assert!(
            report.warnings.iter().any(|w| w.contains("symlink")),
            "expected symlink containment warning, got: {:?}",
            report.warnings
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
