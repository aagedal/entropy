//! Persistent TOML configuration (`~/.config/entropy/config.toml` + optional `.entropy/config.toml`).
//!
//! Stores default provider/model/approval preferences, MCP stdio server definitions, and
//! user-defined custom shell tools. Project `.entropy/config.toml` overrides global scalar fields
//! and merges MCP servers / custom tools on top of global ones.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::Context;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::engine::ApprovalPolicy;

/// Configuration for one stdio Model Context Protocol (MCP) server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpServerConfig {
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

/// Configuration for one user-defined custom command tool exposed to the model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CustomToolConfig {
    pub name: String,
    pub description: String,
    /// Shell command template executed via the workspace `CommandRunner`.
    /// Supports `{{param_name}}` interpolation; full arguments JSON is also exposed as `ENTROPY_TOOL_ARGS`.
    pub command: String,
    /// Optional JSON Schema object for tool parameters (defaults to an empty object schema).
    #[serde(default)]
    pub parameters: Option<Value>,
    /// Whether this tool is treated as read-only (skips `ApprovalPolicy::Commands` prompts).
    #[serde(default)]
    pub read_only: bool,
}

/// Persisted Entropy configuration (global + per-project merged).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EntropyConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u64>,
    /// `"commands"`, `"everything"`, or `"never"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approvals: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub show_thinking: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expand_tools: Option<bool>,
    /// Optional shell command run after `edit`/`write` to append diagnostics on non-zero exit
    /// (e.g. `"cargo check --message-format=short"` or `"tsc --noEmit"`). Supports `{{path}}`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_edit_check: Option<String>,
    /// Timeout in seconds for `post_edit_check` (defaults to 15s when unset).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_edit_check_timeout_secs: Option<u64>,
    /// Named stdio MCP servers (`[mcp.<name>]`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub mcp: BTreeMap<String, McpServerConfig>,
    /// Custom user-defined tools (`[[tools]]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<CustomToolConfig>,
}

fn default_true() -> bool {
    true
}

impl EntropyConfig {
    /// Returns the default global config path (`~/.config/entropy/config.toml`).
    pub fn global_path() -> Option<PathBuf> {
        directories::BaseDirs::new()
            .map(|b| b.home_dir().join(".config").join("entropy").join("config.toml"))
    }

    /// Loads and merges global `~/.config/entropy/config.toml` and optional `<workspace>/.entropy/config.toml`.
    pub fn load(workspace_root: Option<&Path>) -> Self {
        let mut merged = Self::global_path()
            .and_then(|p| Self::load_file(&p).ok())
            .unwrap_or_default();

        if let Some(root) = workspace_root {
            let proj_path = root.join(".entropy").join("config.toml");
            if let Ok(proj) = Self::load_file(&proj_path) {
                merged.merge(proj);
            }
        }
        merged
    }

    pub fn load_file(path: &Path) -> anyhow::Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading {}", path.display()))?;
        toml::from_str(&raw).with_context(|| format!("parsing {}", path.display()))
    }

    pub fn save_file(&self, path: &Path) -> anyhow::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
        }
        let content = toml::to_string_pretty(self).context("serializing config.toml")?;
        std::fs::write(path, content).with_context(|| format!("writing {}", path.display()))?;
        Ok(())
    }

    /// Merges `other` (higher precedence, e.g. project config) into `self`.
    pub fn merge(&mut self, other: Self) {
        if other.base_url.is_some() {
            self.base_url = other.base_url;
        }
        if other.api_key.is_some() {
            self.api_key = other.api_key;
        }
        if other.model.is_some() {
            self.model = other.model;
        }
        if other.context_window.is_some() {
            self.context_window = other.context_window;
        }
        if other.approvals.is_some() {
            self.approvals = other.approvals;
        }
        if other.show_thinking.is_some() {
            self.show_thinking = other.show_thinking;
        }
        if other.expand_tools.is_some() {
            self.expand_tools = other.expand_tools;
        }
        if other.post_edit_check.is_some() {
            self.post_edit_check = other.post_edit_check;
        }
        if other.post_edit_check_timeout_secs.is_some() {
            self.post_edit_check_timeout_secs = other.post_edit_check_timeout_secs;
        }
        for (k, v) in other.mcp {
            self.mcp.insert(k, v);
        }
        for tool in other.tools {
            if let Some(existing) = self.tools.iter_mut().find(|t| t.name == tool.name) {
                *existing = tool;
            } else {
                self.tools.push(tool);
            }
        }
    }

    pub fn approval_policy(&self) -> Option<ApprovalPolicy> {
        match self.approvals.as_deref()?.trim().to_ascii_lowercase().as_str() {
            "commands" | "cmd" => Some(ApprovalPolicy::Commands),
            "everything" | "all" => Some(ApprovalPolicy::Everything),
            "never" | "auto" => Some(ApprovalPolicy::Never),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_merges_and_saves_config_toml() {
        let dir = std::env::temp_dir().join(format!("entropy-cfg-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let global_raw = r#"
base_url = "http://127.0.0.1:8787/v1"
model = "gemma-4"
approvals = "commands"

[mcp.docs]
command = "npx"
args = ["-y", "@example/docs-mcp"]

[[tools]]
name = "lint"
description = "Run clippy"
command = "cargo clippy"
"#;
        let global_path = dir.join("global.toml");
        std::fs::write(&global_path, global_raw).unwrap();
        let mut cfg = EntropyConfig::load_file(&global_path).unwrap();
        assert_eq!(cfg.model.as_deref(), Some("gemma-4"));
        assert_eq!(cfg.approval_policy(), Some(ApprovalPolicy::Commands));
        assert_eq!(cfg.mcp.len(), 1);
        assert_eq!(cfg.tools.len(), 1);

        let proj = EntropyConfig {
            model: Some("qwen3-coder".into()),
            approvals: Some("never".into()),
            ..Default::default()
        };
        cfg.merge(proj);
        assert_eq!(cfg.model.as_deref(), Some("qwen3-coder"));
        assert_eq!(cfg.approval_policy(), Some(ApprovalPolicy::Never));
        assert_eq!(cfg.base_url.as_deref(), Some("http://127.0.0.1:8787/v1"));

        let saved_path = dir.join("saved.toml");
        cfg.save_file(&saved_path).unwrap();
        let reloaded = EntropyConfig::load_file(&saved_path).unwrap();
        assert_eq!(reloaded.model.as_deref(), Some("qwen3-coder"));
        assert_eq!(reloaded.tools[0].name, "lint");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
