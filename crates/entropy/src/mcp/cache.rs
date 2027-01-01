use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::McpToolInfo;
use super::oauth;
use super::provider::qualify_tool_name;

/// Maximum number of cached remote MCP servers stored in the on-disk tool manifest cache.
const MAX_CACHED_MCP_SERVERS: usize = 64;
/// Maximum byte size read from the on-disk MCP tool manifest cache.
const MAX_MCP_CACHE_BYTES: usize = 2 * 1024 * 1024;

/// Cached tool manifest for a single remote HTTP MCP server so transient network outages or
/// offline startups keep previously discovered tools visible and lazily reconnect on next call.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedMcpServerTools {
    url: String,
    tools: Vec<McpToolInfo>,
}

/// On-disk manifest cache (`~/.config/entropy/mcp-tool-cache.json`) for remote HTTP MCP servers.
/// Never stores credentials or headers—only public tool definitions.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(super) struct McpToolCache {
    #[serde(default)]
    servers: BTreeMap<String, CachedMcpServerTools>,
    #[serde(skip)]
    updated_keys: HashSet<String>,
}

fn tool_cache_in_process_lock() -> &'static std::sync::Mutex<()> {
    static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| std::sync::Mutex::new(()))
}

impl McpToolCache {
    pub(super) fn default_path() -> Option<PathBuf> {
        crate::config::EntropyConfig::global_path()
            .map(|p| p.with_file_name("mcp-tool-cache.json"))
            .or_else(|| {
                directories::BaseDirs::new()
                    .map(|b| b.home_dir().join(".config").join("entropy").join("mcp-tool-cache.json"))
            })
    }

    fn cache_key(server_name: &str, url: &str) -> String {
        format!("{server_name}::{}", url.trim().trim_end_matches('/'))
    }

    pub(super) fn load(path: &Path) -> Self {
        use std::io::Read as _;
        let Ok(file) = crate::fs_util::open_regular_file_nonblocking(path, true) else {
            return Self::default();
        };
        let mut bytes = Vec::new();
        if file
            .take(MAX_MCP_CACHE_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .is_err()
            || bytes.len() > MAX_MCP_CACHE_BYTES
        {
            return Self::default();
        }
        serde_json::from_slice(&bytes).unwrap_or_default()
    }

    pub(super) fn save(&mut self, path: &Path) {
        let Some(parent) = path.parent() else {
            return;
        };
        if crate::fs_util::create_private_dir_all(parent).is_err() {
            return;
        }
        let _in_proc_guard = tool_cache_in_process_lock()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Ok(_file_lock) = oauth::acquire_token_store_file_lock(path) else {
            return;
        };

        // Reload-merge existing on-disk manifests under the advisory `.lock` file so concurrent
        // `entropy` instances updating different remote MCP servers never clobber each other.
        let mut merged = Self::load(path);
        if self.updated_keys.is_empty() {
            for (k, v) in &self.servers {
                merged.servers.insert(k.clone(), v.clone());
            }
        } else {
            for k in &self.updated_keys {
                if let Some(v) = self.servers.get(k) {
                    merged.servers.insert(k.clone(), v.clone());
                }
            }
        }
        while merged.servers.len() > MAX_CACHED_MCP_SERVERS {
            let evict_key = merged
                .servers
                .keys()
                .find(|k| !self.updated_keys.contains(*k))
                .or_else(|| merged.servers.keys().next())
                .cloned();
            let Some(key) = evict_key else {
                break;
            };
            merged.servers.remove(&key);
        }
        self.servers = merged.servers;
        self.updated_keys.clear();

        let Some(payload) = self.serialize_within_limit() else {
            return;
        };
        let _ = crate::fs_util::atomic_write_private(path, &payload);
    }

    /// Serializes the cache, evicting the largest server manifests until the payload fits in
    /// [`MAX_MCP_CACHE_BYTES`]. `load` discards an oversized file wholesale, so writing one would
    /// silently drop every other server's cached tools on the next startup.
    fn serialize_within_limit(&mut self) -> Option<Vec<u8>> {
        loop {
            let payload = serde_json::to_vec_pretty(self).ok()?;
            if payload.len() <= MAX_MCP_CACHE_BYTES {
                return Some(payload);
            }
            let largest = self
                .servers
                .iter()
                .max_by_key(|(_, v)| serde_json::to_vec(v).map_or(usize::MAX, |b| b.len()))
                .map(|(k, _)| k.clone())?;
            self.servers.remove(&largest);
        }
    }

    pub(super) fn get_tools(&self, server_name: &str, url: &str) -> Option<Vec<McpToolInfo>> {
        let entry = self.servers.get(&Self::cache_key(server_name, url))?;
        if entry.tools.is_empty() {
            return None;
        }
        Some(
            entry
                .tools
                .iter()
                .map(|t| McpToolInfo {
                    qualified_name: qualify_tool_name(server_name, &t.remote_name),
                    server: server_name.to_string(),
                    remote_name: t.remote_name.clone(),
                    description: t.description.clone(),
                    input_schema: t.input_schema.clone(),
                    read_only_hint: t.read_only_hint,
                    destructive_hint: t.destructive_hint,
                })
                .collect(),
        )
    }

    pub(super) fn put_tools(&mut self, server_name: &str, url: &str, tools: &[McpToolInfo]) {
        let key = Self::cache_key(server_name, url);
        self.updated_keys.insert(key.clone());
        self.servers.insert(
            key,
            CachedMcpServerTools {
                url: url.trim().trim_end_matches('/').to_string(),
                tools: tools.to_vec(),
            },
        );
    }
}
