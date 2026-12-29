//! Shared session coordination board (`SwarmBoard` & `board` tool).
//!
//! Allows an orchestrator and parallel sub-agents in the same chat session to publish interface
//! contracts, claim slices, and exchange concise structured findings without bloating the main
//! conversation history.

use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};
use tokio::sync::watch;

use super::{OutputCallback, ReplayPolicy, ToolProvider};

const MAX_BOARD_ENTRIES_PER_CHAT: usize = 64;
const MAX_BOARD_KEY_CHARS: usize = 80;
const MAX_BOARD_VALUE_CHARS: usize = 4_000;
const MAX_BOARD_TOTAL_CHARS_PER_CHAT: usize = 32_000;

#[derive(Debug, Clone)]
pub struct BoardEntry {
    pub key: String,
    pub value: String,
    pub author: String,
    pub rev: u64,
}

/// Thread-safe, memory-bounded key-value coordination board scoped per chat ID.
#[derive(Debug, Default)]
pub struct SwarmBoard {
    chats: Mutex<HashMap<String, BTreeMap<String, BoardEntry>>>,
    seq: AtomicU64,
}

impl SwarmBoard {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn list(&self, chat_id: &str) -> Vec<BoardEntry> {
        let guard = self.chats.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .get(chat_id)
            .map(|m| m.values().cloned().collect())
            .unwrap_or_default()
    }

    fn normalize_key(raw: &str) -> String {
        raw.trim().chars().take(MAX_BOARD_KEY_CHARS).collect()
    }

    pub fn read(&self, chat_id: &str, key: &str) -> Option<BoardEntry> {
        let key = Self::normalize_key(key);
        let guard = self.chats.lock().unwrap_or_else(|e| e.into_inner());
        guard.get(chat_id)?.get(&key).cloned()
    }

    pub fn write(
        &self,
        chat_id: &str,
        raw_key: &str,
        raw_value: &str,
        author: &str,
    ) -> Result<BoardEntry, String> {
        let key = Self::normalize_key(raw_key);
        if key.is_empty() {
            return Err("Error: `board(op=\"write\")` requires a non-empty `key`.".into());
        }
        let value = raw_value.trim().to_string();
        if value.is_empty() {
            return Err("Error: `board(op=\"write\")` requires a non-empty `value`.".into());
        }
        if value.chars().count() > MAX_BOARD_VALUE_CHARS {
            return Err(format!(
                "Error: board value exceeds {MAX_BOARD_VALUE_CHARS} chars (keep entries concise)."
            ));
        }
        let clean_author = author.trim();
        let author = if clean_author.is_empty() {
            "agent".to_string()
        } else {
            clean_author.chars().take(40).collect()
        };

        let mut guard = self.chats.lock().unwrap_or_else(|e| e.into_inner());
        let map = guard.entry(chat_id.to_string()).or_default();
        let replacing = map.contains_key(&key);
        if !replacing && map.len() >= MAX_BOARD_ENTRIES_PER_CHAT {
            return Err(format!(
                "Error: board reached limit of {MAX_BOARD_ENTRIES_PER_CHAT} entries; remove stale keys first."
            ));
        }
        let current_total: usize = map
            .iter()
            .filter(|(k, _)| k.as_str() != key.as_str())
            .map(|(k, e)| k.chars().count() + e.value.chars().count())
            .sum();
        if current_total + key.chars().count() + value.chars().count()
            > MAX_BOARD_TOTAL_CHARS_PER_CHAT
        {
            return Err(format!(
                "Error: board total size limit ({MAX_BOARD_TOTAL_CHARS_PER_CHAT} chars) exceeded."
            ));
        }
        let rev = self.seq.fetch_add(1, Ordering::Relaxed) + 1;
        let entry = BoardEntry {
            key: key.clone(),
            value,
            author,
            rev,
        };
        map.insert(key, entry.clone());
        Ok(entry)
    }

    pub fn remove(&self, chat_id: &str, key: &str) -> bool {
        let key = Self::normalize_key(key);
        let mut guard = self.chats.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .get_mut(chat_id)
            .is_some_and(|m| m.remove(&key).is_some())
    }

    pub fn clear(&self, chat_id: &str) -> usize {
        let mut guard = self.chats.lock().unwrap_or_else(|e| e.into_inner());
        guard.remove(chat_id).map_or(0, |m| m.len())
    }
}

/// [`ToolProvider`] exposing the shared session [`SwarmBoard`] to main and sub-agent turns.
#[derive(Clone)]
pub struct BoardToolProvider {
    board: Arc<SwarmBoard>,
    chat_id: String,
    default_author: String,
}

impl BoardToolProvider {
    pub fn new(
        board: Arc<SwarmBoard>,
        chat_id: impl Into<String>,
        default_author: impl Into<String>,
    ) -> Self {
        Self {
            board,
            chat_id: chat_id.into(),
            default_author: default_author.into(),
        }
    }
}

impl ToolProvider for BoardToolProvider {
    fn definitions(&self) -> Vec<Value> {
        vec![json!({
            "type": "function",
            "function": {
                "name": "board",
                "description": "Shared session coordination board visible to the main agent and all sub-agents (list, read, write, remove, clear).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "op": { "type": "string", "enum": ["list", "read", "write", "remove", "clear"] },
                        "key": { "type": "string", "description": "Entry key" },
                        "value": { "type": "string", "description": "Entry content (for write)" },
                        "author": { "type": "string", "description": "Optional author tag" }
                    },
                    "required": ["op"]
                }
            }
        })]
    }

    fn handles(&self, name: &str) -> bool {
        name == "board"
    }

    fn needs_approval(&self, _name: &str, _policy: crate::engine::ApprovalPolicy) -> bool {
        false
    }

    fn replay_policy(&self, _name: &str) -> ReplayPolicy {
        ReplayPolicy::Unsafe
    }

    fn replay_policy_for_args(&self, name: &str, arguments: &str) -> ReplayPolicy {
        super::replay_policy_for_args(name, arguments)
    }

    fn run(
        &self,
        _name: &str,
        arguments: &str,
        _cancel: watch::Receiver<bool>,
        _on_output: Option<OutputCallback>,
    ) -> Pin<Box<dyn Future<Output = String> + Send + '_>> {
        let raw_args = arguments.to_string();
        let defs = self.definitions();
        Box::pin(async move {
            let schema = crate::wire::find_tool_parameters_schema(&defs, "board");
            let repaired = crate::wire::repair_tool_arguments_with_schema(
                if raw_args.trim().is_empty() { "{}" } else { &raw_args },
                schema,
            );
            let args: Value = match serde_json::from_str(&repaired) {
                Ok(Value::Object(map)) => Value::Object(map),
                _ => return "Error: `board` expects a JSON object with `op`.".into(),
            };
            let op = args
                .get("op")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
                .unwrap_or_else(|| "list".into());
            match op.as_str() {
                "list" => {
                    let entries = self.board.list(&self.chat_id);
                    if entries.is_empty() {
                        "Board is empty.".into()
                    } else {
                        let mut out = format!("Board ({} entries):\n", entries.len());
                        for e in entries {
                            let preview: String = e
                                .value
                                .lines()
                                .next()
                                .unwrap_or("")
                                .chars()
                                .take(100)
                                .collect();
                            out.push_str(&format!(
                                "- `{}` [by {} · r{}]: {}\n",
                                e.key, e.author, e.rev, preview
                            ));
                        }
                        out.trim_end().to_string()
                    }
                }
                "read" => {
                    let Some(key) = args.get("key").and_then(Value::as_str) else {
                        return "Error: `board(op=\"read\")` requires `key`.".into();
                    };
                    match self.board.read(&self.chat_id, key) {
                        Some(e) => format!(
                            "[`{}` by {} · r{}]\n{}",
                            e.key, e.author, e.rev, e.value
                        ),
                        None => format!("No board entry for key `{}`.", key.trim()),
                    }
                }
                "write" => {
                    let key = args.get("key").and_then(Value::as_str).unwrap_or("");
                    let value = args.get("value").and_then(Value::as_str).unwrap_or("");
                    let author = args
                        .get("author")
                        .and_then(Value::as_str)
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or(&self.default_author);
                    match self.board.write(&self.chat_id, key, value, author) {
                        Ok(e) => format!("Stored board key `{}` (r{}).", e.key, e.rev),
                        Err(err) => err,
                    }
                }
                "remove" => {
                    let Some(key) = args.get("key").and_then(Value::as_str) else {
                        return "Error: `board(op=\"remove\")` requires `key`.".into();
                    };
                    if self.board.remove(&self.chat_id, key) {
                        format!("Removed board key `{}`.", key.trim())
                    } else {
                        format!("No board entry for key `{}`.", key.trim())
                    }
                }
                "clear" => {
                    let n = self.board.clear(&self.chat_id);
                    format!("Cleared {n} board entr{}.", if n == 1 { "y" } else { "ies" })
                }
                other => format!(
                    "Error: unsupported `board` op `{other}` (use list, read, write, remove, or clear)."
                ),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn board_shares_state_across_providers_in_same_chat() {
        let board = Arc::new(SwarmBoard::new());
        let main_prov = BoardToolProvider::new(Arc::clone(&board), "chat-1", "coordinator");
        assert_eq!(
            main_prov.replay_policy_for_args("board", r#"{"op":"list"}"#),
            ReplayPolicy::Safe
        );
        assert_eq!(
            main_prov.replay_policy_for_args("board", r#"{"op":"read","key":"k"}"#),
            ReplayPolicy::Safe
        );
        assert_eq!(
            main_prov.replay_policy_for_args("board", r#"{"op":"write","key":"k","value":"v"}"#),
            ReplayPolicy::Unsafe
        );
        let worker_prov = BoardToolProvider::new(Arc::clone(&board), "chat-1", "worker-1");
        let other_chat = BoardToolProvider::new(Arc::clone(&board), "chat-2", "coordinator");
        let (_tx, rx) = watch::channel(false);

        let w = main_prov
            .run(
                "board",
                r#"{"op":"write","key":"api_contract","value":"GET /v1/items -> Vec<Item>"}"#,
                rx.clone(),
                None,
            )
            .await;
        assert!(w.contains("api_contract"), "{w}");

        let r = worker_prov
            .run("board", r#"{"op":"read","key":"api_contract"}"#, rx.clone(), None)
            .await;
        assert!(r.contains("GET /v1/items") && r.contains("coordinator"), "{r}");

        let isolated = other_chat
            .run("board", r#"{"op":"list"}"#, rx.clone(), None)
            .await;
        assert!(isolated.contains("empty"), "{isolated}");

        let cleared = main_prov
            .run("board", r#"{"op":"clear"}"#, rx.clone(), None)
            .await;
        assert!(cleared.contains("Cleared 1"), "{cleared}");

        // Keys longer than MAX_BOARD_KEY_CHARS must round-trip identically across write/read/remove.
        let long_key = "k".repeat(MAX_BOARD_KEY_CHARS + 12);
        assert!(board.write("chat-1", &long_key, "payload", "worker").is_ok());
        let read_back = board.read("chat-1", &long_key).expect("long key must be readable");
        assert_eq!(read_back.value, "payload");
        assert!(board.remove("chat-1", &long_key), "long key must be removable");
        assert!(board.read("chat-1", &long_key).is_none());
    }
}
