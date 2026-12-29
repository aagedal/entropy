//! Zero-dependency BM25 cross-session search index and opt-in `session_search` tool.
//!
//! Inspired by Hermes Agent's SQLite FTS5 `session_search`: indexes a project's persisted
//! [`ChatStore`] transcripts using BM25 (`k1 = 1.5, b = 0.75`) with exact-phrase boost and
//! prefix matching (`term*`), and exposes an opt-in read-only `session_search` [`ToolProvider`]
//! (0 base prompt tokens unless enabled in `ToolSet`).

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::watch;

use crate::chat::{Chat, ChatStore};
use crate::secrets::SecretMasker;
use crate::tools::{OutputCallback, ReplayPolicy, ToolProvider, clip};

const BM25_K1: f64 = 1.5;
const BM25_B: f64 = 0.75;
const MAX_RESULTS: usize = 10;
const DEFAULT_RESULTS: usize = 5;
const SNIPPET_CHARS: usize = 260;

/// One BM25-ranked cross-session recall match.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionSearchHit {
    pub chat_id: String,
    pub title: String,
    pub updated: u64,
    pub score: f64,
    pub role: String,
    pub snippet: String,
}

fn tokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            if cur.len() >= 2 {
                out.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if cur.len() >= 2 {
        out.push(cur);
    }
    out
}

struct IndexedDoc {
    chat_id: String,
    title: String,
    updated: u64,
    /// `(role_label, text)` segments for excerpt extraction.
    segments: Vec<(&'static str, String)>,
    tf: HashMap<String, usize>,
    doc_len: usize,
    lower_full: String,
}

fn extract_chat_segments(chat: &Chat) -> Vec<(&'static str, String)> {
    let mut segs = Vec::new();
    if !chat.title.trim().is_empty() {
        segs.push(("title", chat.title.clone()));
    }
    if let Some(comp) = &chat.compaction
        && !comp.summary.trim().is_empty()
    {
        segs.push(("summary", comp.summary.clone()));
    }
    for msg in &chat.messages {
        let role = match msg["role"].as_str() {
            Some("user") => "user",
            Some("assistant") => "assistant",
            Some("tool") => "tool",
            _ => continue,
        };
        let text = match &msg["content"] {
            Value::String(s) => s.trim().to_string(),
            Value::Array(parts) => parts
                .iter()
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        };
        if !text.is_empty() && !crate::attachments::is_encoded_tool_image(&text) {
            segs.push((role, clip(&text, 4_000)));
        }
    }
    segs
}

fn tokenize_query(query: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for raw_word in query.split_whitespace() {
        let has_wildcard = raw_word.ends_with('*');
        let core = raw_word.trim_end_matches('*');
        let toks = tokenize(core);
        let last_idx = toks.len().saturating_sub(1);
        for (i, mut tok) in toks.into_iter().enumerate() {
            if has_wildcard && i == last_idx {
                tok.push('*');
            }
            if seen.insert(tok.clone()) {
                out.push(tok);
            }
        }
    }
    out
}

fn build_snippet(text: &str, terms: &[String]) -> String {
    let lower = text.to_lowercase();
    let best_byte = terms
        .iter()
        .filter_map(|t| {
            let needle = t.trim_end_matches('*');
            (!needle.is_empty()).then(|| lower.find(needle)).flatten()
        })
        .min()
        .unwrap_or(0);

    let start_approx = best_byte.saturating_sub(SNIPPET_CHARS / 3);
    let mut start = start_approx.min(text.len());
    while start > 0 && !text.is_char_boundary(start) {
        start -= 1;
    }
    let slice = &text[start..];
    let compacted: String = slice.split_whitespace().collect::<Vec<_>>().join(" ");
    let prefix = if start > 0 { "…" } else { "" };
    format!("{prefix}{}", clip(&compacted, SNIPPET_CHARS))
}

/// Runs a BM25 + exact-phrase + prefix search over all top-level persisted sessions in `project`.
pub fn search_sessions_bm25(
    store: &ChatStore,
    project: &str,
    query: &str,
    limit: usize,
    exclude_chat_id: Option<&str>,
) -> Vec<SessionSearchHit> {
    let trimmed = query.trim();
    if trimmed.is_empty() || limit == 0 {
        return Vec::new();
    }
    let raw_terms = tokenize_query(trimmed);
    if raw_terms.is_empty() {
        return Vec::new();
    }
    // Strip surrounding quotes so `"exact phrase"` queries can earn the phrase boost below.
    let phrase = trimmed
        .trim_matches(|c| c == '"' || c == '\'')
        .trim()
        .to_lowercase();

    let summaries = store.list(project);
    let mut docs: Vec<IndexedDoc> = Vec::new();
    let mut df: HashMap<String, usize> = HashMap::new();

    for summary in summaries {
        if exclude_chat_id.is_some_and(|ex| ex == summary.id) {
            continue;
        }
        let Ok(chat) = store.load(project, &summary.id) else {
            continue;
        };
        if chat.subagent.is_some() {
            continue;
        }
        let segments = extract_chat_segments(&chat);
        if segments.is_empty() {
            continue;
        }
        let mut tf: HashMap<String, usize> = HashMap::new();
        let mut doc_len = 0usize;
        let mut full = String::new();
        for (role, text) in &segments {
            let weight = if *role == "title" { 3 } else { 1 };
            for tok in tokenize(text) {
                *tf.entry(tok).or_insert(0) += weight;
                doc_len += weight;
            }
            full.push_str(text);
            full.push('\n');
        }
        let unique: HashSet<&String> = tf.keys().collect();
        for tok in unique {
            *df.entry(tok.clone()).or_insert(0) += 1;
        }
        docs.push(IndexedDoc {
            chat_id: chat.id,
            title: chat.title,
            updated: chat.updated,
            segments,
            tf,
            doc_len,
            lower_full: full.to_lowercase(),
        });
    }

    if docs.is_empty() {
        return Vec::new();
    }
    let n_docs = docs.len() as f64;
    let avg_dl = (docs.iter().map(|d| d.doc_len).sum::<usize>() as f64 / n_docs).max(1.0);

    // Precompute actual document frequency for any prefix terms (`term*`).
    let prefix_df: HashMap<&str, usize> = raw_terms
        .iter()
        .filter_map(|t| t.strip_suffix('*'))
        .map(|prefix| {
            let count = docs
                .iter()
                .filter(|d| d.tf.keys().any(|k| k.starts_with(prefix)))
                .count();
            (prefix, count)
        })
        .collect();

    let mut hits: Vec<SessionSearchHit> = Vec::new();
    for doc in &docs {
        let mut score = 0.0f64;
        for term in &raw_terms {
            if let Some(prefix) = term.strip_suffix('*') {
                // Prefix match across document vocabulary using actual corpus DF.
                let matched_tf: usize = doc
                    .tf
                    .iter()
                    .filter(|(k, _)| k.starts_with(prefix))
                    .map(|(_, &v)| v)
                    .sum();
                if matched_tf > 0 {
                    let df_p = (*prefix_df.get(prefix).unwrap_or(&1)).max(1) as f64;
                    let idf = ((n_docs - df_p + 0.5) / (df_p + 0.5) + 1.0).ln().max(0.1);
                    let tf_f = matched_tf as f64;
                    score += idf
                        * (tf_f * (BM25_K1 + 1.0))
                        / (tf_f + BM25_K1 * (1.0 - BM25_B + BM25_B * (doc.doc_len as f64 / avg_dl)));
                }
            } else if let Some(&freq) = doc.tf.get(term) {
                let df_t = *df.get(term).unwrap_or(&1) as f64;
                let idf = ((n_docs - df_t + 0.5) / (df_t + 0.5) + 1.0).ln().max(0.1);
                let tf_f = freq as f64;
                score += idf
                    * (tf_f * (BM25_K1 + 1.0))
                    / (tf_f + BM25_K1 * (1.0 - BM25_B + BM25_B * (doc.doc_len as f64 / avg_dl)));
            }
        }
        if score <= 0.0 {
            continue;
        }
        if raw_terms.len() > 1 && doc.lower_full.contains(&phrase) {
            score *= 1.35;
        }
        // Pick the best matching segment for the excerpt.
        let (best_role, best_seg) = doc
            .segments
            .iter()
            .max_by_key(|(role, text)| {
                let lower = text.to_lowercase();
                let hits_in_seg = raw_terms
                    .iter()
                    .filter(|t| lower.contains(t.trim_end_matches('*')))
                    .count();
                let role_bonus = usize::from(*role == "summary" || *role == "assistant");
                hits_in_seg * 10 + role_bonus
            })
            .map(|(r, s)| (*r, s.as_str()))
            .unwrap_or(("title", doc.title.as_str()));

        hits.push(SessionSearchHit {
            chat_id: doc.chat_id.clone(),
            title: doc.title.clone(),
            updated: doc.updated,
            score,
            role: best_role.to_string(),
            snippet: build_snippet(best_seg, &raw_terms),
        });
    }

    hits.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.updated.cmp(&a.updated))
    });
    hits.truncate(limit.min(MAX_RESULTS));
    hits
}

/// Opt-in agent-callable cross-session recall [`ToolProvider`] (`session_search`).
#[derive(Clone)]
pub struct SessionSearchProvider {
    store: ChatStore,
    project: String,
    exclude_chat_id: Option<String>,
    masker: Option<Arc<SecretMasker>>,
}

impl SessionSearchProvider {
    pub fn new(store: ChatStore, project: impl Into<String>) -> Self {
        Self {
            store,
            project: project.into(),
            exclude_chat_id: None,
            masker: None,
        }
    }

    pub fn with_exclude_chat_id(mut self, chat_id: Option<String>) -> Self {
        self.exclude_chat_id = chat_id;
        self
    }

    pub fn with_secret_masker(mut self, masker: Arc<SecretMasker>) -> Self {
        self.masker = Some(masker);
        self
    }

    pub fn tool_definition() -> Value {
        json!({
            "type": "function",
            "function": {
                "name": "session_search",
                "description": "Search past saved sessions in this project using BM25 + prefix matching (`term*`) to recall prior bugs, fixes, and architecture decisions.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Keywords, exact phrase, or prefix terms (e.g. \"seatbelt* sandbox\")."
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum matching sessions to return (1..=10, default 5)."
                        }
                    },
                    "required": ["query"]
                }
            }
        })
    }
}

impl ToolProvider for SessionSearchProvider {
    fn definitions(&self) -> Vec<Value> {
        vec![Self::tool_definition()]
    }

    fn handles(&self, name: &str) -> bool {
        name == "session_search"
    }

    fn needs_approval(&self, _name: &str, _policy: crate::engine::ApprovalPolicy) -> bool {
        false
    }

    fn replay_policy(&self, _name: &str) -> ReplayPolicy {
        ReplayPolicy::Safe
    }

    fn run(
        &self,
        _name: &str,
        arguments: &str,
        _cancel: watch::Receiver<bool>,
        _on_output: Option<OutputCallback>,
    ) -> Pin<Box<dyn Future<Output = String> + Send + '_>> {
        let raw_args = arguments.to_string();
        let store = self.store.clone();
        let project = self.project.clone();
        let exclude = self.exclude_chat_id.clone();
        let masker = self.masker.clone();
        Box::pin(async move {
            let defs = vec![Self::tool_definition()];
            let schema = crate::wire::find_tool_parameters_schema(&defs, "session_search");
            let repaired = crate::wire::repair_tool_arguments_with_schema(
                if raw_args.trim().is_empty() { "{}" } else { &raw_args },
                schema,
            );
            let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&repaired) else {
                return "Error: `session_search` expects a JSON object with `query`.".into();
            };
            let Some(query) = map
                .get("query")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                return "Error: `session_search` requires a non-empty `query`.".into();
            };
            let limit = map
                .get("limit")
                .and_then(Value::as_u64)
                .map(|v| (v as usize).clamp(1, MAX_RESULTS))
                .unwrap_or(DEFAULT_RESULTS);
            let query_owned = query.to_string();
            let hits = tokio::task::spawn_blocking(move || {
                search_sessions_bm25(&store, &project, &query_owned, limit, exclude.as_deref())
            })
            .await
            .unwrap_or_default();

            if hits.is_empty() {
                return format!("No past sessions matched `{query}`.");
            }
            let mut out = format!("Matched {} past session(s) for `{query}`:\n", hits.len());
            for (i, h) in hits.iter().enumerate() {
                let (title, snippet) = if let Some(m) = &masker {
                    (
                        m.mask(&h.title).into_owned(),
                        m.mask(&h.snippet).into_owned(),
                    )
                } else {
                    (h.title.clone(), h.snippet.clone())
                };
                out.push_str(&format!(
                    "{}. [{}] \"{}\" (score {:.2}, {})\n   {}\n",
                    i + 1,
                    h.chat_id,
                    title,
                    h.score,
                    h.role,
                    snippet
                ));
            }
            out
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn bm25_ranks_relevant_sessions_supports_prefix_and_excludes_active_chat() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-session-index-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let store = ChatStore::at(&dir);

        let mut c1 = Chat::new("proj");
        c1.title = "Seatbelt sandbox path fix".into();
        c1.messages.push(json!({"role": "user", "content": "Fix macOS Seatbelt globstar rule for secrets"}));
        c1.messages.push(json!({"role": "assistant", "content": "Updated seatbelt_regex_for_rule to deny trailing globstar dirs."}));
        store.save(&mut c1).unwrap();

        let mut c2 = Chat::new("proj");
        c2.title = "Theme color contrast".into();
        c2.messages.push(json!({"role": "user", "content": "Adjust Nord palette WCAG contrast"}));
        store.save(&mut c2).unwrap();

        let hits = search_sessions_bm25(&store, "proj", "seat* globstar", 5, Some(&c2.id));
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].chat_id, c1.id);
        assert!(hits[0].snippet.contains("Seatbelt") || hits[0].snippet.contains("globstar"));

        let provider = SessionSearchProvider::new(store.clone(), "proj")
            .with_exclude_chat_id(Some(c2.id.clone()));
        let (_tx, rx) = watch::channel(false);
        let res = provider
            .run("session_search", r#"{"query":"seat* globstar"}"#, rx, None)
            .await;
        assert!(res.contains(&c1.id), "{res}");
        assert!(res.contains("Seatbelt"), "{res}");

        // Hyphenated, file-path, Rust-path, and Unicode uppercase queries must match,
        // and secrets inside `chat.title` must be masked by `SessionSearchProvider`.
        let mut c3 = Chat::new("proj");
        c3.title = "Debug llama-server token sk-secret-1234567890abcdef".into();
        c3.messages.push(json!({
            "role": "user",
            "content": "Check src/auth.rs and Chat::fork for Über handling"
        }));
        store.save(&mut c3).unwrap();

        let hyphen_hits = search_sessions_bm25(&store, "proj", "llama-server src/auth.rs", 5, None);
        assert_eq!(hyphen_hits.len(), 1);
        assert_eq!(hyphen_hits[0].chat_id, c3.id);

        let unicode_hits = search_sessions_bm25(&store, "proj", "Chat::fork ÜBER", 5, None);
        assert_eq!(unicode_hits.len(), 1);
        assert_eq!(unicode_hits[0].chat_id, c3.id);

        // A quoted exact-phrase query earns the same phrase boost as the unquoted phrase.
        let unquoted = search_sessions_bm25(&store, "proj", "globstar rule", 5, None);
        let quoted = search_sessions_bm25(&store, "proj", "\"globstar rule\"", 5, None);
        assert_eq!(quoted.len(), 1);
        assert_eq!(quoted[0].chat_id, c1.id);
        assert!((quoted[0].score - unquoted[0].score).abs() < 1e-9, "{quoted:?} vs {unquoted:?}");

        let masker = Arc::new(SecretMasker::from_provider_env(
            &[],
            &[("TEST_KEY", "sk-secret-1234567890abcdef")],
        ));
        let masked_provider = SessionSearchProvider::new(store.clone(), "proj")
            .with_secret_masker(masker);
        let (_tx2, rx2) = watch::channel(false);
        let masked_res = masked_provider
            .run("session_search", r#"{"query":"llama-server"}"#, rx2, None)
            .await;
        assert!(
            !masked_res.contains("sk-secret-1234567890abcdef"),
            "secret in chat title must be masked: {masked_res}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
