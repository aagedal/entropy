//! Opt-in scripted read-only `batch` query tool ("Code Mode").
//!
//! Lets the model execute a short sequence of read-only workspace and Git queries
//! (`glob`, `grep`, `read`, `outline`, `git_read`) in a single tool call, chaining file lists
//! from `glob`/`grep` into subsequent steps and filtering/trimming output locally before it
//! ever enters the conversation context window.
//!
//! All filesystem operations execute through [`Workspace::run`] (preserving `hidden_paths`,
//! symlink containment, `.gitignore`, `HostFileSystem`, and `FileReadTracker`) and all Git
//! operations execute through [`GitReadProvider`]. Zero base prompt tokens when disabled.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use regex::RegexBuilder;
use serde_json::{Value, json};
use tokio::sync::watch;

use super::{GitReadProvider, OutputCallback, ReplayPolicy, ToolProvider, Workspace, clip};

const MAX_BATCH_STEPS: usize = 12;
const MAX_CHAINED_FILES: usize = 10;
const MAX_TOTAL_BATCH_SUBOPS: usize = 32;
const DEFAULT_CHAINED_FILES: usize = 5;
const DEFAULT_STEP_MAX_CHARS: usize = 6_000;
const DEFAULT_TOTAL_MAX_CHARS: usize = 24_000;
const FILTER_REGEX_SIZE_LIMIT: usize = 256 * 1024;

/// Strictly read-only batched query [`ToolProvider`] (`batch`).
#[derive(Clone)]
pub struct BatchQueryProvider {
    workspace: Arc<Workspace>,
    git_read: GitReadProvider,
    max_total_chars: usize,
}

impl BatchQueryProvider {
    pub fn new(workspace: Arc<Workspace>, git_read: GitReadProvider) -> Self {
        Self {
            workspace,
            git_read,
            max_total_chars: DEFAULT_TOTAL_MAX_CHARS,
        }
    }

    pub fn with_max_total_chars(mut self, max_chars: usize) -> Self {
        self.max_total_chars = max_chars.clamp(4_000, 48_000);
        self
    }

    /// Returns the static OpenAI-format tool schema for `batch` (usable for inspection without
    /// constructing a live workspace).
    pub fn tool_definition() -> Value {
        json!({
            "type": "function",
            "function": {
                "name": "batch",
                "description": "Execute up to 12 read-only workspace/Git queries (glob, grep, read, outline, git_read) in one step with local regex filtering, head/tail trimming, and `from_prev` file chaining.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "queries": {
                            "type": "array",
                            "description": "Ordered list of read-only query steps (1..=12).",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "op": { "type": "string", "enum": ["glob", "grep", "read", "outline", "git_read"] },
                                    "label": { "type": "string" },
                                    "path": { "type": "string" },
                                    "pattern": { "type": "string" },
                                    "glob": { "type": "string" },
                                    "offset": { "type": "integer" },
                                    "limit": { "type": "integer" },
                                    "context": { "type": "integer" },
                                    "files_only": { "type": "boolean" },
                                    "git_op": { "type": "string", "enum": ["status", "diff", "log", "show", "blame"] },
                                    "rev": { "type": "string" },
                                    "from_prev": { "type": "boolean", "description": "Iterate over files returned by the previous glob/grep step." },
                                    "max_files": { "type": "integer", "description": "Max chained files for from_prev (default 5, max 10)." },
                                    "filter": { "type": "string", "description": "Optional local regex to retain matching lines only." },
                                    "head": { "type": "integer", "description": "Keep only the first N lines." },
                                    "tail": { "type": "integer", "description": "Keep only the last N lines." }
                                },
                                "required": ["op"]
                            }
                        }
                    },
                    "required": ["queries"]
                }
            }
        })
    }

    /// Extracts relative workspace file paths from a prior `glob` or `grep` output so a
    /// subsequent step with `from_prev: true` can iterate over them cleanly.
    fn extract_paths_from_output(op: &str, output: &str, max_files: usize) -> Vec<String> {
        let mut out = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for raw_line in output.lines() {
            if out.len() >= max_files {
                break;
            }
            let line = raw_line.trim();
            if line.is_empty()
                || line.starts_with("Error:")
                || line.starts_with("No ")
                || line.starts_with('(')
                || line.starts_with('[')
            {
                continue;
            }
            let candidate = match op {
                "grep" => {
                    // `grep` emits either `path/to/file.rs:42:...` or `path/to/file.rs (3 matches)`.
                    let without_count = line
                        .rsplit_once(" (")
                        .filter(|(_, tail)| tail.ends_with("matches)") || tail.ends_with("match)"))
                        .map_or(line, |(head, _)| head);
                    // Preserve Windows drive-letter colons like `C:\foo\bar.rs:42:...`.
                    let colon_search_start = if without_count.len() >= 2
                        && without_count.as_bytes()[0].is_ascii_alphabetic()
                        && without_count.as_bytes()[1] == b':'
                    {
                        2
                    } else {
                        0
                    };
                    without_count[colon_search_start..]
                        .find(':')
                        .map_or(without_count, |rel| &without_count[..colon_search_start + rel])
                        .trim()
                }
                _ => line,
            };
            if candidate.is_empty() || candidate.starts_with('-') {
                continue;
            }
            if seen.insert(candidate.to_string()) {
                out.push(candidate.to_string());
            }
        }
        out
    }

    /// Applies optional local `filter` regex and `head`/`tail` line slicing to a step result so
    /// noisy intermediate lines never bloat the model's context window.
    fn postprocess_output(
        raw: &str,
        filter: Option<&str>,
        head: Option<usize>,
        tail: Option<usize>,
    ) -> Result<String, String> {
        let mut lines: Vec<&str> = raw.lines().collect();
        if let Some(pat) = filter.map(str::trim).filter(|s| !s.is_empty()) {
            let re = RegexBuilder::new(pat)
                .size_limit(FILTER_REGEX_SIZE_LIMIT)
                .build()
                .map_err(|e| format!("Error: invalid `filter` regex `{pat}`: {e}"))?;
            lines.retain(|l| re.is_match(l));
        }
        if let Some(h) = head {
            lines.truncate(h.min(500));
        }
        if let Some(t) = tail {
            let t = t.min(500);
            if lines.len() > t {
                let start = lines.len() - t;
                lines = lines[start..].to_vec();
            }
        }
        Ok(lines.join("\n"))
    }

    async fn run_single_op(
        &self,
        op: &str,
        step: &Value,
        override_path: Option<&str>,
        cancel: watch::Receiver<bool>,
    ) -> String {
        match op {
            "glob" => {
                let mut args = serde_json::Map::new();
                if let Some(pat) = step.get("pattern").and_then(Value::as_str) {
                    args.insert("pattern".into(), Value::String(pat.to_string()));
                }
                if let Some(p) = override_path.or_else(|| step.get("path").and_then(Value::as_str))
                {
                    args.insert("path".into(), Value::String(p.to_string()));
                }
                let raw = serde_json::to_string(&Value::Object(args)).unwrap_or_default();
                self.workspace.run("glob", &raw, cancel).await
            }
            "grep" => {
                let mut args = serde_json::Map::new();
                if let Some(pat) = step.get("pattern").and_then(Value::as_str) {
                    args.insert("pattern".into(), Value::String(pat.to_string()));
                }
                if let Some(p) = override_path.or_else(|| step.get("path").and_then(Value::as_str))
                {
                    args.insert("path".into(), Value::String(p.to_string()));
                }
                if let Some(glob) = step
                    .get("include")
                    .or_else(|| step.get("glob"))
                    .and_then(Value::as_str)
                {
                    args.insert("include".into(), Value::String(glob.to_string()));
                }
                if let Some(ctx) = step.get("context").and_then(Value::as_u64) {
                    args.insert("context".into(), json!(ctx));
                }
                if let Some(fo) = step.get("files_only").and_then(Value::as_bool) {
                    args.insert("files_only".into(), Value::Bool(fo));
                }
                // Forward `offset` so following grep's own "pass offset=N" hint pages forward.
                if let Some(off) = step.get("offset").and_then(Value::as_u64) {
                    args.insert("offset".into(), json!(off));
                }
                let raw = serde_json::to_string(&Value::Object(args)).unwrap_or_default();
                self.workspace.run("grep", &raw, cancel).await
            }
            "read" | "outline" => {
                let mut args = serde_json::Map::new();
                let path = override_path.or_else(|| step.get("path").and_then(Value::as_str));
                if let Some(p) = path {
                    args.insert("path".into(), Value::String(p.to_string()));
                }
                if op == "outline" {
                    args.insert("outline".into(), Value::Bool(true));
                } else {
                    if let Some(off) = step.get("offset").and_then(Value::as_u64) {
                        args.insert("offset".into(), json!(off));
                    }
                    if let Some(lim) = step.get("limit").and_then(Value::as_u64) {
                        args.insert("limit".into(), json!(lim));
                    }
                    // Force fresh reads when local postprocessing (`filter`/`head`/`tail`) is
                    // requested so session `FileReadTracker` dedup placeholders don't wipe results.
                    let needs_force = step.get("force").and_then(Value::as_bool).unwrap_or(false)
                        || step
                            .get("filter")
                            .and_then(Value::as_str)
                            .is_some_and(|s| !s.trim().is_empty())
                        || step.get("head").is_some()
                        || step.get("tail").is_some();
                    if needs_force {
                        args.insert("force".into(), Value::Bool(true));
                    }
                }
                let raw = serde_json::to_string(&Value::Object(args)).unwrap_or_default();
                let res = self.workspace.run("read", &raw, cancel).await;
                if op == "read"
                    && let Some(p) = path
                {
                    // The workspace recorded the full delivered range, but batch output is
                    // filtered (`filter`/`head`/`tail`) and clipped before the model sees it.
                    self.workspace.forget_read_ranges(p);
                }
                if crate::attachments::is_encoded_tool_image(&res) {
                    "[image file — call `read` directly to inspect image contents]".to_string()
                } else {
                    res
                }
            }
            "git_read" => {
                let mut args = serde_json::Map::new();
                let git_op = step
                    .get("git_op")
                    .and_then(Value::as_str)
                    .unwrap_or("status");
                args.insert("op".into(), Value::String(git_op.to_string()));
                if let Some(p) = override_path.or_else(|| step.get("path").and_then(Value::as_str))
                {
                    args.insert("path".into(), Value::String(p.to_string()));
                }
                if let Some(rev) = step.get("rev").and_then(Value::as_str) {
                    args.insert("rev".into(), Value::String(rev.to_string()));
                }
                if let Some(lim) = step.get("limit").and_then(Value::as_u64) {
                    args.insert("limit".into(), json!(lim));
                }
                let raw = serde_json::to_string(&Value::Object(args)).unwrap_or_default();
                self.git_read.run("git_read", &raw, cancel, None).await
            }
            other => format!(
                "Error: unsupported batch op `{other}` (expected glob, grep, read, outline, or git_read)."
            ),
        }
    }
}

impl ToolProvider for BatchQueryProvider {
    fn definitions(&self) -> Vec<Value> {
        vec![Self::tool_definition()]
    }

    fn handles(&self, name: &str) -> bool {
        name == "batch"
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
        cancel: watch::Receiver<bool>,
        _on_output: Option<OutputCallback>,
    ) -> Pin<Box<dyn Future<Output = String> + Send + '_>> {
        let arguments = arguments.to_string();
        Box::pin(async move {
            let defs = self.definitions();
            let schema = crate::wire::find_tool_parameters_schema(&defs, "batch");
            let repaired = crate::wire::repair_tool_arguments_with_schema(
                if arguments.trim().is_empty() { "{}" } else { &arguments },
                schema,
            );
            let parsed = match serde_json::from_str::<Value>(&repaired) {
                Ok(Value::Object(map)) => Value::Object(map),
                _ => return "Error: `batch` expects a JSON object with `queries`.".into(),
            };
            let Some(queries) = parsed.get("queries").and_then(Value::as_array) else {
                return "Error: `batch` requires a non-empty `queries` array.".into();
            };
            if queries.is_empty() {
                return "Error: `batch` requires at least 1 query step.".into();
            }
            if queries.len() > MAX_BATCH_STEPS {
                return format!(
                    "Error: `batch` supports at most {MAX_BATCH_STEPS} query steps per call (got {}).",
                    queries.len()
                );
            }

            let mut sections: Vec<String> = Vec::with_capacity(queries.len());
            let mut prev_op = String::new();
            let mut prev_raw_output = String::new();
            let mut total_subops: usize = 0;

            for (idx, step) in queries.iter().enumerate() {
                if *cancel.borrow() {
                    sections.push("(batch cancelled)".into());
                    break;
                }
                if total_subops >= MAX_TOTAL_BATCH_SUBOPS {
                    sections.push(format!(
                        "(batch sub-operation limit of {MAX_TOTAL_BATCH_SUBOPS} reached)"
                    ));
                    break;
                }
                let Some(op) = step
                    .get("op")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                else {
                    sections.push(format!("### Step {}\nError: missing `op`.", idx + 1));
                    continue;
                };
                let label = step
                    .get("label")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|l| format!("Step {} ({op}: {l})", idx + 1))
                    .unwrap_or_else(|| format!("Step {} ({op})", idx + 1));

                let from_prev = step
                    .get("from_prev")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let filter = step.get("filter").and_then(Value::as_str);
                let head = step.get("head").and_then(Value::as_u64).map(|v| v as usize);
                let tail = step.get("tail").and_then(Value::as_u64).map(|v| v as usize);

                let raw_step_out = if from_prev {
                    if !matches!(prev_op.as_str(), "glob" | "grep") {
                        "Error: `from_prev: true` requires the immediately preceding step to be `glob` or `grep`.".to_string()
                    } else {
                        let remaining = MAX_TOTAL_BATCH_SUBOPS.saturating_sub(total_subops);
                        let max_files = step
                            .get("max_files")
                            .and_then(Value::as_u64)
                            .map(|v| (v as usize).clamp(1, MAX_CHAINED_FILES))
                            .unwrap_or(DEFAULT_CHAINED_FILES)
                            .min(remaining);
                        let paths =
                            Self::extract_paths_from_output(&prev_op, &prev_raw_output, max_files);
                        if paths.is_empty() {
                            "(no files from previous step)".to_string()
                        } else {
                            let mut parts = Vec::with_capacity(paths.len());
                            for p in &paths {
                                if *cancel.borrow() {
                                    parts.push("(cancelled)".into());
                                    break;
                                }
                                total_subops += 1;
                                let res = self.run_single_op(op, step, Some(p), cancel.clone()).await;
                                let trimmed = match Self::postprocess_output(&res, filter, head, tail) {
                                    Ok(s) => s,
                                    Err(e) => e,
                                };
                                parts.push(format!(
                                    "--- {p} ---\n{}",
                                    clip(&trimmed, DEFAULT_STEP_MAX_CHARS / 2)
                                ));
                            }
                            parts.join("\n")
                        }
                    }
                } else {
                    total_subops += 1;
                    let res = self.run_single_op(op, step, None, cancel.clone()).await;
                    match Self::postprocess_output(&res, filter, head, tail) {
                        Ok(s) => s,
                        Err(e) => e,
                    }
                };

                prev_op = op.to_string();
                prev_raw_output = raw_step_out.clone();
                let body = if raw_step_out.trim().is_empty() {
                    "(empty)".to_string()
                } else {
                    clip(&raw_step_out, DEFAULT_STEP_MAX_CHARS)
                };
                sections.push(format!("### {label}\n{body}"));
            }

            clip(&sections.join("\n\n"), self.max_total_chars)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::path_rules::PathBoundaryRules;
    use crate::tools::WorkspaceFolder;

    #[tokio::test]
    async fn batch_chains_glob_into_read_applies_filter_and_blocks_hidden_paths() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-batch-query-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(
            dir.join("src/a.rs"),
            "pub fn alpha() -> i32 { 1 }\nfn internal() {}\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("src/b.rs"),
            "pub fn beta() -> i32 { 2 }\nfn helper() {}\n",
        )
        .unwrap();
        std::fs::write(dir.join(".env"), "API_SECRET=TOP_SECRET_VALUE\n").unwrap();

        let rules = PathBoundaryRules::new(vec![".env".into()], vec![]);
        let ws = Arc::new(
            Workspace::new(
                &[WorkspaceFolder {
                    path: dir.clone(),
                    writable: false,
                }],
                None,
                false,
            )
            .unwrap()
            .with_path_rules(rules.clone()),
        );
        let git_read = GitReadProvider::new(dir.clone(), rules);
        let provider = BatchQueryProvider::new(ws, git_read);
        let (_tx, rx) = watch::channel(false);

        let args = json!({
            "queries": [
                { "op": "glob", "pattern": "src/*.rs", "label": "rs files" },
                { "op": "read", "from_prev": true, "filter": "pub fn ", "label": "public fns" },
                { "op": "read", "path": ".env", "label": "hidden check" }
            ]
        })
        .to_string();

        let out = provider.run("batch", &args, rx, None).await;
        assert!(out.contains("pub fn alpha"), "{out}");
        assert!(out.contains("pub fn beta"), "{out}");
        assert!(!out.contains("fn internal"), "filter should strip non-matching lines: {out}");
        assert!(!out.contains("TOP_SECRET_VALUE"), "hidden_paths must be enforced: {out}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn batch_read_does_not_dedup_later_reads_and_grep_honors_offset() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-batch-query-dedup-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src")).unwrap();
        let body: String = (1..=300).map(|i| format!("line {i} needle\n")).collect();
        std::fs::write(dir.join("src/big.rs"), &body).unwrap();

        let rules = PathBoundaryRules::default();
        let ws = Arc::new(
            Workspace::new(
                &[WorkspaceFolder {
                    path: dir.clone(),
                    writable: false,
                }],
                None,
                false,
            )
            .unwrap()
            .with_path_rules(rules.clone())
            .with_read_tracker(Arc::new(crate::tools::FileReadTracker::new())),
        );
        let git_read = GitReadProvider::new(dir.clone(), rules);
        let provider = BatchQueryProvider::new(ws.clone(), git_read);
        let (_tx, rx) = watch::channel(false);

        // The batch step only shows the first 5 lines to the model.
        let args = json!({ "queries": [ { "op": "read", "path": "src/big.rs", "head": 5 } ] });
        let out = provider.run("batch", &args.to_string(), rx.clone(), None).await;
        assert!(out.contains("line 1 needle") && !out.contains("line 150 needle"), "{out}");

        // A later direct read of lines the model never saw must return them, not a dedup stub.
        let direct = ws
            .run("read", r#"{"path":"src/big.rs","offset":120,"limit":60}"#, rx.clone())
            .await;
        assert!(direct.contains("line 150 needle"), "{direct}");
        assert!(!direct.contains("unchanged since earlier read"), "{direct}");

        // grep pagination through batch must forward `offset`.
        let page2 = json!({ "queries": [ { "op": "grep", "pattern": "needle", "offset": 60 } ] });
        let out = provider.run("batch", &page2.to_string(), rx, None).await;
        assert!(out.contains("line 61 needle"), "{out}");
        assert!(!out.contains("src/big.rs:1: line 1 needle"), "{out}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn batch_grep_glob_filter_and_filtered_reread_and_from_prev_guard() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-batch-query-grep-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(dir.join("src/keep.rs"), "pub fn needle_fn() {}\nother line\n").unwrap();
        std::fs::write(dir.join("src/skip.txt"), "needle_fn in txt\n").unwrap();

        let rules = PathBoundaryRules::default();
        let tracker = Arc::new(crate::tools::FileReadTracker::new());
        let ws = Arc::new(
            Workspace::new(
                &[WorkspaceFolder {
                    path: dir.clone(),
                    writable: false,
                }],
                None,
                false,
            )
            .unwrap()
            .with_path_rules(rules.clone())
            .with_read_tracker(tracker),
        );
        let git_read = GitReadProvider::new(dir.clone(), rules);
        let provider = BatchQueryProvider::new(ws.clone(), git_read);
        let (_tx, rx) = watch::channel(false);

        // Pre-populate read tracker for src/keep.rs.
        let _ = ws
            .run("read", r#"{"path":"src/keep.rs"}"#, rx.clone())
            .await;

        let args = json!({
            "queries": [
                { "op": "grep", "pattern": "needle_fn", "glob": "*.rs" },
                { "op": "read", "path": "src/keep.rs", "filter": "needle_fn" },
                { "op": "read", "from_prev": true }
            ]
        })
        .to_string();

        let out = provider.run("batch", &args, rx, None).await;
        assert!(out.contains("keep.rs"), "grep glob should match .rs: {out}");
        assert!(!out.contains("skip.txt"), "grep glob should exclude .txt: {out}");
        assert!(
            out.contains("pub fn needle_fn"),
            "filtered re-read must bypass FileReadTracker dedup: {out}"
        );
        assert!(
            out.contains("requires the immediately preceding step to be `glob` or `grep`"),
            "from_prev after read must error cleanly: {out}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
