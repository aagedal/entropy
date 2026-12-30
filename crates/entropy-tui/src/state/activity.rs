//! Grouped tool activity (`transcript_verbosity = "grouped"`).
//!
//! Consecutive tool calls inside a turn (assistant steps that carry only reasoning + `tool_calls`,
//! plus their `role: "tool"` results) collapse into a single expandable activity row such as
//! `▸ Read 4 files, searched 2 patterns, ran 3 commands (1 failed) · 12s`. Assistant prose, user
//! prompts, compaction/clear boundaries, failed tool results, and interrupted calls always stay
//! visible.
//!
//! [`ActivityIndex`] is maintained incrementally over the append-only `chat.messages` list: new
//! messages only rescan the trailing (possibly still growing) group, so long threads stay O(delta)
//! per update instead of O(messages).

use std::collections::HashMap;

use serde_json::Value;

/// Sentinel for messages that don't belong to any activity group.
const NO_GROUP: u32 = u32::MAX;

/// Aggregated counters for one activity group.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ActivityStats {
    /// Completed tool results in the group.
    pub tools: usize,
    /// Files read (`read` counts every entry of a batched `paths` list).
    pub reads: usize,
    /// `grep` / `glob` / `session_search` patterns.
    pub searches: usize,
    /// Distinct paths touched by `edit` / `write` (calls without a path count individually).
    pub edited_paths: Vec<String>,
    pub edits_without_path: usize,
    pub lines_added: usize,
    pub lines_removed: usize,
    /// `bash` commands.
    pub commands: usize,
    pub subagents: usize,
    /// `web_fetch` / `web_search` calls.
    pub web: usize,
    /// `tasks` checklist updates.
    pub tasks: usize,
    /// Any other tool (MCP, custom tools, `lsp`, `batch`, `ask_user`, …).
    pub other: usize,
    /// Tool results that reported an error, were declined, or exited non-zero.
    pub failed: usize,
    /// `tool_call_id` of the first completed tool result (used for single-call row labels).
    pub first_call_id: Option<String>,
    /// Tool name of the first completed tool result.
    pub first_tool: Option<String>,
}

impl ActivityStats {
    pub fn edited_files(&self) -> usize {
        self.edited_paths.len() + self.edits_without_path
    }
}

/// One contiguous run of collapsible tool activity in `chat.messages[start..end]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActivityGroup {
    pub start: usize,
    /// Exclusive end index.
    pub end: usize,
    pub stats: ActivityStats,
}

#[derive(Debug, Clone, Copy)]
struct MemberSlot {
    group: u32,
    failed: bool,
}

/// Incrementally maintained grouping of `chat.messages` into activity runs.
#[derive(Debug, Default)]
pub struct ActivityIndex {
    /// `(clear_before_index, compaction_before_index)` the index was built against.
    key: Option<(Option<usize>, Option<usize>)>,
    scanned: usize,
    groups: Vec<ActivityGroup>,
    slots: Vec<MemberSlot>,
}

impl ActivityIndex {
    pub fn clear(&mut self) {
        self.key = None;
        self.scanned = 0;
        self.groups.clear();
        self.slots.clear();
    }

    #[cfg(test)]
    pub fn groups(&self) -> &[ActivityGroup] {
        &self.groups
    }

    /// Group containing message `idx`, if any.
    pub fn group_of(&self, idx: usize) -> Option<&ActivityGroup> {
        let slot = self.slots.get(idx)?;
        (slot.group != NO_GROUP)
            .then(|| self.groups.get(slot.group as usize))
            .flatten()
    }

    /// Whether message `idx` is a tool result that failed.
    pub fn is_failed(&self, idx: usize) -> bool {
        self.slots.get(idx).is_some_and(|s| s.failed)
    }

    /// Brings the index up to date with `messages`, rescanning only the trailing group when
    /// messages were appended. `call_owner` maps `tool_call_id -> assistant message index`.
    pub fn sync(
        &mut self,
        messages: &[Value],
        clear_before: Option<usize>,
        compaction_before: Option<usize>,
        call_owner: &HashMap<String, usize>,
    ) {
        let key = (clear_before, compaction_before);
        if self.key != Some(key) || messages.len() < self.scanned {
            self.clear();
            self.key = Some(key);
        }
        if messages.len() == self.scanned {
            return;
        }
        // Re-open the trailing group if it touches the old end (it may keep growing).
        let mut resume = self.scanned;
        if let Some(last) = self.groups.last()
            && last.end == self.scanned
        {
            resume = last.start;
            self.groups.pop();
        }
        self.slots.truncate(resume);

        let mut current: Option<ActivityGroup> = None;
        for (offset, msg) in messages[resume..].iter().enumerate() {
            let idx = resume + offset;
            let member = Some(idx) != compaction_before && is_member(msg);
            if (!member || Some(idx) == clear_before)
                && let Some(done) = current.take()
            {
                self.groups.push(done);
            }
            if !member {
                self.slots.push(MemberSlot {
                    group: NO_GROUP,
                    failed: false,
                });
                continue;
            }
            let group = current.get_or_insert_with(|| ActivityGroup {
                start: idx,
                end: idx,
                stats: ActivityStats::default(),
            });
            group.end = idx + 1;
            let failed = if msg["role"].as_str() == Some("tool") {
                add_tool_result(&mut group.stats, msg, messages, call_owner)
            } else {
                false
            };
            self.slots.push(MemberSlot {
                group: self.groups.len() as u32,
                failed,
            });
        }
        if let Some(done) = current.take() {
            self.groups.push(done);
        }
        self.scanned = messages.len();
    }
}

fn content_is_blank(content: &Value) -> bool {
    match content {
        Value::Null => true,
        Value::String(s) => s.trim().is_empty(),
        Value::Array(parts) => parts.iter().all(|p| {
            p.get("text")
                .and_then(Value::as_str)
                .is_none_or(|t| t.trim().is_empty())
        }),
        _ => false,
    }
}

/// Whether `msg` can be folded into an activity group: tool results, and assistant steps that
/// carry tool calls but no visible prose.
fn is_member(msg: &Value) -> bool {
    match msg["role"].as_str() {
        Some("tool") => true,
        Some("assistant") => {
            msg["tool_calls"].as_array().is_some_and(|c| !c.is_empty())
                && content_is_blank(&msg["content"])
        }
        _ => false,
    }
}

fn tool_result_text(msg: &Value) -> std::borrow::Cow<'_, str> {
    if let Some(display) = msg["entropy_display"].as_str() {
        return std::borrow::Cow::Borrowed(display);
    }
    match &msg["content"] {
        Value::String(s) => std::borrow::Cow::Borrowed(s.as_str()),
        Value::Array(parts) => std::borrow::Cow::Owned(
            parts
                .iter()
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n"),
        ),
        _ => std::borrow::Cow::Borrowed(""),
    }
}

/// Detects a non-zero `bash` exit status from the trailing status line(s) of its output.
pub(crate) fn is_bash_nonzero_exit(trimmed: &str) -> bool {
    for line in trimmed
        .lines()
        .rev()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with("[ctx:") && !l.starts_with("[sandbox]"))
        .take(3)
    {
        if let Some(inner) = line.strip_prefix('(').and_then(|s| s.strip_suffix(')')) {
            let inner_t = inner.trim();
            let status_part = inner_t
                .strip_prefix("no output,")
                .map(str::trim_start)
                .unwrap_or(inner_t);
            let lower = status_part.to_ascii_lowercase();
            if lower == "exit code 0" {
                return false;
            }
            if lower.starts_with("exit code ")
                || lower == "killed by a signal"
                || lower.starts_with("timed out")
                || lower.ends_with("timed out")
            {
                return true;
            }
        }
    }
    false
}

/// Whether a (trimmed) tool result reports a failure the user should see.
pub(crate) fn tool_result_is_error(tool_name: &str, trimmed: &str) -> bool {
    trimmed.starts_with("Error:")
        || trimmed.starts_with("Not run:")
        || trimmed.starts_with("The user declined")
        || trimmed.starts_with("Skipped:")
        || (tool_name == "bash" && is_bash_nonzero_exit(trimmed))
}

/// Looks up `(tool_name, raw_arguments)` for `call_id` via its owning assistant message.
fn lookup_call<'a>(
    call_id: &str,
    messages: &'a [Value],
    call_owner: &HashMap<String, usize>,
) -> Option<(&'a str, &'a str)> {
    let owner = *call_owner.get(call_id)?;
    messages.get(owner)?["tool_calls"]
        .as_array()?
        .iter()
        .find(|c| c["id"].as_str() == Some(call_id))
        .map(|c| {
            (
                c["function"]["name"].as_str().unwrap_or("tool"),
                c["function"]["arguments"].as_str().unwrap_or(""),
            )
        })
}

/// Folds one tool result into `stats`; returns `true` when it failed.
fn add_tool_result(
    stats: &mut ActivityStats,
    msg: &Value,
    messages: &[Value],
    call_owner: &HashMap<String, usize>,
) -> bool {
    let call_id = msg["tool_call_id"].as_str().unwrap_or("");
    let (name, raw_args) = lookup_call(call_id, messages, call_owner).unwrap_or(("tool", ""));
    let text = tool_result_text(msg);
    let trimmed = text.trim();
    let failed = tool_result_is_error(name, trimmed);
    stats.tools += 1;
    if stats.first_call_id.is_none() {
        stats.first_call_id = Some(call_id.to_string());
        stats.first_tool = Some(name.to_string());
    }
    if failed {
        stats.failed += 1;
    }
    let args: Option<Value> = (!raw_args.is_empty())
        .then(|| serde_json::from_str(raw_args).ok())
        .flatten();
    match name {
        "read" => {
            let batched = args
                .as_ref()
                .and_then(|a| a["paths"].as_array())
                .map_or(0, Vec::len);
            stats.reads += batched.max(1);
        }
        "grep" | "glob" | "session_search" => stats.searches += 1,
        "edit" | "write" => {
            match args
                .as_ref()
                .and_then(|a| a["path"].as_str().or_else(|| a["file_path"].as_str()))
            {
                Some(path) if !stats.edited_paths.iter().any(|p| p == path) => {
                    stats.edited_paths.push(path.to_string());
                }
                Some(_) => {}
                None => stats.edits_without_path += 1,
            }
            if !failed {
                for line in trimmed.lines() {
                    if line.starts_with('+') && !line.starts_with("+++") {
                        stats.lines_added += 1;
                    } else if line.starts_with('-') && !line.starts_with("---") {
                        stats.lines_removed += 1;
                    }
                }
            }
        }
        "bash" => stats.commands += 1,
        "subagent" => stats.subagents += 1,
        "web_fetch" | "web_search" => stats.web += 1,
        "tasks" => stats.tasks += 1,
        _ => stats.other += 1,
    }
    failed
}

fn plural(n: usize, one: &str, many: &str) -> String {
    format!("{n} {}", if n == 1 { one } else { many })
}

/// Human-readable activity summary (without failure/duration suffixes), e.g.
/// `Read 4 files, searched 2 patterns, ran 3 commands`.
///
/// When the group holds exactly one tool call, `single` (`(tool_name, args_summary)`) produces a
/// more specific label such as `Ran cargo test`.
pub fn activity_summary_text(stats: &ActivityStats, single: Option<(&str, &str)>) -> String {
    if stats.tools == 1
        && let Some((name, summary)) = single
        && !summary.trim().is_empty()
    {
        let verb = match name {
            "read" => "Read",
            "grep" | "glob" | "session_search" => "Searched",
            "edit" | "write" => "Edited",
            "bash" => "Ran",
            "subagent" => "Delegated",
            "web_fetch" => "Fetched",
            "web_search" => "Searched the web for",
            "tasks" => "Updated tasks",
            _ => "",
        };
        let label = if verb.is_empty() {
            format!("{name} {}", summary.trim())
        } else if name == "tasks" {
            verb.to_string()
        } else {
            format!("{verb} {}", summary.trim())
        };
        return label;
    }

    let mut parts: Vec<String> = Vec::new();
    if stats.reads > 0 {
        parts.push(format!("read {}", plural(stats.reads, "file", "files")));
    }
    if stats.searches > 0 {
        parts.push(format!(
            "searched {}",
            plural(stats.searches, "pattern", "patterns")
        ));
    }
    let edited = stats.edited_files();
    if edited > 0 {
        let mut part = format!("edited {}", plural(edited, "file", "files"));
        if stats.lines_added + stats.lines_removed > 0 {
            part.push_str(&format!(
                " (+{} −{})",
                stats.lines_added, stats.lines_removed
            ));
        }
        parts.push(part);
    }
    if stats.commands > 0 {
        parts.push(format!(
            "ran {}",
            plural(stats.commands, "command", "commands")
        ));
    }
    if stats.subagents > 0 {
        parts.push(format!(
            "delegated to {}",
            plural(stats.subagents, "sub-agent", "sub-agents")
        ));
    }
    if stats.web > 0 {
        parts.push(plural(stats.web, "web lookup", "web lookups"));
    }
    if stats.tasks > 0 {
        parts.push("updated tasks".to_string());
    }
    if stats.other > 0 {
        let noun = if parts.is_empty() {
            plural(stats.other, "tool", "tools")
        } else {
            plural(stats.other, "other tool", "other tools")
        };
        parts.push(format!("used {noun}"));
    }
    let mut text = parts.join(", ");
    if let Some(first) = text.get_mut(0..1) {
        first.make_ascii_uppercase();
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn call(id: &str, name: &str, args: &str) -> Value {
        json!({ "id": id, "type": "function", "function": { "name": name, "arguments": args } })
    }

    fn owners(messages: &[Value]) -> HashMap<String, usize> {
        let mut map = HashMap::new();
        for (idx, m) in messages.iter().enumerate() {
            for c in m["tool_calls"].as_array().into_iter().flatten() {
                map.insert(c["id"].as_str().unwrap().to_string(), idx);
            }
        }
        map
    }

    fn sample() -> Vec<Value> {
        vec![
            json!({ "role": "user", "content": "fix it" }),
            json!({ "role": "assistant", "content": "", "reasoning": "look around", "tool_calls": [
                call("r1", "read", r#"{"paths":["a.rs","b.rs"]}"#),
                call("g1", "grep", r#"{"pattern":"foo"}"#),
            ]}),
            json!({ "role": "tool", "tool_call_id": "r1", "content": "[a.rs: lines 1-3 of 3]\nfn a() {}" }),
            json!({ "role": "tool", "tool_call_id": "g1", "content": "a.rs:1: foo" }),
            json!({ "role": "assistant", "content": null, "tool_calls": [
                call("b1", "bash", r#"{"command":"cargo test"}"#),
                call("e1", "edit", r#"{"path":"a.rs"}"#),
            ]}),
            json!({ "role": "tool", "tool_call_id": "b1", "content": "failed\n(exit code 101)" }),
            json!({ "role": "tool", "tool_call_id": "e1", "content": "@@ -1 +1 @@\n-old\n+new\n+more" }),
            json!({ "role": "assistant", "content": "Done: fixed `a.rs`." }),
        ]
    }

    #[test]
    fn groups_consecutive_tool_steps_and_counts_categories() {
        let msgs = sample();
        let mut index = ActivityIndex::default();
        index.sync(&msgs, None, None, &owners(&msgs));
        assert_eq!(index.groups().len(), 1);
        let g = &index.groups()[0];
        assert_eq!((g.start, g.end), (1, 7));
        assert_eq!(g.stats.tools, 4);
        assert_eq!(g.stats.reads, 2);
        assert_eq!(g.stats.searches, 1);
        assert_eq!(g.stats.commands, 1);
        assert_eq!(g.stats.edited_files(), 1);
        assert_eq!((g.stats.lines_added, g.stats.lines_removed), (2, 1));
        assert_eq!(g.stats.failed, 1);
        assert!(index.is_failed(5));
        assert!(!index.is_failed(6));
        assert!(index.group_of(0).is_none());
        assert!(
            index.group_of(7).is_none(),
            "assistant prose never collapses"
        );
        assert_eq!(
            activity_summary_text(&g.stats, None),
            "Read 2 files, searched 1 pattern, edited 1 file (+2 −1), ran 1 command"
        );
    }

    #[test]
    fn incremental_sync_matches_full_rebuild_and_respects_boundaries() {
        let msgs = sample();
        let own = owners(&msgs);
        let mut inc = ActivityIndex::default();
        for end in 1..=msgs.len() {
            inc.sync(&msgs[..end], None, None, &own);
        }
        let mut full = ActivityIndex::default();
        full.sync(&msgs, None, None, &own);
        assert_eq!(inc.groups(), full.groups());

        // A compaction boundary at a member index forces it out of any group, and a `/clear`
        // boundary splits the run in two.
        let mut split = ActivityIndex::default();
        split.sync(&msgs, Some(4), None, &own);
        let spans: Vec<_> = split.groups().iter().map(|g| (g.start, g.end)).collect();
        assert_eq!(spans, vec![(1, 4), (4, 7)]);
        let mut comp = ActivityIndex::default();
        comp.sync(&msgs, None, Some(4), &own);
        let spans: Vec<_> = comp.groups().iter().map(|g| (g.start, g.end)).collect();
        assert_eq!(spans, vec![(1, 4), (5, 7)]);
    }

    #[test]
    fn narrated_steps_break_groups_and_single_calls_get_specific_labels() {
        let msgs = vec![
            json!({ "role": "user", "content": "run tests" }),
            json!({ "role": "assistant", "content": "Running the suite.", "tool_calls": [
                call("b1", "bash", r#"{"command":"cargo test"}"#),
            ]}),
            json!({ "role": "tool", "tool_call_id": "b1", "content": "ok\n(exit code 0)" }),
        ];
        let mut index = ActivityIndex::default();
        index.sync(&msgs, None, None, &owners(&msgs));
        assert_eq!(index.groups().len(), 1);
        let g = &index.groups()[0];
        assert_eq!((g.start, g.end), (2, 3));
        assert_eq!(g.stats.failed, 0);
        assert_eq!(
            activity_summary_text(&g.stats, Some(("bash", "cargo test"))),
            "Ran cargo test"
        );
        assert_eq!(activity_summary_text(&g.stats, None), "Ran 1 command");
    }
}
