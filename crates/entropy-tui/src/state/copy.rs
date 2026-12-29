//! Extraction and filtering of copyable bash commands, tool outputs, code blocks, and replies
//! for the `/copy` (`Alt+C` / `F5`) interactive clipboard picker.

use std::collections::{HashMap, HashSet};

use super::{AppState, Overlay, truncate_inline};

/// Category of a copyable item extracted from the current conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CopyItemKind {
    /// Fenced shell/bash code block in an assistant Markdown response.
    BashSnippet,
    /// Shell command executed by the agent via the `bash` tool.
    BashCommand,
    /// Output produced by a `bash` tool call.
    BashOutput,
    /// Non-shell fenced code block in an assistant Markdown response.
    CodeBlock,
    /// Full assistant response text.
    Response,
}

impl CopyItemKind {
    /// Human-readable label used in clipboard toast notifications.
    pub fn toast_label(self, badge: &str) -> String {
        match self {
            Self::BashSnippet => format!("{badge} snippet"),
            Self::BashCommand => "bash command".into(),
            Self::BashOutput => "bash output".into(),
            Self::CodeBlock => {
                if badge == "code" {
                    "code block".into()
                } else {
                    format!("{badge} block")
                }
            }
            Self::Response => "assistant response".into(),
        }
    }
}

/// Filter tabs shown at the top of the `/copy` overlay.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CopyFilterTab {
    Bash,
    Outputs,
    Code,
    #[default]
    All,
}

impl CopyFilterTab {
    pub const ALL_TABS: [Self; 4] = [Self::Bash, Self::Outputs, Self::Code, Self::All];

    pub fn label(self) -> &'static str {
        match self {
            Self::Bash => "Bash",
            Self::Outputs => "Outputs",
            Self::Code => "Code",
            Self::All => "All",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Bash => Self::Outputs,
            Self::Outputs => Self::Code,
            Self::Code => Self::All,
            Self::All => Self::Bash,
        }
    }

    pub fn prev(self) -> Self {
        match self {
            Self::Bash => Self::All,
            Self::Outputs => Self::Bash,
            Self::Code => Self::Outputs,
            Self::All => Self::Code,
        }
    }

    pub fn matches(self, kind: CopyItemKind) -> bool {
        match self {
            Self::Bash => matches!(kind, CopyItemKind::BashSnippet | CopyItemKind::BashCommand),
            Self::Outputs => matches!(kind, CopyItemKind::BashOutput),
            Self::Code => matches!(kind, CopyItemKind::BashSnippet | CopyItemKind::CodeBlock),
            Self::All => true,
        }
    }
}

/// One selectable entry in the `/copy` clipboard picker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CopyItem {
    pub kind: CopyItemKind,
    /// Short category/language tag (e.g. `"bash"`, `"$ cmd"`, `"out"`, `"rust"`, `"reply"`).
    pub badge: String,
    /// Concise single-line preview displayed in the picker list.
    pub summary: String,
    /// Exact text copied to the clipboard when selected.
    pub content: String,
    /// Optional context (e.g. the command that produced a `BashOutput`).
    pub context: Option<String>,
    /// Number of lines in `content`.
    pub line_count: usize,
}

/// Returns `true` when a Markdown fenced code block info-string language denotes a shell command/script.
pub fn is_shell_lang(lang: &str) -> bool {
    matches!(
        lang.to_ascii_lowercase().as_str(),
        "bash"
            | "sh"
            | "zsh"
            | "shell"
            | "console"
            | "fish"
            | "dash"
            | "ksh"
            | "csh"
            | "tcsh"
            | "powershell"
            | "pwsh"
            | "ps1"
            | "cmd"
            | "bat"
            | "batch"
            | "shellsession"
            | "shell-session"
            | "terminal"
    )
}

/// Parses fenced code blocks (` ``` ` / `~~~`, 3+ fence chars) from Markdown text, returning
/// `(normalized_lang, body)` pairs in document order. Also preserves an unclosed trailing fence
/// if it already contains non-empty content (e.g. during live streaming).
pub fn extract_fenced_code_blocks(markdown: &str) -> Vec<(String, String)> {
    let mut blocks = Vec::new();
    // (fence char, fence length, normalized lang, opening fence indentation in bytes)
    let mut active_fence: Option<(char, usize, String, usize)> = None;
    let mut body_lines: Vec<&str> = Vec::new();

    for raw_line in markdown.lines() {
        let trimmed = raw_line.trim_start();
        let fence_marker = if trimmed.starts_with("```") {
            let count = trimmed.bytes().take_while(|&b| b == b'`').count();
            let rest = &trimmed[count..];
            // CommonMark: backtick info strings cannot contain backticks (prevents inline ```` ```foo``` ````).
            if active_fence.is_none() && rest.contains('`') {
                None
            } else {
                Some(('`', count, rest))
            }
        } else if trimmed.starts_with("~~~") {
            let count = trimmed.bytes().take_while(|&b| b == b'~').count();
            Some(('~', count, &trimmed[count..]))
        } else {
            None
        };

        if let Some((fch, fcount, fence_rest)) = fence_marker {
            if let Some((open_ch, open_count, open_lang, _)) = &active_fence {
                if fch == *open_ch && fcount >= *open_count && fence_rest.trim().is_empty() {
                    let body = body_lines.join("\n").trim_end_matches(['\n', '\r']).to_string();
                    if !body.trim().is_empty() {
                        blocks.push((open_lang.clone(), body));
                    }
                    active_fence = None;
                    body_lines.clear();
                    continue;
                }
            } else {
                let lang = fence_rest
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '_' && c != '+' && c != '#')
                    .to_ascii_lowercase();
                active_fence = Some((fch, fcount, lang, raw_line.len() - trimmed.len()));
                body_lines.clear();
                continue;
            }
        }

        if let Some((_, _, _, indent)) = &active_fence {
            // CommonMark: strip up to the opening fence's indentation from each content line,
            // so a code block nested under a list item copies without the list's indent.
            let strip = raw_line
                .bytes()
                .take(*indent)
                .take_while(|&b| b == b' ' || b == b'\t')
                .count();
            body_lines.push(&raw_line[strip..]);
        }
    }

    // Preserve non-empty content from an in-progress (unclosed) streaming fence.
    if let Some((_, _, open_lang, _)) = active_fence {
        let body = body_lines.join("\n").trim_end_matches(['\n', '\r']).to_string();
        if !body.trim().is_empty() {
            blocks.push((open_lang, body));
        }
    }

    blocks
}

fn first_meaningful_line(text: &str) -> String {
    text.lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("")
        .to_string()
}

fn push_markdown_blocks(items: &mut Vec<CopyItem>, content: &str) {
    for (lang, body) in extract_fenced_code_blocks(content) {
        let line_count = body.lines().count().max(1);
        let summary = truncate_inline(&first_meaningful_line(&body), 160);
        if is_shell_lang(&lang) {
            items.push(CopyItem {
                kind: CopyItemKind::BashSnippet,
                badge: if lang.is_empty() { "bash".into() } else { lang },
                summary,
                content: body,
                context: None,
                line_count,
            });
        } else {
            items.push(CopyItem {
                kind: CopyItemKind::CodeBlock,
                badge: if lang.is_empty() { "code".into() } else { lang },
                summary,
                content: body,
                context: None,
                line_count,
            });
        }
    }
}

/// Zero-allocation ASCII case-insensitive substring match (`needle_lower` must already be lowercase).
#[inline]
fn contains_ascii_ci(haystack: &str, needle_lower: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle_lower.as_bytes();
    if n.is_empty() {
        return true;
    }
    if h.len() < n.len() {
        return false;
    }
    let first = n[0];
    let limit = h.len() - n.len();
    for i in 0..=limit {
        if h[i].to_ascii_lowercase() == first && h[i..i + n.len()].eq_ignore_ascii_case(n) {
            return true;
        }
    }
    false
}

/// Computes matching indices into `items` for `tab` and case-insensitive whitespace-separated
/// query tokens without allocating lowercased copies of each item's full content.
pub fn filtered_copy_indices(
    items: &[CopyItem],
    tab: CopyFilterTab,
    filter: &str,
) -> Vec<usize> {
    let needles: Vec<String> = filter
        .split_whitespace()
        .map(str::to_ascii_lowercase)
        .collect();
    items
        .iter()
        .enumerate()
        .filter(|(_, item)| tab.matches(item.kind))
        .filter(|(_, item)| {
            if needles.is_empty() {
                return true;
            }
            needles.iter().all(|n| {
                contains_ascii_ci(&item.badge, n)
                    || contains_ascii_ci(&item.content, n)
                    || item
                        .context
                        .as_deref()
                        .is_some_and(|ctx| contains_ascii_ci(ctx, n))
            })
        })
        .map(|(i, _)| i)
        .collect()
}

/// Filters `items` by active `tab` and case-insensitive whitespace-separated query tokens.
pub fn filtered_copy_items<'a>(
    items: &'a [CopyItem],
    tab: CopyFilterTab,
    filter: &str,
) -> Vec<&'a CopyItem> {
    filtered_copy_indices(items, tab, filter)
        .into_iter()
        .map(|idx| &items[idx])
        .collect()
}

/// Picks the best initial tab for `items` (prioritizing Bash commands/snippets -> Outputs -> Code -> All).
pub fn default_copy_tab(items: &[CopyItem]) -> CopyFilterTab {
    for tab in CopyFilterTab::ALL_TABS {
        if items.iter().any(|item| tab.matches(item.kind)) {
            return tab;
        }
    }
    CopyFilterTab::All
}

impl AppState {
    /// Collects copyable bash snippets, `bash` tool commands/outputs, code blocks, and assistant
    /// responses from the active session, ordered newest-first with exact `(kind, content)` dedup.
    pub fn collect_copy_items(&self) -> Vec<CopyItem> {
        let mut call_meta: HashMap<&str, (&str, &str)> = HashMap::new();
        let mut completed_calls: HashSet<&str> = HashSet::new();
        for msg in &self.chat.messages {
            if let Some(calls) = msg["tool_calls"].as_array() {
                for c in calls {
                    if let Some(id) = c["id"].as_str() {
                        let name = c["function"]["name"].as_str().unwrap_or("tool");
                        let args = c["function"]["arguments"].as_str().unwrap_or("");
                        call_meta.insert(id, (name, args));
                    }
                }
            }
            if msg["role"].as_str() == Some("tool")
                && let Some(id) = msg["tool_call_id"].as_str()
            {
                completed_calls.insert(id);
            }
        }

        let mut chronological: Vec<CopyItem> = Vec::new();

        for msg in &self.chat.messages {
            match msg["role"].as_str().unwrap_or("") {
                "assistant" => {
                    if let Some(content) = msg["content"].as_str() {
                        let trimmed = content.trim();
                        if !trimmed.is_empty() {
                            chronological.push(CopyItem {
                                kind: CopyItemKind::Response,
                                badge: "reply".into(),
                                summary: truncate_inline(&first_meaningful_line(trimmed), 160),
                                content: trimmed.to_string(),
                                context: None,
                                line_count: trimmed.lines().count().max(1),
                            });
                            push_markdown_blocks(&mut chronological, trimmed);
                        }
                    }
                    if let Some(calls) = msg["tool_calls"].as_array() {
                        for call in calls {
                            let id = call["id"].as_str().unwrap_or("");
                            let name = call["function"]["name"].as_str().unwrap_or("");
                            if name != "bash" {
                                continue;
                            }
                            let args = call["function"]["arguments"].as_str().unwrap_or("");
                            let cmd = entropy::extract_bash_command(args)
                                .trim_end_matches(['\n', '\r'])
                                .to_string();
                            if !cmd.trim().is_empty() {
                                chronological.push(CopyItem {
                                    kind: CopyItemKind::BashCommand,
                                    badge: "$ cmd".into(),
                                    summary: truncate_inline(&first_meaningful_line(&cmd), 160),
                                    content: cmd.clone(),
                                    context: None,
                                    line_count: cmd.lines().count().max(1),
                                });
                            }
                            if !completed_calls.contains(id)
                                && let Some(live) = self.live_tool_outputs.get(id)
                            {
                                let out_trimmed = live.trim_end_matches(['\n', '\r']);
                                if !out_trimmed.trim().is_empty() {
                                    let ctx = (!cmd.trim().is_empty()).then_some(cmd);
                                    let summary_src = ctx
                                        .as_deref()
                                        .map(|c| format!("$ {}", first_meaningful_line(c)))
                                        .unwrap_or_else(|| first_meaningful_line(out_trimmed));
                                    chronological.push(CopyItem {
                                        kind: CopyItemKind::BashOutput,
                                        badge: "out".into(),
                                        summary: truncate_inline(&summary_src, 160),
                                        content: out_trimmed.to_string(),
                                        context: ctx,
                                        line_count: out_trimmed.lines().count().max(1),
                                    });
                                }
                            }
                        }
                    }
                }
                "tool" => {
                    let call_id = msg["tool_call_id"].as_str().unwrap_or("");
                    let Some(&(tool_name, tool_args)) = call_meta.get(call_id) else {
                        continue;
                    };
                    if tool_name != "bash" {
                        continue;
                    }
                    let raw_text = msg["entropy_display"]
                        .as_str()
                        .or_else(|| msg["content"].as_str())
                        .unwrap_or("");
                    let trimmed = raw_text.trim_end_matches(['\n', '\r']);
                    if trimmed.trim().is_empty() {
                        continue;
                    }
                    let cmd = entropy::extract_bash_command(tool_args)
                        .trim_end_matches(['\n', '\r'])
                        .to_string();
                    let ctx = (!cmd.trim().is_empty()).then_some(cmd);
                    let first_out = first_meaningful_line(trimmed);
                    let summary_src = match &ctx {
                        Some(c) if !first_out.is_empty() => {
                            format!("$ {}  →  {first_out}", first_meaningful_line(c))
                        }
                        Some(c) => format!("$ {}", first_meaningful_line(c)),
                        None => first_out,
                    };
                    chronological.push(CopyItem {
                        kind: CopyItemKind::BashOutput,
                        badge: "out".into(),
                        summary: truncate_inline(&summary_src, 160),
                        content: trimmed.to_string(),
                        context: ctx,
                        line_count: trimmed.lines().count().max(1),
                    });
                }
                _ => {}
            }
        }

        if !self.streaming_content.trim().is_empty() {
            let trimmed = self.streaming_content.trim();
            chronological.push(CopyItem {
                kind: CopyItemKind::Response,
                badge: "reply".into(),
                summary: truncate_inline(&first_meaningful_line(trimmed), 160),
                content: trimmed.to_string(),
                context: None,
                line_count: trimmed.lines().count().max(1),
            });
            push_markdown_blocks(&mut chronological, trimmed);
        }

        // Reverse so newest items come first, then deduplicate exact (kind, content) keeping newest.
        chronological.reverse();
        let mut seen: HashSet<(CopyItemKind, String)> = HashSet::new();
        let mut deduped = Vec::with_capacity(chronological.len());
        for item in chronological {
            if seen.insert((item.kind, item.content.clone())) {
                deduped.push(item);
            }
        }
        deduped
    }

    /// Opens the interactive `/copy` clipboard picker modal, returning `true` if opened.
    pub fn open_copy_overlay(&mut self, requested_tab: Option<CopyFilterTab>) -> bool {
        let items = self.collect_copy_items();
        if items.is_empty() {
            self.push_notice("Nothing to copy in this session yet.", false);
            return false;
        }
        let tab = requested_tab.unwrap_or_else(|| default_copy_tab(&items));
        self.clear_selection();
        self.copy_filter_cache.borrow_mut().valid = false;
        self.overlay = Some(Overlay::Copy {
            items,
            tab,
            filter: String::new(),
            selected: 0,
        });
        true
    }
}
