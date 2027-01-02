use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use serde_json::Value;
use tokio::sync::watch;

use crate::checkpoint::CheckpointRecorder;
use crate::edit::{self, EditSpec, HashlineEditSpec};
use crate::fs_util::open_regular_file_nonblocking;
use super::git_snapshot::{
    BgGitSnapshotEntry, BgGitSnapshotFlusher, GitBashSnapshot, capture_git_bash_snapshot,
    is_host_fs_cancelled_err, record_git_bash_changes,
};
use super::path_resolver::{
    Access, read_bounded_file_bytes, read_bounded_from_file, remove_file_contained,
    write_file_contained,
};
use super::super::process::{CommandRunner, DEFAULT_TIMEOUT, ForegroundOutcome, OutputCallback};
use super::super::{clip, tail_diagnostic};
use super::{MAX_READ_FILE, POST_EDIT_TAIL_CHARS, POST_EDIT_TAIL_LINES, Workspace, str_arg};

impl Workspace {
    pub(super) async fn lsp_query(
        &self,
        call_id: &str,
        args: &Value,
        byte_budget: usize,
        defer_post_edit: bool,
        cancel: watch::Receiver<bool>,
    ) -> Result<String, String> {
        let lsp = self
            .lsp
            .as_ref()
            .ok_or_else(|| "no LSP server is configured for this workspace".to_string())?;
        let op = args
            .get("op")
            .or_else(|| args.get("action"))
            .and_then(Value::as_str)
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "`op` is missing".to_string())?;
        if matches!(op.as_str(), "workspace_symbol" | "workspace_symbols" | "ws_symbol") {
            let query = args
                .get("symbol")
                .or_else(|| args.get("query"))
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or("");
            if query.is_empty() {
                return Err("`workspace_symbol` requires `symbol` (or `query`)".into());
            }
            let hint_path = if let Some(raw_p) = args
                .get("path")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let (p, _) = self.resolve_async(raw_p, Access::Read).await?;
                Some(p)
            } else {
                None
            };
            return match lsp
                .workspace_symbols_checked(query, hint_path.as_deref(), cancel)
                .await
            {
                Ok(Some(mut symbols)) => {
                    let root = self.main().to_path_buf();
                    let resolver = Arc::clone(&self.resolver);
                    let (count, body) = tokio::task::spawn_blocking(move || {
                        if !resolver.path_rules.hidden_paths.is_empty() {
                            let mut hidden_cache: HashMap<PathBuf, bool> = HashMap::new();
                            symbols.retain(|s| {
                                !*hidden_cache
                                    .entry(s.path.clone())
                                    .or_insert_with(|| resolver.is_hidden_lsp_path(&s.path))
                            });
                        }
                        if symbols.is_empty() {
                            return (0, String::new());
                        }
                        let count = symbols.len();
                        let body =
                            crate::lsp::format_lsp_workspace_symbols(&root, &symbols, byte_budget);
                        (count, body)
                    })
                    .await
                    .unwrap_or_default();
                    if count == 0 {
                        return Ok(format!("No workspace symbols matching `{query}`."));
                    }
                    Ok(format!(
                        "[workspace_symbol `{query}` — {count} match{}]\n{body}",
                        if count == 1 { "" } else { "es" }
                    ))
                }
                Ok(None) => Ok(format!("No workspace symbols matching `{query}`.")),
                Err(err) => Err(format!("{err}; fall back to `grep` or `read(outline: true)`")),
            };
        }

        if !matches!(
            op.as_str(),
            "diagnostics"
                | "diag"
                | "symbols"
                | "outline"
                | "definition"
                | "def"
                | "references"
                | "refs"
                | "hover"
                | "rename"
                | "code_action"
                | "code_actions"
                | "fix"
        ) {
            let expected = if self.allows_edits() {
                "`definition`, `references`, `hover`, `symbols`, `workspace_symbol`, `diagnostics`, `rename`, or `code_action`"
            } else {
                "`definition`, `references`, `hover`, `symbols`, `workspace_symbol`, or `diagnostics`"
            };
            return Err(format!("invalid `op` `{op}` (expected {expected})"));
        }

        let apply_selector: Option<String> = if matches!(op.as_str(), "code_action" | "code_actions" | "fix") {
            match args.get("apply") {
                Some(Value::Bool(true)) => Some("preferred".to_string()),
                Some(Value::Bool(false)) | Some(Value::Null) | None => None,
                Some(Value::Number(n)) => Some(n.to_string()),
                Some(Value::String(s)) => {
                    let t = s.trim();
                    (!t.is_empty()).then(|| t.to_string())
                }
                Some(_) => {
                    return Err("`apply` must be a 1-based index, action title string, or boolean".into());
                }
            }
        } else {
            None
        };

        if (op == "rename" || apply_selector.is_some()) && !self.allows_edits() {
            return Err(
                "LSP `rename` and applying `code_action` edits are disabled in read-only / Plan mode."
                    .into(),
            );
        }

        let needs_text = matches!(
            op.as_str(),
            "definition" | "def" | "references" | "refs" | "hover" | "rename" | "code_action" | "code_actions" | "fix"
        );
        let raw_path = str_arg(args, "path")?.to_string();
        let resolver = Arc::clone(&self.resolver);
        let eager_local_read = needs_text && self.host_fs.is_none();
        let (path, shown, text_opt) = tokio::task::spawn_blocking(move || {
            let path = resolver.resolve(&raw_path, Access::Read)?;
            let shown = resolver.show(&path);
            if path.is_dir() {
                return Err(format!("{shown} is a directory; pass a source file path"));
            }
            let text_opt = if eager_local_read {
                let bytes = read_bounded_file_bytes(&path, &shown)?;
                Some(String::from_utf8(bytes).map_err(|e| format!("{shown}: {e}"))?)
            } else {
                None
            };
            Ok((path, shown, text_opt))
        })
        .await
        .map_err(|e| format!("lsp read task failed: {e}"))??;

        // If a host editor serves unsaved buffers via `HostFileSystem`, prefer its text for both
        // position resolution AND LSP document syncing so diagnostics/symbols/definition/rename
        // never query a stale on-disk copy.
        let mut _dirty_lsp_guard = None;
        let host_text_opt = if let Some(host_fs) = &self.host_fs {
            host_fs
                .read_text_file(&path)
                .await
                .map_err(|e| format!("{shown}: {e}"))?
        } else {
            None
        };
        if let Some(ref host_text) = host_text_opt {
            _dirty_lsp_guard = Some(lsp.scoped_buffer_override(&path, host_text.clone()));
        }
        let text_opt = if needs_text {
            if let Some(text) = text_opt {
                Some(text)
            } else if let Some(host_text) = host_text_opt {
                Some(host_text)
            } else {
                let read_path = path.clone();
                let read_shown = shown.clone();
                let disk_text = tokio::task::spawn_blocking(move || {
                    let bytes = read_bounded_file_bytes(&read_path, &read_shown)?;
                    String::from_utf8(bytes).map_err(|e| format!("{read_shown}: {e}"))
                })
                .await
                .map_err(|e| format!("lsp read task failed: {e}"))??;
                Some(disk_text)
            }
        } else {
            None
        };

        if matches!(op.as_str(), "diagnostics" | "diag") {
            return match lsp.diagnostics_for_path_checked(&path, cancel).await {
                Ok(Some(diag)) => Ok(format!("[{shown} — LSP diagnostics]\n{diag}")),
                Ok(None) => Ok(format!("[{shown} — 0 LSP diagnostics]")),
                Err(err) => Err(format!("LSP diagnostics unavailable for {shown}: {err}")),
            };
        }

        if matches!(op.as_str(), "symbols" | "outline") {
            return match lsp.document_symbols_checked(&path, cancel).await {
                Ok(Some(symbols)) => {
                    let body = crate::lsp::format_lsp_symbols(&symbols, byte_budget);
                    if body.is_empty() {
                        Ok(format!("No LSP symbols returned for {shown}."))
                    } else {
                        Ok(format!("[{shown} — LSP symbols]\n{body}"))
                    }
                }
                Ok(None) => Ok(format!("No LSP symbols returned for {shown}.")),
                Err(err) => Err(format!(
                    "LSP symbols unavailable for {shown}: {err} (use `read(path: \"{shown}\", outline: true)`)"
                )),
            };
        }

        let text = text_opt.unwrap_or_default();
        let line = args
            .get("line")
            .and_then(Value::as_u64)
            .map(|n| u32::try_from(n).unwrap_or(u32::MAX));
        let col = args
            .get("col")
            .and_then(Value::as_u64)
            .map(|n| u32::try_from(n).unwrap_or(u32::MAX));
        let symbol = args.get("symbol").and_then(Value::as_str);
        let (resolved_line, resolved_col) =
            crate::lsp::resolve_symbol_position(&text, line, col, symbol)?;

        match op.as_str() {
            "definition" | "def" => match lsp.definition_checked(&path, resolved_line, resolved_col, cancel).await {
                Ok(Some(mut locs)) => {
                    let root = self.main().to_path_buf();
                    let resolver = Arc::clone(&self.resolver);
                    let (loc_count, body) = tokio::task::spawn_blocking(move || {
                        if !resolver.path_rules.hidden_paths.is_empty() {
                            let mut hidden_cache: HashMap<String, bool> = HashMap::new();
                            locs.retain(|l| {
                                !*hidden_cache
                                    .entry(l.path.clone())
                                    .or_insert_with(|| resolver.is_hidden_lsp_path(Path::new(&l.path)))
                            });
                        }
                        if locs.is_empty() {
                            return (0, String::new());
                        }
                        let loc_count = locs.len();
                        let body = crate::lsp::format_lsp_locations(&root, &locs, byte_budget);
                        (loc_count, body)
                    })
                    .await
                    .unwrap_or_default();
                    if loc_count == 0 {
                        return Ok(format!(
                            "No definition found at {shown}:{resolved_line}:{resolved_col}."
                        ));
                    }
                    Ok(format!(
                        "[{shown}:{resolved_line}:{resolved_col} — definition ({loc_count} location{})]\n{body}",
                        if loc_count == 1 { "" } else { "s" }
                    ))
                }
                Ok(None) => Ok(format!("No definition found at {shown}:{resolved_line}:{resolved_col}.")),
                Err(err) => Err(format!("{err}; fall back to `grep` or `read`")),
            },
            "references" | "refs" => match lsp.references_checked(&path, resolved_line, resolved_col, true, cancel).await {
                Ok(Some(mut locs)) => {
                    let root = self.main().to_path_buf();
                    let resolver = Arc::clone(&self.resolver);
                    let (loc_count, body) = tokio::task::spawn_blocking(move || {
                        if !resolver.path_rules.hidden_paths.is_empty() {
                            let mut hidden_cache: HashMap<String, bool> = HashMap::new();
                            locs.retain(|l| {
                                !*hidden_cache
                                    .entry(l.path.clone())
                                    .or_insert_with(|| resolver.is_hidden_lsp_path(Path::new(&l.path)))
                            });
                        }
                        if locs.is_empty() {
                            return (0, String::new());
                        }
                        let loc_count = locs.len();
                        let body = crate::lsp::format_lsp_locations(&root, &locs, byte_budget);
                        (loc_count, body)
                    })
                    .await
                    .unwrap_or_default();
                    if loc_count == 0 {
                        return Ok(format!(
                            "No references found at {shown}:{resolved_line}:{resolved_col}."
                        ));
                    }
                    Ok(format!(
                        "[{shown}:{resolved_line}:{resolved_col} — references ({loc_count} location{})]\n{body}",
                        if loc_count == 1 { "" } else { "s" }
                    ))
                }
                Ok(None) => Ok(format!("No references found at {shown}:{resolved_line}:{resolved_col}.")),
                Err(err) => Err(format!("{err}; fall back to `grep` before assuming unused")),
            },
            "hover" => match lsp.hover_checked(&path, resolved_line, resolved_col, cancel).await {
                Ok(Some(info)) => {
                    let clipped = clip(&info, byte_budget.saturating_sub(shown.len() + 64).max(256));
                    Ok(format!("[{shown}:{resolved_line}:{resolved_col} — hover]\n{clipped}\n"))
                }
                Ok(None) => Ok(format!("No hover info at {shown}:{resolved_line}:{resolved_col}.")),
                Err(err) => Err(format!("{err}; inspect the definition with `read`/`grep`")),
            },
            "rename" => {
                let new_name = args
                    .get("new_name")
                    .or_else(|| args.get("newName"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| "`rename` requires `new_name`".to_string())?;
                match lsp
                    .rename(&path, resolved_line, resolved_col, new_name, cancel.clone())
                    .await?
                {
                    Some(ws_edit) => {
                        // Drop the pre-edit host buffer override before applying edits so
                        // post-edit diagnostics inspect the updated file rather than stale text.
                        drop(_dirty_lsp_guard);
                        let label = format!(
                            "Renamed symbol at {shown}:{resolved_line}:{resolved_col} to `{new_name}`"
                        );
                        self.apply_lsp_workspace_edit_for_call(
                            call_id,
                            &label,
                            &ws_edit,
                            byte_budget,
                            defer_post_edit,
                            cancel,
                        )
                        .await
                    }
                    None => Ok(format!(
                        "LSP rename at {shown}:{resolved_line}:{resolved_col} to `{new_name}` produced no edits."
                    )),
                }
            }
            "code_action" | "code_actions" | "fix" => {
                // When only `line` (and optional `end_line`) is supplied without `col` or `symbol`,
                // cover the full line starting at column 1 so column-1 diagnostics aren't missed.
                let start_col = if col.is_none() && symbol.is_none() {
                    1
                } else {
                    resolved_col
                };
                let total_lines = text.lines().count().max(1) as u32;
                let end_line = args
                    .get("end_line")
                    .or_else(|| args.get("endLine"))
                    .and_then(Value::as_u64)
                    .map(|n| u32::try_from(n).unwrap_or(total_lines).clamp(resolved_line, total_lines))
                    .unwrap_or(resolved_line);
                let end_col = if end_line == resolved_line {
                    text.lines()
                        .nth(resolved_line.saturating_sub(1) as usize)
                        .map(|l| l.encode_utf16().count() as u32 + 1)
                        .unwrap_or(start_col)
                        .max(start_col)
                } else {
                    text.lines()
                        .nth(end_line.saturating_sub(1) as usize)
                        .map(|l| l.encode_utf16().count() as u32 + 1)
                        .unwrap_or(1)
                };
                let only_kind = args
                    .get("kind")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let actions = lsp
                    .code_actions(
                        &path,
                        resolved_line,
                        start_col,
                        end_line,
                        end_col,
                        only_kind,
                        cancel.clone(),
                    )
                    .await?;
                let range_label = if end_line > resolved_line {
                    format!("{shown}:{resolved_line}-{end_line}")
                } else {
                    format!("{shown}:{resolved_line}:{start_col}")
                };
                if let Some(selector) = apply_selector {
                    let chosen = crate::lsp::select_code_action(&actions, &selector)?;
                    let Some(ws_edit) = lsp
                        .resolve_code_action(&path, chosen, cancel.clone())
                        .await?
                    else {
                        return Err(format!(
                            "code action `{}` has no WorkspaceEdit (command-only action cannot be applied automatically)",
                            chosen.title
                        ));
                    };
                    let label = format!("Applied LSP code action `{}` at {range_label}", chosen.title);
                    // Drop the pre-edit host buffer override before applying edits so
                    // post-edit diagnostics inspect the updated file rather than stale text.
                    drop(_dirty_lsp_guard);
                    self.apply_lsp_workspace_edit_for_call(
                        call_id,
                        &label,
                        &ws_edit,
                        byte_budget,
                        defer_post_edit,
                        cancel,
                    )
                    .await
                } else if actions.is_empty() {
                    Ok(format!("No code actions available at {range_label}."))
                } else {
                    let count = actions.len();
                    let body = crate::lsp::format_lsp_code_actions(&actions, byte_budget);
                    Ok(format!(
                        "[{range_label} — {count} code action{} (pass `apply` with index or title to apply)]\n{body}",
                        if count == 1 { "" } else { "s" }
                    ))
                }
            }
            _ => unreachable!(),
        }
    }

    /// Validates, checkpoints, and applies an [`crate::lsp::LspWorkspaceEdit`] across one or more
    /// writable workspace files atomically in memory before writing to disk.
    #[cfg(test)]
    pub(crate) async fn apply_lsp_workspace_edit(
        &self,
        label: &str,
        ws_edit: &crate::lsp::LspWorkspaceEdit,
        byte_budget: usize,
        defer_post_edit: bool,
        cancel: watch::Receiver<bool>,
    ) -> Result<String, String> {
        self.apply_lsp_workspace_edit_for_call("", label, ws_edit, byte_budget, defer_post_edit, cancel)
            .await
    }

    pub(in super::super) async fn apply_lsp_workspace_edit_for_call(
        &self,
        call_id: &str,
        label: &str,
        ws_edit: &crate::lsp::LspWorkspaceEdit,
        byte_budget: usize,
        defer_post_edit: bool,
        cancel: watch::Receiver<bool>,
    ) -> Result<String, String> {
        if !self.edits {
            return Err("LSP workspace edits are disabled in read-only / Plan mode.".into());
        }
        if ws_edit.is_empty() {
            return Ok(format!("{label} (no changes)."));
        }

        // Phase 1: resolve every target file against writable workspace folders, verify none are
        // symlinks, read current contents, and apply all edit batches purely in memory first so a
        // failure on file N never leaves files 1..N-1 partially mutated on disk.
        struct PlannedFile {
            root: PathBuf,
            path: PathBuf,
            shown: String,
            before: String,
            after: String,
            edit_count: usize,
        }

        let mut planned: Vec<PlannedFile> = Vec::new();
        let mut index_by_path: HashMap<PathBuf, usize> = HashMap::new();

        let (edit_encoding, edit_batches) = ws_edit.batches_for_apply();
        for (raw_target, edits) in edit_batches {
            if edits.is_empty() {
                continue;
            }
            let raw_str = raw_target.to_string_lossy().into_owned();
            let resolver = Arc::clone(&self.resolver);
            let (root, path, shown) = tokio::task::spawn_blocking(move || {
                let (root, path, shown) = resolver.resolve_writable(&raw_str)?;
                if std::fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_symlink()) {
                    return Err(format!("{shown} is a symlink"));
                }
                Ok::<_, String>((root, path, shown))
            })
            .await
            .map_err(|e| format!("LSP edit resolve task failed: {e}"))??;

            let idx = if let Some(&existing_idx) = index_by_path.get(&path) {
                existing_idx
            } else {
                let before = if let Some(host_fs) = &self.host_fs
                    && let Some(host_text) = host_fs
                        .read_text_file(&path)
                        .await
                        .map_err(|e| format!("{shown}: {e}"))?
                {
                    host_text
                } else {
                    let read_path = path.clone();
                    let read_shown = shown.clone();
                    tokio::task::spawn_blocking(move || {
                        let file = open_regular_file_nonblocking(&read_path, true)
                            .map_err(|e| format!("{read_shown}: {e}"))?;
                        let bytes = read_bounded_from_file(file, &read_shown)?;
                        String::from_utf8(bytes).map_err(|e| format!("{read_shown}: {e}"))
                    })
                    .await
                    .map_err(|e| format!("LSP edit read task failed: {e}"))??
                };
                if !self.read_tracker.is_fresh(&path, before.as_bytes()) {
                    return Err(format!(
                        "{shown} changed on disk since it was last read — call `read` before applying LSP edits."
                    ));
                }
                let new_idx = planned.len();
                index_by_path.insert(path.clone(), new_idx);
                planned.push(PlannedFile {
                    root,
                    path,
                    shown,
                    after: before.clone(),
                    before,
                    edit_count: 0,
                });
                new_idx
            };

            let entry = &mut planned[idx];
            entry.after =
                crate::lsp::apply_lsp_text_edits_with_encoding(&entry.after, edits, edit_encoding)
                    .map_err(|e| format!("{}: {e}", entry.shown))?;
            entry.edit_count = entry.edit_count.saturating_add(edits.len());
        }

        let changed: Vec<PlannedFile> = planned
            .into_iter()
            .filter(|p| p.after != p.before)
            .collect();
        if changed.is_empty() {
            return Ok(format!("{label} (no changes)."));
        }
        if *cancel.borrow() {
            return Err("LSP workspace edit cancelled.".into());
        }

        // Phase 2: checkpoint every touched file before writing, write via HostFileSystem or
        // contained atomic write, and update FileReadTracker so subsequent `edit` calls stay fresh.
        // If writing file N fails after files 0..N-1 succeeded, best-effort roll back previously
        // written files in reverse order so multi-file edits don't leave torn state behind.
        let mut touched_shown: Vec<String> = Vec::with_capacity(changed.len());
        let mut written_indices: Vec<usize> = Vec::with_capacity(changed.len());
        let mut host_written_overrides: Vec<(PathBuf, String)> = Vec::new();
        let mut total_edits = 0usize;
        for (idx, file) in changed.iter().enumerate() {
            if let Some(ckpt) = &self.checkpoint {
                let ckpt = Arc::clone(ckpt);
                let ckpt_path = file.path.clone();
                let _ = tokio::task::spawn_blocking(move || ckpt.record_before_write(&ckpt_path))
                    .await;
            }
            let write_res: Result<bool, String> = async {
                let wrote_via_host = if let Some(host_fs) = &self.host_fs {
                    host_fs
                        .write_text_file(&file.path, &file.after)
                        .await
                        .map_err(|e| format!("{}: {e}", file.shown))?
                } else {
                    false
                };
                if !wrote_via_host {
                    let root = file.root.clone();
                    let path = file.path.clone();
                    let shown = file.shown.clone();
                    let bytes = file.after.as_bytes().to_vec();
                    tokio::task::spawn_blocking(move || {
                        write_file_contained(&root, &path, &bytes, true)
                            .map_err(|e| format!("{shown}: {e}"))
                    })
                    .await
                    .map_err(|e| format!("LSP edit write task failed: {e}"))??;
                }
                Ok(wrote_via_host)
            }
            .await;

            let wrote_via_host = match write_res {
                Ok(v) => v,
                Err(err) => {
                let mut rollback_errors: Vec<String> = Vec::new();
                for &prev_idx in written_indices.iter().rev() {
                    let prev = &changed[prev_idx];
                    let rb_res: Result<(), String> = async {
                        let restored_via_host = if let Some(host_fs) = &self.host_fs {
                            host_fs
                                .write_text_file(&prev.path, &prev.before)
                                .await
                                .map_err(|e| format!("{}: {e}", prev.shown))?
                        } else {
                            false
                        };
                        if !restored_via_host {
                            let root = prev.root.clone();
                            let path = prev.path.clone();
                            let shown = prev.shown.clone();
                            let bytes = prev.before.as_bytes().to_vec();
                            tokio::task::spawn_blocking(move || {
                                write_file_contained(&root, &path, &bytes, true)
                                    .map_err(|e| format!("{shown}: {e}"))
                            })
                            .await
                            .map_err(|e| format!("rollback task failed: {e}"))??;
                        }
                        Ok(())
                    }
                    .await;
                    match rb_res {
                        Ok(()) => {
                            self.read_tracker.record(&prev.path, prev.before.as_bytes());
                        }
                        Err(rb_err) => {
                            self.read_tracker.invalidate_read_ranges(&prev.path);
                            rollback_errors.push(rb_err);
                        }
                    }
                }
                if !rollback_errors.is_empty() {
                    return Err(format!(
                        "{err} (rollback errors: {})",
                        rollback_errors.join("; ")
                    ));
                }
                if !written_indices.is_empty() {
                    return Err(format!(
                        "{err} (rolled back {} previously written file{})",
                        written_indices.len(),
                        if written_indices.len() == 1 { "" } else { "s" }
                    ));
                }
                return Err(err);
                }
            };

            if wrote_via_host {
                host_written_overrides.push((file.path.clone(), file.after.clone()));
            }
            self.read_tracker
                .record(&file.path, file.after.as_bytes());
            written_indices.push(idx);
            touched_shown.push(file.shown.clone());
            total_edits = total_edits.saturating_add(file.edit_count);
        }

        let file_count = changed.len();
        if !call_id.is_empty() && !touched_shown.is_empty() {
            self.lsp_edit_paths
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(call_id.to_string(), touched_shown.clone());
        }
        let file_list = touched_shown.join(", ");
        let llm_summary = format!(
            "{label} ({total_edits} edit{} across {file_count} file{}: {file_list}).",
            if total_edits == 1 { "" } else { "s" },
            if file_count == 1 { "" } else { "s" },
        );
        let display_header = format!(
            "{label} ({total_edits} edit{} across {file_count} file{}).",
            if total_edits == 1 { "" } else { "s" },
            if file_count == 1 { "" } else { "s" },
        );
        let (display, diffs_written) = tokio::task::spawn_blocking(move || {
            let mut display = display_header;
            let diff_budget = byte_budget.saturating_sub(256).max(display.len() + 512);
            let per_file_lines = if file_count <= 2 { 60 } else { 24 };
            let mut diffs_written = 0usize;
            for (idx, file) in changed.iter().enumerate() {
                let diff =
                    edit::unified_diff(&file.shown, &file.before, &file.after, 2, per_file_lines);
                if diff.is_empty() {
                    continue;
                }
                let addition = format!("\n\n{diff}");
                if diffs_written > 0 && display.len() + addition.len() > diff_budget {
                    let remaining = file_count.saturating_sub(idx);
                    display.push_str(&format!(
                        "\n\n… ({remaining} more modified file diff{} omitted)",
                        if remaining == 1 { "" } else { "s" }
                    ));
                    break;
                }
                display.push_str(&addition);
                diffs_written += 1;
            }
            (display, diffs_written)
        })
        .await
        .map_err(|e| format!("LSP edit diff task failed: {e}"))?;

        let mut out = if diffs_written > 0 {
            crate::attachments::encode_tool_with_display(&llm_summary, &display)
        } else {
            llm_summary
        };
        if !defer_post_edit {
            let _post_edit_lsp_guards: Vec<_> = if let Some(lsp) = &self.lsp {
                host_written_overrides
                    .into_iter()
                    .map(|(path, text)| lsp.scoped_buffer_override(&path, text))
                    .collect()
            } else {
                Vec::new()
            };
            if let Some(tail) = self.run_post_edit_check_batch(&touched_shown, cancel).await {
                crate::attachments::append_tool_result_note(&mut out, &tail);
            }
        }
        Ok(out)
    }

    pub(super) async fn write(&self, args: &Value) -> Result<String, String> {
        let raw_path = str_arg(args, "path")?.to_string();
        let content = str_arg(args, "content")?.to_string();
        let append = args
            .get("append")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let (shown, existed, before, final_content) = if let Some(host_fs) = &self.host_fs {
            let is_remote = host_fs.is_remote();
            let resolver = Arc::clone(&self.resolver);
            let (root, path, shown, existed_on_disk, disk_before) =
                tokio::task::spawn_blocking(move || {
                    let (root, path, shown) = resolver.resolve_writable(&raw_path)?;
                    if is_remote {
                        return Ok((root, path, shown, false, None));
                    }
                    if std::fs::symlink_metadata(&path)
                        .is_ok_and(|m| m.file_type().is_symlink())
                    {
                        return Err(format!("{shown} is a symlink"));
                    }
                    let disk_before = match open_regular_file_nonblocking(&path, true) {
                        Ok(file) => Some(read_bounded_from_file(file, &shown)?),
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                        Err(e) => return Err(format!("{shown}: {e}")),
                    };
                    let existed_on_disk = disk_before.is_some();
                    Ok((root, path, shown, existed_on_disk, disk_before))
                })
                .await
                .map_err(|e| format!("write resolve task failed: {e}"))??;

            let before_bytes = match host_fs.read_text_file(&path).await {
                Ok(Some(text)) => Some(text.into_bytes()),
                Ok(None) => disk_before,
                Err(e) if is_remote || is_host_fs_cancelled_err(&e) => {
                    return Err(format!("{shown}: {e}"));
                }
                Err(_) => disk_before,
            };
            let existed = existed_on_disk || before_bytes.is_some();
            if let Some(bytes) = &before_bytes {
                if !self.read_tracker.is_fresh(&path, bytes) {
                    return Err(format!(
                        "{shown} changed on disk since you last read it (modified externally or by a shell command). Call the `read` tool (not `bash`) on {shown} first to refresh it before overwriting.",
                    ));
                }
                if !append
                    && let Some(warn) =
                        self.read_tracker
                            .check_chunked_write_clobber(&path, &shown, bytes, &content)
                {
                    return Err(warn);
                }
            }
            let before = match before_bytes {
                Some(bytes) if append => Some(
                    String::from_utf8(bytes)
                        .map_err(|_| format!("{shown} is not valid UTF-8; cannot append"))?,
                ),
                Some(bytes) => String::from_utf8(bytes).ok(),
                None => None,
            };
            let next_content = if append {
                match &before {
                    Some(prev) => format!("{prev}{content}"),
                    None => content.clone(),
                }
            } else {
                content.clone()
            };

            let ckpt = self.checkpoint.clone();
            let ckpt_path = path.clone();
            if let Some(c) = ckpt {
                let _ = tokio::task::spawn_blocking(move || c.record_before_write(&ckpt_path)).await;
            }
            let written_via_host = host_fs
                .write_text_file(&path, &next_content)
                .await
                .map_err(|e| format!("{shown}: {e}"))?;
            if !written_via_host {
                let write_root = root;
                let write_path = path.clone();
                let write_shown = shown.clone();
                let write_body = next_content.clone();
                tokio::task::spawn_blocking(move || {
                    write_file_contained(&write_root, &write_path, write_body.as_bytes(), true)
                        .map_err(|e| format!("{write_shown}: {e}"))
                })
                .await
                .map_err(|e| format!("write task failed: {e}"))??;
            }
            self.read_tracker.record_write(&path, next_content.as_bytes());
            (shown, existed, before, next_content)
        } else {
            // Perform resolve, bounded non-blocking pre-read, freshness check, checkpoint, and
            // contained atomic write in a single blocking task to eliminate multi-step TOCTOU races.
            let resolver = Arc::clone(&self.resolver);
            let tracker = Arc::clone(&self.read_tracker);
            let ckpt = self.checkpoint.clone();
            let write_chunk = content.clone();
            tokio::task::spawn_blocking(move || {
                let (root, path, shown) = resolver.resolve_writable(&raw_path)?;
                if std::fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_symlink()) {
                    return Err(format!("{shown} is a symlink"));
                }
                let before_bytes = match open_regular_file_nonblocking(&path, true) {
                    Ok(file) => Some(read_bounded_from_file(file, &shown)?),
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                    Err(e) => return Err(format!("{shown}: {e}")),
                };
                let existed = before_bytes.is_some();
                if let Some(bytes) = &before_bytes {
                    if !tracker.is_fresh(&path, bytes) {
                        return Err(format!(
                            "{shown} changed on disk since you last read it (modified externally or by a shell command). Call the `read` tool (not `bash`) on {shown} first to refresh it before overwriting.",
                        ));
                    }
                    if !append
                        && let Some(warn) =
                            tracker.check_chunked_write_clobber(&path, &shown, bytes, &write_chunk)
                    {
                        return Err(warn);
                    }
                }
                let before = match before_bytes {
                    Some(bytes) if append => Some(
                        String::from_utf8(bytes)
                            .map_err(|_| format!("{shown} is not valid UTF-8; cannot append"))?,
                    ),
                    Some(bytes) => String::from_utf8(bytes).ok(),
                    None => None,
                };
                let next_content = if append {
                    match &before {
                        Some(prev) => format!("{prev}{write_chunk}"),
                        None => write_chunk,
                    }
                } else {
                    write_chunk
                };
                if let Some(c) = &ckpt {
                    c.record_before_write(&path);
                }
                write_file_contained(&root, &path, next_content.as_bytes(), true)
                    .map_err(|e| format!("{shown}: {e}"))?;
                tracker.record_write(&path, next_content.as_bytes());
                Ok::<_, String>((shown, existed, before, next_content))
            })
            .await
            .map_err(|e| format!("write task failed: {e}"))??
        };

        let final_lines = final_content.lines().count();
        let msg = if append && existed {
            format!(
                "Appended to {} (+{} lines, {} total).",
                shown,
                content.lines().count(),
                final_lines,
            )
        } else if existed {
            match before.as_deref() {
                Some(prev) if prev == final_content => {
                    format!("Replaced {shown} ({final_lines} lines, unchanged).")
                }
                Some(prev) => {
                    format!(
                        "Replaced {shown} ({final_lines} lines, was {} lines).",
                        prev.lines().count(),
                    )
                }
                None => format!("Replaced {shown} ({final_lines} lines)."),
            }
        } else {
            format!("Created {shown} ({final_lines} lines).")
        };
        Ok(msg)
    }

    pub(super) async fn apply_patch_for_call(
        &self,
        call_id: &str,
        args: &Value,
        defer_post_edit: bool,
        cancel: watch::Receiver<bool>,
    ) -> Result<String, String> {
        use super::super::apply_patch::{PatchOp, apply_hunks_to_text, parse_patch};

        let raw_patch = args
            .get("patch")
            .and_then(Value::as_str)
            .ok_or("Error: `apply_patch` requires a `patch` string.")?;
        let dry_run = args
            .get("dry_run")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let ops = parse_patch(raw_patch)?;

        enum PlannedOp {
            Write {
                root: PathBuf,
                path: PathBuf,
                shown: String,
                before: Option<String>,
                after: String,
                is_new: bool,
            },
            Move {
                src_root: PathBuf,
                src_path: PathBuf,
                src_shown: String,
                dst_root: PathBuf,
                dst_path: PathBuf,
                dst_shown: String,
                before: String,
                after: String,
            },
            Delete {
                root: PathBuf,
                path: PathBuf,
                shown: String,
                before: String,
            },
        }

        // Pre-read host editor buffers when running in an ACP/IDE session so Stage 1 validates
        // against live unsaved buffers.
        let mut host_buffers: HashMap<PathBuf, String> = HashMap::new();
        if let Some(host_fs) = &self.host_fs {
            let resolver_ref = Arc::clone(&self.resolver);
            let raw_paths: Vec<String> = ops
                .iter()
                .flat_map(|op| match op {
                    PatchOp::Add { path, .. } | PatchOp::Delete { path } => vec![path.clone()],
                    PatchOp::Update { path, move_to, .. } => {
                        let mut v = vec![path.clone()];
                        if let Some(m) = move_to {
                            v.push(m.clone());
                        }
                        v
                    }
                })
                .collect();
            let resolved_paths: Vec<PathBuf> = tokio::task::spawn_blocking(move || {
                raw_paths
                    .iter()
                    .filter_map(|p| resolver_ref.resolve_writable(p).ok().map(|(_, real, _)| real))
                    .collect()
            })
            .await
            .unwrap_or_default();
            for p in resolved_paths {
                if !host_buffers.contains_key(&p)
                    && let Ok(Some(text)) = host_fs.read_text_file(&p).await
                {
                    host_buffers.insert(p, text);
                }
            }
        }

        let resolver = Arc::clone(&self.resolver);
        let tracker = Arc::clone(&self.read_tracker);
        let stage1 = tokio::task::spawn_blocking(move || {
            let reject_leaf_symlink = |raw: &str| -> Result<(), String> {
                resolver.reject_leaf_symlink(raw)
            };

            // Stage 1: Validate every path, symlink safety, freshness, and compute all new file
            // contents strictly in memory.
            let mut planned: Vec<PlannedOp> = Vec::with_capacity(ops.len());
            let mut virtual_files: HashMap<PathBuf, Option<String>> = HashMap::new();

            for op in ops {
                match op {
                    PatchOp::Add { path, content } => {
                        reject_leaf_symlink(&path)?;
                        let (root, real, shown) = resolver.resolve_writable(&path)?;
                        let exists = match virtual_files.get(&real) {
                            Some(opt) => opt.is_some(),
                            None => {
                                host_buffers.contains_key(&real)
                                    || std::fs::symlink_metadata(&real).is_ok()
                            }
                        };
                        if exists {
                            return Err(format!(
                                "Error: `*** Add File: {shown}` target already exists; use `*** Update File:` instead."
                            ));
                        }
                        virtual_files.insert(real.clone(), Some(content.clone()));
                        planned.push(PlannedOp::Write {
                            root,
                            path: real,
                            shown,
                            before: None,
                            after: content,
                            is_new: true,
                        });
                    }
                    PatchOp::Delete { path } => {
                        reject_leaf_symlink(&path)?;
                        let (root, real, shown) = resolver.resolve_writable(&path)?;
                        let before = match virtual_files.get(&real) {
                            Some(Some(s)) => s.clone(),
                            Some(None) => {
                                return Err(format!(
                                    "Error: `*** Delete File: {shown}` file already deleted in patch."
                                ));
                            }
                            None => {
                                let text = if let Some(h) = host_buffers.get(&real) {
                                    h.clone()
                                } else {
                                    crate::fs_util::read_bounded_utf8(
                                        &real,
                                        MAX_READ_FILE as usize,
                                        true,
                                    )
                                    .map_err(|e| {
                                        format!("Error: cannot read `{shown}` for delete: {e}")
                                    })?
                                };
                                if !tracker.is_fresh(&real, text.as_bytes()) {
                                    return Err(format!(
                                        "Error: `{shown}` changed on disk since you last read it. Call `read` on `{shown}` first to refresh it before patching."
                                    ));
                                }
                                text
                            }
                        };
                        virtual_files.insert(real.clone(), None);
                        planned.push(PlannedOp::Delete {
                            root,
                            path: real,
                            shown,
                            before,
                        });
                    }
                    PatchOp::Update {
                        path,
                        move_to,
                        hunks,
                    } => {
                        reject_leaf_symlink(&path)?;
                        let (src_root, src_real, src_shown) = resolver.resolve_writable(&path)?;
                        let before = match virtual_files.get(&src_real) {
                            Some(Some(s)) => s.clone(),
                            Some(None) => {
                                return Err(format!(
                                    "Error: `*** Update File: {src_shown}` was deleted earlier in patch."
                                ));
                            }
                            None => {
                                let text = if let Some(h) = host_buffers.get(&src_real) {
                                    h.clone()
                                } else {
                                    crate::fs_util::read_bounded_utf8(
                                        &src_real,
                                        MAX_READ_FILE as usize,
                                        true,
                                    )
                                    .map_err(|e| format!("Error: cannot read `{src_shown}`: {e}"))?
                                };
                                if !tracker.is_fresh(&src_real, text.as_bytes()) {
                                    return Err(format!(
                                        "Error: `{src_shown}` changed on disk since you last read it. Call `read` on `{src_shown}` first to refresh it before patching."
                                    ));
                                }
                                text
                            }
                        };
                        let after = if hunks.is_empty() {
                            before.clone()
                        } else {
                            apply_hunks_to_text(&src_shown, &before, &hunks)?
                        };
                        if let Some(dest) = move_to {
                            reject_leaf_symlink(&dest)?;
                            let (dst_root, dst_real, dst_shown) = resolver.resolve_writable(&dest)?;
                            if dst_real != src_real {
                                let dst_exists = match virtual_files.get(&dst_real) {
                                    Some(opt) => opt.is_some(),
                                    None => {
                                        host_buffers.contains_key(&dst_real)
                                            || std::fs::symlink_metadata(&dst_real).is_ok()
                                    }
                                };
                                if dst_exists {
                                    return Err(format!(
                                        "Error: `*** Move to: {dst_shown}` destination already exists."
                                    ));
                                }
                            }
                            virtual_files.insert(src_real.clone(), None);
                            virtual_files.insert(dst_real.clone(), Some(after.clone()));
                            planned.push(PlannedOp::Move {
                                src_root,
                                src_path: src_real,
                                src_shown,
                                dst_root,
                                dst_path: dst_real,
                                dst_shown,
                                before,
                                after,
                            });
                        } else {
                            virtual_files.insert(src_real.clone(), Some(after.clone()));
                            planned.push(PlannedOp::Write {
                                root: src_root,
                                path: src_real,
                                shown: src_shown,
                                before: Some(before),
                                after,
                                is_new: false,
                            });
                        }
                    }
                }
            }

            let mut summary_lines: Vec<String> = Vec::with_capacity(planned.len());
            let mut diffs: Vec<String> = Vec::with_capacity(planned.len());
            let mut touched_shown: Vec<String> = Vec::with_capacity(planned.len());
            for p in &planned {
                match p {
                    PlannedOp::Write {
                        shown,
                        before,
                        after,
                        is_new,
                        ..
                    } => {
                        let tag = if *is_new { "A" } else { "M" };
                        summary_lines.push(format!("{tag} {shown}"));
                        touched_shown.push(shown.clone());
                        diffs.push(edit::unified_diff(
                            shown,
                            before.as_deref().unwrap_or(""),
                            after,
                            3,
                            120,
                        ));
                    }
                    PlannedOp::Move {
                        src_shown,
                        dst_shown,
                        before,
                        after,
                        ..
                    } => {
                        summary_lines.push(format!("R {src_shown} -> {dst_shown}"));
                        touched_shown.push(dst_shown.clone());
                        diffs.push(edit::unified_diff(dst_shown, before, after, 3, 120));
                    }
                    PlannedOp::Delete { shown, before, .. } => {
                        summary_lines.push(format!("D {shown}"));
                        diffs.push(edit::unified_diff(shown, before, "", 3, 120));
                    }
                }
            }

            Ok::<_, String>((planned, summary_lines, diffs, touched_shown))
        })
        .await
        .map_err(|e| format!("apply_patch task failed: {e}"))??;

        let (planned, summary_lines, diffs, touched_shown) = stage1;

        if dry_run {
            let mut preview = format!(
                "Dry run OK ({} file(s)):\n{}",
                summary_lines.len(),
                summary_lines.join("\n")
            );
            let combined_diff = diffs.join("\n");
            if !combined_diff.trim().is_empty() {
                preview.push_str("\n\n");
                preview.push_str(&clip(&combined_diff, 4_000));
            }
            return Ok(preview);
        }

        // Stage 2: Commit validated operations with checkpoints, HostFileSystem support, and
        // reverse-order rollback on mid-batch failure.
        if *cancel.borrow() {
            return Err("Cancelled before committing patch.".into());
        }
        let mut applied_indices: Vec<usize> = Vec::with_capacity(planned.len());
        let mut commit_err: Option<String> = None;

        for (idx, p) in planned.iter().enumerate() {
            let step_res: Result<(), String> = async {
                match p {
                    PlannedOp::Write {
                        root,
                        path,
                        shown,
                        after,
                        is_new,
                        ..
                    } => {
                        if let Some(c) = &self.checkpoint {
                            let c = Arc::clone(c);
                            let p_c = path.clone();
                            let _ = tokio::task::spawn_blocking(move || c.record_before_write(&p_c))
                                .await;
                        }
                        let wrote_via_host = if let Some(host_fs) = &self.host_fs {
                            host_fs
                                .write_text_file(path, after)
                                .await
                                .map_err(|e| format!("Error writing `{shown}`: {e}"))?
                        } else {
                            false
                        };
                        if !wrote_via_host {
                            let root_c = root.clone();
                            let path_c = path.clone();
                            let shown_c = shown.clone();
                            let bytes = after.as_bytes().to_vec();
                            tokio::task::spawn_blocking(move || {
                                write_file_contained(&root_c, &path_c, &bytes, true)
                                    .map_err(|e| format!("Error writing `{shown_c}`: {e}"))
                            })
                            .await
                            .map_err(|e| format!("apply_patch write task failed: {e}"))??;
                        }
                        if *is_new {
                            self.read_tracker.record_write(path, after.as_bytes());
                        } else {
                            self.read_tracker.record(path, after.as_bytes());
                        }
                        Ok(())
                    }
                    PlannedOp::Move {
                        src_root,
                        src_path,
                        src_shown,
                        dst_root,
                        dst_path,
                        dst_shown,
                        after,
                        ..
                    } => {
                        if let Some(c) = &self.checkpoint {
                            let c = Arc::clone(c);
                            let s_c = src_path.clone();
                            let d_c = dst_path.clone();
                            let _ = tokio::task::spawn_blocking(move || {
                                c.record_before_write(&s_c);
                                c.record_before_write(&d_c);
                            })
                            .await;
                        }
                        let wrote_via_host = if let Some(host_fs) = &self.host_fs {
                            host_fs
                                .write_text_file(dst_path, after)
                                .await
                                .map_err(|e| format!("Error writing `{dst_shown}`: {e}"))?
                        } else {
                            false
                        };
                        if !wrote_via_host {
                            let root_c = dst_root.clone();
                            let path_c = dst_path.clone();
                            let shown_c = dst_shown.clone();
                            let bytes = after.as_bytes().to_vec();
                            tokio::task::spawn_blocking(move || {
                                write_file_contained(&root_c, &path_c, &bytes, true)
                                    .map_err(|e| format!("Error writing `{shown_c}`: {e}"))
                            })
                            .await
                            .map_err(|e| format!("apply_patch move write task failed: {e}"))??;
                        }
                        if src_path != dst_path {
                            let src_root_c = src_root.clone();
                            let src_c = src_path.clone();
                            let src_s = src_shown.clone();
                            if let Err(e) = tokio::task::spawn_blocking(move || {
                                remove_file_contained(&src_root_c, &src_c)
                                    .map_err(|e| format!("Error removing moved source `{src_s}`: {e}"))
                            })
                            .await
                            .map_err(|e| format!("apply_patch move delete task failed: {e}"))
                            .and_then(|r| r)
                            {
                                // Best-effort undo of the newly created destination file before
                                // cascading rollback of earlier ops.
                                let dst_root_c = dst_root.clone();
                                let dst_c = dst_path.clone();
                                let _ = tokio::task::spawn_blocking(move || {
                                    let _ = remove_file_contained(&dst_root_c, &dst_c);
                                })
                                .await;
                                Err(e)
                            } else {
                                self.read_tracker.remove(src_path);
                                self.read_tracker.record(dst_path, after.as_bytes());
                                Ok(())
                            }
                        } else {
                            self.read_tracker.record(dst_path, after.as_bytes());
                            Ok(())
                        }
                    }
                    PlannedOp::Delete {
                        root, path, shown, ..
                    } => {
                        if let Some(c) = &self.checkpoint {
                            let c = Arc::clone(c);
                            let p_c = path.clone();
                            let _ = tokio::task::spawn_blocking(move || c.record_before_write(&p_c))
                                .await;
                        }
                        let root_c = root.clone();
                        let path_c = path.clone();
                        let shown_c = shown.clone();
                        tokio::task::spawn_blocking(move || {
                            remove_file_contained(&root_c, &path_c)
                                .map_err(|e| format!("Error deleting `{shown_c}`: {e}"))
                        })
                        .await
                        .map_err(|e| format!("apply_patch delete task failed: {e}"))??;
                        self.read_tracker.remove(path);
                        Ok(())
                    }
                }
            }
            .await;
            match step_res {
                Ok(()) => applied_indices.push(idx),
                Err(e) => {
                    commit_err = Some(e);
                    break;
                }
            }
        }

        if let Some(err) = commit_err {
            let mut rollback_errors = Vec::new();
            for &prev_idx in applied_indices.iter().rev() {
                let rb: Result<(), String> = async {
                    match &planned[prev_idx] {
                        PlannedOp::Write {
                            root,
                            path,
                            shown,
                            before,
                            is_new,
                            ..
                        } => {
                            if *is_new {
                                let r_c = root.clone();
                                let p = path.clone();
                                let s = shown.clone();
                                let r = tokio::task::spawn_blocking(move || {
                                    remove_file_contained(&r_c, &p)
                                        .map_err(|e| format!("rollback remove `{s}`: {e}"))
                                })
                                .await
                                .map_err(|e| format!("rollback task failed: {e}"))
                                .and_then(|r| r);
                                if r.is_ok() {
                                    self.read_tracker.remove(path);
                                }
                                r
                            } else if let Some(prev) = before {
                                let restored_host = if let Some(host_fs) = &self.host_fs {
                                    host_fs
                                        .write_text_file(path, prev)
                                        .await
                                        .map_err(|e| format!("rollback `{shown}`: {e}"))?
                                } else {
                                    false
                                };
                                if !restored_host {
                                    let root_c = root.clone();
                                    let path_c = path.clone();
                                    let shown_c = shown.clone();
                                    let bytes = prev.as_bytes().to_vec();
                                    tokio::task::spawn_blocking(move || {
                                        write_file_contained(&root_c, &path_c, &bytes, true)
                                            .map_err(|e| format!("rollback `{shown_c}`: {e}"))
                                    })
                                    .await
                                    .map_err(|e| format!("rollback task failed: {e}"))??;
                                }
                                self.read_tracker.record(path, prev.as_bytes());
                                Ok(())
                            } else {
                                Ok(())
                            }
                        }
                        PlannedOp::Move {
                            src_root,
                            src_path,
                            src_shown,
                            dst_root,
                            dst_path,
                            dst_shown,
                            before,
                            ..
                        } => {
                            let restored_host = if let Some(host_fs) = &self.host_fs {
                                host_fs
                                    .write_text_file(src_path, before)
                                    .await
                                    .map_err(|e| format!("rollback `{src_shown}`: {e}"))?
                            } else {
                                false
                            };
                            if !restored_host {
                                let root_c = src_root.clone();
                                let path_c = src_path.clone();
                                let shown_c = src_shown.clone();
                                let bytes = before.as_bytes().to_vec();
                                tokio::task::spawn_blocking(move || {
                                    write_file_contained(&root_c, &path_c, &bytes, true)
                                        .map_err(|e| format!("rollback `{shown_c}`: {e}"))
                                })
                                .await
                                .map_err(|e| format!("rollback task failed: {e}"))??;
                            }
                            if dst_path != src_path {
                                let dr = dst_root.clone();
                                let dp = dst_path.clone();
                                let ds = dst_shown.clone();
                                let _ = tokio::task::spawn_blocking(move || {
                                    remove_file_contained(&dr, &dp)
                                        .map_err(|e| format!("rollback remove `{ds}`: {e}"))
                                })
                                .await;
                                self.read_tracker.remove(dst_path);
                            }
                            self.read_tracker.record(src_path, before.as_bytes());
                            Ok(())
                        }
                        PlannedOp::Delete {
                            root,
                            path,
                            shown,
                            before,
                        } => {
                            let restored_host = if let Some(host_fs) = &self.host_fs {
                                host_fs
                                    .write_text_file(path, before)
                                    .await
                                    .map_err(|e| format!("rollback `{shown}`: {e}"))?
                            } else {
                                false
                            };
                            if !restored_host {
                                let root_c = root.clone();
                                let path_c = path.clone();
                                let shown_c = shown.clone();
                                let bytes = before.as_bytes().to_vec();
                                tokio::task::spawn_blocking(move || {
                                    write_file_contained(&root_c, &path_c, &bytes, true)
                                        .map_err(|e| format!("rollback `{shown_c}`: {e}"))
                                })
                                .await
                                .map_err(|e| format!("rollback task failed: {e}"))??;
                            }
                            self.read_tracker.record(path, before.as_bytes());
                            Ok(())
                        }
                    }
                }
                .await;
                if let Err(rb_err) = rb {
                    rollback_errors.push(rb_err);
                }
            }
            if !rollback_errors.is_empty() {
                return Err(format!(
                    "{err} (rollback errors: {})",
                    rollback_errors.join("; ")
                ));
            }
            if !applied_indices.is_empty() {
                return Err(format!(
                    "{err} (rolled back {} previously applied op(s))",
                    applied_indices.len()
                ));
            }
            return Err(err);
        }

        if !call_id.is_empty() && !touched_shown.is_empty() {
            self.lsp_edit_paths
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(call_id.to_string(), touched_shown.clone());
        }

        let mut msg = format!(
            "Applied patch to {} file(s):\n{}",
            summary_lines.len(),
            summary_lines.join("\n")
        );
        if !defer_post_edit
            && !touched_shown.is_empty()
            && let Some(tail) = self.run_post_edit_check_batch(&touched_shown, cancel).await
        {
            msg.push_str(&tail);
        }
        let combined_diff = diffs.join("\n");
        if !combined_diff.trim().is_empty() {
            Ok(crate::attachments::encode_tool_with_display(&msg, &combined_diff))
        } else {
            Ok(msg)
        }
    }

    pub(super) async fn edit(&self, args: &Value) -> Result<String, String> {
        enum EditOp {
            Hashline(Vec<HashlineEditSpec>),
            Multi(Vec<EditSpec>),
            Single {
                old: String,
                new: String,
                replace_all: bool,
            },
        }

        let raw_path = str_arg(args, "path")?.to_string();
        let has_single_old = args
            .get("old_string")
            .and_then(Value::as_str)
            .is_some();
        let has_single_start_ref = args
            .get("start_ref")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty());
        let edit_op = if let Some(raw_edits) = args.get("edits").filter(|v| {
            !v.is_null()
                && !((has_single_old || has_single_start_ref)
                    && v.as_array().is_some_and(Vec::is_empty))
        }) {
            let is_hashline_batch = raw_edits
                .as_array()
                .and_then(|arr| arr.first())
                .and_then(Value::as_object)
                .is_some_and(|obj| obj.contains_key("start_ref"));
            if is_hashline_batch {
                let specs: Vec<HashlineEditSpec> = serde_json::from_value(raw_edits.clone())
                    .map_err(|e| format!("invalid hashline `edits` array: {e}"))?;
                EditOp::Hashline(specs)
            } else {
                let specs: Vec<EditSpec> = serde_json::from_value(raw_edits.clone())
                    .map_err(|e| format!("invalid `edits` array: {e}"))?;
                EditOp::Multi(specs)
            }
        } else if has_single_start_ref {
            let start_ref = str_arg(args, "start_ref")?.to_string();
            let end_ref = args
                .get("end_ref")
                .and_then(Value::as_str)
                .map(str::to_string);
            let new_string = args
                .get("new_string")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let after = args
                .get("after")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            EditOp::Hashline(vec![HashlineEditSpec {
                start_ref,
                end_ref,
                new_string,
                after,
            }])
        } else {
            EditOp::Single {
                old: str_arg(args, "old_string")?.to_string(),
                new: str_arg(args, "new_string")?.to_string(),
                replace_all: args
                    .get("replace_all")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
            }
        };

        let threshold = self.block_anchor_threshold;
        let apply_op = move |shown: &str, text: &str, op: &EditOp| -> Result<edit::EditOutcome, String> {
            match op {
                EditOp::Hashline(specs) => edit::apply_hashline_edits(shown, text, specs),
                EditOp::Multi(specs) => {
                    edit::apply_multi_edit_with_threshold(shown, text, specs, threshold)
                }
                EditOp::Single {
                    old,
                    new,
                    replace_all,
                } => edit::apply_edit_with_threshold(shown, text, old, new, *replace_all, threshold),
            }
        };

        let (shown, outcome) = if let Some(host_fs) = &self.host_fs {
            let resolver = Arc::clone(&self.resolver);
            let (root, path, shown) = tokio::task::spawn_blocking(move || {
                resolver.resolve_writable(&raw_path)
            })
            .await
            .map_err(|e| format!("edit resolve task failed: {e}"))??;

            let text = if let Some(host_text) = host_fs
                .read_text_file(&path)
                .await
                .map_err(|e| format!("{shown}: {e}"))?
            {
                host_text
            } else {
                let read_path = path.clone();
                let read_shown = shown.clone();
                tokio::task::spawn_blocking(move || {
                    let file = open_regular_file_nonblocking(&read_path, true)
                        .map_err(|e| format!("{read_shown}: {e}"))?;
                    let bytes = read_bounded_from_file(file, &read_shown)?;
                    String::from_utf8(bytes).map_err(|e| format!("{read_shown}: {e}"))
                })
                .await
                .map_err(|e| format!("edit read task failed: {e}"))??
            };
            if !self.read_tracker.is_fresh(&path, text.as_bytes()) {
                return Err(format!(
                    "{shown} changed on disk since you last read it (modified externally or by a shell command). Call the `read` tool (not `bash`) on {shown} first to refresh it before editing."
                ));
            }
            let edit_shown = shown.clone();
            let outcome = match tokio::task::spawn_blocking(move || {
                apply_op(&edit_shown, &text, &edit_op)
            })
            .await
            .map_err(|e| format!("edit apply task failed: {e}"))?
            {
                Ok(out) => out,
                Err(err) => {
                    self.read_tracker.invalidate_read_ranges(&path);
                    return Err(err);
                }
            };

            if let Some(ckpt) = &self.checkpoint {
                let ckpt = Arc::clone(ckpt);
                let ckpt_path = path.clone();
                let _ = tokio::task::spawn_blocking(move || ckpt.record_before_write(&ckpt_path)).await;
            }
            let written_via_host = host_fs
                .write_text_file(&path, &outcome.updated)
                .await
                .map_err(|e| format!("{shown}: {e}"))?;
            if !written_via_host {
                let write_path = path.clone();
                let write_shown = shown.clone();
                let updated = outcome.updated.clone();
                tokio::task::spawn_blocking(move || {
                    write_file_contained(&root, &write_path, updated.as_bytes(), false)
                        .map_err(|e| format!("{write_shown}: {e}"))
                })
                .await
                .map_err(|e| format!("edit write task failed: {e}"))??;
            }
            self.read_tracker.record(&path, outcome.updated.as_bytes());
            (shown, outcome)
        } else {
            // Perform resolve, bounded non-blocking read, freshness check, edit, checkpoint, and
            // contained atomic write in a single blocking task to eliminate multi-step TOCTOU races.
            let resolver = Arc::clone(&self.resolver);
            let tracker = Arc::clone(&self.read_tracker);
            let ckpt = self.checkpoint.clone();
            tokio::task::spawn_blocking(move || {
                let (root, path, shown) = resolver.resolve_writable(&raw_path)?;
                let file = open_regular_file_nonblocking(&path, true)
                    .map_err(|e| format!("{shown}: {e}"))?;
                let bytes = read_bounded_from_file(file, &shown)?;
                let text = String::from_utf8(bytes).map_err(|e| format!("{shown}: {e}"))?;
                if !tracker.is_fresh(&path, text.as_bytes()) {
                    return Err(format!(
                        "{shown} changed on disk since you last read it (modified externally or by a shell command). Call the `read` tool (not `bash`) on {shown} first to refresh it before editing."
                    ));
                }
                let outcome = match apply_op(&shown, &text, &edit_op) {
                    Ok(out) => out,
                    Err(err) => {
                        tracker.invalidate_read_ranges(&path);
                        return Err(err);
                    }
                };
                if let Some(c) = &ckpt {
                    c.record_before_write(&path);
                }
                write_file_contained(&root, &path, outcome.updated.as_bytes(), false)
                    .map_err(|e| format!("{shown}: {e}"))?;
                tracker.record(&path, outcome.updated.as_bytes());
                Ok::<_, String>((shown, outcome))
            })
            .await
            .map_err(|e| format!("edit task failed: {e}"))??
        };

        let note = if outcome.strategy == edit::MatchStrategy::Exact {
            String::new()
        } else {
            format!(" [{}]", outcome.strategy.label())
        };
        let skip_note = match outcome.skipped_unchanged.as_slice() {
            [] => String::new(),
            [one] => format!("; skipped unchanged hunk #{one}"),
            many => {
                let list = many
                    .iter()
                    .map(|n| format!("#{n}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("; skipped unchanged hunks {list}")
            }
        };
        let mut summary = format!(
            "Edited {shown} ({} replacement{}{skip_note}){note}.",
            outcome.replacements,
            if outcome.replacements == 1 { "" } else { "s" }
        );
        if !outcome.diff.is_empty() {
            // Keep exact single-site edits compact for the LLM (UI still receives the full diff).
            // For fuzzy matches OR multi-site `replace_all` edits, keep the diff inline so the
            // model can verify every modified site.
            let is_replace_all = args
                .get("replace_all")
                .and_then(Value::as_bool)
                .unwrap_or(false)
                || args
                    .get("edits")
                    .and_then(Value::as_array)
                    .is_some_and(|arr| {
                        arr.iter()
                            .any(|e| e.get("replace_all").and_then(Value::as_bool).unwrap_or(false))
                    });
            if outcome.strategy == edit::MatchStrategy::Hashline {
                let wire_msg = if let Some(anchors) = outcome.updated_anchors.as_deref() {
                    format!("{summary}\n{anchors}")
                } else {
                    summary.clone()
                };
                let display = format!("{summary}\n\n{}", outcome.diff);
                return Ok(crate::attachments::encode_tool_with_display(&wire_msg, &display));
            }
            if outcome.strategy == edit::MatchStrategy::Exact && !is_replace_all {
                let display = format!("{summary}\n\n{}", outcome.diff);
                return Ok(crate::attachments::encode_tool_with_display(&summary, &display));
            }
            summary.push_str("\n\n");
            summary.push_str(&outcome.diff);
        }
        Ok(summary)
    }

    pub(super) async fn bash_for_call(
        &self,
        call_id: &str,
        args: &Value,
        cancel: watch::Receiver<bool>,
        on_output: Option<OutputCallback>,
    ) -> Result<String, String> {
        let runner = self
            .runner
            .as_ref()
            .ok_or("commands are turned off for this project")?;
        let tracked_id = (!call_id.is_empty()).then_some(call_id);
        if let Some(id) = tracked_id {
            self.sandbox_denied_calls
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(id);
        }
        self.bash_with_runner(tracked_id, runner, args, cancel, on_output)
            .await
    }

    pub(super) async fn bash_with_runner(
        &self,
        call_id: Option<&str>,
        runner: &Arc<dyn CommandRunner>,
        args: &Value,
        cancel: watch::Receiver<bool>,
        on_output: Option<OutputCallback>,
    ) -> Result<String, String> {

        if let Some(bg) = args
            .get("bg")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if bg.eq_ignore_ascii_case("list") {
                self.flush_finished_bg_git_snapshots().await;
                self.refresh_tracked_if_bg_finished().await;
                return Ok(self.background_processes.list());
            } else if let Some(id) = bg.strip_prefix("output:").map(str::trim).filter(|s| !s.is_empty()) {
                let res = self.background_processes.output(id);
                if res.is_ok() && self.background_processes.is_finished(id) {
                    self.flush_bg_git_snapshot(id).await;
                    self.refresh_tracked_if_bg_finished().await;
                }
                return res;
            } else if let Some(id) = bg.strip_prefix("wait:").map(str::trim).filter(|s| !s.is_empty()) {
                let wait_secs = args
                    .get("timeout")
                    .and_then(Value::as_u64)
                    .map_or(30, |s| s.clamp(1, 300));
                let res = self
                    .background_processes
                    .wait(id, Duration::from_secs(wait_secs), cancel)
                    .await;
                if res.is_ok() && self.background_processes.is_finished(id) {
                    self.flush_bg_git_snapshot(id).await;
                    self.refresh_tracked_if_bg_finished().await;
                }
                return res;
            } else if let Some(id) = bg.strip_prefix("stop:").map(str::trim).filter(|s| !s.is_empty()) {
                let res = self.background_processes.stop(id).await;
                if res.is_ok() {
                    self.flush_bg_git_snapshot(id).await;
                    self.refresh_tracked_if_bg_finished().await;
                }
                return res;
            } else {
                return Err(format!(
                    "invalid `bg` action `{bg}` (expected `list`, `output:<id>`, `wait:<id>`, or `stop:<id>`)"
                ));
            }
        }
        self.flush_finished_bg_git_snapshots().await;

        let raw_command = str_arg(args, "command")?;
        // `cmd &` would be killed with the foreground process group when the call returns, so
        // run it as a tracked background job instead (kept alive, finish notice, `bg=output:`).
        let ampersand_bg = strip_trailing_background_ampersand(raw_command);
        let raw_command = ampersand_bg.as_deref().unwrap_or(raw_command);
        let effective_command: String = if let Some(raw_cwd) = args
            .get("cwd")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let (dir, shown) = self.resolve_async(raw_cwd, Access::Read).await?;
            let is_dir = tokio::fs::metadata(&dir).await.is_ok_and(|m| m.is_dir());
            if !is_dir {
                return Err(format!("`cwd` `{shown}` is not a directory"));
            }
            let dir_str = dir.to_string_lossy();
            #[cfg(windows)]
            {
                let clean_dir = if let Some(rest) = dir_str.strip_prefix(r"\\?\UNC\") {
                    format!(r"\\{rest}")
                } else if let Some(rest) = dir_str.strip_prefix(r"\\?\") {
                    rest.to_string()
                } else {
                    dir_str.into_owned()
                };
                if clean_dir.contains(['"', '%', '!', '\r', '\n', '\0']) {
                    return Err(format!(
                        "`cwd` `{shown}` contains characters that cannot be safely quoted for cmd.exe"
                    ));
                }
                format!("(pushd \"{clean_dir}\" || exit /b 1) && {raw_command}")
            }
            #[cfg(not(windows))]
            {
                let quoted = format!("'{}'", dir_str.replace('\'', "'\\''"));
                // Subshell-scoped `cd` so persistent shells don't leak `cwd` to later calls,
                // with newlines around `{ ... }` so trailing `# comments` never swallow `}`.
                format!("( cd {quoted} && {{\n{raw_command}\n}} )")
            }
        } else {
            raw_command.to_string()
        };
        if *cancel.borrow() {
            return Err("command cancelled.".into());
        }
        let bash_git_snap = if self.checkpoint.is_some() {
            let mut cancel_snap = cancel.clone();
            tokio::select! {
                biased;
                _ = crate::wait_cancelled(&mut cancel_snap) => {
                    return Err("command cancelled.".into());
                }
                snap = capture_git_bash_snapshot(self.main(), self.checkpoint.clone()) => snap,
            }
        } else {
            None
        };
        if *cancel.borrow() {
            return Err("command cancelled.".into());
        }
        if ampersand_bg.is_some() || args.get("background").and_then(Value::as_bool).unwrap_or(false) {
            let (bg_id, msg) = match self
                .background_processes
                .start_with_id_cancellable(runner.as_ref(), &effective_command, cancel.clone())
                .await
            {
                Ok(started) => started,
                Err(err) => {
                    if let (Some(snap), Some(ckpt)) = (bash_git_snap, &self.checkpoint) {
                        record_git_bash_changes(self.main(), snap, ckpt).await;
                    }
                    return Err(err);
                }
            };
            if let (Some(snap), Some(ckpt)) = (bash_git_snap, self.checkpoint.clone()) {
                self.register_bg_git_snapshot(bg_id.clone(), snap, ckpt);
                if self.background_processes.is_finished(&bg_id) {
                    self.flush_bg_git_snapshot(&bg_id).await;
                }
            }
            self.refresh_tracked_if_bg_finished().await;
            if ampersand_bg.is_some() {
                return Ok(format!("{msg}\n(trailing `&` → ran as background job {bg_id}; you'll be told when it finishes)"));
            }
            return Ok(msg);
        }
        let explicit_timeout = args.get("timeout").and_then(Value::as_u64);
        let timeout = explicit_timeout
            .unwrap_or(DEFAULT_TIMEOUT)
            .clamp(1, self.max_bash_timeout);
        let timeout_dur = Duration::from_secs(timeout);
        // Always route foreground `bash` calls through `run_streaming_or_background_with_policy`
        // so interactive user promotion (`b` in Commands inspector) works even with explicit
        // `timeout` or disabled auto-backgrounding timeouts.
        {
            let promote_on_timeout =
                explicit_timeout.is_none() && self.foreground_background_timeout.is_some();
            let fg_window = if explicit_timeout.is_none() {
                self.foreground_background_timeout
                    .map(|d| d.min(timeout_dur))
                    .unwrap_or(timeout_dur)
            } else {
                timeout_dur
            };
            let idle_timeout = if explicit_timeout.is_none() {
                self.idle_background_timeout
                    .filter(|d| *d < fg_window)
                    .unwrap_or(Duration::ZERO)
            } else {
                Duration::ZERO
            };
            let outcome = runner
                .run_streaming_or_background_with_policy(
                    &effective_command,
                    fg_window,
                    idle_timeout,
                    promote_on_timeout,
                    cancel,
                    on_output,
                    self.background_processes.as_ref(),
                )
                .await;
            match outcome {
                Ok(ForegroundOutcome::Completed(mut output)) => {
                    if let (Some(snap), Some(ckpt)) = (bash_git_snap, &self.checkpoint) {
                        record_git_bash_changes(self.main(), snap, ckpt).await;
                    }
                    self.refresh_tracked_after_bash().await;
                    output.output = super::super::compact_command_output(&output.output);
                    let mut formatted = output.format();
                    if runner.is_sandboxed()
                        && super::super::bash_output_has_failure_footer(&formatted)
                        && crate::sandbox::is_sandbox_denial_output(&formatted)
                    {
                        if let Some(id) = call_id {
                            self.sandbox_denied_calls
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .insert(id.to_string());
                        }
                        formatted.push_str(
                            "\n[sandbox] Command failed due to OS sandbox restrictions (writes are limited to workspace/temp and sensitive/hidden paths are blocked). Do not retry the same command in a loop; explain what outside access is needed so the user can explicitly grant or run it outside the sandbox.",
                        );
                    }
                    Ok(formatted)
                }
                Ok(ForegroundOutcome::AutoBackgrounded {
                    bg_id,
                    pid,
                    idle_secs,
                    partial_output,
                }) => {
                    if let (Some(snap), Some(ckpt)) = (bash_git_snap, self.checkpoint.clone()) {
                        self.register_bg_git_snapshot(bg_id.clone(), snap, ckpt);
                        if self.background_processes.is_finished(&bg_id) {
                            self.flush_bg_git_snapshot(&bg_id).await;
                        }
                    }
                    self.refresh_tracked_if_bg_finished().await;
                    let pid_note = pid.map_or(String::new(), |p| format!("pid {p}, "));
                    let compacted = super::super::compact_command_output(&partial_output);
                    let trimmed = compacted.trim();
                    let wait_label = if idle_secs > 0 {
                        format!("{idle_secs}s")
                    } else {
                        format!("{}ms", idle_timeout.as_millis())
                    };
                    let mut msg = if self.bash_only {
                        if !runner.is_sandboxed()
                            && let Some(p) = pid
                        {
                            #[cfg(windows)]
                            let kill_hint = format!("`taskkill /T /F /PID {p}`");
                            #[cfg(not(windows))]
                            let kill_hint = format!(
                                "`kill -- -{p}` (avoid `pkill -f`, which can match this agent)"
                            );
                            format!(
                                "Command emitted no output for {wait_label} and was moved to background as `{bg_id}` (pid {p}, still running).\n\
                                 If it may be hung or in an infinite loop, stop it with {kill_hint} and inspect the code; \
                                 for legitimately slow commands, pass an explicit `timeout`."
                            )
                        } else {
                            format!(
                                "Command emitted no output for {wait_label} and was moved to background as `{bg_id}` ({pid_note}still running).\n\
                                 If it may be hung or in an infinite loop, inspect the code; for legitimately slow commands, re-run with an explicit `timeout`."
                            )
                        }
                    } else {
                        format!(
                            "Command emitted no output for {wait_label} and was moved to background as `{bg_id}` ({pid_note}still running).\n\
                             If it may be hung or in an infinite loop, stop it with `bash(bg=\"stop:{bg_id}\")` and inspect the code; \
                             if it is a legitimately slow build/test, check progress with `bash(bg=\"output:{bg_id}\")` or wait with `bash(bg=\"wait:{bg_id}\")`."
                        )
                    };
                    if !trimmed.is_empty() {
                        msg.push_str("\n\nPartial output captured so far:\n");
                        msg.push_str(&clip(trimmed, 4_000));
                    }
                    Ok(msg)
                }
                Ok(ForegroundOutcome::AutoBackgroundedOnTimeout {
                    bg_id,
                    pid,
                    timeout_secs,
                    partial_output,
                }) => {
                    if let (Some(snap), Some(ckpt)) = (bash_git_snap, self.checkpoint.clone()) {
                        self.register_bg_git_snapshot(bg_id.clone(), snap, ckpt);
                        if self.background_processes.is_finished(&bg_id) {
                            self.flush_bg_git_snapshot(&bg_id).await;
                        }
                    }
                    self.refresh_tracked_if_bg_finished().await;
                    let pid_note = pid.map_or(String::new(), |p| format!("pid {p}, "));
                    let compacted = super::super::compact_command_output(&partial_output);
                    let trimmed = compacted.trim();
                    let mut msg = if self.bash_only {
                        if !runner.is_sandboxed()
                            && let Some(p) = pid
                        {
                            #[cfg(windows)]
                            let kill_hint = format!("`taskkill /T /F /PID {p}`");
                            #[cfg(not(windows))]
                            let kill_hint = format!(
                                "`kill -- -{p}` (avoid `pkill -f`, which can match this agent)"
                            );
                            format!(
                                "Command exceeded the {timeout_secs}s foreground timeout while still running and was moved to background as `{bg_id}` (pid {p}, still running).\n\
                                 Stop it with {kill_hint} if no longer needed, or pass an explicit `timeout` when running slow commands."
                            )
                        } else {
                            format!(
                                "Command exceeded the {timeout_secs}s foreground timeout while still running and was moved to background as `{bg_id}` ({pid_note}still running).\n\
                                 Pass an explicit `timeout` when running slow commands so they run to completion."
                            )
                        }
                    } else {
                        format!(
                            "Command exceeded the {timeout_secs}s foreground window while still running and was moved to background as `{bg_id}` ({pid_note}still running).\n\
                             You can respond to the user or start other commands while it finishes; check progress with `bash(bg=\"output:{bg_id}\")`, wait with `bash(bg=\"wait:{bg_id}\")`, or stop it with `bash(bg=\"stop:{bg_id}\")`."
                        )
                    };
                    if !trimmed.is_empty() {
                        msg.push_str("\n\nPartial output captured so far:\n");
                        msg.push_str(&clip(trimmed, 4_000));
                    }
                    Ok(msg)
                }
                Ok(ForegroundOutcome::UserBackgrounded {
                    bg_id,
                    pid,
                    partial_output,
                }) => {
                    if let (Some(snap), Some(ckpt)) = (bash_git_snap, self.checkpoint.clone()) {
                        self.register_bg_git_snapshot(bg_id.clone(), snap, ckpt);
                        if self.background_processes.is_finished(&bg_id) {
                            self.flush_bg_git_snapshot(&bg_id).await;
                        }
                    }
                    self.refresh_tracked_if_bg_finished().await;
                    let pid_note = pid.map_or(String::new(), |p| format!("pid {p}, "));
                    let compacted = super::super::compact_command_output(&partial_output);
                    let trimmed = compacted.trim();
                    let mut msg = if self.bash_only {
                        format!(
                            "The user moved this command to the background as `{bg_id}` ({pid_note}still running). Continue responding to the user while it runs."
                        )
                    } else {
                        format!(
                            "The user moved this command to the background as `{bg_id}` ({pid_note}still running).\n\
                             Continue responding to the user or launch other commands while it runs; check progress with `bash(bg=\"output:{bg_id}\")`, wait with `bash(bg=\"wait:{bg_id}\")`, or stop it with `bash(bg=\"stop:{bg_id}\")`."
                        )
                    };
                    if !trimmed.is_empty() {
                        msg.push_str("\n\nPartial output captured so far:\n");
                        msg.push_str(&clip(trimmed, 4_000));
                    }
                    Ok(msg)
                }
                Err(err) => {
                    if let (Some(snap), Some(ckpt)) = (bash_git_snap, &self.checkpoint) {
                        record_git_bash_changes(self.main(), snap, ckpt).await;
                    }
                    self.refresh_tracked_after_bash().await;
                    Err(err)
                }
            }
        }
    }

    pub(super) async fn refresh_tracked_after_bash(&self) {
        if self.read_tracker.is_empty() {
            return;
        }
        let tracker = Arc::clone(&self.read_tracker);
        let _ = tokio::task::spawn_blocking(move || tracker.refresh_all_tracked_from_disk()).await;
    }

    pub(super) fn register_bg_git_snapshot(
        &self,
        bg_id: String,
        snap: GitBashSnapshot,
        ckpt: Arc<CheckpointRecorder>,
    ) {
        const MAX_BG_SNAPSHOT_ENTRIES: usize = 16;
        const MAX_BG_SNAPSHOT_TOTAL_BYTES: usize = 64 * 1024 * 1024;
        let seq = self.bg_git_snapshot_seq.fetch_add(1, Ordering::Relaxed);
        let mut map = self
            .bg_git_snapshots
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        map.remove(&bg_id);
        let incoming_bytes = snap.total_bytes();
        let mut current_bytes: usize = map.values().map(|e| e.snap.total_bytes()).sum();
        while !map.is_empty()
            && (map.len() >= MAX_BG_SNAPSHOT_ENTRIES
                || current_bytes.saturating_add(incoming_bytes) > MAX_BG_SNAPSHOT_TOTAL_BYTES)
        {
            let Some(oldest) = map
                .iter()
                .min_by_key(|(_, entry)| entry.seq)
                .map(|(id, _)| id.clone())
            else {
                break;
            };
            if let Some(removed) = map.remove(&oldest) {
                current_bytes = current_bytes.saturating_sub(removed.snap.total_bytes());
            }
        }
        map.insert(bg_id.clone(), BgGitSnapshotEntry { seq, snap, ckpt });
        drop(map);

        if let Some(mut exit_rx) = self.background_processes.subscribe_exit(&bg_id)
            && tokio::runtime::Handle::try_current().is_ok()
        {
            let bg_snapshots = Arc::clone(&self.bg_git_snapshots);
            let flush_lock = Arc::clone(&self.bg_git_flush_lock);
            let ws_root = self.main().to_path_buf();
            tokio::spawn(async move {
                if !*exit_rx.borrow() {
                    let _ = exit_rx.wait_for(|&exited| exited).await;
                }
                let _guard = flush_lock.lock().await;
                let entry = bg_snapshots
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&bg_id);
                if let Some(BgGitSnapshotEntry { snap, ckpt, .. }) = entry {
                    record_git_bash_changes(&ws_root, snap, &ckpt).await;
                }
            });
        }
    }

    async fn flush_bg_git_snapshot(&self, id: &str) {
        let _guard = self.bg_git_flush_lock.lock().await;
        let entry = self
            .bg_git_snapshots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(id);
        if let Some(BgGitSnapshotEntry { snap, ckpt, .. }) = entry {
            record_git_bash_changes(self.main(), snap, &ckpt).await;
        }
    }

    /// Flushes git `/undo` snapshots for any backgrounded `bash` commands that have exited,
    /// awaiting any in-flight exit-watcher recording before returning.
    pub async fn flush_finished_bg_git_snapshots(&self) {
        self.bg_git_flusher().flush_finished().await;
    }

    pub(crate) fn bg_git_flusher(&self) -> BgGitSnapshotFlusher {
        BgGitSnapshotFlusher {
            ws_root: self.main().to_path_buf(),
            background_processes: Arc::clone(&self.background_processes),
            bg_git_snapshots: Arc::clone(&self.bg_git_snapshots),
            bg_git_flush_lock: Arc::clone(&self.bg_git_flush_lock),
        }
    }
}

pub(super) async fn exec_post_edit_cmd(
    runner: &dyn CommandRunner,
    cmd: &str,
    timeout: Duration,
    cancel: watch::Receiver<bool>,
) -> Option<String> {
    let result = runner.run(cmd, timeout, cancel.clone()).await;
    if *cancel.borrow() {
        return None;
    }
    match result {
        Ok(out) => {
            if out.exit_summary == "exit code 0" {
                None
            } else {
                let cleaned = super::super::compact_output::compact_command_output(&out.output);
                let tail = tail_diagnostic(&cleaned, POST_EDIT_TAIL_LINES, POST_EDIT_TAIL_CHARS);
                if tail.is_empty() {
                    Some(format!("\n\n[Post-edit check failed ({})]", out.exit_summary))
                } else {
                    Some(format!(
                        "\n\n[Post-edit check failed ({})]:\n{}",
                        out.exit_summary, tail
                    ))
                }
            }
        }
        Err(err) => Some(format!("\n\n[Post-edit check error: {err}]")),
    }
}

/// Returns the command without its trailing background `&` when the whole command is one job
/// sent to the background (`cmd args &`, `cd dir && nohup cmd > log 2>&1 &`, `a | b &`).
/// Returns `None` for a trailing `&&`, escaped or quoted `&`, redirections like `2>&`, multi-line
/// scripts, subshells, and commands with another bare `&` or a `;` before the end, where only part
/// of the command would be backgrounded (those keep normal shell semantics).
#[cfg(not(windows))]
pub(crate) fn strip_trailing_background_ampersand(command: &str) -> Option<String> {
    let trimmed = command.trim_end();
    if trimmed.contains('\n') || !trimmed.ends_with('&') {
        return None;
    }
    let body = &trimmed[..trimmed.len() - 1];
    if body.ends_with('&') || body.ends_with('>') || body.ends_with('\\') || body.trim().is_empty() {
        return None;
    }
    let (mut in_single, mut in_double, mut escaped) = (false, false, false);
    let bytes = body.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if escaped {
            escaped = false;
            continue;
        }
        match b {
            b'\\' if !in_single => escaped = true,
            b'\'' if !in_double => in_single = !in_single,
            b'"' if !in_single => in_double = !in_double,
            // `;` would background only the last command; `a && b &`, `a || b &` and `a | b &`
            // background the whole list or pipeline, which one background job matches.
            b';' if !in_single && !in_double => return None,
            b'&' if !in_single && !in_double => {
                let redirect = i > 0 && matches!(bytes[i - 1], b'>' | b'<');
                let and_list = bytes.get(i + 1) == Some(&b'&') || (i > 0 && bytes[i - 1] == b'&');
                if !redirect && !and_list {
                    return None;
                }
            }
            b'`' | b'(' | b')' | b'{' | b'}' if !in_single && !in_double => return None,
            _ => {}
        }
    }
    if in_single || in_double || escaped {
        return None;
    }
    Some(body.trim_end().to_string())
}

#[cfg(windows)]
pub(crate) fn strip_trailing_background_ampersand(_command: &str) -> Option<String> {
    None
}

#[cfg(all(test, not(windows)))]
mod ampersand_tests {
    use super::strip_trailing_background_ampersand as strip;

    #[test]
    fn strips_single_backgrounded_job() {
        assert_eq!(strip("./run_slow_tests.sh > /tmp/out.log 2>&1 &").as_deref(), Some("./run_slow_tests.sh > /tmp/out.log 2>&1"));
        assert_eq!(strip("nohup cargo test &  ").as_deref(), Some("nohup cargo test"));
        assert_eq!(strip("echo 'a & b' &").as_deref(), Some("echo 'a & b'"));
        assert_eq!(strip("cd /tmp/x && ./run.sh > /tmp/o.log 2>&1 &").as_deref(), Some("cd /tmp/x && ./run.sh > /tmp/o.log 2>&1"));
        assert_eq!(strip("cat x | grep y &").as_deref(), Some("cat x | grep y"));
        assert_eq!(strip("make || true &").as_deref(), Some("make || true"));
    }

    #[test]
    fn leaves_other_shapes_alone() {
        for cmd in [
            "cargo build && cargo test",
            "echo a &&",
            "echo a \\&",
            "echo 'unterminated &",
            "a & b &",
            "./run.sh & echo $!",
            "sleep 1; ./run.sh &",
            "(./run.sh) &",
            "echo >&",
            "&",
            "printf 'a\nb' &\nwait",
        ] {
            assert_eq!(strip(cmd), None, "{cmd}");
        }
    }
}
