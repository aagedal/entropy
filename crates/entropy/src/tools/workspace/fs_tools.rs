use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::Value;
use tokio::sync::watch;

use crate::edit::{self, EditMode};
use super::path_resolver::{
    Access, PathResolver, read_bounded_contained_file_into, read_bounded_file_bytes,
};
use super::read_tracker::FileStamp;
use super::super::{clip_inline, is_offloaded_output_file_for_workspace};
use super::{
    DEFAULT_GREP_MATCHES, MAX_GLOB_SCAN, MAX_LINE, MAX_LISTED, MAX_MATCHES, MAX_READ_FILE,
    MAX_READ_LINES, MAX_SEARCHED_FILE, MAX_TRUNCATED_OUTLINE_BYTES,
    MIN_BUDGET_FOR_TRUNCATED_OUTLINE, Workspace, str_arg,
};

impl Workspace {
    pub(super) async fn read(
        &self,
        args: &Value,
        byte_budget: usize,
        cancel: watch::Receiver<bool>,
    ) -> Result<(String, Vec<String>), String> {
        const MAX_BATCH_READ_PATHS: usize = 24;
        let mut batch_paths: Vec<String> = Vec::new();
        if let Some(p) = args
            .get("path")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            batch_paths.push(p.to_string());
        }
        if let Some(arr) = args.get("paths").and_then(Value::as_array) {
            for item in arr {
                let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) else {
                    continue;
                };
                if !batch_paths.iter().any(|existing| existing == s) {
                    batch_paths.push(s.to_string());
                }
            }
        }
        if batch_paths.is_empty() {
            return Err("read requires `path` or a non-empty `paths` array".into());
        }
        if batch_paths.len() == 1 {
            let text = self
                .read_single(&batch_paths[0], args, byte_budget, cancel, true)
                .await?;
            return Ok((text, batch_paths));
        }
        let truncated_count = batch_paths.len().saturating_sub(MAX_BATCH_READ_PATHS);
        batch_paths.truncate(MAX_BATCH_READ_PATHS);

        let total_files = batch_paths.len();
        let mut out = String::new();
        let mut processed_paths = Vec::with_capacity(total_files);
        let mut unread_paths: Vec<&str> = Vec::new();
        for (idx, raw_path) in batch_paths.iter().enumerate() {
            if *cancel.borrow() {
                out.push_str("\n[batch read cancelled]\n");
                break;
            }
            let remaining_files = total_files - idx;
            let remaining_budget = byte_budget.saturating_sub(out.len());
            if idx > 0 && remaining_budget < 512 {
                unread_paths.extend(batch_paths[idx..].iter().map(String::as_str));
                break;
            }
            let per_file_budget = (remaining_budget / remaining_files).max(512);
            if idx > 0 && !out.ends_with('\n') {
                out.push('\n');
            }
            processed_paths.push(raw_path.clone());
            match self
                .read_single(raw_path, args, per_file_budget, cancel.clone(), false)
                .await
            {
                Ok(section) => out.push_str(&section),
                Err(err) => out.push_str(&format!("[{raw_path} — error: {err}]\n")),
            }
        }
        if !unread_paths.is_empty() {
            out.push_str(&format!(
                "\n[batch read byte budget reached; {} remaining path(s) unread: {} — call read(paths=...) for the rest]\n",
                unread_paths.len(),
                unread_paths.join(", ")
            ));
        }
        if truncated_count > 0 {
            out.push_str(&format!(
                "\n[batch read capped at {MAX_BATCH_READ_PATHS} files; {truncated_count} additional path(s) omitted — call read(paths=...) again for the rest]\n"
            ));
        }
        Ok((out, processed_paths))
    }

    async fn read_single(
        &self,
        raw_path: &str,
        args: &Value,
        byte_budget: usize,
        cancel: watch::Receiver<bool>,
        allow_inline_image: bool,
    ) -> Result<String, String> {
        let raw_path = raw_path.to_string();
        let outline_flag = args.get("outline").and_then(Value::as_bool).unwrap_or(false);
        let dir_offset = args
            .get("offset")
            .and_then(Value::as_u64)
            .map_or(1, |v| usize::try_from(v).unwrap_or(usize::MAX).max(1));
        let resolver = Arc::clone(&self.resolver);
        let eager_local_read = self.host_fs.is_none();
        let remote_host_fs = self.host_fs.as_ref().is_some_and(|h| h.is_remote());
        let cancel_for_dir = cancel.clone();
        let (path, shown, dir_listing, eager_bytes, is_offloaded) =
            tokio::task::spawn_blocking(move || {
                let path = resolver.resolve(&raw_path, Access::Read)?;
                let shown = resolver.show(&path);
                if !remote_host_fs && path.is_dir() {
                    let listing = if outline_flag {
                        outline_dir(&resolver, &path, dir_offset, byte_budget, &cancel_for_dir)?
                    } else {
                        list_dir(&resolver, &path, byte_budget)?
                    };
                    Ok::<_, String>((path, shown, Some(listing), None, false))
                } else if eager_local_read {
                    let bytes = read_bounded_file_bytes(&path, &shown)?;
                    Ok((path, shown, None, Some(bytes), false))
                } else {
                    let is_offloaded =
                        is_offloaded_output_file_for_workspace(&path, resolver.main());
                    Ok((path, shown, None, None, is_offloaded))
                }
            })
            .await
            .map_err(|e| format!("read task failed: {e}"))??;
        if let Some(listing) = dir_listing {
            return Ok(listing);
        }
        let mut host_outline_text: Option<String> = None;
        let bytes = if let Some(bytes) = eager_bytes {
            bytes
        } else if let Some(host_fs) = &self.host_fs
            && !is_likely_image_path(&path)
            && !is_offloaded
        {
            match host_fs
                .read_text_file(&path)
                .await
                .map_err(|e| format!("{shown}: {e}"))?
            {
                Some(text) => {
                    if (text.len() as u64) > MAX_READ_FILE {
                        return Err(format!(
                            "{shown} is too large to read ({} bytes)",
                            text.len()
                        ));
                    }
                    if outline_flag && self.lsp.is_some() {
                        host_outline_text = Some(text.clone());
                    }
                    text.into_bytes()
                }
                None if host_fs.is_remote() => {
                    return Err(format!("{shown}: file not found on remote host"));
                }
                None => {
                    let read_path = path.clone();
                    let read_shown = shown.clone();
                    tokio::task::spawn_blocking(move || {
                        read_bounded_file_bytes(&read_path, &read_shown)
                    })
                    .await
                    .map_err(|e| format!("read task failed: {e}"))??
                }
            }
        } else {
            let read_path = path.clone();
            let read_shown = shown.clone();
            tokio::task::spawn_blocking(move || read_bounded_file_bytes(&read_path, &read_shown))
                .await
                .map_err(|e| format!("read task failed: {e}"))??
        };
        if let Some(mime) = crate::attachments::detect_mime(&bytes) {
            if !allow_inline_image {
                return Ok(format!(
                    "[{shown} — image ({mime}, {} bytes); call read(path={shown:?}) individually to inspect image]\n",
                    bytes.len()
                ));
            }
            let image_max_dim = self.image_max_dimension;
            let shown_for_resize = shown.clone();
            let (out_mime, byte_len, b64) = tokio::task::spawn_blocking(move || {
                let processed = crate::attachments::maybe_resize_image_bytes(
                    &shown_for_resize,
                    &bytes,
                    image_max_dim,
                )
                .map_err(|e| format!("{e:#}"))?;
                let byte_len = processed.bytes.len();
                use base64::Engine as _;
                let b64 = base64::engine::general_purpose::STANDARD.encode(&processed.bytes);
                Ok::<_, String>((processed.mime, byte_len, b64))
            })
            .await
            .map_err(|e| format!("image encode task failed: {e}"))??;
            return Ok(crate::attachments::encode_tool_image_result(
                &shown,
                out_mime,
                byte_len,
                &b64,
            ));
        }
        if bytes[..bytes.len().min(8000)].contains(&0) {
            return Ok(format!("{shown} is a binary file ({} bytes).", bytes.len()));
        }

        if outline_flag {
            if let Some(lsp) = &self.lsp {
                let _dirty_guard = host_outline_text
                    .take()
                    .map(|text| lsp.scoped_buffer_override(&path, text));
                if let Some(symbols) = lsp.document_symbols(&path, cancel).await {
                    let body = crate::lsp::format_lsp_symbols(&symbols, byte_budget);
                    if !body.is_empty() {
                        let total = tokio::task::spawn_blocking(move || {
                            String::from_utf8_lossy(&bytes).lines().count()
                        })
                        .await
                        .unwrap_or(0);
                        return Ok(format!("[{shown} — {total} lines (outline via lsp)]\n{body}"));
                    }
                }
            }
            let path_for_outline = path.clone();
            let shown_for_outline = shown.clone();
            return tokio::task::spawn_blocking(move || {
                let text = String::from_utf8_lossy(&bytes);
                let total = text.lines().count();
                if total == 0 {
                    return Ok(format!("[{shown_for_outline} — 0 lines (empty file)]\n"));
                }
                if let Some(body) =
                    super::super::outline::heuristic_outline(&path_for_outline, &text, byte_budget)
                {
                    return Ok(format!("[{shown_for_outline} — {total} lines (outline)]\n{body}"));
                }
                Ok(format!(
                    "[{shown_for_outline} — {total} lines (no structural outline available; call read(path={shown_for_outline:?}, offset=1, limit=120) to inspect)]\n"
                ))
            })
            .await
            .map_err(|e| format!("outline task failed: {e}"))?;
        }

        let offset = args
            .get("offset")
            .and_then(Value::as_u64)
            .map_or(1, |v| usize::try_from(v).unwrap_or(usize::MAX).max(1));
        let limit = args.get("limit").and_then(Value::as_u64).map_or(
            MAX_READ_LINES,
            |l| usize::try_from(l).unwrap_or(MAX_READ_LINES).clamp(1, MAX_READ_LINES),
        );
        let line_numbers = args
            .get("line_numbers")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let full_lines = args
            .get("full_lines")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let force = args.get("force").and_then(Value::as_bool).unwrap_or(false)
            || line_numbers
            || full_lines;
        let use_hashlines = self.edit_mode == EditMode::Hashline;
        let read_tracker = Arc::clone(&self.read_tracker);

        // Run UTF-8 decoding, FNV-1a stamping, line slicing, heuristic outlining, and
        // `read_tracker` stat recording on the blocking pool so multi-MiB batch reads never stall
        // Tokio async worker threads.
        tokio::task::spawn_blocking(move || {
            let text = String::from_utf8_lossy(&bytes);
            let total = text.lines().count();
            if total == 0 {
                read_tracker.record(&path, &bytes);
                return Ok(format!("[{shown} — 0 lines (empty file)]\n"));
            }
            if offset > total {
                return Err(format!("{shown} has only {total} lines"));
            }
            let max_end = (offset - 1 + limit).min(total);
            let stamp = FileStamp::of(&bytes);
            if !force
                && let Some((covered_start, covered_end)) =
                    read_tracker.check_duplicate_read(&path, stamp, offset, max_end, byte_budget)
            {
                if covered_end < total {
                    let next = covered_end + 1;
                    return Ok(format!(
                        "[{shown} — lines {covered_start}–{covered_end} of {total} unchanged since earlier read in this session; refer to the earlier output above, call read(path={shown:?}, offset={next}) to continue, or pass force=true to re-read in full.]\n"
                    ));
                }
                return Ok(format!(
                    "[{shown} — lines {covered_start}–{covered_end} of {total} unchanged since earlier read in this session; refer to the earlier output above, or pass force=true to re-read in full.]\n"
                ));
            }

            // Collect only the requested line slice (at most `MAX_READ_LINES`) instead of every line in
            // the file so reading a window of a large file stays O(limit) in memory.
            let slice_len = max_end.saturating_sub(offset - 1);
            let slice_lines: Vec<&str> = text.lines().skip(offset - 1).take(slice_len).collect();

            // Reserve headroom for the compact header line (and an optional remaining-file symbol
            // outline when the requested slice will actually hit the byte budget).
            let header_reserve = shown.len() + 96;
            let est_formatted_bytes: usize = slice_lines
                .iter()
                .map(|l| {
                    let len = if full_lines {
                        l.len()
                    } else {
                        l.len().min(MAX_LINE + 48)
                    };
                    len + if use_hashlines {
                        10
                    } else if line_numbers {
                        8
                    } else {
                        1
                    }
                })
                .sum();
            let outline_reserve = if byte_budget >= MIN_BUDGET_FOR_TRUNCATED_OUTLINE
                && est_formatted_bytes > byte_budget
                && super::super::outline::supports_outline(&path)
            {
                (byte_budget / 6).min(MAX_TRUNCATED_OUTLINE_BYTES)
            } else {
                0
            };
            let body_budget = byte_budget
                .saturating_sub(header_reserve.saturating_add(outline_reserve))
                .max(512);

            use std::fmt::Write as _;
            let mut body =
                String::with_capacity(est_formatted_bytes.min(body_budget).saturating_add(64));
            let mut end = offset - 1;
            let mut truncated_by_budget = false;
            let mut any_line_clipped = false;

            for (i, line) in slice_lines.iter().enumerate() {
                let line_no = offset + i;
                let content = if full_lines || line.len() <= MAX_LINE {
                    std::borrow::Cow::Borrowed(*line)
                } else {
                    let clipped = clip_inline(line, MAX_LINE);
                    if clipped.len() != line.len() {
                        any_line_clipped = true;
                    }
                    std::borrow::Cow::Owned(clipped)
                };
                let line_hash = use_hashlines.then(|| edit::line_content_hash_raw(line));
                let prefix_len = if use_hashlines {
                    line_no.checked_ilog10().map_or(1, |d| d as usize + 1) + 4
                } else if line_numbers {
                    line_no.checked_ilog10().map_or(1, |d| d as usize + 1) + 2
                } else {
                    0
                };
                let formatted_len = prefix_len + content.len() + 1;
                if body.is_empty() && formatted_len > body_budget {
                    let orig_bytes = line.len();
                    let suffix = format!(
                        " … [line {line_no} truncated at byte budget ({orig_bytes} bytes total)]\n"
                    );
                    let mut formatted = String::with_capacity(formatted_len);
                    if let Some(ref hash) = line_hash {
                        let _ = writeln!(formatted, "{line_no}:{hash}|{content}");
                    } else if line_numbers {
                        let _ = writeln!(formatted, "{line_no}: {content}");
                    } else {
                        formatted.push_str(&content);
                        formatted.push('\n');
                    }
                    let mut cut = body_budget
                        .saturating_sub(suffix.len())
                        .min(formatted.len());
                    while cut > 0 && !formatted.is_char_boundary(cut) {
                        cut -= 1;
                    }
                    body.push_str(&formatted[..cut]);
                    body.push_str(&suffix);
                    end = line_no;
                    truncated_by_budget = true;
                    break;
                }
                if !body.is_empty() && body.len() + formatted_len > body_budget {
                    truncated_by_budget = true;
                    break;
                }
                if let Some(ref hash) = line_hash {
                    let _ = writeln!(body, "{line_no}:{hash}|{content}");
                } else if line_numbers {
                    let _ = writeln!(body, "{line_no}: {content}");
                } else {
                    body.push_str(&content);
                    body.push('\n');
                }
                end = line_no;
            }

            read_tracker.record_read_range(
                &path,
                stamp,
                offset,
                end,
                body.len(),
                truncated_by_budget,
                byte_budget,
            );

            let clip_note = if any_line_clipped {
                "; long lines clipped, pass full_lines=true"
            } else {
                ""
            };
            let header = if truncated_by_budget {
                if end < total {
                    let next = end + 1;
                    format!(
                        "[{shown}: lines {offset}–{end} of {total} (truncated at byte budget; use offset={next}){clip_note}]\n"
                    )
                } else {
                    format!(
                        "[{shown}: lines {offset}–{end} of {total} (truncated at byte budget){clip_note}]\n"
                    )
                }
            } else if offset == 1 && end == total {
                format!("[{shown}: lines 1–{total} of {total} (complete file){clip_note}]\n")
            } else if end < total {
                let next = end + 1;
                format!("[{shown}: lines {offset}–{end} of {total} (next offset={next}){clip_note}]\n")
            } else {
                format!("[{shown}: lines {offset}–{end} of {total} (end of file){clip_note}]\n")
            };

            let outline_footer = if truncated_by_budget && end < total && outline_reserve > 0 {
                let map_budget = outline_reserve.saturating_sub(shown.len() + 96).max(256);
                super::super::outline::heuristic_outline_after(&path, &text, end, map_budget).map(|map| {
                    let next = end + 1;
                    format!(
                        "\n[Remaining outline (lines {next}–{total}) — jump via offset=<line>]:\n{map}"
                    )
                })
            } else {
                None
            };

            let footer_len = outline_footer.as_ref().map_or(0, String::len);
            let mut out = String::with_capacity(header.len() + body.len() + footer_len);
            out.push_str(&header);
            out.push_str(&body);
            if let Some(footer) = outline_footer {
                out.push_str(&footer);
            }
            Ok(out)
        })
        .await
        .map_err(|e| format!("read task failed: {e}"))?
    }

    pub(super) async fn glob(&self, args: &Value, cancel: watch::Receiver<bool>) -> Result<String, String> {
        let pattern = str_arg(args, "pattern")?.to_string();
        let raw_path = args
            .get("path")
            .and_then(Value::as_str)
            .unwrap_or(".")
            .to_string();
        let resolver = Arc::clone(&self.resolver);
        tokio::task::spawn_blocking(move || {
            if *cancel.borrow() {
                return Err("glob cancelled".into());
            }
            let root = resolver.resolve(&raw_path, Access::Read)?;
            std::fs::metadata(&root).map_err(|e| format!("{}: {e}", resolver.show(&root)))?;
            let allowed_roots: Vec<PathBuf> =
                resolver.folders.iter().map(|f| f.path.clone()).collect();
            let mut found: Vec<String> = Vec::new();
            let mut scan_capped = false;
            for wf in walk_files_in_workspace(
                &root,
                Some(&pattern),
                None,
                &allowed_roots,
                Some(&resolver.path_rules),
                Some(cancel.clone()),
            )? {
                if wf.open_path() != wf.display_path.as_path()
                    && resolver.is_hidden(wf.open_path())
                {
                    continue;
                }
                if found.len() >= MAX_GLOB_SCAN {
                    scan_capped = true;
                    break;
                }
                found.push(resolver.show(&wf.display_path));
            }
            if *cancel.borrow() {
                return Err("glob cancelled".into());
            }
            found.sort();
            if found.is_empty() {
                return Ok(format!("No files match {pattern}."));
            }
            let total = found.len();
            found.truncate(MAX_MATCHES);
            let mut out = found.join("\n") + "\n";
            if scan_capped {
                out.push_str(&format!(
                    "(at least {} more; narrow the pattern)\n",
                    total - MAX_MATCHES
                ));
            } else if total > MAX_MATCHES {
                out.push_str(&format!("({} more; narrow the pattern)\n", total - MAX_MATCHES));
            }
            Ok(out)
        })
        .await
        .map_err(|e| format!("glob task failed: {e}"))?
    }

    pub(super) async fn grep(
        &self,
        args: &Value,
        cancel: watch::Receiver<bool>,
    ) -> Result<String, String> {
        let pattern = str_arg(args, "pattern")?.to_string();
        let fixed_strings = args
            .get("fixed_strings")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let case_insensitive = args
            .get("case_insensitive")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let effective_pattern = if fixed_strings {
            regex::escape(&pattern)
        } else {
            pattern.clone()
        };
        let regex = regex::RegexBuilder::new(&effective_pattern)
            .case_insensitive(case_insensitive)
            .build()
            .map_err(|e| {
                format!("bad regular expression: {e} (hint: pass `fixed_strings: true` for literal text search)")
            })?;
        // Whole-buffer SIMD-prefiltered regex (multiline anchors `^`/`$`, `.` excludes `\n`) so
        // non-matching files skip line-by-line regex invocation entirely.
        // Disable when a non-literal pattern uses whole-string anchors (`\A`, `\z`) or inline
        // flag groups (`(?...`, e.g. `(?-m)`) whose semantics differ between whole-file and per-line.
        let prefilter_safe = fixed_strings
            || (!pattern.contains("\\A")
                && !pattern.contains("\\z")
                && !pattern.contains("(?"));
        let file_prefilter = if prefilter_safe {
            regex::RegexBuilder::new(&effective_pattern)
                .case_insensitive(case_insensitive)
                .multi_line(true)
                .crlf(true)
                .build()
                .ok()
        } else {
            None
        };
        let raw_path = args
            .get("path")
            .and_then(Value::as_str)
            .unwrap_or(".")
            .to_string();
        let include = args
            .get("include")
            .and_then(Value::as_str)
            .map(str::to_string);
        let exclude = args
            .get("exclude")
            .and_then(Value::as_str)
            .map(str::to_string);
        let context = args
            .get("context")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            .min(10) as usize;
        let files_only = args
            .get("files_only")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let match_offset = args
            .get("offset")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        let resolver = Arc::clone(&self.resolver);

        tokio::task::spawn_blocking(move || {
            let root = resolver.resolve(&raw_path, Access::Read)?;
            let root_meta = std::fs::symlink_metadata(&root)
                .map_err(|e| format!("{}: {e}", resolver.show(&root)))?;
            if root_meta.file_type().is_symlink() {
                return Err(format!(
                    "{}: refuses to follow symlink outside validated containment.",
                    resolver.show(&root)
                ));
            }
            let mut allowed_roots: Vec<PathBuf> =
                resolver.folders.iter().map(|f| f.path.clone()).collect();
            let mut file_iter: Box<dyn Iterator<Item = WalkedFile>> = if root_meta.is_file() {
                // `root` was already canonicalized and validated by `resolver.resolve` (including
                // read-only offloaded output files and `allowed_read_files`). Never re-canonicalize
                // here so a TOCTOU symlink swap cannot whitelist an external target; `O_NOFOLLOW`
                // in `read_bounded_contained_file_into` enforces non-symlink opening directly.
                if !allowed_roots.iter().any(|r| root.starts_with(r)) {
                    allowed_roots.push(root.clone());
                }
                Box::new(std::iter::once(WalkedFile {
                    display_path: root.clone(),
                    open_path: None,
                }))
            } else {
                Box::new(walk_files_in_workspace(
                    &root,
                    include.as_deref(),
                    exclude.as_deref(),
                    &allowed_roots,
                    Some(&resolver.path_rules),
                    Some(cancel.clone()),
                )?)
            };
            let mut scratch: Vec<u8> = Vec::with_capacity(64 * 1024);

            if files_only {
                let mut matched_files: Vec<(String, usize)> = Vec::new();
                let mut seen_files = 0usize;
                let mut has_more_files = false;
                for wf in &mut file_iter {
                    if *cancel.borrow() {
                        break;
                    }
                    if wf.open_path() != wf.display_path.as_path()
                        && resolver.is_hidden(wf.open_path())
                    {
                        continue;
                    }
                    if !read_bounded_contained_file_into(
                        wf.open_path(),
                        &allowed_roots,
                        MAX_SEARCHED_FILE,
                        &mut scratch,
                    ) {
                        continue;
                    }
                    if scratch[..scratch.len().min(8000)].contains(&0) {
                        continue;
                    }
                    let text = String::from_utf8_lossy(&scratch);
                    if let Some(ref pre) = file_prefilter
                        && !pre.is_match(&text)
                    {
                        continue;
                    }
                    if matched_files.len() >= MAX_MATCHES {
                        if text.lines().any(|line| regex.is_match(line)) {
                            has_more_files = true;
                            break;
                        }
                        continue;
                    }
                    if seen_files < match_offset {
                        if text.lines().any(|line| regex.is_match(line)) {
                            seen_files += 1;
                        }
                        continue;
                    }
                    let count = text
                        .lines()
                        .filter(|line| regex.is_match(line))
                        .count();
                    if count > 0 {
                        seen_files += 1;
                        matched_files.push((resolver.show(&wf.display_path), count));
                    }
                }
                if *cancel.borrow() {
                    return Err("grep cancelled".into());
                }
                if matched_files.is_empty() {
                    return Ok(if match_offset > 0 && seen_files > 0 {
                        format!("No more matches for {pattern} after offset {match_offset} ({seen_files} total matching files).")
                    } else {
                        format!("No matches for {pattern}.")
                    });
                }
                let mut out = String::new();
                for (shown, count) in matched_files {
                    out.push_str(&format!(
                        "{shown} ({count} match{})\n",
                        if count == 1 { "" } else { "es" }
                    ));
                }
                if has_more_files {
                    out.push_str(&format!(
                        "(more matching files; narrow the search or pass offset={})\n",
                        match_offset + MAX_MATCHES
                    ));
                }
                return Ok(out);
            }

            let mut out = String::new();
            let mut seen_matches = 0usize;
            let mut matches = 0usize;
            let mut has_more = false;
            'files: for wf in &mut file_iter {
                if *cancel.borrow() {
                    break;
                }
                if wf.open_path() != wf.display_path.as_path()
                    && resolver.is_hidden(wf.open_path())
                {
                    continue;
                }
                if !read_bounded_contained_file_into(
                    wf.open_path(),
                    &allowed_roots,
                    MAX_SEARCHED_FILE,
                    &mut scratch,
                ) {
                    continue;
                }
                if scratch[..scratch.len().min(8000)].contains(&0) {
                    continue;
                }
                let text = String::from_utf8_lossy(&scratch);
                if let Some(ref pre) = file_prefilter
                    && !pre.is_match(&text)
                {
                    continue;
                }
                if context == 0 {
                    let mut shown: Option<String> = None;
                    for (i, line) in text.lines().enumerate() {
                        if regex.is_match(line) {
                            if seen_matches < match_offset {
                                seen_matches += 1;
                                continue;
                            }
                            if matches >= DEFAULT_GREP_MATCHES {
                                has_more = true;
                                break 'files;
                            }
                            seen_matches += 1;
                            matches += 1;
                            let s = shown.get_or_insert_with(|| resolver.show(&wf.display_path));
                            out.push_str(&format!(
                                "{s}:{}: {}\n",
                                i + 1,
                                clip_inline(line.trim(), 300)
                            ));
                        }
                    }
                } else {
                    // Single-pass streaming context window using a bounded ring buffer (zero
                    // full-file Vec<&str> allocation and single pass over `text.lines()`).
                    let mut before_buf: std::collections::VecDeque<(usize, &str)> =
                        std::collections::VecDeque::with_capacity(context);
                    let mut last_emitted_line: Option<usize> = None;
                    let mut after_remaining = 0usize;
                    let mut shown: Option<String> = None;
                    let mut hit_limit = false;

                    for (i, line) in text.lines().enumerate() {
                        if !hit_limit && regex.is_match(line) {
                            if seen_matches < match_offset {
                                seen_matches += 1;
                                if before_buf.len() == context {
                                    before_buf.pop_front();
                                }
                                before_buf.push_back((i, line));
                                continue;
                            }
                            if matches >= DEFAULT_GREP_MATCHES {
                                has_more = true;
                                hit_limit = true;
                                if after_remaining > 0 {
                                    let s = shown
                                        .get_or_insert_with(|| resolver.show(&wf.display_path));
                                    out.push_str(&format!(
                                        "{s}:{}- {}\n",
                                        i + 1,
                                        clip_inline(line.trim(), 300)
                                    ));
                                    last_emitted_line = Some(i);
                                    after_remaining -= 1;
                                } else {
                                    break;
                                }
                                continue;
                            }
                            seen_matches += 1;
                            matches += 1;
                            while before_buf
                                .front()
                                .is_some_and(|&(bi, _)| last_emitted_line.is_some_and(|le| bi <= le))
                            {
                                before_buf.pop_front();
                            }
                            let first_new = before_buf.front().map_or(i, |&(bi, _)| bi);
                            if let Some(le) = last_emitted_line
                                && first_new > le + 1
                            {
                                out.push_str("--\n");
                            }
                            let s = shown.get_or_insert_with(|| resolver.show(&wf.display_path));
                            while let Some((bi, bline)) = before_buf.pop_front() {
                                out.push_str(&format!(
                                    "{s}:{}- {}\n",
                                    bi + 1,
                                    clip_inline(bline.trim(), 300)
                                ));
                            }
                            out.push_str(&format!(
                                "{s}:{}: {}\n",
                                i + 1,
                                clip_inline(line.trim(), 300)
                            ));
                            last_emitted_line = Some(i);
                            after_remaining = context;
                        } else if after_remaining > 0 {
                            let s = shown.get_or_insert_with(|| resolver.show(&wf.display_path));
                            out.push_str(&format!(
                                "{s}:{}- {}\n",
                                i + 1,
                                clip_inline(line.trim(), 300)
                            ));
                            last_emitted_line = Some(i);
                            after_remaining -= 1;
                        } else if hit_limit {
                            break;
                        } else {
                            if before_buf.len() == context {
                                before_buf.pop_front();
                            }
                            before_buf.push_back((i, line));
                        }
                    }
                    if has_more {
                        break 'files;
                    }
                }
            }
            if *cancel.borrow() {
                return Err("grep cancelled".into());
            }
            if matches == 0 {
                return Ok(if match_offset > 0 && seen_matches > 0 {
                    format!("No more matches for {pattern} after offset {match_offset} ({seen_matches} total matches).")
                } else {
                    format!("No matches for {pattern}.")
                });
            }
            if has_more {
                out.push_str(&format!(
                    "(more matches; narrow the search, pass files_only=true, or offset={})\n",
                    match_offset + DEFAULT_GREP_MATCHES
                ));
            }
            Ok(out)
        })
        .await
        .map_err(|e| format!("grep task failed: {e}"))?
    }
}

fn list_dir(resolver: &PathResolver, dir: &Path, byte_budget: usize) -> Result<String, String> {
    let mut entries: Vec<String> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", resolver.show(dir)))?
        .flatten()
        .filter(|e| {
            if resolver.path_rules.hidden_paths.is_empty() {
                return true;
            }
            let entry_path = e.path();
            let ft = e.file_type().ok();
            if ft.as_ref().is_some_and(|t| t.is_dir()) {
                return !resolver.is_hidden_dir(&entry_path);
            }
            if resolver.is_hidden(&entry_path) {
                return false;
            }
            if ft.as_ref().is_some_and(|t| t.is_symlink())
                && let Ok(real) = std::fs::canonicalize(&entry_path)
            {
                if real.is_dir() {
                    if resolver.is_hidden_dir(&real) {
                        return false;
                    }
                } else if resolver.is_hidden(&real) {
                    return false;
                }
            }
            true
        })
        .map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            if e.file_type().is_ok_and(|t| t.is_dir()) {
                format!("{name}/")
            } else {
                name
            }
        })
        .collect();
    entries.sort();
    let total = entries.len();
    let has_outlineable = entries.iter().any(|entry| {
        entry.ends_with('/') || super::super::outline::supports_outline(Path::new(entry))
    });
    let dir_shown = resolver.show(dir);
    let cap = byte_budget.max(512);
    let mut out = format!("{dir_shown}/ ({total} entries)\n");
    let mut shown_count = 0usize;
    for entry in entries.into_iter().take(MAX_LISTED) {
        let line_len = entry.len() + 1;
        if shown_count > 0 && out.len() + line_len + 48 > cap {
            break;
        }
        out.push_str(&entry);
        out.push('\n');
        shown_count += 1;
    }
    if total > shown_count {
        out.push_str(&format!("({} more not shown)\n", total - shown_count));
    }
    if has_outlineable && out.len() + 120 <= cap {
        out.push_str(&format!(
            "[Tip: use read(path={dir_shown:?}, outline=true) for a recursive module/symbol overview.]\n"
        ));
    }
    Ok(out)
}

fn outline_dir(
    resolver: &PathResolver,
    dir: &Path,
    offset: usize,
    byte_budget: usize,
    cancel: &watch::Receiver<bool>,
) -> Result<String, String> {
    if *cancel.borrow() {
        return Err("outline cancelled".into());
    }
    let allowed_roots: Vec<PathBuf> = resolver.folders.iter().map(|f| f.path.clone()).collect();
    let mut files: Vec<WalkedFile> = walk_files_in_workspace(
        dir,
        None,
        None,
        &allowed_roots,
        Some(&resolver.path_rules),
        Some(cancel.clone()),
    )?
            .filter(|wf| {
                (wf.open_path() == wf.display_path.as_path()
                    || !resolver.is_hidden(wf.open_path()))
                    && super::super::outline::supports_outline(&wf.display_path)
            })
            .take(MAX_GLOB_SCAN)
            .collect();
    if *cancel.borrow() {
        return Err("outline cancelled".into());
    }
    files.sort_by(|a, b| a.display_path.cmp(&b.display_path));
    let total = files.len();
    let dir_shown = resolver.show(dir);
    if total == 0 {
        return Ok(format!(
            "[{dir_shown}/ — 0 outlineable source files]\n{}",
            list_dir(resolver, dir, byte_budget)?
        ));
    }
    let start_idx = offset.saturating_sub(1);
    let rank_eligible = files.len() <= super::super::outline::MAX_RANK_FILES;
    let mut preextracted: Vec<(String, super::super::outline::PreextractedOutlineFile)> = Vec::new();
    if rank_eligible {
        // Stream each readable non-binary source file through a single reusable scratch buffer,
        // extracting only its compact summary and ranking metadata so raw file bytes are never
        // retained across all files simultaneously.
        let mut scratch: Vec<u8> = Vec::with_capacity(64 * 1024);
        for wf in &files {
            if *cancel.borrow() {
                return Err("outline cancelled".into());
            }
            if !read_bounded_contained_file_into(
                wf.open_path(),
                &allowed_roots,
                MAX_READ_FILE,
                &mut scratch,
            ) {
                continue;
            }
            if scratch[..scratch.len().min(8000)].contains(&0) {
                continue;
            }
            let shown = resolver.show(&wf.display_path);
            let text = String::from_utf8_lossy(&scratch);
            let info = super::super::outline::preextract_for_directory_outline(&wf.display_path, &text, 10);
            preextracted.push((shown, info));
        }
        let rank_refs: Vec<&super::super::outline::PreextractedOutlineFile> =
            preextracted.iter().map(|(_, info)| info).collect();
        let (order, _refs) = super::super::outline::rank_preextracted_files(&rank_refs);
        let mut reordered = Vec::with_capacity(preextracted.len());
        let mut slots: Vec<Option<(String, super::super::outline::PreextractedOutlineFile)>> =
            preextracted.into_iter().map(Some).collect();
        for idx in order {
            if let Some(item) = slots[idx].take() {
                reordered.push(item);
            }
        }
        preextracted = reordered;
    }

    let effective_total = if rank_eligible {
        preextracted.len()
    } else {
        total
    };
    if effective_total == 0 {
        return Ok(format!(
            "[{dir_shown}/ — 0 outlineable source files]\n{}",
            list_dir(resolver, dir, byte_budget)?
        ));
    }
    if start_idx >= effective_total {
        return Err(format!(
            "{dir_shown}/ has only {effective_total} outlineable source files"
        ));
    }

    let cap = byte_budget.max(1024);
    let mut out = if start_idx > 0 {
        format!(
            "[{dir_shown}/ — {effective_total} source files (directory outline, starting at file {})]\n",
            start_idx + 1
        )
    } else {
        format!("[{dir_shown}/ — {effective_total} source files (directory outline)]\n")
    };
    let mut shown_files = 0usize;
    if rank_eligible {
        for (idx, (shown, info)) in preextracted.iter().enumerate().skip(start_idx) {
            if *cancel.borrow() {
                return Err("outline cancelled".into());
            }
            let mut entry = format!("{shown} ({}L)\n", info.line_count);
            if let Some(summary) = &info.summary {
                entry.push_str(summary);
            }
            if shown_files > 0 && out.len() + entry.len() + 96 > cap {
                let next = idx + 1;
                let remaining = preextracted.len().saturating_sub(idx);
                out.push_str(&format!(
                    "… ({remaining} more file(s) omitted — call read(path={dir_shown:?}, outline=true, offset={next}) or narrow to a subdirectory)\n"
                ));
                return Ok(out);
            }
            out.push_str(&entry);
            shown_files += 1;
        }
    } else {
        let mut scratch: Vec<u8> = Vec::new();
        for (idx, wf) in files.iter().enumerate().skip(start_idx) {
            if *cancel.borrow() {
                return Err("outline cancelled".into());
            }
            let shown = resolver.show(&wf.display_path);
            if !read_bounded_contained_file_into(
                wf.open_path(),
                &allowed_roots,
                MAX_READ_FILE,
                &mut scratch,
            ) {
                continue;
            }
            if scratch[..scratch.len().min(8000)].contains(&0) {
                continue;
            }
            let text = String::from_utf8_lossy(&scratch);
            let line_count = text.lines().count();
            let mut entry = format!("{shown} ({line_count}L)\n");
            if let Some(summary) =
                super::super::outline::compact_file_summary(&wf.display_path, &text, 10)
            {
                entry.push_str(&summary);
            }
            if shown_files > 0 && out.len() + entry.len() + 96 > cap {
                let next = idx + 1;
                let remaining = total.saturating_sub(idx);
                out.push_str(&format!(
                    "… ({remaining} more file(s) omitted — call read(path={dir_shown:?}, outline=true, offset={next}) or narrow to a subdirectory)\n"
                ));
                return Ok(out);
            }
            out.push_str(&entry);
            shown_files += 1;
        }
    }
    Ok(out)
}

fn split_glob_patterns(raw: &str) -> Vec<&str> {
    // Split top-level commas (outside `{a,b}` brace groups) so models passing `"*.rs,*.toml"`
    // work intuitively without breaking `"*.{ts,tsx}"`.
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (idx, ch) in raw.char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                let p = raw[start..idx].trim();
                if !p.is_empty() {
                    parts.push(p);
                }
                start = idx + 1;
            }
            _ => {}
        }
    }
    let tail = raw[start..].trim();
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts
}

/// Strips leading `./` segments from a glob: gitignore-style override globs are matched against
/// root-relative paths (`src/a.rs`), so `./src/*.rs` would otherwise never match anything.
fn strip_leading_dot_slash(mut pat: &str) -> &str {
    while let Some(rest) = pat.strip_prefix("./") {
        pat = rest.trim_start_matches('/');
    }
    pat
}

struct WalkedFile {
    display_path: PathBuf,
    /// Verified canonical path when `display_path` is a leaf symlink; `None` for regular files
    /// already walked with `follow_links(false)` under a canonical workspace root.
    open_path: Option<PathBuf>,
}

impl WalkedFile {
    fn open_path(&self) -> &Path {
        self.open_path.as_deref().unwrap_or(&self.display_path)
    }
}

fn walk_files_in_workspace(
    root: &Path,
    include: Option<&str>,
    exclude: Option<&str>,
    allowed_roots: &[PathBuf],
    path_rules: Option<&crate::path_rules::PathBoundaryRules>,
    cancel: Option<watch::Receiver<bool>>,
) -> Result<impl Iterator<Item = WalkedFile>, String> {
    let ws_root = allowed_roots.first().cloned().unwrap_or_else(|| root.to_path_buf());
    // Build the include/exclude glob matchers separately instead of passing them to
    // `builder.overrides(...)`: in the `ignore` crate, positive `OverrideBuilder` rules take
    // precedence over `.gitignore` and would otherwise un-ignore `target/`, `node_modules/`, etc.
    let include_matcher = match include.map(str::trim).filter(|s| !s.is_empty()) {
        Some(pattern) => {
            let mut overrides = ignore::overrides::OverrideBuilder::new(root);
            for raw_pat in split_glob_patterns(pattern) {
                let pat = strip_leading_dot_slash(raw_pat);
                if !pat.is_empty() {
                    overrides
                        .add(pat)
                        .map_err(|e| format!("bad pattern {raw_pat}: {e}"))?;
                }
            }
            Some(overrides.build().map_err(|e| e.to_string())?)
        }
        None => None,
    };
    let exclude_matcher = match exclude.map(str::trim).filter(|s| !s.is_empty()) {
        Some(pattern) => {
            let mut overrides = ignore::overrides::OverrideBuilder::new(root);
            for raw_pat in split_glob_patterns(pattern) {
                // Strip accidental leading `!` on exclude patterns so `exclude: "!*.test.ts"`
                // still registers as a positive match inside the exclude matcher.
                let pat = strip_leading_dot_slash(raw_pat.strip_prefix('!').unwrap_or(raw_pat).trim());
                if !pat.is_empty() {
                    overrides
                        .add(pat)
                        .map_err(|e| format!("bad exclude pattern {raw_pat}: {e}"))?;
                }
            }
            Some(overrides.build().map_err(|e| e.to_string())?)
        }
        None => None,
    };
    let root_for_filter = root.to_path_buf();
    let ws_root_for_filter = ws_root.clone();
    let hidden_rules_for_filter = path_rules
        .filter(|r| !r.hidden_paths.is_empty())
        .cloned();
    let allowed_roots_for_filter = allowed_roots.to_vec();
    let mut builder = ignore::WalkBuilder::new(root);
    builder
        .hidden(false)
        .require_git(false)
        .sort_by_file_name(|a, b| a.cmp(b))
        .filter_entry(move |e| {
            if e.depth() == 0 {
                return true;
            }
            if let Some(name) = e.file_name().to_str()
                && matches!(
                    name,
                    ".git" | "node_modules" | "target" | ".venv" | "venv" | "__pycache__" | "DerivedData" | ".build" | ".next"
                )
            {
                return false;
            }
            if let Some(rules) = &hidden_rules_for_filter {
                let is_dir = e.file_type().is_some_and(|ft| ft.is_dir());
                let pruned = if is_dir {
                    rules.is_hidden_dir(e.path(), &allowed_roots_for_filter)
                } else {
                    rules.is_hidden(e.path(), &allowed_roots_for_filter)
                };
                if pruned {
                    return false;
                }
            }
            if let Some(m) = &exclude_matcher {
                let is_dir = e.file_type().is_some_and(|ft| ft.is_dir());
                let path = e.path();
                let rel = path.strip_prefix(&root_for_filter).unwrap_or(path);
                let ws_rel = path.strip_prefix(&ws_root_for_filter).ok();
                if m.matched(rel, is_dir).is_whitelist()
                    || ws_rel
                        .is_some_and(|wr| wr != rel && m.matched(wr, is_dir).is_whitelist())
                {
                    return false;
                }
            }
            true
        });
    let root_owned = root.to_path_buf();
    let allowed = allowed_roots.to_vec();
    let mut visited = 0usize;
    Ok(builder
        .build()
        .flatten()
        .take_while(move |_| {
            visited += 1;
            if visited.is_multiple_of(256)
                && let Some(rx) = &cancel
                && *rx.borrow()
            {
                return false;
            }
            true
        })
        .filter_map(move |e| {
            let ft = e.file_type()?;
            if ft.is_file() {
                return Some(WalkedFile {
                    display_path: e.into_path(),
                    open_path: None,
                });
            }
            if ft.is_symlink() {
                let p = e.into_path();
                if let Ok(canon) = std::fs::canonicalize(&p)
                    && canon.is_file()
                    && allowed.iter().any(|r| canon.starts_with(r))
                {
                    return Some(WalkedFile {
                        display_path: p,
                        open_path: Some(canon),
                    });
                }
            }
            None
        })
        .filter(move |wf| {
            let path = &wf.display_path;
            if let Some(m) = &include_matcher {
                let rel = path.strip_prefix(&root_owned).unwrap_or(path);
                let ws_rel = path.strip_prefix(&ws_root).ok();
                let matches_rel = m.matched(rel, false).is_whitelist();
                let matches_ws =
                    ws_rel.is_some_and(|wr| wr != rel && m.matched(wr, false).is_whitelist());
                if !matches_rel && !matches_ws {
                    return false;
                }
            }
            true
        }))
}

fn is_likely_image_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "png" | "jpg" | "jpeg" | "webp" | "gif"
            )
        })
}
