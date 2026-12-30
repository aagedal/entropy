//! Comment- and formatting-preserving edits of `config.toml` files.
//!
//! [`EntropyConfig::edit_file`] loads a config file, lets the caller mutate the typed
//! [`EntropyConfig`], and writes back **only the keys that actually changed** into the original
//! `toml_edit` document (a 3-way merge of `serialize(before)` → `serialize(after)` applied onto the
//! user's file). Comments, blank lines, key order, inline-comment decor, and keys unknown to the
//! current build all survive. If the merged document would not round-trip to exactly `after`
//! (e.g. exotic alias spellings), it falls back to a full pretty re-serialization so the saved
//! config is never semantically wrong.

use std::path::{Path, PathBuf};

use anyhow::Context;
use toml_edit::{DocumentMut, Item, TableLike, Value};

use super::EntropyConfig;

impl EntropyConfig {
    /// Loads `path` (or defaults when missing), applies `mutate`, and atomically saves the result
    /// back to `path` (`0600`) while preserving comments and formatting of untouched keys.
    ///
    /// Refuses to overwrite an existing file that fails to parse, so a malformed hand-edited
    /// config is never clobbered. A symlinked `config.toml` (e.g. into a dotfiles repo) is
    /// resolved first so the real file is updated instead of the link being replaced.
    pub fn edit_file(
        path: &Path,
        mutate: impl FnOnce(&mut Self) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        let resolved = resolve_symlinks(path);
        let path = resolved.as_path();
        let raw = match std::fs::read_to_string(path) {
            Ok(raw) => Some(raw),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
            Err(err) => {
                return Err(err).with_context(|| format!("reading {}", path.display()));
            }
        };
        let before: Self = match raw.as_deref() {
            Some(raw) => {
                toml::from_str(raw).with_context(|| format!("parsing {}", path.display()))?
            }
            None => Self::default(),
        };
        let mut after = before.clone();
        mutate(&mut after)?;
        let content = match raw.as_deref() {
            Some(raw) => render_preserving(raw, &before, &after)?,
            None => toml::to_string_pretty(&after).context("serializing config.toml")?,
        };
        crate::fs_util::atomic_write_private(path, content.as_bytes())
            .with_context(|| format!("saving {}", path.display()))
    }
}

/// Follows `path` through any chain of symlinks to the file that should actually be written
/// (works for dangling links too, so the link target gets created). Returns `path` unchanged
/// when it is not a symlink or the chain can't be resolved.
fn resolve_symlinks(path: &Path) -> PathBuf {
    let mut cur = path.to_path_buf();
    // Bounded like the OS' own ELOOP limit so a symlink cycle can't spin forever.
    for _ in 0..40 {
        match std::fs::symlink_metadata(&cur) {
            Ok(meta) if meta.file_type().is_symlink() => match std::fs::read_link(&cur) {
                Ok(target) => {
                    cur = match cur.parent() {
                        Some(parent) if target.is_relative() => parent.join(target),
                        _ => target,
                    };
                }
                Err(_) => return path.to_path_buf(),
            },
            _ => return cur,
        }
    }
    path.to_path_buf()
}

/// Renders `after` by applying the `before` → `after` diff onto the original `raw` TOML document,
/// preserving comments and formatting for every key that did not change.
pub(crate) fn render_preserving(
    raw: &str,
    before: &EntropyConfig,
    after: &EntropyConfig,
) -> anyhow::Result<String> {
    let mut doc: DocumentMut = raw.parse().context("parsing config.toml for editing")?;
    let base: DocumentMut = toml::to_string(before)
        .context("serializing config.toml")?
        .parse()
        .context("re-parsing serialized config")?;
    let next: DocumentMut = toml::to_string(after)
        .context("serializing config.toml")?
        .parse()
        .context("re-parsing serialized config")?;
    let was_empty = doc.as_table().is_empty();
    let insert_pos = max_table_position(doc.as_table()).saturating_add(1);
    let mut orphans = Vec::new();
    merge_table(
        doc.as_table_mut(),
        base.as_table(),
        next.as_table(),
        insert_pos,
        true,
        None,
        &mut orphans,
    );
    // Prepending reverses order, so attach the last orphan first.
    for (after, comment) in orphans.into_iter().rev() {
        if !attach_to_next_table_header(doc.as_table_mut(), &comment, after) {
            let trailing = doc.trailing().as_str().unwrap_or_default().to_string();
            doc.set_trailing(format!("{comment}{trailing}"));
        }
    }
    // A comments-only file (e.g. the `/config edit` template) keeps its comments on top
    // instead of trailing below the first inserted keys.
    if was_empty && !doc.as_table().is_empty() {
        let mut header = doc.trailing().as_str().unwrap_or_default().to_string();
        if !header.trim().is_empty() {
            if !header.ends_with('\n') {
                header.push('\n');
            }
            doc.decor_mut().set_prefix(header);
            doc.set_trailing("");
        }
    }
    let out = doc.to_string();

    // Never write a file that doesn't mean exactly `after` (alias spellings, duplicate keys…).
    let verified = toml::from_str::<EntropyConfig>(&out)
        .ok()
        .is_some_and(|reparsed| {
            matches!(
                (toml::Value::try_from(&reparsed), toml::Value::try_from(after)),
                (Ok(a), Ok(b)) if a == b
            )
        });
    if verified {
        Ok(out)
    } else {
        tracing::warn!("comment-preserving config merge did not round-trip; rewriting config.toml");
        toml::to_string_pretty(after).context("serializing config.toml")
    }
}

/// Applies `base` → `next` key changes onto `doc` (additions, removals, and value changes only).
///
/// Comment text detached from removed keys that had no following key-value in the same table to
/// move to is pushed onto `orphans` together with the owning table's position (`None` for the
/// root and header-less tables); the root caller re-attaches it above the next table header.
fn merge_table(
    doc: &mut dyn TableLike,
    base: &dyn TableLike,
    next: &dyn TableLike,
    insert_pos: usize,
    is_root: bool,
    position: Option<usize>,
    orphans: &mut Vec<(Option<usize>, String)>,
) {
    for (key, next_item) in next.iter() {
        if base
            .get(key)
            .is_some_and(|base_item| items_equal(base_item, next_item))
        {
            continue;
        }
        let base_table = base.get(key).and_then(Item::as_table_like);
        match (doc.get_mut(key), base_table, next_item.as_table_like()) {
            (Some(doc_item), Some(base_t), Some(next_t)) if doc_item.is_table_like() => {
                // Header-less tables (dotted keys, implicit parents) inherit the enclosing
                // table's position: their key-values render inside that table's body.
                let child_pos = doc_item
                    .as_table()
                    .filter(|t| !t.is_implicit() && !t.is_dotted())
                    .and_then(toml_edit::Table::position)
                    .or(position);
                if let Some(doc_t) = doc_item.as_table_like_mut() {
                    merge_table(doc_t, base_t, next_t, insert_pos, false, child_pos, orphans);
                }
            }
            (Some(doc_item), _, _) if doc_item.is_value() && next_item.is_value() => {
                if let (Some(dv), Some(nv)) = (doc_item.as_value_mut(), next_item.as_value()) {
                    let decor = dv.decor().clone();
                    *dv = nv.clone();
                    *dv.decor_mut() = decor;
                }
            }
            _ => {
                let mut item = next_item.clone();
                reposition(&mut item, insert_pos);
                doc.insert(key, item);
            }
        }
    }

    let removed: Vec<String> = base
        .iter()
        .filter(|(k, _)| !next.contains_key(k))
        .map(|(k, _)| k.to_string())
        .collect();
    for key in removed {
        let Some(item) = doc.get(&key) else {
            continue;
        };
        // Comments above a removed key-value: lines directly attached to it go with it, while
        // anything separated by a blank line (section headers, notes) moves to the next key.
        // The first key of the document keeps all of its comments (likely a file header).
        if item.is_value() {
            let is_first = is_root && doc.iter().next().is_some_and(|(k, _)| k == key);
            let prefix = doc
                .key(&key)
                .and_then(|k| k.leaf_decor().prefix())
                .and_then(|p| p.as_str())
                .unwrap_or_default()
                .to_string();
            let detached = if is_first {
                prefix
            } else {
                match prefix.trim_end_matches([' ', '\t']).rfind("\n\n") {
                    Some(idx) => prefix[..idx + 2].to_string(),
                    None if prefix.starts_with('\n') => "\n".to_string(),
                    None => String::new(),
                }
            };
            if !detached.trim().is_empty() || is_first {
                let next_value_key = doc
                    .iter()
                    .skip_while(|(k, _)| *k != key)
                    .skip(1)
                    .find(|(_, it)| it.is_value())
                    .map(|(k, _)| k.to_string());
                match next_value_key {
                    Some(next_key) => {
                        if let Some(mut next_k) = doc.key_mut(&next_key) {
                            let decor = next_k.leaf_decor_mut();
                            let existing = decor
                                .prefix()
                                .and_then(|p| p.as_str())
                                .unwrap_or_default()
                                .to_string();
                            let joined = if is_first {
                                format!("{detached}{}", existing.trim_start_matches('\n'))
                            } else {
                                format!("{detached}{existing}")
                            };
                            decor.set_prefix(joined);
                        }
                    }
                    None if !detached.trim().is_empty() => orphans.push((position, detached)),
                    None => {}
                }
            }
        }
        doc.remove(&key);
    }
}

/// Prepends `comment` to the header of the first rendered (sub)table in `root` positioned after
/// `after` (any table when `None`). Returns `false` when there is no such table.
fn attach_to_next_table_header(
    root: &mut toml_edit::Table,
    comment: &str,
    after: Option<usize>,
) -> bool {
    fn first_rendered(
        table: &toml_edit::Table,
        after: Option<usize>,
        path: &mut Vec<String>,
        best: &mut Option<(usize, Vec<String>)>,
    ) {
        for (key, item) in table.iter() {
            if let Item::Table(t) = item {
                path.push(key.to_string());
                let rendered = !t.is_implicit() || t.iter().any(|(_, i)| i.is_value());
                if rendered && !t.is_dotted() {
                    let pos = t.position().unwrap_or(usize::MAX);
                    if after.is_none_or(|a| pos > a)
                        && best.as_ref().is_none_or(|(b, _)| pos < *b)
                    {
                        *best = Some((pos, path.clone()));
                    }
                }
                first_rendered(t, after, path, best);
                path.pop();
            }
        }
    }
    let mut best = None;
    first_rendered(root, after, &mut Vec::new(), &mut best);
    let Some((_, path)) = best else {
        return false;
    };
    let mut cur = root;
    for key in &path {
        let Some(t) = cur.get_mut(key).and_then(Item::as_table_mut) else {
            return false;
        };
        cur = t;
    }
    let existing = cur
        .decor()
        .prefix()
        .and_then(|p| p.as_str())
        .unwrap_or_default()
        .to_string();
    // Don't stack the comment's trailing blank line on top of the header's own one.
    let existing = match existing.strip_prefix('\n') {
        Some(rest) if comment.ends_with("\n\n") => rest,
        _ => existing.as_str(),
    };
    cur.decor_mut().set_prefix(format!("{comment}{existing}"));
    true
}

/// Moves freshly inserted (sub)tables to the end of the document so they never interleave with
/// existing tables (all share `pos`, so the stable sort keeps their natural nesting order).
fn reposition(item: &mut Item, pos: usize) {
    match item {
        Item::Table(t) => {
            t.set_position(pos);
            for (_, child) in t.iter_mut() {
                reposition(child, pos);
            }
        }
        Item::ArrayOfTables(arr) => {
            for t in arr.iter_mut() {
                t.set_position(pos);
                for (_, child) in t.iter_mut() {
                    reposition(child, pos);
                }
            }
        }
        _ => {}
    }
}

fn max_table_position(table: &toml_edit::Table) -> usize {
    let mut max = table.position().unwrap_or(0);
    for (_, item) in table.iter() {
        match item {
            Item::Table(t) => max = max.max(max_table_position(t)),
            Item::ArrayOfTables(arr) => {
                for t in arr.iter() {
                    max = max.max(max_table_position(t));
                }
            }
            _ => {}
        }
    }
    max
}

fn items_equal(a: &Item, b: &Item) -> bool {
    match (a, b) {
        (Item::None, Item::None) => true,
        (Item::Value(va), Item::Value(vb)) => values_equal(va, vb),
        (Item::ArrayOfTables(x), Item::ArrayOfTables(y)) => {
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(tx, ty)| tables_equal(tx, ty))
        }
        _ => match (a.as_table_like(), b.as_table_like()) {
            (Some(ta), Some(tb)) => tables_equal(ta, tb),
            _ => false,
        },
    }
}

fn tables_equal(a: &dyn TableLike, b: &dyn TableLike) -> bool {
    a.len() == b.len()
        && a.iter()
            .all(|(k, ia)| b.get(k).is_some_and(|ib| items_equal(ia, ib)))
}

fn values_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(vx, vy)| values_equal(vx, vy))
        }
        (Value::InlineTable(x), Value::InlineTable(y)) => tables_equal(x, y),
        _ => {
            let mut ca = a.clone();
            let mut cb = b.clone();
            ca.decor_mut().clear();
            cb.decor_mut().clear();
            ca.to_string() == cb.to_string()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn edit(raw: &str, mutate: impl FnOnce(&mut EntropyConfig)) -> String {
        let before: EntropyConfig = toml::from_str(raw).unwrap();
        let mut after = before.clone();
        mutate(&mut after);
        render_preserving(raw, &before, &after).unwrap()
    }

    #[test]
    fn preserves_comments_and_unrelated_keys_when_changing_a_value() {
        let raw = "# My Entropy config\n\n# approvals policy\napprovals = \"commands\" # keep asking\n\n# UI\nvim_composer = false\n\n[profiles.local]\n# local box\nprovider = \"ollama\"\nmodel = \"qwen3\"\n";
        let out = edit(raw, |c| c.vim_composer = Some(true));
        assert_eq!(
            out,
            raw.replace("vim_composer = false", "vim_composer = true")
        );
    }

    #[test]
    fn preserves_inline_comment_decor_on_changed_value() {
        let raw = "approvals = \"commands\"   # trailing note\n";
        let out = edit(raw, |c| c.approvals = Some("never".into()));
        assert_eq!(out, "approvals = \"never\"   # trailing note\n");
    }

    #[test]
    fn inserts_new_top_level_key_before_tables_and_removes_unset_keys() {
        let raw = "# header\ntheme = \"nord\"\n\n[profiles.local]\nprovider = \"ollama\"\n";
        let out = edit(raw, |c| {
            c.theme = None;
            c.max_conversation_width = Some(100);
        });
        assert!(out.starts_with("# header\n"), "{out}");
        assert!(!out.contains("theme"), "{out}");
        let width_at = out.find("max_conversation_width = 100").expect("inserted");
        let table_at = out.find("[profiles.local]").unwrap();
        assert!(
            width_at < table_at,
            "top-level key must stay above tables:\n{out}"
        );
        let reparsed: EntropyConfig = toml::from_str(&out).unwrap();
        assert_eq!(reparsed.max_conversation_width, Some(100));
    }

    #[test]
    fn creates_new_nested_table_at_end_and_edits_existing_nested_value() {
        let raw = "[profiles.local]\nprovider = \"ollama\" # box\n\n[subagent]\nmax_steps = 4\n";
        let out = edit(raw, |c| {
            c.web_search.enabled = Some(true);
            c.subagent.max_steps = Some(8);
        });
        assert!(out.contains("provider = \"ollama\" # box"), "{out}");
        assert!(out.contains("max_steps = 8"), "{out}");
        let ws_at = out.find("[web_search]").expect("new table");
        assert!(ws_at > out.find("[subagent]").unwrap(), "{out}");
        let reparsed: EntropyConfig = toml::from_str(&out).unwrap();
        assert_eq!(reparsed.web_search.enabled, Some(true));
        assert_eq!(reparsed.subagent.max_steps, Some(8));
    }

    #[test]
    fn keeps_unknown_keys_untouched() {
        let raw = "\"$schema\" = \"https://example.com/schema.json\"\nfuture_key = 1\nshow_thinking = false\n";
        let out = edit(raw, |c| c.show_thinking = Some(true));
        assert!(out.contains("future_key = 1"), "{out}");
        assert!(out.contains("$schema"), "{out}");
        assert!(out.contains("show_thinking = true"), "{out}");
    }

    #[test]
    fn edit_file_refuses_malformed_toml_and_creates_missing_file() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-edit-file-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");
        EntropyConfig::edit_file(&path, |c| {
            c.vim_composer = Some(true);
            Ok(())
        })
        .unwrap();
        assert_eq!(
            EntropyConfig::load_file(&path).unwrap().vim_composer,
            Some(true)
        );

        std::fs::write(&path, "approvals = [unterminated\n").unwrap();
        let err = EntropyConfig::edit_file(&path, |c| {
            c.vim_composer = Some(false);
            Ok(())
        });
        assert!(err.is_err());
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "approvals = [unterminated\n",
            "malformed config must never be clobbered"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn edit_file_writes_through_symlinked_config() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-edit-symlink-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let dotfiles = dir.join("dotfiles");
        let config_dir = dir.join("config");
        std::fs::create_dir_all(&dotfiles).unwrap();
        std::fs::create_dir_all(&config_dir).unwrap();
        let real = dotfiles.join("entropy.toml");
        std::fs::write(&real, "# mine\nvim_composer = false\n").unwrap();
        let link = config_dir.join("config.toml");
        std::os::unix::fs::symlink("../dotfiles/entropy.toml", &link).unwrap();

        EntropyConfig::edit_file(&link, |c| {
            c.vim_composer = Some(true);
            Ok(())
        })
        .unwrap();
        assert!(
            std::fs::symlink_metadata(&link)
                .unwrap()
                .file_type()
                .is_symlink(),
            "symlink must survive the edit"
        );
        assert_eq!(
            std::fs::read_to_string(&real).unwrap(),
            "# mine\nvim_composer = true\n"
        );

        // A dangling link creates its target instead of replacing the link.
        let dangling = config_dir.join("dangling.toml");
        std::os::unix::fs::symlink(dotfiles.join("new.toml"), &dangling).unwrap();
        EntropyConfig::edit_file(&dangling, |c| {
            c.vim_composer = Some(true);
            Ok(())
        })
        .unwrap();
        assert!(
            std::fs::symlink_metadata(&dangling)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(
            EntropyConfig::load_file(&dotfiles.join("new.toml"))
                .unwrap()
                .vim_composer,
            Some(true)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn removing_a_key_drops_its_attached_comment_but_keeps_section_comments() {
        let raw = "theme = \"nord\"\n\n# ── UI section ──\n\n# ask before commands\napprovals = \"commands\"\nvim_composer = true\n";
        let out = edit(raw, |c| c.approvals = None);
        assert_eq!(
            out,
            "theme = \"nord\"\n\n# ── UI section ──\n\nvim_composer = true\n"
        );
    }

    #[test]
    fn removing_last_top_level_key_moves_section_comment_above_first_table() {
        let raw =
            "# Entropy config\nvim_composer = true\n\n[profiles.local]\nprovider = \"ollama\"\n";
        let out = edit(raw, |c| c.vim_composer = None);
        assert!(out.starts_with("# Entropy config\n"), "{out}");
        assert!(
            out.contains("[profiles.local]\nprovider = \"ollama\""),
            "{out}"
        );
        assert!(!out.contains("vim_composer"), "{out}");
    }

    #[test]
    fn removing_last_key_of_sub_table_keeps_its_section_comment() {
        let raw = "[subagent]\nmax_steps = 4\n\n# ── model notes ──\n\nmodel = \"x\"\n\n[web_search]\nenabled = true\n";
        let out = edit(raw, |c| c.subagent.model = None);
        assert_eq!(
            out,
            "[subagent]\nmax_steps = 4\n\n# ── model notes ──\n\n[web_search]\nenabled = true\n"
        );

        // Last table in the file: the comment trails the document.
        let raw = "theme = \"nord\"\n\n[subagent]\nmax_steps = 4\n\n# ── model notes ──\n\nmodel = \"x\"\n";
        let out = edit(raw, |c| c.subagent.model = None);
        assert_eq!(
            out,
            "theme = \"nord\"\n\n[subagent]\nmax_steps = 4\n\n# ── model notes ──\n\n"
        );
    }

    #[test]
    fn comments_only_file_keeps_comments_above_new_keys() {
        let raw = "# Entropy global configuration\n# approvals = \"commands\"\n";
        let out = edit(raw, |c| c.vim_composer = Some(true));
        assert_eq!(out, format!("{raw}vim_composer = true\n"));
    }
}
