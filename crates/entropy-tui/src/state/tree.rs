//! Filterable model/provider lists and Pi-style hierarchical `/sessions` tree builder.

use std::collections::{HashMap, HashSet};

use entropy::{ChatSummary, ModelInfo};

use super::ProviderOption;

pub fn filtered_models<'a>(items: &'a [ModelInfo], filter: &str) -> Vec<&'a ModelInfo> {
    let q = filter.trim().to_ascii_lowercase();
    if q.is_empty() {
        return items.iter().collect();
    }
    let mut prefix = Vec::new();
    let mut contains = Vec::new();
    for m in items {
        let lower = m.id.to_ascii_lowercase();
        let label_match = m
            .label
            .as_deref()
            .is_some_and(|l| l.to_ascii_lowercase().contains(&q));
        let status_match = m
            .load_status
            .is_some_and(|s| s.label().contains(&q));
        if lower.starts_with(&q) {
            prefix.push(m);
        } else if lower.contains(&q) || label_match || status_match {
            contains.push(m);
        }
    }
    prefix.extend(contains);
    prefix
}

/// One flattened row in the Pi-style hierarchical `/sessions` tree view.
#[derive(Debug, Clone)]
pub struct SessionTreeRow<'a> {
    pub summary: &'a ChatSummary,
    /// Unicode tree connector prefix (e.g. `""`, `"├─ "`, `"│  └─ "`).
    pub prefix: String,
    pub depth: usize,
    /// True if `summary.parent_id` points to a deleted session.
    pub orphaned_branch: bool,
}

/// Builds a Pi-style hierarchical session tree ordered by most recent branch activity,
/// retaining parent ancestors when a search filter is active.
pub fn build_session_tree<'a>(items: &'a [ChatSummary], filter: &str) -> Vec<SessionTreeRow<'a>> {
    let by_id: HashMap<&str, usize> = items
        .iter()
        .enumerate()
        .map(|(i, s)| (s.id.as_str(), i))
        .collect();

    let mut children: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut roots: Vec<(usize, bool)> = Vec::new();

    for (idx, item) in items.iter().enumerate() {
        if let Some(pid) = item.parent_id.as_deref() {
            if let Some(&p_idx) = by_id.get(pid)
                && p_idx != idx
                && !creates_cycle(items, &by_id, idx, p_idx)
            {
                children.entry(p_idx).or_default().push(idx);
            } else {
                roots.push((idx, true));
            }
        } else {
            roots.push((idx, false));
        }
    }

    // Order each subtree and root list by most recent activity in that subtree.
    let mut max_updated: HashMap<usize, u64> = HashMap::new();
    for idx in 0..items.len() {
        compute_subtree_updated(idx, items, &children, &mut max_updated, &mut HashSet::new());
    }
    for kids in children.values_mut() {
        kids.sort_by_key(|&k| std::cmp::Reverse(*max_updated.get(&k).unwrap_or(&items[k].updated)));
    }
    roots.sort_by_key(|&(r, _)| std::cmp::Reverse(*max_updated.get(&r).unwrap_or(&items[r].updated)));

    // When filtering, retain any node that matches OR has a matching descendant.
    let q = filter.trim().to_ascii_lowercase();
    let visible: Option<HashSet<usize>> = if q.is_empty() {
        None
    } else {
        let mut vis = HashSet::new();
        for &(r, _) in &roots {
            mark_matching_subtree(r, items, &children, &q, &mut vis, &mut HashSet::new());
        }
        Some(vis)
    };

    let mut out = Vec::new();
    let mut visited = HashSet::new();
    for (r_idx, orphaned) in roots {
        if let Some(vis) = &visible
            && !vis.contains(&r_idx)
        {
            continue;
        }
        visit_tree(
            r_idx,
            0,
            String::new(),
            String::new(),
            orphaned,
            items,
            &children,
            visible.as_ref(),
            &mut visited,
            &mut out,
        );
    }
    out
}

fn creates_cycle(
    items: &[ChatSummary],
    by_id: &HashMap<&str, usize>,
    node: usize,
    mut parent: usize,
) -> bool {
    let mut hops = 0usize;
    while hops < items.len() {
        if parent == node {
            return true;
        }
        let Some(next_pid) = items[parent].parent_id.as_deref() else {
            return false;
        };
        let Some(&next_idx) = by_id.get(next_pid) else {
            return false;
        };
        parent = next_idx;
        hops += 1;
    }
    true
}

fn compute_subtree_updated(
    idx: usize,
    items: &[ChatSummary],
    children: &HashMap<usize, Vec<usize>>,
    memo: &mut HashMap<usize, u64>,
    seen: &mut HashSet<usize>,
) -> u64 {
    if let Some(&v) = memo.get(&idx) {
        return v;
    }
    if !seen.insert(idx) {
        return items[idx].updated;
    }
    let mut best = items[idx].updated;
    if let Some(kids) = children.get(&idx) {
        for &k in kids {
            best = best.max(compute_subtree_updated(k, items, children, memo, seen));
        }
    }
    memo.insert(idx, best);
    best
}

fn mark_matching_subtree(
    idx: usize,
    items: &[ChatSummary],
    children: &HashMap<usize, Vec<usize>>,
    q: &str,
    visible: &mut HashSet<usize>,
    seen: &mut HashSet<usize>,
) -> bool {
    if !seen.insert(idx) {
        return visible.contains(&idx);
    }
    let self_matches = items[idx].title.to_ascii_lowercase().contains(q)
        || items[idx].id.to_ascii_lowercase().contains(q);
    let mut any_child = false;
    if let Some(kids) = children.get(&idx) {
        for &k in kids {
            if mark_matching_subtree(k, items, children, q, visible, seen) {
                any_child = true;
            }
        }
    }
    if self_matches || any_child {
        visible.insert(idx);
        true
    } else {
        false
    }
}

#[allow(clippy::too_many_arguments)]
fn visit_tree<'a>(
    idx: usize,
    depth: usize,
    prefix: String,
    child_indent: String,
    orphaned_branch: bool,
    items: &'a [ChatSummary],
    children: &HashMap<usize, Vec<usize>>,
    visible: Option<&HashSet<usize>>,
    visited: &mut HashSet<usize>,
    out: &mut Vec<SessionTreeRow<'a>>,
) {
    if !visited.insert(idx) {
        return;
    }
    out.push(SessionTreeRow {
        summary: &items[idx],
        prefix,
        depth,
        orphaned_branch,
    });
    let Some(raw_kids) = children.get(&idx) else {
        return;
    };
    let kids: Vec<usize> = raw_kids
        .iter()
        .copied()
        .filter(|k| visible.is_none_or(|v| v.contains(k)))
        .collect();
    let total = kids.len();
    for (pos, k) in kids.into_iter().enumerate() {
        let is_last = pos + 1 == total;
        let branch_prefix = format!("{child_indent}{}", if is_last { "└─ " } else { "├─ " });
        let next_indent = format!("{child_indent}{}", if is_last { "   " } else { "│  " });
        visit_tree(
            k,
            depth + 1,
            branch_prefix,
            next_indent,
            false,
            items,
            children,
            visible,
            visited,
            out,
        );
    }
}

pub fn filtered_sessions<'a>(items: &'a [ChatSummary], filter: &str) -> Vec<&'a ChatSummary> {
    build_session_tree(items, filter)
        .into_iter()
        .map(|row| row.summary)
        .collect()
}

pub fn filtered_providers<'a>(
    items: &'a [ProviderOption],
    filter: &str,
) -> Vec<&'a ProviderOption> {
    let q = filter.trim().to_ascii_lowercase();
    if q.is_empty() {
        return items.iter().collect();
    }
    items
        .iter()
        .filter(|p| {
            p.target.to_ascii_lowercase().contains(&q)
                || p.label.to_ascii_lowercase().contains(&q)
                || p.detail.to_ascii_lowercase().contains(&q)
                || p.category.to_ascii_lowercase().contains(&q)
        })
        .collect()
}
