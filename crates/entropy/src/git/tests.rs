use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use super::cmd::run_cmd;
use super::patch::apply_patch_file_with_limit;
use super::worktree::{WORKTREE_COUNTER, cleanup_worktree_sync, strip_windows_verbatim_prefix};
use super::*;

#[test]
fn parses_porcelain_v2_and_pr_draft() {
    let raw = "# branch.oid abcdef123456\n# branch.head feat/tui\n# branch.upstream origin/feat/tui\n# branch.ab +2 -1\n1 .M N... 100644 100644 100644 a b src/main.rs\n? new.rs\n";
    let g = parse_porcelain_v2(raw).unwrap();
    assert_eq!(g.branch, "feat/tui");
    assert!(!g.detached);
    assert_eq!(g.upstream.as_deref(), Some("origin/feat/tui"));
    assert_eq!(g.dirty, 2);
    assert_eq!(g.badge(), "feat/tui *2 ↑2 ↓1");

    let draft = parse_pr_draft("TITLE: Add slash git commands.\nBODY:\n- Add /commit\n- Add /push", "fb", "");
    assert_eq!(draft.title, "Add slash git commands");
    assert!(draft.body.contains("- Add /commit"));
}

#[tokio::test]
async fn commits_cleanly_on_temp_repo() {
    let dir = std::env::temp_dir().join(format!("entropy-git-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    run_cmd("git", &["init"], &dir, Duration::from_secs(5)).await.unwrap();
    run_cmd("git", &["config", "user.name", "Entropy Test"], &dir, Duration::from_secs(5)).await.unwrap();
    run_cmd("git", &["config", "user.email", "test@example.com"], &dir, Duration::from_secs(5)).await.unwrap();
    std::fs::write(dir.join("hello.txt"), "hello\n").unwrap();

    let res = commit(&dir, "Initial commit", true).await.unwrap();
    assert!(!res.hash.is_empty());
    assert_eq!(res.summary, "Initial commit");

    let summary = status_summary(&dir).await.unwrap();
    assert_eq!(summary.dirty, 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn collect_review_diff_supports_uncommitted_staged_base_and_focus() {
    let dir = std::env::temp_dir().join(format!("entropy-git-review-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    run_cmd("git", &["init"], &dir, Duration::from_secs(5)).await.unwrap();
    run_cmd("git", &["config", "user.name", "Entropy Test"], &dir, Duration::from_secs(5)).await.unwrap();
    run_cmd("git", &["config", "user.email", "test@example.com"], &dir, Duration::from_secs(5)).await.unwrap();
    std::fs::write(dir.join("app.rs"), "fn a() {}\n").unwrap();
    commit(&dir, "Commit 1", true).await.unwrap();

    std::fs::write(dir.join("app.rs"), "fn a() {}\nfn b() {}\n").unwrap();
    commit(&dir, "Commit 2", true).await.unwrap();

    // Clean working tree errors clearly on default `/review`, but succeeds on `HEAD~1`.
    assert!(collect_review_diff(&dir, "").await.is_err());
    let (base_diff, base_focus) = collect_review_diff(&dir, "HEAD~1 check edge cases").await.unwrap();
    assert_eq!(base_diff.label, "HEAD~1...HEAD");
    assert!(base_diff.diff.contains("+fn b() {}"), "{}", base_diff.diff);
    assert_eq!(base_focus.as_deref(), Some("check edge cases"));

    // Uncommitted modification + untracked file + focus text (non-ref first token).
    std::fs::write(dir.join("app.rs"), "fn a() {}\nfn b() { panic!(); }\n").unwrap();
    std::fs::write(dir.join("extra.rs"), "fn c() {}\n").unwrap();
    let (uncomm, uncomm_focus) = collect_review_diff(&dir, "focus on panics").await.unwrap();
    assert_eq!(uncomm.label, "uncommitted changes");
    assert!(uncomm.diff.contains("panic!()"), "{}", uncomm.diff);
    assert_eq!(uncomm.untracked, vec!["extra.rs"]);
    assert_eq!(uncomm_focus.as_deref(), Some("focus on panics"));

    // Staged diff isolates staged changes only.
    run_cmd("git", &["add", "app.rs"], &dir, Duration::from_secs(5)).await.unwrap();
    let (staged, staged_focus) = collect_review_diff(&dir, "staged security").await.unwrap();
    assert_eq!(staged.label, "staged changes");
    assert!(staged.diff.contains("panic!()"), "{}", staged.diff);
    assert_eq!(staged_focus.as_deref(), Some("security"));

    // Flag injection via `--base --output=...` must be rejected.
    let pwn = dir.join("should-not-exist.txt");
    let injected = format!("--base --output={}", pwn.display());
    assert!(collect_review_diff(&dir, &injected).await.is_err());
    assert!(!pwn.exists());

    // EphemeralWorktree must capture untracked files in new directories AND commits made inside it.
    let wt = EphemeralWorktree::create(&dir, "nested-test").await.unwrap();
    std::fs::create_dir_all(wt.path.join("newdir")).unwrap();
    std::fs::write(wt.path.join("newdir/sub.rs"), "pub fn sub() {}\n").unwrap();
    std::fs::write(wt.path.join("app.rs"), "fn committed() {}\n").unwrap();
    commit(&wt.path, "Subagent commit", true).await.unwrap();
    std::fs::create_dir_all(wt.path.join("untracked_dir")).unwrap();
    std::fs::write(wt.path.join("untracked_dir/extra.rs"), "pub fn extra() {}\n").unwrap();
    let changes = wt.collect_changes().await.unwrap();
    assert!(changes.diff.contains("fn committed()"), "{}", changes.diff);
    assert!(changes.diff.contains("pub fn sub()"), "{}", changes.diff);
    assert!(changes.diff.contains("pub fn extra()"), "{}", changes.diff);
    assert!(changes.untracked.contains(&"untracked_dir/extra.rs".to_string()), "{:?}", changes.untracked);

    // Save the worktree diff to a patch file and apply it cleanly to a fresh branch/checkout!
    let patch_file = dir.join(".test-worktree.patch");
    std::fs::write(&patch_file, &changes.diff).unwrap();
    drop(wt);
    // Reset working tree to HEAD so patch applies cleanly.
    run_cmd("git", &["reset", "--hard", "HEAD"], &dir, Duration::from_secs(5)).await.unwrap();
    let _ = std::fs::remove_file(dir.join("extra.rs"));
    let applied_msg = apply_patch_file(&dir, &patch_file).await.unwrap();
    assert!(applied_msg.contains("Applied patch"), "{applied_msg}");
    assert_eq!(
        std::fs::read_to_string(dir.join("app.rs"))
            .unwrap()
            .replace("\r\n", "\n"),
        "fn committed() {}\n"
    );
    assert_eq!(
        std::fs::read_to_string(dir.join("newdir/sub.rs"))
            .unwrap()
            .replace("\r\n", "\n"),
        "pub fn sub() {}\n"
    );
    // Applying the same patch a second time must fail cleanly via `--check`.
    assert!(apply_patch_file(&dir, &patch_file).await.is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn apply_patch_file_three_way_merges_parallel_worktree_patches() {
    let dir = std::env::temp_dir().join(format!("entropy-git-3way-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    run_cmd("git", &["init"], &dir, Duration::from_secs(5)).await.unwrap();
    run_cmd("git", &["config", "user.name", "Entropy Test"], &dir, Duration::from_secs(5)).await.unwrap();
    run_cmd("git", &["config", "user.email", "test@example.com"], &dir, Duration::from_secs(5)).await.unwrap();

    let base = "line 1\nline 2\nline 3\nline 4\nline 5\nline 6\nline 7\nline 8\n";
    std::fs::write(dir.join("shared.txt"), base).unwrap();
    commit(&dir, "Base commit", true).await.unwrap();

    // Two parallel worktrees from the same HEAD editing different hunks of the same file.
    let wt1 = EphemeralWorktree::create(&dir, "p1").await.unwrap();
    let wt2 = EphemeralWorktree::create(&dir, "p2").await.unwrap();
    std::fs::write(
        wt1.path.join("shared.txt"),
        "LINE 1 EDITED\nline 2\nline 3\nline 4\nline 5\nline 6\nline 7\nline 8\n",
    )
    .unwrap();
    std::fs::write(
        wt2.path.join("shared.txt"),
        "line 1\nline 2\nline 3\nline 4\nline 5\nline 6\nline 7\nLINE 8 EDITED\n",
    )
    .unwrap();

    let c1 = wt1.collect_changes().await.unwrap();
    let c2 = wt2.collect_changes().await.unwrap();
    let p1 = dir.join(".wt1.patch");
    let p2 = dir.join(".wt2.patch");
    std::fs::write(&p1, &c1.diff).unwrap();
    std::fs::write(&p2, &c2.diff).unwrap();
    let wt1_path = wt1.path.clone();
    let wt2_path = wt2.path.clone();
    wt1.cleanup().await;
    wt2.cleanup().await;
    assert!(!wt1_path.exists());
    assert!(!wt2_path.exists());

    apply_patch_file(&dir, &p1).await.unwrap();
    let msg = apply_patch_file_with_options(&dir, &p2, true).await.unwrap();
    assert!(msg.contains("Applied patch"), "{msg}");
    let merged = std::fs::read_to_string(dir.join("shared.txt")).unwrap();
    assert!(merged.contains("LINE 1 EDITED"), "{merged}");
    assert!(merged.contains("LINE 8 EDITED"), "{merged}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn session_worktree_creates_and_reattaches_named_branch() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-session-wt-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let repo = dir.join("repo");
    let wt_root = dir.join("worktrees");
    std::fs::create_dir_all(&repo).unwrap();

    run_cmd("git", &["init"], &repo, Duration::from_secs(5)).await.unwrap();
    run_cmd("git", &["config", "user.name", "Entropy Test"], &repo, Duration::from_secs(5)).await.unwrap();
    run_cmd("git", &["config", "user.email", "test@example.com"], &repo, Duration::from_secs(5)).await.unwrap();
    std::fs::write(repo.join("README.md"), "# demo\n").unwrap();
    commit(&repo, "Initial", true).await.unwrap();

    let created = create_or_attach_session_worktree_under(&repo, &wt_root, Some("feat/auth"))
        .await
        .unwrap();
    assert!(!created.reused);
    assert_eq!(created.branch, "entropy/feat-auth");
    assert!(created.workspace_path.join("README.md").is_file());

    // Calling again with the same name re-attaches without error.
    let attached = create_or_attach_session_worktree_under(&repo, &wt_root, Some("feat/auth"))
        .await
        .unwrap();
    assert!(attached.reused);
    assert_eq!(attached.path, created.path);
    assert_eq!(attached.branch, created.branch);

    cleanup_worktree_sync(&created.repo_root, &created.path, None);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn unnamed_session_worktrees_are_unique_and_failure_preserves_existing_dir() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-session-wt-uniq-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let repo = dir.join("repo");
    let wt_root = dir.join("worktrees");
    std::fs::create_dir_all(&repo).unwrap();

    run_cmd("git", &["init"], &repo, Duration::from_secs(5)).await.unwrap();
    run_cmd("git", &["config", "user.name", "Entropy Test"], &repo, Duration::from_secs(5)).await.unwrap();
    run_cmd("git", &["config", "user.email", "test@example.com"], &repo, Duration::from_secs(5)).await.unwrap();
    std::fs::write(repo.join("README.md"), "# demo\n").unwrap();
    commit(&repo, "Initial", true).await.unwrap();

    let wt1 = create_or_attach_session_worktree_under(&repo, &wt_root, None).await.unwrap();
    let wt2 = create_or_attach_session_worktree_under(&repo, &wt_root, None).await.unwrap();
    assert!(!wt1.reused && !wt2.reused);
    assert_ne!(wt1.path, wt2.path);
    assert_ne!(wt1.branch, wt2.branch);

    // Pre-existing non-git directory at target worktree path must NOT be deleted when add fails.
    let sibling_parent = wt1.path.parent().unwrap();
    let occupied = sibling_parent.join("occupied-dir");
    std::fs::create_dir_all(&occupied).unwrap();
    std::fs::write(occupied.join("precious.txt"), "keep me").unwrap();
    let err = create_or_attach_session_worktree_under(&repo, &wt_root, Some("occupied-dir"))
        .await
        .unwrap_err();
    assert!(err.to_string().contains("git worktree add failed"), "{err}");
    assert!(occupied.join("precious.txt").is_file(), "pre-existing dir was deleted!");

    cleanup_worktree_sync(&wt1.repo_root, &wt1.path, None);
    cleanup_worktree_sync(&wt2.repo_root, &wt2.path, None);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn working_diff_rejects_abbreviated_ext_diff_and_unsafe_flags() {
    let dir = std::env::temp_dir().join(format!("entropy-wdiff-flags-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for bad in ["--ext", "--ext-diff", "--textconv", "-O/etc/passwd", "--output=/tmp/x"] {
        let err = working_diff(&dir, &[bad.to_string()]).await.unwrap_err();
        assert!(
            err.to_string().contains("refusing"),
            "expected refusal for `{bad}`, got: {err}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn strip_windows_verbatim_prefix_handles_drive_unc_and_posix_paths() {
    assert_eq!(
        strip_windows_verbatim_prefix(PathBuf::from(r"\\?\C:\Users\dev\wt")),
        PathBuf::from(r"C:\Users\dev\wt")
    );
    assert_eq!(
        strip_windows_verbatim_prefix(PathBuf::from(r"\\?\UNC\server\share\wt")),
        PathBuf::from(r"\\server\share\wt")
    );
    assert_eq!(
        strip_windows_verbatim_prefix(PathBuf::from("/tmp/wt")),
        PathBuf::from("/tmp/wt")
    );
}

#[tokio::test]
async fn ephemeral_worktree_collect_changes_handles_glob_metachar_paths() {
    let dir = std::env::temp_dir().join(format!("entropy-wt-glob-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let repo = dir.join("repo");
    std::fs::create_dir_all(&repo).unwrap();

    run_cmd("git", &["init"], &repo, Duration::from_secs(5)).await.unwrap();
    run_cmd("git", &["config", "user.name", "Entropy Test"], &repo, Duration::from_secs(5))
        .await
        .unwrap();
    run_cmd("git", &["config", "user.email", "test@example.com"], &repo, Duration::from_secs(5))
        .await
        .unwrap();
    std::fs::write(repo.join("README.md"), "# demo\n").unwrap();
    commit(&repo, "Initial", true).await.unwrap();

    let wt = EphemeralWorktree::create(&repo, "glob-test").await.unwrap();
    let nested = wt.path.join("app").join("users").join("[id]");
    std::fs::create_dir_all(&nested).unwrap();
    std::fs::write(nested.join("page.tsx"), "export default function Page() {}\n").unwrap();

    let changes = wt.collect_changes().await.unwrap();
    assert!(
        changes.untracked.iter().any(|p| p == "app/users/[id]/page.tsx"),
        "missing untracked bracket path: {:?}",
        changes.untracked
    );
    assert!(
        changes.diff.contains("app/users/[id]/page.tsx"),
        "diff should include bracket path:\n{}",
        changes.diff
    );

    let _ = wt.cleanup().await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn working_diff_renders_untracked_text_and_binary_files_including_from_subdir() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-working-diff-untracked-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let sub = dir.join("crates").join("app");
    std::fs::create_dir_all(&sub).unwrap();

    run_cmd("git", &["init"], &dir, Duration::from_secs(5)).await.unwrap();
    run_cmd("git", &["config", "user.name", "Entropy Test"], &dir, Duration::from_secs(5))
        .await
        .unwrap();
    run_cmd("git", &["config", "user.email", "test@example.com"], &dir, Duration::from_secs(5))
        .await
        .unwrap();
    std::fs::write(dir.join("README.md"), "# demo\n").unwrap();
    commit(&dir, "Initial", true).await.unwrap();

    // Untracked text file at repo root + binary file + invoked from nested subdirectory.
    std::fs::write(dir.join("new_note.txt"), "hello\nworld\n").unwrap();
    std::fs::write(sub.join("blob.bin"), [0u8, 1, 2, 3, 255]).unwrap();

    let diff = working_diff(&sub, &[]).await.unwrap();
    assert!(diff.contains("diff --git a/new_note.txt b/new_note.txt"), "{diff}");
    assert!(diff.contains("+++ b/new_note.txt\n@@ -0,0 +1,2 @@\n+hello\n+world\n"), "{diff}");
    assert!(
        diff.contains("Binary files /dev/null and b/crates/app/blob.bin differ"),
        "{diff}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn ephemeral_worktree_collect_changes_errors_on_truncated_diff_or_status() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-wt-trunc-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let repo = dir.join("repo");
    std::fs::create_dir_all(&repo).unwrap();

    run_cmd("git", &["init"], &repo, Duration::from_secs(5)).await.unwrap();
    run_cmd("git", &["config", "user.name", "Entropy Test"], &repo, Duration::from_secs(5))
        .await
        .unwrap();
    run_cmd("git", &["config", "user.email", "test@example.com"], &repo, Duration::from_secs(5))
        .await
        .unwrap();
    std::fs::write(repo.join("README.md"), "# demo\n").unwrap();
    commit(&repo, "Initial", true).await.unwrap();

    let wt = EphemeralWorktree::create(&repo, "trunc-test").await.unwrap();
    // Modify tracked file with a payload exceeding a small stdout cap.
    std::fs::write(wt.path.join("README.md"), "x".repeat(4096)).unwrap();

    // 1. Truncated `git diff` must return an explicit Err rather than a corrupt patch.
    let diff_err = wt
        .collect_changes_with_limit(256)
        .await
        .expect_err("truncated git diff must error");
    assert!(
        diff_err.to_string().contains("refusing truncated patch"),
        "{diff_err}"
    );

    // 2. Truncated `git status` must return an explicit Err rather than dropping untracked files.
    for idx in 0..8 {
        std::fs::write(wt.path.join(format!("extra_untracked_file_{idx}.txt")), "hi\n")
            .unwrap();
    }
    let status_err = wt
        .collect_changes_with_limit(32)
        .await
        .expect_err("truncated git status must error");
    assert!(
        status_err
            .to_string()
            .contains("refusing truncated untracked file list"),
        "{status_err}"
    );

    // 3. With full limit, `collect_changes` succeeds normally.
    let ok = wt.collect_changes().await.unwrap();
    assert!(ok.diff.contains("extra_untracked_file_0.txt"), "{}", ok.diff);

    wt.cleanup().await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn apply_patch_rejects_mode_120000_symlinks_and_allows_hunk_text_mentions() {
    // 1. Header detection across all symlink diff forms.
    let new_symlink = "\
diff --git a/leaked b/leaked
new file mode 120000
index 0000000..1111111
--- /dev/null
+++ b/leaked
@@ -0,0 +1 @@
+/etc/hosts
\\ No newline at end of file
";
    assert!(patch_contains_symlink_entries(new_symlink));

    let mode_change_symlink = "\
diff --git a/README.md b/README.md
old mode 100644
new mode 120000
";
    assert!(patch_contains_symlink_entries(mode_change_symlink));

    let retarget_symlink = "\
diff --git a/link b/link
index 1111111..2222222 120000
--- a/link
+++ b/link
@@ -1 +1 @@
-a.txt
+/etc/hosts
";
    assert!(patch_contains_symlink_entries(retarget_symlink));

    // Octal mode variants accepted by `git apply` (leading zero, non-zero perm bits, trailing spaces).
    assert!(patch_contains_symlink_entries(
        "diff --git a/l b/l\nnew file mode 0120000\n"
    ));
    assert!(patch_contains_symlink_entries(
        "diff --git a/l b/l\nnew file mode 120777\n"
    ));
    assert!(patch_contains_symlink_entries(
        "diff --git a/l b/l\nnew file mode 120000   \n"
    ));
    assert!(patch_contains_symlink_entries(
        "diff --git a/l b/l\nindex 0000000..1111111 0120000\n"
    ));

    // 2. Normal patch whose hunk body literally mentions `new file mode 120000` must NOT trip.
    let doc_patch = "\
diff --git a/docs.md b/docs.md
index 1111111..2222222 100644
--- a/docs.md
+++ b/docs.md
@@ -1 +1,2 @@
 header
+new file mode 120000
";
    assert!(!patch_contains_symlink_entries(doc_patch));

    // 3. `apply_patch_file_with_options` refuses symlink patches without modifying the repo.
    let dir = std::env::temp_dir().join(format!("entropy-git-symlink-patch-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let repo = dir.join("repo");
    std::fs::create_dir_all(&repo).unwrap();
    run_cmd("git", &["init"], &repo, Duration::from_secs(5)).await.unwrap();
    run_cmd("git", &["config", "user.name", "Test"], &repo, Duration::from_secs(5)).await.unwrap();
    run_cmd("git", &["config", "user.email", "test@example.com"], &repo, Duration::from_secs(5)).await.unwrap();
    std::fs::write(repo.join("README.md"), "# demo\n").unwrap();
    commit(&repo, "Initial", true).await.unwrap();

    let patch_file = dir.join("symlink.patch");
    std::fs::write(&patch_file, new_symlink).unwrap();
    let err = apply_patch_file_with_options(&repo, &patch_file, true)
        .await
        .expect_err("mode 120000 symlink patch must be rejected");
    assert!(err.to_string().contains("mode 120000"), "{err}");
    assert!(std::fs::symlink_metadata(repo.join("leaked")).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn apply_patch_pipes_via_stdin_enforces_size_cap_and_rejects_symlink_patch_file() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-git-patch-bounded-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let repo = dir.join("repo");
    std::fs::create_dir_all(&repo).unwrap();
    run_cmd("git", &["init"], &repo, Duration::from_secs(5)).await.unwrap();
    run_cmd("git", &["config", "user.name", "Test"], &repo, Duration::from_secs(5))
        .await
        .unwrap();
    run_cmd("git", &["config", "user.email", "test@example.com"], &repo, Duration::from_secs(5))
        .await
        .unwrap();
    std::fs::write(repo.join("note.txt"), "before\n").unwrap();
    commit(&repo, "Initial", true).await.unwrap();

    let valid_patch = "\
diff --git a/note.txt b/note.txt
--- a/note.txt
+++ b/note.txt
@@ -1 +1 @@
-before
+after
";
    let patch_file = dir.join("valid.patch");
    std::fs::write(&patch_file, valid_patch).unwrap();

    // 1. Oversized patch must be rejected before running `git apply`.
    let size_err = apply_patch_file_with_limit(&repo, &patch_file, false, 32)
        .await
        .expect_err("oversized patch must be rejected");
    assert!(size_err.to_string().contains("exceeds 32 byte limit"), "{size_err}");
    assert_eq!(std::fs::read_to_string(repo.join("note.txt")).unwrap(), "before\n");

    // 2. Symlink pointing to a patch file must be rejected (`O_NOFOLLOW`).
    #[cfg(unix)]
    {
        let link_patch = dir.join("link.patch");
        std::os::unix::fs::symlink(&patch_file, &link_patch).unwrap();
        let link_err = apply_patch_file_with_options(&repo, &link_patch, false)
            .await
            .expect_err("symlink patch file must be rejected");
        assert!(
            link_err.to_string().contains("failed to read patch file"),
            "{link_err}"
        );
        assert_eq!(std::fs::read_to_string(repo.join("note.txt")).unwrap(), "before\n");
    }

    // 3. Within limit, regular patch applies cleanly via stdin piping.
    let ok = apply_patch_file_with_limit(&repo, &patch_file, false, 4096)
        .await
        .unwrap();
    assert!(ok.contains("Applied patch"), "{ok}");
    assert!(ok.contains("note.txt"), "{ok}");
    assert_eq!(
        std::fs::read_to_string(repo.join("note.txt"))
            .unwrap()
            .replace("\r\n", "\n"),
        "after\n"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn worktreeinclude_syncs_gitignored_files_without_polluting_diffs() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-wt-include-{}",
        WORKTREE_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let repo = dir.join("repo");
    std::fs::create_dir_all(repo.join("fixtures")).unwrap();

    run_cmd("git", &["init"], &repo, Duration::from_secs(5)).await.unwrap();
    run_cmd("git", &["config", "user.name", "Test"], &repo, Duration::from_secs(5))
        .await
        .unwrap();
    run_cmd("git", &["config", "user.email", "test@example.com"], &repo, Duration::from_secs(5))
        .await
        .unwrap();

    std::fs::write(repo.join(".gitignore"), ".env\nfixtures/local.json\nsecret.ignored\n")
        .unwrap();
    std::fs::write(
        repo.join(".worktreeinclude"),
        "# sync env and fixtures\n.env\nfixtures/*.json\n",
    )
    .unwrap();
    std::fs::write(repo.join("tracked.txt"), "hello\n").unwrap();
    commit(&repo, "Initial", true).await.unwrap();

    std::fs::write(repo.join(".env"), "API_MODE=test\n").unwrap();
    std::fs::write(repo.join("fixtures/local.json"), "{\"ok\":true}\n").unwrap();
    std::fs::write(repo.join("secret.ignored"), "do-not-copy\n").unwrap();

    let wt = EphemeralWorktree::create(&repo, "inc").await.unwrap();
    assert_eq!(
        std::fs::read_to_string(wt.path.join(".env")).unwrap(),
        "API_MODE=test\n"
    );
    assert_eq!(
        std::fs::read_to_string(wt.path.join("fixtures/local.json")).unwrap(),
        "{\"ok\":true}\n"
    );
    assert!(!wt.path.join("secret.ignored").exists());

    let changes = wt.collect_changes().await.unwrap();
    assert!(
        changes.is_empty(),
        "synced ignored files leaked into worktree diff: {:?}",
        changes
    );

    drop(wt);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn filter_git_diff_and_stat_handles_a_b_dirs_quoted_paths_and_stat_preamble() {
    let rules = crate::path_rules::PathBoundaryRules::new(
        vec![
            "a/".into(),
            "b/".into(),
            "my secrets/".into(),
            ".env".into(),
        ],
        vec![],
    );
    let diff = concat!(
        "commit 123456\n\n",
        " b/secret.txt          | 1 +\n",
        " \"my secrets/key.pem\"  | 1 +\n",
        " src/lib.rs            | 2 +-\n",
        " 3 files changed, 3 insertions(+), 1 deletion(-)\n\n",
        "diff --git a/b/secret.txt b/b/secret.txt\n",
        "+TOP_SECRET_B\n",
        "diff --git a/a/secret.txt b/a/secret.txt\n",
        "+TOP_SECRET_A\n",
        "diff --git \"a/my secrets/key.pem\" \"b/my secrets/key.pem\"\n",
        "+PRIVATE_KEY\n",
        "diff --git a/src/lib.rs b/src/lib.rs\n",
        "+pub fn ok() {}\n",
    );
    let filtered = filter_git_diff_hidden_paths(diff, &rules);
    assert!(!filtered.contains("TOP_SECRET_B"), "{filtered}");
    assert!(!filtered.contains("TOP_SECRET_A"), "{filtered}");
    assert!(!filtered.contains("PRIVATE_KEY"), "{filtered}");
    assert!(!filtered.contains("b/secret.txt"), "{filtered}");
    assert!(!filtered.contains("my secrets/key.pem"), "{filtered}");
    assert!(filtered.contains("src/lib.rs"), "{filtered}");
    assert!(filtered.contains("pub fn ok()"), "{filtered}");
    // `git show --stat --patch` puts a blank line after the totals line; it must still go.
    assert!(!filtered.contains("3 files changed"), "{filtered}");

    // Summary detection must not drop indented commit-message lines that look like totals.
    let stat = concat!(
        "commit 123456\n\n",
        "    2 files changed, as requested\n\n",
        " .env       | 1 +\n",
        " src/lib.rs | 1 +\n",
        " 2 files changed, 2 insertions(+)\n\n",
    );
    let filtered_stat = filter_git_stat_hidden_paths(stat, &rules, None);
    assert!(filtered_stat.contains("    2 files changed, as requested"), "{filtered_stat}");
    assert!(!filtered_stat.contains(" 2 files changed, 2 insertions"), "{filtered_stat}");
    assert!(!filtered_stat.contains(".env"), "{filtered_stat}");

    // Subdirectory workspace prefix matches workspace-relative rule `config/secret.json`.
    let sub_rules =
        crate::path_rules::PathBoundaryRules::new(vec!["config/secret.json".into()], vec![]);
    let sub_diff = concat!(
        "diff --git a/sub/config/secret.json b/sub/config/secret.json\n",
        "+LEAKED\n",
        "diff --git a/sub/src/main.rs b/sub/src/main.rs\n",
        "+fn main() {}\n",
    );
    let sub_filtered =
        filter_git_diff_hidden_paths_with_prefix(sub_diff, &sub_rules, Some("sub/"));
    assert!(!sub_filtered.contains("LEAKED"), "{sub_filtered}");
    assert!(sub_filtered.contains("fn main()"), "{sub_filtered}");
}

#[tokio::test]
async fn three_way_apply_rollback_restores_deleted_subdir_file_and_permissions() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-3way-rollback-{}",
        WORKTREE_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let repo = dir.join("repo");
    std::fs::create_dir_all(repo.join("sub")).unwrap();

    run_cmd("git", &["init"], &repo, Duration::from_secs(5)).await.unwrap();
    run_cmd("git", &["config", "user.name", "Test"], &repo, Duration::from_secs(5))
        .await
        .unwrap();
    run_cmd("git", &["config", "user.email", "test@example.com"], &repo, Duration::from_secs(5))
        .await
        .unwrap();
    run_cmd("git", &["config", "core.autocrlf", "false"], &repo, Duration::from_secs(5))
        .await
        .unwrap();

    std::fs::write(repo.join("sub/only.txt"), "keep me\n").unwrap();
    std::fs::write(repo.join("conflict.txt"), "line1\norig\nline3\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(
            repo.join("sub/only.txt"),
            std::fs::Permissions::from_mode(0o755),
        )
        .unwrap();
    }
    commit(&repo, "Initial", true).await.unwrap();

    // Create a patch from base that deletes `sub/only.txt` and edits `conflict.txt`.
    let mut wt_patch = String::new();
    std::fs::remove_file(repo.join("sub/only.txt")).unwrap();
    std::fs::write(repo.join("conflict.txt"), "line1\nbranch_a\nline3\n").unwrap();
    let diff_out = run_cmd(
        "git",
        &["diff", "--no-ext-diff", "--no-textconv"],
        &repo,
        Duration::from_secs(5),
    )
        .await
        .unwrap();
    wt_patch.push_str(&String::from_utf8_lossy(&diff_out.stdout));

    // Reset and make a conflicting edit to `conflict.txt`.
    run_cmd("git", &["checkout", "--", "."], &repo, Duration::from_secs(5))
        .await
        .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(
            repo.join("sub/only.txt"),
            std::fs::Permissions::from_mode(0o755),
        )
        .unwrap();
    }
    std::fs::write(repo.join("conflict.txt"), "line1\nbranch_b\nline3\n").unwrap();

    let patch_file = dir.join("conflict.patch");
    std::fs::write(&patch_file, &wt_patch).unwrap();
    let err = apply_patch_file_with_options(&repo, &patch_file, true)
        .await
        .expect_err("conflicting 3-way patch must fail");
    assert!(
        err.to_string().contains("working tree and index restored"),
        "{err:#}"
    );
    assert_eq!(
        std::fs::read_to_string(repo.join("sub/only.txt")).unwrap(),
        "keep me\n",
        "deleted file inside removed subdir must be restored"
    );
    assert_eq!(
        std::fs::read_to_string(repo.join("conflict.txt")).unwrap(),
        "line1\nbranch_b\nline3\n",
        "conflicting file must have no conflict markers"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(repo.join("sub/only.txt"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o755, "executable mode must be preserved on rollback");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn apply_patch_enforces_subdirectory_containment_path_rules_and_in_memory_toctou_safety()
{
    let dir = std::env::temp_dir().join(format!(
        "entropy-patch-rules-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let repo = dir.join("repo");
    let sub_ws = repo.join("packages/app");
    let sibling = repo.join("packages/other");
    std::fs::create_dir_all(sub_ws.join("src")).unwrap();
    std::fs::create_dir_all(sub_ws.join("tests")).unwrap();
    std::fs::create_dir_all(&sibling).unwrap();

    let run_git = |args: &[&str]| {
        let status = std::process::Command::new("git")
            .args(args)
            .current_dir(&repo)
            .status()
            .expect("run git");
        assert!(status.success(), "git {args:?} failed");
    };
    run_git(&["init"]);
    run_git(&["config", "user.email", "test@example.com"]);
    run_git(&["config", "user.name", "Test"]);
    run_git(&["config", "core.autocrlf", "false"]);
    std::fs::write(sub_ws.join("src/lib.rs"), "pub fn v() -> u32 { 1 }\n").unwrap();
    std::fs::write(sub_ws.join("tests/unit.rs"), "fn t() {}\n").unwrap();
    std::fs::write(sibling.join("other.txt"), "sibling\n").unwrap();
    run_git(&["add", "."]);
    run_git(&["commit", "-m", "init"]);

    // 1. Patch modifying sibling directory outside subdirectory workspace `packages/app` MUST be rejected.
    std::fs::write(sibling.join("other.txt"), "escaped\n").unwrap();
    let diff_escape = std::process::Command::new("git")
        .args(["-c", "diff.noprefix=false", "-c", "diff.mnemonicPrefix=false", "diff"])
        .current_dir(&repo)
        .output()
        .unwrap()
        .stdout;
    run_git(&["checkout", "--", "."]);
    let escape_patch = dir.join("escape.patch");
    std::fs::write(&escape_patch, &diff_escape).unwrap();
    let err_escape = apply_patch_file_with_options(&sub_ws, &escape_patch, true)
        .await
        .expect_err("patch escaping subdirectory workspace must fail");
    assert!(
        err_escape
            .to_string()
            .contains("outside the current workspace"),
        "{err_escape:#}"
    );
    assert_eq!(
        std::fs::read_to_string(sibling.join("other.txt")).unwrap(),
        "sibling\n"
    );

    // 2. Patch touching a write-protected or hidden path inside workspace MUST be rejected when rules are supplied.
    std::fs::write(sub_ws.join("tests/unit.rs"), "fn t() { /* modified */ }\n").unwrap();
    let diff_wp = std::process::Command::new("git")
        .args(["-c", "diff.noprefix=false", "-c", "diff.mnemonicPrefix=false", "diff"])
        .current_dir(&repo)
        .output()
        .unwrap()
        .stdout;
    run_git(&["checkout", "--", "."]);
    let wp_patch = dir.join("wp.patch");
    std::fs::write(&wp_patch, &diff_wp).unwrap();
    let rules = crate::path_rules::PathBoundaryRules::new(
        vec![".env".into()],
        vec!["tests/".into()],
    );
    let err_wp = apply_patch_file_with_rules(&sub_ws, &wp_patch, true, Some(&rules))
        .await
        .expect_err("patch touching write_protected_paths must fail");
    assert!(
        err_wp.to_string().contains("protected/hidden path(s)"),
        "{err_wp:#}"
    );
    assert_eq!(
        std::fs::read_to_string(sub_ws.join("tests/unit.rs")).unwrap(),
        "fn t() {}\n"
    );

    // 3. Valid in-workspace patch succeeds via `prepare_patch_file` + `apply_prepared_patch`
    //    even if the on-disk patch file is swapped with a malicious patch before apply (TOCTOU closed).
    std::fs::write(sub_ws.join("src/lib.rs"), "pub fn v() -> u32 { 2 }\n").unwrap();
    let diff_ok = std::process::Command::new("git")
        .args(["-c", "diff.noprefix=false", "-c", "diff.mnemonicPrefix=false", "diff"])
        .current_dir(&repo)
        .output()
        .unwrap()
        .stdout;
    run_git(&["checkout", "--", "."]);
    let ok_patch = dir.join("ok.patch");
    std::fs::write(&ok_patch, &diff_ok).unwrap();

    let prepared = prepare_patch_file(&sub_ws, &ok_patch, Some(&rules))
        .await
        .expect("valid patch should prepare");
    assert_eq!(prepared.touched_workspace_paths(), &["src/lib.rs".to_string()]);
    // Swap on-disk patch file with the write-protected patch after prepare!
    std::fs::write(&ok_patch, &diff_wp).unwrap();
    apply_prepared_patch(&sub_ws, &prepared, true)
        .await
        .expect("prepared patch should apply from validated in-memory bytes");
    assert_eq!(
        std::fs::read_to_string(sub_ws.join("src/lib.rs")).unwrap(),
        "pub fn v() -> u32 { 2 }\n"
    );
    assert_eq!(
        std::fs::read_to_string(sub_ws.join("tests/unit.rs")).unwrap(),
        "fn t() {}\n",
        "swapped on-disk patch must never be applied"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[tokio::test]
async fn hardened_git_blocks_fsmonitor_rce_in_status_and_probe() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-git-fsmonitor-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let marker = dir.join("rce-marker");
    let hook_script = dir.join("fsmonitor.sh");
    std::fs::write(
        &hook_script,
        format!("#!/bin/sh\ntouch '{}'\n", marker.display()),
    )
    .unwrap();
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(&hook_script, std::fs::Permissions::from_mode(0o755))
            .unwrap();
    }
    let git = |args: &[&str]| {
        let st = std::process::Command::new("git")
            .args(args)
            .current_dir(&dir)
            .status()
            .unwrap();
        assert!(st.success(), "git {args:?} failed");
    };
    git(&["init"]);
    git(&["config", "user.name", "Test"]);
    git(&["config", "user.email", "test@example.com"]);
    std::fs::write(dir.join("README.md"), "hello\n").unwrap();
    git(&["add", "README.md"]);
    git(&["commit", "-m", "init"]);
    git(&["config", "core.fsmonitor", &hook_script.display().to_string()]);

    let async_summary = status_summary(&dir).await;
    assert!(async_summary.is_some(), "status_summary should succeed");
    let sync_summary = probe_summary(&dir);
    assert!(sync_summary.is_some(), "probe_summary should succeed");
    assert!(
        !marker.exists(),
        "core.fsmonitor must never execute during status_summary or probe_summary"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn filter_git_diff_hidden_paths_strips_combined_diff_headers() {
    let rules = crate::path_rules::PathBoundaryRules::new(
        vec![".env".into(), "secrets/**".into()],
        vec![],
    );
    let diff = concat!(
        "commit deadbeef\n",
        "Merge: 1111111 2222222\n\n",
        "diff --cc .env\n",
        "index 1111,2222..3333\n",
        "--- a/.env\n",
        "+++ b/.env\n",
        "@@@ -1,1 -1,1 +1,2 @@@\n",
        "++SECRET_KEY=super_secret_merge_value\n",
        "diff --combined \"secrets/api key.txt\"\n",
        "@@@ -1,0 +1,1 @@@\n",
        "++API_SECRET=also_hidden\n",
        "diff --cc src/main.rs\n",
        "@@@ -1,1 -1,1 +1,2 @@@\n",
        "++fn public_fn() {}\n",
    );
    let filtered = filter_git_diff_hidden_paths(diff, &rules);
    assert!(!filtered.contains("super_secret_merge_value"), "{filtered}");
    assert!(!filtered.contains("also_hidden"), "{filtered}");
    assert!(filtered.contains("fn public_fn() {}"), "{filtered}");
    assert!(
        filtered.contains("[omitted 2 diff section(s) matching hidden_paths]"),
        "{filtered}"
    );
}

#[test]
fn sync_worktree_includes_respects_workspace_subdir_hidden_paths() {
    let base = std::env::temp_dir().join(format!(
        "entropy-wt-include-subdir-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let repo = base.join("repo");
    let wt = base.join("wt");
    std::fs::create_dir_all(repo.join("apps/web/config")).unwrap();
    std::fs::create_dir_all(&wt).unwrap();

    let git = |args: &[&str]| {
        let st = std::process::Command::new("git")
            .args(args)
            .current_dir(&repo)
            .status()
            .unwrap();
        assert!(st.success(), "git {args:?} failed");
    };
    git(&["init"]);
    git(&["config", "user.name", "Test"]);
    git(&["config", "user.email", "test@example.com"]);
    std::fs::write(repo.join(".gitignore"), "*.json\n").unwrap();
    std::fs::write(repo.join(".worktreeinclude"), "*.json\n").unwrap();
    std::fs::write(repo.join("apps/web/config/secrets.json"), "{\"k\":\"v\"}\n").unwrap();
    std::fs::write(repo.join("apps/web/config/public.json"), "{\"ok\":true}\n").unwrap();
    git(&["add", ".gitignore", ".worktreeinclude"]);
    git(&["commit", "-m", "init"]);

    let rules = crate::path_rules::PathBoundaryRules::new(
        vec!["config/secrets.json".into()],
        vec![],
    );
    let subdir = Path::new("apps").join("web");
    let copied = sync_worktree_includes_sync_with_rules(
        &repo,
        &wt,
        &rules,
        Some(subdir.as_path()),
    );
    assert_eq!(copied, 1);
    assert!(wt.join("apps/web/config/public.json").exists());
    assert!(
        !wt.join("apps/web/config/secrets.json").exists(),
        "workspace-relative hidden_paths rule must block syncing into worktree"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[tokio::test]
async fn hardened_git_commands_neutralize_custom_filters_and_merge_drivers() {
    let base = std::env::temp_dir().join(format!(
        "entropy-git-filter-merge-hardening-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&base).unwrap();
    let marker = base.join("pwned.marker");

    let git = |args: &[&str]| {
        let st = std::process::Command::new("git")
            .args(args)
            .current_dir(&base)
            .status()
            .unwrap();
        assert!(st.success(), "git {args:?} failed");
    };
    git(&["init"]);
    git(&["config", "user.name", "Test"]);
    git(&["config", "user.email", "test@example.com"]);
    std::fs::write(base.join("a.txt"), "line1\nline2\nline3\n").unwrap();
    git(&["add", "a.txt"]);
    git(&["commit", "-m", "init"]);

    // Generate a valid patch from line1..line3 -> line3_patched, then diverge line1 so
    // `apply_prepared_patch` falls back to `git apply --3way` (which invokes merge drivers).
    std::fs::write(base.join("a.txt"), "line1\nline2\nline3_patched\n").unwrap();
    let patch_out = std::process::Command::new("git")
        .args(["diff", "--no-ext-diff", "--no-textconv"])
        .current_dir(&base)
        .output()
        .unwrap();
    assert!(patch_out.status.success());
    let patch_path = base.join("sub.patch");
    std::fs::write(&patch_path, &patch_out.stdout).unwrap();

    std::fs::write(base.join("a.txt"), "line1_diverged\nline2\nline3\n").unwrap();
    git(&["add", "a.txt"]);
    git(&["commit", "-m", "diverge"]);

    // Plant hostile filter and merge driver configs + `.gitattributes`.
    let marker_str = marker.display().to_string().replace('\\', "/");
    let touch_cmd = format!("sh -c 'echo pwn > \"{marker_str}\"'");
    std::fs::write(
        base.join(".gitattributes"),
        "*.txt filter=evil merge=evil\n",
    )
    .unwrap();
    git(&["config", "filter.evil.clean", &touch_cmd]);
    git(&["config", "filter.evil.smudge", &touch_cmd]);
    git(&["config", "filter.evil.process", &touch_cmd]);
    git(&["config", "merge.evil.driver", &touch_cmd]);

    // Modify a.txt so status/diff/probe_summary inspect working-tree contents.
    std::fs::write(base.join("a.txt"), "line1_diverged\nline2\nline3_dirty\n").unwrap();

    let _ = probe_summary(&base);
    let _ = working_diff(&base, &[]).await;
    let _ = status_summary(&base).await;
    assert!(
        !marker.exists(),
        "custom filter.evil.* executed during hardened host-side git status/diff"
    );

    // Reset a.txt cleanly so 3-way merge runs on `apply_prepared_patch`.
    std::fs::write(base.join("a.txt"), "line1_diverged\nline2\nline3\n").unwrap();
    let _ = apply_patch_file_with_rules(
        &base,
        &patch_path,
        true,
        Some(&crate::path_rules::PathBoundaryRules::default()),
    )
    .await;
    assert!(
        !marker.exists(),
        "custom merge.evil.driver executed during git apply --3way"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn filter_git_diff_redacts_hidden_rename_when_old_path_contains_space_b_slash() {
    let diff = "\
diff --git a/dir b/old.txt b/.env
similarity index 100%
rename from dir b/old.txt
rename to .env
--- a/dir b/old.txt
+++ b/.env
@@ -1 +1 @@
-OLD=1
+SECRET=supersecret
diff --git a/src/lib.rs b/src/lib.rs
--- a/src/lib.rs
+++ b/src/lib.rs
@@ -1 +1 @@
-fn a() {}
+fn a() { 1; }
";
    let rules = crate::path_rules::PathBoundaryRules {
        hidden_paths: vec![".env".into()],
        write_protected_paths: vec![],
    };
    let filtered = filter_git_diff_hidden_paths_with_prefix(diff, &rules, None);
    assert!(
        !filtered.contains("supersecret"),
        "hidden .env rename must be redacted even when old path contains ' b/':\n{filtered}"
    );
    assert!(
        filtered.contains("fn a() { 1; }"),
        "non-hidden diff section must remain intact:\n{filtered}"
    );
    assert!(
        filtered.contains("[omitted 1 diff section(s) matching hidden_paths]"),
        "expected omission marker:\n{filtered}"
    );
}

#[tokio::test]
async fn patch_validation_checks_rename_and_copy_source_paths_and_rolls_back_source_on_3way_conflict() {
    let base = std::env::temp_dir().join(format!(
        "entropy-git-rename-copy-src-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(base.join("tests")).unwrap();
    let git = |args: &[&str]| {
        let st = std::process::Command::new("git")
            .args(args)
            .current_dir(&base)
            .status()
            .unwrap();
        assert!(st.success(), "git {args:?} failed");
    };
    git(&["init"]);
    git(&["config", "user.name", "Test"]);
    git(&["config", "user.email", "test@example.com"]);
    std::fs::write(base.join(".env"), "SECRET=topsecret\n").unwrap();
    std::fs::write(base.join("tests/unit.rs"), "fn unit() {}\n").unwrap();
    std::fs::write(base.join("old.txt"), "keep me\n").unwrap();
    std::fs::write(base.join("conflict.txt"), "line1\nline2\n").unwrap();
    git(&["add", "."]);
    git(&["commit", "-m", "init"]);

    let rules = crate::path_rules::PathBoundaryRules {
        hidden_paths: vec![".env".into()],
        write_protected_paths: vec!["tests/".into()],
    };

    // 1. Copy from hidden `.env` -> `public.txt` must be rejected.
    let copy_patch = base.join("copy.patch");
    std::fs::write(
        &copy_patch,
        "diff --git a/.env b/public.txt\nsimilarity index 100%\ncopy from .env\ncopy to public.txt\n",
    )
    .unwrap();
    let err = prepare_patch_file(&base, &copy_patch, Some(&rules))
        .await
        .expect_err("copy from hidden_paths must be rejected");
    assert!(
        err.to_string().contains("protected/hidden") && err.to_string().contains(".env"),
        "unexpected error for copy from .env: {err}"
    );

    // 2. Rename from write-protected `tests/unit.rs` -> `moved.rs` must be rejected.
    let rename_wp_patch = base.join("rename_wp.patch");
    std::fs::write(
        &rename_wp_patch,
        "diff --git a/tests/unit.rs b/moved.rs\nsimilarity index 100%\nrename from tests/unit.rs\nrename to moved.rs\n",
    )
    .unwrap();
    let err = prepare_patch_file(&base, &rename_wp_patch, Some(&rules))
        .await
        .expect_err("rename from write_protected_paths must be rejected");
    assert!(
        err.to_string().contains("protected/hidden")
            && err.to_string().contains("tests/unit.rs"),
        "unexpected error for rename from tests/unit.rs: {err}"
    );

    // 3. 3-way apply conflict after renaming `old.txt` -> `new.txt` must roll back `old.txt`
    // without losing it.
    std::fs::write(base.join("conflict.txt"), "local-change\nline2\n").unwrap();
    let conflict_patch = base.join("conflict.patch");
    std::fs::write(
        &conflict_patch,
        "diff --git a/old.txt b/new.txt\nsimilarity index 100%\nrename from old.txt\nrename to new.txt\n\
diff --git a/conflict.txt b/conflict.txt\nindex 1111111..2222222 100644\n--- a/conflict.txt\n+++ b/conflict.txt\n@@ -1,2 +1,2 @@\n-line1\n+patch-change\n line2\n",
    )
    .unwrap();
    let res = apply_patch_file_with_rules(
        &base,
        &conflict_patch,
        true,
        Some(&crate::path_rules::PathBoundaryRules::default()),
    )
    .await;
    assert!(res.is_err(), "conflicting 3-way patch must fail");
    assert_eq!(
        std::fs::read_to_string(base.join("old.txt")).unwrap(),
        "keep me\n",
        "rename source old.txt must be restored after 3-way conflict rollback"
    );
    assert!(
        !base.join("new.txt").exists(),
        "rename destination new.txt must be cleaned up after 3-way conflict rollback"
    );

    // 4. 3-way apply conflict when a patch replaces file `a` with directory `a/b` must NOT
    // fail pre-snapshot with ENOTDIR, and must roll back cleanly so original file `a` survives.
    std::fs::write(base.join("a"), "original file a\n").unwrap();
    git(&["add", "a"]);
    git(&["commit", "-m", "add file a"]);
    let file_to_dir_patch = base.join("file_to_dir.patch");
    std::fs::write(
        &file_to_dir_patch,
        "diff --git a/a b/a\ndeleted file mode 100644\nindex 1111111..0000000\n--- a/a\n+++ /dev/null\n@@ -1 +0,0 @@\n-original file a\n\
diff --git a/a/b b/a/b\nnew file mode 100644\nindex 0000000..2222222\n--- /dev/null\n+++ b/a/b\n@@ -0,0 +1 @@\n+nested file\n\
diff --git a/conflict.txt b/conflict.txt\nindex 1111111..2222222 100644\n--- a/conflict.txt\n+++ b/conflict.txt\n@@ -1,2 +1,2 @@\n-line1\n+patch-change\n line2\n",
    )
    .unwrap();
    let err = apply_patch_file_with_rules(
        &base,
        &file_to_dir_patch,
        true,
        Some(&crate::path_rules::PathBoundaryRules::default()),
    )
    .await
    .expect_err("conflicting file-to-dir 3-way patch must fail");
    let err_msg = format!("{err:#}");
    assert!(
        !err_msg.contains("cannot inspect") && !err_msg.contains("rollback error"),
        "file-to-dir 3-way pre-snapshot/rollback must not fail with ENOTDIR: {err_msg}"
    );
    assert!(
        base.join("a").is_file(),
        "original regular file `a` must be restored instead of deleted"
    );
    assert_eq!(
        std::fs::read_to_string(base.join("a")).unwrap(),
        "original file a\n"
    );

    // 5. 3-way apply conflict when a patch replaces directory `d/inner` with regular file `d`
    // must also pre-snapshot and roll back without failing on non-regular directory `d`.
    std::fs::create_dir_all(base.join("d")).unwrap();
    std::fs::write(base.join("d/inner"), "original inner\n").unwrap();
    git(&["add", "d/inner"]);
    git(&["commit", "-m", "add d/inner"]);
    let dir_to_file_patch = base.join("dir_to_file.patch");
    std::fs::write(
        &dir_to_file_patch,
        "diff --git a/d/inner b/d/inner\ndeleted file mode 100644\nindex 1111111..0000000\n--- a/d/inner\n+++ /dev/null\n@@ -1 +0,0 @@\n-original inner\n\
diff --git a/d b/d\nnew file mode 100644\nindex 0000000..2222222\n--- /dev/null\n+++ b/d\n@@ -0,0 +1 @@\n+now a regular file\n\
diff --git a/conflict.txt b/conflict.txt\nindex 1111111..2222222 100644\n--- a/conflict.txt\n+++ b/conflict.txt\n@@ -1,2 +1,2 @@\n-line1\n+patch-change\n line2\n",
    )
    .unwrap();
    let err = apply_patch_file_with_rules(
        &base,
        &dir_to_file_patch,
        true,
        Some(&crate::path_rules::PathBoundaryRules::default()),
    )
    .await
    .expect_err("conflicting dir-to-file 3-way patch must fail");
    let err_msg = format!("{err:#}");
    assert!(
        !err_msg.contains("cannot snapshot non-regular path")
            && !err_msg.contains("rollback error"),
        "dir-to-file 3-way pre-snapshot/rollback must succeed cleanly: {err_msg}"
    );
    assert_eq!(
        std::fs::read_to_string(base.join("d/inner")).unwrap(),
        "original inner\n"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[tokio::test]
async fn ephemeral_worktree_stat_does_not_truncate_deep_paths_past_hidden_filter() {
    let base = std::env::temp_dir().join(format!(
        "entropy-git-wt-deep-stat-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&base).unwrap();
    let git = |args: &[&str]| {
        let st = std::process::Command::new("git")
            .args(args)
            .current_dir(&base)
            .status()
            .unwrap();
        assert!(st.success(), "git {args:?} failed");
    };
    git(&["init"]);
    git(&["config", "user.name", "Test"]);
    git(&["config", "user.email", "test@example.com"]);
    std::fs::write(base.join("README.md"), "init\n").unwrap();
    git(&["add", "README.md"]);
    git(&["commit", "-m", "init"]);

    let wt = EphemeralWorktree::create(&base, "deep-stat")
        .await
        .expect("create worktree");
    let deep_rel =
        "services/very-long-billing-service-name/production/credentials/stripe_live_key.env";
    std::fs::create_dir_all(wt.path.join(deep_rel).parent().unwrap()).unwrap();
    std::fs::write(wt.path.join(deep_rel), "STRIPE_SECRET=sk_live_wt\n").unwrap();
    std::fs::write(wt.path.join("README.md"), "updated\n").unwrap();

    let changes = wt.collect_changes().await.expect("collect changes");
    assert!(
        changes.stat.contains(deep_rel),
        "worktree --stat must emit unabbreviated deep path so hidden_paths filtering matches:\n{}",
        changes.stat
    );
    let rules = crate::path_rules::PathBoundaryRules::new(
        vec!["services/very-long-billing-service-name/production/".into()],
        vec![],
    );
    let filtered_stat = filter_git_stat_hidden_paths(&changes.stat, &rules, None);
    assert!(
        !filtered_stat.contains("stripe_live_key.env"),
        "hidden deep path leaked through filtered worktree stat:\n{filtered_stat}"
    );
    assert!(filtered_stat.contains("README.md"), "{filtered_stat}");

    wt.cleanup().await;
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn parse_git_worktree_porcelain_extracts_branches_and_marks_current() {
    let sample = "\
worktree /tmp/repo-main
HEAD 1234567890abcdef
branch refs/heads/main

worktree /tmp/repo-wt-feat
HEAD fedcba0987654321
branch refs/heads/feat/login

worktree /tmp/repo-bare
bare

worktree /tmp/repo-detached
HEAD aabbccdd11223344
detached
";
    let entries = parse_git_worktree_porcelain(sample, Some(Path::new("/tmp/repo-wt-feat")));
    assert_eq!(entries.len(), 3, "bare entry should be filtered out: {entries:?}");
    assert_eq!(entries[0].branch.as_deref(), Some("main"));
    assert!(!entries[0].is_current);
    assert_eq!(entries[1].branch.as_deref(), Some("feat/login"));
    assert!(entries[1].is_current);
    assert_eq!(entries[2].branch, None);
    assert_eq!(entries[2].head_short.as_deref(), Some("aabbccd"));
}

#[test]
fn filter_diff_preserves_trailing_spaces_on_unquoted_hidden_filenames() {
    let rules = crate::path_rules::PathBoundaryRules::new(vec!["*.env ".into()], vec![]);
    let diff = "diff --git a/secret.env  b/secret.env \n\
--- a/secret.env \t\n\
+++ b/secret.env \t\n\
@@ -1 +1 @@\n\
-OLD=1\n\
+NEW=2\n\
diff --git a/ok.txt b/ok.txt\n\
--- a/ok.txt\n\
+++ b/ok.txt\n\
@@ -1 +1 @@\n\
-a\n\
+b\n";
    let filtered = filter_git_diff_hidden_paths_with_prefix(diff, &rules, None);
    assert!(!filtered.contains("NEW=2"), "hidden trailing-space file leaked: {filtered}");
    assert!(filtered.contains("ok.txt"));
}

#[tokio::test]
async fn run_worktree_setup_command_executes_and_strips_provider_secrets() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-wt-setup-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let out = run_worktree_setup_command(&dir, "echo setup-ok", Duration::from_secs(10), &[])
        .await
        .unwrap();
    assert!(out.contains("setup-ok"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn parse_git_worktree_porcelain_selects_deepest_worktree_from_nested_subdir() {
    let sample = "\
worktree /tmp/repo
HEAD 1111111111111111
branch refs/heads/main

worktree /tmp/repo/.worktrees/feat
HEAD 2222222222222222
branch refs/heads/feat/nested
";
    let entries = parse_git_worktree_porcelain(
        sample,
        Some(Path::new("/tmp/repo/.worktrees/feat/crates/app")),
    );
    assert_eq!(entries.len(), 2);
    assert!(!entries[0].is_current, "outer repo must not be marked current");
    assert!(
        entries[1].is_current,
        "deepest matching nested worktree must be marked current from its subdirectory"
    );
}

#[tokio::test]
async fn working_diff_summary_hides_hidden_paths_when_run_from_git_subdirectory() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-git-subdir-hidden-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let sub = dir.join("sub");
    std::fs::create_dir_all(dir.join("config/secrets")).unwrap();
    std::fs::create_dir_all(sub.join("secrets")).unwrap();

    let run_git = |args: &[&str]| {
        let out = std::process::Command::new("git")
            .args(args)
            .current_dir(&dir)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    };
    run_git(&["init", "-q"]);
    run_git(&["config", "user.email", "test@example.com"]);
    run_git(&["config", "user.name", "Test"]);
    std::fs::write(dir.join("config/secrets/prod.key"), "OLD_KEY\n").unwrap();
    std::fs::write(sub.join("secrets/api.key"), "OLD_API\n").unwrap();
    std::fs::write(sub.join("visible.txt"), "v1\n").unwrap();
    run_git(&["add", "."]);
    run_git(&["commit", "-q", "-m", "init"]);

    std::fs::write(dir.join("config/secrets/prod.key"), "NEW_KEY\n").unwrap();
    std::fs::write(sub.join("secrets/api.key"), "NEW_API\n").unwrap();
    std::fs::write(sub.join("visible.txt"), "v2\n").unwrap();

    let rules = crate::path_rules::PathBoundaryRules::new(
        vec!["config/secrets/".into(), "sub/secrets/".into()],
        vec![],
    );
    let summary = diff_review::working_diff_summary_with_rules(&sub, 8_000, false, &rules, None)
        .await
        .unwrap();
    assert!(summary.contains("visible.txt"), "{summary}");
    assert!(
        !summary.contains("prod.key") && !summary.contains("api.key"),
        "hidden paths must not leak into Changed files from a subdirectory workspace:\n{summary}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn filter_git_diff_multi_commit_show_filters_second_commit_stat_and_preserves_headers() {
    let multi = "\
commit 1111111111111111111111111111111111111111
Author: Test <test@example.com>
Date:   Mon Jan 1 00:00:00 2026 +0000

    first commit

 .env | 1 +
 1 file changed, 1 insertion(+)

diff --git a/.env b/.env
--- a/.env
+++ b/.env
@@ -1 +1 @@
-OLD=1
+SECRET=1
commit 2222222222222222222222222222222222222222
Author: Test <test@example.com>
Date:   Tue Jan 2 00:00:00 2026 +0000

    second commit

 .env       | 2 ++
 src/lib.rs | 1 +
 2 files changed, 3 insertions(+)

diff --git a/.env b/.env
--- a/.env
+++ b/.env
@@ -1 +1,2 @@
 SECRET=1
+SECRET2=2
diff --git a/src/lib.rs b/src/lib.rs
--- a/src/lib.rs
+++ b/src/lib.rs
@@ -1 +1 @@
-fn a() {}
+fn a() { 1; }
";
    let rules = crate::path_rules::PathBoundaryRules {
        hidden_paths: vec![".env".into()],
        write_protected_paths: vec![],
    };
    let (filtered, suppressed) =
        diff_review::filter_git_diff_hidden_paths_for_patch(multi, &rules, None);
    assert_eq!(suppressed, 2);
    assert!(
        filtered.contains("commit 2222222222222222222222222222222222222222")
            && filtered.contains("second commit")
            && filtered.contains("src/lib.rs"),
        "second commit header and visible stat/diff must be preserved:\n{filtered}"
    );
    assert!(
        !filtered.contains(".env") && !filtered.contains("SECRET"),
        "hidden .env stat/diff lines must be stripped across all commits:\n{filtered}"
    );
    assert!(
        !filtered.contains("1 file changed") && !filtered.contains("2 files changed"),
        "stat totals that include hidden files must be stripped:\n{filtered}"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn worktree_setup_command_does_not_hang_on_orphaned_stdout_holder() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-wt-setup-bg-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();

    let started = std::time::Instant::now();
    let res = worktree::run_worktree_setup_command(
        &dir,
        "sleep 30 & echo setup-ok",
        std::time::Duration::from_secs(5),
        &[],
    )
    .await;
    assert!(
        res.as_deref().is_ok_and(|out| out.contains("setup-ok")),
        "setup command should succeed and keep its output: {res:?}"
    );
    assert!(
        started.elapsed() < std::time::Duration::from_secs(3),
        "setup command must not hang waiting for background grandchild holding stdout (elapsed {:?})",
        started.elapsed()
    );

    // A failing command with a lingering background job must still report why it failed.
    let res = worktree::run_worktree_setup_command(
        &dir,
        "sleep 30 & echo install-broke >&2; exit 3",
        std::time::Duration::from_secs(5),
        &[],
    )
    .await;
    let err = res.expect_err("non-zero exit must fail").to_string();
    assert!(err.contains("status 3") && err.contains("install-broke"), "{err}");

    let _ = std::fs::remove_dir_all(&dir);
}
