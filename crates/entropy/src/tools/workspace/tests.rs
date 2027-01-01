use super::git_snapshot::GitBashSnapshot;
#[cfg(unix)]
use super::git_snapshot::read_bounded_child_stdout;
#[cfg(unix)]
use super::path_resolver::write_file_contained;
use super::*;
use std::future::Future;
use std::pin::Pin;

#[cfg(unix)]
#[test]
fn write_file_contained_rejects_fifo_and_masks_special_mode_bits() {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt as _;
    use std::os::unix::fs::PermissionsExt as _;

    let dir = std::env::temp_dir().join(format!(
        "entropy-wfc-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let canon_dir = std::fs::canonicalize(&dir).unwrap();

    // 1. FIFO target must be rejected with InvalidInput ("not a regular file").
    let fifo = canon_dir.join("pipe.fifo");
    let fifo_c = CString::new(fifo.as_os_str().as_bytes()).unwrap();
    // SAFETY: valid NUL-terminated path and mode for mkfifo.
    let rc = unsafe { libc::mkfifo(fifo_c.as_ptr(), 0o600) };
    assert_eq!(rc, 0, "mkfifo failed: {}", std::io::Error::last_os_error());
    let err = write_file_contained(&canon_dir, &fifo, b"nope", false).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    assert!(
        err.to_string().contains("not a regular file"),
        "unexpected error: {err}"
    );

    // 2. Preserved permissions keep 0o777 bits (e.g. 0o755) while stripping special bits
    //    (setuid/setgid/sticky) so 0o1755 or 0o4755 never copies special bits to the replacement.
    let target = canon_dir.join("script.sh");
    std::fs::write(&target, b"#!/bin/sh\necho old\n").unwrap();
    std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o1755)).unwrap();
    write_file_contained(&canon_dir, &target, b"#!/bin/sh\necho new\n", false).unwrap();
    let mode = std::fs::metadata(&target).unwrap().permissions().mode() & 0o7777;
    assert_eq!(mode, 0o755, "expected 0o755 without sticky/setuid/setgid, got {mode:#o}");
    assert_eq!(std::fs::read(&target).unwrap(), b"#!/bin/sh\necho new\n");

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn apply_lsp_workspace_edit_rolls_back_earlier_files_on_write_failure() {
    struct FailSecondWriteHostFs {
        fail_path: PathBuf,
        written: Mutex<HashMap<PathBuf, String>>,
    }

    impl HostFileSystem for FailSecondWriteHostFs {
        fn read_text_file(
            &self,
            _path: &Path,
        ) -> Pin<Box<dyn Future<Output = Result<Option<String>, String>> + Send + '_>> {
            Box::pin(async { Ok(None) })
        }

        fn write_text_file(
            &self,
            path: &Path,
            content: &str,
        ) -> Pin<Box<dyn Future<Output = Result<bool, String>> + Send + '_>> {
            let path = path.to_path_buf();
            let content = content.to_string();
            Box::pin(async move {
                if path == self.fail_path {
                    return Err("simulated disk full".into());
                }
                std::fs::write(&path, &content).map_err(|e| e.to_string())?;
                self.written
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(path, content);
                Ok(true)
            })
        }
    }

    let dir = std::env::temp_dir().join(format!(
        "entropy-lsp-rb-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let canon_dir = std::fs::canonicalize(&dir).unwrap();

    let file_a = canon_dir.join("a.rs");
    let file_b = canon_dir.join("b.rs");
    std::fs::write(&file_a, "fn foo() {}\n").unwrap();
    std::fs::write(&file_b, "fn call() { foo(); }\n").unwrap();

    let host_fs = Arc::new(FailSecondWriteHostFs {
        fail_path: file_b.clone(),
        written: Mutex::new(HashMap::new()),
    });
    let tracker = Arc::new(FileReadTracker::new());
    tracker.record(&file_a, b"fn foo() {}\n");

    let ws = Workspace::new(
        &[WorkspaceFolder {
            path: canon_dir.clone(),
            writable: true,
        }],
        None,
        true,
    )
    .unwrap()
    .with_host_fs(host_fs)
    .with_read_tracker(Arc::clone(&tracker));

    let ws_edit = crate::lsp::LspWorkspaceEdit::new(vec![
            (
                file_a.clone(),
                vec![crate::lsp::LspTextEdit {
                    start_line: 0,
                    start_char: 3,
                    end_line: 0,
                    end_char: 6,
                    new_text: "bar".into(),
                }],
            ),
            (
                file_b.clone(),
                vec![crate::lsp::LspTextEdit {
                    start_line: 0,
                    start_char: 12,
                    end_line: 0,
                    end_char: 15,
                    new_text: "bar".into(),
                }],
            ),
        ]);

    let (_tx, rx) = watch::channel(false);
    let err = ws
        .apply_lsp_workspace_edit("rename", &ws_edit, 4096, true, rx)
        .await
        .unwrap_err();
    assert!(err.contains("simulated disk full"), "{err}");
    assert!(err.contains("rolled back 1 previously written file"), "{err}");
    assert_eq!(
        std::fs::read_to_string(&file_a).unwrap(),
        "fn foo() {}\n",
        "first file must be rolled back to its original content"
    );
    assert!(
        tracker.is_fresh(&file_a, b"fn foo() {}\n"),
        "read_tracker stamp must be restored to pre-edit content after rollback"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn register_bg_git_snapshot_evicts_true_oldest_entry() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-bg-evict-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let ws = Workspace::new(
        &[WorkspaceFolder {
            path: dir.clone(),
            writable: true,
        }],
        None,
        true,
    )
    .unwrap();

    let mk_snap = || GitBashSnapshot {
        git_root: dir.clone(),
        canon_workspace: dir.clone(),
        snapshot_started_at: std::time::SystemTime::now(),
        pre_dirty: HashSet::new(),
        pre_untracked: HashSet::new(),
        pre_file_bytes: HashMap::new(),
        total_pre_bytes: 0,
    };

    for i in 0..18 {
        let ckpt = Arc::new(CheckpointRecorder::new(i, "bg"));
        ws.register_bg_git_snapshot(format!("bg-{i}"), mk_snap(), ckpt);
    }

    let map = ws.bg_git_snapshots.lock().unwrap();
    assert_eq!(map.len(), 16);
    assert!(!map.contains_key("bg-0"), "oldest entry bg-0 must be evicted");
    assert!(!map.contains_key("bg-1"), "second-oldest entry bg-1 must be evicted");
    for i in 2..18 {
        assert!(map.contains_key(&format!("bg-{i}")), "bg-{i} should remain");
    }
    drop(map);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn bg_list_and_unknown_id_do_not_mask_external_edits_and_file_glob_does_not_prune_dir() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-bg-refresh-walk-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("app.local/src")).unwrap();
    let tracked = dir.join("tracked.txt");
    std::fs::write(&tracked, "original\n").unwrap();
    std::fs::write(dir.join("app.local/src/lib.rs"), "pub fn ok() {}\n").unwrap();
    std::fs::write(dir.join("notes.local"), "secret\n").unwrap();

    let runner: Arc<dyn CommandRunner> = Arc::new(crate::LocalShellRunner::new(&dir));
    let ws = Workspace::new(
        &[WorkspaceFolder {
            path: dir.clone(),
            writable: true,
        }],
        Some(runner),
        true,
    )
    .unwrap()
    .with_path_rules(crate::path_rules::PathBoundaryRules::new(
        vec!["*.local".into()],
        vec![],
    ));

    let (_tx, rx) = watch::channel(false);
    // 1. Read tracked file, modify it externally, then run `bg="list"` and `bg="output:bg_999"`.
    let _ = ws.run("read", r#"{"path":"tracked.txt"}"#, rx.clone()).await;
    std::fs::write(&tracked, "externally edited\n").unwrap();
    let _ = ws.run("bash", r#"{"bg":"list"}"#, rx.clone()).await;
    let _ = ws.run("bash", r#"{"bg":"output:bg_999"}"#, rx.clone()).await;
    let edit_out = ws
        .run(
            "edit",
            r#"{"path":"tracked.txt","old_text":"original","new_text":"clobber"}"#,
            rx.clone(),
        )
        .await;
    assert!(
        edit_out.contains("modified on disk") || edit_out.contains("changed on disk") || edit_out.contains("Error:"),
        "bg=\"list\"/unknown-id must not clear stale-file detection: {edit_out}"
    );

    // 2. Non-directory file glob `*.local` must hide `notes.local` without pruning `app.local/src/lib.rs`.
    let glob_out = ws.run("glob", r#"{"pattern":"**/*.rs"}"#, rx).await;
    assert!(
        glob_out.contains("app.local/src/lib.rs"),
        "file glob *.local must not prune directory app.local/: {glob_out}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn allowed_read_files_respects_hidden_paths_for_workspace_and_symlinks() {
    let base = std::env::temp_dir().join(format!(
        "entropy-allowed-read-hidden-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    let ws_dir = base.join("ws");
    let ext_dir = base.join("ext");
    let skill_dir = ws_dir.join(".claude").join("skills").join("demo");
    std::fs::create_dir_all(&skill_dir).unwrap();
    std::fs::create_dir_all(&ext_dir).unwrap();
    let local_skill = skill_dir.join("SKILL.md");
    let ext_skill = ext_dir.join("SKILL.md");
    std::fs::write(&local_skill, "LOCAL_SKILL_SECRET\n").unwrap();
    std::fs::write(&ext_skill, "GLOBAL_SKILL_OK\n").unwrap();

    #[cfg(unix)]
    let hidden_symlink = {
        let link = ws_dir.join(".claude").join("linked-skill.md");
        std::os::unix::fs::symlink(&ext_skill, &link).unwrap();
        link
    };

    let ws = Workspace::new(
        &[WorkspaceFolder {
            path: ws_dir.clone(),
            writable: true,
        }],
        None,
        true,
    )
    .unwrap()
    .with_path_rules(crate::path_rules::PathBoundaryRules::new(
        vec![".claude/**".into()],
        vec![],
    ))
    .with_allowed_read_files([local_skill.clone(), ext_skill.clone()]);

    let (tx, _rx) = watch::channel(false);
    // Workspace-local file in `allowed_read_files` must still respect `hidden_paths`.
    let local_res = ws
        .run(
            "read",
            &serde_json::json!({"path": ".claude/skills/demo/SKILL.md"}).to_string(),
            tx.subscribe(),
        )
        .await;
    assert!(
        local_res.contains("hidden path rule") && !local_res.contains("LOCAL_SKILL_SECRET"),
        "workspace-local allowlisted file must obey hidden_paths: {local_res}"
    );

    // External file remains readable via its external path.
    let ext_res = ws
        .run(
            "read",
            &serde_json::json!({"path": ext_skill.to_string_lossy()}).to_string(),
            tx.subscribe(),
        )
        .await;
    assert!(
        ext_res.contains("GLOBAL_SKILL_OK"),
        "external allowlisted file should be readable directly: {ext_res}"
    );

    // Accessing the external allowlisted file via a symlink inside a hidden dir must be refused.
    #[cfg(unix)]
    {
        let _ = hidden_symlink;
        let sym_res = ws
            .run(
                "read",
                &serde_json::json!({"path": ".claude/linked-skill.md"}).to_string(),
                tx.subscribe(),
            )
            .await;
        assert!(
            sym_res.contains("hidden path rule") && !sym_res.contains("GLOBAL_SKILL_OK"),
            "symlink inside hidden_paths pointing to allowed_read_files must be refused: {sym_res}"
        );
    }

    let _ = std::fs::remove_dir_all(&base);
}

#[cfg(unix)]
#[tokio::test]
async fn read_bounded_child_stdout_handles_success_nonzero_and_oversized() {
    let spawn = |script: &str| {
        let mut cmd = tokio::process::Command::new("sh");
        cmd.args(["-c", script])
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .process_group(0);
        cmd.spawn().unwrap()
    };

    let ok = read_bounded_child_stdout(spawn("printf ok"), 1024, Duration::from_secs(5)).await;
    assert_eq!(ok.as_deref(), Some(b"ok".as_slice()));

    let nonzero =
        read_bounded_child_stdout(spawn("printf err; exit 1"), 1024, Duration::from_secs(5))
            .await;
    assert!(nonzero.is_none());

    let oversized =
        read_bounded_child_stdout(spawn("printf 0123456789"), 4, Duration::from_secs(5)).await;
    assert!(oversized.is_none());
}

#[cfg(unix)]
#[tokio::test]
async fn background_bash_records_undo_checkpoint_on_exit_without_followup_bash_call() {
    let base = std::env::temp_dir().join(format!(
        "entropy-bg-ckpt-exit-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    let git = |args: &[&str]| {
        let out = std::process::Command::new("git")
            .args(args)
            .current_dir(&base)
            .env("GIT_AUTHOR_NAME", "Test")
            .env("GIT_AUTHOR_EMAIL", "test@example.com")
            .env("GIT_COMMITTER_NAME", "Test")
            .env("GIT_COMMITTER_EMAIL", "test@example.com")
            .output()
            .expect("git");
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    };
    git(&["init", "-q"]);
    let target = base.join("tracked.txt");
    std::fs::write(&target, "original\n").unwrap();
    git(&["add", "tracked.txt"]);
    git(&["commit", "-q", "-m", "init"]);

    let ckpt = Arc::new(CheckpointRecorder::new(0, "bg edit"));
    let runner: Arc<dyn CommandRunner> = Arc::new(crate::LocalShellRunner::new(&base));
    let ws = Workspace::new(
        &[WorkspaceFolder {
            path: base.clone(),
            writable: true,
        }],
        Some(runner),
        true,
    )
    .unwrap()
    .with_checkpoint(Arc::clone(&ckpt));
    let (_tx, rx) = watch::channel(false);

    let res = ws
        .run(
            "bash",
            &serde_json::json!({
                "command": "sleep 0.3 && printf 'mutated\\n' > tracked.txt",
                "background": true
            })
            .to_string(),
            rx,
        )
        .await;
    assert!(res.contains("bg_"), "expected background job id: {res}");

    // Wait for the background job to finish WITHOUT issuing any follow-up `bash` tool call.
    let mut exit_rx = ws
        .background_processes
        .subscribe_exit("bg_1")
        .expect("bg_1 exit watch");
    tokio::time::timeout(Duration::from_secs(5), exit_rx.wait_for(|&done| done))
        .await
        .expect("background job timed out")
        .expect("exit watch closed");
    assert!(ws.background_processes.is_finished("bg_1"));

    // Flush finished background snapshots (as `run_turn` does before turn end).
    ws.flush_finished_bg_git_snapshots().await;
    assert_eq!(std::fs::read_to_string(&target).unwrap(), "mutated\n");

    let finished = ckpt
        .take_finish()
        .expect("background bash edit must be recorded in checkpoint without follow-up bash call");
    finished.restore().unwrap();
    assert_eq!(std::fs::read_to_string(&target).unwrap(), "original\n");

    let _ = std::fs::remove_dir_all(&base);
}

#[cfg(unix)]
#[tokio::test]
async fn finished_background_jobs_are_announced_once_on_next_tool_result() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-bg-notice-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let runner: Arc<dyn CommandRunner> = Arc::new(crate::LocalShellRunner::new(&dir));
    let ws = Workspace::new(
        &[WorkspaceFolder {
            path: dir.clone(),
            writable: true,
        }],
        Some(runner),
        true,
    )
    .unwrap();
    let run = |args: serde_json::Value| {
        let (_tx, rx) = watch::channel(false);
        let ws = &ws;
        async move { ws.run("bash", &args.to_string(), rx).await }
    };
    let wait_exit = |id: &'static str| {
        let mut exit_rx = ws
            .background_processes
            .subscribe_exit(id)
            .expect("exit watch");
        async move {
            tokio::time::timeout(Duration::from_secs(5), exit_rx.wait_for(|&d| d))
                .await
                .expect("background job timed out")
                .expect("exit watch closed");
        }
    };

    // Nothing finished yet: no notice.
    let started =
        run(serde_json::json!({"command": "sleep 0.3; exit 3", "background": true})).await;
    assert!(started.contains("bg_1"), "{started}");
    assert!(!started.contains("bg=output:bg_1]"), "{started}");
    wait_exit("bg_1").await;

    // The next (unrelated) tool result carries exactly one notice.
    let next = run(serde_json::json!({"command": "echo hi"})).await;
    assert!(
        next.contains("[bg_1 exited 3: sleep 0.3; exit 3 — bg=output:bg_1]"),
        "{next}"
    );
    let again = run(serde_json::json!({"command": "echo hi"})).await;
    assert!(
        !again.contains("bg=output:bg_1]"),
        "must notify only once: {again}"
    );

    // A job whose exit the model already read via `bg=wait` is not announced again.
    run(serde_json::json!({"command": "sleep 0.2", "background": true})).await;
    let waited = run(serde_json::json!({"bg": "wait:bg_2", "timeout": 5})).await;
    assert!(waited.contains("exited"), "{waited}");
    assert!(!waited.contains("bg=output:bg_2]"), "{waited}");
    let after = run(serde_json::json!({"command": "echo hi"})).await;
    assert!(!after.contains("bg=output:bg_2]"), "{after}");
    let _ = std::fs::remove_dir_all(&dir);
}
