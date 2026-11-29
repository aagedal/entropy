use super::*;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use serde_json::{Value, json};
use tokio::sync::watch;

fn workspace(name: &str) -> (PathBuf, Workspace) {
    let root = std::env::temp_dir().join(format!("entropy-tools-{name}-{}", std::process::id()));
    let main = root.join("app");
    let docs = root.join("docs");
    std::fs::create_dir_all(main.join("src")).unwrap();
    std::fs::create_dir_all(&docs).unwrap();
    std::fs::write(main.join("src/lib.rs"), "fn one() {}\nfn two() {}\n").unwrap();
    std::fs::write(main.join(".gitignore"), "target/\n").unwrap();
    std::fs::create_dir_all(main.join("target")).unwrap();
    std::fs::write(main.join("target/out.rs"), "fn one() {}\n").unwrap();
    std::fs::write(docs.join("guide.md"), "# Guide\n").unwrap();
    std::fs::write(root.join("secret.txt"), "key").unwrap();
    let folders = [
        WorkspaceFolder { path: main, writable: true },
        WorkspaceFolder { path: docs, writable: false },
    ];
    (root.clone(), Workspace::new(&folders, None, true).unwrap())
}

async fn run(ws: &Workspace, name: &str, args: Value) -> String {
    ws.run(name, &args.to_string(), watch::channel(false).1).await
}

#[tokio::test]
async fn reads_only_inside_the_project() {
    let (root, ws) = workspace("read");
    let full = run(&ws, "read", json!({"path": "src/lib.rs"})).await;
    assert!(full.starts_with("[src/lib.rs — lines 1–2 of 2 (complete file)]\n"), "{full}");
    assert!(full.contains("  2 | fn two() {}"), "{full}");

    let slice = run(&ws, "read", json!({"path": "src/lib.rs", "offset": 2})).await;
    assert!(slice.starts_with("[src/lib.rs — lines 2–2 of 2 (end of file)]\n"), "{slice}");
    assert!(run(&ws, "read", json!({"path": root.join("docs/guide.md")})).await.contains("# Guide"));
    assert!(run(&ws, "read", json!({"path": "../secret.txt"})).await.contains("outside the project's folders"));
    assert!(run(&ws, "read", json!({"path": "src"})).await.contains("lib.rs"));
    std::fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn read_stops_at_line_boundary_with_continuation_and_inline_line_truncation() {
    let (root, ws) = workspace("read-budget");
    let content: String = (1..=100)
        .map(|i| format!("    <div class=\"row-{i:03}\">payload-{i:03}</div>\n"))
        .collect();
    std::fs::write(root.join("app/presentation.html"), &content).unwrap();

    // Small byte budget forces clean line-boundary stop with exact continuation offset.
    let page1 = ws
        .run_streaming_for_call(
            "c_read_1",
            "read",
            &json!({"path": "presentation.html"}).to_string(),
            Some(1_000),
            watch::channel(false).1,
            None,
        )
        .await;
    assert!(page1.starts_with("[presentation.html — lines 1–"), "{page1}");
    assert!(page1.contains("truncated at byte budget; call read(path=\"presentation.html\", offset="), "{page1}");
    // Must NEVER middle-chop via `clip()` or offload to temp file.
    assert!(!page1.contains("characters cut"), "{page1}");
    assert!(!page1.contains("entropy-out-"), "{page1}");
    // Delimiter keeps HTML indentation clean and distinct from line numbers.
    assert!(page1.contains("  1 |     <div class=\"row-001\">"), "{page1}");

    // Extract exact continuation offset from header and verify seamless resume.
    let next_offset: usize = page1
        .split("offset=")
        .nth(1)
        .unwrap()
        .split(')')
        .next()
        .unwrap()
        .parse()
        .unwrap();
    let page2 = ws
        .run_streaming_for_call(
            "c_read_2",
            "read",
            &json!({"path": "presentation.html", "offset": next_offset}).to_string(),
            Some(1_000),
            watch::channel(false).1,
            None,
        )
        .await;
    assert!(page2.starts_with(&format!("[presentation.html — lines {next_offset}–")), "{page2}");
    assert!(page2.contains(&format!("row-{next_offset:03}")), "{page2}");

    // Overlong single line must be truncated inline with NO embedded newline.
    let long_line = format!("{}{}", "A".repeat(1_500), "B".repeat(1_500));
    std::fs::write(root.join("app/long.txt"), format!("{long_line}\nsecond\n")).unwrap();
    let long_read = run(&ws, "read", json!({"path": "long.txt"})).await;
    let out_lines: Vec<&str> = long_read.lines().collect();
    // Header + 2 lines = exactly 3 lines total (no embedded newline from single-line truncation!).
    assert_eq!(out_lines.len(), 3, "unexpected newlines in:\n{long_read}");
    assert!(out_lines[1].contains(" … [") && out_lines[1].contains(" chars omitted] … "), "{}", out_lines[1]);
    assert!(out_lines[2].contains("  2 | second"), "{}", out_lines[2]);

    std::fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn changes_only_writable_folders() {
    let (root, ws) = workspace("write");
    assert!(
        run(&ws, "write", json!({"path": "src/new/mod.rs", "content": "a\nb\n"}))
            .await
            .starts_with("Created src/new/mod.rs (2 lines)")
    );
    assert!(run(&ws, "write", json!({"path": root.join("docs/x.md"), "content": "x"})).await.contains("read-only folder"));
    assert!(run(&ws, "write", json!({"path": "../escape.txt", "content": "x"})).await.contains("outside"));
    assert!(!root.join("escape.txt").exists());
    std::fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn edits_exact_multi_and_returns_diff() {
    let (root, ws) = workspace("edit");
    let edit = |old: &str, new: &str, all: bool| {
        json!({"path": "src/lib.rs", "old_string": old, "new_string": new, "replace_all": all})
    };
    assert!(run(&ws, "edit", edit("fn ", "pub fn ", false)).await.contains("appears 2 times"));
    let res = run(&ws, "edit", edit("fn two", "fn second", false)).await;
    assert!(res.starts_with("Edited src/lib.rs (1 replacement)."), "{res}");
    assert!(res.contains("-fn two() {}") && res.contains("+fn second() {}"), "{res}");

    let multi = run(
        &ws,
        "edit",
        json!({
            "path": "src/lib.rs",
            "edits": [
                {"old_string": "fn one()", "new_string": "pub fn one()"},
                {"old_string": "fn second()", "new_string": "pub fn second()"}
            ]
        }),
    )
    .await;
    assert!(multi.starts_with("Edited src/lib.rs (2 replacements)."), "{multi}");
    assert_eq!(
        std::fs::read_to_string(root.join("app/src/lib.rs")).unwrap(),
        "pub fn one() {}\npub fn second() {}\n"
    );
    std::fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn searches_skip_ignored_files() {
    let (root, ws) = workspace("search");
    assert_eq!(run(&ws, "glob", json!({"pattern": "*.rs"})).await, "src/lib.rs\n");
    let all = run(&ws, "glob", json!({"pattern": "*"})).await;
    assert!(all.contains("src/lib.rs"), "expected src/lib.rs in {all}");
    assert!(!all.contains("ignored"), "glob('*') must respect .gitignore, got: {all}");
    assert_eq!(run(&ws, "grep", json!({"pattern": "fn one"})).await, "src/lib.rs:1: fn one() {}\n");
    let inc = run(&ws, "grep", json!({"pattern": ".", "include": "*"})).await;
    assert!(!inc.contains("ignored"), "grep(include='*') must respect .gitignore, got: {inc}");
    assert!(run(&ws, "grep", json!({"pattern": "Guide", "path": root.join("docs")})).await.contains("guide.md:1: # Guide"));
    std::fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn refuses_what_the_project_turned_off() {
    let (root, _) = workspace("off");
    let ws = Workspace::new(&[WorkspaceFolder { path: root.join("app"), writable: true }], None, false).unwrap();
    let names: Vec<String> = ws.definitions().iter().map(|t| t["function"]["name"].as_str().unwrap().to_string()).collect();
    assert_eq!(names, ["read", "glob", "grep"]);
    assert!(run(&ws, "bash", json!({"command": "ls"})).await.contains("no tool called `bash`"));
    assert!(run(&ws, "write", json!({"path": "x", "content": ""})).await.contains("no tool called"));
    std::fs::remove_dir_all(root).ok();
}

#[cfg(unix)]
#[tokio::test]
async fn dangling_symlinks_cannot_escape_project_on_write() {
    let (root, ws) = workspace("symlink-escape");
    let outside = root.join("outside-new.txt");
    let abs_link = root.join("app/abs-link");
    let rel_link = root.join("app/rel-link");
    std::os::unix::fs::symlink(&outside, &abs_link).unwrap();
    std::os::unix::fs::symlink("../outside-rel.txt", &rel_link).unwrap();
    assert!(run(&ws, "write", json!({"path": "abs-link", "content": "pwn"})).await.starts_with("Error:"));
    assert!(!outside.exists());
    assert!(run(&ws, "write", json!({"path": "rel-link", "content": "pwn"})).await.starts_with("Error:"));
    assert!(!root.join("outside-rel.txt").exists());
    std::fs::remove_dir_all(root).ok();
}

#[test]
fn clips_long_text_at_both_ends() {
    let text = "a".repeat(100) + &"b".repeat(100);
    let clipped = clip(&text, 30);
    assert!(clipped.starts_with("aaaaaaaaaaaaaaaaaaaa\n…") && clipped.ends_with("bbbbbbbbbb"), "{clipped}");
}

#[test]
fn inline_output_cap_scales_with_context_window() {
    let cap_32k = inline_output_cap(32_768);
    let cap_64k = inline_output_cap(65_536);
    assert!((8_000..=12_000).contains(&cap_32k), "32k cap was {cap_32k}");
    assert!((16_000..=24_000).contains(&cap_64k), "64k cap was {cap_64k}");
    assert!(cap_64k > cap_32k);
}

#[tokio::test]
async fn offloads_large_output_and_allows_readonly_read_and_grep() {
    let (root, ws) = workspace("offload");
    let lines: Vec<String> = (1..=600)
        .map(|i| format!("line-{i:04}: payload needle-{i}"))
        .collect();
    let big = lines.join("\n") + "\n";
    let call_id = format!("test_offload_{}", std::process::id());
    let offloaded = offload_if_large(&big, &call_id, 1_000);
    assert!(offloaded.contains("entropy-out-"), "{offloaded}");
    assert!(offloaded.contains("saved to "), "{offloaded}");

    let path = std::fs::canonicalize(
        std::env::temp_dir().join(format!("entropy-out-{call_id}.txt")),
    )
    .unwrap();
    // Workspace read and grep can inspect the offloaded file.
    let read_res = run(&ws, "read", json!({"path": path, "offset": 250, "limit": 5})).await;
    assert!(read_res.contains("line-0250: payload needle-250"), "{read_res}");
    let grep_res = run(&ws, "grep", json!({"pattern": "needle-0?333", "path": path})).await;
    assert!(grep_res.contains("needle-333"), "{grep_res}");
    // Writing to an offloaded temp file is still forbidden.
    let write_res = run(&ws, "write", json!({"path": path, "content": "nope"})).await;
    assert!(write_res.starts_with("Error:"), "{write_res}");

    let _ = std::fs::remove_file(&path);
    std::fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn post_edit_check_appends_error_tail_only_on_failure() {
    let (root, _) = workspace("postcheck");
    let main = root.join("app");
    let runner = Arc::new(LocalShellRunner::new(&main));
    let folders = [WorkspaceFolder { path: main.clone(), writable: true }];

    // Failing check appends concise tail.
    let ws_fail = Workspace::new(&folders, Some(runner.clone()), true)
        .unwrap()
        .with_post_edit_check("echo 'err line 1' && exit 1", Duration::from_secs(5));
    let res = run(
        &ws_fail,
        "edit",
        json!({"path": "src/lib.rs", "old_string": "fn two() {}", "new_string": "fn two_b() {}"}),
    )
    .await;
    assert!(res.contains("Edited src/lib.rs"), "{res}");
    assert!(res.contains("[Post-edit check failed (exit code 1)]"), "{res}");
    assert!(res.contains("err line 1"), "{res}");

    // Passing check appends nothing.
    let ws_ok = Workspace::new(&folders, Some(runner), true)
        .unwrap()
        .with_post_edit_check("echo 'all good'", Duration::from_secs(5));
    let res_ok = run(
        &ws_ok,
        "edit",
        json!({"path": "src/lib.rs", "old_string": "fn two_b() {}", "new_string": "fn two_c() {}"}),
    )
    .await;
    assert!(!res_ok.contains("Post-edit check"), "{res_ok}");

    std::fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn stale_file_guard_rejects_edit_after_external_modification() {
    let (root, ws) = workspace("stale-guard");
    let file = root.join("app/src/lib.rs");

    // 1. Agent reads the file -> tracker records stamp.
    let read_out = run(&ws, "read", json!({"path": "src/lib.rs"})).await;
    assert!(read_out.contains("fn one()"));

    // 2. Agent's own consecutive edits succeed because tracker updates after each edit.
    let edit1 = run(
        &ws,
        "edit",
        json!({"path": "src/lib.rs", "old_string": "fn one() {}", "new_string": "fn one_v2() {}"}),
    )
    .await;
    assert!(edit1.starts_with("Edited src/lib.rs"), "{edit1}");

    // 3. External modification (e.g. user edit or `git checkout`) invalidates the recorded stamp.
    std::fs::write(&file, "fn one_v2() {}\nfn two() {}\nfn external() {}\n").unwrap();

    let stale_edit = run(
        &ws,
        "edit",
        json!({"path": "src/lib.rs", "old_string": "fn two() {}", "new_string": "fn two_v2() {}"}),
    )
    .await;
    assert!(stale_edit.contains("changed on disk since you last read it"), "{stale_edit}");

    let stale_write = run(
        &ws,
        "write",
        json!({"path": "src/lib.rs", "content": "clobbered\n"}),
    )
    .await;
    assert!(stale_write.contains("changed on disk since you last read it"), "{stale_write}");

    // 4. Re-reading refreshes the stamp so editing succeeds again.
    let _ = run(&ws, "read", json!({"path": "src/lib.rs"})).await;
    let fresh_edit = run(
        &ws,
        "edit",
        json!({"path": "src/lib.rs", "old_string": "fn two() {}", "new_string": "fn two_v2() {}"}),
    )
    .await;
    assert!(fresh_edit.starts_with("Edited src/lib.rs"), "{fresh_edit}");

    std::fs::remove_dir_all(root).ok();
}

#[test]
fn replay_policy_defaults_unsafe_except_readonly_tools() {
    assert_eq!(replay_policy("read"), ReplayPolicy::Safe);
    assert_eq!(replay_policy("glob"), ReplayPolicy::Safe);
    assert_eq!(replay_policy("grep"), ReplayPolicy::Safe);
    assert_eq!(replay_policy("subagent"), ReplayPolicy::Safe);
    assert_eq!(replay_policy("mcp_discover"), ReplayPolicy::Safe);

    assert_eq!(replay_policy("edit"), ReplayPolicy::Unsafe);
    assert_eq!(replay_policy("write"), ReplayPolicy::Unsafe);
    assert_eq!(replay_policy("bash"), ReplayPolicy::Unsafe);
    assert_eq!(replay_policy("unknown_custom_tool"), ReplayPolicy::Unsafe);

    let runner = Arc::new(LocalShellRunner::new(std::env::temp_dir()));
    let reg = CustomToolRegistry::new(
        vec![
            crate::config::CustomToolConfig {
                name: "status".into(),
                description: "read-only status".into(),
                command: "echo ok".into(),
                read_only: true,
                parameters: None,
            },
            crate::config::CustomToolConfig {
                name: "deploy".into(),
                description: "deploy".into(),
                command: "echo deploy".into(),
                read_only: false,
                parameters: None,
            },
        ],
        runner,
    );
    assert_eq!(reg.replay_policy("status"), ReplayPolicy::Safe);
    assert_eq!(reg.replay_policy("deploy"), ReplayPolicy::Unsafe);
}
