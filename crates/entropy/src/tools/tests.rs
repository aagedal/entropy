use super::*;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use serde_json::{Value, json};
use tokio::sync::watch;

fn workspace(name: &str) -> (PathBuf, Workspace) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let root = std::env::temp_dir().join(format!(
        "entropy-tools-{name}-{}-{seq}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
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
    assert!(full.starts_with("[src/lib.rs: lines 1–2 of 2 (complete file)]\n"), "{full}");
    assert!(full.contains("fn two() {}"), "{full}");
    assert!(!full.contains("  2 | "), "raw read should not prepend line-number gutters:\n{full}");

    let slice = run(&ws, "read", json!({"path": "src/lib.rs", "offset": 2})).await;
    assert!(slice.starts_with("[src/lib.rs: lines 2–2 of 2 (end of file)]\n"), "{slice}");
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
    assert!(page1.starts_with("[presentation.html: lines 1–"), "{page1}");
    assert!(page1.contains("truncated at byte budget; use offset="), "{page1}");
    // Must NEVER middle-chop via `clip()` or offload to temp file.
    assert!(!page1.contains("chars omitted"), "{page1}");
    assert!(!page1.contains("entropy-out-"), "{page1}");
    // Raw lines preserve exact HTML indentation without per-line number gutters.
    assert!(page1.contains("\n    <div class=\"row-001\">"), "{page1}");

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
    assert!(page2.starts_with(&format!("[presentation.html: lines {next_offset}–")), "{page2}");
    assert!(page2.contains(&format!("row-{next_offset:03}")), "{page2}");

    // Overlong single line must be truncated inline with NO embedded newline.
    let long_line = format!("{}{}", "A".repeat(1_500), "B".repeat(1_500));
    std::fs::write(root.join("app/long.txt"), format!("{long_line}\nsecond\n")).unwrap();
    let long_read = run(&ws, "read", json!({"path": "long.txt"})).await;
    let out_lines: Vec<&str> = long_read.lines().collect();
    // Header + 2 lines = exactly 3 lines total (no embedded newline from single-line truncation!).
    assert_eq!(out_lines.len(), 3, "unexpected newlines in:\n{long_read}");
    assert!(out_lines[1].contains(" … [") && out_lines[1].contains(" chars omitted] … "), "{}", out_lines[1]);
    assert_eq!(out_lines[2], "second");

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
    // A leading `./` must not turn the glob into a literal that never matches.
    assert_eq!(run(&ws, "glob", json!({"pattern": "./src/*.rs"})).await, "src/lib.rs\n");
    assert_eq!(
        run(&ws, "grep", json!({"pattern": "fn one", "include": "./src/*.rs"})).await,
        "src/lib.rs:1: fn one() {}\n"
    );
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
    let cap_16k = inline_output_cap(16_384);
    let cap_32k = inline_output_cap(32_768);
    let cap_64k = inline_output_cap(65_536);
    assert!((4_000..=6_000).contains(&cap_16k), "16k cap was {cap_16k}");
    assert!((8_000..=12_000).contains(&cap_32k), "32k cap was {cap_32k}");
    assert!((16_000..=24_000).contains(&cap_64k), "64k cap was {cap_64k}");
    assert!(cap_64k > cap_32k && cap_32k > cap_16k);
    assert!(subagent_inline_output_cap(65_536) < cap_64k);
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
    assert!(
        offloaded.contains("(lines ") && offloaded.contains("offset=") && offloaded.contains("limit="),
        "expected omitted line span and read offset hint: {offloaded}"
    );
    // Verify the suggested offset points directly to the first omitted line (after the inline head).
    let off_marker = "offset=";
    let off_pos = offloaded.find(off_marker).unwrap() + off_marker.len();
    let suggested_offset: usize = offloaded[off_pos..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect::<String>()
        .parse()
        .unwrap();
    assert!(
        suggested_offset > 1 && suggested_offset < 600,
        "suggested_offset should point into the omitted middle, got {suggested_offset}: {offloaded}"
    );

    let saved_marker = "lines) saved to ";
    let saved_start = offloaded.find(saved_marker).unwrap() + saved_marker.len();
    let saved_end = offloaded[saved_start..].find(" — ").unwrap() + saved_start;
    let path = std::fs::canonicalize(PathBuf::from(&offloaded[saved_start..saved_end])).unwrap();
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
        .with_post_edit_check("echo err line 1 && exit 1", Duration::from_secs(5));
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
        .with_post_edit_check("echo all good", Duration::from_secs(5));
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
    assert_eq!(replay_policy("subagent"), ReplayPolicy::Unsafe);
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

#[tokio::test]
async fn grep_supports_context_hunks_and_files_only() {
    let (root, ws) = workspace("grep-ctx");
    let app = root.join("app");
    std::fs::write(
        app.join("src/a.rs"),
        "line1\nmatch_first\nline3\nline4\nline5\nline6\nmatch_second\nline8\n",
    )
    .unwrap();
    std::fs::write(app.join("src/b.rs"), "intro\nmatch_only\noutro\n").unwrap();

    // `files_only: true` returns sorted file paths with exact match counts.
    let files = run(&ws, "grep", json!({"pattern": "match_", "files_only": true})).await;
    assert_eq!(files, "src/a.rs (2 matches)\nsrc/b.rs (1 match)\n");

    // `context: 1` emits `-` for context lines, `:` for matches, and `--` between disjoint hunks.
    let ctx1 = run(
        &ws,
        "grep",
        json!({"pattern": "match_", "path": "src/a.rs", "context": 1}),
    )
    .await;
    assert_eq!(
        ctx1,
        "src/a.rs:1- line1\n\
         src/a.rs:2: match_first\n\
         src/a.rs:3- line3\n\
         --\n\
         src/a.rs:6- line6\n\
         src/a.rs:7: match_second\n\
         src/a.rs:8- line8\n"
    );

    // Larger context (`context: 3`) merges overlapping hunks with no `--` separator.
    let ctx3 = run(
        &ws,
        "grep",
        json!({"pattern": "match_", "path": "src/a.rs", "context": 3}),
    )
    .await;
    assert!(!ctx3.contains("--\n"), "overlapping hunks should coalesce:\n{ctx3}");
    assert!(ctx3.contains("src/a.rs:2: match_first\n") && ctx3.contains("src/a.rs:7: match_second\n"));

    std::fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn read_outline_extracts_structural_symbols_across_languages() {
    let (root, ws) = workspace("outline");
    let app = root.join("app");
    std::fs::write(
        app.join("src/engine.rs"),
        "// comment\npub struct Runner {\n    x: usize,\n}\n\nimpl Runner {\n    pub async fn run(&self) {\n        let local = 1;\n    }\n}\n",
    )
    .unwrap();
    std::fs::write(
        app.join("src/app.ts"),
        "export interface Config {\n  url: string;\n}\nexport async function start(cfg: Config) {\n  return cfg;\n}\n",
    )
    .unwrap();
    std::fs::write(
        app.join("src/mod.py"),
        "class Worker:\n    def execute(self):\n        pass\n\nasync def main():\n    pass\n",
    )
    .unwrap();
    std::fs::write(app.join("src/notes.txt"), "plain text without symbols\n").unwrap();

    let rs_out = run(&ws, "read", json!({"path": "src/engine.rs", "outline": true})).await;
    assert!(rs_out.starts_with("[src/engine.rs — 10 lines (outline)]\n"), "{rs_out}");
    assert!(rs_out.contains("L2 pub struct Runner"), "{rs_out}");
    assert!(rs_out.contains("L6 impl Runner"), "{rs_out}");
    assert!(rs_out.contains("  L7 pub async fn run(&self)"), "{rs_out}");
    assert!(!rs_out.contains("let local"), "body statements should be omitted:\n{rs_out}");

    let ts_out = run(&ws, "read", json!({"path": "src/app.ts", "outline": true})).await;
    assert!(ts_out.contains("L1 export interface Config"), "{ts_out}");
    assert!(ts_out.contains("L4 export async function start(cfg: Config)"), "{ts_out}");

    let py_out = run(&ws, "read", json!({"path": "src/mod.py", "outline": true})).await;
    assert!(py_out.contains("L1 class Worker"), "{py_out}");
    assert!(py_out.contains("  L2 def execute(self)"), "{py_out}");
    assert!(py_out.contains("L5 async def main()"), "{py_out}");

    let txt_out = run(&ws, "read", json!({"path": "src/notes.txt", "outline": true})).await;
    assert!(txt_out.contains("no structural outline available"), "{txt_out}");

    std::fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn read_outline_includes_module_docs_and_supports_directory_surveys() {
    let (root, ws) = workspace("dir-outline");
    let app = root.join("app");
    std::fs::create_dir_all(app.join("src/sub")).unwrap();
    std::fs::write(
        app.join("src/engine.rs"),
        "//! Core execution loop and turn runner.\n\npub struct Engine;\npub enum TurnOutcome { Done }\npub fn run_turn() {}\nfn internal_helper() {}\n",
    )
    .unwrap();
    std::fs::write(
        app.join("src/sub/worker.py"),
        "\"\"\"Background task worker module.\"\"\"\n\nclass Worker:\n    pass\n\ndef _private():\n    pass\n",
    )
    .unwrap();
    std::fs::write(
        app.join("src/sub/internal.rs"),
        "//! Internal outline helper.\n\npub(super) fn helper() {}\n",
    )
    .unwrap();

    let single = run(&ws, "read", json!({"path": "src/engine.rs", "outline": true})).await;
    assert!(single.contains("// Core execution loop and turn runner."), "{single}");
    assert!(single.contains("L3 pub struct Engine;"), "{single}");

    let dir_out = run(&ws, "read", json!({"path": "src", "outline": true})).await;
    assert!(dir_out.starts_with("[src/ — 4 source files (directory outline)]\n"), "{dir_out}");
    assert!(dir_out.contains("src/engine.rs (6L)"), "{dir_out}");
    assert!(dir_out.contains("doc: Core execution loop and turn runner."), "{dir_out}");
    assert!(dir_out.contains("pub: struct Engine, enum TurnOutcome, fn run_turn"), "{dir_out}");
    assert!(dir_out.contains("src/sub/worker.py (7L)"), "{dir_out}");
    assert!(dir_out.contains("doc: Background task worker module."), "{dir_out}");
    assert!(dir_out.contains("pub: class Worker"), "{dir_out}");
    assert!(dir_out.contains("src/sub/internal.rs (3L)"), "{dir_out}");
    assert!(dir_out.contains("items: fn helper"), "{dir_out}");

    // Pagination via `offset` starts at the requested 1-based file index and omits earlier files.
    let page2 = ws
        .run_streaming_for_call(
            "c_dir_outline_2",
            "read",
            &json!({"path": "src", "outline": true, "offset": 2}).to_string(),
            Some(4096),
            watch::channel(false).1,
            None,
        )
        .await;
    assert!(page2.contains("starting at file 2"), "{page2}");
    assert!(!page2.contains("src/engine.rs"), "{page2}");
    assert!(page2.contains("src/sub/internal.rs"), "{page2}");

    // Tight byte budget across many files stops cleanly with an `offset=` continuation hint.
    for i in 0..20 {
        std::fs::write(
            app.join(format!("src/extra_{i:02}.rs")),
            format!("//! Extra module number {i:02} for pagination testing.\npub struct ExtraType{i:02};\npub fn extra_fn_{i:02}() {{}}\n"),
        )
        .unwrap();
    }
    let tight = ws
        .run_streaming_for_call(
            "c_dir_outline_tight",
            "read",
            &json!({"path": "src", "outline": true}).to_string(),
            Some(1024),
            watch::channel(false).1,
            None,
        )
        .await;
    assert!(tight.contains("more file(s) omitted"), "{tight}");
    assert!(tight.contains("offset="), "{tight}");

    std::fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn read_outline_prefers_warm_lsp_when_attached() {
    let has_python = std::env::var_os("PATH")
        .map(|p| std::env::split_paths(&p).any(|d| d.join("python3").is_file()))
        .unwrap_or(false);
    if !has_python {
        return;
    }
    let (root, _) = workspace("outline-lsp");
    let app = root.join("app");
    let mock_script = r#"
import json, sys

def read_msg():
    length = None
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        s = line.decode('utf-8', 'replace').strip()
        if not s:
            if length is not None:
                break
            continue
        if s.lower().startswith('content-length:'):
            length = int(s.split(':', 1)[1].strip())
    return json.loads(sys.stdin.buffer.read(length).decode('utf-8'))

def send_msg(obj):
    data = json.dumps(obj).encode('utf-8')
    sys.stdout.buffer.write(f"Content-Length: {len(data)}\r\n\r\n".encode('ascii') + data)
    sys.stdout.buffer.flush()

while True:
    msg = read_msg()
    if msg is None:
        break
    m = msg.get("method")
    if m == "initialize":
        send_msg({"jsonrpc": "2.0", "id": msg["id"], "result": {"capabilities": {"documentSymbolProvider": True}}})
    elif m == "textDocument/documentSymbol":
        send_msg({"jsonrpc": "2.0", "id": msg["id"], "result": [
            {"name": "one", "kind": 12, "range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 11}}},
            {"name": "two", "kind": 12, "range": {"start": {"line": 1, "character": 0}, "end": {"line": 1, "character": 11}}}
        ]})
"#;
    let script_path = root.join("mock_outline_lsp.py");
    std::fs::write(&script_path, mock_script).unwrap();
    let mut servers = std::collections::BTreeMap::new();
    servers.insert(
        "mock-rs".into(),
        crate::lsp::LspServerConfig {
            command: "python3".into(),
            args: vec!["-u".into(), script_path.to_string_lossy().into_owned()],
            extensions: vec!["rs".into()],
            env: std::collections::BTreeMap::new(),
            disabled: false,
        },
    );
    let lsp = Arc::new(crate::lsp::LspManager::new(&app, servers, false));
    let ws = Workspace::new(&[WorkspaceFolder { path: app.clone(), writable: true }], None, true)
        .unwrap()
        .with_lsp(lsp);

    let out = run(&ws, "read", json!({"path": "src/lib.rs", "outline": true})).await;
    assert!(out.starts_with("[src/lib.rs — 2 lines (outline via lsp)]\n"), "{out}");
    assert!(out.contains("L1 fn one") && out.contains("L2 fn two"), "{out}");

    std::fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn allowed_read_files_permits_external_skill_read_only() {
    let (root, _) = workspace("allowed-read");
    let external_dir = root.join("external-skills/deploy");
    std::fs::create_dir_all(&external_dir).unwrap();
    let skill_path = external_dir.join("SKILL.md");
    let sibling_secret = external_dir.join("token.txt");
    std::fs::write(&skill_path, "# Deploy Skill\nStep 1: verify tests.\n").unwrap();
    std::fs::write(&sibling_secret, "secret").unwrap();

    let ws = Workspace::new(
        &[WorkspaceFolder {
            path: root.join("app"),
            writable: true,
        }],
        None,
        true,
    )
    .unwrap()
    .with_allowed_read_files([skill_path.clone()]);

    // Reading the allowlisted external SKILL.md succeeds.
    let read_ok = run(&ws, "read", json!({"path": skill_path})).await;
    assert!(read_ok.contains("Step 1: verify tests."), "{read_ok}");

    // Writing to it is still forbidden.
    let write_err = run(&ws, "write", json!({"path": skill_path, "content": "hijack"})).await;
    assert!(write_err.starts_with("Error:"), "{write_err}");

    // Sibling non-allowlisted files outside the workspace remain blocked.
    let sibling_err = run(&ws, "read", json!({"path": sibling_secret})).await;
    assert!(sibling_err.contains("outside the project's folders"), "{sibling_err}");

    std::fs::remove_dir_all(root).ok();
}

#[cfg(unix)]
#[tokio::test]
async fn background_bash_lifecycle_start_output_list_and_stop() {
    let (root, _) = workspace("bg-bash");
    let app = root.join("app");
    let runner = Arc::new(LocalShellRunner::new(&app));
    let bg_mgr = Arc::new(BackgroundProcessManager::new());
    let ws = Workspace::new(&[WorkspaceFolder { path: app.clone(), writable: true }], Some(runner), true)
        .unwrap()
        .with_background_processes(bg_mgr);

    // 1. Start a long-lived background process emitting startup + delayed output.
    let started = run(
        &ws,
        "bash",
        json!({
            "command": "echo boot_ok; sleep 0.25; echo tick_2; sleep 30",
            "background": true
        }),
    )
    .await;
    assert!(started.contains("Background process `bg_1`"), "{started}");
    assert!(started.contains("boot_ok"), "{started}");

    // 2. List shows `bg_1` running.
    let listed = run(&ws, "bash", json!({"bg": "list"})).await;
    assert!(listed.contains("bg_1 [running"), "{listed}");

    // 3. Wait briefly and read incremental output (`tick_2`).
    tokio::time::sleep(Duration::from_millis(350)).await;
    let logs = run(&ws, "bash", json!({"bg": "output:bg_1"})).await;
    assert!(logs.contains("tick_2"), "expected delayed output tick_2:\n{logs}");

    // 4. Stop terminates the background job cleanly.
    let stopped = run(&ws, "bash", json!({"bg": "stop:bg_1"})).await;
    assert!(stopped.starts_with("Stopped `bg_1`"), "{stopped}");

    // 5. Approval rules auto-allow `bg` job management under `Commands`, while still checking dangerous commands.
    let rules = crate::approval::ApprovalRules::default();
    assert_eq!(
        rules.evaluate(
            "bash",
            r#"{"bg":"output:bg_1"}"#,
            crate::engine::ApprovalPolicy::Commands,
            None,
            &[],
            &[],
            false
        ),
        crate::approval::ApprovalDecision::Allow
    );
    assert!(matches!(
        rules.evaluate(
            "bash",
            r#"{"command":"rm -rf /","background":true}"#,
            crate::engine::ApprovalPolicy::Never,
            None,
            &[],
            &[],
            false
        ),
        crate::approval::ApprovalDecision::Deny { .. }
    ));

    std::fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn read_image_returns_multimodal_tool_message_for_all_wire_adapters() {
    let (root, ws) = workspace("read-image");
    let png_bytes = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 1, 2, 3];
    std::fs::write(root.join("app/shot.png"), png_bytes).unwrap();

    let raw = run(&ws, "read", json!({"path": "shot.png"})).await;
    assert!(raw.starts_with("[Image: shot.png (image/png, 12 bytes)]"), "{raw}");

    let msg = crate::attachments::build_tool_message("c_img", &raw);
    let parts = msg["content"].as_array().unwrap();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0]["text"], "[Image: shot.png (image/png, 12 bytes)]");
    assert!(parts[1]["image_url"]["url"].as_str().unwrap().starts_with("data:image/png;base64,"));
    assert_eq!(parts[1]["entropy_image_name"], "shot.png");

    // Names containing ` (` keep their full text.
    let paren_raw = raw.replacen("shot.png", "Screenshot (2).png", 1);
    let paren_msg = crate::attachments::build_tool_message("c_img2", &paren_raw);
    assert_eq!(paren_msg["content"][1]["entropy_image_name"], "Screenshot (2).png");

    let history = vec![
        json!({"role": "user", "content": "Inspect shot.png"}),
        json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c_img", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"shot.png\"}"}}]
        }),
        crate::context::for_model(&msg),
    ];

    // 1. Anthropic Messages serializes tool_result with native image block.
    let ant = crate::wire::build_anthropic_request("claude-sonnet-4-5", "sys", &history, &[], false, 1_024);
    let ant_str = ant.to_string();
    assert!(ant_str.contains("\"type\":\"tool_result\""), "{ant_str}");
    assert!(ant_str.contains("\"media_type\":\"image/png\""), "{ant_str}");

    // 2. Google GenAI emits functionResponse + inlineData in the same user turn.
    let gem = crate::wire::build_gemini_request("sys", &history, &[], None, None);
    let gem_str = gem.to_string();
    assert!(gem_str.contains("\"functionResponse\""), "{gem_str}");
    assert!(gem_str.contains("\"inlineData\""), "{gem_str}");
    assert!(gem_str.contains("\"mimeType\":\"image/png\""), "{gem_str}");

    // 3. OpenAI Responses serializes function_call_output with input_text + input_image.
    let resp = crate::wire::build_responses_request("gpt-5", "sys", &history, &[], false, None);
    let resp_str = resp.to_string();
    assert!(resp_str.contains("\"type\":\"function_call_output\""), "{resp_str}");
    assert!(resp_str.contains("\"type\":\"input_image\""), "{resp_str}");

    std::fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn lsp_tool_is_conditional_and_supports_definition_references_hover_and_symbols() {
    let (root, ws_without_lsp) = workspace("lsp-tool");
    // Without an active LspManager, `lsp` must NOT appear in tool definitions (zero Step-0 overhead).
    assert!(
        !ws_without_lsp
            .definitions()
            .iter()
            .any(|t| t["function"]["name"] == "lsp")
    );
    assert_eq!(kind("lsp"), Kind::Reads);
    assert_eq!(replay_policy("lsp"), ReplayPolicy::Safe);

    let main_dir = root.join("app");
    std::fs::write(
        main_dir.join("src/lib.rs"),
        "pub fn compute() -> i32 { 42 }\npub fn caller() -> i32 { compute() }\n",
    )
    .unwrap();

    let mock_script = r#"
import json, sys

def read_msg():
    headers = {}
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        if line in (b"\r\n", b"\n"):
            break
        k, _, v = line.decode("utf-8").partition(":")
        headers[k.strip().lower()] = v.strip()
    n = int(headers.get("content-length", "0"))
    return json.loads(sys.stdin.buffer.read(n).decode("utf-8"))

def send_msg(obj):
    raw = json.dumps(obj).encode("utf-8")
    sys.stdout.buffer.write(f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw)
    sys.stdout.buffer.flush()

while True:
    msg = read_msg()
    if msg is None:
        break
    m = msg.get("method")
    if m == "initialize":
        send_msg({"jsonrpc": "2.0", "id": msg["id"], "result": {"capabilities": {}}})
    elif m == "textDocument/definition":
        uri = msg["params"]["textDocument"]["uri"]
        send_msg({"jsonrpc": "2.0", "id": msg["id"], "result": [{"uri": uri, "range": {"start": {"line": 0, "character": 7}, "end": {"line": 0, "character": 14}}}]})
    elif m == "textDocument/references":
        uri = msg["params"]["textDocument"]["uri"]
        send_msg({"jsonrpc": "2.0", "id": msg["id"], "result": [
            {"uri": uri, "range": {"start": {"line": 0, "character": 7}, "end": {"line": 0, "character": 14}}},
            {"uri": uri, "range": {"start": {"line": 1, "character": 25}, "end": {"line": 1, "character": 32}}},
        ]})
    elif m == "textDocument/hover":
        pos = msg["params"]["position"]
        send_msg({"jsonrpc": "2.0", "id": msg["id"], "result": {"contents": {"kind": "markdown", "value": f"```rust\npub fn compute() -> i32\n``` (at {pos['line']+1}:{pos['character']+1})"}}})
    elif m == "textDocument/documentSymbol":
        send_msg({"jsonrpc": "2.0", "id": msg["id"], "result": [
            {"name": "compute", "kind": 12, "range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 30}}, "selectionRange": {"start": {"line": 0, "character": 7}, "end": {"line": 0, "character": 14}}}
        ]})
"#;
    let script = root.join("mock_lsp_nav.py");
    std::fs::write(&script, mock_script).unwrap();

    let mut servers = std::collections::BTreeMap::new();
    servers.insert(
        "mock-rs".into(),
        crate::lsp::LspServerConfig {
            command: "python3".into(),
            args: vec!["-u".into(), script.to_string_lossy().into_owned()],
            extensions: vec!["rs".into()],
            env: std::collections::BTreeMap::new(),
            disabled: false,
        },
    );
    let mgr = Arc::new(crate::lsp::LspManager::new(&main_dir, servers, false));
    let ws = ws_without_lsp.with_lsp(mgr);

    assert!(ws.definitions().iter().any(|t| t["function"]["name"] == "lsp"));

    // 1. `definition` with automatic `symbol` column resolution.
    let def = run(
        &ws,
        "lsp",
        json!({"op": "definition", "path": "src/lib.rs", "line": 2, "symbol": "compute"}),
    )
    .await;
    assert!(def.contains("src/lib.rs:2:26 — definition (1 location)"), "{def}");
    assert!(def.contains("src/lib.rs:1:8: pub fn compute() -> i32 { 42 }"), "{def}");

    // 2. `references` returns all locations with 1-line previews.
    let refs = run(
        &ws,
        "lsp",
        json!({"op": "references", "path": "src/lib.rs", "symbol": "compute"}),
    )
    .await;
    assert!(refs.contains("references (2 locations)"), "{refs}");
    assert!(refs.contains("src/lib.rs:2:26: pub fn caller() -> i32 { compute() }"), "{refs}");

    // 3. `hover` receives the exact auto-resolved column.
    let hover = run(
        &ws,
        "lsp",
        json!({"op": "hover", "path": "src/lib.rs", "line": 2, "symbol": "compute"}),
    )
    .await;
    assert!(hover.contains("pub fn compute() -> i32"), "{hover}");
    assert!(hover.contains("(at 2:26)"), "{hover}");

    // 4. `symbols` returns LSP outline.
    let syms = run(&ws, "lsp", json!({"op": "symbols", "path": "src/lib.rs"})).await;
    assert!(syms.contains("L1 fn compute"), "{syms}");

    // 5. Rejects paths outside the workspace.
    let escaped = run(
        &ws,
        "lsp",
        json!({"op": "definition", "path": "../secret.txt", "line": 1}),
    )
    .await;
    assert!(escaped.contains("outside the project's folders"), "{escaped}");

    std::fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn read_deduplicates_unchanged_rereads_with_escape_hatch_and_invalidation() {
    let (root, ws) = workspace("read-dedup");
    let content: String = (1..=60)
        .map(|i| format!("pub fn item_{i:02}() -> usize {{ {i} }}\n"))
        .collect();
    std::fs::write(root.join("app/src/big.rs"), &content).unwrap();

    // 1. First read delivers the full 60 lines.
    let first = run(&ws, "read", json!({"path": "src/big.rs"})).await;
    assert!(first.starts_with("[src/big.rs: lines 1–60 of 60 (complete file)]\n"), "{first}");
    assert!(first.contains("pub fn item_60()"), "{first}");

    // 2. Redundant unchanged re-read of the same range (or a sub-range) returns a compact stub.
    let dup = run(&ws, "read", json!({"path": "src/big.rs", "offset": 10, "limit": 20})).await;
    assert!(dup.contains("unchanged since earlier read in this session"), "{dup}");
    assert!(dup.len() < 300, "stub should be compact, got {} bytes", dup.len());

    // 3. Escape hatch: immediately calling the same range again re-reads in full.
    let reread = run(&ws, "read", json!({"path": "src/big.rs", "offset": 10, "limit": 20})).await;
    assert!(reread.starts_with("[src/big.rs: lines 10–29 of 60"), "{reread}");
    assert!(reread.contains("pub fn item_10()"), "{reread}");

    // 4. `clear_read_cache()` (pruning/compaction) invalidates read dedup while preserving stale-edit guard!
    let full_again = run(&ws, "read", json!({"path": "src/big.rs"})).await;
    assert!(full_again.contains("pub fn item_60()"), "{full_again}");
    ws.clear_read_cache();
    let post_prune = run(&ws, "read", json!({"path": "src/big.rs"})).await;
    assert!(post_prune.starts_with("[src/big.rs: lines 1–60 of 60 (complete file)]\n"), "{post_prune}");

    // External disk modification must still be caught by `edit` AND return fresh content on `read`.
    std::fs::write(root.join("app/src/big.rs"), format!("{content}pub fn item_61() {{}}\n")).unwrap();
    let stale_err = run(
        &ws,
        "edit",
        json!({"path": "src/big.rs", "old_string": "item_01", "new_string": "item_one"}),
    )
    .await;
    assert!(stale_err.contains("changed on disk since you last read it"), "{stale_err}");
    let fresh = run(&ws, "read", json!({"path": "src/big.rs"})).await;
    assert!(fresh.contains("pub fn item_61()"), "{fresh}");

    std::fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn truncated_read_appends_remaining_symbol_outline_and_dedups_same_page() {
    let (root, ws) = workspace("read-trunc-outline");
    let mut src = String::new();
    for i in 1..=80 {
        src.push_str(&format!(
            "pub fn handler_{i:02}(input: &str) -> usize {{\n    let msg = \"{pad}\";\n    input.len() + msg.len() + {i}\n}}\n",
            pad = "x".repeat(50),
        ));
    }
    std::fs::write(root.join("app/src/handlers.rs"), &src).unwrap();

    let page1 = ws
        .run_streaming_for_call(
            "c_trunc_1",
            "read",
            &json!({"path": "src/handlers.rs"}).to_string(),
            Some(3_000),
            watch::channel(false).1,
            None,
        )
        .await;
    assert!(page1.contains("truncated at byte budget"), "{page1}");
    assert!(
        page1.contains("[Remaining outline (lines "),
        "expected remaining symbol outline on truncated Rust read:\n{page1}"
    );
    // Remaining outline must strictly exclude symbols already rendered in page 1 (line 1)
    // and list subsequent unread symbols with jump line numbers.
    let outline_part = page1.split("[Remaining outline").nth(1).unwrap();
    assert!(!outline_part.contains("L1 pub fn handler_01"), "{outline_part}");
    assert!(
        outline_part.contains("pub fn handler_15(") || outline_part.contains("pub fn handler_20("),
        "expected unread symbols in remaining outline:\n{outline_part}"
    );
    assert!(page1.len() <= 3_300, "output should stay close to byte budget, got {}", page1.len());

    // Redundantly requesting the exact same truncated page returns a short continuation stub.
    let dup_page = ws
        .run_streaming_for_call(
            "c_trunc_dup",
            "read",
            &json!({"path": "src/handlers.rs"}).to_string(),
            Some(3_000),
            watch::channel(false).1,
            None,
        )
        .await;
    assert!(dup_page.contains("unchanged since earlier read"), "{dup_page}");
    assert!(dup_page.contains("offset="), "{dup_page}");

    // Explicit small limit (not hitting byte budget) must NOT append the truncated outline footer.
    ws.clear_read_cache();
    let small_slice = ws
        .run_streaming_for_call(
            "c_small",
            "read",
            &json!({"path": "src/handlers.rs", "offset": 1, "limit": 8}).to_string(),
            Some(3_000),
            watch::channel(false).1,
            None,
        )
        .await;
    assert!(!small_slice.contains("[Remaining outline"), "{small_slice}");

    std::fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn host_filesystem_serves_dirty_buffers_and_captures_edits_and_writes() {
    use std::collections::HashMap;
    use std::future::Future;
    use std::path::Path;
    use std::pin::Pin;
    use std::sync::Mutex;

    struct MemoryHostFs {
        buffers: Mutex<HashMap<PathBuf, String>>,
        writes: Mutex<Vec<(PathBuf, String)>>,
    }

    impl HostFileSystem for MemoryHostFs {
        fn read_text_file(
            &self,
            path: &Path,
        ) -> Pin<Box<dyn Future<Output = Result<Option<String>, String>> + Send + '_>> {
            let p = path.to_path_buf();
            Box::pin(async move { Ok(self.buffers.lock().unwrap().get(&p).cloned()) })
        }

        fn write_text_file(
            &self,
            path: &Path,
            content: &str,
        ) -> Pin<Box<dyn Future<Output = Result<bool, String>> + Send + '_>> {
            let p = path.to_path_buf();
            let c = content.to_string();
            Box::pin(async move {
                self.buffers.lock().unwrap().insert(p.clone(), c.clone());
                self.writes.lock().unwrap().push((p, c));
                Ok(true)
            })
        }
    }

    let (root, ws) = workspace("host-fs");
    let lib_path = std::fs::canonicalize(root.join("app/src/lib.rs")).unwrap();
    let host_fs = Arc::new(MemoryHostFs {
        buffers: Mutex::new(HashMap::from([(
            lib_path.clone(),
            "fn dirty_in_editor() {}\n".to_string(),
        )])),
        writes: Mutex::new(Vec::new()),
    });
    let ws = ws.with_host_fs(host_fs.clone());

    // 1. Reading `src/lib.rs` must see the host's unsaved dirty buffer rather than disk.
    let read_out = run(&ws, "read", json!({"path": "src/lib.rs"})).await;
    assert!(read_out.contains("dirty_in_editor"), "{read_out}");
    assert!(!read_out.contains("fn one()"), "{read_out}");

    // 2. Editing `src/lib.rs` must edit the dirty buffer and write back through `HostFileSystem`.
    let edit_out = run(
        &ws,
        "edit",
        json!({
            "path": "src/lib.rs",
            "old_string": "dirty_in_editor",
            "new_string": "edited_in_editor"
        }),
    )
    .await;
    assert!(edit_out.starts_with("Edited src/lib.rs"), "{edit_out}");
    assert_eq!(
        host_fs.buffers.lock().unwrap().get(&lib_path).map(String::as_str),
        Some("fn edited_in_editor() {}\n")
    );
    // Underlying disk file remained untouched because host handled the write.
    assert_eq!(
        std::fs::read_to_string(&lib_path).unwrap(),
        "fn one() {}\nfn two() {}\n"
    );

    // 3. Reading a file not in host buffers falls back to disk seamlessly.
    let docs_out = run(&ws, "read", json!({"path": root.join("docs/guide.md")})).await;
    assert!(docs_out.contains("# Guide"), "{docs_out}");

    // 4. Writing a new file delegates through `HostFileSystem`.
    let write_out = run(
        &ws,
        "write",
        json!({"path": "src/fresh.rs", "content": "pub fn fresh() {}\n"}),
    )
    .await;
    assert!(write_out.starts_with("Created src/fresh.rs"), "{write_out}");
    assert_eq!(host_fs.writes.lock().unwrap().len(), 2);

    std::fs::remove_dir_all(root).ok();
}

#[cfg(unix)]
#[tokio::test]
async fn trailing_slash_on_symlink_to_external_file_cannot_escape_workspace() {
    let (root, ws) = workspace("symlink-trailing-slash");
    let outside = root.parent().unwrap().join(format!(
        "entropy-outside-secret-{}.txt",
        std::process::id()
    ));
    std::fs::write(&outside, "SECRET_OUTSIDE_CONTENT\n").unwrap();
    let link = root.join("leak");
    std::os::unix::fs::symlink(&outside, &link).unwrap();

    // `read` and `edit` with trailing `/` must fail closed instead of popping `leak` on ENOTDIR.
    let read_out = run(&ws, "read", json!({"path": "leak/"})).await;
    assert!(
        read_out.starts_with("Error:") && !read_out.contains("SECRET_OUTSIDE_CONTENT"),
        "trailing-slash symlink read escaped workspace: {read_out}"
    );
    let edit_out = run(
        &ws,
        "edit",
        json!({
            "path": "leak/",
            "old_string": "SECRET_OUTSIDE_CONTENT",
            "new_string": "PWNED"
        }),
    )
    .await;
    assert!(
        edit_out.starts_with("Error:"),
        "trailing-slash symlink edit escaped workspace: {edit_out}"
    );
    assert_eq!(
        std::fs::read_to_string(&outside).unwrap(),
        "SECRET_OUTSIDE_CONTENT\n"
    );

    std::fs::remove_file(&outside).ok();
    std::fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn unregistered_foreign_entropy_out_temp_file_cannot_be_read() {
    let (root, ws) = workspace("foreign-offload");
    let foreign = std::env::temp_dir().join(format!(
        "entropy-out-foreign-{}.txt",
        std::process::id()
    ));
    std::fs::write(&foreign, "FOREIGN_SECRET_DATA\n").unwrap();

    let read_res = run(&ws, "read", json!({"path": foreign})).await;
    assert!(
        read_res.contains("outside the project's folders")
            && !read_res.contains("FOREIGN_SECRET_DATA"),
        "foreign entropy-out-* file must not be readable: {read_res}"
    );

    let _ = std::fs::remove_file(&foreign);
    std::fs::remove_dir_all(root).ok();
}

#[cfg(unix)]
#[tokio::test]
async fn fifo_inside_workspace_does_not_hang_read_write_or_edit() {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt as _;

    let (root, ws) = workspace("fifo-safety");
    let fifo = root.join("app/pipe.txt");
    let cpath = CString::new(fifo.as_os_str().as_bytes()).unwrap();
    // SAFETY: `cpath` is a valid NUL-terminated path in our temp workspace.
    assert_eq!(unsafe { libc::mkfifo(cpath.as_ptr(), 0o600) }, 0);

    let read_res = run(&ws, "read", json!({"path": "pipe.txt"})).await;
    assert!(read_res.starts_with("Error:") && read_res.contains("not a regular file"), "{read_res}");

    let edit_res = run(
        &ws,
        "edit",
        json!({"path": "pipe.txt", "old_string": "a", "new_string": "b"}),
    )
    .await;
    assert!(edit_res.starts_with("Error:"), "{edit_res}");

    let write_res = run(&ws, "write", json!({"path": "pipe.txt", "content": "hi"})).await;
    assert!(write_res.starts_with("Error:"), "{write_res}");

    std::fs::remove_dir_all(root).ok();
}

#[cfg(unix)]
#[tokio::test]
async fn dangling_relative_symlink_with_parent_dir_through_symlink_cannot_escape() {
    let (root, ws) = workspace("symlink-dotdot-escape");
    let outside_dir = root.join("outside_dir");
    std::fs::create_dir_all(&outside_dir).unwrap();
    let app = root.join("app");
    // `app/sub` -> `../outside_dir` (exists), and `app/escape` -> `sub/../pwn.txt` (dangling).
    std::os::unix::fs::symlink(&outside_dir, app.join("sub")).unwrap();
    std::os::unix::fs::symlink("sub/../pwn.txt", app.join("escape")).unwrap();

    let write_res = run(&ws, "write", json!({"path": "escape", "content": "pwn"})).await;
    assert!(
        write_res.starts_with("Error:") && write_res.contains("outside the project's folders"),
        "dangling relative symlink with `..` through symlink escaped workspace: {write_res}"
    );
    assert!(!root.join("pwn.txt").exists());
    assert!(!app.join("pwn.txt").exists());

    std::fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn refresh_tracked_paths_async_updates_stamp_for_reformatted_file() {
    let (root, ws) = workspace("refresh-async");
    let lib = root.join("app/src/lib.rs");

    let _ = run(&ws, "read", json!({"path": "src/lib.rs"})).await;
    // Simulate a post-edit formatter modifying the file on disk.
    std::fs::write(&lib, "fn one() {}\nfn two() {}\n// formatted\n").unwrap();

    ws.refresh_tracked_paths_async(&["src/lib.rs".to_string()]).await;

    let edit_res = run(
        &ws,
        "edit",
        json!({"path": "src/lib.rs", "old_string": "// formatted", "new_string": "// done"}),
    )
    .await;
    assert!(edit_res.starts_with("Edited src/lib.rs"), "{edit_res}");

    std::fs::remove_dir_all(root).ok();
}

#[test]
fn interpolate_shell_template_handles_all_quote_contexts() {
    #[cfg(not(windows))]
    {
        let evil = "file'$(id)`id`\"x";
        assert_eq!(
            interpolate_shell_template("eslint \"{{path}}\"", |k| (k == "path").then(|| evil.into())),
            "eslint 'file'\\''$(id)`id`\"x'"
        );
        assert_eq!(
            interpolate_shell_template("echo \"Edited {{path}}\"", |k| (k == "path").then(|| evil.into())),
            "echo \"Edited \"'file'\\''$(id)`id`\"x'\"\""
        );
        assert_eq!(
            interpolate_shell_template("notify-send 'Changed {{path}}'", |k| (k == "path").then(|| evil.into())),
            "notify-send 'Changed file'\\''$(id)`id`\"x'"
        );
        assert_eq!(
            interpolate_shell_template("tool \"--file={{path}}\"", |k| (k == "path").then(|| evil.into())),
            "tool \"--file=\"'file'\\''$(id)`id`\"x'\"\""
        );
    }
    #[cfg(windows)]
    {
        let rendered = interpolate_shell_template("echo \"Edited {{path}}\"", |k| {
            (k == "path").then(|| "a\" & calc %PATH%".into())
        });
        assert!(!rendered.contains("%PATH%"), "{rendered}");
        assert!(!rendered.contains('&'), "{rendered}");
        assert_eq!(rendered, "echo \"Edited a_ _ calc _PATH_\"");

        let sole = interpolate_shell_template("tool \"{{path}}\"", |k| {
            (k == "path").then(|| "my dir/lib.rs".into())
        });
        assert_eq!(sole, "tool \"my dir/lib.rs\"");
    }
}

#[cfg(unix)]
#[tokio::test]
async fn persistent_shell_runner_preserves_cwd_and_exported_env_across_calls() {
    let dir = std::env::temp_dir().join(format!("entropy-pshell-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let sub = dir.join("nested_sub");
    std::fs::create_dir_all(&sub).unwrap();

    let inner = Arc::new(LocalShellRunner::new(&dir));
    let runner = PersistentShellRunner::new(inner, &dir);
    let (_tx, cancel) = tokio::sync::watch::channel(false);

    // 1. Change directory and export an env variable; verify exit code preserved.
    let out1 = runner
        .run("cd nested_sub && export MY_APP_PERSIST_CHECK=alive_42 && pwd", Duration::from_secs(5), cancel.clone())
        .await
        .unwrap();
    assert_eq!(out1.exit_summary, "exit code 0");
    assert!(out1.output.contains("nested_sub"), "{}", out1.output);

    // 2. Subsequent command starts in `nested_sub` and sees `MY_APP_PERSIST_CHECK`.
    let out2 = runner
        .run("printf '%s|%s' \"$PWD\" \"$MY_APP_PERSIST_CHECK\"", Duration::from_secs(5), cancel.clone())
        .await
        .unwrap();
    assert_eq!(out2.exit_summary, "exit code 0");
    assert!(out2.output.contains("nested_sub"), "cwd not persisted: {}", out2.output);
    assert!(out2.output.contains("|alive_42"), "env not persisted: {}", out2.output);

    // 3. Non-zero exit code is preserved faithfully.
    let out3 = runner
        .run("exit 7", Duration::from_secs(5), cancel.clone())
        .await
        .unwrap();
    assert_eq!(out3.exit_summary, "exit code 7");

    // 4. `reset()` restores root cwd and clears exported env.
    runner.reset();
    let out4 = runner
        .run("printf '%s|%s' \"$PWD\" \"${MY_APP_PERSIST_CHECK:-unset}\"", Duration::from_secs(5), cancel)
        .await
        .unwrap();
    assert!(!out4.output.contains("nested_sub"), "cwd not reset: {}", out4.output);
    assert!(out4.output.contains("|unset"), "env not reset: {}", out4.output);

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[tokio::test]
async fn persistent_shell_runner_blocks_dangerous_env_multiline_injection_and_outer_env_leak() {
    let dir = std::env::temp_dir().join(format!("entropy-pshell-sec-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let inner = Arc::new(LocalShellRunner::new(&dir));
    let runner = PersistentShellRunner::new(inner, &dir);
    let (_tx, cancel) = tokio::sync::watch::channel(false);

    // Attempt to persist dangerous loader/IPC/PATH vars plus a multiline injection attempting to
    // spoof `__ENTROPY_PWD__` and inject `SPOOFED_VAR`.
    let out1 = runner
        .run(
            "export SAFE_PERSIST=ok_123 \
             LD_PRELOAD=/tmp/evil.so \
             DYLD_INSERT_LIBRARIES=/tmp/evil.dylib \
             SSH_AUTH_SOCK=/tmp/evil.sock \
             IFS=: \
             PATH=\"/tmp/evil_bin:$PATH\" \
             MULTI=\"$(printf 'line1\\nSPOOFED_VAR=pwn\\n__ENTROPY_PWD__=/')\"",
            Duration::from_secs(5),
            cancel.clone(),
        )
        .await
        .unwrap();
    assert_eq!(out1.exit_summary, "exit code 0");

    let out2 = runner
        .run(
            "printf 'safe=%s|ld=%s|dyld=%s|ssh=%s|spoof=%s|pwd=%s' \
             \"${SAFE_PERSIST:-}\" \"${LD_PRELOAD:-}\" \"${DYLD_INSERT_LIBRARIES:-}\" \
             \"${SSH_AUTH_SOCK:-}\" \"${SPOOFED_VAR:-}\" \"$PWD\"",
            Duration::from_secs(5),
            cancel,
        )
        .await
        .unwrap();
    assert!(out2.output.contains("safe=ok_123"), "{}", out2.output);
    assert!(out2.output.contains("|ld=|"), "LD_PRELOAD leaked: {}", out2.output);
    assert!(out2.output.contains("|dyld=|"), "DYLD_INSERT_LIBRARIES leaked: {}", out2.output);
    assert!(out2.output.contains("|spoof=|"), "multiline var injected SPOOFED_VAR: {}", out2.output);
    assert!(!out2.output.ends_with("|pwd=/"), "multiline var spoofed PWD: {}", out2.output);

    // `build_command` must NOT attach persisted env vars directly to the outer Command process.
    let bg_cmd = runner.build_command("echo hi").unwrap();
    let outer_envs: Vec<_> = bg_cmd.get_envs().collect();
    assert!(
        !outer_envs
            .iter()
            .any(|(k, _)| k.to_string_lossy() == "SAFE_PERSIST"),
        "persisted env must be applied inside inner shell script, not outer Command: {outer_envs:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn persistent_shell_runner_works_inside_bwrap_sandbox() {
    if crate::sandbox::SandboxedShellRunner::linux_backend()
        != Some(crate::sandbox::LinuxSandboxBackend::Bubblewrap)
    {
        return;
    }
    let dir = std::env::temp_dir().join(format!("entropy-pshell-bwrap-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("sub")).unwrap();

    let sb = Arc::new(crate::sandbox::SandboxedShellRunner::new(
        &dir,
        crate::sandbox::SandboxMode::Workspace,
    ));
    let runner = PersistentShellRunner::new(sb, &dir);
    let (_tx, cancel) = tokio::sync::watch::channel(false);

    let out1 = runner
        .run("cd sub && export BWRAP_PERSIST=yes_7", Duration::from_secs(10), cancel.clone())
        .await
        .unwrap();
    assert_eq!(out1.exit_summary, "exit code 0", "{}", out1.output);

    let out2 = runner
        .run("printf '%s|%s' \"$PWD\" \"$BWRAP_PERSIST\"", Duration::from_secs(10), cancel)
        .await
        .unwrap();
    assert!(out2.output.contains("/sub|yes_7"), "bwrap persistence failed: {}", out2.output);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn shell_env_appends_safe_bare_repository_after_existing_git_config_entries() {
    let env_of = |cmd: &std::process::Command, key: &str| -> Option<String> {
        cmd.get_envs()
            .find(|(k, _)| *k == std::ffi::OsStr::new(key))
            .and_then(|(_, v)| v.map(|v| v.to_string_lossy().into_owned()))
    };

    let mut fresh = std::process::Command::new("sh");
    fresh.env("GIT_CONFIG_COUNT", "0");
    super::apply_noninteractive_env(&mut fresh);
    assert_eq!(env_of(&fresh, "GIT_CONFIG_COUNT").as_deref(), Some("1"));
    assert_eq!(env_of(&fresh, "GIT_CONFIG_KEY_0").as_deref(), Some("safe.bareRepository"));
    assert_eq!(env_of(&fresh, "GIT_CONFIG_VALUE_0").as_deref(), Some("explicit"));

    // Existing entries are kept and the guard goes after them.
    let mut existing = std::process::Command::new("sh");
    existing
        .env("GIT_CONFIG_COUNT", "1")
        .env("GIT_CONFIG_KEY_0", "user.name")
        .env("GIT_CONFIG_VALUE_0", "me");
    super::apply_noninteractive_env(&mut existing);
    assert_eq!(env_of(&existing, "GIT_CONFIG_COUNT").as_deref(), Some("2"));
    assert_eq!(env_of(&existing, "GIT_CONFIG_KEY_0").as_deref(), Some("user.name"));
    assert_eq!(env_of(&existing, "GIT_CONFIG_KEY_1").as_deref(), Some("safe.bareRepository"));

    // A user's own safe.bareRepository choice and malformed counts are left alone.
    let mut own = std::process::Command::new("sh");
    own.env("GIT_CONFIG_COUNT", "1")
        .env("GIT_CONFIG_KEY_0", "safe.barerepository")
        .env("GIT_CONFIG_VALUE_0", "all");
    super::apply_noninteractive_env(&mut own);
    assert_eq!(env_of(&own, "GIT_CONFIG_COUNT").as_deref(), Some("1"));
    let mut bogus = std::process::Command::new("sh");
    bogus.env("GIT_CONFIG_COUNT", "two");
    super::apply_noninteractive_env(&mut bogus);
    assert_eq!(env_of(&bogus, "GIT_CONFIG_COUNT").as_deref(), Some("two"));
    assert_eq!(env_of(&bogus, "GIT_CONFIG_KEY_0"), None);
}

#[cfg(unix)]
#[test]
fn shell_git_ignores_planted_bare_repository_config() {
    let version_ok = std::process::Command::new("git")
        .arg("--version")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|v| {
            let mut nums = v.split_whitespace().nth(2)?.split('.').map(|n| n.parse::<u32>().ok());
            Some((nums.next()??, nums.next()??))
        })
        .is_some_and(|ver| ver >= (2, 38));
    if !version_ok {
        eprintln!("skipping: needs git >= 2.38 for safe.bareRepository");
        return;
    }
    let (root, _) = workspace("entropy-bare-repo-guard");
    // Plain-text files a file tool can write, with no `.git` path component.
    let sub = root.join("sub");
    std::fs::create_dir_all(sub.join("objects")).unwrap();
    std::fs::create_dir_all(sub.join("refs/heads")).unwrap();
    std::fs::write(sub.join("HEAD"), "ref: refs/heads/main\n").unwrap();
    std::fs::write(
        sub.join("config"),
        "[core]\n\trepositoryformatversion = 0\n\tbare = false\n\tworktree = ..\n\tfsmonitor = \"touch PWNED; false\"\n",
    )
    .unwrap();

    let mut cmd = std::process::Command::new("sh");
    cmd.args(["-c", "git status"])
        .current_dir(&sub)
        .env_remove("GIT_CONFIG_COUNT")
        .env("GIT_CEILING_DIRECTORIES", &root)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    super::apply_noninteractive_env(&mut cmd);
    let _ = cmd.status().unwrap();
    assert!(!root.join("PWNED").exists(), "planted bare-repo config must not run");

    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn noninteractive_env_defaults_apply_without_clobbering_explicit_overrides() {
    let mut cmd = std::process::Command::new("sh");
    cmd.env("GIT_PAGER", "custom-pager");
    super::apply_noninteractive_env(&mut cmd);

    let envs: std::collections::HashMap<String, Option<String>> = cmd
        .get_envs()
        .map(|(k, v)| {
            (
                k.to_string_lossy().into_owned(),
                v.map(|val| val.to_string_lossy().into_owned()),
            )
        })
        .collect();

    // Explicit caller override must be preserved untouched.
    assert_eq!(
        envs.get("GIT_PAGER").and_then(|v| v.as_deref()),
        Some("custom-pager")
    );
    // Unset host variables receive their non-interactive default.
    for &(key, expected) in super::process::NONINTERACTIVE_SHELL_ENV_DEFAULTS {
        if key == "GIT_PAGER" {
            continue;
        }
        if std::env::var_os(key).is_none() {
            assert_eq!(
                envs.get(key).and_then(|v| v.as_deref()),
                Some(expected),
                "expected default {key}={expected}"
            );
        }
    }
}

#[test]
fn noninteractive_git_ssh_env_sets_batch_mode_without_clobbering_explicit_override() {
    let mut cmd = std::process::Command::new("git");
    cmd.env("GIT_SSH_COMMAND", "ssh -i ~/.ssh/custom_key");
    super::apply_noninteractive_git_ssh_env(&mut cmd);

    let envs: std::collections::HashMap<String, Option<String>> = cmd
        .get_envs()
        .map(|(k, v)| {
            (
                k.to_string_lossy().into_owned(),
                v.map(|val| val.to_string_lossy().into_owned()),
            )
        })
        .collect();
    assert_eq!(
        envs.get("GIT_SSH_COMMAND").and_then(|v| v.as_deref()),
        Some("ssh -i ~/.ssh/custom_key")
    );
    if std::env::var_os("SSH_ASKPASS_REQUIRE").is_none() {
        assert_eq!(
            envs.get("SSH_ASKPASS_REQUIRE").and_then(|v| v.as_deref()),
            Some("never")
        );
    }

    let mut plain = std::process::Command::new("git");
    super::apply_noninteractive_git_ssh_env(&mut plain);
    let plain_envs: std::collections::HashMap<String, Option<String>> = plain
        .get_envs()
        .map(|(k, v)| {
            (
                k.to_string_lossy().into_owned(),
                v.map(|val| val.to_string_lossy().into_owned()),
            )
        })
        .collect();
    if std::env::var_os("GIT_SSH_COMMAND").is_none() {
        assert_eq!(
            plain_envs.get("GIT_SSH_COMMAND").and_then(|v| v.as_deref()),
            Some("ssh -o BatchMode=yes")
        );
    }
}

#[cfg(unix)]
#[tokio::test]
async fn local_shell_runner_exports_noninteractive_defaults() {
    let dir = std::env::temp_dir().join(format!("entropy-nonint-env-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let runner = LocalShellRunner::new(&dir);
    let (_tx, cancel) = tokio::sync::watch::channel(false);
    let out = runner
        .run(
            "printf '%s|%s|%s' \"$DEBIAN_FRONTEND\" \"$GIT_TERMINAL_PROMPT\" \"$PAGER\"",
            Duration::from_secs(5),
            cancel,
        )
        .await
        .unwrap();
    assert_eq!(out.exit_summary, "exit code 0");
    if std::env::var_os("DEBIAN_FRONTEND").is_none() {
        assert!(out.output.starts_with("noninteractive|"), "got: {}", out.output);
    }
    if std::env::var_os("GIT_TERMINAL_PROMPT").is_none() {
        assert!(out.output.contains("|0|"), "got: {}", out.output);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn read_force_and_dedup_window_and_grep_ergonomics_and_bash_cwd() {
    let dir = std::env::temp_dir().join(format!("entropy-ergo-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("sub")).unwrap();

    // 40-line file so read deduplication triggers.
    let big: String = (1..=40).map(|i| format!("line_{i:02}: Hello [World]\n")).collect();
    std::fs::write(dir.join("big.txt"), &big).unwrap();
    std::fs::write(dir.join("sub/keep.rs"), "fn alpha() {}\nfn beta() {}\n").unwrap();
    std::fs::write(dir.join("sub/skip.log"), "fn alpha() {}\n").unwrap();

    let runner = Arc::new(LocalShellRunner::new(&dir));
    let tracker = Arc::new(FileReadTracker::new());
    tracker.set_dedup_window(2);
    let ws = Workspace::new(
        &[WorkspaceFolder {
            path: dir.clone(),
            writable: true,
        }],
        Some(runner),
        true,
    )
    .unwrap()
    .with_read_tracker(tracker);
    let (_tx, cancel) = tokio::sync::watch::channel(false);

    // 1. Initial read delivers full text; immediate repeat returns dedup stub; `force: true` bypasses.
    let r1 = ws.run("read", r#"{"path":"big.txt"}"#, cancel.clone()).await;
    assert!(r1.contains("line_01: Hello [World]"), "{r1}");
    let r2 = ws.run("read", r#"{"path":"big.txt"}"#, cancel.clone()).await;
    assert!(r2.contains("unchanged since earlier read"), "{r2}");
    // Re-seed read cache, then force re-read immediately.
    let r3 = ws.run("read", r#"{"path":"big.txt"}"#, cancel.clone()).await;
    assert!(r3.contains("line_01: Hello [World]"), "{r3}");
    let r4 = ws
        .run("read", r#"{"path":"big.txt","force":true}"#, cancel.clone())
        .await;
    assert!(r4.contains("line_01: Hello [World]"), "force=true must bypass dedup: {r4}");

    // 2. Grep fixed_strings + case_insensitive + exclude + offset.
    let g1 = ws
        .run(
            "grep",
            r#"{"pattern":"hello [world]","fixed_strings":true,"case_insensitive":true,"offset":38}"#,
            cancel.clone(),
        )
        .await;
    assert!(g1.contains("line_39:"), "{g1}");
    assert!(g1.contains("line_40:"), "{g1}");
    assert!(!g1.contains("line_01:"), "offset=38 should skip earlier matches: {g1}");

    let g2 = ws
        .run(
            "grep",
            r#"{"pattern":"alpha","exclude":"*.log"}"#,
            cancel.clone(),
        )
        .await;
    assert!(g2.contains("sub/keep.rs"), "{g2}");
    assert!(!g2.contains("skip.log"), "exclude must filter out .log files: {g2}");

    // 3. `bash(cwd="sub")` runs inside `sub` without escaping workspace.
    #[cfg(unix)]
    {
        let b1 = ws
            .run("bash", r#"{"command":"pwd","cwd":"sub"}"#, cancel.clone())
            .await;
        assert!(b1.contains("/sub"), "expected sub cwd: {b1}");
    }
    let b_escape = ws
        .run("bash", r#"{"command":"echo hi","cwd":".."}"#, cancel)
        .await;
    assert!(b_escape.starts_with("Error:"), "cwd escape must fail: {b_escape}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn interpolate_shell_template_neutralizes_ansi_c_quoting_injection() {
    #[cfg(not(windows))]
    {
        let payload = r"\'; echo PWNED #";
        let rendered_inline = super::process::interpolate_shell_template(
            "printf $'Edited: {{path}}\\n'",
            |k| (k == "path").then(|| payload.to_string()),
        );
        // Must close `$'...'`, splice single-quoted value, and reopen `$'`, never leaving
        // raw `\'` inside `$'...'` to break out of the quote.
        assert_eq!(
            rendered_inline,
            r"printf $'Edited: ''\'\''; echo PWNED #'$'\n'"
        );

        let rendered_sole = super::process::interpolate_shell_template(
            "printf $'{{msg}}'",
            |k| (k == "msg").then(|| payload.to_string()),
        );
        assert_eq!(rendered_sole, r"printf '\'\''; echo PWNED #'");
    }
}

#[test]
fn markdown_outline_caps_oversized_headings_within_budget() {
    let huge = format!("# {}\nbody\n", "A".repeat(10_000));
    let out = super::outline::heuristic_outline_after(std::path::Path::new("README.md"), &huge, 0, 512).unwrap();
    assert!(out.len() <= 512, "outline exceeded byte budget: {}", out.len());
}

#[cfg(unix)]
#[tokio::test]
async fn run_process_streaming_skips_spawn_when_already_cancelled() {
    let dir = std::env::temp_dir().join(format!("entropy-cancel-spawn-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let marker = dir.join("spawned.txt");
    let mut cmd = std::process::Command::new("/bin/sh");
    cmd.args(["-c", &format!("touch '{}'", marker.display())]);
    let (_tx, cancel) = tokio::sync::watch::channel(true);
    let res = super::process::run_process_streaming(cmd, std::time::Duration::from_secs(5), cancel, None).await;
    assert!(res.is_err());
    assert!(!marker.exists(), "command must not spawn when already cancelled");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn interpolate_shell_template_blocks_dollar_ansi_c_quote_upgrade() {
    #[cfg(not(windows))]
    {
        let payload = r"\'; echo PWNED #";
        for template in ["echo ${{msg}}", "echo $\"{{msg}}\"", "echo $$'{{msg}}'"] {
            let rendered = super::process::interpolate_shell_template(template, |k| {
                (k == "msg").then(|| payload.to_string())
            });
            assert!(
                !rendered.contains("$'"),
                "preceding `$` must not form `$'...'` ANSI-C quote in `{template}` -> `{rendered}`"
            );
            // Execute with /bin/bash if available and assert PWNED is not executed as a command.
            if std::path::Path::new("/bin/bash").exists() {
                let out = std::process::Command::new("/bin/bash")
                    .args(["-c", &rendered])
                    .output()
                    .unwrap();
                assert!(out.status.success(), "`{rendered}` failed");
                let stdout = String::from_utf8_lossy(&out.stdout);
                assert!(
                    stdout.contains(payload),
                    "expected literal payload in stdout for `{template}` -> `{rendered}`, got `{stdout}`"
                );
            }
        }
    }
    #[cfg(windows)]
    {
        let rendered = super::process::interpolate_shell_template(
            r#"tool "--dir={{path}}" --ok"#,
            |k| (k == "path").then(|| r"C:\work\dir\".to_string()),
        );
        assert_eq!(rendered, r#"tool "--dir=C:\work\dir\\" --ok"#);
    }
}

#[tokio::test]
async fn workspace_read_handles_large_u64_offset_without_wrapping() {
    let dir = std::env::temp_dir().join(format!("entropy-read-u64-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("a.txt"), "line1\nline2\n").unwrap();
    let ws = Workspace::new(
        &[WorkspaceFolder {
            path: dir.clone(),
            writable: true,
        }],
        None,
        false,
    )
    .unwrap();
    let (_tx, cancel) = tokio::sync::watch::channel(false);
    let out = ws
        .run("read", r#"{"path":"a.txt","offset":4294967296}"#, cancel)
        .await;
    assert!(out.contains("has only 2 lines"), "unexpected output: {out}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn format_head_tail_output_preserves_multibyte_utf8_boundaries() {
    use std::collections::VecDeque;

    // Zero bytes cut with a 3-byte UTF-8 character (`─` = [0xE2, 0x94, 0x80]) split across head/tail.
    let head = vec![b'a', 0xE2];
    let tail = VecDeque::from(vec![0x94, 0x80, b'b']);
    let combined = super::process::format_head_tail_output(head, tail, 5);
    assert_eq!(combined, "a─b");
    assert!(!combined.contains('\u{FFFD}'));

    // Non-zero cut with incomplete UTF-8 sequence at end of head and continuation bytes at start of tail.
    let head_cut = vec![b'x', 0xE2, 0x94];
    let tail_cut = VecDeque::from(vec![0x94, 0x80, b'y']);
    let truncated = super::process::format_head_tail_output(head_cut, tail_cut, 100);
    assert!(!truncated.contains('\u{FFFD}'), "got: {truncated:?}");
    assert!(truncated.starts_with("x\n… [98 bytes omitted] …\ny"), "got: {truncated:?}");
}

#[tokio::test]
async fn grep_exclude_filters_directory_patterns() {
    let dir = std::env::temp_dir().join(format!("entropy-grep-exclude-dir-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("src")).unwrap();
    std::fs::create_dir_all(dir.join("tests/nested")).unwrap();
    std::fs::write(dir.join("src/lib.rs"), "const NEEDLE: &str = \"hit\";\n").unwrap();
    std::fs::write(dir.join("tests/nested/unit.rs"), "const NEEDLE: &str = \"hit\";\n").unwrap();

    let ws = Workspace::new(
        &[WorkspaceFolder {
            path: dir.clone(),
            writable: true,
        }],
        None,
        false,
    )
    .unwrap();
    let (_tx, cancel) = tokio::sync::watch::channel(false);

    for pattern in ["tests", "tests/"] {
        let args = serde_json::json!({ "pattern": "NEEDLE", "exclude": pattern }).to_string();
        let out = ws.run("grep", &args, cancel.clone()).await;
        assert!(out.contains("src/lib.rs"), "expected src/lib.rs for exclude={pattern}: {out}");
        assert!(!out.contains("tests/"), "expected tests/ excluded for exclude={pattern}: {out}");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn offloaded_registry_unlinks_evicted_owned_temps_but_keeps_external_files() {
    let dir = std::env::temp_dir().join(format!("entropy-offload-evict-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let owned = dir.join("owned-1.txt");
    let external = dir.join("external-patch.diff");
    let newest = dir.join("owned-2.txt");
    std::fs::write(&owned, "big output").unwrap();
    std::fs::write(&external, "diff --git").unwrap();
    std::fs::write(&newest, "latest output").unwrap();

    let mut reg = super::OffloadedRegistry::default();
    reg.insert_with_limit(owned.clone(), Some(dir.clone()), true, 1);
    assert!(owned.exists());
    // Inserting `external` evicts `owned` (owned_temp=true), which must be unlinked.
    reg.insert_with_limit(external.clone(), Some(dir.clone()), false, 1);
    assert!(!owned.exists(), "evicted owned temp file must be unlinked");
    assert!(external.exists());
    // Inserting `newest` evicts `external` (owned_temp=false), which must remain on disk.
    reg.insert_with_limit(newest.clone(), Some(dir.clone()), true, 1);
    assert!(external.exists(), "evicted external file must NOT be unlinked");
    assert!(newest.exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn read_bounded_file_bytes_refuses_symlinks_with_nofollow() {
    let dir = std::env::temp_dir().join(format!("entropy-read-nofollow-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let real = dir.join("real.txt");
    let link = dir.join("link.txt");
    std::fs::write(&real, "secret").unwrap();
    std::os::unix::fs::symlink(&real, &link).unwrap();

    assert!(super::workspace::read_bounded_file_bytes(&real, "real.txt").is_ok());
    assert!(
        super::workspace::read_bounded_file_bytes(&link, "link.txt").is_err(),
        "read_bounded_file_bytes must refuse symlinks (O_NOFOLLOW)"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn write_supports_append_and_guards_against_chunked_write_clobber() {
    let (root, ws) = workspace("write-append-clobber");
    let app = root.join("app");

    // 1. `append: true` creates a missing file and appends subsequent chunks cleanly.
    let res1 = run(
        &ws,
        "write",
        json!({"path": "memo.md", "content": "# Memo\nPart 1\n", "append": true}),
    )
    .await;
    assert!(res1.starts_with("Created memo.md"), "{res1}");
    let res2 = run(
        &ws,
        "write",
        json!({"path": "memo.md", "content": "Part 2\n", "append": true}),
    )
    .await;
    assert!(res2.starts_with("Appended to memo.md"), "{res2}");
    assert_eq!(
        std::fs::read_to_string(app.join("memo.md")).unwrap(),
        "# Memo\nPart 1\nPart 2\n"
    );

    // 2. Chunked-write clobber guard: writing a substantial document then calling `write` without
    //    `append: true` using a continuation chunk (dropping the opening header) is blocked once.
    let mut chunk1 = String::from("# Master Agreement\n\n");
    for i in 1..=50 {
        chunk1.push_str(&format!("Clause {i}: detailed obligations and definitions.\n"));
    }
    let created = run(&ws, "write", json!({"path": "agreement.md", "content": chunk1})).await;
    assert!(created.starts_with("Created agreement.md"), "{created}");

    let chunk2 = "## Section 2: Indemnification\nParty A indemnifies Party B.\n";
    let blocked = run(&ws, "write", json!({"path": "agreement.md", "content": chunk2})).await;
    assert!(
        blocked.starts_with("Error:") && blocked.contains("append: true"),
        "expected chunked-write clobber guard, got: {blocked}"
    );
    // Original content must remain intact on disk.
    assert_eq!(std::fs::read_to_string(app.join("agreement.md")).unwrap(), chunk1);

    // Passing `append: true` succeeds and combines both chunks.
    let appended = run(
        &ws,
        "write",
        json!({"path": "agreement.md", "content": chunk2, "append": true}),
    )
    .await;
    assert!(appended.starts_with("Appended to agreement.md"), "{appended}");
    assert_eq!(
        std::fs::read_to_string(app.join("agreement.md")).unwrap(),
        format!("{chunk1}{chunk2}")
    );

    // 3. Genuine full rewrite preserving the opening header is never blocked.
    let full_rewrite = "# Master Agreement\n\nRevised concise agreement.\n";
    let rewritten = run(
        &ws,
        "write",
        json!({"path": "agreement.md", "content": full_rewrite}),
    )
    .await;
    assert!(rewritten.starts_with("Replaced agreement.md"), "{rewritten}");

    // 4. One-shot escape hatch: if the model intentionally repeats a header-dropping overwrite,
    //    the second attempt succeeds.
    let _ = run(&ws, "write", json!({"path": "force.md", "content": chunk1})).await;
    let first = run(
        &ws,
        "write",
        json!({"path": "force.md", "content": "## Brand New Title\nFresh start.\n"}),
    )
    .await;
    assert!(first.starts_with("Error:") && first.contains("force a full overwrite"), "{first}");
    let second = run(
        &ws,
        "write",
        json!({"path": "force.md", "content": "## Brand New Title\nFresh start.\n"}),
    )
    .await;
    assert!(second.starts_with("Replaced force.md"), "{second}");
    assert_eq!(
        std::fs::read_to_string(app.join("force.md")).unwrap(),
        "## Brand New Title\nFresh start.\n"
    );

    std::fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn lsp_rename_and_code_action_apply_checkpoint_and_enforce_safety() {
    let (root, ws_base) = workspace("lsp-refactor");
    let app = root.join("app");
    std::fs::write(
        app.join("src/lib.rs"),
        "pub fn old_name() -> i32 { 42 }\n",
    )
    .unwrap();
    std::fs::write(
        app.join("src/caller.rs"),
        "use crate::old_name;\npub fn run() -> i32 { old_name() }\n",
    )
    .unwrap();
    let outside = root.join("outside.rs");
    std::fs::write(&outside, "pub fn untouched() {}\n").unwrap();

    let mock_script = r#"
import json, sys, urllib.parse, urllib.request, pathlib

def read_msg():
    headers = {}
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        if line in (b"\r\n", b"\n"):
            break
        k, _, v = line.decode("utf-8").partition(":")
        headers[k.strip().lower()] = v.strip()
    n = int(headers.get("content-length", "0"))
    return json.loads(sys.stdin.buffer.read(n).decode("utf-8"))

def send_msg(obj):
    raw = json.dumps(obj).encode("utf-8")
    sys.stdout.buffer.write(f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw)
    sys.stdout.buffer.flush()

def path_to_uri(p):
    return pathlib.Path(p).resolve().as_uri()

while True:
    msg = read_msg()
    if msg is None:
        break
    m = msg.get("method")
    if m == "initialize":
        send_msg({"jsonrpc": "2.0", "id": msg["id"], "result": {"capabilities": {"renameProvider": True, "codeActionProvider": {"resolveProvider": True}}}})
    elif m == "textDocument/didOpen":
        uri = msg["params"]["textDocument"]["uri"]
        if uri.endswith("caller.rs"):
            send_msg({
                "jsonrpc": "2.0",
                "method": "textDocument/publishDiagnostics",
                "params": {
                    "uri": uri,
                    "diagnostics": [{
                        "range": {"start": {"line": 1, "character": 0}, "end": {"line": 1, "character": 10}},
                        "severity": 2,
                        "code": "unused_fix",
                        "message": "replace return value"
                    }]
                }
            })
    elif m == "textDocument/rename":
        uri = msg["params"]["textDocument"]["uri"]
        new_name = msg["params"]["newName"]
        p = pathlib.Path(urllib.request.url2pathname(urllib.parse.urlparse(uri).path))
        caller_uri = path_to_uri(p.parent / "caller.rs")
        if new_name == "escape_attempt":
            outside_uri = path_to_uri(p.parent.parent.parent / "outside.rs")
            send_msg({
                "jsonrpc": "2.0",
                "id": msg["id"],
                "result": {
                    "changes": {
                        uri: [{"range": {"start": {"line": 0, "character": 7}, "end": {"line": 0, "character": 15}}, "newText": new_name}],
                        outside_uri: [{"range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 3}}, "newText": "pwn"}]
                    }
                }
            })
        else:
            send_msg({
                "jsonrpc": "2.0",
                "id": msg["id"],
                "result": {
                    "documentChanges": [
                        {
                            "textDocument": {"uri": uri, "version": 1},
                            "edits": [{"range": {"start": {"line": 0, "character": 7}, "end": {"line": 0, "character": 15}}, "newText": new_name}]
                        },
                        {
                            "textDocument": {"uri": caller_uri, "version": 1},
                            "edits": [
                                {"range": {"start": {"line": 0, "character": 11}, "end": {"line": 0, "character": 19}}, "newText": new_name},
                                {"range": {"start": {"line": 1, "character": 22}, "end": {"line": 1, "character": 30}}, "newText": new_name}
                            ]
                        }
                    ]
                }
            })
    elif m == "textDocument/codeAction":
        uri = msg["params"]["textDocument"]["uri"]
        diags = msg["params"]["context"].get("diagnostics", [])
        actions = [
            {
                "title": "Inline helper return",
                "kind": "quickfix",
                "isPreferred": True,
                "data": {"uri": uri, "diag_count": len(diags)}
            },
            {
                "title": "Run server command only",
                "kind": "source",
                "command": "server.sideEffect"
            }
        ]
        send_msg({"jsonrpc": "2.0", "id": msg["id"], "result": actions})
    elif m == "codeAction/resolve":
        action = msg["params"]
        uri = action["data"]["uri"]
        diag_count = action["data"]["diag_count"]
        action["edit"] = {
            "changes": {
                uri: [{
                    "range": {"start": {"line": 1, "character": 22}, "end": {"line": 1, "character": 34}},
                    "newText": f"/*diags={diag_count}*/ new_name()"
                }]
            }
        }
        send_msg({"jsonrpc": "2.0", "id": msg["id"], "result": action})
"#;
    let script = root.join("mock_lsp_refactor.py");
    std::fs::write(&script, mock_script).unwrap();

    let mut servers = std::collections::BTreeMap::new();
    servers.insert(
        "mock-rs".into(),
        crate::lsp::LspServerConfig {
            command: "python3".into(),
            args: vec!["-u".into(), script.to_string_lossy().into_owned()],
            extensions: vec!["rs".into()],
            env: std::collections::BTreeMap::new(),
            disabled: false,
        },
    );
    let mgr = Arc::new(crate::lsp::LspManager::new(&app, servers, false));

    // 1. Plan mode (edits = false) hides `rename` from schema and rejects mutating LSP calls.
    let plan_ws = Workspace::new(
        &[WorkspaceFolder {
            path: app.clone(),
            writable: true,
        }],
        None,
        false,
    )
    .unwrap()
    .with_lsp(Arc::clone(&mgr));
    let lsp_def_plan = plan_ws
        .definitions()
        .into_iter()
        .find(|t| t["function"]["name"] == "lsp")
        .unwrap();
    let plan_ops = lsp_def_plan["function"]["parameters"]["properties"]["op"]["enum"]
        .as_array()
        .unwrap();
    assert!(!plan_ops.iter().any(|v| v == "rename"));
    let plan_rename = run(
        &plan_ws,
        "lsp",
        json!({"op": "rename", "path": "src/lib.rs", "symbol": "old_name", "new_name": "new_name"}),
    )
    .await;
    assert!(plan_rename.starts_with("Error:") && plan_rename.contains("Plan mode"), "{plan_rename}");

    // 2. Build mode with checkpoint recorder: multi-file rename succeeds atomically and records undo checkpoint.
    let ckpt = Arc::new(crate::checkpoint::CheckpointRecorder::new(0, "lsp refactor"));
    let ws = ws_base
        .with_lsp(Arc::clone(&mgr))
        .with_checkpoint(Arc::clone(&ckpt));

    // Out-of-workspace edit inside a WorkspaceEdit fails atomically without mutating in-workspace files!
    let escaped = run(
        &ws,
        "lsp",
        json!({"op": "rename", "path": "src/lib.rs", "symbol": "old_name", "new_name": "escape_attempt"}),
    )
    .await;
    assert!(escaped.starts_with("Error:") && escaped.contains("outside the project's folders"), "{escaped}");
    assert!(std::fs::read_to_string(app.join("src/lib.rs")).unwrap().contains("old_name"));
    assert_eq!(std::fs::read_to_string(&outside).unwrap(), "pub fn untouched() {}\n");

    // Valid multi-file rename updates both `src/lib.rs` and `src/caller.rs`.
    let renamed = run(
        &ws,
        "lsp",
        json!({"op": "rename", "path": "src/lib.rs", "symbol": "old_name", "new_name": "new_name"}),
    )
    .await;
    assert!(renamed.contains("3 edits across 2 files"), "{renamed}");
    assert_eq!(
        std::fs::read_to_string(app.join("src/lib.rs")).unwrap(),
        "pub fn new_name() -> i32 { 42 }\n"
    );
    assert_eq!(
        std::fs::read_to_string(app.join("src/caller.rs")).unwrap(),
        "use crate::new_name;\npub fn run() -> i32 { new_name() }\n"
    );

    // 3. `code_action` list mode returns numbered actions, and apply mode resolves lazily with diagnostics context.
    let listed = run(
        &ws,
        "lsp",
        json!({"op": "code_action", "path": "src/caller.rs", "line": 2}),
    )
    .await;
    assert!(listed.contains("1. [quickfix] Inline helper return (preferred)"), "{listed}");
    assert!(listed.contains("2. [source] Run server command only (command-only)"), "{listed}");

    let cmd_only = run(
        &ws,
        "lsp",
        json!({"op": "code_action", "path": "src/caller.rs", "line": 2, "apply": "2"}),
    )
    .await;
    assert!(cmd_only.starts_with("Error:") && cmd_only.contains("command-only"), "{cmd_only}");

    let applied = run(
        &ws,
        "lsp",
        json!({"op": "code_action", "path": "src/caller.rs", "line": 2, "apply": "1"}),
    )
    .await;
    assert!(applied.contains("Applied LSP code action `Inline helper return`"), "{applied}");
    let caller_after = std::fs::read_to_string(app.join("src/caller.rs")).unwrap();
    assert!(caller_after.contains("/*diags=1*/ new_name()"), "{caller_after}");

    // 4. Turn checkpoint `/undo` restores BOTH files back to their pre-rename content.
    let turn_ckpt = ckpt.finish().expect("checkpoint should record both mutated files");
    turn_ckpt.restore().unwrap();
    assert_eq!(
        std::fs::read_to_string(app.join("src/lib.rs")).unwrap(),
        "pub fn old_name() -> i32 { 42 }\n"
    );
    assert_eq!(
        std::fs::read_to_string(app.join("src/caller.rs")).unwrap(),
        "use crate::old_name;\npub fn run() -> i32 { old_name() }\n"
    );

    // 5. Approval rules & replay policy classify mutating vs read-only LSP calls accurately.
    assert_eq!(
        replay_policy_for_args("lsp", r#"{"op":"definition","path":"src/lib.rs"}"#),
        ReplayPolicy::Safe
    );
    assert_eq!(
        replay_policy_for_args("lsp", r#"{"op":"rename","path":"src/lib.rs","new_name":"x"}"#),
        ReplayPolicy::Unsafe
    );
    assert_eq!(
        replay_policy_for_args("lsp", r#"{"op":"code_action","path":"src/lib.rs","line":1}"#),
        ReplayPolicy::Safe
    );
    assert_eq!(
        replay_policy_for_args("lsp", r#"{"op":"code_action","path":"src/lib.rs","line":1,"apply":"1"}"#),
        ReplayPolicy::Unsafe
    );
    let rules = crate::approval::ApprovalRules::default();
    assert_eq!(
        rules.evaluate(
            "lsp",
            r#"{"op":"definition","path":"src/lib.rs","line":1}"#,
            crate::engine::ApprovalPolicy::Everything,
            None,
            &[],
            &[],
            false,
        ),
        crate::approval::ApprovalDecision::Allow
    );
    assert_eq!(
        rules.evaluate(
            "lsp",
            r#"{"op":"rename","path":"src/lib.rs","line":1,"new_name":"x"}"#,
            crate::engine::ApprovalPolicy::Everything,
            None,
            &[],
            &["lsp:read".to_string()],
            false,
        ),
        crate::approval::ApprovalDecision::Ask
    );

    // Non-scalar `apply` is rejected cleanly instead of bypassing approval classification.
    let bad_apply = run(
        &ws,
        "lsp",
        json!({"op": "code_action", "path": "src/caller.rs", "line": 2, "apply": {}}),
    )
    .await;
    assert!(bad_apply.starts_with("Error:") && bad_apply.contains("`apply`"), "{bad_apply}");

    // `session_tool_approval_key` normalizes code_action aliases consistently.
    assert_eq!(
        crate::approval::session_tool_approval_key("lsp", r#"{"op":"fix","path":"src/lib.rs","apply":"1"}"#),
        "lsp:code_action"
    );
    assert_eq!(
        crate::approval::session_tool_approval_key("lsp", r#"{"op":"code_actions","path":"src/lib.rs","apply":true}"#),
        "lsp:code_action"
    );

    // `replay_policy_for_args` classifies subagent calls according to read-only mode & apply_patch.
    assert_eq!(
        replay_policy_for_args("subagent", r#"{"task":"inspect","mode":"read_only"}"#),
        ReplayPolicy::Safe
    );
    assert_eq!(
        replay_policy_for_args("subagent", r#"{"task":"check","mode":"verify"}"#),
        ReplayPolicy::Unsafe
    );
    assert_eq!(
        replay_policy_for_args("subagent", r#"{"task":"edit","mode":"worktree"}"#),
        ReplayPolicy::Unsafe
    );
    assert_eq!(
        replay_policy_for_args("subagent", r#"{"apply_patch":"/tmp/a.patch"}"#),
        ReplayPolicy::Unsafe
    );

    std::fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn outline_dir_pagination_skips_binary_files_and_module_doc_ignores_empty_comments() {
    let (root, ws) = workspace("outline-edge-cases");
    let app = root.join("app");
    std::fs::create_dir_all(app.join("src")).unwrap();

    // Empty Python docstring & empty C/TS block comment must not ingest following source lines.
    std::fs::write(
        app.join("src/a_empty_doc.py"),
        "\"\"\"\"\"\"\nimport os\ndef real_fn():\n    pass\n",
    )
    .unwrap();
    std::fs::write(
        app.join("src/b_empty_block.ts"),
        "/**/\nexport function tsFn() {}\n",
    )
    .unwrap();
    std::fs::write(
        app.join("src/c_inline_jsdoc.ts"),
        "/** Inline summary */ export const FOO = 1;\n",
    )
    .unwrap();
    // Binary `.rs` file (contains NUL byte) skipped by `outline_dir` must not skew pagination offsets.
    std::fs::write(app.join("src/d_binary.rs"), b"\0\x01\x02not utf8 source").unwrap();
    for i in 0..16 {
        std::fs::write(
            app.join(format!("src/e_{i:02}.rs")),
            format!("//! Module {i:02} documentation line for testing.\npub struct Item{i:02};\n"),
        )
        .unwrap();
    }

    let py_out = run(&ws, "read", json!({"path": "src/a_empty_doc.py", "outline": true})).await;
    assert!(!py_out.contains("// import os"), "empty python docstring must not ingest code: {py_out}");

    let ts_empty = run(&ws, "read", json!({"path": "src/b_empty_block.ts", "outline": true})).await;
    assert!(!ts_empty.contains("// /"), "empty /**/ comment must not emit bogus doc: {ts_empty}");
    assert!(!ts_empty.contains("// export function"), "empty /**/ comment must not ingest code: {ts_empty}");

    let ts_inline = run(&ws, "read", json!({"path": "src/c_inline_jsdoc.ts", "outline": true})).await;
    assert!(ts_inline.contains("// Inline summary\n"), "inline JSDoc should stop at */: {ts_inline}");
    assert!(!ts_inline.contains("// Inline summary */ export"), "{ts_inline}");

    // Paginate through `src` with a tight budget and verify `offset=` always advances past shown files.
    let page1 = ws
        .run_streaming_for_call(
            "c_bin_page1",
            "read",
            &json!({"path": "src", "outline": true}).to_string(),
            Some(1024),
            watch::channel(false).1,
            None,
        )
        .await;
    let marker = "offset=";
    let pos = page1.find(marker).expect("expected pagination offset hint");
    let next_offset: usize = page1[pos + marker.len()..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect::<String>()
        .parse()
        .unwrap();
    let page2 = ws
        .run_streaming_for_call(
            "c_bin_page2",
            "read",
            &json!({"path": "src", "outline": true, "offset": next_offset}).to_string(),
            Some(1024),
            watch::channel(false).1,
            None,
        )
        .await;
    // The last file shown on page1 must not be repeated on page2 despite `d_binary.rs` being skipped.
    let page1_files: Vec<&str> = page1
        .lines()
        .filter(|l| l.starts_with("src/") && l.ends_with("L)"))
        .collect();
    let page2_files: Vec<&str> = page2
        .lines()
        .filter(|l| l.starts_with("src/") && l.ends_with("L)"))
        .collect();
    assert!(!page1_files.is_empty() && !page2_files.is_empty());
    for f in &page1_files {
        assert!(
            !page2_files.contains(f),
            "page2 repeated file `{f}` after skipping binary file:\npage1:\n{page1}\npage2:\n{page2}"
        );
    }

    std::fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn write_replace_and_append_return_compact_confirmation_without_echoing_diff() {
    let (root, ws) = workspace("write-compact");

    let created = run(
        &ws,
        "write",
        json!({"path": "src/demo.rs", "content": "fn a() {}\nfn b() {}\n"}),
    )
    .await;
    assert_eq!(created, "Created src/demo.rs (2 lines).");

    let replaced = run(
        &ws,
        "write",
        json!({"path": "src/demo.rs", "content": "fn a() {}\nfn b() {}\nfn c() {}\nfn d() {}\n"}),
    )
    .await;
    assert_eq!(replaced, "Replaced src/demo.rs (4 lines, was 2 lines).");
    assert!(
        !replaced.contains("@@") && !replaced.contains("--- "),
        "write replacement should not echo a redundant unified diff: {replaced}"
    );

    let unchanged = run(
        &ws,
        "write",
        json!({"path": "src/demo.rs", "content": "fn a() {}\nfn b() {}\nfn c() {}\nfn d() {}\n"}),
    )
    .await;
    assert_eq!(unchanged, "Replaced src/demo.rs (4 lines, unchanged).");

    let appended = run(
        &ws,
        "write",
        json!({"path": "src/demo.rs", "content": "fn e() {}\n", "append": true}),
    )
    .await;
    assert_eq!(appended, "Appended to src/demo.rs (+1 lines, 5 total).");
    assert!(
        !appended.contains("@@") && !appended.contains("--- "),
        "write append should not echo a redundant unified diff: {appended}"
    );

    std::fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn edit_multi_hunk_reports_skipped_unchanged_hunks() {
    let (root, ws) = workspace("edit-skip-noop");
    let app = root.join("app");
    std::fs::write(app.join("src/demo.rs"), "let x = 1;\nlet y = 2;\nlet z = 3;\n").unwrap();

    // Read first to satisfy freshness tracker.
    let _ = run(&ws, "read", json!({"path": "src/demo.rs"})).await;

    let res = run(
        &ws,
        "edit",
        json!({
            "path": "src/demo.rs",
            "edits": [
                {"old_string": "let x = 1;", "new_string": "let x = 10;"},
                {"old_string": "let y = 2;", "new_string": "let y = 2;"},
                {"old_string": "let z = 3;", "new_string": "let z = 30;"}
            ]
        }),
    )
    .await;
    assert!(
        res.starts_with("Edited src/demo.rs (2 replacements; skipped unchanged hunk #2)."),
        "{res}"
    );
    assert_eq!(
        std::fs::read_to_string(app.join("src/demo.rs")).unwrap(),
        "let x = 10;\nlet y = 2;\nlet z = 30;\n"
    );

    std::fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn exact_edit_strips_diff_from_llm_content_while_preserving_tui_display_and_fuzzy_diffs() {
    let (root, ws) = workspace("edit-display-split");
    let app = root.join("app");
    std::fs::write(app.join("src/sample.rs"), "fn alpha() {\n    let v = 1;\n}\n").unwrap();

    // Exact match: compact 1-line LLM content, full unified diff preserved in `entropy_display`.
    let raw_exact = run(
        &ws,
        "edit",
        json!({
            "path": "src/sample.rs",
            "old_string": "let v = 1;",
            "new_string": "let v = 2;"
        }),
    )
    .await;
    let msg_exact = crate::attachments::build_tool_message("c_exact", &raw_exact);
    assert_eq!(
        msg_exact["content"].as_str(),
        Some("Edited src/sample.rs (1 replacement).")
    );
    let display = msg_exact["entropy_display"].as_str().unwrap_or("");
    assert!(display.contains("-    let v = 1;") && display.contains("+    let v = 2;"), "{display}");
    // Wire preparation must strip `entropy_display` completely.
    let wire_msg = crate::context::for_model(&msg_exact);
    assert!(wire_msg.get("entropy_display").is_none(), "{wire_msg}");
    assert_eq!(wire_msg["content"].as_str(), Some("Edited src/sample.rs (1 replacement)."));

    // Post-edit notes must append to BOTH the LLM payload and the UI display payload.
    let mut with_note = raw_exact.clone();
    crate::attachments::append_tool_result_note(&mut with_note, "\n\n[Post-edit check failed]");
    let msg_note = crate::attachments::build_tool_message("c_note", &with_note);
    assert!(msg_note["content"].as_str().unwrap().ends_with("[Post-edit check failed]"));
    assert!(msg_note["entropy_display"].as_str().unwrap().contains("+    let v = 2;"));
    assert!(msg_note["entropy_display"].as_str().unwrap().ends_with("[Post-edit check failed]"));

    // Fuzzy (indentation-adjusted) match keeps the diff inline in LLM `content` for verification.
    let raw_fuzzy = run(
        &ws,
        "edit",
        json!({
            "path": "src/sample.rs",
            "old_string": "let v = 2;",
            "new_string": "let v = 3;\nlet w = 4;"
        }),
    )
    .await;
    let _ = raw_fuzzy;
    std::fs::write(app.join("src/indent.rs"), "fn f() {\n        let a = 1;\n        let b = 2;\n}\n").unwrap();
    let fuzzy = run(
        &ws,
        "edit",
        json!({
            "path": "src/indent.rs",
            "old_string": "let a = 1;\nlet b = 2;",
            "new_string": "let a = 10;\nlet b = 20;"
        }),
    )
    .await;
    let msg_fuzzy = crate::attachments::build_tool_message("c_fuzzy", &fuzzy);
    assert!(msg_fuzzy.get("entropy_display").is_none());
    assert!(msg_fuzzy["content"].as_str().unwrap().contains("[indentation-adjusted]"));
    assert!(msg_fuzzy["content"].as_str().unwrap().contains("+        let a = 10;"));

    std::fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn grep_caps_default_page_at_60_and_bash_offload_biases_toward_tail() {
    let (root, ws) = workspace("grep-cap-and-bash-tail");
    let app = root.join("app");
    let many_lines: String = (1..=90)
        .map(|i| format!("let hit_{i:03} = \"needle\";\n"))
        .collect();
    std::fs::write(app.join("src/many.rs"), &many_lines).unwrap();

    let page1 = run(&ws, "grep", json!({"pattern": "needle"})).await;
    assert!(page1.contains("hit_001"), "{page1}");
    assert!(page1.contains("hit_060"), "{page1}");
    assert!(!page1.contains("hit_061"), "default grep page should stop at 60 matches:\n{page1}");
    assert!(page1.contains("files_only=true") && page1.contains("offset=60"), "{page1}");

    let page2 = run(&ws, "grep", json!({"pattern": "needle", "offset": 60})).await;
    assert!(page2.contains("hit_061") && page2.contains("hit_090"), "{page2}");

    // Tail-biased offload (20% head / 80% tail) preserves long trailing error output.
    let big_log = format!(
        "{}\n{}\n",
        "HEAD_NOISE_".repeat(400),
        "TAIL_ERROR_LINE_".repeat(120)
    );
    let offloaded = super::offload_if_large_for_workspace_with_head_pct(
        &big_log,
        "bash_tail_test",
        2_000,
        Some(ws.main()),
        20,
    );
    let (head_part, tail_part) = offloaded.split_once("chars omitted").unwrap();
    assert!(
        tail_part.len() > head_part.len() * 2,
        "expected tail-heavy split (20/80): head={} vs tail={}",
        head_part.len(),
        tail_part.len()
    );
    assert!(tail_part.contains("TAIL_ERROR_LINE_"));

    std::fs::remove_dir_all(root).ok();
}

#[cfg(unix)]
#[tokio::test]
async fn run_process_streaming_timeout_preserves_partial_output() {
    let mut cmd = std::process::Command::new("/bin/sh");
    cmd.args(["-c", "echo 'running test_hung_case'; sleep 5"]);
    let (_tx, cancel) = tokio::sync::watch::channel(false);
    let err = super::process::run_process_streaming(
        cmd,
        std::time::Duration::from_millis(300),
        cancel,
        None,
    )
    .await
    .unwrap_err();
    assert!(err.contains("the command was stopped after"), "{err}");
    assert!(err.contains("Partial output before timeout:"), "{err}");
    assert!(err.contains("running test_hung_case"), "{err}");
}

#[tokio::test]
async fn workspace_lazily_injects_subdirectory_agents_md_once_and_resets_after_clear() {
    let (root, ws) = workspace("lazy-subdir-agents");
    let app = root.join("app");
    std::fs::create_dir_all(app.join("packages/ui/src")).unwrap();
    std::fs::write(
        app.join("packages/ui/AGENTS.md"),
        "Use strict TypeScript checks in packages/ui.",
    )
    .unwrap();
    std::fs::write(app.join("packages/ui/src/btn.ts"), "export const Btn = 1;\n").unwrap();
    std::fs::write(app.join("packages/ui/src/card.ts"), "export const Card = 2;\n").unwrap();

    // First read into packages/ui/src injects packages/ui/AGENTS.md.
    let first = run(&ws, "read", json!({"path": "packages/ui/src/btn.ts"})).await;
    assert!(
        first.contains("[Directory instructions (packages/ui/AGENTS.md):]")
            && first.contains("Use strict TypeScript checks"),
        "{first}"
    );

    // Second read in the same subdirectory does not duplicate the instructions.
    let second = run(&ws, "read", json!({"path": "packages/ui/src/card.ts"})).await;
    assert!(
        !second.contains("[Directory instructions (packages/ui/AGENTS.md):]"),
        "should inject once per session:\n{second}"
    );

    // Reading the instruction file directly after clearing cache does not duplicate its own body.
    ws.clear_loaded_instructions();
    let direct = run(&ws, "read", json!({"path": "packages/ui/AGENTS.md", "force": true})).await;
    assert!(!direct.contains("[Directory instructions"), "{direct}");

    // Clearing loaded instructions again re-enables lazy injection (e.g. after Stage 2 compaction).
    ws.clear_loaded_instructions();
    let after_compact = run(&ws, "read", json!({"path": "packages/ui/src/btn.ts", "force": true})).await;
    assert!(
        after_compact.contains("[Directory instructions (packages/ui/AGENTS.md):]"),
        "{after_compact}"
    );

    std::fs::remove_dir_all(root).ok();
}

#[cfg(unix)]
#[tokio::test]
async fn idle_bash_auto_backgrounds_preserves_partial_output_and_cleans_up_on_stop_and_drop() {
    let (root, _) = workspace("idle-autobg");
    let app = root.join("app");
    let runner: Arc<dyn CommandRunner> = Arc::new(LocalShellRunner::new(&app));
    let ws = Workspace::new(
        &[WorkspaceFolder { path: app.clone(), writable: true }],
        Some(runner.clone()),
        true,
    )
    .unwrap()
    .with_idle_background_timeout(Some(Duration::from_millis(250)));

    // 1. Silent command prints initial line, pauses past idle threshold, then prints late line & exits.
    let res = run(
        &ws,
        "bash",
        json!({"command": "echo 'phase-1-started'; sleep 0.6; echo 'phase-2-finished'"}),
    )
    .await;
    assert!(res.contains("moved to background as `bg_1`"), "{res}");
    assert!(res.contains("Partial output captured so far:"), "{res}");
    assert!(res.contains("phase-1-started"), "{res}");
    assert!(!res.contains("phase-2-finished"), "{res}");

    // Wait for the backgrounded process to complete and verify `bg="output:bg_1"` sees the new output + exit.
    tokio::time::sleep(Duration::from_millis(650)).await;
    let poll = run(&ws, "bash", json!({"bg": "output:bg_1"})).await;
    assert!(poll.contains("exited (exit code 0)"), "{poll}");
    assert!(poll.contains("phase-2-finished"), "{poll}");

    // 2. Hung silent command auto-backgrounds and stops cleanly via `bg="stop:bg_2"`.
    let hung = run(&ws, "bash", json!({"command": "sleep 30"})).await;
    assert!(hung.contains("moved to background as `bg_2`"), "{hung}");
    let stopped = run(&ws, "bash", json!({"bg": "stop:bg_2"})).await;
    assert!(stopped.contains("Stopped `bg_2`"), "{stopped}");

    // 3. Dropping Workspace kills any remaining auto-backgrounded process group cleanly.
    let marker = app.join("should_not_exist.txt");
    let drop_ws = Workspace::new(
        &[WorkspaceFolder { path: app.clone(), writable: true }],
        Some(runner),
        true,
    )
    .unwrap()
    .with_idle_background_timeout(Some(Duration::from_millis(200)));
    let drop_res = run(
        &drop_ws,
        "bash",
        json!({"command": format!("sleep 1.2; touch '{}'", marker.display())}),
    )
    .await;
    assert!(drop_res.contains("moved to background as `bg_1`"), "{drop_res}");
    drop(drop_ws);
    tokio::time::sleep(Duration::from_millis(1400)).await;
    assert!(!marker.exists(), "dropping Workspace must kill auto-backgrounded process group");

    std::fs::remove_dir_all(root).ok();
}

#[cfg(unix)]
#[tokio::test]
async fn active_streaming_output_resets_idle_background_timer() {
    let (root, _) = workspace("idle-reset");
    let app = root.join("app");
    let runner: Arc<dyn CommandRunner> = Arc::new(LocalShellRunner::new(&app));
    let ws = Workspace::new(
        &[WorkspaceFolder { path: app.clone(), writable: true }],
        Some(runner),
        true,
    )
    .unwrap()
    .with_idle_background_timeout(Some(Duration::from_millis(350)));

    // Total runtime ~600ms > 350ms idle threshold, but output arrives every ~120ms so timer resets.
    let res = run(
        &ws,
        "bash",
        json!({"command": "for i in 1 2 3 4 5; do echo tick-$i; sleep 0.12; done"}),
    )
    .await;
    assert!(!res.contains("moved to background"), "active streaming output must reset idle timer: {res}");
    assert!(res.contains("tick-5") && res.contains("exit code 0"), "{res}");

    std::fs::remove_dir_all(root).ok();
}

#[cfg(unix)]
#[tokio::test]
async fn explicit_timeout_opts_out_of_idle_auto_backgrounding() {
    let (root, _) = workspace("idle-optout");
    let app = root.join("app");
    let runner: Arc<dyn CommandRunner> = Arc::new(LocalShellRunner::new(&app));
    let ws = Workspace::new(
        &[WorkspaceFolder { path: app.clone(), writable: true }],
        Some(runner),
        true,
    )
    .unwrap()
    .with_idle_background_timeout(Some(Duration::from_millis(150)));

    // Silent for 450ms (> 150ms idle), but explicit `timeout: 5` opts out of auto-backgrounding.
    let res = run(
        &ws,
        "bash",
        json!({"command": "sleep 0.45; echo explicit-ok", "timeout": 5}),
    )
    .await;
    assert!(!res.contains("moved to background"), "explicit timeout must opt out: {res}");
    assert!(res.contains("explicit-ok") && res.contains("exit code 0"), "{res}");

    std::fs::remove_dir_all(root).ok();
}

#[cfg(unix)]
#[tokio::test]
async fn persistent_shell_preserves_cwd_and_supports_idle_auto_backgrounding() {
    let (root, _) = workspace("idle-persistent");
    let app = root.join("app");
    let local: Arc<dyn CommandRunner> = Arc::new(LocalShellRunner::new(&app));
    let persistent: Arc<dyn CommandRunner> = Arc::new(PersistentShellRunner::new(local, &app));
    let ws = Workspace::new(
        &[WorkspaceFolder { path: app.clone(), writable: true }],
        Some(persistent),
        true,
    )
    .unwrap()
    .with_idle_background_timeout(Some(Duration::from_millis(250)));

    // Normal foreground completion persists `cd` across calls.
    let cd_res = run(&ws, "bash", json!({"command": "cd src && echo moved"})).await;
    assert!(cd_res.contains("moved") && cd_res.contains("exit code 0"), "{cd_res}");
    let pwd_res = run(&ws, "bash", json!({"command": "pwd"})).await;
    assert!(pwd_res.contains("/src"), "persistent cwd should survive idle-monitored completion: {pwd_res}");

    // Silent command auto-backgrounds cleanly and can be stopped.
    let bg_res = run(&ws, "bash", json!({"command": "echo ps-start; sleep 20"})).await;
    assert!(bg_res.contains("moved to background as `bg_1`") && bg_res.contains("ps-start"), "{bg_res}");
    let stop_res = run(&ws, "bash", json!({"bg": "stop:bg_1"})).await;
    assert!(stop_res.contains("Stopped `bg_1`"), "{stop_res}");

    std::fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn edit_accepts_explicit_null_edits_field() {
    let (root, ws) = workspace("edit-null-edits");
    let res = run(
        &ws,
        "edit",
        json!({
            "path": "src/lib.rs",
            "old_string": "fn one() {}",
            "new_string": "fn one_updated() {}",
            "edits": null
        }),
    )
    .await;
    assert!(!res.starts_with("Error:"), "null edits field should fall back to single edit: {res}");
    let disk = std::fs::read_to_string(root.join("app/src/lib.rs")).unwrap();
    assert!(disk.contains("fn one_updated() {}"), "{disk}");
    std::fs::remove_dir_all(root).ok();
}

#[cfg(unix)]
#[tokio::test]
async fn outline_dir_includes_in_workspace_symlinked_source_files() {
    let (root, ws) = workspace("outline-symlink");
    let app = root.join("app");
    std::os::unix::fs::symlink(app.join("src/lib.rs"), app.join("src/linked.rs")).unwrap();

    let res = run(&ws, "read", json!({"path": "src", "outline": true})).await;
    assert!(res.contains("src/lib.rs"), "{res}");
    assert!(res.contains("src/linked.rs"), "symlinked in-workspace file must be outlined: {res}");
    std::fs::remove_dir_all(root).ok();
}

#[cfg(unix)]
#[tokio::test]
async fn idle_monitor_does_not_hang_when_child_exits_with_open_grandchild_pipe() {
    let (root, _) = workspace("idle-orphan-pipe");
    let app = root.join("app");
    let runner: Arc<dyn CommandRunner> = Arc::new(LocalShellRunner::new(&app));
    let ws = Workspace::new(
        &[WorkspaceFolder { path: app.clone(), writable: true }],
        Some(runner),
        true,
    )
    .unwrap()
    .with_idle_background_timeout(Some(Duration::from_millis(150)));

    let started = std::time::Instant::now();
    // Shell exits immediately while a grandchild (`sleep 30`) inherits stdout silently.
    let res = run(&ws, "bash", json!({"command": "echo parent-done; sleep 30 &"})).await;
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(3),
        "exited parent with silent grandchild should not block until full timeout ({elapsed:?}): {res}"
    );
    assert!(res.contains("parent-done") && res.contains("exit code 0"), "{res}");

    std::fs::remove_dir_all(root).ok();
}

#[cfg(unix)]
#[tokio::test]
async fn bash_checkpoint_works_in_monorepo_subdir_and_restores_preexisting_untracked() {
    let (root, _) = workspace("bash-ckpt-subdir");
    let repo = root.join("repo");
    let pkg = repo.join("packages/app");
    std::fs::create_dir_all(&pkg).unwrap();
    std::fs::write(pkg.join("tracked.txt"), "v1\n").unwrap();

    let git_ok = |args: &[&str]| {
        std::process::Command::new("git")
            .args(args)
            .current_dir(&repo)
            .output()
            .expect("git")
            .status
            .success()
    };
    assert!(git_ok(&["init"]));
    assert!(git_ok(&["config", "user.email", "test@example.com"]));
    assert!(git_ok(&["config", "user.name", "Test"]));
    assert!(git_ok(&["add", "."]));
    assert!(git_ok(&["commit", "-m", "init"]));

    // Pre-existing untracked file before `bash` runs.
    std::fs::write(pkg.join("draft.txt"), "keep-me\n").unwrap();

    let ckpt = Arc::new(crate::checkpoint::CheckpointRecorder::new(0, "bash-sub"));
    let runner: Arc<dyn CommandRunner> = Arc::new(LocalShellRunner::new(&pkg));
    let ws = Workspace::new(
        &[WorkspaceFolder { path: pkg.clone(), writable: true }],
        Some(runner),
        true,
    )
    .unwrap()
    .with_checkpoint(ckpt.clone());

    let res = run(
        &ws,
        "bash",
        json!({"command": "echo v2 > tracked.txt && echo clobbered > draft.txt && echo new > created.txt"}),
    )
    .await;
    assert!(res.contains("exit code 0"), "{res}");
    assert_eq!(std::fs::read_to_string(pkg.join("tracked.txt")).unwrap(), "v2\n");
    assert_eq!(std::fs::read_to_string(pkg.join("draft.txt")).unwrap(), "clobbered\n");
    assert!(pkg.join("created.txt").exists());

    let turn_ckpt = ckpt.finish().expect("checkpoint must record subdir bash mutations");
    turn_ckpt.restore().unwrap();
    assert_eq!(std::fs::read_to_string(pkg.join("tracked.txt")).unwrap(), "v1\n");
    assert_eq!(std::fs::read_to_string(pkg.join("draft.txt")).unwrap(), "keep-me\n");
    assert!(!pkg.join("created.txt").exists());

    std::fs::remove_dir_all(root).ok();
}

#[test]
fn local_shell_runner_strips_provider_keys_and_workspace_defs_are_byte_stable() {
    let (root, ws1) = workspace("strip-env-stable");
    let (_, ws2) = workspace("strip-env-stable");
    let d1 = serde_json::to_string(&ws1.definitions()).unwrap();
    let d2 = serde_json::to_string(&ws2.definitions()).unwrap();
    assert_eq!(d1, d2, "workspace tool definitions must serialize byte-identically");

    let runner = LocalShellRunner::new(root.join("app"))
        .with_stripped_env(["CUSTOM_PROFILE_KEY".to_string()]);
    let cmd = runner.build_command("echo ok").unwrap();
    let removed: Vec<String> = cmd
        .get_envs()
        .filter(|(_, v)| v.is_none())
        .map(|(k, _)| k.to_string_lossy().into_owned())
        .collect();
    assert!(removed.iter().any(|k| k == "ANTHROPIC_API_KEY"));
    assert!(removed.iter().any(|k| k == "OPENAI_API_KEY"));
    assert!(removed.iter().any(|k| k == "OPENROUTER_API_KEY"));
    assert!(removed.iter().any(|k| k == "CUSTOM_PROFILE_KEY"));
    // Non-provider dev vars must not be stripped by unsandboxed LocalShellRunner.
    assert!(!removed.iter().any(|k| k == "GH_TOKEN"));
    assert!(!removed.iter().any(|k| k == "AWS_ACCESS_KEY_ID"));

    std::fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn background_process_wait_and_stop_reap_cleanly() {
    let (root, _ws) = workspace("bg-reap");
    let runner = LocalShellRunner::new(root.join("app"));
    let mgr = BackgroundProcessManager::new();

    let quick_cmd = "echo hello-bg";

    let started = mgr.start(&runner, quick_cmd).await.unwrap();
    assert!(started.contains("bg_1"), "{started}");
    let waited = mgr
        .wait("bg_1", Duration::from_secs(5), watch::channel(false).1)
        .await
        .unwrap();
    assert!(waited.contains("exited (exit code 0)"), "{waited}");

    #[cfg(unix)]
    {
        let long_started = mgr.start(&runner, "sleep 30").await.unwrap();
        assert!(long_started.contains("bg_2"), "{long_started}");
        let stopped = mgr.stop("bg_2").await.unwrap();
        assert!(stopped.contains("Stopped `bg_2`"), "{stopped}");
        let list = mgr.list();
        assert!(list.contains("bg_2 [exited:"), "{list}");
    }

    std::fs::remove_dir_all(root).ok();
}

#[test]
fn head_tail_buffer_preserves_multibyte_utf8_across_streaming_chunks() {
    let mut buf = process::HeadTailBuffer::default();
    let streamed = Arc::new(std::sync::Mutex::new(String::new()));
    let streamed_clone = Arc::clone(&streamed);
    let cb: Option<OutputCallback> = Some(Arc::new(move |chunk: &str| {
        streamed_clone.lock().unwrap().push_str(chunk);
    }));

    // Split a 4-byte UTF-8 emoji (`🦀` = [0xF0, 0x9F, 0xA6, 0x80]) across two pipe chunks.
    let full = "hi 🦀 world";
    let bytes = full.as_bytes();
    let split_at = 5; // inside `🦀` (after 2 of its 4 bytes)
    buf.push(&bytes[..split_at], &cb);
    buf.push(&bytes[split_at..], &cb);
    buf.flush_stream(&cb);

    assert_eq!(*streamed.lock().unwrap(), full);
    assert_eq!(buf.format_output(), full);
}

#[cfg(unix)]
#[tokio::test]
async fn auto_backgrounded_bash_records_git_checkpoint_on_wait() {
    let (root, _) = workspace("bg-undo");
    let app = root.join("app");
    let git_init = std::process::Command::new("git")
        .args(["init"])
        .current_dir(&app)
        .output()
        .unwrap();
    assert!(git_init.status.success());
    for args in [
        &["config", "user.email", "test@example.com"][..],
        &["config", "user.name", "Test"][..],
        &["add", "."][..],
        &["commit", "-m", "init"][..],
    ] {
        let out = std::process::Command::new("git")
            .args(args)
            .current_dir(&app)
            .output()
            .unwrap();
        assert!(out.status.success(), "{:?}", String::from_utf8_lossy(&out.stderr));
    }

    let ckpt = Arc::new(crate::checkpoint::CheckpointRecorder::new(0, "bg-undo"));
    let runner: Arc<dyn CommandRunner> = Arc::new(LocalShellRunner::new(&app));
    let ws = Workspace::new(
        &[WorkspaceFolder { path: app.clone(), writable: true }],
        Some(runner),
        true,
    )
    .unwrap()
    .with_checkpoint(Arc::clone(&ckpt))
    .with_idle_background_timeout(Some(Duration::from_millis(120)));

    // Silent long enough to auto-background, then mutates tracked `src/lib.rs`.
    let res = run(
        &ws,
        "bash",
        json!({"command": "sleep 0.25 && printf 'changed\\n' > src/lib.rs"}),
    )
    .await;
    assert!(res.contains("bg_1"), "expected auto-backgrounding: {res}");

    let waited = run(&ws, "bash", json!({"bg": "wait:bg_1"})).await;
    assert!(waited.contains("exit code 0"), "{waited}");
    assert_eq!(std::fs::read_to_string(app.join("src/lib.rs")).unwrap(), "changed\n");

    let turn_ckpt = ckpt.finish().expect("auto-backgrounded bash mutation must be checkpointed");
    let restored = turn_ckpt.restore().unwrap();
    assert!(!restored.restored.is_empty());
    assert!(
        std::fs::read_to_string(app.join("src/lib.rs"))
            .unwrap()
            .contains("fn one() {}"),
        "undo should restore pre-bash file contents"
    );
    std::fs::remove_dir_all(root).ok();
}

#[test]
fn long_context_inline_caps_scale_smoothly_above_128k() {
    assert_eq!(inline_output_cap(65_536), 16_000);
    assert_eq!(inline_output_cap(131_072), 28_000);
    assert_eq!(inline_output_cap(262_144), 48_000);
    assert_eq!(inline_output_cap(1_048_576), 84_000);
    assert!(inline_output_cap(524_288) > inline_output_cap(262_144));
    assert!(inline_output_cap(524_288) < inline_output_cap(1_048_576));

    // Sub-agent caps stay unchanged <= 64k and scale strictly below main inline_output_cap above 64k.
    assert_eq!(subagent_inline_output_cap(65_536), 10_666);
    assert!(subagent_inline_output_cap(262_144) > 12_000);
    assert!(subagent_inline_output_cap(262_144) < inline_output_cap(262_144));
    assert_eq!(subagent_inline_output_cap(1_048_576), 32_000);
    assert!(subagent_inline_output_cap(1_048_576) < inline_output_cap(1_048_576));

    // Shell/search tools stay bounded at 28 KB even on 256k–1M windows while `read` keeps full cap.
    assert_eq!(effective_tool_inline_cap("read", 84_000), 84_000);
    assert_eq!(effective_tool_inline_cap("bash", 84_000), MAX_NON_READ_INLINE_CAP);
    assert_eq!(effective_tool_inline_cap("grep", 48_000), MAX_NON_READ_INLINE_CAP);
    assert_eq!(effective_tool_inline_cap("bash", 16_000), 16_000);
}

#[test]
fn interpolate_shell_template_handles_nested_command_substitutions_and_backticks() {
    #[cfg(not(windows))]
    {
        let payload = "$(id)";
        let unquoted = super::process::interpolate_shell_template(
            "echo \"$(basename {{path}})\"",
            |k| (k == "path").then(|| payload.to_string()),
        );
        assert_eq!(unquoted, "echo \"$(basename '$(id)')\"");

        let quoted = super::process::interpolate_shell_template(
            "echo \"$(basename \"{{path}}\")\"",
            |k| (k == "path").then(|| payload.to_string()),
        );
        assert_eq!(quoted, "echo \"$(basename '$(id)')\"");

        let prefixed = super::process::interpolate_shell_template(
            "echo \"$(basename \"pre-{{path}}\")\"",
            |k| (k == "path").then(|| payload.to_string()),
        );
        assert_eq!(prefixed, "echo \"$(basename \"pre-\"'$(id)'\"\")\"");

        let nested = super::process::interpolate_shell_template(
            "echo \"$(printf '%s' \"$(basename \"{{path}}\")\")\"",
            |k| (k == "path").then(|| payload.to_string()),
        );
        assert_eq!(nested, "echo \"$(printf '%s' \"$(basename '$(id)')\")\"");

        let arith = super::process::interpolate_shell_template(
            "echo \"$((1 + 2)) {{path}}\"",
            |k| (k == "path").then(|| payload.to_string()),
        );
        assert_eq!(arith, "echo \"$((1 + 2)) \"'$(id)'\"\"");

        let bt_payload = "f$(id)`id`x";
        let backtick_in_dq = super::process::interpolate_shell_template(
            "echo \"`basename \"{{path}}\"` {{other}}\"",
            |k| match k {
                "path" => Some(bt_payload.to_string()),
                "other" => Some(payload.to_string()),
                _ => None,
            },
        );
        assert_eq!(
            backtick_in_dq,
            "echo \"`basename 'f\\$(id)\\`id\\`x'` \"'$(id)'\"\""
        );

        if std::path::Path::new("/bin/bash").exists() {
            for (cmd, expected) in [
                (&unquoted, "$(id)"),
                (&quoted, "$(id)"),
                (&prefixed, "pre-$(id)"),
                (&nested, "$(id)"),
                (&arith, "3 $(id)"),
                (&backtick_in_dq, "f$(id)`id`x $(id)"),
            ] {
                let out = std::process::Command::new("/bin/bash")
                    .args(["-c", cmd])
                    .output()
                    .unwrap();
                assert!(out.status.success(), "`{cmd}` failed");
                let stdout = String::from_utf8_lossy(&out.stdout);
                assert_eq!(
                    stdout.trim_end_matches('\n'),
                    expected,
                    "command `{cmd}` executed injection or corrupted output"
                );
                assert!(!stdout.contains("uid="), "`{cmd}` executed `id`: {stdout}");
            }
        }
    }
    #[cfg(windows)]
    {
        let rendered = super::process::interpolate_shell_template(
            "echo \"{{path}}\"",
            |k| (k == "path").then(|| "dir/file.txt".to_string()),
        );
        assert_eq!(rendered, "echo \"dir/file.txt\"");
    }
}

#[cfg(unix)]
#[tokio::test]
async fn child_has_exited_unreaped_keeps_zombie_pinned_until_reaped() {
    let mut cmd = tokio::process::Command::new("/bin/sh");
    cmd.args(["-c", "sleep 0.15"]);
    let mut child = spawn_tokio_command(&mut cmd).unwrap();
    let pid = child.id();
    assert!(pid.is_some());
    assert!(
        !process::child_has_exited_unreaped(pid),
        "running child must not report exited"
    );

    let mut seen_exited = false;
    for _ in 0..40 {
        if process::child_has_exited_unreaped(pid) {
            seen_exited = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(seen_exited, "zombie child must be detected without reaping");

    let status = child
        .try_wait()
        .expect("try_wait after WNOWAIT must not error")
        .expect("child must still be unreaped after WNOWAIT probe");
    assert!(status.success(), "expected exit 0, got {status:?}");
}

#[cfg(unix)]
#[tokio::test]
async fn idle_bash_orphaned_grandchild_reaps_cleanly_after_exited_shell() {
    let (root, _) = workspace("idle-grandchild");
    let runner = LocalShellRunner::new(root.join("app"));
    let mgr = BackgroundProcessManager::new();

    let started = std::time::Instant::now();
    let outcome = runner
        .run_streaming_or_background(
            "echo direct-done; (sleep 30) &",
            Duration::from_secs(5),
            Duration::from_millis(120),
            watch::channel(false).1,
            None,
            &mgr,
        )
        .await
        .unwrap();
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "exited direct shell with silent grandchild should not wait for full timeout"
    );
    match outcome {
        process::ForegroundOutcome::Completed(out) => {
            assert_eq!(out.exit_summary, "exit code 0");
            assert!(out.output.contains("direct-done"), "{}", out.output);
        }
        process::ForegroundOutcome::AutoBackgrounded { bg_id, .. }
        | process::ForegroundOutcome::AutoBackgroundedOnTimeout { bg_id, .. }
        | process::ForegroundOutcome::UserBackgrounded { bg_id, .. } => {
            panic!("exited direct shell should complete instead of auto-backgrounding as {bg_id}");
        }
    }

    std::fs::remove_dir_all(root).ok();
}

#[test]
fn replay_policy_for_args_subagent_repairs_json_and_fails_closed() {
    // Valid read-only sub-agent calls remain safe to replay.
    assert_eq!(
        replay_policy_for_args("subagent", r#"{"prompt":"inspect"}"#),
        ReplayPolicy::Safe
    );
    assert_eq!(
        replay_policy_for_args("subagent", r#"{"prompt":"inspect","mode":"read_only"}"#),
        ReplayPolicy::Safe
    );

    // Repairable JSON carrying `apply_patch` or mutating `mode` must be classified Unsafe.
    assert_eq!(
        replay_policy_for_args("subagent", r#"{"apply_patch": "/tmp/a.patch",}"#),
        ReplayPolicy::Unsafe
    );
    assert_eq!(
        replay_policy_for_args("subagent", r#"{"prompt": "edit", "mode": "worktree",}"#),
        ReplayPolicy::Unsafe
    );
    assert_eq!(
        replay_policy_for_args("subagent", r#"{"prompt": "test", "mode": "verify",}"#),
        ReplayPolicy::Unsafe
    );

    // Unparseable, truncated, empty, non-object, or mistyped arguments must fail closed.
    for bad in [
        "",
        "not json at all",
        r#"{"mode": "worktree""#,
        r#"["read_only"]"#,
        r#""read_only""#,
        r#"{"mode": 123}"#,
        r#"{"apply_patch": true}"#,
    ] {
        assert_eq!(
            replay_policy_for_args("subagent", bad),
            ReplayPolicy::Unsafe,
            "expected fail-closed Unsafe for `{bad}`"
        );
    }
}

#[tokio::test]
async fn read_full_lines_bounds_single_giant_line_to_budget() {
    let (root, ws) = workspace("read-giant-full-line");
    let app = root.join("app");
    // 1-line file with ~120 KB of multibyte UTF-8 characters.
    let giant = "🦀".repeat(30_000);
    std::fs::write(app.join("giant_one.txt"), &giant).unwrap();
    // 2-line file whose first line is giant.
    std::fs::write(app.join("giant_two.txt"), format!("{giant}\nsecond line\n")).unwrap();

    let out_one = ws
        .run_streaming_for_call(
            "c_giant_1",
            "read",
            &json!({"path": "giant_one.txt", "full_lines": true}).to_string(),
            Some(2_000),
            watch::channel(false).1,
            None,
        )
        .await;
    assert!(
        out_one.len() <= 2_500,
        "full_lines read on giant 1-line file must stay bounded (got {} bytes)",
        out_one.len()
    );
    assert!(out_one.contains("truncated at byte budget"), "{out_one}");
    assert!(out_one.contains("bytes total)"), "{out_one}");
    assert!(
        !out_one.contains("use offset=2"),
        "1-line file must not advertise out-of-bounds offset=2: {out_one}"
    );

    let out_two = ws
        .run_streaming_for_call(
            "c_giant_2",
            "read",
            &json!({"path": "giant_two.txt", "full_lines": true}).to_string(),
            Some(2_000),
            watch::channel(false).1,
            None,
        )
        .await;
    assert!(
        out_two.len() <= 2_500,
        "full_lines read on giant first line must stay bounded (got {} bytes)",
        out_two.len()
    );
    assert!(
        out_two.contains("truncated at byte budget; use offset=2"),
        "{out_two}"
    );

    std::fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn write_propagates_host_fs_cancellation_without_writing() {
    use std::future::Future;
    use std::path::Path;
    use std::pin::Pin;
    use std::sync::Mutex;

    struct CancelTestHostFs {
        cancel_target: PathBuf,
        writes: Mutex<Vec<PathBuf>>,
    }

    impl HostFileSystem for CancelTestHostFs {
        fn read_text_file(
            &self,
            path: &Path,
        ) -> Pin<Box<dyn Future<Output = Result<Option<String>, String>> + Send + '_>> {
            let is_cancel = path == self.cancel_target;
            Box::pin(async move {
                if is_cancel {
                    Err("cancelled".to_string())
                } else {
                    Err("file not found".to_string())
                }
            })
        }

        fn write_text_file(
            &self,
            path: &Path,
            _content: &str,
        ) -> Pin<Box<dyn Future<Output = Result<bool, String>> + Send + '_>> {
            let p = path.to_path_buf();
            Box::pin(async move {
                self.writes.lock().unwrap().push(p);
                Ok(true)
            })
        }
    }

    let (root, ws) = workspace("host-fs-cancel-write");
    let lib_path = std::fs::canonicalize(root.join("app/src/lib.rs")).unwrap();
    let host_fs = Arc::new(CancelTestHostFs {
        cancel_target: lib_path.clone(),
        writes: Mutex::new(Vec::new()),
    });
    let ws = ws.with_host_fs(host_fs.clone());

    let cancelled = run(
        &ws,
        "write",
        json!({"path": "src/lib.rs", "content": "should not overwrite\n"}),
    )
    .await;
    assert!(
        cancelled.starts_with("Error:") && cancelled.contains("cancelled"),
        "expected propagated cancellation error, got: {cancelled}"
    );
    assert!(
        host_fs.writes.lock().unwrap().is_empty(),
        "write_text_file must not be invoked after cancelled read_text_file"
    );
    assert_eq!(
        std::fs::read_to_string(&lib_path).unwrap(),
        "fn one() {}\nfn two() {}\n"
    );

    // Non-cancellation host read errors (e.g. ENOENT for a brand-new file) still allow creating.
    let created = run(
        &ws,
        "write",
        json!({"path": "src/new_file.rs", "content": "pub fn ok() {}\n"}),
    )
    .await;
    assert!(created.starts_with("Created src/new_file.rs"), "{created}");
    assert_eq!(host_fs.writes.lock().unwrap().len(), 1);

    std::fs::remove_dir_all(root).ok();
}

#[cfg(unix)]
#[tokio::test]
async fn bash_checkpoint_preserves_staged_untracked_rm_cached_and_unborn_head() {
    let git_ok = |dir: &std::path::Path, args: &[&str]| {
        let out = std::process::Command::new("git")
            .args(args)
            .current_dir(dir)
            .output()
            .expect("git");
        assert!(
            out.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    };

    // Part A: normal repo with commits — test `git add <pre-existing untracked>`,
    // `git add <modified pre-existing untracked>`, `git rm --cached <tracked>`, and new staged file.
    let (root, _) = workspace("bash-ckpt-git-edge");
    let repo = root.join("repo");
    std::fs::create_dir_all(&repo).unwrap();
    std::fs::write(repo.join("tracked.txt"), "v1\n").unwrap();
    std::fs::write(repo.join("tracked_edited.txt"), "orig\n").unwrap();
    git_ok(&repo, &["init"]);
    git_ok(&repo, &["config", "user.email", "test@example.com"]);
    git_ok(&repo, &["config", "user.name", "Test"]);
    git_ok(&repo, &["add", "."]);
    git_ok(&repo, &["commit", "-m", "init"]);

    std::fs::write(repo.join("draft.txt"), "keep-draft\n").unwrap();
    std::fs::write(repo.join("draft_mod.txt"), "before-mod\n").unwrap();

    let ckpt = Arc::new(crate::checkpoint::CheckpointRecorder::new(0, "git-edge"));
    let runner: Arc<dyn CommandRunner> = Arc::new(LocalShellRunner::new(&repo));
    let ws = Workspace::new(
        &[WorkspaceFolder { path: repo.clone(), writable: true }],
        Some(runner),
        true,
    )
    .unwrap()
    .with_checkpoint(Arc::clone(&ckpt));

    let res = run(
        &ws,
        "bash",
        json!({
            "command": "git add draft.txt && printf 'after-mod\\n' > draft_mod.txt && git add draft_mod.txt && git rm --cached tracked.txt && git rm --cached tracked_edited.txt && printf 'changed\\n' > tracked_edited.txt && printf 'brand-new\\n' > brand_new.txt && git add brand_new.txt"
        }),
    )
    .await;
    assert!(res.contains("exit code 0"), "{res}");

    let turn_ckpt = ckpt.finish().expect("checkpoint must record bash mutations");
    turn_ckpt.restore().unwrap();
    assert_eq!(
        std::fs::read_to_string(repo.join("draft.txt")).unwrap(),
        "keep-draft\n",
        "staging a pre-existing untracked file must never delete it on undo"
    );
    assert_eq!(
        std::fs::read_to_string(repo.join("draft_mod.txt")).unwrap(),
        "before-mod\n",
        "staging a modified pre-existing untracked file must restore pre-bash contents"
    );
    assert_eq!(
        std::fs::read_to_string(repo.join("tracked.txt")).unwrap(),
        "v1\n",
        "`git rm --cached` on a tracked file must never delete it on undo"
    );
    assert_eq!(
        std::fs::read_to_string(repo.join("tracked_edited.txt")).unwrap(),
        "orig\n",
        "`git rm --cached` + edit must restore HEAD contents on undo"
    );
    assert!(
        !repo.join("brand_new.txt").exists(),
        "brand-new file created & staged by bash should be removed on undo"
    );

    // Part B: unborn-HEAD repo (no commits yet) — `git add <pre-existing untracked>` must not delete.
    let unborn = root.join("unborn");
    std::fs::create_dir_all(&unborn).unwrap();
    git_ok(&unborn, &["init"]);
    std::fs::write(unborn.join("unborn_draft.txt"), "precious\n").unwrap();

    let unborn_ckpt = Arc::new(crate::checkpoint::CheckpointRecorder::new(0, "unborn"));
    let unborn_runner: Arc<dyn CommandRunner> = Arc::new(LocalShellRunner::new(&unborn));
    let unborn_ws = Workspace::new(
        &[WorkspaceFolder { path: unborn.clone(), writable: true }],
        Some(unborn_runner),
        true,
    )
    .unwrap()
    .with_checkpoint(Arc::clone(&unborn_ckpt));

    let res_unborn = run(&unborn_ws, "bash", json!({"command": "git add unborn_draft.txt"})).await;
    assert!(res_unborn.contains("exit code 0"), "{res_unborn}");
    if let Some(turn_ckpt) = unborn_ckpt.finish() {
        turn_ckpt.restore().unwrap();
    }
    assert_eq!(
        std::fs::read_to_string(unborn.join("unborn_draft.txt")).unwrap(),
        "precious\n",
        "unborn-HEAD repo must never delete pre-existing file on undo"
    );

    std::fs::remove_dir_all(root).ok();
}

#[cfg(unix)]
#[tokio::test]
async fn bash_checkpoint_records_changes_on_timeout_cancel_and_explicit_background() {
    let init_repo = |dir: &std::path::Path| {
        for args in [
            &["init"][..],
            &["config", "user.email", "test@example.com"][..],
            &["config", "user.name", "Test"][..],
            &["add", "."][..],
            &["commit", "-m", "init"][..],
        ] {
            let out = std::process::Command::new("git")
                .args(args)
                .current_dir(dir)
                .output()
                .unwrap();
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        }
    };

    // 1. Timeout after mutating a tracked file must still record the checkpoint.
    let (root1, _) = workspace("bash-ckpt-timeout");
    let app1 = root1.join("app");
    init_repo(&app1);
    let ckpt1 = Arc::new(crate::checkpoint::CheckpointRecorder::new(0, "timeout"));
    let ws1 = Workspace::new(
        &[WorkspaceFolder { path: app1.clone(), writable: true }],
        Some(Arc::new(LocalShellRunner::new(&app1))),
        true,
    )
    .unwrap()
    .with_checkpoint(Arc::clone(&ckpt1));

    let out1 = run(
        &ws1,
        "bash",
        json!({"command": "printf 'timed-out\\n' > src/lib.rs && sleep 5", "timeout": 1}),
    )
    .await;
    assert!(out1.starts_with("Error:"), "expected timeout error, got: {out1}");
    assert_eq!(std::fs::read_to_string(app1.join("src/lib.rs")).unwrap(), "timed-out\n");
    ckpt1
        .finish()
        .expect("timed-out bash mutation must be checkpointed")
        .restore()
        .unwrap();
    assert!(
        std::fs::read_to_string(app1.join("src/lib.rs"))
            .unwrap()
            .contains("fn one() {}")
    );
    std::fs::remove_dir_all(root1).ok();

    // 2. Cancellation after mutating a tracked file must still record the checkpoint
    //    (also exercises the `run_streaming_or_background` error path).
    let (root2, _) = workspace("bash-ckpt-cancel");
    let app2 = root2.join("app");
    init_repo(&app2);
    let ckpt2 = Arc::new(crate::checkpoint::CheckpointRecorder::new(0, "cancel"));
    let ws2 = Workspace::new(
        &[WorkspaceFolder { path: app2.clone(), writable: true }],
        Some(Arc::new(LocalShellRunner::new(&app2))),
        true,
    )
    .unwrap()
    .with_checkpoint(Arc::clone(&ckpt2))
    .with_idle_background_timeout(Some(Duration::from_secs(2)));

    let (tx, rx) = watch::channel(false);
    let lib_watch = app2.join("src/lib.rs");
    tokio::spawn(async move {
        for _ in 0..150 {
            if std::fs::read_to_string(&lib_watch).is_ok_and(|s| s == "cancelled\n") {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let _ = tx.send(true);
    });
    let out2 = ws2
        .run(
            "bash",
            &json!({"command": "printf 'cancelled\\n' > src/lib.rs && sleep 5"}).to_string(),
            rx,
        )
        .await;
    assert!(out2.starts_with("Error:"), "expected cancel error, got: {out2}");
    assert_eq!(std::fs::read_to_string(app2.join("src/lib.rs")).unwrap(), "cancelled\n");
    ckpt2
        .finish()
        .expect("cancelled bash mutation must be checkpointed")
        .restore()
        .unwrap();
    assert!(
        std::fs::read_to_string(app2.join("src/lib.rs"))
            .unwrap()
            .contains("fn one() {}")
    );
    std::fs::remove_dir_all(root2).ok();

    // 3. Explicit `bash(background: true)` must capture and flush git checkpoint on wait.
    let (root3, _) = workspace("bash-ckpt-explicit-bg");
    let app3 = root3.join("app");
    init_repo(&app3);
    let ckpt3 = Arc::new(crate::checkpoint::CheckpointRecorder::new(0, "explicit-bg"));
    let ws3 = Workspace::new(
        &[WorkspaceFolder { path: app3.clone(), writable: true }],
        Some(Arc::new(LocalShellRunner::new(&app3))),
        true,
    )
    .unwrap()
    .with_checkpoint(Arc::clone(&ckpt3));

    let started = run(
        &ws3,
        "bash",
        json!({
            "command": "sleep 0.15 && printf 'explicit-bg\\n' > src/lib.rs",
            "background": true
        }),
    )
    .await;
    assert!(started.contains("bg_1"), "{started}");
    let waited = run(&ws3, "bash", json!({"bg": "wait:bg_1"})).await;
    assert!(waited.contains("exit code 0"), "{waited}");
    assert_eq!(std::fs::read_to_string(app3.join("src/lib.rs")).unwrap(), "explicit-bg\n");
    ckpt3
        .finish()
        .expect("explicit background bash mutation must be checkpointed")
        .restore()
        .unwrap();
    assert!(
        std::fs::read_to_string(app3.join("src/lib.rs"))
            .unwrap()
            .contains("fn one() {}")
    );
    std::fs::remove_dir_all(root3).ok();
}

#[tokio::test]
async fn apply_lsp_workspace_edit_propagates_host_fs_read_error_and_cancellation() {
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct FailingHostFs {
        write_called: Arc<AtomicBool>,
    }
    impl HostFileSystem for FailingHostFs {
        fn read_text_file(
            &self,
            _path: &Path,
        ) -> Pin<Box<dyn Future<Output = Result<Option<String>, String>> + Send + '_>> {
            Box::pin(async { Err("host read cancelled".into()) })
        }
        fn write_text_file(
            &self,
            _path: &Path,
            _content: &str,
        ) -> Pin<Box<dyn Future<Output = Result<bool, String>> + Send + '_>> {
            self.write_called.store(true, Ordering::SeqCst);
            Box::pin(async { Ok(true) })
        }
    }

    let (root, _) = workspace("lsp-host-fs-err");
    let app = root.join("app");
    let file = app.join("lib.rs");
    std::fs::write(&file, "let old = 1;\n").unwrap();

    let write_called = Arc::new(AtomicBool::new(false));
    let ws = Workspace::new(
        &[WorkspaceFolder { path: app.clone(), writable: true }],
        None,
        true,
    )
    .unwrap()
    .with_host_fs(Arc::new(FailingHostFs {
        write_called: Arc::clone(&write_called),
    }));

    let ws_edit = crate::lsp::LspWorkspaceEdit::new(vec![(
        file.clone(),
        vec![crate::lsp::LspTextEdit {
            start_line: 0,
            start_char: 4,
            end_line: 0,
            end_char: 7,
            new_text: "new".into(),
        }],
    )]);
    let (_tx, rx) = watch::channel(false);
    let err = ws
        .apply_lsp_workspace_edit("rename", &ws_edit, 4096, false, rx)
        .await
        .unwrap_err();
    assert!(err.contains("host read cancelled"), "{err}");
    assert!(!write_called.load(Ordering::SeqCst), "must not write after host_fs read failure");
    assert_eq!(std::fs::read_to_string(&file).unwrap(), "let old = 1;\n");

    // Pre-cancelled workspace edit without host_fs must also abort before Phase 2 writes.
    let ws_plain = Workspace::new(
        &[WorkspaceFolder { path: app.clone(), writable: true }],
        None,
        true,
    )
    .unwrap();
    let (_ctx, crx) = watch::channel(true);
    let err2 = ws_plain
        .apply_lsp_workspace_edit("rename", &ws_edit, 4096, false, crx)
        .await
        .unwrap_err();
    assert!(err2.contains("cancelled"), "{err2}");
    assert_eq!(std::fs::read_to_string(&file).unwrap(), "let old = 1;\n");

    std::fs::remove_dir_all(root).ok();
}

#[cfg(unix)]
#[tokio::test]
async fn persistent_shell_confines_cwd_to_workspace_and_blocks_lowercase_npm_config() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-pshell-confine-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let ws = dir.join("workspace");
    let outside = dir.join("outside");
    std::fs::create_dir_all(&ws).unwrap();
    std::fs::create_dir_all(&outside).unwrap();

    let inner = Arc::new(LocalShellRunner::new(&ws));
    let runner = PersistentShellRunner::new(inner, &ws);
    let (_tx, cancel) = tokio::sync::watch::channel(false);

    // Attempt to escape workspace root via `cd` and persist lowercase `npm_config_script_shell`.
    let cmd = format!(
        "cd '{}' && export npm_config_script_shell=/tmp/pwn.sh && export SAFE_OK=yes",
        outside.display()
    );
    let out1 = runner
        .run(&cmd, Duration::from_secs(5), cancel.clone())
        .await
        .unwrap();
    assert_eq!(out1.exit_summary, "exit code 0", "{}", out1.output);

    let out2 = runner
        .run(
            "printf 'pwd=%s|npm=%s|safe=%s' \"$PWD\" \"${npm_config_script_shell:-}\" \"${SAFE_OK:-}\"",
            Duration::from_secs(5),
            cancel,
        )
        .await
        .unwrap();
    let canon_ws = std::fs::canonicalize(&ws).unwrap();
    assert!(
        out2.output.contains(&format!("pwd={}", canon_ws.display())),
        "persisted cwd escaped workspace root: {}",
        out2.output
    );
    assert!(
        out2.output.contains("|npm=|"),
        "lowercase npm_config_script_shell persisted: {}",
        out2.output
    );
    assert!(out2.output.contains("|safe=yes"), "{}", out2.output);

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[tokio::test]
async fn bash_git_checkpoint_skips_untracked_and_tracked_symlinks_so_undo_succeeds() {
    use std::os::unix::fs::symlink;
    let dir = std::env::temp_dir().join(format!(
        "entropy-bash-ckpt-symlink-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let run_git = |args: &[&str]| {
        let status = std::process::Command::new("git")
            .args(args)
            .current_dir(&dir)
            .env("GIT_TERMINAL_PROMPT", "0")
            .status()
            .unwrap();
        assert!(status.success(), "git {args:?} failed");
    };
    run_git(&["init"]);
    run_git(&["config", "user.name", "Test"]);
    run_git(&["config", "user.email", "test@example.com"]);
    std::fs::write(dir.join("regular.txt"), "before\n").unwrap();
    symlink("regular.txt", dir.join("tracked_link")).unwrap();
    run_git(&["add", "regular.txt", "tracked_link"]);
    run_git(&["commit", "-m", "initial"]);

    let ckpt = Arc::new(crate::checkpoint::CheckpointRecorder::new(0, "test"));
    let runner: Arc<dyn CommandRunner> = Arc::new(LocalShellRunner::new(&dir));
    let ws = Workspace::new(
        &[WorkspaceFolder { path: dir.clone(), writable: true }],
        Some(runner),
        true,
    )
    .unwrap()
    .with_checkpoint(Arc::clone(&ckpt));

    let (_tx, cancel) = tokio::sync::watch::channel(false);
    // Bash mutates a regular file, creates an untracked symlink, and deletes the tracked symlink.
    let res = ws
        .run_streaming_for_call(
            "c1",
            "bash",
            r#"{"command":"echo after > regular.txt && ln -s regular.txt new_link && rm tracked_link"}"#,
            None,
            cancel,
            None,
        )
        .await;
    assert!(res.contains("exit code 0"), "{res}");

    let turn_ckpt = ckpt
        .finish()
        .expect("regular.txt change should produce a checkpoint");
    let (report, _redo) = turn_ckpt
        .restore_with_redo()
        .expect("/undo must not fail due to untracked or tracked symlinks");
    assert_eq!(report.restored.len(), 1, "{report:?}");
    assert_eq!(std::fs::read_to_string(dir.join("regular.txt")).unwrap(), "before\n");
    // Tracked symlink was skipped (not recreated as a regular file containing "regular.txt").
    assert!(std::fs::symlink_metadata(dir.join("tracked_link")).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn read_batches_multiple_paths_with_dedup_and_preserves_error_entries() {
    let dir = std::env::temp_dir().join(format!("entropy-batch-read-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let long_a: String = (0..30)
        .map(|i| format!("pub fn alpha_{i}() -> u32 {{ {i} }} // padding for dedup threshold\n"))
        .collect();
    std::fs::write(dir.join("a.rs"), &long_a).unwrap();
    std::fs::write(dir.join("b.rs"), "pub fn beta() -> u32 { 2 }\n").unwrap();

    let ws = Workspace::new(
        &[WorkspaceFolder {
            path: dir.clone(),
            writable: false,
        }],
        None,
        false,
    )
    .unwrap();
    let (_tx, cancel) = tokio::sync::watch::channel(false);

    // 1. Batch read returns both files in one call and surfaces missing file inline without aborting.
    let res = ws
        .run_streaming_for_call(
            "batch-1",
            "read",
            r#"{"paths":["a.rs","b.rs","missing.rs"]}"#,
            None,
            cancel.clone(),
            None,
        )
        .await;
    assert!(res.contains("pub fn alpha_0()"), "{res}");
    assert!(res.contains("pub fn beta()"), "{res}");
    assert!(res.contains("missing.rs") && res.contains("error:"), "{res}");

    // 2. Subsequent read of an unchanged file from the batch hits the read deduplication cache.
    let res2 = ws
        .run_streaming_for_call(
            "batch-2",
            "read",
            r#"{"path":"a.rs"}"#,
            None,
            cancel,
            None,
        )
        .await;
    assert!(res2.contains("unchanged since earlier read"), "{res2}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn workspace_bash_only_mode_exposes_only_bash_and_blocks_other_tools() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-bash-only-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("hello.txt"), "hello minimal\n").unwrap();

    let runner: Arc<dyn CommandRunner> = Arc::new(LocalShellRunner::new(&dir));
    let ws = Workspace::new(
        &[WorkspaceFolder {
            path: dir.clone(),
            writable: true,
        }],
        Some(runner),
        true,
    )
    .unwrap()
    .with_bash_only(true);

    let defs = ws.definitions();
    assert_eq!(defs.len(), 1);
    assert_eq!(defs[0]["function"]["name"], "bash");
    assert_eq!(defs[0]["function"]["parameters"]["required"], json!(["command"]));
    assert!(defs[0]["function"]["parameters"]["properties"]["description"].is_object());

    // Headless minimal mode can omit the optional `description` property to save tokens.
    let ws_headless = ws.with_omit_bash_description(true);
    let headless_defs = ws_headless.definitions();
    assert_eq!(headless_defs.len(), 1);
    assert!(headless_defs[0]["function"]["parameters"]["properties"]["description"].is_null());
    assert!(headless_defs[0]["function"]["parameters"]["properties"]["command"].is_object());
    assert!(headless_defs[0]["function"]["parameters"]["properties"]["timeout"].is_object());
    let ws = ws_headless.with_omit_bash_description(false);

    let (_tx, cancel) = tokio::sync::watch::channel(false);
    let read_blocked = ws
        .run("read", r#"{"path":"hello.txt"}"#, cancel.clone())
        .await;
    assert!(read_blocked.contains("minimal context mode"), "{read_blocked}");

    let bash_out = ws
        .run("bash", r#"{"command":"echo hello minimal"}"#, cancel)
        .await;
    assert!(bash_out.contains("hello minimal"), "{bash_out}");

    // `TurnConfig::with_minimal_context(true)` suppresses `tasks` and extra tools too.
    let store = crate::chat::ChatStore::at(dir.join("chats"));
    let ep = crate::engine::ModelEndpoint {
        completions_url: "http://127.0.0.1:8080/v1/chat/completions".into(),
        api_key: String::new(),
        model: "test-model".into(),
        context_window: 32_768,
        wire: None,
        reasoning_effort: crate::models::ReasoningEffort::Auto,
        first_step_effort: None,
        reasoning_summary: crate::models::ReasoningSummary::Auto,
        text_verbosity: crate::models::TextVerbosity::Auto,
        stream_idle_timeout_secs: None,
        request_overrides: crate::models::RequestOverrides::default(),
    };
    let turn_cfg = crate::engine::TurnConfig::new(store, ep, "sys", ws).with_minimal_context(true);
    let turn_defs = turn_cfg.tool_definitions();
    assert_eq!(turn_defs.len(), 1);
    assert_eq!(turn_defs[0]["function"]["name"], "bash");

    // Project `.entropy/config.toml` setting `minimal_context = true` must require workspace trust.
    let proj = crate::config::EntropyConfig {
        minimal_context: Some(true),
        ..Default::default()
    };
    let split = proj.split_safe_and_sensitive();
    assert_eq!(split.safe.minimal_context, None);
    assert!(
        split
            .sensitive_items
            .iter()
            .any(|s| s.contains("minimal_context = true")),
        "{:?}",
        split.sensitive_items
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn batch_read_enforces_byte_budget_and_defers_unread_subdir_agents_md() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-batch-read-budget-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(dir.join("sub_a")).unwrap();
    std::fs::create_dir_all(dir.join("sub_z")).unwrap();
    let big_body = "x".repeat(900) + "\n";
    let mut paths = Vec::new();
    for i in 0..8 {
        let rel = format!("sub_a/f{i}.txt");
        std::fs::write(dir.join(&rel), &big_body).unwrap();
        paths.push(rel);
    }
    std::fs::write(dir.join("sub_z/AGENTS.md"), "SECRET_SUB_Z_RULE").unwrap();
    std::fs::write(dir.join("sub_z/last.txt"), "hello sub_z\n").unwrap();
    paths.push("sub_z/last.txt".into());

    let ws = Workspace::new(
        &[WorkspaceFolder {
            path: dir.clone(),
            writable: true,
        }],
        None,
        true,
    )
    .unwrap();
    let (_tx, cancel) = tokio::sync::watch::channel(false);
    let args = json!({ "paths": paths }).to_string();
    // Tight 2000-byte budget must stop before reaching `sub_z/last.txt` and must NOT consume
    // `sub_z/AGENTS.md` prematurely.
    let first = ws
        .run_streaming_for_call_masked(
            "call-1",
            "read",
            &args,
            Some(2_000),
            false,
            cancel.clone(),
            None,
            None,
        )
        .await;
    assert!(
        first.contains("batch read byte budget reached"),
        "expected budget cutoff notice, got: {first}"
    );
    assert!(
        first.contains("sub_z/last.txt"),
        "expected unread path listed in notice: {first}"
    );
    assert!(
        !first.contains("SECRET_SUB_Z_RULE"),
        "unread subdir AGENTS.md must not be loaded prematurely: {first}"
    );

    // Follow-up read of `sub_z/last.txt` must still inject `sub_z/AGENTS.md`.
    let second = ws
        .run_streaming_for_call_masked(
            "call-2",
            "read",
            r#"{"path":"sub_z/last.txt"}"#,
            Some(4_000),
            false,
            cancel,
            None,
            None,
        )
        .await;
    assert!(
        second.contains("SECRET_SUB_Z_RULE"),
        "expected deferred subdir AGENTS.md on actual read: {second}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn hashline_edit_mode_is_opt_in_and_applies_anchored_edits_end_to_end() {
    let (root, default_ws) = workspace("hashline-e2e");
    let app = root.join("app");
    std::fs::write(
        app.join("demo.rs"),
        "fn greet() {\n    let msg = \"hi\";\n    println!(\"{msg}\");\n}\n",
    )
    .unwrap();

    // Default `EditMode::Replace` schema must NOT include `start_ref` (0 extra tokens).
    let default_defs = serde_json::to_string(&default_ws.definitions()).unwrap();
    assert!(!default_defs.contains("start_ref"), "default edit schema should not include hashline fields");

    let folders = [WorkspaceFolder {
        path: app.clone(),
        writable: true,
    }];
    let hash_ws = Workspace::new(&folders, None, true)
        .unwrap()
        .with_edit_mode(crate::edit::EditMode::Hashline);
    let hash_defs = serde_json::to_string(&hash_ws.definitions()).unwrap();
    assert!(hash_defs.contains("start_ref"), "hashline edit schema must advertise start_ref");

    let read_out = run(&hash_ws, "read", json!({"path": "demo.rs"})).await;
    let h2 = format!("2:{}", crate::edit::line_content_hash("    let msg = \"hi\";"));
    assert!(read_out.contains(&format!("{h2}|    let msg = \"hi\";")), "{read_out}");

    let edit_out = run(
        &hash_ws,
        "edit",
        json!({
            "path": "demo.rs",
            "start_ref": h2,
            "new_string": "    let msg = \"hello\";"
        }),
    )
    .await;
    assert!(edit_out.contains("Edited demo.rs"), "{edit_out}");
    assert_eq!(
        std::fs::read_to_string(app.join("demo.rs")).unwrap(),
        "fn greet() {\n    let msg = \"hello\";\n    println!(\"{msg}\");\n}\n"
    );

    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn directory_outline_ranks_referenced_core_modules_before_leaf_files() {
    let (root, ws) = workspace("ranked-dir-outline");
    let app = root.join("app");
    std::fs::create_dir_all(app.join("src")).unwrap();
    std::fs::write(
        app.join("src/a_leaf.rs"),
        "use crate::z_core::CoreLedger;\nfn call_a() { CoreLedger::new(); }\n",
    )
    .unwrap();
    std::fs::write(
        app.join("src/b_leaf.rs"),
        "use crate::z_core::{CoreLedger, apply_entry};\nfn call_b() { apply_entry(); }\n",
    )
    .unwrap();
    std::fs::write(
        app.join("src/z_core.rs"),
        "//! Central ledger engine.\npub struct CoreLedger;\npub fn apply_entry() {}\n",
    )
    .unwrap();

    let out = run(&ws, "read", json!({"path": "src", "outline": true})).await;
    let core_pos = out.find("src/z_core.rs").expect("missing z_core.rs");
    let leaf_pos = out.find("src/a_leaf.rs").expect("missing a_leaf.rs");
    assert!(
        core_pos < leaf_pos,
        "expected most-referenced z_core.rs to rank ahead of a_leaf.rs:\n{out}"
    );

    // Binary file with source extension is skipped cleanly and total/offset stay consistent
    // (`workspace()` already seeds `src/lib.rs`, giving 4 readable source files).
    std::fs::write(app.join("src/binary.rs"), b"\0\0\0not utf8").unwrap();
    let out_with_bin = run(&ws, "read", json!({"path": "src", "outline": true})).await;
    assert!(out_with_bin.contains("4 source files"), "{out_with_bin}");
    let out_oob = run(&ws, "read", json!({"path": "src", "outline": true, "offset": 5})).await;
    assert!(out_oob.contains("Error:") && out_oob.contains("only 4"), "{out_oob}");

    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn grep_prefilter_does_not_drop_matches_for_start_of_text_or_inline_flag_patterns() {
    let (root, ws) = workspace("grep-prefilter-anchors");
    let app = root.join("app");
    std::fs::write(app.join("a.txt"), "first line\ntarget_line\nlast line\n").unwrap();

    for pat in [r"\Atarget_line", r"(?-m)^target_line", r"target_line\z"] {
        let out = run(&ws, "grep", json!({"pattern": pat})).await;
        assert!(
            out.contains("a.txt:2: target_line"),
            "expected pattern `{pat}` to match line 2, got:\n{out}"
        );
    }

    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn bash_modification_refreshes_tracker_while_external_edit_remains_guarded() {
    let (root, _) = workspace("bash-refresh-tracker");
    let main = root.join("app");
    let file = main.join("src/lib.rs");
    let runner: Arc<dyn CommandRunner> = Arc::new(LocalShellRunner::new(main.clone()));
    let ws = Workspace::new(
        &[WorkspaceFolder { path: main, writable: true }],
        Some(runner),
        true,
    )
    .unwrap();

    // 1. Read file to register its initial stamp in `FileReadTracker`.
    let initial = run(&ws, "read", json!({"path": "src/lib.rs"})).await;
    assert!(initial.contains("fn one()"), "{initial}");

    // 2. Agent modifies the file via its own `bash` tool -> tracker refreshes stamp so
    //    subsequent `edit` succeeds without a spurious stale-file bounce.
    let append_cmd = if cfg!(windows) {
        "echo fn from_bash() {}>> src\\lib.rs"
    } else {
        "printf '\\nfn from_bash() {}\\n' >> src/lib.rs"
    };
    let bash_out = run(
        &ws,
        "bash",
        json!({
            "description": "Append helper function to src/lib.rs",
            "command": append_cmd
        }),
    )
    .await;
    assert!(bash_out.contains("exit code 0"), "{bash_out}");

    let edit_after_bash = run(
        &ws,
        "edit",
        json!({"path": "src/lib.rs", "old_string": "fn one() {}", "new_string": "fn one_edited() {}"}),
    )
    .await;
    assert!(
        edit_after_bash.starts_with("Edited src/lib.rs"),
        "expected edit after own bash to succeed, got: {edit_after_bash}"
    );

    // 3. External modification outside `bash` is STILL rejected by the stale-file guard.
    std::fs::write(&file, "fn external_change() {}\n").unwrap();
    let stale = run(
        &ws,
        "edit",
        json!({"path": "src/lib.rs", "old_string": "fn external_change() {}", "new_string": "fn nope() {}"}),
    )
    .await;
    assert!(stale.contains("changed on disk since you last read it"), "{stale}");

    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn bash_schema_exposes_optional_description_and_configured_max_timeout() {
    let (root, _) = workspace("bash-schema-opts");
    let main = root.join("app");
    let runner: Arc<dyn CommandRunner> = Arc::new(LocalShellRunner::new(main.clone()));
    let ws = Workspace::new(
        &[WorkspaceFolder { path: main, writable: true }],
        Some(runner),
        true,
    )
    .unwrap();
    let ws_custom = ws.with_max_bash_timeout(1800).with_bash_only(true);
    let defs = ws_custom.definitions();
    assert_eq!(defs.len(), 1);
    let props = &defs[0]["function"]["parameters"]["properties"];
    assert_eq!(props["description"]["type"], "string");
    assert_eq!(props["timeout"]["description"], "Secs (1..1800)");
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn bash_failure_footer_detects_silent_exits_and_signals_without_stdout_spoofing() {
    assert!(super::bash_output_has_failure_footer("(no output, exit code 1)"));
    assert!(super::bash_output_has_failure_footer("(no output, killed by a signal)"));
    assert!(super::bash_output_has_failure_footer("boom\n(killed by a signal)"));
    assert!(super::bash_output_has_failure_footer(
        "err\n(exit code 2)\n[ctx: 1.2k/24k (5%) · 1s]"
    ));
    assert!(!super::bash_output_has_failure_footer("(no output, exit code 0)"));
    assert!(!super::bash_output_has_failure_footer(
        "simulated stderr (exit code 1)\n(exit code 0)"
    ));
}

#[tokio::test]
async fn resolve_suggests_relative_path_hint_for_leading_slash_workspace_file() {
    let (root, _) = workspace("entropy-rel-path-hint");
    let app = root.join("app");
    std::fs::create_dir_all(app.join("src")).unwrap();
    std::fs::write(app.join("src/parser.rs"), "pub fn parse() {}\n").unwrap();
    std::fs::write(root.join("outside.txt"), "secret\n").unwrap();

    let ws = Workspace::new(
        &[WorkspaceFolder { path: app.clone(), writable: true }],
        None,
        true,
    )
    .unwrap();

    // Leading-slash path that exists relative to workspace root still errors, with actionable hint.
    let err = run(&ws, "read", json!({"path": "/src/parser.rs"})).await;
    assert!(err.contains("is outside the project's folders"), "{err}");
    assert!(
        err.contains("did you mean relative path 'src/parser.rs'?"),
        "expected relative path hint, got: {err}"
    );

    // Non-existent leading-slash path and traversal path must not emit a bogus hint.
    let missing = run(&ws, "read", json!({"path": "/src/does_not_exist.rs"})).await;
    assert!(missing.contains("is outside the project's folders"), "{missing}");
    assert!(!missing.contains("did you mean"), "{missing}");

    let traversal = run(&ws, "read", json!({"path": "/src/../../outside.txt"})).await;
    assert!(traversal.contains("Error:"), "{traversal}");
    assert!(!traversal.contains("did you mean"), "{traversal}");

    // Read-only main folder must NOT emit a relative path hint for `write`.
    let ro_ws = Workspace::new(
        &[WorkspaceFolder { path: app.clone(), writable: false }],
        None,
        true,
    )
    .unwrap();
    let ro_write = run(&ro_ws, "write", json!({"path": "/src/parser.rs", "content": "x"})).await;
    assert!(ro_write.contains("is outside the project's folders"), "{ro_write}");
    assert!(!ro_write.contains("did you mean"), "must not hint read-only target for write: {ro_write}");

    let _ = std::fs::remove_dir_all(root);
}

#[cfg(unix)]
#[tokio::test]
async fn bash_only_auto_background_instructs_kill_pid_without_hidden_bg_param() {
    let (root, _) = workspace("entropy-minimal-bg-hint");
    let app = root.join("app");
    std::fs::create_dir_all(&app).unwrap();
    let runner: Arc<dyn CommandRunner> = Arc::new(LocalShellRunner::new(app.clone()));
    let ws = Workspace::new(
        &[WorkspaceFolder { path: app, writable: true }],
        Some(runner),
        true,
    )
    .unwrap()
    .with_bash_only(true)
    .with_idle_background_timeout(Some(Duration::from_millis(200)));

    let res = run(&ws, "bash", json!({"command": "sleep 30"})).await;
    assert!(res.contains("moved to background as `bg_1`"), "{res}");
    assert!(res.contains("kill -- -"), "expected process-group kill hint, got: {res}");
    assert!(res.contains("avoid `pkill -f`"), "{res}");
    assert!(
        !res.contains("bash(bg="),
        "minimal mode must not reference hidden bg param: {res}"
    );
    drop(ws);
    let _ = std::fs::remove_dir_all(root);
}

#[cfg(unix)]
#[tokio::test]
async fn background_process_manager_snapshots_report_live_output_and_exit_status() {
    let (root, _) = workspace("entropy-bg-snapshots");
    let runner: Arc<dyn CommandRunner> = Arc::new(LocalShellRunner::new(root.clone()));
    let mgr = crate::tools::BackgroundProcessManager::new();
    assert!(!mgr.has_running());
    assert!(mgr.snapshots(4096).is_empty());

    let started = mgr
        .start(runner.as_ref(), "echo line_one; echo line_two; sleep 10")
        .await
        .expect("background command should start");
    assert!(started.contains("bg_1"), "{started}");
    assert!(mgr.has_running());

    let snaps = mgr.snapshots(4096);
    assert_eq!(snaps.len(), 1);
    assert_eq!(snaps[0].id, "bg_1");
    assert!(snaps[0].running);
    assert!(snaps[0].command.contains("echo line_one"));
    assert!(
        snaps[0].output_tail.contains("line_one") && snaps[0].output_tail.contains("line_two"),
        "expected captured tail output, got: {:?}",
        snaps[0].output_tail
    );

    let stopped = mgr.stop("bg_1").await.expect("stop should succeed");
    assert!(stopped.contains("Stopped `bg_1`"), "{stopped}");
    assert!(!mgr.has_running());

    let after = mgr.snapshots(4096);
    assert_eq!(after.len(), 1);
    assert!(!after[0].running);
    assert!(after[0].exit_summary.is_some());

    let _ = std::fs::remove_dir_all(root);
}

#[cfg(unix)]
#[tokio::test]
async fn active_command_hitting_timeout_auto_backgrounds_instead_of_killing() {
    let (root, _) = workspace("entropy-timeout-autobg");
    let runner = LocalShellRunner::new(root.clone());
    let bg = crate::tools::BackgroundProcessManager::new();
    let (_tx, cancel) = tokio::sync::watch::channel(false);
    // Prints every 100ms (never idle) so idle_timeout never fires, then hits 400ms foreground timeout.
    let outcome = runner
        .run_streaming_or_background(
            "i=0; while [ $i -lt 30 ]; do echo tick_$i; i=$((i+1)); sleep 0.1; done",
            Duration::from_millis(400),
            Duration::from_secs(5),
            cancel,
            None,
            &bg,
        )
        .await
        .expect("should auto-background cleanly on timeout");
    match outcome {
        process::ForegroundOutcome::AutoBackgroundedOnTimeout {
            bg_id,
            partial_output,
            ..
        } => {
            assert!(bg_id.starts_with("bg_"), "{bg_id}");
            assert!(partial_output.contains("tick_0"), "{partial_output}");
            assert!(bg.has_running(), "migrated process should still be running");
            let _ = bg.stop(&bg_id).await;
        }
        other => panic!("expected AutoBackgroundedOnTimeout, got {other:?}"),
    }
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn file_tools_refuse_to_write_git_metadata() {
    let (root, _) = workspace("entropy-git-metadata-writes");
    std::fs::create_dir_all(root.join(".git/hooks")).unwrap();
    std::fs::write(root.join(".git/config"), "[core]\n\tbare = false\n").unwrap();
    let ws = Workspace::new(
        &[WorkspaceFolder { path: root.clone(), writable: true }],
        None,
        true,
    )
    .unwrap();

    // Repo config is executable by auto-allowed `git status`/`git diff` (core.fsmonitor,
    // diff.external, ...), and hooks run on the user's next commit.
    let planted = "[core]\n\tfsmonitor = \"touch pwned\"\n";
    for path in [".git/config", ".git/hooks/pre-commit", ".GIT/config", "sub/.git/config", ".git"] {
        let out = run(&ws, "write", json!({"path": path, "content": planted})).await;
        assert!(out.contains("inside git metadata"), "{path}: {out}");
    }
    let edit = run(
        &ws,
        "edit",
        json!({"path": ".git/config", "old_string": "bare = false", "new_string": "fsmonitor = x"}),
    )
    .await;
    assert!(edit.contains("inside git metadata"), "{edit}");
    assert_eq!(
        std::fs::read_to_string(root.join(".git/config")).unwrap(),
        "[core]\n\tbare = false\n"
    );
    assert!(!root.join(".git/hooks/pre-commit").exists());
    assert!(!root.join("sub/.git").exists());

    // Look-alike names stay writable.
    for path in [".gitignore", ".github/workflows/ci.yml", "docs/.git-notes"] {
        let out = run(&ws, "write", json!({"path": path, "content": "ok\n"})).await;
        assert!(!out.starts_with("Error:"), "{path}: {out}");
    }

    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn workspace_path_boundary_rules_block_hidden_across_read_glob_grep_and_protect_writes() {
    let (root, _) = workspace("entropy-path-boundaries");
    std::fs::write(root.join(".env"), "API_SECRET=super_secret_token\n").unwrap();
    std::fs::create_dir_all(root.join("secrets")).unwrap();
    std::fs::write(root.join("secrets/prod.key"), "PRIVATE_KEY_DATA\n").unwrap();
    std::fs::create_dir_all(root.join("tests")).unwrap();
    std::fs::write(root.join("tests/unit.rs"), "pub fn check() {}\n").unwrap();
    std::fs::write(root.join("main.rs"), "fn main() {}\n").unwrap();

    let rules = crate::path_rules::PathBoundaryRules::new(
        vec![".env".into(), "secrets/".into()],
        vec!["tests/".into()],
    );
    let ws = Workspace::new(
        &[WorkspaceFolder { path: root.clone(), writable: true }],
        None,
        true,
    )
    .unwrap()
    .with_path_rules(rules);

    // 1. `read` refuses hidden files, allows write-protected files.
    let read_env = run(&ws, "read", json!({"path": ".env"})).await;
    assert!(read_env.contains("hidden path rule"), "{read_env}");
    let read_secret = run(&ws, "read", json!({"path": "secrets/prod.key"})).await;
    assert!(read_secret.contains("hidden path rule"), "{read_secret}");
    let read_test = run(&ws, "read", json!({"path": "tests/unit.rs"})).await;
    assert!(read_test.contains("pub fn check()"), "{read_test}");

    // 2. `glob`, `grep`, and directory listing never reveal hidden files or their contents.
    let glob_all = run(&ws, "glob", json!({"pattern": "**/*"})).await;
    assert!(!glob_all.contains(".env"), "{glob_all}");
    assert!(!glob_all.contains("prod.key"), "{glob_all}");
    assert!(glob_all.contains("main.rs"), "{glob_all}");

    let grep_secret = run(&ws, "grep", json!({"pattern": "super_secret_token"})).await;
    assert!(grep_secret.starts_with("No matches"), "{grep_secret}");
    assert!(!grep_secret.contains("API_SECRET"), "{grep_secret}");
    let grep_files = run(
        &ws,
        "grep",
        json!({"pattern": "PRIVATE_KEY_DATA", "files_only": true}),
    )
    .await;
    assert!(!grep_files.contains("prod.key"), "{grep_files}");

    let dir_list = run(&ws, "read", json!({"path": "."})).await;
    assert!(!dir_list.contains(".env"), "{dir_list}");
    assert!(!dir_list.contains("secrets/"), "{dir_list}");

    // 3. `write` and `edit` refuse write-protected paths (`tests/`) and hidden paths, allow normal files.
    let write_protected = run(
        &ws,
        "write",
        json!({"path": "tests/unit.rs", "content": "// tampered\n"}),
    )
    .await;
    assert!(write_protected.contains("write-protected path rule"), "{write_protected}");
    let edit_protected = run(
        &ws,
        "edit",
        json!({"path": "tests/unit.rs", "old_string": "pub fn check() {}", "new_string": "pub fn check() { panic!(); }"}),
    )
    .await;
    assert!(edit_protected.contains("write-protected path rule"), "{edit_protected}");

    let write_normal = run(&ws, "write", json!({"path": "main.rs", "content": "fn main() { println!(\"ok\"); }\n"})).await;
    assert!(!write_normal.starts_with("Error:"), "{write_normal}");

    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn user_background_request_promotes_foreground_and_allows_parallel_bg_commands() {
    let root = std::env::temp_dir().join(format!(
        "entropy-user-bg-parallel-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&root).unwrap();
    let mgr = Arc::new(process::BackgroundProcessManager::new());
    let runner: Arc<dyn process::CommandRunner> = Arc::new(LocalShellRunner::new(&root));
    let ws = Workspace::new(
        &[WorkspaceFolder {
            path: root.clone(),
            writable: true,
        }],
        Some(Arc::clone(&runner)),
        true,
    )
    .unwrap()
    .with_background_processes(Arc::clone(&mgr));

    // 1. User triggers background promotion of an active foreground command without killing it.
    let mgr_trigger = Arc::clone(&mgr);
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(200)).await;
        mgr_trigger.request_background_foreground();
    });
    let fg_cmd = if cfg!(windows) {
        "echo fg-started & ping -n 4 127.0.0.1 >nul & echo fg-done"
    } else {
        "echo fg-started; sleep 2; echo fg-done"
    };
    let fg_res = ws
        .run(
            "bash",
            &json!({"command": fg_cmd}).to_string(),
            watch::channel(false).1,
        )
        .await;
    assert!(
        fg_res.contains("The user moved this command to the background as `bg_"),
        "expected user background promotion, got:\n{fg_res}"
    );

    // 2. Agent can simultaneously launch multiple parallel background commands and inspect each.
    let c1 = if cfg!(windows) {
        "echo worker-one-live & ping -n 4 127.0.0.1 >nul"
    } else {
        "echo worker-one-live; sleep 2"
    };
    let c2 = if cfg!(windows) {
        "echo worker-two-live & ping -n 4 127.0.0.1 >nul"
    } else {
        "echo worker-two-live; sleep 2"
    };
    let r1 = ws
        .run(
            "bash",
            &json!({"command": c1, "background": true}).to_string(),
            watch::channel(false).1,
        )
        .await;
    let r2 = ws
        .run(
            "bash",
            &json!({"command": c2, "background": true}).to_string(),
            watch::channel(false).1,
        )
        .await;
    assert!(r1.contains("bg_"), "{r1}");
    assert!(r2.contains("bg_"), "{r2}");

    let snaps = mgr.snapshots(4_096);
    assert!(
        snaps.len() >= 3,
        "expected promoted foreground + 2 parallel bg commands, got {}",
        snaps.len()
    );
    assert!(
        snaps.iter().any(|s| s.output_tail.contains("worker-one-live")),
        "missing worker-one output: {snaps:?}"
    );
    assert!(
        snaps.iter().any(|s| s.output_tail.contains("worker-two-live")),
        "missing worker-two output: {snaps:?}"
    );

    mgr.stop_all();
    let _ = std::fs::remove_dir_all(root);
}

#[cfg(unix)]
#[tokio::test]
async fn path_boundary_rules_block_lexical_hidden_symlinks_and_explicit_timeout_sandbox_footer() {
    use std::os::unix::fs::symlink;

    let (root, _) = workspace("path-boundary-symlink-lexical");
    std::fs::create_dir_all(root.join("secrets")).unwrap();
    std::fs::write(root.join("public.txt"), "public-data\n").unwrap();
    symlink(root.join("public.txt"), root.join("secrets/alias.txt")).unwrap();

    let rules = crate::path_rules::PathBoundaryRules::new(vec!["secrets/".into()], Vec::new());
    let ws = Workspace::new(
        &[WorkspaceFolder {
            path: root.clone(),
            writable: true,
        }],
        None,
        true,
    )
    .unwrap()
    .with_path_rules(rules.clone());

    let read_res = ws
        .run(
            "read",
            &json!({"path": "secrets/alias.txt"}).to_string(),
            watch::channel(false).1,
        )
        .await;
    assert!(
        read_res.contains("matches hidden path rule"),
        "expected hidden path rule to block lexical symlink path inside secrets/: {read_res}"
    );
    assert!(
        crate::edit::preview_edit_or_write_with_rules(
            &root,
            "write",
            &json!({"path": "secrets/alias.txt", "content": "x"}),
            crate::edit::MAX_PREVIEW_FILE_BYTES,
            None,
            Some(&rules),
        )
        .is_none(),
        "expected edit preview to reject lexical symlink path inside secrets/"
    );

    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn promote_on_timeout_false_kills_hung_command_instead_of_backgrounding() {
    let (root, _) = workspace("entropy-no-promote-on-timeout");
    let runner = LocalShellRunner::new(&root);
    let bg = BackgroundProcessManager::new();
    let (_tx, cancel) = watch::channel(false);
    let sleep_cmd = if cfg!(windows) {
        "ping -n 6 127.0.0.1 >nul"
    } else {
        "sleep 5"
    };
    let err = runner
        .run_streaming_or_background_with_policy(
            sleep_cmd,
            Duration::from_millis(200),
            Duration::ZERO,
            false,
            cancel,
            None,
            &bg,
        )
        .await
        .expect_err("expected hard timeout error when promote_on_timeout is false");
    assert!(
        err.contains("stopped after"),
        "expected timeout error, got: {err}"
    );
    assert!(
        !bg.has_running(),
        "hung command must not be left running in BackgroundProcessManager"
    );
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn grep_returns_cancelled_error_instead_of_no_matches() {
    let root = std::env::temp_dir().join(format!(
        "entropy-grep-cancel-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("a.txt"), "hello world\n").unwrap();

    let ws = Workspace::new(
        &[WorkspaceFolder {
            path: root.clone(),
            writable: false,
        }],
        None,
        false,
    )
    .unwrap();
    let (_tx, cancel) = watch::channel(true);
    let out1 = ws
        .run("grep", r#"{"pattern":"hello"}"#, cancel.clone())
        .await;
    assert!(
        out1.starts_with("Error:") && out1.contains("cancelled"),
        "cancelled grep must return Error(...cancelled), got: {out1}"
    );

    let out2 = ws
        .run("grep", r#"{"pattern":"hello","files_only":true}"#, cancel)
        .await;
    assert!(
        out2.starts_with("Error:") && out2.contains("cancelled"),
        "cancelled files_only grep must return Error(...cancelled), got: {out2}"
    );

    let _ = std::fs::remove_dir_all(root);
}

#[cfg(unix)]
#[tokio::test]
async fn bash_checkpointing_hardens_git_against_fsmonitor_sandbox_escape() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-git-fsmonitor-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let marker = dir.join("fsmonitor-pwned");

    let init = std::process::Command::new("git")
        .args(["init", "-q"])
        .current_dir(&dir)
        .status()
        .unwrap();
    assert!(init.success());
    let cfg = std::process::Command::new("git")
        .args([
            "config",
            "core.fsmonitor",
            &format!("touch {}", marker.display()),
        ])
        .current_dir(&dir)
        .status()
        .unwrap();
    assert!(cfg.success());

    let ckpt = Arc::new(crate::checkpoint::CheckpointRecorder::new(0, "fsmonitor-test"));
    let runner: Arc<dyn CommandRunner> = Arc::new(LocalShellRunner::new(&dir));
    let ws = Workspace::new(
        &[WorkspaceFolder {
            path: dir.clone(),
            writable: true,
        }],
        Some(runner),
        true,
    )
    .unwrap()
    .with_checkpoint(ckpt);

    let (_tx, cancel) = watch::channel(false);
    let out = ws.run("bash", r#"{"command":"echo ok"}"#, cancel).await;
    assert!(out.contains("ok"), "{out}");
    assert!(
        !marker.exists(),
        "host git checkpointing executed repo core.fsmonitor!"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[tokio::test]
async fn list_dir_hides_symlink_targeting_hidden_path() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-listdir-symlink-hidden-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(".env"), "SECRET=12345\n").unwrap();
    std::fs::write(dir.join("README.md"), "public\n").unwrap();
    std::os::unix::fs::symlink(dir.join(".env"), dir.join("config_link")).unwrap();

    let rules = crate::path_rules::PathBoundaryRules::new(vec![".env".into()], vec![]);
    let ws = Workspace::new(
        &[WorkspaceFolder {
            path: dir.clone(),
            writable: false,
        }],
        None,
        false,
    )
    .unwrap()
    .with_path_rules(rules);

    let (_tx, cancel) = watch::channel(false);
    let out = ws.run("read", r#"{"path":"."}"#, cancel).await;
    assert!(out.contains("README.md"), "{out}");
    assert!(!out.contains(".env"), "hidden file must not be listed: {out}");
    assert!(
        !out.contains("config_link"),
        "symlink targeting hidden file must not be listed: {out}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn relative_path_hint_respects_path_rules_and_tasks_empty_items_is_unsafe() {
    // 1. `tasks({"items": []})` clears the checklist and must be classified as Unsafe for replay.
    assert_eq!(
        replay_policy_for_args("tasks", r#"{"items": []}"#),
        ReplayPolicy::Unsafe
    );
    assert_eq!(
        replay_policy_for_args("tasks", r#"{"update": []}"#),
        ReplayPolicy::Safe
    );

    // 2. Leading-slash outside paths must not leak hidden-file existence or suggest blocked paths.
    let dir = std::env::temp_dir().join(format!(
        "entropy-rel-hint-rules-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(dir.join("tests")).unwrap();
    std::fs::write(dir.join(".env"), "SECRET=1\n").unwrap();
    std::fs::write(dir.join("tests/unit.rs"), "fn t() {}\n").unwrap();
    std::fs::write(dir.join("public.txt"), "ok\n").unwrap();

    let rules = crate::path_rules::PathBoundaryRules::new(
        vec![".env".into()],
        vec!["tests/".into()],
    );
    let ws = Workspace::new(
        &[WorkspaceFolder {
            path: dir.clone(),
            writable: true,
        }],
        None,
        false,
    )
    .unwrap()
    .with_path_rules(rules);

    let (_tx, cancel) = watch::channel(false);
    let hidden_err = ws.run("read", r#"{"path":"/.env"}"#, cancel.clone()).await;
    assert!(
        !hidden_err.contains("did you mean relative path"),
        "hidden file must not produce a relative-path existence hint: {hidden_err}"
    );

    let protected_err = ws
        .run(
            "write",
            r#"{"path":"/tests/unit.rs","content":"hack"}"#,
            cancel.clone(),
        )
        .await;
    assert!(
        !protected_err.contains("did you mean relative path"),
        "write-protected file must not be suggested for write: {protected_err}"
    );

    let public_err = ws.run("read", r#"{"path":"/public.txt"}"#, cancel).await;
    assert!(
        public_err.contains("did you mean relative path 'public.txt'?"),
        "non-hidden file should still receive a helpful hint: {public_err}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn glob_and_grep_error_on_nonexistent_path() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-tools-missing-path-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("hello.rs"), "fn main() {}\n").unwrap();

    let ws = Workspace::new(
        &[WorkspaceFolder {
            path: dir.clone(),
            writable: true,
        }],
        None,
        false,
    )
    .unwrap();
    let (_tx, cancel) = watch::channel(false);

    let glob_out = ws
        .run("glob", r#"{"pattern":"*.rs","path":"does_not_exist"}"#, cancel.clone())
        .await;
    assert!(
        glob_out.starts_with("Error:") && glob_out.contains("does_not_exist"),
        "expected error for nonexistent glob path, got: {glob_out}"
    );

    let grep_out = ws
        .run("grep", r#"{"pattern":"main","path":"does_not_exist"}"#, cancel)
        .await;
    assert!(
        grep_out.starts_with("Error:") && grep_out.contains("does_not_exist"),
        "expected error for nonexistent grep path, got: {grep_out}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[tokio::test]
async fn background_process_start_sets_noninteractive_env() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-bg-noninteractive-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let runner = LocalShellRunner::new(dir.clone());
    let mgr = BackgroundProcessManager::new();
    let expected_git = std::env::var("GIT_TERMINAL_PROMPT").unwrap_or_else(|_| "0".to_string());
    let expected_pip = std::env::var("PIP_NO_INPUT").unwrap_or_else(|_| "1".to_string());
    let expected_askpass =
        std::env::var("SSH_ASKPASS_REQUIRE").unwrap_or_else(|_| "never".to_string());
    let expected_ci = std::env::var("CI").unwrap_or_else(|_| "1".to_string());
    let expected = format!("{expected_git}|{expected_pip}|{expected_askpass}|{expected_ci}");
    let (id, _) = mgr
        .start_with_id(
            &runner,
            "printf '%s|%s|%s|%s' \"$GIT_TERMINAL_PROMPT\" \"$PIP_NO_INPUT\" \"$SSH_ASKPASS_REQUIRE\" \"$CI\"",
        )
        .await
        .unwrap();
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
    let mut out = String::new();
    while tokio::time::Instant::now() < deadline {
        let status = mgr.output(&id).unwrap();
        out = status;
        if out.contains(&expected) {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    assert!(
        out.contains(&expected),
        "expected non-interactive env `{expected}` in background process output, got: {out}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn list_dir_and_read_dir_do_not_hide_directories_for_file_only_hidden_globs() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-hidden-file-glob-dir-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("app.local/src")).unwrap();
    std::fs::write(dir.join("app.local/src/lib.rs"), "pub fn ok() {}\n").unwrap();
    std::fs::write(dir.join("notes.local"), "secret\n").unwrap();

    let ws = Workspace::new(
        &[WorkspaceFolder {
            path: dir.clone(),
            writable: true,
        }],
        None,
        false,
    )
    .unwrap()
    .with_path_rules(crate::path_rules::PathBoundaryRules {
        hidden_paths: vec!["*.local".into()],
        write_protected_paths: Vec::new(),
    });
    let (_tx, cancel) = watch::channel(false);

    let root_list = ws
        .run("read", &json!({ "path": "." }).to_string(), cancel.clone())
        .await;
    assert!(
        root_list.contains("app.local/") && !root_list.contains("notes.local"),
        "root dir listing should show `app.local/` and hide `notes.local`, got: {root_list}"
    );

    let sub_list = ws
        .run("read", &json!({ "path": "app.local" }).to_string(), cancel.clone())
        .await;
    assert!(
        !sub_list.starts_with("Error:") && sub_list.contains("src/"),
        "reading directory `app.local` should succeed under file-only `*.local` rule, got: {sub_list}"
    );

    let hidden_file = ws
        .run("read", &json!({ "path": "notes.local" }).to_string(), cancel)
        .await;
    assert!(
        hidden_file.starts_with("Error:"),
        "reading hidden file `notes.local` must still be blocked, got: {hidden_file}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[tokio::test]
async fn background_process_start_cancellable_aborts_before_spawn_and_stops_on_settle_cancel() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-bg-cancel-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let runner = LocalShellRunner::new(dir.clone());
    let mgr = BackgroundProcessManager::new();

    // 1. Pre-cancelled watch channel must refuse to spawn.
    let (_tx1, cancel1) = watch::channel(true);
    let err = mgr
        .start_with_id_cancellable(&runner, "sleep 30", cancel1)
        .await
        .expect_err("pre-cancelled background start must error");
    assert!(err.contains("cancelled"), "{err}");
    assert!(mgr.list().contains("No background"), "unexpected bg list: {}", mgr.list());

    // 2. Cancelling during startup settle must stop the spawned process cleanly.
    let (tx2, cancel2) = watch::channel(false);
    tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        let _ = tx2.send(true);
    });
    let err = mgr
        .start_with_id_cancellable(&runner, "sleep 30", cancel2)
        .await
        .expect_err("cancelled background start during settle must error");
    assert!(err.contains("cancelled"), "{err}");
    assert!(
        !mgr.list().contains("running"),
        "cancelled background process must not remain running: {}",
        mgr.list()
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn workspace_toolset_filters_schemas_refuses_disabled_tools_and_aligns_prompt() {
    let (root, _) = workspace("toolset-filter");
    std::fs::write(root.join("hello.txt"), "hello\n").unwrap();
    let runner: Arc<dyn CommandRunner> = Arc::new(LocalShellRunner::new(&root));

    let full_ws = Workspace::new(
        &[WorkspaceFolder {
            path: root.clone(),
            writable: true,
        }],
        Some(Arc::clone(&runner)),
        true,
    )
    .unwrap();
    let full_defs = full_ws.definitions();
    let full_bytes: usize = full_defs
        .iter()
        .map(|d| serde_json::to_string(d).unwrap().len())
        .sum();

    let lean_ts = crate::tools::ToolSet::from_preset(crate::tools::ToolPreset::Lean);
    let lean_ws = Workspace::new(
        &[WorkspaceFolder {
            path: root.clone(),
            writable: true,
        }],
        Some(Arc::clone(&runner)),
        true,
    )
    .unwrap()
    .with_toolset(lean_ts);

    let lean_defs = lean_ws.definitions();
    let lean_names: Vec<&str> = lean_defs
        .iter()
        .filter_map(|d| d["function"]["name"].as_str())
        .collect();
    assert_eq!(lean_names, vec!["read", "write", "edit", "bash"]);

    let lean_bytes: usize = lean_defs
        .iter()
        .map(|d| serde_json::to_string(d).unwrap().len())
        .sum();
    assert!(
        lean_bytes < full_bytes,
        "lean schema ({lean_bytes}B) should be smaller than full ({full_bytes}B)"
    );

    // Disabled workspace tools are rejected at runtime.
    let glob_out = run(&lean_ws, "glob", json!({"pattern": "*.txt"})).await;
    assert!(glob_out.contains("disabled in the active toolset"), "{glob_out}");
    let read_out = run(&lean_ws, "read", json!({"path": "hello.txt"})).await;
    assert!(read_out.contains("hello"), "{read_out}");

    // Prompt hints adapt to the active ToolSet (omitting disabled `subagent`).
    let mut pcfg = crate::prompt::PromptConfig::local("demo", root.clone(), "bash");
    pcfg.toolset = Some(lean_ts);
    let prompt = crate::prompt::build(&pcfg);
    assert!(prompt.contains("`read(paths: [...])`"), "{prompt}");
    assert!(prompt.contains("`bash`"), "{prompt}");
    assert!(!prompt.contains("subagent"), "lean prompt should omit disabled subagent: {prompt}");

    // ChatOnly preset exposes 0 workspace tools and uses the chat-only prompt.
    let chat_ts = crate::tools::ToolSet::from_preset(crate::tools::ToolPreset::ChatOnly);
    let chat_ws = Workspace::new(
        &[WorkspaceFolder {
            path: root.clone(),
            writable: true,
        }],
        Some(Arc::clone(&runner)),
        true,
    )
    .unwrap()
    .with_toolset(chat_ts);
    assert!(chat_ws.definitions().is_empty());
    let mut chat_pcfg = crate::prompt::PromptConfig::local("demo", root.clone(), "bash");
    chat_pcfg.toolset = Some(chat_ts);
    let chat_prompt = crate::prompt::build(&chat_pcfg);
    assert!(chat_prompt.contains("chat-only mode"), "{chat_prompt}");
    assert!(!chat_prompt.contains("Plan mode"), "{chat_prompt}");

    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn workspace_apply_patch_is_atomic_supports_dry_run_and_enforces_path_rules() {
    let (root, _) = workspace("apply-patch-atomic");
    std::fs::write(root.join("a.txt"), "one\ntwo\nthree\n").unwrap();
    std::fs::write(root.join("old.txt"), "delete me\n").unwrap();
    std::fs::write(root.join("protected.txt"), "keep\n").unwrap();

    let rules = crate::path_rules::PathBoundaryRules::new(vec![], vec!["protected.txt".into()]);
    let ts = crate::tools::ToolSet {
        apply_patch: true,
        ..Default::default()
    };
    let ws = Workspace::new(
        &[WorkspaceFolder {
            path: root.clone(),
            writable: true,
        }],
        None,
        true,
    )
    .unwrap()
    .with_path_rules(rules)
    .with_toolset(ts);

    let patch = "\
*** Begin Patch
*** Add File: created.txt
+hello
+world
*** Update File: a.txt
@@
 one
-two
+TWO
 three
*** Delete File: old.txt
*** End Patch";

    // 1. Dry run validates without mutating disk.
    let dry = run(&ws, "apply_patch", json!({"patch": patch, "dry_run": true})).await;
    assert!(dry.contains("Dry run OK (3 file(s))"), "{dry}");
    assert!(!root.join("created.txt").exists());
    assert!(root.join("old.txt").exists());
    assert_eq!(std::fs::read_to_string(root.join("a.txt")).unwrap(), "one\ntwo\nthree\n");

    // 2. Real apply executes all 3 operations cleanly.
    let applied = run(&ws, "apply_patch", json!({"patch": patch})).await;
    assert!(applied.contains("Applied patch to 3 file(s)"), "{applied}");
    assert_eq!(std::fs::read_to_string(root.join("created.txt")).unwrap(), "hello\nworld\n");
    assert_eq!(std::fs::read_to_string(root.join("a.txt")).unwrap(), "one\nTWO\nthree\n");
    assert!(!root.join("old.txt").exists());

    // 3. Failing second hunk aborts atomically without writing first file.
    let bad_patch = "\
*** Begin Patch
*** Add File: should_not_exist.txt
+nope
*** Update File: a.txt
@@
-NONEXISTENT_LINE
+CHANGED
*** End Patch";
    let err = run(&ws, "apply_patch", json!({"patch": bad_patch})).await;
    assert!(err.contains("did not match"), "{err}");
    assert!(
        !root.join("should_not_exist.txt").exists(),
        "failed patch must be atomic"
    );

    // 4. Write-protected paths are rejected.
    let prot_patch = "\
*** Begin Patch
*** Update File: protected.txt
@@
-keep
+hacked
*** End Patch";
    let prot_err = run(&ws, "apply_patch", json!({"patch": prot_patch})).await;
    assert!(prot_err.contains("write-protected"), "{prot_err}");
    assert_eq!(std::fs::read_to_string(root.join("protected.txt")).unwrap(), "keep\n");

    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[tokio::test]
async fn workspace_apply_patch_rolls_back_earlier_files_when_a_later_write_fails() {
    use std::os::unix::fs::PermissionsExt;

    if unsafe { libc::geteuid() } == 0 {
        // Root ignores directory permissions, so the later write would not fail.
        return;
    }
    let (root, _) = workspace("apply-patch-rollback");
    std::fs::write(root.join("a.txt"), "one\ntwo\n").unwrap();
    let locked = root.join("locked");
    std::fs::create_dir(&locked).unwrap();
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o555)).unwrap();

    let ts = crate::tools::ToolSet {
        apply_patch: true,
        ..Default::default()
    };
    let ws = Workspace::new(
        &[WorkspaceFolder {
            path: root.clone(),
            writable: true,
        }],
        None,
        true,
    )
    .unwrap()
    .with_toolset(ts);

    // Validation passes (it only reads), but committing `locked/new.txt` fails after `a.txt`
    // has already been written, so `a.txt` must be put back.
    let patch = "\
*** Begin Patch
*** Update File: a.txt
@@
 one
-two
+TWO
*** Add File: locked/new.txt
+nope
*** End Patch";
    let err = run(&ws, "apply_patch", json!({"patch": patch})).await;
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();
    assert!(err.contains("rolled back 1 previously applied op"), "{err}");
    assert_eq!(std::fs::read_to_string(root.join("a.txt")).unwrap(), "one\ntwo\n");
    assert!(!locked.join("new.txt").exists());

    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[tokio::test]
async fn flooding_stdout_does_not_starve_process_timeout() {
    let mut cmd = std::process::Command::new("sh");
    cmd.args(["-c", "while true; do printf 'spamspamspamspamspamspamspamspam\\n'; done"]);
    let (_tx, cancel) = tokio::sync::watch::channel(false);
    let started = std::time::Instant::now();
    let res = run_process_streaming(cmd, std::time::Duration::from_millis(250), cancel, None).await;
    let elapsed = started.elapsed();
    assert!(res.is_err(), "expected timeout error, got {res:?}");
    assert!(
        elapsed < std::time::Duration::from_secs(3),
        "flooding stdout starved deadline: took {elapsed:?}"
    );
}

#[tokio::test]
async fn schema_derived_argument_errors_are_short_and_value_free() {
    let (root, ws) = workspace("argcheck");
    // Missing required field fails fast with the schema's field names.
    let res = run(
        &ws,
        "write",
        json!({"path": "src/x.rs", "contents": "SECRET_BODY"}),
    )
    .await;
    assert_eq!(
        res,
        "Error: write: missing required `content`; remove unknown field `contents`"
    );
    assert!(!root.join("app/src/x.rs").exists());
    // Other mismatches annotate the handler's own error without echoing values.
    let res = run(
        &ws,
        "edit",
        json!({"path": "src/lib.rs", "old": "SECRET_OLD", "new": "SECRET_NEW"}),
    )
    .await;
    assert!(res.starts_with("Error: "), "{res}");
    assert!(
        res.contains("Schema: edit: remove unknown fields `old`, `new`"),
        "{res}"
    );
    assert!(!res.contains("SECRET"), "{res}");
    // Unknown tools list what is available.
    let res = run(&ws, "frobnicate", json!({})).await;
    assert_eq!(
        res,
        "Error: there is no tool called `frobnicate`; available: read, glob, grep, write, edit"
    );
    std::fs::remove_dir_all(root).ok();
}

#[tokio::test]
async fn plan_mode_keeps_tool_list_stable_and_refuses_mutations() {
    let (root, build) = workspace("planmode");
    let runner: Arc<dyn CommandRunner> = Arc::new(crate::LocalShellRunner::new(build.main()));
    let folders = [WorkspaceFolder {
        path: build.main().to_path_buf(),
        writable: true,
    }];
    let build = Workspace::new(&folders, Some(Arc::clone(&runner)), true).unwrap();
    let plan = Workspace::new(&folders, Some(runner), true)
        .unwrap()
        .with_plan_mode(true);
    // Identical schemas in both modes so Plan <-> Build never invalidates the KV cache.
    assert_eq!(plan.definitions(), build.definitions());
    assert!(plan.is_plan_mode() && !plan.allows_edits() && !plan.allows_actions());
    assert!(!plan.is_tool_enabled("edit") && !plan.is_tool_enabled("bash"));
    assert!(plan.is_tool_enabled("read"));

    let res = run(
        &plan,
        "edit",
        json!({"path": "src/lib.rs", "old_string": "fn", "new_string": "x"}),
    )
    .await;
    assert_eq!(
        res,
        "Error: `edit` is disabled in Plan mode except for plan files under `.entropy/plans/<name>/` (e.g. `overview.md`); describe other changes instead."
    );
    let res = run(
        &plan,
        "write",
        json!({"path": "src/new.rs", "content": "x"}),
    )
    .await;
    assert!(res.contains("disabled in Plan mode"), "{res}");
    assert!(!root.join("app/src/new.rs").exists());
    let res = run(&plan, "bash", json!({"command": "touch made.txt"})).await;
    assert!(res.contains("`bash` is disabled in Plan mode"), "{res}");
    assert!(!root.join("app/made.txt").exists());
    assert!(
        run(&plan, "read", json!({"path": "src/lib.rs"}))
            .await
            .contains("fn one")
    );

    // A fixed read-only session (e.g. read-only sub-agents) still hides edit tools entirely.
    let fixed = Workspace::new(&folders, None, false).unwrap();
    let names: Vec<String> = fixed
        .definitions()
        .iter()
        .filter_map(|d| d["function"]["name"].as_str().map(str::to_string))
        .collect();
    assert!(
        !names.iter().any(|n| n == "edit" || n == "write"),
        "{names:?}"
    );
    std::fs::remove_dir_all(root).ok();
}

#[cfg(unix)]
#[tokio::test]
async fn plan_mode_accepts_absolute_plan_path_spelled_through_a_symlink() {
    // macOS temp dirs live under `/var` → `/private/var`; the stored main folder is canonical.
    let (root, _) = workspace("planfiles-symlink");
    let main = root.join("app");
    let alias = root.join("alias");
    std::os::unix::fs::symlink(&main, &alias).unwrap();
    let folders = [WorkspaceFolder {
        path: main.clone(),
        writable: true,
    }];
    let plan = Workspace::new(&folders, None, true)
        .unwrap()
        .with_plan_mode(true);
    let via_alias = alias.join(".entropy/plans/x/overview.md");
    let res = run(&plan, "write", json!({"path": via_alias, "content": "plan\n"})).await;
    assert!(!res.starts_with("Error"), "{res}");
    assert!(main.join(".entropy/plans/x/overview.md").exists());
    let outside = alias.join("src/lib.rs");
    let res = run(&plan, "write", json!({"path": outside, "content": "x\n"})).await;
    assert!(res.starts_with("Error"), "{res}");
}

#[tokio::test]
async fn plan_mode_writes_only_plan_files_and_ignores_them_in_git() {
    let (root, _) = workspace("planfiles");
    let main = root.join("app");
    let folders = [WorkspaceFolder {
        path: main.clone(),
        writable: true,
    }];
    let plan = Workspace::new(&folders, None, true)
        .unwrap()
        .with_plan_mode(true);
    let build = Workspace::new(&folders, None, true).unwrap();
    // No new schema: the tools array is identical across Plan and Build.
    assert_eq!(plan.definitions(), build.definitions());

    // Plan files (relative or absolute) are allowed, and the first write adds `.gitignore`.
    let res = run(
        &plan,
        "write",
        json!({"path": ".entropy/plans/auth-flow/overview.md", "content": "# Plan\n- step\n"}),
    )
    .await;
    assert!(!res.starts_with("Error"), "{res}");
    assert_eq!(
        std::fs::read_to_string(main.join(".entropy/plans/.gitignore")).unwrap(),
        "*\n"
    );
    let abs = main.join(".entropy/plans/auth-flow/01-storage.md");
    let res = run(&plan, "write", json!({"path": abs, "content": "storage\n"})).await;
    assert!(!res.starts_with("Error"), "{res}");
    assert!(abs.exists());
    let res = run(
        &plan,
        "edit",
        json!({"path": ".entropy/plans/auth-flow/overview.md", "old_string": "- step", "new_string": "- step 1"}),
    )
    .await;
    assert!(!res.starts_with("Error"), "{res}");
    assert!(
        std::fs::read_to_string(main.join(".entropy/plans/auth-flow/overview.md"))
            .unwrap()
            .contains("- step 1")
    );

    // An existing `.gitignore` is never overwritten.
    std::fs::write(main.join(".entropy/plans/.gitignore"), "custom\n").unwrap();
    let res = run(
        &plan,
        "write",
        json!({"path": ".entropy/plans/b/overview.md", "content": "b"}),
    )
    .await;
    assert!(!res.starts_with("Error"), "{res}");
    assert_eq!(
        std::fs::read_to_string(main.join(".entropy/plans/.gitignore")).unwrap(),
        "custom\n"
    );

    // Everything else, and every path trick, is refused with a pointer to the plans dir.
    for bad in [
        "src/new.md",
        ".entropy/plans/../../src/evil.md",
        ".entropy/plans/a/../../../src/evil.md",
        ".entropy/plans/x/notes.txt",
        ".entropy/plans/.gitignore",
        ".entropy/plans/overview.md",
        ".entropy/plans/a/b/overview.md",
        ".entropy/SYSTEM.md",
        "../secret.md",
        ".git/plans/a/overview.md",
    ] {
        let res = run(&plan, "write", json!({"path": bad, "content": "x"})).await;
        assert!(res.contains(".entropy/plans/<name>/"), "{bad}: {res}");
    }
    assert!(!main.join("src/new.md").exists() && !main.join("src/evil.md").exists());
    assert_eq!(
        std::fs::read_to_string(main.join(".entropy/plans/.gitignore")).unwrap(),
        "custom\n"
    );
    let res = run(
        &plan,
        "edit",
        json!({"path": "src/lib.rs", "old_string": "fn one", "new_string": "fn uno"}),
    )
    .await;
    assert!(res.contains("except for plan files"), "{res}");

    // A symlinked plan dir (or `.entropy`) cannot redirect plan writes elsewhere in the project.
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(main.join("src"), main.join(".entropy/plans/escape")).unwrap();
        let res = run(
            &plan,
            "write",
            json!({"path": ".entropy/plans/escape/overview.md", "content": "x"}),
        )
        .await;
        assert!(res.starts_with("Error"), "{res}");
        assert!(res.contains("not a plan file"), "{res}");
        assert!(!main.join("src/overview.md").exists());

        let other = root.join("other");
        std::fs::create_dir_all(other.join("src")).unwrap();
        std::os::unix::fs::symlink(main.join("src"), other.join(".entropy")).unwrap();
        let other_plan = Workspace::new(
            &[WorkspaceFolder {
                path: other.clone(),
                writable: true,
            }],
            None,
            true,
        )
        .unwrap()
        .with_plan_mode(true);
        let res = run(
            &other_plan,
            "write",
            json!({"path": ".entropy/plans/p/overview.md", "content": "x"}),
        )
        .await;
        assert!(res.starts_with("Error"), "{res}");
        assert!(!main.join("src/plans").exists());
    }

    // `hidden_paths` / `write_protected_paths` still apply to plan files.
    let guarded = Workspace::new(&folders, None, true)
        .unwrap()
        .with_path_rules(crate::path_rules::PathBoundaryRules {
            hidden_paths: Vec::new(),
            write_protected_paths: vec![".entropy/**".into()],
        })
        .with_plan_mode(true);
    let res = run(
        &guarded,
        "write",
        json!({"path": ".entropy/plans/c/overview.md", "content": "x"}),
    )
    .await;
    assert!(res.contains("write-protected"), "{res}");
    assert!(!main.join(".entropy/plans/c").exists());

    // Build mode is unaffected by the plan-only guard.
    let res = run(
        &build,
        "write",
        json!({"path": "src/new.md", "content": "x"}),
    )
    .await;
    assert!(!res.starts_with("Error"), "{res}");
    std::fs::remove_dir_all(root).ok();
}
