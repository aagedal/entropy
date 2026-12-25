use super::*;

#[test]
fn encodes_file_uris_and_formats_errors_before_warnings() {
    assert_eq!(
        path_to_file_uri(Path::new("/tmp/my project/src/lib.rs")),
        "file:///tmp/my%20project/src/lib.rs"
    );

    let mut items = vec![
        (
            "src/lib.rs".into(),
            LspDiagnostic {
                line: 10,
                col: 5,
                severity: 2,
                code: None,
                message: "unused variable `x`".into(),
            },
        ),
        (
            "src/lib.rs".into(),
            LspDiagnostic {
                line: 4,
                col: 12,
                severity: 1,
                code: Some("E0308".into()),
                message: "mismatched types".into(),
            },
        ),
    ];
    let formatted = format_lsp_diagnostics(&mut items).unwrap();
    let err_pos = formatted.find("error[E0308]").unwrap();
    let warn_pos = formatted.find("warning:").unwrap();
    assert!(err_pos < warn_pos, "errors must sort before warnings:\n{formatted}");
    assert!(formatted.contains("src/lib.rs:4:12 error[E0308]: mismatched types"));
}

#[tokio::test]
async fn lsp_manager_spawns_lazily_syncs_edits_and_reports_diagnostics() {
    // Requires python3 for a tiny zero-dep mock stdio LSP server.
    if command_in_path("python3").is_none() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("entropy-lsp-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("demo.rs");
    std::fs::write(&file, "fn main() { let x: u32 = \"bad\"; }\n").unwrap();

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
    body = sys.stdin.buffer.read(length)
    return json.loads(body.decode('utf-8'))

def send_msg(obj):
    data = json.dumps(obj).encode('utf-8')
    sys.stdout.buffer.write(f"Content-Length: {len(data)}\r\n\r\n".encode('ascii') + data)
    sys.stdout.buffer.flush()

while True:
    msg = read_msg()
    if msg is None:
        break
    method = msg.get("method")
    if method == "initialize":
        send_msg({"jsonrpc": "2.0", "id": msg["id"], "result": {"capabilities": {"textDocumentSync": 1, "documentSymbolProvider": True, "definitionProvider": True, "referencesProvider": True}}})
    elif method == "textDocument/documentSymbol":
        send_msg({
            "jsonrpc": "2.0",
            "id": msg["id"],
            "result": [
                {
                    "name": "Demo",
                    "kind": 23,
                    "range": {"start": {"line": 0, "character": 0}, "end": {"line": 3, "character": 1}},
                    "selectionRange": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 4}},
                    "children": [
                        {
                            "name": "run",
                            "kind": 6,
                            "detail": "fn(&self)",
                            "range": {"start": {"line": 1, "character": 4}, "end": {"line": 2, "character": 5}},
                            "selectionRange": {"start": {"line": 1, "character": 7}, "end": {"line": 1, "character": 10}},
                        }
                    ]
                }
            ]
        })
    elif method == "textDocument/definition":
        uri = msg["params"]["textDocument"]["uri"]
        send_msg({
            "jsonrpc": "2.0",
            "id": msg["id"],
            "result": [{"uri": uri, "range": {"start": {"line": 0, "character": 3}, "end": {"line": 0, "character": 7}}}]
        })
    elif method == "textDocument/references":
        uri = msg["params"]["textDocument"]["uri"]
        send_msg({
            "jsonrpc": "2.0",
            "id": msg["id"],
            "result": [
                {"uri": uri, "range": {"start": {"line": 0, "character": 3}, "end": {"line": 0, "character": 7}}},
                {"uri": uri, "range": {"start": {"line": 2, "character": 8}, "end": {"line": 2, "character": 12}}}
            ]
        })
    elif method == "textDocument/hover":
        send_msg({
            "jsonrpc": "2.0",
            "id": msg["id"],
            "result": {"contents": {"kind": "markdown", "value": "```rust\nfn main()\n```\nEntry point."}}
        })
    elif method in ("textDocument/didOpen", "textDocument/didChange"):
        params = msg["params"]
        uri = params["textDocument"]["uri"]
        text = params["textDocument"]["text"] if method == "textDocument/didOpen" else params["contentChanges"][0]["text"]
        diags = []
        if '"bad"' in text:
            diags.append({
                "range": {"start": {"line": 0, "character": 25}, "end": {"line": 0, "character": 30}},
                "severity": 1,
                "code": "E0308",
                "message": "mismatched types: expected u32, found &str"
            })
        send_msg({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics", "params": {"uri": uri, "diagnostics": diags}})
"#;
    let script_path = dir.join("mock_lsp.py");
    std::fs::write(&script_path, mock_script).unwrap();

    let mut servers = BTreeMap::new();
    servers.insert(
        "mock-rust".into(),
        LspServerConfig {
            command: "python3".into(),
            args: vec!["-u".into(), script_path.to_string_lossy().into_owned()],
            extensions: vec!["rs".into()],
            env: BTreeMap::new(),
            disabled: false,
        },
    );
    let mgr = LspManager::new(&dir, servers, false).with_wait(Duration::from_secs(3));
    let (_tx, cancel) = watch::channel(false);

    // 1. First edit reports type error.
    let diag1 = mgr
        .diagnostics_for_paths(std::slice::from_ref(&file), cancel.clone())
        .await
        .expect("expected LSP diagnostic");
    assert!(diag1.contains("[LSP diagnostics]"), "{diag1}");
    assert!(diag1.contains("demo.rs:1:26 error[E0308]: mismatched types"), "{diag1}");

    // 2. Fixing the file reuses the warm server (`didChange`) and clears diagnostics cleanly.
    std::fs::write(&file, "fn main() { let x: u32 = 42; }\n").unwrap();
    let diag2 = mgr
        .diagnostics_for_paths(std::slice::from_ref(&file), cancel.clone())
        .await;
    assert!(diag2.is_none(), "expected clean diagnostics after fix, got: {diag2:?}");

    // 3. Symbol outline, definition, and references reuse the same warm server.
    let syms = mgr
        .document_symbols(&file, cancel.clone())
        .await
        .expect("expected document symbols");
    assert_eq!(syms.len(), 1);
    assert_eq!(syms[0].name, "Demo");
    assert_eq!(syms[0].kind, "struct");
    assert_eq!(syms[0].children.len(), 1);
    assert_eq!(syms[0].children[0].name, "run");
    let rendered = format_lsp_symbols(&syms, 4_000);
    assert!(rendered.contains("L1-4 struct Demo"), "{rendered}");
    assert!(rendered.contains("  L2-3 method run — fn(&self)"), "{rendered}");

    let defs = mgr
        .definition(&file, 1, 4, cancel.clone())
        .await
        .expect("expected definition");
    assert_eq!(defs.len(), 1);
    assert_eq!(defs[0].path, "demo.rs");
    assert_eq!((defs[0].line, defs[0].col), (1, 4));

    let refs = mgr
        .references(&file, 1, 4, true, cancel.clone())
        .await
        .expect("expected references");
    assert_eq!(refs.len(), 2);
    assert_eq!(refs[1].line, 3);

    let hover = mgr
        .hover(&file, 1, 4, cancel)
        .await
        .expect("expected hover info");
    assert!(hover.contains("fn main()"), "{hover}");
    assert!(hover.contains("Entry point."), "{hover}");

    let formatted_locs = format_lsp_locations(&dir, &refs, 4_000);
    assert!(
        formatted_locs.contains("demo.rs:1:4: fn main() { let x: u32 = 42; }"),
        "{formatted_locs}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn resolves_symbol_positions_with_utf16_columns_and_line_tolerance() {
    let src = "fn alpha() {}\n// 🚀 rocket\nlet val = compute_total(alpha());\n";
    assert_eq!(resolve_symbol_position(src, Some(3), None, Some("compute_total")), Ok((3, 11)));
    assert_eq!(resolve_symbol_position(src, Some(2), None, Some("compute_total")), Ok((3, 11)));
    assert_eq!(resolve_symbol_position(src, Some(2), None, Some("rocket")), Ok((2, 7)));
    assert_eq!(resolve_symbol_position(src, None, None, Some("alpha")), Ok((1, 4)));
    assert!(resolve_symbol_position(src, Some(1), None, Some("missing_sym")).is_err());
}

#[tokio::test]
async fn lsp_skips_redundant_did_change_on_unchanged_readonly_queries_and_caps_preview_size() {
    if command_in_path("python3").is_none() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("entropy-lsp-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("cached.rs");
    std::fs::write(&file, "fn alpha() -> i32 { 1 }\n").unwrap();

    // Mock LSP server that counts didOpen/didChange notifications and reports them in hover.
    let mock_script = r#"
import json, sys

counts = {"open": 0, "change": 0}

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
    body = sys.stdin.buffer.read(length)
    return json.loads(body.decode('utf-8'))

def send_msg(obj):
    data = json.dumps(obj).encode('utf-8')
    sys.stdout.buffer.write(f"Content-Length: {len(data)}\r\n\r\n".encode('ascii') + data)
    sys.stdout.buffer.flush()

while True:
    msg = read_msg()
    if msg is None:
        break
    method = msg.get("method")
    if method == "initialize":
        send_msg({"jsonrpc": "2.0", "id": msg["id"], "result": {"capabilities": {"textDocumentSync": 1, "hoverProvider": True, "definitionProvider": True}}})
    elif method == "textDocument/didOpen":
        counts["open"] += 1
    elif method == "textDocument/didChange":
        counts["change"] += 1
    elif method == "textDocument/hover":
        send_msg({
            "jsonrpc": "2.0",
            "id": msg["id"],
            "result": {"contents": {"kind": "plaintext", "value": f"open={counts['open']} change={counts['change']}"}}
        })
    elif method == "textDocument/definition":
        uri = msg["params"]["textDocument"]["uri"]
        send_msg({
            "jsonrpc": "2.0",
            "id": msg["id"],
            "result": [{"uri": uri, "range": {"start": {"line": 0, "character": 3}, "end": {"line": 0, "character": 8}}}]
        })
"#;
    let script_path = dir.join("mock_lsp_cache.py");
    std::fs::write(&script_path, mock_script).unwrap();

    let mut servers = BTreeMap::new();
    servers.insert(
        "mock-cache".into(),
        LspServerConfig {
            command: "python3".into(),
            args: vec!["-u".into(), script_path.to_string_lossy().into_owned()],
            extensions: vec!["rs".into()],
            env: BTreeMap::new(),
            disabled: false,
        },
    );
    let mgr = LspManager::new(&dir, servers, false);
    let (_tx, cancel) = watch::channel(false);

    // Three consecutive read-only queries on the unchanged file must send didOpen once and 0 didChange.
    let h1 = mgr.hover(&file, 1, 4, cancel.clone()).await.unwrap();
    assert_eq!(h1, "open=1 change=0");
    let defs = mgr.definition(&file, 1, 4, cancel.clone()).await.unwrap();
    assert_eq!(defs.len(), 1);
    let h2 = mgr.hover(&file, 1, 4, cancel.clone()).await.unwrap();
    assert_eq!(h2, "open=1 change=0");

    // Modifying the file on disk must trigger a single didChange, then subsequent queries skip again.
    std::fs::write(&file, "fn alpha() -> i32 { 222 }\n").unwrap();
    let h3 = mgr.hover(&file, 1, 4, cancel.clone()).await.unwrap();
    assert_eq!(h3, "open=1 change=1");
    let h4 = mgr.hover(&file, 1, 4, cancel).await.unwrap();
    assert_eq!(h4, "open=1 change=1");

    // `format_lsp_locations` must skip reading line previews for files larger than MAX_LOCATION_PREVIEW_FILE_BYTES.
    let huge = dir.join("huge.rs");
    let f = std::fs::File::create(&huge).unwrap();
    f.set_len(MAX_LOCATION_PREVIEW_FILE_BYTES + 4096).unwrap();
    drop(f);
    let loc = LspLocation {
        path: "huge.rs".into(),
        line: 1,
        col: 1,
    };
    let formatted = format_lsp_locations(&dir, &[loc], 4_000);
    assert_eq!(formatted.trim(), "huge.rs:1:1");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn command_in_path_skips_relative_and_non_executable_entries_and_returns_absolute_path() {
    let dir = std::env::temp_dir().join(format!("entropy-lsp-path-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let nonexec_dir = dir.join("nonexec");
    let exec_dir = dir.join("exec");
    std::fs::create_dir_all(&nonexec_dir).unwrap();
    std::fs::create_dir_all(&exec_dir).unwrap();

    let nonexec_bin = nonexec_dir.join("rust-analyzer");
    std::fs::write(&nonexec_bin, "#!/bin/sh\n").unwrap();
    #[cfg(windows)]
    let exec_bin = exec_dir.join("rust-analyzer.cmd");
    #[cfg(not(windows))]
    let exec_bin = exec_dir.join("rust-analyzer");
    std::fs::write(&exec_bin, "#!/bin/sh\n").unwrap();

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(&nonexec_bin, std::fs::Permissions::from_mode(0o644)).unwrap();
        std::fs::set_permissions(&exec_bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    // Relative and empty entries must be ignored; non-executable file (or extensionless POSIX shim
    // on Windows) must be skipped.
    let path_var = std::env::join_paths([
        PathBuf::from(""),
        PathBuf::from("."),
        PathBuf::from("relative/bin"),
        nonexec_dir.clone(),
        exec_dir.clone(),
    ])
    .unwrap();
    let resolved = command_in_path_env("rust-analyzer", &path_var).unwrap();
    assert_eq!(resolved, exec_bin);
    assert!(resolved.is_absolute());

    // Verify Windows PATH lookup logic cross-platform: skip extensionless POSIX npm shims and
    // resolve `.cmd` / `.exe` wrappers in priority order.
    let npm_dir = dir.join("npm");
    std::fs::create_dir_all(&npm_dir).unwrap();
    let posix_shim = npm_dir.join("typescript-language-server");
    let cmd_shim = npm_dir.join("typescript-language-server.cmd");
    std::fs::write(&posix_shim, "#!/bin/sh\n").unwrap();
    let npm_path = std::env::join_paths([npm_dir.clone()]).unwrap();
    assert_eq!(
        command_in_path_env_for_platform("typescript-language-server", &npm_path, true),
        None
    );
    std::fs::write(&cmd_shim, "@echo off\r\n").unwrap();
    assert_eq!(
        command_in_path_env_for_platform("typescript-language-server", &npm_path, true),
        Some(cmd_shim.clone())
    );
    let exe_shim = npm_dir.join("typescript-language-server.exe");
    std::fs::write(&exe_shim, "MZ").unwrap();
    assert_eq!(
        command_in_path_env_for_platform("typescript-language-server", &npm_path, true),
        Some(exe_shim)
    );
    assert_eq!(
        command_in_path_env_for_platform("typescript-language-server.cmd", &npm_path, true),
        Some(cmd_shim)
    );

    // Relative-only PATH must never match anything.
    let rel_only = std::env::join_paths([PathBuf::from("."), PathBuf::from("")]).unwrap();
    assert!(command_in_path_env("rust-analyzer", &rel_only).is_none());

    // `builtin_lsp_for_extension_with` must store the resolved absolute path in `config.command`.
    let (name, cfg) =
        builtin_lsp_for_extension_with("rs", |bin| command_in_path_env(bin, &path_var)).unwrap();
    assert_eq!(name, "rust-analyzer");
    assert_eq!(cfg.command, resolved.to_string_lossy());

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn read_lsp_message_bounds_blank_lines_and_handles_truncated_large_content_length() {
    // >64 leading blank lines must be rejected.
    let too_many_blanks = "\r\n".repeat(MAX_LSP_LEADING_BLANK_LINES + 1);
    let mut reader = BufReader::new(too_many_blanks.as_bytes());
    let err = read_lsp_message(&mut reader).await.unwrap_err().to_string();
    assert!(err.contains("leading blank lines"), "{err}");

    // Valid large Content-Length followed by early EOF must error cleanly without OOM.
    let truncated = b"Content-Length: 33554432\r\n\r\n{\"jsonrpc\":";
    let mut reader = BufReader::new(&truncated[..]);
    let err = read_lsp_message(&mut reader).await.unwrap_err().to_string();
    assert!(err.contains("unexpected EOF"), "{err}");
}

#[test]
fn lexical_normalize_and_cached_uri_keys_avoid_redundant_canonicalize() {
    assert_eq!(
        lexical_normalize_path(Path::new("/a/b/../c/./d.rs")),
        PathBuf::from("/a/c/d.rs")
    );
    assert_eq!(
        lexical_normalize_path(Path::new("/../../x.rs")),
        PathBuf::from("/x.rs")
    );

    let shared = LspShared {
        pending: std::sync::Mutex::new(HashMap::new()),
        diagnostics: std::sync::Mutex::new(HashMap::new()),
        diag_revision: AtomicU64::new(0),
        diag_notify: Notify::new(),
        progress_notify: Notify::new(),
        dead_notify: Notify::new(),
        alive: AtomicBool::new(true),
        killed: AtomicBool::new(true),
        spawned_at: std::time::Instant::now(),
        active_progress: std::sync::Mutex::new(HashMap::new()),
        position_encoding: AtomicU8::new(PositionEncoding::Utf16.to_u8()),
        child: std::sync::Mutex::new(None),
        child_pid: None,
        canon_workspace_root: lexical_normalize_path(Path::new("/private/tmp/proj")),
        raw_workspace_root: Some(lexical_normalize_path(Path::new("/tmp/proj"))),
        uri_key_cache: std::sync::Mutex::new(HashMap::new()),
        stderr_tail: std::sync::Mutex::new(String::new()),
    };

    // Raw workspace prefix maps to canonical workspace prefix without hitting disk.
    let k1 = normalize_uri_key_cached(&shared, "file:///tmp/proj/src/./lib.rs");
    let k2 = normalize_uri_key_cached(&shared, "file:///private/tmp/proj/src/lib.rs");
    assert_eq!(PathBuf::from(&k1), PathBuf::from("/private/tmp/proj/src/lib.rs"));
    assert_eq!(k1, k2);
    assert_eq!(shared.uri_key_cache.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn lsp_handles_null_id_notifications_caps_workspace_config_omits_didsave_text_and_caps_sync_size() {
    if command_in_path("python3").is_none() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("entropy-lsp-hardening-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("demo.rs");
    std::fs::write(&file, "fn ok() {}\n").unwrap();

    // Mock server sends a huge workspace/configuration request (5000 items), checks that our reply
    // is capped at 4096, verifies didSave omits `text`, and sends publishDiagnostics with `"id": null`.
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
    body = sys.stdin.buffer.read(length)
    return json.loads(body.decode('utf-8'))

def send_msg(obj):
    data = json.dumps(obj).encode('utf-8')
    sys.stdout.buffer.write(f"Content-Length: {len(data)}\r\n\r\n".encode('ascii') + data)
    sys.stdout.buffer.flush()

config_reply_len = None
didsave_had_text = None

while True:
    msg = read_msg()
    if msg is None:
        break
    method = msg.get("method")
    if method == "initialize":
        # Send server-to-client request with 5000 items before replying to initialize so
        # `config_reply_len` is deterministically captured before `didSave` arrives.
        send_msg({"jsonrpc": "2.0", "id": 999, "method": "workspace/configuration", "params": {"items": [{} for _ in range(5000)]}})
        reply = read_msg()
        if reply is not None and reply.get("id") == 999:
            config_reply_len = len(reply.get("result", []))
        send_msg({"jsonrpc": "2.0", "id": msg["id"], "result": {"capabilities": {"textDocumentSync": 1}}})
    elif method == "textDocument/didSave":
        didsave_had_text = ("text" in msg.get("params", {}))
        uri = msg["params"]["textDocument"]["uri"]
        # Emit publishDiagnostics with explicit `"id": null` — must NOT be misrouted as a request!
        diags = []
        if config_reply_len != 4096:
            diags.append({"range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 1}}, "severity": 1, "message": f"bad config len {config_reply_len}"})
        if didsave_had_text:
            diags.append({"range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 1}}, "severity": 1, "message": "didSave unexpectedly included text"})
        if not diags:
            diags.append({"range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 1}}, "severity": 2, "message": "hardening-verified"})
        send_msg({"jsonrpc": "2.0", "id": None, "method": "textDocument/publishDiagnostics", "params": {"uri": uri, "diagnostics": diags}})
"#;
    let script_path = dir.join("mock_lsp_hardening.py");
    std::fs::write(&script_path, mock_script).unwrap();

    let mut servers = BTreeMap::new();
    servers.insert(
        "mock-hardening".into(),
        LspServerConfig {
            command: "python3".into(),
            args: vec!["-u".into(), script_path.to_string_lossy().into_owned()],
            extensions: vec!["rs".into()],
            env: BTreeMap::new(),
            disabled: false,
        },
    );
    let mgr = LspManager::new(&dir, servers, false).with_wait(Duration::from_secs(3));
    let (_tx, cancel) = watch::channel(false);

    let diag = mgr
        .diagnostics_for_paths(std::slice::from_ref(&file), cancel.clone())
        .await
        .expect("expected hardening-verified diagnostic");
    assert!(diag.contains("hardening-verified"), "{diag}");
    assert!(!diag.contains("bad config len"), "{diag}");
    assert!(!diag.contains("unexpectedly included text"), "{diag}");

    // Oversized file (> 4 MiB) must be refused by `sync_file`.
    let oversized = dir.join("oversized.rs");
    let f = std::fs::File::create(&oversized).unwrap();
    f.set_len(MAX_LSP_SYNC_FILE_BYTES + 1024).unwrap();
    drop(f);
    assert!(
        mgr.diagnostics_for_paths(&[oversized], cancel)
            .await
            .is_none()
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn resolve_symbol_position_prefers_whole_word_over_earlier_substring() {
    let src = "// foo_bar comment\nfn foo() {}\n";
    let (line, col) = resolve_symbol_position(src, None, None, Some("foo")).unwrap();
    assert_eq!((line, col), (2, 4));
}

#[test]
fn lsp_server_config_debug_redacts_env_values() {
    let mut env = BTreeMap::new();
    env.insert("SECRET_TOKEN".into(), "super_secret_value".into());
    let cfg = LspServerConfig {
        command: "rust-analyzer".into(),
        args: vec![],
        extensions: vec!["rs".into()],
        env,
        disabled: false,
    };
    let dbg = format!("{cfg:?}");
    assert!(dbg.contains("SECRET_TOKEN"), "{dbg}");
    assert!(!dbg.contains("super_secret_value"), "{dbg}");

    assert_eq!(
        normalize_display_path(Path::new(r"\\?\C:\Users\dev\repo\src\lib.rs")),
        "C:/Users/dev/repo/src/lib.rs"
    );
    assert_eq!(
        normalize_display_path(Path::new(r"\\?\UNC\wsl.localhost\Ubuntu\repo\lib.rs")),
        "//wsl.localhost/Ubuntu/repo/lib.rs"
    );
}

#[test]
fn foreign_unc_paths_are_rejected_while_same_unc_share_is_allowed() {
    let local_root = Path::new("/Users/dev/repo");
    assert!(is_foreign_unc_path(Path::new(r"\\attacker\share\x.rs"), local_root));
    assert!(is_foreign_unc_path(Path::new(r"\\?\UNC\attacker\share\x.rs"), local_root));
    assert!(!is_foreign_unc_path(Path::new("/Users/dev/repo/src/lib.rs"), local_root));

    let unc_root = Path::new(r"\\wsl.localhost\Ubuntu\repo");
    assert!(!is_foreign_unc_path(Path::new(r"\\wsl.localhost\Ubuntu\repo\src\lib.rs"), unc_root));
    assert!(is_foreign_unc_path(Path::new(r"\\evil.host\share\src\lib.rs"), unc_root));

    // Forward-slash UNC paths and local verbatim drive paths (`\\?\C:\...`).
    assert!(is_foreign_unc_path(Path::new("//evil.host/share/a.rs"), local_root));
    assert!(is_foreign_unc_path(Path::new("//?/UNC/evil.host/share/a.rs"), unc_root));
    assert!(!is_foreign_unc_path(Path::new("//wsl.localhost/Ubuntu/repo/a.rs"), unc_root));
    assert_eq!(unc_server_share(Path::new(r"\\?\C:\Users\dev\repo\a.rs")), None);
    assert!(!is_foreign_unc_path(
        Path::new(r"\\?\C:\Users\dev\repo\a.rs"),
        Path::new(r"C:\Users\dev\repo")
    ));

    // Overlapping whole-word symbol matches must not be skipped.
    assert_eq!(
        resolve_symbol_position("xfoo.foo.foo\n", Some(1), None, Some("foo.foo")).unwrap(),
        (1, 6)
    );
    assert_eq!(
        resolve_symbol_position("🚀xfoo.foo.foo\n", Some(1), None, Some("foo.foo")).unwrap(),
        (1, 8)
    );
}

#[test]
fn apply_lsp_text_edits_handles_utf16_crlf_colocated_inserts_and_rejects_overlaps() {
    // 1. UTF-16 surrogate pair (🚀 = 2 UTF-16 code units), CRLF preservation, and multiple edits.
    let src = "let a = \"🚀\";\r\nlet b = foo(a);\r\n";
    let updated = apply_lsp_text_edits(
        src,
        &[
            LspTextEdit {
                start_line: 0,
                start_char: 11, // right after 🚀 (byte 13, utf-16 col 11)
                end_line: 0,
                end_char: 12,
                new_text: "!\"".into(),
            },
            LspTextEdit {
                start_line: 1,
                start_char: 8,
                end_line: 1,
                end_char: 11,
                new_text: "bar_fn".into(),
            },
        ],
    )
    .unwrap();
    assert_eq!(updated, "let a = \"🚀!\";\r\nlet b = bar_fn(a);\r\n");

    // 2. Co-located zero-width inserts preserve server order, and huge end_char clamps to EOL.
    let ordered = apply_lsp_text_edits(
        "ab\n",
        &[
            LspTextEdit {
                start_line: 0,
                start_char: 1,
                end_line: 0,
                end_char: 1,
                new_text: "X".into(),
            },
            LspTextEdit {
                start_line: 0,
                start_char: 1,
                end_line: 0,
                end_char: 1,
                new_text: "Y".into(),
            },
            LspTextEdit {
                start_line: 1,
                start_char: 0,
                end_line: 1,
                end_char: u32::MAX,
                new_text: "tail\n".into(),
            },
        ],
    )
    .unwrap();
    assert_eq!(ordered, "aXYb\ntail\n");

    // 3. Overlapping ranges are rejected cleanly.
    let overlap = apply_lsp_text_edits(
        "abcdef",
        &[
            LspTextEdit {
                start_line: 0,
                start_char: 1,
                end_line: 0,
                end_char: 4,
                new_text: "X".into(),
            },
            LspTextEdit {
                start_line: 0,
                start_char: 3,
                end_line: 0,
                end_char: 5,
                new_text: "Y".into(),
            },
        ],
    );
    assert!(overlap.unwrap_err().contains("overlapping"));

    // 4. Out-of-range line is rejected cleanly.
    let oob = apply_lsp_text_edits(
        "one\n",
        &[LspTextEdit {
            start_line: 9,
            start_char: 0,
            end_line: 9,
            end_char: 1,
            new_text: "x".into(),
        }],
    );
    assert!(oob.unwrap_err().contains("out of range"));
}

#[test]
fn parse_workspace_edit_supports_changes_document_changes_and_rejects_resource_ops() {
    let uri = path_to_file_uri(Path::new("/tmp/demo.rs"));
    // `documentChanges` takes precedence over `changes` when both are present.
    let ws_edit = parse_workspace_edit(&json!({
        "changes": {
            &uri: [{ "range": { "start": { "line": 0, "character": 0 }, "end": { "line": 0, "character": 1 } }, "newText": "IGNORED" }]
        },
        "documentChanges": [
            {
                "textDocument": { "uri": &uri, "version": 1 },
                "edits": [
                    { "range": { "start": { "line": 0, "character": 0 }, "end": { "line": 0, "character": 3 } }, "newText": "bar" }
                ]
            }
        ]
    }))
    .unwrap();
    assert_eq!(ws_edit.files.len(), 1);
    assert_eq!(ws_edit.files[0].1[0].new_text, "bar");

    // Unsupported resource operations fail explicitly rather than silently dropping.
    let err = parse_workspace_edit(&json!({
        "documentChanges": [
            { "kind": "delete", "uri": &uri }
        ]
    }))
    .unwrap_err();
    assert!(err.contains("unsupported resource operation `delete`"), "{err}");
}

#[test]
fn code_action_selection_and_mutating_arg_detection_work() {
    let actions = parse_code_actions(&json!([
        { "title": "Import std::fmt", "kind": "quickfix", "isPreferred": true },
        { "title": "Extract function", "kind": "refactor.extract" },
        { "title": "Extract variable", "kind": "refactor.extract" },
        { "title": "Disabled fix", "kind": "quickfix", "disabled": { "reason": "not applicable" } }
    ]))
    .unwrap();

    let formatted = format_lsp_code_actions(&actions, 2048);
    assert!(formatted.contains("1. [quickfix] Import std::fmt (preferred)"), "{formatted}");
    assert!(formatted.contains("4. [quickfix] Disabled fix (disabled: not applicable)"), "{formatted}");

    assert_eq!(select_code_action(&actions, "preferred").unwrap().title, "Import std::fmt");
    assert_eq!(select_code_action(&actions, "2").unwrap().title, "Extract function");
    assert_eq!(select_code_action(&actions, "import std::fmt").unwrap().title, "Import std::fmt");
    assert!(select_code_action(&actions, "extract").unwrap_err().contains("ambiguous"));
    assert!(select_code_action(&actions, "99").unwrap_err().contains("out of range"));

    assert!(is_lsp_mutating_args(r#"{"op":"rename","path":"src/lib.rs","new_name":"foo"}"#));
    assert!(is_lsp_mutating_args(r#"{"op":"code_action","path":"src/lib.rs","line":1,"apply":"1"}"#));
    assert!(is_lsp_mutating_args(r#"{"op":"code_action","path":"src/lib.rs","line":1,"apply":1}"#));
    assert!(is_lsp_mutating_args(r#"{"op":"code_action","path":"src/lib.rs","line":1,"apply":true}"#));
    assert!(!is_lsp_mutating_args(r#"{"op":"code_action","path":"src/lib.rs","line":1}"#));
    assert!(!is_lsp_mutating_args(r#"{"op":"code_action","path":"src/lib.rs","line":1,"apply":false}"#));
    assert!(!is_lsp_mutating_args(r#"{"op":"code_action","path":"src/lib.rs","line":1,"apply":""}"#));
    assert!(!is_lsp_mutating_args(r#"{"op":"definition","path":"src/lib.rs","line":1}"#));
}

#[test]
fn resolve_symbol_position_corrects_mismatched_col_when_symbol_is_provided() {
    let src = "impl TokenBudget {\n    pub fn compute_budget(&self, used: u64) -> u64 {\n        used\n    }\n}\n";
    // Model guessed `col: 9` (which lands on `fn`), while passing `symbol: "compute_budget"`.
    // Must snap to the real 1-based UTF-16 column of `compute_budget` (col 12).
    assert_eq!(
        resolve_symbol_position(src, Some(2), Some(9), Some("compute_budget")).unwrap(),
        (2, 12)
    );
    // When `col` actually lands on a specific occurrence of `symbol` (e.g. second `foo` on the
    // same line), preserve the caller's exact column.
    let dup = "let x = foo(foo(1));\n";
    assert_eq!(
        resolve_symbol_position(dup, Some(1), Some(13), Some("foo")).unwrap(),
        (1, 13)
    );
}

#[tokio::test]
async fn lsp_rename_retries_transient_cold_start_indexing_error() {
    if command_in_path("python3").is_none() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("entropy-lsp-cold-rename-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("demo.rs");
    std::fs::write(&file, "pub fn old_name() {}\n").unwrap();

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
    body = sys.stdin.buffer.read(length)
    return json.loads(body.decode('utf-8'))

def send_msg(obj):
    data = json.dumps(obj).encode('utf-8')
    sys.stdout.buffer.write(f"Content-Length: {len(data)}\r\n\r\n".encode('ascii') + data)
    sys.stdout.buffer.flush()

rename_attempts = 0
while True:
    msg = read_msg()
    if msg is None:
        break
    method = msg.get("method")
    if method == "initialize":
        send_msg({"jsonrpc": "2.0", "id": msg["id"], "result": {"capabilities": {"textDocumentSync": 1, "renameProvider": True}}})
    elif method == "textDocument/rename":
        rename_attempts += 1
        uri = msg["params"]["textDocument"]["uri"]
        if rename_attempts == 1:
            send_msg({"jsonrpc": "2.0", "method": "$/progress", "params": {"token": "idx", "value": {"kind": "begin", "title": "Indexing"}}})
            send_msg({"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32602, "message": "No references found at position"}})
            send_msg({"jsonrpc": "2.0", "method": "$/progress", "params": {"token": "idx", "value": {"kind": "end"}}})
        else:
            send_msg({
                "jsonrpc": "2.0",
                "id": msg["id"],
                "result": {
                    "changes": {
                        uri: [{
                            "range": {"start": {"line": 0, "character": 7}, "end": {"line": 0, "character": 15}},
                            "newText": "new_name",
                        }]
                    }
                }
            })
"#;
    let script_path = dir.join("mock_lsp.py");
    std::fs::write(&script_path, mock_script).unwrap();

    let mut servers = BTreeMap::new();
    servers.insert(
        "mock".into(),
        LspServerConfig {
            command: "python3".into(),
            args: vec![script_path.to_string_lossy().into_owned()],
            extensions: vec!["rs".into()],
            env: BTreeMap::new(),
            disabled: false,
        },
    );
    let mgr = LspManager::new(&dir, servers, false);
    let (_tx, cancel) = watch::channel(false);
    let edit = mgr
        .rename(&file, 1, 8, "new_name", cancel)
        .await
        .expect("cold-start retry must succeed")
        .expect("workspace edit expected");
    assert_eq!(edit.files.len(), 1);
    assert_eq!(edit.files[0].1[0].new_text, "new_name");

    std::fs::remove_dir_all(&dir).ok();
}

#[tokio::test]
async fn parse_code_actions_preserves_valid_actions_when_sibling_has_unsupported_resource_op() {
    let uri = path_to_file_uri(Path::new("/tmp/demo.rs"));
    let actions = parse_code_actions(&json!([
        {
            "title": "Import HashMap",
            "kind": "quickfix",
            "isPreferred": true,
            "edit": {
                "changes": {
                    &uri: [{ "range": { "start": { "line": 0, "character": 0 }, "end": { "line": 0, "character": 0 } }, "newText": "use std::collections::HashMap;\n" }]
                }
            }
        },
        {
            "title": "Move to new file",
            "kind": "refactor.rewrite",
            "edit": {
                "documentChanges": [
                    { "kind": "create", "uri": &uri }
                ]
            }
        }
    ]))
    .expect("single unsupported resource op must not abort sibling code actions");

    assert_eq!(actions.len(), 2);
    assert!(actions[0].edit.is_some());
    assert!(actions[1].edit.is_none());

    let formatted = format_lsp_code_actions(&actions, 2048);
    assert!(formatted.contains("1. [quickfix] Import HashMap (preferred)"), "{formatted}");
    assert!(formatted.contains("2. [refactor.rewrite] Move to new file (unsupported edit)"), "{formatted}");

    let mgr = LspManager::new(Path::new("/tmp"), BTreeMap::new(), false);
    let (_tx, cancel) = watch::channel(false);
    let valid_edit = mgr
        .resolve_code_action(Path::new("/tmp/demo.rs"), &actions[0], cancel.clone())
        .await
        .expect("valid action must resolve without error")
        .expect("expected workspace edit");
    assert_eq!(valid_edit.files.len(), 1);

    let err = mgr
        .resolve_code_action(Path::new("/tmp/demo.rs"), &actions[1], cancel)
        .await
        .unwrap_err();
    assert!(err.contains("unsupported resource operation `create`"), "{err}");
}

#[test]
fn apply_lsp_text_edits_handles_u32_max_without_overflow() {
    let out_of_range = vec![LspTextEdit {
        start_line: u32::MAX,
        start_char: 0,
        end_line: u32::MAX,
        end_char: 0,
        new_text: "x".into(),
    }];
    let err = apply_lsp_text_edits("hello\n", &out_of_range).unwrap_err();
    assert!(
        err.contains("4294967296"),
        "expected exact 1-based u64 line number without overflow, got: {err}"
    );

    let inverted = vec![LspTextEdit {
        start_line: 0,
        start_char: u32::MAX,
        end_line: 0,
        end_char: 0,
        new_text: "x".into(),
    }];
    let err = apply_lsp_text_edits("hello", &inverted).unwrap_err();
    assert!(
        err.contains("1:4294967296..1:1"),
        "expected exact inverted range without u32 overflow, got: {err}"
    );
}

#[test]
fn parse_workspace_symbols_normalizes_nonexistent_paths_and_saturates_u64_coords() {
    let root = std::env::temp_dir().join(format!(
        "entropy-ws-sym-nonexistent-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);

    let escape_path = root.join("sub").join("..").join("..").join("outside.rs");
    let inside_path = root.join("a").join("..").join("src").join("lib.rs");
    let expected_inside = lexical_normalize_path(&inside_path);
    let huge_coord: u64 = (1u64 << 32) + 5;

    let payload = json!([
        {
            "name": "escaped_sym",
            "kind": 12,
            "location": {
                "uri": path_to_file_uri(&escape_path),
                "range": { "start": { "line": 0, "character": 0 } }
            }
        },
        {
            "name": "inside_sym",
            "kind": 12,
            "location": {
                "uri": path_to_file_uri(&inside_path),
                "range": { "start": { "line": huge_coord, "character": huge_coord } }
            }
        }
    ]);

    let syms = parse_workspace_symbols(&payload, &root);
    assert_eq!(syms.len(), 1, "traversal escape must be rejected: {syms:?}");
    assert_eq!(syms[0].name, "inside_sym");
    assert_eq!(syms[0].path, expected_inside);
    assert_eq!(syms[0].line, u32::MAX);
    assert_eq!(syms[0].col, u32::MAX);
}

#[test]
fn file_stat_fingerprint_enforces_racy_git_age_and_inode_ctime_checks() {
    let now = SystemTime::now();
    let old_mtime = now - Duration::from_secs(5);
    let fresh_mtime = now - Duration::from_millis(200);
    let future_mtime = now + Duration::from_secs(5);

    let make = |mtime: Option<SystemTime>, len: u64, ctime_sec: i64, ino: u64| {
        #[cfg(unix)]
        {
            FileStatFingerprint {
                mtime,
                ctime: (ctime_sec, 0),
                dev_ino: (1, ino),
                len,
            }
        }
        #[cfg(not(unix))]
        {
            let _ = ino;
            let ctime = u64::try_from(ctime_sec)
                .ok()
                .map(|secs| std::time::UNIX_EPOCH + Duration::from_secs(secs));
            FileStatFingerprint { mtime, ctime, len }
        }
    };

    let base = make(Some(old_mtime), 42, 1000, 7);
    assert!(
        base.can_skip_read(&base, now),
        "identical metadata older than 1s may take fast-path"
    );

    // Same-tick / sub-second mtime must never skip content read (racy-git rule).
    let fresh = make(Some(fresh_mtime), 42, 1000, 7);
    assert!(
        !fresh.can_skip_read(&fresh, now),
        "mtime < 1s old must not skip read"
    );

    // Clock skew (mtime in future) must not skip read.
    let skewed = make(Some(future_mtime), 42, 1000, 7);
    assert!(!skewed.can_skip_read(&skewed, now));

    // Different length must not skip read.
    let diff_len = make(Some(old_mtime), 43, 1000, 7);
    assert!(!diff_len.can_skip_read(&base, now));

    // Different ctime must not skip read.
    let diff_ctime = make(Some(old_mtime), 42, 1001, 7);
    assert!(!diff_ctime.can_skip_read(&base, now));

    // On Unix, atomic replace changing inode must not skip read.
    #[cfg(unix)]
    {
        let diff_ino = make(Some(old_mtime), 42, 1000, 8);
        assert!(!diff_ino.can_skip_read(&base, now));
    }
}

#[test]
fn col_lands_on_symbol_rejects_mid_surrogate_utf16_column() {
    // `let x = "` is 9 UTF-16 code units; `🚀` starts at 1-based UTF-16 col 10 (len_utf16 = 2),
    // so col 11 lands mid-surrogate and `f` starts at col 12.
    let line = "let x = \"🚀foo\";";
    assert!(col_lands_on_symbol(line, 10, "🚀foo"));
    assert!(
        !col_lands_on_symbol(line, 11, "🚀foo"),
        "mid-surrogate UTF-16 column must return false"
    );
    assert!(col_lands_on_symbol(line, 12, "🚀foo"));

    // `resolve_symbol_position` must fall through to exact UTF-16 lookup when given a mid-surrogate col.
    assert_eq!(
        resolve_symbol_position(line, Some(1), Some(11), Some("🚀foo")),
        Ok((1, 10))
    );
}

#[test]
fn parse_workspace_edit_rejects_caps_before_parsing_edits() {
    let dir = std::env::temp_dir();
    let uri = path_to_file_uri(&dir.join("cap_test.rs"));
    // Deliberately invalid `null` edit items: if `parse_lsp_text_edits` ran first, it would fail
    // with "LSP TextEdit missing `range`" instead of the edit-count cap error.
    let too_many_null_edits = vec![Value::Null; MAX_LSP_WORKSPACE_TEXT_EDITS + 1];

    let doc_changes_err = parse_workspace_edit(&json!({
        "documentChanges": [{
            "textDocument": { "uri": &uri, "version": 1 },
            "edits": &too_many_null_edits
        }]
    }))
    .unwrap_err();
    assert!(
        doc_changes_err.contains("exceeded maximum") && doc_changes_err.contains("text edits"),
        "expected edit-count cap before parsing in documentChanges, got: {doc_changes_err}"
    );

    let changes_err = parse_workspace_edit(&json!({
        "changes": {
            &uri: &too_many_null_edits
        }
    }))
    .unwrap_err();
    assert!(
        changes_err.contains("exceeded maximum") && changes_err.contains("text edits"),
        "expected edit-count cap before parsing in changes, got: {changes_err}"
    );

    // File-count cap must also trigger before parsing the (N+1)th file's malformed edit array.
    let valid_edit = json!({
        "range": { "start": { "line": 0, "character": 0 }, "end": { "line": 0, "character": 0 } },
        "newText": "a"
    });
    let mut doc_entries = Vec::with_capacity(MAX_LSP_WORKSPACE_EDIT_FILES + 1);
    let mut changes_map = serde_json::Map::new();
    for i in 0..MAX_LSP_WORKSPACE_EDIT_FILES {
        let u = path_to_file_uri(&dir.join(format!("cap_file_{i:04}.rs")));
        doc_entries.push(json!({
            "textDocument": { "uri": &u, "version": 1 },
            "edits": [&valid_edit]
        }));
        changes_map.insert(u, json!([&valid_edit]));
    }
    let overflow_uri = path_to_file_uri(&dir.join("cap_file_zzzz_overflow.rs"));
    doc_entries.push(json!({
        "textDocument": { "uri": &overflow_uri, "version": 1 },
        "edits": [Value::Null]
    }));
    changes_map.insert(overflow_uri, json!([Value::Null]));

    let doc_files_err = parse_workspace_edit(&json!({ "documentChanges": doc_entries })).unwrap_err();
    assert!(
        doc_files_err.contains("exceeded maximum") && doc_files_err.contains("files"),
        "expected file-count cap before parsing in documentChanges, got: {doc_files_err}"
    );

    let changes_files_err = parse_workspace_edit(&json!({ "changes": changes_map })).unwrap_err();
    assert!(
        changes_files_err.contains("exceeded maximum") && changes_files_err.contains("files"),
        "expected file-count cap before parsing in changes, got: {changes_files_err}"
    );
}

#[test]
fn lsp_args_classifiers_handle_double_encoded_json_strings() {
    let double_rename =
        r#""{\"op\":\"rename\",\"path\":\"src/lib.rs\",\"symbol\":\"foo\",\"new_name\":\"bar\"}""#;
    assert_eq!(lsp_op_from_args(double_rename).as_deref(), Some("rename"));
    assert!(is_lsp_mutating_args(double_rename));
    assert_eq!(
        crate::tools::kind_for_args("lsp", double_rename),
        crate::tools::Kind::Changes
    );
    assert_eq!(
        crate::tools::replay_policy_for_args("lsp", double_rename),
        crate::tools::ReplayPolicy::Unsafe
    );

    let double_fix = r#""{\"op\":\"code_action\",\"path\":\"src/lib.rs\",\"apply\":true}""#;
    assert_eq!(lsp_op_from_args(double_fix).as_deref(), Some("code_action"));
    assert!(is_lsp_mutating_args(double_fix));

    let double_read = r#""{\"op\":\"diagnostics\",\"path\":\"src/lib.rs\"}""#;
    assert_eq!(lsp_op_from_args(double_read).as_deref(), Some("diagnostics"));
    assert!(!is_lsp_mutating_args(double_read));
    assert_eq!(
        crate::tools::kind_for_args("lsp", double_read),
        crate::tools::Kind::Reads
    );
}

#[test]
fn parse_workspace_edit_falls_through_to_changes_when_document_changes_is_empty() {
    let uri = path_to_file_uri(Path::new("/tmp/empty_doc_changes.rs"));
    let ws_edit = parse_workspace_edit(&json!({
        "documentChanges": [],
        "changes": {
            &uri: [{
                "range": { "start": { "line": 0, "character": 0 }, "end": { "line": 0, "character": 3 } },
                "newText": "qux"
            }]
        }
    }))
    .unwrap();
    assert_eq!(ws_edit.files.len(), 1);
    assert_eq!(ws_edit.files[0].1.len(), 1);
    assert_eq!(ws_edit.files[0].1[0].new_text, "qux");

    // Empty `documentChanges` with no `changes` still returns an empty edit cleanly.
    let empty_edit = parse_workspace_edit(&json!({ "documentChanges": [] })).unwrap();
    assert!(empty_edit.is_empty());
}

#[test]
fn active_progress_tokens_expire_cap_and_only_notify_when_empty() {
    let t0 = std::time::Instant::now();
    let mut active: HashMap<String, std::time::Instant> = HashMap::new();

    // Two concurrent tokens: ending only the first must NOT signal idle.
    assert!(!update_active_progress(&mut active, "tok-a".into(), "begin", t0));
    assert!(!update_active_progress(&mut active, "tok-b".into(), "begin", t0));
    assert!(prune_and_has_active_progress(&mut active, t0 + Duration::from_secs(10)));
    assert!(!update_active_progress(
        &mut active,
        "tok-a".into(),
        "end",
        t0 + Duration::from_secs(10)
    ));
    assert!(prune_and_has_active_progress(&mut active, t0 + Duration::from_secs(10)));

    // Refreshing `tok-b` via "report" keeps it alive past t0 + TTL.
    assert!(!update_active_progress(
        &mut active,
        "tok-b".into(),
        "report",
        t0 + Duration::from_secs(40)
    ));
    assert!(prune_and_has_active_progress(&mut active, t0 + Duration::from_secs(70)));

    // Once ACTIVE_PROGRESS_TTL elapses without "end" or "report", the leaked token expires.
    let after_ttl = t0 + Duration::from_secs(40) + ACTIVE_PROGRESS_TTL + Duration::from_secs(1);
    assert!(!prune_and_has_active_progress(&mut active, after_ttl));
    assert!(active.is_empty());

    // Ending the sole active token signals idle (`true`).
    assert!(!update_active_progress(&mut active, "solo".into(), "begin", after_ttl));
    assert!(update_active_progress(&mut active, "solo".into(), "end", after_ttl));

    // Cap at MAX_ACTIVE_PROGRESS_TOKENS by evicting oldest tokens.
    for i in 0..(MAX_ACTIVE_PROGRESS_TOKENS + 20) {
        update_active_progress(
            &mut active,
            format!("t-{i}"),
            "begin",
            after_ttl + Duration::from_millis(i as u64),
        );
    }
    assert_eq!(active.len(), MAX_ACTIVE_PROGRESS_TOKENS);
}

#[test]
fn position_encoding_parsing_and_text_edit_application_support_utf8_utf16_utf32() {
    assert_eq!(
        PositionEncoding::from_initialize_result(&json!({})),
        PositionEncoding::Utf16
    );
    assert_eq!(
        PositionEncoding::from_initialize_result(&json!({ "capabilities": { "positionEncoding": "utf-16" } })),
        PositionEncoding::Utf16
    );
    assert_eq!(
        PositionEncoding::from_initialize_result(&json!({ "capabilities": { "positionEncoding": "utf-8" } })),
        PositionEncoding::Utf8
    );
    assert_eq!(
        PositionEncoding::from_initialize_result(&json!({ "capabilities": { "positionEncoding": "utf-32" } })),
        PositionEncoding::Utf32
    );

    // "a🚀b": '🚀' is 4 UTF-8 bytes, 2 UTF-16 code units, 1 UTF-32 code point.
    let src = "a🚀b\n";
    assert_eq!(utf16_col_to_encoding("a🚀b", 3, PositionEncoding::Utf8), 5);
    assert_eq!(utf16_col_to_encoding("a🚀b", 3, PositionEncoding::Utf32), 2);
    assert_eq!(encoding_col_to_utf16("a🚀b", 5, PositionEncoding::Utf8), 3);
    assert_eq!(encoding_col_to_utf16("a🚀b", 2, PositionEncoding::Utf32), 3);

    let utf8_res = apply_lsp_text_edits_with_encoding(
        src,
        &[LspTextEdit {
            start_line: 0,
            start_char: 5,
            end_line: 0,
            end_char: 6,
            new_text: "Z".into(),
        }],
        PositionEncoding::Utf8,
    )
    .unwrap();
    assert_eq!(utf8_res, "a🚀Z\n");

    let utf32_res = apply_lsp_text_edits_with_encoding(
        src,
        &[LspTextEdit {
            start_line: 0,
            start_char: 2,
            end_line: 0,
            end_char: 3,
            new_text: "Z".into(),
        }],
        PositionEncoding::Utf32,
    )
    .unwrap();
    assert_eq!(utf32_res, "a🚀Z\n");
}

#[test]
fn diagnostics_and_uri_key_cache_are_cleanly_bounded() {
    let many_diags: Vec<Value> = (0..(MAX_CACHED_DIAGNOSTIC_ITEMS + 50))
        .map(|i| {
            json!({
                "range": { "start": { "line": i, "character": 0 } },
                "severity": 1,
                "message": format!("err {i}")
            })
        })
        .collect();
    let parsed = parse_lsp_diagnostics(&Value::Array(many_diags));
    assert_eq!(parsed.len(), MAX_CACHED_DIAGNOSTIC_ITEMS);

    let shared = LspShared {
        pending: std::sync::Mutex::new(HashMap::new()),
        diagnostics: std::sync::Mutex::new(HashMap::new()),
        diag_revision: AtomicU64::new(0),
        diag_notify: Notify::new(),
        progress_notify: Notify::new(),
        dead_notify: Notify::new(),
        alive: AtomicBool::new(true),
        killed: AtomicBool::new(true),
        spawned_at: std::time::Instant::now(),
        active_progress: std::sync::Mutex::new(HashMap::new()),
        position_encoding: AtomicU8::new(PositionEncoding::Utf16.to_u8()),
        child: std::sync::Mutex::new(None),
        child_pid: None,
        canon_workspace_root: PathBuf::from("/tmp/ws"),
        raw_workspace_root: None,
        uri_key_cache: std::sync::Mutex::new(HashMap::new()),
        stderr_tail: std::sync::Mutex::new(String::new()),
    };
    for i in 0..=MAX_URI_KEY_CACHE_ENTRIES {
        let uri = format!("file:///tmp/ws/f{i}.rs");
        let _ = normalize_uri_key_cached(&shared, &uri);
    }
    let len = shared.uri_key_cache.lock().unwrap().len();
    assert!(
        len > 1 && len <= MAX_URI_KEY_CACHE_ENTRIES,
        "expected half-eviction rather than full clear, got len={len}"
    );
}

#[tokio::test]
async fn lsp_sends_cancel_request_on_timeout_and_cancellation() {
    if command_in_path("python3").is_none() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("entropy-lsp-cancel-req-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("demo.rs");
    std::fs::write(&file, "fn main() {}\n").unwrap();
    let log_file = dir.join("cancelled_ids.log");

    let mock_script = format!(
        r#"
import json, sys

LOG_PATH = {log_path:?}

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
    body = sys.stdin.buffer.read(length)
    return json.loads(body.decode('utf-8'))

def send_msg(obj):
    data = json.dumps(obj).encode('utf-8')
    sys.stdout.buffer.write(f"Content-Length: {{len(data)}}\r\n\r\n".encode('ascii') + data)
    sys.stdout.buffer.flush()

while True:
    msg = read_msg()
    if msg is None:
        break
    method = msg.get("method")
    if method == "initialize":
        send_msg({{"jsonrpc": "2.0", "id": msg["id"], "result": {{"capabilities": {{"textDocumentSync": 1, "hoverProvider": True}}}}}})
    elif method == "$/cancelRequest":
        with open(LOG_PATH, "a") as f:
            f.write(str(msg["params"]["id"]) + "\n")
            f.flush()
    elif method == "textDocument/hover":
        # Intentionally never reply to trigger timeout / cancellation.
        pass
    elif method == "textDocument/definition":
        send_msg({{"jsonrpc": "2.0", "id": msg["id"], "result": []}})
"#,
        log_path = log_file.to_string_lossy()
    );
    let script_path = dir.join("mock_cancel.py");
    std::fs::write(&script_path, mock_script).unwrap();

    let cfg = LspServerConfig {
        command: "python3".into(),
        args: vec!["-u".into(), script_path.to_string_lossy().into_owned()],
        extensions: vec!["rs".into()],
        env: BTreeMap::new(),
        disabled: false,
    };
    let client = LspClient::spawn(&cfg, &dir, None, &[]).await.unwrap();

    // 1. Timeout path must send `$/cancelRequest`.
    let err = client
        .request(
            "textDocument/hover",
            json!({ "textDocument": { "uri": path_to_file_uri(&file) }, "position": { "line": 0, "character": 0 } }),
            Duration::from_millis(80),
        )
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("timed out"), "{err}");

    // 2. Dropped/cancelled future path must also send `$/cancelRequest`.
    let (cancel_tx, mut cancel_rx) = watch::channel(false);
    let cancel_task = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(60)).await;
        let _ = cancel_tx.send(true);
    });
    let cancelled = tokio::select! {
        _ = client.request(
            "textDocument/hover",
            json!({ "textDocument": { "uri": path_to_file_uri(&file) }, "position": { "line": 0, "character": 0 } }),
            Duration::from_secs(5),
        ) => false,
        _ = wait_cancelled(&mut cancel_rx) => true,
    };
    cancel_task.await.unwrap();
    assert!(cancelled);

    // Send a synchronous round-trip request so the server processes both preceding `$/cancelRequest`
    // notifications before we inspect the log.
    let _ = client
        .request(
            "textDocument/definition",
            json!({ "textDocument": { "uri": path_to_file_uri(&file) }, "position": { "line": 0, "character": 0 } }),
            Duration::from_secs(2),
        )
        .await
        .unwrap();

    let logged = std::fs::read_to_string(&log_file).unwrap_or_default();
    let ids: Vec<&str> = logged.lines().collect();
    assert_eq!(
        ids.len(),
        2,
        "expected 2 $/cancelRequest notifications (timeout + cancel), got: {ids:?}"
    );

    drop(client);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn lsp_code_actions_clamps_inverted_same_line_range_and_advertises_utf16_encoding() {
    if command_in_path("python3").is_none() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("entropy-lsp-proto-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("demo.rs");
    std::fs::write(&file, "let a = \"🚀foo\";\n").unwrap();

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
    body = sys.stdin.buffer.read(length)
    return json.loads(body.decode('utf-8'))

def send_msg(obj):
    data = json.dumps(obj).encode('utf-8')
    sys.stdout.buffer.write(f"Content-Length: {len(data)}\r\n\r\n".encode('ascii') + data)
    sys.stdout.buffer.flush()

advertised_encodings = None
while True:
    msg = read_msg()
    if msg is None:
        break
    method = msg.get("method")
    if method == "initialize":
        advertised_encodings = msg.get("params", {}).get("capabilities", {}).get("general", {}).get("positionEncodings")
        # Deliberately negotiate utf-8 so we also verify position/edit translation.
        send_msg({
            "jsonrpc": "2.0",
            "id": msg["id"],
            "result": {
                "capabilities": {
                    "positionEncoding": "utf-8",
                    "textDocumentSync": 1,
                    "codeActionProvider": True,
                    "renameProvider": True,
                }
            }
        })
    elif method == "textDocument/codeAction":
        rng = msg["params"]["range"]
        title = f"enc={advertised_encodings} range={rng['start']['line']}:{rng['start']['character']}..{rng['end']['line']}:{rng['end']['character']}"
        send_msg({"jsonrpc": "2.0", "id": msg["id"], "result": [{"title": title, "kind": "quickfix"}]})
    elif method == "textDocument/rename":
        uri = msg["params"]["textDocument"]["uri"]
        pos = msg["params"]["position"]
        # Expect UTF-8 byte offset 13 for `foo` in `let a = "🚀foo";` (UTF-16 col 12 -> 0-based 11 -> UTF-8 byte 13).
        send_msg({
            "jsonrpc": "2.0",
            "id": msg["id"],
            "result": {
                "changes": {
                    uri: [{
                        "range": {
                            "start": {"line": 0, "character": pos["character"]},
                            "end": {"line": 0, "character": pos["character"] + 3}
                        },
                        "newText": msg["params"]["newName"]
                    }]
                }
            }
        })
"#;
    let script_path = dir.join("mock_proto.py");
    std::fs::write(&script_path, mock_script).unwrap();

    let mut servers = BTreeMap::new();
    servers.insert(
        "mock-proto".into(),
        LspServerConfig {
            command: "python3".into(),
            args: vec!["-u".into(), script_path.to_string_lossy().into_owned()],
            extensions: vec!["rs".into()],
            env: BTreeMap::new(),
            disabled: false,
        },
    );
    let mgr = LspManager::new(&dir, servers, false).with_wait(Duration::ZERO);
    let (_tx, cancel) = watch::channel(false);

    // Inverted same-line range: start=(1, 12), end=(1, 3) -> end_char clamped to start_char (11 in UTF-16 -> 13 in UTF-8).
    let actions = mgr
        .code_actions(&file, 1, 12, 1, 3, None, cancel.clone())
        .await
        .unwrap();
    assert_eq!(actions.len(), 1);
    assert!(
        actions[0].title.contains("enc=['utf-16']"),
        "initialize must advertise utf-16: {}",
        actions[0].title
    );
    assert!(
        actions[0].title.contains("range=0:13..0:13"),
        "inverted same-line range must clamp and translate to utf-8: {}",
        actions[0].title
    );

    // Rename on UTF-8 server must translate outgoing UTF-16 col 12 -> UTF-8 byte 13, and translate
    // returned UTF-8 edit (13..16) back to UTF-16 (11..14) so `apply_lsp_text_edits` works!
    let ws_edit = mgr
        .rename(&file, 1, 12, "bar", cancel)
        .await
        .unwrap()
        .unwrap();
    let updated = apply_lsp_text_edits("let a = \"🚀foo\";\n", &ws_edit.files[0].1).unwrap();
    assert_eq!(updated, "let a = \"🚀bar\";\n");

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn lsp_rename_backoff_does_not_spin_on_publish_diagnostics() {
    if command_in_path("python3").is_none() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("entropy-lsp-rename-backoff-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("demo.rs");
    std::fs::write(&file, "pub fn old_name() {}\n").unwrap();

    // Mock server floods `publishDiagnostics` every 20ms while returning transient cold-start
    // error on attempt 1 and succeeding on attempt 2. If `wait_for_progress_or_delay` woke up on
    // `publishDiagnostics`, attempt 2 would fire in ~20ms; with proper backoff it must wait ~250ms.
    let mock_script = r#"
import json, sys, threading, time

lock = threading.Lock()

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
    body = sys.stdin.buffer.read(length)
    return json.loads(body.decode('utf-8'))

def send_msg(obj):
    data = json.dumps(obj).encode('utf-8')
    with lock:
        sys.stdout.buffer.write(f"Content-Length: {len(data)}\r\n\r\n".encode('ascii') + data)
        sys.stdout.buffer.flush()

stop_flood = threading.Event()

def flood_diags(uri):
    while not stop_flood.is_set():
        send_msg({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics", "params": {"uri": uri, "diagnostics": []}})
        time.sleep(0.02)

attempts = 0
flood_thread = None
while True:
    msg = read_msg()
    if msg is None:
        stop_flood.set()
        break
    method = msg.get("method")
    if method == "initialize":
        send_msg({"jsonrpc": "2.0", "id": msg["id"], "result": {"capabilities": {"textDocumentSync": 1, "renameProvider": True}}})
    elif method == "textDocument/rename":
        attempts += 1
        uri = msg["params"]["textDocument"]["uri"]
        if attempts == 1:
            send_msg({"jsonrpc": "2.0", "method": "$/progress", "params": {"token": "idx", "value": {"kind": "begin", "title": "Indexing"}}})
            flood_thread = threading.Thread(target=flood_diags, args=(uri,), daemon=True)
            flood_thread.start()
            send_msg({"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32602, "message": "Still indexing"}})
        else:
            stop_flood.set()
            send_msg({
                "jsonrpc": "2.0",
                "id": msg["id"],
                "result": {
                    "changes": {
                        uri: [{
                            "range": {"start": {"line": 0, "character": 7}, "end": {"line": 0, "character": 15}},
                            "newText": "new_name",
                        }]
                    }
                }
            })
"#;
    let script_path = dir.join("mock_backoff.py");
    std::fs::write(&script_path, mock_script).unwrap();

    let mut servers = BTreeMap::new();
    servers.insert(
        "mock-backoff".into(),
        LspServerConfig {
            command: "python3".into(),
            args: vec!["-u".into(), script_path.to_string_lossy().into_owned()],
            extensions: vec!["rs".into()],
            env: BTreeMap::new(),
            disabled: false,
        },
    );
    let mgr = LspManager::new(&dir, servers, false).with_wait(Duration::ZERO);
    let (_tx, cancel) = watch::channel(false);

    // Warm up client first so spawn time doesn't skew elapsed time measurement.
    let _ = mgr.diagnostics_for_path_checked(&file, cancel.clone()).await;

    let started = std::time::Instant::now();
    let edit = mgr
        .rename(&file, 1, 8, "new_name", cancel)
        .await
        .expect("rename retry must succeed")
        .expect("workspace edit expected");
    let elapsed = started.elapsed();
    assert_eq!(edit.files[0].1[0].new_text, "new_name");
    assert!(
        elapsed >= Duration::from_millis(200),
        "rename must wait for backoff (~250ms) and not wake up on publishDiagnostics flood (elapsed: {elapsed:?})"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn lsp_server_config_allows_disabled_without_command() {
    let cfg: crate::config::EntropyConfig =
        toml::from_str("[lsp.rust]\ndisabled = true\n").expect("disabled LSP entry should parse");
    let rust_cfg = cfg.lsp.get("rust").expect("rust entry");
    assert!(rust_cfg.disabled);
    assert!(rust_cfg.command.is_empty());

    let mgr = LspManager::new(Path::new("/tmp"), cfg.lsp.clone(), true);
    assert!(
        mgr.is_builtin_disabled("rust-analyzer", &["rust"], &["rs"]),
        "[lsp.rust] disabled = true must disable built-in rust-analyzer"
    );

    // Merging project `[lsp.custom] disabled = true` over global `[lsp.custom] extensions = ["rs"]`
    // must preserve `extensions` so auto-detection remains disabled for `.rs`.
    let mut global_cfg: crate::config::EntropyConfig =
        toml::from_str("[lsp.custom]\ncommand = \"my-lsp\"\nextensions = [\"rs\"]\n").unwrap();
    let project_cfg: crate::config::EntropyConfig =
        toml::from_str("[lsp.custom]\ndisabled = true\n").unwrap();
    global_cfg.merge(project_cfg);
    let merged = global_cfg.lsp.get("custom").unwrap();
    assert!(merged.disabled);
    assert_eq!(merged.extensions, vec!["rs".to_string()]);
    let merged_mgr = LspManager::new(Path::new("/tmp"), global_cfg.lsp, true);
    assert!(merged_mgr.is_builtin_disabled("rust-analyzer", &["rust"], &["rs"]));
}

#[test]
fn resolve_symbol_position_prefers_nearby_whole_word_over_same_line_substring() {
    let src = "let foo_bar = 1;\nfn foo() {}\n";
    // Line 1 has only a substring match (`foo_bar`), while line 2 has the whole-word symbol `foo`.
    assert_eq!(
        resolve_symbol_position(src, Some(1), None, Some("foo")).unwrap(),
        (2, 4)
    );
}

#[tokio::test]
async fn lsp_workspace_edit_preserves_utf8_encoding_across_secondary_folders_dirty_buffers_and_non_canonical_uris() {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    let base = std::env::temp_dir().join(format!(
        "entropy-lsp-utf8-wsedit-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    let main_dir = base.join("main");
    let extra_dir = base.join("extra");
    std::fs::create_dir_all(&main_dir).unwrap();
    std::fs::create_dir_all(&extra_dir).unwrap();

    // 1. Secondary writable folder with multi-byte emoji (`🚀` = 4 UTF-8 bytes vs 2 UTF-16 units).
    let extra_file = extra_dir.join("lib.rs");
    std::fs::write(&extra_file, "let x = \"🚀\"; let foo = 1;\n").unwrap();
    // 2. Dirty HostFileSystem buffer whose in-memory text differs from disk, edited in two
    //    sequential `documentChanges` batches using different URI/path spellings (`./dirty.rs` vs `dirty.rs`).
    let dirty_file = main_dir.join("dirty.rs");
    std::fs::write(&dirty_file, "disk_only\n").unwrap();
    let dirty_canon = std::fs::canonicalize(&dirty_file).unwrap();
    let extra_canon = std::fs::canonicalize(&extra_file).unwrap();

    struct MemHostFs(Mutex<HashMap<PathBuf, String>>);
    impl crate::tools::HostFileSystem for MemHostFs {
        fn read_text_file(
            &self,
            path: &Path,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<Option<String>, String>> + Send + '_>>
        {
            let p = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
            let res = self.0.lock().unwrap().get(&p).cloned();
            Box::pin(async move { Ok(res) })
        }
        fn write_text_file(
            &self,
            path: &Path,
            content: &str,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<bool, String>> + Send + '_>>
        {
            let p = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
            let c = content.to_string();
            let mut guard = self.0.lock().unwrap();
            if let Some(slot) = guard.get_mut(&p) {
                *slot = c;
                return Box::pin(async { Ok(true) });
            }
            Box::pin(async { Ok(false) })
        }
    }

    let mut initial_mem = HashMap::new();
    // "🚀" is at bytes 0..4, " foo" is at bytes 4..8 ("foo" at 5..8).
    initial_mem.insert(dirty_canon.clone(), "🚀 foo\n".to_string());
    let host_fs = Arc::new(MemHostFs(Mutex::new(initial_mem)));

    let ws = crate::tools::Workspace::new(
        &[
            crate::tools::WorkspaceFolder {
                path: main_dir.clone(),
                writable: true,
            },
            crate::tools::WorkspaceFolder {
                path: extra_dir.clone(),
                writable: true,
            },
        ],
        None,
        true,
    )
    .unwrap()
    .with_host_fs(Arc::clone(&host_fs) as Arc<dyn crate::tools::HostFileSystem>);

    // In `let x = "🚀"; let foo = 1;`:
    // `let x = "` = 9 bytes, `🚀` = 4 bytes, `"; let ` = 7 bytes -> `foo` is UTF-8 bytes 20..23.
    let ws_edit = LspWorkspaceEdit::new(vec![
        (
            extra_canon.clone(),
            vec![LspTextEdit {
                start_line: 0,
                start_char: 20,
                end_line: 0,
                end_char: 23,
                new_text: "bar".into(),
            }],
        ),
        // Batch 1 on dirty buffer via `./dirty.rs`: replace `foo` (UTF-8 bytes 5..8) -> `baz`.
        (
            main_dir.join(".").join("dirty.rs"),
            vec![LspTextEdit {
                start_line: 0,
                start_char: 5,
                end_line: 0,
                end_char: 8,
                new_text: "baz".into(),
            }],
        ),
        // Batch 2 on same dirty buffer via canonical path: replace `baz` (UTF-8 bytes 5..8) -> `qux`.
        (
            dirty_canon.clone(),
            vec![LspTextEdit {
                start_line: 0,
                start_char: 5,
                end_line: 0,
                end_char: 8,
                new_text: "qux".into(),
            }],
        ),
    ]);
    // Run through `normalize_workspace_edit_to_utf16` (mirroring real UTF-8 server responses):
    // `extra_canon` is outside `main_dir` (disk pre-normalization skips it) and `dirty.rs` differs
    // from disk (`HostFileSystem` buffer), yet `Workspace::apply_lsp_workspace_edit` must apply
    // all batches with exact UTF-8 coordinates!
    let main_canon = std::fs::canonicalize(&main_dir).unwrap();
    let ws_edit = normalize_workspace_edit_to_utf16(ws_edit, PositionEncoding::Utf8, &main_canon).await;

    let (_tx, rx) = watch::channel(false);
    ws.apply_lsp_workspace_edit("rename", &ws_edit, 4096, true, rx)
        .await
        .expect("UTF-8 workspace edit should apply cleanly");

    assert_eq!(
        std::fs::read_to_string(&extra_file).unwrap(),
        "let x = \"🚀\"; let bar = 1;\n"
    );
    assert_eq!(
        host_fs.0.lock().unwrap().get(&dirty_canon).map(String::as_str),
        Some("🚀 qux\n")
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[tokio::test]
async fn normalize_incoming_locations_symbols_and_diagnostics_from_utf8_to_utf16() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-lsp-norm-incoming-utf8-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("demo.rs");
    // `let s = "🚀"; foo();`
    // UTF-8 byte offset of `foo`: 9 (`let s = "`) + 4 (`🚀`) + 3 (`"; `) = 16 -> 1-based col 17.
    // UTF-16 code-unit offset of `foo`: 9 + 2 (`🚀`) + 3 = 14 -> 1-based col 15.
    std::fs::write(&file, "let s = \"🚀\"; foo();\n").unwrap();
    let canon_dir = std::fs::canonicalize(&dir).unwrap();
    let canon_file = std::fs::canonicalize(&file).unwrap();

    let mut locs = vec![LspLocation {
        path: "demo.rs".into(),
        line: 1,
        col: 17,
    }];
    normalize_lsp_locations_to_utf16(&mut locs, PositionEncoding::Utf8, &canon_dir).await;
    assert_eq!(locs[0].col, 15);

    let mut syms = vec![LspWorkspaceSymbol {
        name: "foo".into(),
        kind: "fn",
        container: None,
        path: canon_file.clone(),
        line: 1,
        col: 17,
    }];
    normalize_workspace_symbols_to_utf16(&mut syms, PositionEncoding::Utf8, &canon_dir).await;
    assert_eq!(syms[0].col, 15);

    let mut diags = vec![LspDiagnostic {
        line: 1,
        col: 17,
        severity: 1,
        code: None,
        message: "err".into(),
    }];
    normalize_lsp_diagnostics_to_utf16(&mut diags, &canon_file, PositionEncoding::Utf8).await;
    assert_eq!(diags[0].col, 15);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn concurrent_dirty_buffer_guards_and_non_utf16_position_conversion_preserve_override() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-lsp-dirty-stack-utf8-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("dirty.rs");
    // Disk has ASCII-only line, whereas dirty buffer prepends an emoji (4 UTF-8 bytes / 2 UTF-16 units).
    std::fs::write(&file, "let x = foo();\n").unwrap();
    let canon_dir = std::fs::canonicalize(&dir).unwrap();
    let canon_file = std::fs::canonicalize(&file).unwrap();

    let mgr = LspManager::new(&dir, BTreeMap::new(), false);
    let dirty_v1 = "let s = \"🚀\"; foo();\n".to_string();
    let dirty_v2 = "let s = \"🚀🚀\"; foo();\n".to_string();

    let g1 = mgr.scoped_buffer_override(&file, dirty_v1.clone());
    let g2 = mgr.scoped_buffer_override(&file, dirty_v2.clone());
    assert_eq!(mgr.buffer_override(&canon_file).as_deref().map(String::as_str), Some(dirty_v2.as_str()));

    // Dropping the first guard must NOT wipe out the second active guard's override!
    drop(g1);
    assert_eq!(mgr.buffer_override(&canon_file).as_deref().map(String::as_str), Some(dirty_v2.as_str()));

    // Outgoing UTF-16 -> UTF-8 conversion and incoming UTF-8 -> UTF-16 normalization must use
    // the active dirty buffer rather than stale disk bytes.
    // In `dirty_v2`: `let s = "` (9) + `🚀🚀` (4 UTF-16 / 8 UTF-8) + `"; ` (3) ->
    // `foo` is at UTF-16 col 16 (0-based) and UTF-8 byte 20 (0-based).
    let ov = mgr.buffer_override(&file);
    let out_utf8 = convert_outgoing_position_with_override(
        &file,
        ov.as_deref().map(String::as_str),
        0,
        16,
        PositionEncoding::Utf8,
    )
    .await;
    assert_eq!(out_utf8, 20);

    let mut locs = vec![LspLocation {
        path: "dirty.rs".into(),
        line: 1,
        col: 21, // 1-based UTF-8 col for `foo` in dirty_v2
    }];
    normalize_lsp_locations_to_utf16_with_manager(
        &mut locs,
        PositionEncoding::Utf8,
        &canon_dir,
        Some(&mgr),
    )
    .await;
    assert_eq!(locs[0].col, 17); // 1-based UTF-16 col for `foo` in dirty_v2

    drop(g2);
    assert!(mgr.buffer_override(&canon_file).is_none());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn diagnostic_revision_stays_monotonic_across_cache_eviction() {
    let shared = LspShared {
        pending: std::sync::Mutex::new(HashMap::new()),
        diagnostics: std::sync::Mutex::new(HashMap::new()),
        diag_revision: AtomicU64::new(0),
        diag_notify: Notify::new(),
        progress_notify: Notify::new(),
        dead_notify: Notify::new(),
        alive: AtomicBool::new(true),
        killed: AtomicBool::new(true),
        spawned_at: std::time::Instant::now(),
        active_progress: std::sync::Mutex::new(HashMap::new()),
        position_encoding: AtomicU8::new(PositionEncoding::Utf16.to_u8()),
        child: std::sync::Mutex::new(None),
        child_pid: None,
        canon_workspace_root: PathBuf::from("/tmp/ws"),
        raw_workspace_root: None,
        uri_key_cache: std::sync::Mutex::new(HashMap::new()),
        stderr_tail: std::sync::Mutex::new(String::new()),
    };

    // Publish clean diagnostics for `target` twice so its recorded `prev_rev` is >= 2.
    record_published_diagnostics(&shared, "/tmp/ws/target.rs".into(), vec![], vec![]);
    record_published_diagnostics(&shared, "/tmp/ws/target.rs".into(), vec![], vec![]);
    let prev_rev = shared
        .diagnostics
        .lock()
        .unwrap()
        .get("/tmp/ws/target.rs")
        .unwrap()
        .revision;
    assert!(prev_rev >= 2);

    // Trigger eviction by publishing enough other URIs (preferentially evicting empty entries).
    for i in 0..=MAX_TRACKED_DIAGNOSTIC_URIS {
        record_published_diagnostics(&shared, format!("/tmp/ws/other_{i}.rs"), vec![], vec![]);
    }
    // Now publish fresh diagnostics for `target`; its revision must be strictly greater than `prev_rev`.
    record_published_diagnostics(&shared, "/tmp/ws/target.rs".into(), vec![], vec![]);
    let after_rev = shared
        .diagnostics
        .lock()
        .unwrap()
        .get("/tmp/ws/target.rs")
        .unwrap()
        .revision;
    assert!(
        after_rev > prev_rev,
        "diagnostic revision must stay strictly monotonic after cache eviction: after={after_rev}, prev={prev_rev}"
    );
}
