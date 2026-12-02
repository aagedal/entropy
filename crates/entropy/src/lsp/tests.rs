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
    if !command_in_path("python3") {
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
    if !command_in_path("python3") {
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
