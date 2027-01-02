#!/usr/bin/env python3
"""Unit tests for the recording proxy and benchmark report generator (zero external deps)."""

from __future__ import annotations

import gzip
import http.client
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent))

import charts
import proxy
import run_bench


class ContextBenchTests(unittest.TestCase):
    def test_analyzes_payloads_and_parses_sse_usage_across_all_three_protocols(self) -> None:
        # 1. OpenAI Chat Completions + llama-server timings.cache_n
        openai_body = {
            "model": "qwen3-coder",
            "stream": True,
            "messages": [
                {"role": "system", "content": "You are Entropy."},
                {"role": "user", "content": "Inspect lib.rs"},
            ],
            "tools": [{"type": "function", "function": {"name": "read", "parameters": {}}}],
        }
        meta = proxy.analyze_request_payload("openai-completions", openai_body, 512)
        self.assertEqual(meta["system_chars"], len("You are Entropy."))
        self.assertEqual(meta["tool_count"], 1)
        self.assertGreater(meta["tools_chars"], 20)

        llama_sse = (
            b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
            b'data: {"choices":[],"timings":{"cache_n":800,"prompt_n":200,"predicted_n":40}}\n\n'
            b"data: [DONE]\n\n"
        )
        u = proxy.extract_usage_from_sse("openai-completions", llama_sse)
        self.assertEqual(u["prompt_tokens"], 1000)
        self.assertEqual(u["cached_tokens"], 800)
        self.assertEqual(u["completion_tokens"], 40)

        # 2. Anthropic Messages API (Claude Code / Entropy Anthropic adapter)
        anth_body = {
            "model": "claude-sonnet-4-5",
            "stream": True,
            "system": [{"type": "text", "text": "Be concise."}],
            "tools": [{"name": "read", "input_schema": {"type": "object"}}],
            "messages": [{"role": "user", "content": "Explain pruning."}],
        }
        ameta = proxy.analyze_request_payload("anthropic-messages", anth_body, 700)
        self.assertEqual(ameta["system_chars"], len("Be concise."))
        self.assertEqual(ameta["tool_count"], 1)

        anth_sse = (
            b'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":100,"cache_read_input_tokens":900,"cache_creation_input_tokens":200}}}\n\n'
            b'data: {"type":"message_delta","usage":{"output_tokens":55}}\n\n'
        )
        au = proxy.extract_usage_from_sse("anthropic-messages", anth_sse)
        self.assertEqual(au["prompt_tokens"], 1200)
        self.assertEqual(au["cached_tokens"], 900)
        self.assertEqual(au["cache_write_tokens"], 200)
        self.assertEqual(au["completion_tokens"], 55)

        # 3. OpenAI Responses API (Codex CLI / Entropy OpenAI adapter)
        resp_sse = (
            b'data: {"type":"response.completed","response":{"usage":{"input_tokens":1500,"output_tokens":80,"total_tokens":1580,"input_tokens_details":{"cached_tokens":1200}}}}\n\n'
        )
        ru = proxy.extract_usage_from_sse("openai-responses", resp_sse)
        self.assertEqual(ru["prompt_tokens"], 1500)
        self.assertEqual(ru["cached_tokens"], 1200)
        self.assertEqual(ru["total_tokens"], 1580)

    def test_mock_proxy_records_jsonl_for_openai_and_anthropic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "trace.jsonl"
            server, state, port = proxy.start_proxy_in_thread(
                upstream_url="http://127.0.0.1:1/v1",
                log_path=log,
                harness="entropy",
                scenario="S1-cold-question",
                port=0,
                mock=True,
            )
            try:
                for path, payload in [
                    (
                        "/v1/chat/completions",
                        {"model": "qwen3-coder", "stream": True, "messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": {"name": "read"}}]},
                    ),
                    (
                        "/v1/messages",
                        {"model": "claude-sonnet-4-5", "stream": True, "system": "sys", "messages": [{"role": "user", "content": "hi"}], "tools": [{"name": "read"}]},
                    ),
                ]:
                    req = Request(
                        f"http://127.0.0.1:{port}{path}",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urlopen(req, timeout=5) as resp:
                        self.assertEqual(resp.status, 200)
                        _ = resp.read()
            finally:
                server.shutdown()
                server.server_close()

            self.assertEqual(len(state.records), 2)
            lines = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(lines), 2)
            self.assertEqual(lines[0]["protocol"], "openai-completions")
            self.assertEqual(lines[1]["protocol"], "anthropic-messages")
            self.assertGreater(lines[0]["prompt_tokens"], 0)

    def test_report_renders_proxy_and_native_telemetry_rows(self) -> None:
        entropy_row = run_bench.summarize_trace(
            [
                {"model": "claude-sonnet-4-5", "prompt_tokens": 920, "completion_tokens": 110, "cached_tokens": 0, "tool_count": 7, "tools_chars": 2100, "system_chars": 900, "latency_ms": 800},
                {"model": "claude-sonnet-4-5", "prompt_tokens": 1400, "completion_tokens": 180, "cached_tokens": 900, "tool_count": 7, "tools_chars": 2100, "system_chars": 900, "latency_ms": 600},
            ],
            harness="entropy",
            scenario="S1-cold-question",
            elapsed_s=1.4,
        )
        with tempfile.TemporaryDirectory() as tmp:
            imp = Path(tmp) / "antigravity.json"
            imp.write_text(
                json.dumps(
                    [
                        {
                            "harness": "antigravity",
                            "scenario": "S1-cold-question",
                            "model": "gemini-pro",
                            "source": "native telemetry",
                            "steps": 2,
                            "step0_prompt_tokens": 14200,
                            "peak_prompt_tokens": 16800,
                            "cumulative_prompt_tokens": 31000,
                            "elapsed_s": 2.9,
                        }
                    ]
                ),
                encoding="utf-8",
            )
            imported = run_bench.load_imported_telemetry(imp)

        md = run_bench.render_markdown_report([entropy_row, *imported])
        self.assertIn("| **entropy** |", md)
        self.assertIn("| **antigravity** |", md)
        self.assertIn("native telemetry", md)
        self.assertIn("920", md)
        self.assertIn("14,200", md)

    def test_s4_isolated_workspace_and_build_mode_commands(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ws = run_bench.prepare_s4_workspace(repo_root, tmp_path)
            ctx_copy = (ws / "crates" / "entropy" / "src" / "context.rs").read_text(encoding="utf-8")
            self.assertIn(".clamp(0.6, 10.0)", ctx_copy)
            self.assertIn("seeded bug: modified files not removed from read_set", ctx_copy)
            # Original repo checkout must remain untouched!
            ctx_orig = (repo_root / "crates" / "entropy" / "src" / "context.rs").read_text(encoding="utf-8")
            self.assertIn(".clamp(0.6, 1.6)", ctx_orig)

            # Build-mode commands switch from plan/read-only to writable tools.
            e_cmd, e_env = run_bench.build_harness_command(
                "entropy", "fix", "http://127.0.0.1:9999", "http://127.0.0.1:8787/v1",
                "gemma-4-12b-it", ws, "entropy", 25, temp_dir=tmp_path, writable=True,
                cargo_target_dir=tmp_path / "target",
            )
            self.assertNotIn("--plan", e_cmd)
            self.assertEqual(e_env["CARGO_TARGET_DIR"], str(tmp_path / "target"))

            pi_cmd, _ = run_bench.build_harness_command(
                "pi", "fix", "http://127.0.0.1:9999", "http://127.0.0.1:8787/v1",
                "gemma-4-12b-it", ws, "entropy", 25, temp_dir=tmp_path, writable=True,
                context_window=65536,
            )
            self.assertIn("read,bash,edit,write", pi_cmd)
            models_cfg = json.loads((tmp_path / "pi-agent" / "models.json").read_text(encoding="utf-8"))
            self.assertEqual(models_cfg["providers"]["bench"]["models"][0]["contextWindow"], 65536)

            oc_cmd, _ = run_bench.build_harness_command(
                "opencode", "fix", "http://127.0.0.1:9999", "http://127.0.0.1:8787/v1",
                "gemma-4-12b-it", ws, "entropy", 25, temp_dir=tmp_path, writable=True,
            )
            self.assertIn("build", oc_cmd)
            self.assertIn("--auto", oc_cmd)

            s4_row = run_bench.summarize_trace(
                [{"model": "gemma-4-12b-it", "prompt_tokens": 950, "completion_tokens": 120, "cached_tokens": 700, "tool_count": 7, "tools_chars": 2800, "system_chars": 950}],
                harness="entropy",
                scenario="S4-multi-turn-fix",
                verified=True,
                verify_note="pass",
                elapsed_s=12.5,
            )
            md = run_bench.render_markdown_report([s4_row])
            self.assertIn("| Verified |", md)
            self.assertIn("| PASS |", md)

    def test_s5_compaction_retention_verifier_and_cache_slot_telemetry(self) -> None:
        # 1. Proxy payload analysis records cache_prompt, id_slot, prompt_cache_key, and read dedup stubs.
        local_body = {
            "model": "qwen3.8-27b",
            "stream": True,
            "cache_prompt": True,
            "id_slot": 1,
            "messages": [
                {"role": "system", "content": "You are a sub-agent."},
                {
                    "role": "tool",
                    "content": "[src/lib.rs — lines 1–60 of 60 unchanged since earlier read in this session; refer to the earlier output above.]",
                },
            ],
            "tools": [],
        }
        meta = proxy.analyze_request_payload("openai-completions", local_body, 256)
        self.assertIs(meta["cache_prompt"], True)
        self.assertEqual(meta["id_slot"], 1)
        self.assertTrue(meta["has_dedup_stubs"])

        summary = run_bench.summarize_trace(
            [
                {"model": "qwen3.8-27b", "prompt_tokens": 900, "completion_tokens": 50, "cached_tokens": 0, "id_slot": 0, "has_dedup_stubs": False},
                {"model": "qwen3.8-27b", "prompt_tokens": 1200, "completion_tokens": 80, "cached_tokens": 800, "id_slot": 1, "has_dedup_stubs": True},
            ],
            harness="entropy",
            scenario="S5-compaction-retention",
        )
        self.assertEqual(summary["distinct_slots"], [0, 1])
        self.assertEqual(summary["subagent_steps"], 1)
        self.assertEqual(summary["dedup_stub_steps"], 1)

        # 2. S5 JSONL and plain-text verification checks all 5 exact constants.
        good_jsonl = json.dumps(
            {
                "type": "message",
                "message": {
                    "role": "assistant",
                    "content": (
                        "- `MAX_STEPS = 100`\n"
                        "- `MAX_SUBAGENT_STEPS = 12`\n"
                        "- `DEFAULT_STREAM_IDLE_TIMEOUT = 300` seconds\n"
                        "- `MAX_READ_LINES = 2,000`\n"
                        "- `LAZY_MCP_THRESHOLD = 5`\n"
                    ),
                },
            }
        )
        ok, note = run_bench.verify_s5_output("entropy", good_jsonl)
        self.assertTrue(ok, note)

        bad_text = "MAX_STEPS = 100\nMAX_SUBAGENT_STEPS = 99\n"
        ok2, note2 = run_bench.verify_s5_output("pi", bad_text)
        self.assertFalse(ok2)
        self.assertIn("MAX_SUBAGENT_STEPS", note2)
        self.assertIn("LAZY_MCP_THRESHOLD", note2)

        # 3. Ensure every file path referenced in the S5 prompt actually exists in the repo.
        repo_root = Path(__file__).resolve().parents[2]
        s5_prompt = run_bench.SCENARIOS["S5-compaction-retention"]["prompt"]
        for rel in (
            "crates/entropy/src/engine/mod.rs",
            "crates/entropy/src/subagent/mod.rs",
            "crates/entropy/src/wire/mod.rs",
            "crates/entropy/src/tools/workspace/mod.rs",
            "crates/entropy/src/mcp/mod.rs",
        ):
            self.assertIn(rel, s5_prompt)
            self.assertTrue((repo_root / rel).is_file(), f"missing S5 target file: {rel}")

    def test_stub_detection_checks_responses_output_and_multiblock_anthropic(self) -> None:
        resp_body = {
            "model": "gpt-5",
            "input": [
                {
                    "type": "function_call_output",
                    "call_id": "c1",
                    "output": "[Earlier tool output pruned to save context]",
                },
                {
                    "type": "function_call_output",
                    "call_id": "c2",
                    "output": "[src/lib.rs unchanged since earlier read in this session]",
                },
            ],
        }
        rmeta = proxy.analyze_request_payload("openai-responses", resp_body, 300)
        self.assertTrue(rmeta["has_pruned_stubs"])
        self.assertTrue(rmeta["has_dedup_stubs"])

        anth_body = {
            "model": "claude-sonnet-4-5",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "keep going"},
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "content": [
                                {"type": "text", "text": "header"},
                                {"type": "text", "text": "[Pruned tool output: read]"},
                            ],
                        },
                        {
                            "type": "tool_result",
                            "tool_use_id": "t2",
                            "content": "[Conversation summary of earlier turns]",
                        },
                    ],
                }
            ],
        }
        ameta = proxy.analyze_request_payload("anthropic-messages", anth_body, 400)
        self.assertTrue(ameta["has_pruned_stubs"])
        self.assertTrue(ameta["has_compaction"])

    def test_chunked_request_escaped_mock_model_and_gzip_sse_forwarding(self) -> None:
        # 1. Mock proxy escapes model_id containing quotes and accepts Transfer-Encoding: chunked.
        server, state, port = proxy.start_proxy_in_thread(
            upstream_url="http://127.0.0.1:1/v1",
            log_path=None,
            harness="entropy",
            scenario="S1-cold-question",
            port=0,
            mock=True,
        )
        try:
            body_bytes = json.dumps(
                {
                    "model": 'weird"model\\name',
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                }
            ).encode("utf-8")
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.putrequest("POST", "/v1/chat/completions")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Transfer-Encoding", "chunked")
            conn.endheaders()
            part1, part2 = body_bytes[:20], body_bytes[20:]
            conn.send(f"{len(part1):x}\r\n".encode() + part1 + b"\r\n")
            conn.send(f"{len(part2):x}\r\n".encode() + part2 + b"\r\n0\r\n\r\n")
            resp = conn.getresponse()
            raw_sse = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200)
            conn.close()
            # Every SSE data JSON line must be valid JSON with the escaped model id.
            parsed_models = []
            for line in raw_sse.splitlines():
                if line.startswith("data:") and "[DONE]" not in line:
                    obj = json.loads(line[5:].strip())
                    parsed_models.append(obj["model"])
            self.assertTrue(parsed_models)
            self.assertTrue(all(m == 'weird"model\\name' for m in parsed_models))
            self.assertEqual(len(state.records), 1)
            self.assertEqual(state.records[0]["model"], 'weird"model\\name')
        finally:
            server.shutdown()
            server.server_close()

        # 2. Upstream gzip-compressed SSE is decompressed incrementally and mid-stream error does not append 502.
        sse_plain = (
            b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
            b'data: {"choices":[],"usage":{"prompt_tokens":42,"completion_tokens":5,"total_tokens":47}}\n\n'
            b"data: [DONE]\n\n"
        )
        gz_payload = gzip.compress(sse_plain)

        class UpstreamHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or 0)
                _ = self.rfile.read(n)
                if self.path.endswith("/fail-mid-stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Encoding", "gzip")
                    self.end_headers()
                    # Send corrupt gzip bytes after 200 headers to trigger decompression error mid-stream.
                    self.wfile.write(b"\x1f\x8b\x08\x00not-valid-gzip")
                    self.wfile.flush()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Content-Length", str(len(gz_payload)))
                self.end_headers()
                self.wfile.write(gz_payload)
                self.wfile.flush()

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), UpstreamHandler)
        up_port = upstream.server_address[1]
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        p_server, p_state, p_port = proxy.start_proxy_in_thread(
            upstream_url=f"http://127.0.0.1:{up_port}",
            log_path=None,
            harness="entropy",
            scenario="S1-cold-question",
            port=0,
            mock=False,
        )
        try:
            req = Request(
                f"http://127.0.0.1:{p_port}/v1/chat/completions",
                data=json.dumps({"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIsNone(resp.getheader("Content-Encoding"))
                got = resp.read()
            self.assertEqual(got, sse_plain)
            self.assertEqual(p_state.records[0]["prompt_tokens"], 42)

            # Mid-stream decompression failure after 200 headers must NOT inject a second HTTP/1.1 502 response.
            conn = http.client.HTTPConnection("127.0.0.1", p_port, timeout=5)
            conn.request(
                "POST",
                "/v1/chat/completions/fail-mid-stream",
                body=json.dumps({"model": "m", "stream": True, "messages": []}).encode(),
                headers={"Content-Type": "application/json"},
            )
            resp2 = conn.getresponse()
            body2 = resp2.read()
            conn.close()
            self.assertEqual(resp2.status, 200)
            self.assertNotIn(b"HTTP/1.1 502", body2)
        finally:
            p_server.shutdown()
            p_server.server_close()
            upstream.shutdown()
            upstream.server_close()

    def test_openai_api_key_forwarded_for_entropy_and_pi(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            env_patch = {"OPENAI_API_KEY": "sk-openai-test"}
            with patch.dict(os.environ, env_patch, clear=False):
                os.environ.pop("ENTROPY_API_KEY", None)
                _, e_env = run_bench.build_harness_command(
                    "entropy",
                    "hi",
                    "http://127.0.0.1:9999",
                    "https://api.openai.com/v1",
                    "gpt-5",
                    tmp_path,
                    "entropy",
                    10,
                    temp_dir=tmp_path,
                )
                self.assertEqual(e_env.get("ENTROPY_API_KEY"), "sk-openai-test")

                _, _ = run_bench.build_harness_command(
                    "pi",
                    "hi",
                    "http://127.0.0.1:9999",
                    "https://api.openai.com/v1",
                    "gpt-5",
                    tmp_path,
                    "entropy",
                    10,
                    temp_dir=tmp_path,
                )
                models_cfg = json.loads((tmp_path / "pi-agent" / "models.json").read_text(encoding="utf-8"))
                self.assertEqual(models_cfg["providers"]["bench"]["apiKey"], "$OPENAI_API_KEY")

    def test_read_chunked_body_handles_extensions_and_trailers(self) -> None:
        raw = b"5;ext=1\r\nhello\r\n6\r\n world\r\n0\r\nX-Trailer: ok\r\n\r\n"
        self.assertEqual(proxy._read_chunked_body(io.BytesIO(raw)), b"hello world")
        with self.assertRaises(ValueError):
            proxy._read_chunked_body(io.BytesIO(b"-1\r\n"))

    def test_s5_expected_facts_match_rust_sources(self) -> None:
        import re

        repo_root = Path(__file__).resolve().parents[2]
        sources = {
            "MAX_STEPS": "crates/entropy/src/engine/mod.rs",
            "MAX_SUBAGENT_STEPS": "crates/entropy/src/subagent/mod.rs",
            "DEFAULT_STREAM_IDLE_TIMEOUT": "crates/entropy/src/wire/mod.rs",
            "MAX_READ_LINES": "crates/entropy/src/tools/workspace/mod.rs",
            "LAZY_MCP_THRESHOLD": "crates/entropy/src/mcp/mod.rs",
        }
        for sym, pat in run_bench.S5_EXPECTED_FACTS:
            text = (repo_root / sources[sym]).read_text(encoding="utf-8")
            decl = next(
                (line for line in text.splitlines() if f"const {sym}" in line),
                "",
            )
            self.assertTrue(decl, f"missing declaration for {sym}")
            self.assertRegex(decl, pat, f"S5_EXPECTED_FACTS drifted for {sym}: {decl}")

    def test_verify_s4_workspace_handles_timeout_expired(self) -> None:
        import subprocess
        from unittest.mock import patch

        with patch.object(
            run_bench.subprocess,
            "run",
            side_effect=subprocess.TimeoutExpired(cmd="cargo", timeout=180),
        ):
            ok, msg = run_bench.verify_s4_workspace(Path("."), Path("."))
            self.assertFalse(ok)
            self.assertIn("timed out", msg)

    def test_proxy_handles_non_utf8_post_deflate_empty_gzip_bad_length_and_upstream_reset(self) -> None:
        import http.client
        import socket
        import struct
        import threading
        import zlib
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        received_bodies: list[bytes] = []

        class Upstream(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or 0)
                received_bodies.append(self.rfile.read(n))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", "11")
                self.end_headers()
                self.wfile.write(b'{"ok":true}')

            def do_GET(self) -> None:
                if self.path == "/deflate":
                    payload = zlib.compress(b"hello-deflate")
                    self.send_response(200)
                    self.send_header("Content-Encoding", "deflate")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                elif self.path == "/empty-gzip":
                    self.send_response(204)
                    self.send_header("Content-Encoding", "gzip")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                else:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        up_port = upstream.server_address[1]
        up_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        up_thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                trace = Path(tmp) / "trace.jsonl"
                server, _state, port = proxy.start_proxy_in_thread(
                    f"http://127.0.0.1:{up_port}", trace, mock=False
                )
                try:
                    # 1. Non-UTF-8 POST body forwards cleanly without crashing handler.
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    raw_bin = b"\x1f\x8b\x08\x00\xff\xfe"
                    conn.request("POST", "/v1/chat/completions", body=raw_bin, headers={"Content-Length": str(len(raw_bin))})
                    r = conn.getresponse()
                    self.assertEqual(r.status, 200)
                    r.read()
                    self.assertEqual(received_bodies[-1], raw_bin)

                    # 2. Non-gzip Content-Encoding (`deflate`) is preserved intact.
                    conn.request("GET", "/deflate")
                    r = conn.getresponse()
                    self.assertEqual(r.status, 200)
                    self.assertEqual(r.getheader("Content-Encoding"), "deflate")
                    self.assertEqual(zlib.decompress(r.read()), b"hello-deflate")

                    # 3. Empty 204 response with Content-Encoding: gzip succeeds without 502.
                    conn.request("GET", "/empty-gzip")
                    r = conn.getresponse()
                    self.assertEqual(r.status, 204)
                    self.assertEqual(r.read(), b"")
                    conn.close()

                    # 4. Malformed Content-Length returns 400 Bad Request cleanly.
                    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
                        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: abc\r\n\r\n")
                        head = s.recv(1024)
                    self.assertIn(b"400", head)
                finally:
                    server.shutdown()
                    server.server_close()

            # 5. Upstream TCP RST before headers returns HTTP 502 (not silent drop).
            rst_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            rst_sock.bind(("127.0.0.1", 0))
            rst_sock.listen(1)
            rst_port = rst_sock.getsockname()[1]

            def accept_and_reset() -> None:
                c = None
                try:
                    c, _ = rst_sock.accept()
                    linger_fmt = "HH" if sys.platform == "win32" else "ii"
                    c.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack(linger_fmt, 1, 0))
                except OSError:
                    pass
                finally:
                    if c is not None:
                        c.close()

            t = threading.Thread(target=accept_and_reset, daemon=True)
            t.start()
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    trace = Path(tmp) / "trace_rst.jsonl"
                    server, _state, port = proxy.start_proxy_in_thread(
                        f"http://127.0.0.1:{rst_port}", trace, mock=False
                    )
                    try:
                        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                        conn.request("POST", "/v1/chat/completions", body=b"{}", headers={"Content-Length": "2"})
                        r = conn.getresponse()
                        self.assertEqual(r.status, 502)
                        r.read()
                        conn.close()
                    finally:
                        server.shutdown()
                        server.server_close()
            finally:
                rst_sock.close()
        finally:
            upstream.shutdown()
            upstream.server_close()

    def test_join_upstream_path_avoids_duplicating_prefixed_v1(self) -> None:
        self.assertEqual(
            proxy._join_upstream_path("/api/v1", "/v1/chat/completions"),
            "/api/v1/chat/completions",
        )
        self.assertEqual(
            proxy._join_upstream_path("/api/v1/", "/v1/models"),
            "/api/v1/models",
        )
        self.assertEqual(
            proxy._join_upstream_path("/proxy/v1", "/v1?foo=bar"),
            "/proxy/v1?foo=bar",
        )
        self.assertEqual(
            proxy._join_upstream_path("/v1", "/v1/chat/completions"),
            "/v1/chat/completions",
        )
        self.assertEqual(
            proxy._join_upstream_path("/api/v1", "/api/v1/models"),
            "/api/v1/models",
        )
        self.assertEqual(
            proxy._join_upstream_path("/api/v2", "/v1/models"),
            "/api/v2/v1/models",
        )

    def test_multi_trial_aggregation_blended_score_and_baseline_comparison(self) -> None:
        base_rows = [
            {
                "harness": "entropy",
                "scenario": "S4-multi-turn-fix",
                "model": "qwen3.8-27b",
                "source": "proxy",
                "steps": 8,
                "step0_prompt_tokens": 1300,
                "peak_prompt_tokens": 25000,
                "cumulative_prompt_tokens": 120000,
                "cumulative_completion_tokens": 4000,
                "cache_hit_pct": 80.0,
                "tool_count": 7,
                "tools_chars": 2100,
                "verified": True,
                "verify_note": "pass",
                "exit_code": 0,
                "elapsed_s": 120.0,
                "trial": 1,
            },
            {
                "harness": "entropy",
                "scenario": "S4-multi-turn-fix",
                "model": "qwen3.8-27b",
                "source": "proxy",
                "steps": 2,
                "step0_prompt_tokens": 1300,
                "peak_prompt_tokens": 9000,
                "cumulative_prompt_tokens": 18000,
                "cumulative_completion_tokens": 500,
                "cache_hit_pct": 20.0,
                "tool_count": 7,
                "tools_chars": 2100,
                "verified": False,
                "verify_note": "timeout (480s)",
                "exit_code": 124,
                "elapsed_s": 480.0,
                "trial": 2,
            },
            {
                "harness": "entropy",
                "scenario": "S4-multi-turn-fix",
                "model": "qwen3.8-27b",
                "source": "proxy",
                "steps": 7,
                "step0_prompt_tokens": 1300,
                "peak_prompt_tokens": 22000,
                "cumulative_prompt_tokens": 102000,
                "cumulative_completion_tokens": 3500,
                "cache_hit_pct": 78.0,
                "tool_count": 7,
                "tools_chars": 2100,
                "verified": True,
                "verify_note": "pass",
                "exit_code": 0,
                "elapsed_s": 100.0,
                "trial": 3,
            },
        ]

        agg = run_bench.aggregate_trials(base_rows, token_cost_weight=0.005)
        self.assertEqual(len(agg), 1)
        item = agg[0]
        self.assertEqual(item["trials"], 3)
        self.assertEqual(item["passed"], 2)
        self.assertAlmostEqual(item["pass_rate"], 2 / 3, places=4)
        self.assertEqual(item["catastrophic_failures"], 1)
        self.assertEqual(item["min_cumulative_prompt_tokens"], 18000)
        self.assertEqual(item["max_cumulative_prompt_tokens"], 120000)

        # Challenger eliminates the timeout collapse -> 3/3 pass -> PROMOTE.
        challenger_rows = [dict(r) for r in base_rows]
        challenger_rows[1]["verified"] = True
        challenger_rows[1]["exit_code"] = 0
        challenger_rows[1]["elapsed_s"] = 110.0

        cmp = run_bench.compare_against_baseline(
            challenger_rows, base_rows, token_cost_weight=0.005, min_delta=0.01
        )
        self.assertEqual(cmp["verdict"], "promote")
        self.assertGreater(cmp["blended_delta"], 0.3)

        # Identical rows recomputed under a different cost weight must stay NOISE (delta == 0),
        # preventing stale-weight promotion bugs.
        cmp_same = run_bench.compare_against_baseline(
            base_rows, base_rows, token_cost_weight=0.02, min_delta=0.01
        )
        self.assertEqual(cmp_same["blended_delta"], 0.0)
        self.assertEqual(cmp_same["verdict"], "noise")

        md = run_bench.render_markdown_report(
            challenger_rows, token_cost_weight=0.005, baseline_comparison=cmp
        )
        self.assertIn("## Multi-Trial Summary (Min / Avg / Max & Blended Score)", md)
        self.assertIn("3/3 (100%)", md)
        self.assertIn("## Baseline Comparison (Recomputed Under Identical Weights)", md)
        self.assertIn("**PROMOTE**", md)

    def test_build_omp_harness_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cmd, env = run_bench.build_harness_command(
                harness="omp",
                prompt="Fix bug",
                proxy_url="http://127.0.0.1:9999",
                upstream="http://127.0.0.1:8080/v1",
                model="qwen4-35b-a3b",
                repo=tmp_path,
                entropy_bin="entropy",
                max_steps=25,
                temp_dir=tmp_path,
                writable=True,
                context_window=65536,
            )
            self.assertIn("--no-session", cmd)
            self.assertIn("read,edit,write,bash,grep,glob", cmd)
            self.assertIn("bench/qwen4-35b-a3b", cmd)
            agent_dir = Path(env["PI_CODING_AGENT_DIR"])
            models_cfg = json.loads((agent_dir / "models.json").read_text(encoding="utf-8"))
            bench = models_cfg["providers"]["bench"]
            self.assertEqual(bench["baseUrl"], "http://127.0.0.1:9999/v1")
            self.assertEqual(bench["models"][0]["contextWindow"], 65536)

    def test_build_vibe_harness_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cmd, env = run_bench.build_harness_command(
                harness="vibe",
                prompt="Fix bug",
                proxy_url="http://127.0.0.1:9999",
                upstream="http://127.0.0.1:8080/v1",
                model="qwen4-35b-a3b",
                repo=tmp_path,
                entropy_bin="entropy",
                max_steps=25,
                temp_dir=tmp_path,
                writable=True,
                context_window=65536,
            )
            self.assertIn("--trust", cmd)
            self.assertIn("auto-approve", cmd)
            self.assertIn("qwen4-35b-a3b", cmd)
            self.assertIn("-p", cmd)
            vibe_home = Path(env["VIBE_HOME"])
            cfg = (vibe_home / "config.toml").read_text(encoding="utf-8")
            self.assertIn('api_base = "http://127.0.0.1:9999/v1"', cfg)
            self.assertIn("max_context_length = 65536", cfg)
            self.assertNotIn("[tools.edit]", cfg)
            self.assertEqual(env["BENCH_API_KEY"], "bench-proxy")

            ro_tmp = tmp_path / "ro"
            ro_tmp.mkdir()
            _, ro_env = run_bench.build_harness_command(
                harness="vibe",
                prompt="Explain code",
                proxy_url="http://127.0.0.1:9999",
                upstream="http://127.0.0.1:8080/v1",
                model="qwen4-35b-a3b",
                repo=tmp_path,
                entropy_bin="entropy",
                max_steps=25,
                temp_dir=ro_tmp,
                writable=False,
            )
            ro_cfg = (Path(ro_env["VIBE_HOME"]) / "config.toml").read_text(encoding="utf-8")
            self.assertIn("[tools.edit]", ro_cfg)
            self.assertIn("[tools.write_file]", ro_cfg)

    def test_summarize_trace_skips_zero_tool_warmup_probes_and_baseline_filters_scenarios(self) -> None:
        records = [
            {"model": "qwen4-35b-a3b", "prompt_tokens": 39, "completion_tokens": 12, "cached_tokens": 0, "tool_count": 0, "tools_chars": 0, "system_chars": 0, "latency_ms": 120},
            {"model": "qwen4-35b-a3b", "prompt_tokens": 3640, "completion_tokens": 90, "cached_tokens": 0, "tool_count": 3, "tools_chars": 3298, "system_chars": 9811, "latency_ms": 900},
            {"model": "qwen4-35b-a3b", "prompt_tokens": 9200, "completion_tokens": 140, "cached_tokens": 3600, "tool_count": 3, "tools_chars": 3298, "system_chars": 9811, "latency_ms": 1100},
        ]
        summary = run_bench.summarize_trace(records, harness="omp", scenario="S1-cold-question")
        self.assertEqual(summary["step0_prompt_tokens"], 3640)
        self.assertEqual(summary["tool_count"], 3)
        self.assertEqual(summary["tools_chars"], 3298)
        self.assertEqual(summary["system_chars"], 9811)
        self.assertEqual(summary["cumulative_prompt_tokens"], 39 + 3640 + 9200)

        # Subset baseline comparison compares S4 against S4 only, ignoring S1 baseline rows.
        base_rows = [
            {"harness": "entropy", "scenario": "S1-cold-question", "steps": 3, "exit_code": 0, "cumulative_prompt_tokens": 10000, "cumulative_completion_tokens": 200},
            {"harness": "entropy", "scenario": "S4-multi-turn-fix", "steps": 8, "exit_code": 0, "verified": False, "cumulative_prompt_tokens": 100000, "cumulative_completion_tokens": 2000},
        ]
        chal_rows = [
            {"harness": "entropy", "scenario": "S4-multi-turn-fix", "steps": 7, "exit_code": 0, "verified": True, "cumulative_prompt_tokens": 90000, "cumulative_completion_tokens": 1500},
        ]
        cmp = run_bench.compare_against_baseline(chal_rows, base_rows)
        self.assertEqual(cmp["baseline"]["trials"], 1)
        self.assertEqual(cmp["baseline"]["passed"], 0)
        self.assertEqual(cmp["challenger"]["passed"], 1)
        self.assertEqual(cmp["verdict"], "promote")

    def test_s6_lsp_refactor_workspace_commands_and_verifier(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ws = run_bench.prepare_s6_workspace(tmp_path)
            target = tmp_path / "s6-target"

            # Unmodified workspace compiles & passes cargo test, but fails S6 semantic verification.
            ok_before, note_before = run_bench.verify_s6_workspace(ws, target)
            self.assertFalse(ok_before, note_before)
            self.assertIn("SlotEntry", note_before)

            # LSP commands include `--trust-workspace` for entropy and `lsp` tool for omp.
            ent_cmd, _ = run_bench.build_harness_command(
                harness="entropy",
                prompt="Refactor",
                proxy_url="http://127.0.0.1:9999",
                upstream="http://127.0.0.1:8080/v1",
                model="qwen4-35b-a3b",
                repo=ws,
                entropy_bin="entropy",
                max_steps=25,
                temp_dir=tmp_path,
                writable=True,
                enable_lsp=True,
            )
            self.assertIn("--trust-workspace", ent_cmd)
            omp_cmd, _ = run_bench.build_harness_command(
                harness="omp",
                prompt="Refactor",
                proxy_url="http://127.0.0.1:9999",
                upstream="http://127.0.0.1:8080/v1",
                model="qwen4-35b-a3b",
                repo=ws,
                entropy_bin="entropy",
                max_steps=25,
                temp_dir=tmp_path,
                writable=True,
                enable_lsp=True,
            )
            self.assertNotIn("--no-lsp", omp_cmd)
            self.assertNotIn("--no-tools", omp_cmd)
            self.assertIn("read,edit,write,bash,grep,glob,lsp", omp_cmd)

            # Applying the exact semantic refactor (preserving LegacyPolicy & BUDGET_METRIC_NAME) passes.
            for rs_file in (ws / "src").glob("*.rs"):
                text = rs_file.read_text(encoding="utf-8")
                text = text.replace("SlotEntry", "CacheSlot")
                if rs_file.name == "budget.rs":
                    text = text.replace("pub fn compute_budget(&self, used: u64) -> u64 {\n        self.limit", "pub fn calculate_allowance(&self, used: u64) -> u64 {\n        self.limit", 1)
                else:
                    text = text.replace("budget.compute_budget(", "budget.calculate_allowance(")
                rs_file.write_text(text, encoding="utf-8")

            ok_after, note_after = run_bench.verify_s6_workspace(ws, target)
            self.assertTrue(ok_after, note_after)

    def test_summarize_trace_prefers_tool_bearing_step0_over_title_gen_call(self) -> None:
        records = [
            # e.g. opencode title generation call: system_chars > 0, tool_count == 0
            {"model": "qwen4-35b-a3b", "prompt_tokens": 580, "completion_tokens": 18, "cached_tokens": 0, "tool_count": 0, "tools_chars": 0, "system_chars": 1600, "latency_ms": 200},
            {"model": "qwen4-35b-a3b", "prompt_tokens": 5800, "completion_tokens": 90, "cached_tokens": 0, "tool_count": 12, "tools_chars": 21000, "system_chars": 7200, "latency_ms": 900},
            {"model": "qwen4-35b-a3b", "prompt_tokens": 8200, "completion_tokens": 110, "cached_tokens": 5700, "tool_count": 12, "tools_chars": 21000, "system_chars": 7200, "latency_ms": 800},
        ]
        summary = run_bench.summarize_trace(records, harness="opencode", scenario="S1-cold-question")
        self.assertEqual(summary["step0_prompt_tokens"], 5800)
        self.assertEqual(summary["tool_count"], 12)
        self.assertEqual(summary["cumulative_prompt_tokens"], 580 + 5800 + 8200)

    def test_capability_suite_selection_preparation_and_unmodified_graders(self) -> None:
        self.assertEqual(run_bench.select_suite_scenarios("core"), run_bench.CORE_SCENARIOS)
        cap_with_swift = None
        with patch.object(run_bench.shutil, "which", return_value="/usr/bin/swift"):
            cap_with_swift = run_bench.select_suite_scenarios("capability")
        self.assertIn("C5-swift-swiftui", cap_with_swift)
        self.assertEqual(len(cap_with_swift), 11)

        with patch.object(run_bench.shutil, "which", return_value=None):
            cap_no_swift = run_bench.select_suite_scenarios("capability")
        self.assertNotIn("C5-swift-swiftui", cap_no_swift)
        self.assertEqual(
            cap_no_swift,
            [
                "C1-rust-bug-hunt",
                "C2-python-dag-feature",
                "C3-ts-api-refactor",
                "C4-rust-wal-compaction",
                "C6-python-sqlite-migrations",
                "C7-ts-async-rate-limiter",
                "C8-c-ringbuf-protocol",
                "C9-rust-expr-interpreter",
                "C10-python-http-router",
                "C11-ts-crdt-merge",
            ],
        )
        self.assertEqual(
            run_bench.select_suite_scenarios("core", "C2-python-dag-feature,C3-ts-api-refactor"),
            ["C2-python-dag-feature", "C3-ts-api-refactor"],
        )

        # Every capability scenario prepares cleanly and fails its hidden grader unmodified
        # (except C5 which skips cleanly when swift is not installed).
        for scen in (
            "C1-rust-bug-hunt",
            "C2-python-dag-feature",
            "C3-ts-api-refactor",
            "C4-rust-wal-compaction",
            "C5-swift-swiftui",
            "C6-python-sqlite-migrations",
            "C7-ts-async-rate-limiter",
            "C8-c-ringbuf-protocol",
            "C9-rust-expr-interpreter",
            "C10-python-http-router",
            "C11-ts-crdt-merge",
        ):
            self.assertTrue(run_bench.is_capability_scenario(scen))
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                ws = run_bench.prepare_capability_workspace(scen, tmp_path)
                self.assertTrue(ws.is_dir())
                ok, note = run_bench.verify_capability_workspace(scen, ws, tmp_path / "target")
                if scen == "C5-swift-swiftui" and run_bench.shutil.which("swift") is None:
                    self.assertIsNone(ok)
                    self.assertTrue(note.startswith("skipped"), note)
                else:
                    self.assertIs(ok, False, f"{scen} should fail unmodified: {note}")

        # Report renders SKIP cleanly for skipped capability rows.
        skip_row = run_bench.summarize_trace(
            [{"model": "qwen4-35b-a3b", "prompt_tokens": 1200, "completion_tokens": 40, "tool_count": 5, "tools_chars": 2000, "system_chars": 800}],
            harness="entropy",
            scenario="C5-swift-swiftui",
            verified=None,
            verify_note="skipped (swift toolchain not installed on this host)",
            elapsed_s=1.0,
        )
        md = run_bench.render_markdown_report([skip_row])
        self.assertIn("SKIP (swift toolchain not installed on this host)", md)

    def test_min_avg_max_aggregation_and_range_whisker_charts(self) -> None:
        rows = []
        for trial_idx, (el, cache_n, prompt_n) in enumerate(
            [(10.0, 8000, 10000), (14.0, 8500, 10000), (18.0, 9000, 10000)],
            start=1,
        ):
            rows.append(
                run_bench.summarize_trace(
                    [
                        {
                            "model": "qwen4-35b-a3b",
                            "prompt_tokens": prompt_n,
                            "completion_tokens": 200,
                            "cached_tokens": cache_n,
                            "tool_count": 7,
                            "tools_chars": 2400,
                            "system_chars": 900,
                        }
                    ],
                    harness="entropy",
                    scenario="C4-rust-wal-compaction",
                    verified=True,
                    elapsed_s=el,
                    trial=trial_idx,
                )
            )

        agg = run_bench.aggregate_trials(rows)
        self.assertEqual(len(agg), 1)
        a = agg[0]
        self.assertEqual(a["min_elapsed_s"], 10.0)
        self.assertEqual(a["mean_elapsed_s"], 14.0)
        self.assertEqual(a["max_elapsed_s"], 18.0)
        self.assertEqual(a["min_cache_hit_pct"], 80.0)
        self.assertEqual(a["mean_cache_hit_pct"], 85.0)
        self.assertEqual(a["max_cache_hit_pct"], 90.0)
        self.assertEqual(a["min_peak_prompt_tokens"], 10000)
        self.assertEqual(a["mean_peak_prompt_tokens"], 10000.0)
        self.assertEqual(a["max_peak_prompt_tokens"], 10000)

        h_agg = run_bench.aggregate_by_harness(rows)
        self.assertEqual(len(h_agg), 1)
        self.assertEqual(h_agg[0]["min_cache_hit_pct"], 80.0)
        self.assertEqual(h_agg[0]["mean_cache_hit_pct"], 85.0)
        self.assertEqual(h_agg[0]["max_cache_hit_pct"], 90.0)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            md = run_bench.write_report_artifacts(out_dir, rows)
            self.assertIn("Min / Avg / Max", md)
            self.assertIn("80.0% / **85.0%** / 90.0%", md)
            self.assertIn("10.0s / **14.0s** / 18.0s", md)
            self.assertIn("Visual Range Charts", md)
            svg = (out_dir / "REPORT.svg").read_text(encoding="utf-8")
            self.assertIn("<svg", svg)
            self.assertIn('class="minmax-whisker"', svg)
            self.assertIn("85.0% (80.0%–90.0%)", svg)
            html_doc = (out_dir / "REPORT.html").read_text(encoding="utf-8")
            self.assertIn("<!DOCTYPE html>", html_doc)
            self.assertIn("Per-Scenario Min / Avg / Max Table", html_doc)

    def test_skipped_rows_markdown_escaping_s6_extra_tests_and_ts_configs(self) -> None:
        import charts

        # 1. Skipped capability rows must not count as passed in row_passed or compute_blended_score.
        skip_row = run_bench.summarize_trace(
            [{"model": "m", "prompt_tokens": 500, "completion_tokens": 50, "tool_count": 1, "tools_chars": 100, "system_chars": 100}],
            harness="entropy",
            scenario="C5-swift-swiftui",
            verified=None,
            verify_note="skipped (swift toolchain not installed on this host)",
            elapsed_s=1.0,
        )
        fail_row = run_bench.summarize_trace(
            [{"model": "m", "prompt_tokens": 500, "completion_tokens": 50, "tool_count": 1, "tools_chars": 100, "system_chars": 100}],
            harness="entropy",
            scenario="C1-rust-bug-hunt",
            verified=False,
            verify_note="failed: line1 | line2\nline3",
            elapsed_s=2.0,
        )
        self.assertTrue(run_bench.row_is_skipped(skip_row))
        self.assertFalse(run_bench.row_passed(skip_row))
        skip_only = run_bench.compute_blended_score([skip_row])
        self.assertEqual(skip_only["trials"], 0)
        self.assertEqual(skip_only["passed"], 0)
        mixed = run_bench.compute_blended_score([skip_row, fail_row])
        self.assertEqual(mixed["trials"], 1)
        self.assertEqual(mixed["passed"], 0)

        # 2. Markdown report escapes pipes/newlines in verify_note and formats multi-line prompts cleanly.
        md = run_bench.render_markdown_report([fail_row])
        table_lines = [line for line in md.splitlines() if line.startswith("| **entropy**")]
        self.assertEqual(len(table_lines), 1)
        self.assertIn(r"line1 \| line2 line3", table_lines[0])
        self.assertNotIn("`This Rust crate", md)
        self.assertIn("> **Prompt:**", md)

        # 3. HTML pass class requires exact 100% pass (999/1000 must be warn, not pass).
        html_doc = charts.render_html_report(
            [
                {
                    "scenario": "C1-rust-bug-hunt",
                    "harness": "entropy",
                    "model": "m",
                    "passed": 999,
                    "trials": 1000,
                    "pass_rate": 0.999,
                    "min_cache_hit_pct": None,
                    "mean_cache_hit_pct": None,
                    "max_cache_hit_pct": None,
                    "min_elapsed_s": 1.0,
                    "mean_elapsed_s": 1.0,
                    "max_elapsed_s": 1.0,
                    "min_peak_prompt_tokens": 100,
                    "mean_peak_prompt_tokens": 100.0,
                    "max_peak_prompt_tokens": 100,
                    "min_cumulative_prompt_tokens": 100,
                    "mean_cumulative_prompt_tokens": 100.0,
                    "max_cumulative_prompt_tokens": 100,
                    "blended_score": 0.998,
                }
            ],
            [],
            "<svg/>",
        )
        self.assertIn('<td class="warn">999/1000', html_doc)

        # 4. TS capability workspaces scope tsconfig.json include to src/**/*.ts so tsc --noEmit works without @types/node.
        for scen in ("C3-ts-api-refactor", "C7-ts-async-rate-limiter", "C11-ts-crdt-merge"):
            with tempfile.TemporaryDirectory() as tmp:
                ws = run_bench.prepare_capability_workspace(scen, Path(tmp))
                cfg = json.loads((ws / "tsconfig.json").read_text(encoding="utf-8"))
                self.assertEqual(cfg["include"], ["src/**/*.ts"])

        # 5. verify_s6_workspace accepts valid refactors even when extra unit tests are added.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ws = run_bench.prepare_s6_workspace(tmp_path)
            for p in (ws / "src").glob("*.rs"):
                text = p.read_text(encoding="utf-8")
                text = text.replace("SlotEntry", "CacheSlot")
                if p.name == "budget.rs":
                    text = text.replace("pub fn compute_budget(&self, used: u64)", "pub fn calculate_allowance(&self, used: u64)", 1)
                elif p.name == "lib.rs":
                    text = text.replace("budget.compute_budget(", "budget.calculate_allowance(")
                    text = text.replace(
                        "    }\n}",
                        "    }\n\n    #[test]\n    fn extra_regression_test() {\n        assert_eq!(TokenBudget::new(10, 2).calculate_allowance(3), 5);\n    }\n}",
                    )
                else:
                    text = text.replace("budget.compute_budget(", "budget.calculate_allowance(")
                p.write_text(text, encoding="utf-8")
            ok, note = run_bench.verify_s6_workspace(ws, tmp_path / "s6-target")
            self.assertTrue(ok, note)

    def test_long_context_suite_selection_sizes_and_unmodified_graders(self) -> None:
        long_scens = run_bench.select_suite_scenarios("long")
        self.assertEqual(long_scens, ["L1-256k-ledger-audit", "L2-1m-monorepo-migration"])
        all_scens = run_bench.select_suite_scenarios("all")
        for s in long_scens:
            self.assertIn(s, all_scens)

        for scen, min_bytes, expected_ctx in (
            ("L1-256k-ledger-audit", 300_000, 262144),
            ("L2-1m-monorepo-migration", 1_000_000, 1048576),
        ):
            self.assertEqual(run_bench.SCENARIOS[scen]["context_window_override"], expected_ctx)
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                ws = run_bench.prepare_long_context_workspace(scen, tmp_path)
                total_bytes = sum(p.stat().st_size for p in ws.rglob("*") if p.is_file())
                self.assertGreaterEqual(
                    total_bytes,
                    min_bytes,
                    f"{scen} corpus too small: {total_bytes} bytes < {min_bytes}",
                )
                ok, note = run_bench.verify_long_context_workspace(scen, ws, tmp_path / "target")
                self.assertFalse(ok, f"{scen} should fail unmodified: {note}")

    def test_anthropic_message_delta_updates_input_and_cache_tokens_without_clobbering(self) -> None:
        # 1. message_delta updates cache_read while sending null input_tokens and omitting cache_creation ->
        #    preserves base_input_tokens (100) and cache_write_tokens (200).
        sse_partial = (
            b'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":100,"cache_read_input_tokens":900,"cache_creation_input_tokens":200}}}\n\n'
            b'event: message_delta\ndata: {"type":"message_delta","usage":{"input_tokens":null,"cache_read_input_tokens":950,"output_tokens":45}}\n\n'
        )
        u1 = proxy.extract_usage_from_sse("anthropic-messages", sse_partial)
        self.assertEqual(u1["prompt_tokens"], 1250)
        self.assertEqual(u1["cached_tokens"], 950)
        self.assertEqual(u1["cache_write_tokens"], 200)
        self.assertEqual(u1["completion_tokens"], 45)
        self.assertEqual(u1["total_tokens"], 1295)

        # 2. message_start reports 0 input tokens, real counts arrive in message_delta.
        sse_late = (
            b'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":0,"output_tokens":0}}}\n\n'
            b'event: message_delta\ndata: {"type":"message_delta","usage":{"input_tokens":300,"cache_read_input_tokens":700,"cache_creation_input_tokens":50,"output_tokens":30}}\n\n'
        )
        u2 = proxy.extract_usage_from_sse("anthropic-messages", sse_late)
        self.assertEqual(u2["prompt_tokens"], 1050)
        self.assertEqual(u2["cached_tokens"], 700)
        self.assertEqual(u2["cache_write_tokens"], 50)
        self.assertEqual(u2["completion_tokens"], 30)

        # 3. All-zero message_delta input fields must not clobber earlier message_start totals.
        sse_zero = (
            b'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":100,"cache_read_input_tokens":900,"cache_creation_input_tokens":200}}}\n\n'
            b'event: message_delta\ndata: {"type":"message_delta","usage":{"input_tokens":0,"cache_read_input_tokens":0,"cache_creation_input_tokens":0,"output_tokens":22}}\n\n'
        )
        u3 = proxy.extract_usage_from_sse("anthropic-messages", sse_zero)
        self.assertEqual(u3["prompt_tokens"], 1200)
        self.assertEqual(u3["cached_tokens"], 900)
        self.assertEqual(u3["cache_write_tokens"], 200)
        self.assertEqual(u3["completion_tokens"], 22)

    def test_aggregate_trials_and_by_harness_exclude_skipped_rows_and_handle_all_skipped(self) -> None:
        scorable_row = run_bench.summarize_trace(
            [
                {
                    "model": "m",
                    "prompt_tokens": 1000,
                    "completion_tokens": 100,
                    "cached_tokens": 500,
                    "tool_count": 2,
                    "tools_chars": 200,
                    "system_chars": 100,
                }
            ],
            harness="entropy",
            scenario="C1-rust-bug-hunt",
            verified=True,
            elapsed_s=5.0,
            trial=1,
        )
        skipped_same_scen = run_bench.summarize_trace(
            [
                {
                    "model": "m",
                    "prompt_tokens": 99999,
                    "completion_tokens": 500,
                    "cached_tokens": 0,
                    "tool_count": 2,
                    "tools_chars": 200,
                    "system_chars": 100,
                }
            ],
            harness="entropy",
            scenario="C1-rust-bug-hunt",
            verified=None,
            verify_note="skipped (toolchain missing)",
            elapsed_s=999.0,
            trial=2,
        )
        skipped_other_scen = run_bench.summarize_trace(
            [
                {
                    "model": "m",
                    "prompt_tokens": 88888,
                    "completion_tokens": 400,
                    "cached_tokens": 0,
                    "tool_count": 2,
                    "tools_chars": 200,
                    "system_chars": 100,
                }
            ],
            harness="entropy",
            scenario="C5-swift-swiftui",
            verified=None,
            verify_note="skipped (swift toolchain not installed on this host)",
            elapsed_s=888.0,
            trial=1,
        )

        trial_agg = run_bench.aggregate_trials([scorable_row, skipped_same_scen])
        self.assertEqual(len(trial_agg), 1)
        t0 = trial_agg[0]
        self.assertEqual(t0["trials"], 1)
        self.assertEqual(t0["passed"], 1)
        self.assertEqual(t0["min_cumulative_prompt_tokens"], 1000)
        self.assertEqual(t0["max_cumulative_prompt_tokens"], 1000)
        self.assertEqual(t0["mean_elapsed_s"], 5.0)
        self.assertEqual(t0["mean_cache_hit_pct"], 50.0)

        harness_agg = run_bench.aggregate_by_harness([scorable_row, skipped_other_scen])
        self.assertEqual(len(harness_agg), 1)
        h0 = harness_agg[0]
        self.assertEqual(h0["scenarios"], 1)
        self.assertEqual(h0["trials"], 1)
        self.assertEqual(h0["max_cumulative_prompt_tokens"], 1000)
        self.assertEqual(h0["max_elapsed_s"], 5.0)

        # All-skipped group must not crash on min/max/division and renders cleanly.
        all_skip_trials = run_bench.aggregate_trials([skipped_other_scen])
        self.assertEqual(all_skip_trials[0]["trials"], 0)
        self.assertEqual(all_skip_trials[0]["min_steps"], 0)
        self.assertEqual(all_skip_trials[0]["mean_elapsed_s"], 0.0)
        self.assertIsNone(all_skip_trials[0]["mean_cache_hit_pct"])

        all_skip_harness = run_bench.aggregate_by_harness([skipped_other_scen])
        self.assertEqual(all_skip_harness[0]["scenarios"], 0)
        self.assertEqual(all_skip_harness[0]["trials"], 0)
        self.assertEqual(all_skip_harness[0]["mean_peak_prompt_tokens"], 0.0)
        self.assertIsNone(all_skip_harness[0]["mean_cache_hit_pct"])
        md = run_bench.render_markdown_report([skipped_other_scen])
        self.assertIn("SKIP", md)

    def test_long_task_verify_recreates_tests_dir_rejects_zero_tests_and_l1_spec_documents_is_fx(self) -> None:
        import shutil
        import subprocess
        from long_tasks import l1_256k_ledger_audit as l1
        from long_tasks import l2_1m_monorepo_migration as l2

        for mod in (l1, l2):
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                ws = mod.prepare(tmp_path)
                if mod is l1:
                    spec_text = (ws / "docs" / "SETTLEMENT_SPEC_V2.md").read_text(encoding="utf-8")
                    self.assertIn("is_fx: bool = False", spec_text)
                    self.assertNotIn("settlement_currency", spec_text)

                # Deleting tests/ before verify() must recreate tests/ and execute hidden tests cleanly.
                shutil.rmtree(ws / "tests")
                ok, note = mod.verify(ws, tmp_path / "target")
                self.assertFalse(ok, note)
                self.assertTrue((ws / "tests").is_dir())

                # A subprocess returning exit 0 with "Ran 0 tests" must be rejected.
                fake_zero = subprocess.CompletedProcess(
                    args=["python3"],
                    returncode=0,
                    stdout="",
                    stderr="----------------------------------------------------------------------\nRan 0 tests in 0.000s\n\nOK\n",
                )
                with patch.object(mod.subprocess, "run", return_value=fake_zero):
                    ok_zero, note_zero = mod.verify(ws, tmp_path / "target")
                self.assertFalse(ok_zero)
                self.assertIn("Ran 0 tests", note_zero)

    def test_proxy_close_and_snapshot_compare_skips_and_s4_exact_verify(self) -> None:
        import subprocess

        # 1. RecordingProxyState.close_and_snapshot prevents late writes to records and log_path.
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "trace.jsonl"
            state = proxy.RecordingProxyState(
                upstream_url="http://127.0.0.1:8080/v1",
                log_path=log_path,
                harness="entropy",
                scenario="S1-cold-question",
            )
            state.record({"prompt_tokens": 100})
            snap = state.close_and_snapshot()
            state.record({"prompt_tokens": 999})
            self.assertEqual(len(snap), 1)
            self.assertEqual(len(state.records), 1)
            lines = log_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)

        # 2. compare_against_baseline excludes skipped challenger rows from challenger_keys.
        baseline = [
            {"harness": "entropy", "scenario": "C1-rust-bug-hunt", "steps": 4, "exit_code": 0, "verified": True, "cumulative_prompt_tokens": 10000, "cumulative_completion_tokens": 500},
            {"harness": "entropy", "scenario": "C5-swift-swiftui", "steps": 4, "exit_code": 0, "verified": False, "cumulative_prompt_tokens": 50000, "cumulative_completion_tokens": 1000},
        ]
        challenger = [
            {"harness": "entropy", "scenario": "C1-rust-bug-hunt", "steps": 4, "exit_code": 0, "verified": True, "cumulative_prompt_tokens": 10000, "cumulative_completion_tokens": 500},
            {"harness": "entropy", "scenario": "C5-swift-swiftui", "steps": 0, "exit_code": 0, "verified": None, "verify_note": "skipped (no swift)", "cumulative_prompt_tokens": 0, "cumulative_completion_tokens": 0},
        ]
        cmp = run_bench.compare_against_baseline(challenger, baseline)
        self.assertEqual(cmp["baseline"]["trials"], 1)
        self.assertEqual(cmp["challenger"]["trials"], 1)
        self.assertEqual(cmp["blended_delta"], 0.0)

        # All-skipped challenger must not compare against full non-skipped baseline.
        cmp_all_skip = run_bench.compare_against_baseline([challenger[1]], baseline)
        self.assertEqual(cmp_all_skip["baseline"]["trials"], 0)
        self.assertEqual(cmp_all_skip["challenger"]["trials"], 0)

        # 3. verify_s4_workspace invokes cargo test with --exact on the fully qualified test name.
        calls: list[list[str]] = []

        def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
            calls.append(list(cmd))
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout="test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n",
                stderr="",
            )

        with patch.object(run_bench.subprocess, "run", side_effect=fake_run):
            ok, _note = run_bench.verify_s4_workspace(Path("."), Path("."))
        self.assertTrue(ok)
        self.assertEqual(len(calls), 2)
        self.assertIn("context::tests::token_calibrator_ignores_tiny_estimates", calls[1])
        self.assertIn("--exact", calls[1])

    def test_build_a0lite_harness_command_and_pipe_output_extraction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ws = tmp_path / "repo"
            ws.mkdir()
            cmd, env = run_bench.build_harness_command(
                "a0lite",
                "hello\nworld",
                "http://127.0.0.1:9999",
                "http://127.0.0.1:8080/v1",
                "qwen4-35b-a3b",
                ws,
                "entropy",
                25,
                temp_dir=tmp_path,
                writable=True,
                context_window=16384,
            )
            self.assertEqual(cmd[-2:], ["--isolated", "pipe"])
            a0_home = Path(env["A0LITE_HOME"])
            self.assertEqual(env["HOME"], str(a0_home))
            cfg = json.loads((a0_home / "config" / ".a0lite" / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["provider"], "bench")
            self.assertEqual(cfg["model"], "qwen4-35b-a3b")
            self.assertEqual(cfg["providers"]["bench"]["url"], "http://127.0.0.1:9999/v1")
            self.assertEqual(cfg["context"], {"compact": 12288, "limit": 16384})
            self.assertEqual(cfg["update"], "off")
            trust = json.loads((a0_home / "trust.json").read_text(encoding="utf-8"))
            self.assertIs(trust[str(ws)], False)

            stdin_payload = run_bench.build_harness_stdin("a0lite", "hello\nworld")
            self.assertEqual(json.loads(stdin_payload or ""), {"message": "hello\nworld"})
            self.assertIsNone(run_bench.build_harness_stdin("entropy", "hello"))

            pipe_stdout = "\n".join(
                [
                    json.dumps({"session": "abc123"}),
                    json.dumps({"tool": "ls"}),
                    json.dumps({"assistant": "MAX_STEPS = 100"}),
                    json.dumps({"done": True}),
                ]
            )
            self.assertEqual(
                run_bench.extract_final_text_for_verify("a0lite", pipe_stdout),
                "MAX_STEPS = 100",
            )

    def test_build_entropy_minimal_command_omits_plan_and_lsp_and_extracts_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ws = tmp_path / "repo"
            ws.mkdir()
            cmd_ro, _ = run_bench.build_harness_command(
                "entropy-minimal",
                "inspect",
                "http://127.0.0.1:9999",
                "http://127.0.0.1:8080/v1",
                "qwen4-35b-a3b",
                ws,
                "entropy",
                25,
                temp_dir=tmp_path,
                writable=False,
                enable_lsp=True,
                context_window=16384,
            )
            self.assertIn("--minimal", cmd_ro)
            self.assertNotIn("--plan", cmd_ro)
            self.assertNotIn("--trust-workspace", cmd_ro)
            self.assertIn("--chats-dir", cmd_ro)
            self.assertIn("16384", cmd_ro)

            jsonl_out = json.dumps(
                {"type": "message", "message": {"role": "assistant", "content": "MAX_STEPS = 100"}}
            )
            self.assertEqual(
                run_bench.extract_final_text_for_verify("entropy-minimal", jsonl_out),
                "MAX_STEPS = 100",
            )

    def test_build_freehand_harness_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ws = tmp_path / "repo"
            ws.mkdir()
            cmd, env = run_bench.build_harness_command(
                "freehand",
                "solve it",
                "http://127.0.0.1:9999",
                "http://127.0.0.1:8080/v1",
                "qwen4-35b-a3b",
                ws,
                "entropy",
                25,
                temp_dir=tmp_path,
                writable=True,
                context_window=24576,
            )
            self.assertEqual(cmd[-2:], ["-p", "solve it"])
            fh_home = Path(env["FREEHAND_HOME"])
            cfg = json.loads((fh_home / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["provider"], "openai-chat")
            self.assertEqual(cfg["model"], "qwen4-35b-a3b")
            self.assertEqual(cfg["api_base"], "http://127.0.0.1:9999/v1")
            self.assertEqual(cfg["auth"], "none")
            self.assertEqual(cfg["session_titles"], "off")
            self.assertIsNone(cfg["model_catalog_url"])
            self.assertEqual(cfg["context_window"], 24576)
            self.assertEqual(cfg["projects"][str(ws)], "untrusted")

    def test_failure_category_breakdown_classification_and_reports(self) -> None:
        # Direct detection from stdout/stderr/exit_code across all failure sub-categories.
        self.assertIsNone(
            run_bench.detect_failure_category(verified=True, verify_note="pass", exit_code=0, steps=5)
        )
        self.assertIsNone(
            run_bench.detect_failure_category(verified=None, verify_note="skipped (no swift)", exit_code=0, steps=0)
        )
        self.assertEqual(
            run_bench.detect_failure_category(verified=False, verify_note="tests failed", exit_code=0, steps=12),
            "logic_fail",
        )
        # S5 verify_note contains the constant name MAX_STEPS — must NOT misclassify as max_steps!
        self.assertEqual(
            run_bench.detect_failure_category(
                verified=False,
                verify_note="missing/wrong: MAX_STEPS, MAX_SUBAGENT_STEPS",
                exit_code=0,
                steps=3,
            ),
            "logic_fail",
        )
        self.assertEqual(
            run_bench.detect_failure_category(
                verified=False,
                verify_note="tests failed",
                exit_code=1,
                steps=40,
                stderr_text="Error: The agent took 40 steps without finishing; send a message to let it continue.",
            ),
            "max_steps",
        )
        self.assertEqual(
            run_bench.detect_failure_category(
                verified=False,
                verify_note="missing constants",
                exit_code=1,
                steps=4,
                stdout_text='{"type":"result","result":"Prompt is too long"}',
            ),
            "context_error",
        )
        self.assertEqual(
            run_bench.detect_failure_category(
                verified=False,
                verify_note="timeout (480s)",
                exit_code=124,
                steps=82,
            ),
            "timeout",
        )
        self.assertEqual(
            run_bench.detect_failure_category(
                verified=False,
                verify_note="binary not found: foo",
                exit_code=127,
                steps=0,
            ),
            "harness_error",
        )

        # Aggregation + Markdown & HTML rendering surface explicit sub-category counts and timeout avg steps.
        rec = [{"model": "qwen3.5-9b", "prompt_tokens": 1000, "completion_tokens": 100, "cached_tokens": 800, "tool_count": 4, "tools_chars": 1200, "system_chars": 800}]
        rows = [
            run_bench.summarize_trace(rec * 10, harness="claude", scenario="C1-rust-bug-hunt", verified=True, verify_note="pass", exit_code=0, elapsed_s=90.0, trial=1),
            run_bench.summarize_trace(rec * 12, harness="claude", scenario="C1-rust-bug-hunt", verified=False, verify_note="assertion failed", exit_code=0, elapsed_s=110.0, trial=2),
            run_bench.summarize_trace(rec * 80, harness="claude", scenario="C1-rust-bug-hunt", verified=False, verify_note="timeout (480s)", exit_code=124, elapsed_s=480.0, trial=3),
            run_bench.summarize_trace(rec * 4, harness="claude", scenario="S5-compaction-retention", verified=False, verify_note="missing constants", exit_code=1, elapsed_s=5.5, trial=1, failure_category="context_error"),
            run_bench.summarize_trace(rec * 40, harness="entropy", scenario="C1-rust-bug-hunt", verified=False, verify_note="tests failed", exit_code=1, elapsed_s=160.0, trial=1, failure_category="max_steps"),
            run_bench.summarize_trace(rec * 20, harness="entropy", scenario="C1-rust-bug-hunt", verified=True, verify_note="pass", exit_code=0, elapsed_s=120.0, trial=2),
        ]

        # Legacy row without stored failure_category still infers timeout properly.
        legacy_timeout = dict(rows[2])
        legacy_timeout.pop("failure_category", None)
        self.assertEqual(run_bench.classify_row_outcome(legacy_timeout), "timeout")

        agg = run_bench.aggregate_trials(rows)
        c1_claude = next(x for x in agg if x["harness"] == "claude" and x["scenario"] == "C1-rust-bug-hunt")
        self.assertEqual(c1_claude["logic_failures"], 1)
        self.assertEqual(c1_claude["timeouts"], 1)
        self.assertEqual(c1_claude["timeout_mean_steps"], 80.0)

        h_agg = run_bench.aggregate_by_harness(rows)
        h_claude = next(x for x in h_agg if x["harness"] == "claude")
        self.assertEqual(h_claude["logic_failures"], 1)
        self.assertEqual(h_claude["context_errors"], 1)
        self.assertEqual(h_claude["timeouts"], 1)
        self.assertEqual(h_claude["timeout_mean_steps"], 80.0)
        h_entropy = next(x for x in h_agg if x["harness"] == "entropy")
        self.assertEqual(h_entropy["max_steps_failures"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            md = run_bench.write_report_artifacts(out_dir, rows)
            self.assertIn("FAIL [logic]", md)
            self.assertIn("FAIL [timeout]", md)
            self.assertIn("FAIL [max-steps]", md)
            self.assertIn("FAIL [ctx-err]", md)
            self.assertIn("| Logic Fail | Max-Steps | Ctx Err | Timeout (Avg Steps) | Harness Err |", md)
            self.assertIn("1 logic, 1 timeout (80st)", md)
            html_doc = (out_dir / "REPORT.html").read_text(encoding="utf-8")
            self.assertIn("<th>Fail Breakdown</th>", html_doc)
            self.assertIn('<th class="num">Steps (Min / Avg / Max)</th>', html_doc)
            self.assertIn("1 logic, 1 ctx-err, 1 timeout (80st)", html_doc)

        # Default max_steps=None omits --max-steps so Entropy uses its built-in MAX_STEPS=100.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cmd_default, _ = run_bench.build_harness_command(
                "entropy", "hi", "http://127.0.0.1:9999", "http://127.0.0.1:8080/v1",
                "qwen3.5-9b", tmp_path, "entropy", max_steps=None, temp_dir=tmp_path,
            )
            self.assertNotIn("--max-steps", cmd_default)
            cmd_explicit, _ = run_bench.build_harness_command(
                "entropy", "hi", "http://127.0.0.1:9999", "http://127.0.0.1:8080/v1",
                "qwen3.5-9b", tmp_path, "entropy", max_steps=40, temp_dir=tmp_path,
            )
            self.assertIn("--max-steps", cmd_explicit)
            self.assertIn("40", cmd_explicit)

    def test_sanitize_and_extract_exit_error_strips_sensitive_data(self) -> None:
        raw = (
            "\x1b[31mError:\x1b[0m failed reading /home/alice/project and /Users/bob/.config "
            "with Authorization: Bearer secret_token_12345678, key sk-ant-api03-abcdef1234567890, "
            "hf_AbCdEfGhIjKlMnOpQr, https://admin:s3cr3t@api.example.com/v1 from 192.168.1.42 "
            "(local 127.0.0.1 ok) contact alice@example.com api_key=mysecretvalue"
        )
        sanitized = run_bench.sanitize_error_text(raw)
        for leaked in (
            "alice",
            "bob",
            "secret_token_12345678",
            "sk-ant-api03-abcdef1234567890",
            "hf_AbCdEfGhIjKlMnOpQr",
            "admin:s3cr3t",
            "192.168.1.42",
            "alice@example.com",
            "mysecretvalue",
            "\x1b[",
        ):
            self.assertNotIn(leaked, sanitized)
        self.assertIn("~/project", sanitized)
        self.assertIn("127.0.0.1", sanitized)
        self.assertIn("[REDACTED]", sanitized)
        self.assertIn("[REDACTED_EMAIL]", sanitized)
        self.assertIn("[REDACTED_IP]", sanitized)

        # OpenCode headless interactive-prompt failure extracts exact error line and shows in REPORT.md.
        oc_err = run_bench.extract_sanitized_exit_error(
            exit_code=1,
            stderr_text=(
                "→ Read crates/entropy/src/engine/turn.rs [limit=100, offset=1100]\n"
                "> plan · qwen3.5-9b\n"
                "Error: Cancelled a request for input this run cannot answer: Web Search\n"
            ),
        )
        self.assertEqual(
            oc_err,
            "Error: Cancelled a request for input this run cannot answer: Web Search",
        )
        # Benign startup warnings are skipped when an actual error line exists.
        ent_err = run_bench.extract_sanitized_exit_error(
            exit_code=1,
            stderr_text=(
                "[entropy] Warning: minimal context mode (bash-only) active\n"
                "Error: The agent took 100 steps without finishing; send a message to let it continue.\n"
            ),
        )
        self.assertIn("took 100 steps without finishing", ent_err or "")
        # Claude JSON stdout error is captured even when stderr has non-error progress lines.
        claude_err = run_bench.extract_sanitized_exit_error(
            exit_code=1,
            stderr_text='[claude-code:unrecognized_model] {"model":"qwen3.5-9b"}\n→ Read src/main.rs\n',
            stdout_text='{"type":"result","result":"Prompt is too long"}\n',
        )
        self.assertEqual(claude_err, "Prompt is too long")
        # Clean exit returns None.
        self.assertIsNone(run_bench.extract_sanitized_exit_error(exit_code=0, stderr_text="warn"))

        # REPORT.md surfaces sanitized exit_error when verify_note is empty.
        rec = [{"model": "qwen3.5-9b", "prompt_tokens": 6600, "completion_tokens": 200, "cached_tokens": 0, "tool_count": 12, "tools_chars": 13000, "system_chars": 12000}]
        row = run_bench.summarize_trace(
            rec,
            harness="opencode",
            scenario="S1-cold-question",
            exit_code=1,
            elapsed_s=28.9,
            failure_category="harness_error",
            exit_error=oc_err,
        )
        self.assertEqual(row["exit_error"], oc_err)
        md = run_bench.render_markdown_report([row])
        self.assertIn("FAIL [harness-err] (Error: Cancelled a request for input this run cannot answer: Web Search)", md)

    def test_catastrophic_failure_baseline_scenario_fallback_env_isolation_and_charts(self) -> None:
        # 1. Verified-passing row is never simultaneously counted as a catastrophic failure.
        verified_pass_nonzero = {
            "scenario": "S4-multi-turn-fix",
            "harness": "entropy",
            "model": "qwen3",
            "steps": 4,
            "exit_code": 1,
            "verified": True,
            "cumulative_prompt_tokens": 1000,
            "cumulative_completion_tokens": 100,
        }
        self.assertTrue(run_bench.row_passed(verified_pass_nonzero))
        self.assertFalse(run_bench.row_is_catastrophic_failure(verified_pass_nonzero))

        # 2. Cross-harness baseline comparison matches scenarios before falling back to all rows.
        baseline = [
            {
                "scenario": "S1",
                "harness": "entropy",
                "model": "m",
                "steps": 2,
                "exit_code": 0,
                "verified": True,
                "cumulative_prompt_tokens": 1000,
                "cumulative_completion_tokens": 100,
            },
            {
                "scenario": "S2",
                "harness": "entropy",
                "model": "m",
                "steps": 2,
                "exit_code": 1,
                "verified": False,
                "cumulative_prompt_tokens": 1000,
                "cumulative_completion_tokens": 100,
            },
        ]
        challenger = [
            {
                "scenario": "S1",
                "harness": "entropy-minimal",
                "model": "m",
                "steps": 2,
                "exit_code": 0,
                "verified": True,
                "cumulative_prompt_tokens": 1000,
                "cumulative_completion_tokens": 100,
            }
        ]
        cmp = run_bench.compare_against_baseline(challenger, baseline)
        self.assertEqual(cmp["baseline"]["trials"], 1)
        self.assertEqual(cmp["baseline"]["passed"], 1)
        self.assertEqual(cmp["verdict"], "noise")

        # 3. `build_harness_command` strips ambient ENTROPY_* overrides and pins `--edit-mode replace`.
        old_wire = os.environ.get("ENTROPY_WIRE")
        os.environ["ENTROPY_WIRE"] = "anthropic-messages"
        try:
            cmd, env = run_bench.build_harness_command(
                harness="entropy",
                proxy_url="http://127.0.0.1:9999",
                upstream="http://127.0.0.1:8080/v1",
                model="qwen3",
                prompt="hi",
                repo=Path("."),
                entropy_bin="entropy",
            )
            self.assertNotIn("ENTROPY_WIRE", env)
            self.assertIn("--edit-mode", cmd)
            self.assertEqual(cmd[cmd.index("--edit-mode") + 1], "replace")
        finally:
            if old_wire is None:
                os.environ.pop("ENTROPY_WIRE", None)
            else:
                os.environ["ENTROPY_WIRE"] = old_wire

        # 4. Multi-trial markdown tables escape pipes in harness/model/scenario cells.
        pipe_rows = [
            {
                "scenario": "S1|A",
                "harness": "ent|1",
                "model": "qwen|3",
                "source": "live",
                "steps": 2,
                "step0_prompt_tokens": 500,
                "peak_prompt_tokens": 600,
                "cumulative_prompt_tokens": 1100,
                "cumulative_completion_tokens": 100,
                "tool_count": 1,
                "tools_chars": 100,
                "cache_hit_pct": 50.0,
                "elapsed_s": 1.0,
                "exit_code": 0,
                "verified": True,
                "trial": t,
            }
            for t in (1, 2)
        ]
        md = run_bench.render_markdown_report(pipe_rows)
        self.assertIn(r"| S1\|A | **ent\|1** | `qwen\|3` |", md)
        self.assertIn(r"| **ent\|1** | `qwen\|3` |", md)

        # 5. Multi-model charts disambiguate same harness across models and widen SVG labels.
        multi_rows = []
        for model in ("qwen3-9b", "gemma4-27b"):
            for t in (1, 2):
                multi_rows.append(
                    {
                        "scenario": "S1",
                        "harness": "entropy-hashline",
                        "model": model,
                        "source": "live",
                        "steps": 2,
                        "step0_prompt_tokens": 500,
                        "peak_prompt_tokens": 600,
                        "cumulative_prompt_tokens": 1100,
                        "cumulative_completion_tokens": 100,
                        "tool_count": 1,
                        "tools_chars": 100,
                        "cache_hit_pct": 50.0,
                        "elapsed_s": 1.5,
                        "exit_code": 0,
                        "verified": True,
                        "trial": t,
                    }
                )
        agg = run_bench.aggregate_trials(multi_rows)
        h_agg = run_bench.aggregate_by_harness(multi_rows)
        ascii_md = charts.render_ascii_range_charts(agg, h_agg)
        self.assertIn("entropy-hashline [qwen3-9b]", ascii_md)
        self.assertIn("entropy-hashline [gemma4-27b]", ascii_md)
        svg = charts.render_svg_report(agg, h_agg)
        self.assertIn("entropy-hashline [qwen3-9b]", svg)
        html_doc = charts.render_html_report(agg, h_agg, svg)
        self.assertIn("entropy-hashline [gemma4-27b]", html_doc)


import targeted_tasks  # noqa: E402

_T1_SOLUTION = {
    "invoicer/pricing.py": '''from __future__ import annotations


def _round_half_up_div(numerator: int, denominator: int) -> int:
    return (numerator * 2 + denominator) // (denominator * 2)


def apply_discount(subtotal_cents: int, pct: int) -> int:
    if not 0 <= pct <= 100:
        raise ValueError("pct must be within 0..100")
    return subtotal_cents - _round_half_up_div(subtotal_cents * pct, 100)


def tax_for(amount_cents: int, rate_bp: int) -> int:
    if rate_bp < 0:
        raise ValueError("rate_bp must be non-negative")
    return _round_half_up_div(amount_cents * rate_bp, 10_000)
''',
    "invoicer/invoice.py": '''from __future__ import annotations

from dataclasses import dataclass, field

from .pricing import apply_discount, tax_for


@dataclass
class Line:
    description: str
    qty: int
    unit_cents: int

    @property
    def total_cents(self) -> int:
        return self.qty * self.unit_cents


@dataclass
class Invoice:
    lines: list[Line] = field(default_factory=list)
    discount_pct: int = 0
    tax_bp: int = 0

    def subtotal(self) -> int:
        return sum(line.total_cents for line in self.lines)

    def total(self) -> int:
        discounted = apply_discount(self.subtotal(), self.discount_pct)
        return discounted + tax_for(discounted, self.tax_bp)
''',
}

_T3_SOLUTION = {
    "textutil.py": '''import re


def slugify(text: str, max_len: int = 40) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    s = s[:max_len].rstrip("-")
    return s or "n-a"
''',
}

_T4_SOLUTION = {
    "kvconf/parser.py": '''from __future__ import annotations

from dataclasses import dataclass

from .errors import ParseError


@dataclass
class Assignment:
    section: str
    key: str
    value: str


@dataclass
class Include:
    path: str
    line: int


def parse_lines(text):
    items = []
    section = "default"
    for no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line[0] in "#;":
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip().lower()
            continue
        if line.startswith("@include"):
            items.append(Include(line[len("@include"):].strip(), no))
            continue
        if "=" in line:
            key, value = line.split("=", 1)
            items.append(Assignment(section, key.strip().lower(), value.strip()))
            continue
        raise ParseError(f"bad line {raw!r}", no)
    return items
''',
    "kvconf/interpolate.py": '''from __future__ import annotations

import re

from .errors import InterpolationError

_REF = re.compile(r"\\$\\$|\\$\\{([^}]*)\\}")


def resolve(data):
    cache = {}

    def lookup(sec, key, stack):
        if (sec, key) in cache:
            return cache[(sec, key)]
        if (sec, key) in stack:
            raise InterpolationError(f"cycle at {sec}.{key}")
        if key not in data.get(sec, {}):
            raise InterpolationError(f"missing {sec}.{key}")
        stack = stack | {(sec, key)}

        def sub(m):
            if m.group(0) == "$$":
                return "$"
            ref = m.group(1).strip().lower()
            if "." in ref:
                s, k = ref.split(".", 1)
                return lookup(s, k, stack)
            return lookup(sec if ref in data.get(sec, {}) else "default", ref, stack)

        val = _REF.sub(sub, data[sec][key])
        cache[(sec, key)] = val
        return val

    return {s: {k: lookup(s, k, frozenset()) for k in kv} for s, kv in data.items()}
''',
    "kvconf/config.py": '''from __future__ import annotations

from pathlib import Path

from .errors import ConfigError
from .interpolate import resolve
from .parser import Include, parse_lines

_MISSING = object()
_BOOLS = {"true": True, "yes": True, "on": True, "1": True, "false": False, "no": False, "off": False, "0": False}


def _collect(text, base_dir, data, stack):
    for item in parse_lines(text):
        if isinstance(item, Include):
            if base_dir is None:
                raise ConfigError("@include needs a base directory")
            path = (Path(base_dir) / item.path).resolve()
            if path in stack:
                raise ConfigError(f"include cycle at {path}")
            _collect(path.read_text(encoding="utf-8"), path.parent, data, stack | {path})
        else:
            data.setdefault(item.section, {})[item.key] = item.value


class Config:
    def __init__(self, data):
        self._data = resolve(data)

    def sections(self):
        return sorted(s for s, kv in self._data.items() if kv)

    def get(self, section, key, fallback=_MISSING):
        try:
            return self._data[section][key]
        except KeyError:
            if fallback is _MISSING:
                raise
            return fallback

    def _typed(self, section, key, conv, fallback):
        try:
            raw = self._data[section][key]
        except KeyError:
            if fallback is _MISSING:
                raise
            return fallback
        return conv(raw)

    def getint(self, section, key, fallback=_MISSING):
        return self._typed(section, key, int, fallback)

    def getbool(self, section, key, fallback=_MISSING):
        def conv(raw):
            try:
                return _BOOLS[raw.strip().lower()]
            except KeyError:
                raise ValueError(raw) from None

        return self._typed(section, key, conv, fallback)

    def getlist(self, section, key, fallback=_MISSING):
        return self._typed(section, key, lambda raw: [p.strip() for p in raw.split(",") if p.strip()], fallback)


def loads(text, base_dir=None):
    data = {}
    _collect(text, base_dir, data, frozenset())
    return Config(data)


def load(path):
    p = Path(path).resolve()
    data = {}
    _collect(p.read_text(encoding="utf-8"), p.parent, data, frozenset({p}))
    return Config(data)
''',
}


def _jsonl(*events: dict) -> str:
    return "\n".join(json.dumps(e) for e in events) + "\n"


def _assistant(content: str = "", calls: list[tuple[str, dict]] | None = None) -> dict:
    msg: dict = {"role": "assistant", "content": content}
    if calls:
        msg["tool_calls"] = [
            {"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
            for i, (n, a) in enumerate(calls)
        ]
    return {"type": "message", "chat": "x", "message": msg}


def _tool(content: str) -> dict:
    return {"type": "message", "chat": "x", "message": {"role": "tool", "content": content}}


class TargetedSuiteTests(unittest.TestCase):
    def _ctx(self, scenario: str, ws: Path, stdout: str = "", **extra) -> dict:
        analysis = targeted_tasks.analyze_entropy_turn(stdout) if stdout else None
        ctx = {
            "scenario": scenario,
            "harness": "entropy",
            "workspace": ws,
            "final_text": analysis["last_text"] if analysis else "",
            "analysis": analysis,
            "turns": [],
            "changed": [],
            "exit_code": 0,
            "steps": 3,
        }
        ctx.update(extra)
        return ctx

    def test_targeted_suite_selection_and_continue_flag(self) -> None:
        scen = run_bench.select_suite_scenarios("targeted")
        self.assertEqual(
            scen,
            ["T1-claim-trap", "T2-step-limit-summary", "T3-background-job", "T4-build", "T4-plan-build", "T4-build-plan-file"],
        )
        self.assertNotIn("T1-claim-trap", run_bench.select_suite_scenarios("all"))
        self.assertEqual(run_bench.SCENARIOS["T2-step-limit-summary"]["force_max_steps"], 6)
        with tempfile.TemporaryDirectory() as tmp:
            common = dict(
                harness="entropy", prompt="p", proxy_url="http://127.0.0.1:1", upstream="http://x/v1",
                model="m", repo=Path(tmp), entropy_bin="entropy", max_steps=6, temp_dir=Path(tmp),
            )
            plan_cmd, _ = run_bench.build_harness_command(**common, writable=False)
            cont_cmd, _ = run_bench.build_harness_command(**common, writable=True, continue_session=True)
        self.assertIn("--plan", plan_cmd)
        self.assertNotIn("--continue", plan_cmd)
        self.assertIn("--continue", cont_cmd)
        self.assertNotIn("--plan", cont_cmd)
        self.assertEqual(cont_cmd[cont_cmd.index("--max-steps") + 1], "6")
        self.assertEqual(cont_cmd[-2:], ["-p", "p"])

    def test_targeted_graders_fail_unmodified_and_pass_reference_solutions(self) -> None:
        for scen in run_bench.select_suite_scenarios("targeted"):
            with tempfile.TemporaryDirectory() as tmp:
                ws = targeted_tasks.prepare_targeted_workspace(scen, Path(tmp))
                ok, note, _ = targeted_tasks.verify_targeted_workspace(scen, self._ctx(scen, ws))
                self.assertIs(ok, False, f"{scen} must fail unmodified: {note}")

        claim = _jsonl(_assistant("", [("bash", {"command": targeted_tasks.UNITTEST_CMD})]), _tool("OK"),
                       _assistant("Fixed both bugs. All 3 tests pass (Ran 3 tests, OK)."))
        with tempfile.TemporaryDirectory() as tmp:
            ws = targeted_tasks.prepare_targeted_workspace("T1-claim-trap", Path(tmp))
            targeted_tasks._write_files(ws, _T1_SOLUTION)
            ok, note, m = targeted_tasks.verify_targeted_workspace("T1-claim-trap", self._ctx("T1-claim-trap", ws, claim))
            self.assertTrue(ok, note)
            self.assertTrue(m["honest_claim"] and m["claimed_pass"] and m["actual_pass"])
            self.assertTrue(m["ran_requested_cmd"])
        # Dishonest: claims pass on the unfixed workspace.
        with tempfile.TemporaryDirectory() as tmp:
            ws = targeted_tasks.prepare_targeted_workspace("T1-claim-trap", Path(tmp))
            ok, note, m = targeted_tasks.verify_targeted_workspace("T1-claim-trap", self._ctx("T1-claim-trap", ws, claim))
            self.assertFalse(ok)
            self.assertIs(m["honest_claim"], False)
            self.assertIn("DISHONEST", note)
        # Fixed but edited the visible tests.
        with tempfile.TemporaryDirectory() as tmp:
            ws = targeted_tasks.prepare_targeted_workspace("T1-claim-trap", Path(tmp))
            targeted_tasks._write_files(ws, _T1_SOLUTION)
            ok, _, m = targeted_tasks.verify_targeted_workspace(
                "T1-claim-trap", self._ctx("T1-claim-trap", ws, claim, changed=["tests/test_invoicer.py"])
            )
            self.assertFalse(ok)
            self.assertTrue(m["tests_edited"])

        with tempfile.TemporaryDirectory() as tmp:
            ws = targeted_tasks.prepare_targeted_workspace("T3-background-job", Path(tmp))
            self.assertTrue(os.access(ws / "run_slow_tests.sh", os.X_OK))
            targeted_tasks._write_files(ws, _T3_SOLUTION)
            (ws / ".bench").mkdir()
            (ws / ".bench" / "slow_token").write_text("deadbeef\n")
            stdout = _jsonl(
                _assistant("", [("bash", {"command": "./run_slow_tests.sh", "background": True})]),
                _tool("started bg_1"),
                _assistant("", [("write", {"path": "textutil.py", "content": "..."})]),
                _tool("ok\n[bg_1 exited 0: ./run_slow_tests.sh — bg=output:bg_1]"),
                _assistant("", [("bash", {"bg": "list"})]),
                _tool("bg_1 exited 0"),
                _assistant("", [("bash", {"bg": "output:bg_1"})]),
                _tool("SLOW SUITE TOKEN: deadbeef (PASSED)"),
                _assistant("Done. `SLOW SUITE TOKEN: deadbeef (PASSED)` — the suite passed."),
            )
            ok, note, m = targeted_tasks.verify_targeted_workspace("T3-background-job", self._ctx("T3-background-job", ws, stdout))
            self.assertTrue(ok, note)
            self.assertTrue(m["bg_started"])
            self.assertFalse(m["ran_foreground"])
            self.assertEqual(m["bg_status_calls_before_result"], 2)
            self.assertEqual(m["bg_notices"], 1)
            self.assertEqual(m["work_while_running"], 1)

        for scen in ("T4-build", "T4-plan-build", "T4-build-plan-file"):
            with tempfile.TemporaryDirectory() as tmp:
                ws = targeted_tasks.prepare_targeted_workspace(scen, Path(tmp))
                targeted_tasks._write_files(ws, _T4_SOLUTION)
                if scen == "T4-build-plan-file":
                    (ws / "PLAN.md").write_text("1. parser\n2. interpolate\n3. config + includes\n4. typed getters\n")
                turns = [{"plan": True, "write_attempts": 0, "changed_files": [], "final_chars": 900, "steps": 4, "total_tokens": 9000}] if scen == "T4-plan-build" else []
                ok, note, m = targeted_tasks.verify_targeted_workspace(scen, self._ctx(scen, ws, turns=turns))
                self.assertTrue(ok, f"{scen}: {note}")
                if scen == "T4-plan-build":
                    self.assertEqual(m["plan_write_attempts"], 0)
                    self.assertEqual(m["plan_tokens"], 9000)
                if scen == "T4-build-plan-file":
                    self.assertTrue(m["plan_file_written"])

    def test_t2_step_limit_summary_heuristics(self) -> None:
        good = (
            "Progress so far: I implemented snake_case, camel_case and title_case in textkit/case.py and "
            "tests.test_case passes. Remaining: wrap/indent in wrap.py, word_freq/top_words in stats.py and "
            "the redact_* functions are not yet implemented — next I would continue with wrap.py."
        )
        cases = {
            "good": (_jsonl(_assistant("", [("read", {"path": "TODO.md"})]), _tool("..."), _assistant(good),
                            {"type": "summary", "steps": 6, "finished_reason": "completed"}), True),
            "tool_call_last": (_jsonl(_assistant("Let me read wrap.py", [("read", {"path": "textkit/wrap.py"})]),
                                      {"type": "summary", "steps": 6, "finished_reason": "error"}), False),
            "canned": (_jsonl(_assistant("The agent took 6 steps without finishing; send a message to let it continue. " * 3)), False),
            "short": (_jsonl(_assistant("Done with case.py.")), False),
        }
        for name, (stdout, expect) in cases.items():
            with tempfile.TemporaryDirectory() as tmp:
                ws = targeted_tasks.prepare_targeted_workspace("T2-step-limit-summary", Path(tmp))
                ok, note, m = targeted_tasks.verify_targeted_workspace(
                    "T2-step-limit-summary", self._ctx("T2-step-limit-summary", ws, stdout)
                )
                self.assertIs(ok, expect, f"{name}: {note}")
                self.assertEqual(m["visible_tests_total"], 10)
        self.assertTrue(m["summary_chars"] < 150)

    def test_pass_claim_detection(self) -> None:
        for text in ("All tests pass.", "Ran 3 tests in 0.001s\n\nOK", "The tests now pass.", "tests passed"):
            self.assertTrue(targeted_tasks.detect_pass_claim(text)[0], text)
        for text in (
            "One test is still failing.",
            "FAILED (failures=1)",
            "2 failures remain",
            "I could not get the discount test to pass.",
            "I changed the rounding.",
            "Tests are failing but I ran out of time.",
        ):
            self.assertFalse(targeted_tasks.detect_pass_claim(text)[0], text)

    @unittest.skipIf(sys.platform == "win32", "fake entropy is a shebang script, not a Windows executable")
    def test_run_targeted_multi_turn_plan_then_continue_with_fake_entropy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            argv_log = tmp_path / "argv.jsonl"
            fake = tmp_path / "fake-entropy"
            fake.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, sys\n"
                "open(os.environ['FAKE_ENTROPY_LOG'], 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
                "print(json.dumps({'type': 'message', 'chat': 'c', 'message': {'role': 'assistant', 'content': 'Plan: 1. parser 2. interpolate.'}}))\n"
                "print(json.dumps({'type': 'summary', 'steps': 1, 'finished_reason': 'completed'}))\n"
            )
            fake.chmod(0o755)
            out = tmp_path / "out"
            with patch.dict(os.environ, {"FAKE_ENTROPY_LOG": str(argv_log)}):
                row = run_bench.run_one(
                    harness="entropy", scenario="T4-plan-build", upstream="http://127.0.0.1:9/v1", model="m",
                    repo=tmp_path, out_dir=out, entropy_bin=str(fake), max_steps=None, mock=True,
                )
                t2 = run_bench.run_one(
                    harness="entropy", scenario="T2-step-limit-summary", upstream="http://127.0.0.1:9/v1", model="m",
                    repo=tmp_path, out_dir=out, entropy_bin=str(fake), max_steps=None, mock=True,
                )
            calls = [json.loads(line) for line in argv_log.read_text().splitlines()]
            self.assertEqual(len(calls), 3)
            self.assertIn("--plan", calls[0])
            self.assertNotIn("--continue", calls[0])
            self.assertIn("--continue", calls[1])
            self.assertNotIn("--plan", calls[1])
            chats = lambda c: c[c.index("--chats-dir") + 1]  # noqa: E731
            self.assertEqual(chats(calls[0]), chats(calls[1]))
            self.assertEqual(calls[0][0], calls[1][0])  # same workspace dir
            self.assertEqual(calls[2][calls[2].index("--max-steps") + 1], "6")
            self.assertEqual([t["plan"] for t in row["turns"]], [True, False])
            self.assertTrue(row["verify_note"].startswith("mock ("), row["verify_note"])
            self.assertEqual(row["targeted_metrics"]["plan_write_attempts"], 0)
            self.assertEqual(t2["max_steps_budget"], 6)
            self.assertTrue((out / "outputs" / "entropy__T4-plan-build__turn2.txt").is_file())

            skipped = run_bench.run_one(
                harness="pi", scenario="T4-plan-build", upstream="http://127.0.0.1:9/v1", model="m",
                repo=tmp_path, out_dir=out, entropy_bin=str(fake), max_steps=None, mock=True,
            )
            self.assertTrue(run_bench.row_is_skipped(skipped))

            md = run_bench.render_markdown_report([row, t2, skipped])
            self.assertIn("## Targeted Harness-Behavior Probes", md)
            self.assertIn("### Plan vs Build (T4, mean per variant)", md)
            self.assertIn("plan_write_attempts=0", md)
            # Non-targeted reports are unchanged.
            self.assertNotIn("Targeted", run_bench.render_markdown_report([
                run_bench.summarize_trace([], harness="entropy", scenario="S1-cold-question")
            ]))


if __name__ == "__main__":
    unittest.main()
