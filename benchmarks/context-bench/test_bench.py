#!/usr/bin/env python3
"""Unit tests for the recording proxy and benchmark report generator (zero external deps)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent))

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
                        "- `MAX_STEPS = 60`\n"
                        "- `MAX_SUBAGENT_STEPS = 12`\n"
                        "- `DEFAULT_STREAM_IDLE_TIMEOUT = 180` seconds\n"
                        "- `MAX_READ_LINES = 2,000`\n"
                        "- `LAZY_MCP_THRESHOLD = 5`\n"
                    ),
                },
            }
        )
        ok, note = run_bench.verify_s5_output("entropy", good_jsonl)
        self.assertTrue(ok, note)

        bad_text = "MAX_STEPS = 60\nMAX_SUBAGENT_STEPS = 99\n"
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
            "crates/entropy/src/tools/workspace.rs",
            "crates/entropy/src/mcp/mod.rs",
        ):
            self.assertIn(rel, s5_prompt)
            self.assertTrue((repo_root / rel).is_file(), f"missing S5 target file: {rel}")


if __name__ == "__main__":
    unittest.main()
