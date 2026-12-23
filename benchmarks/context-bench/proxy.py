#!/usr/bin/env python3
"""
Transparent HTTP/SSE recording proxy for measuring real context-window usage across coding
agent harnesses (Entropy, Claude Code, Pi, OpenCode, Codex CLI).

Supports all three wire protocols on one local port:
  - OpenAI Chat Completions: /v1/chat/completions, /chat/completions
  - OpenAI Responses API:    /v1/responses, /responses
  - Anthropic Messages API:  /v1/messages, /messages (e.g. Claude Code via ANTHROPIC_BASE_URL)
  - Passthrough GET endpoints: /v1/models, /models, etc.

Zero third-party dependencies (Python 3.9+ standard library only).
"""

from __future__ import annotations

import argparse
import gzip
import http.client
import json
import ssl
import sys
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


def detect_protocol(path: str) -> str:
    clean = path.split("?", 1)[0].rstrip("/").lower()
    if clean.endswith("/messages"):
        return "anthropic-messages"
    if clean.endswith("/responses"):
        return "openai-responses"
    if clean.endswith("/chat/completions") or clean.endswith("/completions"):
        return "openai-completions"
    return "other"


def analyze_request_payload(protocol: str, body: dict[str, Any], raw_bytes_len: int) -> dict[str, Any]:
    """Extracts exact structural payload sizes (system prompt, tool schemas, messages)."""
    model = str(body.get("model") or "")
    tools = body.get("tools") or []
    tool_count = len(tools) if isinstance(tools, list) else 0
    tools_chars = len(json.dumps(tools, ensure_ascii=False)) if tool_count else 0

    system_chars = 0
    message_count = 0
    messages_chars = 0

    if protocol == "anthropic-messages":
        sys_val = body.get("system")
        if isinstance(sys_val, str):
            system_chars = len(sys_val)
        elif isinstance(sys_val, list):
            system_chars = sum(len(str(b.get("text", ""))) for b in sys_val if isinstance(b, dict))
        msgs = body.get("messages") or []
        if isinstance(msgs, list):
            message_count = len(msgs)
            messages_chars = len(json.dumps(msgs, ensure_ascii=False))
    elif protocol == "openai-responses":
        instr = body.get("instructions")
        if isinstance(instr, str):
            system_chars = len(instr)
        inp = body.get("input")
        if isinstance(inp, list):
            message_count = len(inp)
            messages_chars = len(json.dumps(inp, ensure_ascii=False))
        elif isinstance(inp, str):
            message_count = 1
            messages_chars = len(inp)
    else:
        msgs = body.get("messages") or []
        if isinstance(msgs, list):
            non_sys = []
            for m in msgs:
                if isinstance(m, dict) and m.get("role") in ("system", "developer"):
                    content = m.get("content", "")
                    if isinstance(content, str):
                        system_chars += len(content)
                    else:
                        system_chars += len(json.dumps(content, ensure_ascii=False))
                else:
                    non_sys.append(m)
            message_count = len(non_sys)
            messages_chars = len(json.dumps(non_sys, ensure_ascii=False))

    has_pruned_stubs = False
    has_compaction = False
    has_dedup_stubs = False

    def _collect_texts(val: Any) -> list[str]:
        out: list[str] = []
        if isinstance(val, str):
            out.append(val)
        elif isinstance(val, list):
            for item in val:
                out.extend(_collect_texts(item))
        elif isinstance(val, dict):
            for key in ("text", "content", "output"):
                sub = val.get(key)
                if sub is not None:
                    out.extend(_collect_texts(sub))
        return out

    for m in (body.get("messages") or body.get("input") or []):
        if not isinstance(m, dict):
            continue
        texts = _collect_texts(m.get("content")) + _collect_texts(m.get("output"))
        for text in texts:
            if text.startswith("[Earlier tool output pruned") or text.startswith("[Pruned tool output:"):
                has_pruned_stubs = True
            if text.startswith("[Conversation summary of earlier turns"):
                has_compaction = True
            if "unchanged since earlier read in this session" in text:
                has_dedup_stubs = True

    return {
        "protocol": protocol,
        "model": model,
        "stream": bool(body.get("stream", False)),
        "system_chars": system_chars,
        "tool_count": tool_count,
        "tools_chars": tools_chars,
        "message_count": message_count,
        "messages_chars": messages_chars,
        "total_request_bytes": raw_bytes_len,
        "has_pruned_stubs": has_pruned_stubs,
        "has_compaction": has_compaction,
        "has_dedup_stubs": has_dedup_stubs,
        "cache_prompt": body.get("cache_prompt") if isinstance(body.get("cache_prompt"), bool) else None,
        "id_slot": body.get("id_slot") if isinstance(body.get("id_slot"), int) else None,
        "prompt_cache_key": body.get("prompt_cache_key") if isinstance(body.get("prompt_cache_key"), str) else None,
    }


def _non_neg_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        parsed = int(val)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def extract_usage_from_sse(protocol: str, raw_sse: bytes) -> dict[str, int]:
    """Parses real server-reported prompt/completion/cached tokens from SSE events."""
    usage = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cached_tokens": 0,
        "cache_write_tokens": 0,
    }
    state = {"base_input_tokens": 0}
    text = raw_sse.decode("utf-8", errors="replace")
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            obj = json.loads(data)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        _merge_usage_object(protocol, obj, usage, state)

    if usage["total_tokens"] == 0 and (usage["prompt_tokens"] or usage["completion_tokens"]):
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
    return usage


def extract_usage_from_json(protocol: str, raw_json: bytes) -> dict[str, int]:
    usage = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cached_tokens": 0,
        "cache_write_tokens": 0,
    }
    state = {"base_input_tokens": 0}
    try:
        obj = json.loads(raw_json.decode("utf-8", errors="replace"))
    except json.JSONDecodeError:
        return usage
    if isinstance(obj, dict):
        _merge_usage_object(protocol, obj, usage, state)
        if "usage" in obj and isinstance(obj["usage"], dict):
            _merge_usage_fields(protocol, obj["usage"], usage, state)
    if usage["total_tokens"] == 0 and (usage["prompt_tokens"] or usage["completion_tokens"]):
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
    return usage


def _merge_usage_object(
    protocol: str,
    obj: dict[str, Any],
    usage: dict[str, int],
    state: dict[str, int] | None = None,
) -> None:
    if protocol == "anthropic-messages":
        ev_type = obj.get("type")
        if ev_type == "message_start":
            u = (obj.get("message") or {}).get("usage")
            if isinstance(u, dict):
                _merge_usage_fields(protocol, u, usage, state)
        elif ev_type == "message_delta":
            u = obj.get("usage")
            if isinstance(u, dict):
                out = _non_neg_int(u.get("output_tokens"))
                if out is not None and out > 0:
                    usage["completion_tokens"] = out
                base_opt = _non_neg_int(u.get("input_tokens"))
                cache_read_opt = _non_neg_int(u.get("cache_read_input_tokens"))
                cache_write_opt = _non_neg_int(u.get("cache_creation_input_tokens"))
                if base_opt is not None or cache_read_opt is not None or cache_write_opt is not None:
                    prev_base = (
                        state["base_input_tokens"]
                        if state is not None
                        else max(
                            0,
                            usage["prompt_tokens"]
                            - usage["cached_tokens"]
                            - usage["cache_write_tokens"],
                        )
                    )
                    base = base_opt if base_opt is not None else prev_base
                    cache_read = cache_read_opt if cache_read_opt is not None else usage["cached_tokens"]
                    cache_write = (
                        cache_write_opt if cache_write_opt is not None else usage["cache_write_tokens"]
                    )
                    total_in = base + cache_read + cache_write
                    if total_in > 0:
                        if state is not None:
                            state["base_input_tokens"] = base
                        usage["prompt_tokens"] = total_in
                        usage["cached_tokens"] = cache_read
                        usage["cache_write_tokens"] = cache_write
        elif isinstance(obj.get("usage"), dict):
            _merge_usage_fields(protocol, obj["usage"], usage, state)
    elif protocol == "openai-responses":
        resp = (
            obj.get("response")
            if obj.get("type") in ("response.completed", "response.incomplete")
            else obj
        )
        if isinstance(resp, dict) and isinstance(resp.get("usage"), dict):
            _merge_usage_fields(protocol, resp["usage"], usage, state)
    else:
        if isinstance(obj.get("usage"), dict):
            _merge_usage_fields(protocol, obj["usage"], usage, state)
        # llama-server emits `timings: { cache_n, prompt_n, predicted_n }` on final chunk.
        timings = obj.get("timings")
        if isinstance(timings, dict):
            cache_n = int(timings.get("cache_n") or 0)
            prompt_n = int(timings.get("prompt_n") or 0)
            pred_n = int(timings.get("predicted_n") or 0)
            if cache_n > 0:
                usage["cached_tokens"] = max(usage["cached_tokens"], cache_n)
            if usage["prompt_tokens"] == 0 and (cache_n + prompt_n) > 0:
                usage["prompt_tokens"] = cache_n + prompt_n
            if usage["completion_tokens"] == 0 and pred_n > 0:
                usage["completion_tokens"] = pred_n


def _merge_usage_fields(
    protocol: str,
    u: dict[str, Any],
    usage: dict[str, int],
    state: dict[str, int] | None = None,
) -> None:
    if protocol == "anthropic-messages":
        base = _non_neg_int(u.get("input_tokens")) or 0
        cache_read = _non_neg_int(u.get("cache_read_input_tokens")) or 0
        cache_write = _non_neg_int(u.get("cache_creation_input_tokens")) or 0
        total_in = base + cache_read + cache_write
        if total_in > 0:
            if state is not None:
                state["base_input_tokens"] = base
            usage["prompt_tokens"] = total_in
            usage["cached_tokens"] = cache_read
            usage["cache_write_tokens"] = cache_write
        out = _non_neg_int(u.get("output_tokens")) or 0
        if out > 0:
            usage["completion_tokens"] = out
    elif protocol == "openai-responses":
        inp = int(u.get("input_tokens") or 0)
        out = int(u.get("output_tokens") or 0)
        tot = int(u.get("total_tokens") or 0)
        cached = int(((u.get("input_tokens_details") or {}).get("cached_tokens")) or 0)
        if inp > 0:
            usage["prompt_tokens"] = inp
        if out > 0:
            usage["completion_tokens"] = out
        if tot > 0:
            usage["total_tokens"] = tot
        if cached > 0:
            usage["cached_tokens"] = cached
    else:
        prompt = int(u.get("prompt_tokens") or 0)
        comp = int(u.get("completion_tokens") or 0)
        tot = int(u.get("total_tokens") or 0)
        cached = int(((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
        if prompt > 0:
            usage["prompt_tokens"] = prompt
        if comp > 0:
            usage["completion_tokens"] = comp
        if tot > 0:
            usage["total_tokens"] = tot
        if cached > 0:
            usage["cached_tokens"] = cached


class RecordingProxyState:
    def __init__(
        self,
        upstream_url: str,
        log_path: Path | None,
        harness: str,
        scenario: str,
        mock: bool = False,
        force_include_usage: bool = True,
        upstream_api_key: str | None = None,
        upstream_timeout: int = 300,
    ) -> None:
        self.upstream_url = upstream_url.rstrip("/")
        self.parsed = urlparse(self.upstream_url)
        self.log_path = log_path
        self.harness = harness
        self.scenario = scenario
        self.mock = mock
        self.force_include_usage = force_include_usage
        self.upstream_api_key = upstream_api_key or None
        self.upstream_timeout = max(30, int(upstream_timeout))
        self._lock = threading.Lock()
        self._closed = False
        self.step = 0
        self.records: list[dict[str, Any]] = []

    def record(self, entry: dict[str, Any]) -> None:
        with self._lock:
            if self._closed:
                return
            self.step += 1
            entry["step"] = self.step
            entry["harness"] = self.harness
            entry["scenario"] = self.scenario
            self.records.append(entry)
            if self.log_path is not None:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def close_and_snapshot(self) -> list[dict[str, Any]]:
        """Prevents late in-flight handler threads from mutating records/log_path and returns a snapshot."""
        with self._lock:
            self._closed = True
            return list(self.records)


def _read_chunked_body(rfile: Any) -> bytes:
    chunks: list[bytes] = []
    while True:
        size_line = rfile.readline()
        if not size_line:
            break
        size_token = size_line.split(b";", 1)[0].strip()
        if not size_token:
            continue
        chunk_size = int(size_token, 16)
        if chunk_size < 0:
            raise ValueError(f"negative chunk size: {chunk_size}")
        if chunk_size == 0:
            # Drain optional trailer headers through the terminating blank line.
            while True:
                trailer = rfile.readline()
                if not trailer or trailer in (b"\r\n", b"\n"):
                    break
            break
        remaining = chunk_size
        while remaining > 0:
            data = rfile.read(remaining)
            if not data:
                break
            chunks.append(data)
            remaining -= len(data)
        # Consume trailing CRLF after the chunk payload.
        rfile.readline()
    return b"".join(chunks)


def _join_upstream_path(base_path: str, req_path: str) -> str:
    base = base_path.rstrip("/")
    if not base:
        return req_path
    if not req_path.startswith("/"):
        req_path = "/" + req_path
    # Avoid duplicating the full base path (e.g. `/v1` + `/v1/...`).
    if req_path.startswith(base + "/") or req_path == base or req_path.startswith(base + "?"):
        return req_path
    # Avoid duplicating `/v1` when upstream base has a prefix like `/api/v1` and client sends `/v1/...`.
    if base.endswith("/v1") and (
        req_path.startswith("/v1/") or req_path == "/v1" or req_path.startswith("/v1?")
    ):
        return f"{base}{req_path[3:]}"
    return f"{base}{req_path}"


class _DownstreamDisconnect(Exception):
    """Raised when writing the proxied response back to the client socket fails."""


def make_handler(state: RecordingProxyState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Keep stdout/stderr clean during automated benchmark runs.
            return

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

        def _handle(self, method: str) -> None:
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            try:
                if "chunked" in te:
                    raw_body = _read_chunked_body(self.rfile)
                else:
                    content_len = int(self.headers.get("Content-Length") or 0)
                    if content_len < 0:
                        raise ValueError(f"negative Content-Length: {content_len}")
                    raw_body = self.rfile.read(content_len) if content_len > 0 else b""
            except ValueError as exc:
                self.close_connection = True
                err_bytes = json.dumps({"error": {"message": f"bad request framing: {exc}"}}).encode()
                try:
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err_bytes)))
                    self.end_headers()
                    self.wfile.write(err_bytes)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            protocol = detect_protocol(self.path)

            parsed_body: dict[str, Any] | None = None
            forward_body = raw_body
            if method == "POST" and raw_body:
                try:
                    decoded = json.loads(raw_body.decode("utf-8"))
                    if isinstance(decoded, dict):
                        parsed_body = decoded
                        mut: dict[str, Any] | None = None
                        # Ensure OpenAI Chat Completions streaming reports final `usage` chunk.
                        if (
                            state.force_include_usage
                            and protocol == "openai-completions"
                            and decoded.get("stream")
                            and "stream_options" not in decoded
                        ):
                            mut = dict(decoded)
                            mut["stream_options"] = {"include_usage": True}
                        # llama-server's `/v1/messages` shim forwards multi-block `system` arrays and
                        # mid-conversation `role: "system"` messages (emitted by Claude Code v2.1+)
                        # verbatim, triggering Qwen/Gemma Jinja `System message must be at the beginning`
                        # 500 errors. Fold them into a single top-level `system` string for local
                        # servers only (after exact raw payload stats have been recorded).
                        if (
                            protocol == "anthropic-messages"
                            and "anthropic.com" not in state.upstream_url.lower()
                        ):
                            sys_parts: list[str] = []
                            sys_val = decoded.get("system")
                            if isinstance(sys_val, str) and sys_val:
                                sys_parts.append(sys_val)
                            elif isinstance(sys_val, list):
                                for b in sys_val:
                                    if isinstance(b, dict) and b.get("text"):
                                        sys_parts.append(str(b["text"]))
                            msgs = decoded.get("messages")
                            cleaned_msgs: list[Any] = []
                            moved_mid_sys = False
                            if isinstance(msgs, list):
                                for m in msgs:
                                    if isinstance(m, dict) and m.get("role") in ("system", "developer"):
                                        moved_mid_sys = True
                                        mc = m.get("content")
                                        if isinstance(mc, str) and mc:
                                            sys_parts.append(mc)
                                        elif isinstance(mc, list):
                                            for b in mc:
                                                if isinstance(b, dict) and b.get("text"):
                                                    sys_parts.append(str(b["text"]))
                                    else:
                                        cleaned_msgs.append(m)
                            if moved_mid_sys or (isinstance(sys_val, list) and len(sys_parts) > 1):
                                mut = dict(mut or decoded)
                                if sys_parts:
                                    mut["system"] = "\n\n".join(sys_parts)
                                if moved_mid_sys:
                                    mut["messages"] = cleaned_msgs
                        if mut is not None:
                            forward_body = json.dumps(mut).encode("utf-8")
                except (UnicodeDecodeError, json.JSONDecodeError):
                    parsed_body = None

            if state.mock:
                self._serve_mock(method, protocol, parsed_body, len(raw_body))
                return

            self._forward(method, protocol, parsed_body, forward_body, len(raw_body))

        def _serve_mock(
            self,
            method: str,
            protocol: str,
            parsed_body: dict[str, Any] | None,
            raw_len: int,
        ) -> None:
            t0 = time.monotonic()
            if method == "GET":
                payload = json.dumps({"data": [{"id": "mock-model", "context_window": 65536}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            est_prompt = max(1, raw_len // 4)
            model_id = str((parsed_body or {}).get("model") or "mock-model")
            model_json = json.dumps(model_id)
            if protocol == "anthropic-messages":
                sse = (
                    f'event: message_start\ndata: {{"type":"message_start","message":{{"id":"msg_mock","type":"message","role":"assistant","model":{model_json},"content":[],"stop_reason":null,"stop_sequence":null,"usage":{{"input_tokens":{est_prompt},"cache_read_input_tokens":0,"cache_creation_input_tokens":0,"output_tokens":0}}}}}}\n\n'
                    f'event: content_block_start\ndata: {{"type":"content_block_start","index":0,"content_block":{{"type":"text","text":""}}}}\n\n'
                    f'event: content_block_delta\ndata: {{"type":"content_block_delta","index":0,"delta":{{"type":"text_delta","text":"Mock reply."}}}}\n\n'
                    f'event: content_block_stop\ndata: {{"type":"content_block_stop","index":0}}\n\n'
                    f'event: message_delta\ndata: {{"type":"message_delta","delta":{{"stop_reason":"end_turn","stop_sequence":null}},"usage":{{"output_tokens":12}}}}\n\n'
                    f'event: message_stop\ndata: {{"type":"message_stop"}}\n\n'
                ).encode("utf-8")
            elif protocol == "openai-responses":
                sse = (
                    f'event: response.created\ndata: {{"type":"response.created","response":{{"id":"resp_mock","object":"response","status":"in_progress","model":{model_json},"output":[]}}}}\n\n'
                    f'event: response.output_item.added\ndata: {{"type":"response.output_item.added","output_index":0,"item":{{"id":"msg_mock","type":"message","status":"in_progress","role":"assistant","content":[]}}}}\n\n'
                    f'event: response.content_part.added\ndata: {{"type":"response.content_part.added","item_id":"msg_mock","output_index":0,"content_index":0,"part":{{"type":"output_text","text":"","annotations":[]}}}}\n\n'
                    f'event: response.output_text.delta\ndata: {{"type":"response.output_text.delta","item_id":"msg_mock","output_index":0,"content_index":0,"delta":"Mock reply."}}\n\n'
                    f'event: response.output_text.done\ndata: {{"type":"response.output_text.done","item_id":"msg_mock","output_index":0,"content_index":0,"text":"Mock reply."}}\n\n'
                    f'event: response.output_item.done\ndata: {{"type":"response.output_item.done","output_index":0,"item":{{"id":"msg_mock","type":"message","status":"completed","role":"assistant","content":[{{"type":"output_text","text":"Mock reply.","annotations":[]}}]}}}}\n\n'
                    f'event: response.completed\ndata: {{"type":"response.completed","response":{{"id":"resp_mock","object":"response","status":"completed","model":{model_json},"output":[{{"id":"msg_mock","type":"message","status":"completed","role":"assistant","content":[{{"type":"output_text","text":"Mock reply.","annotations":[]}}]}}],"usage":{{"input_tokens":{est_prompt},"output_tokens":12,"total_tokens":{est_prompt + 12},"input_tokens_details":{{"cached_tokens":0}}}}}}}}\n\n'
                ).encode("utf-8")
            else:
                sse = (
                    f'data: {{"id":"chatcmpl-mock","object":"chat.completion.chunk","created":1700000000,"model":{model_json},"choices":[{{"index":0,"delta":{{"role":"assistant","content":"Mock reply."}},"finish_reason":null}}]}}\n\n'
                    f'data: {{"id":"chatcmpl-mock","object":"chat.completion.chunk","created":1700000000,"model":{model_json},"choices":[{{"index":0,"delta":{{}},"finish_reason":"stop"}}]}}\n\n'
                    f'data: {{"id":"chatcmpl-mock","object":"chat.completion.chunk","created":1700000000,"model":{model_json},"choices":[],"usage":{{"prompt_tokens":{est_prompt},"completion_tokens":12,"total_tokens":{est_prompt + 12}}}}}\n\n'
                    f'data: [DONE]\n\n'
                ).encode("utf-8")

            if parsed_body is not None and protocol != "other":
                meta = analyze_request_payload(protocol, parsed_body, raw_len)
                meta.update(extract_usage_from_sse(protocol, sse))
                meta["status"] = 200
                meta["ttft_ms"] = int((time.monotonic() - t0) * 1000)
                meta["latency_ms"] = meta["ttft_ms"]
                meta["timestamp_ms"] = int(time.time() * 1000)
                state.record(meta)

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(sse)))
            self.end_headers()
            self.wfile.write(sse)
            self.wfile.flush()

        def _forward(
            self,
            method: str,
            protocol: str,
            parsed_body: dict[str, Any] | None,
            forward_body: bytes,
            raw_len: int,
        ) -> None:
            t0 = time.monotonic()
            upstream_path = _join_upstream_path(state.parsed.path, self.path)
            host = state.parsed.hostname or "127.0.0.1"
            port = state.parsed.port or (443 if state.parsed.scheme == "https" else 80)

            conn: http.client.HTTPConnection
            if state.parsed.scheme == "https":
                conn = http.client.HTTPSConnection(
                    host, port, timeout=state.upstream_timeout, context=ssl.create_default_context()
                )
            else:
                conn = http.client.HTTPConnection(host, port, timeout=state.upstream_timeout)

            skip_headers = {"host", "content-length", "connection", "accept-encoding", "transfer-encoding"}
            if state.upstream_api_key:
                skip_headers.add("authorization")
                skip_headers.add("x-api-key")
            out_headers = {k: v for k, v in self.headers.items() if k.lower() not in skip_headers}
            out_headers["Host"] = state.parsed.netloc
            out_headers["Accept-Encoding"] = "identity"
            if state.upstream_api_key:
                if "anthropic.com" in state.upstream_url.lower():
                    out_headers["x-api-key"] = state.upstream_api_key
                else:
                    out_headers["Authorization"] = f"Bearer {state.upstream_api_key}"
                    if protocol == "anthropic-messages":
                        out_headers["x-api-key"] = state.upstream_api_key
            if method == "POST":
                out_headers["Content-Length"] = str(len(forward_body))

            headers_sent = False
            resp_status: int | None = None
            is_sse = False
            captured = bytearray()
            ttft_ms: int | None = None
            try:
                conn.request(method, upstream_path, body=forward_body if method == "POST" else None, headers=out_headers)
                resp = conn.getresponse()
                resp_status = resp.status
                ctype = resp.getheader("Content-Type") or ""
                is_sse = "text/event-stream" in ctype.lower()
                is_gzip = (resp.getheader("Content-Encoding") or "").strip().lower() == "gzip"
                drop_headers = {"transfer-encoding", "connection", "content-length"}
                if is_gzip:
                    drop_headers.add("content-encoding")

                if is_sse:
                    try:
                        self.send_response(resp.status)
                        for hk, hv in resp.getheaders():
                            if hk.lower() in drop_headers:
                                continue
                            self.send_header(hk, hv)
                        self.send_header("Connection", "close")
                        self.close_connection = True
                        self.end_headers()
                    except (BrokenPipeError, ConnectionResetError) as exc:
                        raise _DownstreamDisconnect() from exc
                    headers_sent = True
                    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS) if is_gzip else None
                    while True:
                        chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(4096)
                        if not chunk:
                            if decomp is not None:
                                tail = decomp.flush()
                                if tail:
                                    if ttft_ms is None:
                                        ttft_ms = int((time.monotonic() - t0) * 1000)
                                    captured.extend(tail)
                                    try:
                                        self.wfile.write(tail)
                                        self.wfile.flush()
                                    except (BrokenPipeError, ConnectionResetError) as exc:
                                        raise _DownstreamDisconnect() from exc
                            break
                        out_chunk = decomp.decompress(chunk) if decomp is not None else chunk
                        if not out_chunk:
                            continue
                        if ttft_ms is None:
                            ttft_ms = int((time.monotonic() - t0) * 1000)
                        captured.extend(out_chunk)
                        try:
                            self.wfile.write(out_chunk)
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError) as exc:
                            raise _DownstreamDisconnect() from exc
                else:
                    body = resp.read()
                    ttft_ms = int((time.monotonic() - t0) * 1000)
                    if is_gzip and body:
                        body = gzip.decompress(body)
                    try:
                        self.send_response(resp.status)
                        for hk, hv in resp.getheaders():
                            if hk.lower() in drop_headers:
                                continue
                            self.send_header(hk, hv)
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        headers_sent = True
                        captured.extend(body)
                        self.wfile.write(body)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError) as exc:
                        raise _DownstreamDisconnect() from exc

                latency_ms = int((time.monotonic() - t0) * 1000)
                if parsed_body is not None and protocol != "other":
                    meta = analyze_request_payload(protocol, parsed_body, raw_len)
                    if is_sse:
                        meta.update(extract_usage_from_sse(protocol, bytes(captured)))
                    else:
                        meta.update(extract_usage_from_json(protocol, bytes(captured)))
                    meta["status"] = resp.status
                    meta["ttft_ms"] = ttft_ms if ttft_ms is not None else latency_ms
                    meta["latency_ms"] = latency_ms
                    meta["timestamp_ms"] = int(time.time() * 1000)
                    state.record(meta)
            except _DownstreamDisconnect:
                self.close_connection = True
                return
            except Exception as exc:
                self.close_connection = True
                if headers_sent:
                    latency_ms = int((time.monotonic() - t0) * 1000)
                    if parsed_body is not None and protocol != "other":
                        meta = analyze_request_payload(protocol, parsed_body, raw_len)
                        if is_sse:
                            meta.update(extract_usage_from_sse(protocol, bytes(captured)))
                        else:
                            meta.update(extract_usage_from_json(protocol, bytes(captured)))
                        meta["status"] = resp_status if resp_status is not None else 502
                        meta["error"] = f"proxy stream error: {exc}"
                        meta["ttft_ms"] = ttft_ms if ttft_ms is not None else latency_ms
                        meta["latency_ms"] = latency_ms
                        meta["timestamp_ms"] = int(time.time() * 1000)
                        state.record(meta)
                    return
                err_bytes = json.dumps({"error": {"message": f"proxy error: {exc}"}}).encode()
                try:
                    self.send_response(502)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err_bytes)))
                    self.end_headers()
                    self.wfile.write(err_bytes)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            finally:
                conn.close()

    return Handler


def start_proxy_in_thread(
    upstream_url: str,
    log_path: Path | None = None,
    harness: str = "unknown",
    scenario: str = "default",
    port: int = 0,
    mock: bool = False,
    upstream_api_key: str | None = None,
    upstream_timeout: int = 300,
) -> tuple[ThreadingHTTPServer, RecordingProxyState, int]:
    state = RecordingProxyState(
        upstream_url=upstream_url,
        log_path=log_path,
        harness=harness,
        scenario=scenario,
        mock=mock,
        upstream_api_key=upstream_api_key,
        upstream_timeout=upstream_timeout,
    )
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(state))
    actual_port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, state, actual_port


def main() -> int:
    parser = argparse.ArgumentParser(description="Entropy multi-protocol context recording proxy")
    parser.add_argument("--upstream", default="http://127.0.0.1:8080/v1", help="Upstream API base URL")
    parser.add_argument("--port", type=int, default=8799, help="Local listen port (0 = ephemeral)")
    parser.add_argument("--log", type=Path, required=True, help="Output JSONL trace file")
    parser.add_argument("--harness", default="unknown", help="Harness label recorded in each row")
    parser.add_argument("--scenario", default="manual", help="Scenario label recorded in each row")
    parser.add_argument("--mock", action="store_true", help="Serve mock SSE responses offline (for tests)")
    args = parser.parse_args()

    server, _state, port = start_proxy_in_thread(
        upstream_url=args.upstream,
        log_path=args.log,
        harness=args.harness,
        scenario=args.scenario,
        port=args.port,
        mock=args.mock,
    )
    print(f"Recording proxy listening on http://127.0.0.1:{port} -> {args.upstream} (log: {args.log})", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        server.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
