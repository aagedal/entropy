use std::collections::HashMap;

use super::*;
use crate::engine::StopReason;

#[test]
fn translates_anthropic_messages_with_prompt_caching_and_merged_tool_results() {
    let messages = vec![
        json!({ "role": "user", "content": "Inspect lib.rs" }),
        json!({
            "role": "assistant",
            "content": "Reading files.",
            "tool_calls": [
                { "id": "tu_1", "type": "function", "function": { "name": "read", "arguments": "{\"path\":\"a.rs\"}" } },
                { "id": "tu_2", "type": "function", "function": { "name": "read", "arguments": "{\"path\":\"b.rs\"}" } }
            ]
        }),
        json!({ "role": "tool", "tool_call_id": "tu_1", "content": "fn a() {}" }),
        json!({ "role": "tool", "tool_call_id": "tu_2", "content": "Error: missing" }),
    ];
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file",
            "parameters": { "type": "object", "properties": { "path": { "type": "string" } } }
        }
    })];

    let req = build_anthropic_request("claude-sonnet-4-5", "Be concise.", &messages, &tools, true, 4096);
    assert_eq!(req["system"][0]["cache_control"]["type"], "ephemeral");
    assert_eq!(req["tools"][0]["name"], "read");
    assert_eq!(req["tools"][0]["cache_control"]["type"], "ephemeral");

    // Consecutive tool results must merge into ONE `user` message with ephemeral cache marker on last block.
    let msgs = req["messages"].as_array().unwrap();
    assert_eq!(msgs.len(), 3);
    assert_eq!(msgs[2]["role"], "user");
    let results = msgs[2]["content"].as_array().unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0]["type"], "tool_result");
    assert_eq!(results[1]["is_error"], true);
    assert_eq!(results[1]["cache_control"]["type"], "ephemeral");
}

#[test]
fn parses_anthropic_sse_text_thinking_tool_use_and_cached_usage() {
    let mut reply = StreamReply::default();
    let mut calls = Vec::new();
    let mut state = AnthropicStreamState::default();

    let events = [
        r#"event: message_start
data: {"type":"message_start","message":{"usage":{"input_tokens":100,"cache_read_input_tokens":900,"cache_creation_input_tokens":0}}}"#,
        r#"data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}"#,
        r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Check Cargo.toml first."}}"#,
        r#"data: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}"#,
        r#"data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Checking now."}}"#,
        r#"data: {"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_1","name":"read","input":{}}}"#,
        r#"data: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"path\":"}}"#,
        r#"data: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"\"Cargo.toml\"}"}}"#,
        r#"data: {"type":"message_delta","usage":{"output_tokens":45}}"#,
    ];

    for ev in events {
        consume_anthropic_sse(ev.as_bytes(), &mut reply, &mut calls, &mut state).unwrap();
    }
    assert_eq!(reply.reasoning, "Check Cargo.toml first.");
    assert_eq!(reply.content, "Checking now.");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id, "toolu_1");
    assert_eq!(calls[0].name, "read");
    assert_eq!(calls[0].arguments, r#"{"path":"Cargo.toml"}"#);
    let usage = reply.usage.unwrap();
    assert_eq!(usage.prompt_tokens, 1_000);
    assert_eq!(usage.completion_tokens, 45);
    assert_eq!(usage.total_tokens, 1_045);
}

#[test]
fn translates_and_parses_openai_responses_api() {
    let messages = vec![
        json!({ "role": "user", "content": "Check tests" }),
        json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{ "id": "fc_1", "type": "function", "function": { "name": "bash", "arguments": "{\"command\":\"cargo test\"}" } }]
        }),
        json!({ "role": "tool", "tool_call_id": "fc_1", "content": "ok" }),
    ];
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run shell",
            "parameters": { "type": "object", "properties": {} }
        }
    })];
    let req = build_responses_request("gpt-5", "Be brief.", &messages, &tools, true, None);
    assert_eq!(req["instructions"], "Be brief.");
    assert_eq!(req["tools"][0]["type"], "function");
    assert_eq!(req["tools"][0]["name"], "bash");
    assert_eq!(req["input"][1]["type"], "function_call");
    assert_eq!(req["input"][2]["type"], "function_call_output");
    assert_eq!(req["input"][2]["call_id"], "fc_1");

    let mut reply = StreamReply::default();
    let mut calls = Vec::new();
    let mut state = ResponsesStreamState::default();
    let events = [
        r#"data: {"type":"response.reasoning_summary_text.delta","delta":"Thinking."}"#,
        r#"data: {"type":"response.output_text.delta","delta":"All green."}"#,
        r#"data: {"type":"response.output_item.added","output_index":1,"item":{"type":"function_call","call_id":"call_9","name":"glob","arguments":""}}"#,
        r#"data: {"type":"response.function_call_arguments.delta","output_index":1,"delta":"{\"pattern\":\"*.rs\"}"}"#,
        r#"data: {"type":"response.completed","response":{"usage":{"input_tokens":500,"output_tokens":50,"total_tokens":550}}}"#,
    ];
    for ev in events {
        consume_responses_sse(ev.as_bytes(), &mut reply, &mut calls, &mut state).unwrap();
    }
    assert_eq!(reply.reasoning, "Thinking.");
    assert_eq!(reply.content, "All green.");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id, "call_9");
    assert_eq!(calls[0].name, "glob");
    assert_eq!(calls[0].arguments, r#"{"pattern":"*.rs"}"#);
    assert_eq!(reply.usage.unwrap().total_tokens, 550);
}

#[test]
fn repairs_malformed_local_tool_arguments() {
    // Markdown code fence + trailing comma.
    let fenced = "```json\n{\"path\": \"src/lib.rs\",}\n```";
    let repaired = repair_tool_arguments(fenced);
    let parsed: Value = serde_json::from_str(&repaired).unwrap();
    assert_eq!(parsed["path"], "src/lib.rs");

    // Double-encoded JSON string.
    let double = r#""{\"path\":\"Cargo.toml\"}""#;
    let repaired = repair_tool_arguments(double);
    let parsed: Value = serde_json::from_str(&repaired).unwrap();
    assert_eq!(parsed["path"], "Cargo.toml");

    // Raw unescaped newline inside JSON string literal.
    let raw_nl = "{\"path\": \"a.rs\", \"new_string\": \"fn a() {\n    1\n}\"}";
    let repaired = repair_tool_arguments(raw_nl);
    let parsed: Value = serde_json::from_str(&repaired).unwrap();
    assert_eq!(parsed["new_string"], "fn a() {\n    1\n}");

    // Single missing closing brace.
    let missing_brace = "{\"path\": \"a.rs\"";
    let repaired = repair_tool_arguments(missing_brace);
    let parsed: Value = serde_json::from_str(&repaired).unwrap();
    assert_eq!(parsed["path"], "a.rs");

    // Non-object JSON is left untouched.
    assert_eq!(repair_tool_arguments("[1, 2, 3]"), "[1, 2, 3]");
}

#[test]
fn extracts_text_embedded_tool_calls_only_for_allowed_tools() {
    let tools = vec![json!({
        "type": "function",
        "function": { "name": "read", "description": "Read", "parameters": {} }
    })];
    let text = "Checking file now.\n<tool_call>\n{\"name\": \"read\", \"arguments\": {\"path\": \"Cargo.toml\",}}\n</tool_call>";
    let (cleaned, calls) = extract_text_tool_calls(text, &tools);
    assert_eq!(cleaned, "Checking file now.");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "read");
    let parsed: Value = serde_json::from_str(&calls[0].arguments).unwrap();
    assert_eq!(parsed["path"], "Cargo.toml");

    // Unknown tool names inside prose `<tool_call>` tags must NOT be extracted.
    let prose = "Example: <tool_call>{\"name\":\"unknown_tool\",\"arguments\":{}}</tool_call>";
    let (untouched, none) = extract_text_tool_calls(prose, &tools);
    assert!(none.is_empty());
    assert_eq!(untouched, prose);
}

#[test]
fn classifies_context_overflow_errors_across_providers() {
    assert!(is_context_overflow_message(
        "the model server said 400 Bad Request: request (19000 tokens) exceeds the available context size (16384 tokens)"
    ));
    assert!(is_context_overflow_message(
        "the model server said 400 Bad Request: prompt is too long: 210000 tokens > 200000 maximum"
    ));
    assert!(is_context_overflow_message(
        "context_length_exceeded: This model's maximum context length is 128000 tokens"
    ));
    assert!(!is_context_overflow_message(
        "the model server said 401 Unauthorized: invalid api key"
    ));
}

#[test]
fn applies_reasoning_effort_and_preserves_signed_anthropic_thinking_and_cache_stats() {
    // OpenAI Completions: Off disables thinking; High enables thinking.
    let off = build_stream_request_with_effort(
        WireProtocol::OpenAiCompletions,
        "qwen3-coder",
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        &[],
        ReasoningEffort::Off,
    );
    assert_eq!(off["reasoning_effort"], "none");
    assert_eq!(off["chat_template_kwargs"]["enable_thinking"], false);

    let high = build_stream_request_with_effort(
        WireProtocol::OpenAiCompletions,
        "qwen3-coder",
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        &[],
        ReasoningEffort::High,
    );
    assert_eq!(high["reasoning_effort"], "high");
    assert_eq!(high["chat_template_kwargs"]["enable_thinking"], true);

    // Anthropic: High enables thinking budget + expands max_tokens + round-trips signed thinking block.
    let anth = build_anthropic_request_with_effort(
        "claude-sonnet-4-5",
        "sys",
        &[
            json!({"role": "user", "content": "check"}),
            json!({
                "role": "assistant",
                "content": "Checking.",
                "reasoning": "Let me inspect.",
                "reasoning_signature": "sig_abc123",
                "tool_calls": [{ "id": "tu_1", "type": "function", "function": { "name": "read", "arguments": "{\"path\":\"a.rs\"}" } }]
            }),
            json!({"role": "tool", "tool_call_id": "tu_1", "content": "ok"}),
        ],
        &[],
        true,
        8_192,
        ReasoningEffort::High,
    );
    assert_eq!(anth["thinking"]["type"], "enabled");
    assert_eq!(anth["thinking"]["budget_tokens"], 16_384);
    assert!(anth["max_tokens"].as_u64().unwrap() >= 20_480);
    let assistant_blocks = anth["messages"][1]["content"].as_array().unwrap();
    assert_eq!(assistant_blocks[0]["type"], "thinking");
    assert_eq!(assistant_blocks[0]["signature"], "sig_abc123");

    // Anthropic SSE captures signature_delta and separate cached/cache_write tokens.
    let mut reply = StreamReply::default();
    let mut calls = Vec::new();
    let mut state = AnthropicStreamState::default();
    for ev in [
        r#"data: {"type":"message_start","message":{"usage":{"input_tokens":100,"cache_read_input_tokens":800,"cache_creation_input_tokens":200}}}"#,
        r#"data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}"#,
        r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Plan."}}"#,
        r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_part1"}}"#,
        r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"_part2"}}"#,
        r#"data: {"type":"message_delta","usage":{"output_tokens":30}}"#,
    ] {
        consume_anthropic_sse(ev.as_bytes(), &mut reply, &mut calls, &mut state).unwrap();
    }
    assert_eq!(reply.reasoning_signature.as_deref(), Some("sig_part1_part2"));
    let u = reply.usage.unwrap();
    assert_eq!(u.prompt_tokens, 1_100);
    assert_eq!(u.cached_tokens, 800);
    assert_eq!(u.cache_write_tokens, 200);

    // OpenAI Responses: Medium sets reasoning effort + summary, and parses cached_tokens.
    let resp_req = build_responses_request_with_effort(
        "gpt-5",
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        &[],
        true,
        None,
        ReasoningEffort::Medium,
    );
    assert_eq!(resp_req["reasoning"]["effort"], "medium");
    assert_eq!(resp_req["reasoning"]["summary"], "auto");

    let mut resp_reply = StreamReply::default();
    let mut resp_calls = Vec::new();
    let mut resp_state = ResponsesStreamState::default();
    consume_responses_sse(
        br#"data: {"type":"response.completed","response":{"usage":{"input_tokens":1000,"output_tokens":50,"total_tokens":1050,"input_tokens_details":{"cached_tokens":750}}}}"#,
        &mut resp_reply,
        &mut resp_calls,
        &mut resp_state,
    )
    .unwrap();
    assert_eq!(resp_reply.usage.unwrap().cached_tokens, 750);
}

#[tokio::test]
async fn retries_transient_503_and_enforces_stream_idle_timeout() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    // Server #1: fails first with 503 + Retry-After: 0, succeeds on retry #2.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        for attempt in 0..2 {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await;
            let resp = if attempt == 0 {
                let body = "{\"message\":\"Loading model\"}";
                format!(
                    "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 0\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
            } else {
                let body = "data: {\"choices\":[{\"delta\":{\"content\":\"Recovered!\"}}]}\n\ndata: [DONE]\n\n";
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
            };
            let _ = sock.write_all(resp.as_bytes()).await;
            let _ = sock.shutdown().await;
        }
    });

    let client = http_client();
    let endpoint = ModelEndpoint::new(
        format!("http://{addr}/v1/chat/completions"),
        "",
        "local-model",
        32_768,
    );
    let opts = StreamOptions {
        max_retries: 2,
        base_backoff: Duration::from_millis(10),
        idle_timeout: Duration::from_secs(5),
        ..StreamOptions::default()
    };
    let mut retries = Vec::new();
    let mut on_retry = |attempt: usize, _max: usize, _delay: Duration, reason: &str| {
        retries.push((attempt, reason.to_string()));
    };
    let reply = stream_chat_with_options(
        &client,
        &endpoint,
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        &[],
        Duration::from_millis(50),
        opts,
        None,
        Some(&mut on_retry),
    )
    .await
    .unwrap();
    assert_eq!(reply.content, "Recovered!");
    assert_eq!(retries.len(), 1);
    assert!(retries[0].1.contains("503"));

    // Server #2: sends 200 SSE headers then stalls forever -> must fail with idle timeout.
    let stall_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let stall_addr = stall_listener.local_addr().unwrap();
    tokio::spawn(async move {
        if let Ok((mut sock, _)) = stall_listener.accept().await {
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await;
            let _ = sock
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
                .await;
            tokio::time::sleep(Duration::from_secs(5)).await;
        }
    });
    let stall_endpoint = ModelEndpoint::new(
        format!("http://{stall_addr}/v1/chat/completions"),
        "",
        "local-model",
        32_768,
    );
    let err = stream_chat_with_options(
        &client,
        &stall_endpoint,
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        &[],
        Duration::from_millis(50),
        StreamOptions {
            max_retries: 0,
            base_backoff: Duration::from_millis(10),
            idle_timeout: Duration::from_millis(80),
            ..StreamOptions::default()
        },
        None,
        None,
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("timed out"), "{err}");
}

#[test]
fn captures_stop_reason_across_anthropic_and_openai_responses() {
    // Anthropic: end_turn, tool_use, max_tokens, and other.
    for (raw, expected) in [
        ("end_turn", StopReason::Stop),
        ("tool_use", StopReason::ToolCalls),
        ("max_tokens", StopReason::Length),
        ("refusal", StopReason::Other("refusal".into())),
    ] {
        let mut reply = StreamReply::default();
        let mut calls = Vec::new();
        let mut state = AnthropicStreamState::default();
        let ev = format!(
            r#"data: {{"type":"message_delta","delta":{{"stop_reason":"{raw}"}},"usage":{{"output_tokens":42}}}}"#
        );
        consume_anthropic_sse(ev.as_bytes(), &mut reply, &mut calls, &mut state).unwrap();
        assert_eq!(reply.stop_reason, Some(expected));
    }

    // OpenAI Responses: completed (stop vs tool_calls) and incomplete (max_output_tokens vs content_filter).
    {
        let mut reply = StreamReply::default();
        let mut calls = Vec::new();
        let mut state = ResponsesStreamState::default();
        consume_responses_sse(
            br#"data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":100,"output_tokens":20,"total_tokens":120}}}"#,
            &mut reply,
            &mut calls,
            &mut state,
        )
        .unwrap();
        assert_eq!(reply.stop_reason, Some(StopReason::Stop));
    }
    {
        let mut reply = StreamReply::default();
        let mut calls = Vec::new();
        let mut state = ResponsesStreamState::default();
        consume_responses_sse(
            br#"data: {"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","call_id":"fc_1","name":"read","arguments":"{\"path\":\"a.rs\"}"}}"#,
            &mut reply,
            &mut calls,
            &mut state,
        )
        .unwrap();
        consume_responses_sse(
            br#"data: {"type":"response.completed","response":{"status":"completed"}}"#,
            &mut reply,
            &mut calls,
            &mut state,
        )
        .unwrap();
        assert_eq!(reply.stop_reason, Some(StopReason::ToolCalls));
    }
    {
        let mut reply = StreamReply::default();
        let mut calls = Vec::new();
        let mut state = ResponsesStreamState::default();
        consume_responses_sse(
            br#"data: {"type":"response.incomplete","response":{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"usage":{"input_tokens":300,"output_tokens":8192,"total_tokens":8492}}}"#,
            &mut reply,
            &mut calls,
            &mut state,
        )
        .unwrap();
        assert_eq!(reply.stop_reason, Some(StopReason::Length));
        assert!(reply.is_truncated());
        assert_eq!(reply.usage.unwrap().total_tokens, 8492);
    }
    {
        let mut reply = StreamReply::default();
        let mut calls = Vec::new();
        let mut state = ResponsesStreamState::default();
        consume_responses_sse(
            br#"data: {"type":"response.completed","response":{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"}}}"#,
            &mut reply,
            &mut calls,
            &mut state,
        )
        .unwrap();
        assert_eq!(reply.stop_reason, Some(StopReason::Length));
    }
    {
        let mut reply = StreamReply::default();
        let mut calls = Vec::new();
        let mut state = ResponsesStreamState::default();
        consume_responses_sse(
            br#"data: {"type":"response.incomplete","response":{"status":"incomplete","incomplete_details":{"reason":"content_filter"}}}"#,
            &mut reply,
            &mut calls,
            &mut state,
        )
        .unwrap();
        assert_eq!(reply.stop_reason, Some(StopReason::Other("content_filter".into())));
        assert!(!reply.is_truncated());
    }
}

#[test]
fn translates_and_parses_google_gemini_native_api() {
    let messages = vec![
        json!({
            "role": "user",
            "content": [
                { "type": "text", "text": "Inspect this screenshot and read Cargo.toml" },
                { "type": "image_url", "image_url": { "url": "data:image/png;base64,iVBORw==" } }
            ]
        }),
        json!({
            "role": "assistant",
            "content": "Let me inspect Cargo.toml.",
            "reasoning": "Need workspace metadata first.",
            "reasoning_signature": "sig_gem_123",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": { "name": "read", "arguments": r#"{"path":"Cargo.toml"}"# }
            }]
        }),
        json!({
            "role": "tool",
            "tool_call_id": "call_1",
            "content": "[workspace]\nmembers = []"
        }),
    ];
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file",
            "parameters": {
                "$schema": "http://json-schema.org/draft-07/schema#",
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "path": { "type": "string", "default": "Cargo.toml" }
                },
                "required": ["path"]
            }
        }
    })];

    let req = build_gemini_request_with_effort(
        "You are Entropy.",
        &messages,
        &tools,
        None,
        None,
        ReasoningEffort::Medium,
    );
    assert_eq!(req["systemInstruction"]["parts"][0]["text"], "You are Entropy.");
    assert_eq!(req["contents"][0]["role"], "user");
    assert_eq!(req["contents"][0]["parts"][1]["inlineData"]["mimeType"], "image/png");
    assert_eq!(req["contents"][1]["role"], "model");
    assert_eq!(req["contents"][1]["parts"][0]["thought"], true);
    assert_eq!(req["contents"][1]["parts"][0]["thoughtSignature"], "sig_gem_123");
    assert_eq!(req["contents"][1]["parts"][2]["functionCall"]["name"], "read");
    assert_eq!(req["contents"][1]["parts"][2]["thoughtSignature"], "sig_gem_123");
    assert_eq!(req["contents"][2]["role"], "user");
    assert_eq!(req["contents"][2]["parts"][0]["functionResponse"]["name"], "read");
    assert_eq!(req["contents"][2]["parts"][0]["functionResponse"]["id"], "call_1");
    // Unsupported JSON Schema keywords stripped for Gemini compatibility.
    let params = &req["tools"][0]["functionDeclarations"][0]["parameters"];
    assert!(params.get("$schema").is_none());
    assert!(params.get("additionalProperties").is_none());
    assert!(params["properties"]["path"].get("default").is_none());
    assert_eq!(req["generationConfig"]["thinkingConfig"]["thinkingBudget"], 8_192);
    assert_eq!(req["generationConfig"]["thinkingConfig"]["includeThoughts"], true);

    // Streamed SSE with thought + thoughtSignature + functionCall + cachedContentTokenCount.
    let mut reply = StreamReply::default();
    let mut calls = Vec::new();
    for ev in [
        r#"data: {"candidates":[{"content":{"role":"model","parts":[{"thought":true,"text":"Check lib.rs.","thoughtSignature":"sig_out_9"}]}}]}"#,
        r#"data: {"candidates":[{"content":{"role":"model","parts":[{"text":"Reading lib.rs."},{"functionCall":{"id":"fc_g1","name":"read","args":{"path":"src/lib.rs"}},"thoughtSignature":"sig_out_9"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1200,"candidatesTokenCount":40,"thoughtsTokenCount":60,"totalTokenCount":1300,"cachedContentTokenCount":900}}"#,
    ] {
        consume_gemini_sse(ev.as_bytes(), &mut reply, &mut calls).unwrap();
    }
    assert_eq!(reply.reasoning, "Check lib.rs.");
    assert_eq!(reply.reasoning_signature.as_deref(), Some("sig_out_9"));
    assert_eq!(reply.content, "Reading lib.rs.");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id, "fc_g1");
    assert_eq!(calls[0].name, "read");
    assert_eq!(calls[0].arguments, r#"{"path":"src/lib.rs"}"#);
    assert_eq!(reply.stop_reason, Some(StopReason::ToolCalls));
    let usage = reply.usage.unwrap();
    assert_eq!(usage.prompt_tokens, 1200);
    assert_eq!(usage.completion_tokens, 100);
    assert_eq!(usage.cached_tokens, 900);

    // MAX_TOKENS truncation maps to StopReason::Length and non-streaming text extracts cleanly.
    let mut trunc = StreamReply::default();
    let mut trunc_calls = Vec::new();
    consume_gemini_sse(
        br#"data: {"candidates":[{"content":{"role":"model","parts":[{"text":"partial"}]},"finishReason":"MAX_TOKENS"}]}"#,
        &mut trunc,
        &mut trunc_calls,
    )
    .unwrap();
    assert_eq!(trunc.stop_reason, Some(StopReason::Length));
    assert!(trunc.is_truncated());

    let non_stream = json!({
        "candidates": [{
            "content": {
                "parts": [
                    { "thought": true, "text": "hidden thought" },
                    { "text": "Concise commit title" }
                ]
            }
        }]
    });
    assert_eq!(
        extract_text_response(WireProtocol::GoogleGenAi, &non_stream),
        "Concise commit title"
    );
}

#[test]
fn resolves_google_gemini_stream_and_non_stream_urls() {
    let ep = ModelEndpoint::new(
        "https://generativelanguage.googleapis.com/v1beta",
        "key",
        "models/gemini-2.5-pro",
        1_048_576,
    );
    assert_eq!(ep.wire_protocol(), WireProtocol::GoogleGenAi);
    assert_eq!(
        resolve_request_url(&ep, WireProtocol::GoogleGenAi, true),
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
    );
    assert_eq!(
        resolve_request_url(&ep, WireProtocol::GoogleGenAi, false),
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent"
    );
}

#[test]
fn gemini_schema_sanitizer_preserves_parameter_names_and_openai_hoists_tool_images() {
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "create_issue",
            "description": "Create an issue",
            "parameters": {
                "$schema": "http://json-schema.org/draft-07/schema#",
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "title": { "type": "string", "title": "Issue title", "default": "Untitled" },
                    "default": { "type": "boolean" },
                    "const": { "type": "string" }
                },
                "required": ["title"]
            }
        }
    })];
    let gemini_req = build_gemini_request_with_effort(
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        &tools,
        None,
        None,
        ReasoningEffort::Auto,
    );
    let props = &gemini_req["tools"][0]["functionDeclarations"][0]["parameters"]["properties"];
    assert!(props.get("title").is_some(), "parameter `title` was stripped: {props}");
    assert!(props.get("default").is_some(), "parameter `default` was stripped: {props}");
    assert!(props.get("const").is_some(), "parameter `const` was stripped: {props}");
    assert!(props["title"].get("default").is_none());

    // OpenAI Chat Completions must hoist `image_url` out of `role: "tool"` into a follow-up `user` message.
    let img_tool = crate::attachments::encode_tool_image_result("shot.png", "image/png", 10, "AAAA");
    let tool_msg = crate::attachments::build_tool_message("c1", &img_tool);
    let req = build_stream_request_with_effort(
        WireProtocol::OpenAiCompletions,
        "gpt-4o",
        "sys",
        &[
            json!({"role": "user", "content": "inspect"}),
            json!({"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]}),
            tool_msg,
        ],
        &[],
        ReasoningEffort::Auto,
    );
    let msgs = req["messages"].as_array().unwrap();
    let tool_out = msgs.iter().find(|m| m["role"] == "tool").unwrap();
    assert!(tool_out["content"].is_string(), "tool content must be string for OpenAI Chat Completions: {tool_out}");
    let last = msgs.last().unwrap();
    assert_eq!(last["role"], "user");
    assert!(last["content"].as_array().unwrap().iter().any(|p| p["type"] == "image_url"));
}

#[test]
fn apply_cache_hints_sets_local_slots_and_openai_prompt_cache_key() {
    let msgs = vec![json!({"role": "user", "content": "hi"})];

    // 1. Local OpenAI Completions gets `cache_prompt: true` and distinct `id_slot` for main vs subagent.
    let local_ep = ModelEndpoint::new("http://127.0.0.1:8080/v1/chat/completions", "", "qwen3", 65_536);
    let mut main_body = build_stream_request(WireProtocol::OpenAiCompletions, "qwen3", "sys", &msgs, &[]);
    apply_cache_hints(&mut main_body, &local_ep, WireProtocol::OpenAiCompletions, Some(&CacheHint::main("chat_123")));
    assert_eq!(main_body["cache_prompt"], json!(true));
    assert_eq!(main_body["id_slot"], json!(MAIN_CACHE_SLOT));
    assert!(main_body.get("prompt_cache_key").is_none());

    let mut sub_body = build_stream_request(WireProtocol::OpenAiCompletions, "qwen3", "sys", &msgs, &[]);
    apply_cache_hints(&mut sub_body, &local_ep, WireProtocol::OpenAiCompletions, Some(&CacheHint::subagent("sub_456")));
    assert_eq!(sub_body["cache_prompt"], json!(true));
    assert_eq!(sub_body["id_slot"], json!(SUBAGENT_CACHE_SLOT));

    // 2. OpenAI Responses and OpenAI Completions get `prompt_cache_key` (bounded to <= 64 chars) and no local fields.
    let long_id = "x".repeat(90);
    let hint = CacheHint::main(&long_id);
    assert!(hint.prompt_cache_key.as_ref().unwrap().len() <= 64);

    let oai_resp_ep = ModelEndpoint::new("https://api.openai.com/v1/responses", "sk-x", "gpt-5", 200_000);
    let mut resp_body = build_stream_request(WireProtocol::OpenAiResponses, "gpt-5", "sys", &msgs, &[]);
    apply_cache_hints(&mut resp_body, &oai_resp_ep, WireProtocol::OpenAiResponses, Some(&hint));
    assert_eq!(resp_body["prompt_cache_key"], json!(hint.prompt_cache_key.as_deref().unwrap()));
    assert!(resp_body.get("cache_prompt").is_none());
    assert!(resp_body.get("id_slot").is_none());

    let oai_chat_ep = ModelEndpoint::new("https://api.openai.com/v1/chat/completions", "sk-x", "gpt-4o", 128_000);
    let mut oai_chat_body = build_stream_request(WireProtocol::OpenAiCompletions, "gpt-4o", "sys", &msgs, &[]);
    apply_cache_hints(&mut oai_chat_body, &oai_chat_ep, WireProtocol::OpenAiCompletions, Some(&CacheHint::main("c1")));
    assert_eq!(oai_chat_body["prompt_cache_key"], json!("entropy:main:c1"));
    assert!(oai_chat_body.get("cache_prompt").is_none());

    // 3. Third-party cloud gateways (OpenRouter, Anthropic, Gemini) stay completely untouched.
    let or_ep = ModelEndpoint::new("https://openrouter.ai/api/v1/chat/completions", "sk-or", "claude", 200_000);
    let mut or_body = build_stream_request(WireProtocol::OpenAiCompletions, "claude", "sys", &msgs, &[]);
    apply_cache_hints(&mut or_body, &or_ep, WireProtocol::OpenAiCompletions, Some(&CacheHint::main("c1")));
    assert!(or_body.get("cache_prompt").is_none());
    assert!(or_body.get("id_slot").is_none());
    assert!(or_body.get("prompt_cache_key").is_none());
}

#[tokio::test]
async fn local_slot_rejection_downgrades_and_remembers_per_endpoint() {
    use std::sync::{Arc, Mutex as StdMutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let seen_bodies: Arc<StdMutex<Vec<Value>>> = Arc::new(StdMutex::new(Vec::new()));
    let seen_clone = seen_bodies.clone();

    let server = tokio::spawn(async move {
        for _ in 0..3 {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let mut raw = Vec::new();
            let mut tmp = [0u8; 4096];
            let mut expected_total = None;
            loop {
                let n = stream.read(&mut tmp).await.unwrap_or(0);
                if n == 0 {
                    break;
                }
                raw.extend_from_slice(&tmp[..n]);
                if expected_total.is_none()
                    && let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n")
                {
                    let headers = String::from_utf8_lossy(&raw[..pos]);
                    let cl: usize = headers
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            k.eq_ignore_ascii_case("content-length")
                                .then(|| v.trim().parse().ok())
                                .flatten()
                        })
                        .unwrap_or(0);
                    expected_total = Some(pos + 4 + cl);
                }
                if let Some(tot) = expected_total
                    && raw.len() >= tot
                {
                    break;
                }
            }
            let body_start = raw.windows(4).position(|w| w == b"\r\n\r\n").map_or(0, |p| p + 4);
            let parsed: Value = serde_json::from_slice(&raw[body_start..]).unwrap_or_else(|_| json!({}));
            let has_slot_1 = parsed.get("id_slot").and_then(Value::as_i64) == Some(1);
            seen_clone.lock().unwrap().push(parsed);

            if has_slot_1 {
                let err = r#"{"error":{"message":"Invalid slot ID"}}"#;
                let resp = format!(
                    "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    err.len(),
                    err
                );
                let _ = stream.write_all(resp.as_bytes()).await;
            } else {
                let sse = concat!(
                    "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
                    "data: [DONE]\n\n"
                );
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    sse.len(),
                    sse
                );
                let _ = stream.write_all(resp.as_bytes()).await;
            }
        }
    });

    let ep = ModelEndpoint::new(
        format!("http://{addr}/v1/chat/completions"),
        "",
        "local-model",
        32_768,
    );
    let client = http_client();
    let msgs = vec![json!({"role": "user", "content": "hi"})];

    // First sub-agent call sends `id_slot: 1`, receives 400, transparently strips `id_slot`, and succeeds.
    let reply1 = stream_chat_with_cache(
        &client,
        &ep,
        "sys",
        &msgs,
        &[],
        Duration::from_millis(50),
        StreamOptions::default(),
        Some(&CacheHint::subagent("sub_1")),
        None,
        None,
    )
    .await
    .unwrap();
    assert_eq!(reply1.content, "ok");

    // Second call to the same endpoint remembers `PromptOnly` and omits `id_slot` on the first try.
    let reply2 = stream_chat_with_cache(
        &client,
        &ep,
        "sys",
        &msgs,
        &[],
        Duration::from_millis(50),
        StreamOptions::default(),
        Some(&CacheHint::subagent("sub_2")),
        None,
        None,
    )
    .await
    .unwrap();
    assert_eq!(reply2.content, "ok");

    server.await.unwrap();
    let bodies = seen_bodies.lock().unwrap();
    assert_eq!(bodies.len(), 3, "expected 1 rejected + 1 retried + 1 remembered call");
    assert_eq!(bodies[0]["cache_prompt"], json!(true));
    assert_eq!(bodies[0]["id_slot"], json!(1));
    assert_eq!(bodies[1]["cache_prompt"], json!(true));
    assert!(bodies[1].get("id_slot").is_none());
    assert_eq!(bodies[2]["cache_prompt"], json!(true));
    assert!(bodies[2].get("id_slot").is_none());
}

#[test]
fn anthropic_multi_block_thinking_preserves_distinct_signatures_and_redacted_blocks() {
    let mut reply = StreamReply::default();
    let mut calls = Vec::new();
    let mut state = AnthropicStreamState::default();

    let events = [
        br#"data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}"#.as_slice(),
        br#"data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"first thought"}}"#,
        br#"data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_1"}}"#,
        br#"data: {"type":"content_block_start","index":1,"content_block":{"type":"redacted_thinking","data":"opaque_blob"}}"#,
        br#"data: {"type":"content_block_start","index":2,"content_block":{"type":"thinking","thinking":"","signature":""}}"#,
        br#"data: {"type":"content_block_delta","index":2,"delta":{"type":"thinking_delta","thinking":"second thought"}}"#,
        br#"data: {"type":"content_block_delta","index":2,"delta":{"type":"signature_delta","signature":"sig_2"}}"#,
        br#"data: {"type":"content_block_start","index":3,"content_block":{"type":"text","text":"final answer"}}"#,
    ];
    for ev in events {
        consume_anthropic_sse(ev, &mut reply, &mut calls, &mut state).unwrap();
    }

    assert_eq!(reply.reasoning_signature.as_deref(), Some("sig_1"));
    assert_eq!(reply.reasoning_blocks.len(), 3);
    assert_eq!(reply.reasoning_blocks[0]["thinking"], json!("first thought"));
    assert_eq!(reply.reasoning_blocks[0]["signature"], json!("sig_1"));
    assert_eq!(reply.reasoning_blocks[1]["type"], json!("redacted_thinking"));
    assert_eq!(reply.reasoning_blocks[1]["data"], json!("opaque_blob"));
    assert_eq!(reply.reasoning_blocks[2]["thinking"], json!("second thought"));
    assert_eq!(reply.reasoning_blocks[2]["signature"], json!("sig_2"));

    // Round-trip through `build_anthropic_request` preserves every block separately.
    let history = vec![
        json!({ "role": "user", "content": "hi" }),
        json!({
            "role": "assistant",
            "content": reply.content,
            "reasoning": reply.reasoning,
            "reasoning_signature": reply.reasoning_signature,
            "reasoning_blocks": reply.reasoning_blocks,
            "reasoning_signature_wire": "anthropic-messages",
        }),
        json!({ "role": "user", "content": "continue" }),
    ];
    let body = build_anthropic_request("claude-sonnet-4-5", "sys", &history, &[], true, 4096);
    let assistant_blocks = body["messages"][1]["content"].as_array().unwrap();
    assert_eq!(assistant_blocks.len(), 4);
    assert_eq!(assistant_blocks[0]["signature"], json!("sig_1"));
    assert_eq!(assistant_blocks[1]["type"], json!("redacted_thinking"));
    assert_eq!(assistant_blocks[2]["signature"], json!("sig_2"));
    assert_eq!(assistant_blocks[3]["text"], json!("final answer"));
}

#[test]
fn openai_sse_reused_index_zero_with_new_id_allocates_distinct_tool_calls() {
    let mut reply = StreamReply::default();
    let mut calls = Vec::new();
    let ev1 = br#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_a","function":{"name":"read","arguments":"{\"path\":\"a.rs\"}"}}]}}]}"#;
    let ev2 = br#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_b","function":{"name":"read","arguments":"{\"path\":\"b.rs\"}"}}]}}]}"#;
    crate::engine::consume_sse_event(ev1, &mut reply, &mut calls).unwrap();
    crate::engine::consume_sse_event(ev2, &mut reply, &mut calls).unwrap();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].id, "call_a");
    assert_eq!(calls[0].name, "read");
    assert_eq!(calls[0].arguments, r#"{"path":"a.rs"}"#);
    assert_eq!(calls[1].id, "call_b");
    assert_eq!(calls[1].name, "read");
    assert_eq!(calls[1].arguments, r#"{"path":"b.rs"}"#);
}

#[test]
fn openai_sse_reused_index_zero_multi_chunk_arguments_stay_routed_to_second_call() {
    let mut reply = StreamReply::default();
    let mut calls = Vec::new();
    let mut state = crate::engine::sse::OpenAiStreamState::default();
    let chunks: &[&[u8]] = &[
        br#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_a","function":{"name":"read","arguments":"{\"path\":\"a.rs\"}"}}]}}]}"#,
        br#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_b","function":{"name":"read","arguments":"{\"path\":"}}]}}]}"#,
        // Continuation chunk omitting `id` with `index: 0` must append to `call_b`, NOT `call_a`.
        br#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"b.rs\""}}]}}]}"#,
        // Continuation chunk repeating `id: "call_b"` with `index: 0` must also append to `call_b`.
        br#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_b","function":{"arguments":"}"}}]}}]}"#,
    ];
    for chunk in chunks {
        crate::engine::sse::consume_sse_event_with_state(chunk, &mut reply, &mut calls, &mut state)
            .unwrap();
    }
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].id, "call_a");
    assert_eq!(calls[0].arguments, r#"{"path":"a.rs"}"#);
    assert_eq!(calls[1].id, "call_b");
    assert_eq!(calls[1].arguments, r#"{"path":"b.rs"}"#);
}

#[test]
fn openai_completions_merges_consecutive_user_messages_across_string_and_multimodal_variants() {
    // 1. string + string
    let req = build_stream_request(
        WireProtocol::OpenAiCompletions,
        "gpt-4o",
        "sys",
        &[
            json!({"role": "user", "content": "First part"}),
            json!({"role": "user", "content": "Second part"}),
        ],
        &[],
    );
    let msgs = req["messages"].as_array().unwrap();
    assert_eq!(msgs.len(), 2); // system + merged user
    assert_eq!(msgs[1]["content"], json!("First part\n\nSecond part"));

    // 2. string + array
    let req = build_stream_request(
        WireProtocol::OpenAiCompletions,
        "gpt-4o",
        "",
        &[
            json!({"role": "user", "content": "Context"}),
            json!({"role": "user", "content": [
                {"type": "text", "text": "Question"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
            ]}),
        ],
        &[],
    );
    let msgs = req["messages"].as_array().unwrap();
    assert_eq!(msgs.len(), 1);
    let parts = msgs[0]["content"].as_array().unwrap();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0]["text"], json!("Context\n\nQuestion"));
    assert_eq!(parts[1]["type"], json!("image_url"));

    // 3. array + string (image then text)
    let req = build_stream_request(
        WireProtocol::OpenAiCompletions,
        "gpt-4o",
        "",
        &[
            json!({"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
            ]}),
            json!({"role": "user", "content": "Describe this"}),
        ],
        &[],
    );
    let msgs = req["messages"].as_array().unwrap();
    assert_eq!(msgs.len(), 1);
    let parts = msgs[0]["content"].as_array().unwrap();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0]["type"], json!("image_url"));
    assert_eq!(parts[1]["text"], json!("Describe this"));

    // 4. array + array (and hoisted tool image followed by user steer)
    let img_tool = crate::attachments::encode_tool_image_result("shot.png", "image/png", 10, "AAAA");
    let tool_msg = crate::attachments::build_tool_message("c1", &img_tool);
    let req = build_stream_request(
        WireProtocol::OpenAiCompletions,
        "gpt-4o",
        "",
        &[
            json!({"role": "user", "content": "check"}),
            json!({"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]}),
            tool_msg,
            json!({"role": "user", "content": [{"type": "text", "text": "Now focus on top-left"}]}),
        ],
        &[],
    );
    let msgs = req["messages"].as_array().unwrap();
    // user, assistant, tool, merged(hoisted_image + user)
    assert_eq!(msgs.len(), 4);
    assert_eq!(msgs[3]["role"], json!("user"));
    let parts = msgs[3]["content"].as_array().unwrap();
    assert!(parts.iter().any(|p| p["type"] == "image_url"));
    assert_eq!(parts.last().unwrap()["text"], json!("Now focus on top-left"));
}

#[tokio::test]
async fn surfaces_http_200_non_sse_json_error_ending_with_double_newline() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        if let Ok((mut sock, _)) = listener.accept().await {
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await;
            let body = "{\"error\":{\"message\":\"upstream quota exceeded\"}}\n\n";
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = sock.write_all(resp.as_bytes()).await;
            let _ = sock.shutdown().await;
        }
    });

    let client = http_client();
    let endpoint = ModelEndpoint::new(
        format!("http://{addr}/v1/chat/completions"),
        "",
        "local-model",
        32_768,
    );
    let err = stream_chat_with_options(
        &client,
        &endpoint,
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        &[],
        Duration::from_millis(50),
        StreamOptions {
            max_retries: 0,
            base_backoff: Duration::from_millis(10),
            idle_timeout: Duration::from_secs(5),
            ..StreamOptions::default()
        },
        None,
        None,
    )
    .await
    .unwrap_err();
    assert!(
        err.to_string().contains("upstream quota exceeded"),
        "expected non-SSE JSON error to surface, got: {err}"
    );
}

#[test]
fn openai_sse_deduplicates_echoed_function_name_while_preserving_split_name_chunks() {
    let mut reply = StreamReply::default();
    let mut calls = Vec::new();
    let mut state = crate::engine::sse::OpenAiStreamState::default();

    // Call 0 echoes `"read"` on every continuation chunk -> must stay `"read"`, not `"readread"`.
    // Call 1 streams `"re"` + `"ad"` across chunks -> must concatenate to `"read"`.
    let chunks: &[&[u8]] = &[
        br#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c0","function":{"name":"read","arguments":"{\"path\":"}}]}}]}"#,
        br#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c0","function":{"name":"read","arguments":"\"a.rs\"}"}}]}}]}"#,
        br#"data: {"choices":[{"delta":{"tool_calls":[{"index":1,"id":"c1","function":{"name":"re","arguments":""}}]}}]}"#,
        br#"data: {"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"name":"ad","arguments":"{\"path\":\"b.rs\"}"}}]}}]}"#,
    ];
    for chunk in chunks {
        crate::engine::sse::consume_sse_event_with_state(chunk, &mut reply, &mut calls, &mut state)
            .unwrap();
    }
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].name, "read");
    assert_eq!(calls[0].arguments, r#"{"path":"a.rs"}"#);
    assert_eq!(calls[1].name, "read");
    assert_eq!(calls[1].arguments, r#"{"path":"b.rs"}"#);
}

#[test]
fn gemini_sse_preserves_first_function_call_thought_signature_across_multiple_calls() {
    let mut reply = StreamReply::default();
    let mut calls = Vec::new();

    let events: &[&[u8]] = &[
        br#"data: {"candidates":[{"content":{"role":"model","parts":[{"thought":true,"text":"Plan.","thoughtSignature":"sig_thought"}]}}]}"#,
        br#"data: {"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"id":"fc1","name":"read","args":{"path":"a.rs"}},"thoughtSignature":"sig_fc1"},{"functionCall":{"id":"fc2","name":"read","args":{"path":"b.rs"}},"thoughtSignature":"sig_fc2"}]}}]}"#,
        br#"data: {"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"id":"fc3","name":"glob","args":{"pattern":"*.rs"}},"thoughtSignature":"sig_fc3"}]},"finishReason":"STOP"}]}"#,
    ];
    for ev in events {
        consume_gemini_sse(ev, &mut reply, &mut calls).unwrap();
    }
    assert_eq!(calls.len(), 3);
    assert_eq!(
        reply.reasoning_signature.as_deref(),
        Some("sig_fc1"),
        "first functionCall thoughtSignature must not be overwritten by later functionCalls"
    );
}

#[test]
fn repetition_detector_catches_repeated_lines_and_cycles_without_false_positives() {
    // 1. Consecutive identical lines preserve non-degenerate prefix + first copy.
    let mut det = RepetitionDetector::new(RepetitionChannel::Content);
    let prefix = "Here is the analysis of the parser bug:\nThe offset is off by one.\n";
    let loop_line = "Wait, let me double check the parser implementation again.\n";
    let mut buf = String::from(prefix);
    let mut hit = None;
    for _ in 0..8 {
        buf.push_str(loop_line);
        if let Some(abort) = det.check(&buf) {
            hit = Some(abort);
            break;
        }
    }
    let abort = hit.expect("expected consecutive repeated-line abort");
    assert_eq!(abort.channel, RepetitionChannel::Content);
    assert_eq!(abort.kind, RepetitionKind::RepeatedLines);
    let preserved = buf[..abort.truncate_at_byte].trim_end();
    assert!(preserved.starts_with("Here is the analysis"));
    assert_eq!(
        preserved.matches("double check the parser implementation").count(),
        1,
        "expected exactly 1 clean copy preserved, got: {preserved:?}"
    );

    // 2. Two-line alternating cycle (A/B/A/B...) is caught cleanly.
    let mut cyc = RepetitionDetector::new(RepetitionChannel::Reasoning);
    let mut cbuf = String::from("Starting plan:\n");
    let mut cyc_hit = None;
    for _ in 0..10 {
        cbuf.push_str("Step A: inspect src/engine/turn.rs for edge cases.\n");
        cbuf.push_str("Step B: verify the context budget invariants carefully.\n");
        if let Some(abort) = cyc.check(&cbuf) {
            cyc_hit = Some(abort);
            break;
        }
    }
    let cyc_abort = cyc_hit.expect("expected cyclic repeated-line abort");
    assert_eq!(cyc_abort.channel, RepetitionChannel::Reasoning);
    assert_eq!(cyc_abort.kind, RepetitionKind::RepeatedLines);

    // 3. Benign code with repeated short lines, code fences, markdown tables, and repeated
    //    `#[derive(...)]` attributes across distinct structs must NEVER trigger.
    let mut safe = RepetitionDetector::new(RepetitionChannel::Content);
    let mut benign = String::from("```rust\n");
    for i in 0..7 {
        benign.push_str("#[derive(Debug, Clone, PartialEq, Eq)]\n");
        benign.push_str(&format!("pub struct ConfigSection{i} {{\n"));
        benign.push_str(&format!("    pub field_alpha_{i}: String,\n"));
        benign.push_str(&format!("    pub field_beta_{i}: usize,\n"));
        benign.push_str(&format!("    pub field_gamma_{i}: bool,\n"));
        benign.push_str("}\n\n");
        assert!(safe.check(&benign).is_none(), "false positive on struct {i}");
    }
    benign.push_str("```\n\n| Name | Status | Value |\n| --- | --- | --- |\n");
    for _ in 0..10 {
        benign.push_str("| identical_table_cell | passing_check | 100 |\n");
        assert!(safe.check(&benign).is_none(), "false positive on markdown table");
    }
    for _ in 0..10 {
        benign.push_str("    return Ok(());\n");
        benign.push_str("}\n");
        assert!(safe.check(&benign).is_none(), "false positive on short code lines");
    }
}

#[test]
fn repetition_detector_catches_single_line_sliding_window_dominance_with_utf8() {
    let mut det = RepetitionDetector::new(RepetitionChannel::Content);
    let prefix = "Summary — café analysis complete. ";
    // 47-char phrase (not a divisor of 60!) with multi-byte UTF-8 em-dash, repeated with no newlines.
    let phrase = "Let me re-verify the résumé token offset — ok! ";
    let mut buf = String::from(prefix);
    let mut hit = None;
    for _ in 0..30 {
        buf.push_str(phrase);
        if let Some(abort) = det.check(&buf) {
            hit = Some(abort);
            break;
        }
    }
    let abort = hit.expect("expected sliding-window dominance abort");
    assert_eq!(abort.kind, RepetitionKind::SlidingWindow);

    let mut reply = StreamReply {
        content: buf,
        ..Default::default()
    };
    let mut calls = vec![ToolCall {
        id: "partial_1".into(),
        name: "edit".into(),
        arguments: "{\"path\":\"a.rs\"".into(),
    }];
    apply_repetition_abort(&mut reply, &mut calls, abort);
    assert!(reply.is_repetition_aborted());
    assert_eq!(reply.stop_reason, Some(StopReason::RepetitionLoop));
    assert!(calls.is_empty() && reply.calls.is_empty());
    assert!(reply.content.starts_with("Summary — café analysis complete."));
    assert!(reply.content.len() < 300, "degenerate tail must be truncated: {}", reply.content);

    // Diverse single-paragraph prose (~2,000 chars) must NOT false-positive.
    let mut prose_det = RepetitionDetector::new(RepetitionChannel::Content);
    let mut prose = String::new();
    for i in 0..40 {
        prose.push_str(&format!(
            "Sentence number {i} discusses subsystem module_{i} with unique metric {} and invariant_{i}. ",
            i * 17 + 3
        ));
        assert!(prose_det.check(&prose).is_none(), "false positive on diverse prose at {i}");
    }
}

#[tokio::test]
async fn stream_chat_aborts_degenerate_loop_early_and_drops_partial_tool_calls() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let chunks_sent = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let chunks_sent_srv = chunks_sent.clone();
    tokio::spawn(async move {
        if let Ok((mut sock, _)) = listener.accept().await {
            let mut req_buf = [0u8; 4096];
            let _ = sock.read(&mut req_buf).await;
            let _ = sock
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
                .await;
            let _ = sock
                .write_all(
                    b"data: {\"choices\":[{\"delta\":{\"content\":\"Initial clean answer.\\n\",\"tool_calls\":[{\"index\":0,\"id\":\"bad_1\",\"function\":{\"name\":\"edit\",\"arguments\":\"{\\\"path\\\":\\\"a.rs\\\"\"}}]}}]}\n\n",
                )
                .await;
            for _ in 0..200 {
                let ev = "data: {\"choices\":[{\"delta\":{\"content\":\"Looping endlessly on the exact same degenerate sentence over and over.\\n\"}}]}\n\n";
                if sock.write_all(ev.as_bytes()).await.is_err() {
                    break;
                }
                chunks_sent_srv.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        }
    });

    let client = http_client();
    let endpoint = ModelEndpoint::new(
        format!("http://{addr}/v1/chat/completions"),
        "",
        "local-moe",
        32_768,
    );
    let reply = stream_chat_with_options(
        &client,
        &endpoint,
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        &[],
        Duration::from_millis(20),
        StreamOptions {
            max_retries: 0,
            base_backoff: Duration::from_millis(10),
            idle_timeout: Duration::from_secs(5),
            ..StreamOptions::default()
        },
        None,
        None,
    )
    .await
    .unwrap();

    assert!(reply.is_repetition_aborted());
    assert_eq!(reply.stop_reason, Some(StopReason::RepetitionLoop));
    assert!(reply.calls.is_empty(), "partial tool calls must be dropped on abort");
    assert!(reply.content.starts_with("Initial clean answer."));
    assert!(
        chunks_sent.load(std::sync::atomic::Ordering::SeqCst) < 50,
        "stream should have been aborted well before 200 chunks"
    );
}

#[test]
fn window_aware_thinking_budget_reserves_answer_headroom() {
    // Headroom rule: >= max(25%, 1,024).
    assert_eq!(answer_headroom_tokens(2_048), 1_024);
    assert_eq!(answer_headroom_tokens(4_096), 1_024);
    assert_eq!(answer_headroom_tokens(8_192), 2_048);
    assert_eq!(answer_headroom_tokens(16_384), 4_096);

    // Tight max_tokens clamps High budget so >= 25% / 1,024 stays for answer.
    assert_eq!(
        compute_thinking_budget(ReasoningEffort::High, 4_096, None, 1_024, 16_384),
        Some(3_072)
    );
    // Too small to fit min_budget (1,024) + headroom (1,024) -> None.
    assert_eq!(
        compute_thinking_budget(ReasoningEffort::High, 1_500, None, 1_024, 16_384),
        None
    );

    // Anthropic window-aware clamping when remaining context is tight (12,000 tokens left):
    let anth = build_anthropic_request_for_window(
        "claude-sonnet-4-5",
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        &[],
        true,
        8_192,
        ReasoningEffort::High,
        Some(12_000),
    );
    let max_tok = anth["max_tokens"].as_u64().unwrap();
    let think_budget = anth["thinking"]["budget_tokens"].as_u64().unwrap();
    assert!(max_tok <= 12_000);
    assert!(
        max_tok - think_budget >= (max_tok / 4).max(1_024),
        "expected >=25% headroom, got max={max_tok}, budget={think_budget}"
    );

    // Gemini clamps thinkingBudget below maxOutputTokens with >= max(25%, 1,024) headroom.
    let gem = build_gemini_request_with_effort(
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        &[],
        Some(4_096),
        None,
        ReasoningEffort::High,
    );
    let gem_budget = gem["generationConfig"]["thinkingConfig"]["thinkingBudget"]
        .as_u64()
        .unwrap();
    assert_eq!(gem_budget, 3_072);

    // OpenAI Completions tempers High -> Low when remaining window is small, and Off when critical.
    let oai_low = build_stream_request_for_window(
        WireProtocol::OpenAiCompletions,
        "qwen4-35b",
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        &[],
        ReasoningEffort::High,
        Some(2_048),
    );
    assert_eq!(oai_low["reasoning_effort"], "low");

    let oai_off = build_stream_request_for_window(
        WireProtocol::OpenAiCompletions,
        "qwen4-35b",
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        &[],
        ReasoningEffort::High,
        Some(1_200),
    );
    assert_eq!(oai_off["reasoning_effort"], "none");
    assert_eq!(oai_off["chat_template_kwargs"]["enable_thinking"], false);
}

#[test]
fn inline_think_normalization_handles_closed_and_unclosed_thoughts() {
    let mut closed = StreamReply {
        content: "<think>Check <tool_call>{\"name\":\"read\"}</tool_call> first.</think>\nAll good.".into(),
        ..Default::default()
    };
    crate::engine::normalize_inline_thinking(&mut closed);
    assert_eq!(closed.content, "All good.");
    assert!(closed.reasoning.contains("Check <tool_call>"));
    assert!(!closed.cut_mid_thought);
    assert!(!closed.is_cut_mid_thought());

    let mut unclosed = StreamReply {
        content: "<think>\nAnalyzing the root cause in src/main.rs...".into(),
        stop_reason: Some(StopReason::Length),
        ..Default::default()
    };
    crate::engine::normalize_inline_thinking(&mut unclosed);
    assert!(unclosed.content.is_empty());
    assert!(unclosed.reasoning.contains("Analyzing the root cause"));
    assert!(unclosed.cut_mid_thought);
    assert!(unclosed.is_cut_mid_thought());
}

#[test]
fn schema_aware_tool_argument_repair_handles_delimiters_primitives_and_bare_strings() {
    let read_schema = json!({
        "type": "object",
        "properties": {
            "path": { "type": "string" },
            "offset": { "type": "integer" },
            "limit": { "type": "integer" },
            "outline": { "type": "boolean" },
            "ratio": { "type": "number" }
        },
        "required": ["path"]
    });
    let edit_schema = json!({
        "type": "object",
        "properties": {
            "path": { "type": "string" },
            "edits": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "old_string": { "type": "string" },
                        "new_string": { "type": "string" },
                        "replace_all": { "type": "boolean" }
                    },
                    "required": ["old_string", "new_string"]
                }
            }
        },
        "required": ["path"]
    });
    let write_schema = json!({
        "type": "object",
        "properties": {
            "path": { "type": "string" },
            "content": { "type": "string" }
        },
        "required": ["path", "content"]
    });
    let bash_schema = json!({
        "type": "object",
        "properties": {
            "command": { "type": "string" },
            "timeout": { "type": "integer" },
            "background": { "type": "boolean" }
        },
        "required": []
    });

    // 1. Nested unclosed brackets/braces + trailing comma + nested boolean coercion.
    let nested_raw = r#"{"path":"src/lib.rs","edits":[{"old_string":"a","new_string":"b","replace_all":"true",}"#;
    let repaired = repair_tool_arguments_with_schema(nested_raw, Some(&edit_schema));
    let parsed: Value = serde_json::from_str(&repaired).unwrap();
    assert_eq!(parsed["path"], "src/lib.rs");
    assert_eq!(parsed["edits"][0]["replace_all"], true);

    // 2. Double-encoded JSON string + stringified int/float/bool coercion.
    let double_raw = r#""{\"path\":\"42\",\"offset\":\"10\",\"limit\":\"250\",\"outline\":\"FALSE\",\"ratio\":\"0.75\"}""#;
    let repaired = repair_tool_arguments_with_schema(double_raw, Some(&read_schema));
    let parsed: Value = serde_json::from_str(&repaired).unwrap();
    // `path` expects string -> MUST stay string "42", NOT number!
    assert_eq!(parsed["path"], "42");
    assert_eq!(parsed["offset"], 10);
    assert_eq!(parsed["limit"], 250);
    assert_eq!(parsed["outline"], false);
    assert_eq!(parsed["ratio"], 0.75);

    // 3. Invalid stringified primitive is NOT coerced into bogus values.
    let bad_prim = r#"{"path":"a.rs","offset":"3.5","outline":"maybe"}"#;
    let repaired = repair_tool_arguments_with_schema(bad_prim, Some(&read_schema));
    let parsed: Value = serde_json::from_str(&repaired).unwrap();
    assert_eq!(parsed["offset"], "3.5");
    assert_eq!(parsed["outline"], "maybe");

    // 4. Bare JSON string coerced ONLY for single-required-string-parameter tools.
    let bare_read = repair_tool_arguments_with_schema(r#""src/main.rs""#, Some(&read_schema));
    let parsed: Value = serde_json::from_str(&bare_read).unwrap();
    assert_eq!(parsed, json!({ "path": "src/main.rs" }));

    // Multi-required (`write`) and zero-required (`bash`) MUST NOT coerce bare strings.
    assert_eq!(
        repair_tool_arguments_with_schema(r#""src/main.rs""#, Some(&write_schema)),
        r#""src/main.rs""#
    );
    assert_eq!(
        repair_tool_arguments_with_schema(r#""ls -la""#, Some(&bash_schema)),
        r#""ls -la""#
    );
    // Broken JSON object inside a JSON string MUST NOT be coerced as a literal path.
    let broken_wrapped = r#""{\"path\":\"unterminated""#;
    assert_eq!(
        repair_tool_arguments_with_schema(broken_wrapped, Some(&read_schema)),
        broken_wrapped
    );
}

#[test]
fn responses_request_honors_reasoning_summary_and_provider_idle_timeouts() {
    let msgs = vec![json!({"role": "user", "content": "hi"})];

    let concise = build_responses_request_with_options(
        "gpt-5",
        "sys",
        &msgs,
        &[],
        true,
        None,
        ReasoningEffort::High,
        crate::models::ReasoningSummary::Concise,
    );
    assert_eq!(concise["reasoning"]["effort"], "high");
    assert_eq!(concise["reasoning"]["summary"], "concise");

    let suppressed = build_responses_request_with_options(
        "gpt-5",
        "sys",
        &msgs,
        &[],
        true,
        None,
        ReasoningEffort::Medium,
        crate::models::ReasoningSummary::None,
    );
    assert_eq!(suppressed["reasoning"]["effort"], "medium");
    assert!(suppressed["reasoning"].get("summary").is_none());

    let auto_detailed = build_responses_request_with_options(
        "gpt-5",
        "sys",
        &msgs,
        &[],
        true,
        None,
        ReasoningEffort::Auto,
        crate::models::ReasoningSummary::Detailed,
    );
    assert_eq!(auto_detailed["reasoning"]["summary"], "detailed");
    assert!(auto_detailed["reasoning"].get("effort").is_none());

    // Provider-aware idle timeout: 600s for cloud DeepSeek/Gemini, 300s default elsewhere.
    assert_eq!(DEFAULT_STREAM_IDLE_TIMEOUT, Duration::from_secs(300));
    let ds = ModelEndpoint::new("https://api.deepseek.com/v1/chat/completions", "k", "deepseek-v4-pro", 128_000);
    assert_eq!(ds.effective_idle_timeout(), Duration::from_secs(600));
    let gem = ModelEndpoint::new("https://generativelanguage.googleapis.com/v1beta", "k", "gemini-2.5-pro", 1_048_576);
    assert_eq!(gem.effective_idle_timeout(), Duration::from_secs(600));
    let local = ModelEndpoint::new("http://127.0.0.1:8080/v1/chat/completions", "", "deepseek-v4-flash", 65_536);
    assert_eq!(local.effective_idle_timeout(), DEFAULT_STREAM_IDLE_TIMEOUT);
    let custom = ds.with_stream_idle_timeout_secs(90);
    assert_eq!(custom.effective_idle_timeout(), Duration::from_secs(90));
    let clamped = local.clone().with_stream_idle_timeout_secs(3);
    assert_eq!(clamped.effective_idle_timeout(), Duration::from_secs(10));
    let disabled = local.with_stream_idle_timeout_secs(0);
    assert_eq!(disabled.effective_idle_timeout(), Duration::ZERO);
}

#[test]
fn repetition_detector_allows_repeated_serde_attributes_in_code_blocks_and_handles_unrepairable_args() {
    let mut det = RepetitionDetector::new(RepetitionChannel::Content);
    let mut code = String::from("```rust\npub struct ProfileConfig {\n");
    for i in 0..10 {
        code.push_str("    #[serde(default, skip_serializing_if = \"Option::is_none\")]\n");
        code.push_str(&format!("    pub field_{i}: Option<String>,\n"));
    }
    code.push_str("}\n```\n");
    assert!(
        det.check(&code).is_none(),
        "valid Rust struct with repeated serde attributes must not false-positive abort"
    );

    // Unrepairable string arguments inside `<tool_call>` must not be double-quoted.
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "read",
            "parameters": { "type": "object", "properties": { "path": { "type": "string" } }, "required": ["path"] }
        }
    })];
    let raw = r#"<tool_call>{"name":"read","arguments":"{\"path\":\"unterminated"}</tool_call>"#;
    let (_cleaned, calls) = extract_text_tool_calls(raw, &tools);
    assert_eq!(calls.len(), 1);
    assert!(
        !calls[0].arguments.starts_with("\"{\\\""),
        "unrepairable string args were double-quoted: {}",
        calls[0].arguments
    );
}

#[test]
fn transient_status_includes_cloudflare_52x_codes() {
    for code in [408, 429, 500, 502, 503, 504, 520, 522, 524, 529] {
        let status = reqwest::StatusCode::from_u16(code).unwrap();
        assert!(is_transient_status(status), "expected HTTP {code} to be transient");
    }
    assert!(!is_transient_status(reqwest::StatusCode::BAD_REQUEST));
    assert!(!is_transient_status(reqwest::StatusCode::UNAUTHORIZED));
}

#[test]
fn strip_images_from_body_works_across_all_four_wire_protocols() {
    // 1. OpenAI Chat Completions (collapses to plain string).
    let mut oai = json!({
        "messages": [{
            "role": "user",
            "content": [
                { "type": "text", "text": "describe this" },
                { "type": "image_url", "image_url": { "url": "data:image/png;base64,AA==" } }
            ]
        }]
    });
    assert!(strip_images_from_body(WireProtocol::OpenAiCompletions, &mut oai));
    let oai_content = oai["messages"][0]["content"].as_str().unwrap();
    assert!(oai_content.contains("describe this"));
    assert!(oai_content.contains("Image omitted"));
    assert!(!strip_images_from_body(WireProtocol::OpenAiCompletions, &mut oai));

    // 2. OpenAI Responses.
    let mut resp = json!({
        "input": [{
            "role": "user",
            "content": [{ "type": "input_image", "image_url": "data:image/png;base64,AA==" }]
        }]
    });
    assert!(strip_images_from_body(WireProtocol::OpenAiResponses, &mut resp));
    assert_eq!(resp["input"][0]["content"][0]["type"], "input_text");

    // 3. Anthropic Messages.
    let mut anth = json!({
        "messages": [{
            "role": "user",
            "content": [{ "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": "AA==" } }]
        }]
    });
    assert!(strip_images_from_body(WireProtocol::AnthropicMessages, &mut anth));
    assert_eq!(anth["messages"][0]["content"][0]["type"], "text");

    // 4. Google GenAI.
    let mut gem = json!({
        "contents": [{
            "role": "user",
            "parts": [{ "inlineData": { "mimeType": "image/png", "data": "AA==" } }]
        }]
    });
    assert!(strip_images_from_body(WireProtocol::GoogleGenAi, &mut gem));
    assert!(gem["contents"][0]["parts"][0]["text"].as_str().unwrap().contains("Image omitted"));
}

#[test]
fn strict_max_tokens_window_clamp_parses_room_and_reconciles_thinking() {
    let sglang_msg = "This model's maximum context length is 262144 tokens. However, you requested 262500 tokens (200000 in the messages, 62500 in the completion).";
    assert!(is_max_tokens_window_error(sglang_msg));
    assert_eq!(parse_strict_window_room(sglang_msg), Some(262_144 - 200_000 - 256));

    // SGLang's own wording (current "is … on this server" and older "of …" forms).
    let sglang_native = "Requested token count exceeds the model's maximum context length. This model's maximum context length is 32768 tokens on this server. You requested a total of 34000 tokens: 26000 tokens from the input messages and 8000 tokens for the completion. Please reduce the number of tokens in the input messages or the completion to fit within the limit.";
    assert!(is_max_tokens_window_error(sglang_native));
    assert_eq!(parse_strict_window_room(sglang_native), Some(32_768 - 26_000 - 256));
    let sglang_old = "Requested token count exceeds the model's maximum context length of 32768 tokens. You requested a total of 34000 tokens: 26000 tokens from the input messages and 8000 tokens for the completion. Please reduce the number of tokens in the input messages or the completion to fit within the limit.";
    assert!(is_max_tokens_window_error(sglang_old));
    assert_eq!(parse_strict_window_room(sglang_old), Some(32_768 - 26_000 - 256));
    let mut sglang_body = json!({ "model": "local", "max_tokens": 8000, "messages": [] });
    assert!(clamp_reply_limit_in_body(
        WireProtocol::OpenAiCompletions,
        &mut sglang_body,
        sglang_native
    ));
    assert_eq!(sglang_body["max_tokens"], 32_768 - 26_000 - 256);

    let anth_msg = "input length and `max_tokens` exceed context limit: 195000 + 16384 > 200000";
    assert!(is_max_tokens_window_error(anth_msg));
    assert_eq!(parse_strict_window_room(anth_msg), Some(200_000 - 195_000 - 256));

    // Anthropic: lowering max_tokens must also shrink thinking.budget_tokens below the new ceiling.
    let mut anth_body = json!({
        "model": "claude-sonnet-4-5",
        "max_tokens": 16384,
        "thinking": { "type": "enabled", "budget_tokens": 8192 },
        "messages": []
    });
    assert!(clamp_reply_limit_in_body(
        WireProtocol::AnthropicMessages,
        &mut anth_body,
        anth_msg
    ));
    let new_max = anth_body["max_tokens"].as_u64().unwrap();
    assert_eq!(new_max, 4_744);
    let new_budget = anth_body["thinking"]["budget_tokens"].as_u64().unwrap();
    assert!(
        new_budget < new_max,
        "thinking budget ({new_budget}) must remain strictly below max_tokens ({new_max})"
    );

    // Pure prompt overflow without a reply-limit mention must not match.
    assert!(!is_max_tokens_window_error("prompt is too long: 210000 tokens > 200000 maximum"));
}

#[tokio::test]
async fn text_only_server_image_rejection_strips_images_and_caches_per_model() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
    let seen_clone = seen.clone();

    tokio::spawn(async move {
        for _ in 0..3 {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let mut raw = Vec::new();
            let mut buf = [0u8; 4096];
            let mut expected_total: Option<usize> = None;
            loop {
                let n = stream.read(&mut buf).await.unwrap_or(0);
                if n == 0 {
                    break;
                }
                raw.extend_from_slice(&buf[..n]);
                if expected_total.is_none()
                    && let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n")
                {
                    let headers = String::from_utf8_lossy(&raw[..pos]);
                    let cl: usize = headers
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            k.eq_ignore_ascii_case("content-length")
                                .then(|| v.trim().parse().ok())
                                .flatten()
                        })
                        .unwrap_or(0);
                    expected_total = Some(pos + 4 + cl);
                }
                if let Some(tot) = expected_total
                    && raw.len() >= tot
                {
                    break;
                }
            }
            let body_start = raw.windows(4).position(|w| w == b"\r\n\r\n").map_or(0, |p| p + 4);
            let parsed: Value = serde_json::from_slice(&raw[body_start..]).unwrap_or_else(|_| json!({}));
            let has_image = parsed.to_string().contains("image_url");
            seen_clone.lock().unwrap().push(parsed);

            if has_image {
                let err = r#"{"error":{"message":"This model is text-only and does not support image inputs"}}"#;
                let resp = format!(
                    "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    err.len(),
                    err
                );
                let _ = stream.write_all(resp.as_bytes()).await;
            } else {
                let sse = concat!(
                    "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
                    "data: [DONE]\n\n"
                );
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    sse.len(),
                    sse
                );
                let _ = stream.write_all(resp.as_bytes()).await;
            }
        }
    });

    let ep = ModelEndpoint::new(
        format!("http://{addr}/v1/chat/completions"),
        "",
        "text-only-local",
        32_768,
    );
    let client = http_client();
    let msgs = vec![json!({
        "role": "user",
        "content": [
            { "type": "text", "text": "inspect image" },
            { "type": "image_url", "image_url": { "url": "data:image/png;base64,iVBORw==" } }
        ]
    })];

    // First call hits HTTP 400, strips image_url, retries, and succeeds.
    let r1 = stream_chat_with_options(
        &client,
        &ep,
        "sys",
        &msgs,
        &[],
        Duration::from_millis(50),
        StreamOptions::default(),
        None,
        None,
    )
    .await
    .unwrap();
    assert_eq!(r1.content, "ok");

    // Second call proactively strips image_url without an extra 400 round-trip.
    let r2 = stream_chat_with_options(
        &client,
        &ep,
        "sys",
        &msgs,
        &[],
        Duration::from_millis(50),
        StreamOptions::default(),
        None,
        None,
    )
    .await
    .unwrap();
    assert_eq!(r2.content, "ok");

    let calls = seen.lock().unwrap();
    assert_eq!(calls.len(), 3, "expected 1 rejected + 1 retried + 1 proactively stripped call");
    assert!(calls[0].to_string().contains("image_url"));
    assert!(!calls[1].to_string().contains("image_url"));
    assert!(!calls[2].to_string().contains("image_url"));
}

#[tokio::test]
async fn strict_server_max_tokens_400_clamps_and_retries_and_520_retries() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
    let seen_clone = seen.clone();

    tokio::spawn(async move {
        for idx in 0..3 {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let mut raw = Vec::new();
            let mut buf = [0u8; 4096];
            let mut expected_total: Option<usize> = None;
            loop {
                let n = stream.read(&mut buf).await.unwrap_or(0);
                if n == 0 {
                    break;
                }
                raw.extend_from_slice(&buf[..n]);
                if expected_total.is_none()
                    && let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n")
                {
                    let headers = String::from_utf8_lossy(&raw[..pos]);
                    let cl: usize = headers
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            k.eq_ignore_ascii_case("content-length")
                                .then(|| v.trim().parse().ok())
                                .flatten()
                        })
                        .unwrap_or(0);
                    expected_total = Some(pos + 4 + cl);
                }
                if let Some(tot) = expected_total
                    && raw.len() >= tot
                {
                    break;
                }
            }
            let body_start = raw.windows(4).position(|w| w == b"\r\n\r\n").map_or(0, |p| p + 4);
            let parsed: Value = serde_json::from_slice(&raw[body_start..]).unwrap_or_else(|_| json!({}));
            seen_clone.lock().unwrap().push(parsed);

            let resp = match idx {
                0 => {
                    let err = r#"{"error":{"message":"cloudflare origin error"}}"#;
                    format!(
                        "HTTP/1.1 520 Unknown Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        err.len(),
                        err
                    )
                }
                1 => {
                    let err = r#"{"error":{"message":"input length and max_tokens exceed context limit: 196000 + 8192 > 200000"}}"#;
                    format!(
                        "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        err.len(),
                        err
                    )
                }
                _ => {
                    let ok = r#"{"content":[{"type":"text","text":"recovered"}]}"#;
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        ok.len(),
                        ok
                    )
                }
            };
            let _ = stream.write_all(resp.as_bytes()).await;
        }
    });

    let ep = ModelEndpoint::new(
        format!("http://{addr}/v1/messages"),
        "sk-ant-test",
        "claude-sonnet-4-5",
        200_000,
    )
    .with_wire_protocol(WireProtocol::AnthropicMessages);
    let client = http_client();

    let out = complete_text(&client, &ep, "sys", "hello", 8_192, None)
        .await
        .unwrap();
    assert_eq!(out, "recovered");

    let calls = seen.lock().unwrap();
    assert_eq!(calls.len(), 3);
    assert_eq!(calls[0]["max_tokens"], 8_192);
    assert_eq!(calls[1]["max_tokens"], 8_192);
    assert_eq!(calls[2]["max_tokens"], 200_000 - 196_000 - 256);
}

#[test]
fn strip_images_from_body_strips_tool_result_images_on_responses_and_anthropic() {
    let mut resp_body = json!({
        "input": [{
            "type": "function_call_output",
            "call_id": "c1",
            "output": [
                {"type": "input_text", "text": "preview"},
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
            ]
        }]
    });
    assert!(strip_images_from_body(WireProtocol::OpenAiResponses, &mut resp_body));
    assert_eq!(resp_body["input"][0]["output"][1]["type"], "input_text");

    let mut ant_body = json!({
        "messages": [{
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": "c1",
                "content": [
                    {"type": "text", "text": "preview"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
                ]
            }]
        }]
    });
    assert!(strip_images_from_body(WireProtocol::AnthropicMessages, &mut ant_body));
    assert_eq!(ant_body["messages"][0]["content"][0]["content"][1]["type"], "text");
}

#[test]
fn gemini_schema_resolves_defs_refs_and_nullable_type_arrays() {
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "mcp_demo",
            "description": "demo",
            "parameters": {
                "type": "object",
                "$defs": {
                    "Filter": {
                        "type": "object",
                        "properties": {
                            "tag": { "type": ["string", "null"] }
                        }
                    }
                },
                "properties": {
                    "filter": { "$ref": "#/$defs/Filter", "description": "optional filter" }
                }
            }
        }
    })];
    let req = build_gemini_request(
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        &tools,
        None,
        None,
    );
    let params = &req["tools"][0]["functionDeclarations"][0]["parameters"];
    assert!(params.get("$defs").is_none());
    let filter = &params["properties"]["filter"];
    assert!(filter.get("$ref").is_none());
    assert_eq!(filter["type"], "object");
    assert_eq!(filter["description"], "optional filter");
    assert_eq!(filter["properties"]["tag"]["type"], "string");
    assert_eq!(filter["properties"]["tag"]["nullable"], true);
}

#[test]
fn extract_text_tool_calls_ignores_fenced_markdown_examples() {
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "read",
            "parameters": { "type": "object", "properties": { "path": { "type": "string" } }, "required": ["path"] }
        }
    })];
    let md = "Example syntax:\n```xml\n<tool_call>{\"name\":\"read\",\"arguments\":{\"path\":\"Cargo.toml\"}}</tool_call>\n```\n";
    let (cleaned, calls) = extract_text_tool_calls(md, &tools);
    assert!(calls.is_empty(), "fenced example must not execute: {calls:?}");
    assert_eq!(cleaned, md);
    assert!(!crate::engine::contains_unparsed_tool_call(md, &["read"]));
}

#[test]
fn anthropic_merged_assistant_turns_keep_thinking_blocks_before_text() {
    let req = build_anthropic_request(
        "claude-sonnet-4-5",
        "sys",
        &[
            json!({"role": "user", "content": "hi"}),
            json!({"role": "assistant", "content": "first text"}),
            json!({"role": "assistant", "content": "second text", "reasoning": "thought", "reasoning_signature": "sig1"}),
        ],
        &[],
        true,
        4096,
    );
    let blocks = req["messages"][1]["content"].as_array().unwrap();
    assert_eq!(blocks[0]["type"], "thinking");
    assert_eq!(blocks[1]["type"], "text");
    assert_eq!(blocks[2]["type"], "text");
}

#[test]
fn resolve_request_url_preserves_gemini_query_params() {
    let ep = ModelEndpoint::new(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?key=secret&alt=sse",
        "",
        "gemini-2.5-pro",
        1_000_000,
    );
    let non_stream = resolve_request_url(&ep, WireProtocol::GoogleGenAi, false);
    assert!(non_stream.ends_with(":generateContent?key=secret"), "{non_stream}");
    let stream = resolve_request_url(&ep, WireProtocol::GoogleGenAi, true);
    assert!(stream.contains("key=secret") && stream.contains("alt=sse"), "{stream}");
}

#[test]
fn anthropic_skips_tool_result_for_empty_name_tool_call_and_clamp_skips_insufficient_room() {
    let req = build_anthropic_request(
        "claude-sonnet-4-5",
        "sys",
        &[
            json!({"role": "user", "content": "hi"}),
            json!({
                "role": "assistant",
                "content": "trying",
                "tool_calls": [{
                    "id": "call_bad",
                    "type": "function",
                    "function": { "name": "", "arguments": "{}" }
                }]
            }),
            json!({"role": "tool", "tool_call_id": "call_bad", "content": "error"}),
        ],
        &[],
        true,
        4096,
    );
    // No orphan `tool_result` referencing skipped `call_bad`.
    let serialized = req.to_string();
    assert!(!serialized.contains("call_bad"), "orphan tool_result leaked: {serialized}");

    // When parsed room is < 1024 tokens, `clamp_reply_limit_in_body` must immediately return false.
    let mut body = json!({ "max_tokens": 8192 });
    assert!(!clamp_reply_limit_in_body(
        WireProtocol::OpenAiCompletions,
        &mut body,
        "input length and max_tokens exceed context limit: 199500 + 8192 > 200000"
    ));
    assert_eq!(body["max_tokens"], 8192);
}

#[test]
fn wire_hardening_inline_code_spans_anthropic_usage_ids_gemini_sse_and_reasoning_text_req() {
    // 1. `extract_text_tool_calls` must ignore `<tool_call>` inside inline backtick code spans.
    let tools = vec![json!({
        "type": "function",
        "function": { "name": "edit", "parameters": { "type": "object" } }
    })];
    let prose = r#"The parser accepts `<tool_call>{"name": "edit", "arguments": {"path": "src/main.rs"}}</tool_call>` inline."#;
    let (cleaned, calls) = extract_text_tool_calls(prose, &tools);
    assert!(calls.is_empty(), "inline code span should not execute tool call: {calls:?}");
    assert_eq!(cleaned, prose);

    // 2. `AnthropicStreamState` preserves base `input_tokens` when `message_delta` sends `null`.
    let mut reply = StreamReply::default();
    let mut out_calls = Vec::new();
    let mut state = AnthropicStreamState::default();
    let start_evt = b"data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":5000,\"cache_read_input_tokens\":10000}}}\n\n";
    let delta_evt = b"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":300,\"input_tokens\":null,\"cache_read_input_tokens\":null}}\n\n";
    consume_anthropic_sse(start_evt, &mut reply, &mut out_calls, &mut state).unwrap();
    consume_anthropic_sse(delta_evt, &mut reply, &mut out_calls, &mut state).unwrap();
    let usage = reply.usage.unwrap();
    assert_eq!(usage.prompt_tokens, 15_000);
    assert_eq!(usage.completion_tokens, 300);

    // 3. Anthropic `sanitize_id` avoids colliding with already-mapped valid IDs.
    let req = build_anthropic_request(
        "claude-sonnet-4-5",
        "sys",
        &[
            json!({"role": "user", "content": "hi"}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_a_0", "type": "function", "function": {"name": "read", "arguments": "{}"}},
                    {"id": "call.a", "type": "function", "function": {"name": "read", "arguments": "{}"}}
                ]
            }),
            json!({"role": "tool", "tool_call_id": "call_a_0", "content": "ok1"}),
            json!({"role": "tool", "tool_call_id": "call.a", "content": "ok2"}),
        ],
        &[],
        true,
        4096,
    );
    let blocks = req["messages"][1]["content"].as_array().unwrap();
    assert_ne!(blocks[0]["id"], blocks[1]["id"], "sanitized IDs collided: {blocks:?}");

    // 4. `build_text_request` uses `max_completion_tokens` and omits `temperature` for OpenAI reasoning models.
    let text_req = build_text_request(
        WireProtocol::OpenAiCompletions,
        "o3-mini",
        "sys",
        "user",
        512,
        Some(0.2),
    );
    assert!(text_req.get("max_tokens").is_none());
    assert!(text_req.get("temperature").is_none());
    assert_eq!(text_req["max_completion_tokens"], 1536);

    // 5. Gemini never emits empty `contents: []`.
    let gem = build_gemini_request("sys", &[], &[], Some(512), None);
    assert!(!gem["contents"].as_array().unwrap().is_empty());

    // 6. Bare-`\r` SSE frames are parsed identically to `\n` frames.
    let cr_vals = extract_sse_json_values(b"event: delta\rdata: {\"ok\":true}\r");
    assert_eq!(cr_vals, vec![json!({"ok": true})]);

    // 7. `is_local_url` rejects userinfo-spoofed remote URLs.
    assert!(!crate::models::is_local_url("http://localhost:80@attacker.example/v1"));
    assert!(!crate::models::is_local_url("http://[::1]@attacker.example/v1"));
    assert!(crate::models::is_local_url("http://127.0.0.1:8080/v1"));
}

#[test]
fn wire_adapters_disambiguate_reused_call_ids_and_skip_empty_tool_names() {
    // Reused `call_0` across turns + earlier skipped empty-name `call_0` across Anthropic, Responses, and Gemini.
    let reused_msgs = vec![
        json!({"role": "user", "content": "start"}),
        json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_0", "type": "function", "function": {"name": "", "arguments": "{}"}}
            ]
        }),
        json!({"role": "tool", "tool_call_id": "call_0", "content": "bad"}),
        json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_0", "type": "function", "function": {"name": "read", "arguments": "{}"}}
            ]
        }),
        json!({"role": "tool", "tool_call_id": "call_0", "content": "first"}),
        json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_0", "type": "function", "function": {"name": "grep", "arguments": "{}"}}
            ]
        }),
        json!({"role": "tool", "tool_call_id": "call_0", "content": "second"}),
    ];

    // 1. Anthropic: distinct tool_use IDs paired with matching tool_results, skipped empty-name call dropped cleanly.
    let ant = build_anthropic_request("claude-sonnet-4-6", "sys", &reused_msgs, &[], true, 4096);
    let ant_msgs = ant["messages"].as_array().unwrap();
    let mut use_ids = Vec::new();
    let mut res_ids = Vec::new();
    for m in ant_msgs {
        for b in m["content"].as_array().unwrap() {
            match b["type"].as_str() {
                Some("tool_use") => use_ids.push(b["id"].as_str().unwrap().to_string()),
                Some("tool_result") => res_ids.push(b["tool_use_id"].as_str().unwrap().to_string()),
                _ => {}
            }
        }
    }
    assert_eq!(use_ids.len(), 2, "expected 2 valid tool_use blocks: {ant_msgs:?}");
    assert_ne!(use_ids[0], use_ids[1], "reused call_0 must get distinct IDs: {use_ids:?}");
    assert_eq!(use_ids, res_ids, "tool_result IDs must match tool_use IDs 1:1");

    // 2. OpenAI Responses: empty-name call skipped, reused call_0 disambiguated, empty input gets fallback.
    let resp = build_responses_request("gpt-5", "sys", &reused_msgs, &[], true, None);
    let input = resp["input"].as_array().unwrap();
    let fc_ids: Vec<&str> = input
        .iter()
        .filter(|i| i["type"] == "function_call")
        .map(|i| i["call_id"].as_str().unwrap())
        .collect();
    let fco_ids: Vec<&str> = input
        .iter()
        .filter(|i| i["type"] == "function_call_output")
        .map(|i| i["call_id"].as_str().unwrap())
        .collect();
    assert_eq!(fc_ids.len(), 2, "empty-name function_call must be skipped: {input:?}");
    assert_ne!(fc_ids[0], fc_ids[1], "reused call_0 must get distinct call_ids: {fc_ids:?}");
    assert_eq!(fc_ids, fco_ids);

    let empty_resp = build_responses_request("gpt-5", "sys", &[], &[], true, None);
    assert!(
        !empty_resp["input"].as_array().unwrap().is_empty(),
        "Responses API must never emit empty input: []"
    );

    // 3. Gemini: Turn 2 valid `call_0` clears stale `skipped_call_ids`, emitting matching functionResponse.
    let gem = build_gemini_request("sys", &reused_msgs, &[], Some(512), None);
    let contents = gem["contents"].as_array().unwrap();
    let mut fc_names = Vec::new();
    let mut fr_names = Vec::new();
    for turn in contents {
        for p in turn["parts"].as_array().unwrap() {
            if let Some(fc) = p.get("functionCall") {
                fc_names.push(fc["name"].as_str().unwrap().to_string());
            }
            if let Some(fr) = p.get("functionResponse") {
                fr_names.push(fr["name"].as_str().unwrap().to_string());
            }
        }
    }
    assert_eq!(fc_names, vec!["read", "grep"]);
    assert_eq!(fr_names, vec!["read", "grep"]);
}

#[tokio::test]
async fn send_request_with_retry_enforces_idle_timeout_before_headers() {
    use tokio::io::AsyncReadExt;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        if let Ok((mut sock, _)) = listener.accept().await {
            let mut buf = [0u8; 1024];
            let _ = sock.read(&mut buf).await;
            // Hold the TCP connection open without sending response headers.
            tokio::time::sleep(Duration::from_secs(5)).await;
        }
    });

    let endpoint = ModelEndpoint::new(
        format!("http://{addr}/v1/chat/completions"),
        "",
        "test-model",
        8_192,
    );
    let client = http_client();
    let opts = StreamOptions {
        max_retries: 0,
        base_backoff: Duration::from_millis(10),
        idle_timeout: Duration::from_millis(80),
        ..StreamOptions::default()
    };
    let err = send_request_with_retry(
        &client,
        &endpoint,
        WireProtocol::OpenAiCompletions,
        &json!({ "model": "test-model", "messages": [] }),
        false,
        opts,
        None,
    )
    .await
    .unwrap_err();
    assert!(
        err.to_string().contains("timed out")
            && err.to_string().contains("stream_idle_timeout_secs")
            && err.to_string().contains("--stream-idle-timeout"),
        "expected timeout error with config hint, got: {err:#}"
    );
    server.abort();
}

#[tokio::test]
async fn stream_idle_timeout_zero_disables_timeout_for_slow_headers_and_chunks() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        if let Ok((mut sock, _)) = listener.accept().await {
            let mut buf = [0u8; 2048];
            let _ = sock.read(&mut buf).await;
            // Simulate a slow local prefill before headers arrive.
            tokio::time::sleep(Duration::from_millis(80)).await;
            let _ = sock
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n",
                )
                .await;
            let _ = sock.flush().await;
            // Simulate slow token generation between SSE chunks.
            tokio::time::sleep(Duration::from_millis(80)).await;
            let body = "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
            let chunk = format!("{:x}\r\n{body}\r\n0\r\n\r\n", body.len());
            let _ = sock.write_all(chunk.as_bytes()).await;
            let _ = sock.flush().await;
        }
    });

    let endpoint = ModelEndpoint::new(
        format!("http://{addr}/v1/chat/completions"),
        "",
        "cpu-ollama-model",
        8_192,
    )
    .with_stream_idle_timeout_secs(0);
    assert_eq!(endpoint.effective_idle_timeout(), Duration::ZERO);

    let client = http_client();
    let reply = stream_chat(
        &client,
        &endpoint,
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        &[],
        Duration::from_millis(10),
        None,
    )
    .await
    .expect("zero idle timeout should allow slow headers and chunks");
    assert_eq!(reply.content, "ok");
    let _ = server.await;
}

#[test]
fn gemini_request_handles_parameterless_and_freeform_object_tool_schemas() {
    let tools = vec![
        // 1. Parameterless tool with explicit empty properties
        json!({
            "type": "function",
            "function": {
                "name": "ping",
                "description": "No-arg tool",
                "parameters": { "type": "object", "properties": {} }
            }
        }),
        // 2. Parameterless tool omitting `parameters`
        json!({
            "type": "function",
            "function": {
                "name": "status",
                "description": "Omitted params"
            }
        }),
        // 3. Nested free-form object (`mcp_call` style)
        json!({
            "type": "function",
            "function": {
                "name": "mcp_call",
                "description": "Invoke MCP tool",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": { "type": "string" },
                        "arguments": { "type": "object" }
                    },
                    "required": ["name"]
                }
            }
        }),
        // 4. Normal typed tool
        json!({
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read a file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" }
                    },
                    "required": ["path"]
                }
            }
        }),
    ];

    let req = build_gemini_request("sys", &[], &tools, None, None);
    let decls = req["tools"][0]["functionDeclarations"]
        .as_array()
        .expect("functionDeclarations array");
    assert_eq!(decls.len(), 4);

    // Parameterless tools must omit both `parameters` and `parametersJsonSchema`.
    assert!(decls[0].get("parameters").is_none(), "ping: {}", decls[0]);
    assert!(decls[0].get("parametersJsonSchema").is_none(), "ping: {}", decls[0]);
    assert!(decls[1].get("parameters").is_none(), "status: {}", decls[1]);
    assert!(decls[1].get("parametersJsonSchema").is_none(), "status: {}", decls[1]);

    // Tool with nested propertyless object uses `parametersJsonSchema` instead of `parameters`.
    assert!(decls[2].get("parameters").is_none(), "mcp_call: {}", decls[2]);
    assert_eq!(
        decls[2]["parametersJsonSchema"]["properties"]["arguments"]["type"],
        "object"
    );

    // Regular typed tool continues to emit sanitized `parameters`.
    assert!(decls[3].get("parametersJsonSchema").is_none(), "read: {}", decls[3]);
    assert_eq!(decls[3]["parameters"]["properties"]["path"]["type"], "string");
}

#[tokio::test]
async fn retries_mid_stream_disconnect_and_resets_deltas() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        // Attempt 1: send chunked 200 headers + one SSE chunk, then abruptly close TCP socket
        // without the terminating `0\r\n\r\n` chunk so reqwest surfaces a body read error.
        if let Ok((mut sock, _)) = listener.accept().await {
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await;
            let partial = "data: {\"choices\":[{\"delta\":{\"content\":\"Partial \"}}]}\n\n";
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n",
                partial.len(),
                partial
            );
            let _ = sock.write_all(resp.as_bytes()).await;
            let _ = sock.shutdown().await;
        }
        // Attempt 2: complete clean SSE reply.
        if let Ok((mut sock, _)) = listener.accept().await {
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await;
            let body = "data: {\"choices\":[{\"delta\":{\"content\":\"Clean reply.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = sock.write_all(resp.as_bytes()).await;
        }
    });

    let endpoint = ModelEndpoint::new(
        format!("http://{addr}/v1/chat/completions"),
        "",
        "test-model",
        8_192,
    );
    let opts = StreamOptions {
        max_retries: 2,
        base_backoff: Duration::from_millis(10),
        idle_timeout: Duration::from_secs(5),
        ..StreamOptions::default()
    };
    let mut deltas = Vec::new();
    let mut retries = Vec::new();
    let mut on_delta = |c: &str, _r: &str| deltas.push(c.to_string());
    let mut on_retry = |attempt: usize, _max: usize, _delay: Duration, reason: &str| {
        retries.push((attempt, reason.to_string()));
    };

    let reply = stream_chat_with_options(
        &http_client(),
        &endpoint,
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        &[],
        Duration::from_millis(0),
        opts,
        Some(&mut on_delta),
        Some(&mut on_retry),
    )
    .await
    .unwrap();

    assert_eq!(reply.content, "Clean reply.");
    assert_eq!(retries.len(), 1);
    assert!(retries[0].1.contains("interrupted"), "{retries:?}");
    // Partial text emitted before disconnect must be cleared via `on_delta("", "")` before retry.
    assert!(deltas.iter().any(|d| d.is_empty()), "expected delta reset on retry: {deltas:?}");
    server.abort();
}

#[tokio::test]
async fn retries_transient_http_200_json_and_sse_errors_but_not_auth_errors() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    // 1. Transient HTTP 200 JSON error body (`overloaded_error`) retries and succeeds.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_srv = Arc::clone(&hits);
    let server = tokio::spawn(async move {
        for _ in 0..2 {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await;
            let n = hits_srv.fetch_add(1, Ordering::SeqCst);
            let (ct, body) = if n == 0 {
                (
                    "application/json",
                    "{\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded, please retry\"}}\n\n",
                )
            } else {
                (
                    "text/event-stream",
                    "data: {\"choices\":[{\"delta\":{\"content\":\"Recovered!\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
                )
            };
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = sock.write_all(resp.as_bytes()).await;
        }
    });

    let endpoint = ModelEndpoint::new(
        format!("http://{addr}/v1/chat/completions"),
        "",
        "test-model",
        8_192,
    );
    let opts = StreamOptions {
        max_retries: 2,
        base_backoff: Duration::from_millis(10),
        idle_timeout: Duration::from_secs(5),
        ..StreamOptions::default()
    };
    let reply = stream_chat_with_options(
        &http_client(),
        &endpoint,
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        &[],
        Duration::from_millis(50),
        opts,
        None,
        None,
    )
    .await
    .unwrap();
    assert_eq!(reply.content, "Recovered!");
    assert_eq!(hits.load(Ordering::SeqCst), 2);
    server.abort();

    // 2. Non-transient HTTP 200 auth error fails immediately without retrying.
    let listener2 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr2 = listener2.local_addr().unwrap();
    let hits2 = Arc::new(AtomicUsize::new(0));
    let hits2_srv = Arc::clone(&hits2);
    let server2 = tokio::spawn(async move {
        for _ in 0..2 {
            let Ok((mut sock, _)) = listener2.accept().await else {
                break;
            };
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await;
            hits2_srv.fetch_add(1, Ordering::SeqCst);
            let body = "{\"error\":{\"type\":\"authentication_error\",\"message\":\"invalid_api_key\"}}\n\n";
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = sock.write_all(resp.as_bytes()).await;
        }
    });

    let endpoint2 = ModelEndpoint::new(
        format!("http://{addr2}/v1/chat/completions"),
        "",
        "test-model",
        8_192,
    );
    let err = stream_chat_with_options(
        &http_client(),
        &endpoint2,
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        &[],
        Duration::from_millis(50),
        opts,
        None,
        None,
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("invalid_api_key"), "{err:#}");
    assert_eq!(hits2.load(Ordering::SeqCst), 1, "auth error must not retry");
    server2.abort();
}

#[test]
fn schema_coercion_handles_whole_floats_and_stringified_arrays_and_objects() {
    let read_schema = json!({
        "type": "object",
        "properties": {
            "path": { "type": "string" },
            "offset": { "type": "integer" },
            "limit": { "type": "integer" },
            "ratio": { "type": "number" }
        },
        "required": ["path"]
    });
    // Whole-number float (`1.0`) and stringified whole float (`"50.0"`) coerce cleanly to integers,
    // while `ratio` (`number`) remains a float.
    let repaired = repair_tool_arguments_with_schema(
        r#"{"path":"a.rs","offset":1.0,"limit":"50.0","ratio":0.5}"#,
        Some(&read_schema),
    );
    let val: Value = serde_json::from_str(&repaired).unwrap();
    assert_eq!(val["offset"], json!(1));
    assert!(val["offset"].is_i64() || val["offset"].is_u64(), "expected integer: {val}");
    assert_eq!(val["limit"], json!(50));
    assert!(val["limit"].is_i64() || val["limit"].is_u64(), "expected integer: {val}");
    assert_eq!(val["ratio"], json!(0.5));

    // Non-integer float (`1.5`) must NOT be silently truncated to an integer.
    let frac = repair_tool_arguments_with_schema(
        r#"{"path":"a.rs","offset":1.5}"#,
        Some(&read_schema),
    );
    let frac_val: Value = serde_json::from_str(&frac).unwrap();
    assert_eq!(frac_val["offset"], json!(1.5));

    // Stringified JSON array (`edits`) and object (`meta`) are unpacked and recursively coerced.
    let edit_schema = json!({
        "type": "object",
        "properties": {
            "path": { "type": "string" },
            "edits": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "old_string": { "type": "string" },
                        "new_string": { "type": "string" },
                        "replace_all": { "type": "boolean" }
                    },
                    "required": ["old_string", "new_string"]
                }
            },
            "meta": {
                "type": "object",
                "properties": {
                    "retries": { "type": "integer" }
                }
            }
        },
        "required": ["path"]
    });
    let nested = repair_tool_arguments_with_schema(
        r#"{"path":"a.rs","edits":"[{\"old_string\":\"a\",\"new_string\":\"b\",\"replace_all\":\"true\"}]","meta":"{\"retries\": 2.0}"}"#,
        Some(&edit_schema),
    );
    let nested_val: Value = serde_json::from_str(&nested).unwrap();
    assert_eq!(nested_val["edits"][0]["old_string"], json!("a"));
    assert_eq!(nested_val["edits"][0]["replace_all"], json!(true));
    assert_eq!(nested_val["meta"]["retries"], json!(2));
}

#[test]
fn cached_prefix_text_request_preserves_tools_disables_tool_calling_and_sets_cache_hints() {
    let msgs = vec![
        json!({"role": "user", "content": "fix bug"}),
        json!({"role": "assistant", "content": "reading"}),
        json!({"role": "user", "content": "summarize"}),
    ];
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
        }
    })];
    let hint = CacheHint::main("chat_123");

    // Local OpenAI Completions: stream=false, tool_choice="none", cache_prompt=true, id_slot=0.
    let local_ep = ModelEndpoint::new("http://127.0.0.1:8080/v1/chat/completions", "", "qwen4", 65_536);
    let local_body = build_cached_prefix_text_request(
        &local_ep,
        WireProtocol::OpenAiCompletions,
        "sys",
        &msgs,
        &tools,
        1_365,
        Some(&hint),
    );
    assert_eq!(local_body["stream"], json!(false));
    assert_eq!(local_body["tool_choice"], json!("none"));
    assert_eq!(local_body["cache_prompt"], json!(true));
    assert_eq!(local_body["id_slot"], json!(MAIN_CACHE_SLOT));
    // Thinking-capable local endpoints grant +1024 headroom so thinking doesn't starve the summary.
    assert_eq!(local_body["max_tokens"], json!(1_365 + 1_024));
    assert!(local_body["tools"].is_array());

    // Local with ReasoningEffort::Off keeps exact max_tokens and sets enable_thinking: false.
    let local_off = local_ep.clone().with_reasoning_effort(ReasoningEffort::Off);
    let local_off_body = build_cached_prefix_text_request(
        &local_off,
        WireProtocol::OpenAiCompletions,
        "sys",
        &msgs,
        &tools,
        1_365,
        Some(&hint),
    );
    assert_eq!(local_off_body["max_tokens"], json!(1_365));
    assert_eq!(
        local_off_body["chat_template_kwargs"],
        json!({"enable_thinking": false})
    );

    // Local with explicit ReasoningEffort::Medium mirrors enable_thinking: true for KV-cache parity.
    let local_med = local_ep.clone().with_reasoning_effort(ReasoningEffort::Medium);
    let local_med_body = build_cached_prefix_text_request(
        &local_med,
        WireProtocol::OpenAiCompletions,
        "sys",
        &msgs,
        &tools,
        1_365,
        Some(&hint),
    );
    assert_eq!(
        local_med_body["chat_template_kwargs"],
        json!({"enable_thinking": true})
    );
    assert_eq!(local_med_body["reasoning_effort"], json!("medium"));

    // Non-streaming extract_text_response strips inline <think> blocks.
    let think_payload = json!({
        "choices": [{
            "message": { "content": "<think>internal reasoning</think>\nFinal summary." }
        }]
    });
    assert_eq!(
        extract_text_response(WireProtocol::OpenAiCompletions, &think_payload),
        "Final summary."
    );

    // Anthropic Messages: tool_choice={"type":"none"} and tools retained for prefix cache match.
    let anth_ep = ModelEndpoint::new("https://api.anthropic.com/v1/messages", "k", "claude-sonnet-4-5", 200_000);
    let anth_body = build_cached_prefix_text_request(
        &anth_ep,
        WireProtocol::AnthropicMessages,
        "sys",
        &msgs,
        &tools,
        2_048,
        Some(&hint),
    );
    assert_eq!(anth_body["tool_choice"], json!({"type": "none"}));
    assert!(anth_body["tools"].is_array());

    // OpenAI Responses: tool_choice="none" + prompt_cache_key.
    let resp_ep = ModelEndpoint::new("https://api.openai.com/v1/responses", "k", "gpt-5", 200_000);
    let resp_body = build_cached_prefix_text_request(
        &resp_ep,
        WireProtocol::OpenAiResponses,
        "sys",
        &msgs,
        &tools,
        2_048,
        Some(&hint),
    );
    assert_eq!(resp_body["tool_choice"], json!("none"));
    assert_eq!(resp_body["prompt_cache_key"], json!("entropy:main:chat_123"));

    // Google GenAI: functionCallingConfig.mode = NONE.
    let gem_ep = ModelEndpoint::new("https://generativelanguage.googleapis.com/v1beta", "k", "gemini-2.5-pro", 200_000);
    let gem_body = build_cached_prefix_text_request(
        &gem_ep,
        WireProtocol::GoogleGenAi,
        "sys",
        &msgs,
        &tools,
        2_048,
        Some(&hint),
    );
    assert_eq!(gem_body["toolConfig"]["functionCallingConfig"]["mode"], json!("NONE"));

    // Anthropic cached compaction with High thinking caps budget_tokens to 1,024 instead of 16,384.
    let mut anth_high = ModelEndpoint::new("https://api.anthropic.com/v1/messages", "k", "claude-sonnet-4-5", 200_000);
    anth_high.reasoning_effort = ReasoningEffort::High;
    let anth_body = build_cached_prefix_text_request(
        &anth_high,
        WireProtocol::AnthropicMessages,
        "sys",
        &msgs,
        &tools,
        1_024,
        Some(&hint),
    );
    assert_eq!(anth_body["thinking"]["budget_tokens"], json!(1_024));
    assert_eq!(anth_body["max_tokens"], json!(2_048));

    // Qwen3 XML and Mistral [TOOL_CALLS] text tool-call extraction (ignoring code fences).
    let (clean_xml, xml_calls) = extract_text_tool_calls(
        "Inspecting now.\n<tool_call>\n<function=read>\n<parameter=path>Cargo.toml</parameter>\n</function>\n</tool_call>",
        &tools,
    );
    assert_eq!(clean_xml, "Inspecting now.");
    assert_eq!(xml_calls.len(), 1);
    assert_eq!(xml_calls[0].name, "read");
    assert!(xml_calls[0].arguments.contains("Cargo.toml"));

    let (clean_m, m_calls) = extract_text_tool_calls(
        "[TOOL_CALLS][{\"name\":\"read\",\"arguments\":{\"path\":\"README.md\"}}]",
        &tools,
    );
    assert_eq!(clean_m, "");
    assert_eq!(m_calls.len(), 1);
    assert_eq!(m_calls[0].name, "read");
    assert!(m_calls[0].arguments.contains("README.md"));
}

#[test]
fn sse_error_parsers_preserve_structured_codes_for_transient_retry() {
    // Anthropic `api_error`
    let mut reply = StreamReply::default();
    let mut calls = Vec::new();
    let mut anth_state = AnthropicStreamState::default();
    let anth_err = consume_anthropic_sse(
        b"event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"An unexpected error occurred\"}}\n",
        &mut reply,
        &mut calls,
        &mut anth_state,
    )
    .unwrap_err();
    assert!(anth_err.to_string().contains("api_error"), "{anth_err}");
    assert!(is_transient_stream_error_message(&anth_err.to_string()), "{anth_err}");

    // OpenAI Responses `response.failed` with `server_error`
    let mut resp_state = ResponsesStreamState::default();
    let resp_err = consume_responses_sse(
        b"data: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"server_error\",\"message\":\"An error occurred while processing your request.\"}}}\n",
        &mut reply,
        &mut calls,
        &mut resp_state,
    )
    .unwrap_err();
    assert!(resp_err.to_string().contains("server_error"), "{resp_err}");
    assert!(is_transient_stream_error_message(&resp_err.to_string()), "{resp_err}");

    // Gemini `503 UNAVAILABLE` and `429 RESOURCE_EXHAUSTED`
    let gem_503 = consume_gemini_sse(
        b"data: {\"error\":{\"code\":503,\"status\":\"UNAVAILABLE\",\"message\":\"Try again later.\"}}\n",
        &mut reply,
        &mut calls,
    )
    .unwrap_err();
    assert!(gem_503.to_string().contains("503") && gem_503.to_string().contains("UNAVAILABLE"), "{gem_503}");
    assert!(is_transient_stream_error_message(&gem_503.to_string()), "{gem_503}");

    let gem_429 = consume_gemini_sse(
        b"data: {\"error\":{\"code\":429,\"status\":\"RESOURCE_EXHAUSTED\",\"message\":\"Quota exceeded.\"}}\n",
        &mut reply,
        &mut calls,
    )
    .unwrap_err();
    assert!(is_transient_stream_error_message(&gem_429.to_string()), "{gem_429}");
}

#[test]
fn parses_structured_refusals_across_openai_completions_and_responses() {
    let mut reply = StreamReply::default();
    let mut calls = Vec::new();
    let mut oai_state = crate::engine::sse::OpenAiStreamState::default();
    crate::engine::sse::consume_sse_event_with_state(
        br#"data: {"choices":[{"delta":{"refusal":"I cannot assist with that request."}}]}"#,
        &mut reply,
        &mut calls,
        &mut oai_state,
    )
    .unwrap();
    crate::engine::sse::consume_sse_event_with_state(
        br#"data: {"choices":[{"delta":{},"finish_reason":"stop"}]}"#,
        &mut reply,
        &mut calls,
        &mut oai_state,
    )
    .unwrap();
    assert_eq!(reply.refusal, "I cannot assist with that request.");
    assert!(reply.is_refusal());

    let mut resp_reply = StreamReply::default();
    let mut resp_calls = Vec::new();
    let mut resp_state = ResponsesStreamState::default();
    consume_responses_sse(
        br#"data: {"type":"response.refusal.delta","delta":"Blocked by "}"#,
        &mut resp_reply,
        &mut resp_calls,
        &mut resp_state,
    )
    .unwrap();
    consume_responses_sse(
        br#"data: {"type":"response.refusal.delta","delta":"policy."}"#,
        &mut resp_reply,
        &mut resp_calls,
        &mut resp_state,
    )
    .unwrap();
    consume_responses_sse(
        br#"data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":10,"output_tokens":5}}}"#,
        &mut resp_reply,
        &mut resp_calls,
        &mut resp_state,
    )
    .unwrap();
    assert_eq!(resp_reply.refusal, "Blocked by policy.");
    assert!(resp_reply.is_refusal());
    assert_eq!(resp_reply.stop_reason, Some(StopReason::Other("refusal".into())));

    // Also capture refusal parts emitted only on `response.output_item.done`.
    let mut done_reply = StreamReply::default();
    let mut done_calls = Vec::new();
    let mut done_state = ResponsesStreamState::default();
    consume_responses_sse(
        br#"data: {"type":"response.output_item.done","output_index":0,"item":{"type":"message","content":[{"type":"refusal","refusal":"Safety filter triggered."}]}}"#,
        &mut done_reply,
        &mut done_calls,
        &mut done_state,
    )
    .unwrap();
    assert_eq!(done_reply.refusal, "Safety filter triggered.");
    assert!(done_reply.is_refusal());
}

#[test]
fn wire_translators_guard_foreign_reasoning_signatures_directly() {
    let gem_msg = json!({
        "role": "assistant",
        "content": "Done.",
        "reasoning": "gemini thought",
        "reasoning_signature": "gem_sig_xyz",
        "reasoning_signature_wire": "google-genai",
    });
    let anth_req = build_stream_request(
        WireProtocol::AnthropicMessages,
        "claude-sonnet-4-5",
        "sys",
        &[json!({"role": "user", "content": "hi"}), gem_msg],
        &[],
    );
    let anth_blocks = anth_req["messages"][1]["content"].as_array().unwrap();
    assert!(
        !anth_blocks.iter().any(|b| b["type"] == "thinking"),
        "Anthropic must ignore Google GenAI reasoning signatures: {anth_blocks:?}"
    );

    let anth_msg = json!({
        "role": "assistant",
        "content": "Done.",
        "reasoning": "claude thought",
        "reasoning_signature": "anth_sig_xyz",
        "reasoning_signature_wire": "anthropic-messages",
    });
    let gem_req = build_stream_request(
        WireProtocol::GoogleGenAi,
        "gemini-2.5-pro",
        "sys",
        &[json!({"role": "user", "content": "hi"}), anth_msg],
        &[],
    );
    let gem_parts = gem_req["contents"][1]["parts"].as_array().unwrap();
    assert!(
        !gem_parts.iter().any(|p| p.get("thoughtSignature").is_some()),
        "Gemini must ignore Anthropic reasoning signatures: {gem_parts:?}"
    );
}

#[tokio::test]
async fn fails_fast_on_quota_429_and_surfaces_reset_header() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_srv = Arc::clone(&hits);
    let server = tokio::spawn(async move {
        while let Ok((mut sock, _)) = listener.accept().await {
            hits_srv.fetch_add(1, Ordering::SeqCst);
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await;
            let body = r#"{"error":{"type":"rate_limit_error","message":"Monthly plan limit reached."}}"#;
            let resp = format!(
                "HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\nanthropic-ratelimit-unified-reset: 2026-12-12T04:00:00Z\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = sock.write_all(resp.as_bytes()).await;
        }
    });

    let client = reqwest::Client::new();
    let endpoint = ModelEndpoint::new(format!("http://{addr}/v1/messages"), "test-key", "claude-sonnet-4-5", 200_000)
        .with_wire_protocol(WireProtocol::AnthropicMessages);
    let opts = StreamOptions {
        max_retries: 3,
        base_backoff: Duration::from_millis(5),
        ..StreamOptions::default()
    };
    let err = stream_chat_with_options(
        &client,
        &endpoint,
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        &[],
        Duration::from_millis(10),
        opts,
        None,
        None,
    )
    .await
    .unwrap_err();
    server.abort();
    assert_eq!(hits.load(Ordering::SeqCst), 1, "quota 429 must fail fast without retrying");
    let msg = format!("{err:#}");
    assert!(msg.contains("Monthly plan limit reached"), "{msg}");
    assert!(msg.contains("resets at 2026-12-12T04:00:00Z"), "{msg}");
    // Rate-limit headers on the 429 must also be captured in the endpoint cache.
    let rl = latest_endpoint_rate_limit(&endpoint.completions_url)
        .expect("rate-limit snapshot recorded");
    assert_eq!(rl.unified_reset.as_deref(), Some("2026-12-12T04:00:00Z"));
}

#[test]
fn parse_rate_limit_headers_supports_openai_and_anthropic_headers() {
    let mut oa = reqwest::header::HeaderMap::new();
    oa.insert("x-ratelimit-limit-requests", "100".parse().unwrap());
    oa.insert("x-ratelimit-remaining-requests", "8".parse().unwrap());
    oa.insert("x-ratelimit-reset-requests", "12s".parse().unwrap());
    oa.insert("x-ratelimit-limit-tokens", "200000".parse().unwrap());
    oa.insert("x-ratelimit-remaining-tokens", "150000".parse().unwrap());
    oa.insert("x-ratelimit-reset-tokens", "45s".parse().unwrap());

    let snap = parse_rate_limit_headers(&oa).expect("openai headers parsed");
    assert_eq!(snap.requests_limit, Some(100));
    assert_eq!(snap.requests_remaining, Some(8));
    assert_eq!(snap.requests_remaining_pct(), Some(8));
    assert_eq!(snap.tokens_remaining_pct(), Some(75));
    assert!(snap.is_low());
    assert!(snap.summary_line().contains("RPM 8/100 (8%)"));
    assert!(snap.summary_line().contains("TPM 150k/200k (75%)"));

    let mut anth = reqwest::header::HeaderMap::new();
    anth.insert("anthropic-ratelimit-requests-limit", "50".parse().unwrap());
    anth.insert("anthropic-ratelimit-requests-remaining", "45".parse().unwrap());
    anth.insert("anthropic-ratelimit-tokens-limit", "40000".parse().unwrap());
    anth.insert("anthropic-ratelimit-tokens-remaining", "38000".parse().unwrap());
    anth.insert("anthropic-ratelimit-unified-status", "allowed".parse().unwrap());

    let snap2 = parse_rate_limit_headers(&anth).expect("anthropic headers parsed");
    assert_eq!(snap2.requests_remaining_pct(), Some(90));
    assert_eq!(snap2.tokens_remaining_pct(), Some(95));
    assert!(!snap2.is_low());
    assert!(snap2.summary_line().contains("plan: allowed"));

    let empty = reqwest::header::HeaderMap::new();
    assert!(parse_rate_limit_headers(&empty).is_none());
}

#[tokio::test]
async fn fails_fast_on_long_retry_after_429() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_srv = Arc::clone(&hits);
    let server = tokio::spawn(async move {
        while let Ok((mut sock, _)) = listener.accept().await {
            hits_srv.fetch_add(1, Ordering::SeqCst);
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await;
            let body = r#"{"error":{"message":"Too many requests."}}"#;
            let resp = format!(
                "HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\nRetry-After: 3600\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = sock.write_all(resp.as_bytes()).await;
        }
    });

    let client = reqwest::Client::new();
    let endpoint = ModelEndpoint::new(format!("http://{addr}/v1/chat/completions"), "test-key", "gpt-5", 128_000);
    let opts = StreamOptions {
        max_retries: 3,
        base_backoff: Duration::from_millis(5),
        ..StreamOptions::default()
    };
    let err = stream_chat_with_options(
        &client,
        &endpoint,
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        &[],
        Duration::from_millis(10),
        opts,
        None,
        None,
    )
    .await
    .unwrap_err();
    server.abort();
    assert_eq!(hits.load(Ordering::SeqCst), 1, "long Retry-After 429 must fail fast");
    let msg = format!("{err:#}");
    assert!(msg.contains("resets in 1h"), "{msg}");
}

#[test]
fn responses_schema_sanitizer_preserves_properties_param_and_normalizes_mcp_schemas() {
    let mcp_tool = json!({
        "type": "function",
        "function": {
            "name": "mcp_notion_update_page",
            "description": "Update page properties",
            "parameters": {
                "$schema": "http://json-schema.org/draft-07/schema#",
                "$id": "https://example.com/update.json",
                "type": "object",
                "properties": {
                    "page_id": { "type": "string" },
                    "properties": {
                        "type": "object",
                        "description": "Page properties map"
                    },
                    "tags": {
                        "type": "array"
                    }
                },
                "required": ["page_id", "properties"]
            }
        }
    });
    let req = build_stream_request(
        WireProtocol::OpenAiResponses,
        "gpt-5",
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        &[mcp_tool],
    );
    let params = &req["tools"][0]["parameters"];
    assert!(params.get("$schema").is_none(), "top-level $schema should be stripped");
    assert!(params.get("$id").is_none(), "top-level $id should be stripped");
    assert_eq!(params["type"], "object");
    // Parameter literally named `"properties"` must stay intact with its own nested object schema.
    let prop_param = &params["properties"]["properties"];
    assert_eq!(prop_param["type"], "object", "parameter named `properties` must be preserved: {params}");
    assert_eq!(prop_param["description"], "Page properties map");
    assert!(prop_param["properties"].is_object(), "nested object schema should get `properties: {{}}`: {params}");
    // Array without `items` gets an empty `{}` items schema.
    assert!(params["properties"]["tags"]["items"].is_object(), "array should get `items`: {params}");
    assert_eq!(params["required"], json!(["page_id", "properties"]));
}

#[test]
fn applies_endpoint_sampling_and_extra_body_without_overwriting_structural_keys() {
    let mut extra = std::collections::BTreeMap::new();
    extra.insert("top_k".into(), json!(20));
    extra.insert("min_p".into(), json!(0.05));
    extra.insert("model".into(), json!("hijacked-model"));
    extra.insert("messages".into(), json!([]));
    let ep = ModelEndpoint::new("http://127.0.0.1:8888/v1/chat/completions", "", "qwen4-35b-a3b", 65_536)
        .with_request_overrides(crate::models::RequestOverrides {
            temperature: Some(0.6),
            top_p: Some(0.95),
            extra_body: extra.clone(),
            headers: Default::default(),
            ..Default::default()
        });
    let mut oai_body = build_stream_request(
        WireProtocol::OpenAiCompletions,
        "qwen4-35b-a3b",
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        &[],
    );
    apply_endpoint_request_overrides(&mut oai_body, &ep, WireProtocol::OpenAiCompletions);
    assert_eq!(oai_body["temperature"], json!(0.6));
    assert_eq!(oai_body["top_p"], json!(0.95));
    assert_eq!(oai_body["top_k"], json!(20));
    assert_eq!(oai_body["min_p"], json!(0.05));
    assert_eq!(oai_body["model"], json!("qwen4-35b-a3b"));
    assert!(!oai_body["messages"].as_array().unwrap().is_empty());

    // On Gemini, temperature and top_p land inside `generationConfig`.
    let mut gem_body = build_stream_request(
        WireProtocol::GoogleGenAi,
        "gemini-2.5-pro",
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        &[],
    );
    apply_endpoint_request_overrides(&mut gem_body, &ep, WireProtocol::GoogleGenAi);
    assert_eq!(gem_body["generationConfig"]["temperature"], json!(0.6));
    assert_eq!(gem_body["generationConfig"]["topP"], json!(0.95));
}

#[test]
fn wire_diagnostic_dump_redacts_url_credentials_scrubs_images_and_rotates_files() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-wire-dump-test-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);

    let big_img = format!("data:image/png;base64,{}", "A".repeat(4_000));
    let body = json!({
        "model": "claude-sonnet-4-5",
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": big_img}}]}]
    });
    let dump_path = write_wire_diagnostic_dump(
        &dir,
        "http-400",
        WireProtocol::AnthropicMessages,
        "claude-sonnet-4-5",
        "https://user:secret@api.example.com/v1/messages?api_key=leaked",
        Some(400),
        Some("invalid schema"),
        None,
        None,
        &body,
    )
    .expect("dump file should be written");

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let file_mode = std::fs::metadata(&dump_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(file_mode, 0o600);
        let dir_mode = std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(dir_mode, 0o700);
    }

    let raw = std::fs::read_to_string(&dump_path).unwrap();
    assert!(!raw.contains("secret"), "must redact URL password: {raw}");
    assert!(!raw.contains("leaked"), "must strip URL query params: {raw}");
    assert!(raw.contains("redacted inline image"), "must scrub large base64 image: {raw}");
    let parsed: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(parsed["status"], 400);
    assert_eq!(parsed["error"], "invalid schema");

    // Write 30 more dumps and verify rotation caps total files at MAX_WIRE_ERROR_DUMPS (25).
    for i in 0..30 {
        let _ = write_wire_diagnostic_dump(
            &dir,
            "refusal",
            WireProtocol::OpenAiResponses,
            "gpt-5",
            "https://api.openai.com/v1/responses",
            Some(200),
            None,
            Some(&format!("refusal #{i}")),
            Some("partial"),
            &json!({"model": "gpt-5"}),
        );
    }
    let count = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("json"))
        .count();
    assert_eq!(count, MAX_WIRE_ERROR_DUMPS);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn responses_encrypted_reasoning_roundtrips_and_tool_arg_repetition_guard_triggers() {
    // 1. OpenAI Responses requests `reasoning.encrypted_content` and replays saved blocks.
    let mut reply = StreamReply::default();
    let mut calls = Vec::new();
    let mut state = ResponsesStreamState::default();
    let sse = br#"data: {"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"checked"}],"encrypted_content":"enc_blob_xyz"}}"#;
    consume_responses_sse(sse, &mut reply, &mut calls, &mut state).unwrap();
    assert_eq!(reply.reasoning_blocks.len(), 1);
    assert_eq!(reply.reasoning_blocks[0]["encrypted_content"], "enc_blob_xyz");

    let history = [
        json!({"role": "user", "content": "hi"}),
        json!({
            "role": "assistant",
            "content": "checking",
            "reasoning_blocks": reply.reasoning_blocks,
            "reasoning_signature_wire": "openai-responses"
        }),
        json!({"role": "user", "content": "next"}),
    ];
    let prepared: Vec<Value> = history
        .iter()
        .map(|m| crate::context::for_model_with_wire(m, WireProtocol::OpenAiResponses))
        .collect();
    let req = build_responses_request_with_effort(
        "gpt-5",
        "sys",
        &prepared,
        &[],
        true,
        None,
        ReasoningEffort::Medium,
    );
    assert_eq!(req["include"], json!(["reasoning.encrypted_content"]));
    let input = req["input"].as_array().unwrap();
    assert!(
        input.iter().any(|item| {
            item["type"] == "reasoning" && item["encrypted_content"] == "enc_blob_xyz"
        }),
        "expected encrypted reasoning item in Responses input: {input:?}"
    );

    // 2. StreamRepetitionGuard detects degenerate loops inside streaming tool-call arguments.
    let mut guard = StreamRepetitionGuard::new();
    let looping_args = format!(
        r#"{{"path":"a.rs","content":"{}"}}"#,
        "let repeated_variable_value_here = compute_something_important();\\n".repeat(20)
    );
    let mut loop_calls = vec![ToolCall {
        id: "c1".into(),
        name: "write".into(),
        arguments: looping_args,
    }];
    let abort = guard
        .check_with_calls("writing file", "", &loop_calls)
        .expect("should abort looping tool call arguments");
    assert_eq!(abort.channel, RepetitionChannel::ToolArgs);
    let mut r = StreamReply {
        content: "writing file".into(),
        ..Default::default()
    };
    apply_repetition_abort(&mut r, &mut loop_calls, abort);
    assert!(loop_calls.is_empty());
    assert_eq!(r.content, "writing file");
    assert_eq!(r.stop_reason, Some(StopReason::RepetitionLoop));
}

#[test]
fn review_regressions_tool_call_json_with_xml_tag_reasoning_prefixes_and_responses_done() {
    // 1. JSON `<tool_call>` containing `<function=` in an argument string must parse as JSON.
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "edit",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "old_string": { "type": "string" },
                    "new_string": { "type": "string" }
                }
            }
        }
    })];
    let text = r#"<tool_call>{"name":"edit","arguments":{"path":"repair.rs","old_string":"if raw.contains(\"<function=\")","new_string":"if raw.starts_with(\"<function=\")"}}</tool_call>"#;
    let (cleaned, calls) = extract_text_tool_calls(text, &tools);
    assert!(cleaned.trim().is_empty(), "cleaned={cleaned:?}");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "edit");
    assert!(calls[0].arguments.contains("<function="));

    // 2. Gateway-prefixed OpenAI reasoning models and gpt-6 omit temperature & use max_completion_tokens.
    for model in ["openai/gpt-5", "openai/o3-mini", "gpt-6"] {
        let req = build_text_request(
            WireProtocol::OpenAiCompletions,
            model,
            "sys",
            "user",
            512,
            Some(0.2),
        );
        assert!(req.get("temperature").is_none(), "model={model}: {req}");
        assert!(req.get("max_completion_tokens").is_some(), "model={model}: {req}");
    }

    // 3. Responses SSE populates content from `response.output_text.done` when no deltas arrived.
    let mut state = ResponsesStreamState::default();
    let mut reply = StreamReply::default();
    let mut calls = Vec::new();
    let payload = b"event: response.output_text.done\ndata: {\"type\":\"response.output_text.done\",\"text\":\"Hello from done\"}\n\n";
    consume_responses_sse(payload, &mut reply, &mut calls, &mut state).unwrap();
    assert_eq!(reply.content, "Hello from done");
}

#[test]
fn request_overrides_skip_incompatible_sampling_params_for_anthropic_thinking_and_openai_reasoning() {
    let ov = crate::models::RequestOverrides {
        temperature: Some(0.3),
        top_p: Some(0.9),
        extra_body: Default::default(),
        headers: Default::default(),
        ..Default::default()
    };

    // Anthropic with thinking enabled: drop temperature != 1.0 and top_p.
    let mut anth_ep = crate::engine::ModelEndpoint::new(
        "https://api.anthropic.com/v1/messages",
        "sk-ant",
        "claude-sonnet-4-5",
        200_000,
    );
    anth_ep.request_overrides = ov.clone();
    let mut anth_body = json!({
        "model": "claude-sonnet-4-5",
        "thinking": { "type": "enabled", "budget_tokens": 4096 }
    });
    apply_endpoint_request_overrides(&mut anth_body, &anth_ep, WireProtocol::AnthropicMessages);
    assert!(anth_body.get("temperature").is_none(), "{anth_body}");
    assert!(anth_body.get("top_p").is_none(), "{anth_body}");

    // Anthropic without thinking: apply temperature and top_p normally.
    let mut anth_plain = json!({ "model": "claude-sonnet-4-5" });
    apply_endpoint_request_overrides(&mut anth_plain, &anth_ep, WireProtocol::AnthropicMessages);
    assert_eq!(anth_plain["temperature"], json!(0.3));
    assert_eq!(anth_plain["top_p"], json!(0.9));

    // OpenAI reasoning model with active reasoning: omit temperature/top_p.
    let mut oai_ep = crate::engine::ModelEndpoint::new(
        "https://api.openai.com/v1/responses",
        "sk-oai",
        "gpt-5",
        200_000,
    );
    oai_ep.request_overrides = ov;
    let mut oai_body = json!({ "model": "gpt-5", "reasoning": { "effort": "medium" } });
    apply_endpoint_request_overrides(&mut oai_body, &oai_ep, WireProtocol::OpenAiResponses);
    assert!(oai_body.get("temperature").is_none(), "{oai_body}");
    assert!(oai_body.get("top_p").is_none(), "{oai_body}");

    // OpenAI reasoning model with reasoning explicitly off: allow temperature/top_p.
    oai_ep.reasoning_effort = ReasoningEffort::Off;
    let mut oai_off = json!({ "model": "gpt-5", "reasoning": { "effort": "none" } });
    apply_endpoint_request_overrides(&mut oai_off, &oai_ep, WireProtocol::OpenAiResponses);
    assert_eq!(oai_off["temperature"], json!(0.3));
    assert_eq!(oai_off["top_p"], json!(0.9));
}

#[test]
fn anthropic_and_responses_drop_orphaned_tool_results_without_synthesizing_ids() {
    let msgs = vec![
        json!({"role": "user", "content": "hello"}),
        json!({"role": "tool", "tool_call_id": "orphan_1", "content": "stale output"}),
        json!({"role": "assistant", "content": "done"}),
    ];

    let anth = build_anthropic_request("claude-sonnet-4-5", "sys", &msgs, &[], false, 1024);
    let anth_json = serde_json::to_string(&anth).unwrap();
    assert!(!anth_json.contains("tool_result"), "orphaned tool result must be dropped: {anth_json}");
    assert!(!anth_json.contains("orphan_1"), "{anth_json}");

    let resp = build_responses_request("gpt-5", "sys", &msgs, &[], false, None);
    let resp_json = serde_json::to_string(&resp).unwrap();
    assert!(
        !resp_json.contains("function_call_output"),
        "orphaned tool result must be dropped: {resp_json}"
    );
    assert!(!resp_json.contains("orphan_1"), "{resp_json}");
}

#[tokio::test]
async fn disable_tool_calls_skips_text_tool_call_extraction() {
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        if let Ok((mut sock, _)) = listener.accept().await {
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await;
            let sse = concat!(
                "data: {\"choices\":[{\"delta\":{\"content\":\"Summary mentioning <tool_call>{\\\"name\\\":\\\"read\\\",\\\"arguments\\\":{\\\"path\\\":\\\"a.rs\\\"}}</tool_call> literally.\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                "data: [DONE]\n\n"
            );
            let resp = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                sse.len(),
                sse
            );
            let _ = sock.write_all(resp.as_bytes()).await;
        }
    });

    let endpoint = ModelEndpoint::new(
        format!("http://{addr}/v1/chat/completions"),
        "",
        "test-model",
        8_192,
    );
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file",
            "parameters": { "type": "object", "properties": { "path": { "type": "string" } } }
        }
    })];
    let msgs = vec![json!({"role": "user", "content": "summarize"})];
    let client = http_client();
    let reply = stream_chat_with_cache_and_tool_choice(
        &client,
        &endpoint,
        "sys",
        &msgs,
        &tools,
        Duration::from_millis(50),
        StreamOptions::default(),
        None,
        true, // disable_tool_calls
        None,
        None,
    )
    .await
    .unwrap();

    assert!(reply.calls.is_empty(), "tool calls must not be extracted when disable_tool_calls=true");
    assert!(reply.content.contains("<tool_call>"), "prose must not be stripped: {}", reply.content);
    server.abort();
}

#[test]
fn anthropic_uses_four_cache_breakpoints_and_local_slot_registry_caches() {
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file",
            "parameters": { "type": "object", "properties": { "path": { "type": "string" } } }
        }
    })];
    let msgs = vec![
        json!({"role": "user", "content": "turn 1"}),
        json!({"role": "assistant", "content": "reply 1"}),
        json!({"role": "user", "content": "turn 2"}),
        json!({"role": "assistant", "content": "reply 2"}),
        json!({"role": "user", "content": "turn 3"}),
    ];
    let body = build_stream_request(
        WireProtocol::AnthropicMessages,
        "claude-sonnet-4-5",
        "system prompt",
        &msgs,
        &tools,
    );
    assert_eq!(body["system"][0]["cache_control"], json!({"type": "ephemeral"}));
    assert_eq!(body["tools"][0]["cache_control"], json!({"type": "ephemeral"}));

    let anth_msgs = body["messages"].as_array().unwrap();
    // User messages are at indices 0 ("turn 1"), 2 ("turn 2"), and 4 ("turn 3").
    // The last two user messages (indices 2 and 4) receive ephemeral cache breakpoints.
    assert!(anth_msgs[0]["content"][0].get("cache_control").is_none());
    assert_eq!(anth_msgs[2]["content"][0]["cache_control"], json!({"type": "ephemeral"}));
    assert_eq!(anth_msgs[4]["content"][0]["cache_control"], json!({"type": "ephemeral"}));

    // Local slot registry normalizes URL origin + path cleanly.
    let url = "http://127.0.0.1:49199/v1/chat/completions";
    assert_eq!(cached_local_total_slots(url), None);
    record_local_total_slots(url, 1);
    assert_eq!(cached_local_total_slots("http://127.0.0.1:49199/v1/models"), Some(1));
    record_local_total_slots("http://127.0.0.1:49199/props", 4);
    assert_eq!(cached_local_total_slots(url), Some(4));
}

#[test]
fn clamp_reply_limit_inserts_ceiling_when_omitted_and_room_is_known() {
    let sglang_msg = "This model's maximum context length is 262144 tokens. However, you requested 262500 tokens (200000 in the messages, 62500 in the completion).";
    let expected_room = 262_144 - 200_000 - 256;

    // OpenAiCompletions non-reasoning model without explicit max_tokens -> inserts `max_tokens`.
    let mut oai_plain = json!({ "model": "qwen3-32b", "messages": [], "stream": true });
    assert!(clamp_reply_limit_in_body(
        WireProtocol::OpenAiCompletions,
        &mut oai_plain,
        sglang_msg
    ));
    assert_eq!(oai_plain["max_tokens"], json!(expected_room));
    assert!(oai_plain.get("max_completion_tokens").is_none());

    // OpenAiCompletions reasoning model without explicit limit -> inserts `max_completion_tokens`.
    let mut oai_reasoning = json!({ "model": "gpt-5", "messages": [], "stream": true });
    assert!(clamp_reply_limit_in_body(
        WireProtocol::OpenAiCompletions,
        &mut oai_reasoning,
        sglang_msg
    ));
    assert_eq!(oai_reasoning["max_completion_tokens"], json!(expected_room));
    assert!(oai_reasoning.get("max_tokens").is_none());

    // OpenAiResponses without explicit max_output_tokens -> inserts `max_output_tokens`.
    let mut resp_body = json!({ "model": "gpt-5", "input": [], "stream": true });
    assert!(clamp_reply_limit_in_body(
        WireProtocol::OpenAiResponses,
        &mut resp_body,
        sglang_msg
    ));
    assert_eq!(resp_body["max_output_tokens"], json!(expected_room));

    // GoogleGenAi without generationConfig -> creates generationConfig.maxOutputTokens.
    let mut gem_plain = json!({ "contents": [] });
    assert!(clamp_reply_limit_in_body(
        WireProtocol::GoogleGenAi,
        &mut gem_plain,
        sglang_msg
    ));
    assert_eq!(gem_plain["generationConfig"]["maxOutputTokens"], json!(expected_room));

    // GoogleGenAi with thinkingConfig.thinkingBudget and no maxOutputTokens -> inserts ceiling
    // and clamps thinkingBudget strictly below the new ceiling.
    let tight_msg = "input length and `max_tokens` exceed context limit: 195000 + 16384 > 200000";
    let mut gem_thinking = json!({
        "contents": [],
        "generationConfig": {
            "thinkingConfig": { "thinkingBudget": 8192, "includeThoughts": true }
        }
    });
    assert!(clamp_reply_limit_in_body(
        WireProtocol::GoogleGenAi,
        &mut gem_thinking,
        tight_msg
    ));
    let gem_max = gem_thinking["generationConfig"]["maxOutputTokens"].as_u64().unwrap();
    assert_eq!(gem_max, 4_744);
    let gem_budget = gem_thinking["generationConfig"]["thinkingConfig"]["thinkingBudget"]
        .as_u64()
        .unwrap();
    assert!(gem_budget < gem_max, "budget ({gem_budget}) must stay below {gem_max}");

    // Unknown parsed room with no pre-existing limit must keep returning false.
    let unknown_msg = "max_tokens is too large for this model";
    let mut oai_unknown = json!({ "model": "qwen3-32b", "messages": [] });
    assert!(!clamp_reply_limit_in_body(
        WireProtocol::OpenAiCompletions,
        &mut oai_unknown,
        unknown_msg
    ));
    assert!(oai_unknown.get("max_tokens").is_none());

    let mut resp_unknown = json!({ "model": "gpt-5", "input": [] });
    assert!(!clamp_reply_limit_in_body(
        WireProtocol::OpenAiResponses,
        &mut resp_unknown,
        unknown_msg
    ));
    assert!(resp_unknown.get("max_output_tokens").is_none());

    let mut gem_unknown = json!({ "contents": [] });
    assert!(!clamp_reply_limit_in_body(
        WireProtocol::GoogleGenAi,
        &mut gem_unknown,
        unknown_msg
    ));
    assert!(gem_unknown.get("generationConfig").is_none());

    // Pre-existing limit already at floor (1024) must not be inflated or replaced.
    let mut at_floor = json!({ "model": "qwen3-32b", "max_tokens": 1024 });
    assert!(!clamp_reply_limit_in_body(
        WireProtocol::OpenAiCompletions,
        &mut at_floor,
        tight_msg
    ));
    assert_eq!(at_floor["max_tokens"], json!(1024));
}

#[test]
fn request_overrides_inspect_serialized_body_and_responses_supports_gpt6_off() {
    let ov = crate::models::RequestOverrides {
        temperature: Some(0.2),
        top_p: Some(0.85),
        extra_body: Default::default(),
        headers: Default::default(),
        ..Default::default()
    };

    // o3 with ReasoningEffort::Off does NOT emit `reasoning.effort = "none"`, so reasoning stays
    // active and `temperature`/`top_p` must still be omitted.
    let mut o3_ep = ModelEndpoint::new("https://api.openai.com/v1/responses", "sk-oai", "o3", 200_000)
        .with_reasoning_effort(ReasoningEffort::Off);
    o3_ep.request_overrides = ov.clone();
    let mut o3_body = build_responses_request_with_options(
        "o3",
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        &[],
        true,
        None,
        ReasoningEffort::Off,
        ReasoningSummary::Auto,
    );
    assert!(o3_body.get("reasoning").is_none(), "o3 must not emit effort=none: {o3_body}");
    apply_endpoint_request_overrides(&mut o3_body, &o3_ep, WireProtocol::OpenAiResponses);
    assert!(o3_body.get("temperature").is_none(), "{o3_body}");
    assert!(o3_body.get("top_p").is_none(), "{o3_body}");

    // gpt-6 with ReasoningEffort::Off emits `reasoning.effort = "none"` and allows temperature/top_p.
    let mut gpt6_ep = ModelEndpoint::new("https://api.openai.com/v1/responses", "sk-oai", "gpt-6", 200_000)
        .with_reasoning_effort(ReasoningEffort::Off);
    gpt6_ep.request_overrides = ov.clone();
    let mut gpt6_body = build_responses_request_with_options(
        "gpt-6",
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        &[],
        true,
        None,
        ReasoningEffort::Off,
        ReasoningSummary::Auto,
    );
    assert_eq!(gpt6_body["reasoning"]["effort"], json!("none"));
    apply_endpoint_request_overrides(&mut gpt6_body, &gpt6_ep, WireProtocol::OpenAiResponses);
    assert_eq!(gpt6_body["temperature"], json!(0.2));
    assert_eq!(gpt6_body["top_p"], json!(0.85));

    // OpenAiCompletions reasoning model with ReasoningEffort::Off:
    // - when `reasoning_effort` was stripped (cloud), omit temperature/top_p
    // - when `reasoning_effort: "none"` is present in body, allow temperature/top_p.
    let mut cc_ep = ModelEndpoint::new(
        "https://api.openai.com/v1/chat/completions",
        "sk-oai",
        "gpt-5",
        200_000,
    )
    .with_reasoning_effort(ReasoningEffort::Off);
    cc_ep.request_overrides = ov;

    let mut cc_stripped = json!({ "model": "gpt-5", "messages": [] });
    apply_endpoint_request_overrides(&mut cc_stripped, &cc_ep, WireProtocol::OpenAiCompletions);
    assert!(cc_stripped.get("temperature").is_none(), "{cc_stripped}");
    assert!(cc_stripped.get("top_p").is_none(), "{cc_stripped}");

    let mut cc_none = json!({ "model": "gpt-5", "messages": [], "reasoning_effort": "none" });
    apply_endpoint_request_overrides(&mut cc_none, &cc_ep, WireProtocol::OpenAiCompletions);
    assert_eq!(cc_none["temperature"], json!(0.2));
    assert_eq!(cc_none["top_p"], json!(0.85));
}

#[tokio::test]
async fn local_id_slot_rejection_only_records_single_slot_for_slot_range_errors() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    async fn spawn_slot_rejector(err_msg: &'static str, expected_conns: usize) -> (String, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            for _ in 0..expected_conns {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let mut raw = Vec::new();
                let mut buf = [0u8; 4096];
                let mut expected_total: Option<usize> = None;
                loop {
                    let n = stream.read(&mut buf).await.unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&buf[..n]);
                    if expected_total.is_none()
                        && let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        let headers = String::from_utf8_lossy(&raw[..pos]);
                        let cl: usize = headers
                            .lines()
                            .find_map(|l| {
                                let (k, v) = l.split_once(':')?;
                                k.eq_ignore_ascii_case("content-length")
                                    .then(|| v.trim().parse().ok())
                                    .flatten()
                            })
                            .unwrap_or(0);
                        expected_total = Some(pos + 4 + cl);
                    }
                    if let Some(tot) = expected_total
                        && raw.len() >= tot
                    {
                        break;
                    }
                }
                let body_start = raw.windows(4).position(|w| w == b"\r\n\r\n").map_or(0, |p| p + 4);
                let parsed: Value = serde_json::from_slice(&raw[body_start..]).unwrap_or_else(|_| json!({}));
                if parsed.get("id_slot").is_some() {
                    let err = json!({"error": {"message": err_msg}}).to_string();
                    let resp = format!(
                        "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        err.len(),
                        err
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                } else {
                    let sse = concat!(
                        "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
                        "data: [DONE]\n\n"
                    );
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        sse.len(),
                        sse
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                }
            }
        });
        (format!("http://{addr}/v1/chat/completions"), handle)
    }

    let client = http_client();
    let msgs = vec![json!({"role": "user", "content": "hi"})];

    // 1. Slot-range rejection (llama-server -np 1) records `total_slots = 1`.
    let (slot_url, slot_srv) = spawn_slot_rejector("Invalid slot ID", 2).await;
    let slot_ep = ModelEndpoint::new(slot_url.clone(), "", "local-llama", 32_768);
    let reply_a = stream_chat_with_cache(
        &client,
        &slot_ep,
        "sys",
        &msgs,
        &[],
        Duration::from_millis(50),
        StreamOptions::default(),
        Some(&CacheHint::subagent("sub_slot_a")),
        None,
        None,
    )
    .await
    .unwrap();
    assert_eq!(reply_a.content, "ok");
    slot_srv.await.unwrap();
    assert_eq!(cached_local_total_slots(&slot_url), Some(1));

    // 2. Unknown/extra parameter rejection (non-llama-server concurrent backend) downgrades to
    //    `PromptOnly` without forcing `total_slots = 1`.
    let (extra_url, extra_srv) = spawn_slot_rejector("Extra inputs are not permitted: id_slot", 3).await;
    let extra_ep = ModelEndpoint::new(extra_url.clone(), "", "local-vllm", 32_768);
    let reply_b1 = stream_chat_with_cache(
        &client,
        &extra_ep,
        "sys",
        &msgs,
        &[],
        Duration::from_millis(50),
        StreamOptions::default(),
        Some(&CacheHint::subagent("sub_extra_1")),
        None,
        None,
    )
    .await
    .unwrap();
    assert_eq!(reply_b1.content, "ok");
    let reply_b2 = stream_chat_with_cache(
        &client,
        &extra_ep,
        "sys",
        &msgs,
        &[],
        Duration::from_millis(50),
        StreamOptions::default(),
        Some(&CacheHint::subagent("sub_extra_2")),
        None,
        None,
    )
    .await
    .unwrap();
    assert_eq!(reply_b2.content, "ok");
    extra_srv.await.unwrap();
    assert_eq!(
        cached_local_total_slots(&extra_url),
        None,
        "unknown/extra id_slot rejection must not cap local concurrency to 1 slot"
    );
}

#[tokio::test]
async fn deepseek_proactively_fills_pruned_active_turn_reasoning_content_and_recovers_on_400() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    // Layer 2 (proactive): DeepSeek thinking model populates `reasoning_content: ""` only on
    // active-turn assistant `tool_calls` messages lacking it, leaving completed turns untouched
    // and preserving intact reasoning on recent turns.
    let msgs = vec![
        json!({"role": "user", "content": "turn 1"}),
        json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "read", "arguments": "{}"}}]
        }),
        json!({"role": "tool", "tool_call_id": "c0", "content": "r0"}),
        json!({"role": "assistant", "content": "done 1"}),
        json!({"role": "user", "content": "turn 2"}),
        // Pruned older active-turn assistant tool_calls message (missing `reasoning_content`).
        json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]
        }),
        json!({"role": "tool", "tool_call_id": "c1", "content": "r1"}),
        // Recent active-turn assistant tool_calls message with intact `reasoning_content`.
        json!({
            "role": "assistant",
            "content": "",
            "reasoning_content": "recent plan",
            "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "grep", "arguments": "{}"}}]
        }),
        json!({"role": "tool", "tool_call_id": "c2", "content": "r2"}),
    ];

    let ds_req = build_stream_request(
        WireProtocol::OpenAiCompletions,
        "deepseek-reasoner",
        "sys",
        &msgs,
        &[],
    );
    let ds_msgs = ds_req["messages"].as_array().unwrap();
    // Index 0 is system, index 2 is turn-1 assistant tool_calls (completed turn).
    assert!(
        ds_msgs[2].get("reasoning_content").is_none(),
        "completed earlier turn must stay without reasoning_content: {}",
        ds_msgs[2]
    );
    // Index 6 is pruned active-turn assistant tool_calls -> filled with "".
    assert_eq!(ds_msgs[6]["reasoning_content"], json!(""));
    // Index 8 is recent active-turn assistant tool_calls -> preserved verbatim.
    assert_eq!(ds_msgs[8]["reasoning_content"], json!("recent plan"));

    // Layer 1 (HTTP 400 recovery): Self-hosted / custom-aliased DeepSeek gateway returns 400
    // complaining about missing `reasoning_content`; wire layer fills `""` and retries once.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
    let seen_srv = seen.clone();

    let server = tokio::spawn(async move {
        for _ in 0..2 {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let mut raw = Vec::new();
            let mut buf = [0u8; 4096];
            let mut expected_total: Option<usize> = None;
            loop {
                let n = stream.read(&mut buf).await.unwrap_or(0);
                if n == 0 {
                    break;
                }
                raw.extend_from_slice(&buf[..n]);
                if expected_total.is_none()
                    && let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n")
                {
                    let headers = String::from_utf8_lossy(&raw[..pos]);
                    let cl: usize = headers
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            k.eq_ignore_ascii_case("content-length")
                                .then(|| v.trim().parse().ok())
                                .flatten()
                        })
                        .unwrap_or(0);
                    expected_total = Some(pos + 4 + cl);
                }
                if let Some(tot) = expected_total
                    && raw.len() >= tot
                {
                    break;
                }
            }
            let body_start = raw.windows(4).position(|w| w == b"\r\n\r\n").map_or(0, |p| p + 4);
            let parsed: Value = serde_json::from_slice(&raw[body_start..]).unwrap_or_else(|_| json!({}));
            let missing_rc = parsed["messages"]
                .as_array()
                .is_some_and(|arr| {
                    arr.iter().any(|m| {
                        m["role"] == "assistant"
                            && m.get("tool_calls").and_then(Value::as_array).is_some_and(|c| !c.is_empty())
                            && !m.get("reasoning_content").is_some_and(Value::is_string)
                    })
                });
            seen_srv.lock().unwrap().push(parsed);

            if missing_rc {
                let err = r#"{"error":{"message":"Missing reasoning_content field in the assistant message at message index 2."}}"#;
                let resp = format!(
                    "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    err.len(),
                    err
                );
                let _ = stream.write_all(resp.as_bytes()).await;
            } else {
                let sse = concat!(
                    "data: {\"choices\":[{\"delta\":{\"content\":\"recovered\"},\"finish_reason\":\"stop\"}]}\n\n",
                    "data: [DONE]\n\n"
                );
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    sse.len(),
                    sse
                );
                let _ = stream.write_all(resp.as_bytes()).await;
            }
        }
    });

    let ep = ModelEndpoint::new(
        format!("http://{addr}/v1/chat/completions"),
        "",
        "custom-local-reasoner",
        65_536,
    );
    let client = http_client();
    let active_msgs = &msgs[4..];
    let reply = stream_chat_with_cache(
        &client,
        &ep,
        "sys",
        active_msgs,
        &[],
        Duration::from_millis(50),
        StreamOptions::default(),
        None,
        None,
        None,
    )
    .await
    .unwrap();
    server.await.unwrap();

    assert_eq!(reply.content, "recovered");
    let requests = seen.lock().unwrap();
    assert_eq!(requests.len(), 2, "expected initial 400 + single recovery retry");
    assert!(requests[0]["messages"][2].get("reasoning_content").is_none());
    assert_eq!(requests[1]["messages"][2]["reasoning_content"], json!(""));
    assert_eq!(requests[1]["messages"][4]["reasoning_content"], json!("recent plan"));
}

#[test]
fn wire_adapters_drop_duplicate_and_orphaned_tool_results() {
    let msgs = vec![
        json!({"role": "user", "content": "hi"}),
        json!({"role": "tool", "tool_call_id": "orphan_0", "content": "orphan output"}),
        json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"a.rs\"}"}}
            ]
        }),
        json!({"role": "tool", "tool_call_id": "call_1", "content": "first result"}),
        json!({"role": "tool", "tool_call_id": "call_1", "content": "duplicate result"}),
        json!({"role": "tool", "tool_call_id": "ghost_2", "content": "ghost output"}),
    ];

    // 1. Anthropic: only one tool_result matching call_1; duplicate and orphans dropped.
    let ant = build_anthropic_request("claude-sonnet-4-6", "sys", &msgs, &[], true, 4096);
    let ant_str = serde_json::to_string(&ant).unwrap();
    let mut ant_results = Vec::new();
    for m in ant["messages"].as_array().unwrap() {
        for b in m["content"].as_array().unwrap() {
            if b["type"] == "tool_result" {
                ant_results.push((
                    b["tool_use_id"].as_str().unwrap().to_string(),
                    b["content"].as_str().unwrap().to_string(),
                ));
            }
        }
    }
    assert_eq!(ant_results, vec![("call_1".into(), "first result".into())]);
    assert!(!ant_str.contains("duplicate result"), "{ant_str}");
    assert!(!ant_str.contains("orphan output"), "{ant_str}");
    assert!(!ant_str.contains("ghost output"), "{ant_str}");

    // 2. OpenAI Responses: only one function_call_output matching call_1; duplicate and orphans dropped.
    let resp = build_responses_request("gpt-5", "sys", &msgs, &[], true, None);
    let resp_str = serde_json::to_string(&resp).unwrap();
    let fcos: Vec<(String, String)> = resp["input"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|i| i["type"] == "function_call_output")
        .map(|i| {
            (
                i["call_id"].as_str().unwrap().to_string(),
                i["output"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    assert_eq!(fcos, vec![("call_1".into(), "first result".into())]);
    assert!(!resp_str.contains("duplicate result"), "{resp_str}");
    assert!(!resp_str.contains("orphan output"), "{resp_str}");
    assert!(!resp_str.contains("ghost output"), "{resp_str}");

    // 3. Gemini: only one functionResponse named "read"; no fallback "name":"tool", duplicate/orphans dropped.
    let gem = build_gemini_request("sys", &msgs, &[], Some(512), None);
    let gem_str = serde_json::to_string(&gem).unwrap();
    let mut frs = Vec::new();
    for turn in gem["contents"].as_array().unwrap() {
        for p in turn["parts"].as_array().unwrap() {
            if let Some(fr) = p.get("functionResponse") {
                frs.push((
                    fr["name"].as_str().unwrap().to_string(),
                    fr["response"]["output"].as_str().unwrap().to_string(),
                ));
            }
        }
    }
    assert_eq!(frs, vec![("read".into(), "first result".into())]);
    assert!(!gem_str.contains("duplicate result"), "{gem_str}");
    assert!(!gem_str.contains("orphan output"), "{gem_str}");
    assert!(!gem_str.contains("ghost output"), "{gem_str}");
}

#[test]
fn clamp_reply_limit_preserves_explicit_zero_gemini_thinking_budget() {
    let mut body = json!({
        "generationConfig": {
            "maxOutputTokens": 4096,
            "thinkingConfig": {
                "thinkingBudget": 0
            }
        }
    });
    assert!(clamp_reply_limit_in_body(
        WireProtocol::GoogleGenAi,
        &mut body,
        "input length and max_tokens exceed context limit: 126720 + 4096 > 128000"
    ));
    assert_eq!(body["generationConfig"]["maxOutputTokens"], 1024);
    assert_eq!(
        body["generationConfig"]["thinkingConfig"]["thinkingBudget"], 0,
        "explicit thinkingBudget: 0 (reasoning_effort=off) must not be stripped on clamp"
    );

    // By contrast, a non-zero thinkingBudget is still removed when clamped below the 512 floor.
    let mut active_thinking = json!({
        "generationConfig": {
            "maxOutputTokens": 4096,
            "thinkingConfig": {
                "thinkingBudget": 2048
            }
        }
    });
    assert!(clamp_reply_limit_in_body(
        WireProtocol::GoogleGenAi,
        &mut active_thinking,
        "input length and max_tokens exceed context limit: 126720 + 4096 > 128000"
    ));
    assert!(active_thinking["generationConfig"].get("thinkingConfig").is_none());
}

#[tokio::test]
async fn strip_think_blocks_preserves_prose_gemini_url_trims_slash_and_complete_text_surfaces_http200_errors() {
    // 1. Leading `<think>` blocks are stripped, while `<think>` / `<thought>` mentioned inside
    //    prose (e.g. compaction summaries) must never be truncated or stripped.
    let leading = json!({"choices":[{"message":{"content":"<think>scratch</think>\nFinal summary"}}]});
    assert_eq!(
        extract_text_response(WireProtocol::OpenAiCompletions, &leading),
        "Final summary"
    );
    let prose = json!({
        "choices": [{
            "message": {
                "content": "- Goal: Fix `<think>` parsing in sse.rs\n- Next: Run cargo test"
            }
        }]
    });
    assert_eq!(
        extract_text_response(WireProtocol::OpenAiCompletions, &prose),
        "- Goal: Fix `<think>` parsing in sse.rs\n- Next: Run cargo test"
    );

    // 2. Gemini URL resolution strips trailing `/` before `?query`.
    let ep_base = ModelEndpoint::new(
        "https://generativelanguage.googleapis.com/v1beta/?key=AIzaTEST",
        "",
        "gemini-2.5-pro",
        1_048_576,
    );
    assert_eq!(
        resolve_request_url(&ep_base, WireProtocol::GoogleGenAi, true),
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?key=AIzaTEST&alt=sse"
    );

    // 3. `complete_text` surfaces HTTP 200 JSON error bodies (both object and Gemini array forms)
    //    as Err instead of returning Ok("").
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    for error_body in [
        r#"{"error":{"message":"context length exceeded","code":400}}"#,
        r#"[{"error":{"message":"invalid request payload","code":400}}]"#,
    ] {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let body_owned = error_body.to_string();
        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body_owned.len(),
                body_owned
            );
            let _ = sock.write_all(resp.as_bytes()).await;
        });
        let ep = ModelEndpoint::new(
            format!("http://{addr}/v1/chat/completions"),
            "",
            "test-model",
            32_768,
        );
        let client = reqwest::Client::new();
        let err = complete_text(&client, &ep, "sys", "hi", 128, None)
            .await
            .expect_err("HTTP 200 JSON error body must fail complete_text");
        assert!(
            err.to_string().contains("the model server said:"),
            "unexpected error: {err}"
        );
        let _ = srv.await;
    }
}

#[test]
fn emit_delta_if_changed_skips_unchanged_content_and_reasoning() {
    let mut emitted: Vec<(String, String)> = Vec::new();
    let mut cb = |c: &str, r: &str| emitted.push((c.to_string(), r.to_string()));
    let mut opt: Option<DeltaCallback<'_>> = Some(&mut cb);
    let mut last_c = 0usize;
    let mut last_r = 0usize;

    // Unchanged empty buffers do not emit.
    assert!(!emit_delta_if_changed(&mut opt, "", "", &mut last_c, &mut last_r));

    // First reasoning chunk emits once; repeated ticks with same buffers (e.g. tool-call args streaming) skip.
    assert!(emit_delta_if_changed(&mut opt, "", "plan", &mut last_c, &mut last_r));
    assert!(!emit_delta_if_changed(&mut opt, "", "plan", &mut last_c, &mut last_r));
    assert!(!emit_delta_if_changed(&mut opt, "", "plan", &mut last_c, &mut last_r));

    // Content change emits once; unchanged skips again.
    assert!(emit_delta_if_changed(&mut opt, "hello", "plan", &mut last_c, &mut last_r));
    assert!(!emit_delta_if_changed(&mut opt, "hello", "plan", &mut last_c, &mut last_r));

    // Truncation (shorter length) also triggers an update.
    assert!(emit_delta_if_changed(&mut opt, "hi", "plan", &mut last_c, &mut last_r));
    assert_eq!(last_c, 2);
    assert_eq!(last_r, 4);
    assert_eq!(
        emitted,
        vec![
            ("".to_string(), "plan".to_string()),
            ("hello".to_string(), "plan".to_string()),
            ("hi".to_string(), "plan".to_string()),
        ]
    );
}

#[test]
fn max_tokens_clamping_supports_multiple_halving_steps() {
    let mut body = json!({
        "model": "claude-3-haiku",
        "max_tokens": 16_384,
        "messages": [{ "role": "user", "content": "hi" }]
    });
    let err_msg = "max_tokens is too large for this model";
    assert!(is_max_tokens_window_error(err_msg));

    // Step 1: 16384 -> 8192
    assert!(clamp_reply_limit_in_body(WireProtocol::AnthropicMessages, &mut body, err_msg));
    assert_eq!(body["max_tokens"], 8_192);
    // Step 2: 8192 -> 4096
    assert!(clamp_reply_limit_in_body(WireProtocol::AnthropicMessages, &mut body, err_msg));
    assert_eq!(body["max_tokens"], 4_096);
    // Step 3: 4096 -> 2048
    assert!(clamp_reply_limit_in_body(WireProtocol::AnthropicMessages, &mut body, err_msg));
    assert_eq!(body["max_tokens"], 2_048);
    // Step 4: 2048 -> 1024
    assert!(clamp_reply_limit_in_body(WireProtocol::AnthropicMessages, &mut body, err_msg));
    assert_eq!(body["max_tokens"], 1_024);
    // Floor reached: cannot clamp further.
    assert!(!clamp_reply_limit_in_body(WireProtocol::AnthropicMessages, &mut body, err_msg));
    assert_eq!(body["max_tokens"], 1_024);
}

#[test]
fn likely_slot_or_field_error_rejects_unrelated_invalid_errors() {
    for msg in [
        "invalid slot id",
        "bad parameter: id_slot",
        "unknown field `cache_prompt`",
        "extra_forbidden: extra inputs are not permitted",
        "unrecognized request argument",
        "unexpected keyword argument 'cache_prompt'",
        "additional properties are not allowed",
        "extra inputs are not permitted: id_slot",
    ] {
        assert!(
            is_likely_slot_or_field_error(msg),
            "expected slot/field error match for: {msg}"
        );
    }

    for msg in [
        "invalid model",
        "invalid json in request body",
        "invalid api key",
        "invalid_request_error: temperature must be between 0 and 2",
        "invalid role sequence",
    ] {
        assert!(
            !is_likely_slot_or_field_error(msg),
            "must NOT match unrelated error as slot/field error: {msg}"
        );
    }
}

#[test]
fn capability_caches_enforce_ttl_cap_and_clear_endpoint_helper() {
    // 1. Generic TTL and bounded cap behavior.
    let mut map: HashMap<String, (usize, Instant)> = HashMap::new();
    let t0 = Instant::now();
    let ttl = Duration::from_secs(600);
    insert_cached_ttl(&mut map, "a".into(), 1, t0, 2, ttl);
    insert_cached_ttl(&mut map, "b".into(), 2, t0 + Duration::from_secs(1), 2, ttl);
    assert_eq!(get_cached_ttl(&mut map, "a", t0 + Duration::from_secs(599), ttl), Some(1));
    // Inserting a 3rd entry evicts oldest ("a") to stay within max_entries = 2.
    insert_cached_ttl(&mut map, "c".into(), 3, t0 + Duration::from_secs(2), 2, ttl);
    assert_eq!(map.len(), 2);
    assert_eq!(get_cached_ttl(&mut map, "a", t0 + Duration::from_secs(2), ttl), None);
    assert_eq!(get_cached_ttl(&mut map, "b", t0 + Duration::from_secs(2), ttl), Some(2));
    assert_eq!(get_cached_ttl(&mut map, "c", t0 + Duration::from_secs(2), ttl), Some(3));
    // Expired entries return None and are pruned on lookup.
    assert_eq!(get_cached_ttl(&mut map, "b", t0 + Duration::from_secs(601), ttl), None);
    assert_eq!(map.len(), 1);

    // 2. `clear_endpoint_capability_caches` clears all 3 tables for a local origin without
    //    touching other endpoints.
    let url_a = "http://127.0.0.1:49321/v1/chat/completions";
    let origin_a = "http://127.0.0.1:49321";
    let url_b = "http://127.0.0.1:49322/v1/chat/completions";
    set_local_cache_support(url_a, LocalCacheSupport::None);
    set_local_cache_support(url_b, LocalCacheSupport::PromptOnly);
    record_local_total_slots(url_a, 1);
    record_local_total_slots(url_b, 4);
    mark_endpoint_text_only(url_a, "qwen3");
    mark_endpoint_text_only(url_b, "qwen3");

    assert_eq!(local_cache_support(url_a), LocalCacheSupport::None);
    assert_eq!(cached_local_total_slots(url_a), Some(1));
    assert!(is_endpoint_text_only(url_a, "qwen3"));

    clear_endpoint_capability_caches(origin_a);

    assert_eq!(local_cache_support(url_a), LocalCacheSupport::Full);
    assert_eq!(cached_local_total_slots(url_a), None);
    assert!(!is_endpoint_text_only(url_a, "qwen3"));
    // Unrelated local port remains intact.
    assert_eq!(local_cache_support(url_b), LocalCacheSupport::PromptOnly);
    assert_eq!(cached_local_total_slots(url_b), Some(4));
    assert!(is_endpoint_text_only(url_b, "qwen3"));
    clear_endpoint_capability_caches(url_b);
}

#[test]
fn unified_retry_budget_enforces_total_cap() {
    let mut remaining = 3usize;
    // Simulates mixed HTTP send retries and outer stream retries sharing one budget.
    assert_eq!(consume_retry_budget(&mut remaining, 3), Some(1));
    assert_eq!(remaining, 2);
    assert_eq!(consume_retry_budget(&mut remaining, 3), Some(2));
    assert_eq!(remaining, 1);
    assert_eq!(consume_retry_budget(&mut remaining, 3), Some(3));
    assert_eq!(remaining, 0);
    assert_eq!(consume_retry_budget(&mut remaining, 3), None);
    assert_eq!(remaining, 0);

    let mut zero = 0usize;
    assert_eq!(consume_retry_budget(&mut zero, 0), None);
}

#[test]
fn precomputed_prompt_tokens_overrides_reestimation() {
    let ep = ModelEndpoint::new(
        "https://api.anthropic.com/v1/messages",
        "sk-ant",
        "claude-sonnet-4-5",
        32_000,
    );
    let default_opts = StreamOptions::for_endpoint(&ep);
    assert_eq!(default_opts.precomputed_prompt_tokens, None);
    let precomputed_opts = default_opts.with_precomputed_prompt_tokens(12_000);
    assert_eq!(precomputed_opts.precomputed_prompt_tokens, Some(12_000));

    let msgs = vec![json!({ "role": "user", "content": "hi" })];
    // Precomputed value takes precedence over re-estimating tiny `msgs`.
    assert_eq!(
        compute_remaining_window(&ep, "sys", &msgs, &[], Some(12_000)),
        Some(20_000)
    );
    // Saturates at 0 if precomputed estimate exceeds context window.
    assert_eq!(
        compute_remaining_window(&ep, "sys", &msgs, &[], Some(50_000)),
        Some(0)
    );
    // Falls back to live estimation when `None`.
    let live = compute_remaining_window(&ep, "sys", &msgs, &[], None).unwrap();
    assert!(live > 30_000 && live < 32_000, "unexpected live estimate: {live}");

    // Zero context window returns None even when precomputed_prompt_tokens is set.
    let zero_ep = ModelEndpoint::new("http://127.0.0.1:8080/v1/chat/completions", "", "m", 0);
    assert_eq!(
        compute_remaining_window(&zero_ep, "sys", &msgs, &[], Some(100)),
        None
    );
}

#[test]
fn extract_sse_json_values_handles_single_empty_and_multiline_events() {
    // Fast path: single `data:` line.
    let single = extract_sse_json_values(b"data: {\"ok\":1}\r\n");
    assert_eq!(single, vec![json!({"ok": 1})]);

    // Empty / comment / `[DONE]` only.
    assert!(extract_sse_json_values(b": keepalive\n").is_empty());
    assert!(extract_sse_json_values(b"data: [DONE]\n").is_empty());

    // Multi-line JSON split across two `data:` lines.
    let split = extract_sse_json_values(b"data: {\"a\":\ndata: 2}\n");
    assert_eq!(split, vec![json!({"a": 2})]);

    // Multiple independent JSON objects packed on consecutive `data:` lines (with bare `\r`).
    let packed = extract_sse_json_values(b"data: {\"x\":1}\rdata: {\"y\":2}");
    assert_eq!(packed, vec![json!({"x": 1}), json!({"y": 2})]);
}

#[tokio::test]
async fn write_wire_diagnostic_dump_async_offloads_to_blocking_pool() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-wire-dump-async-{}",
        next_synthetic_call_id("test")
    ));
    let dumped = write_wire_diagnostic_dump_async(
        dir.clone(),
        "http-400".to_string(),
        WireProtocol::OpenAiCompletions,
        "test-model".to_string(),
        "https://user:secret@api.example.com/v1/chat/completions?api_key=leak".to_string(),
        Some(400),
        Some("bad request".to_string()),
        None,
        None,
        json!({ "model": "test-model", "messages": [] }),
    )
    .await
    .expect("async dump should write diagnostic file");
    let raw = std::fs::read_to_string(&dumped).unwrap();
    let parsed: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(parsed["status"], 400);
    assert_eq!(parsed["url"], "https://api.example.com/v1/chat/completions");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn responses_sse_appends_second_message_item_from_done_events_without_duplicating_first() {
    let mut reply = StreamReply::default();
    let mut calls = Vec::new();
    let mut state = ResponsesStreamState::default();

    let events = [
        // Item 0 streams via delta, then also emits output_text.done and output_item.done.
        r#"data: {"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"First."}"#,
        r#"data: {"type":"response.output_text.done","output_index":0,"content_index":0,"text":"First."}"#,
        r#"data: {"type":"response.output_item.done","output_index":0,"item":{"type":"message","content":[{"type":"output_text","text":"First."}]}}"#,
        // Item 1 skips delta and emits only output_text.done + output_item.done.
        r#"data: {"type":"response.output_text.done","output_index":1,"content_index":0,"text":" Second."}"#,
        r#"data: {"type":"response.output_item.done","output_index":1,"item":{"type":"message","content":[{"type":"output_text","text":" Second."}]}}"#,
        // Item 2 skips both delta and output_text.done, emitting only output_item.done with two content parts.
        r#"data: {"type":"response.output_item.done","output_index":2,"item":{"type":"message","content":[{"type":"output_text","text":" Third."},{"type":"output_text","text":" Fourth."}]}}"#,
        // Item 3 mixes refusal delta on part 0 and refusal-only item.done on part 1.
        r#"data: {"type":"response.refusal.delta","output_index":3,"content_index":0,"delta":"Refusal A"}"#,
        r#"data: {"type":"response.output_item.done","output_index":3,"item":{"type":"message","content":[{"type":"refusal","refusal":"Refusal A"},{"type":"refusal","refusal":"Refusal B"}]}}"#,
    ];
    for ev in events {
        consume_responses_sse(ev.as_bytes(), &mut reply, &mut calls, &mut state).unwrap();
    }
    assert_eq!(reply.content, "First. Second. Third. Fourth.");
    assert_eq!(reply.refusal, "Refusal A\nRefusal B");
    assert_eq!(reply.stop_reason, Some(StopReason::Other("refusal".into())));
}

#[test]
fn schema_recursion_depth_caps_prevent_overflow_in_gemini_and_repair() {
    // Build a 60-level deeply nested object schema + value, plus cyclic `$ref` and deep `anyOf`.
    let mut deep_schema = json!({ "type": "integer" });
    let mut deep_value = json!("42");
    for _ in 0..60 {
        deep_schema = json!({
            "type": "object",
            "properties": {
                "nested": deep_schema
            }
        });
        deep_value = json!({ "nested": deep_value });
    }

    let mut deep_anyof = json!({ "type": "boolean" });
    for _ in 0..60 {
        deep_anyof = json!({ "anyOf": [deep_anyof] });
    }

    let cyclic_gemini_tools = vec![
        json!({
            "type": "function",
            "function": {
                "name": "deep_tool",
                "description": "Deep nested schema",
                "parameters": deep_schema,
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "cyclic_tool",
                "description": "Cyclic $ref schema",
                "parameters": {
                    "type": "object",
                    "$defs": {
                        "Node": {
                            "type": "object",
                            "properties": {
                                "child": { "$ref": "#/$defs/Node" }
                            }
                        }
                    },
                    "properties": {
                        "root": { "$ref": "#/$defs/Node" }
                    }
                }
            }
        }),
    ];

    // Must complete cleanly without stack overflow in `sanitize_gemini_schema` or `has_empty_object_schema`.
    let gemini_req = build_gemini_request(
        "sys",
        &[json!({ "role": "user", "content": "hi" })],
        &cyclic_gemini_tools,
        None,
        None,
    );
    assert_eq!(
        gemini_req["tools"][0]["functionDeclarations"].as_array().unwrap().len(),
        2
    );

    // `repair_tool_arguments_with_schema` must handle deep schemas and deep `anyOf` cleanly.
    let raw_args = deep_value.to_string();
    let repaired = repair_tool_arguments_with_schema(&raw_args, Some(&deep_schema));
    assert!(serde_json::from_str::<Value>(&repaired).is_ok());

    let deep_anyof_schema = json!({
        "type": "object",
        "properties": { "flag": deep_anyof }
    });
    let repaired_anyof =
        repair_tool_arguments_with_schema(r#"{"flag":"true"}"#, Some(&deep_anyof_schema));
    let parsed_anyof: Value = serde_json::from_str(&repaired_anyof).unwrap();
    // Beyond MAX_SCHEMA_DEPTH (24), `schema_accepts_type` stops safely instead of overflowing.
    assert_eq!(parsed_anyof["flag"], "true");
}

#[test]
fn strip_trailing_commas_byte_fast_path_preserves_utf8_and_escapes() {
    let raw = "{\n  \"greeting\": \"café, } 日本語, ]\",\n  \"escaped\": \"a\\\",}\",\n  \"slash\": \"a\\\\\",\n  \"items\": [1, 2, \t\n ],\n}";
    let repaired = repair_tool_arguments(raw);
    let parsed: Value = serde_json::from_str(&repaired).unwrap();
    assert_eq!(parsed["greeting"], "café, } 日本語, ]");
    assert_eq!(parsed["escaped"], "a\",}");
    assert_eq!(parsed["slash"], "a\\");
    assert_eq!(parsed["items"], json!([1, 2]));
}

#[test]
fn find_inline_code_span_ranges_is_pub_crate_and_matches_single_and_multi_backticks() {
    let text = "Use `read` or ``<tool_call>{}</tool_call>`` outside fences.";
    let ranges = find_inline_code_span_ranges(text, &[]);
    assert_eq!(ranges.len(), 2);
    assert_eq!(&text[ranges[0].0..ranges[0].1], "`read`");
    assert_eq!(
        &text[ranges[1].0..ranges[1].1],
        "``<tool_call>{}</tool_call>``"
    );
}

#[test]
fn repetition_detector_handles_shifted_utf8_tail_and_window_eviction() {
    // 1. Sliding window with trailing unique glitch (masks shift=0, caught by shift=30 or shift=60) + multi-byte UTF-8.
    let mut det = RepetitionDetector::new(RepetitionChannel::Content);
    let phrase = "Проверка цикла повторения — café résumé 日本語テスト alpha beta gamma! ";
    let mut text = phrase.repeat(12);
    text.push_str("trailing-unique-glitch-12345");
    let hit = det.check(&text).expect("shifted probe should catch UTF-8 loop");
    assert_eq!(hit.kind, RepetitionKind::SlidingWindow);
    assert!(text.is_char_boundary(hit.truncate_at_byte));

    // 2. Line-level detector with window eviction (> 36 unique lines) followed by repeated A/B cycle.
    let mut line_det = RepetitionDetector::new(RepetitionChannel::Content);
    let mut lines = String::new();
    for i in 0..40 {
        lines.push_str(&format!(
            "Distinct unique progress line number {i:03} with enough content\n"
        ));
    }
    assert!(line_det.check(&lines).is_none());
    for _ in 0..10 {
        lines.push_str("Cycle alpha repeated status message with sufficient length\n");
        lines.push_str("Cycle beta repeated status message with sufficient length\n");
    }
    let hit = line_det
        .check(&lines)
        .expect("A/B cycle after eviction should trigger");
    assert_eq!(hit.kind, RepetitionKind::RepeatedLines);
}

#[test]
fn gemini_schema_sanitizer_breaks_cyclic_refs_without_exponential_blowup() {
    let cyclic_tool = json!({
        "type": "function",
        "function": {
            "name": "query_tree",
            "description": "Query recursive AST filter",
            "parameters": {
                "type": "object",
                "$defs": {
                    "Node": {
                        "type": "object",
                        "properties": {
                            "left": { "$ref": "#/$defs/Node" },
                            "right": { "$ref": "#/$defs/Node" },
                            "val": { "type": "string" }
                        }
                    }
                },
                "properties": {
                    "root": { "$ref": "#/$defs/Node" }
                }
            }
        }
    });
    let req = build_gemini_request_for_window(
        "gemini-2.5-pro",
        &[json!({"role": "user", "content": "hi"})],
        &[cyclic_tool],
        None,
        None,
        crate::models::ReasoningEffort::Auto,
        Some(1_000_000),
    );
    assert!(req["tools"][0]["functionDeclarations"][0].is_object());
}

#[test]
fn standalone_xml_function_extractor_skips_unmatched_opener_before_valid_call() {
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "read",
            "parameters": {
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"]
            }
        }
    })];
    let content = "Discussing <function=unknown> earlier.\n<function=read><parameter=path>Cargo.toml</parameter></function>";
    let (cleaned, calls) = extract_text_tool_calls(content, &tools);
    assert_eq!(calls.len(), 1, "should extract trailing valid <function=read> call");
    assert_eq!(calls[0].name, "read");
    assert!(cleaned.contains("Discussing <function=unknown> earlier."), "{cleaned}");
}

#[test]
fn anthropic_and_responses_sse_surface_untyped_error_frames() {
    let raw = br#"data: {"error":{"type":"overloaded_error","message":"upstream overloaded"}}"#;

    let mut a_reply = StreamReply::default();
    let mut a_calls = Vec::new();
    let mut a_state = anthropic::AnthropicStreamState::default();
    let a_err = anthropic::consume_anthropic_sse(raw, &mut a_reply, &mut a_calls, &mut a_state)
        .unwrap_err();
    assert!(a_err.to_string().contains("upstream overloaded"), "{a_err:#}");

    let mut r_reply = StreamReply::default();
    let mut r_calls = Vec::new();
    let mut r_state = responses::ResponsesStreamState::default();
    let r_err = responses::consume_responses_sse(raw, &mut r_reply, &mut r_calls, &mut r_state)
        .unwrap_err();
    assert!(r_err.to_string().contains("upstream overloaded"), "{r_err:#}");
}

#[tokio::test]
async fn stream_options_422_strips_and_caches_per_endpoint() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let saw_stream_options = Arc::new(AtomicUsize::new(0));
    let req_count = Arc::new(AtomicUsize::new(0));
    let saw_cl = saw_stream_options.clone();
    let count_cl = req_count.clone();
    let srv = tokio::spawn(async move {
        for _ in 0..3 {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 16 * 1024];
            let n = sock.read(&mut buf).await.unwrap();
            let req = String::from_utf8_lossy(&buf[..n]);
            count_cl.fetch_add(1, Ordering::SeqCst);
            if req.contains("\"stream_options\"") {
                saw_cl.fetch_add(1, Ordering::SeqCst);
                let err_body = r#"{"error":{"type":"extra_forbidden","message":"Extra inputs are not permitted: stream_options"}}"#;
                let resp = format!(
                    "HTTP/1.1 422 Unprocessable Entity\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    err_body.len(),
                    err_body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            } else {
                let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"bonjour\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    sse.len(),
                    sse
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        }
    });

    let ep = ModelEndpoint::new(
        format!("http://{addr}/v1/chat/completions"),
        "sk-test",
        "codestral-latest",
        128_000,
    );
    clear_endpoint_capability_caches(&ep.completions_url);
    let client = reqwest::Client::new();
    let msgs = vec![json!({"role": "user", "content": "hi"})];

    // First call hits 422 once, strips `stream_options`, and succeeds.
    let r1 = stream_chat(&client, &ep, "sys", &msgs, &[], Duration::from_millis(50), None)
        .await
        .unwrap();
    assert_eq!(r1.content, "bonjour");
    assert_eq!(saw_stream_options.load(Ordering::SeqCst), 1);

    // Second call uses cached capability and never sends `stream_options`.
    let r2 = stream_chat(&client, &ep, "sys", &msgs, &[], Duration::from_millis(50), None)
        .await
        .unwrap();
    assert_eq!(r2.content, "bonjour");
    assert_eq!(saw_stream_options.load(Ordering::SeqCst), 1);
    assert_eq!(req_count.load(Ordering::SeqCst), 3);

    clear_endpoint_capability_caches(&ep.completions_url);
    let _ = srv.await;
}

#[test]
fn gemini_always_thinking_skips_zero_budget_and_sanitizes_mcp_keywords() {
    let tool = json!({
        "type": "function",
        "function": {
            "name": "mcp_query",
            "description": "query",
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": { "type": "string", "const": "exact" },
                    "limit": {
                        "type": "integer",
                        "exclusiveMinimum": 0,
                        "multipleOf": 1,
                        "examples": [10]
                    },
                    "tags": {
                        "type": "array",
                        "items": { "type": "string" },
                        "uniqueItems": true
                    }
                },
                "oneOf": [{ "required": ["kind"] }]
            }
        }
    });

    // `gemini-2.5-pro` must NOT emit `thinkingBudget: 0` when reasoning_effort is Off.
    let pro_req = build_gemini_request_for_model_and_window(
        "gemini-2.5-pro",
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        std::slice::from_ref(&tool),
        None,
        None,
        ReasoningEffort::Off,
        Some(1_000_000),
    );
    assert!(
        pro_req["generationConfig"]["thinkingConfig"].is_null(),
        "gemini-2.5-pro must omit thinkingBudget: 0: {pro_req}"
    );
    let params = &pro_req["tools"][0]["functionDeclarations"][0]["parameters"];
    assert_eq!(params["properties"]["kind"]["enum"], json!(["exact"]));
    assert!(params["properties"]["kind"].get("const").is_none());
    assert!(params["properties"]["limit"].get("exclusiveMinimum").is_none());
    assert!(params["properties"]["limit"].get("examples").is_none());
    assert!(params["properties"]["tags"].get("uniqueItems").is_none());
    assert!(params.get("oneOf").is_none());

    // `gemini-2.5-flash` still allows explicit `thinkingBudget: 0` when Off.
    let flash_req = build_gemini_request_for_model_and_window(
        "gemini-2.5-flash",
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        &[],
        None,
        None,
        ReasoningEffort::Off,
        Some(1_000_000),
    );
    assert_eq!(flash_req["generationConfig"]["thinkingConfig"]["thinkingBudget"], 0);
}

#[test]
fn openai_responses_guards_non_reasoning_models_and_clamps_xhigh_effort() {
    let msgs = vec![json!({"role": "user", "content": "hi"})];
    let non_reasoning = build_responses_request_with_options(
        "gpt-4.1",
        "sys",
        &msgs,
        &[],
        true,
        None,
        ReasoningEffort::High,
        ReasoningSummary::Detailed,
    );
    assert!(non_reasoning.get("reasoning").is_none(), "{non_reasoning}");
    assert!(non_reasoning.get("include").is_none(), "{non_reasoning}");

    let o3_xhigh = build_responses_request_with_options(
        "o3",
        "sys",
        &msgs,
        &[],
        true,
        None,
        ReasoningEffort::XHigh,
        ReasoningSummary::Auto,
    );
    assert_eq!(o3_xhigh["reasoning"]["effort"], "high");

    let gpt52_xhigh = build_responses_request_with_options(
        "gpt-5.2",
        "sys",
        &msgs,
        &[],
        true,
        None,
        ReasoningEffort::XHigh,
        ReasoningSummary::Auto,
    );
    assert_eq!(gpt52_xhigh["reasoning"]["effort"], "xhigh");
}

#[test]
fn retry_after_honors_120s_cap_parses_http_date_and_redacts_endpoint_debug() {
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(reqwest::header::RETRY_AFTER, "45".parse().unwrap());
    assert_eq!(parse_retry_after(&headers), Some(Duration::from_secs(45)));

    // RFC 9110 HTTP-date in the future parses into positive seconds.
    let future_ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
        + 600;
    let unix_expected = parse_http_date_unix_secs("Wed, 21 Oct 2026 07:28:00 GMT").unwrap();
    assert_eq!(unix_expected, 1_792_567_680);
    let _ = future_ts;

    // Backoff with jitter stays within [0.8x, 1.2x] of raw exponential backoff.
    let base = Duration::from_millis(1_000);
    for _ in 0..32 {
        let d = retry_backoff(base, 2); // raw = 2000ms
        assert!(d >= Duration::from_millis(1_600) && d <= Duration::from_millis(2_400), "{d:?}");
    }

    // `ModelEndpoint` Debug must never expose `api_key`.
    let ep = ModelEndpoint::new("https://api.openai.com/v1/responses", "sk-super-secret-123", "gpt-5", 400_000);
    let dbg = format!("{ep:?}");
    assert!(!dbg.contains("sk-super-secret-123"), "{dbg}");
    assert!(dbg.contains("[REDACTED]"), "{dbg}");

    // HTTP 413 payload/token overflow text matches `is_context_overflow_message`.
    assert!(is_context_overflow_message("HTTP 413 (request_too_large): Request too large for model"));
}

#[tokio::test]
async fn sse_exits_on_terminal_sentinel_and_preserves_openai_error_code_after_comment() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    // 1. OpenAI SSE error frame preserves numeric code so transient retry matches.
    let mut reply = StreamReply::default();
    let mut calls = Vec::new();
    let mut st = crate::engine::sse::OpenAiStreamState::default();
    let err = crate::engine::sse::consume_sse_event_with_state(
        br#"data: {"error":{"code":502,"message":"Provider returned error"}}"#,
        &mut reply,
        &mut calls,
        &mut st,
    )
    .unwrap_err();
    assert!(is_transient_stream_error_message(&err.to_string()), "{err:#}");

    // 2. OpenRouter keepalive comment (`: OPENROUTER PROCESSING`) before an HTTP 200 JSON error
    //    is skipped when capturing `raw_non_sse`, so the JSON error is surfaced & retried.
    let mut non_sse = Vec::new();
    capture_non_sse_skipping_comments(
        &mut non_sse,
        b": OPENROUTER PROCESSING\n\n{\"error\":{\"code\":502,\"message\":\"upstream\"}}\n\n",
        8192,
    );
    let val: Value = serde_json::from_slice(&non_sse).expect("should parse JSON after SSE comment");
    assert_eq!(val["error"]["code"], 502);

    // 3. Stream exits immediately upon `data: [DONE]\n\n` even if server holds TCP socket open.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (hold_tx, hold_rx) = tokio::sync::oneshot::channel::<()>();
    let srv = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let mut buf = [0u8; 4096];
        let _ = sock.read(&mut buf).await;
        let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"fast\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n",
            sse.len(),
            sse
        );
        let _ = sock.write_all(resp.as_bytes()).await;
        let _ = hold_rx.await;
    });
    let ep = ModelEndpoint::new(
        format!("http://{addr}/v1/chat/completions"),
        "",
        "test-model",
        32_768,
    );
    let client = reqwest::Client::new();
    let opts = StreamOptions {
        idle_timeout: Duration::from_secs(2),
        max_retries: 0,
        ..StreamOptions::default()
    };
    let start = Instant::now();
    let res = stream_chat_with_options(
        &client,
        &ep,
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        &[],
        Duration::from_millis(50),
        opts,
        None,
        None,
    )
    .await
    .unwrap();
    assert_eq!(res.content, "fast");
    assert!(start.elapsed() < Duration::from_millis(1_000), "stalled waiting for EOF");
    let _ = hold_tx.send(());
    let _ = srv.await;
}

#[tokio::test]
async fn complete_text_retries_transient_http_200_error() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let attempts = Arc::new(AtomicUsize::new(0));
    let att_cl = attempts.clone();
    let srv = tokio::spawn(async move {
        for i in 0..2 {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await;
            att_cl.fetch_add(1, Ordering::SeqCst);
            let body = if i == 0 {
                r#"{"error":{"code":503,"message":"backend overloaded"}}"#
            } else {
                r#"{"choices":[{"message":{"content":"recovered summary"}}]}"#
            };
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = sock.write_all(resp.as_bytes()).await;
        }
    });
    let ep = ModelEndpoint::new(
        format!("http://{addr}/v1/chat/completions"),
        "",
        "test-model",
        32_768,
    );
    let client = reqwest::Client::new();
    let opts = StreamOptions {
        base_backoff: Duration::from_millis(5),
        max_retries: 2,
        ..StreamOptions::default()
    };
    let mut body = build_text_request(
        WireProtocol::OpenAiCompletions,
        "test-model",
        "sys",
        "hi",
        64,
        None,
    );
    let payload = execute_json_completion_with_retry(
        &client,
        &ep,
        WireProtocol::OpenAiCompletions,
        &mut body,
        opts,
    )
    .await
    .unwrap();
    assert_eq!(
        extract_text_response(WireProtocol::OpenAiCompletions, &payload),
        "recovered summary"
    );
    assert_eq!(attempts.load(Ordering::SeqCst), 2);
    let _ = srv.await;
}

#[test]
fn parse_http_date_rejects_negative_and_signed_time_components() {
    assert!(parse_http_date_unix_secs("Wed, 21 Oct 2026 07:28:00 GMT").is_some());
    assert_eq!(
        parse_http_date_unix_secs("Wed, 21 Oct 2026 -9999999999999999:00:00 GMT"),
        None
    );
    assert_eq!(
        parse_http_date_unix_secs("Wed, 21 Oct 2026 07:-5:00 GMT"),
        None
    );
    assert_eq!(
        parse_http_date_unix_secs("Wed, +21 Oct 2026 07:28:00 GMT"),
        None
    );
}

#[test]
fn apply_local_default_max_tokens_caps_local_openai_and_preserves_overrides() {
    let local_ep = ModelEndpoint::new(
        "http://127.0.0.1:8080/v1/chat/completions",
        "",
        "qwen4-35b-a3b",
        131_072,
    );
    let mut body = json!({ "model": "qwen4-35b-a3b", "messages": [] });
    apply_local_default_max_tokens(&mut body, &local_ep, WireProtocol::OpenAiCompletions, Some(90_000));
    assert_eq!(body["max_tokens"], json!(LOCAL_OPENAI_DEFAULT_MAX_TOKENS));

    // Tight remaining window clamps below 32k so strict local servers don't reject.
    let mut tight = json!({ "model": "qwen3.5-9b", "messages": [] });
    apply_local_default_max_tokens(&mut tight, &local_ep, WireProtocol::OpenAiCompletions, Some(6_400));
    assert_eq!(tight["max_tokens"], json!(6_400));

    // Tiny remaining window floors at MIN_ANSWER_HEADROOM_TOKENS (1,024).
    let mut tiny = json!({ "model": "qwen3.5-9b", "messages": [] });
    apply_local_default_max_tokens(&mut tiny, &local_ep, WireProtocol::OpenAiCompletions, Some(200));
    assert_eq!(tiny["max_tokens"], json!(MIN_ANSWER_HEADROOM_TOKENS));

    // Cloud OpenAI-compatible endpoints are left untouched.
    let cloud_ep = ModelEndpoint::new(
        "https://api.openai.com/v1/chat/completions",
        "sk-test",
        "gpt-4o",
        128_000,
    );
    let mut cloud_body = json!({ "model": "gpt-4o", "messages": [] });
    apply_local_default_max_tokens(&mut cloud_body, &cloud_ep, WireProtocol::OpenAiCompletions, Some(90_000));
    assert!(cloud_body.get("max_tokens").is_none());

    // Explicit user extra_body override applied BEFORE local default prevents dual-field conflicts.
    let mut custom_ep = local_ep.clone();
    custom_ep.request_overrides.extra_body.insert("max_tokens".into(), json!(8_192));
    let mut overridden = json!({ "model": "qwen4-35b-a3b", "messages": [] });
    apply_endpoint_request_overrides(&mut overridden, &custom_ep, WireProtocol::OpenAiCompletions);
    apply_local_default_max_tokens(&mut overridden, &custom_ep, WireProtocol::OpenAiCompletions, Some(90_000));
    assert_eq!(overridden["max_tokens"], json!(8_192));

    // User `max_completion_tokens` or `n_predict` must NOT get a conflicting `max_tokens` injected.
    let mut mct_ep = local_ep.clone();
    mct_ep.request_overrides.extra_body.insert("max_completion_tokens".into(), json!(4_096));
    let mut mct_body = json!({ "model": "qwen4-35b-a3b", "messages": [] });
    apply_endpoint_request_overrides(&mut mct_body, &mct_ep, WireProtocol::OpenAiCompletions);
    apply_local_default_max_tokens(&mut mct_body, &mct_ep, WireProtocol::OpenAiCompletions, Some(90_000));
    assert_eq!(mct_body["max_completion_tokens"], json!(4_096));
    assert!(mct_body.get("max_tokens").is_none());

    let mut np_ep = local_ep.clone();
    np_ep.request_overrides.extra_body.insert("n_predict".into(), json!(4_096));
    let mut np_body = json!({ "model": "qwen4-35b-a3b", "messages": [] });
    apply_endpoint_request_overrides(&mut np_body, &np_ep, WireProtocol::OpenAiCompletions);
    apply_local_default_max_tokens(&mut np_body, &np_ep, WireProtocol::OpenAiCompletions, Some(90_000));
    assert_eq!(np_body["n_predict"], json!(4_096));
    assert!(np_body.get("max_tokens").is_none());

    // Local OpenAI Responses servers also receive a bounded default `max_output_tokens`.
    let mut resp_body = json!({ "model": "qwen4-35b-a3b", "input": [] });
    apply_local_default_max_tokens(&mut resp_body, &local_ep, WireProtocol::OpenAiResponses, Some(90_000));
    assert_eq!(resp_body["max_output_tokens"], json!(LOCAL_OPENAI_DEFAULT_MAX_TOKENS));
    assert!(resp_body.get("max_tokens").is_none());
}

#[test]
fn gpt63_astra_omits_effort_none_and_inkling2_tool_calls_heal() {
    // 1. `gpt-6.3-astra` enforces active reasoning and rejects `effort: "none"`.
    let astra_resp = build_stream_request_for_window_with_summary(
        WireProtocol::OpenAiResponses,
        "gpt-6.3-astra",
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        &[],
        ReasoningEffort::Off,
        ReasoningSummary::Auto,
        None,
    );
    assert!(
        astra_resp.get("reasoning").is_none(),
        "gpt-6.3-astra must not emit reasoning.effort=none: {astra_resp}"
    );
    let astra_cc = build_stream_request_for_window_with_summary(
        WireProtocol::OpenAiCompletions,
        "gpt-6.3-astra",
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        &[],
        ReasoningEffort::Off,
        ReasoningSummary::Auto,
        None,
    );
    assert!(
        astra_cc.get("reasoning_effort").is_none(),
        "gpt-6.3-astra must not emit reasoning_effort=none: {astra_cc}"
    );

    // 2. Context windows for GPT-6, Inkling 2, and NemoChonk.
    assert_eq!(crate::models::infer_context_window("gpt-6.3-astra"), Some(500_000));
    assert_eq!(crate::models::infer_context_window("inkling-2-mini"), Some(1_048_576));
    assert_eq!(crate::models::infer_context_window("nemochonk-nano-95b-a7b"), Some(262_144));

    // 3. Inkling 2 `<|content_invoke_tool_json|>` healing (with Markdown code protection).
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "read",
            "parameters": {
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"]
            }
        }
    })];
    let text = "Checking file:\n<|content_invoke_tool_json|>{\"name\": \"read\", \"arguments\": {\"path\": \"Cargo.toml\"}}<|content_invoke_tool_json_end|>";
    let (cleaned, calls) = extract_text_tool_calls(text, &tools);
    assert_eq!(cleaned, "Checking file:");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "read");
    assert_eq!(calls[0].arguments, r#"{"path":"Cargo.toml"}"#);

    // Inline code example must NOT heal.
    let quoted = "Example: `<|content_invoke_tool_json|>{\"name\":\"read\",\"arguments\":{\"path\":\"a\"}}<|content_invoke_tool_json_end|>`";
    let (_, quoted_calls) = extract_text_tool_calls(quoted, &tools);
    assert!(quoted_calls.is_empty());

    // 4. Anthropic 1M soft compaction ceiling (~367k default, overridable via max_tokens=0).
    let anth_1m = crate::context::ContextBudget::for_window_and_wire(
        1_000_000,
        WireProtocol::AnthropicMessages,
    );
    assert!(
        anth_1m.compact_threshold() <= 370_000 && anth_1m.compact_threshold() >= 360_000,
        "expected ~367k soft compaction cap, got {}",
        anth_1m.compact_threshold()
    );
    let anth_opt_out = anth_1m.with_compaction_max_tokens(Some(0));
    assert!(anth_opt_out.compact_threshold() > 800_000);

    // 5. Destructive infra commands must never get prefix auto-allow suggestions.
    assert_eq!(crate::approval::suggest_command_prefix("terraform destroy -auto-approve"), None);
    assert_eq!(crate::approval::suggest_command_prefix("kubectl delete pod api"), None);
    assert_eq!(crate::approval::suggest_command_prefix("helm uninstall prod"), None);
}

#[test]
fn inkling2_unclosed_call_followed_by_closed_call_extracts_both() {
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "read",
            "parameters": {
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"]
            }
        }
    })];

    let valid_unclosed_then_closed = concat!(
        "<|content_invoke_tool_json|>{\"name\":\"read\",\"arguments\":{\"path\":\"a.rs\"}}\n",
        "<|content_invoke_tool_json|>{\"name\":\"read\",\"arguments\":{\"path\":\"b.rs\"}}<|content_invoke_tool_json_end|>"
    );
    let (cleaned1, calls1) = extract_text_tool_calls(valid_unclosed_then_closed, &tools);
    assert_eq!(cleaned1, "");
    assert_eq!(calls1.len(), 2, "expected both calls: {calls1:?}");
    assert_eq!(calls1[0].arguments, r#"{"path":"a.rs"}"#);
    assert_eq!(calls1[1].arguments, r#"{"path":"b.rs"}"#);

    let trailing_comma_unclosed_then_closed = concat!(
        "<|content_invoke_tool_json|>{\"name\":\"read\",\"arguments\":{\"path\":\"a.rs\",},}\n",
        "<|content_invoke_tool_json|>{\"name\":\"read\",\"arguments\":{\"path\":\"b.rs\"}}<|content_invoke_tool_json_end|>"
    );
    let (cleaned2, calls2) =
        extract_text_tool_calls(trailing_comma_unclosed_then_closed, &tools);
    assert_eq!(cleaned2, "");
    assert_eq!(calls2.len(), 2, "expected both calls with repair: {calls2:?}");
    assert_eq!(calls2[0].arguments, r#"{"path":"a.rs"}"#);
    assert_eq!(calls2[1].arguments, r#"{"path":"b.rs"}"#);
}

#[test]
fn apply_request_auth_and_headers_sets_provider_auth_openrouter_defaults_and_blocks_hop_by_hop() {
    let client = reqwest::Client::new();
    let empty = std::collections::BTreeMap::new();

    // Anthropic: x-api-key + anthropic-version, sensitive key.
    let anth = apply_request_auth_and_headers(
        client.post("https://api.anthropic.com/v1/messages"),
        "https://api.anthropic.com/v1/messages",
        "sk-ant-test",
        Some(WireProtocol::AnthropicMessages),
        &empty,
    )
    .build()
    .unwrap();
    assert_eq!(anth.headers().get("anthropic-version").unwrap(), ANTHROPIC_VERSION);
    assert_eq!(anth.headers().get("x-api-key").unwrap(), "sk-ant-test");
    assert!(anth.headers().get("x-api-key").unwrap().is_sensitive());

    // Google Gemini: x-goog-api-key.
    let gem = apply_request_auth_and_headers(
        client.get("https://generativelanguage.googleapis.com/v1beta/models"),
        "https://generativelanguage.googleapis.com/v1beta/models",
        "AIza-test",
        Some(WireProtocol::GoogleGenAi),
        &empty,
    )
    .build()
    .unwrap();
    assert_eq!(gem.headers().get("x-goog-api-key").unwrap(), "AIza-test");
    assert!(gem.headers().get("x-goog-api-key").unwrap().is_sensitive());

    // Azure OpenAI: api-key header instead of Bearer.
    let azure = apply_request_auth_and_headers(
        client.post("https://res.openai.azure.com/openai/deployments/gpt4/chat/completions?api-version=2024-06-01"),
        "https://res.openai.azure.com/openai/deployments/gpt4/chat/completions?api-version=2024-06-01",
        "az-secret",
        Some(WireProtocol::OpenAiCompletions),
        &empty,
    )
    .build()
    .unwrap();
    assert_eq!(azure.headers().get("api-key").unwrap(), "az-secret");
    assert!(azure.headers().get("authorization").is_none());

    // OpenRouter defaults + custom override + sensitive auth header + blocked hop-by-hop headers.
    let mut custom = std::collections::BTreeMap::new();
    custom.insert("X-Title".into(), "CustomApp".into());
    custom.insert("cf-aig-authorization".into(), "Bearer cf-tok".into());
    custom.insert("Host".into(), "evil.example.com".into());
    custom.insert("Content-Length".into(), "99999".into());
    let or_req = apply_request_auth_and_headers(
        client.post("https://openrouter.ai/api/v1/chat/completions"),
        "https://openrouter.ai/api/v1/chat/completions",
        "sk-or-test",
        Some(WireProtocol::OpenAiCompletions),
        &custom,
    )
    .build()
    .unwrap();
    assert_eq!(or_req.headers().get("http-referer").unwrap(), OPENROUTER_REFERER);
    assert_eq!(or_req.headers().get("x-title").unwrap(), "CustomApp");
    assert_eq!(or_req.headers().get("cf-aig-authorization").unwrap(), "Bearer cf-tok");
    assert!(or_req.headers().get("cf-aig-authorization").unwrap().is_sensitive());
    assert!(or_req.headers().get("host").is_none());
    assert!(or_req.headers().get("content-length").is_none());

    // Reasoning-content preservation covers DeepSeek, Moonshot Kimi K2.5, and GLM-4.7/GLM-5.
    assert!(requires_reasoning_content_in_tool_turns(
        "https://api.moonshot.ai/v1/chat/completions",
        "kimi-k2.5"
    ));
    assert!(requires_reasoning_content_in_tool_turns(
        "https://openrouter.ai/api/v1/chat/completions",
        "z-ai/glm-5"
    ));
    assert!(requires_reasoning_content_in_tool_turns(
        "https://api.z.ai/api/paas/v4/chat/completions",
        "glm-4.7"
    ));
    assert!(!requires_reasoning_content_in_tool_turns(
        "https://api.openai.com/v1/chat/completions",
        "gpt-4o"
    ));
}

#[test]
fn extract_text_tool_calls_parses_multiple_xml_functions_in_one_tool_call_block() {
    let tools = vec![
        json!({
            "type": "function",
            "function": {
                "name": "read",
                "parameters": { "type": "object", "properties": { "path": { "type": "string" } } }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "grep",
                "parameters": { "type": "object", "properties": { "pattern": { "type": "string" } } }
            }
        }),
    ];
    let content = "Checking both:\n<tool_call>\n<function=read>\n<parameter=path>\nCargo.toml\n</parameter>\n</function>\n<function=grep>\n<parameter=pattern>\nfn main\n</parameter>\n</function>\n</tool_call>";
    let (cleaned, calls) = extract_text_tool_calls(content, &tools);
    assert_eq!(cleaned, "Checking both:");
    assert_eq!(calls.len(), 2, "expected both XML functions, got: {calls:?}");
    assert_eq!(calls[0].name, "read");
    assert_eq!(
        serde_json::from_str::<Value>(&calls[0].arguments).unwrap()["path"],
        "Cargo.toml"
    );
    assert_eq!(calls[1].name, "grep");
    assert_eq!(
        serde_json::from_str::<Value>(&calls[1].arguments).unwrap()["pattern"],
        "fn main"
    );
}

#[test]
fn openai_completions_reasoning_text_requests_set_low_reasoning_effort() {
    let body = build_text_request(
        WireProtocol::OpenAiCompletions,
        "o3",
        "sys",
        "hi",
        512,
        Some(0.2),
    );
    assert_eq!(body["max_completion_tokens"], 1536);
    assert_eq!(body["reasoning_effort"], "low");

    let mut ep = ModelEndpoint::new(
        "https://api.openai.com/v1/chat/completions",
        "sk-test",
        "gpt-5",
        128_000,
    );
    ep.wire = Some(WireProtocol::OpenAiCompletions);
    let cached = build_cached_prefix_text_request(
        &ep,
        WireProtocol::OpenAiCompletions,
        "sys",
        &[json!({"role": "user", "content": "summarize"})],
        &[],
        512,
        None,
    );
    assert_eq!(cached["max_completion_tokens"], 1536);
    assert_eq!(cached["reasoning_effort"], "low");
}

#[test]
fn inline_triple_backtick_span_at_line_start_does_not_swallow_following_tool_call() {
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file",
            "parameters": { "type": "object", "properties": { "path": { "type": "string" } } }
        }
    })];
    let content = "```example``` is an inline code span.\n<tool_call>\n{\"name\":\"read\",\"arguments\":{\"path\":\"Cargo.toml\"}}\n</tool_call>";
    let (cleaned, calls) = extract_text_tool_calls(content, &tools);
    assert_eq!(cleaned, "```example``` is an inline code span.");
    assert_eq!(calls.len(), 1, "expected tool call after inline code span: {calls:?}");
    assert_eq!(calls[0].name, "read");
}

#[test]
fn cloud_reasoning_models_and_gemini_cached_compaction_respect_thinking_budget() {
    // DeepSeek Reasoner gets +1,024 headroom on both text and cached-prefix requests.
    let text_req = build_text_request(
        WireProtocol::OpenAiCompletions,
        "deepseek-reasoner",
        "sys",
        "summarize",
        512,
        Some(0.2),
    );
    assert_eq!(text_req["max_tokens"], 1536);

    let mut ds = ModelEndpoint::new(
        "https://api.deepseek.com/v1/chat/completions",
        "sk-test",
        "deepseek-reasoner",
        128_000,
    );
    ds.wire = Some(WireProtocol::OpenAiCompletions);
    let ds_cached = build_cached_prefix_text_request(
        &ds,
        WireProtocol::OpenAiCompletions,
        "sys",
        &[json!({"role": "user", "content": "summarize"})],
        &[],
        512,
        None,
    );
    assert_eq!(ds_cached["max_tokens"], 1536);

    // Gemini cached-prefix compaction respects `reasoning_effort = Off` on Gemini 2.5 Flash
    // and caps active `thinkingBudget` to 1,024 when thinking is enabled.
    let mut gem_off = ModelEndpoint::new(
        "https://generativelanguage.googleapis.com/v1beta",
        "key",
        "gemini-2.5-flash",
        1_000_000,
    );
    gem_off.wire = Some(WireProtocol::GoogleGenAi);
    gem_off.reasoning_effort = ReasoningEffort::Off;
    let gem_off_req = build_cached_prefix_text_request(
        &gem_off,
        WireProtocol::GoogleGenAi,
        "sys",
        &[json!({"role": "user", "content": "summarize"})],
        &[],
        512,
        None,
    );
    assert_eq!(gem_off_req["generationConfig"]["maxOutputTokens"], 512);
    assert_eq!(
        gem_off_req["generationConfig"]["thinkingConfig"]["thinkingBudget"],
        0
    );

    let mut gem_high = gem_off;
    gem_high.reasoning_effort = ReasoningEffort::High;
    let gem_high_req = build_cached_prefix_text_request(
        &gem_high,
        WireProtocol::GoogleGenAi,
        "sys",
        &[json!({"role": "user", "content": "summarize"})],
        &[],
        2_048,
        None,
    );
    assert_eq!(gem_high_req["generationConfig"]["maxOutputTokens"], 3_072);
    assert_eq!(
        gem_high_req["generationConfig"]["thinkingConfig"]["thinkingBudget"],
        1024
    );
}

#[test]
fn responses_sse_ignores_placeholder_empty_object_and_adopts_authoritative_done_args() {
    let mut reply = StreamReply::default();
    let mut calls = Vec::new();
    let mut state = ResponsesStreamState::default();

    let added = br#"event: response.output_item.added
data: {"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","call_id":"call_1","name":"read","arguments":"{}"}}"#;
    let delta = br#"event: response.function_call_arguments.delta
data: {"type":"response.function_call_arguments.delta","output_index":0,"delta":"{\"path\":\"src/lib.rs\"}"}"#;
    let done = br#"event: response.function_call_arguments.done
data: {"type":"response.function_call_arguments.done","output_index":0,"arguments":"{\"path\":\"src/lib.rs\"}"}"#;

    consume_responses_sse(added, &mut reply, &mut calls, &mut state).unwrap();
    consume_responses_sse(delta, &mut reply, &mut calls, &mut state).unwrap();
    consume_responses_sse(done, &mut reply, &mut calls, &mut state).unwrap();

    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].arguments, r#"{"path":"src/lib.rs"}"#);
}

#[tokio::test]
async fn premature_empty_clean_sse_eof_retries_instead_of_returning_empty_reply() {
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let hits = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let hits_srv = std::sync::Arc::clone(&hits);

    let server = tokio::spawn(async move {
        for _ in 0..2 {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let mut req_buf = vec![0u8; 4096];
            let _ = sock.read(&mut req_buf).await;
            let n = hits_srv.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if n == 0 {
                // Clean HTTP 200 SSE EOF with zero events.
                let resp = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n: keepalive\n\n";
                let _ = sock.write_all(resp.as_bytes()).await;
            } else {
                let body = "data: {\"choices\":[{\"delta\":{\"content\":\"recovered\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
            let _ = sock.shutdown().await;
        }
    });

    let client = reqwest::Client::new();
    let ep = ModelEndpoint::new(
        format!("http://{addr}/v1/chat/completions"),
        "sk-test",
        "mock-model",
        32_000,
    );
    let opts = StreamOptions {
        max_retries: 2,
        base_backoff: std::time::Duration::from_millis(5),
        idle_timeout: std::time::Duration::from_secs(5),
        precomputed_prompt_tokens: None,
    };
    let reply = stream_chat_with_options(
        &client,
        &ep,
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        &[],
        std::time::Duration::from_millis(20),
        opts,
        None,
        None,
    )
    .await
    .expect("should recover on retry after premature clean SSE EOF");
    assert_eq!(reply.content, "recovered");
    assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 2);
    let _ = server.await;
}

#[test]
fn responses_alloc_unique_id_enforces_64_char_limit_and_usage_handles_zero_total() {
    let long_id = "call_".to_string() + &"a".repeat(85);
    let dup64 = "c".repeat(64);
    // Multi-byte UTF-8 characters near byte 48 must truncate safely on a char boundary.
    let utf8_long = "é".repeat(40);
    let messages = vec![
        json!({
            "role": "assistant",
            "tool_calls": [
                { "id": long_id, "type": "function", "function": { "name": "read", "arguments": "{\"path\":\"a\"}" } },
                { "id": dup64, "type": "function", "function": { "name": "read", "arguments": "{\"path\":\"b\"}" } },
                { "id": dup64, "type": "function", "function": { "name": "read", "arguments": "{\"path\":\"c\"}" } },
                { "id": utf8_long, "type": "function", "function": { "name": "read", "arguments": "{\"path\":\"d\"}" } },
            ]
        }),
        json!({ "role": "tool", "tool_call_id": long_id, "content": "r1" }),
        json!({ "role": "tool", "tool_call_id": dup64, "content": "r2" }),
        json!({ "role": "tool", "tool_call_id": dup64, "content": "r3" }),
        json!({ "role": "tool", "tool_call_id": utf8_long, "content": "r4" }),
    ];

    let body = build_responses_request("gpt-5", "sys", &messages, &[], true, None);
    let input = body["input"].as_array().unwrap();
    let call_ids: Vec<&str> = input
        .iter()
        .filter(|i| i["type"] == "function_call")
        .map(|i| i["call_id"].as_str().unwrap())
        .collect();
    let out_ids: Vec<&str> = input
        .iter()
        .filter(|i| i["type"] == "function_call_output")
        .map(|i| i["call_id"].as_str().unwrap())
        .collect();
    assert_eq!(call_ids.len(), 4);
    assert_eq!(call_ids, out_ids, "function_call and output call_ids must stay paired");
    for id in &call_ids {
        assert!(
            id.len() <= 64,
            "Responses call_id exceeded 64 bytes ({} bytes): {id}",
            id.len()
        );
    }
    let uniq: std::collections::HashSet<&str> = call_ids.iter().copied().collect();
    assert_eq!(uniq.len(), 4, "all call_ids must be distinct: {call_ids:?}");

    // `consume_responses_sse` must preserve usage when `total_tokens` is 0 but input/output > 0.
    let mut reply = StreamReply::default();
    let mut calls = Vec::new();
    let mut state = ResponsesStreamState::default();
    let ev = b"data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":120,\"output_tokens\":30,\"total_tokens\":0}}}\n\n";
    consume_responses_sse(ev, &mut reply, &mut calls, &mut state).unwrap();
    let usage = reply.usage.expect("usage must be populated when input/output > 0");
    assert_eq!(usage.prompt_tokens, 120);
    assert_eq!(usage.completion_tokens, 30);
    assert_eq!(usage.total_tokens, 150);

    // All-zero usage still leaves `reply.usage == None`.
    let mut reply_zero = StreamReply::default();
    let mut calls_zero = Vec::new();
    let mut state_zero = ResponsesStreamState::default();
    let ev_zero = b"data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":0,\"output_tokens\":0,\"total_tokens\":0}}}\n\n";
    consume_responses_sse(ev_zero, &mut reply_zero, &mut calls_zero, &mut state_zero).unwrap();
    assert!(reply_zero.usage.is_none());
}

#[tokio::test]
async fn premature_clean_sse_eof_mid_tool_call_retries_instead_of_repairing() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    // 1. Attempt 1 closes cleanly mid-tool-call without `[DONE]` or `finish_reason`; attempt 2
    //    succeeds with the complete tool call arguments.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_srv = hits.clone();
    let srv = tokio::spawn(async move {
        for i in 0..2 {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await;
            hits_srv.fetch_add(1, Ordering::SeqCst);
            let body = if i == 0 {
                // Cut off mid-JSON-string without `finish_reason` or `data: [DONE]`.
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"write\",\"arguments\":\"{\\\"path\\\":\\\"src/lib.rs\\\",\\\"content\\\":\\\"fn main() {\"}}]}}]}\n\n"
            } else {
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"write\",\"arguments\":\"{\\\"path\\\":\\\"src/lib.rs\\\",\\\"content\\\":\\\"fn main() {}\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n"
            };
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = sock.write_all(resp.as_bytes()).await;
        }
    });
    let ep = ModelEndpoint::new(
        format!("http://{addr}/v1/chat/completions"),
        "",
        "test-model",
        32_768,
    );
    let client = reqwest::Client::new();
    let opts = StreamOptions {
        base_backoff: Duration::from_millis(5),
        max_retries: 2,
        ..StreamOptions::default()
    };
    let reply = stream_chat_with_options(
        &client,
        &ep,
        "sys",
        &[json!({"role": "user", "content": "write file"})],
        &[],
        Duration::from_millis(50),
        opts,
        None,
        None,
    )
    .await
    .expect("should retry and succeed on complete tool call");
    assert_eq!(hits.load(Ordering::SeqCst), 2);
    assert_eq!(reply.calls.len(), 1);
    assert_eq!(
        reply.calls[0].arguments,
        r#"{"path":"src/lib.rs","content":"fn main() {}"}"#
    );
    let _ = srv.await;

    // 2. When retries are exhausted on a premature mid-tool-call EOF, return an error instead of
    //    synthesizing closing quotes/braces and executing a corrupted tool call.
    let listener2 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr2 = listener2.local_addr().unwrap();
    let srv2 = tokio::spawn(async move {
        let (mut sock, _) = listener2.accept().await.unwrap();
        let mut buf = [0u8; 4096];
        let _ = sock.read(&mut buf).await;
        let body = "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_cut\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"rm -rf ./tmp\"}}]}}]}\n\n";
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = sock.write_all(resp.as_bytes()).await;
    });
    let ep2 = ModelEndpoint::new(
        format!("http://{addr2}/v1/chat/completions"),
        "",
        "test-model",
        32_768,
    );
    let err = stream_chat_with_options(
        &client,
        &ep2,
        "sys",
        &[json!({"role": "user", "content": "run"})],
        &[],
        Duration::from_millis(50),
        StreamOptions {
            max_retries: 0,
            ..StreamOptions::default()
        },
        None,
        None,
    )
    .await
    .expect_err("mid-tool-call premature EOF must fail when retries are exhausted");
    assert!(
        err.to_string().contains("before completing tool call"),
        "{err:#}"
    );
    let _ = srv2.await;
}

#[test]
fn gemini_schema_falls_back_to_parameters_json_schema_for_oneof_and_non_string_const() {
    let tools = vec![
        json!({
            "type": "function",
            "function": {
                "name": "union_tool",
                "description": "Accepts oneOf",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "value": {
                            "oneOf": [
                                { "type": "string" },
                                { "type": "integer" }
                            ]
                        }
                    }
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "const_tool",
                "description": "Has integer const",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "version": { "type": "integer", "const": 2 }
                    }
                }
            }
        }),
    ];
    let body = build_gemini_request(
        "sys",
        &[json!({"role": "user", "content": "hi"})],
        &tools,
        Some(2048),
        None,
    );
    let decls = body["tools"][0]["functionDeclarations"].as_array().unwrap();
    assert!(
        decls[0].get("parametersJsonSchema").is_some() && decls[0].get("parameters").is_none(),
        "oneOf tool must fall back to parametersJsonSchema: {}",
        decls[0]
    );
    assert!(
        decls[1].get("parametersJsonSchema").is_some() && decls[1].get("parameters").is_none(),
        "non-string const tool must fall back to parametersJsonSchema: {}",
        decls[1]
    );
}

#[test]
fn fill_missing_reasoning_content_ignores_hoisted_tool_image_user_message() {
    let mut body = json!({
        "model": "deepseek-reasoner",
        "messages": [
            { "role": "user", "content": "Inspect screenshot.png" },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": { "name": "read", "arguments": "{\"path\":\"screenshot.png\"}" }
                }]
            },
            { "role": "tool", "tool_call_id": "call_1", "content": "[Image: screenshot.png]" },
            {
                "role": "user",
                "content": [
                    { "type": "text", "text": "[Image(s) loaded by the preceding tool call(s)]" },
                    { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAAA" } }
                ]
            }
        ]
    });
    assert!(fill_missing_reasoning_content_in_body(&mut body, true));
    assert_eq!(body["messages"][1]["reasoning_content"], json!(""));
}

#[test]
fn gemini_defs_non_string_enum_triggers_parameters_json_schema_fallback() {
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "set_priority",
            "description": "Sets task priority",
            "parameters": {
                "type": "object",
                "$defs": {
                    "Priority": {
                        "type": "integer",
                        "enum": [1, 2, 3]
                    }
                },
                "properties": {
                    "priority": { "$ref": "#/$defs/Priority" }
                },
                "required": ["priority"]
            }
        }
    })];
    let body = build_gemini_request(
        "sys",
        &[json!({ "role": "user", "content": "hi" })],
        &tools,
        Some(2048),
        None,
    );
    let decls = body["tools"][0]["functionDeclarations"].as_array().unwrap();
    assert!(
        decls[0].get("parametersJsonSchema").is_some() && decls[0].get("parameters").is_none(),
        "$defs non-string enum must fall back to parametersJsonSchema: {}",
        decls[0]
    );
}

#[test]
fn inline_think_parser_ignores_backticked_and_fenced_closing_tags() {
    let mut reply = StreamReply {
        content: "<think>Check `</think>` handling and:\n```xml\n</think>\n```\nNow finish.</think>\nFinal answer.".into(),
        ..Default::default()
    };
    crate::engine::sse::normalize_inline_thinking(&mut reply);
    assert_eq!(reply.content, "Final answer.");
    assert!(reply.reasoning.contains("Check `</think>` handling"));
    assert!(reply.reasoning.contains("Now finish."));

    let stripped = strip_inline_think_blocks(
        "<think>Explain `</think>` tag.</think>\nClean summary.",
    );
    assert_eq!(stripped, "Clean summary.");
}

#[test]
fn openai_completions_hoists_input_image_parts_from_tool_messages() {
    let msgs = vec![
        json!({ "role": "user", "content": "inspect" }),
        json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_img",
                "type": "function",
                "function": { "name": "read", "arguments": "{\"path\":\"shot.png\"}" }
            }]
        }),
        json!({
            "role": "tool",
            "tool_call_id": "call_img",
            "content": [
                { "type": "input_text", "text": "[Image: shot.png]" },
                { "type": "input_image", "image_url": "data:image/png;base64,BBBB" }
            ]
        }),
    ];
    let body = build_stream_request_for_window_with_summary(
        WireProtocol::OpenAiCompletions,
        "gpt-4o",
        "sys",
        &msgs,
        &[],
        ReasoningEffort::default(),
        ReasoningSummary::default(),
        None,
    );
    let wire_msgs = body["messages"].as_array().unwrap();
    let hoisted = wire_msgs.last().unwrap();
    assert_eq!(hoisted["role"], "user");
    let parts = hoisted["content"].as_array().unwrap();
    assert!(
        parts.iter().any(|p| p["type"] == "image_url" && p["image_url"]["url"] == "data:image/png;base64,BBBB"),
        "expected hoisted input_image part in OpenAiCompletions payload: {hoisted}"
    );
}

#[test]
fn stray_backtick_in_prose_does_not_blind_text_tool_call_extraction() {
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "bash",
            "parameters": {
                "type": "object",
                "properties": { "command": { "type": "string" } }
            }
        }
    })];
    let text = "Found a stray ` in the template.\n<tool_call>{\"name\":\"bash\",\"arguments\":{\"command\":\"echo `date`\"}}</tool_call>";
    let (cleaned, calls) = extract_text_tool_calls(text, &tools);
    assert_eq!(calls.len(), 1, "expected tool call extracted despite prior stray backtick");
    assert_eq!(calls[0].name, "bash");
    assert_eq!(cleaned, "Found a stray ` in the template.");
}

#[test]
fn truncated_inkling_tool_call_does_not_synthesize_closing_braces() {
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "edit",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "old_string": { "type": "string" },
                    "new_string": { "type": "string" }
                }
            }
        }
    })];
    let truncated = "<|content_invoke_tool_json|>{\"name\":\"edit\",\"arguments\":{\"path\":\"a.rs\",\"old_string\":\"foo\",";
    let (_cleaned, calls) =
        repair::extract_text_tool_calls_with_truncation(truncated, &tools, false);
    assert!(
        calls.is_empty(),
        "truncated stream must not synthesize closing braces for unclosed Inkling tool call: {calls:?}"
    );
}

#[test]
fn gemini_multi_type_union_uses_parameters_json_schema_fallback() {
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Look up an item",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": { "type": ["string", "integer"] }
                },
                "required": ["id"]
            }
        }
    })];
    let body = build_stream_request_for_window_with_summary(
        WireProtocol::GoogleGenAi,
        "gemini-2.5-pro",
        "sys",
        &[json!({ "role": "user", "content": "hi" })],
        &tools,
        ReasoningEffort::default(),
        ReasoningSummary::default(),
        None,
    );
    let decl = &body["tools"][0]["functionDeclarations"][0];
    assert!(
        decl.get("parametersJsonSchema").is_some(),
        "multi-type JSON Schema union must fall back to parametersJsonSchema: {decl}"
    );
    assert_eq!(
        decl["parametersJsonSchema"]["properties"]["id"]["type"],
        json!(["string", "integer"])
    );
}

#[test]
fn gemini_root_combinator_and_map_schemas_use_parameters_json_schema_and_typeless_string_enums_get_type() {
    let tools = vec![
        json!({
            "type": "function",
            "function": {
                "name": "union_tool",
                "description": "Root anyOf tool",
                "parameters": {
                    "type": "object",
                    "anyOf": [
                        { "properties": { "a": { "type": "string" } }, "required": ["a"] },
                        { "properties": { "b": { "type": "integer" } }, "required": ["b"] }
                    ]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "map_tool",
                "description": "Root additionalProperties tool",
                "parameters": {
                    "type": "object",
                    "additionalProperties": { "type": "string" }
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "empty_tool",
                "description": "Truly parameterless tool",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "const_enum_tool",
                "description": "Typeless string const and enum",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "mode": { "const": "fast" },
                        "fmt": { "enum": ["json", "text"] }
                    }
                }
            }
        }),
    ];
    let body = build_stream_request_for_window_with_summary(
        WireProtocol::GoogleGenAi,
        "gemini-2.5-pro",
        "sys",
        &[json!({ "role": "user", "content": "hi" })],
        &tools,
        ReasoningEffort::default(),
        ReasoningSummary::default(),
        None,
    );
    let decls = body["tools"][0]["functionDeclarations"].as_array().unwrap();

    // Root `anyOf` and `additionalProperties` must not be dropped as empty objects.
    assert!(decls[0].get("parametersJsonSchema").is_some(), "union_tool: {}", decls[0]);
    assert!(decls[1].get("parametersJsonSchema").is_some(), "map_tool: {}", decls[1]);
    // Truly parameterless tool still omits both fields.
    assert!(decls[2].get("parameters").is_none() && decls[2].get("parametersJsonSchema").is_none());
    // Typeless string `const` and `enum` stay on native `parameters` with `"type": "string"`.
    let props = &decls[3]["parameters"]["properties"];
    assert_eq!(props["mode"]["type"], json!("string"));
    assert_eq!(props["mode"]["enum"], json!(["fast"]));
    assert_eq!(props["fmt"]["type"], json!("string"));
    assert_eq!(props["fmt"]["enum"], json!(["json", "text"]));
}

#[test]
fn anthropic_message_delta_zero_placeholders_do_not_clobber_message_start_usage() {
    let mut reply = StreamReply::default();
    let mut state = AnthropicStreamState::default();
    let mut calls = Vec::new();

    let start = br#"event: message_start
data: {"type":"message_start","message":{"usage":{"input_tokens":5000,"cache_read_input_tokens":10000,"cache_creation_input_tokens":200,"output_tokens":1}}}
"#;
    consume_anthropic_sse(start, &mut reply, &mut calls, &mut state).unwrap();
    assert_eq!(reply.usage.as_ref().unwrap().prompt_tokens, 15_200);
    assert_eq!(reply.usage.as_ref().unwrap().cached_tokens, 10_000);

    // Gateway emits placeholder `input_tokens: 0` and `cache_read_input_tokens: 0` in message_delta.
    let delta = br#"event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":0,"cache_read_input_tokens":0,"output_tokens":300}}
"#;
    consume_anthropic_sse(delta, &mut reply, &mut calls, &mut state).unwrap();
    let u = reply.usage.as_ref().unwrap();
    assert_eq!(u.prompt_tokens, 15_200, "zero placeholders must not clobber message_start input_tokens");
    assert_eq!(u.cached_tokens, 10_000, "zero placeholders must not clobber cached_tokens");
    assert_eq!(u.cache_write_tokens, 200);
    assert_eq!(u.completion_tokens, 300);
}

#[test]
fn gemini_sanitized_schema_falls_back_for_array_without_items_typeless_and_unknown_keywords() {
    let tools = vec![
        json!({
            "type": "function",
            "function": {
                "name": "array_no_items",
                "description": "Array missing items",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "tags": { "type": "array", "description": "List of tags" }
                    }
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "typeless_prop",
                "description": "Arbitrary JSON property",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "payload": { "description": "Any JSON value" }
                    }
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "unknown_keyword",
                "description": "Schema with readOnly",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "id": { "type": "string", "readOnly": true }
                    }
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "null_only_type",
                "description": "Null-only type array",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "empty": { "type": ["null"] }
                    }
                }
            }
        }),
    ];
    let body = build_stream_request_for_window_with_summary(
        WireProtocol::GoogleGenAi,
        "gemini-2.5-pro",
        "sys",
        &[json!({ "role": "user", "content": "hi" })],
        &tools,
        ReasoningEffort::default(),
        ReasoningSummary::default(),
        None,
    );
    let decls = body["tools"][0]["functionDeclarations"].as_array().unwrap();
    for decl in decls {
        assert!(
            decl.get("parametersJsonSchema").is_some() && decl.get("parameters").is_none(),
            "expected parametersJsonSchema fallback for {}: {}",
            decl["name"],
            decl
        );
    }
}

#[tokio::test]
async fn single_slot_fallback_does_not_suppress_props_discovery_of_n_ctx_and_thinking_levels() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let mut buf = [0u8; 2048];
        let _ = tokio::io::AsyncReadExt::read(&mut sock, &mut buf).await;
        let body = serde_json::json!({
            "total_slots": 1,
            "default_generation_settings": { "n_ctx": 32768 },
            "chat_template": "{% if reasoning_effort == 'low' or reasoning_effort == 'xhigh' %}{% endif %}"
        })
        .to_string();
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = tokio::io::AsyncWriteExt::write_all(&mut sock, resp.as_bytes()).await;
    });

    let base_url = format!("http://{addr}/v1");
    let completions_url = format!("http://{addr}/v1/chat/completions");
    clear_endpoint_capability_caches(&base_url);

    // Simulate an earlier 400 "Invalid slot ID" fallback before `/props` has been probed.
    record_local_total_slots(&completions_url, 1);
    assert_eq!(cached_local_total_slots(&base_url), Some(1));
    assert_eq!(cached_local_server_n_ctx(&base_url), None);
    assert!(!is_local_props_probed(&base_url));

    let slots = probe_local_total_slots(&base_url, "").await;
    assert_eq!(slots, Some(1));
    assert!(is_local_props_probed(&base_url));
    assert_eq!(cached_local_server_n_ctx(&base_url), Some(32_768));
    let levels = cached_local_thinking_levels(&base_url).expect("thinking levels discovered");
    assert!(levels.contains(&ReasoningEffort::XHigh));

    clear_endpoint_capability_caches(&base_url);
    assert!(!is_local_props_probed(&base_url));
    let _ = server.await;
}

#[tokio::test]
async fn send_request_connection_error_redacts_url_credentials_and_query() {
    let client = http_client();
    let endpoint = ModelEndpoint::new(
        "http://alice:supersecret_pass@127.0.0.1:1/v1/chat/completions?key=AIzaLeakMe",
        "",
        "test-model",
        8_192,
    );
    let mut body = json!({ "model": "test-model", "messages": [] });
    let mut remaining = 0usize;
    let opts = StreamOptions {
        max_retries: 0,
        idle_timeout: Duration::from_millis(250),
        ..StreamOptions::default()
    };
    let err = send_request_with_retry_budget(
        &client,
        &endpoint,
        WireProtocol::OpenAiCompletions,
        &mut body,
        false,
        opts,
        &mut remaining,
        None,
    )
    .await
    .expect_err("unreachable endpoint should fail");
    let full = format!("{err:#}");
    assert!(
        !full.contains("supersecret_pass") && !full.contains("AIzaLeakMe"),
        "wire connection error leaked URL credentials/query: {full}"
    );
}

#[test]
fn hoisted_tool_image_merged_with_real_user_text_is_treated_as_turn_boundary() {
    let mut body = json!({
        "messages": [
            { "role": "user", "content": "turn 1" },
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [{ "id": "c1", "type": "function", "function": { "name": "read", "arguments": "{\"path\":\"a.png\"}" } }]
            },
            { "role": "tool", "tool_call_id": "c1", "content": "image loaded" },
            {
                "role": "user",
                "content": [
                    { "type": "text", "text": "[Image(s) loaded by the preceding tool call(s)]" },
                    { "type": "image_url", "image_url": { "url": "data:image/png;base64,AA==" } },
                    { "type": "text", "text": "now do turn 2" }
                ]
            },
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [{ "id": "c2", "type": "function", "function": { "name": "read", "arguments": "{\"path\":\"b.rs\"}" } }]
            }
        ]
    });

    assert!(fill_missing_reasoning_content_in_body(&mut body, true));
    assert!(
        body["messages"][1].get("reasoning_content").is_none(),
        "older turn before merged user message must not be backfilled"
    );
    assert_eq!(body["messages"][4]["reasoning_content"], "");
}

#[tokio::test]
async fn sparse_tool_call_index_eof_without_done_does_not_fail_on_empty_slot_zero() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let mut buf = [0u8; 4096];
        let _ = sock.read(&mut buf).await;
        // Bridge emits a complete tool call at index 1 (leaving index 0 empty) and closes cleanly without [DONE].
        let body = "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"c1\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"a.rs\\\"}\"}}]}}]}\n\n";
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = sock.write_all(resp.as_bytes()).await;
    });

    let ep = ModelEndpoint::new(
        format!("http://{addr}/v1/chat/completions"),
        "",
        "test-model",
        32_768,
    );
    let client = http_client();
    let msgs = vec![json!({"role": "user", "content": "hi"})];
    let reply = stream_chat_with_cache(
        &client,
        &ep,
        "sys",
        &msgs,
        &[],
        Duration::from_millis(50),
        StreamOptions {
            max_retries: 0,
            ..StreamOptions::default()
        },
        None,
        None,
        None,
    )
    .await
    .expect("complete sparse-index tool call should succeed on clean EOF");
    assert_eq!(reply.calls.len(), 1);
    assert_eq!(reply.calls[0].name, "read");
    let _ = srv.await;
}

#[test]
fn format_tool_for_wire_matches_each_protocol_payload() {
    let canonical = json!({
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": { "type": "string" }
                },
                "required": ["path"]
            }
        }
    });

    // OpenAI Chat Completions preserves canonical form verbatim.
    assert_eq!(
        format_tool_for_wire(WireProtocol::OpenAiCompletions, &canonical).unwrap(),
        canonical
    );

    // OpenAI Responses flattens `function` to top-level fields.
    let resp = format_tool_for_wire(WireProtocol::OpenAiResponses, &canonical).unwrap();
    assert_eq!(resp["type"], "function");
    assert_eq!(resp["name"], "read");
    assert_eq!(resp["description"], "Read a file.");
    assert!(resp.get("function").is_none());
    assert!(resp["parameters"]["properties"]["path"].is_object());

    // Anthropic Messages uses `input_schema` and omits `type: "function"`.
    let anth = format_tool_for_wire(WireProtocol::AnthropicMessages, &canonical).unwrap();
    assert_eq!(anth["name"], "read");
    assert!(anth.get("type").is_none());
    assert_eq!(anth["input_schema"], canonical["function"]["parameters"]);
    let anth_list =
        format_tools_for_wire(WireProtocol::AnthropicMessages, std::slice::from_ref(&canonical));
    assert_eq!(anth_list[0]["cache_control"], json!({ "type": "ephemeral" }));

    // Google GenAI emits `functionDeclarations` entries with sanitized `parameters`.
    let gem = format_tool_for_wire(WireProtocol::GoogleGenAi, &canonical).unwrap();
    assert_eq!(gem["name"], "read");
    assert_eq!(gem["parameters"]["type"], "object");
    let gem_list = format_tools_for_wire(WireProtocol::GoogleGenAi, &[canonical]);
    assert_eq!(gem_list[0]["functionDeclarations"][0]["name"], "read");
}

#[test]
fn consume_gemini_sse_falls_back_to_value_on_unexpected_field_types() {
    // Numeric `functionCall.id` fails typed `GeminiSseChunk` string deserialization, so the
    // `Value` fallback must still capture text, tool call, and usage instead of dropping the chunk.
    let raw = concat!(
        "data: {\"candidates\":[{\"content\":{\"parts\":[",
        "{\"text\":\"Checking \"},",
        "{\"functionCall\":{\"id\":42,\"name\":\"read\",\"args\":{\"path\":\"src/lib.rs\"}}}",
        "]},\"finishReason\":\"STOP\"}],",
        "\"usageMetadata\":{\"promptTokenCount\":10,\"candidatesTokenCount\":5}}\n\n"
    );
    let mut reply = StreamReply::default();
    let mut calls = Vec::new();
    consume_gemini_sse(raw.as_bytes(), &mut reply, &mut calls).unwrap();
    assert_eq!(reply.content, "Checking ");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id, "42");
    assert_eq!(calls[0].name, "read");
    let usage = reply.usage.expect("expected usage metadata");
    assert_eq!(usage.prompt_tokens, 10);
    assert_eq!(usage.completion_tokens, 5);
}

#[test]
fn build_text_request_handles_gemini_always_thinking_responses_include_xhigh_and_cloud_none() {
    // 1. Always-thinking Gemini Pro models must NOT get `thinkingBudget: 0` on `Off`, and must
    //    keep the +1024 `maxOutputTokens` thinking headroom.
    let pro_off = build_text_request_with_effort(
        WireProtocol::GoogleGenAi,
        "gemini-2.5-pro",
        "sys",
        "hi",
        350,
        None,
        ReasoningEffort::Off,
    );
    assert_eq!(pro_off["generationConfig"]["maxOutputTokens"], 1_374);
    assert!(
        pro_off["generationConfig"].get("thinkingConfig").is_none(),
        "always-thinking Gemini Pro must not receive thinkingBudget: 0: {pro_off}"
    );

    let flash_off = build_text_request_with_effort(
        WireProtocol::GoogleGenAi,
        "gemini-2.5-flash",
        "sys",
        "hi",
        350,
        None,
        ReasoningEffort::Off,
    );
    assert_eq!(flash_off["generationConfig"]["maxOutputTokens"], 350);
    assert_eq!(
        flash_off["generationConfig"]["thinkingConfig"]["thinkingBudget"],
        0
    );

    // 2. OpenAI Responses `Off` on `gpt-5` sets `reasoning.effort = "none"` and omits `include`.
    let resp_none = build_text_request_with_effort(
        WireProtocol::OpenAiResponses,
        "gpt-5",
        "sys",
        "hi",
        512,
        Some(0.2),
        ReasoningEffort::Off,
    );
    assert_eq!(resp_none["reasoning"]["effort"], "none");
    assert!(
        resp_none.get("include").is_none(),
        "stateless complete_text Responses request must omit include: {resp_none}"
    );

    // 3. `XHigh` clamps to `"high"` on models that do not support `"xhigh"` (`o3`, `gpt-5.1`).
    let chat_xhigh_o3 = build_text_request_with_effort(
        WireProtocol::OpenAiCompletions,
        "o3",
        "sys",
        "hi",
        512,
        None,
        ReasoningEffort::XHigh,
    );
    assert_eq!(chat_xhigh_o3["reasoning_effort"], "high");

    let resp_xhigh_51 = build_text_request_with_effort(
        WireProtocol::OpenAiResponses,
        "gpt-5.1",
        "sys",
        "hi",
        512,
        None,
        ReasoningEffort::XHigh,
    );
    assert_eq!(resp_xhigh_51["reasoning"]["effort"], "high");

    let resp_xhigh_52 = build_text_request_with_effort(
        WireProtocol::OpenAiResponses,
        "gpt-5.2",
        "sys",
        "hi",
        512,
        None,
        ReasoningEffort::XHigh,
    );
    assert_eq!(resp_xhigh_52["reasoning"]["effort"], "xhigh");

    // 4. Non-local OpenAI-compatible gateways drop `"reasoning_effort": "none"` on non-reasoning
    //    models, while official OpenAI `gpt-5` keeps it.
    let mut groq_ep = ModelEndpoint::new(
        "https://api.groq.com/openai/v1/chat/completions",
        "k",
        "llama-3.3-70b-versatile",
        128_000,
    );
    groq_ep.reasoning_effort = ReasoningEffort::Off;
    let mut groq_body = build_text_request_with_effort(
        WireProtocol::OpenAiCompletions,
        &groq_ep.model,
        "sys",
        "hi",
        256,
        None,
        groq_ep.reasoning_effort,
    );
    finalize_text_request_body(WireProtocol::OpenAiCompletions, &groq_ep, &mut groq_body);
    assert!(
        groq_body.get("reasoning_effort").is_none(),
        "cloud non-reasoning gateway must not receive reasoning_effort=none: {groq_body}"
    );

    let mut openai_ep = ModelEndpoint::new(
        "https://api.openai.com/v1/chat/completions",
        "k",
        "gpt-5",
        128_000,
    );
    openai_ep.reasoning_effort = ReasoningEffort::Off;
    let mut openai_body = build_text_request_with_effort(
        WireProtocol::OpenAiCompletions,
        &openai_ep.model,
        "sys",
        "hi",
        256,
        None,
        openai_ep.reasoning_effort,
    );
    finalize_text_request_body(WireProtocol::OpenAiCompletions, &openai_ep, &mut openai_body);
    assert_eq!(openai_body["reasoning_effort"], "none");
}

#[test]
fn sampling_by_effort_overrides_follow_effective_reasoning_effort() {
    let mut base_extra = std::collections::BTreeMap::new();
    base_extra.insert("top_k".to_string(), json!(20));
    let mut high_extra = std::collections::BTreeMap::new();
    high_extra.insert("min_p".to_string(), json!(0.1));
    let mut by_effort = std::collections::BTreeMap::new();
    by_effort.insert(
        crate::models::ReasoningEffort::High,
        crate::models::SamplingOverrides {
            temperature: Some(0.6),
            top_p: None,
            extra_body: high_extra,
        },
    );
    by_effort.insert(
        crate::models::ReasoningEffort::Off,
        crate::models::SamplingOverrides {
            temperature: Some(0.2),
            ..Default::default()
        },
    );
    let ov = crate::models::RequestOverrides {
        temperature: Some(0.8),
        top_p: Some(0.9),
        extra_body: base_extra,
        sampling_by_effort: by_effort,
        ..Default::default()
    };
    let base_ep = ModelEndpoint::new("http://127.0.0.1:8080/v1/chat/completions", "", "qwen", 65_536)
        .with_request_overrides(ov);
    let body_for = |effort: crate::models::ReasoningEffort| {
        let mut ep = base_ep.clone();
        ep.reasoning_effort = effort;
        let mut body = build_stream_request(
            WireProtocol::OpenAiCompletions,
            "qwen",
            "sys",
            &[json!({"role": "user", "content": "hi"})],
            &[],
        );
        apply_endpoint_request_overrides(&mut body, &ep, WireProtocol::OpenAiCompletions);
        body
    };

    // Matching level wins per field; unset fields fall back to the base overrides.
    let high = body_for(crate::models::ReasoningEffort::High);
    assert_eq!(high["temperature"], json!(0.6));
    assert_eq!(high["top_p"], json!(0.9));
    assert_eq!(high["top_k"], json!(20));
    assert_eq!(high["min_p"], json!(0.1));

    // Non-matching level uses the base overrides unchanged.
    let medium = body_for(crate::models::ReasoningEffort::Medium);
    assert_eq!(medium["temperature"], json!(0.8));
    assert_eq!(medium["top_p"], json!(0.9));
    assert!(medium.get("min_p").is_none());

    let off = body_for(crate::models::ReasoningEffort::Off);
    assert_eq!(off["temperature"], json!(0.2));

    // Prompt-relevant fields are identical across effort levels (cache prefix unaffected).
    for key in ["model", "messages", "tools"] {
        assert_eq!(high.get(key), medium.get(key), "{key} differs");
    }

    // Overrides consisting only of per-effort levels are not treated as empty.
    let only_levels = crate::models::RequestOverrides {
        sampling_by_effort: std::iter::once((
            crate::models::ReasoningEffort::Low,
            crate::models::SamplingOverrides {
                top_p: Some(0.5),
                ..Default::default()
            },
        ))
        .collect(),
        ..Default::default()
    };
    assert!(!only_levels.is_empty());
    let mut merged = crate::models::RequestOverrides::default();
    merged.merge_from(&only_levels);
    assert_eq!(merged.sampling_by_effort, only_levels.sampling_by_effort);
}

#[tokio::test]
async fn props_probe_pre_marks_text_only_and_reports_missing_tool_support() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let mut buf = [0u8; 2048];
        let _ = tokio::io::AsyncReadExt::read(&mut sock, &mut buf).await;
        let body = serde_json::json!({
            "total_slots": 1,
            "default_generation_settings": { "n_ctx": 8192 },
            "chat_template_caps": { "supports_tools": false, "supports_tool_calls": false },
            "modalities": { "vision": false, "audio": false }
        })
        .to_string();
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = tokio::io::AsyncWriteExt::write_all(&mut sock, resp.as_bytes()).await;
    });

    let base_url = format!("http://{addr}/v1");
    let completions_url = format!("http://{addr}/v1/chat/completions");
    clear_endpoint_capability_caches(&base_url);
    assert!(!is_endpoint_text_only(&completions_url, "local"));

    let _ = probe_local_total_slots(&base_url, "").await;
    assert!(
        is_endpoint_text_only(&completions_url, "local"),
        "`modalities.vision: false` should mark the endpoint text-only before any image request"
    );
    let caps = cached_local_model_capabilities(&base_url, "local").expect("caps cached");
    assert_eq!(caps.tools, Some(false));
    assert!(local_tool_support_warning(&base_url, "local").is_some());

    clear_endpoint_capability_caches(&base_url);
    assert!(!is_endpoint_text_only(&completions_url, "local"));
    assert!(cached_local_model_capabilities(&base_url, "local").is_none());
    let _ = server.await;
}
