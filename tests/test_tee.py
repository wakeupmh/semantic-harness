from __future__ import annotations

from semantic_harness.agent_cache.tee import (
    assemble_anthropic_stream,
    assemble_openai_stream,
    extract_text_from_anthropic_response,
    extract_text_from_openai_response,
)


def test_assemble_anthropic_stream_text():
    chunks = [
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": " world"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
        {"type": "message_stop"},
    ]
    result = assemble_anthropic_stream(chunks)
    assert result == "Hello world"


def test_assemble_anthropic_stream_multi_block():
    chunks = [
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": "Part A "}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": "Part B"}},
        {"type": "content_block_stop", "index": 1},
        {"type": "message_stop"},
    ]
    result = assemble_anthropic_stream(chunks)
    assert "Part A" in result
    assert "Part B" in result


def test_assemble_openai_stream():
    chunks = [
        {"choices": [{"delta": {"content": "Hello"}, "index": 0}]},
        {"choices": [{"delta": {"content": " from"}, "index": 0}]},
        {"choices": [{"delta": {"content": " OpenAI"}, "index": 0}]},
    ]
    result = assemble_openai_stream(chunks)
    assert result == "Hello from OpenAI"


def test_extract_text_from_anthropic_response():
    response_data = {
        "id": "msg_123",
        "model": "claude-3",
        "role": "assistant",
        "content": [{"type": "text", "text": "The answer is 42"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 100, "output_tokens": 50},
    }
    result = extract_text_from_anthropic_response(response_data)
    assert result == "The answer is 42"


def test_extract_text_from_anthropic_response_with_tools():
    response_data = {
        "id": "msg_123",
        "model": "claude-3",
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Let me check that file"},
            {"type": "tool_use", "id": "tool_1", "name": "read_file", "input": {"path": "src/app.ts"}},
        ],
        "stop_reason": "tool_use",
    }
    result = extract_text_from_anthropic_response(response_data)
    assert "Let me check that file" in result


def test_extract_text_from_openai_response():
    response_data = {
        "id": "chatcmpl_123",
        "model": "gpt-4o",
        "choices": [{"message": {"role": "assistant", "content": "Hello world"}}],
    }
    result = extract_text_from_openai_response(response_data)
    assert result == "Hello world"


def test_assemble_openai_stream_empty():
    result = assemble_openai_stream([])
    assert result == ""
