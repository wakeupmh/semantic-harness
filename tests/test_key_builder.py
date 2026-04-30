from __future__ import annotations


from semantic_harness.agent_cache.key_builder import (
    build_doc_lookup_key,
    build_code_edit_key,
    build_tool_plan_key,
    build_generic_key,
    extract_intent_key,
    extract_last_user_text,
    extract_system_text,
    _normalize_for_semantic,
)


def test_extract_last_user_text_simple():
    messages = [
        {"role": "user", "content": "what is TypeScript?"},
    ]
    assert extract_last_user_text(messages) == "what is TypeScript?"


def test_extract_last_user_text_anthropic_blocks():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "explain async/await in JS"},
            ],
        },
    ]
    assert extract_last_user_text(messages) == "explain async/await in JS"


def test_extract_last_user_text_multiple_messages():
    messages = [
        {"role": "system", "content": "You are a coding assistant."},
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "second question"},
    ]
    assert extract_last_user_text(messages) == "second question"


def test_extract_system_text_string():
    assert extract_system_text("You are a bot") == "You are a bot"


def test_extract_system_text_list():
    system = [
        {"type": "text", "text": "You are a bot"},
        {"type": "text", "text": "Be helpful"},
    ]
    assert extract_system_text(system) == "You are a bot\nBe helpful"


def test_extract_system_text_none():
    assert extract_system_text(None) == ""


def test_normalize_for_semantic_strips_code():
    text = "how do I fix the error in `user.ts` at line 45?"
    normalized = _normalize_for_semantic(text)
    assert "line 45" not in normalized
    assert "`" not in normalized
    assert "how do i fix the error in at" in normalized


def test_normalize_for_semantic_strips_code_blocks():
    text = "explain this:\n```\nconst x = 1\n```\nwhat does it mean?"
    normalized = _normalize_for_semantic(text)
    assert "const x = 1" not in normalized


def test_doc_lookup_key_deterministic():
    k1 = build_doc_lookup_key("how do I use useEffect?", "React system prompt", "claude-3")
    k2 = build_doc_lookup_key("how do I use useEffect?", "React system prompt", "claude-3")
    assert k1 == k2


def test_doc_lookup_key_differs_by_model():
    k1 = build_doc_lookup_key("how do I use useEffect?", "prompt", "claude-3")
    k2 = build_doc_lookup_key("how do I use useEffect?", "prompt", "claude-4")
    assert k1 != k2


def test_doc_lookup_key_differs_by_system():
    k1 = build_doc_lookup_key("how do I use hooks?", "prompt-a", "claude-3")
    k2 = build_doc_lookup_key("how do I use hooks?", "prompt-b", "claude-3")
    assert k1 != k2


def test_code_edit_key_includes_files():
    k1 = build_code_edit_key("refactor this", "prompt", "claude-3", ["user.ts"], "abc123", [])
    k2 = build_code_edit_key("refactor this", "prompt", "claude-3", ["order.ts"], "abc123", [])
    assert k1 != k2


def test_code_edit_key_includes_git_head():
    k1 = build_code_edit_key("refactor this", "prompt", "claude-3", ["user.ts"], "abc123", [])
    k2 = build_code_edit_key("refactor this", "prompt", "claude-3", ["user.ts"], "def456", [])
    assert k1 != k2


def test_tool_plan_key_includes_tool_and_args():
    k1 = build_tool_plan_key("claude-3", "read_file", "abc123")
    k2 = build_tool_plan_key("claude-3", "write_file", "abc123")
    assert k1 != k2


def test_generic_key_full_payload_hash():
    k1 = build_generic_key(
        [{"role": "user", "content": "hello"}], "", "claude-3", 0.0, None
    )
    k2 = build_generic_key(
        [{"role": "user", "content": "hello"}], "", "claude-3", 0.0, None
    )
    assert k1 == k2


def test_generic_key_changes_with_messages():
    k1 = build_generic_key(
        [{"role": "user", "content": "hello"}], "", "claude-3", 0.0, None
    )
    k2 = build_generic_key(
        [{"role": "user", "content": "goodbye"}], "", "claude-3", 0.0, None
    )
    assert k1 != k2


def test_extract_intent_key_doc_lookup():
    key = extract_intent_key(
        intent="doc_lookup",
        messages=[{"role": "user", "content": "how does useEffect work?"}],
        system="React prompt",
        model="claude-3",
        temperature=None,
        tools=None,
    )
    assert key.startswith("doc:v1:")


def test_extract_intent_key_code_edit():
    key = extract_intent_key(
        intent="code_edit",
        messages=[{"role": "user", "content": "refactor this function"}],
        system="Node prompt",
        model="claude-3",
        temperature=None,
        tools=None,
        file_paths=["src/app.ts"],
        git_head="abc123",
    )
    assert key.startswith("edit:v1:")


def test_extract_intent_key_with_tool_calls():
    key = extract_intent_key(
        intent="tool_plan",
        messages=[{"role": "user", "content": "read that file"}],
        system="",
        model="claude-3",
        temperature=None,
        tools=None,
        tool_calls=[{"name": "read_file", "input": {"path": "src/app.ts"}}],
    )
    assert key.startswith("tool:v1:")
