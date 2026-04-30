from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from ..proxy.classifier import Intent


def extract_last_user_text(messages: list[dict[str, Any]]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            content = m.get("content", "")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts: list[str] = []
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        parts.append(str(block.get("text", "")))
                return " ".join(parts)
    return ""


def extract_system_text(system: str | list[dict[str, Any]] | None) -> str:
    if system is None:
        return ""
    if isinstance(system, str):
        return system
    parts = []
    for block in system:
        if isinstance(block, dict):
            text = block.get("text", "")
            if text:
                parts.append(str(text))
    return "\n".join(parts)


def extract_tool_schemas(tools: list[dict[str, Any]] | None) -> list[str]:
    if not tools:
        return []
    return sorted({t.get("name", "") for t in tools if isinstance(t, dict)})


def _hash(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:32]


def _normalize_for_semantic(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"`{1,3}[^`]*?`{1,3}", "", text)
    text = re.sub(r"```[\s\S]*?```", "", text)
    text = re.sub(r"(?:line|lines?)\s*\d+([-–]\d+)?", "", text)
    text = re.sub(r"(?:file|path|dir)(?:\(s\))?\s*[:=]?\s*\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


CACHE_KEY_VERSION = "v1"


def build_doc_lookup_key(
    last_user_text: str,
    system_text: str,
    model: str,
) -> str:
    normalized = _normalize_for_semantic(last_user_text)
    system_fingerprint = _hash(system_text)[:12]
    return f"doc:{CACHE_KEY_VERSION}:{model}:{system_fingerprint}:{normalized}"


def build_code_edit_key(
    last_user_text: str,
    system_text: str,
    model: str,
    file_paths: list[str],
    git_head: str,
    tool_schemas: list[str],
) -> str:
    user_normalized = re.sub(r"\s+", " ", last_user_text.strip().lower())
    system_fingerprint = _hash(system_text)[:12]
    files_fingerprint = _hash(*sorted(file_paths))[:12]
    tools_fingerprint = _hash(*tool_schemas)[:12] if tool_schemas else "no_tools"
    git_short = git_head[:8] if git_head else "no_git"
    model_short = model.replace("/", "-")

    return (
        f"edit:{CACHE_KEY_VERSION}:{model_short}:{system_fingerprint}:"
        f"{files_fingerprint}:{tools_fingerprint}:{git_short}:{user_normalized[:200]}"
    )


def build_tool_plan_key(
    model: str,
    tool_name: str,
    tool_args_hash: str,
) -> str:
    return f"tool:{CACHE_KEY_VERSION}:{model}:{tool_name}:{tool_args_hash}"


def build_generic_key(
    messages: list[dict[str, Any]],
    system_text: str,
    model: str,
    temperature: float | None,
    tools: list[dict[str, Any]] | None,
) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "system": system_text,
        "temperature": temperature,
        "tools": tools,
    }
    payload_json = json.dumps(payload, sort_keys=True, default=str)
    payload_hash = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()[:20]
    return f"gen:{CACHE_KEY_VERSION}:{payload_hash}"


def extract_intent_key(
    intent: Intent,
    messages: list[dict[str, Any]],
    system: str | list[dict[str, Any]] | None,
    model: str,
    temperature: float | None,
    tools: list[dict[str, Any]] | None,
    file_paths: list[str] | None = None,
    git_head: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
) -> str:
    last_user_text = extract_last_user_text(messages)
    system_text = extract_system_text(system)
    tool_schemas = extract_tool_schemas(tools)
    fp = file_paths or []
    gh = git_head or ""

    if intent == "doc_lookup":
        return build_doc_lookup_key(last_user_text, system_text, model)
    elif intent == "code_edit":
        return build_code_edit_key(last_user_text, system_text, model, fp, gh, tool_schemas)
    elif intent == "tool_plan" and tool_calls:
        for tc in tool_calls:
            name = tc.get("name", tc.get("function", {}).get("name", ""))
            args = tc.get("input", tc.get("function", {}).get("arguments", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = args
            args_str = json.dumps(args, sort_keys=True, default=str) if isinstance(args, dict) else str(args)
            args_hash = hashlib.sha256(args_str.encode("utf-8")).hexdigest()[:16]
            return build_tool_plan_key(model, name, args_hash)
        return build_generic_key(messages, system_text, model, temperature, tools)
    else:
        return build_generic_key(messages, system_text, model, temperature, tools)
