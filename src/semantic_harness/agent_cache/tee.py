from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

logger = logging.getLogger("semantic_harness.tee")


class StreamTee:
    def __init__(self) -> None:
        self.buffer = ""
        self._lock = asyncio.Lock()
        self._done = False
        self._error: Exception | None = None

    async def feed(self, chunk: str) -> None:
        async with self._lock:
            self.buffer += chunk

    async def mark_done(self, error: Exception | None = None) -> None:
        async with self._lock:
            self._done = True
            self._error = error

    async def assembled_text(self) -> str | None:
        async with self._lock:
            if self._error:
                return None
            return self.buffer.strip() if self.buffer else None

    @property
    def done(self) -> bool:
        return self._done

    @property
    def error(self) -> Exception | None:
        return self._error


def assemble_anthropic_stream(chunks: list[dict[str, Any]]) -> str:
    text = ""
    for chunk in chunks:
        event_type = chunk.get("type", "")
        if event_type == "content_block_delta":
            delta = chunk.get("delta", {})
            if isinstance(delta, dict):
                text += delta.get("text", "")
        elif event_type == "content_block_start":
            block = chunk.get("content_block", {})
            if isinstance(block, dict) and block.get("type") == "text":
                text += block.get("text", "")
    return text.strip()


def assemble_openai_stream(chunks: list[dict[str, Any]]) -> str:
    text = ""
    for chunk in chunks:
        choices = chunk.get("choices", [])
        for choice in choices:
            if isinstance(choice, dict):
                delta = choice.get("delta", {})
                if isinstance(delta, dict):
                    text += delta.get("content", "")
    return text.strip()


def extract_text_from_anthropic_response(data: dict[str, Any]) -> str:
    content = data.get("content", [])
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return _extract_text_from_blocks(content)
    return ""


def extract_text_from_openai_response(data: dict[str, Any]) -> str:
    choices = data.get("choices", [])
    for choice in choices:
        if isinstance(choice, dict):
            message = choice.get("message", {})
            if isinstance(message, dict):
                return message.get("content", "")
    return ""


def _extract_text_from_blocks(blocks: list[dict[str, Any]]) -> str:
    parts = []
    for block in blocks:
        if isinstance(block, dict):
            if block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif block.get("type") == "tool_use":
                name = block.get("name", "unknown")
                inp = block.get("input", {})
                parts.append(f"[tool_use name={name}] {json.dumps(inp)}")
    return "".join(parts).strip()
