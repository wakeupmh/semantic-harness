from __future__ import annotations

import logging
from typing import Any

from ..cache.semantic_cache import CacheConfig, CacheResult, SemanticCache
from .key_builder import extract_intent_key, extract_last_user_text
from .tee import (
    assemble_anthropic_stream,
    assemble_openai_stream,
    extract_text_from_anthropic_response,
    extract_text_from_openai_response,
)
from ..proxy.classifier import classify_query, Intent

logger = logging.getLogger("semantic_harness.agent_cache")

STORE_NAMESPACE = "agent_cache"


class AgentCacheEngine:
    def __init__(
        self,
        semantic_cache: SemanticCache | None = None,
        embedder: Any = None,
        store: Any = None,
        config: CacheConfig | None = None,
    ) -> None:
        self._semantic = semantic_cache or SemanticCache(
            embedder=embedder or _placeholder(),
            store=store or _placeholder(),
            config=config,
        )

    def classify(self, query: str) -> Intent:
        return classify_query(query)

    def lookup(
        self,
        provider: str,
        messages: list[dict[str, Any]],
        system: str | list[dict[str, Any]] | None,
        model: str,
        temperature: float | None,
        tools: list[dict[str, Any]] | None,
        file_paths: list[str] | None = None,
        git_head: str | None = None,
    ) -> CacheResult | None:
        """Check if a matching response exists. Returns None if miss or cache unavailable."""
        last_user_text = extract_last_user_text(messages)
        intent = self.classify(last_user_text)

        key = extract_intent_key(
            intent=intent,
            messages=messages,
            system=system,
            model=model,
            temperature=temperature,
            tools=tools,
            file_paths=file_paths,
            git_head=git_head,
        )

        if intent == "doc_lookup":
            return self._semantic_lookup(last_user_text)

        return self._exact_lookup(key)

    def store(
        self,
        provider: str,
        request_messages: list[dict[str, Any]],
        request_system: str | list[dict[str, Any]] | None,
        model: str,
        temperature: float | None,
        tools: list[dict[str, Any]] | None,
        response_text: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Store a response in the cache. Fire-and-forget, never raises."""
        try:
            last_user_text = extract_last_user_text(request_messages)
            intent = classify_query(last_user_text)
            store_metadata = metadata or {}
            store_metadata["intent"] = intent
            store_metadata["_query_text"] = last_user_text

            key = extract_intent_key(
                intent=intent,
                messages=request_messages,
                system=request_system,
                model=model,
                temperature=temperature,
                tools=tools,
            )

            self._store_entry(intent, key, response_text, store_metadata)
        except Exception:
            logger.debug("Failed to store cache entry", exc_info=True)

    def store_from_anthropic_response(
        self,
        request_data: dict[str, Any],
        response_data: dict[str, Any],
    ) -> None:
        text = extract_text_from_anthropic_response(response_data)
        if not text:
            return

        self.store(
            provider="anthropic",
            request_messages=[
                _normalize_message(m) for m in request_data.get("messages", [])
            ],
            request_system=request_data.get("system"),
            model=request_data.get("model", "unknown"),
            temperature=request_data.get("temperature"),
            tools=request_data.get("tools"),
            response_text=text,
        )

    def store_from_anthropic_stream(
        self,
        request_data: dict[str, Any],
        stream_chunks: list[dict[str, Any]],
    ) -> None:
        text = assemble_anthropic_stream(stream_chunks)
        if not text:
            return

        self.store(
            provider="anthropic",
            request_messages=[
                _normalize_message(m) for m in request_data.get("messages", [])
            ],
            request_system=request_data.get("system"),
            model=request_data.get("model", "unknown"),
            temperature=request_data.get("temperature"),
            tools=request_data.get("tools"),
            response_text=text,
        )

    def store_from_openai_response(
        self,
        request_data: dict[str, Any],
        response_data: dict[str, Any],
    ) -> None:
        text = extract_text_from_openai_response(response_data)
        if not text:
            return

        self.store(
            provider="openai",
            request_messages=[
                _normalize_message(m) for m in request_data.get("messages", [])
            ],
            request_system=None,
            model=request_data.get("model", "unknown"),
            temperature=request_data.get("temperature"),
            tools=request_data.get("tools"),
            response_text=text,
        )

    def store_from_openai_stream(
        self,
        request_data: dict[str, Any],
        stream_chunks: list[dict[str, Any]],
    ) -> None:
        text = assemble_openai_stream(stream_chunks)
        if not text:
            return

        self.store(
            provider="openai",
            request_messages=[
                _normalize_message(m) for m in request_data.get("messages", [])
            ],
            request_system=None,
            model=request_data.get("model", "unknown"),
            temperature=request_data.get("temperature"),
            tools=request_data.get("tools"),
            response_text=text,
        )

    def _semantic_lookup(self, query: str) -> CacheResult | None:
        try:
            result = self._semantic.lookup(query, namespace=STORE_NAMESPACE)
            if result.hit and result.response:
                return result
        except Exception:
            logger.debug("Semantic lookup failed", exc_info=True)
        return None

    def _exact_lookup(self, key: str) -> CacheResult | None:
        try:
            store = self._semantic.store
            if hasattr(store, "_entries"):
                entries = store._entries
                for entry in entries.values():
                    if entry.namespace == STORE_NAMESPACE and entry.query == key:
                        return CacheResult(
                            hit=True,
                            response=entry.response,
                            cached_query=entry.query,
                            distance=0.0,
                            namespace=entry.namespace,
                        )
        except Exception:
            logger.debug("Exact lookup failed", exc_info=True)
        return None

    def _store_entry(
        self,
        intent: Intent,
        key: str,
        text: str,
        metadata: dict[str, Any],
    ) -> None:
        try:
            metadata["_key"] = key
            if intent == "doc_lookup":
                query_text = metadata.get("_query_text", key)
                self._semantic.store_entry(
                    query_text, text, namespace=STORE_NAMESPACE, metadata=metadata
                )
            else:
                self._semantic.store_entry(
                    key, text, namespace=STORE_NAMESPACE, metadata=metadata
                )
        except Exception:
            logger.debug("Failed to store cache entry", exc_info=True)

    def clear(self, namespace: str | None = None) -> int:
        return self._semantic.clear(namespace or STORE_NAMESPACE)


def _normalize_message(m: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": m.get("role", ""),
        "content": m.get("content", ""),
    }


class _Placeholder:
    pass


def _placeholder() -> _Placeholder:
    return _Placeholder()
