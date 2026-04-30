from __future__ import annotations

from semantic_harness.agent_cache.engine import AgentCacheEngine
from semantic_harness.cache.semantic_cache import CacheConfig, SemanticCache
from semantic_harness.cache.store import InMemoryStore


def make_engine(embedder) -> AgentCacheEngine:
    store = InMemoryStore(dim=embedder.dim)
    config = CacheConfig(distance_threshold=0.5, ttl_seconds=3600)
    cache = SemanticCache(embedder=embedder, store=store, config=config)
    return AgentCacheEngine(semantic_cache=cache)


def test_engine_doc_lookup_miss(embedder):
    engine = make_engine(embedder)
    result = engine.lookup(
        provider="anthropic",
        messages=[{"role": "user", "content": "what is TypeScript?"}],
        system="coding assistant",
        model="claude-3",
        temperature=None,
        tools=None,
    )
    assert result is None


def test_engine_doc_lookup_hit_on_semantic_match(embedder):
    engine = make_engine(embedder)

    engine.store(
        provider="anthropic",
        request_messages=[{"role": "user", "content": "how do I get a refund for my order"}],
        request_system="support bot",
        model="claude-3",
        temperature=None,
        tools=None,
        response_text="Open the order and click Request refund.",
    )

    result = engine.lookup(
        provider="anthropic",
        messages=[{"role": "user", "content": "how can I get a refund on my order"}],
        system="support bot",
        model="claude-3",
        temperature=None,
        tools=None,
    )
    assert result is not None
    assert result.hit is True
    assert "Request refund" in (result.response or "")


def test_engine_code_edit_hit_on_exact_context(embedder):
    engine = make_engine(embedder)

    engine.store(
        provider="anthropic",
        request_messages=[{"role": "user", "content": "refactor the UserService class"}],
        request_system="Node.js prompt",
        model="claude-3",
        temperature=None,
        tools=None,
        response_text="Here is the refactored code...",
    )

    result = engine.lookup(
        provider="anthropic",
        messages=[{"role": "user", "content": "refactor the UserService class"}],
        system="Node.js prompt",
        model="claude-3",
        temperature=None,
        tools=None,
    )
    assert result is not None
    assert result.hit is True


def test_engine_code_edit_different_model_miss(embedder):
    engine = make_engine(embedder)

    engine.store(
        provider="anthropic",
        request_messages=[{"role": "user", "content": "refactor the UserService class"}],
        request_system="Node.js prompt",
        model="claude-3",
        temperature=None,
        tools=None,
        response_text="response",
    )

    result = engine.lookup(
        provider="anthropic",
        messages=[{"role": "user", "content": "refactor the UserService class"}],
        system="Node.js prompt",
        model="claude-4",
        temperature=None,
        tools=None,
    )
    assert result is None


def test_engine_store_and_lookup_generic(embedder):
    engine = make_engine(embedder)

    engine.store(
        provider="anthropic",
        request_messages=[{"role": "user", "content": "hi"}],
        request_system="",
        model="claude-3",
        temperature=0.0,
        tools=None,
        response_text="Hello! How can I help?",
    )

    result = engine.lookup(
        provider="anthropic",
        messages=[{"role": "user", "content": "hi"}],
        system="",
        model="claude-3",
        temperature=0.0,
        tools=None,
    )
    assert result is not None
    assert result.hit is True


def test_engine_clear(embedder):
    engine = make_engine(embedder)

    engine.store(
        provider="anthropic",
        request_messages=[{"role": "user", "content": "test query"}],
        request_system="",
        model="claude-3",
        temperature=None,
        tools=None,
        response_text="test response",
    )

    result1 = engine.lookup(
        provider="anthropic",
        messages=[{"role": "user", "content": "test query"}],
        system="",
        model="claude-3",
        temperature=None,
        tools=None,
    )
    assert result1 is not None and result1.hit is True

    engine.clear()
    result2 = engine.lookup(
        provider="anthropic",
        messages=[{"role": "user", "content": "test query"}],
        system="",
        model="claude-3",
        temperature=None,
        tools=None,
    )
    assert result2 is None


def test_engine_store_never_raises(embedder):
    engine = make_engine(embedder)
    engine.store(
        provider="anthropic",
        request_messages=[{"role": "user", "content": "test"}],
        request_system="",
        model="",
        temperature=None,
        tools=None,
        response_text="",
    )


def test_engine_classify_method(embedder):
    engine = make_engine(embedder)
    assert engine.classify("what is a closure in JavaScript?") == "doc_lookup"
    assert engine.classify("refactor the auth module") == "code_edit"
    assert engine.classify("ok") == "generic"
