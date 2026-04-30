from __future__ import annotations


import pytest
from fastapi.testclient import TestClient

from semantic_harness.agent_cache.engine import AgentCacheEngine
from semantic_harness.cache.semantic_cache import CacheConfig, SemanticCache
from semantic_harness.cache.store import InMemoryStore
from semantic_harness.proxy.api import create_proxy_router


@pytest.fixture
def proxy_client(embedder):
    store = InMemoryStore(dim=embedder.dim)
    config = CacheConfig(distance_threshold=0.5, ttl_seconds=3600)
    cache = SemanticCache(embedder=embedder, store=store, config=config)
    engine = AgentCacheEngine(semantic_cache=cache)

    from fastapi import FastAPI

    app = FastAPI()
    router = create_proxy_router(engine)
    app.include_router(router)
    return TestClient(app), engine


def test_proxy_health(proxy_client):
    client, _ = proxy_client
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["mode"] == "proxy"


def test_anthropic_messages_cache_hit(proxy_client):
    client, engine = proxy_client

    engine.store(
        provider="anthropic",
        request_messages=[{"role": "user", "content": "how do I use useEffect in React?"}],
        request_system="coding assistant",
        model="claude-3-5-sonnet-20241022",
        temperature=None,
        tools=None,
        response_text="useEffect is a React hook that runs side effects.",
    )

    resp = client.post(
        "/v1/messages",
        json={
            "model": "claude-3-5-sonnet-20241022",
            "messages": [{"role": "user", "content": "how do I use useEffect in React?"}],
            "max_tokens": 1024,
            "stream": False,
        },
        headers={"x-api-key": "test-key"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["type"] == "message"
    assert "useEffect" in (data.get("content", [{}])[0].get("text", ""))


def test_anthropic_messages_cache_miss_proxy_fallback(proxy_client):
    client, _ = proxy_client

    resp = client.post(
        "/v1/messages",
        json={
            "model": "claude-3-5-sonnet-20241022",
            "messages": [{"role": "user", "content": "this is a unique query"}],
            "max_tokens": 1024,
            "stream": False,
        },
        headers={"x-api-key": "test-key"},
    )
    assert resp.status_code in (200, 401, 500, 502, 503)


def test_openai_chat_completions_cache_hit(proxy_client):
    client, engine = proxy_client

    engine.store(
        provider="openai",
        request_messages=[{"role": "user", "content": "what is a closure?"}],
        request_system=None,
        model="gpt-4o",
        temperature=None,
        tools=None,
        response_text="A closure is a function that remembers variables from its outer scope.",
    )

    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "what is a closure?"}],
            "stream": False,
        },
        headers={"authorization": "Bearer test-key"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "closure" in (data.get("choices", [{}])[0].get("message", {}).get("content", ""))


def test_anthropic_messages_streaming_cache_hit(proxy_client):
    client, engine = proxy_client

    engine.store(
        provider="anthropic",
        request_messages=[{"role": "user", "content": "explain recursion"}],
        request_system="coding assistant",
        model="claude-3-5-sonnet-20241022",
        temperature=None,
        tools=None,
        response_text="Recursion is when a function calls itself.",
    )

    resp = client.post(
        "/v1/messages",
        json={
            "model": "claude-3-5-sonnet-20241022",
            "messages": [{"role": "user", "content": "explain recursion"}],
            "max_tokens": 1024,
            "stream": True,
        },
        headers={"x-api-key": "test-key"},
    )
    assert resp.status_code == 200
    body = resp.text
    assert "message_start" in body
    assert "content_block_start" in body
    assert "content_block_delta" in body
    assert "Recursion" in body
    assert "message_stop" in body


def test_openai_chat_streaming_cache_hit(proxy_client):
    client, engine = proxy_client

    engine.store(
        provider="openai",
        request_messages=[{"role": "user", "content": "what is a promise?"}],
        request_system=None,
        model="gpt-4o",
        temperature=None,
        tools=None,
        response_text="A promise represents the eventual completion of an async operation.",
    )

    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "what is a promise?"}],
            "stream": True,
        },
        headers={"authorization": "Bearer test-key"},
    )
    assert resp.status_code == 200
    body = resp.text
    assert "promise" in body
    assert "[DONE]" in body


def test_anthropic_missing_api_key(proxy_client):
    client, _ = proxy_client

    resp = client.post(
        "/v1/messages",
        json={
            "model": "claude-3-5-sonnet-20241022",
            "messages": [{"role": "user", "content": "test"}],
            "max_tokens": 1024,
        },
    )
    assert resp.status_code == 401


def test_anthropic_invalid_json(proxy_client):
    client, _ = proxy_client

    resp = client.post(
        "/v1/messages",
        content="not json",
        headers={"x-api-key": "test-key", "content-type": "application/json"},
    )
    assert resp.status_code == 400


def test_doc_lookup_semantic_hit(proxy_client):
    client, engine = proxy_client

    engine.store(
        provider="anthropic",
        request_messages=[{"role": "user", "content": "how can I get a refund for my order"}],
        request_system="",
        model="claude-3",
        temperature=None,
        tools=None,
        response_text="Open the order and click Request refund.",
    )

    resp = client.post(
        "/v1/messages",
        json={
            "model": "claude-3",
            "messages": [{"role": "user", "content": "how do I get a refund on my order"}],
            "max_tokens": 1024,
        },
        headers={"x-api-key": "test-key"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "Request refund" in (data.get("content", [{}])[0].get("text", ""))


def test_code_edit_exact_match_only(proxy_client):
    client, engine = proxy_client

    engine.store(
        provider="anthropic",
        request_messages=[{"role": "user", "content": "refactor the auth module"}],
        request_system="backend framework",
        model="claude-3",
        temperature=None,
        tools=None,
        response_text="Here is the refactored auth module.",
    )

    resp1 = client.post(
        "/v1/messages",
        json={
            "model": "claude-3",
            "messages": [{"role": "user", "content": "refactor the auth module"}],
            "system": "backend framework",
            "max_tokens": 1024,
        },
        headers={"x-api-key": "test-key"},
    )
    assert resp1.status_code == 200
    assert "refactored auth module" in str(resp1.json())

    resp2 = client.post(
        "/v1/messages",
        json={
            "model": "claude-3",
            "messages": [{"role": "user", "content": "refactor the payment module"}],
            "system": "backend framework",
            "max_tokens": 1024,
        },
        headers={"x-api-key": "test-key"},
    )
    assert resp2.status_code != 200
