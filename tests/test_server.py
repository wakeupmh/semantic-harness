from __future__ import annotations

from fastapi.testclient import TestClient

from semantic_harness.cache.semantic_cache import CacheConfig, SemanticCache
from semantic_harness.cache.store import InMemoryStore
from semantic_harness.server.app import build_app


def make_app(embedder):
    cache = SemanticCache(
        embedder=embedder,
        store=InMemoryStore(dim=embedder.dim),
        config=CacheConfig(distance_threshold=0.5),
    )
    return build_app(cache=cache), cache


def test_health(embedder):
    app, _ = make_app(embedder)
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_store_then_lookup_paraphrase(embedder):
    app, _ = make_app(embedder)
    client = TestClient(app)

    r = client.post(
        "/store",
        json={
            "query": "how can I get a refund for my purchase",
            "response": "Open the order and click Request refund.",
        },
    )
    assert r.status_code == 200, r.text

    miss = client.post("/lookup", json={"query": "where is the nearest train station"}).json()
    assert miss["hit"] is False

    hit = client.post(
        "/lookup", json={"query": "how do I get a refund for my purchase"}
    ).json()
    assert hit["hit"] is True
    assert "Request refund" in hit["response"]


def test_namespace_passthrough(embedder):
    app, _ = make_app(embedder)
    client = TestClient(app)

    client.post(
        "/store",
        json={"query": "hello", "response": "alpha", "namespace": "tenant-a"},
    )
    a = client.post("/lookup", json={"query": "hello", "namespace": "tenant-a"}).json()
    b = client.post("/lookup", json={"query": "hello", "namespace": "tenant-b"}).json()
    assert a["hit"] is True and a["response"] == "alpha"
    assert b["hit"] is False


def test_clear(embedder):
    app, _ = make_app(embedder)
    client = TestClient(app)
    client.post("/store", json={"query": "hi", "response": "x"})
    cleared = client.post("/clear", json={}).json()
    assert cleared["cleared"] in (1, -1)
    miss = client.post("/lookup", json={"query": "hi"}).json()
    assert miss["hit"] is False
