"""Tests for the Lambda HTTP entrypoint. Stubs the AWS-backed caches via the
module-level singletons so no boto3 is touched.
"""

from __future__ import annotations

import json

import pytest

from semantic_harness.aws import lambda_handler as handler
from semantic_harness.cache.semantic_cache import CacheResult


class FakeSemanticCache:
    def __init__(self) -> None:
        self.lookups: list[str] = []
        self.stores: list[tuple[str, str]] = []
        self.cleared: list[str | None] = []
        self.next_hit: CacheResult | None = None

    def lookup(self, query, namespace=None):
        self.lookups.append(query)
        if self.next_hit is not None:
            return self.next_hit
        return CacheResult(hit=False, namespace=namespace or "default")

    def store_entry(self, query, response, namespace=None, metadata=None):
        self.stores.append((query, response))
        return "id-1"

    def clear(self, namespace=None):
        self.cleared.append(namespace)
        return 0


class FakeExactCache:
    def __init__(self) -> None:
        self.kv: dict[tuple[str, str], str] = {}

    def get(self, key, namespace="default"):
        return self.kv.get((namespace, key))

    def put(self, key, response, namespace="default", ttl_seconds=None):
        self.kv[(namespace, key)] = response

    def clear(self, namespace=None):
        if namespace is None:
            n = len(self.kv)
            self.kv.clear()
            return n
        targets = [k for k in self.kv if k[0] == namespace]
        for k in targets:
            del self.kv[k]
        return len(targets)


@pytest.fixture(autouse=True)
def fake_caches(monkeypatch):
    semantic = FakeSemanticCache()
    exact = FakeExactCache()
    monkeypatch.setattr(handler, "_cache_singleton", semantic)
    monkeypatch.setattr(handler, "_exact_singleton", exact)
    return semantic, exact


def _evt(method: str, path: str, body: dict | None = None) -> dict:
    return {
        "requestContext": {"http": {"method": method, "path": path}},
        "rawPath": path,
        "body": json.dumps(body) if body is not None else None,
    }


def test_health_returns_ok():
    resp = handler.lambda_handler(_evt("GET", "/health"))
    assert resp["statusCode"] == 200
    assert json.loads(resp["body"])["status"] == "ok"


def test_doc_lookup_uses_semantic_cache(fake_caches):
    semantic, _ = fake_caches
    semantic.next_hit = CacheResult(
        hit=True, response="cached", cached_query="q", distance=0.1, namespace="default"
    )

    resp = handler.lambda_handler(
        _evt("POST", "/lookup", {"intent": "doc_lookup", "query": "how to refund"})
    )
    assert resp["statusCode"] == 200
    body = json.loads(resp["body"])
    assert body["hit"] is True
    assert body["tier"] == "semantic"
    assert semantic.lookups == ["how to refund"]


def test_code_edit_uses_exact_cache_and_returns_miss(fake_caches):
    _, exact = fake_caches
    resp = handler.lambda_handler(
        _evt(
            "POST",
            "/lookup",
            {"intent": "code_edit", "query": "refactor auth", "key": "sha256:abc"},
        )
    )
    body = json.loads(resp["body"])
    assert body["hit"] is False
    assert body["tier"] == "exact"
    assert ("default", "sha256:abc") not in exact.kv


def test_code_edit_store_then_lookup_hits_exact(fake_caches):
    handler.lambda_handler(
        _evt(
            "POST",
            "/store",
            {
                "intent": "code_edit",
                "query": "refactor auth",
                "response": "diff goes here",
                "key": "sha256:abc",
            },
        )
    )
    resp = handler.lambda_handler(
        _evt("POST", "/lookup", {"intent": "code_edit", "query": "x", "key": "sha256:abc"})
    )
    body = json.loads(resp["body"])
    assert body["hit"] is True
    assert body["response"] == "diff goes here"
    assert body["tier"] == "exact"


def test_clear_clears_both_tiers(fake_caches):
    semantic, exact = fake_caches
    exact.put("k", "v", namespace="alpha")

    resp = handler.lambda_handler(_evt("POST", "/clear", {"namespace": "alpha"}))
    body = json.loads(resp["body"])
    assert body["cleared"]["semantic"] == 0
    assert body["cleared"]["exact"] == 1
    assert semantic.cleared == ["alpha"]


def test_lookup_requires_query():
    resp = handler.lambda_handler(_evt("POST", "/lookup", {}))
    assert resp["statusCode"] == 400


def test_unknown_route_returns_404():
    resp = handler.lambda_handler(_evt("GET", "/nope"))
    assert resp["statusCode"] == 404
