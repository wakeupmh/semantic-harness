from __future__ import annotations

from semantic_harness.cache.semantic_cache import CacheConfig, SemanticCache
from semantic_harness.cache.store import InMemoryStore


def make_cache(embedder, **cfg) -> SemanticCache:
    store = InMemoryStore(dim=embedder.dim)
    return SemanticCache(embedder=embedder, store=store, config=CacheConfig(**cfg))


def test_miss_on_empty_cache(embedder):
    cache = make_cache(embedder, distance_threshold=0.5)
    result = cache.lookup("how can I get a refund")
    assert result.hit is False
    assert result.response is None


def test_exact_match_hits(embedder):
    cache = make_cache(embedder, distance_threshold=0.5)
    cache.store_entry("how can I get a refund", "Open the order and click Request refund.")
    result = cache.lookup("how can I get a refund")
    assert result.hit is True
    assert "Request refund" in (result.response or "")


def test_paraphrase_hits_with_overlapping_tokens(embedder):
    cache = make_cache(embedder, distance_threshold=0.5)
    cache.store_entry(
        "how can I get a refund for my order",
        "Open the order and click Request refund.",
    )
    result = cache.lookup("how do I get a refund on my order")
    assert result.hit is True
    assert result.distance is not None and result.distance <= 0.5


def test_unrelated_query_misses(embedder):
    cache = make_cache(embedder, distance_threshold=0.3)
    cache.store_entry("how can I get a refund", "Open the order and click Request refund.")
    result = cache.lookup("what time does the store close")
    assert result.hit is False


def test_namespace_isolation(embedder):
    cache = make_cache(embedder, distance_threshold=0.9)
    cache.store_entry("a question", "alpha", namespace="tenant-a")
    cache.store_entry("a question", "beta", namespace="tenant-b")
    a = cache.lookup("a question", namespace="tenant-a")
    b = cache.lookup("a question", namespace="tenant-b")
    assert a.response == "alpha"
    assert b.response == "beta"


def test_get_or_call_invokes_llm_on_miss_then_caches(embedder):
    cache = make_cache(embedder, distance_threshold=0.5)
    calls = []

    def fake_llm(q: str) -> str:
        calls.append(q)
        return "answer:" + q

    out1, r1 = cache.get_or_call("ping the server", fake_llm)
    assert out1 == "answer:ping the server"
    assert r1.hit is False

    out2, r2 = cache.get_or_call("ping the server", fake_llm)
    assert out2 == "answer:ping the server"
    assert r2.hit is True
    assert len(calls) == 1


def test_validator_can_reject_a_close_match(embedder):
    cache = make_cache(embedder, distance_threshold=0.99, use_validator=True)
    cache.store_entry("ship to canada", "Yes, we ship to Canada.")

    rejected = []

    def reject_validator(q, cq, cr):
        rejected.append((q, cq))
        return False

    cache._validator = reject_validator  # type: ignore[attr-defined]
    result = cache.lookup("ship to mexico")
    assert result.hit is False
    assert rejected, "validator should have been called"


def test_clear_namespace(embedder):
    cache = make_cache(embedder, distance_threshold=0.99)
    cache.store_entry("q1", "r1", namespace="ns1")
    cache.store_entry("q2", "r2", namespace="ns2")
    cleared = cache.clear("ns1")
    assert cleared == 1
    assert cache.lookup("q1", namespace="ns1").hit is False
    assert cache.lookup("q2", namespace="ns2").hit is True
