from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from .embedder import EmbedderLike
from .store import InMemoryStore, StoredEntry, StoreHit, VectorStore


@dataclass
class CacheConfig:
    distance_threshold: float = 0.3
    top_k: int = 5
    ttl_seconds: int | None = 60 * 60 * 24
    use_fuzzy: bool = False
    fuzzy_threshold: int = 92
    use_reranker: bool = False
    rerank_threshold: float = 0.5
    use_validator: bool = False
    namespace_default: str = "default"


@dataclass
class CacheResult:
    hit: bool
    response: Optional[str] = None
    cached_query: Optional[str] = None
    distance: Optional[float] = None
    rerank_score: Optional[float] = None
    namespace: str = "default"
    candidates: list[StoreHit] = field(default_factory=list)


Validator = Callable[[str, str, str], bool]
Reranker = Callable[[str, list[str]], list[float]]


class SemanticCache:
    def __init__(
        self,
        embedder: EmbedderLike,
        store: VectorStore | None = None,
        config: CacheConfig | None = None,
        reranker: Reranker | None = None,
        validator: Validator | None = None,
    ) -> None:
        self.embedder = embedder
        self.config = config or CacheConfig()
        self.store: VectorStore = store or InMemoryStore(dim=embedder.dim)
        if self.store.dim != embedder.dim:
            raise ValueError(
                f"store dim {self.store.dim} does not match embedder dim {embedder.dim}"
            )
        self._reranker = reranker
        self._validator = validator

    def lookup(self, query: str, namespace: str | None = None) -> CacheResult:
        ns = namespace or self.config.namespace_default

        if self.config.use_fuzzy:
            from ..accuracy.fuzzy import fuzzy_match

            fuzzy_hit = fuzzy_match(
                query,
                self._namespace_queries(ns),
                threshold=self.config.fuzzy_threshold,
            )
            if fuzzy_hit is not None:
                matched_query, score = fuzzy_hit
                response = self._response_for_query(ns, matched_query)
                if response is not None:
                    return CacheResult(
                        hit=True,
                        response=response,
                        cached_query=matched_query,
                        distance=0.0,
                        rerank_score=score / 100.0,
                        namespace=ns,
                    )

        vec = self.embedder.embed(query)
        candidates = self.store.search(vec, namespace=ns, top_k=self.config.top_k)
        if not candidates:
            return CacheResult(hit=False, namespace=ns, candidates=[])

        best = candidates[0]
        result = CacheResult(
            hit=False,
            cached_query=best.entry.query,
            distance=best.distance,
            namespace=ns,
            candidates=candidates,
        )

        if best.distance > self.config.distance_threshold:
            return result

        chosen = best
        rerank_score: float | None = None
        if self.config.use_reranker and self._reranker is not None and len(candidates) > 1:
            scores = self._reranker(query, [c.entry.query for c in candidates])
            best_idx = max(range(len(scores)), key=lambda i: scores[i])
            rerank_score = float(scores[best_idx])
            chosen = candidates[best_idx]
            if rerank_score < self.config.rerank_threshold:
                result.rerank_score = rerank_score
                return result

        if self.config.use_validator and self._validator is not None:
            if not self._validator(query, chosen.entry.query, chosen.entry.response):
                result.cached_query = chosen.entry.query
                result.distance = chosen.distance
                result.rerank_score = rerank_score
                return result

        return CacheResult(
            hit=True,
            response=chosen.entry.response,
            cached_query=chosen.entry.query,
            distance=chosen.distance,
            rerank_score=rerank_score,
            namespace=ns,
            candidates=candidates,
        )

    def store_entry(
        self,
        query: str,
        response: str,
        namespace: str | None = None,
        metadata: dict | None = None,
    ) -> str:
        ns = namespace or self.config.namespace_default
        entry = StoredEntry(id="", query=query, response=response, namespace=ns,
                            metadata=metadata or {})
        vec = self.embedder.embed(query)
        return self.store.add(entry, vec, ttl=self.config.ttl_seconds)

    def get_or_call(
        self,
        query: str,
        llm_fn: Callable[[str], str],
        namespace: str | None = None,
    ) -> tuple[str, CacheResult]:
        result = self.lookup(query, namespace=namespace)
        if result.hit and result.response is not None:
            return result.response, result
        response = llm_fn(query)
        self.store_entry(query, response, namespace=namespace)
        return response, result

    def clear(self, namespace: str | None = None) -> int:
        return self.store.clear(namespace)

    def _namespace_queries(self, namespace: str) -> list[str]:
        store = self.store
        if isinstance(store, InMemoryStore):
            return [e.query for e in store._entries.values() if e.namespace == namespace]
        return []

    def _response_for_query(self, namespace: str, query: str) -> str | None:
        store = self.store
        if isinstance(store, InMemoryStore):
            for entry in store._entries.values():
                if entry.namespace == namespace and entry.query == query:
                    return entry.response
        return None
