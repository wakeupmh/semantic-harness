from __future__ import annotations

import logging
import os
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..cache.semantic_cache import CacheConfig, SemanticCache

logger = logging.getLogger("semantic_harness.server")


class LookupRequest(BaseModel):
    query: str = Field(..., min_length=1)
    namespace: Optional[str] = None


class LookupResponse(BaseModel):
    hit: bool
    response: Optional[str] = None
    cached_query: Optional[str] = None
    distance: Optional[float] = None
    rerank_score: Optional[float] = None
    namespace: str


class StoreRequest(BaseModel):
    query: str = Field(..., min_length=1)
    response: str = Field(..., min_length=1)
    namespace: Optional[str] = None
    metadata: Optional[dict] = None


class StoreResponse(BaseModel):
    id: str
    namespace: str


class ClearRequest(BaseModel):
    namespace: Optional[str] = None


def create_cache_from_env() -> SemanticCache:
    backend = os.environ.get("SH_BACKEND", "memory").lower()
    embedder_kind = os.environ.get("SH_EMBEDDER", "real").lower()

    if embedder_kind == "hash":
        from ..cache.embedder import HashEmbedder

        embedder = HashEmbedder(dim=int(os.environ.get("SH_HASH_DIM", "64")))
    else:
        from ..cache.embedder import Embedder

        model = os.environ.get("SH_EMBED_MODEL", "redis/langcache-embed-v1")
        embedder = Embedder(model_name=model)

    config = CacheConfig(
        distance_threshold=float(os.environ.get("SH_THRESHOLD", "0.3")),
        top_k=int(os.environ.get("SH_TOP_K", "5")),
        ttl_seconds=int(os.environ.get("SH_TTL", str(60 * 60 * 24))),
        use_fuzzy=os.environ.get("SH_FUZZY", "0") == "1",
        use_reranker=os.environ.get("SH_RERANKER", "0") == "1",
    )

    if backend == "redis":
        from ..cache.store import RedisVectorStore

        url = os.environ.get("SH_REDIS_URL", "redis://localhost:6379")
        index = os.environ.get("SH_INDEX", "semantic_harness")
        store = RedisVectorStore(dim=embedder.dim, url=url, index_name=index)
    else:
        from ..cache.store import InMemoryStore

        store = InMemoryStore(dim=embedder.dim)

    reranker = None
    if config.use_reranker:
        from ..accuracy.reranker import CrossEncoderReranker

        reranker = CrossEncoderReranker()

    return SemanticCache(embedder=embedder, store=store, config=config, reranker=reranker)


def build_proxy_app(cache: SemanticCache | None = None) -> FastAPI:
    from ..agent_cache.engine import AgentCacheEngine
    from ..proxy.api import create_proxy_router

    app = FastAPI(title="semantic-harness-proxy", version="0.1.0")
    state_cache: SemanticCache | None = cache

    def get_cache() -> SemanticCache:
        nonlocal state_cache
        if state_cache is None:
            state_cache = create_cache_from_env()
        return state_cache

    def get_engine() -> AgentCacheEngine:
        return AgentCacheEngine(semantic_cache=get_cache())

    proxy_router = create_proxy_router(get_engine())
    app.include_router(proxy_router)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "mode": "proxy"}

    return app


def build_app(cache: SemanticCache | None = None) -> FastAPI:
    app = FastAPI(title="semantic-harness", version="0.1.0")
    state_cache: SemanticCache | None = cache

    def get_cache() -> SemanticCache:
        nonlocal state_cache
        if state_cache is None:
            state_cache = create_cache_from_env()
        return state_cache

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/lookup", response_model=LookupResponse)
    def lookup(req: LookupRequest, c: SemanticCache = Depends(get_cache)) -> LookupResponse:
        result = c.lookup(req.query, namespace=req.namespace)
        return LookupResponse(
            hit=result.hit,
            response=result.response,
            cached_query=result.cached_query,
            distance=result.distance,
            rerank_score=result.rerank_score,
            namespace=result.namespace,
        )

    @app.post("/store", response_model=StoreResponse)
    def store(req: StoreRequest, c: SemanticCache = Depends(get_cache)) -> StoreResponse:
        if not req.query or not req.response:
            raise HTTPException(status_code=400, detail="query and response are required")
        entry_id = c.store_entry(
            req.query, req.response, namespace=req.namespace, metadata=req.metadata
        )
        return StoreResponse(id=entry_id, namespace=req.namespace or c.config.namespace_default)

    @app.post("/clear")
    def clear(req: ClearRequest, c: SemanticCache = Depends(get_cache)) -> dict:
        n = c.clear(req.namespace)
        return {"cleared": n}

    return app


app = build_app()
