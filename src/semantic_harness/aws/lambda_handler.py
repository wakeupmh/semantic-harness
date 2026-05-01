"""AWS Lambda entrypoint for the semantic cache.

Routes API Gateway HTTP API (payload v2) events to ``/lookup`` / ``/store`` /
``/clear`` / ``/health`` against the AWS-only stack. The handler decides
between the AgentCore Memory cache (semantic, paraphrase recall) and the
DynamoDB exact cache (code_edit / tool_plan / generic) based on the
``intent`` field in the request body — falling back to ``doc_lookup`` when
unset.

Environment:
- ``SH_AWS_MODE``         ``memory`` (default) | ``opensearch``
- ``SH_MEMORY_ID``        AgentCore Memory id (memory mode)
- ``SH_MEMORY_ACTOR``     actor id (default: ``cache``)
- ``SH_OPENSEARCH_HOST``  endpoint host for OpenSearch Serverless mode
- ``SH_OPENSEARCH_INDEX`` index name (default: ``semantic_harness``)
- ``SH_DDB_TABLE``        DynamoDB table for exact-match tier (optional)
- ``SH_EMBED_MODEL``      Bedrock embedding model id
- ``SH_THRESHOLD``        cosine-distance threshold (default 0.3)
- ``SH_TOP_K``            candidates per lookup (default 5)
- ``SH_TTL``              per-entry TTL seconds (default 86400)
- ``AWS_REGION``          standard AWS region resolution
"""

from __future__ import annotations

import json
import os
from typing import Any

from ..cache.semantic_cache import CacheConfig

_cache_singleton: Any = None
_exact_singleton: Any = None


def _build_semantic_cache():
    mode = os.environ.get("SH_AWS_MODE", "memory").lower()
    config = CacheConfig(
        distance_threshold=float(os.environ.get("SH_THRESHOLD", "0.3")),
        top_k=int(os.environ.get("SH_TOP_K", "5")),
        ttl_seconds=int(os.environ.get("SH_TTL", str(60 * 60 * 24))),
    )
    region = os.environ.get("AWS_REGION")

    if mode == "opensearch":
        from ..cache.semantic_cache import SemanticCache
        from .embedder import BedrockEmbedder
        from .store import OpenSearchVectorStore

        embedder = BedrockEmbedder(
            model_id=os.environ.get("SH_EMBED_MODEL", "amazon.titan-embed-text-v2:0"),
            region_name=region,
        )
        store = OpenSearchVectorStore(
            dim=embedder.dim,
            index_name=os.environ.get("SH_OPENSEARCH_INDEX", "semantic_harness"),
            host=os.environ["SH_OPENSEARCH_HOST"],
            region_name=region,
            create_index=True,
        )
        return SemanticCache(embedder=embedder, store=store, config=config)

    from .memory_cache import AgentCoreMemoryCache

    return AgentCoreMemoryCache(
        memory_id=os.environ["SH_MEMORY_ID"],
        actor_id=os.environ.get("SH_MEMORY_ACTOR", "cache"),
        region_name=region,
        config=config,
    )


def _build_exact_cache():
    table = os.environ.get("SH_DDB_TABLE")
    if not table:
        return None
    from .store import DynamoDBExactCache

    return DynamoDBExactCache(
        table_name=table,
        region_name=os.environ.get("AWS_REGION"),
        ttl_seconds=int(os.environ.get("SH_TTL", str(60 * 60 * 24))),
    )


def _get_caches():
    global _cache_singleton, _exact_singleton
    if _cache_singleton is None:
        _cache_singleton = _build_semantic_cache()
    if _exact_singleton is None:
        _exact_singleton = _build_exact_cache()
    return _cache_singleton, _exact_singleton


def _ok(body: dict, status: int = 200) -> dict:
    return {
        "statusCode": status,
        "headers": {"content-type": "application/json"},
        "body": json.dumps(body),
    }


def _err(message: str, status: int = 400) -> dict:
    return _ok({"error": message}, status=status)


def _route(event: dict) -> tuple[str, str]:
    ctx = event.get("requestContext", {}).get("http", {})
    method = (ctx.get("method") or event.get("httpMethod") or "").upper()
    path = ctx.get("path") or event.get("rawPath") or event.get("path") or "/"
    return method, path


def _payload(event: dict) -> dict:
    body = event.get("body")
    if body is None:
        return {}
    if event.get("isBase64Encoded"):
        import base64

        body = base64.b64decode(body).decode("utf-8")
    if isinstance(body, (bytes, bytearray)):
        body = body.decode("utf-8")
    if isinstance(body, str):
        body = body.strip()
        if not body:
            return {}
        return json.loads(body)
    return body if isinstance(body, dict) else {}


def lambda_handler(event: dict, context=None) -> dict:  # noqa: ARG001
    method, path = _route(event)

    if path.endswith("/health") and method == "GET":
        return _ok({"status": "ok", "mode": os.environ.get("SH_AWS_MODE", "memory")})

    semantic, exact = _get_caches()

    try:
        body = _payload(event)
    except json.JSONDecodeError as e:
        return _err(f"invalid json: {e}")

    intent = (body.get("intent") or "doc_lookup").lower()
    namespace = body.get("namespace")

    if path.endswith("/lookup") and method == "POST":
        query = body.get("query")
        if not query:
            return _err("query is required")
        if intent != "doc_lookup" and exact is not None:
            key = body.get("key") or query
            response = exact.get(key, namespace=namespace or "default")
            if response is not None:
                return _ok(
                    {
                        "hit": True,
                        "response": response,
                        "namespace": namespace or "default",
                        "tier": "exact",
                    }
                )
            return _ok({"hit": False, "namespace": namespace or "default", "tier": "exact"})
        result = semantic.lookup(query, namespace=namespace)
        return _ok(
            {
                "hit": result.hit,
                "response": result.response,
                "cached_query": result.cached_query,
                "distance": result.distance,
                "namespace": result.namespace,
                "tier": "semantic",
            }
        )

    if path.endswith("/store") and method == "POST":
        query = body.get("query")
        response = body.get("response")
        if not query or not response:
            return _err("query and response are required")
        if intent != "doc_lookup" and exact is not None:
            key = body.get("key") or query
            exact.put(key, response, namespace=namespace or "default")
            return _ok({"id": key, "namespace": namespace or "default", "tier": "exact"})
        rid = semantic.store_entry(query, response, namespace=namespace)
        return _ok({"id": rid, "namespace": namespace or "default", "tier": "semantic"})

    if path.endswith("/clear") and method == "POST":
        ns = body.get("namespace")
        n_sem = semantic.clear(ns)
        n_exact = exact.clear(ns) if exact is not None else 0
        return _ok({"cleared": {"semantic": n_sem, "exact": n_exact}})

    return _err(f"no route for {method} {path}", status=404)
