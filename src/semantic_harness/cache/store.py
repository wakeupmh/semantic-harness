from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Iterable, Protocol

import numpy as np


@dataclass
class StoredEntry:
    id: str
    query: str
    response: str
    namespace: str = "default"
    created_at: float = field(default_factory=time.time)
    metadata: dict = field(default_factory=dict)


@dataclass
class StoreHit:
    entry: StoredEntry
    distance: float


class VectorStore(Protocol):
    dim: int

    def add(self, entry: StoredEntry, vector: np.ndarray, ttl: int | None = None) -> str: ...
    def search(
        self, vector: np.ndarray, namespace: str, top_k: int = 5
    ) -> list[StoreHit]: ...
    def clear(self, namespace: str | None = None) -> int: ...


class InMemoryStore:
    """Cosine-distance vector store. Fine for tests, eval harness, and small deployments."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._entries: dict[str, StoredEntry] = {}
        self._vectors: dict[str, np.ndarray] = {}
        self._expiry: dict[str, float] = {}

    def add(self, entry: StoredEntry, vector: np.ndarray, ttl: int | None = None) -> str:
        if vector.shape != (self.dim,):
            raise ValueError(f"vector dim {vector.shape} != store dim ({self.dim},)")
        if not entry.id:
            entry.id = str(uuid.uuid4())
        self._entries[entry.id] = entry
        self._vectors[entry.id] = vector.astype(np.float32, copy=False)
        if ttl is not None and ttl > 0:
            self._expiry[entry.id] = time.time() + ttl
        return entry.id

    def _purge_expired(self) -> None:
        now = time.time()
        dead = [k for k, exp in self._expiry.items() if exp <= now]
        for k in dead:
            self._entries.pop(k, None)
            self._vectors.pop(k, None)
            self._expiry.pop(k, None)

    def search(self, vector: np.ndarray, namespace: str, top_k: int = 5) -> list[StoreHit]:
        self._purge_expired()
        ids = [i for i, e in self._entries.items() if e.namespace == namespace]
        if not ids:
            return []
        mat = np.stack([self._vectors[i] for i in ids], axis=0)
        # Inputs are L2-normalized → cosine_sim = dot, cosine_distance = 1 - dot.
        sims = mat @ vector
        dists = 1.0 - sims
        order = np.argsort(dists)[: max(1, top_k)]
        return [StoreHit(entry=self._entries[ids[i]], distance=float(dists[i])) for i in order]

    def clear(self, namespace: str | None = None) -> int:
        if namespace is None:
            n = len(self._entries)
            self._entries.clear()
            self._vectors.clear()
            self._expiry.clear()
            return n
        targets = [i for i, e in self._entries.items() if e.namespace == namespace]
        for i in targets:
            self._entries.pop(i, None)
            self._vectors.pop(i, None)
            self._expiry.pop(i, None)
        return len(targets)

    def __len__(self) -> int:
        self._purge_expired()
        return len(self._entries)


class RedisVectorStore:
    """RedisVL-backed vector index. Created lazily so tests don't need Redis running."""

    def __init__(
        self,
        dim: int,
        url: str = "redis://localhost:6379",
        index_name: str = "semantic_harness",
        algorithm: str = "hnsw",
    ) -> None:
        from redis import Redis
        from redisvl.index import SearchIndex
        from redisvl.schema import IndexSchema

        self.dim = dim
        self._client = Redis.from_url(url)
        schema = IndexSchema.from_dict(
            {
                "index": {"name": index_name, "prefix": f"{index_name}:", "storage_type": "hash"},
                "fields": [
                    {"name": "query", "type": "text"},
                    {"name": "response", "type": "text"},
                    {"name": "namespace", "type": "tag"},
                    {"name": "created_at", "type": "numeric"},
                    {
                        "name": "embedding",
                        "type": "vector",
                        "attrs": {
                            "dims": dim,
                            "algorithm": algorithm,
                            "distance_metric": "cosine",
                            "datatype": "float32",
                        },
                    },
                ],
            }
        )
        self._index = SearchIndex(schema, redis_client=self._client)
        self._index.create(overwrite=False)
        self._prefix = f"{index_name}:"

    def add(self, entry: StoredEntry, vector: np.ndarray, ttl: int | None = None) -> str:
        if not entry.id:
            entry.id = str(uuid.uuid4())
        key = f"{self._prefix}{entry.id}"
        self._index.load(
            [
                {
                    "query": entry.query,
                    "response": entry.response,
                    "namespace": entry.namespace,
                    "created_at": entry.created_at,
                    "embedding": vector.astype(np.float32).tobytes(),
                }
            ],
            keys=[key],
        )
        if ttl is not None and ttl > 0:
            self._client.expire(key, ttl)
        return entry.id

    def search(self, vector: np.ndarray, namespace: str, top_k: int = 5) -> list[StoreHit]:
        from redisvl.query import VectorQuery
        from redisvl.query.filter import Tag

        q = VectorQuery(
            vector=vector.astype(np.float32).tolist(),
            vector_field_name="embedding",
            return_fields=["query", "response", "namespace", "created_at"],
            num_results=top_k,
        )
        q.set_filter(Tag("namespace") == namespace)
        rows = self._index.query(q)
        hits: list[StoreHit] = []
        for r in rows:
            entry = StoredEntry(
                id=r.get("id", "").removeprefix(self._prefix),
                query=r.get("query", ""),
                response=r.get("response", ""),
                namespace=r.get("namespace", namespace),
                created_at=float(r.get("created_at", 0.0) or 0.0),
            )
            hits.append(StoreHit(entry=entry, distance=float(r["vector_distance"])))
        return hits

    def clear(self, namespace: str | None = None) -> int:
        if namespace is None:
            self._index.delete(drop=True)
            self._index.create(overwrite=False)
            return -1
        # Delete only keys in the namespace.
        from redisvl.query import FilterQuery
        from redisvl.query.filter import Tag

        q = FilterQuery(filter_expression=Tag("namespace") == namespace, return_fields=["id"])
        rows = self._index.query(q)
        count = 0
        for r in rows:
            key = r.get("id")
            if key:
                self._client.delete(key)
                count += 1
        return count
