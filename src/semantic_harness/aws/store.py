from __future__ import annotations

import hashlib
import time
import uuid
from typing import Any

import numpy as np

from ..cache.store import StoredEntry, StoreHit


class OpenSearchVectorStore:
    """OpenSearch Serverless k-NN store. Implements the ``VectorStore`` protocol.

    Uses the AWS-managed OpenSearch Serverless vector engine (HNSW). The index
    must already exist; pass ``create_index=True`` to create it on first use.
    Cosine distance is computed as ``1 - cosineSimilarity``.
    """

    def __init__(
        self,
        dim: int,
        index_name: str,
        host: str,
        region_name: str | None = None,
        client=None,
        create_index: bool = False,
    ) -> None:
        self.dim = dim
        self.index_name = index_name
        self._host = host
        if client is not None:
            self._client = client
        else:
            self._client = _build_opensearch_client(host, region_name)
        if create_index:
            self._ensure_index()

    def _ensure_index(self) -> None:
        if self._client.indices.exists(index=self.index_name):
            return
        self._client.indices.create(
            index=self.index_name,
            body={
                "settings": {"index": {"knn": True}},
                "mappings": {
                    "properties": {
                        "embedding": {
                            "type": "knn_vector",
                            "dimension": self.dim,
                            "method": {
                                "name": "hnsw",
                                "space_type": "cosinesimil",
                                "engine": "faiss",
                            },
                        },
                        "query": {"type": "text"},
                        "response": {"type": "text"},
                        "namespace": {"type": "keyword"},
                        "created_at": {"type": "double"},
                        "expires_at": {"type": "double"},
                    }
                },
            },
        )

    def add(self, entry: StoredEntry, vector: np.ndarray, ttl: int | None = None) -> str:
        if vector.shape != (self.dim,):
            raise ValueError(f"vector dim {vector.shape} != store dim ({self.dim},)")
        if not entry.id:
            entry.id = str(uuid.uuid4())
        doc: dict[str, Any] = {
            "query": entry.query,
            "response": entry.response,
            "namespace": entry.namespace,
            "created_at": entry.created_at,
            "embedding": vector.astype(np.float32).tolist(),
        }
        if ttl is not None and ttl > 0:
            doc["expires_at"] = time.time() + ttl
        self._client.index(index=self.index_name, id=entry.id, body=doc, refresh=True)
        return entry.id

    def search(self, vector: np.ndarray, namespace: str, top_k: int = 5) -> list[StoreHit]:
        body = {
            "size": max(1, top_k),
            "query": {
                "bool": {
                    "filter": [{"term": {"namespace": namespace}}],
                    "must": [
                        {
                            "knn": {
                                "embedding": {
                                    "vector": vector.astype(np.float32).tolist(),
                                    "k": max(1, top_k),
                                }
                            }
                        }
                    ],
                }
            },
        }
        resp = self._client.search(index=self.index_name, body=body)
        hits: list[StoreHit] = []
        now = time.time()
        for h in resp.get("hits", {}).get("hits", []):
            src = h.get("_source", {})
            if "expires_at" in src and src["expires_at"] and src["expires_at"] < now:
                continue
            entry = StoredEntry(
                id=h.get("_id", ""),
                query=src.get("query", ""),
                response=src.get("response", ""),
                namespace=src.get("namespace", namespace),
                created_at=float(src.get("created_at", 0.0) or 0.0),
            )
            # OpenSearch knn returns a similarity score in [0, 1]; convert to
            # cosine distance.
            score = float(h.get("_score", 0.0))
            distance = max(0.0, 1.0 - score)
            hits.append(StoreHit(entry=entry, distance=distance))
        hits.sort(key=lambda x: x.distance)
        return hits

    def clear(self, namespace: str | None = None) -> int:
        if namespace is None:
            if self._client.indices.exists(index=self.index_name):
                self._client.indices.delete(index=self.index_name)
            self._ensure_index()
            return -1
        resp = self._client.delete_by_query(
            index=self.index_name,
            body={"query": {"term": {"namespace": namespace}}},
            refresh=True,
        )
        return int(resp.get("deleted", 0))


def _build_opensearch_client(host: str, region_name: str | None):
    import boto3
    from opensearchpy import AWSV4SignerAuth, OpenSearch, RequestsHttpConnection

    session = boto3.Session(region_name=region_name)
    credentials = session.get_credentials()
    region = region_name or session.region_name or "us-east-1"
    auth = AWSV4SignerAuth(credentials, region, "aoss")
    return OpenSearch(
        hosts=[{"host": host, "port": 443}],
        http_auth=auth,
        use_ssl=True,
        verify_certs=True,
        connection_class=RequestsHttpConnection,
        pool_maxsize=20,
    )


class DynamoDBExactCache:
    """Exact-match cache in DynamoDB with TTL.

    Use for the ``code_edit`` / ``tool_plan`` / ``generic`` intents where
    semantic recall is unsafe. Provide a deterministic key built from the
    intent's natural identifiers (system + files + git HEAD + user text for
    code_edit; tool name + canonical args for tool_plan; full payload hash for
    generic).

    The table must have a partition key ``cache_key`` (string). Enable TTL on
    the ``ttl`` attribute in the table settings to get automatic expiry.
    """

    def __init__(
        self,
        table_name: str,
        region_name: str | None = None,
        client=None,
        ttl_seconds: int | None = 60 * 60 * 24,
    ) -> None:
        self.table_name = table_name
        self.ttl_seconds = ttl_seconds
        if client is not None:
            self._client = client
        else:
            import boto3

            self._client = boto3.client("dynamodb", region_name=region_name)

    @staticmethod
    def make_key(*parts: str) -> str:
        h = hashlib.sha256()
        for p in parts:
            h.update(p.encode("utf-8"))
            h.update(b"\x00")
        return h.hexdigest()

    def get(self, key: str, namespace: str = "default") -> str | None:
        resp = self._client.get_item(
            TableName=self.table_name,
            Key={"cache_key": {"S": f"{namespace}:{key}"}},
            ConsistentRead=False,
        )
        item = resp.get("Item")
        if not item:
            return None
        ttl_attr = item.get("ttl", {}).get("N")
        if ttl_attr and float(ttl_attr) <= time.time():
            return None
        return item.get("response", {}).get("S")

    def put(
        self,
        key: str,
        response: str,
        namespace: str = "default",
        ttl_seconds: int | None = None,
    ) -> None:
        ttl = ttl_seconds if ttl_seconds is not None else self.ttl_seconds
        item: dict[str, Any] = {
            "cache_key": {"S": f"{namespace}:{key}"},
            "namespace": {"S": namespace},
            "response": {"S": response},
            "created_at": {"N": str(time.time())},
        }
        if ttl is not None and ttl > 0:
            item["ttl"] = {"N": str(int(time.time() + ttl))}
        self._client.put_item(TableName=self.table_name, Item=item)

    def clear(self, namespace: str | None = None) -> int:
        # DynamoDB has no namespace-scoped delete; scan and delete by prefix.
        prefix = f"{namespace}:" if namespace else None
        deleted = 0
        last_key = None
        while True:
            kwargs = {"TableName": self.table_name, "ProjectionExpression": "cache_key"}
            if last_key:
                kwargs["ExclusiveStartKey"] = last_key
            resp = self._client.scan(**kwargs)
            for item in resp.get("Items", []):
                k = item["cache_key"]["S"]
                if prefix is None or k.startswith(prefix):
                    self._client.delete_item(
                        TableName=self.table_name, Key={"cache_key": {"S": k}}
                    )
                    deleted += 1
            last_key = resp.get("LastEvaluatedKey")
            if not last_key:
                break
        return deleted
