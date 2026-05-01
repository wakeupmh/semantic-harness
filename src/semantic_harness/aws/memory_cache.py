from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import Callable

from ..cache.semantic_cache import CacheConfig, CacheResult


@dataclass
class _MemoryHit:
    record_id: str
    query: str
    response: str
    score: float


class AgentCoreMemoryCache:
    """``SemanticCache``-shaped facade over AgentCore Memory.

    AgentCore Memory's ``SEMANTIC`` long-term strategy embeds records on write
    and supports vector recall on read — the same primitives ``SemanticCache``
    provides, but managed by AWS. This class exposes the same
    ``lookup`` / ``store_entry`` / ``get_or_call`` / ``clear`` surface so
    callers can substitute it for ``SemanticCache``.

    Memory uses a similarity score in ``[0, 1]``; we expose it as cosine
    distance (``1 - score``) to match ``CacheResult.distance`` semantics. The
    default threshold below mirrors ``CacheConfig.distance_threshold=0.3``
    (i.e. a similarity floor of 0.7); tighten to ~0.85 for production paraphrase
    recall.

    Required IAM actions on the memory resource:
    ``bedrock-agentcore:RetrieveMemoryRecords``,
    ``bedrock-agentcore:CreateEvent``,
    ``bedrock-agentcore:DeleteMemoryRecord``.
    """

    def __init__(
        self,
        memory_id: str,
        actor_id: str = "cache",
        session_id: str | None = None,
        region_name: str | None = None,
        client=None,
        config: CacheConfig | None = None,
    ) -> None:
        self.memory_id = memory_id
        self.actor_id = actor_id
        self.session_id = session_id or f"cache-{uuid.uuid4()}"
        self.config = config or CacheConfig()
        if client is not None:
            self._client = client
        else:
            import boto3

            self._client = boto3.client("bedrock-agentcore", region_name=region_name)

    def lookup(self, query: str, namespace: str | None = None) -> CacheResult:
        ns = namespace or self.config.namespace_default
        hits = self._retrieve(query, ns, top_k=self.config.top_k)
        if not hits:
            return CacheResult(hit=False, namespace=ns, candidates=[])

        best = hits[0]
        distance = 1.0 - best.score
        if distance > self.config.distance_threshold:
            return CacheResult(
                hit=False,
                cached_query=best.query,
                distance=distance,
                namespace=ns,
            )
        return CacheResult(
            hit=True,
            response=best.response,
            cached_query=best.query,
            distance=distance,
            namespace=ns,
        )

    def store_entry(
        self,
        query: str,
        response: str,
        namespace: str | None = None,
        metadata: dict | None = None,
    ) -> str:
        ns = namespace or self.config.namespace_default
        # Memory's SEMANTIC strategy extracts Q/A from a conversation event and
        # embeds it asynchronously. Emit a two-turn event so the strategy has
        # both sides.
        resp = self._client.create_event(
            memoryId=self.memory_id,
            actorId=self.actor_id,
            sessionId=self.session_id,
            eventTimestamp=int(time.time()),
            payload=[
                {"conversational": {"role": "USER", "content": {"text": query}}},
                {"conversational": {"role": "ASSISTANT", "content": {"text": response}}},
            ],
            namespaces=[ns],
        )
        return resp.get("eventId") or resp.get("event", {}).get("eventId", "")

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
        # AgentCore Memory deletes are per-record. Page through records in the
        # namespace and delete them. This is best-effort and not atomic.
        ns = namespace or self.config.namespace_default
        deleted = 0
        next_token: str | None = None
        while True:
            kwargs = {
                "memoryId": self.memory_id,
                "namespace": ns,
                "maxResults": 100,
            }
            if next_token:
                kwargs["nextToken"] = next_token
            resp = self._client.list_memory_records(**kwargs)
            for rec in resp.get("memoryRecords", []) or resp.get("memoryRecordSummaries", []):
                rid = rec.get("memoryRecordId") or rec.get("recordId")
                if not rid:
                    continue
                self._client.delete_memory_record(memoryId=self.memory_id, memoryRecordId=rid)
                deleted += 1
            next_token = resp.get("nextToken")
            if not next_token:
                break
        return deleted

    def _retrieve(self, query: str, namespace: str, top_k: int) -> list[_MemoryHit]:
        resp = self._client.retrieve_memory_records(
            memoryId=self.memory_id,
            namespace=namespace,
            searchCriteria={"searchQuery": query, "topK": max(1, top_k)},
        )
        out: list[_MemoryHit] = []
        for rec in resp.get("memoryRecordSummaries", []) or resp.get("memoryRecords", []):
            content = rec.get("content", {})
            text = content.get("text") if isinstance(content, dict) else str(content)
            metadata = rec.get("metadata", {}) or {}
            stored_query = metadata.get("query") or rec.get("query") or text or ""
            stored_response = metadata.get("response") or rec.get("response") or text or ""
            score = float(rec.get("score") or rec.get("relevanceScore") or 0.0)
            rid = rec.get("memoryRecordId") or rec.get("recordId") or ""
            out.append(
                _MemoryHit(
                    record_id=rid,
                    query=stored_query,
                    response=stored_response,
                    score=score,
                )
            )
        out.sort(key=lambda h: h.score, reverse=True)
        return out
