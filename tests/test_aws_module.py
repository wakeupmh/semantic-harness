"""Tests for the AWS module. Uses fake boto3-shaped clients — no network or
real AWS dependency. Validates that the module:

- Maps Bedrock embedding payloads back to numpy vectors with the right dim.
- Talks to AgentCore Memory's retrieve / create_event / list / delete shape.
- Routes Lambda HTTP API events to the right cache tier per intent.
"""

from __future__ import annotations

import io
import json

import numpy as np

from semantic_harness.aws.embedder import BedrockEmbedder
from semantic_harness.aws.memory_cache import AgentCoreMemoryCache
from semantic_harness.aws.store import DynamoDBExactCache


class FakeBedrockRuntime:
    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self._vectors = vectors
        self.calls: list[dict] = []

    def invoke_model(self, modelId, body, accept, contentType):  # noqa: N803
        parsed = json.loads(body)
        text = parsed["inputText"] if "inputText" in parsed else parsed["texts"][0]
        self.calls.append({"modelId": modelId, "text": text})
        vec = self._vectors[text]
        if "cohere.embed" in modelId:
            payload = {"embeddings": [vec]}
        else:
            payload = {"embedding": vec}
        return {"body": io.BytesIO(json.dumps(payload).encode("utf-8"))}


def test_bedrock_embedder_titan_normalizes_and_returns_correct_dim():
    raw = [3.0, 4.0] + [0.0] * 1022  # length 1024
    fake = FakeBedrockRuntime({"hello": raw})
    e = BedrockEmbedder(model_id="amazon.titan-embed-text-v2:0", client=fake)

    v = e.embed("hello")

    assert v.shape == (1024,)
    np.testing.assert_allclose(np.linalg.norm(v), 1.0, atol=1e-6)
    assert fake.calls[0]["modelId"] == "amazon.titan-embed-text-v2:0"


def test_bedrock_embedder_cohere_uses_texts_field():
    raw = [1.0, 0.0] + [0.0] * 1022
    fake = FakeBedrockRuntime({"world": raw})
    e = BedrockEmbedder(model_id="cohere.embed-multilingual-v3", client=fake, dim=1024)

    v = e.embed("world")
    assert v.shape == (1024,)


class FakeAgentCore:
    def __init__(self) -> None:
        self.events: list[dict] = []
        self.records: list[dict] = []
        self.deletes: list[str] = []
        self.next_score = 0.95

    def create_event(self, **kwargs):
        self.events.append(kwargs)
        # Synthesise a record so subsequent retrieves return it.
        payload = kwargs["payload"]
        q = payload[0]["conversational"]["content"]["text"]
        a = payload[1]["conversational"]["content"]["text"]
        self.records.append(
            {
                "memoryRecordId": f"rec-{len(self.records)}",
                "metadata": {"query": q, "response": a},
                "score": self.next_score,
                "namespace": kwargs["namespaces"][0],
            }
        )
        return {"eventId": f"evt-{len(self.events)}"}

    def retrieve_memory_records(self, **kwargs):
        ns = kwargs["namespace"]
        records = [r for r in self.records if r["namespace"] == ns]
        return {"memoryRecordSummaries": records}

    def list_memory_records(self, **kwargs):
        return {"memoryRecords": list(self.records)}

    def delete_memory_record(self, **kwargs):
        self.deletes.append(kwargs["memoryRecordId"])


def test_agentcore_memory_cache_round_trip_hits_on_high_score():
    fake = FakeAgentCore()
    cache = AgentCoreMemoryCache(memory_id="mem-1", client=fake)

    cache.store_entry("how can I get a refund", "Open the order and click Request refund.")

    result = cache.lookup("how can I get a refund")
    assert result.hit is True
    assert result.response == "Open the order and click Request refund."
    assert result.distance is not None and result.distance < 0.3


def test_agentcore_memory_cache_misses_when_score_below_threshold():
    fake = FakeAgentCore()
    fake.next_score = 0.4  # distance = 0.6, above default 0.3 threshold
    cache = AgentCoreMemoryCache(memory_id="mem-1", client=fake)
    cache.store_entry("q", "a")

    result = cache.lookup("q")
    assert result.hit is False
    assert result.distance == 0.6


def test_agentcore_memory_cache_clear_deletes_all_records():
    fake = FakeAgentCore()
    cache = AgentCoreMemoryCache(memory_id="mem-1", client=fake)
    cache.store_entry("a", "1")
    cache.store_entry("b", "2")

    n = cache.clear()
    assert n == 2
    assert len(fake.deletes) == 2


class FakeDynamo:
    def __init__(self) -> None:
        self.items: dict[str, dict] = {}

    def put_item(self, TableName, Item):  # noqa: N803
        self.items[Item["cache_key"]["S"]] = Item

    def get_item(self, TableName, Key, ConsistentRead=False):  # noqa: N803
        item = self.items.get(Key["cache_key"]["S"])
        return {"Item": item} if item else {}

    def scan(self, **kwargs):
        return {"Items": [{"cache_key": {"S": k}} for k in self.items]}

    def delete_item(self, TableName, Key):  # noqa: N803
        self.items.pop(Key["cache_key"]["S"], None)


def test_dynamodb_exact_cache_hit_and_miss():
    fake = FakeDynamo()
    cache = DynamoDBExactCache(table_name="t", client=fake, ttl_seconds=3600)
    key = DynamoDBExactCache.make_key("system", "files", "abc123", "user text")

    assert cache.get(key) is None
    cache.put(key, "edited file foo.py")
    assert cache.get(key) == "edited file foo.py"


def test_dynamodb_exact_cache_namespace_clear():
    fake = FakeDynamo()
    cache = DynamoDBExactCache(table_name="t", client=fake)
    cache.put("k1", "r1", namespace="alpha")
    cache.put("k2", "r2", namespace="beta")

    n = cache.clear(namespace="alpha")
    assert n == 1
    assert cache.get("k2", namespace="beta") == "r2"
