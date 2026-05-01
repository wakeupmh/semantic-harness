"""AWS-only backend for semantic-harness.

Drop-in replacements that map the existing protocols onto AWS services:

- ``BedrockEmbedder`` → Amazon Bedrock embeddings (Titan / Cohere) implementing
  ``EmbedderLike``.
- ``OpenSearchVectorStore`` → OpenSearch Serverless k-NN implementing
  ``VectorStore``. Use it with ``SemanticCache`` unchanged.
- ``AgentCoreMemoryCache`` → ``SemanticCache``-shaped facade over AgentCore
  Memory's semantic long-term strategy (Memory does its own embedding +
  recall, so it does not implement ``VectorStore``).
- ``DynamoDBExactCache`` → exact-match KV cache with TTL, for the
  ``code_edit`` / ``tool_plan`` / ``generic`` intents.
- ``BedrockReranker`` / ``BedrockValidator`` → accuracy hooks for
  ``SemanticCache``.

All boto3 imports are lazy so this module is safe to import without AWS
credentials or boto3 installed.
"""

from .accuracy import BedrockReranker, BedrockValidator
from .embedder import BedrockEmbedder
from .memory_cache import AgentCoreMemoryCache
from .store import DynamoDBExactCache, OpenSearchVectorStore

__all__ = [
    "BedrockEmbedder",
    "OpenSearchVectorStore",
    "AgentCoreMemoryCache",
    "DynamoDBExactCache",
    "BedrockReranker",
    "BedrockValidator",
]
