from __future__ import annotations

import json
from typing import Iterable

import numpy as np

DEFAULT_MODEL = "amazon.titan-embed-text-v2:0"
DEFAULT_DIM = 1024


class BedrockEmbedder:
    """Amazon Bedrock embedder. Implements ``EmbedderLike``.

    Defaults to Titan Text Embeddings v2 (1024-dim, normalized). Pass
    ``model_id="cohere.embed-multilingual-v3"`` for the Cohere alternative.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        region_name: str | None = None,
        client=None,
        dim: int | None = None,
    ) -> None:
        self.model_name = model_id
        self.dim = dim if dim is not None else _default_dim_for(model_id)
        if client is not None:
            self._client = client
        else:
            import boto3

            self._client = boto3.client("bedrock-runtime", region_name=region_name)

    def embed(self, text: str) -> np.ndarray:
        body = _build_body(self.model_name, [text])
        resp = self._client.invoke_model(
            modelId=self.model_name,
            body=json.dumps(body),
            accept="application/json",
            contentType="application/json",
        )
        payload = json.loads(_read_body(resp["body"]))
        vec = _extract_first(self.model_name, payload)
        return _l2_normalize(np.asarray(vec, dtype=np.float32))

    def embed_many(self, texts: Iterable[str]) -> np.ndarray:
        # Bedrock's Titan endpoint embeds one input per call; Cohere supports
        # batch. Loop to keep behaviour identical across models.
        items = list(texts)
        if not items:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self.embed(t) for t in items], axis=0)


def _default_dim_for(model_id: str) -> int:
    if "titan-embed-text-v2" in model_id:
        return 1024
    if "titan-embed-text-v1" in model_id:
        return 1536
    if "cohere.embed" in model_id:
        return 1024
    return DEFAULT_DIM


def _build_body(model_id: str, texts: list[str]) -> dict:
    if "cohere.embed" in model_id:
        return {"texts": texts, "input_type": "search_document"}
    # Titan v1/v2: single inputText per call.
    return {"inputText": texts[0]}


def _extract_first(model_id: str, payload: dict) -> list[float]:
    if "cohere.embed" in model_id:
        return payload["embeddings"][0]
    return payload["embedding"]


def _read_body(body) -> str:
    data = body.read() if hasattr(body, "read") else body
    return data.decode("utf-8") if isinstance(data, (bytes, bytearray)) else data


def _l2_normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n else v
