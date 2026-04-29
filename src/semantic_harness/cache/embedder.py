from __future__ import annotations

from typing import Iterable, Protocol

import numpy as np

DEFAULT_MODEL = "redis/langcache-embed-v1"
FALLBACK_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class EmbedderLike(Protocol):
    dim: int

    def embed(self, text: str) -> np.ndarray: ...
    def embed_many(self, texts: Iterable[str]) -> np.ndarray: ...


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None) -> None:
        from sentence_transformers import SentenceTransformer

        try:
            self._model = SentenceTransformer(model_name, device=device)
            self.model_name = model_name
        except Exception:
            self._model = SentenceTransformer(FALLBACK_MODEL, device=device)
            self.model_name = FALLBACK_MODEL

        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, text: str) -> np.ndarray:
        vec = self._model.encode(text, normalize_embeddings=True, convert_to_numpy=True)
        return vec.astype(np.float32, copy=False)

    def embed_many(self, texts: Iterable[str]) -> np.ndarray:
        arr = self._model.encode(
            list(texts), normalize_embeddings=True, convert_to_numpy=True, batch_size=32
        )
        return arr.astype(np.float32, copy=False)


class HashEmbedder:
    """Deterministic, dependency-free embedder for tests and CI without ML deps."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.model_name = f"hash-{dim}"

    def _hash_vec(self, text: str) -> np.ndarray:
        rng = np.random.default_rng(abs(hash(text)) % (2**32))
        v = rng.standard_normal(self.dim).astype(np.float32)
        n = float(np.linalg.norm(v))
        return v / n if n else v

    def embed(self, text: str) -> np.ndarray:
        return self._hash_vec(text)

    def embed_many(self, texts: Iterable[str]) -> np.ndarray:
        return np.stack([self._hash_vec(t) for t in texts], axis=0)
