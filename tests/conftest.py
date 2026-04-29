from __future__ import annotations

import hashlib
from typing import Iterable

import numpy as np
import pytest


class WordHashEmbedder:
    """Deterministic word-hash embedder: queries with overlapping tokens get
    near vectors. Good enough to verify semantic-cache wiring without ML deps.
    """

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim
        self.model_name = f"wordhash-{dim}"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in self._tokens(text):
            idx = int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim
            v[idx] += 1.0
        n = float(np.linalg.norm(v))
        return v / n if n else v

    @staticmethod
    def _tokens(text: str) -> Iterable[str]:
        cleaned = "".join(c.lower() if c.isalnum() else " " for c in text)
        return [t for t in cleaned.split() if t]

    def embed(self, text: str) -> np.ndarray:
        return self._vec(text)

    def embed_many(self, texts: Iterable[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts], axis=0)


@pytest.fixture
def embedder() -> WordHashEmbedder:
    return WordHashEmbedder(dim=256)
