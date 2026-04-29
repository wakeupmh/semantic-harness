from __future__ import annotations

from pathlib import Path

from semantic_harness.cache.semantic_cache import CacheConfig, SemanticCache
from semantic_harness.cache.store import InMemoryStore
from semantic_harness.eval import load_csv, run_eval


def test_run_eval_on_sample_dataset(embedder):
    sample = Path(__file__).resolve().parent.parent / "data" / "sample_pairs.csv"
    rows = load_csv(sample)
    assert rows, "sample dataset should not be empty"

    cache = SemanticCache(
        embedder=embedder,
        store=InMemoryStore(dim=embedder.dim),
        config=CacheConfig(distance_threshold=0.5),
    )
    report = run_eval(cache, rows)
    d = report.metrics.as_dict()
    assert d["total"] == len(rows)
    # The word-overlap embedder isn't perfect, but should be clearly better
    # than random on the bundled dataset.
    assert d["precision"] >= 0.6
    assert d["recall"] >= 0.6
