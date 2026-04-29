from __future__ import annotations

from dataclasses import dataclass, field

from ..cache.semantic_cache import SemanticCache
from .dataset import EvalRow
from .metrics import EvalMetrics, compute_metrics


@dataclass
class EvalReport:
    metrics: EvalMetrics
    rows: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"metrics": self.metrics.as_dict(), "rows": self.rows}


def run_eval(cache: SemanticCache, rows: list[EvalRow], namespace: str = "eval") -> EvalReport:
    cache.clear(namespace)
    seeded: set[str] = set()
    for row in rows:
        if row.seed_query not in seeded:
            cache.store_entry(row.seed_query, row.seed_response, namespace=namespace)
            seeded.add(row.seed_query)

    outcomes: list[tuple[bool, bool]] = []
    detail: list[dict] = []
    for row in rows:
        result = cache.lookup(row.probe_query, namespace=namespace)
        outcomes.append((result.hit, row.expected_hit))
        detail.append(
            {
                "probe_query": row.probe_query,
                "seed_query": row.seed_query,
                "expected_hit": row.expected_hit,
                "predicted_hit": result.hit,
                "matched_query": result.cached_query,
                "distance": result.distance,
                "rerank_score": result.rerank_score,
            }
        )

    return EvalReport(metrics=compute_metrics(outcomes), rows=detail)
