from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass
class EvalMetrics:
    total: int
    hits: int
    true_positive: int
    false_positive: int
    false_negative: int
    true_negative: int

    @property
    def hit_rate(self) -> float:
        return self.hits / self.total if self.total else 0.0

    @property
    def precision(self) -> float:
        denom = self.true_positive + self.false_positive
        return self.true_positive / denom if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.true_positive + self.false_negative
        return self.true_positive / denom if denom else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    def as_dict(self) -> dict[str, float | int]:
        return {
            "total": self.total,
            "hits": self.hits,
            "true_positive": self.true_positive,
            "false_positive": self.false_positive,
            "false_negative": self.false_negative,
            "true_negative": self.true_negative,
            "hit_rate": round(self.hit_rate, 4),
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
        }


def compute_metrics(outcomes: Iterable[tuple[bool, bool]]) -> EvalMetrics:
    """outcomes: iterable of (predicted_hit, expected_hit) tuples."""
    tp = fp = fn = tn = total = hits = 0
    for predicted, expected in outcomes:
        total += 1
        if predicted:
            hits += 1
        if predicted and expected:
            tp += 1
        elif predicted and not expected:
            fp += 1
        elif not predicted and expected:
            fn += 1
        else:
            tn += 1
    return EvalMetrics(
        total=total,
        hits=hits,
        true_positive=tp,
        false_positive=fp,
        false_negative=fn,
        true_negative=tn,
    )
