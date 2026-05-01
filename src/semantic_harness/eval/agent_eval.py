from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..agent_cache.engine import AgentCacheEngine, STORE_NAMESPACE
from ..proxy.classifier import Intent, classify_query
from .metrics import EvalMetrics, compute_metrics


@dataclass
class AgentEvalRow:
    """A single agent-eval example.

    `seed` is a request payload (messages, system, model, [tools, temperature])
    that we pre-populate into the cache. `probe` is a follow-up request whose
    cache outcome we measure.

    The shape of `seed` and `probe` matches what the proxy passes to
    `AgentCacheEngine.lookup` today: messages, system, model, temperature,
    tools. Extra keys are accepted but ignored.
    """

    label: str
    expected_intent: Intent
    expected_hit: bool
    seed: dict[str, Any]
    seed_response: str
    probe: dict[str, Any]


@dataclass
class AgentEvalReport:
    overall: EvalMetrics
    per_intent: dict[Intent, EvalMetrics]
    intent_classification_accuracy: float
    rows: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "overall": self.overall.as_dict(),
            "per_intent": {k: v.as_dict() for k, v in self.per_intent.items()},
            "intent_classification_accuracy": round(
                self.intent_classification_accuracy, 4
            ),
            "rows": self.rows,
        }


def load_jsonl(path: str | Path) -> list[AgentEvalRow]:
    rows: list[AgentEvalRow] = []
    p = Path(path)
    with p.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{p}:{i}: invalid JSON: {e}") from e
            rows.append(
                AgentEvalRow(
                    label=str(obj.get("label", f"row {i}")),
                    expected_intent=obj["expected_intent"],
                    expected_hit=bool(obj["expected_hit"]),
                    seed=obj["seed"],
                    seed_response=obj["seed_response"],
                    probe=obj["probe"],
                )
            )
    return rows


def _lookup_args(payload: dict[str, Any], provider: str) -> dict[str, Any]:
    return {
        "provider": provider,
        "messages": payload.get("messages", []),
        "system": payload.get("system"),
        "model": payload.get("model", "unknown"),
        "temperature": payload.get("temperature"),
        "tools": payload.get("tools"),
    }


def _store_args(
    payload: dict[str, Any], response_text: str, provider: str
) -> dict[str, Any]:
    return {
        "provider": provider,
        "request_messages": payload.get("messages", []),
        "request_system": payload.get("system"),
        "model": payload.get("model", "unknown"),
        "temperature": payload.get("temperature"),
        "tools": payload.get("tools"),
        "response_text": response_text,
    }


def run_agent_eval(
    engine: AgentCacheEngine,
    rows: list[AgentEvalRow],
    provider: str = "anthropic",
) -> AgentEvalReport:
    """Drive `AgentCacheEngine` end-to-end on a labelled mixed-intent dataset
    and report metrics overall and per intent.

    For each row we clear the cache namespace, store the seed, then look up
    the probe. We track:
      - intent classification: was the probe classified as expected_intent?
      - cache outcome: did predicted_hit match expected_hit?
    """
    overall_outcomes: list[tuple[bool, bool]] = []
    per_intent_outcomes: dict[Intent, list[tuple[bool, bool]]] = {}
    classification_correct = 0
    detail: list[dict[str, Any]] = []

    for row in rows:
        engine.clear(STORE_NAMESPACE)

        engine.store(**_store_args(row.seed, row.seed_response, provider))
        result = engine.lookup(**_lookup_args(row.probe, provider))
        predicted_hit = bool(result and result.hit)

        probe_text = _probe_user_text(row.probe)
        predicted_intent = classify_query(probe_text)

        if predicted_intent == row.expected_intent:
            classification_correct += 1

        overall_outcomes.append((predicted_hit, row.expected_hit))
        per_intent_outcomes.setdefault(row.expected_intent, []).append(
            (predicted_hit, row.expected_hit)
        )

        detail.append(
            {
                "label": row.label,
                "expected_intent": row.expected_intent,
                "predicted_intent": predicted_intent,
                "intent_correct": predicted_intent == row.expected_intent,
                "expected_hit": row.expected_hit,
                "predicted_hit": predicted_hit,
                "cached_query": (result.cached_query if result else None),
                "distance": (result.distance if result else None),
            }
        )

    overall = compute_metrics(overall_outcomes)
    per_intent = {k: compute_metrics(v) for k, v in per_intent_outcomes.items()}
    accuracy = classification_correct / len(rows) if rows else 0.0

    return AgentEvalReport(
        overall=overall,
        per_intent=per_intent,
        intent_classification_accuracy=accuracy,
        rows=detail,
    )


def _probe_user_text(payload: dict[str, Any]) -> str:
    for m in reversed(payload.get("messages", [])):
        if m.get("role") == "user":
            content = m.get("content", "")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts = [
                    str(b.get("text", ""))
                    for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                ]
                return " ".join(parts)
    return ""
