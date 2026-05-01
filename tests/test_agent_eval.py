from __future__ import annotations

from pathlib import Path

from semantic_harness.agent_cache.engine import AgentCacheEngine
from semantic_harness.cache.semantic_cache import CacheConfig, SemanticCache
from semantic_harness.cache.store import InMemoryStore
from semantic_harness.eval.agent_eval import AgentEvalRow, load_jsonl, run_agent_eval


def make_engine(embedder, threshold: float = 0.5) -> AgentCacheEngine:
    cache = SemanticCache(
        embedder=embedder,
        store=InMemoryStore(dim=embedder.dim),
        config=CacheConfig(distance_threshold=threshold, ttl_seconds=None),
    )
    return AgentCacheEngine(semantic_cache=cache)


def test_load_jsonl_reads_bundled_dataset():
    path = Path(__file__).resolve().parent.parent / "data" / "intent_eval.jsonl"
    rows = load_jsonl(path)
    assert len(rows) >= 12
    intents = {r.expected_intent for r in rows}
    assert {"doc_lookup", "code_edit", "tool_plan", "generic"} <= intents


def test_run_agent_eval_perfect_exact_match_intents(embedder):
    engine = make_engine(embedder)
    rows = [
        AgentEvalRow(
            label="code_edit identical",
            expected_intent="code_edit",
            expected_hit=True,
            seed={
                "messages": [{"role": "user", "content": "refactor the auth module"}],
                "system": "coding assistant",
                "model": "claude-3",
            },
            seed_response="done",
            probe={
                "messages": [{"role": "user", "content": "refactor the auth module"}],
                "system": "coding assistant",
                "model": "claude-3",
            },
        ),
        AgentEvalRow(
            label="code_edit different model",
            expected_intent="code_edit",
            expected_hit=False,
            seed={
                "messages": [{"role": "user", "content": "refactor the auth module"}],
                "system": "coding assistant",
                "model": "claude-3",
            },
            seed_response="done",
            probe={
                "messages": [{"role": "user", "content": "refactor the auth module"}],
                "system": "coding assistant",
                "model": "claude-4",
            },
        ),
    ]
    report = run_agent_eval(engine, rows)
    assert report.overall.precision == 1.0
    assert report.overall.recall == 1.0
    assert "code_edit" in report.per_intent


def test_run_agent_eval_doc_lookup_paraphrase_hits(embedder):
    engine = make_engine(embedder, threshold=0.35)
    rows = [
        AgentEvalRow(
            label="paraphrase",
            expected_intent="doc_lookup",
            expected_hit=True,
            seed={
                "messages": [
                    {"role": "user", "content": "what is the difference between let and const?"}
                ],
                "system": "coding assistant",
                "model": "claude-3",
            },
            seed_response="let is reassignable, const is not.",
            probe={
                "messages": [
                    {"role": "user", "content": "what is the difference between const and let?"}
                ],
                "system": "coding assistant",
                "model": "claude-3",
            },
        ),
        AgentEvalRow(
            label="unrelated",
            expected_intent="doc_lookup",
            expected_hit=False,
            seed={
                "messages": [
                    {"role": "user", "content": "what is the difference between let and const?"}
                ],
                "system": "coding assistant",
                "model": "claude-3",
            },
            seed_response="let is reassignable.",
            probe={
                "messages": [{"role": "user", "content": "what is Kubernetes?"}],
                "system": "coding assistant",
                "model": "claude-3",
            },
        ),
    ]
    report = run_agent_eval(engine, rows)
    assert report.per_intent["doc_lookup"].true_positive == 1
    assert report.per_intent["doc_lookup"].true_negative == 1


def test_run_agent_eval_on_bundled_dataset(embedder):
    path = Path(__file__).resolve().parent.parent / "data" / "intent_eval.jsonl"
    rows = load_jsonl(path)
    engine = make_engine(embedder, threshold=0.6)
    report = run_agent_eval(engine, rows)
    summary = report.as_dict()

    assert summary["overall"]["total"] == len(rows)
    # The word-overlap embedder isn't perfect, but the eval framework itself
    # must classify cleanly: precision should be solid because exact-key hits
    # for code_edit / tool_plan / generic are deterministic.
    assert summary["overall"]["precision"] >= 0.7
    # All four intents should be represented in the breakdown.
    assert {"doc_lookup", "code_edit", "tool_plan", "generic"} <= set(
        summary["per_intent"].keys()
    )


def test_report_as_dict_has_per_intent_keys(embedder):
    engine = make_engine(embedder)
    rows = [
        AgentEvalRow(
            label="t",
            expected_intent="generic",
            expected_hit=True,
            seed={
                "messages": [{"role": "user", "content": "ping"}],
                "system": "x",
                "model": "claude-3",
            },
            seed_response="pong",
            probe={
                "messages": [{"role": "user", "content": "ping"}],
                "system": "x",
                "model": "claude-3",
            },
        )
    ]
    report = run_agent_eval(engine, rows)
    d = report.as_dict()
    assert "overall" in d
    assert "per_intent" in d
    assert "intent_classification_accuracy" in d
    assert d["rows"][0]["label"] == "t"
