from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass
class EvalRow:
    """A single eval example.

    seed_query/seed_response: pre-populated into the cache before the run.
    probe_query: the query that will hit the cache during eval.
    expected_hit: True if probe_query SHOULD reuse seed_response (semantic paraphrase).
                  False if probe_query is unrelated and we expect a miss.
    """

    seed_query: str
    seed_response: str
    probe_query: str
    expected_hit: bool


def load_csv(path: str | Path) -> list[EvalRow]:
    path = Path(path)
    rows: list[EvalRow] = []
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        required = {"seed_query", "seed_response", "probe_query", "expected_hit"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"dataset {path} missing columns: {sorted(missing)}")
        for r in reader:
            rows.append(
                EvalRow(
                    seed_query=r["seed_query"].strip(),
                    seed_response=r["seed_response"].strip(),
                    probe_query=r["probe_query"].strip(),
                    expected_hit=_parse_bool(r["expected_hit"]),
                )
            )
    return rows


def _parse_bool(v: str) -> bool:
    return v.strip().lower() in {"1", "true", "yes", "y", "t"}
