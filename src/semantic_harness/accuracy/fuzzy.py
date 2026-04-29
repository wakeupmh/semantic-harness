from __future__ import annotations

from typing import Iterable


def fuzzy_match(
    query: str, candidates: Iterable[str], threshold: int = 92
) -> tuple[str, float] | None:
    """Cheap typo guard. Returns (matched_candidate, score 0-100) or None."""
    from rapidfuzz import fuzz, process

    pool = list(candidates)
    if not pool:
        return None
    match = process.extractOne(query, pool, scorer=fuzz.WRatio)
    if match is None:
        return None
    candidate, score, _ = match
    if score < threshold:
        return None
    return candidate, float(score)
