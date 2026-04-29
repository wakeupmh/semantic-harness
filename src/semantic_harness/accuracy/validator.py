from __future__ import annotations

from typing import Callable


def always_true(query: str, cached_query: str, cached_response: str) -> bool:
    return True


def llm_validator(
    judge: Callable[[str], str],
    prompt_template: str | None = None,
) -> Callable[[str, str, str], bool]:
    """Wrap an LLM callable into a validator. The judge returns text; we accept on a leading 'yes'.

    The judge is any function that takes a prompt string and returns a string (the model's reply).
    Caller provides the LLM binding so we don't take a hard provider dependency.
    """
    template = prompt_template or (
        "You are a strict judge. Given a new user query and a cached query/response pair, "
        "answer with only YES or NO whether the cached response correctly answers the new query.\n\n"
        "New query: {query}\nCached query: {cached_query}\nCached response: {cached_response}\n\n"
        "Answer (YES/NO):"
    )

    def _validate(query: str, cached_query: str, cached_response: str) -> bool:
        prompt = template.format(
            query=query, cached_query=cached_query, cached_response=cached_response
        )
        reply = (judge(prompt) or "").strip().lower()
        return reply.startswith("y")

    return _validate
