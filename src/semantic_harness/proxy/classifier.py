from __future__ import annotations

import logging
import os
import re
from typing import Any, Literal

Intent = Literal["doc_lookup", "code_edit", "tool_plan", "generic"]

logger = logging.getLogger("semantic_harness.classifier")

DOC_LOOKUP_PATTERNS: list[re.Pattern[str]] = [
    re.compile(p)
    for p in [
        r"\b(?:what|how|why|when|where|who|which|can you|is it|does it|are there)\b.*\?",
        r"\bexplain\b",
        r"\bdescribe\b",
        r"\bdocumentation\b",
        r"\bapi\s+(?:reference|docs?)\b",
        r"\bhow\s+(?:do|does|can|should|would|to)\b",
        r"\bwhat\s+(?:is|are|does|was|were)\b",
        r"\bmeaning\s+of\b",
        r"\bdifference\s+between\b",
        r"\bvs\b",
        r"\bversus\b",
        r"\bexamples?\s+of\b",
        r"\bexample\b",
        r"\bdefined?\b",
        r"\bdefinition\b",
        r"\btutorial\b",
        r"\bguide\b",
        r"\bgetting\s+started\b",
        r"\bbest\s+practice",
        r"\bpattern\b",
        r"\bconvention\b",
    ]
]

CODE_EDIT_PATTERNS: list[re.Pattern[str]] = [
    re.compile(p)
    for p in [
        r"\b(?:refactor|rewrite|rename|move|extract|inline|optimize|add|remove|replace|convert|migrate|upgrade|implement|create|generate|introduce)\b",
        r"\b(?:fix|resolve|address)\s+(?:the|this|that|a|an)\s+(?:bug|issue|error|problem|warning|lint)\b",
        r"\b(?:add|create|write|generate|implement)\s+(?:a|an|the|this|some|new)\s+(?:test|function|class|module|component|endpoint|route|handler|service|controller|model|schema|migration)\b",
        r"\b(?:clean\s*up|organize|restructure)\b",
        r"\b(?:update|change|modify|delete)\s+(?:the|this|that|a|an)\s+(?:function|class|method|module|component|file|endpoint|route|handler|service|controller|model|schema|migration)\b",
        r"\bcode\s+(?:review|style)\b",
        r"\bdeploy\s+(?:the|this|a|an)?\s*(?:config|change|feature|update|fix|app|service)\b",
        r"\bcommit\b",
        r"\bmerge\b",
        r"\brebase\b",
        r"\bsetup\b",
        r"\bconfigure\b",
    ]
]

TOOL_PLAN_PATTERNS: list[re.Pattern[str]] = [
    re.compile(p)
    for p in [
        r"\b(?:run|execute|apply)\s+(?:the|this|that|all)?\s*(?:linter|lint|formatter|tests?|script|command|build|check|pipeline)\b",
        r"\b(?:list|show|display|find|search|grep|locate)\s+(?:all|the|this|that|these|their)?\s*(?:files?|matches|results?|directories?|size\b|contents?\b)",
        r"\b(?:open|read|edit|write)\s+(?:the|this|that|a|an)\s",
        r"\b(?:format|lint|test|build|install)\s+(?:the|this|that|all)?\s*(?:files?|code|project|app|command|package|dependency)\b",
        r"\b(?:what|which)\s+(?:files?|directories?|commands?|packages?)\b",
    ]
]

MIN_QUERY_LENGTH_FOR_CLASSIFICATION = 8


def classify_query(query: str) -> Intent:
    normalized = query.strip().lower()
    if len(normalized) < MIN_QUERY_LENGTH_FOR_CLASSIFICATION:
        return "generic"

    doc_score = sum(1 for p in DOC_LOOKUP_PATTERNS if p.search(normalized))
    edit_score = sum(1 for p in CODE_EDIT_PATTERNS if p.search(normalized))
    tool_score = sum(1 for p in TOOL_PLAN_PATTERNS if p.search(normalized))

    if doc_score >= edit_score and doc_score >= tool_score and doc_score >= 1:
        return "doc_lookup"
    if tool_score >= 1 and tool_score > doc_score and tool_score >= edit_score:
        return "tool_plan"
    if edit_score >= 1:
        return "code_edit"

    return "generic"


class LLMIntentClassifier:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("SH_CLASSIFIER_API_KEY", os.environ.get("ANTHROPIC_API_KEY", ""))
        self.base_url = base_url or os.environ.get("SH_PROXY_PROVIDER_URL", "https://api.anthropic.com")
        self.model = model or os.environ.get("SH_CLASSIFIER_MODEL", "claude-3-5-haiku-20241022")

    def classify(self, query: str, messages: list[dict[str, Any]] | None = None) -> Intent:
        pattern_result = classify_query(query)
        if pattern_result != "generic":
            return pattern_result

        if not self.api_key:
            return "generic"

        try:
            import httpx

            system_prompt = self._extract_system(messages)
            context = ""
            if system_prompt:
                context = f"\nSystem prompt snippet: {system_prompt[:300]}"

            classification_prompt = (
                "Classify this agent prompt into exactly one of: doc_lookup, code_edit, tool_plan, generic.\n"
                "doc_lookup: asking for information, explanation, documentation, or how something works.\n"
                "code_edit: asking to modify, create, delete, refactor, or fix code or files.\n"
                "tool_plan: asking to run a command, find files, or execute tool actions.\n"
                "generic: any other kind of prompt.\n"
                f"User prompt: {query[:500]}{context}\n"
                "Respond with ONLY the label, nothing else: "
            )

            resp = httpx.post(
                f"{self.base_url}/v1/messages",
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": self.model,
                    "max_tokens": 10,
                    "temperature": 0,
                    "messages": [{"role": "user", "content": classification_prompt}],
                },
                timeout=3,
            )
            if resp.status_code == 200:
                data = resp.json()
                text = data.get("content", [{}])[0].get("text", "").strip().lower()
                valid: set[str] = {"doc_lookup", "code_edit", "tool_plan", "generic"}
                label = text.split()[0].rstrip(".,;:")
                if label in valid:
                    return label  # type: ignore[return-value]
        except Exception:
            logger.debug("LLM classification failed, falling back to generic", exc_info=True)

        return "generic"

    @staticmethod
    def _extract_system(messages: list[dict[str, Any]] | None) -> str | None:
        if not messages:
            return None
        for m in messages:
            if m.get("role") == "system":
                content = m.get("content", "")
                return content if isinstance(content, str) else str(content)
        return None
