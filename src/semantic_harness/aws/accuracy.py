from __future__ import annotations


class BedrockReranker:
    """Cross-encoder reranker via Amazon Bedrock Rerank API.

    Defaults to ``cohere.rerank-v3-5:0``. Returns a list of relevance scores
    in ``[0, 1]``, aligned with the input ``candidates`` order — same shape as
    ``accuracy.reranker.CrossEncoderReranker``.
    """

    def __init__(
        self,
        model_id: str = "cohere.rerank-v3-5:0",
        region_name: str | None = None,
        client=None,
        top_n: int | None = None,
    ) -> None:
        self.model_id = model_id
        self.top_n = top_n
        if client is not None:
            self._client = client
        else:
            import boto3

            self._client = boto3.client("bedrock-agent-runtime", region_name=region_name)

    def __call__(self, query: str, candidates: list[str]) -> list[float]:
        if not candidates:
            return []
        resp = self._client.rerank(
            queries=[{"type": "TEXT", "textQuery": {"text": query}}],
            sources=[
                {
                    "type": "INLINE",
                    "inlineDocumentSource": {
                        "type": "TEXT",
                        "textDocument": {"text": c},
                    },
                }
                for c in candidates
            ],
            rerankingConfiguration={
                "type": "BEDROCK_RERANKING_MODEL",
                "bedrockRerankingConfiguration": {
                    "numberOfResults": self.top_n or len(candidates),
                    "modelConfiguration": {"modelArn": _model_arn(self.model_id)},
                },
            },
        )
        scores = [0.0] * len(candidates)
        for r in resp.get("results", []):
            idx = int(r.get("index", -1))
            if 0 <= idx < len(scores):
                scores[idx] = float(r.get("relevanceScore", 0.0))
        return scores


class BedrockValidator:
    """LLM-as-validator via Bedrock ``Converse``. Returns True iff the cached
    answer is deemed a valid reply to the new query.

    Defaults to a small Claude Haiku for cost. Swap to Nova Micro for the same
    behavior on a different model family.
    """

    SYSTEM = (
        "You are a strict validator. Given a NEW user query, an ORIGINAL "
        "query that was previously answered, and the CACHED answer, decide "
        "whether the cached answer correctly and fully answers the new query. "
        'Reply with exactly "YES" or "NO".'
    )

    def __init__(
        self,
        model_id: str = "anthropic.claude-3-5-haiku-20241022-v1:0",
        region_name: str | None = None,
        client=None,
    ) -> None:
        self.model_id = model_id
        if client is not None:
            self._client = client
        else:
            import boto3

            self._client = boto3.client("bedrock-runtime", region_name=region_name)

    def __call__(self, new_query: str, cached_query: str, cached_response: str) -> bool:
        user_msg = (
            f"NEW QUERY:\n{new_query}\n\n"
            f"ORIGINAL QUERY:\n{cached_query}\n\n"
            f"CACHED ANSWER:\n{cached_response}\n\n"
            'Answer with exactly "YES" or "NO".'
        )
        resp = self._client.converse(
            modelId=self.model_id,
            system=[{"text": self.SYSTEM}],
            messages=[{"role": "user", "content": [{"text": user_msg}]}],
            inferenceConfig={"maxTokens": 4, "temperature": 0.0},
        )
        text = _converse_text(resp).strip().upper()
        return text.startswith("Y")


def _model_arn(model_id: str) -> str:
    if model_id.startswith("arn:"):
        return model_id
    # Bedrock's foundation-model ARN form. Region is filled in by the service
    # when omitted, but providing a placeholder keeps the contract explicit.
    return f"arn:aws:bedrock:::foundation-model/{model_id}"


def _converse_text(resp: dict) -> str:
    out = resp.get("output", {}).get("message", {}).get("content", [])
    parts = [c.get("text", "") for c in out if isinstance(c, dict)]
    return "".join(parts)


__all__ = ["BedrockReranker", "BedrockValidator"]
