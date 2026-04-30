from __future__ import annotations

import json
import os
from pathlib import Path

import typer

app = typer.Typer(no_args_is_help=True, add_completion=False, help="semantic-harness CLI")


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", help="Bind host"),
    port: int = typer.Option(8765, help="Bind port"),
    reload: bool = typer.Option(False, help="Auto-reload (dev)"),
) -> None:
    """Run the FastAPI semantic-cache server."""
    import uvicorn

    uvicorn.run("semantic_harness.server.app:app", host=host, port=port, reload=reload)


@app.command()
def proxy(
    host: str = typer.Option("0.0.0.0", help="Bind host"),
    port: int = typer.Option(8765, help="Bind port"),
    reload: bool = typer.Option(False, help="Auto-reload (dev)"),
) -> None:
    """Run the agent proxy — transparent LLM cache for coding agents.

    Agents set ANTHROPIC_BASE_URL / OPENAI_BASE_URL to this endpoint.
    The proxy caches responses and forwards cache misses to the real provider.
    """
    import uvicorn

    uvicorn.run(
        "semantic_harness.server.app:build_proxy_app",
        factory=True,
        host=host,
        port=port,
        reload=reload,
    )


@app.command()
def eval(
    dataset: Path = typer.Argument(..., exists=True, readable=True, dir_okay=False),
    backend: str = typer.Option("memory", help="memory | redis"),
    embedder: str = typer.Option("real", help="real | hash (hash for offline tests)"),
    threshold: float = typer.Option(0.3, help="Cosine distance threshold for hit"),
    top_k: int = typer.Option(5, help="Top-K candidates from the vector store"),
    fuzzy: bool = typer.Option(False, help="Enable fuzzy pre-match"),
    reranker: bool = typer.Option(False, help="Enable cross-encoder reranker"),
    output: Path | None = typer.Option(None, help="Write the full report JSON to this path"),
) -> None:
    """Run the evaluation harness on a labelled dataset (CSV)."""
    from .cache.semantic_cache import CacheConfig, SemanticCache
    from .eval import load_csv, run_eval

    if embedder == "hash":
        from .cache.embedder import HashEmbedder

        emb = HashEmbedder(dim=64)
    else:
        from .cache.embedder import Embedder

        emb = Embedder(model_name=os.environ.get("SH_EMBED_MODEL", "redis/langcache-embed-v1"))

    if backend == "redis":
        from .cache.store import RedisVectorStore

        store = RedisVectorStore(
            dim=emb.dim,
            url=os.environ.get("SH_REDIS_URL", "redis://localhost:6379"),
            index_name=os.environ.get("SH_INDEX", "semantic_harness_eval"),
        )
    else:
        from .cache.store import InMemoryStore

        store = InMemoryStore(dim=emb.dim)

    rerank_fn = None
    if reranker:
        from .accuracy.reranker import CrossEncoderReranker

        rerank_fn = CrossEncoderReranker()

    cfg = CacheConfig(
        distance_threshold=threshold,
        top_k=top_k,
        ttl_seconds=None,
        use_fuzzy=fuzzy,
        use_reranker=reranker,
    )
    cache = SemanticCache(embedder=emb, store=store, config=cfg, reranker=rerank_fn)
    rows = load_csv(dataset)
    report = run_eval(cache, rows)

    typer.echo(json.dumps(report.metrics.as_dict(), indent=2))
    if output is not None:
        output.write_text(json.dumps(report.as_dict(), indent=2))
        typer.echo(f"wrote full report to {output}", err=True)


if __name__ == "__main__":
    app()
