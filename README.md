# semantic-harness

A semantic cache for LLM responses, with an evaluation harness and a
[pi-mono](https://github.com/badlogic/pi-mono) coding-agent hook.

Two queries that mean the same thing — *"how can I get a refund"* and
*"how do I get my money back"* — should reuse the same answer. An exact-match
cache won't catch that; a semantic cache embeds each query and looks up
near-neighbours by cosine distance.

## Components

- **`semantic_harness.cache`** — embedder, vector store (in-memory or Redis
  via RedisVL), and the `SemanticCache` orchestrator with `lookup`,
  `store_entry`, and `get_or_call`.
- **`semantic_harness.accuracy`** — optional accuracy techniques: cross-encoder
  reranker, LLM-as-validator, fuzzy match (typo guard).
- **`semantic_harness.eval`** — dataset loader, metrics (hit rate, precision,
  recall, F1), runner. The "harness" part of the name.
- **`semantic_harness.server`** — FastAPI exposing `/lookup`, `/store`,
  `/clear`, `/health`.
- **`extensions/pi-semantic-cache/`** — TypeScript pi-mono extension that
  observes provider events and exposes a `wrapModel(callModel, ...)`
  middleware that calls this cache.

## Stack

Mirrors the article *"Semantic Caching of AI Agents using Redis"*: Redis Stack
+ RedisVL HNSW + `redis/langcache-embed-v1` (HuggingFace) + a thin agent layer.

## Quick start

```bash
# 1. Redis Stack (vector index)
docker compose up -d

# 2. Install
pip install -e ".[dev]"

# 3. Run tests
pytest -q

# 4. Run the cache server
harness serve --port 8765
# then in another shell:
curl -s -X POST localhost:8765/store \
  -H 'content-type: application/json' \
  -d '{"query":"how can I get a refund","response":"Open the order and click Request refund."}'

curl -s -X POST localhost:8765/lookup \
  -H 'content-type: application/json' \
  -d '{"query":"how do I get my money back"}' | jq

# 5. Run the eval harness on the bundled dataset
harness eval data/sample_pairs.csv --threshold 0.3
# add --reranker for cross-encoder reranking, --fuzzy for typo guard
```

## Library use

```python
from semantic_harness import SemanticCache, CacheConfig
from semantic_harness.cache.embedder import Embedder
from semantic_harness.cache.store import InMemoryStore  # or RedisVectorStore

embedder = Embedder()  # downloads redis/langcache-embed-v1
store = InMemoryStore(dim=embedder.dim)
cache = SemanticCache(
    embedder=embedder,
    store=store,
    config=CacheConfig(distance_threshold=0.3, ttl_seconds=24 * 3600),
)

def call_llm(prompt: str) -> str:
    ...  # your provider call here

answer, info = cache.get_or_call("how can I get a refund", call_llm)
print(answer, "hit?" , info.hit, "distance:", info.distance)
```

## Configuration (env)

The server reads:

| Var               | Default                              | Notes                          |
| ----------------- | ------------------------------------ | ------------------------------ |
| `SH_BACKEND`      | `memory`                             | `memory` or `redis`            |
| `SH_REDIS_URL`    | `redis://localhost:6379`             | RedisVL connection             |
| `SH_INDEX`        | `semantic_harness`                   | RedisVL index name             |
| `SH_EMBEDDER`     | `real`                               | `real` or `hash` (offline CI)  |
| `SH_EMBED_MODEL`  | `redis/langcache-embed-v1`           | sentence-transformers model    |
| `SH_THRESHOLD`    | `0.3`                                | cosine distance threshold      |
| `SH_TOP_K`        | `5`                                  | candidates per lookup          |
| `SH_TTL`          | `86400`                              | per-entry TTL seconds          |
| `SH_FUZZY`        | `0`                                  | `1` to enable fuzzy pre-match  |
| `SH_RERANKER`     | `0`                                  | `1` to enable cross-encoder    |

## pi-mono integration

```bash
cd extensions/pi-semantic-cache
npm install
npm run build
```

Then load the built extension in your pi-mono setup and wrap your model call
with `wrapModel(...)` from `@semantic-harness/pi-extension` — see
`extensions/pi-semantic-cache/README.md` for details.

## Layout

```
src/semantic_harness/
├── cache/        embedder, store (memory + Redis), SemanticCache
├── accuracy/     reranker, llm validator, fuzzy
├── eval/         metrics, dataset loader, runner
├── server/       FastAPI app
└── cli.py        `harness serve`, `harness eval`
extensions/pi-semantic-cache/  TypeScript pi-mono hook
data/sample_pairs.csv          small labelled paraphrase dataset
tests/                         pytest suite
```

## Acknowledgements

Approach and reference architecture from Shilpa Thota's
[*Semantic Caching of AI Agents using Redis*](https://github.com/shilpathota/SemanticCaching).
