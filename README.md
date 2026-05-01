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
- **`semantic_harness.proxy`** — transparent LLM API proxy (Anthropic Messages
  and OpenAI Chat Completions) that sits between your coding agent and the
  provider. Caches hits, forwards misses. Just set `ANTHROPIC_BASE_URL` or
  `OPENAI_BASE_URL` to point at it.
- **`semantic_harness.agent_cache`** — multi-tier cache engine with intent
  classification: semantic matching for documentation lookups, exact context
  matching for code edits, and tool-call-aware keys for tool plans.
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

# 6. Run the per-intent agent-cache eval on the labelled mixed dataset
harness eval-agent data/intent_eval.jsonl --threshold 0.4
# reports overall + per-intent metrics + intent-classifier accuracy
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

### Proxy-specific env vars

| Var                       | Default                              | Notes                                    |
| ------------------------- | ------------------------------------ | ---------------------------------------- |
| `SH_PROXY_PROVIDER_URL`   | `https://api.anthropic.com`          | Real provider URL for Anthropic proxy    |
| `SH_PROXY_OPENAI_URL`     | `https://api.openai.com`             | Real provider URL for OpenAI proxy       |
| `SH_PROXY_API_KEY`        | `$ANTHROPIC_API_KEY`                 | API key for upstream Anthropic calls     |
| `SH_PROXY_OPENAI_API_KEY` | `$OPENAI_API_KEY`                    | API key for upstream OpenAI calls        |
| `SH_PROXY_TIMEOUT`        | `120`                                | Upstream request timeout (seconds)       |
| `SH_CLASSIFIER_API_KEY`   | `$ANTHROPIC_API_KEY`                 | LLM classifier API key                   |
| `SH_CLASSIFIER_MODEL`     | `claude-3-5-haiku-20241022`          | Model for ambiguous intent classification |

## Agent proxy

The proxy runs as a drop-in replacement for the Anthropic or OpenAI API.
Agents talk the native provider protocol — zero code changes needed.

```bash
# Start the proxy
harness proxy --port 8765

# Point any agent at it via env vars
export ANTHROPIC_BASE_URL="http://localhost:8765"
export ANTHROPIC_API_KEY="sk-ant-..."    # your real key

# Claude Code, pi.dev, continue.dev, or any agent using the Anthropic SDK:
#  - All requests pass through the proxy
#  - Cache hits return instantly (streaming included)
#  - Cache misses forward to the real provider transparently
```

OpenAI works the same way:

```bash
export OPENAI_BASE_URL="http://localhost:8765"
export OPENAI_API_KEY="sk-..."
```

### How it caches

The proxy classifies each request into one of four intents, using different
cache strategies per intent:

| Intent        | Example                                   | Caching strategy                |
| ------------- | ----------------------------------------- | ------------------------------- |
| `doc_lookup`  | *"what is TypeScript strict mode?"*       | Semantic match on user query    |
| `code_edit`   | *"refactor the auth module"*              | Exact hash of (system, files, git HEAD, user text) |
| `tool_plan`   | *"run the linter on all files"*           | Exact hash of (tool name, args) |
| `generic`     | *"hi"*, or anything uncertain             | Exact hash of full payload      |

**`doc_lookup`** queries achieve the highest hit rate — two developers asking
*"how do I use useEffect?"* with different code open will share the same cache
entry. **`code_edit`** and **`tool_plan`** queries use conservative exact
matching to avoid serving stale or wrong-context answers. The proxy never
returns a cached answer when uncertain — it falls through to the real provider.

### Intent classification

The classifier uses fast keyword/regex patterns by default. For ambiguous
queries, set these env vars to enable LLM-based classification:

```bash
export SH_CLASSIFIER_API_KEY="sk-ant-..."
export SH_CLASSIFIER_MODEL="claude-3-5-haiku-20241022"
```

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
