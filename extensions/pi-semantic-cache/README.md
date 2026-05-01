# pi-semantic-cache

A pi-mono coding-agent extension that integrates the Python `semantic-harness`
cache.

## Use the proxy first

For any agent — pi-mono included — that calls Anthropic or OpenAI through
their official SDKs, the **transparent proxy** in this repo is the better
integration: zero code changes, intent-aware caching, streaming-aware
write-back. Just point your base URL:

```bash
# 1. Run the proxy
harness proxy --port 8765

# 2. Point pi-mono at it
export ANTHROPIC_BASE_URL="http://localhost:8765"
# or for OpenAI-compatible models:
export OPENAI_BASE_URL="http://localhost:8765"
```

Pi-mono's coding-agent honours these env vars via the underlying SDK, so
there's nothing to wire up in the agent itself. The proxy classifies each
request (`doc_lookup` / `code_edit` / `tool_plan` / `generic`) and applies
the appropriate cache strategy. See the project README for details.

## When to use this extension instead

This extension exists for the cases the proxy can't cover:

1. **You call a non-SDK provider directly** (e.g. a custom HTTP client to a
   private model gateway) and can't redirect via base URL.
2. **You want explicit control over caching** at a specific call site rather
   than across the whole agent — e.g. a sub-agent that should use a different
   namespace, or a tool whose response you want to cache deterministically.
3. **You want pi-mono telemetry on cache observations** — `activate(...)`
   subscribes to `before_provider_request` / `after_provider_response` and
   logs them, useful for measuring how often a given call would hit.

## Layout

- `activate(pi, config)` — subscribes to provider events for telemetry,
  returns a configured `SemanticCacheClient`.
- `wrapModel(callModel, options)` — middleware that wraps a model-call
  function. On a hit it returns the cached response; on a miss it stores the
  LLM's response. Cache failures fall through to the real model.
- `SemanticCacheClient` — thin HTTP client for the FastAPI semantic-cache
  service (`POST /lookup`, `POST /store`).
- `recommendProxyMode(pi)` — emits a one-line log telling the user to switch
  to the proxy + base-URL approach, since that's now the recommended path.

## Build

```bash
npm install
npm run build
```

## Use

```ts
import { activate, wrapModel, recommendProxyMode } from "@semantic-harness/pi-extension";
import { defineExtension } from "@mariozechner/pi-coding-agent";

export default defineExtension(({ pi }) => {
  // Recommend the proxy approach to anyone reading the logs.
  recommendProxyMode(pi);

  const { client } = activate(pi, {
    baseUrl: process.env.SEMANTIC_CACHE_URL ?? "http://localhost:8765",
    namespace: "pi-default",
  });

  // Wrap your custom non-SDK model call with the cache.
  const cachedCall = wrapModel(callMyCustomGateway, {
    client,
    onHit: (i) => pi.log?.("info", `cache hit (d=${i.distance?.toFixed(3)})`),
    onMiss: () => pi.log?.("info", "cache miss"),
  });
});
```

## Configuration

| Option     | Default                       | Description                                |
| ---------- | ----------------------------- | ------------------------------------------ |
| `baseUrl`  | `http://localhost:8765`       | URL of the semantic-harness FastAPI server |
| `namespace`| (none)                        | Cache namespace; useful for multi-tenant   |
| `verbose`  | `false`                       | Log every observed pi event                |
