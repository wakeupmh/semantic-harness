# pi-semantic-cache

A pi-mono coding-agent extension that plugs the Python `semantic-harness`
cache server in as an LLM response cache.

## Layout

- `activate(pi, config)` — pi-mono extension entry point. Subscribes to
  `before_provider_request` / `after_provider_response` for telemetry and
  returns a configured `SemanticCacheClient` for app code to use.
- `wrapModel(callModel, options)` — middleware that wraps your existing
  model-call function. On a cache hit it returns the cached response; on a
  miss it stores the LLM's response back into the cache. Cache failures fall
  through to the real model (never block).
- `SemanticCacheClient` — thin HTTP client for the FastAPI service in this
  repo (`POST /lookup`, `POST /store`).

## Why both? Pi's documented event payloads do not currently expose a way to
short-circuit a provider request from a handler. Until they do, `wrapModel`
is the practical integration point — call it once in your extension to wrap
your model-call function, then route everything through the wrapped version.

## Build

```bash
npm install
npm run build
```

## Use as a pi-mono extension

```ts
import { activate, wrapModel } from "@semantic-harness/pi-extension";
import { defineExtension } from "@mariozechner/pi-coding-agent"; // or whichever path your pi-mono install exposes

export default defineExtension(({ pi }) => {
  const { client } = activate(pi, {
    baseUrl: process.env.SEMANTIC_CACHE_URL ?? "http://localhost:8765",
    namespace: "pi-default",
    verbose: false,
  });

  // Wrap your model-call wherever it lives.
  // If your model wrapper takes (prompt, opts) and returns a string:
  const cachedCall = wrapModel(callModel, {
    client,
    onHit: (i) => pi.log?.("info", `cache hit (d=${i.distance?.toFixed(3)})`),
    onMiss: () => pi.log?.("info", "cache miss"),
  });

  // ...register cachedCall in place of callModel
});
```

## Configuration

| Option     | Default                | Description                                |
| ---------- | ---------------------- | ------------------------------------------ |
| `baseUrl`  | `http://localhost:8765`| URL of the semantic-harness FastAPI server |
| `namespace`| (none)                 | Cache namespace; useful for multi-tenant   |
| `verbose`  | `false`                | Log every observed pi event                |
